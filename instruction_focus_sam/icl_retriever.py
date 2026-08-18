from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np

from .qwen_trajectory_sft import map_round2_action_to_family
from .two_round_trajectory import load_trajectory_rows


@dataclass(frozen=True)
class CandidateOutcome:
    """一个候选纠错动作在 R1→R2 上的真实结果（离线轨迹库构建时记录）。"""

    action: str  # 已映射到四动作家族：keep / add_pos_point / add_neg_point / refine_box
    raw_action: str  # 数据中的原始动作名（如 tighten_box）
    delta_iou: float
    round2_iou: float
    candidate_name: str = ""


@dataclass(frozen=True)
class IclExample:
    """一条可用于 ICL 示范的历史轨迹（按图片聚合，含全部候选动作结果）。"""

    trajectory_id: str
    image_id: str
    image_path: str
    text_instruction: str
    target_class: str
    feedback_type: str
    round1_action: str
    round2_action: str  # 最佳候选（ΔIoU 最高者），保持向后兼容
    round1_iou: float
    round2_iou: float
    delta_iou: float
    outcome_tag: str
    candidates: tuple[CandidateOutcome, ...] = ()


@dataclass(frozen=True)
class RetrievedExample:
    example: IclExample
    similarity: float
    image_similarity: float
    text_similarity: float


@dataclass(frozen=True)
class RetrievalConfig:
    top_k: int = 4
    # 综合相似度 = image_weight * 图像余弦相似度 + (1 - image_weight) * 文本余弦相似度
    image_weight: float = 0.6
    min_similarity: float = 0.0  # 低于该值的样例丢弃，避免无关示范误导
    # 加载时按 (dataset_name, image_id) 聚合多候选行：
    # 一张图片一条样例，样例内携带全部候选动作的真实 ΔIoU
    group_by_image: bool = True


# 嵌入函数类型：输入一张图像路径 / 一段文本，输出一维向量。
ImageEmbedder = Callable[[str], np.ndarray]
TextEmbedder = Callable[[str], np.ndarray]


class TrajectoryLibrary:
    """检索式 ICL 的轨迹库：加载 trajectories.jsonl，构建双路嵌入索引并检索。"""

    def __init__(
        self,
        examples: Sequence[IclExample],
        *,
        image_embeddings: np.ndarray | None = None,
        text_embeddings: np.ndarray | None = None,
        config: RetrievalConfig | None = None,
    ) -> None:
        self.examples = list(examples)
        self.config = config or RetrievalConfig()
        self.image_embeddings = (
            _normalize_rows(np.asarray(image_embeddings, dtype=np.float32))
            if image_embeddings is not None
            else None
        )
        self.text_embeddings = (
            _normalize_rows(np.asarray(text_embeddings, dtype=np.float32))
            if text_embeddings is not None
            else None
        )

    @classmethod
    def from_jsonl(
        cls,
        path: Path | str,
        *,
        config: RetrievalConfig | None = None,
    ) -> "TrajectoryLibrary":
        """从轨迹文件加载样例（尚未构建嵌入索引）。

        同时兼容两种线上数据模式：
        - 旧版两轮轨迹（一行一条完整轨迹，含 text_instruction / feedback / outcome_tag）；
        - 新版多候选轨迹（一行 = 一张图 × 一个候选动作，instruction 字段），
          默认按图片聚合成一条样例。
        """
        cfg = config or RetrievalConfig()
        rows = load_trajectory_rows(Path(path))
        examples = (
            _group_rows_by_image(rows) if cfg.group_by_image else [_row_to_example(row) for row in rows]
        )
        return cls(examples, config=cfg)

    def __len__(self) -> int:
        return len(self.examples)

    def build_index(
        self,
        *,
        image_embedder: ImageEmbedder | None = None,
        text_embedder: TextEmbedder | None = None,
        cache_path: Path | str | None = None,
    ) -> "TrajectoryLibrary":
        """为库内样例预计算图像 / 文本嵌入；可将索引缓存为 .npz 复用。"""
        if cache_path is not None and Path(cache_path).exists():
            payload = np.load(Path(cache_path), allow_pickle=False)
            self.image_embeddings = _normalize_rows(payload["image_embeddings"])
            self.text_embeddings = _normalize_rows(payload["text_embeddings"])
            return self

        if image_embedder is not None:
            vectors = [np.asarray(image_embedder(ex.image_path), dtype=np.float32) for ex in self.examples]
            self.image_embeddings = _normalize_rows(np.stack(vectors)) if vectors else None
        if text_embedder is not None:
            vectors = [np.asarray(text_embedder(ex.text_instruction), dtype=np.float32) for ex in self.examples]
            self.text_embeddings = _normalize_rows(np.stack(vectors)) if vectors else None

        if cache_path is not None:
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                Path(cache_path),
                image_embeddings=self.image_embeddings
                if self.image_embeddings is not None
                else np.zeros((0, 0), dtype=np.float32),
                text_embeddings=self.text_embeddings
                if self.text_embeddings is not None
                else np.zeros((0, 0), dtype=np.float32),
            )
        return self

    def retrieve(
        self,
        *,
        image_embedding: np.ndarray | None = None,
        text_embedding: np.ndarray | None = None,
        top_k: int | None = None,
    ) -> list[RetrievedExample]:
        """双路相似度检索：图像特征 + 文本指令，综合得分取 Top-K。"""
        if not self.examples:
            return []
        k = int(top_k or self.config.top_k)
        image_sims = self._similarities(self.image_embeddings, image_embedding)
        text_sims = self._similarities(self.text_embeddings, text_embedding)

        if image_sims is None and text_sims is None:
            # 没有任何查询向量时退化为顺序取样
            return [
                RetrievedExample(
                    example=ex, similarity=0.0, image_similarity=0.0, text_similarity=0.0
                )
                for ex in self.examples[:k]
            ]
        if image_sims is None:
            image_sims = np.zeros(len(self.examples), dtype=np.float32)
        if text_sims is None:
            text_sims = np.zeros(len(self.examples), dtype=np.float32)

        w = float(self.config.image_weight)
        combined = w * image_sims + (1.0 - w) * text_sims
        order = np.argsort(-combined)
        results: list[RetrievedExample] = []
        for index in order[: max(k, 0)]:
            similarity = float(combined[index])
            if similarity < self.config.min_similarity:
                continue
            results.append(
                RetrievedExample(
                    example=self.examples[int(index)],
                    similarity=similarity,
                    image_similarity=float(image_sims[index]),
                    text_similarity=float(text_sims[index]),
                )
            )
        return results

    @staticmethod
    def _similarities(
        index: np.ndarray | None, query: np.ndarray | None
    ) -> np.ndarray | None:
        if index is None or query is None or index.size == 0:
            return None
        vector = np.asarray(query, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vector))
        if norm <= 1e-8:
            return np.zeros(index.shape[0], dtype=np.float32)
        return index @ (vector / norm)


def format_icl_examples(
    retrieved: Iterable[RetrievedExample],
    *,
    include_image_reference: bool = True,
) -> str:
    """把检索到的轨迹格式化为系统提示词中的示范样例文本。

    保留丰富细节：指令、类别、错误类型、R1 IoU，以及全部候选动作的
    真实 ΔIoU 结果，让 Qwen 能看到「相似样本当初每个动作各是什么结果、
    最后该怎么选」。
    """
    blocks: list[str] = []
    for position, item in enumerate(retrieved, start=1):
        ex = item.example
        lines = [f"# 示范样例{position}（综合相似度 {item.similarity:.2f}）"]
        if include_image_reference and ex.image_path:
            lines.append(f"[样例图片: {ex.image_path}]")
        lines.append(f"文本指令：{ex.text_instruction}")
        if ex.target_class:
            lines.append(f"目标类别：{ex.target_class}")
        r1 = f"当前 mask（R1）IoU：{ex.round1_iou:.2f}"
        if ex.feedback_type:
            r1 += f"，问题类型：{ex.feedback_type}"
        lines.append(r1)
        if ex.candidates:
            lines.append("各候选动作的真实结果：")
            for cand in ex.candidates:
                tag = _outcome_tag(cand.delta_iou)
                marker = "  ← 最优选择" if cand.action == ex.round2_action else ""
                lines.append(f"- {cand.action}：真实 ΔIoU {cand.delta_iou:+.2f}（{tag}）{marker}")
        else:
            lines.append(f"执行的纠错动作：{ex.round2_action}")
            lines.append(f"修改后 mask（R2）IoU：{ex.round2_iou:.2f}")
            lines.append(f"真实 ΔIoU：{ex.delta_iou:+.2f}（{ex.outcome_tag}）")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _row_to_example(row: Mapping[str, object]) -> IclExample:
    round1_step = _as_dict(row.get("round1_step"))
    round2_step = _as_dict(row.get("round2_step"))
    outcome = _as_dict(row.get("final_outcome"))
    feedback = _as_dict(row.get("feedback"))
    round1_iou = float(outcome.get("round1_iou", round1_step.get("iou", 0.0)) or 0.0)
    round2_iou = float(outcome.get("round2_iou", round2_step.get("iou", 0.0)) or 0.0)
    delta_iou = float(outcome.get("delta_iou", round2_iou - round1_iou) or 0.0)
    raw_round2 = str(round2_step.get("action_type", ""))
    return IclExample(
        trajectory_id=str(row.get("trajectory_id", "")),
        image_id=str(row.get("image_id", "")),
        image_path=str(row.get("image_path", "")),
        text_instruction=str(row.get("text_instruction") or row.get("instruction", "")),
        target_class=str(row.get("target_class", "")),
        feedback_type=str(feedback.get("feedback_type", "")),
        round1_action=str(round1_step.get("action_type") or round1_step.get("prompt_variant", "")),
        round2_action=map_round2_action_to_family(raw_round2),
        round1_iou=round1_iou,
        round2_iou=round2_iou,
        delta_iou=delta_iou,
        outcome_tag=str(outcome.get("outcome_tag") or _outcome_tag(delta_iou)),
        candidates=(
            CandidateOutcome(
                action=map_round2_action_to_family(raw_round2),
                raw_action=raw_round2,
                delta_iou=delta_iou,
                round2_iou=round2_iou,
                candidate_name=str(row.get("candidate_name", "")),
            ),
        )
        if raw_round2
        else (),
    )


def _group_rows_by_image(rows: Iterable[Mapping[str, object]]) -> list[IclExample]:
    """把同一图片的多候选行聚合成一条样例；每图只算一次嵌入，检索更高效。"""
    groups: dict[tuple[str, str], list[Mapping[str, object]]] = defaultdict(list)
    for row in rows:
        key = str(row.get("image_id") or row.get("trajectory_id", ""))
        groups[(str(row.get("dataset_name", "")), key)].append(row)

    examples: list[IclExample] = []
    for (dataset_name, image_id), group in sorted(groups.items()):
        parsed = [_row_to_example(row) for row in group]
        base = parsed[0]
        candidates: dict[str, CandidateOutcome] = {}
        for ex in parsed:
            for cand in ex.candidates:
                # 同一家族动作取结果最好的一次
                prev = candidates.get(cand.action)
                if prev is None or cand.delta_iou > prev.delta_iou:
                    candidates[cand.action] = cand
        ordered = tuple(sorted(candidates.values(), key=lambda c: c.delta_iou, reverse=True))
        best = ordered[0] if ordered else None
        trajectory_id = base.trajectory_id or (
            f"{dataset_name}::{image_id}" if dataset_name else image_id
        )
        examples.append(
            IclExample(
                trajectory_id=trajectory_id,
                image_id=image_id,
                image_path=base.image_path,
                text_instruction=base.text_instruction,
                target_class=base.target_class,
                feedback_type=base.feedback_type,
                round1_action=base.round1_action,
                round2_action=best.action if best else base.round2_action,
                round1_iou=base.round1_iou,
                round2_iou=best.round2_iou if best else base.round2_iou,
                delta_iou=best.delta_iou if best else base.delta_iou,
                outcome_tag=_outcome_tag(best.delta_iou) if best else base.outcome_tag,
                candidates=ordered,
            )
        )
    return examples


def _outcome_tag(delta_iou: float) -> str:
    if delta_iou > 1e-6:
        return "improved"
    if delta_iou < -1e-6:
        return "degraded"
    return "unchanged"


def _as_dict(value: object) -> dict[str, object]:
    return dict(value) if isinstance(value, dict) else {}


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms <= 1e-8, 1.0, norms)
    return (arr / norms).astype(np.float32)

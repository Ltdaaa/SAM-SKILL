from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np

from .two_round_trajectory import load_trajectory_rows


# 轨迹库构建阶段（离线）可以使用真实 GT-IoU；线上推理只读库，不算 GT。
RETRIEVED_EXAMPLE_FIELDS = (
    "text_instruction",
    "target_class",
    "feedback_type",
    "round1_action",
    "round2_action",
    "round1_iou",
    "round2_iou",
    "delta_iou",
    "outcome_tag",
)


@dataclass(frozen=True)
class IclExample:
    """一条可用于 ICL 示范的历史轨迹。"""

    trajectory_id: str
    image_path: str
    text_instruction: str
    target_class: str
    feedback_type: str
    round1_action: str
    round2_action: str
    round1_iou: float
    round2_iou: float
    delta_iou: float
    outcome_tag: str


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
        """从两轮轨迹文件加载样例（尚未构建嵌入索引）。"""
        rows = load_trajectory_rows(Path(path))
        return cls([_row_to_example(row) for row in rows], config=config)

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

    保留丰富细节：指令、类别、错误类型、R1→R2 的 IoU 变化与动作结果，
    让 Qwen 能看到「相似样本当初是怎么做纠错动作选择的」。
    """
    blocks: list[str] = []
    for position, item in enumerate(retrieved, start=1):
        ex = item.example
        lines = [f"# 示范样例{position}（综合相似度 {item.similarity:.2f}）"]
        if include_image_reference and ex.image_path:
            lines.append(f"[样例图片: {ex.image_path}]")
        lines.extend(
            [
                f"文本指令：{ex.text_instruction}",
                f"目标类别：{ex.target_class}",
                f"当前 mask（R1）IoU：{ex.round1_iou:.2f}，问题类型：{ex.feedback_type}",
                f"执行的纠错动作：{ex.round2_action}",
                f"修改后 mask（R2）IoU：{ex.round2_iou:.2f}",
                f"真实 ΔIoU：{ex.delta_iou:+.2f}（{ex.outcome_tag}）",
            ]
        )
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _row_to_example(row: Mapping[str, object]) -> IclExample:
    round1_step = _as_dict(row.get("round1_step"))
    round2_step = _as_dict(row.get("round2_step"))
    outcome = _as_dict(row.get("final_outcome"))
    feedback = _as_dict(row.get("feedback"))
    return IclExample(
        trajectory_id=str(row.get("trajectory_id", "")),
        image_path=str(row.get("image_path", "")),
        text_instruction=str(row.get("text_instruction", "")),
        target_class=str(row.get("target_class", "")),
        feedback_type=str(feedback.get("feedback_type", "")),
        round1_action=str(round1_step.get("action_type", "")),
        round2_action=str(round2_step.get("action_type", "")),
        round1_iou=float(outcome.get("round1_iou", round1_step.get("iou", 0.0)) or 0.0),
        round2_iou=float(outcome.get("round2_iou", round2_step.get("iou", 0.0)) or 0.0),
        delta_iou=float(outcome.get("delta_iou", 0.0) or 0.0),
        outcome_tag=str(outcome.get("outcome_tag", "")),
    )


def _as_dict(value: object) -> dict[str, object]:
    return dict(value) if isinstance(value, dict) else {}


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms <= 1e-8, 1.0, norms)
    return (arr / norms).astype(np.float32)

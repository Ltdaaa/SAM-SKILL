from __future__ import annotations

import json
import re
from typing import Iterable, Mapping


DEFAULT_QWEN_ACTION_SYSTEM_PROMPT = (
    "You are a prompt-skill scheduler for SAM segmentation. "
    "Choose exactly one action from the provided candidate_actions. "
    "Return JSON only in the format {\"action\":\"...\"}."
)


def build_qwen_action_prompt(
    *,
    stage: str,
    instruction: str,
    candidate_actions: Iterable[str],
    action_guidance: Mapping[str, str],
    features: Mapping[str, float],
    history: Mapping[str, object] | None = None,
) -> str:
    payload = {
        "stage": stage,
        "instruction": instruction,
        "candidate_actions": list(candidate_actions),
        "action_guidance": {str(key): str(value) for key, value in action_guidance.items()},
        "features": {str(name): _rounded_number(value) for name, value in features.items()},
        "history": dict(history or {}),
        "output_format": {"action": "one_of_candidate_actions"},
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ": "))


def parse_qwen_action(response_text: str, action_names: Iterable[str]) -> str:
    valid_actions = tuple(str(name) for name in action_names)
    cleaned = str(response_text).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9_]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        cleaned = cleaned.strip()
    if cleaned in valid_actions:
        return cleaned
    json_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if json_match is not None:
        payload = json.loads(json_match.group(0))
        action = str(payload.get("action", "")).strip()
        if action in valid_actions:
            return action
        raise ValueError(f"response does not contain a valid action: {response_text}")
    for action_name in sorted(valid_actions, key=len, reverse=True):
        if re.search(rf"\b{re.escape(action_name)}\b", cleaned):
            return action_name
    raise ValueError(f"response does not contain a valid action: {response_text}")


def _rounded_number(value: float) -> float:
    return float(round(float(value), 6))


# ---------------------------------------------------------------------------
# CoT 打分提示词（检索式 ICL + 前置规则，不做任何训练）
# ---------------------------------------------------------------------------
#
# 设计约定（与调度器整体设计一致）：
# - Qwen 对每个候选纠错动作输出一个预测 ΔIoU（相对当前 mask 的 IoU 变化量）。
# - 打分必须走 CoT 四步推理，最后一步才给出数字，禁止直接输出数字。
# - 系统提示词内嵌「前置规则说明 + 检索到的相似历史轨迹样例」，
#   用户提示词只放当前新样本。
# - 最终总分 = 前置规则初始分数(bias) + Qwen 预测 ΔIoU，取最高者执行。

DEFAULT_QWEN_COT_SYSTEM_PROMPT = """你是一个 SAM 分割纠错调度器。针对给定的【候选纠错动作】，预估执行该动作后分割 mask 的 IoU 相对当前 mask 的变化量（ΔIoU，范围 [-1, 1]）。

# 纠错动作说明
{action_guidance}

# 前置规则（初始分数）
系统会根据无 GT 的质量信号（SAM 自带 mask 置信度 predicted_iou + CLIP 图文对齐相似度）给每个动作一个初始分数：
- 当检测到当前 mask 质量已经很高时，keep 获得正向 bias，其余纠错动作获得负向 bias。
- 你的 ΔIoU 预估只反映动作本身的影响，不要把初始分数重复计入；最终总分 = 初始分数 + 你的 ΔIoU。

# 打分要求（必须按步骤推理，禁止直接输出数字）
第一步：描述当前 mask 哪里好、哪里出错；
第二步：分析这个候选动作会带来什么改变；
第三步：预估 IoU 会上涨还是下跌、幅度多少；
第四步：最后一行以 "ΔIoU: <浮点数>" 的格式输出最终预估值。
"""


def build_cot_system_prompt(
    *,
    action_guidance: Mapping[str, str],
    icl_examples_text: str = "",
) -> str:
    """组装 CoT 系统提示词：规则说明 + 检索到的示范样例。"""
    guidance = "\n".join(
        f"- {name}: {text}" for name, text in action_guidance.items()
    )
    prompt = DEFAULT_QWEN_COT_SYSTEM_PROMPT.format(action_guidance=guidance)
    examples = str(icl_examples_text).strip()
    if examples:
        prompt += f"\n# 参考样例（从历史轨迹库检索到的相似样本，含真实修改结果）\n{examples}\n"
    return prompt


def build_cot_scoring_prompt(
    *,
    instruction: str,
    candidate_action: str,
    action_guidance: Mapping[str, str],
    features: Mapping[str, float],
    quality_signals: Mapping[str, float] | None = None,
    action_biases: Mapping[str, float] | None = None,
    stage: str = "round2",
    history: Mapping[str, object] | None = None,
) -> str:
    """构造单个候选动作的 CoT 打分用户提示词（打分接口与原版一致：一次一个动作，输出一个 ΔIoU）。"""
    lines = [
        "-----现在处理新样本-----",
        f"阶段：{stage}",
        f"文本指令：{instruction}",
        f"当前 mask 状态特征：{json.dumps({k: _rounded_number(v) for k, v in features.items()}, ensure_ascii=False)}",
    ]
    if quality_signals:
        signals = ", ".join(
            f"{name}={_rounded_number(value)}" for name, value in quality_signals.items()
        )
        lines.append(f"质量信号（无 GT）：{signals}")
    if action_biases:
        biases = ", ".join(
            f"{name}={value:+.2f}" for name, value in action_biases.items()
        )
        lines.append(f"前置规则初始分数：{biases}")
    if history:
        lines.append(
            f"历史信息：{json.dumps(dict(history), ensure_ascii=False)}"
        )
    guidance = action_guidance.get(candidate_action, "")
    lines.append(f"候选动作：{candidate_action}" + (f"（{guidance}）" if guidance else ""))
    lines.append("请按四步推理，最后一行输出 ΔIoU: <浮点数>。")
    return "\n".join(lines)


def parse_delta_iou(response_text: str) -> float:
    """从 CoT 输出中解析最终 ΔIoU 浮点数。

    优先匹配显式标记（"ΔIoU: 0.34"、{"delta_iou": 0.34} 等），
    否则退化为取文本中最后一个浮点数。结果截断到 [-1, 1]。
    """
    cleaned = str(response_text).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9_]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()

    # 1) 显式标记：ΔIoU: 0.34 / delta_iou = -0.2 / ΔIoU：+0.34
    marker = re.findall(
        r"(?:Δ\s*[Ii][Oo][Uu]|delta[_\s]?[Ii][Oo][Uu])\s*[:：=]?\s*([+-]?\d+(?:\.\d+)?)",
        cleaned,
    )
    if marker:
        return _clip_delta(float(marker[-1]))

    # 2) JSON 形式：{"delta_iou": 0.34}
    json_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if json_match is not None:
        try:
            payload = json.loads(json_match.group(0))
        except ValueError:
            payload = None
        if isinstance(payload, dict):
            for key in ("delta_iou", "deltaIoU", "iou_delta", "score"):
                if key in payload:
                    return _clip_delta(float(payload[key]))

    # 3) 退化策略：取最后一个浮点数
    numbers = re.findall(r"[+-]?\d+\.\d+|[+-]?\d+", cleaned)
    if numbers:
        return _clip_delta(float(numbers[-1]))
    raise ValueError(f"response does not contain a delta-IoU number: {response_text}")


def _clip_delta(value: float) -> float:
    return float(min(1.0, max(-1.0, float(value))))

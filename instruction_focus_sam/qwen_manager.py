from __future__ import annotations

import importlib
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Protocol

from .manager import ACTION_NAMES, Action, RuleBasedManager
from .model_adapters import MissingOptionalDependencyError
from .qwen_prompting import (
    DEFAULT_QWEN_ACTION_SYSTEM_PROMPT,
    build_qwen_action_prompt,
    parse_qwen_action as parse_action_from_text,
)


QWEN_MANAGER_SYSTEM_PROMPT = DEFAULT_QWEN_ACTION_SYSTEM_PROMPT


class QwenBackend(Protocol):
    def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        ...


@dataclass(frozen=True)
class StaticQwenBackend:
    response_text: str

    def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        return self.response_text


@dataclass(frozen=True)
class LocalQwenBackendConfig:
    model_path: str
    device: str = "cpu"
    max_new_tokens: int = 32
    local_files_only: bool = True
    trust_remote_code: bool = True
    adapter_path: str | None = None


class LocalTransformersQwenBackend:
    """Lazy local transformers backend for Qwen Instruct models."""

    def __init__(self, config: LocalQwenBackendConfig) -> None:
        self.config = config
        self._tokenizer: Any | None = None
        self._model: Any | None = None
        self._torch: Any | None = None

    def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        self._ensure_loaded()
        assert self._tokenizer is not None
        assert self._model is not None
        assert self._torch is not None
        prompt_text = self._format_messages(system_prompt=system_prompt, user_prompt=user_prompt)
        batch = self._tokenizer(prompt_text, return_tensors="pt")
        if hasattr(batch, "to"):
            batch = batch.to(self.config.device)
        context = self._torch.inference_mode() if hasattr(self._torch, "inference_mode") else nullcontext()
        with context:
            output_ids = self._model.generate(
                **batch,
                max_new_tokens=int(self.config.max_new_tokens),
                do_sample=False,
            )
        prompt_length = 0
        input_ids = getattr(batch, "get", lambda key, default=None: default)("input_ids", None)
        if input_ids is not None:
            try:
                prompt_length = int(input_ids.shape[-1])
            except Exception:
                prompt_length = 0
        generated_ids = output_ids[0][prompt_length:] if prompt_length > 0 else output_ids[0]
        return str(self._tokenizer.decode(generated_ids, skip_special_tokens=True)).strip()

    def _ensure_loaded(self) -> None:
        if self._tokenizer is not None and self._model is not None:
            return
        transformers = _import_optional("transformers", "transformers")
        self._torch = _import_optional("torch", "torch")
        self._tokenizer = transformers.AutoTokenizer.from_pretrained(
            self.config.model_path,
            local_files_only=self.config.local_files_only,
            trust_remote_code=self.config.trust_remote_code,
        )
        model = transformers.AutoModelForCausalLM.from_pretrained(
            self.config.model_path,
            local_files_only=self.config.local_files_only,
            trust_remote_code=self.config.trust_remote_code,
            torch_dtype="auto",
        )
        if self.config.adapter_path:
            peft = _import_optional("peft", "peft")
            model = peft.PeftModel.from_pretrained(model, self.config.adapter_path)
        if hasattr(model, "to"):
            model = model.to(self.config.device)
        if hasattr(model, "eval"):
            model.eval()
        self._model = model

    def _format_messages(self, *, system_prompt: str, user_prompt: str) -> str:
        assert self._tokenizer is not None
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        apply_chat_template = getattr(self._tokenizer, "apply_chat_template", None)
        if callable(apply_chat_template):
            return str(
                apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
        return f"System: {system_prompt}\nUser: {user_prompt}\nAssistant:"


@dataclass
class QwenManager:
    backend: QwenBackend
    fallback_manager: Any = field(default_factory=RuleBasedManager)
    feature_names: tuple[str, ...] = ()
    system_prompt: str = QWEN_MANAGER_SYSTEM_PROMPT

    def select(self, features: Mapping[str, float], instruction: str | None = None) -> Action:
        user_prompt = build_qwen_manager_prompt(
            instruction=instruction or "",
            features=features,
            feature_names=self.feature_names,
        )
        response_text = self.backend.generate(
            system_prompt=self.system_prompt,
            user_prompt=user_prompt,
        )
        try:
            return parse_qwen_action(response_text)
        except ValueError:
            return self.fallback_manager.select(features, instruction=instruction)


def build_qwen_manager_prompt(
    *,
    instruction: str,
    features: Mapping[str, float],
    feature_names: Iterable[str] = (),
) -> str:
    ordered_names = tuple(feature_names) if tuple(feature_names) else tuple(sorted(features))
    return build_qwen_action_prompt(
        stage="round1",
        instruction=instruction,
        candidate_actions=ACTION_NAMES,
        action_guidance={
            "point": "small compact target or very localized focus",
            "box": "large complete target with stable extent",
            "point_box": "fragmented elongated or uncertain target",
        },
        features={
            name: float(features.get(name, 0.0))
            for name in ordered_names
        },
    )


def parse_qwen_action(response_text: str) -> Action:
    return parse_action_from_text(response_text, ACTION_NAMES)  # type: ignore[return-value]


def _import_optional(module_name: str, package_name: str) -> Any:
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise MissingOptionalDependencyError(
            f"Install optional dependency '{package_name}' to use this real model adapter."
        ) from exc
    if module is None:
        raise MissingOptionalDependencyError(
            f"Install optional dependency '{package_name}' to use this real model adapter."
        )
    return module

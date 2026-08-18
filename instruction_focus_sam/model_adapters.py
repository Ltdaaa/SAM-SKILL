from __future__ import annotations

import importlib
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import numpy as np

from .prompt_skills import Prompt
from .sam_executor import SamResult


class MissingOptionalDependencyError(RuntimeError):
    """Raised when a real model backend is requested but not installed."""


@dataclass(frozen=True)
class OpenClipTextEncoderConfig:
    model_name: str = "ViT-B-32"
    pretrained: str = "laion2b_s34b_b79k"
    device: str = "cpu"
    checkpoint_path: str | None = None


class OpenClipTextEncoder:
    """Lazy open_clip text encoder adapter."""

    def __init__(self, config: OpenClipTextEncoderConfig) -> None:
        self.config = config
        self._model: Any | None = None
        self._tokenizer: Any | None = None
        self._torch: Any | None = None

    def encode(self, instruction: str) -> np.ndarray:
        self._ensure_loaded()
        assert self._model is not None
        assert self._tokenizer is not None

        tokens = self._tokenizer([instruction])
        if hasattr(tokens, "to"):
            tokens = tokens.to(self.config.device)

        context = self._torch.inference_mode() if hasattr(self._torch, "inference_mode") else nullcontext()
        with context:
            embedding = self._model.encode_text(tokens)
        return _normalize_vector(_to_numpy(embedding)[0])

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        open_clip = _import_optional("open_clip", "open_clip_torch")
        self._torch = _import_optional("torch", "torch")
        pretrained = self.config.checkpoint_path or self.config.pretrained
        model, _, _ = open_clip.create_model_and_transforms(
            self.config.model_name,
            pretrained=pretrained,
        )
        if hasattr(model, "to"):
            model = model.to(self.config.device)
        if hasattr(model, "eval"):
            model.eval()
        self._model = model
        self._tokenizer = open_clip.get_tokenizer(self.config.model_name)


@dataclass(frozen=True)
class OpenClipImageEncoderConfig:
    model_name: str = "ViT-B-32"
    pretrained: str = "laion2b_s34b_b79k"
    device: str = "cpu"
    checkpoint_path: str | None = None


class OpenClipImageEncoder:
    """Lazy open_clip image encoder adapter.

    与 OpenClipTextEncoder 使用同一套权重时，图像 / 文本嵌入处于同一空间，
    余弦相似度可直接作为 CLIP 图文对齐分数（前置规则的双信号之一），
    同时也可作为检索式 ICL 的图像特征。
    """

    def __init__(self, config: OpenClipImageEncoderConfig) -> None:
        self.config = config
        self._model: Any | None = None
        self._preprocess: Any | None = None
        self._torch: Any | None = None

    def encode(self, image: np.ndarray) -> np.ndarray:
        """输入 (H, W, 3) uint8/float 图像，输出归一化图像嵌入。"""
        self._ensure_loaded()
        assert self._model is not None
        assert self._preprocess is not None

        pil_image = _to_pil_image(image)
        tensor = self._preprocess(pil_image).unsqueeze(0)
        if hasattr(tensor, "to"):
            tensor = tensor.to(self.config.device)

        context = self._torch.inference_mode() if hasattr(self._torch, "inference_mode") else nullcontext()
        with context:
            embedding = self._model.encode_image(tensor)
        return _normalize_vector(_to_numpy(embedding)[0])

    def alignment_score(self, image: np.ndarray, instruction_embedding: np.ndarray) -> float:
        """图像嵌入与（同空间）文本嵌入的余弦相似度，截断到 [0, 1]。"""
        image_embedding = self.encode(image)
        text = _normalize_vector(np.asarray(instruction_embedding, dtype=np.float32))
        return float(min(1.0, max(0.0, float(np.dot(image_embedding, text)))))

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        open_clip = _import_optional("open_clip", "open_clip_torch")
        self._torch = _import_optional("torch", "torch")
        pretrained = self.config.checkpoint_path or self.config.pretrained
        model, _, preprocess = open_clip.create_model_and_transforms(
            self.config.model_name,
            pretrained=pretrained,
        )
        if hasattr(model, "to"):
            model = model.to(self.config.device)
        if hasattr(model, "eval"):
            model.eval()
        self._model = model
        self._preprocess = preprocess


@dataclass(frozen=True)
class TransformersClipTextEncoderConfig:
    model_path: str
    tokenizer_path: str
    device: str = "cpu"
    local_files_only: bool = True


class TransformersClipTextEncoder:
    """Lazy Transformers CLIPTextModel adapter for local SD-style text encoders."""

    def __init__(self, config: TransformersClipTextEncoderConfig) -> None:
        self.config = config
        self._model: Any | None = None
        self._tokenizer: Any | None = None
        self._torch: Any | None = None

    def encode(self, instruction: str) -> np.ndarray:
        self._ensure_loaded()
        assert self._model is not None
        assert self._tokenizer is not None
        batch = self._tokenizer(
            [instruction],
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        if hasattr(batch, "to"):
            batch = batch.to(self.config.device)
        context = self._torch.inference_mode() if hasattr(self._torch, "inference_mode") else nullcontext()
        with context:
            output = self._model(**batch)
        embedding = getattr(output, "pooler_output", None)
        if embedding is None:
            embedding = output.last_hidden_state[:, 0]
        return _normalize_vector(_to_numpy(embedding)[0])

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        transformers = _import_optional("transformers", "transformers")
        self._torch = _import_optional("torch", "torch")
        transformers_logging = getattr(getattr(transformers, "utils", None), "logging", None)
        if transformers_logging is not None:
            if hasattr(transformers_logging, "disable_progress_bar"):
                transformers_logging.disable_progress_bar()
            if hasattr(transformers_logging, "set_verbosity_error"):
                transformers_logging.set_verbosity_error()
        self._tokenizer = transformers.CLIPTokenizer.from_pretrained(
            self.config.tokenizer_path,
            local_files_only=self.config.local_files_only,
        )
        model = transformers.CLIPTextModel.from_pretrained(
            self.config.model_path,
            local_files_only=self.config.local_files_only,
        )
        if hasattr(model, "to"):
            model = model.to(self.config.device)
        if hasattr(model, "eval"):
            model.eval()
        self._model = model


@dataclass(frozen=True)
class TransformersClipDualEncoderConfig:
    model_path: str
    device: str = "cpu"
    local_files_only: bool = True


class TransformersClipDualEncoder:
    """Lazy Transformers CLIPModel adapter：图像 + 文本同空间双塔编码。

    同时承担两个角色：
    - 检索式 ICL 的图像 / 文本特征提取；
    - 前置规则的 CLIP 图文对齐分数（余弦相似度）。
    """

    def __init__(self, config: TransformersClipDualEncoderConfig) -> None:
        self.config = config
        self._model: Any | None = None
        self._processor: Any | None = None
        self._torch: Any | None = None

    def encode_text(self, instruction: str) -> np.ndarray:
        self._ensure_loaded()
        assert self._processor is not None and self._model is not None
        batch = self._processor(text=[instruction], return_tensors="pt", padding=True, truncation=True)
        batch = _move_batch(batch, self.config.device)
        context = self._torch.inference_mode() if hasattr(self._torch, "inference_mode") else nullcontext()
        with context:
            embedding = self._model.get_text_features(**batch)
        # transformers>=5 返回 BaseModelOutputWithPooling，需取 pooler_output
        embedding = getattr(embedding, "pooler_output", embedding)
        return _normalize_vector(_to_numpy(embedding)[0])

    def encode_image(self, image: np.ndarray) -> np.ndarray:
        """输入 (H, W, 3) 图像，输出归一化图像嵌入。"""
        self._ensure_loaded()
        assert self._processor is not None and self._model is not None
        batch = self._processor(images=_to_pil_image(image), return_tensors="pt")
        batch = _move_batch(batch, self.config.device)
        context = self._torch.inference_mode() if hasattr(self._torch, "inference_mode") else nullcontext()
        with context:
            embedding = self._model.get_image_features(**batch)
        embedding = getattr(embedding, "pooler_output", embedding)
        return _normalize_vector(_to_numpy(embedding)[0])

    def alignment_score(self, image: np.ndarray, instruction: str) -> float:
        """图像与文本指令的余弦相似度（同空间），截断到 [0, 1]。"""
        image_embedding = self.encode_image(image)
        text_embedding = self.encode_text(instruction)
        return float(min(1.0, max(0.0, float(np.dot(image_embedding, text_embedding)))))

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        transformers = _import_optional("transformers", "transformers")
        self._torch = _import_optional("torch", "torch")
        transformers_logging = getattr(getattr(transformers, "utils", None), "logging", None)
        if transformers_logging is not None and hasattr(transformers_logging, "set_verbosity_error"):
            transformers_logging.set_verbosity_error()
        try:
            self._processor = transformers.CLIPProcessor.from_pretrained(
                self.config.model_path,
                local_files_only=self.config.local_files_only,
            )
        except (OSError, ValueError):
            # 缓存快照缺 preprocessor_config.json 时，用默认图像预处理
            # （224/center-crop/CLIP 标准归一化，与 openai/clip-vit-base-patch32 一致）
            # 配合本地 tokenizer 组装 processor。
            image_processor = transformers.CLIPImageProcessor()
            tokenizer = transformers.CLIPTokenizer.from_pretrained(
                self.config.model_path,
                local_files_only=self.config.local_files_only,
            )
            self._processor = transformers.CLIPProcessor(
                image_processor=image_processor, tokenizer=tokenizer
            )
        model = transformers.CLIPModel.from_pretrained(
            self.config.model_path,
            local_files_only=self.config.local_files_only,
        )
        if hasattr(model, "to"):
            model = model.to(self.config.device)
        if hasattr(model, "eval"):
            model.eval()
        self._model = model


def _move_batch(batch: Any, device: str) -> Any:
    if hasattr(batch, "to"):
        return batch.to(device)
    return {
        key: (value.to(device) if hasattr(value, "to") else value)
        for key, value in dict(batch).items()
    }


@dataclass(frozen=True)
class DinoV3DenseFeatureExtractorConfig:
    model_name: str = "vit_small_patch16_dinov3.lvd1689m"
    pretrained: bool = True
    device: str = "cpu"
    image_size: int = 256
    checkpoint_path: str | None = None


class TimmDinoV3DenseFeatureExtractor:
    """Dense DINOv3 feature adapter backed by timm."""

    def __init__(self, config: DinoV3DenseFeatureExtractorConfig) -> None:
        self.config = config
        self._model: Any | None = None
        self._torch: Any | None = None

    def extract(self, image: np.ndarray) -> np.ndarray:
        self._ensure_loaded()
        assert self._model is not None
        assert self._torch is not None

        batch = _image_to_tensor(image, self._torch, self.config.device, self.config.image_size)
        context = self._torch.inference_mode() if hasattr(self._torch, "inference_mode") else nullcontext()
        with context:
            output = self._model.forward_features(batch) if hasattr(self._model, "forward_features") else self._model(batch)
        return _tokens_to_dense_features(output)

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        timm = _import_optional("timm", "timm")
        self._torch = _import_optional("torch", "torch")
        kwargs: dict[str, Any] = {
            "pretrained": self.config.pretrained,
            "num_classes": 0,
        }
        if self.config.checkpoint_path:
            kwargs["checkpoint_path"] = self.config.checkpoint_path
        model = timm.create_model(self.config.model_name, **kwargs)
        if hasattr(model, "to"):
            model = model.to(self.config.device)
        if hasattr(model, "eval"):
            model.eval()
        self._model = model


@dataclass(frozen=True)
class SamPredictorConfig:
    checkpoint_path: str
    model_type: str = "vit_b"
    device: str = "cpu"
    multimask_output: bool = True


class SamPredictorExecutor:
    """Adapter for a segment-anything style predictor."""

    def __init__(self, predictor: Any, multimask_output: bool = True) -> None:
        self.predictor = predictor
        self.multimask_output = multimask_output
        self._cached_image: np.ndarray | None = None

    def segment(self, image: np.ndarray, prompt: Prompt) -> SamResult:
        self._set_image_once(image)
        points = list(prompt.points or ())
        point_labels = [1] * len(points)
        if prompt.point is not None:
            points.append(prompt.point)
            point_labels.append(1)
        for point in prompt.negative_points or ():
            points.append(point)
            point_labels.append(0)
        point_coords = np.asarray(points, dtype=np.float32) if points else None
        point_labels_arr = np.asarray(point_labels, dtype=np.int64) if points else None
        box = np.asarray(prompt.box, dtype=np.float32) if prompt.box is not None else None

        masks, scores, _ = self.predictor.predict(
            point_coords=point_coords,
            point_labels=point_labels_arr,
            box=box,
            multimask_output=self.multimask_output,
        )
        masks_arr = np.asarray(masks, dtype=bool)
        scores_arr = np.asarray(scores, dtype=np.float32).reshape(-1)
        index = int(np.argmax(scores_arr)) if scores_arr.size else 0
        if masks_arr.ndim == 2:
            selected_mask = masks_arr
        else:
            selected_mask = masks_arr[index]
        predicted_iou = _clip_unit(float(scores_arr[index])) if scores_arr.size else 0.0
        return SamResult(mask=selected_mask, predicted_iou=predicted_iou, stability_score=predicted_iou)

    def reset_image(self) -> None:
        self._cached_image = None
        reset = getattr(self.predictor, "reset_image", None)
        if callable(reset):
            reset()

    def _set_image_once(self, image: np.ndarray) -> None:
        if self._cached_image is image:
            return
        self.predictor.set_image(image)
        self._cached_image = image


def build_sam_predictor_executor(config: SamPredictorConfig) -> SamPredictorExecutor:
    segment_anything = _import_optional("segment_anything", "segment-anything")
    model_builder = segment_anything.sam_model_registry[config.model_type]
    model = model_builder(checkpoint=config.checkpoint_path)
    if hasattr(model, "to"):
        model = model.to(device=config.device)
    predictor = segment_anything.SamPredictor(model)
    return SamPredictorExecutor(predictor, multimask_output=config.multimask_output)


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


def _to_pil_image(image: np.ndarray) -> Any:
    from PIL import Image

    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[-1] != 3:
        raise ValueError("image must have shape (height, width, 3)")
    if arr.dtype != np.uint8:
        arr = np.clip(arr.astype(np.float32), 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(arr)


def _image_to_tensor(image: np.ndarray, torch: Any, device: str, image_size: int) -> Any:
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[-1] != 3:
        raise ValueError("image must have shape (height, width, 3)")
    tensor = torch.from_numpy(arr.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    if image_size > 0 and hasattr(torch, "nn"):
        tensor = torch.nn.functional.interpolate(
            tensor,
            size=(image_size, image_size),
            mode="bilinear",
            align_corners=False,
        )
    return tensor.to(device) if hasattr(tensor, "to") else tensor


def _tokens_to_dense_features(output: Any) -> np.ndarray:
    if isinstance(output, dict):
        for key in ("x_norm_patchtokens", "patch_tokens", "tokens", "x"):
            if key in output:
                output = output[key]
                break
        else:
            raise ValueError("DINO output dictionary does not contain patch tokens")

    arr = _to_numpy(output)
    if arr.ndim == 4:
        arr = np.moveaxis(arr[0], 0, -1)
    elif arr.ndim == 3:
        arr = _sequence_to_grid(arr[0])
    elif arr.ndim == 2:
        arr = arr.reshape(1, 1, arr.shape[-1])
    else:
        raise ValueError("DINO output must be a 2D, 3D, or 4D tensor")
    return arr.astype(np.float32, copy=False)


def _sequence_to_grid(tokens: np.ndarray) -> np.ndarray:
    token_count = int(tokens.shape[0])
    side = int(np.sqrt(token_count))
    if side * side != token_count:
        for prefix_tokens in range(1, min(token_count, 16)):
            candidate_count = token_count - prefix_tokens
            side = int(np.sqrt(candidate_count))
            if side * side == candidate_count:
                tokens = tokens[prefix_tokens:]
                token_count = candidate_count
                break
    side = int(np.sqrt(token_count))
    if side * side != token_count:
        raise ValueError("cannot infer a square DINO feature grid from token sequence")
    return tokens.reshape(side, side, tokens.shape[-1])


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value, dtype=np.float32)


def _normalize_vector(vector: np.ndarray) -> np.ndarray:
    arr = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr / norm).astype(np.float32)


def _clip_unit(value: float) -> float:
    return float(min(1.0, max(0.0, value)))

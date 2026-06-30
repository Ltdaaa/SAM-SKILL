from __future__ import annotations

import sys
import types

import numpy as np
import pytest

from instruction_focus_sam.model_adapters import (
    DinoV3DenseFeatureExtractorConfig,
    MissingOptionalDependencyError,
    OpenClipTextEncoder,
    OpenClipTextEncoderConfig,
    SamPredictorConfig,
    SamPredictorExecutor,
    TimmDinoV3DenseFeatureExtractor,
    TransformersClipTextEncoder,
    TransformersClipTextEncoderConfig,
    _tokens_to_dense_features,
    build_sam_predictor_executor,
)
from instruction_focus_sam.prompt_skills import Prompt


def test_open_clip_text_encoder_reports_missing_dependency(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "open_clip", None)

    encoder = OpenClipTextEncoder(OpenClipTextEncoderConfig())

    with pytest.raises(MissingOptionalDependencyError, match="open_clip_torch"):
        encoder.encode("red cup")


def test_timm_dinov3_extractor_reports_missing_dependency(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "timm", None)

    extractor = TimmDinoV3DenseFeatureExtractor(DinoV3DenseFeatureExtractorConfig())

    with pytest.raises(MissingOptionalDependencyError, match="timm"):
        extractor.extract(np.zeros((16, 16, 3), dtype=np.uint8))


def test_timm_dinov3_extractor_passes_local_checkpoint_path(monkeypatch: pytest.MonkeyPatch) -> None:
    received = {}

    class FakeModel:
        def eval(self) -> None:
            pass

        def forward_features(self, batch):
            return np.zeros((1, 4, 3), dtype=np.float32)

    class FakeTensor:
        def __init__(self, array):
            self.array = np.asarray(array, dtype=np.float32)

        def permute(self, *axes):
            self.array = np.transpose(self.array, axes)
            return self

        def unsqueeze(self, axis):
            self.array = np.expand_dims(self.array, axis)
            return self

        def to(self, device: str):
            return self

    fake_timm = types.SimpleNamespace(
        create_model=lambda *args, **kwargs: received.update(kwargs) or FakeModel(),
    )
    fake_torch = types.SimpleNamespace(
        from_numpy=lambda array: FakeTensor(array),
        inference_mode=lambda: _NullContext(),
    )
    monkeypatch.setitem(sys.modules, "timm", fake_timm)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    extractor = TimmDinoV3DenseFeatureExtractor(
        DinoV3DenseFeatureExtractorConfig(pretrained=False, checkpoint_path="models/dinov3/model.safetensors")
    )
    extractor.extract(np.zeros((16, 16, 3), dtype=np.uint8))

    assert received["pretrained"] is False
    assert received["checkpoint_path"] == "models/dinov3/model.safetensors"


def test_dino_sequence_conversion_drops_multiple_prefix_tokens() -> None:
    tokens = np.zeros((1, 201, 384), dtype=np.float32)
    tokens[:, 5:, :] = 1.0

    dense = _tokens_to_dense_features(tokens)

    assert dense.shape == (14, 14, 384)
    assert np.all(dense == 1.0)


def test_sam_predictor_executor_forwards_point_and_box_prompt() -> None:
    class FakePredictor:
        def __init__(self) -> None:
            self.received = {}

        def set_image(self, image: np.ndarray) -> None:
            self.received["image_shape"] = image.shape

        def predict(self, **kwargs):
            self.received.update(kwargs)
            return (
                np.asarray([[[False, True], [False, True]]], dtype=bool),
                np.asarray([0.86], dtype=np.float32),
                np.asarray([[[0.0, 1.0], [0.0, 1.0]]], dtype=np.float32),
            )

    predictor = FakePredictor()
    executor = SamPredictorExecutor(predictor)
    prompt = Prompt(kind="point_box", point=(4.0, 5.0), box=(1.0, 2.0, 8.0, 9.0))

    result = executor.segment(np.zeros((10, 10, 3), dtype=np.uint8), prompt)

    assert predictor.received["image_shape"] == (10, 10, 3)
    assert predictor.received["point_labels"].tolist() == [1]
    assert predictor.received["point_coords"].tolist() == [[4.0, 5.0]]
    assert predictor.received["box"].tolist() == [1.0, 2.0, 8.0, 9.0]
    assert result.mask.shape == (2, 2)
    assert result.predicted_iou == pytest.approx(0.86)
    assert result.stability_score == pytest.approx(0.86)


def test_sam_predictor_executor_clamps_score_to_unit_interval() -> None:
    class FakePredictor:
        def set_image(self, image: np.ndarray) -> None:
            pass

        def predict(self, **kwargs):
            return (
                np.asarray([[[True]]], dtype=bool),
                np.asarray([1.2], dtype=np.float32),
                np.asarray([[[1.0]]], dtype=np.float32),
            )

    result = SamPredictorExecutor(FakePredictor()).segment(
        np.zeros((1, 1, 3), dtype=np.uint8),
        Prompt(kind="point", point=(0.0, 0.0)),
    )

    assert result.predicted_iou == pytest.approx(1.0)
    assert result.stability_score == pytest.approx(1.0)


def test_sam_predictor_executor_reuses_cached_image_until_reset() -> None:
    class FakePredictor:
        def __init__(self) -> None:
            self.set_image_calls = 0
            self.reset_calls = 0

        def set_image(self, image: np.ndarray) -> None:
            self.set_image_calls += 1

        def reset_image(self) -> None:
            self.reset_calls += 1

        def predict(self, **kwargs):
            return (
                np.asarray([[[True]]], dtype=bool),
                np.asarray([0.5], dtype=np.float32),
                np.asarray([[[1.0]]], dtype=np.float32),
            )

    predictor = FakePredictor()
    executor = SamPredictorExecutor(predictor)
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    prompt = Prompt(kind="point", point=(1.0, 1.0))

    executor.segment(image, prompt)
    executor.segment(image, prompt)
    executor.reset_image()
    executor.segment(image, prompt)

    assert predictor.set_image_calls == 2
    assert predictor.reset_calls == 1


def test_build_sam_predictor_executor_uses_local_checkpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    received = {}

    class FakeSam:
        def to(self, device: str):
            received["device"] = device
            return self

    class FakePredictor:
        def __init__(self, model):
            received["predictor_model"] = model

    fake_segment_anything = types.SimpleNamespace(
        sam_model_registry={
            "vit_b": lambda checkpoint: received.update(checkpoint=checkpoint) or FakeSam(),
        },
        SamPredictor=FakePredictor,
    )
    monkeypatch.setitem(sys.modules, "segment_anything", fake_segment_anything)

    executor = build_sam_predictor_executor(SamPredictorConfig(checkpoint_path="models/sam.pth", device="cuda"))

    assert isinstance(executor, SamPredictorExecutor)
    assert received["checkpoint"] == "models/sam.pth"
    assert received["device"] == "cuda"
    assert isinstance(received["predictor_model"], FakeSam)


def test_open_clip_text_encoder_accepts_fake_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeTensor:
        def __init__(self, array):
            self.array = np.asarray(array, dtype=np.float32)

        def to(self, device: str):
            return self

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self.array

    class FakeModel:
        def eval(self) -> None:
            pass

        def encode_text(self, tokens):
            return FakeTensor([[3.0, 4.0]])

    fake_open_clip = types.SimpleNamespace(
        create_model_and_transforms=lambda *args, **kwargs: (FakeModel(), None, None),
        get_tokenizer=lambda model_name: (lambda texts: FakeTensor([[1.0, 2.0]])),
    )
    fake_torch = types.SimpleNamespace(
        inference_mode=lambda: _NullContext(),
    )
    monkeypatch.setitem(sys.modules, "open_clip", fake_open_clip)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    vector = OpenClipTextEncoder(OpenClipTextEncoderConfig()).encode("red cup")

    assert vector.shape == (2,)
    assert np.linalg.norm(vector) == pytest.approx(1.0)


def test_open_clip_text_encoder_prefers_local_checkpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    received = {}

    class FakeTensor:
        def __init__(self, array):
            self.array = np.asarray(array, dtype=np.float32)

        def to(self, device: str):
            return self

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self.array

    class FakeModel:
        def eval(self) -> None:
            pass

        def encode_text(self, tokens):
            return FakeTensor([[1.0, 0.0]])

    fake_open_clip = types.SimpleNamespace(
        create_model_and_transforms=lambda *args, **kwargs: received.update(kwargs) or (FakeModel(), None, None),
        get_tokenizer=lambda model_name: (lambda texts: FakeTensor([[1.0, 2.0]])),
    )
    fake_torch = types.SimpleNamespace(inference_mode=lambda: _NullContext())
    monkeypatch.setitem(sys.modules, "open_clip", fake_open_clip)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    OpenClipTextEncoder(
        OpenClipTextEncoderConfig(checkpoint_path="models/clip/open_clip_model.safetensors")
    ).encode("bright square")

    assert received["pretrained"] == "models/clip/open_clip_model.safetensors"


def test_transformers_clip_text_encoder_accepts_fake_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeBatch(dict):
        def to(self, device: str):
            self["device"] = device
            return self

    class FakeTensor:
        def __init__(self, array):
            self.array = np.asarray(array, dtype=np.float32)

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self.array

    class FakeTokenizer:
        @classmethod
        def from_pretrained(cls, path, local_files_only: bool):
            assert local_files_only is True
            return cls()

        def __call__(self, texts, padding: bool, truncation: bool, return_tensors: str):
            return FakeBatch(input_ids=[1, 2, 3])

    class FakeModel:
        @classmethod
        def from_pretrained(cls, path, local_files_only: bool):
            assert local_files_only is True
            return cls()

        def to(self, device: str):
            return self

        def eval(self) -> None:
            pass

        def __call__(self, **kwargs):
            return types.SimpleNamespace(pooler_output=FakeTensor([[6.0, 8.0]]))

    fake_transformers = types.SimpleNamespace(CLIPTextModel=FakeModel, CLIPTokenizer=FakeTokenizer)
    fake_torch = types.SimpleNamespace(inference_mode=lambda: _NullContext())
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    vector = TransformersClipTextEncoder(
        TransformersClipTextEncoderConfig(model_path="models/clip/text_encoder", tokenizer_path="models/clip/tokenizer")
    ).encode("bright square")

    assert vector.shape == (2,)
    assert vector.tolist() == pytest.approx([0.6, 0.8])


class _NullContext:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

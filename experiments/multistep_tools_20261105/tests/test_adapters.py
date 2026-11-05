"""Validate real adapter wiring with mocked libraries, not model inference."""
import contextlib
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import jsonschema
import numpy as np

from skillsam_tools.backends import OwlViTLocator, SamBackend
from skillsam_tools.schema import tool_schema
from skillsam_tools.synthetic import FakePredictor, action


class Tensor:
    def __init__(self, array):
        self.array = np.array(array)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.array


def model_stub():
    model = Mock()
    model.to.return_value = model
    model.eval.return_value = model
    return model


class AdapterTests(unittest.TestCase):
    def test_owlvit_roi_crop_offsets_nms_and_freeze(self):
        processor, model = Mock(), model_stub()
        batch = {"invented_input": "fake"}
        inputs = Mock()
        inputs.to.return_value = batch
        processor.return_value = inputs
        processor.post_process_grounded_object_detection.return_value = [dict(
            boxes=Tensor([[0, 0, 7, 6], [0, 0, 7, 6], [8, 8, 9, 9]]), scores=Tensor([.9, .8, .7]))]
        processor_cls = SimpleNamespace(from_pretrained=Mock(return_value=processor))
        model_cls = SimpleNamespace(from_pretrained=Mock(return_value=model))
        fake_torch = SimpleNamespace(inference_mode=contextlib.nullcontext, tensor=Tensor)
        fake_transformers = SimpleNamespace(OwlViTProcessor=processor_cls, OwlViTForObjectDetection=model_cls)
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, {
                "torch": fake_torch, "transformers": fake_transformers}):
            locator = OwlViTLocator(directory, "cpu")
            boxes, scores = locator.locate(np.zeros((8, 10, 3), np.uint8), "car", (2.2, 1.2, 8.1, 6.8))
            np.testing.assert_array_equal(boxes, [[2, 1, 9, 7]])
            np.testing.assert_allclose(scores, [.9])
            self.assertEqual(processor.call_args.kwargs["images"].size, (7, 6))
            self.assertEqual(processor.call_args.kwargs["text"], [["car"]])
            self.assertTrue(processor_cls.from_pretrained.call_args.kwargs["local_files_only"])
            self.assertTrue(model_cls.from_pretrained.call_args.kwargs["local_files_only"])
            model.requires_grad_.assert_called_once_with(False)

    def test_owlvit_empty_results(self):
        locator = object.__new__(OwlViTLocator)
        locator.device, locator.threshold, locator.nms_iou = "cpu", .05, .75
        locator.torch = SimpleNamespace(inference_mode=contextlib.nullcontext, tensor=Tensor)
        locator.processor, locator.model = Mock(), Mock()
        locator.processor.return_value.to.return_value = {}
        locator.processor.post_process_grounded_object_detection.return_value = [dict(
            boxes=Tensor(np.empty((0, 4))), scores=Tensor([]))]
        boxes, scores = locator.locate(np.zeros((8, 10, 3), np.uint8), "car")
        self.assertEqual(boxes.shape, (0, 4))
        self.assertEqual(scores.shape, (0,))

    def test_sam_adapter_inference_and_checkpoint_identity(self):
        fake = FakePredictor()
        model = model_stub()
        factory = Mock(return_value=model)
        fake_sam = SimpleNamespace(SamPredictor=Mock(return_value=fake), sam_model_registry={"vit_b": factory})
        fake_torch = SimpleNamespace(inference_mode=contextlib.nullcontext)
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, {
                "torch": fake_torch, "segment_anything": fake_sam}):
            path = Path(directory) / "fake.pth"
            path.write_bytes(b"not_a_model")
            backend = SamBackend(path, "vit_b", "cpu")
            backend.set_image(np.zeros((8, 10, 3), np.uint8))
            result = backend.predict(box=np.array([1, 1, 6, 6]), point_coords=None,
                                     point_labels=None, mask_input=None, multimask_output=True)
            self.assertEqual(result[0].shape, (3, 8, 10))
            self.assertEqual(len(backend.info["checkpoint_sha256"]), 64)
            model.requires_grad_.assert_called_once_with(False)
            factory.assert_called_once_with(checkpoint=str(path))


class SchemaTests(unittest.TestCase):
    def setUp(self):
        self.schemas = {t["name"]: t["parameters"] for t in tool_schema()["tools"]}

    def test_all_schemas_are_valid(self):
        self.assertEqual(len(self.schemas), 7)
        for schema in self.schemas.values():
            jsonschema.Draft202012Validator.check_schema(schema)

    def test_every_tool_has_valid_examples(self):
        examples = [action("locate"), action("locate", region=[0, 0, 1, 1], coordinate_space="normalized"),
                    action("segment_box", box_id="b0000"),
                    action("segment_box", box=[0, 0, 1, 1], coordinate_space="normalized"),
                    action("segment_point", positive_points=[[1, 2]], coordinate_space="pixel"),
                    action("segment_box_point", box_id="b0000", positive_points=[[1, 2]], coordinate_space="pixel"),
                    action("refine", mask_id="m0000", negative_points=[[1, 2]], coordinate_space="pixel"),
                    action("update_masks", replace=[dict(old_id="m0000", new_id="m0001")]), action("stop")]
        for example in examples:
            with self.subTest(example=example):
                jsonschema.Draft202012Validator(self.schemas[example["tool"]]).validate(example["arguments"])

    def test_schema_rejects_missing_and_conflicting_arguments(self):
        examples = [action("locate", region=[0, 0, 1, 1]), action("locate", coordinate_space="pixel"),
                    action("segment_box", box_id="b0000", coordinate_space="pixel"),
                    action("segment_box", box_id="b0000", box=[0, 0, 1, 1]),
                    action("segment_point", positive_points=[], coordinate_space="pixel"),
                    action("refine", mask_id="m0000", positive_points=[], coordinate_space="pixel"),
                    action("update_masks", add=[]), action("stop", gt_iou=.99)]
        for example in examples:
            with self.subTest(example=example), self.assertRaises(jsonschema.ValidationError):
                jsonschema.Draft202012Validator(self.schemas[example["tool"]]).validate(example["arguments"])

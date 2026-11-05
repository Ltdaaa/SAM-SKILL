"""CPU-only synthetic tests: no server, weights, detector or real SAM calls."""
import contextlib
from copy import deepcopy
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from skillsam_tools import Action, Budgets, ToolError, ToolSession
from skillsam_tools.archive import save_archive, sha, verify_archive, write_json
from skillsam_tools.backends import CachedLocator, checked_detections, image_digest, nms
from skillsam_tools.cli import main, prepare, read_actions
from skillsam_tools.contracts import box_pixels, point_pixels
from skillsam_tools.synthetic import FakeLocator, FakePredictor, action, demo_session


def session(budgets=None, locator=None, predictor=None):
    return ToolSession(np.full((8, 10, 3), 127, np.uint8), "car",
                       predictor or FakePredictor(), locator or FakeLocator(), budgets=budgets)


def initialized(**kwargs):
    s = session(**kwargs)
    s.execute(action("locate"))
    return s


def mask_added(s, box="b0000"):
    event = s.execute(action("segment_box", box_id=box))
    mid = event["result"]["mask_id"]
    s.execute(action("update_masks", add=[mid]))
    return mid


class ContractTests(unittest.TestCase):
    def test_unknown_tool_and_extra_fields_rejected(self):
        for value in (action("magic"), dict(tool="stop", arguments={}, gt_iou=.99),
                      action("stop", gt_path="forbidden"), action("refine", mask_id="m0")):
            with self.subTest(value=value), self.assertRaises(ToolError):
                Action.parse(value)

    def test_non_json_and_nonfinite_actions_rejected(self):
        for value in (float("nan"), float("inf"), {1, 2}, object()):
            with self.subTest(value=repr(value)), self.assertRaises(ToolError):
                Action.parse(action("locate", region=value))

    def test_action_input_is_copied(self):
        value = action("segment_point", positive_points=[[1, 2]], coordinate_space="pixel")
        parsed = Action.parse(value)
        value["arguments"]["positive_points"][0][0] = 99
        self.assertEqual(parsed.arguments["positive_points"], [[1, 2]])

    def test_normalized_points_use_pixel_centers(self):
        self.assertEqual(point_pixels([[0, 0], [1, 1]], "normalized", (8, 10)), ((0., 0.), (9., 7.)))

    def test_normalized_box_uses_image_edges(self):
        self.assertEqual(box_pixels([0, 0, 1, 1], "normalized", (8, 10)), (0., 0., 10., 8.))

    def test_bad_coordinates_rejected(self):
        for values in ([[10, 0]], [[0, 8]], [[-1, 0]], [[True, 0]], [[float("nan"), 0]]):
            with self.subTest(values=values), self.assertRaises(ToolError):
                point_pixels(values, "pixel", (8, 10))
        for values in ([0, 0, 0, 2], [0, 0, 11, 8], [2, 0, 1, 3]):
            with self.subTest(values=values), self.assertRaises(ToolError):
                box_pixels(values, "pixel", (8, 10))

    def test_invalid_budgets_rejected(self):
        for kwargs in (dict(max_steps=0), dict(max_masks=True), dict(max_sam_calls=-1),
                       dict(require_initial_locate=1)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ToolError):
                Budgets(**kwargs)

    def test_bad_images_and_target_rejected(self):
        for image in (np.zeros((8, 10), np.uint8), np.zeros((0, 3, 3), np.uint8), np.zeros((8, 10, 3))):
            with self.subTest(shape=image.shape), self.assertRaises(ToolError):
                ToolSession(image, "car", None, None)
        with self.assertRaises(ToolError):
            ToolSession(np.zeros((8, 10, 3), np.uint8), "  ", None, None)

    def test_false_budget_object_not_silently_defaulted(self):
        for budget in (0, False, {}):
            with self.subTest(budget=budget), self.assertRaises(ToolError):
                session(budgets=budget)


class BackendTests(unittest.TestCase):
    def test_detector_sort_is_stable(self):
        boxes, scores = checked_detections([[0, 0, 1, 1], [1, 0, 2, 1], [2, 0, 3, 1]],
                                           [.5, .9, .9], (8, 10))
        self.assertEqual(boxes[:, 0].tolist(), [1., 2., 0.])
        self.assertEqual(scores.tolist(), [.9, .9, .5])

    def test_bad_detector_output_rejected(self):
        for boxes, scores in (([[0, 0, 20, 2]], [.5]), ([[0, 0, 1, 1]], [1.1]),
                              ([[0, 0, 1, 1]], []), ([[0, 0, 1, 1]], [float("nan")])):
            with self.subTest(boxes=boxes, scores=scores), self.assertRaises(ToolError):
                checked_detections(boxes, scores, (8, 10))

    def test_empty_detection_supported(self):
        boxes, scores = checked_detections([], [], (8, 10))
        self.assertEqual(boxes.shape, (0, 4))
        self.assertEqual(scores.shape, (0,))

    def test_nms_deduplicates_boxes_not_objects(self):
        boxes = np.array([[0, 0, 2, 2], [0, 0, 2, 2], [4, 4, 6, 6]], float)
        kept, scores = nms(boxes, np.array([.8, .9, .7]), .75, 16)
        self.assertEqual(len(kept), 2)
        self.assertEqual(scores.tolist(), [.9, .7])

    def test_cache_identity_and_no_fake_roi(self):
        s = session()
        record = dict(schema="skillsam_locator_cache_v1", image_rgb_sha256=image_digest(s.image),
                      image_shape=[8, 10], target="car", boxes=[[1, 1, 6, 6]], scores=[.8])
        locator = CachedLocator(record)
        self.assertEqual(len(locator.locate(s.image, "car")[0]), 1)
        for image, target, region in ((s.image.copy() + 1, "car", None), (s.image, "dog", None),
                                       (s.image, "car", (0, 0, 5, 5))):
            with self.subTest(target=target, region=region), self.assertRaises(ToolError):
                locator.locate(image, target, region)

    def test_cache_rejects_gt_fields(self):
        with self.assertRaises(ToolError):
            CachedLocator(dict(schema="skillsam_locator_cache_v1", image_rgb_sha256="bad",
                               image_shape=[8, 10], target="car", boxes=[], scores=[], gt=[]))

    def test_import_is_lazy(self):
        code = "import sys, skillsam_tools.cli; assert 'torch' not in sys.modules; assert 'transformers' not in sys.modules; assert 'segment_anything' not in sys.modules"
        subprocess.run([sys.executable, "-c", code], check=True, capture_output=True)


class SessionTests(unittest.TestCase):
    def test_first_stage_and_empty_target_exit(self):
        s = session(locator=FakeLocator([], []))
        self.assertEqual(s.available_tools(), ["locate"])
        s.execute(action("locate"))
        s.execute(action("stop"))
        self.assertEqual(s.termination_reason, "policy_stop")
        self.assertFalse(s.current_mask().any())

    def test_initial_stop_can_be_configured(self):
        s = session(Budgets(require_initial_locate=False))
        s.execute(action("stop"))
        self.assertTrue(s.closed)

    def test_unavailable_action_is_recorded_and_costs_step(self):
        s = session()
        with self.assertRaises(ToolError):
            s.execute(action("stop"))
        self.assertEqual(s.trace[0]["status"], "rejected")
        self.assertEqual(s.counts["actions_attempted"], 1)
        self.assertFalse(s.closed)

    def test_unknown_action_recorded(self):
        s = initialized()
        with self.assertRaises(ToolError):
            s.execute(action("hallucinated_tool"))
        self.assertIsNone(s.trace[-1]["action"])
        self.assertIn("hallucinated_tool", s.trace[-1]["rejected_action_repr"])

    def test_box_only_and_self_score_not_gt(self):
        s = initialized()
        event = s.execute(action("segment_box", box_id="b0000"))
        call = s.predictor.calls[0]
        self.assertIsNone(call["point_coords"])
        self.assertIsNone(call["mask_input"])
        self.assertEqual(event["result"]["sam_output_index"], 1)
        self.assertEqual(s.get_mask("m0000").sum(), 25)
        self.assertFalse(s.current_mask().any())

    def test_point_only_has_no_box(self):
        s = initialized()
        s.execute(action("segment_point", positive_points=[[1, 1]], coordinate_space="normalized"))
        call = s.predictor.calls[-1]
        self.assertIsNone(call["box"])
        np.testing.assert_array_equal(call["point_coords"], [[9, 7]])
        np.testing.assert_array_equal(call["point_labels"], [1])

    def test_box_point_both_are_passed(self):
        s = initialized()
        s.execute(action("segment_box_point", box=[0, 0, 1, 1], positive_points=[[.5, .5]],
                         coordinate_space="normalized"))
        call = s.predictor.calls[-1]
        np.testing.assert_array_equal(call["box"], [0, 0, 10, 8])
        np.testing.assert_allclose(call["point_coords"], [[4.5, 3.5]])

    def test_new_box_is_allowed_without_new_tool(self):
        s = initialized()
        s.execute(action("segment_box", box=[2, 2, 8, 7], coordinate_space="pixel"))
        np.testing.assert_array_equal(s.predictor.calls[-1]["box"], [2, 2, 8, 7])

    def test_refine_preserves_history_and_lowres_prior(self):
        s = initialized()
        s.execute(action("segment_box_point", box_id="b0000", positive_points=[[3, 3]],
                         coordinate_space="pixel"))
        s.execute(action("refine", mask_id="m0000", negative_points=[[2, 2]], coordinate_space="pixel"))
        s.execute(action("refine", mask_id="m0001", positive_points=[[4, 4]], coordinate_space="pixel"))
        call = s.predictor.calls[-1]
        np.testing.assert_array_equal(call["point_coords"], [[3, 3], [2, 2], [4, 4]])
        np.testing.assert_array_equal(call["point_labels"], [1, 0, 1])
        np.testing.assert_array_equal(call["box"], [1, 1, 6, 6])
        self.assertEqual(call["mask_input"].shape, (1, 256, 256))
        self.assertTrue((call["mask_input"] == 2).all())
        self.assertEqual(s.observe()["masks"][-1]["parent_id"], "m0001")
        self.assertEqual(s.predictor.encoder_calls, 1)

    def test_refine_does_not_implicitly_replace(self):
        s = initialized()
        mid = mask_added(s)
        before = s.current_mask()
        s.execute(action("refine", mask_id=mid, negative_points=[[2, 2]], coordinate_space="pixel"))
        np.testing.assert_array_equal(s.current_mask(), before)
        self.assertFalse(s.get_mask("m0001")[2, 2])

    def test_refinement_replaces_only_one_target(self):
        s = initialized()
        first, second = mask_added(s), mask_added(s, "b0001")
        other = s.get_mask(second)
        s.execute(action("refine", mask_id=first, negative_points=[[2, 2]], coordinate_space="pixel"))
        s.execute(action("update_masks", replace=[dict(old_id=first, new_id="m0002")]))
        np.testing.assert_array_equal(s.current_mask(), other | s.get_mask("m0002"))
        self.assertEqual(set(s.observe()["active_ids"]), {second, "m0002"})

    def test_remove_rebuilds_union_and_preserves_overlap(self):
        s = initialized()
        first, second = mask_added(s), mask_added(s, "b0001")
        s.execute(action("update_masks", remove=[first]))
        np.testing.assert_array_equal(s.current_mask(), s.get_mask(second))
        self.assertTrue(s.current_mask()[3, 5])

    def test_can_remove_last_mask(self):
        s = initialized()
        mid = mask_added(s)
        s.execute(action("update_masks", remove=[mid]))
        self.assertFalse(s.current_mask().any())

    def test_invalid_updates_are_atomic(self):
        s = initialized()
        mask_added(s)
        s.execute(action("segment_box", box_id="b0001"))
        invalid = [dict(add=["m0000"]), dict(remove=["m0001"]), dict(add=["m0001", "missing"]),
                   dict(add=["m0001", "m0001"]), dict(remove=["m0000"], add=["m0000"]),
                   dict(replace=[dict(old_id="m0000", new_id="missing")]), dict(), dict(add="m0001")]
        for kwargs in invalid:
            with self.subTest(kwargs=kwargs), self.assertRaises(ToolError):
                s.execute(action("update_masks", **kwargs))
            self.assertEqual(s.observe()["active_ids"], ["m0000"])

    def test_invalid_prompts_rejected_before_sam(self):
        s = initialized()
        bad = [action("segment_box", box_id="missing"),
               action("segment_box", box_id="b0000", box=[0, 0, 1, 1], coordinate_space="pixel"),
               action("segment_box", box=[0, 0, 1, 1]),
               action("segment_box", box_id="b0000", coordinate_space="pixel"),
               action("segment_point", positive_points=[], coordinate_space="pixel"),
               action("segment_point", positive_points=[[1, 1], [1, 1]], coordinate_space="pixel")]
        for a in bad:
            with self.subTest(a=a), self.assertRaises(ToolError):
                s.execute(a)
        self.assertEqual(s.predictor.encoder_calls, 0)
        self.assertEqual(s.counts["sam_decoder_calls"], 0)

    def test_refine_cannot_conflict_with_previous_point(self):
        s = initialized()
        s.execute(action("segment_point", positive_points=[[3, 3]], coordinate_space="pixel"))
        for kwargs in (dict(negative_points=[[3, 3]]), dict()):
            with self.subTest(kwargs=kwargs), self.assertRaises(ToolError):
                s.execute(action("refine", mask_id="m0000", coordinate_space="pixel", **kwargs))
        self.assertEqual(len(s.predictor.calls), 1)

    def test_cumulative_point_budget(self):
        s = initialized(budgets=Budgets(max_points_per_prompt=1))
        s.execute(action("segment_point", positive_points=[[1, 1]], coordinate_space="pixel"))
        with self.assertRaises(ToolError):
            s.execute(action("refine", mask_id="m0000", positive_points=[[2, 2]], coordinate_space="pixel"))

    def test_sam_budget_leaves_update_and_stop_available(self):
        s = initialized(budgets=Budgets(max_sam_calls=1))
        s.execute(action("segment_box", box_id="b0000"))
        with self.assertRaises(ToolError):
            s.execute(action("segment_point", positive_points=[[2, 2]], coordinate_space="pixel"))
        s.execute(action("update_masks", add=["m0000"]))
        s.execute(action("stop"))
        self.assertEqual(s.counts["sam_decoder_calls"], 1)

    def test_mask_budget_independent_of_object_count(self):
        s = initialized(budgets=Budgets(max_masks=1))
        s.execute(action("segment_box", box_id="b0000"))
        self.assertNotIn("segment_box", s.available_tools())

    def test_more_than_two_objects_and_four_prompts(self):
        boxes = [[i, 0, i + 1, 2] for i in range(8)]
        s = initialized(locator=FakeLocator(boxes, [.9 - i * .05 for i in range(8)]))
        for i in range(8):
            s.execute(action("segment_box", box_id=f"b{i:04d}"))
        s.execute(action("update_masks", add=[f"m{i:04d}" for i in range(8)]))
        self.assertEqual(len(s.observe()["active_ids"]), 8)
        self.assertEqual(s.current_mask().sum(), 16)

    def test_proposal_budget_is_score_prefix(self):
        s = initialized(budgets=Budgets(max_proposals_per_call=1))
        self.assertEqual(len(s.observe()["proposals"]), 1)
        self.assertEqual(s.trace[0]["result"]["detector_proposals_returned"], 2)

    def test_roi_transformed_and_new_proposal_ids_are_stable(self):
        s = initialized()
        s.execute(action("locate", region=[0, 0, 1, 1], coordinate_space="normalized"))
        self.assertEqual(s.locator.calls[-1]["region"], (0., 0., 10., 8.))
        self.assertEqual([p["id"] for p in s.observe()["proposals"]], ["b0000", "b0001", "b0002", "b0003"])

    def test_locator_budget(self):
        s = initialized(budgets=Budgets(max_locator_calls=1))
        with self.assertRaises(ToolError):
            s.execute(action("locate"))
        self.assertEqual(s.counts["locator_calls"], 1)

    def test_step_budget_not_forged_stop(self):
        s = session(Budgets(max_steps=1))
        s.execute(action("locate"))
        self.assertEqual(s.termination_reason, "step_budget_exhausted")
        self.assertEqual(s.trace[-1]["action"]["tool"], "locate")
        with self.assertRaises(ToolError):
            s.execute(action("stop"))

    def test_external_truncation_not_stop(self):
        s = initialized()
        s.finish()
        self.assertEqual(s.termination_reason, "script_exhausted")
        self.assertEqual(len(s.trace), 1)

    def test_backend_failure_recorded_without_result_mutation(self):
        s = initialized()
        mask_added(s)
        before = s.current_mask()
        with patch.object(s.predictor, "predict", side_effect=RuntimeError("invented backend failure")):
            with self.assertRaises(ToolError):
                s.execute(action("segment_box", box_id="b0001"))
        self.assertEqual(s.trace[-1]["status"], "backend_error")
        self.assertEqual(len(s.observe()["masks"]), 1)
        np.testing.assert_array_equal(before, s.current_mask())
        self.assertEqual(s.counts["sam_decoder_calls"], 2)

    def test_bad_sam_outputs_do_not_create_masks(self):
        samples = [(np.zeros((1, 8, 10)), np.array([.9]), np.zeros((1, 256, 256), np.float32)),
                   (np.zeros((1, 8, 10), bool), np.array([float("nan")]), np.zeros((1, 256, 256), np.float32)),
                   (np.zeros((1, 8, 10), bool), np.array([.9]), np.zeros((1, 8, 10), np.float32)),
                   (np.zeros((1, 8, 10), bool), np.array([.9]), np.full((1, 256, 256), np.nan, np.float32))]
        for sample in samples:
            s = initialized()
            with patch.object(s.predictor, "predict", return_value=sample), self.assertRaises(ToolError):
                s.execute(action("segment_box", box_id="b0000"))
            self.assertFalse(s.observe()["masks"])

    def test_observations_masks_trace_and_image_are_isolated(self):
        image = np.zeros((8, 10, 3), np.uint8)
        s = ToolSession(image, "car", FakePredictor(), FakeLocator())
        image[:] = 255
        self.assertFalse(s.image.any())
        s.execute(action("locate"))
        mask_added(s)
        snapshot = s.observe()
        snapshot["active_ids"].clear()
        snapshot["masks"][0]["prompt"]["box"][0] = 100
        s.get_mask("m0000")[:] = False
        s.trace[0]["observation_before"]["target"] = "wrong"
        self.assertEqual(s.observe()["active_ids"], ["m0000"])
        self.assertEqual(s.observe()["masks"][0]["prompt"]["box"][0], 1.)
        self.assertEqual(s.get_mask("m0000").sum(), 25)
        self.assertEqual(s.trace[0]["observation_before"]["target"], "car")

    def test_existing_session_rejects_after_stop(self):
        s = demo_session()
        before = s.trace
        with self.assertRaises(ToolError):
            s.execute(action("locate"))
        self.assertEqual(before, s.trace)


class ArchiveCliTests(unittest.TestCase):
    def test_demo_archive_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "run"
            result = save_archive(demo_session(), root)
            self.assertEqual(result["steps"], 8)
            self.assertEqual(result["masks"], 3)
            self.assertEqual(result, verify_archive(root))
            protocol = json.loads((root / "protocol.json").read_text())
            self.assertFalse(protocol["gt_used"])
            self.assertFalse(protocol["policy_attached"])
            self.assertFalse(protocol["method_evaluated"])

    def test_empty_and_truncated_archive(self):
        for reason in ("script_exhausted", "execution_error"):
            with self.subTest(reason=reason), tempfile.TemporaryDirectory() as directory:
                s = session()
                s.finish(reason)
                result = save_archive(s, Path(directory) / "run")
                self.assertEqual(result["masks"], 0)
                self.assertEqual(result["termination_reason"], reason)

    def test_rejected_action_archive(self):
        s = initialized()
        with self.assertRaises(ToolError):
            s.execute(action("unknown"))
        s.finish("execution_error")
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(save_archive(s, Path(directory) / "run")["steps"], 2)

    def test_reject_open_or_existing_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "run"
            with self.assertRaises(ToolError):
                save_archive(initialized(), root)
            self.assertFalse(root.exists())
            save_archive(demo_session(), root)
            with self.assertRaises(ToolError):
                save_archive(demo_session(), root)

    def test_artifact_tampering_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "run"
            save_archive(demo_session(), root)
            (root / "trajectory.jsonl").write_text("{}\n")
            with self.assertRaises(ToolError):
                verify_archive(root)

    def test_pixel_union_audit_is_independent_of_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "run"
            save_archive(demo_session(), root)
            final = json.loads((root / "final_observation.json").read_text())
            final["output_pixels"] += 1
            write_json(root / "final_observation.json", final)
            events = [json.loads(line) for line in (root / "trajectory.jsonl").read_text().splitlines()]
            for event in events:
                for key in ("observation_before", "observation_after"):
                    event[key]["output_pixels"] += 1
            (root / "trajectory.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n")
            manifest = json.loads((root / "artifact_manifest.json").read_text())
            for row in manifest["files"]:
                path = root / row["path"]
                row.update(bytes=path.stat().st_size, sha256=sha(path))
            write_json(root / "artifact_manifest.json", manifest)
            with self.assertRaises(ToolError):
                verify_archive(root)

    def test_update_action_replayed_not_only_pixel_checked(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "run"
            save_archive(demo_session(), root)
            events = [json.loads(line) for line in (root / "trajectory.jsonl").read_text().splitlines()]
            events[6]["action"]["arguments"]["replace"][0]["old_id"] = "m0001"
            (root / "trajectory.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n")
            manifest = json.loads((root / "artifact_manifest.json").read_text())
            for row in manifest["files"]:
                path = root / row["path"]
                row.update(bytes=path.stat().st_size, sha256=sha(path))
            write_json(root / "artifact_manifest.json", manifest)
            with self.assertRaisesRegex(ToolError, "replay mismatch"):
                verify_archive(root)

    def test_manifest_traversal_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "run"
            save_archive(demo_session(), root)
            manifest = json.loads((root / "artifact_manifest.json").read_text())
            manifest["files"][0]["path"] = "../outside"
            write_json(root / "artifact_manifest.json", manifest)
            with self.assertRaises(ToolError):
                verify_archive(root)

    def test_default_cli_is_plan_only(self):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            self.assertEqual(main([]), 0)
        self.assertEqual(json.loads(buffer.getvalue())["status"], "plan_only_no_models_no_data")

    def test_cli_execution_requires_explicit_switch(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(["run", "--config", "does_not_exist", "--output", "does_not_exist"])

    def test_example_actions_are_schema_valid_only(self):
        path = Path(__file__).resolve().parents[1] / "actions.example.jsonl"
        self.assertEqual(len(read_actions(path)), 8)

    def test_actions_after_stop_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "a.jsonl"
            path.write_text(json.dumps(action("stop")) + "\n" + json.dumps(action("locate")))
            with self.assertRaises(ToolError):
                read_actions(path)

    def test_real_cli_wiring_with_injected_fake_backends(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = np.zeros((8, 10, 3), np.uint8)
            Image.fromarray(image).save(root / "image.png")
            (root / "sam.pth").write_bytes(b"synthetic_not_weights")
            (root / "a.jsonl").write_text("\n".join(json.dumps(a) for a in [
                action("locate"), action("segment_box", box_id="b0000"),
                action("update_masks", add=["m0000"]), action("stop")]))
            write_json(root / "cache.json", dict(schema="skillsam_locator_cache_v1",
                       image_rgb_sha256=image_digest(image), image_shape=[8, 10], target="car",
                       boxes=[[1, 1, 6, 6]], scores=[.9]))
            write_json(root / "config.json", dict(query_id="invented", target="car", image="image.png",
                       actions="a.jsonl", sam=dict(checkpoint="sam.pth", model_type="vit_b", device="cpu"),
                       locator=dict(kind="cache", path="cache.json")))
            config = root / "config.json"
            with patch("skillsam_tools.cli.SamBackend", return_value=FakePredictor()), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["run", "--execute", "--config", str(config),
                                       "--output", str(root / "out")]), 0)
            self.assertEqual(verify_archive(root / "out")["steps"], 4)
            self.assertTrue((root / "out" / "input_provenance.json").is_file())
            with self.assertRaises(ToolError):
                prepare(config, root / "out")


if __name__ == "__main__":
    unittest.main()

"""Write-once trajectory archives with independently checkable pixel unions."""
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import platform

import numpy as np
from PIL import Image

from .backends import image_digest
from .contracts import Action, require


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=True, indent=2, allow_nan=False) + "\n",
                          encoding="utf-8")


def save_archive(session, output):
    require(session.closed, "Close or explicitly truncate the session before archiving")
    output = Path(output).resolve()
    require(not output.exists(), "Output exists; refusing to overwrite")
    output.mkdir(parents=True)
    (output / "masks").mkdir()
    (output / "source_code").mkdir()
    Image.fromarray(session.image).save(output / "image.png")
    for mid, version in session._masks.items():
        np.savez_compressed(output / f"masks/{mid}.npz",
                            bits=np.packbits(version.mask.reshape(-1)),
                            image_shape=np.asarray(session.shape, dtype=np.int64),
                            low_res_logits=version.low_res_logits)
    Image.fromarray(session.current_mask().astype(np.uint8) * 255).save(output / "final_mask.png")
    with (output / "trajectory.jsonl").open("w", encoding="utf-8") as handle:
        for row in session.trace:
            handle.write(json.dumps(row, ensure_ascii=True, allow_nan=False) + "\n")
    sources = {}
    for source in sorted(Path(__file__).parent.glob("*.py")):
        target = output / "source_code" / source.name
        target.write_bytes(source.read_bytes())
        sources[source.name] = sha(target)
    write_json(output / "final_observation.json", session.observe())
    if hasattr(session, "input_provenance"):
        write_json(output / "input_provenance.json", session.input_provenance)
    write_json(output / "protocol.json", dict(
        schema="skillsam_tool_trajectory_v1", created_utc=datetime.now(timezone.utc).isoformat(),
        query_id=session.query_id, target=session.target, image_rgb_sha256=session.image_sha256,
        image_shape=list(session.shape), termination_reason=session.termination_reason,
        budgets=asdict(session.budgets), counts=session.counts, source_sha256=sources,
        locator=getattr(session.locator, "info", {"kind": "injected"}),
        sam=getattr(session.predictor, "info", {"kind": "injected"}),
        gt_used=False, rewards_attached=False, policy_attached=False, trainer_attached=False,
        method_evaluated=False, timing_scope="unsynchronized_tool_wall_time_not_end_to_end_benchmark",
        runtime=dict(python=platform.python_version(), numpy=np.__version__)))
    files = [dict(path=p.relative_to(output).as_posix(), bytes=p.stat().st_size, sha256=sha(p))
             for p in sorted(output.rglob("*")) if p.is_file()]
    write_json(output / "artifact_manifest.json", dict(schema="skillsam_artifacts_v1", files=files))
    return verify_archive(output)


def verify_archive(output):
    root = Path(output).resolve()
    manifest = json.loads((root / "artifact_manifest.json").read_text(encoding="utf-8"))
    require(manifest["schema"] == "skillsam_artifacts_v1", "Unknown artifact manifest")
    paths = []
    for row in manifest["files"]:
        relative = Path(row["path"])
        path = (root / relative).resolve()
        require(not relative.is_absolute() and path.is_relative_to(root) and path != root,
                "Unsafe artifact path")
        require(path.is_file() and path.stat().st_size == row["bytes"] and sha(path) == row["sha256"],
                f"Artifact mismatch: {row['path']}")
        paths.append(relative.as_posix())
    require(len(set(paths)) == len(paths), "Duplicate artifact path")
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*")
              if p.is_file() and p != root / "artifact_manifest.json"}
    require(set(paths) == actual, "Missing or unlisted artifacts")
    protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    require(protocol["schema"] == "skillsam_tool_trajectory_v1" and protocol["gt_used"] is False,
            "Invalid trajectory protocol")
    for name, digest in protocol["source_sha256"].items():
        require(Path(name).name == name and sha(root / "source_code" / name) == digest,
                "Source snapshot mismatch")
    image = np.array(Image.open(root / "image.png").convert("RGB"))
    shape = tuple(protocol["image_shape"])
    require(image.shape[:2] == shape and image_digest(image) == protocol["image_rgb_sha256"],
            "Archived image mismatch")
    masks = {}
    mask_paths = list((root / "masks").glob("*.npz"))
    require(all(p.stem.startswith("m") and p.stem[1:].isdigit() for p in mask_paths), "Invalid mask filename")
    for path in sorted(mask_paths, key=lambda p: int(p.stem[1:])):
        with np.load(path, allow_pickle=False) as blob:
            require(set(blob.files) == {"bits", "image_shape", "low_res_logits"}, "Unexpected mask fields")
            require(tuple(blob["image_shape"]) == shape and blob["bits"].dtype == np.uint8 and
                    blob["bits"].shape == ((shape[0] * shape[1] + 7) // 8,), "Invalid packed mask")
            low = blob["low_res_logits"]
            require(low.shape == (1, 256, 256) and low.dtype == np.float32 and np.isfinite(low).all(),
                    "Invalid archived refinement logits")
            masks[path.stem] = np.unpackbits(blob["bits"], count=shape[0] * shape[1]).reshape(shape).astype(bool)

    def check_observation(observation):
        require(observation["image"]["rgb_sha256"] == protocol["image_rgb_sha256"], "Observation image mismatch")
        visible = [m["id"] for m in observation["masks"]]
        active = observation["active_ids"]
        require(len(visible) == len(set(visible)) and len(active) == len(set(active)) and
                set(active) <= set(visible) <= set(masks), "Invalid visible/active mask IDs")
        for record in observation["masks"]:
            m = masks[record["id"]]
            require(record["artifact"] == f"masks/{record['id']}.npz" and
                    record["pixels"] == int(m.sum()) and record["active"] == (record["id"] in active) and
                    record["mask_sha256"] == hashlib.sha256(m.tobytes()).hexdigest(), "Mask metadata mismatch")
        union = np.zeros(shape, bool)
        for mid in active:
            union |= masks[mid]
        require(observation["output_pixels"] == int(union.sum()) and
                observation["output_sha256"] == hashlib.sha256(union.tobytes()).hexdigest(),
                "Output is not the union of active masks")
        return visible, union

    events = [json.loads(line) for line in (root / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()]
    known, last = [], None
    for index, event in enumerate(events, 1):
        before, after = event["observation_before"], event["observation_after"]
        require(event["step"] == index and before["step"] == index - 1 and after["step"] == index,
                "Non-contiguous trajectory")
        if last is not None:
            require(before == last, "Observation chain mismatch")
        visible_before, _ = check_observation(before)
        visible_after, _ = check_observation(after)
        require(visible_before == known, "Future mask leaked into an earlier observation")
        additions = [mid for mid in visible_after if mid not in known]
        action = event["action"]
        if action is not None:
            Action.parse(action)
        creates = event["status"] == "ok" and action["tool"] in (
            "segment_box", "segment_point", "segment_box_point", "refine")
        expected = [event["result"]["mask_id"]] if creates else []
        require(visible_after == known + expected and additions == expected, "Mask creation mismatch")
        if event["status"] != "ok" or action["tool"] != "update_masks":
            require(before["active_ids"] == after["active_ids"], "Unexpected active-set mutation")
        else:
            arguments = action["arguments"]
            replacements = arguments.get("replace", [])
            deleted = arguments.get("remove", []) + [p["old_id"] for p in replacements]
            inserted = arguments.get("add", []) + [p["new_id"] for p in replacements]
            require(len(set(deleted)) == len(deleted) and len(set(inserted)) == len(inserted) and
                    not set(deleted) & set(inserted) and set(deleted) <= set(before["active_ids"]) and
                    not set(inserted) & set(before["active_ids"]) and set(inserted) <= set(visible_before),
                    "Invalid archived mask update")
            expected_active = [mid for mid in before["active_ids"] if mid not in deleted] + inserted
            require(after["active_ids"] == expected_active, "Action/active-set replay mismatch")
        known, last = visible_after, after
    final = json.loads((root / "final_observation.json").read_text(encoding="utf-8"))
    require([m["id"] for m in final["masks"]] == known == list(masks), "Unrecorded masks")
    if last is not None:
        adjusted = dict(last, termination_reason=final["termination_reason"], available_tools=[])
        require(final == adjusted, "Final observation changed beyond external termination")
    require(final["termination_reason"] == protocol["termination_reason"] and
            final["counts"] == protocol["counts"], "Final protocol mismatch")
    _, union = check_observation(final)
    require(np.array_equal(np.array(Image.open(root / "final_mask.png")), union.astype(np.uint8) * 255),
            "Final PNG mismatch")
    return dict(status="verified_tool_archive_not_method_evaluation", steps=len(events),
                masks=len(masks), files=len(paths), termination_reason=final["termination_reason"])

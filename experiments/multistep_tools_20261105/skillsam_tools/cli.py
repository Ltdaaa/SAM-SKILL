"""Safe-by-default entry point: no models load without run --execute."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .archive import save_archive, sha, verify_archive
from .backends import CachedLocator, OwlViTLocator, SamBackend
from .contracts import Action, Budgets, TOOL_FIELDS, ToolError, keys, require
from .session import ToolSession
from .schema import tool_schema


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_actions(path):
    actions = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    require(bool(actions), "Empty action script")
    for index, value in enumerate(actions):
        action = Action.parse(value)
        require(action.tool != "stop" or index == len(actions) - 1, "Actions after stop are not allowed")
    return actions


def prepare(config_path, output):
    """Check files and script before loading models; does not perform inference."""
    config_path = Path(config_path).resolve()
    config = read_json(config_path)
    keys(config, ("query_id", "target", "image", "actions", "sam", "locator"), ("budgets",))
    require(not Path(output).exists(), "Output exists; refusing to load models")

    def local_path(value):
        require(type(value) is str and bool(value), "Expected a local path")
        return (config_path.parent / value).resolve()

    image_path, actions_path = local_path(config["image"]), local_path(config["actions"])
    image = np.array(Image.open(image_path).convert("RGB"))
    budgets = Budgets(**config.get("budgets", {}))
    actions = read_actions(actions_path)
    require(len(actions) <= budgets.max_steps, "Script exceeds step budget")
    sam = config["sam"]
    keys(sam, ("checkpoint", "model_type", "device"))
    checkpoint = local_path(sam["checkpoint"])
    require(checkpoint.is_file() and sam["model_type"] in ("vit_b", "vit_l", "vit_h") and
            type(sam["device"]) is str and bool(sam["device"]), "Invalid SAM configuration")
    locator = config["locator"]
    require(type(locator) is dict and locator.get("kind") in ("cache", "owlvit"), "Unknown locator backend")
    if locator["kind"] == "cache":
        keys(locator, ("kind", "path"))
        cache = CachedLocator(read_json(local_path(locator["path"])))
        cache.locate(image, config["target"])
        locator_factory = lambda: cache
    else:
        keys(locator, ("kind", "model_dir", "device"), ("threshold", "nms_iou"))
        model_dir = local_path(locator["model_dir"])
        require(model_dir.is_dir(), "Local detector directory missing")
        locator_factory = lambda: OwlViTLocator(model_dir, locator["device"],
                                                locator.get("threshold", .05), locator.get("nms_iou", .75))
    # Validate task/image/budgets without constructing any GPU backend.
    ToolSession(image, config["target"], None, None, config["query_id"], budgets)
    provenance = dict(config_sha256=sha(config_path), actions_sha256=sha(actions_path),
                      input_image_file_sha256=sha(image_path), config=config)
    return config, image, budgets, actions, checkpoint, locator_factory, provenance


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("plan")
    sub.add_parser("schema", help="Print tool parameter JSON Schemas without loading models")
    demo = sub.add_parser("demo", help="Synthetic data and fake backends only")
    demo.add_argument("--output", type=Path, required=True)
    verify = sub.add_parser("verify")
    verify.add_argument("archive", type=Path)
    validate = sub.add_parser("validate-actions", help="JSON shape only; not state/coordinate validation")
    validate.add_argument("actions", type=Path)
    run = sub.add_parser("run")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if args.command in (None, "plan"):
        result = dict(status="plan_only_no_models_no_data", tools=list(TOOL_FIELDS),
                      budgets=vars(Budgets()), policy_attached=False, trainer_attached=False)
    elif args.command == "schema":
        result = tool_schema()
    elif args.command == "demo":
        from .synthetic import demo_session
        result = save_archive(demo_session(), args.output)
    elif args.command == "verify":
        result = verify_archive(args.archive)
    elif args.command == "validate-actions":
        result = dict(status="json_schema_checked_not_execution", actions=len(read_actions(args.actions)))
    else:
        if not args.execute:
            parser.error("Real model loading requires explicit --execute; no models loaded")
        config, image, budgets, actions, checkpoint, factory, provenance = prepare(args.config, args.output)
        locator = factory()
        predictor = SamBackend(checkpoint, config["sam"]["model_type"], config["sam"]["device"])
        session = ToolSession(image, config["target"], predictor, locator, config["query_id"], budgets)
        session.input_provenance = provenance
        failed = False
        for action in actions:
            try:
                session.execute(action)
            except ToolError:
                failed = True
                session.finish("execution_error")
                break
            if session.closed:
                break
        session.finish("script_exhausted")
        result = save_archive(session, args.output)
        print(json.dumps(result, allow_nan=False))
        return 1 if failed else (0 if session.termination_reason == "policy_stop" else 2)
    print(json.dumps(result, allow_nan=False))
    return 0

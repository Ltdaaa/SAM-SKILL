from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _load_jsonl(path: Path, max_samples: int = 0) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if max_samples > 0 and len(rows) >= max_samples:
                break
    return rows


def _resolve_model_path(model_path: str | None) -> str:
    if model_path:
        return model_path
    from instruction_focus_sam.local_models import LocalModelRegistry

    registry = LocalModelRegistry.load(PROJECT_ROOT / "configs" / "local_models.json")
    return str(registry.require("qwen2_5_7b_instruct").resolve(PROJECT_ROOT))


def _build_dataset(tokenizer, rows: list[dict[str, Any]], max_length: int):
    import torch
    from torch.utils.data import Dataset

    class _SftDataset(Dataset):
        def __init__(self, tokenizer, rows: list[dict[str, Any]], max_length: int) -> None:
            self.tokenizer = tokenizer
            self.rows = rows
            self.max_length = max_length

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, index: int) -> dict[str, Any]:
            row = self.rows[index]
            messages = list(row["messages"])
            prompt_text = self.tokenizer.apply_chat_template(messages[:2], tokenize=False, add_generation_prompt=True)
            full_text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            prompt_tokens = self.tokenizer(prompt_text, truncation=True, max_length=self.max_length, add_special_tokens=False)
            full_tokens = self.tokenizer(full_text, truncation=True, max_length=self.max_length, add_special_tokens=False)
            input_ids = full_tokens["input_ids"]
            attention_mask = full_tokens["attention_mask"]
            labels = list(input_ids)
            prompt_len = min(len(prompt_tokens["input_ids"]), len(labels))
            for token_index in range(prompt_len):
                labels[token_index] = -100
            if not any(token != -100 for token in labels):
                raise ValueError(
                    f"all assistant labels were truncated for state_id={row.get('state_id', '')}; "
                    f"increase --max-length or shorten the prompt payload"
                )
            return {
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long),
                "pad_token_id": int(self.tokenizer.pad_token_id or 0),
            }

    return _SftDataset(tokenizer, rows, max_length)


def _collate(features):
    import torch

    max_len = max(int(item["input_ids"].shape[0]) for item in features)
    pad_token_id = int(features[0].get("pad_token_id", 0))
    input_ids = []
    attention_mask = []
    labels = []
    for item in features:
        pad_len = max_len - int(item["input_ids"].shape[0])
        input_ids.append(torch.nn.functional.pad(item["input_ids"], (0, pad_len), value=pad_token_id))
        attention_mask.append(torch.nn.functional.pad(item["attention_mask"], (0, pad_len), value=0))
        labels.append(torch.nn.functional.pad(item["labels"], (0, pad_len), value=-100))
    return {
        "input_ids": torch.stack(input_ids),
        "attention_mask": torch.stack(attention_mask),
        "labels": torch.stack(labels),
    }


def _save_checkpoint(
    *,
    model,
    optimizer,
    checkpoint_dir: Path,
    epoch_index: int,
    completed_steps_in_epoch: int,
    train_steps: int,
    metrics: dict[str, Any],
    device: str,
) -> None:
    import torch
    from instruction_focus_sam.training_resume import ResumeState, save_resume_state

    adapter_dir = checkpoint_dir / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(adapter_dir)
    cuda_rng_state = None
    if device.startswith("cuda") and torch.cuda.is_available():
        cuda_rng_state = torch.cuda.get_rng_state()
    save_resume_state(
        checkpoint_dir / "resume_state.pt",
        ResumeState(
            epoch_index=epoch_index,
            completed_steps_in_epoch=completed_steps_in_epoch,
            train_steps=train_steps,
            metrics=metrics,
            optimizer_state=optimizer.state_dict(),
            cpu_rng_state=torch.get_rng_state(),
            cuda_rng_state=cuda_rng_state,
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, default=PROJECT_ROOT / "outputs" / "qwen_two_round_sft_dataset")
    parser.add_argument("--train-file", type=Path, default=None)
    parser.add_argument("--val-file", type=Path, default=None)
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "outputs" / "qwen_two_round_lora")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--save-name", default="adapter")
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-val-samples", type=int, default=0)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--checkpoint-every", type=int, default=0)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--resume-checkpoint-dir", type=Path, default=None)
    parser.add_argument("--resume-adapter-dir", type=Path, default=None)
    parser.add_argument("--resume-epoch-index", type=int, default=-1)
    parser.add_argument("--resume-step-in-epoch", type=int, default=-1)
    args = parser.parse_args()

    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from torch.optim import AdamW
    from torch.utils.data import DataLoader
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from instruction_focus_sam.training_resume import (
        build_adapter_only_resume_state,
        build_epoch_batches,
        load_resume_state,
        trim_completed_batches,
    )

    model_path = _resolve_model_path(args.model_path)
    train_file = args.train_file or (args.dataset_dir / "train.jsonl")
    val_file = args.val_file or (args.dataset_dir / "val.jsonl")
    train_rows = _load_jsonl(train_file, max_samples=args.max_train_samples)
    val_rows = _load_jsonl(val_file, max_samples=args.max_val_samples)
    if not train_rows:
        raise SystemExit(f"no training rows found in {train_file}")

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    torch.manual_seed(int(args.seed))
    if args.device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.seed))

    dtype = torch.bfloat16 if args.device.startswith("cuda") and torch.cuda.is_available() else torch.float32
    base_model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=True,
        dtype=dtype,
    )
    base_model.config.use_cache = False
    if hasattr(base_model, "gradient_checkpointing_enable"):
        base_model.gradient_checkpointing_enable()
    if hasattr(base_model, "enable_input_require_grads"):
        base_model.enable_input_require_grads()
    peft_config = LoraConfig(
        r=int(args.lora_r),
        lora_alpha=int(args.lora_alpha),
        lora_dropout=float(args.lora_dropout),
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    resume_checkpoint_dir = args.resume_checkpoint_dir
    resume_adapter_dir = args.resume_adapter_dir
    resume_state = None
    if resume_checkpoint_dir is not None:
        state_path = resume_checkpoint_dir / "resume_state.pt"
        adapter_dir = resume_checkpoint_dir / "adapter"
        if state_path.exists() and adapter_dir.exists():
            resume_state = load_resume_state(state_path)
            model = PeftModel.from_pretrained(base_model, adapter_dir, is_trainable=True)
        else:
            raise SystemExit(f"resume checkpoint not found in {resume_checkpoint_dir}")
    elif resume_adapter_dir is not None:
        if int(args.resume_epoch_index) < 0 or int(args.resume_step_in_epoch) < 0:
            raise SystemExit("--resume-adapter-dir requires --resume-epoch-index and --resume-step-in-epoch")
        model = PeftModel.from_pretrained(base_model, resume_adapter_dir, is_trainable=True)
        steps_per_epoch = max(len(train_rows), 1)
        resume_state = build_adapter_only_resume_state(
            epoch_index=int(args.resume_epoch_index),
            completed_steps_in_epoch=int(args.resume_step_in_epoch),
            steps_per_epoch=steps_per_epoch,
        )
    else:
        model = get_peft_model(base_model, peft_config)
    model.to(args.device)

    train_dataset = _build_dataset(tokenizer, train_rows, args.max_length)
    val_dataset = _build_dataset(tokenizer, val_rows, args.max_length) if val_rows else None
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=_collate) if val_dataset else None

    optimizer = AdamW(model.parameters(), lr=float(args.learning_rate))
    if resume_state is not None and resume_checkpoint_dir is not None:
        optimizer.load_state_dict(resume_state.optimizer_state)
        torch.set_rng_state(resume_state.cpu_rng_state)
        if args.device.startswith("cuda") and torch.cuda.is_available() and resume_state.cuda_rng_state is not None:
            torch.cuda.set_rng_state(resume_state.cuda_rng_state)
    scaler_enabled = dtype in {torch.float16, torch.bfloat16} and args.device.startswith("cuda")
    metrics: dict[str, Any] = (
        resume_state.metrics
        if resume_state is not None
        else {"train_steps": 0, "train_losses": [], "val_losses": []}
    )
    checkpoint_dir = args.checkpoint_dir or (args.out_dir / f"{args.save_name}_resume")
    start_epoch = int(resume_state.epoch_index) if resume_state is not None else 0
    resume_steps_in_epoch = int(resume_state.completed_steps_in_epoch) if resume_state is not None else 0
    model.train()
    for epoch in range(start_epoch, int(args.epochs)):
        epoch_batches = build_epoch_batches(
            len(train_dataset),
            int(args.batch_size),
            seed=int(args.seed),
            epoch_index=epoch,
        )
        active_batches = trim_completed_batches(
            epoch_batches,
            resume_steps_in_epoch if epoch == start_epoch else 0,
        )
        train_loader = DataLoader(train_dataset, batch_sampler=active_batches, collate_fn=_collate)
        optimizer.zero_grad(set_to_none=True)
        start_step_index = (resume_steps_in_epoch if epoch == start_epoch else 0) + 1
        for step_index, batch in enumerate(train_loader, start=start_step_index):
            batch = {key: value.to(args.device) for key, value in batch.items()}
            with torch.autocast(device_type="cuda", dtype=dtype, enabled=scaler_enabled):
                outputs = model(**batch)
                loss = outputs.loss / max(int(args.gradient_accumulation), 1)
            loss.backward()
            if step_index % int(args.gradient_accumulation) == 0:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            metrics["train_steps"] += 1
            metrics["train_losses"].append(float(loss.detach().cpu()) * max(int(args.gradient_accumulation), 1))
            if args.log_every > 0 and step_index % int(args.log_every) == 0:
                print(
                    json.dumps(
                        {
                            "epoch": epoch + 1,
                            "step": step_index,
                            "loss": metrics["train_losses"][-1],
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
            if args.checkpoint_every > 0 and step_index % int(args.checkpoint_every) == 0:
                _save_checkpoint(
                    model=model,
                    optimizer=optimizer,
                    checkpoint_dir=checkpoint_dir,
                    epoch_index=epoch,
                    completed_steps_in_epoch=step_index,
                    train_steps=int(metrics["train_steps"]),
                    metrics=metrics,
                    device=args.device,
                )
        if val_loader is not None:
            model.eval()
            val_losses: list[float] = []
            with torch.no_grad():
                for batch in val_loader:
                    batch = {key: value.to(args.device) for key, value in batch.items()}
                    outputs = model(**batch)
                    val_losses.append(float(outputs.loss.detach().cpu()))
            metrics["val_losses"].append(float(sum(val_losses) / max(len(val_losses), 1)))
            model.train()
        _save_checkpoint(
            model=model,
            optimizer=optimizer,
            checkpoint_dir=checkpoint_dir,
            epoch_index=epoch + 1,
            completed_steps_in_epoch=0,
            train_steps=int(metrics["train_steps"]),
            metrics=metrics,
            device=args.device,
        )
        resume_steps_in_epoch = 0

    out_dir = args.out_dir / args.save_name
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    (out_dir / "training_summary.json").write_text(
        json.dumps(
            {
                **metrics,
                "model_path": model_path,
                "train_rows": len(train_rows),
                "val_rows": len(val_rows),
                "device": args.device,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"saved_adapter_dir": str(out_dir), "train_rows": len(train_rows), "val_rows": len(val_rows)}, ensure_ascii=False))


if __name__ == "__main__":
    main()

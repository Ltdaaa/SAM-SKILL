"""LoRA-train Qwen-VL to compare executed R2 segmentation candidates."""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import numpy as np
from PIL import Image

from eval_qwen_hierarchical_r2 import GROUPS, render_panel
from eval_owlvit_qwen_round2_voc import load_domain_image_and_target


def pair_board(image, r1, left, right):
    board = Image.new("RGB", (896, 448), (20, 20, 20))
    board.paste(render_panel(image, r1, left, "A"), (0, 0))
    board.paste(render_panel(image, r1, right, "B"), (448, 0))
    return board


def prompt_messages(board, instruction):
    return [{"role": "user", "content": [
        {"type": "image", "image": board},
        {"type": "text", "text": (
            f"Target instruction: {instruction}\n"
            "Panels A and B are segmentation masks for the same image. Cyan is foreground, green is added "
            "versus Round 1, and red is removed. Select the mask that more accurately segments exactly the "
            "instructed target, considering completeness and background leakage. Reply exactly CHOICE=A or CHOICE=B."
        )},
    ]}]


class PairCollator:
    def __init__(self, processor): self.processor = processor
    def __call__(self, records):
        prompts, full, images = [], [], []
        for record in records:
            messages = prompt_messages(record["board"], record["instruction"])
            prompts.append(self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
            full.append(self.processor.apply_chat_template(
                messages + [{"role": "assistant", "content": record["target"]}],
                tokenize=False, add_generation_prompt=False))
            images.append(record["board"])
        prompt_inputs = self.processor(text=prompts, images=images, padding=True, return_tensors="pt")
        inputs = self.processor(text=full, images=images, padding=True, return_tensors="pt")
        labels = inputs["input_ids"].clone()
        for index, length in enumerate(prompt_inputs["attention_mask"].sum(1).tolist()):
            labels[index, :int(length)] = -100
        labels[inputs["attention_mask"] == 0] = -100
        inputs["labels"] = labels
        return dict(inputs)


def load_image(row, state):
    image, _, _ = load_domain_image_and_target({
        "image_id": row["image_id"], "image_path": state["image_path"],
        "gt_mask_path": state["gt_mask_path"], "target_class": state["target_class"],
    }, "voc")
    return image


def masks_for_row(spatial, row_index, candidate_count):
    return [(spatial[row_index, index, 5] > 127) for index in range(candidate_count)]


def build_records(rows, indices, spatial, states, seed):
    rng = random.Random(seed); records = []
    for row_index in indices:
        row = rows[row_index]; state = states[row["image_id"]]
        image = load_image(row, state); masks = masks_for_row(spatial, row_index, len(row["candidates"]))
        r1 = masks[0]
        ious = np.asarray([candidate["iou"] for candidate in row["candidates"]])
        best = int(np.argmax(ious))
        ordered = np.argsort(-ious)
        competitors = [0]
        competitors.extend(int(index) for index in ordered if index != best and abs(ious[best] - ious[index]) >= .002)
        for competitor in competitors[:2]:
            if competitor == best: continue
            pair = [best, competitor]; rng.shuffle(pair)
            target = "CHOICE=A" if pair[0] == best else "CHOICE=B"
            records.append({"board": pair_board(image, r1, masks[pair[0]], masks[pair[1]]),
                            "instruction": state["instruction"], "target": target})
    return records


def build_model(args):
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True,
                                               min_pixels=224*224, max_pixels=448*896)
    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_path, device_map=args.device, trust_remote_code=True,
        dtype=torch.bfloat16, attn_implementation="sdpa")
    base.config.use_cache = False
    model = get_peft_model(base, LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=8, lora_alpha=16, lora_dropout=.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    model.enable_input_require_grads(); model.gradient_checkpointing_enable()
    return model, processor


def compare(model, processor, board, instruction, device):
    import torch
    messages = prompt_messages(board, instruction)
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[board], padding=True, return_tensors="pt")
    inputs = {key: value.to(device) if hasattr(value, "to") else value for key, value in inputs.items()}
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=8, do_sample=False, use_cache=True)
    response = processor.batch_decode(output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    match = re.search(r"CHOICE\s*=\s*([AB])", response.upper())
    return None if not match else ord(match.group(1)) - 65


def evaluate(model, processor, rows, indices, spatial, states, device, seed):
    rng = random.Random(seed); results = []
    shortlist_names = {name for group in GROUPS for name in group}
    for number, row_index in enumerate(indices, 1):
        row = rows[row_index]; state = states[row["image_id"]]; image = load_image(row, state)
        masks = masks_for_row(spatial, row_index, len(row["candidates"])); r1 = masks[0]
        choices = [0] + [index for index, candidate in enumerate(row["candidates"])
                         if candidate["name"] in shortlist_names]
        rng.shuffle(choices); winner = choices[0]; failures = 0
        for challenger in choices[1:]:
            decision = compare(model, processor, pair_board(image, r1, masks[winner], masks[challenger]),
                               state["instruction"], device)
            if decision is None: failures += 1
            elif decision == 1: winner = challenger
        results.append({"image_id": row["image_id"], "winner": row["candidates"][winner]["name"],
                        "r1_iou": row["r1_iou"], "r2_iou": row["candidates"][winner]["iou"],
                        "parse_failures": failures})
        print(f"eval {number}/{len(indices)} winner={results[-1]['winner']}", flush=True)
    delta = np.asarray([x["r2_iou"] - x["r1_iou"] for x in results])
    return {"n": len(results), "r1_iou": float(np.mean([x["r1_iou"] for x in results])),
            "r2_iou": float(np.mean([x["r2_iou"] for x in results])), "delta_iou": float(delta.mean()),
            "improved_rate": float(np.mean(delta > 1e-9)), "degraded_rate": float(np.mean(delta < -1e-9)),
            "parse_failures": int(sum(x["parse_failures"] for x in results))}, results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=Path, required=True); parser.add_argument("--spatial", type=Path, required=True)
    parser.add_argument("--states", type=Path, required=True); parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, default=Path("models/Qwen2.5-VL-7B-Instruct"))
    parser.add_argument("--device", default="cuda:0"); parser.add_argument("--max-samples", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=1); parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5); parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(); args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in args.rows.read_text(encoding="utf-8").splitlines()][:args.max_samples]
    spatial = np.load(args.spatial)["spatial"][:len(rows)]
    raw_states = json.loads(args.states.read_text(encoding="utf-8"))
    states = {x["image_id"]: x for x in raw_states if x["method"] == "owlvit_top1_box"}
    indices = list(range(len(rows))); random.Random(args.seed).shuffle(indices)
    train_end, val_end = int(.8*len(indices)), int(.9*len(indices))
    train_indices, val_indices, test_indices = indices[:train_end], indices[train_end:val_end], indices[val_end:]
    records = build_records(rows, train_indices, spatial, states, args.seed)
    import torch
    from torch.utils.data import DataLoader
    model, processor = build_model(args); collator = PairCollator(processor)
    loader = DataLoader(records, batch_size=1, shuffle=True, collate_fn=collator, num_workers=0)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=.01); model.train(); optimizer.zero_grad()
    losses=[]; step=0
    for epoch in range(args.epochs):
        for batch_index, batch in enumerate(loader, 1):
            batch={k:v.to(args.device) if hasattr(v,"to") else v for k,v in batch.items()}
            loss=model(**batch,use_cache=False).loss/args.grad_accum; loss.backward(); losses.append(float(loss)*args.grad_accum)
            if batch_index % args.grad_accum == 0 or batch_index == len(loader):
                torch.nn.utils.clip_grad_norm_(params,1.0); optimizer.step(); optimizer.zero_grad(); step+=1
            if batch_index % 25 == 0: print(f"train {batch_index}/{len(loader)} loss={np.mean(losses[-25:]):.4f}",flush=True)
    model.save_pretrained(str(args.output_dir/"lora")); model.eval(); model.config.use_cache=True
    val, val_rows = evaluate(model,processor,rows,val_indices,spatial,states,args.device,args.seed+1)
    test, test_rows = evaluate(model,processor,rows,test_indices,spatial,states,args.device,args.seed+2)
    summary={"split":{"train":len(train_indices),"val":len(val_indices),"test":len(test_indices)},
             "pairs":len(records),"mean_loss":float(np.mean(losses)),"val":val,"test":test}
    (args.output_dir/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    (args.output_dir/"rows.json").write_text(json.dumps({"val":val_rows,"test":test_rows},indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2),flush=True)


if __name__ == "__main__": main()

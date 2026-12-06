#!/usr/bin/env python3
"""
Phase 1 学習スクリプト (RTX 5080 BF16 最適化 / 時間制限 & 異常終了フック付き)
"""

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List

import torch
import yaml
from torch.optim import AdamW
from tqdm import tqdm

from src.model import CoconutLatentWrapper


def load_jsonl(path: str, limit: int) -> List[Dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
            if len(rows) >= limit:
                break
    return rows


def format_target(sample: Dict, mode: str, replace_ratio: float) -> str:
    """カリキュラム比率に応じて言語CoTを先頭から削り、残りのCoT＋最終回答を返す"""
    steps = sample.get("cot_steps", [])
    ans = f"Answer: {sample['answer']}"
    if mode == "text_cot":
        return "\n".join(steps) + "\n" + ans

    keep_from = int(math.floor(len(steps) * replace_ratio))
    remaining = steps[keep_from:]
    if remaining:
        return "\n".join(remaining) + "\n" + ans
    return ans


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="src/config.yaml")
    parser.add_argument("--run_id", type=str, required=True)
    parser.add_argument("--mode", type=str, default=None, choices=["text_cot", "coconut"])
    parser.add_argument("--out_dir", type=str, default="checkpoints")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.mode is not None:
        cfg["latent"]["mode"] = args.mode

    tcfg = cfg["training"]
    random.seed(tcfg["seed"])
    torch.manual_seed(tcfg["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] run_id={args.run_id} mode={cfg['latent']['mode']} device={device}")

    model = CoconutLatentWrapper(cfg).to(device)
    tokenizer = model.tokenizer

    limit = cfg["data"]["max_train_samples_per_task"]
    train_data = load_jsonl(cfg["data"]["train_spatial"], limit) + load_jsonl(
        cfg["data"]["train_graph"], limit
    )
    random.shuffle(train_data)

    optimizer = AdamW(model.parameters(), lr=float(tcfg["lr"]), weight_decay=float(tcfg["weight_decay"]))
    grad_accum = int(tcfg["grad_accum_steps"])
    max_seconds = float(tcfg["max_minutes"]) * 60.0
    start_time = time.time()

    model.train()
    global_step = 0
    status = "SUCCESS"

    for epoch in range(int(tcfg["epochs"])):
        replace_ratio = min(1.0, (epoch + 1) / max(1, int(tcfg["curriculum_stages"])))
        random.shuffle(train_data)
        pbar = tqdm(train_data, desc=f"Epoch {epoch+1}/{tcfg['epochs']} (latent_ratio={replace_ratio:.2f})")

        optimizer.zero_grad()
        running_loss = 0.0

        for step_idx, sample in enumerate(pbar):
            if time.time() - start_time > max_seconds:
                print(f"[train] Time limit ({tcfg['max_minutes']} min) reached. Saving checkpoint...")
                status = "TIMEOUT_SAVED"
                break

            prompt_ids = tokenizer(sample["prompt"], return_tensors="pt").input_ids.to(device)
            target_text = format_target(sample, cfg["latent"]["mode"], replace_ratio) + tokenizer.eos_token
            target_ids = tokenizer(target_text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)

            if cfg["latent"]["mode"] == "text_cot":
                full_ids = torch.cat([prompt_ids, target_ids], dim=1)
                labels = full_ids.clone()
                labels[:, : prompt_ids.shape[1]] = -100
                out = model.backbone(input_ids=full_ids, labels=labels)
                loss = out.loss
            else:
                res = model.forward_coconut(prompt_ids, target_ids)
                loss = res["loss"]

            if torch.isnan(loss) or torch.isinf(loss):
                print("[train] NaN/Inf loss detected! Aborting run.")
                status = "NAN_ABORT"
                break

            (loss / grad_accum).backward()
            running_loss += loss.item()

            if (step_idx + 1) % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(tcfg["max_grad_norm"]))
                optimizer.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % int(tcfg["log_interval"]) == 0:
                    pbar.set_postfix({"loss": f"{running_loss / grad_accum:.4f}"})
                running_loss = 0.0

        if status != "SUCCESS":
            break

    save_dir = Path(args.out_dir) / args.run_id
    save_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "cfg": cfg, "status": status}, save_dir / "checkpoint.pt")
    with (save_dir / "meta.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "run_id": args.run_id,
                "status": status,
                "elapsed_sec": round(time.time() - start_time, 1),
                "global_step": global_step,
                "mode": cfg["latent"]["mode"],
            },
            f,
            indent=2,
        )
    print(f"[train] Finished ({status}) -> {save_dir}")


if __name__ == "__main__":
    main()

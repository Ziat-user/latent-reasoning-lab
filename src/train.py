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


def format_graph_anchor(sample: Dict, anchor_max_hops: int = 8) -> str:
    """深度インデックス付き周期的離散アンカー（プロンプトの[DEPTH:d]と現在ホップ数を厳密同期）"""
    path = sample.get("path_nodes", [])
    ans = f"Answer: {sample['answer']}"
    if len(path) < 2:
        return ans
    depth = len(path) - 1
    stride = max(1, (depth + anchor_max_hops - 1) // anchor_max_hops)
    anchors = [f"{i}:{path[i]}" for i in range(stride, depth + 1, stride)]
    if not anchors or not anchors[-1].startswith(f"{depth}:"):
        anchors.append(f"{depth}:{path[-1]}")
    return " ".join(anchors) + "\n" + ans


def format_target(
    sample: Dict,
    mode: str,
    replace_ratio: float,
    spatial_decimals: int = 3,
    hybrid_graph_anchor: bool = False,
    anchor_max_hops: int = 8,
) -> str:
    """カリキュラム比率に応じて言語CoTを先頭から削り、残りのCoT＋最終回答を返す"""
    steps = sample.get("cot_steps", [])
    if mode != "text_cot" and sample.get("task") == "graph" and hybrid_graph_anchor:
        return format_graph_anchor(sample, anchor_max_hops=anchor_max_hops)

    if mode != "text_cot" and sample.get("task") == "spatial" and "target_waypoints" in sample and spatial_decimals > 0:
        fmt = f"{{:.{spatial_decimals}f}}"
        wps = sample["target_waypoints"]
        ans = "Answer: " + " ".join(
            f"({fmt.format(w[0])}, {fmt.format(w[1])})" for w in wps
        )
        steps = [
            f"Step {i+1}: avoid nearby obstacles and move to ({fmt.format(w[0])}, {fmt.format(w[1])})"
            for i, w in enumerate(wps)
        ]
    else:
        ans = f"Answer: {sample['answer']}"

    if mode == "text_cot":
        return "\n".join(steps) + "\n" + ans

    keep_from = int(math.floor(len(steps) * replace_ratio))
    remaining = steps[keep_from:]
    if remaining:
        return "\n".join(remaining) + "\n" + ans
    return ans


def make_bucketed_batches(data: List[Dict], batch_size: int) -> List[List[Dict]]:
    """長さバケット化ミニバッチ生成（パディング無駄を削減しつつ毎エポック完全にシャッフル）"""
    shuffled = data[:]
    random.shuffle(shuffled)
    pool_size = batch_size * 16
    batches: List[List[Dict]] = []
    for i in range(0, len(shuffled), pool_size):
        pool = shuffled[i : i + pool_size]
        pool.sort(key=lambda s: len(s["prompt"]))
        for j in range(0, len(pool), batch_size):
            batches.append(pool[j : j + batch_size])
    random.shuffle(batches)
    return batches


def collate_batch(
    samples: List[Dict],
    tokenizer,
    mode: str,
    replace_ratio: float,
    device: torch.device,
    spatial_decimals: int = 3,
    hybrid_graph_anchor: bool = False,
    anchor_max_hops: int = 8,
):
    pad_id = tokenizer.pad_token_id
    prompt_seqs = [
        tokenizer(s["prompt"], add_special_tokens=True).input_ids for s in samples
    ]
    target_seqs = [
        tokenizer(
            format_target(
                s,
                mode,
                replace_ratio,
                spatial_decimals=spatial_decimals,
                hybrid_graph_anchor=hybrid_graph_anchor,
                anchor_max_hops=anchor_max_hops,
            ),
            add_special_tokens=False,
        ).input_ids
        + [tokenizer.eos_token_id]
        for s in samples
    ]

    max_p = max(len(p) for p in prompt_seqs)
    max_t = max(len(t) for t in target_seqs)
    bsz = len(samples)

    prompt_ids = torch.full((bsz, max_p), pad_id, dtype=torch.long)
    prompt_mask = torch.zeros((bsz, max_p), dtype=torch.long)
    for i, p in enumerate(prompt_seqs):
        prompt_ids[i, max_p - len(p) :] = torch.tensor(p, dtype=torch.long)
        prompt_mask[i, max_p - len(p) :] = 1

    target_ids = torch.full((bsz, max_t), pad_id, dtype=torch.long)
    target_mask = torch.zeros((bsz, max_t), dtype=torch.long)
    for i, t in enumerate(target_seqs):
        target_ids[i, : len(t)] = torch.tensor(t, dtype=torch.long)
        target_mask[i, : len(t)] = 1

    return (
        prompt_ids.to(device),
        prompt_mask.to(device),
        target_ids.to(device),
        target_mask.to(device),
    )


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

    batch_size = int(tcfg.get("batch_size", 4))
    grad_accum = int(tcfg["grad_accum_steps"])
    epochs = int(tcfg["epochs"])
    steps_per_epoch = math.ceil(len(train_data) / batch_size)
    total_opt_steps = max(1, math.ceil(steps_per_epoch / grad_accum) * epochs)
    warmup_steps = max(1, int(0.05 * total_opt_steps))

    optimizer = AdamW(model.parameters(), lr=float(tcfg["lr"]), weight_decay=float(tcfg["weight_decay"]))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    max_seconds = float(tcfg["max_minutes"]) * 60.0
    start_time = time.time()

    model.train()
    global_step = 0
    status = "SUCCESS"

    spatial_decimals = int(tcfg.get("spatial_decimals", 3))
    hybrid_graph_anchor = bool(tcfg.get("hybrid_graph_anchor", False))
    anchor_max_hops = int(tcfg.get("anchor_max_hops", 8))

    for epoch in range(epochs):
        replace_ratio = min(1.0, (epoch + 1) / max(1, int(tcfg["curriculum_stages"])))
        batches = make_bucketed_batches(train_data, batch_size)
        pbar = tqdm(batches, desc=f"Epoch {epoch+1}/{epochs} (latent_ratio={replace_ratio:.2f})")

        optimizer.zero_grad()
        running_loss = 0.0
        accum_count = 0

        for step_idx, batch_samples in enumerate(pbar):
            if time.time() - start_time > max_seconds:
                print(f"[train] Time limit ({tcfg['max_minutes']} min) reached. Saving checkpoint...")
                status = "TIMEOUT_SAVED"
                break

            prompt_ids, prompt_mask, target_ids, target_mask = collate_batch(
                batch_samples,
                tokenizer,
                cfg["latent"]["mode"],
                replace_ratio,
                device,
                spatial_decimals=spatial_decimals,
                hybrid_graph_anchor=hybrid_graph_anchor,
                anchor_max_hops=anchor_max_hops,
            )

            if cfg["latent"]["mode"] == "text_cot":
                full_ids = torch.cat([prompt_ids, target_ids], dim=1)
                full_mask = torch.cat([prompt_mask, target_mask], dim=1)
                target_labels = target_ids.masked_fill(target_mask == 0, -100)
                labels = torch.cat([torch.full_like(prompt_ids, -100), target_labels], dim=1)
                out = model.backbone(input_ids=full_ids, attention_mask=full_mask, labels=labels)
                loss = out.loss
            else:
                res = model.forward_coconut(
                    prompt_ids,
                    target_ids,
                    prompt_mask=prompt_mask,
                    target_mask=target_mask,
                    batch_samples=batch_samples,
                )
                loss = res["loss"]

            if torch.isnan(loss) or torch.isinf(loss):
                print("[train] NaN/Inf loss detected! Aborting run.")
                status = "NAN_ABORT"
                break

            (loss / grad_accum).backward()
            running_loss += loss.item()
            accum_count += 1

            is_last_batch = (step_idx + 1) == len(batches)
            if accum_count == grad_accum or is_last_batch:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(tcfg["max_grad_norm"]))
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % int(tcfg["log_interval"]) == 0:
                    pbar.set_postfix({
                        "loss": f"{running_loss / accum_count:.4f}",
                        "lr": f"{scheduler.get_last_lr()[0]:.1e}",
                    })
                running_loss = 0.0
                accum_count = 0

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

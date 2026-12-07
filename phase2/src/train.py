#!/usr/bin/env python3
"""
Phase 2 学習スクリプト (RTX 5080 BF16 / 位置・速度・加速度ロス / Collapse防止正則化)
"""

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F
import yaml
from torch.optim import AdamW
from tqdm import tqdm

from src.bridge_model import LatentBridgeModel


def load_jsonl(path: str, limit: int) -> List[Dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
            if len(rows) >= limit:
                break
    return rows


def compute_trajectory_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    w_pos: float,
    w_vel: float,
    w_acc: float,
) -> torch.Tensor:
    pos_loss = F.mse_loss(pred, target)
    pred_vel = pred[:, 1:, :] - pred[:, :-1, :]
    tgt_vel = target[:, 1:, :] - target[:, :-1, :]
    vel_loss = F.mse_loss(pred_vel, tgt_vel)

    pred_acc = pred_vel[:, 1:, :] - pred_vel[:, :-1, :]
    tgt_acc = tgt_vel[:, 1:, :] - tgt_vel[:, :-1, :]
    acc_loss = F.mse_loss(pred_acc, tgt_acc)
    return w_pos * pos_loss + w_vel * vel_loss + w_acc * acc_loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="src/config.yaml")
    parser.add_argument("--run_id", type=str, required=True)
    parser.add_argument(
        "--mode",
        type=str,
        default=None,
        choices=["text_bridge", "text_numeric_bridge", "latent_bridge", "mlp_direct"],
    )
    parser.add_argument("--epochs", type=int, default=None, help="config の training.epochs を上書き")
    parser.add_argument("--out_dir", type=str, default="checkpoints")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.mode is not None:
        cfg["bridge"]["mode"] = args.mode
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs

    tcfg = cfg["training"]
    random.seed(tcfg["seed"])
    torch.manual_seed(tcfg["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[p2-train] run_id={args.run_id} mode={cfg['bridge']['mode']} M={cfg['bridge']['num_latent_queries']} device={device}")

    model = LatentBridgeModel(cfg).to(device)
    data = load_jsonl(cfg["data"]["train_path"], int(cfg["data"]["max_train_samples"]))

    # バックボーンとブリッジ層で学習率を分離
    backbone_params = [p for n, p in model.named_parameters() if n.startswith("backbone.") and p.requires_grad]
    bridge_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.") and p.requires_grad]
    param_groups = [{"params": bridge_params, "lr": float(tcfg["lr"])}]
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": float(tcfg["backbone_lr"])})

    optimizer = AdamW(param_groups, weight_decay=float(tcfg["weight_decay"]))
    bsz = int(tcfg["batch_size"])
    epochs = int(tcfg["epochs"])
    num_batches_per_epoch = max(1, len(data) // bsz)
    total_steps = max(1, num_batches_per_epoch * epochs)
    warmup_steps = max(1, int(0.05 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    max_seconds = float(tcfg["max_minutes"]) * 60.0
    start_time = time.time()

    model.train()
    status = "SUCCESS"
    global_step = 0

    for epoch in range(epochs):
        random.shuffle(data)
        num_batches = max(1, len(data) // bsz)
        pbar = tqdm(range(num_batches), desc=f"Epoch {epoch+1}/{epochs}")

        for b_idx in pbar:
            if time.time() - start_time > max_seconds:
                print(f"[p2-train] Time limit ({tcfg['max_minutes']} min) reached.")
                status = "TIMEOUT_SAVED"
                break

            batch = data[b_idx * bsz : (b_idx + 1) * bsz]
            ref_traj = torch.tensor([x["ref_traj"] for x in batch], dtype=torch.float32, device=device)
            tgt_start = torch.tensor([x["target_start"] for x in batch], dtype=torch.float32, device=device)
            tgt_goal = torch.tensor([x["target_goal"] for x in batch], dtype=torch.float32, device=device)
            tgt_traj = torch.tensor([x["target_traj"] for x in batch], dtype=torch.float32, device=device)
            prompts = [x["cond_prompt"] for x in batch]
            captions = [x["nuance_caption"] for x in batch]

            optimizer.zero_grad()
            out = model(ref_traj, prompts, captions, tgt_start, tgt_goal, target_traj=tgt_traj)

            if out["flow_loss"] is not None:
                loss = out["flow_loss"]
            else:
                loss = compute_trajectory_loss(
                    out["pred_traj"],
                    tgt_traj,
                    float(tcfg["pos_loss_weight"]),
                    float(tcfg["vel_loss_weight"]),
                    float(tcfg["acc_loss_weight"]),
                )

            # Collapse 防止用のスケール不変コサイン多様性＋穏健な分散下限正則化
            var_w = float(tcfg.get("variance_reg_weight", 0.0))
            if var_w > 0.0 and out["bridge_latents"] is not None:
                bl = out["bridge_latents"].float()  # [B, M, D]
                B_cur, M_cur, _ = bl.shape
                u = F.normalize(bl, p=2, dim=-1)
                if B_cur > 1:
                    sim = torch.einsum("bmd,cmd->mbc", u, u)
                    eye = torch.eye(B_cur, device=device, dtype=torch.bool).unsqueeze(0)
                    cos_pen = F.relu(sim.masked_fill(eye, 0.0) - 0.45).sum() / float(M_cur * B_cur * (B_cur - 1))
                else:
                    cos_pen = torch.tensor(0.0, device=device)
                std = torch.sqrt(bl.var(dim=0, unbiased=False) + 1e-6)
                floor_pen = F.relu(0.08 - std).mean()
                loss = loss + var_w * (cos_pen + floor_pen)

            if torch.isnan(loss) or torch.isinf(loss):
                print("[p2-train] NaN/Inf loss detected! Aborting.")
                status = "NAN_ABORT"
                break

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(tcfg["max_grad_norm"]))
            optimizer.step()
            scheduler.step()
            global_step += 1

            if global_step % int(tcfg["log_interval"]) == 0:
                pbar.set_postfix({"loss": f"{loss.item():.5f}", "lr": f"{scheduler.get_last_lr()[0]:.1e}"})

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
                "mode": cfg["bridge"]["mode"],
                "num_latent_queries": cfg["bridge"]["num_latent_queries"],
                "elapsed_sec": round(time.time() - start_time, 1),
                "global_step": global_step,
            },
            f,
            indent=2,
        )
    print(f"[p2-train] Finished ({status}) -> {save_dir}")


if __name__ == "__main__":
    main()

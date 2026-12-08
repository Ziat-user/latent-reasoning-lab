#!/usr/bin/env python3
"""
Phase 3 学習スクリプト (RTX 5080 BF16 / 位置・速度・加速度ロス / Collapse 防止正則化)
"""

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.optim import AdamW
from tqdm import tqdm

from src.bridge_model import MODES, InstructedBridgeModel


def load_jsonl(path: str, limit: int) -> List[Dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
            if len(rows) >= limit:
                break
    return rows


def compute_trajectory_loss(pred, target, w_pos, w_vel, w_acc) -> torch.Tensor:
    pos_loss = F.mse_loss(pred, target)
    pred_vel = pred[:, 1:, :] - pred[:, :-1, :]
    tgt_vel = target[:, 1:, :] - target[:, :-1, :]
    vel_loss = F.mse_loss(pred_vel, tgt_vel)
    acc_loss = F.mse_loss(pred_vel[:, 1:, :] - pred_vel[:, :-1, :], tgt_vel[:, 1:, :] - tgt_vel[:, :-1, :])
    return w_pos * pos_loss + w_vel * vel_loss + w_acc * acc_loss


def batch_tensors(batch: List[Dict], device: torch.device, ref_only_phrases: Optional[List[str]] = None):
    """ref_only_phrases を渡すと「参照のみの転写」で予熱するバッチにする:
    指示を学習データ中の無編集の言い回しに置き換え、正解を no_edit_traj にする。"""
    t = lambda k: torch.tensor([x[k] for x in batch], dtype=torch.float32, device=device)  # noqa: E731
    if ref_only_phrases:
        instructions = [random.choice(ref_only_phrases) for _ in batch]
        target = t("no_edit_traj")
    else:
        instructions = [x["instruction"] for x in batch]
        target = t("target_traj")
    return (
        t("ref_traj"),
        instructions,
        [x["nuance_caption"] for x in batch],
        t("target_start"),
        t("target_goal"),
        target,
    )


def build_param_groups(model: torch.nn.Module, tcfg: Dict) -> List[Dict]:
    """学習率と weight decay の対象を分けたパラメータグループ。
    - backbone.*       : backbone_lr
    - motion_encoder.* : encoder_lr（未指定なら lr）
    - その他           : lr
    no_decay_1d が true なら、1 次元以下のパラメータ（スカラーの bridge_scale / step_scale、Norm の重み、bias）は減衰しない。"""
    lr = float(tcfg["lr"])
    encoder_lr = tcfg.get("encoder_lr")
    lrs = {
        "backbone": float(tcfg["backbone_lr"]),
        "encoder": lr if encoder_lr is None else float(encoder_lr),
        "other": lr,
    }
    wd = float(tcfg["weight_decay"])
    no_decay_1d = bool(tcfg.get("no_decay_1d", True))
    buckets: Dict[tuple, List[torch.nn.Parameter]] = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        part = "backbone" if n.startswith("backbone.") else "encoder" if n.startswith("motion_encoder.") else "other"
        decay = not (no_decay_1d and p.ndim <= 1)
        buckets.setdefault((part, decay), []).append(p)
    return [
        {"params": ps, "lr": lrs[part], "weight_decay": wd if decay else 0.0, "name": f"{part}/{'decay' if decay else 'no_decay'}"}
        for (part, decay), ps in sorted(buckets.items())
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="src/config.yaml")
    parser.add_argument("--run_id", type=str, required=True)
    parser.add_argument("--mode", type=str, default=None, choices=list(MODES))
    parser.add_argument("--epochs", type=int, default=None, help="training.epochs を上書き")
    parser.add_argument("--seed", type=int, default=None, help="training.seed を上書き")
    parser.add_argument("--out_dir", type=str, default="checkpoints")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.mode is not None:
        cfg["bridge"]["mode"] = args.mode
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    if args.seed is not None:
        cfg["training"]["seed"] = args.seed

    tcfg = cfg["training"]
    seed = int(tcfg["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[p3-train] run_id={args.run_id} mode={cfg['bridge']['mode']} seed={seed} device={device}")

    model = InstructedBridgeModel(cfg).to(device)
    data = load_jsonl(cfg["data"]["train_path"], int(cfg["data"]["max_train_samples"]))

    groups = build_param_groups(model, tcfg)
    for g in groups:
        print(f"[p3-train] param group {g['name']}: n={sum(p.numel() for p in g['params'])} lr={g['lr']:.1e} wd={g['weight_decay']}")
    optimizer = AdamW(groups)

    # 参照のみの転写で予熱するエポック数（0 なら無効）。指示は学習データ中の無編集の言い回しから選ぶ
    ref_only_epochs = int(tcfg.get("ref_only_warmup_epochs", 0))
    ref_only_phrases = sorted({x["instruction"] for x in data if len(x.get("ops", [])) == 0})
    if ref_only_epochs > 0 and not ref_only_phrases:
        raise ValueError("ref_only_warmup_epochs > 0 だが、学習データに無編集（ops が空）の言い回しがない")

    bsz = int(tcfg["batch_size"])
    epochs = int(tcfg["epochs"])
    per_epoch = max(1, len(data) // bsz)
    total_steps = max(1, per_epoch * epochs)
    warmup = max(1, int(0.05 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        progress = float(step - warmup) / float(max(1, total_steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    max_seconds = float(tcfg["max_minutes"]) * 60.0
    start_time = time.time()
    model.train()
    status = "SUCCESS"
    global_step = 0
    # 学習予算の比較用: エポックごとの平均損失（タスク損失と正則化項を分けて記録）
    loss_history: List[Dict] = []

    for epoch in range(epochs):
        random.shuffle(data)
        ep_task, ep_reg, ep_n = 0.0, 0.0, 0
        warm = epoch < ref_only_epochs
        pbar = tqdm(range(per_epoch), desc=f"Epoch {epoch+1}/{epochs}", mininterval=5.0)
        for b in pbar:
            if time.time() - start_time > max_seconds:
                print(f"[p3-train] Time limit ({tcfg['max_minutes']} min) reached.")
                status = "TIMEOUT_SAVED"
                break
            ref, instr, caps, ts, tg, tt = batch_tensors(
                data[b * bsz : (b + 1) * bsz], device, ref_only_phrases if warm else None
            )
            optimizer.zero_grad()
            out = model(ref, instr, caps, ts, tg, target_traj=tt)
            if out["flow_loss"] is not None:
                loss = out["flow_loss"]
            else:
                loss = compute_trajectory_loss(
                    out["pred_traj"], tt,
                    float(tcfg["pos_loss_weight"]), float(tcfg["vel_loss_weight"]), float(tcfg["acc_loss_weight"]),
                )
            task_loss = loss.detach()
            reg_loss = torch.zeros((), device=device)

            var_w = float(tcfg.get("variance_reg_weight", 0.0))
            if var_w > 0.0 and out["bridge_latents_f32"] is not None:
                bl = out["bridge_latents_f32"].float()
                B, M, _ = bl.shape
                u = F.normalize(bl, p=2, dim=-1)
                if B > 1:
                    sim = torch.einsum("bmd,cmd->mbc", u, u)
                    eye = torch.eye(B, device=device, dtype=torch.bool).unsqueeze(0)
                    cos_pen = F.relu(sim.masked_fill(eye, 0.0) - 0.45).sum() / float(M * B * (B - 1))
                else:
                    cos_pen = torch.tensor(0.0, device=device)
                floor_pen = F.relu(0.08 - torch.sqrt(bl.var(dim=0, unbiased=False) + 1e-6)).mean()
                reg_loss = (var_w * (cos_pen + floor_pen)).detach()
                loss = loss + var_w * (cos_pen + floor_pen)

            if torch.isnan(loss) or torch.isinf(loss):
                print("[p3-train] NaN/Inf loss detected! Aborting.")
                status = "NAN_ABORT"
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], float(tcfg["max_grad_norm"]))
            optimizer.step()
            scheduler.step()
            global_step += 1
            ep_task += float(task_loss)
            ep_reg += float(reg_loss)
            ep_n += 1
            if global_step % int(tcfg["log_interval"]) == 0:
                pbar.set_postfix({"loss": f"{loss.item():.5f}", "lr": f"{scheduler.get_last_lr()[0]:.1e}"})
        if ep_n > 0:
            rec = {
                "epoch": epoch + 1,
                "steps": global_step,
                "task_loss": round(ep_task / ep_n, 7),
                "reg_loss": round(ep_reg / ep_n, 7),
                "ref_only_warmup": warm,
            }
            if model.mode == "latent_bridge" and getattr(model, "bridge_scale", None) is not None:
                rec["bridge_scale"] = round(float(model.bridge_scale.detach()), 5)
            loss_history.append(rec)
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
                "seed": seed,
                "epochs": epochs,
                "elapsed_sec": round(time.time() - start_time, 1),
                "global_step": global_step,
                "loss_history": loss_history,
            },
            f,
            indent=2,
        )
    print(f"[p3-train] Finished ({status}) -> {save_dir}")


if __name__ == "__main__":
    main()

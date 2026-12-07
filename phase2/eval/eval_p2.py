#!/usr/bin/env python3
"""
Phase 2 統一評価ハーネス（読み取り専用にロックして運用すること）
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.metrics import check_bridge_health, evaluate_trajectories
from src.inference import BridgeRunner


def find_text_baseline_error(registry_path: Path) -> Optional[float]:
    if not registry_path.exists():
        return None
    best_text_err = None
    with registry_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if rec.get("mode") == "text_bridge":
                    err = rec.get("metrics", {}).get("combined_error")
                    if err is not None:
                        best_text_err = err if best_text_err is None else min(best_text_err, err)
            except Exception:
                continue
    return best_text_err


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_id", type=str, required=True)
    parser.add_argument("--ckpt_dir", type=str, required=True)
    parser.add_argument("--max_samples", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()

    test_path = ROOT / "eval/test_sets/test_motion.jsonl"
    samples = []
    with test_path.open("r", encoding="utf-8") as f:
        for line in f:
            samples.append(json.loads(line))
            if len(samples) >= args.max_samples:
                break

    runner = BridgeRunner(args.ckpt_dir)
    all_preds = []
    all_latents = []

    for i in range(0, len(samples), args.batch_size):
        batch = samples[i : i + args.batch_size]
        preds, lats = runner.predict_batch(batch)
        all_preds.append(preds)
        if lats is not None:
            all_latents.append(lats)

    preds_arr = np.concatenate(all_preds, axis=0)
    targets_arr = np.asarray([s["target_traj"] for s in samples], dtype=np.float32)
    latents_arr = np.concatenate(all_latents, axis=0) if all_latents else None

    traj_metrics = evaluate_trajectories(preds_arr, targets_arr)
    health = check_bridge_health(latents_arr, runner.get_vocab_embeddings())

    text_err = find_text_baseline_error(ROOT / "experiments/registry.jsonl")
    irr = None
    if text_err is not None and traj_metrics["combined_error"] > 0:
        irr = round(text_err / traj_metrics["combined_error"], 3)

    gate_passed = bool(
        runner.mode == "latent_bridge"
        and (irr is not None and irr >= 2.0)
        and (runner.num_latent_queries <= 16)
        and (not health["collapse_detected"])
        and (not health["text_leakage_detected"])
    )

    output = {
        "run_id": args.run_id,
        "mode": runner.mode,
        "num_latent_queries": runner.num_latent_queries,
        "status": "SUCCESS",
        "collapse_detected": health["collapse_detected"],
        "text_leakage_detected": health["text_leakage_detected"],
        "health_stats": health,
        "metrics": traj_metrics,
        "irr_combined": irr,
        "gate_passed": gate_passed,
        "num_evaluated": len(samples),
    }
    print(json.dumps(output, ensure_ascii=False))


if __name__ == "__main__":
    main()

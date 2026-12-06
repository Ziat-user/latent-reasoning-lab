#!/usr/bin/env python3
"""
Phase 1 統一評価ハーネス（読み取り専用にロックして運用すること）
Task A (空間連続) / Task B (可変ホップグラフ) / 線形プローブ / Collapse検知を実行し、
標準出力に JSON のみを出力する。
"""

import argparse
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.collapse_check import check_collapse
from eval.probe import compute_graph_drift
from src.inference import LatentRunner


COORD_RE = re.compile(r"\(\s*([0-9]*\.?[0-9]+)\s*,\s*([0-9]*\.?[0-9]+)\s*\)")
NODE_RE = re.compile(r"\b(N\d{2})\b")


def segment_circle_collision(p1, p2, center, radius) -> bool:
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq < 1e-12:
        return math.hypot(p1[0] - center[0], p1[1] - center[1]) < radius
    t = max(0.0, min(1.0, ((center[0] - p1[0]) * dx + (center[1] - p1[1]) * dy) / seg_len_sq))
    proj = (p1[0] + t * dx, p1[1] + t * dy)
    return math.hypot(proj[0] - center[0], proj[1] - center[1]) < radius


def eval_spatial(runner: LatentRunner, test_path: Path, max_samples: int) -> Tuple[Dict, List]:
    samples = []
    with test_path.open("r", encoding="utf-8") as f:
        for line in f:
            samples.append(json.loads(line))
            if len(samples) >= max_samples:
                break

    mse_list = []
    collisions = 0
    latents_all = []

    for s in samples:
        pred_text, latents = runner.predict(s["prompt"], max_new_tokens=96)
        latents_all.append(latents)

        ans_part = pred_text.split("Answer:")[-1]
        coords = [(float(x), float(y)) for x, y in COORD_RE.findall(ans_part)]
        target = s["target_waypoints"]

        if len(coords) < len(target):
            mse_list.append(1.0)
            collisions += 1
            continue

        coords = coords[: len(target)]
        sq_err = np.mean([(c[0] - t[0]) ** 2 + (c[1] - t[1]) ** 2 for c, t in zip(coords, target)])
        mse_list.append(float(sq_err))

        chain = [tuple(s["start"])] + coords + [tuple(s["goal"])]
        hit = False
        for i in range(len(chain) - 1):
            for ob in s["obstacles"]:
                if segment_circle_collision(chain[i], chain[i + 1], (ob["x"], ob["y"]), ob["r"]):
                    hit = True
                    break
            if hit:
                break
        if hit:
            collisions += 1

    return (
        {
            "mse_error": round(float(np.mean(mse_list)), 5),
            "collision_rate": round(collisions / max(1, len(samples)), 4),
            "num_evaluated": len(samples),
        },
        latents_all,
    )


def eval_graph(runner: LatentRunner, test_path: Path, max_samples: int) -> Tuple[Dict, List]:
    samples = []
    with test_path.open("r", encoding="utf-8") as f:
        for line in f:
            samples.append(json.loads(line))
            if len(samples) >= max_samples:
                break

    by_depth = defaultdict(lambda: [0, 0])
    latents_all = []
    paths_all = []

    for s in samples:
        pred_text, latents = runner.predict(s["prompt"], max_new_tokens=48)
        latents_all.append(latents)
        paths_all.append(s["path_nodes"])

        ans_part = pred_text.split("Answer:")[-1]
        found = NODE_RE.findall(ans_part)
        pred_node = found[-1] if found else ""

        d = str(s["depth"])
        by_depth[d][1] += 1
        if pred_node == s["answer"]:
            by_depth[d][0] += 1

    acc_by_depth = {
        d: round(c / max(1, tot), 4) for d, (c, tot) in sorted(by_depth.items(), key=lambda kv: int(kv[0]))
    }
    probe_res = compute_graph_drift(latents_all, paths_all)

    return (
        {
            "acc_by_depth": acc_by_depth,
            "drift_decay_rate": probe_res["drift_decay_rate"],
            "probe_acc_by_step": probe_res["probe_acc_by_step"],
            "num_evaluated": len(samples),
        },
        latents_all,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_id", type=str, required=True)
    parser.add_argument("--ckpt_dir", type=str, required=True)
    parser.add_argument("--max_samples", type=int, default=100)
    args = parser.parse_args()

    runner = LatentRunner(args.ckpt_dir)

    spatial_res, spatial_latents = eval_spatial(
        runner, ROOT / "eval/test_sets/test_spatial.jsonl", args.max_samples
    )
    graph_res, graph_latents = eval_graph(
        runner, ROOT / "eval/test_sets/test_graph.jsonl", args.max_samples
    )

    collapse_res = check_collapse(spatial_latents + graph_latents)
    all_steps = [len(x) for x in (spatial_latents + graph_latents)]

    output = {
        "run_id": args.run_id,
        "mode": runner.mode,
        "status": "SUCCESS",
        "collapse_detected": collapse_res["collapse_detected"],
        "collapse_stats": collapse_res,
        "task_a_spatial": spatial_res,
        "task_b_graph": graph_res,
        "efficiency": {
            "avg_latent_steps": round(float(np.mean(all_steps)), 2) if all_steps else 0.0,
        },
    }
    print(json.dumps(output, ensure_ascii=False))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Phase 2 合成データ生成器：モーション・ニュアンス転写（"絶妙な間" ベンチマーク）

お手本モーション (32x2) の持つ連続的なニュアンス:
  - ease_in (溜めの強さ: 0.4 ~ 3.5)
  - accel_shift (急加速のタイミング: 0.2 ~ 0.8)
  - overshoot (行き過ぎて戻る量: 0.0 ~ 0.28)
  - wobble_amp (横揺れ・リズム振幅: 0.0 ~ 0.14)
  - wobble_freq (横揺れ周波数: 1.0 ~ 4.0)
  - arc_bend (全体のカーブの膨らみ: -0.35 ~ 0.35)

これらを新しい始点・終点・スケール条件へ厳密に転写したターゲット軌道 (32x2) を生成する。
同時に text_bridge ベースライン用の粗い言語キャプション (nuance_caption) も出力する。
"""

import argparse
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def synthesize_trajectory(
    start: Tuple[float, float],
    goal: Tuple[float, float],
    params: Dict[str, float],
    num_frames: int = 32,
) -> List[List[float]]:
    t = np.linspace(0.0, 1.0, num_frames, dtype=np.float64)

    # 1. 時間進行プロファイル s(t): 溜め (ease_in) と 急加速タイミング (accel_shift)
    p = params["ease_in"]
    c = params["accel_shift"]
    # スムーズな非対称イージング
    s = np.where(
        t < c,
        c * np.power(np.clip(t / max(c, 1e-4), 0.0, 1.0), p),
        1.0 - (1.0 - c) * np.power(np.clip((1.0 - t) / max(1.0 - c, 1e-4), 0.0, 1.0), max(0.5, 2.2 - 0.3 * p)),
    )

    # 2. オーバーシュート（終盤に行き過ぎて戻る減衰バウンス）
    overshoot = params["overshoot"]
    bounce = overshoot * np.sin(np.pi * np.power(t, 1.8) * 2.0) * np.power(t, 2.5) * (1.0 - t) * 4.0
    s_total = s + bounce
    s_total[0] = 0.0
    s_total[-1] = 1.0

    # 3. 基準ベクトルと法線ベクトル
    dx = goal[0] - start[0]
    dy = goal[1] - start[1]
    length = math.hypot(dx, dy) + 1e-6
    nx, ny = -dy / length, dx / length

    # 4. 法線方向のカーブ (arc_bend) + 微振動 (wobble)
    envelope = np.sin(np.pi * t)
    lateral = (
        params["arc_bend"] * envelope
        + params["wobble_amp"] * envelope * np.sin(2.0 * np.pi * params["wobble_freq"] * t + params["wobble_phase"])
    ) * length

    xs = start[0] + dx * s_total + nx * lateral
    ys = start[1] + dy * s_total + ny * lateral

    return [[round(float(x), 5), round(float(y), 5)] for x, y in zip(xs, ys)]


def describe_nuance_text(params: Dict[str, float]) -> str:
    """テキストボトルネック用：連続パラメータを人間の自然な表現（離散カテゴリ）へ落とす"""
    ease = "strong pause" if params["ease_in"] > 2.2 else ("moderate ease-in" if params["ease_in"] > 1.2 else "quick start")
    timing = "early surge" if params["accel_shift"] < 0.4 else ("late surge" if params["accel_shift"] > 0.6 else "mid surge")
    over = "large overshoot" if params["overshoot"] > 0.16 else ("slight overshoot" if params["overshoot"] > 0.06 else "no overshoot")
    wob = "strong wobble" if params["wobble_amp"] > 0.08 else ("subtle rhythm" if params["wobble_amp"] > 0.03 else "smooth line")
    arc = "left arc" if params["arc_bend"] > 0.12 else ("right arc" if params["arc_bend"] < -0.12 else "straight path")
    return f"{ease}, {timing}, {over}, {wob}, {arc}"


def generate_sample(idx: int, rng: random.Random, num_frames: int = 32) -> Dict:
    params = {
        "ease_in": round(rng.uniform(0.5, 3.2), 4),
        "accel_shift": round(rng.uniform(0.25, 0.75), 4),
        "overshoot": round(rng.uniform(0.0, 0.25), 4),
        "wobble_amp": round(rng.uniform(0.0, 0.13), 4),
        "wobble_freq": round(rng.uniform(1.0, 3.8), 4),
        "wobble_phase": round(rng.uniform(0.0, 2.0 * math.pi), 4),
        "arc_bend": round(rng.uniform(-0.32, 0.32), 4),
    }

    # お手本モーション（ランダムな始点・終点）
    ref_start = (round(rng.uniform(0.1, 0.4), 3), round(rng.uniform(0.1, 0.9), 3))
    ref_goal = (round(rng.uniform(0.6, 0.9), 3), round(rng.uniform(0.1, 0.9), 3))
    ref_traj = synthesize_trajectory(ref_start, ref_goal, params, num_frames=num_frames)

    # ターゲット条件（別の始点・終点へニュアンスだけ転写）
    tgt_start = (round(rng.uniform(0.05, 0.95), 3), round(rng.uniform(0.05, 0.95), 3))
    while True:
        tgt_goal = (round(rng.uniform(0.05, 0.95), 3), round(rng.uniform(0.05, 0.95), 3))
        if math.hypot(tgt_goal[0] - tgt_start[0], tgt_goal[1] - tgt_start[1]) > 0.35:
            break

    target_traj = synthesize_trajectory(tgt_start, tgt_goal, params, num_frames=num_frames)
    caption = describe_nuance_text(params)

    cond_prompt = (
        f"[TASK:MOTION_TRANSFER] Transfer the exact timing, pause, overshoot, and rhythm "
        f"to TargetStart=({tgt_start[0]}, {tgt_start[1]}), TargetGoal=({tgt_goal[0]}, {tgt_goal[1]})."
    )

    return {
        "id": f"motion_{idx:05d}",
        "cond_prompt": cond_prompt,
        "nuance_caption": caption,
        "ref_traj": ref_traj,
        "target_start": list(tgt_start),
        "target_goal": list(tgt_goal),
        "target_traj": target_traj,
        "params": params,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_samples", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as f:
        for i in range(args.num_samples):
            f.write(json.dumps(generate_sample(i, rng), ensure_ascii=False) + "\n")

    print(f"[gen_motion] Generated {args.num_samples} samples -> {out_path}")


if __name__ == "__main__":
    main()

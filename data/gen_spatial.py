#!/usr/bin/env python3
"""
Task A: 連続2D空間における障害物回避・ウェイポイント経路探索データ生成器
潜在推論（連続ベクトル空間）の優位性を検証するための合成タスク。
"""

import argparse
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Tuple


def dist(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def segment_circle_collision(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    center: Tuple[float, float],
    radius: float,
    margin: float = 0.0,
) -> bool:
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq < 1e-12:
        return dist(p1, center) < (radius + margin)
    t = max(0.0, min(1.0, ((center[0] - p1[0]) * dx + (center[1] - p1[1]) * dy) / seg_len_sq))
    proj = (p1[0] + t * dx, p1[1] + t * dy)
    return dist(proj, center) < (radius + margin)


def point_in_obstacles(
    pt: Tuple[float, float], obstacles: List[Dict[str, float]], margin: float = 0.02
) -> bool:
    for ob in obstacles:
        if dist(pt, (ob["x"], ob["y"])) < ob["r"] + margin:
            return True
    return False


def compute_smooth_waypoints(
    start: Tuple[float, float],
    goal: Tuple[float, float],
    obstacles: List[Dict[str, float]],
    num_waypoints: int = 4,
    iters: int = 120,
) -> List[List[float]]:
    """ポテンシャル場（引力＋反発力）による滑らかな衝突回避ウェイポイント計算"""
    pts = []
    for i in range(1, num_waypoints + 1):
        alpha = i / (num_waypoints + 1)
        pts.append([
            start[0] + alpha * (goal[0] - start[0]),
            start[1] + alpha * (goal[1] - start[1]),
        ])

    lr = 0.04
    for _ in range(iters):
        new_pts = [p[:] for p in pts]
        for i in range(num_waypoints):
            prev_p = start if i == 0 else pts[i - 1]
            next_p = goal if i == num_waypoints - 1 else pts[i + 1]

            fx = 0.5 * (prev_p[0] + next_p[0]) - pts[i][0]
            fy = 0.5 * (prev_p[1] + next_p[1]) - pts[i][1]

            for ob in obstacles:
                dx = pts[i][0] - ob["x"]
                dy = pts[i][1] - ob["y"]
                d = math.hypot(dx, dy) + 1e-6
                safe_r = ob["r"] + 0.08
                if d < safe_r:
                    push = (safe_r - d) / safe_r * 1.8
                    fx += (dx / d) * push
                    fy += (dy / d) * push

            new_pts[i][0] = max(0.02, min(0.98, pts[i][0] + lr * fx))
            new_pts[i][1] = max(0.02, min(0.98, pts[i][1] + lr * fy))
        pts = new_pts

    return [[round(p[0], 4), round(p[1], 4)] for p in pts]


def has_path_collision(
    start: Tuple[float, float],
    goal: Tuple[float, float],
    waypoints: List[List[float]],
    obstacles: List[Dict[str, float]],
) -> bool:
    chain = [start] + [(w[0], w[1]) for w in waypoints] + [goal]
    for i in range(len(chain) - 1):
        for ob in obstacles:
            if segment_circle_collision(chain[i], chain[i + 1], (ob["x"], ob["y"]), ob["r"]):
                return True
    return False


def generate_sample(idx: int, rng: random.Random, num_waypoints: int = 4) -> Dict:
    for _ in range(200):
        num_obs = rng.randint(3, 5)
        obstacles = []
        for _ in range(num_obs):
            obstacles.append({
                "x": round(rng.uniform(0.2, 0.8), 3),
                "y": round(rng.uniform(0.2, 0.8), 3),
                "r": round(rng.uniform(0.07, 0.14), 3),
            })

        start = (round(rng.uniform(0.05, 0.2), 3), round(rng.uniform(0.05, 0.95), 3))
        goal = (round(rng.uniform(0.8, 0.95), 3), round(rng.uniform(0.05, 0.95), 3))

        if point_in_obstacles(start, obstacles, 0.04) or point_in_obstacles(goal, obstacles, 0.04):
            continue

        waypoints = compute_smooth_waypoints(start, goal, obstacles, num_waypoints=num_waypoints)
        if not has_path_collision(start, goal, waypoints, obstacles):
            obs_str = ", ".join([f"({o['x']}, {o['y']}, r={o['r']})" for o in obstacles])
            prompt = (
                f"[TASK:SPATIAL] Start=({start[0]}, {start[1]}), Goal=({goal[0]}, {goal[1]}). "
                f"Obstacles(x,y,r): {obs_str}. "
                f"Predict {num_waypoints} collision-free waypoints:"
            )
            cot_steps = [
                f"Step {i+1}: avoid nearby obstacles and move to ({w[0]}, {w[1]})"
                for i, w in enumerate(waypoints)
            ]
            answer = " ".join([f"({w[0]}, {w[1]})" for w in waypoints])
            return {
                "id": f"spatial_{idx:05d}",
                "task": "spatial",
                "prompt": prompt,
                "cot_steps": cot_steps,
                "answer": answer,
                "start": list(start),
                "goal": list(goal),
                "obstacles": obstacles,
                "target_waypoints": waypoints,
            }
    raise RuntimeError("Failed to generate valid spatial sample")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as f:
        for i in range(args.num_samples):
            sample = generate_sample(i, rng)
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")

    print(f"[gen_spatial] Generated {args.num_samples} samples -> {out_path}")


if __name__ == "__main__":
    main()

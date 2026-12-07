#!/usr/bin/env python3
"""
Task B: 可変深度 (d=2, 4, 8, 16) の有向グラフ到達探索データ生成器 (ProsQA軽量版)
多段記号論理における潜在ベクトルのドリフト（Representation Drift）を計測する。
"""

import argparse
import json
import random
from pathlib import Path
from typing import Dict


NODE_POOL = [f"N{i:02d}" for i in range(64)]


def generate_graph_sample(idx: int, depth: int, rng: random.Random) -> Dict:
    num_noise_branches = rng.randint(2, 4)
    needed_nodes = depth + 1 + num_noise_branches * 2
    nodes = rng.sample(NODE_POOL, k=min(needed_nodes, len(NODE_POOL)))

    path = nodes[: depth + 1]
    noise_nodes = nodes[depth + 1 :]

    edges = []
    for i in range(depth):
        edges.append((path[i], path[i + 1]))

    dead_ends = []
    cursor = 0
    for _ in range(num_noise_branches):
        if cursor >= len(noise_nodes):
            break
        attach = rng.choice(path[:-1])
        branch_len = rng.randint(1, 2)
        prev = attach
        for _ in range(branch_len):
            if cursor >= len(noise_nodes):
                break
            nxt = noise_nodes[cursor]
            cursor += 1
            edges.append((prev, nxt))
            prev = nxt
        dead_ends.append(prev)

    rng.shuffle(edges)
    edge_str = ", ".join([f"{u}->{v}" for u, v in edges])

    distractor = rng.choice(dead_ends) if dead_ends else path[max(0, depth - 2)]
    candidates = [path[-1], distractor]
    rng.shuffle(candidates)

    prompt = (
        f"[TASK:GRAPH][DEPTH:{depth}] Edges: {edge_str}. "
        f"Starting from {path[0]}, follow the longest directed path to a leaf. "
        f"Which candidate is reached ({candidates[0]} or {candidates[1]})?"
    )

    cot_steps = [f"Move {path[i]} -> {path[i+1]}" for i in range(depth)]
    answer = path[-1]

    return {
        "id": f"graph_d{depth}_{idx:05d}",
        "task": "graph",
        "depth": depth,
        "prompt": prompt,
        "cot_steps": cot_steps,
        "answer": answer,
        "path_nodes": path,
        "candidates": candidates,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples_per_depth", type=int, default=500)
    parser.add_argument("--depths", type=int, nargs="+", default=[2, 4, 8, 16])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with out_path.open("w", encoding="utf-8") as f:
        for d in args.depths:
            for i in range(args.samples_per_depth):
                sample = generate_graph_sample(i, d, rng)
                f.write(json.dumps(sample, ensure_ascii=False) + "\n")
                count += 1

    print(f"[gen_graph] Generated {count} samples across depths {args.depths} -> {out_path}")


if __name__ == "__main__":
    main()

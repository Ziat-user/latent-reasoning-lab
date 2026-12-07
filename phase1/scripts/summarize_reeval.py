#!/usr/bin/env python3
"""experiments/reeval_full_depth.jsonl を Markdown 表に整形する（phase1/ で実行）。

各セルの ± は 95% 信頼区間の半幅（正答率は Wilson 区間ではなく正規近似 1.96*sqrt(p(1-p)/n)）。
"""

import json
import math
import sys
from pathlib import Path

path = Path(sys.argv[1] if len(sys.argv) > 1 else "experiments/reeval_full_depth.jsonl")
rows = [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]

N_PER_DEPTH = 50
DEPTHS = ["2", "4", "8", "16"]


def acc_cell(p):
    if p is None:
        return "—"
    hw = 1.96 * math.sqrt(max(p * (1 - p), 1e-9) / N_PER_DEPTH)
    return f"{p:.2f}±{hw:.2f}"


for kind in ("official", "long256"):
    sel = [r for r in rows if r.get("eval_kind") == kind]
    if not sel:
        continue
    title = "公式評価 (max_new_tokens そのまま, 200 件)" if kind == "official" else "診断評価 (生成上限 256 トークン)"
    print(f"\n### {title}\n")
    print("| run | mode | Task A MSE | 衝突率 | d=2 | d=4 | d=8 | d=16 | collapse | 'Answer:' 無し (spatial/graph) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in sel:
        a = r["task_a_spatial"]
        b = r["task_b_graph"]["acc_by_depth"]
        diag = r.get("diag") or {}
        na = diag.get("no_answer", {})
        na_s = f"{na.get('spatial', 0)}/{na.get('graph', 0)}" if diag else "—"
        print(
            f"| {r['run_id']} | {r['mode']} | {a['mse_error']:.5f} | {a['collision_rate']:.2f} | "
            + " | ".join(acc_cell(b.get(d)) for d in DEPTHS)
            + f" | {r['collapse_detected']} | {na_s} |"
        )

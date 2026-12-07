#!/usr/bin/env python3
"""Task B (graph) の自明な解き方の正答率を深度別に出す（phase1/ で実行。モデル不要）。

Task B は「2 候補のどちらに到達するか」の二択なので、推論しなくても 0.5 前後が取れる。
モデルの正答率がこれらを有意に上回るかを見るための参照値。
  - first   : 常にプロンプト中の 1 番目の候補を答える
  - second  : 常に 2 番目の候補を答える
  - leaf_far: 候補のうち、エッジ列の中で「親の親」まで辿れる段数が多い方（局所的な深さ。2 ホップ分だけ遡る）
"""

import json
import re
import sys
from collections import defaultdict

path = sys.argv[1] if len(sys.argv) > 1 else "eval/test_sets/test_graph.jsonl"
EDGE_RE = re.compile(r"(N\d{2})->(N\d{2})")

stats = defaultdict(lambda: defaultdict(int))
for line in open(path, encoding="utf-8"):
    s = json.loads(line)
    d = s["depth"]
    c0, c1 = s["candidates"]
    parent = {v: u for u, v in EDGE_RE.findall(s["prompt"])}

    def local_depth(n, k=2):
        steps = 0
        while n in parent and steps < k:
            n = parent[n]
            steps += 1
        return steps

    far = c0 if local_depth(c0) >= local_depth(c1) else c1
    stats[d]["n"] += 1
    stats[d]["first"] += c0 == s["answer"]
    stats[d]["second"] += c1 == s["answer"]
    stats[d]["leaf_far"] += far == s["answer"]

print("| depth | n | first | second | leaf_far (2-hop) |")
print("|---|---|---|---|---|")
for d in sorted(stats):
    st = stats[d]
    n = st["n"]
    print(f"| {d} | {n} | {st['first']/n:.2f} | {st['second']/n:.2f} | {st['leaf_far']/n:.2f} |")

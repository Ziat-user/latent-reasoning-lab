#!/usr/bin/env python3
"""
診断用: 公式評価 eval/eval.py をそのまま呼び出しつつ、生成トークン上限だけを引き上げる。

公式ハーネスは Task B (graph) を max_new_tokens=48, Task A (spatial) を 96 で生成する。
深いホップ (d=8, 16) では CoT / アンカー列が上限で打ち切られ、推論能力ではなく
「出力長の制約」で不正解になり得る。その影響を切り分けるため、eval/ を改変せずに
LatentRunner.predict の上限を MIN_TOKENS 以上へ底上げして同じ評価を流す。

打ち切りの目安として「出力に 'Answer:' が含まれない」件数を stderr に出す。

Usage (評価対象コミットのチェックアウト直下で実行):
  python3 path/to/diag_eval_long.py --min_tokens 256 --run_id X --ckpt_dir Y --max_samples 200
"""

import json
import sys
from collections import Counter

argv = sys.argv[1:]
min_tokens = 256
if "--min_tokens" in argv:
    i = argv.index("--min_tokens")
    min_tokens = int(argv[i + 1])
    del argv[i : i + 2]

sys.path.insert(0, ".")
import eval.eval as E  # noqa: E402

_orig_predict = E.LatentRunner.predict
no_answer = Counter()
calls = Counter()


def _predict(self, prompt, max_new_tokens=64):
    kind = "graph" if "[TASK:GRAPH]" in prompt else "spatial"
    text, latents = _orig_predict(self, prompt, max_new_tokens=max(max_new_tokens, min_tokens))
    calls[kind] += 1
    if "Answer:" not in text:
        no_answer[kind] += 1
    return text, latents


E.LatentRunner.predict = _predict
sys.argv = ["eval.py"] + argv
E.main()
print(
    json.dumps({"min_tokens": min_tokens, "calls": dict(calls), "no_answer": dict(no_answer)}),
    file=sys.stderr,
)

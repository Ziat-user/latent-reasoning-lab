"""学習予算の検査（run_exp.sh から学習前に呼ぶ）。

学習予算は人間が決める値であり、エージェントが編集できる src/config.yaml や
--epochs 引数で変えられないよう、ここで固定値と照合する（PR #7 の決定、Issue #3）。
人間が承認した診断（例: 予算の上限実験）だけは HUMAN_BUDGET_OVERRIDE=1 で通す。
"""
import argparse
import os
import sys

import yaml

MAX_MINUTES = 45.0
EPOCHS = {
    "latent_bridge": 36,
    "text_bridge": 36,
    "mlp_bow": 200,
    "mlp_frozen_lm": 200,
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="src/config.yaml")
    parser.add_argument("--mode", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    args, _ = parser.parse_known_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    mode = args.mode or cfg["bridge"]["mode"]
    epochs = args.epochs if args.epochs is not None else int(cfg["training"]["epochs"])
    max_minutes = float(cfg["training"]["max_minutes"])

    errors = []
    if max_minutes != MAX_MINUTES:
        errors.append(f"training.max_minutes={max_minutes} (固定値 {MAX_MINUTES})")
    if mode not in EPOCHS:
        errors.append(f"未知の mode: {mode}")
    elif epochs != EPOCHS[mode]:
        errors.append(f"{mode} の epochs={epochs} (固定値 {EPOCHS[mode]})")

    if not errors:
        return 0
    if os.environ.get("HUMAN_BUDGET_OVERRIDE") == "1":
        print("[check_budget] HUMAN_BUDGET_OVERRIDE=1: 予算の固定値を外して実行する: " + "; ".join(errors), file=sys.stderr)
        return 0
    print("[check_budget] 学習予算が固定値と違うため中止する: " + "; ".join(errors), file=sys.stderr)
    print("  学習予算は人間が AGENT_RULES.md と scripts/check_budget.py で決める（第 3 章 3）。", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())

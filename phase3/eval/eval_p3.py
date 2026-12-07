#!/usr/bin/env python3
"""
Phase 3 統一評価ハーネス（読み取り専用にロックして運用すること）

3 つの分割で評価し、標準出力に JSON のみを出力する。
  - iid  : 学習と同じ言い回し・組み合わせ
  - para : 学習で見ていない言い回し
  - comp : 学習で見ていない 2 操作の組み合わせ

各分割で次を出す。
  - combined_error とその 95% 信頼区間
  - no_edit_error: 指示を無視して元のニュアンスをそのまま転写した場合の誤差（参照値）
  - edit_capture: 1 - combined_error / no_edit_error（指示による変化をどれだけ再現できたか。1 が完全）
  - llm_advantage: 同じ split で記録済みの LLM なし対照の最小誤差 / この run の誤差（LLM 系モードのみ）

--split val     : eval/val_sets/ を使う。記録先は experiments/registry.jsonl（エージェントの実験ループ用）
--split heldout : eval/heldout/ を使う。記録先は experiments/heldout_results.jsonl（フェーズ終了時に人間が実行）
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.metrics import check_bridge_health, evaluate_trajectories  # noqa: E402
from src.inference import BridgeRunner  # noqa: E402

SUBSETS = ["iid", "para", "comp"]
SPLIT_DIRS = {"val": "eval/val_sets", "heldout": "eval/heldout"}
RESULT_FILES = {"val": "experiments/registry.jsonl", "heldout": "experiments/heldout_results.jsonl"}
NO_LLM_MODES = {"mlp_bow", "mlp_frozen_lm"}
LLM_MODES = {"text_bridge", "latent_bridge"}
GATE_ADVANTAGE = 1.5


def best_no_llm_errors(path: Path) -> Dict[str, Optional[float]]:
    best: Dict[str, Optional[float]] = {s: None for s in SUBSETS}
    if not path.exists():
        return best
    for line in path.open(encoding="utf-8"):
        try:
            rec = json.loads(line)
        except Exception:
            continue
        if rec.get("mode") not in NO_LLM_MODES:
            continue
        for s in SUBSETS:
            err = rec.get("subsets", {}).get(s, {}).get("combined_error")
            if err is not None and (best[s] is None or err < best[s]):
                best[s] = err
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_id", type=str, required=True)
    parser.add_argument("--ckpt_dir", type=str, required=True)
    parser.add_argument("--split", type=str, default="val", choices=list(SPLIT_DIRS))
    parser.add_argument("--max_samples", type=int, default=200, help="分割ごとのサンプル数")
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()

    runner = BridgeRunner(args.ckpt_dir)
    best_no_llm = best_no_llm_errors(ROOT / RESULT_FILES[args.split])

    subsets = {}
    all_latents = []
    for s in SUBSETS:
        samples = []
        with (ROOT / SPLIT_DIRS[args.split] / f"{s}.jsonl").open(encoding="utf-8") as f:
            for line in f:
                samples.append(json.loads(line))
                if len(samples) >= args.max_samples:
                    break

        preds = []
        for i in range(0, len(samples), args.batch_size):
            p, lat = runner.predict_batch(samples[i : i + args.batch_size])
            preds.append(p)
            if lat is not None:
                all_latents.append(lat)
        preds_arr = np.concatenate(preds, axis=0)
        targets = np.asarray([x["target_traj"] for x in samples], dtype=np.float32)
        no_edit = np.asarray([x["no_edit_traj"] for x in samples], dtype=np.float32)

        m = evaluate_trajectories(preds_arr, targets)
        ref = evaluate_trajectories(no_edit, targets)["combined_error"]
        m["no_edit_error"] = ref
        m["edit_capture"] = round(1.0 - m["combined_error"] / ref, 4) if ref > 0 else None
        if runner.mode in LLM_MODES and best_no_llm[s] is not None and m["combined_error"] > 0:
            m["llm_advantage"] = round(best_no_llm[s] / m["combined_error"], 3)
        else:
            m["llm_advantage"] = None
        m["num_evaluated"] = len(samples)
        subsets[s] = m

    latents_arr = np.concatenate(all_latents, axis=0) if all_latents else None
    health = check_bridge_health(latents_arr, runner.get_vocab_embeddings())

    adv_para = subsets["para"]["llm_advantage"]
    adv_comp = subsets["comp"]["llm_advantage"]
    gate_candidate = bool(
        runner.mode in LLM_MODES
        and adv_para is not None
        and adv_comp is not None
        and adv_para >= GATE_ADVANTAGE
        and adv_comp >= GATE_ADVANTAGE
        and not health["collapse_detected"]
        and not health["text_leakage_detected"]
    )

    output = {
        "run_id": args.run_id,
        "split": args.split,
        "mode": runner.mode,
        "seed": runner.seed,
        "num_latent_queries": runner.num_latent_queries,
        "status": runner.train_status,
        "collapse_detected": health["collapse_detected"],
        "text_leakage_detected": health["text_leakage_detected"],
        "health_stats": health,
        "mean_combined_error": round(float(np.mean([subsets[s]["combined_error"] for s in SUBSETS])), 7),
        "subsets": subsets,
        "best_no_llm_error": best_no_llm,
        "gate_candidate_single_seed": gate_candidate,
    }
    print(json.dumps(output, ensure_ascii=False))


if __name__ == "__main__":
    main()

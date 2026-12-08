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
  - llm_advantage: 基準となる LLM なし対照の誤差 / この run の誤差（LLM 系モードのみ）
    - val     : experiments/baseline_errors.json（3 seed 対照の平均スナップショット）があればそれを使用。
                未作成時は experiments/registry.jsonl の最小誤差にフォールバック
    - heldout : experiments/heldout_results.jsonl の LLM なし対照のモード別平均の最小誤差
  - per_op: 操作ごとの内訳（n・誤差・95% CI・edit_capture。2 操作のサンプルは両方の操作に数える。操作なしは "none"）

gate_checks に 1 seed でのゲート条件（AGENT_RULES.md 1 章）の判定を個別に出す。
  - para: llm_advantage >= 1.5（主ゲート）
  - comp: llm_advantage >= 1.0（副条件: LLM なし対照に負けない）
  - iid : combined_error <= LLM なし対照の最小誤差 x 1.5（基本性能を捨てていない）
  - 健全性: collapse / text leakage なし
train_meta に学習のステップ数・時間・最終損失を出す（学習予算の比較用）。

--split val     : eval/val_sets/ を使う。記録先は experiments/registry.jsonl（エージェントの実験ループ用）
--split heldout : eval/heldout/ を使う。記録先は experiments/heldout_results.jsonl（フェーズ終了時に人間が実行）
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.metrics import (  # noqa: E402
    bootstrap_ci95,
    check_bridge_health,
    per_sample_errors,
    summarize_sample_errors,
)
from src.inference import BridgeRunner  # noqa: E402

SUBSETS = ["iid", "para", "comp"]
SPLIT_DIRS = {"val": "eval/val_sets", "heldout": "eval/heldout"}
RESULT_FILES = {"val": "experiments/registry.jsonl", "heldout": "experiments/heldout_results.jsonl"}
BASELINE_FILE = "experiments/baseline_errors.json"
NO_LLM_MODES = {"mlp_bow", "mlp_frozen_lm"}
LLM_MODES = {"text_bridge", "latent_bridge"}
GATE_ADVANTAGE = 1.5  # para（主ゲート）
GATE_ADVANTAGE_COMP = 1.0  # comp（副条件）
GATE_IID_RATIO = 1.5  # iid の誤差は LLM なし対照の基準誤差のこの倍率以内


def best_no_llm_errors(path: Path) -> Dict[str, Optional[float]]:
    """JSONL 全履歴から LLM なし対照の単一 run 最小誤差を返す（スナップショット未作成時のフォールバック）。"""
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


def best_no_llm_mode_mean_errors(path: Path) -> Dict[str, Optional[float]]:
    """JSONL から LLM なし対照のモード別平均を計算し、モード間の最小誤差を返す（heldout 用）。"""
    per_mode: Dict[str, Dict[str, list]] = {m: {s: [] for s in SUBSETS} for m in NO_LLM_MODES}
    if path.exists():
        for line in path.open(encoding="utf-8"):
            try:
                rec = json.loads(line)
            except Exception:
                continue
            mode = rec.get("mode")
            if mode not in NO_LLM_MODES:
                continue
            for s in SUBSETS:
                err = rec.get("subsets", {}).get(s, {}).get("combined_error")
                if err is not None:
                    per_mode[mode][s].append(float(err))
    best: Dict[str, Optional[float]] = {s: None for s in SUBSETS}
    for s in SUBSETS:
        means = [round(float(np.mean(per_mode[m][s])), 7) for m in NO_LLM_MODES if per_mode[m][s]]
        if means:
            best[s] = min(means)
    return best


def load_best_no_llm_errors(split: str) -> Tuple[Dict[str, Optional[float]], str]:
    """評価時の分母（LLM なし対照の基準誤差）と取得元を返す。"""
    if split == "val":
        snap_path = ROOT / BASELINE_FILE
        if snap_path.exists():
            snap = json.loads(snap_path.read_text(encoding="utf-8"))
            errs = snap.get("best_no_llm_error", {})
            if all(errs.get(s) is not None for s in SUBSETS):
                return {s: float(errs[s]) for s in SUBSETS}, BASELINE_FILE
        return best_no_llm_errors(ROOT / RESULT_FILES[split]), "registry_min"
    return best_no_llm_mode_mean_errors(ROOT / RESULT_FILES[split]), "heldout_mode_mean_min"


def per_op_breakdown(err: np.ndarray, ref: np.ndarray, samples) -> Dict[str, Dict]:
    groups: Dict[str, list] = {}
    for i, x in enumerate(samples):
        for op in x.get("ops") or ["none"]:
            groups.setdefault(op, []).append(i)
    out = {}
    for op in sorted(groups):
        idx = np.asarray(groups[op])
        vals = err[idx]
        e, r = float(vals.mean()), float(ref[idx].mean())
        out[op] = {
            "n": int(len(idx)),
            "combined_error": round(e, 7),
            "combined_ci95": bootstrap_ci95(vals),
            "no_edit_error": round(r, 7),
            "edit_capture": round(1.0 - e / r, 4) if r > 0 else None,
        }
    return out


def load_train_meta(ckpt_dir: Path) -> Optional[Dict]:
    path = ckpt_dir / "meta.json"
    if not path.exists():
        return None
    meta = json.loads(path.read_text(encoding="utf-8"))
    hist = meta.get("loss_history") or []
    return {
        "epochs": meta.get("epochs"),
        "global_step": meta.get("global_step"),
        "elapsed_sec": meta.get("elapsed_sec"),
        "final_task_loss": hist[-1]["task_loss"] if hist else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_id", type=str, required=True)
    parser.add_argument("--ckpt_dir", type=str, required=True)
    parser.add_argument("--split", type=str, default="val", choices=list(SPLIT_DIRS))
    parser.add_argument("--max_samples", type=int, default=200, help="分割ごとのサンプル数")
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()

    runner = BridgeRunner(args.ckpt_dir)
    best_no_llm, baseline_source = load_best_no_llm_errors(args.split)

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

        pred_err = per_sample_errors(preds_arr, targets)
        ref_err = per_sample_errors(no_edit, targets)
        m = summarize_sample_errors(pred_err)
        ref = round(float(ref_err["combined"].mean()), 7)
        m["no_edit_error"] = ref
        m["edit_capture"] = round(1.0 - m["combined_error"] / ref, 4) if ref > 0 else None
        if runner.mode in LLM_MODES and best_no_llm[s] is not None and m["combined_error"] > 0:
            m["llm_advantage"] = round(best_no_llm[s] / m["combined_error"], 3)
        else:
            m["llm_advantage"] = None
        m["num_evaluated"] = len(samples)
        m["per_op"] = per_op_breakdown(pred_err["combined"], ref_err["combined"], samples)
        subsets[s] = m

    latents_arr = np.concatenate(all_latents, axis=0) if all_latents else None
    health = check_bridge_health(latents_arr, runner.get_vocab_embeddings())

    adv_para = subsets["para"]["llm_advantage"]
    adv_comp = subsets["comp"]["llm_advantage"]
    best_iid = best_no_llm["iid"]
    gate_checks = None
    gate_candidate = False
    if runner.mode in LLM_MODES:
        gate_checks = {
            "para_advantage": adv_para is not None and adv_para >= GATE_ADVANTAGE,
            "comp_not_worse": adv_comp is not None and adv_comp >= GATE_ADVANTAGE_COMP,
            "iid_within_ratio": best_iid is not None
            and subsets["iid"]["combined_error"] <= best_iid * GATE_IID_RATIO,
            "healthy": not health["collapse_detected"] and not health["text_leakage_detected"],
        }
        gate_candidate = all(gate_checks.values())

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
        "baseline_source": baseline_source,
        "gate_checks": gate_checks,
        "gate_candidate_single_seed": gate_candidate,
        "train_meta": load_train_meta(Path(args.ckpt_dir)),
    }
    print(json.dumps(output, ensure_ascii=False))


if __name__ == "__main__":
    main()

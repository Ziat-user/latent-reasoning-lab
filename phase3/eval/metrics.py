"""
Phase 3 評価メトリクス（軌道誤差・健全性は Phase 2 と同一の定義）
  - Pos-MSE / Vel-MSE / DTW / 複合誤差
  - Collapse 検知・Text Leakage 検知（latent_bridge のみ）
"""

from typing import Dict, Optional

import numpy as np


def compute_dtw(seq_a: np.ndarray, seq_b: np.ndarray) -> float:
    """2D軌道 [T, 2] 同士の Dynamic Time Warping 距離（1フレーム平均）"""
    n, m = len(seq_a), len(seq_b)
    dp = np.full((n + 1, m + 1), np.inf, dtype=np.float64)
    dp[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = float(np.linalg.norm(seq_a[i - 1] - seq_b[j - 1]))
            dp[i, j] = cost + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
    return float(dp[n, m] / (n + m))


def per_sample_errors(preds: np.ndarray, targets: np.ndarray) -> Dict[str, np.ndarray]:
    """サンプルごとの pos / vel / dtw / 複合誤差 (pos + 10*vel + 0.1*dtw)。各 [N]"""
    pos = ((preds - targets) ** 2).mean(axis=(1, 2))
    pv = preds[:, 1:] - preds[:, :-1]
    tv = targets[:, 1:] - targets[:, :-1]
    vel = ((pv - tv) ** 2).mean(axis=(1, 2))
    dtw = np.array([compute_dtw(p, t) for p, t in zip(preds, targets)])
    return {"pos": pos, "vel": vel, "dtw": dtw, "combined": pos + 10.0 * vel + 0.1 * dtw}


def bootstrap_ci95(values: np.ndarray, n_boot: int = 1000, seed: int = 0) -> list:
    """1 次元配列の平均に対するブートストラップ 95% 信頼区間を返す。"""
    if len(values) == 0:
        return [None, None]
    if len(values) == 1:
        v = round(float(values[0]), 7)
        return [v, v]
    rng = np.random.default_rng(seed)
    boots = [values[rng.integers(0, len(values), len(values))].mean() for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return [round(float(lo), 7), round(float(hi), 7)]


def summarize_sample_errors(e: Dict[str, np.ndarray]) -> Dict[str, float]:
    """per_sample_errors の出力を集約し、combined_error の 95% 信頼区間を付けて返す。"""
    pos_mse = float(e["pos"].mean())
    vel_mse = float(e["vel"].mean())
    mean_dtw = float(e["dtw"].mean())
    per = e["combined"]
    combined = float(per.mean())
    return {
        "pos_mse": round(pos_mse, 7),
        "vel_mse": round(vel_mse, 7),
        "dtw_distance": round(mean_dtw, 6),
        "combined_error": round(combined, 7),
        "combined_ci95": bootstrap_ci95(per),
    }


def evaluate_trajectories(preds: np.ndarray, targets: np.ndarray) -> Dict[str, float]:
    """preds, targets: [N, T, 2]。combined_error の 95% 信頼区間（ブートストラップ）も返す。
    pos/vel/combined の平均は Phase 2 の定義（全要素平均）と一致する（各サンプルの要素数が同じため）。"""
    return summarize_sample_errors(per_sample_errors(preds, targets))


def check_bridge_health(latents: Optional[np.ndarray], vocab_embs: Optional[np.ndarray]) -> Dict:
    """latents: [N, M, D] or None（latent 以外のモード）"""
    if latents is None or latents.size == 0:
        return {
            "collapse_detected": False,
            "text_leakage_detected": False,
            "avg_cosine_sim": None,
            "mean_dim_variance": None,
            "max_vocab_cosine_sim": None,
        }

    flat = latents.reshape(-1, latents.shape[-1]).astype(np.float32)
    if len(flat) > 512:
        idx = np.linspace(0, len(flat) - 1, 512, dtype=int)
        flat = flat[idx]

    dim_var = float(np.var(flat, axis=0).mean())
    norms = np.linalg.norm(flat, axis=1, keepdims=True) + 1e-8
    normed = flat / norms
    sim_mat = normed @ normed.T
    mask = ~np.eye(len(flat), dtype=bool)
    avg_cos = float(sim_mat[mask].mean())
    collapsed = bool((avg_cos > 0.95) or (dim_var < 1e-4) or np.isnan(avg_cos) or np.isnan(dim_var))

    max_vocab_sim = None
    text_leakage = False
    if vocab_embs is not None and vocab_embs.shape[-1] == flat.shape[-1]:
        v_normed = vocab_embs / (np.linalg.norm(vocab_embs, axis=1, keepdims=True) + 1e-8)
        max_vocab_sim = float(np.max(normed[:128] @ v_normed.T, axis=1).mean())
        text_leakage = bool(max_vocab_sim > 0.95)

    return {
        "collapse_detected": collapsed,
        "text_leakage_detected": text_leakage,
        "avg_cosine_sim": round(avg_cos, 4),
        "mean_dim_variance": round(dim_var, 6),
        "max_vocab_cosine_sim": None if max_vocab_sim is None else round(max_vocab_sim, 4),
    }

"""
Phase 2 評価メトリクス計算モジュール:
  - Pos-MSE / Vel-MSE / DTW距離
  - Collapse 検知（分散・コサイン類似度）
  - Text Leakage 検知（潜在クエリと既存語彙埋め込みの最大コサイン類似度）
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


def evaluate_trajectories(preds: np.ndarray, targets: np.ndarray) -> Dict[str, float]:
    """preds, targets: [N, T, 2]"""
    pos_mse = float(np.mean((preds - targets) ** 2))
    pred_vel = preds[:, 1:, :] - preds[:, :-1, :]
    tgt_vel = targets[:, 1:, :] - targets[:, :-1, :]
    vel_mse = float(np.mean((pred_vel - tgt_vel) ** 2))

    dtw_vals = [compute_dtw(p, t) for p, t in zip(preds, targets)]
    mean_dtw = float(np.mean(dtw_vals))

    # 複合誤差: 位置 + 速度(10倍スケール補正) + DTW(0.1倍スケール補正)
    combined_error = pos_mse + 10.0 * vel_mse + 0.1 * mean_dtw
    return {
        "pos_mse": round(pos_mse, 6),
        "vel_mse": round(vel_mse, 6),
        "dtw_distance": round(mean_dtw, 5),
        "combined_error": round(combined_error, 6),
    }


def check_bridge_health(
    latents: Optional[np.ndarray],
    vocab_embs: np.ndarray,
) -> Dict:
    """
    latents: [N, M, D] or None (text_bridge)
    """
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

    # Text Leakage: 既存語彙埋め込みとの最近傍コサイン類似度
    v_norms = np.linalg.norm(vocab_embs, axis=1, keepdims=True) + 1e-8
    v_normed = vocab_embs / v_norms
    # 最大類似度の平均を計測
    cos_to_vocab = normed[:128] @ v_normed.T
    max_vocab_sim = float(np.max(cos_to_vocab, axis=1).mean())
    text_leakage = bool(max_vocab_sim > 0.95)

    return {
        "collapse_detected": collapsed,
        "text_leakage_detected": text_leakage,
        "avg_cosine_sim": round(avg_cos, 4),
        "mean_dim_variance": round(dim_var, 6),
        "max_vocab_cosine_sim": round(max_vocab_sim, 4),
    }

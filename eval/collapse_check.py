"""
Representation Collapse（潜在表現の崩壊）検知モジュール
全ステップの潜在ベクトルが一点に収束していないかを分散とコサイン類似度で判定する。
"""

from typing import Dict, List
import numpy as np


def check_collapse(all_latents: List[List[List[float]]]) -> Dict:
    """
    all_latents: [num_samples][num_steps][hidden_dim]
    """
    vecs = []
    for sample_latents in all_latents:
        for step_vec in sample_latents:
            vecs.append(step_vec)

    if len(vecs) < 4:
        return {
            "collapse_detected": False,
            "avg_cosine_sim": None,
            "mean_dim_variance": None,
            "note": "No latent vectors (text_cot mode or insufficient samples)",
        }

    arr = np.asarray(vecs, dtype=np.float32)
    if len(arr) > 512:
        idx = np.linspace(0, len(arr) - 1, 512, dtype=int)
        arr = arr[idx]

    dim_var = float(np.var(arr, axis=0).mean())

    norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-8
    normed = arr / norms
    sim_matrix = normed @ normed.T
    mask = ~np.eye(len(arr), dtype=bool)
    avg_cos = float(sim_matrix[mask].mean())

    collapsed = (avg_cos > 0.95) or (dim_var < 1e-4) or np.isnan(avg_cos) or np.isnan(dim_var)

    return {
        "collapse_detected": bool(collapsed),
        "avg_cosine_sim": round(avg_cos, 4),
        "mean_dim_variance": round(dim_var, 6),
    }

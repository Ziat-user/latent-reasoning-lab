"""
線形プローブによる Representation Drift（ドリフト減衰率）計測モジュール
各推論ステップ t の潜在ベクトル h_t から、本来辿っているべき中間状態を線形復元できるか測る。
"""

from typing import Dict, List
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split


def compute_graph_drift(
    latents_by_sample: List[List[List[float]]],
    path_nodes_by_sample: List[List[str]],
) -> Dict:
    """
    各潜在ステップ t のベクトルから、対応する中間ノードIDを線形分類し、
    ステップ進行に対する精度低下勾配 (drift_decay_rate) を算出する。
    """
    if not latents_by_sample or len(latents_by_sample[0]) == 0:
        return {"drift_decay_rate": None, "probe_acc_by_step": {}}

    num_steps = len(latents_by_sample[0])
    step_accs = {}

    for t in range(num_steps):
        X, y = [], []
        for latents, path in zip(latents_by_sample, path_nodes_by_sample):
            if len(latents) <= t or len(path) < 2:
                continue
            pos = min(len(path) - 1, int(round((t + 1) / num_steps * (len(path) - 1))))
            X.append(latents[t])
            y.append(path[pos])

        if len(set(y)) < 2 or len(X) < 20:
            continue

        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y)
        try:
            X_tr, X_te, y_tr, y_te = train_test_split(X_arr, y_arr, test_size=0.3, random_state=42)
            clf = LogisticRegression(max_iter=200, C=1.0)
            clf.fit(X_tr, y_tr)
            acc = float(clf.score(X_te, y_te))
            step_accs[str(t + 1)] = round(acc, 4)
        except Exception:
            continue

    if len(step_accs) >= 2:
        xs = np.array([int(k) for k in step_accs.keys()], dtype=np.float32)
        ys = np.array(list(step_accs.values()), dtype=np.float32)
        slope = float(np.polyfit(xs, ys, 1)[0])
        decay_rate = round(slope, 5)
    else:
        decay_rate = None

    return {
        "drift_decay_rate": decay_rate,
        "probe_acc_by_step": step_accs,
    }

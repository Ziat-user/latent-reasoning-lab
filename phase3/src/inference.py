"""
eval/eval_p3.py から呼び出される Phase 3 統一推論インターフェース
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from src.bridge_model import LEGACY_SPECIAL_TOKENS, InstructedBridgeModel


class BridgeRunner:
    def __init__(self, checkpoint_dir: str):
        payload = torch.load(Path(checkpoint_dir) / "checkpoint.pt", map_location="cpu", weights_only=False)
        self.cfg = payload["cfg"]
        self.train_status = payload.get("status", "UNKNOWN")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        state = payload["model_state_dict"]
        if "special_tokens" not in self.cfg["model"]:
            # Run 0（p3_000〜p3_004）の旧チェックポイント: 特殊トークンを追加した語彙で保存されている
            self.cfg["model"]["special_tokens"] = list(LEGACY_SPECIAL_TOKENS)
        if self.cfg["bridge"].get("mode") != "latent_bridge":
            # 旧チェックポイントは使われない Perceiver エンコーダも保存している
            state = {k: v for k, v in state.items() if not k.startswith("motion_encoder.")}
        self.model = InstructedBridgeModel(self.cfg).to(self.device)
        self.model.load_state_dict(state, strict=True)
        self.model.eval()

    @torch.no_grad()
    def predict_batch(self, batch: List[Dict]) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        t = lambda k: torch.tensor([x[k] for x in batch], dtype=torch.float32, device=self.device)  # noqa: E731
        out = self.model(
            t("ref_traj"),
            [x["instruction"] for x in batch],
            [x["nuance_caption"] for x in batch],
            t("target_start"),
            t("target_goal"),
        )
        pred = out["pred_traj"].float().cpu().numpy()
        lat = out["bridge_latents"].float().cpu().numpy() if out["bridge_latents"] is not None else None
        return pred, lat

    @torch.no_grad()
    def get_vocab_embeddings(self) -> Optional[np.ndarray]:
        """Text Leakage 検知用の語彙埋め込み（最大 4096 語）。LLM を持たないモードでは None"""
        if self.model.backbone is None:
            return None
        emb = self.model.backbone.get_input_embeddings().weight.detach().float().cpu().numpy()
        if len(emb) > 4096:
            emb = emb[np.linspace(0, len(emb) - 1, 4096, dtype=int)]
        return emb

    @property
    def mode(self) -> str:
        return self.cfg["bridge"].get("mode", "latent_bridge")

    @property
    def seed(self) -> int:
        return int(self.cfg["training"].get("seed", 0))

    @property
    def num_latent_queries(self) -> int:
        return int(self.cfg["bridge"].get("num_latent_queries", 0)) if self.mode == "latent_bridge" else 0

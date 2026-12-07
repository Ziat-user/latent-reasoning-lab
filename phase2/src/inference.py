"""
eval/eval_p2.py から呼び出される Phase 2 統一推論インターフェース
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch

from src.bridge_model import LatentBridgeModel


class BridgeRunner:
    def __init__(self, checkpoint_dir: str):
        ckpt_path = Path(checkpoint_dir) / "checkpoint.pt"
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.cfg = payload["cfg"]
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model = LatentBridgeModel(self.cfg).to(self.device)
        self.model.load_state_dict(payload["model_state_dict"], strict=False)
        self.model.eval()

    @torch.no_grad()
    def predict_batch(self, batch: List[Dict]) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        ref_traj = torch.tensor([x["ref_traj"] for x in batch], dtype=torch.float32, device=self.device)
        tgt_start = torch.tensor([x["target_start"] for x in batch], dtype=torch.float32, device=self.device)
        tgt_goal = torch.tensor([x["target_goal"] for x in batch], dtype=torch.float32, device=self.device)
        prompts = [x["cond_prompt"] for x in batch]
        captions = [x["nuance_caption"] for x in batch]

        out = self.model(ref_traj, prompts, captions, tgt_start, tgt_goal)
        pred_np = out["pred_traj"].float().cpu().numpy()
        lat_np = out["bridge_latents"].float().cpu().numpy() if out["bridge_latents"] is not None else None
        return pred_np, lat_np

    @torch.no_grad()
    def get_vocab_embeddings(self) -> np.ndarray:
        """Text Leakage 検知用に語彙埋め込み行列のサブセット（最大4096語）を返す"""
        if self.model.backbone is None:  # mlp_direct: LLM なし（潜在も無いので健全性検査は素通り）
            return np.zeros((1, 1), dtype=np.float32)
        emb =self.model.backbone.get_input_embeddings().weight.detach().float().cpu().numpy()
        if len(emb) > 4096:
            idx = np.linspace(0, len(emb) - 1, 4096, dtype=int)
            return emb[idx]
        return emb

    @property
    def mode(self) -> str:
        return self.cfg["bridge"].get("mode", "latent_bridge")

    @property
    def num_latent_queries(self) -> int:
        return int(self.cfg["bridge"].get("num_latent_queries", 0)) if self.mode == "latent_bridge" else 0

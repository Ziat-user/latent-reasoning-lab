"""
eval/eval.py から呼び出される統一推論インターフェース
"""

from pathlib import Path
from typing import List, Tuple
import torch

from src.model import CoconutLatentWrapper


class LatentRunner:
    def __init__(self, checkpoint_dir: str):
        ckpt_path = Path(checkpoint_dir) / "checkpoint.pt"
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.cfg = payload["cfg"]
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model = CoconutLatentWrapper(self.cfg).to(self.device)
        self.model.load_state_dict(payload["model_state_dict"], strict=False)
        self.model.eval()

    def predict(self, prompt: str, max_new_tokens: int = 64) -> Tuple[str, List[List[float]]]:
        return self.model.generate_coconut(prompt, max_new_tokens=max_new_tokens)

    @property
    def mode(self) -> str:
        return self.cfg["latent"].get("mode", "coconut")

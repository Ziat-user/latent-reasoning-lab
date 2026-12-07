"""
Motion Encoder + Perceiver Resampler 圧縮器
可変長または高次元のモーション系列を、固定長 M 個の潜在クエリ [B, M, D_llm] へ変換する。
"""

import torch
import torch.nn as nn


class MotionPerceiverEncoder(nn.Module):
    def __init__(
        self,
        out_dim: int,
        num_queries: int = 16,
        enc_dim: int = 256,
        num_layers: int = 2,
        num_heads: int = 4,
    ):
        super().__init__()
        self.num_queries = num_queries
        # 入力特徴: (x, y, vx, vy, ax, ay, t_norm) = 7次元
        self.in_proj = nn.Sequential(
            nn.Linear(7, enc_dim),
            nn.SiLU(),
            nn.Linear(enc_dim, enc_dim),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=enc_dim,
            nhead=num_heads,
            dim_feedforward=enc_dim * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)

        # Perceiver Resampler: 固定長 M 個の学習可能クエリで Cross-Attention 圧縮
        self.latents = nn.Parameter(torch.randn(1, num_queries, enc_dim) * 0.02)
        self.cross_attn = nn.MultiheadAttention(enc_dim, num_heads, batch_first=True)
        self.norm_q = nn.LayerNorm(enc_dim)
        self.norm_kv = nn.LayerNorm(enc_dim)
        self.ffn = nn.Sequential(
            nn.LayerNorm(enc_dim),
            nn.Linear(enc_dim, enc_dim * 2),
            nn.GELU(),
            nn.Linear(enc_dim * 2, enc_dim),
        )

        # LLM 埋め込み空間への射影層
        self.to_llm = nn.Sequential(
            nn.LayerNorm(enc_dim),
            nn.Linear(enc_dim, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )

    def _build_features(self, traj: torch.Tensor) -> torch.Tensor:
        """[B, T, 2] -> 位置・速度・加速度・正規化時刻 [B, T, 7]"""
        bsz, seq_len, _ = traj.shape
        # 始点基準の相対座標へ正規化（位置不変なニュアンス抽出を助ける）
        rel = traj - traj[:, :1, :]
        vel = torch.zeros_like(rel)
        vel[:, 1:, :] = rel[:, 1:, :] - rel[:, :-1, :]
        acc = torch.zeros_like(rel)
        acc[:, 1:, :] = vel[:, 1:, :] - vel[:, :-1, :]
        t_norm = torch.linspace(0.0, 1.0, seq_len, device=traj.device, dtype=traj.dtype).view(1, seq_len, 1).expand(bsz, seq_len, 1)
        return torch.cat([rel, vel, acc, t_norm], dim=-1)

    def forward(self, ref_traj: torch.Tensor) -> torch.Tensor:
        feats = self._build_features(ref_traj)
        h = self.in_proj(feats)
        h = self.temporal_encoder(h)

        q = self.latents.expand(ref_traj.shape[0], -1, -1)
        attn_out, _ = self.cross_attn(self.norm_q(q), self.norm_kv(h), self.norm_kv(h))
        q = q + attn_out
        q = q + self.ffn(q)
        return self.to_llm(q)

"""
Motion Encoder + Perceiver Resampler 圧縮器
可変長または高次元のモーション系列を、固定長 M 個の潜在クエリ [B, M, D_llm] へ変換する。
"""

import math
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
        # 入力特徴: 正規化ローカル座標(s, l, s-t, ds, dl, d2s, d2l, speed, t) = 9次元
        #           + 時刻フーリエ特徴 (k=1..4 の sin/cos) = 8次元 -> 計17次元
        self.in_proj = nn.Sequential(
            nn.Linear(17, enc_dim),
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
        """[B, T, 2] -> 回転・スケール・平行移動不変なローカル運動学特徴＋フーリエ時刻 [B, T, 17]"""
        bsz, seq_len, _ = traj.shape
        start = traj[:, :1, :]
        goal = traj[:, -1:, :]
        chord = goal - start  # [B, 1, 2]
        length = torch.linalg.norm(chord, dim=-1, keepdim=True).clamp(min=1e-5)  # [B, 1, 1]
        u = chord / length  # 単位接線 [B, 1, 2]
        n = torch.stack([-u[..., 1], u[..., 0]], dim=-1)  # 単位法線 [B, 1, 2]

        rel = traj - start  # [B, T, 2]
        s = (rel * u).sum(dim=-1, keepdim=True) / length  # [B, T, 1], s(0)=0, s(1)=1
        lat = (rel * n).sum(dim=-1, keepdim=True) / length  # [B, T, 1], l(0)=0, l(1)=0

        t_norm = (
            torch.linspace(0.0, 1.0, seq_len, device=traj.device, dtype=traj.dtype)
            .view(1, seq_len, 1)
            .expand(bsz, seq_len, 1)
        )
        s_dev = s - t_norm

        dt_scale = float(max(1, seq_len - 1))
        ds = torch.zeros_like(s)
        ds[:, 1:, :] = (s[:, 1:, :] - s[:, :-1, :]) * dt_scale
        ds[:, 0, :] = ds[:, 1, :]
        dl = torch.zeros_like(lat)
        dl[:, 1:, :] = (lat[:, 1:, :] - lat[:, :-1, :]) * dt_scale
        dl[:, 0, :] = dl[:, 1, :]

        d2s = torch.zeros_like(s)
        d2s[:, 1:, :] = (ds[:, 1:, :] - ds[:, :-1, :]) * (dt_scale * 0.1)
        d2l = torch.zeros_like(lat)
        d2l[:, 1:, :] = (dl[:, 1:, :] - dl[:, :-1, :]) * (dt_scale * 0.1)

        speed = torch.sqrt(ds * ds + dl * dl + 1e-8)

        fourier = []
        for k in (1.0, 2.0, 3.0, 4.0):
            ang = 2.0 * math.pi * k * t_norm
            fourier.append(torch.sin(ang))
            fourier.append(torch.cos(ang))

        return torch.cat([s, lat, s_dev, ds, dl, d2s, d2l, speed, t_norm] + fourier, dim=-1)

    def forward(self, ref_traj: torch.Tensor) -> torch.Tensor:
        feats = self._build_features(ref_traj)
        h = self.in_proj(feats)
        h = self.temporal_encoder(h)

        q = self.latents.expand(ref_traj.shape[0], -1, -1)
        attn_out, _ = self.cross_attn(self.norm_q(q), self.norm_kv(h), self.norm_kv(h))
        q = q + attn_out
        q = q + self.ffn(q)
        return self.to_llm(q)

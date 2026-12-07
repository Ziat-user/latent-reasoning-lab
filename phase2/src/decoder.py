"""
連続軌道デコーダ (MLP / Conv1D / Flow Matching 切替可能)
LLM の最終潜在ベクトルとターゲット始点・終点から 32x2 の連続軌道を復元する。
"""

import torch
import torch.nn as nn


class ContinuousMotionDecoder(nn.Module):
    def __init__(
        self,
        in_dim: int,
        num_frames: int = 32,
        decoder_type: str = "mlp",
        hidden_dim: int = 512,
        flow_steps: int = 8,
    ):
        super().__init__()
        self.num_frames = num_frames
        self.decoder_type = decoder_type
        self.flow_steps = flow_steps

        # 条件 (target_start: 2, target_goal: 2) を結合してデコード
        cond_in = in_dim + 4

        if decoder_type == "conv1d":
            self.seed_proj = nn.Linear(cond_in, hidden_dim * (num_frames // 4))
            self.net = nn.Sequential(
                nn.ConvTranspose1d(hidden_dim, hidden_dim // 2, kernel_size=4, stride=2, padding=1),
                nn.GELU(),
                nn.ConvTranspose1d(hidden_dim // 2, hidden_dim // 4, kernel_size=4, stride=2, padding=1),
                nn.GELU(),
                nn.Conv1d(hidden_dim // 4, 2, kernel_size=3, padding=1),
            )
        elif decoder_type == "flow":
            # 軽量 Flow Matching 速度場ネットワーク v_theta(x_t, t, cond)
            self.flow_net = nn.Sequential(
                nn.Linear(num_frames * 2 + 1 + cond_in, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, num_frames * 2),
            )
        else:
            # デフォルト: 残差付き MLP デコーダ
            self.net = nn.Sequential(
                nn.LayerNorm(cond_in),
                nn.Linear(cond_in, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, num_frames * 2),
            )

    def _linear_baseline(self, start: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        """始点から終点への直線補間 [B, T, 2]"""
        t = torch.linspace(0.0, 1.0, self.num_frames, device=start.device, dtype=start.dtype).view(1, self.num_frames, 1)
        return start.unsqueeze(1) * (1.0 - t) + goal.unsqueeze(1) * t

    def forward(
        self,
        latent_vec: torch.Tensor,
        target_start: torch.Tensor,
        target_goal: torch.Tensor,
    ) -> torch.Tensor:
        """直接回帰モード (mlp / conv1d) の順伝播。直線補間に対する残差を予測する。"""
        cond = torch.cat([latent_vec, target_start, target_goal], dim=-1)
        base = self._linear_baseline(target_start, target_goal)

        if self.decoder_type == "conv1d":
            h = self.seed_proj(cond).view(cond.shape[0], -1, self.num_frames // 4)
            delta = self.net(h).transpose(1, 2)
        elif self.decoder_type == "flow":
            return self.sample_flow(latent_vec, target_start, target_goal)
        else:
            delta = self.net(cond).view(cond.shape[0], self.num_frames, 2)

        return base + delta

    def flow_matching_loss(
        self,
        latent_vec: torch.Tensor,
        target_start: torch.Tensor,
        target_goal: torch.Tensor,
        target_traj: torch.Tensor,
    ) -> torch.Tensor:
        """Rectified Flow Matching 学習ロス"""
        bsz = latent_vec.shape[0]
        base = self._linear_baseline(target_start, target_goal)
        x1 = (target_traj - base).reshape(bsz, -1)
        x0 = torch.randn_like(x1)
        t = torch.rand(bsz, 1, device=x1.device, dtype=x1.dtype)
        xt = (1.0 - t) * x0 + t * x1
        v_target = x1 - x0

        cond = torch.cat([latent_vec, target_start, target_goal], dim=-1)
        v_pred = self.flow_net(torch.cat([xt, t, cond], dim=-1))
        return torch.mean((v_pred - v_target) ** 2)

    @torch.no_grad()
    def sample_flow(
        self,
        latent_vec: torch.Tensor,
        target_start: torch.Tensor,
        target_goal: torch.Tensor,
    ) -> torch.Tensor:
        bsz = latent_vec.shape[0]
        base = self._linear_baseline(target_start, target_goal)
        # 再現性のためゼロ初期値（または固定ノイズ）からオイラー積分
        x = torch.zeros(bsz, self.num_frames * 2, device=latent_vec.device, dtype=latent_vec.dtype)
        cond = torch.cat([latent_vec, target_start, target_goal], dim=-1)
        dt = 1.0 / self.flow_steps
        for step in range(self.flow_steps):
            t = torch.full((bsz, 1), step * dt, device=latent_vec.device, dtype=latent_vec.dtype)
            v = self.flow_net(torch.cat([x, t, cond], dim=-1))
            x = x + v * dt
        return base + x.view(bsz, self.num_frames, 2)

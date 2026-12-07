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

    def _boundary_mask(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """t=0, t=T-1 を厳密に 0 とし始点・終点の境界条件を構造的に保証するマスク [1, T, 1]"""
        mask = torch.ones((1, self.num_frames, 1), device=device, dtype=dtype)
        mask[:, 0, :] = 0.0
        mask[:, -1, :] = 0.0
        return mask

    def _local_to_global(
        self,
        local_delta: torch.Tensor,
        start: torch.Tensor,
        goal: torch.Tensor,
    ) -> torch.Tensor:
        """ローカル残差 (delta_s, lateral) [B, T, 2] をターゲット弦座標系から絶対 (x, y) へ厳密射影"""
        bmask = self._boundary_mask(start.device, start.dtype)
        local_delta = local_delta * bmask
        t = torch.linspace(0.0, 1.0, self.num_frames, device=start.device, dtype=start.dtype).view(1, self.num_frames, 1)
        s = t + local_delta[..., 0:1]
        lat = local_delta[..., 1:2]

        chord = (goal - start).unsqueeze(1)  # [B, 1, 2]
        dx = chord[..., 0:1]
        dy = chord[..., 1:2]
        sx = start[:, 0:1].unsqueeze(1)
        sy = start[:, 1:2].unsqueeze(1)
        px = sx + dx * s + (-dy) * lat
        py = sy + dy * s + dx * lat
        return torch.cat([px, py], dim=-1)

    def _global_to_local_delta(
        self,
        traj: torch.Tensor,
        start: torch.Tensor,
        goal: torch.Tensor,
    ) -> torch.Tensor:
        """絶対軌道 [B, T, 2] をターゲット弦座標系のローカル残差 (delta_s, lateral) へ逆変換"""
        chord = (goal - start).unsqueeze(1)  # [B, 1, 2]
        len_sq = (chord * chord).sum(dim=-1, keepdim=True).clamp(min=1e-8)
        dx = chord[..., 0:1]
        dy = chord[..., 1:2]
        rel = traj - start.unsqueeze(1)
        s = (rel[..., 0:1] * dx + rel[..., 1:2] * dy) / len_sq
        lat = (-rel[..., 0:1] * dy + rel[..., 1:2] * dx) / len_sq
        t = torch.linspace(0.0, 1.0, self.num_frames, device=start.device, dtype=start.dtype).view(1, self.num_frames, 1)
        return torch.cat([s - t, lat], dim=-1)

    def forward(
        self,
        latent_vec: torch.Tensor,
        target_start: torch.Tensor,
        target_goal: torch.Tensor,
    ) -> torch.Tensor:
        """直接回帰モード (mlp / conv1d) の順伝播。ローカル弦座標の残差を予測し境界条件を満たす。"""
        cond = torch.cat([latent_vec, target_start, target_goal], dim=-1)

        if self.decoder_type == "conv1d":
            h = self.seed_proj(cond).view(cond.shape[0], -1, self.num_frames // 4)
            local_delta = self.net(h).transpose(1, 2)
        elif self.decoder_type == "flow":
            return self.sample_flow(latent_vec, target_start, target_goal)
        else:
            local_delta = self.net(cond).view(cond.shape[0], self.num_frames, 2)

        return self._local_to_global(local_delta, target_start, target_goal)

    def flow_matching_loss(
        self,
        latent_vec: torch.Tensor,
        target_start: torch.Tensor,
        target_goal: torch.Tensor,
        target_traj: torch.Tensor,
    ) -> torch.Tensor:
        """Rectified Flow Matching 学習ロス（ローカル弦座標系）"""
        bsz = latent_vec.shape[0]
        x1 = self._global_to_local_delta(target_traj, target_start, target_goal).reshape(bsz, -1)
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
        x = torch.zeros(bsz, self.num_frames * 2, device=latent_vec.device, dtype=latent_vec.dtype)
        cond = torch.cat([latent_vec, target_start, target_goal], dim=-1)
        dt = 1.0 / self.flow_steps
        for step in range(self.flow_steps):
            t = torch.full((bsz, 1), step * dt, device=latent_vec.device, dtype=latent_vec.dtype)
            v = self.flow_net(torch.cat([x, t, cond], dim=-1))
            x = x + v * dt
        return self._local_to_global(x.view(bsz, self.num_frames, 2), target_start, target_goal)

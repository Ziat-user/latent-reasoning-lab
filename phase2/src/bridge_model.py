"""
Phase 2 統合モデル:
  - text_bridge         : [Nuance Caption + Condition Prompt] -> Qwen2.5-0.5B -> Continuous Decoder
  - text_numeric_bridge : [ref_traj の座標列を数値テキスト化 + Condition Prompt] -> Qwen2.5-0.5B -> Continuous Decoder
                          （言語経由でも情報を落とさない場合のテキスト側の上限を測る対照）
  - latent_bridge       : [MotionEncoder(ref_traj) -> M latent tokens] + [Condition Prompt] -> Qwen2.5-0.5B (+ K latent steps) -> Continuous Decoder
  - mlp_direct          : [ref_traj の正規化運動学特徴 -> MLP] -> Continuous Decoder（LLM を使わない対照）

同じデコーダ・同じバックボーンを使い、参照モーションの伝達経路だけが
「テキスト経由」か「非言語潜在ベクトル経由」かで異なる純粋な対照実験を実現する。
"""

from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from src.decoder import ContinuousMotionDecoder
from src.encoder import MotionPerceiverEncoder

SPECIAL_TOKENS = ["<bom>", "<eom>", "<bot>", "<eot>"]


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * norm * self.weight


class LatentBridgeModel(nn.Module):
    def __init__(self, cfg: Dict):
        super().__init__()
        self.cfg = cfg
        model_name = cfg["model"]["base_model"]
        dtype = torch.bfloat16 if cfg["model"].get("dtype", "bfloat16") == "bfloat16" else torch.float16

        bcfg = cfg["bridge"]
        self.mode = bcfg.get("mode", "latent_bridge")
        self.num_latent_queries = int(bcfg.get("num_latent_queries", 16))
        self.num_latent_steps = int(bcfg.get("num_latent_steps", 4))
        self.decoder_type = bcfg.get("decoder_type", "mlp")
        self.residual_alpha = float(bcfg.get("residual_alpha", 0.7))

        if self.mode == "mlp_direct":
            # LLM を一切使わない対照: バックボーンは読み込まず、デコーダ入力次元だけ揃える
            self.tokenizer = None
            self.backbone = None
            hidden_size = AutoConfig.from_pretrained(model_name, trust_remote_code=True).hidden_size
            embed_rms = 1.0
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.padding_side = "left"
            self.tokenizer.add_special_tokens({"additional_special_tokens": SPECIAL_TOKENS})

            self.backbone = AutoModelForCausalLM.from_pretrained(
                model_name,
                dtype=dtype,
                trust_remote_code=True,
            )
            self.backbone.resize_token_embeddings(len(self.tokenizer))

            if cfg["model"].get("freeze_backbone", False):
                for p in self.backbone.parameters():
                    p.requires_grad = False

            hidden_size = self.backbone.config.hidden_size
            embed_rms = (
                self.backbone.get_input_embeddings()
                .weight.detach()
                .float()
                .pow(2)
                .mean()
                .sqrt()
                .item()
            )

        self.motion_encoder = MotionPerceiverEncoder(
            out_dim=hidden_size,
            num_queries=self.num_latent_queries,
            enc_dim=int(bcfg.get("encoder_dim", 256)),
            num_layers=int(bcfg.get("encoder_layers", 2)),
        )
        self.bridge_norm = RMSNorm(hidden_size)
        self.bridge_scale = nn.Parameter(torch.tensor(0.15, dtype=torch.float32))
        self.step_norm = RMSNorm(hidden_size)
        self.step_scale = nn.Parameter(torch.tensor(embed_rms, dtype=torch.float32))
        self.readout_proj = nn.Sequential(
            nn.LayerNorm(hidden_size * 3),
            nn.Linear(hidden_size * 3, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.motion_decoder = ContinuousMotionDecoder(
            in_dim=hidden_size,
            num_frames=int(bcfg.get("num_frames", 32)),
            decoder_type=self.decoder_type,
            flow_steps=int(bcfg.get("flow_steps", 8)),
        )

        if self.mode == "mlp_direct":
            # 正規化運動学特徴 [T, 17] を平坦化して MLP で LLM 隠れ次元へ写像（latent_bridge と同じ特徴を使う）
            num_frames = int(bcfg.get("num_frames", 32))
            mlp_dim = int(bcfg.get("mlp_hidden_dim", 1024))
            self.direct_mlp = nn.Sequential(
                nn.LayerNorm(num_frames * 17),
                nn.Linear(num_frames * 17, mlp_dim),
                nn.GELU(),
                nn.Linear(mlp_dim, mlp_dim),
                nn.GELU(),
                nn.Linear(mlp_dim, hidden_size),
            )

    @staticmethod
    def format_ref_traj(ref_traj: torch.Tensor, decimals: int = 3) -> List[str]:
        """[B, T, 2] -> 'Reference trajectory: (x,y) (x,y) ...' の数値テキスト"""
        out = []
        for traj in ref_traj.tolist():
            pts = " ".join(f"({x:.{decimals}f},{y:.{decimals}f})" for x, y in traj)
            out.append(f"Reference trajectory ({len(traj)} frames): {pts}")
        return out

    def _decode(
        self,
        final_h_f32: torch.Tensor,
        target_start: torch.Tensor,
        target_goal: torch.Tensor,
        target_traj: Optional[torch.Tensor],
        bridge_latents: Optional[torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        t_start_f32 = target_start.float()
        t_goal_f32 = target_goal.float()
        if self.decoder_type == "flow" and target_traj is not None and self.training:
            flow_loss = self.motion_decoder.flow_matching_loss(
                final_h_f32, t_start_f32, t_goal_f32, target_traj.float()
            )
            return {"pred_traj": None, "flow_loss": flow_loss, "bridge_latents": bridge_latents}
        pred_traj = self.motion_decoder(final_h_f32, t_start_f32, t_goal_f32)
        return {"pred_traj": pred_traj, "flow_loss": None, "bridge_latents": bridge_latents}

    def forward(
        self,
        ref_traj: torch.Tensor,
        prompts: List[str],
        captions: List[str],
        target_start: torch.Tensor,
        target_goal: torch.Tensor,
        target_traj: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if self.mode == "mlp_direct":
            feats = self.motion_encoder._build_features(ref_traj.float())  # [B, T, 17]
            final_h_f32 = self.direct_mlp(feats.flatten(1))
            return self._decode(final_h_f32, target_start, target_goal, target_traj, None)

        device = ref_traj.device
        dtype = next(self.backbone.parameters()).dtype
        embed_layer = self.backbone.get_input_embeddings()
        bsz = ref_traj.shape[0]

        if self.mode in ("text_bridge", "text_numeric_bridge"):
            if self.mode == "text_bridge":
                full_texts = [f"Reference nuance: {cap}. {pr}" for cap, pr in zip(captions, prompts)]
            else:
                full_texts = [f"{ref}. {pr}" for ref, pr in zip(self.format_ref_traj(ref_traj), prompts)]
            toks = self.tokenizer(full_texts, return_tensors="pt", padding=True, truncation=True).to(device)
            inputs_embeds = embed_layer(toks.input_ids)
            attn_mask = toks.attention_mask
            bridge_latents = None
        else:
            # 非言語ブリッジ: テキストキャプションは一切使わず ref_traj を直接エンコード
            raw_latents = self.motion_encoder(ref_traj.float())  # [B, M, D]
            bridge_latents = (self.bridge_norm(raw_latents) * self.bridge_scale).to(dtype)
            toks = self.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to(device)
            prompt_embeds = embed_layer(toks.input_ids)
            # 左パディング済みプロンプトの後にブリッジ潜在列を配置し、因果注意で条件を参照可能にする
            inputs_embeds = torch.cat([prompt_embeds, bridge_latents], dim=1)
            bridge_mask = torch.ones((bsz, self.num_latent_queries), dtype=toks.attention_mask.dtype, device=device)
            attn_mask = torch.cat([toks.attention_mask, bridge_mask], dim=1)

        # LLM バックボーン (backbone.model + KVキャッシュでlm_head回避・高速化) + K ステップの連続潜在思考
        steps = self.num_latent_steps if self.mode == "latent_bridge" else 1
        cur_mask = attn_mask
        ones_col = torch.ones((bsz, 1), dtype=cur_mask.dtype, device=device)

        out = self.backbone.model(
            inputs_embeds=inputs_embeds,
            attention_mask=cur_mask,
            use_cache=True,
        )
        cache = out.past_key_values
        prefill_hidden = out.last_hidden_state
        if self.mode == "latent_bridge":
            bridge_out_mean = prefill_hidden[:, -self.num_latent_queries :, :].float().mean(dim=1)
        else:
            bridge_out_mean = prefill_hidden[:, -1, :].float()

        h_t = prefill_hidden[:, -1:, :]
        prev_e = inputs_embeds[:, -1:, :]
        thought_states: List[torch.Tensor] = [h_t.squeeze(1).float()]

        for step in range(steps - 1):
            z = self.step_norm(h_t.float()) * self.step_scale
            next_e = (self.residual_alpha * z + (1.0 - self.residual_alpha) * prev_e.float()).to(dtype)
            prev_e = next_e
            cur_mask = torch.cat([cur_mask, ones_col], dim=1)
            out = self.backbone.model(
                inputs_embeds=next_e,
                attention_mask=cur_mask,
                past_key_values=cache,
                use_cache=True,
            )
            cache = out.past_key_values
            h_t = out.last_hidden_state[:, -1:, :]
            thought_states.append(h_t.squeeze(1).float())

        h_last_f32 = thought_states[-1]
        h_thought_mean = torch.stack(thought_states, dim=1).mean(dim=1)
        if self.mode == "latent_bridge":
            final_h_f32 = h_last_f32 + self.readout_proj(
                torch.cat([bridge_out_mean, h_thought_mean, h_last_f32], dim=-1)
            )
        else:
            final_h_f32 = h_last_f32

        return self._decode(final_h_f32, target_start, target_goal, target_traj, bridge_latents)

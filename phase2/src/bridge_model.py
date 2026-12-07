"""
Phase 2 統合モデル:
  - text_bridge   : [Nuance Caption + Condition Prompt] -> Qwen2.5-0.5B -> Continuous Decoder
  - latent_bridge : [MotionEncoder(ref_traj) -> M latent tokens] + [Condition Prompt] -> Qwen2.5-0.5B (+ K latent steps) -> Continuous Decoder

同じデコーダ・同じバックボーンを使い、参照モーションの伝達経路だけが
「テキスト経由」か「非言語潜在ベクトル経由」かで異なる純粋な対照実験を実現する。
"""

from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.decoder import ContinuousMotionDecoder
from src.encoder import MotionPerceiverEncoder

SPECIAL_TOKENS = ["<bom>", "<eom>", "<bot>", "<eot>"]


class LatentBridgeModel(nn.Module):
    def __init__(self, cfg: Dict):
        super().__init__()
        self.cfg = cfg
        model_name = cfg["model"]["base_model"]
        dtype = torch.bfloat16 if cfg["model"].get("dtype", "bfloat16") == "bfloat16" else torch.float16

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.add_special_tokens({"additional_special_tokens": SPECIAL_TOKENS})

        self.backbone = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            trust_remote_code=True,
        )
        self.backbone.resize_token_embeddings(len(self.tokenizer))

        if cfg["model"].get("freeze_backbone", False):
            for p in self.backbone.parameters():
                p.requires_grad = False

        hidden_size = self.backbone.config.hidden_size
        bcfg = cfg["bridge"]
        self.mode = bcfg.get("mode", "latent_bridge")
        self.num_latent_queries = int(bcfg.get("num_latent_queries", 16))
        self.num_latent_steps = int(bcfg.get("num_latent_steps", 4))
        self.decoder_type = bcfg.get("decoder_type", "mlp")

        self.motion_encoder = MotionPerceiverEncoder(
            out_dim=hidden_size,
            num_queries=self.num_latent_queries,
            enc_dim=int(bcfg.get("encoder_dim", 256)),
            num_layers=int(bcfg.get("encoder_layers", 2)),
        )
        self.step_norm = nn.LayerNorm(hidden_size)
        self.motion_decoder = ContinuousMotionDecoder(
            in_dim=hidden_size,
            num_frames=int(bcfg.get("num_frames", 32)),
            decoder_type=self.decoder_type,
            flow_steps=int(bcfg.get("flow_steps", 8)),
        )

    def forward(
        self,
        ref_traj: torch.Tensor,
        prompts: List[str],
        captions: List[str],
        target_start: torch.Tensor,
        target_goal: torch.Tensor,
        target_traj: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        device = ref_traj.device
        dtype = next(self.backbone.parameters()).dtype
        embed_layer = self.backbone.get_input_embeddings()

        if self.mode == "text_bridge":
            full_texts = [f"Reference nuance: {cap}. {pr}" for cap, pr in zip(captions, prompts)]
            toks = self.tokenizer(full_texts, return_tensors="pt", padding=True, truncation=True).to(device)
            inputs_embeds = embed_layer(toks.input_ids)
            attn_mask = toks.attention_mask
            bridge_latents = None
        else:
            # 非言語ブリッジ: テキストキャプションは一切使わず ref_traj を直接エンコード
            bridge_latents = self.motion_encoder(ref_traj.float()).to(dtype)  # [B, M, D]
            toks = self.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to(device)
            prompt_embeds = embed_layer(toks.input_ids)
            inputs_embeds = torch.cat([bridge_latents, prompt_embeds], dim=1)
            prefix_mask = torch.ones((ref_traj.shape[0], self.num_latent_queries), dtype=toks.attention_mask.dtype, device=device)
            attn_mask = torch.cat([prefix_mask, toks.attention_mask], dim=1)

        # LLM バックボーン + K ステップの連続潜在思考
        cur_embeds = inputs_embeds
        cur_mask = attn_mask
        steps = self.num_latent_steps if self.mode == "latent_bridge" else 1

        final_h = None
        for _ in range(steps):
            out = self.backbone(
                inputs_embeds=cur_embeds,
                attention_mask=cur_mask,
                output_hidden_states=True,
                use_cache=False,
            )
            h_last = out.hidden_states[-1][:, -1:, :]
            final_h = h_last.squeeze(1)
            if steps > 1:
                next_e = self.step_norm(h_last.float()).to(dtype)
                cur_embeds = torch.cat([cur_embeds, next_e], dim=1)
                one_mask = torch.ones((cur_mask.shape[0], 1), dtype=cur_mask.dtype, device=device)
                cur_mask = torch.cat([cur_mask, one_mask], dim=1)

        final_h_f32 = final_h.float()
        t_start_f32 = target_start.float()
        t_goal_f32 = target_goal.float()

        if self.decoder_type == "flow" and target_traj is not None and self.training:
            flow_loss = self.motion_decoder.flow_matching_loss(
                final_h_f32, t_start_f32, t_goal_f32, target_traj.float()
            )
            return {
                "pred_traj": None,
                "flow_loss": flow_loss,
                "bridge_latents": bridge_latents,
            }

        pred_traj = self.motion_decoder(final_h_f32, t_start_f32, t_goal_f32)
        return {
            "pred_traj": pred_traj,
            "flow_loss": None,
            "bridge_latents": bridge_latents,
        }

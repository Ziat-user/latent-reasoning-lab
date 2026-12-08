"""
Phase 3 統合モデル: 言語指示つきニュアンス転写

  - latent_bridge : [Instruction + Target 条件プロンプト] + [MotionEncoder(ref_traj) -> M latent tokens]
                    -> Qwen2.5-0.5B (+ K latent steps) -> Continuous Decoder   （提案手法。Phase 2 p2_006 構成）
  - text_bridge   : [粗いキャプション + Instruction + Target 条件プロンプト] -> Qwen2.5-0.5B -> Continuous Decoder
  - mlp_bow       : [ref の正規化運動学特徴 -> MLP] + [指示の単語袋埋め込み（ゼロから学習）] -> MLP -> Continuous Decoder
                    （LLM なし対照）
  - mlp_frozen_lm : [ref の正規化運動学特徴 -> MLP] + [凍結 LLM による指示文の平均プーリング埋め込み] -> MLP -> Continuous Decoder
                    （LLM を「指示文のエンコーダ」としてだけ使う対照。ref は LLM を通らない）

デコーダ・運動学特徴は全モード共通。違いは「参照モーションと指示をどこで統合するか」だけ。
"""

from typing import Dict, List, Optional

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from src.decoder import ContinuousMotionDecoder
from src.encoder import NUM_FEATS, MotionPerceiverEncoder, build_motion_features

MODES = ("latent_bridge", "text_bridge", "mlp_bow", "mlp_frozen_lm")
LLM_MODES = ("latent_bridge", "text_bridge")
# Run 0（p3_000〜p3_004）のチェックポイントは、使われない特殊トークンを語彙に追加して保存されている。
# 新しい設定では model.special_tokens を空にする。旧チェックポイントの読み込み時は inference.py がこの値を補う。
LEGACY_SPECIAL_TOKENS = ["<bom>", "<eom>", "<bot>", "<eot>"]


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * norm * self.weight


def build_prompt(instruction: str, start: List[float], goal: List[float]) -> str:
    return (
        f"[TASK:INSTRUCTED_TRANSFER] Instruction: {instruction} "
        f"Apply it to the reference motion and transfer it to "
        f"TargetStart=({start[0]:.3f}, {start[1]:.3f}), TargetGoal=({goal[0]:.3f}, {goal[1]:.3f})."
    )


class InstructedBridgeModel(nn.Module):
    def __init__(self, cfg: Dict):
        super().__init__()
        self.cfg = cfg
        model_name = cfg["model"]["base_model"]
        dtype = torch.bfloat16 if cfg["model"].get("dtype", "bfloat16") == "bfloat16" else torch.float16

        bcfg = cfg["bridge"]
        self.mode = bcfg.get("mode", "latent_bridge")
        if self.mode not in MODES:
            raise ValueError(f"unknown mode: {self.mode}")
        self.num_frames = int(bcfg.get("num_frames", 32))
        self.num_latent_queries = int(bcfg.get("num_latent_queries", 16))
        self.num_latent_steps = int(bcfg.get("num_latent_steps", 4))
        self.decoder_type = bcfg.get("decoder_type", "mlp")
        self.residual_alpha = float(bcfg.get("residual_alpha", 0.7))
        hidden_size = AutoConfig.from_pretrained(model_name, trust_remote_code=True).hidden_size

        # トークナイザは全モードで使う（mlp_bow は語彙 ID だけを使う）
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        special_tokens = list(cfg["model"].get("special_tokens", []))
        if special_tokens:
            self.tokenizer.add_special_tokens({"additional_special_tokens": special_tokens})

        self.backbone = None
        embed_rms = 1.0
        if self.mode != "mlp_bow":
            self.backbone = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype, trust_remote_code=True)
            if special_tokens:
                self.backbone.resize_token_embeddings(len(self.tokenizer))
            if self.mode == "mlp_frozen_lm" or cfg["model"].get("freeze_backbone", False):
                for p in self.backbone.parameters():
                    p.requires_grad = False
            embed_rms = self.backbone.get_input_embeddings().weight.detach().float().pow(2).mean().sqrt().item()

        # 参照モーションの Perceiver エンコーダは latent_bridge だけが持つ
        # （MLP 系は build_motion_features だけを使い、text_bridge は参照モーションを使わない）
        self.motion_encoder = None
        if self.mode == "latent_bridge":
            self.motion_encoder = MotionPerceiverEncoder(
                out_dim=hidden_size,
                num_queries=self.num_latent_queries,
                enc_dim=int(bcfg.get("encoder_dim", 256)),
                num_layers=int(bcfg.get("encoder_layers", 2)),
            )

        if self.mode in LLM_MODES:
            self.bridge_norm = RMSNorm(hidden_size)
            self.bridge_scale = nn.Parameter(torch.tensor(float(bcfg.get("bridge_scale_init", 0.15)), dtype=torch.float32))
            self.step_norm = RMSNorm(hidden_size)
            self.step_scale = nn.Parameter(torch.tensor(embed_rms, dtype=torch.float32))
            self.readout_proj = nn.Sequential(
                nn.LayerNorm(hidden_size * 3),
                nn.Linear(hidden_size * 3, hidden_size),
                nn.GELU(),
                nn.Linear(hidden_size, hidden_size),
            )
        else:
            mlp_dim = int(bcfg.get("mlp_hidden_dim", 1024))
            self.ref_mlp = nn.Sequential(
                nn.LayerNorm(self.num_frames * NUM_FEATS),
                nn.Linear(self.num_frames * NUM_FEATS, mlp_dim),
                nn.GELU(),
                nn.Linear(mlp_dim, 512),
            )
            if self.mode == "mlp_bow":
                bow_dim = int(bcfg.get("bow_dim", 256))
                self.bow = nn.EmbeddingBag(len(self.tokenizer), bow_dim, mode="mean")
                instr_in = bow_dim
            else:
                instr_in = hidden_size
                self._instr_cache: Dict[str, torch.Tensor] = {}
            self.instr_proj = nn.Sequential(nn.LayerNorm(instr_in), nn.Linear(instr_in, 512))
            self.fuse = nn.Sequential(
                nn.GELU(),
                nn.Linear(1024, mlp_dim),
                nn.GELU(),
                nn.Linear(mlp_dim, mlp_dim),
                nn.GELU(),
                nn.Linear(mlp_dim, hidden_size),
            )

        self.motion_decoder = ContinuousMotionDecoder(
            in_dim=hidden_size,
            num_frames=self.num_frames,
            decoder_type=self.decoder_type,
            flow_steps=int(bcfg.get("flow_steps", 8)),
        )

    # ------------------------------------------------------------------ helpers
    def train(self, mode: bool = True):
        super().train(mode)
        # 凍結した LLM は学習中も eval モードに保つ（dropout などを無効化）
        if self.backbone is not None and not any(p.requires_grad for p in self.backbone.parameters()):
            self.backbone.eval()
        return self

    def _decode(self, final_h, target_start, target_goal, target_traj, bridge_latents, bridge_latents_f32=None) -> Dict:
        ts, tg = target_start.float(), target_goal.float()
        out = {"bridge_latents": bridge_latents, "bridge_latents_f32": bridge_latents_f32}
        if self.decoder_type == "flow" and target_traj is not None and self.training:
            out.update(pred_traj=None, flow_loss=self.motion_decoder.flow_matching_loss(final_h, ts, tg, target_traj.float()))
            return out
        out.update(pred_traj=self.motion_decoder(final_h, ts, tg), flow_loss=None)
        return out

    @torch.no_grad()
    def _frozen_lm_embed(self, instructions: List[str], device: torch.device) -> torch.Tensor:
        """凍結 LLM で指示文を平均プーリング埋め込みにする（文字列ごとにキャッシュ）"""
        missing = sorted({s for s in instructions if s not in self._instr_cache})
        if missing:
            toks = self.tokenizer(missing, return_tensors="pt", padding=True).to(device)
            h = self.backbone.model(input_ids=toks.input_ids, attention_mask=toks.attention_mask).last_hidden_state
            m = toks.attention_mask.unsqueeze(-1).to(h.dtype)
            pooled = ((h * m).sum(1) / m.sum(1)).float()
            for s, v in zip(missing, pooled):
                self._instr_cache[s] = v
        return torch.stack([self._instr_cache[s] for s in instructions]).to(device)

    # ------------------------------------------------------------------ forward
    def forward(
        self,
        ref_traj: torch.Tensor,
        instructions: List[str],
        captions: List[str],
        target_start: torch.Tensor,
        target_goal: torch.Tensor,
        target_traj: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        device = ref_traj.device

        if self.mode in ("mlp_bow", "mlp_frozen_lm"):
            feats = build_motion_features(ref_traj.float()).flatten(1)  # [B, T*17]
            ref_h = self.ref_mlp(feats)
            if self.mode == "mlp_bow":
                ids = self.tokenizer(instructions, add_special_tokens=False).input_ids
                flat = torch.tensor([i for seq in ids for i in seq], dtype=torch.long, device=device)
                offsets = torch.tensor([0] + [len(seq) for seq in ids[:-1]], dtype=torch.long, device=device).cumsum(0)
                instr = self.bow(flat, offsets)
            else:
                instr = self._frozen_lm_embed(instructions, device)
            final_h = self.fuse(torch.cat([ref_h, self.instr_proj(instr)], dim=-1))
            return self._decode(final_h, target_start, target_goal, target_traj, None)

        dtype = next(self.backbone.parameters()).dtype
        embed_layer = self.backbone.get_input_embeddings()
        bsz = ref_traj.shape[0]
        prompts = [build_prompt(i, s, g) for i, s, g in zip(instructions, target_start.tolist(), target_goal.tolist())]

        if self.mode == "text_bridge":
            texts = [f"Reference nuance: {c}. {p}" for c, p in zip(captions, prompts)]
            toks = self.tokenizer(texts, return_tensors="pt", padding=True).to(device)
            inputs_embeds = embed_layer(toks.input_ids)
            attn_mask = toks.attention_mask
            bridge_latents = None
            bridge_latents_f32 = None
        else:
            raw = self.motion_encoder(ref_traj.float())  # [B, M, D]
            # 分散正則化は bf16 に丸める前の float 値にかける（丸めで失われる差を正則化が見落とさないように）
            bridge_latents_f32 = self.bridge_norm(raw) * self.bridge_scale
            bridge_latents = bridge_latents_f32.to(dtype)
            toks = self.tokenizer(prompts, return_tensors="pt", padding=True).to(device)
            inputs_embeds = torch.cat([embed_layer(toks.input_ids), bridge_latents], dim=1)
            bridge_mask = torch.ones((bsz, self.num_latent_queries), dtype=toks.attention_mask.dtype, device=device)
            attn_mask = torch.cat([toks.attention_mask, bridge_mask], dim=1)

        # Phase 2 p2_006 と同じ: プレフィル + K ステップの連続潜在思考 + 多点読み出し（text_bridge も同じ読み出しを使う）
        out = self.backbone.model(inputs_embeds=inputs_embeds, attention_mask=attn_mask, use_cache=True)
        cache = out.past_key_values
        prefill = out.last_hidden_state
        if self.mode == "latent_bridge":
            span_mean = prefill[:, -self.num_latent_queries :, :].float().mean(dim=1)
        else:
            m = attn_mask.unsqueeze(-1).to(prefill.dtype)
            span_mean = ((prefill * m).sum(1) / m.sum(1)).float()

        h_t = prefill[:, -1:, :]
        prev_e = inputs_embeds[:, -1:, :]
        cur_mask = attn_mask
        ones_col = torch.ones((bsz, 1), dtype=cur_mask.dtype, device=device)
        thoughts = [h_t.squeeze(1).float()]
        for _ in range(self.num_latent_steps - 1):
            z = self.step_norm(h_t.float()) * self.step_scale
            next_e = (self.residual_alpha * z + (1.0 - self.residual_alpha) * prev_e.float()).to(dtype)
            prev_e = next_e
            cur_mask = torch.cat([cur_mask, ones_col], dim=1)
            out = self.backbone.model(inputs_embeds=next_e, attention_mask=cur_mask, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            h_t = out.last_hidden_state[:, -1:, :]
            thoughts.append(h_t.squeeze(1).float())

        h_last = thoughts[-1]
        h_mean = torch.stack(thoughts, dim=1).mean(dim=1)
        final_h = h_last + self.readout_proj(torch.cat([span_mean, h_mean, h_last], dim=-1))
        return self._decode(final_h, target_start, target_goal, target_traj, bridge_latents, bridge_latents_f32)

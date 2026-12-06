"""
Qwen2.5-0.5B ベースの Coconut 型潜在推論ラッパー
エージェントはこのファイルのドリフト抑制モジュールや潜在ループ構造を自由に改善できる。
"""

from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

SPECIAL_TOKENS = ["<bot>", "<eot>", "<latent>"]


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * norm * self.weight


class LightweightVQ(nn.Module):
    """ドリフトのリセット検証用：ストレートスルー推定付き軽量ベクトル量子化"""

    def __init__(self, dim: int, codebook_size: int = 256):
        super().__init__()
        self.codebook = nn.Embedding(codebook_size, dim)
        nn.init.normal_(self.codebook.weight, std=0.02)

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        flat = z.reshape(-1, z.shape[-1])
        dists = (
            flat.pow(2).sum(dim=1, keepdim=True)
            - 2 * flat @ self.codebook.weight.t()
            + self.codebook.weight.pow(2).sum(dim=1, keepdim=True).t()
        )
        indices = torch.argmin(dists, dim=1)
        quantized = self.codebook(indices).view_as(z)
        vq_loss = F.mse_loss(quantized.detach(), z) + 0.25 * F.mse_loss(quantized, z.detach())
        out = z + (quantized - z).detach()
        return out, vq_loss


class CoconutLatentWrapper(nn.Module):
    def __init__(self, cfg: Dict):
        super().__init__()
        self.cfg = cfg
        model_name = cfg["model"]["base_model"]
        dtype = torch.bfloat16 if cfg["model"].get("dtype", "bfloat16") == "bfloat16" else torch.float16

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.tokenizer.add_special_tokens({"additional_special_tokens": SPECIAL_TOKENS})
        self.bot_id = self.tokenizer.convert_tokens_to_ids("<bot>")
        self.eot_id = self.tokenizer.convert_tokens_to_ids("<eot>")
        self.latent_id = self.tokenizer.convert_tokens_to_ids("<latent>")

        self.backbone = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            trust_remote_code=True,
        )
        self.backbone.resize_token_embeddings(len(self.tokenizer))

        hidden_size = self.backbone.config.hidden_size
        latent_cfg = cfg["latent"]
        self.num_latent_steps = int(latent_cfg.get("num_latent_steps", 4))
        self.residual_alpha = float(latent_cfg.get("residual_alpha", 1.0))
        self.use_vq = bool(latent_cfg.get("use_vq_bottleneck", False))
        self.vq_interval = int(latent_cfg.get("vq_interval", 4))

        norm_type = latent_cfg.get("norm_type", "none")
        if norm_type == "rmsnorm":
            self.step_norm = RMSNorm(hidden_size)
        elif norm_type == "layernorm":
            self.step_norm = nn.LayerNorm(hidden_size)
        else:
            self.step_norm = nn.Identity()

        if latent_cfg.get("use_thought_mlp", False):
            self.thought_mlp = nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.SiLU(),
                nn.Linear(hidden_size, hidden_size),
            )
        else:
            self.thought_mlp = nn.Identity()

        self.vq = (
            LightweightVQ(hidden_size, int(latent_cfg.get("vq_codebook_size", 256)))
            if self.use_vq
            else None
        )

    def _transform_latent(
        self, h_t: torch.Tensor, prev_e: torch.Tensor, step_idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """最終層隠れ状態 h_t を次ステップの入力埋め込み e_{t+1} へ変換する"""
        z = self.thought_mlp(h_t)
        z = self.step_norm(z)
        aux_loss = torch.tensor(0.0, device=h_t.device, dtype=h_t.dtype)

        if self.vq is not None and (step_idx + 1) % self.vq_interval == 0:
            z, vq_loss = self.vq(z)
            aux_loss = aux_loss + vq_loss

        next_e = self.residual_alpha * z + (1.0 - self.residual_alpha) * prev_e
        return next_e, aux_loss

    def forward_coconut(
        self,
        prompt_ids: torch.Tensor,
        target_ids: torch.Tensor,
        num_latent_steps: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """[prompt, <bot>] -> K ステップの連続潜在推論 -> [<eot>, target]"""
        device = prompt_ids.device
        bsz = prompt_ids.shape[0]
        K = self.num_latent_steps if num_latent_steps is None else num_latent_steps

        embed_layer = self.backbone.get_input_embeddings()
        bot_tok = torch.full((bsz, 1), self.bot_id, dtype=torch.long, device=device)
        eot_tok = torch.full((bsz, 1), self.eot_id, dtype=torch.long, device=device)

        prefix_ids = torch.cat([prompt_ids, bot_tok], dim=1)
        inputs_embeds = embed_layer(prefix_ids)

        aux_loss = torch.tensor(0.0, device=device, dtype=inputs_embeds.dtype)
        latent_states: List[torch.Tensor] = []

        prev_e = inputs_embeds[:, -1:, :]
        for step in range(K):
            out = self.backbone(
                inputs_embeds=inputs_embeds,
                output_hidden_states=True,
                use_cache=False,
            )
            h_t = out.hidden_states[-1][:, -1:, :]
            latent_states.append(h_t.squeeze(1))
            next_e, step_aux = self._transform_latent(h_t, prev_e, step)
            aux_loss = aux_loss + step_aux
            inputs_embeds = torch.cat([inputs_embeds, next_e], dim=1)
            prev_e = next_e

        suffix_ids = torch.cat([eot_tok, target_ids], dim=1)
        suffix_embeds = embed_layer(suffix_ids)
        full_embeds = torch.cat([inputs_embeds, suffix_embeds], dim=1)

        prefix_len = inputs_embeds.shape[1]
        ignore = torch.full((bsz, prefix_len), -100, dtype=torch.long, device=device)
        labels = torch.cat([ignore, suffix_ids], dim=1)
        labels[:, prefix_len] = -100

        final_out = self.backbone(inputs_embeds=full_embeds, labels=labels, use_cache=False)

        var_loss = torch.tensor(0.0, device=device, dtype=inputs_embeds.dtype)
        if len(latent_states) > 0:
            stacked = torch.stack(latent_states, dim=1)
            std = torch.sqrt(stacked.var(dim=-1) + 1e-4)
            var_loss = torch.relu(1.0 - std).mean()

        var_w = float(self.cfg["training"].get("variance_reg_weight", 0.0))
        total_loss = final_out.loss + aux_loss + var_w * var_loss

        return {
            "loss": total_loss,
            "lm_loss": final_out.loss.detach(),
            "latent_states": torch.stack(latent_states, dim=1).detach() if latent_states else None,
        }

    @torch.no_grad()
    def generate_coconut(
        self,
        prompt_text: str,
        max_new_tokens: int = 64,
        num_latent_steps: Optional[int] = None,
    ) -> Tuple[str, List[List[float]]]:
        """推論実行＋各潜在ステップの隠れ状態ベクトル (h_t) を返す"""
        self.eval()
        device = next(self.parameters()).device
        K = self.num_latent_steps if num_latent_steps is None else num_latent_steps

        prompt_ids = self.tokenizer(prompt_text, return_tensors="pt").input_ids.to(device)
        embed_layer = self.backbone.get_input_embeddings()

        if self.cfg["latent"].get("mode", "coconut") == "text_cot":
            gen_ids = self.backbone.generate(
                input_ids=prompt_ids,
                max_new_tokens=max_new_tokens + 128,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )
            gen_text = self.tokenizer.decode(gen_ids[0][prompt_ids.shape[1]:], skip_special_tokens=True)
            return gen_text, []

        bot_tok = torch.tensor([[self.bot_id]], dtype=torch.long, device=device)
        eot_tok = torch.tensor([[self.eot_id]], dtype=torch.long, device=device)

        inputs_embeds = embed_layer(torch.cat([prompt_ids, bot_tok], dim=1))
        prev_e = inputs_embeds[:, -1:, :]
        collected_latents: List[List[float]] = []

        for step in range(K):
            out = self.backbone(inputs_embeds=inputs_embeds, output_hidden_states=True, use_cache=False)
            h_t = out.hidden_states[-1][:, -1:, :]
            collected_latents.append(h_t.squeeze(0).squeeze(0).float().cpu().tolist())
            next_e, _ = self._transform_latent(h_t, prev_e, step)
            inputs_embeds = torch.cat([inputs_embeds, next_e], dim=1)
            prev_e = next_e

        inputs_embeds = torch.cat([inputs_embeds, embed_layer(eot_tok)], dim=1)

        generated_ids: List[int] = []
        cur_embeds = inputs_embeds
        for _ in range(max_new_tokens):
            out = self.backbone(inputs_embeds=cur_embeds, use_cache=False)
            next_tok = torch.argmax(out.logits[:, -1, :], dim=-1)
            tok_id = next_tok.item()
            if tok_id == self.tokenizer.eos_token_id:
                break
            generated_ids.append(tok_id)
            cur_embeds = torch.cat([cur_embeds, embed_layer(next_tok.unsqueeze(0))], dim=1)

        gen_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        return gen_text, collected_latents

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
            dtype=dtype,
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
            self.post_norm = RMSNorm(hidden_size)
        elif norm_type == "layernorm":
            self.step_norm = nn.LayerNorm(hidden_size)
            self.post_norm = nn.LayerNorm(hidden_size)
        else:
            self.step_norm = nn.Identity()
            self.post_norm = nn.Identity()

        self.use_thought_mlp = bool(latent_cfg.get("use_thought_mlp", False))
        if self.use_thought_mlp:
            self.thought_mlp = nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.SiLU(),
                nn.Linear(hidden_size, hidden_size),
            )
            nn.init.normal_(self.thought_mlp[2].weight, std=0.01)
            nn.init.zeros_(self.thought_mlp[2].bias)
        else:
            self.thought_mlp = nn.Identity()

        if norm_type != "none":
            embed_rms = (
                self.backbone.get_input_embeddings()
                .weight.detach()
                .float()
                .pow(2)
                .mean()
                .sqrt()
                .item()
            )
            self.latent_embed_scale = nn.Parameter(torch.tensor(embed_rms, dtype=torch.float32))
        else:
            self.latent_embed_scale = None

        self.vq = (
            LightweightVQ(hidden_size, int(latent_cfg.get("vq_codebook_size", 256)))
            if self.use_vq
            else None
        )

        self.use_aux_state_loss = bool(cfg["training"].get("use_aux_state_loss", False))
        if self.use_aux_state_loss:
            self.aux_norm = RMSNorm(hidden_size)
            self.spatial_wp_head = nn.Linear(hidden_size, 2)
            self.graph_node_head = nn.Linear(hidden_size, 64)
        else:
            self.aux_norm = None
            self.spatial_wp_head = None
            self.graph_node_head = None

        self.use_soft_vocab = bool(latent_cfg.get("use_soft_vocab", False))
        self.soft_vocab_topk = int(latent_cfg.get("soft_vocab_topk", 64))
        self.soft_vocab_tau = float(latent_cfg.get("soft_vocab_tau", 1.0))
        if self.use_soft_vocab:
            self.vocab_gate = nn.Linear(hidden_size, 1)
            nn.init.zeros_(self.vocab_gate.weight)
            nn.init.zeros_(self.vocab_gate.bias)
        else:
            self.vocab_gate = None

    def _compute_aux_state_loss(
        self, stacked_latents: torch.Tensor, batch_samples: Optional[List[Dict]]
    ) -> torch.Tensor:
        """中間状態予測補助ロス（Task A: ウェイポイント回帰＋障害物回避、Task B: 中間ノード予測）"""
        device = stacked_latents.device
        zero = torch.tensor(0.0, device=device, dtype=torch.float32)
        if not self.use_aux_state_loss or not batch_samples:
            return zero

        B, K, _ = stacked_latents.shape
        normed = self.aux_norm(stacked_latents.float())  # [B, K, D]

        tcfg = self.cfg["training"]
        mse_w = float(tcfg.get("aux_spatial_mse_weight", 10.0))
        col_w = float(tcfg.get("aux_spatial_col_weight", 20.0))
        graph_w = float(tcfg.get("aux_graph_weight", 0.3))

        spatial_losses: List[torch.Tensor] = []
        graph_losses: List[torch.Tensor] = []

        wp_indices = [min(K - 1, max(0, int(round((i + 1) * K / 4.0)) - 1)) for i in range(4)]

        for b, sample in enumerate(batch_samples):
            task = sample.get("task")
            if task == "spatial" and "target_waypoints" in sample:
                h_wps = normed[b, wp_indices, :]  # [4, D]
                pred_wps = torch.sigmoid(self.spatial_wp_head(h_wps))  # [4, 2]
                gt_wps = torch.tensor(sample["target_waypoints"], device=device, dtype=torch.float32)
                wp_mse = F.mse_loss(pred_wps, gt_wps)

                start_pt = torch.tensor(sample["start"], device=device, dtype=torch.float32).unsqueeze(0)
                goal_pt = torch.tensor(sample["goal"], device=device, dtype=torch.float32).unsqueeze(0)
                chain = torch.cat([start_pt, pred_wps, goal_pt], dim=0)  # [6, 2]
                p1 = chain[:-1]  # [5, 2]
                p2 = chain[1:]   # [5, 2]
                d_seg = p2 - p1
                seg_len_sq = (d_seg * d_seg).sum(dim=-1, keepdim=True) + 1e-8  # [5, 1]

                obs = sample.get("obstacles", [])
                if obs:
                    centers = torch.tensor(
                        [[o["x"], o["y"]] for o in obs], device=device, dtype=torch.float32
                    )  # [M, 2]
                    radii = torch.tensor(
                        [o["r"] for o in obs], device=device, dtype=torch.float32
                    )  # [M]
                    # [5, M, 2]
                    diff_c = centers.unsqueeze(0) - p1.unsqueeze(1)
                    t = (diff_c * d_seg.unsqueeze(1)).sum(dim=-1) / seg_len_sq  # [5, M]
                    t = torch.clamp(t, 0.0, 1.0)
                    proj = p1.unsqueeze(1) + t.unsqueeze(-1) * d_seg.unsqueeze(1)  # [5, M, 2]
                    dists = torch.sqrt(((proj - centers.unsqueeze(0)) ** 2).sum(dim=-1) + 1e-8)
                    penetration = F.relu(radii.unsqueeze(0) + 0.04 - dists)
                    col_loss = (penetration ** 2).sum() / 5.0
                else:
                    col_loss = zero

                spatial_losses.append(mse_w * wp_mse + col_w * col_loss)

            elif task == "graph" and "path_nodes" in sample:
                path_nodes = sample["path_nodes"]
                depth = len(path_nodes) - 1
                if depth <= 0:
                    continue
                node_ids = [int(n[1:]) for n in path_nodes]
                targets = []
                for k in range(K):
                    if depth <= K:
                        idx = min(k + 1, depth)
                    else:
                        idx = min(depth, int(round((k + 1) * depth / float(K))))
                    targets.append(node_ids[idx])
                target_t = torch.tensor(targets, device=device, dtype=torch.long)  # [K]
                logits = self.graph_node_head(normed[b])  # [K, 64]
                graph_losses.append(graph_w * F.cross_entropy(logits, target_t))

        total = zero
        if spatial_losses:
            total = total + torch.stack(spatial_losses).mean()
        if graph_losses:
            total = total + torch.stack(graph_losses).mean()
        return total

    def _transform_latent(
        self, h_t: torch.Tensor, prev_e: torch.Tensor, step_idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """最終層隠れ状態 h_t を次ステップの入力埋め込み e_{t+1} へ変換する"""
        h_f = h_t.float()
        prev_f = prev_e.float()

        z_norm = self.step_norm(h_f)
        z_cont = self.post_norm(z_norm + self.thought_mlp(z_norm)) if self.use_thought_mlp else z_norm
        if self.latent_embed_scale is not None:
            z_cont = z_cont * self.latent_embed_scale

        if self.use_soft_vocab and self.vocab_gate is not None:
            logits = self.backbone.lm_head(h_t)
            top_vals, top_idx = torch.topk(logits, k=self.soft_vocab_topk, dim=-1)
            probs = F.softmax(top_vals.float() / self.soft_vocab_tau, dim=-1)
            embed_w = self.backbone.get_input_embeddings().weight
            top_embeds = F.embedding(top_idx, embed_w).float()
            e_vocab = (probs.unsqueeze(-1) * top_embeds).sum(dim=-2)
            gate = torch.sigmoid(self.vocab_gate(z_norm))
            z = gate * e_vocab + (1.0 - gate) * z_cont
        else:
            z = z_cont

        aux_loss = torch.tensor(0.0, device=h_t.device, dtype=torch.float32)

        if self.vq is not None and (step_idx + 1) % self.vq_interval == 0:
            z, vq_loss = self.vq(z)
            aux_loss = aux_loss + vq_loss

        next_e = self.residual_alpha * z + (1.0 - self.residual_alpha) * prev_f
        return next_e.to(h_t.dtype), aux_loss.to(h_t.dtype)

    def forward_coconut(
        self,
        prompt_ids: torch.Tensor,
        target_ids: torch.Tensor,
        num_latent_steps: Optional[int] = None,
        prompt_mask: Optional[torch.Tensor] = None,
        target_mask: Optional[torch.Tensor] = None,
        batch_samples: Optional[List[Dict]] = None,
    ) -> Dict[str, torch.Tensor]:
        """[prompt, <bot>] -> K ステップの連続潜在推論 (KVキャッシュ利用) -> [<eot>, target]"""
        device = prompt_ids.device
        bsz = prompt_ids.shape[0]
        K = self.num_latent_steps if num_latent_steps is None else num_latent_steps

        if prompt_mask is None:
            prompt_mask = torch.ones_like(prompt_ids, dtype=torch.long)
        if target_mask is None:
            target_mask = torch.ones_like(target_ids, dtype=torch.long)

        embed_layer = self.backbone.get_input_embeddings()
        bot_tok = torch.full((bsz, 1), self.bot_id, dtype=torch.long, device=device)
        eot_tok = torch.full((bsz, 1), self.eot_id, dtype=torch.long, device=device)
        ones_col = torch.ones((bsz, 1), dtype=torch.long, device=device)

        prefix_ids = torch.cat([prompt_ids, bot_tok], dim=1)
        prefix_embeds = embed_layer(prefix_ids)
        cur_mask = torch.cat([prompt_mask, ones_col], dim=1)

        aux_loss = torch.tensor(0.0, device=device, dtype=prefix_embeds.dtype)
        latent_states: List[torch.Tensor] = []

        out = self.backbone.model(
            inputs_embeds=prefix_embeds,
            attention_mask=cur_mask,
            use_cache=True,
        )
        cache = out.past_key_values
        h_t = out.last_hidden_state[:, -1:, :]
        prev_e = prefix_embeds[:, -1:, :]

        next_e: Optional[torch.Tensor] = None
        for step in range(K):
            latent_states.append(h_t.squeeze(1))
            next_e, step_aux = self._transform_latent(h_t, prev_e, step)
            aux_loss = aux_loss + step_aux
            prev_e = next_e

            if step < K - 1:
                cur_mask = torch.cat([cur_mask, ones_col], dim=1)
                out = self.backbone.model(
                    inputs_embeds=next_e,
                    attention_mask=cur_mask,
                    past_key_values=cache,
                    use_cache=True,
                )
                cache = out.past_key_values
                h_t = out.last_hidden_state[:, -1:, :]

        suffix_ids = torch.cat([eot_tok, target_ids], dim=1)
        suffix_embeds = embed_layer(suffix_ids)

        target_labels = target_ids.masked_fill(target_mask == 0, -100)
        ignore_one = torch.full((bsz, 1), -100, dtype=torch.long, device=device)

        if next_e is not None:
            tail_embeds = torch.cat([next_e, suffix_embeds], dim=1)
            tail_mask = torch.cat([ones_col, ones_col, target_mask], dim=1)
            tail_labels = torch.cat([ignore_one, ignore_one, target_labels], dim=1)
        else:
            tail_embeds = suffix_embeds
            tail_mask = torch.cat([ones_col, target_mask], dim=1)
            tail_labels = torch.cat([ignore_one, target_labels], dim=1)

        full_mask = torch.cat([cur_mask, tail_mask], dim=1)
        final_out = self.backbone(
            inputs_embeds=tail_embeds,
            attention_mask=full_mask,
            past_key_values=cache,
            use_cache=False,
        )

        shift_logits = final_out.logits[:, :-1, :].float()
        shift_labels = tail_labels[:, 1:]
        tok_loss = F.cross_entropy(
            shift_logits.reshape(-1, shift_logits.shape[-1]),
            shift_labels.reshape(-1),
            ignore_index=-100,
            reduction="none",
        ).view(bsz, -1)
        valid_counts = (shift_labels != -100).sum(dim=1).clamp(min=1).float()
        sample_lm_losses = tok_loss.sum(dim=1) / valid_counts

        sp_lm_w = float(self.cfg["training"].get("spatial_lm_weight", 1.0))
        gr_lm_w = float(self.cfg["training"].get("graph_lm_weight", 1.0))
        if batch_samples is not None and (sp_lm_w != 1.0 or gr_lm_w != 1.0):
            weights = torch.tensor(
                [sp_lm_w if s.get("task") == "spatial" else gr_lm_w for s in batch_samples],
                device=device,
                dtype=torch.float32,
            )
            lm_loss = (sample_lm_losses * weights).mean()
        else:
            lm_loss = sample_lm_losses.mean()

        stacked_latents = torch.stack(latent_states, dim=1) if len(latent_states) > 0 else None

        var_loss = torch.tensor(0.0, device=device, dtype=torch.float32)
        var_w = float(self.cfg["training"].get("variance_reg_weight", 0.0))
        if var_w > 0.0 and stacked_latents is not None:
            stacked = stacked_latents.float()  # [B, K, D]
            u = F.normalize(stacked, p=2, dim=-1)
            B_cur, K_cur, D_cur = u.shape
            cos_margin = float(self.cfg["training"].get("cos_sim_margin", 0.72))
            if B_cur > 1:
                sim = torch.einsum("bkd,ckd->kbc", u, u)
                eye = torch.eye(B_cur, device=device, dtype=torch.bool).unsqueeze(0)
                off_diag = F.relu(sim.masked_fill(eye, 0.0) - cos_margin)
                inter_sample_loss = off_diag.sum() / float(K_cur * B_cur * (B_cur - 1))
            else:
                inter_sample_loss = torch.tensor(0.0, device=device)

            if K_cur > 1:
                step_sim = (u[:, :-1, :] * u[:, 1:, :]).sum(dim=-1)
                step_div_loss = F.relu(step_sim - 0.85).mean()
            else:
                step_div_loss = torch.tensor(0.0, device=device)

            flat = stacked.reshape(-1, D_cur)
            dim_var = flat.var(dim=0, unbiased=False)
            dim_std = torch.sqrt(dim_var + 1e-4)
            floor_loss = F.relu(0.1 - dim_std).mean()
            ceil_loss = 0.05 * F.relu(dim_var - 12.0).mean()
            var_loss = inter_sample_loss + 0.5 * step_div_loss + floor_loss + ceil_loss

        state_loss = (
            self._compute_aux_state_loss(stacked_latents, batch_samples)
            if stacked_latents is not None
            else torch.tensor(0.0, device=device, dtype=torch.float32)
        )

        total_loss = (
            lm_loss
            + aux_loss.float()
            + var_w * var_loss
            + state_loss
        )

        return {
            "loss": total_loss,
            "lm_loss": lm_loss.detach(),
            "latent_states": stacked_latents.detach() if stacked_latents is not None else None,
        }

    @torch.no_grad()
    def generate_coconut(
        self,
        prompt_text: str,
        max_new_tokens: int = 64,
        num_latent_steps: Optional[int] = None,
    ) -> Tuple[str, List[List[float]]]:
        """推論実行＋各潜在ステップの隠れ状態ベクトル (h_t) を返す (KVキャッシュ利用)"""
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

        prefix_embeds = embed_layer(torch.cat([prompt_ids, bot_tok], dim=1))
        out = self.backbone.model(inputs_embeds=prefix_embeds, use_cache=True)
        cache = out.past_key_values
        h_t = out.last_hidden_state[:, -1:, :]
        prev_e = prefix_embeds[:, -1:, :]

        collected_latents: List[List[float]] = []
        next_e: Optional[torch.Tensor] = None

        for step in range(K):
            collected_latents.append(h_t.squeeze(0).squeeze(0).float().cpu().tolist())
            next_e, _ = self._transform_latent(h_t, prev_e, step)
            prev_e = next_e
            if step < K - 1:
                out = self.backbone.model(inputs_embeds=next_e, past_key_values=cache, use_cache=True)
                cache = out.past_key_values
                h_t = out.last_hidden_state[:, -1:, :]

        eot_embed = embed_layer(eot_tok)
        tail_in = torch.cat([next_e, eot_embed], dim=1) if next_e is not None else eot_embed

        generated_ids: List[int] = []
        out = self.backbone(inputs_embeds=tail_in, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        for _ in range(max_new_tokens):
            next_tok = torch.argmax(out.logits[:, -1, :], dim=-1)
            tok_id = next_tok.item()
            if tok_id == self.tokenizer.eos_token_id:
                break
            generated_ids.append(tok_id)
            out = self.backbone(
                inputs_embeds=embed_layer(next_tok.unsqueeze(0)),
                past_key_values=cache,
                use_cache=True,
            )
            cache = out.past_key_values

        gen_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        return gen_text, collected_latents

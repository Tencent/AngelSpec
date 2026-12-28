# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""DFlash-family head execution on top of the block-parallel backbone."""

from typing import Optional, Tuple

import torch
import torch.nn.functional as F


class DFlashHeadMixin:
    """Apply the drafter's heads without registering another copy of their weights.

    DSpark overrides ``_compute_draft_logits`` to add its Markov bias and cache
    confidence features. All loss paths call that same hook.
    """

    def _set_acorr_context(self, draft_kwargs, sparse_kv_indices, draft_position_ids):
        """Save the source layer's target keys for this pass, including chunk replays."""
        self._acorr_sums = {}
        self._acorr_context = None
        if self._acorr_source is not None:
            latent = draft_kwargs["context_latents"][self._acorr_source]
            keys = (
                sparse_kv_indices[self._acorr_source]
                if isinstance(sparse_kv_indices, list)
                else sparse_kv_indices
            )
            # The source layer's keys minus its block's own (those latents are the
            # drafter's, not the target's).
            in_context = (keys >= 0) & (keys < latent.shape[1])
            self._acorr_context = {
                "latent": latent,
                "indices": torch.where(in_context, keys, torch.full_like(keys, -1)),
                "position_ids": draft_position_ids,
            }

    def _acorr_components(self) -> dict:
        """``acorr_out_ratio``: the attentive correction's output size relative to the
        hidden it lands on, over the slots it read context for in this pass; with a gated
        block read also ``acorr_gate_s<slot>``, each predicted slot's mean absolute gate;
        with its own kv_b (``attentive_correction_block_kv_b``) also
        ``acorr_block_kv_b_drift``, how far that kv_b is from kv_b_proj, relative to it."""
        if not self._acorr_sums:
            return {}
        attention = sum(stats["attention"] for stats in self._acorr_sums.values())
        hidden = sum(stats["hidden"] for stats in self._acorr_sums.values())
        out = {"acorr_out_ratio": (attention / hidden.clamp(min=1e-12)).sqrt()}
        gated = [stats for stats in self._acorr_sums.values() if "block_gate" in stats]
        if gated:
            gate = sum(stats["block_gate"] for stats in gated)
            count = sum(stats["block_gate_count"] for stats in gated).clamp(min=1.0)
            for slot in range(1, gate.numel()):
                out[f"acorr_gate_s{slot}"] = gate[slot] / count[slot]
        drift = [stats["block_kv_b_drift"] for stats in gated if "block_kv_b_drift" in stats]
        if drift:
            out["acorr_block_kv_b_drift"] = drift[0]
        return out

    def _acorr_context_for(self, rows: torch.Tensor, block_size: int) -> Optional[dict]:
        """The attentive correction's context for draft rows ``rows`` (any shape, the same
        for every batch row; flattened in order they are whole blocks of ``block_size``
        slots from slot 0, which the block keys read); ``None`` without the correction or
        with it off at eval."""
        if not self._acorr or (self.acorr_eval_off and not self.training):
            return None
        context = self._acorr_context
        if context is None:
            raise RuntimeError("the attentive correction's context is set by _draft_backbone")
        flat = rows.reshape(-1)
        positions = context["position_ids"]
        out = {
            "latent": context["latent"],
            "position_ids": positions[..., flat].reshape(*positions.shape[:-1], *rows.shape),
        }
        indices = context["indices"]
        out["indices"] = indices[:, flat].reshape(indices.shape[0], *rows.shape, indices.shape[-1])
        if self._acorr_block_keys:
            out["block_size"] = int(block_size)
        return out

    def _path_selector(self):
        """The drafter's path selector, or ``None`` when the config disables it."""
        return getattr(self.draft_model, "path_selector", None)

    def _greedy_draft_ids(
        self,
        unary_logits: torch.Tensor,
        hidden: torch.Tensor,
        prev_token_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Token the serving path would emit at each position, teacher-forced.

        Without a path selector this is the unary argmax. With one it is the
        selector's rerank of the unary top-k, conditioned on ``prev_token_ids``
        (the same teacher-forced predecessor ``forward`` already builds). Logged
        ``acc_per_position`` / ``teacher_acc_per_position`` — and therefore the
        progress-bar ``acc_len`` / ``acc_len_tgt`` — must use this, otherwise
        they score a head the serving path does not emit.
        """
        selector = self._path_selector()
        if selector is None:
            return unary_logits.argmax(dim=-1)
        candidate_ids, scores = selector.select(unary_logits, hidden, prev_token_ids)
        return candidate_ids.gather(-1, scores.argmax(dim=-1, keepdim=True)).squeeze(-1)

    def _apply_hidden_correction(
        self, draft_hidden: torch.Tensor, prev_token_ids: torch.Tensor, block_start: int = 0
    ) -> torch.Tensor:
        """TreeFlash hidden-states correction (formula (1)), or a pass-through.

        Applied before the LM head, so the token distribution is conditioned on
        the teacher-forced previous token. Returns ``draft_hidden`` unchanged
        unless the drafter carries a ``hidden_correction`` module
        (``enable_hidden_correction`` in the draft config). ``draft_hidden`` holds
        the blocks from ``block_start`` on, which the attentive correction needs to
        pick its rows of context.
        """
        correction = getattr(self.draft_model, "hidden_correction", None)
        if correction is None:
            return draft_hidden

        bsz = draft_hidden.size(0)
        prev_embeds = self.draft_model.embed_tokens(prev_token_ids)
        prev_embeds = prev_embeds.view(bsz, -1, prev_embeds.size(-1))
        if not self._acorr:
            return correction(draft_hidden, prev_embeds)
        start = block_start * self.block_size
        rows = torch.arange(start, start + draft_hidden.size(1), device=draft_hidden.device)
        stats: dict = {}
        corrected = correction(
            draft_hidden,
            prev_embeds,
            context=self._acorr_context_for(rows, self.block_size),
            attention_stats=stats,
        )
        if stats:
            self._acorr_sums[block_start] = stats
        return corrected

    def _apply_logit_correction(
        self,
        logits: torch.Tensor,
        draft_hidden: torch.Tensor,
        prev_token_ids: torch.Tensor,
        return_low_rank: bool = False,
    ):
        """Correct logits for whole blocks, optionally returning confidence features."""
        correction = getattr(self.draft_model, "logit_correction", None)
        if correction is None:
            return (logits, None) if return_low_rank else logits
        bsz = draft_hidden.size(0)
        prev_embeds = self.draft_model.embed_tokens(prev_token_ids)
        prev_embeds = prev_embeds.view(bsz, -1, prev_embeds.size(-1))
        slot_ids = None
        if correction.slot_scale is not None:
            # Scales start at the first prediction. Unsupervised anchors carry no loss.
            rows = torch.arange(draft_hidden.size(1), device=draft_hidden.device)
            slot_ids = (rows % self.block_size - self.first_pred_slot).clamp(min=0)
        return correction(
            logits, draft_hidden, prev_embeds, slot_ids, return_low_rank=return_low_rank
        )

    @torch.no_grad()
    def _prev_top1(self, logits: torch.Tensor, prev_token_ids: torch.Tensor) -> torch.Tensor:
        """``[B, N]``: whether slot k's previous token is the argmax of slot k-1's
        uncorrected ``logits``; False at slots 0 and 1, which have no supervised previous slot."""
        bsz, n_blocks, bs = prev_token_ids.shape
        top1 = torch.zeros_like(prev_token_ids, dtype=torch.bool)
        if bs > 2:
            prev_argmax = logits.view(bsz, n_blocks, bs, -1)[:, :, 1:-1].argmax(dim=-1)
            top1[:, :, 2:] = prev_argmax == prev_token_ids[:, :, 2:]
        return top1.view(bsz, -1)

    @torch.no_grad()
    def _served_draft_chain(
        self,
        draft_hidden: torch.Tensor,
        prev_token_ids: torch.Tensor,
        lm_head_weight: torch.Tensor,
        n_blocks: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Build the previous-token inputs and proposals used by serving."""
        unsupported = [
            name
            for name, present in (
                ("attentive_correction", self._acorr),
                ("hidden_correction_topk", bool(self.hidden_correction_topk)),
                ("a path selector", self._path_selector() is not None),
                ("a Markov head", getattr(self.draft_model, "markov_head", None) is not None),
                ("a drafter lm_head", hasattr(self.draft_model, "lm_head")),
            )
            if present
        ]
        if unsupported:
            raise NotImplementedError(
                "dflash_opd_on_policy_prev unrolls a plain hidden correction over the "
                f"target lm_head; this drafter has {', '.join(unsupported)}."
            )
        correction = self.draft_model.hidden_correction
        embed = self.draft_model.embed_tokens
        bsz = draft_hidden.shape[0]
        hidden = draft_hidden.view(bsz, n_blocks, self.block_size, -1)
        prev = prev_token_ids.clone()
        proposals = torch.empty_like(prev)
        for j in range(self.block_size):
            corrected = correction(hidden[:, :, j], embed(prev[:, :, j]))
            proposals[:, :, j] = F.linear(corrected, lm_head_weight).argmax(dim=-1)
            if 1 <= j < self.block_size - 1:
                prev[:, :, j + 1] = proposals[:, :, j]
        return prev, proposals

    def _compute_draft_logits(
        self,
        draft_hidden: torch.Tensor,
        lm_head_weight: torch.Tensor,
        prev_token_ids: torch.Tensor,
        n_blocks: int,
        block_start: int = 0,
    ) -> torch.Tensor:
        """Apply hidden correction before the LM head or logit correction after it.

        Top-k selection uses detached, uncorrected logits, as in serving.
        """

        def head(hidden: torch.Tensor) -> torch.Tensor:
            return (
                self.draft_model.lm_head(hidden)
                if hasattr(self.draft_model, "lm_head")
                else F.linear(hidden, lm_head_weight)
            )

        corrected = head(self._apply_hidden_correction(draft_hidden, prev_token_ids, block_start))
        corrected = self._apply_logit_correction(corrected, draft_hidden, prev_token_ids)
        if not self.hidden_correction_topk:
            return corrected
        base = head(draft_hidden)
        self._hc_prev_top1 = self._prev_top1(base, prev_token_ids)
        top = base.detach().topk(self.hidden_correction_topk, dim=-1).indices
        self._hc_topk_candidates = top
        return base.scatter(-1, top, corrected.gather(-1, top))

    @torch.no_grad()
    def _hc_topk_diag(
        self,
        *,
        draft_hidden: torch.Tensor,
        prev_token_ids: torch.Tensor,
        lm_head_weight: torch.Tensor,
        teacher_ids_flat: Optional[torch.Tensor],
        binary_eval_mask: torch.Tensor,
        n_blocks: int,
    ) -> dict:
        """Eval-only fidelity of the top-K hidden correction (``dflash_hc_topk_diag``).

        Serving can skip the per-slot full-vocabulary LM head by correcting only the K
        highest uncorrected logits and keeping the rest uncorrected (the distribution
        ``hidden_correction_topk`` trains); on those K the scores equal the full
        correction. The top-K pick is that distribution's argmax, so the K+1-th
        uncorrected logit can still win. Per slot, over valid label positions:

        - ``changes_argmax``: the full correction moves the argmax at all;
        - ``rank_lt<t>``: the full-correction argmax is among the t highest
          uncorrected logits (the top-K pick is exact iff that holds for t = K);
        - ``tf_agree_k<K>``, ``acc_tgt_k<K>`` vs ``acc_tgt_full``: teacher-forced
          (corpus predecessor, as in training) agreement of the top-K pick with the
          full argmax, and each pick's agreement with the target argmax;
        - ``tv09_k<K>``: TV at T=0.9 between the top-K distribution (uncorrected
          tail) and the full one;
        - ``chain_agree_k<K>``, ``chain_tgt_k<K>`` vs ``chain_tgt_full``: walking the
          drafter's own picks from the anchor, as serving does, whether the whole
          prefix up to the slot equals the full-correction walk, and whether it
          equals the target argmax (read along the corpus prefix).

        Logits are recomputed in fp32 so bf16 ties do not count as disagreements.
        Returns ``hc_topk/<metric>/s<slot>`` sums plus ``hc_topk/count/s<slot>``;
        the trainer divides them after summing over batches and ranks.
        """
        correction = self.draft_model.hidden_correction
        embed = self.draft_model.embed_tokens
        weight = lm_head_weight.float()
        topks = self.hc_topk_diag

        bsz, bs = draft_hidden.size(0), self.block_size
        shape = (bsz, n_blocks, bs)
        valid = binary_eval_mask.view(shape) > 0.5
        stats: dict = {}

        def add(name: str, values: torch.Tensor) -> None:
            sums = (values.view(shape).float() * valid).sum(dim=(0, 1))
            for slot in range(1, bs):
                stats[f"hc_topk/{name}/s{slot}"] = sums[slot]

        def head(hidden: torch.Tensor) -> torch.Tensor:
            return F.linear(hidden.float(), weight)

        hidden = draft_hidden.reshape(*shape, -1)
        teacher = teacher_ids_flat.view(shape) if teacher_ids_flat is not None else None
        add("count", torch.ones(shape, device=draft_hidden.device))

        # The attentive correction's context, by draft row (None for other drafters).
        slots = torch.arange(n_blocks * bs, device=draft_hidden.device).view(n_blocks, bs)
        base = head(hidden)
        corrected = head(
            correction(hidden, embed(prev_token_ids), context=self._acorr_context_for(slots, bs))
        )
        full_pick = corrected.argmax(dim=-1)
        add("changes_argmax", full_pick != base.argmax(dim=-1))
        rank = (base > base.gather(-1, full_pick.unsqueeze(-1))).sum(dim=-1)
        for t in (1, 2, 4, 8, 16, 32, 64, 128, 256, 1024):
            add(f"rank_lt{t}", rank < t)
        if teacher is not None:
            add("acc_tgt_full", full_pick == teacher)

        tops = {k: base.topk(k, dim=-1).indices for k in topks}
        base_rows = base.view(-1, base.size(-1))
        corrected_rows = corrected.view(-1, corrected.size(-1))
        for k, top in tops.items():
            top_rows = top.view(-1, k)
            pick = torch.empty(base_rows.size(0), dtype=torch.long, device=base.device)
            tv = torch.empty(base_rows.size(0), device=base.device)
            for start in range(0, base_rows.size(0), 1024):
                sl = slice(start, start + 1024)
                rows_top = top_rows[sl]
                hybrid = base_rows[sl].scatter(
                    -1, rows_top, corrected_rows[sl].gather(-1, rows_top)
                )
                pick[sl] = hybrid.argmax(dim=-1)
                p = torch.softmax(hybrid / 0.9, dim=-1)
                q = torch.softmax(corrected_rows[sl] / 0.9, dim=-1)
                tv[sl] = 0.5 * (p - q).abs().sum(dim=-1)
            pick = pick.view(shape)
            add(f"tf_agree_k{k}", pick == full_pick)
            if teacher is not None:
                add(f"acc_tgt_k{k}", pick == teacher)
            add(f"tv09_k{k}", tv)
        del corrected, corrected_rows

        anchor = prev_token_ids[..., 0]
        full_prev, full_ok = anchor, torch.ones_like(anchor, dtype=torch.bool)
        chain_tgt_full = torch.zeros(shape, dtype=torch.bool, device=anchor.device)
        prev = {k: anchor for k in topks}
        same = {k: torch.ones_like(full_ok) for k in topks}
        ok = {k: torch.ones_like(full_ok) for k in topks}
        chain_agree = {k: torch.zeros_like(chain_tgt_full) for k in topks}
        chain_tgt = {k: torch.zeros_like(chain_tgt_full) for k in topks}
        for slot in range(1, bs):
            h = hidden[:, :, slot]
            context = self._acorr_context_for(slots[:, slot], 1)
            full_prev = head(correction(h, embed(full_prev), context=context)).argmax(dim=-1)
            if teacher is not None:
                full_ok = full_ok & (full_prev == teacher[:, :, slot])
                chain_tgt_full[:, :, slot] = full_ok
            for k in topks:
                scores = head(correction(h, embed(prev[k]), context=context))
                top = tops[k][:, :, slot]
                pick = base[:, :, slot].scatter(-1, top, scores.gather(-1, top)).argmax(dim=-1)
                same[k] = same[k] & (pick == full_prev)
                chain_agree[k][:, :, slot] = same[k]
                if teacher is not None:
                    ok[k] = ok[k] & (pick == teacher[:, :, slot])
                    chain_tgt[k][:, :, slot] = ok[k]
                prev[k] = pick
        for k in topks:
            add(f"chain_agree_k{k}", chain_agree[k])
            if teacher is not None:
                add(f"chain_tgt_k{k}", chain_tgt[k])
        if teacher is not None:
            add("chain_tgt_full", chain_tgt_full)
        return stats

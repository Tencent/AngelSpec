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

"""DFlash training wrapper: prepare blocks and run the draft backbone.

Target context routing, prediction heads and training objectives live in
``dflash_context``, ``heads.dflash`` and ``ops.loss.dflash_objective`` respectively. They
share the wrapper to preserve subclass hooks and state_dict paths.
"""

from contextlib import nullcontext
from typing import List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

# Compatibility exports for existing model helpers and metric consumers.
from angelspec.models.dflash_context import (  # noqa: F401
    INDEX_METRIC_KEYS,
    DFlashContextMixin,
    _candidate_overlap,
    _sum_and_count,
    _target_latent_mismatch,
    _union_candidate_rows,
    _union_layer_candidates,
)
from angelspec.models.heads.dflash import DFlashHeadMixin
from angelspec.models.ops.attention.masks import (  # noqa: F401
    _build_per_layer,
    _create_dflash_mask_mod,
    _create_dflash_sparse_kv_indices,
    build_dflash_masks,
)
from angelspec.models.ops.loss.dflash import (  # noqa: F401
    _DFLASH_E2E_TV_VOCAB_CHUNK_DEFAULT,
    _VALID_DFLASH_LOSS_OBJECTIVES,
    _accept_rates,
    _dflash_e2e_tv_vocab_chunk,
    _dflash_loss_chunk,
    _dpace_position_weights,
    _hc_topk_hits,
)
from angelspec.models.ops.loss.dflash_objective import DFlashLossInputs, DFlashLossMixin
from angelspec.models.ops.mrope import (
    draft_block_positions,
    mrope_text_block_mask,
    validate_mrope_positions,
)
from angelspec.utils.logging import logger


class DFlashModel(DFlashContextMixin, DFlashHeadMixin, DFlashLossMixin, nn.Module):
    """DFlash training wrapper.

    Wraps the DFlash draft model with training-specific logic:
      - Random anchor sampling with block_keep_mask
      - Block-causal attention mask via FlexAttention
      - Noise input construction (anchor + MASK)
      - Cross-entropy loss with exponential decay weighting
      - Per-position loss_mask application
      - The drafter's optional hidden-states correction, before the LM head
      - The drafter's optional path selector, reranking the unary top-k
      - The drafter's optional MTP fusion, added to the block input
    """

    def __init__(
        self,
        draft_model,
        block_size: int = 16,
        num_anchors: int = 512,
        loss_decay_gamma: float = 7.0,
        fp32_lm_head: bool = True,
        gate_entropy_weight: float = 0.0,
        loss_objective: str = "decay",
        dpace_alpha: float = 0.5,
        ce_loss_alpha: float = 1.0,
        l1_loss_alpha: float = 0.0,
        kl_loss_weight: float = 0.0,
        kl_topk: int = 10,
        lk_loss_weight: float = 0.0,
        lk_loss_type: str = "hybrid",
        lk_eta: float = 3.0,
        e2e_tv_loss_weight: float = 0.0,
        e2e_tv_vocab_chunk: Optional[int] = None,
        path_selector_loss_alpha: float = 1.0,
        path_selector_teacher_labels: bool = True,
        path_selector_objective_weighting: bool = True,
        sp_size: int = 1,
        sp_rank: int = 0,
        sp_group=None,
        causal_attn: bool = False,
        loss_checkpoint_chunks: bool = False,
        attn_diag_blocks: int = 0,
        attn_oracle: str = "",
        attn_oracle_layers: Optional[List[int]] = None,
        hc_topk_diag: Optional[List[int]] = None,
        eval_accept_temperature: Optional[float] = None,
        attentive_correction_eval_off: bool = False,
    ):
        super().__init__()
        loss_objective = loss_objective.lower()
        if loss_objective not in _VALID_DFLASH_LOSS_OBJECTIVES:
            valid = ", ".join(sorted(_VALID_DFLASH_LOSS_OBJECTIVES))
            raise ValueError(
                f"Unknown DFlash loss objective {loss_objective!r}; expected one of {valid}"
            )
        if not 0.0 <= dpace_alpha <= 1.0:
            raise ValueError(f"dflash_dpace_alpha must be in [0, 1], got {dpace_alpha}")

        self.loss_checkpoint_chunks = loss_checkpoint_chunks
        self.draft_model = draft_model
        cfg = getattr(draft_model, "config", None)
        self.uses_mrope = bool(
            (getattr(cfg, "rope_parameters", None) or {}).get("mrope_section")
            and getattr(cfg, "attention_type", None) == "mla"
        )
        # The context window rides on the drafter's config too, so the exported
        # config.json records the window the drafter was trained under.
        self.context_local_window = getattr(cfg, "context_local_window", None)
        # With sample_from_anchor, slot 0 predicts the token after the anchor.
        self.sample_from_anchor = bool(getattr(cfg, "sample_from_anchor", False))
        self._label_shift = int(self.sample_from_anchor)
        self.first_pred_slot = 1 - self._label_shift
        logit_correction = getattr(draft_model, "logit_correction", None)
        num_slots = getattr(logit_correction, "num_slots", None)
        if num_slots is not None and num_slots < block_size - self.first_pred_slot:
            raise ValueError(
                f"logit_correction_num_slots={num_slots} scales fewer slots than the "
                f"{block_size - self.first_pred_slot} a block of {block_size} predicts"
            )
        # Number of highest uncorrected logits the hidden correction reaches
        # (DFlashConfig.enable_hidden_correction_topk); 0 corrects every logit.
        self.hidden_correction_topk = (
            int(cfg.hidden_correction_topk)
            if getattr(cfg, "enable_hidden_correction_topk", False)
            else 0
        )
        if (
            self.hidden_correction_topk
            and type(self)._compute_draft_logits is not DFlashModel._compute_draft_logits
        ):
            raise ValueError(
                f"{type(self).__name__} computes its own draft logits and would ignore "
                "enable_hidden_correction_topk"
            )
        # Top-k candidate ids of the latest _compute_draft_logits call, read right after
        # it for the hc_topk_recall metric; stays None without hidden_correction_topk.
        self._hc_topk_candidates: Optional[torch.Tensor] = None
        # Whether each slot's previous token tops the previous slot's uncorrected logits
        # (``[B, N]``, slots 0 and 1 False) in the latest _compute_draft_logits call, read
        # right after it for the hc_prev_top1_rate / hc_acc_prev_* metrics; stays None
        # without hidden_correction_topk.
        self._hc_prev_top1: Optional[torch.Tensor] = None
        self._init_target_context(draft_model, cfg)
        self.block_size = block_size
        self.num_anchors = num_anchors
        self.loss_decay_gamma = loss_decay_gamma
        # fp32 draft logits before CE: FSDP2's bf16 compute otherwise rounds ~2% of
        # small-margin argmax decisions that CE grad and the acc metric depend on.
        self.fp32_lm_head = fp32_lm_head
        # Optional sparsity penalty on the gated_sum layer-selection gate (plan B).
        # Default 0 => no-op; only takes effect on a DFlashGatedDraftModel.
        self.gate_entropy_weight = gate_entropy_weight
        # Loss objective + optional distillation terms (unified loss architecture).
        self.loss_objective = loss_objective
        self.dpace_alpha = dpace_alpha
        self.ce_loss_alpha = float(ce_loss_alpha)
        self.l1_loss_alpha = float(l1_loss_alpha)
        # KL / LK distillation against the target's true last-layer logits. Both
        # are convex-mix coefficients in [0, 1] against CE; LK and KL are mutually
        # exclusive (LK takes precedence when both are set).
        self.kl_loss_weight = float(kl_loss_weight)
        self.kl_topk = int(kl_topk)
        self.lk_loss_weight = float(lk_loss_weight)
        self.lk_loss_type = str(lk_loss_type)
        self.lk_eta = float(lk_eta)
        # End-to-end multi-step TV loss (independent term, added to the total;
        # not mutually exclusive with KL/LK). 0 => off. Fixed T=1.
        self.e2e_tv_loss_weight = float(e2e_tv_loss_weight)
        # Vocab-dim chunk size for the streaming softmax+min inside
        # ``_compute_e2e_tv_loss``. ``None`` defers to env var
        # ``ANGELSPEC_DFLASH_E2E_TV_VOCAB_CHUNK`` and then the module default
        # (see ``_compute_e2e_tv_loss``). Expose as a knob so users can trade
        # peak GPU memory vs. kernel launches without touching env vars.
        self.e2e_tv_vocab_chunk = (
            int(e2e_tv_vocab_chunk) if e2e_tv_vocab_chunk is not None else None
        )
        # Weight of the path selector's K-way CE. Independent term added on top of
        # the total (like e2e-TV), and a no-op unless the drafter built a selector
        # (``enable_path_selector`` in the draft config).
        self.path_selector_loss_alpha = float(path_selector_loss_alpha)
        # Label the selector with the target's argmax once the corpus CE no longer
        # drives the unary head (KL/LK displace it, ce_loss_alpha=0 drops it), so both
        # heads optimize the same token distribution (see the selector block in
        # ``forward``). False pins it to the corpus token.
        self.path_selector_teacher_labels = bool(path_selector_teacher_labels)
        # Whether the selector's K-way CE rides ``objective_weights`` (decay /
        # D-PACE) like the unary terms, or weighs every supervised position
        # equally. The continuation-value argument behind D-PACE is about which
        # block position is worth fixing, but the selector's parameters are two
        # token-indexed codebooks plus one projection — shared across positions
        # and teacher-forced on ground-truth predecessors at every slot — so the
        # position weighting mostly reshapes the bigram statistics it sees rather
        # than allocating capacity. False trains it on the unweighted mask.
        self.path_selector_objective_weighting = bool(path_selector_objective_weighting)
        self.sp_size = sp_size
        self.sp_rank = sp_rank
        self.sp_group = sp_group
        self.causal_attn = bool(causal_attn)
        # One-shot runtime proof that context/anchors were actually sharded.
        self._usp_runtime_logged = False
        if getattr(cfg, "context_kv_source_layers", None) is not None and self.sp_size > 1:
            raise NotImplementedError(
                "context_kv_source_layers hands a layer's local context latent to later layers, "
                "which would then read one shard of it; USP (sp_size > 1) is not supported"
            )
        # loss_components entries from the last backbone pass (see _add_mtp_fusion).
        self._mtp_fusion_stats: dict = {}
        self._mtp_fusion_logged = False
        # Attentive correction (DFlashConfig.attentive_correction): the context of its
        # source draft layer, set by each backbone pass, and its output's size per block
        # range for logging. attentive_correction_eval_off leaves it out at eval.
        correction = getattr(draft_model, "hidden_correction", None)
        self._acorr = getattr(correction, "attention", None) is not None
        self._acorr_source: Optional[int] = None
        if self._acorr:
            if self.target_kv_layers is None:
                raise ValueError(
                    "attentive_correction reads a draft layer's target latents; set "
                    "target_kv_layers"
                )
            if not self._sparse_kv_attention:
                raise ValueError(
                    "attentive_correction reads a draft layer's context candidates and target "
                    "latents; it needs target_index_layer on key lists "
                    "(a DSA kernel backend such as tilelang, or grouped / flex_attention)"
                )
            self._acorr_source = int(draft_model.config.attentive_correction_source_layer) % len(
                draft_model.layers
            )
        self._acorr_block_keys = self._acorr and bool(correction.attention.block_keys)
        self.acorr_eval_off = bool(attentive_correction_eval_off)
        self._acorr_context: Optional[dict] = None
        self._acorr_sums: dict = {}
        # Eval-only draft-vs-target attention comparison (dflash_attn_diag) or intervention
        # (dflash_attn_oracle, which takes precedence); both need the frozen target attention
        # copies the trainer attaches.
        self.attn_diag_blocks = int(attn_diag_blocks)
        self.attn_oracle = str(attn_oracle or "")
        self.attn_oracle_layers = list(attn_oracle_layers) if attn_oracle_layers else None
        if self.sp_size > 1 and (self._acorr or self.attn_diag_blocks > 0 or self.attn_oracle):
            raise NotImplementedError(
                "the attentive correction and the attention diagnostic/oracle read the target "
                "hidden over the whole context on one rank; USP (sp_size > 1) is not supported"
            )
        self._attn_diag_teachers: list = []
        self._attn_diag_stats: dict = {}
        # Eval-only fidelity check of the top-K hidden correction (dflash_hc_topk_diag).
        self.hc_topk_diag = sorted({int(k) for k in hc_topk_diag}) if hc_topk_diag else []
        if self.hc_topk_diag and self._acorr_block_keys:
            raise ValueError(
                "dflash_hc_topk_diag walks one slot at a time and does not feed the attentive "
                "correction's block keys (attentive_correction_block_keys)"
            )
        # Eval-only sampling acceptance at this temperature (dflash_eval_accept_temperature).
        if eval_accept_temperature is not None and not eval_accept_temperature > 0:
            raise ValueError(
                f"dflash_eval_accept_temperature must be > 0, got {eval_accept_temperature}"
            )
        self.eval_accept_temperature = eval_accept_temperature

    def _usp_pad(
        self,
        input_ids: torch.Tensor,
        loss_mask: torch.Tensor,
        hidden_states_list: List[torch.Tensor],
        last_hidden_states: Optional[torch.Tensor] = None,
        ctx_doc_ids: Optional[torch.Tensor] = None,
        base_position_ids: Optional[torch.Tensor] = None,
        context_pre_sharded: bool = False,
    ):
        """Right-pad the full sequence to a multiple of ``sp_size`` (pad tokens
        get loss/attention mask 0) so every SP rank gets an equal context shard.
        """
        if self.sp_size <= 1:
            return (
                input_ids,
                loss_mask,
                hidden_states_list,
                last_hidden_states,
                ctx_doc_ids,
                base_position_ids,
            )
        seq_len = input_ids.shape[1]
        rem = seq_len % self.sp_size
        if rem == 0:
            return (
                input_ids,
                loss_mask,
                hidden_states_list,
                last_hidden_states,
                ctx_doc_ids,
                base_position_ids,
            )
        pad = self.sp_size - rem
        input_ids = F.pad(input_ids, (0, pad), value=0)
        loss_mask = F.pad(loss_mask, (0, pad), value=0)
        if not context_pre_sharded:
            hidden_states_list = [F.pad(h, (0, 0, 0, pad), value=0.0) for h in hidden_states_list]
        if last_hidden_states is not None:
            last_hidden_states = F.pad(last_hidden_states, (0, 0, 0, pad), value=0.0)
        if ctx_doc_ids is not None:
            ctx_doc_ids = F.pad(ctx_doc_ids, (0, pad), value=-1)
        if base_position_ids is not None:
            base_position_ids = F.pad(base_position_ids, (0, pad), value=0)
        return (
            input_ids,
            loss_mask,
            hidden_states_list,
            last_hidden_states,
            ctx_doc_ids,
            base_position_ids,
        )

    def _sample_anchor_positions(
        self,
        seq_len: int,
        loss_mask: torch.Tensor,
        device: torch.device,
        ctx_doc_ids: Optional[torch.Tensor] = None,
        injected_anchors: Optional[torch.Tensor] = None,
        injected_keep_mask: Optional[torch.Tensor] = None,
        anchor_eligibility: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample anchor positions per sample; returns (anchors, keep_mask).

        Always returns exactly ``self.num_anchors`` anchor slots so that
        ``Q_LEN = num_anchors * block_size`` is constant across steps,
        preventing FlexAttention recompilation from shape changes.  Samples
        with fewer valid positions use ``block_keep_mask=False`` for the
        excess slots (those blocks are skipped by the block-sparse kernel).

        Args:
            seq_len: sequence length
            loss_mask: [B, seq_len] — 1 for valid positions, 0 for padding
            device: torch device
            ctx_doc_ids: [B, seq_len] long — per-token document id (padding=-1)
                for sequence packing. When provided, an anchor ``a`` is eligible
                only if its whole block ``[a, a+block_size)`` stays inside a single
                document (``ctx_doc_ids[a] == ctx_doc_ids[a+block_size-1] >= 0``),
                so blocks never straddle a packed doc boundary. When None (legacy
                pad-to-longest path), only ``loss_mask`` gates eligibility.
            injected_anchors: [B, num_anchors] — if provided, bypass random
                sampling and use these anchors verbatim (for deterministic tests).
            injected_keep_mask: [B, num_anchors] bool — validity mask paired with
                ``injected_anchors``. If None while ``injected_anchors`` is given,
                all slots are treated as valid.

        Returns:
            anchors: [B, num_anchors] — sampled anchor positions (sorted)
            keep_mask: [B, num_anchors] — True for valid sampled anchors
        """
        bs = self.block_size
        bsz = loss_mask.shape[0]
        # The last slot's label, at a + bs - 1 + label shift, must exist.
        span = bs + self._label_shift
        max_anchor = max(seq_len - span, 0)
        max_n = self.num_anchors
        if anchor_eligibility is not None and anchor_eligibility.shape != loss_mask.shape:
            raise ValueError("Anchor eligibility must match loss_mask [B, L]")

        # Deterministic injection path: use given anchors as-is.
        if injected_anchors is not None:
            anchors = injected_anchors.to(device=device, dtype=torch.long)
            if injected_keep_mask is not None:
                keep_mask = injected_keep_mask.to(device=device, dtype=torch.bool)
            else:
                keep_mask = torch.ones(bsz, max_n, dtype=torch.bool, device=device)
            anchors = torch.where(keep_mask, anchors, 0)
            if anchor_eligibility is not None:
                in_bounds = (anchors >= 0) & (anchors < seq_len)
                eligible = torch.gather(anchor_eligibility, 1, anchors.clamp(0, seq_len - 1))
                if bool((keep_mask & ~(in_bounds & eligible)).any()):
                    raise ValueError(
                        "DFlash MRoPE blocks require consecutive text positions without visual tokens"
                    )
            return anchors, keep_mask

        if max_anchor == 0:
            logger.warning(
                f"Sequence too short for anchor sampling (seq_len={seq_len}, "
                f"block_size={bs}). Returning dummy anchors so loss is zero."
            )
            anchors = torch.zeros(bsz, max_n, dtype=torch.long, device=device)
            keep_mask = torch.zeros(bsz, max_n, dtype=torch.bool, device=device)
            return anchors, keep_mask

        valid = loss_mask[:, : max_anchor + 1] > 0.5
        if anchor_eligibility is not None:
            valid = valid & anchor_eligibility[:, : max_anchor + 1]

        # Sequence packing: an anchor's block and labels [a, a+span) must not straddle
        # a doc boundary. Documents are contiguous, so requiring the first and last
        # token to share a non-padding doc id is sufficient.
        if ctx_doc_ids is not None:
            doc = ctx_doc_ids.to(device=device)
            head_doc = doc[:, : max_anchor + 1]
            tail_doc = doc[:, span - 1 : span - 1 + max_anchor + 1]
            same_doc = (head_doc == tail_doc) & (head_doc >= 0)
            valid = valid & same_doc

        valid_counts = valid.sum(dim=1)

        indices = torch.arange(max_anchor + 1, device=device).unsqueeze(0).expand(bsz, -1)
        masked_indices = torch.where(valid, indices, seq_len + 1)

        random_vals = torch.rand(bsz, max_anchor + 1, device=device)
        random_vals = torch.where(valid, random_vals, 2.0)

        _, sorted_idx = random_vals.sort(dim=1)
        gathered = torch.gather(masked_indices, 1, sorted_idx)

        # Take up to num_anchors slots; pad with zeros if fewer valid positions
        take_n = min(max_n, gathered.shape[1])
        selected = gathered[:, :take_n].sort(dim=1).values
        if take_n < max_n:
            pad = torch.zeros(bsz, max_n - take_n, dtype=torch.long, device=device)
            selected = torch.cat([selected, pad], dim=1)
        anchors = selected

        keep_mask = torch.arange(max_n, device=device).unsqueeze(0) < valid_counts.unsqueeze(
            1
        ).clamp(max=max_n)
        anchors = torch.where(keep_mask, anchors, 0)

        return anchors, keep_mask

    def _mrope_anchor_mask(self, input_ids, position_ids):
        if not self.uses_mrope:
            return None
        position_ids = validate_mrope_positions(
            position_ids, input_ids.shape[0], input_ids.shape[-1]
        )
        from angelspec.data.positions import position_recipe_from_config

        recipe = position_recipe_from_config(self.draft_model.config)
        visual_ids = ()
        if recipe.provider == "hy_v4_flash":
            visual_ids = tuple(
                value for name, value in vars(recipe).items() if name.endswith("_token_id")
            )
        return mrope_text_block_mask(
            position_ids,
            self.block_size,
            input_ids=input_ids,
            visual_token_ids=visual_ids,
        )

    def _create_position_ids(
        self,
        anchor_positions: torch.Tensor,
        seq_len: int,
        base_position_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Create position IDs for context and draft tokens.

        Args:
            anchor_positions: [B, n_blocks] anchor start indices.
            seq_len: context sequence length.
            base_position_ids: [B, seq_len] long — doc-local context positions
                (reset to 0 at each doc boundary) for sequence packing. When
                None (legacy path), context positions are the global
                ``arange(seq_len)`` and draft positions are ``anchor + offset``.
                When provided, context positions are taken verbatim and draft
                positions are ``base_position_ids[anchor] + offset`` so RoPE is
                doc-aware (each packed document starts at position 0).
                ``[B, 3, seq_len]`` (M-RoPE t/h/w rows) yields ``[B, 3, *]`` outputs.
        """
        bsz, n_blocks = anchor_positions.shape
        device = anchor_positions.device
        offsets = torch.arange(self.block_size, device=device).view(1, 1, -1)

        if base_position_ids is not None:
            base = base_position_ids.to(device=device, dtype=torch.long)
            context_position_ids = base
            if base.dim() == 3:
                return context_position_ids, draft_block_positions(
                    anchor_positions, base, self.block_size
                )
            # Doc-local base position at each anchor, then add within-block offset.
            anchor_base = torch.gather(base, 1, anchor_positions)  # [B, n_blocks]
            draft_position_ids = anchor_base.unsqueeze(-1) + offsets
            draft_position_ids = draft_position_ids.view(bsz, -1)
            return context_position_ids, draft_position_ids

        context_position_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(bsz, -1)
        draft_position_ids = anchor_positions.unsqueeze(-1) + offsets
        draft_position_ids = draft_position_ids.view(bsz, -1)

        return context_position_ids, draft_position_ids

    def _create_noise_embed(
        self,
        input_ids: torch.Tensor,
        anchor_positions: torch.Tensor,
        block_keep_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Create noise embeddings: anchor token at block starts, MASK elsewhere."""
        bsz, seq_len = input_ids.shape
        n = anchor_positions.shape[1]
        bs = self.block_size
        device = input_ids.device

        noise_ids = torch.full(
            (bsz, n * bs), self.draft_model.mask_token_id, dtype=torch.long, device=device
        )

        block_starts = torch.arange(n, device=device) * bs
        block_starts = block_starts.unsqueeze(0).expand(bsz, -1)

        valid_anchor_positions = anchor_positions.clamp(0, seq_len - 1)
        anchor_tokens = torch.gather(input_ids, 1, valid_anchor_positions)

        flat_batch_idx = torch.arange(bsz, device=device).unsqueeze(1).expand(bsz, n)
        noise_ids[flat_batch_idx, block_starts] = torch.where(
            block_keep_mask,
            anchor_tokens,
            torch.tensor(self.draft_model.mask_token_id, dtype=torch.long, device=device),
        )

        return self.draft_model.embed_tokens(noise_ids)

    def _add_mtp_fusion(
        self,
        noise_embedding: torch.Tensor,
        anchor_positions: torch.Tensor,
        block_keep_mask: torch.Tensor,
        ctx_doc_ids: Optional[torch.Tensor],
        last_hidden_states: Optional[torch.Tensor],
        target_norm: Optional[nn.Module],
        prev_hidden: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Fuse the anchor with its predecessor's final hidden state within the same document.

        USP passes the predecessor rows directly in ``prev_hidden``.
        """
        self._mtp_fusion_stats = {}
        fusion = getattr(self.draft_model, "mtp_fusion", None)
        if fusion is None:
            return noise_embedding
        if (last_hidden_states is None and prev_hidden is None) or target_norm is None:
            missing = "the target norm" if target_norm is None else "last_hidden_states"
            raise ValueError(
                "mtp_fusion reads the target's final hidden at each anchor's predecessor "
                f"through the target's final norm, but got no {missing}; set "
                "inference.store_last_hidden_states=true"
            )
        bsz, n_blocks = anchor_positions.shape
        if prev_hidden is None:
            seq_len, dim = last_hidden_states.shape[1], last_hidden_states.shape[2]
            anchors = anchor_positions.clamp(0, seq_len - 1)
        else:
            anchors = anchor_positions
        prev = (anchors - 1).clamp(min=0)
        valid = block_keep_mask & (anchor_positions > 0)
        if ctx_doc_ids is not None:
            valid = valid & (ctx_doc_ids.gather(1, prev) == ctx_doc_ids.gather(1, anchors))
        with torch.no_grad():
            if prev_hidden is None:
                prev_hidden = torch.gather(
                    last_hidden_states, 1, prev.unsqueeze(-1).expand(-1, -1, dim)
                )
            prev_hidden = target_norm(prev_hidden)
        noise = noise_embedding.view(bsz, n_blocks, self.block_size, -1)
        delta = fusion(noise[:, :, 0], prev_hidden, self.block_size)
        delta = delta * valid[..., None, None].to(delta.dtype)

        with torch.no_grad():
            keep = valid[..., None, None].float()
            width = 3 if fusion.mode == "fuse012" else 1
            slots = slice(fusion.gate_slot, fusion.gate_slot + width)
            injected = (delta[:, :, slots].float().pow(2) * keep).sum()
            base = (noise[:, :, slots].float().pow(2) * keep).sum()
            gates = [
                g
                for g in (fusion.gate, fusion.gate1, fusion.gate2, fusion.mask_gate)
                if g is not None
            ]
            gate_rms = torch.cat(gates).detach().float().pow(2).mean().sqrt()
            self._mtp_fusion_stats = {
                "mtp_fusion_gate": gate_rms,
                "mtp_fusion_ratio": (injected / base.clamp(min=1e-12)).sqrt(),
            }
            if not self._mtp_fusion_logged and bool(valid.any()):
                self._mtp_fusion_logged = True
                if not dist.is_initialized() or dist.get_rank() == 0:
                    fused = fusion.fuse(noise[:, :, 0], prev_hidden)[valid]
                    anchor_rms = noise[:, :, 0][valid].float().pow(2).mean().sqrt()
                    logger.info(
                        f"[mtp fusion] {self.draft_model.config.mtp_fusion}: "
                        f"{int(valid.sum())}/{valid.numel()} blocks fused; RMS of the fusion "
                        f"{fused.float().pow(2).mean().sqrt():.3f}, of the anchor embeddings "
                        f"{anchor_rms:.3f}, of the gate {gate_rms:.3g}"
                    )
        return (noise + delta).view_as(noise_embedding)

    def _draft_backbone(
        self,
        input_ids: torch.Tensor,
        hidden_states_list: List[torch.Tensor],
        loss_mask: torch.Tensor,
        ctx_doc_ids: Optional[torch.Tensor] = None,
        base_position_ids: Optional[torch.Tensor] = None,
        injected_anchors: Optional[torch.Tensor] = None,
        injected_keep_mask: Optional[torch.Tensor] = None,
        context_pre_sharded: bool = False,
        position_ids: Optional[torch.Tensor] = None,
        last_hidden_states: Optional[torch.Tensor] = None,
        target_norm: Optional[nn.Module] = None,
        fusion_prev_hidden: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Shared DFlash backbone (steps 1-6): context features → anchor
        sampling → noise embedding → position ids → block-causal mask → draft
        forward. ``DFlashModel.forward`` and DSpark/DFly subclasses build the
        draft hidden states this way; only the label/loss tail differs.

        Doc-aware (``ctx_doc_ids`` / ``base_position_ids``) and anchor-injection
        args are threaded through for packing and parity tests. The target's final
        hidden states and norm feed the drafter's MTP fusion, if it has one; under USP,
        where a rank holds no whole sequence, ``fusion_prev_hidden`` carries the final
        hidden at each of this rank's anchors' predecessors instead.

        Returns:
            draft_hidden: [B, n_blocks*block_size, D] pre-loss draft hidden states
            anchor_positions: [B, n_blocks] sampled anchor positions
            block_keep_mask: [B, n_blocks] bool validity of each anchor slot
            n_blocks: number of anchor slots (== num_anchors // sp_size under USP)
        """
        bsz, seq_len = input_ids.shape
        device = input_ids.device
        if self.uses_mrope:
            base_position_ids = validate_mrope_positions(position_ids, bsz, seq_len)
        # Under USP the sequence must already be padded to a multiple of sp_size
        # (see ``_usp_pad``). We keep full input_ids / loss_mask / doc ids for
        # anchor sampling, labels, and the block mask; only the heavy context
        # hidden states are sliced to this rank's shard.
        full_ctx_len = None
        context_hidden_list = hidden_states_list
        local_base_position_ids = base_position_ids
        usp_global_offset = 0

        if self.sp_size > 1:
            if seq_len % self.sp_size != 0:
                raise ValueError(
                    f"USP requires seq_len divisible by sp_size "
                    f"(got seq_len={seq_len}, sp_size={self.sp_size}); call _usp_pad first"
                )
            full_ctx_len = seq_len
            shard = seq_len // self.sp_size
            usp_global_offset = self.sp_rank * shard
            sl = slice(usp_global_offset, usp_global_offset + shard)
            if context_pre_sharded:
                context_hidden_list = hidden_states_list
                expected = shard
                actual = context_hidden_list[0].shape[1] if context_hidden_list else 0
                if actual != expected:
                    raise ValueError(
                        f"Pre-sharded USP context length mismatch: got {actual}, expected {expected}"
                    )
            else:
                context_hidden_list = [h[:, sl] for h in hidden_states_list]
            if base_position_ids is not None:
                local_base_position_ids = base_position_ids[..., sl]

        # A drafter reusing the target's latents has no context projection to run.
        context_feature = (
            None
            if self.target_kv_layers is not None
            else self.draft_model.extract_context_feature(context_hidden_list)
        )

        anchor_positions, block_keep_mask = self._sample_anchor_positions(
            seq_len,
            loss_mask,
            device,
            ctx_doc_ids=ctx_doc_ids,
            injected_anchors=injected_anchors,
            injected_keep_mask=injected_keep_mask,
            anchor_eligibility=self._mrope_anchor_mask(input_ids, position_ids),
        )

        if self.sp_size > 1:
            # All ranks sample (keeping RNG consumption uniform); rank 0's
            # result wins via broadcast. Skip broadcast when test-injected.
            # Then stride anchors across SP (compute shard) while context is
            # seq-sharded (memory shard) and gathered inside attention.
            if injected_anchors is None:
                sp_src = dist.get_global_rank(self.sp_group, 0)
                dist.broadcast(anchor_positions, src=sp_src, group=self.sp_group)
                bkm_u8 = block_keep_mask.to(torch.uint8)
                dist.broadcast(bkm_u8, src=sp_src, group=self.sp_group)
                block_keep_mask = bkm_u8.bool()
            anchor_positions = anchor_positions[:, self.sp_rank :: self.sp_size].contiguous()
            block_keep_mask = block_keep_mask[:, self.sp_rank :: self.sp_size].contiguous()

        n_blocks = anchor_positions.shape[1]

        if self.sp_size > 1 and not self._usp_runtime_logged:
            self._usp_runtime_logged = True
            # Rank 0 only: one clear proof line; other ranks would only repeat
            # the same ratios with a different sp_rank offset.
            if dist.get_rank() == 0:
                local_ctx = int(full_ctx_len) // self.sp_size
                n_ctx_layers = len(context_hidden_list)
                hidden_dim = int(context_hidden_list[0].shape[-1]) if context_hidden_list else 0
                elem_bytes = context_hidden_list[0].element_size() if context_hidden_list else 2
                # Approximate resident target-hidden footprint before vs after shard.
                full_bytes = n_ctx_layers * bsz * int(full_ctx_len) * hidden_dim * elem_bytes
                local_bytes = n_ctx_layers * bsz * local_ctx * hidden_dim * elem_bytes
                mem_msg = ""
                if torch.cuda.is_available() and input_ids.is_cuda:
                    alloc_gb = torch.cuda.memory_allocated(input_ids.device) / (1024**3)
                    peak_gb = torch.cuda.max_memory_allocated(input_ids.device) / (1024**3)
                    mem_msg = f" cuda_alloc={alloc_gb:.2f}GiB cuda_peak={peak_gb:.2f}GiB"
                logger.info(
                    f"[USP] runtime shard active: sp_rank={self.sp_rank}/{self.sp_size} "
                    f"full_ctx={full_ctx_len} local_ctx={local_ctx} "
                    f"n_blocks={n_blocks} (global_anchors~{n_blocks * self.sp_size}) "
                    f"context_feature="
                    f"{None if context_feature is None else tuple(context_feature.shape)} "
                    f"target_hidden~{local_bytes / (1024**2):.1f}MiB/rank "
                    f"(vs ~{full_bytes / (1024**2):.1f}MiB if unsharded, "
                    f"~{self.sp_size}x resident save){mem_msg}"
                )

        # Noise embed gathers from FULL input_ids at global anchor positions.
        noise_embedding = self._create_noise_embed(input_ids, anchor_positions, block_keep_mask)
        if (
            self.sp_size > 1
            and fusion_prev_hidden is None
            and getattr(self.draft_model, "mtp_fusion", None) is not None
            and (last_hidden_states is None or last_hidden_states.shape[1] != seq_len)
        ):
            raise ValueError(
                "under USP the MTP fusion reads the target's final hidden at this rank's "
                "anchors' predecessors: pass teacher_hidden_at_labels, or the whole-sequence "
                "last_hidden_states"
            )
        noise_embedding = self._add_mtp_fusion(
            noise_embedding,
            anchor_positions,
            block_keep_mask,
            ctx_doc_ids,
            last_hidden_states,
            target_norm,
            prev_hidden=fusion_prev_hidden,
        )

        _, draft_position_ids = self._create_position_ids(
            anchor_positions, seq_len, base_position_ids=base_position_ids
        )
        if self.sp_size > 1:
            shard = seq_len // self.sp_size
            if local_base_position_ids is not None:
                context_position_ids = local_base_position_ids
            else:
                context_position_ids = (
                    torch.arange(
                        usp_global_offset,
                        usp_global_offset + shard,
                        device=device,
                        dtype=torch.long,
                    )
                    .unsqueeze(0)
                    .expand(bsz, -1)
                )
        else:
            context_position_ids, _ = self._create_position_ids(
                anchor_positions, seq_len, base_position_ids=base_position_ids
            )

        # Block mask / attention see the FULL context length under USP (Ulysses
        # all-to-all reconstructs it); local shard length only feeds projections.
        mask_ctx_len = full_ctx_len if full_ctx_len is not None else seq_len

        # Per draft layer; layers reading the same target layer share one tensor, so
        # each distinct candidate set gets one block mask / index list below.
        ctx_candidates, ctx_candidate_indices = (
            self._target_index_candidates(
                input_ids,
                context_hidden_list,
                anchor_positions,
                block_keep_mask,
                ctx_doc_ids,
                position_ids=base_position_ids if self.uses_mrope else None,
            )
            if self.target_index_layer is not None
            else (None, None)
        )
        block_mask, sparse_kv_indices = build_dflash_masks(
            anchor_positions=anchor_positions,
            block_keep_mask=block_keep_mask,
            ctx_len=mask_ctx_len,
            block_size=self.block_size,
            ctx_doc_ids=ctx_doc_ids,
            windows=self._context_windows,
            causal=self.causal_attn,
            candidates=ctx_candidate_indices if self._sparse_kv_attention else ctx_candidates,
            sparse=self._sparse_kv_attention,
            alignment=self._sparse_kv_alignment,
            target_index_topk=self.target_index_topk,
            two_segment=self._two_segment_kv,
        )

        # Index lists go to DFlashDraftModel (DSpark's too) and to drafters that declare
        # sparse_kv_attention; only DFlashDraftModel takes target latents.
        draft_kwargs = {}
        if sparse_kv_indices is not None:
            draft_kwargs["sparse_kv_indices"] = sparse_kv_indices
        probe = None
        if self.target_kv_layers is not None:
            draft_kwargs["context_latents"] = self._target_kv_context(
                input_ids,
                context_hidden_list,
                ctx_doc_ids,
                position_ids=base_position_ids if self.uses_mrope else None,
            )
            probe = self._attn_probe(
                input_ids,
                hidden_states_list,
                loss_mask,
                anchor_positions,
                block_keep_mask,
                ctx_doc_ids,
            )
        with probe.hooks() if probe is not None else nullcontext():
            draft_hidden = self.draft_model(
                draft_input_ids=None,
                context_feature=context_feature,
                draft_position_ids=draft_position_ids,
                context_position_ids=context_position_ids,
                block_mask=block_mask,
                noise_embedding=noise_embedding,
                full_ctx_len=full_ctx_len,
                **draft_kwargs,
            )
        self._attn_diag_stats = probe.stats() if probe is not None else {}

        self._set_acorr_context(draft_kwargs, sparse_kv_indices, draft_position_ids)

        return draft_hidden, anchor_positions, block_keep_mask, n_blocks

    @torch.no_grad()
    def propose_blocks(
        self,
        input_ids: torch.Tensor,
        hidden_states_list: List[torch.Tensor],
        loss_mask: torch.Tensor,
        lm_head_weight: torch.Tensor,
        ctx_doc_ids: Optional[torch.Tensor] = None,
        base_position_ids: Optional[torch.Tensor] = None,
        injected_anchors: Optional[torch.Tensor] = None,
        injected_keep_mask: Optional[torch.Tensor] = None,
        context_pre_sharded: bool = False,
        position_ids: Optional[torch.Tensor] = None,
        last_hidden_states: Optional[torch.Tensor] = None,
        target_norm: Optional[nn.Module] = None,
    ):
        """On-policy DFlash proposal for OPD packed tree-forward scoring (no grad).

        Runs the block-parallel draft and returns the argmax'd proposals. The
        within-block layout is ``[anchor_slot(0), pred@1, ..., pred@{B-1}]``: slot
        0 is the anchor input, slots 1..B-1 are the draft's proposed tokens for
        absolute positions ``anchor+1 .. anchor+B-1``. The caller drops slot 0 and
        feeds the B-1 proposals as branch tokens to ``build_tree_layout`` (block
        length B-1), then dispatches ``score_packed`` for the teacher distribution.
        ``last_hidden_states`` / ``target_norm`` are only read by an MTP fusion.

        Returns:
            proposals: [B, n_blocks, block_size] long — argmax per within-block slot.
            anchor_positions: [B, n_blocks] long.
            block_keep_mask: [B, n_blocks] bool — valid anchors.
        """
        if self.sample_from_anchor:
            raise NotImplementedError(
                "OPD proposals assume slot 0 is the anchor input, not a prediction"
            )
        if self.uses_mrope:
            position_ids = validate_mrope_positions(
                position_ids, input_ids.shape[0], input_ids.shape[-1]
            )
            position_pad = (-input_ids.shape[-1]) % self.sp_size if self.sp_size > 1 else 0
            position_ids = F.pad(position_ids, (0, position_pad))
        (
            input_ids,
            loss_mask,
            hidden_states_list,
            last_hidden_states,
            ctx_doc_ids,
            base_position_ids,
        ) = self._usp_pad(
            input_ids,
            loss_mask,
            hidden_states_list,
            last_hidden_states=last_hidden_states,
            ctx_doc_ids=ctx_doc_ids,
            base_position_ids=base_position_ids,
            context_pre_sharded=context_pre_sharded,
        )
        bsz = input_ids.shape[0]
        draft_hidden, anchor_positions, block_keep_mask, n_blocks = self._draft_backbone(
            input_ids,
            hidden_states_list,
            loss_mask,
            ctx_doc_ids=ctx_doc_ids,
            base_position_ids=base_position_ids,
            injected_anchors=injected_anchors,
            injected_keep_mask=injected_keep_mask,
            position_ids=position_ids,
            context_pre_sharded=context_pre_sharded,
            last_hidden_states=last_hidden_states,
            target_norm=target_norm,
        )
        logits = (
            self.draft_model.lm_head(draft_hidden)
            if hasattr(self.draft_model, "lm_head")
            else F.linear(draft_hidden, lm_head_weight)
        )
        proposals = logits.view(bsz, n_blocks, self.block_size, -1).argmax(-1)
        return proposals, anchor_positions, block_keep_mask

    def forward(
        self,
        input_ids: torch.Tensor,
        hidden_states_list: List[torch.Tensor],
        loss_mask: torch.Tensor,
        lm_head_weight: torch.Tensor,
        last_hidden_states: Optional[torch.Tensor] = None,
        teacher_hidden_at_labels: Optional[torch.Tensor] = None,
        target_norm: Optional[nn.Module] = None,
        ctx_doc_ids: Optional[torch.Tensor] = None,
        base_position_ids: Optional[torch.Tensor] = None,
        injected_anchors: Optional[torch.Tensor] = None,
        injected_keep_mask: Optional[torch.Tensor] = None,
        context_pre_sharded: bool = False,
        return_draft: bool = False,
        position_ids: Optional[torch.Tensor] = None,
        opd_on_policy_prev: bool = False,
        fusion_prev_hidden: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        """Full DFlash training forward pass.

        Args:
            input_ids: [B, seq_len] token IDs.
            hidden_states_list: per-target-layer [B, seq_len, D] hidden states.
            loss_mask: [B, seq_len] 1 for supervised positions.
            lm_head_weight: frozen target LM head weight.
            last_hidden_states: [B, seq_len, D] target pre-norm final hidden states.
            teacher_hidden_at_labels: [B, n_blocks, block_size, D] pre-gathered
                teacher rows for this rank's anchors. USP uses this to avoid moving
                the full final-layer sequence to GPU.
            target_norm: target model's final RMSNorm module, applied to
                ``last_hidden_states`` before the LM head so teacher logits match
                inference-time output. None => teacher logits from raw hidden.
            ctx_doc_ids: [B, seq_len] long — per-token document id (padding=-1)
                for sequence packing. When None (default), the whole sequence is
                treated as one document (legacy pad-to-longest path). When given,
                anchor sampling, the block-causal mask, and RoPE positions all
                become doc-aware so packed segments never attend across doc
                boundaries.
            base_position_ids: [B, seq_len] long — doc-local context positions
                (reset to 0 at each doc boundary) used for RoPE when packing.
                Required to be paired with ``ctx_doc_ids``; ignored when
                ``ctx_doc_ids`` is None.
            injected_anchors: [B, num_anchors] — bypass random anchor sampling
                (parity tests only). See ``_sample_anchor_positions``.
            injected_keep_mask: [B, num_anchors] bool — validity for injected
                anchors.
            return_draft: half on-policy OPD — additionally return the OPD dict
                (grad-carrying draft hidden + detached proposals/anchors) as a
                trailing 7th element so the trainer can build the tree, score it,
                and add the OPD-KL term.
            fusion_prev_hidden: [B, n_blocks, D] pre-norm teacher rows at anchor - 1.

        Returns:
            loss: scalar training loss (objective-weighted, + optional distill)
            accuracy: scalar accuracy (binary mask, no decay)
            loss_per_position: [block_size] mean loss per slot. Slot 0 is supervised
                only with ``sample_from_anchor``.
            acc_per_position: [block_size] mean accuracy at each within-block position
            count_per_position: [block_size] valid label count at each within-block
                position before loss decay is applied
            loss_components: dict of per-component loss scalars for logging
                (``ce_loss``/``kl_loss``/``lk_loss``; subclasses add more).
            opd (only when return_draft=True): dict for OPD tree scoring.
        """
        if self.uses_mrope:
            position_ids = validate_mrope_positions(
                position_ids, input_ids.shape[0], input_ids.shape[-1]
            )
            position_pad = (-input_ids.shape[-1]) % self.sp_size if self.sp_size > 1 else 0
            position_ids = F.pad(position_ids, (0, position_pad))
        (
            input_ids,
            loss_mask,
            hidden_states_list,
            last_hidden_states,
            ctx_doc_ids,
            base_position_ids,
        ) = self._usp_pad(
            input_ids,
            loss_mask,
            hidden_states_list,
            last_hidden_states=last_hidden_states,
            ctx_doc_ids=ctx_doc_ids,
            base_position_ids=base_position_ids,
            context_pre_sharded=context_pre_sharded,
        )
        seq_len = input_ids.shape[1]
        device = input_ids.device

        # Without label shift, teacher row 0 already holds the anchor's predecessor.
        if (
            fusion_prev_hidden is None
            and self.sp_size > 1
            and teacher_hidden_at_labels is not None
        ):
            if (
                self.sample_from_anchor
                and getattr(self.draft_model, "mtp_fusion", None) is not None
            ):
                raise ValueError(
                    "USP with sample_from_anchor and mtp_fusion requires explicit "
                    "fusion_prev_hidden (at anchor - 1), because teacher_hidden_at_labels "
                    "starts at anchor"
                )
            fusion_prev_hidden = teacher_hidden_at_labels[:, :, 0]
        draft_hidden, anchor_positions, block_keep_mask, n_blocks = self._draft_backbone(
            input_ids,
            hidden_states_list,
            loss_mask,
            ctx_doc_ids=ctx_doc_ids,
            base_position_ids=base_position_ids,
            injected_anchors=injected_anchors,
            injected_keep_mask=injected_keep_mask,
            position_ids=position_ids,
            context_pre_sharded=context_pre_sharded,
            last_hidden_states=last_hidden_states,
            target_norm=target_norm,
            fusion_prev_hidden=fusion_prev_hidden,
        )
        fusion_components = {**self._mtp_fusion_stats, **self._attn_diag_stats}

        # 7. Labels first (same-position prediction: slot k predicts token at
        #    anchor+k, or anchor+k+1 under sample_from_anchor), so we can build
        #    ``prev_token_ids`` for the logits hook.
        label_offsets = torch.arange(
            self._label_shift, self.block_size + self._label_shift, device=device
        ).view(1, 1, -1)
        label_indices = anchor_positions.unsqueeze(-1) + label_offsets  # [B, n_blocks, block_size]
        valid_label_mask = label_indices < seq_len
        safe_label_indices = label_indices.clamp(max=seq_len - 1)

        target_ids = torch.gather(
            input_ids.unsqueeze(1).expand(-1, n_blocks, -1),
            2,
            safe_label_indices,
        )  # [B, n_blocks, block_size]

        # Teacher-forced previous token at each draft slot: slot 0 is the anchor
        # token, slot j (>0) is target_ids[j-1]. Read by the hidden correction and
        # by the DSpark ``_compute_draft_logits`` / ``_compute_extra_loss`` hooks.
        anchor_token_ids = torch.gather(input_ids, 1, anchor_positions.clamp(0, seq_len - 1))
        prev_token_ids = torch.cat([anchor_token_ids.unsqueeze(-1), target_ids[:, :, :-1]], dim=-1)

        loss_inputs = DFlashLossInputs(
            draft_hidden=draft_hidden,
            target_ids=target_ids,
            prev_token_ids=prev_token_ids,
            block_keep_mask=block_keep_mask,
            valid_label_mask=valid_label_mask,
            safe_label_indices=safe_label_indices,
            loss_mask=loss_mask,
            lm_head_weight=lm_head_weight,
            n_blocks=n_blocks,
            anchor_positions=anchor_positions,
            last_hidden_states=last_hidden_states,
            teacher_hidden_at_labels=teacher_hidden_at_labels,
            target_norm=target_norm,
        )
        out = self._compute_loss(
            loss_inputs, return_draft=return_draft, fusion_components=fusion_components
        )
        if not return_draft:
            return out
        prev = prev_token_ids
        proposals = out[6]["proposals"]
        if opd_on_policy_prev and self.draft_model.hidden_correction is not None:
            prev, proposals = self._served_draft_chain(
                draft_hidden, prev, lm_head_weight, n_blocks
            )
        student = self._apply_hidden_correction(draft_hidden, prev)
        return (*out[:6], {**out[6], "draft_hidden": student, "proposals": proposals})

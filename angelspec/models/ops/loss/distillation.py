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

"""Compiled forward KL and per-token CE, KL and TV primitives."""

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def _forward_kl_from_logits(logits: torch.Tensor, target_p: torch.Tensor) -> torch.Tensor:
    logits_f32 = logits.float()
    return torch.logsumexp(logits_f32, dim=-1) - (target_p * logits_f32).sum(-1)


def _softmax_from_logits(logits: torch.Tensor) -> torch.Tensor:
    logits_f32 = logits.float()
    return torch.exp(logits_f32 - torch.logsumexp(logits_f32, dim=-1, keepdim=True))


@torch.compile(dynamic=None)
def compiled_sum_forward_kl_loss(
    prenorm_hidden_states_flat,
    target_p_flat,
    valid_idx,
    norm_weight,
    lm_head_weight,
    norm_eps,
):
    hs = prenorm_hidden_states_flat.index_select(0, valid_idx)
    tp = target_p_flat.index_select(0, valid_idx)

    hs_f32 = hs.float()
    variance = hs_f32.pow(2).mean(-1, keepdim=True)
    rstd = torch.rsqrt(variance + norm_eps)
    norm_hs = (hs_f32 * rstd).to(hs.dtype) * norm_weight

    logits = F.linear(norm_hs, lm_head_weight)
    token_loss = _forward_kl_from_logits(logits, tp)
    correct = (logits.argmax(-1) == tp.argmax(-1)).float()
    count = torch.ones_like(token_loss, dtype=torch.float32).sum()
    return token_loss.sum(), correct.sum(), count


@torch.compile(dynamic=None)
def compiled_forward_kl_loss(
    prenorm_hidden_states_flat,
    target_p_flat,
    valid_idx,
    norm_weight,
    lm_head_weight,
    norm_eps,
):
    """torch.compile'd index_select + RMSNorm + lm_head + Forward KL loss.

    Takes full (B*T, ...) flat tensors and performs index_select inside the
    compiled graph so the compiler can fuse the gather with subsequent ops.

    Args:
        prenorm_hidden_states_flat: (B*T, H) — flattened draft hidden states
        target_p_flat: (B*T, V_out) — flattened target probs (detached)
        valid_idx: (N,) int64 — indices of non-masked positions
        norm_weight: (H,)
        lm_head_weight: (V_out, H) — draft lm_head weight
        norm_eps: float
    """
    hs = prenorm_hidden_states_flat.index_select(0, valid_idx)
    tp = target_p_flat.index_select(0, valid_idx)

    # RMSNorm
    hs_f32 = hs.float()
    variance = hs_f32.pow(2).mean(-1, keepdim=True)
    rstd = torch.rsqrt(variance + norm_eps)
    norm_hs = (hs_f32 * rstd).to(hs.dtype) * norm_weight

    logits = F.linear(norm_hs, lm_head_weight)  # (N, V_out)

    token_loss = _forward_kl_from_logits(logits, tp)
    correct = (logits.argmax(-1) == tp.argmax(-1)).float()
    count = torch.ones_like(token_loss, dtype=torch.float32).sum()
    return token_loss.sum(), correct.sum(), count


@torch.compile(dynamic=None)
def compiled_sum_forward_kl_loss_from_hs(
    prenorm_hidden_states_flat,
    target_hidden_states_flat,
    valid_idx,
    norm_weight,
    lm_head_weight,
    target_lm_head_weight,
    norm_eps,
):
    hs = prenorm_hidden_states_flat.index_select(0, valid_idx)
    ths = target_hidden_states_flat.index_select(0, valid_idx)

    target_logits = F.linear(ths, target_lm_head_weight)
    tp = _softmax_from_logits(target_logits)

    hs_f32 = hs.float()
    variance = hs_f32.pow(2).mean(-1, keepdim=True)
    rstd = torch.rsqrt(variance + norm_eps)
    norm_hs = (hs_f32 * rstd).to(hs.dtype) * norm_weight

    logits = F.linear(norm_hs, lm_head_weight)
    token_loss = _forward_kl_from_logits(logits, tp)
    correct = (logits.argmax(-1) == target_logits.argmax(-1)).float()
    count = torch.ones_like(token_loss, dtype=torch.float32).sum()
    return token_loss.sum(), correct.sum(), count


@torch.compile(dynamic=None)
def compiled_forward_kl_loss_from_hs(
    prenorm_hidden_states_flat,
    target_hidden_states_flat,
    valid_idx,
    norm_weight,
    lm_head_weight,
    target_lm_head_weight,
    norm_eps,
):
    """torch.compile'd index_select + target softmax + RMSNorm + lm_head + Forward KL loss.

    Like compiled_forward_kl_loss but takes full (B*T, ...) flat tensors and
    performs index_select inside the compiled graph.  This lets the compiler
    fuse the gather with subsequent ops, avoiding a separate (N, V_full) copy
    outside the compiled region.

    Used for the non-pruning (LazyTarget) path where V_full is large.
    """
    hs = prenorm_hidden_states_flat.index_select(0, valid_idx)
    ths = target_hidden_states_flat.index_select(0, valid_idx)

    # Target probs (detached weights → no grad flows through target)
    target_logits = F.linear(ths, target_lm_head_weight)
    tp = _softmax_from_logits(target_logits)

    # RMSNorm
    hs_f32 = hs.float()
    variance = hs_f32.pow(2).mean(-1, keepdim=True)
    rstd = torch.rsqrt(variance + norm_eps)
    norm_hs = (hs_f32 * rstd).to(hs.dtype) * norm_weight

    logits = F.linear(norm_hs, lm_head_weight)

    token_loss = _forward_kl_from_logits(logits, tp)
    correct = (logits.argmax(-1) == target_logits.argmax(-1)).float()
    count = torch.ones_like(token_loss, dtype=torch.float32).sum()
    return token_loss.sum(), correct.sum(), count


def _ce_from_logits(logits: torch.Tensor, target_tokens: torch.Tensor) -> torch.Tensor:
    """Per-position cross-entropy against hard target tokens (sum semantics)."""
    logits_f32 = logits.float()
    logZ = torch.logsumexp(logits_f32, dim=-1)
    tgt_logit = logits_f32.gather(-1, target_tokens.unsqueeze(-1)).squeeze(-1)
    return logZ - tgt_logit


# Fuses the fp32 upcast into the reductions instead of materialising a
# [rows, vocab] fp32 copy; used only when the CE carries no gradient.
_compiled_ce_from_logits = torch.compile(_ce_from_logits, dynamic=None)


def _kl_full(student_logits: torch.Tensor, teacher_logits: torch.Tensor) -> torch.Tensor:
    """Full-vocab forward KL KL(teacher || student) per position (sum semantics)."""
    s_logp = F.log_softmax(student_logits.float(), dim=-1)
    t_logp = F.log_softmax(teacher_logits.float(), dim=-1)
    t_p = t_logp.exp()
    return (t_p * (t_logp - s_logp)).sum(-1)


class _GatherLastDim(torch.autograd.Function):
    """``source.gather(-1, index)`` whose backward keeps only the index.

    The built-in gather saves its whole input for backward although it only needs
    the shape; for a vocabulary-wide logits chunk that input is the largest tensor
    the loss would keep alive until backward.
    """

    @staticmethod
    def forward(ctx, source, index):
        ctx.source_shape = source.shape
        ctx.save_for_backward(index.to(torch.int32))
        return source.gather(-1, index)

    @staticmethod
    def backward(ctx, grad):
        (index,) = ctx.saved_tensors
        return grad.new_zeros(ctx.source_shape).scatter_add_(-1, index.long(), grad), None


def _kl_topk_variant_a(
    student_logits: torch.Tensor, teacher_logits: torch.Tensor, topk: int
) -> torch.Tensor:
    """Variant A top-k: renormalise BOTH within the teacher top-k subspace.

    Take teacher top-K indices, gather student logits there, then
    log_softmax/softmax independently inside that K-subspace before computing KL.
    """
    t_f32 = teacher_logits.float()
    topk_idx = t_f32.topk(topk, dim=-1).indices
    t_sub = t_f32.gather(-1, topk_idx)
    s_sub = _GatherLastDim.apply(student_logits, topk_idx).float()
    t_logp = F.log_softmax(t_sub, dim=-1)
    s_logp = F.log_softmax(s_sub, dim=-1)
    t_p = t_logp.exp()
    return (t_p * (t_logp - s_logp)).sum(-1)


def _kl_variant_b(
    student_logits: torch.Tensor, teacher_logits: torch.Tensor, topk: int
) -> torch.Tensor:
    """Variant B: full-vocab softmax, but accumulate KL only on teacher top-k.

    KL = Σ_{i∈topk(teacher)} p_T(i)·[log p_T(i) − log p_S(i)] with full-vocab
    softmax for both (penalises probability mass leaking outside the top-k).
    """
    t_logp = F.log_softmax(teacher_logits.float(), dim=-1)
    s_logp = F.log_softmax(student_logits.float(), dim=-1)
    topk_idx = t_logp.topk(topk, dim=-1).indices
    t_logp_k = t_logp.gather(-1, topk_idx)
    s_logp_k = s_logp.gather(-1, topk_idx)
    t_p_k = t_logp_k.exp()
    return (t_p_k * (t_logp_k - s_logp_k)).sum(-1)


def lk_tv_kl_per_pos(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    form: str,
    eta: float = 3.0,
    topk=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-position single-step distillation term + TV distance.

        TV = 0.5·Σ|p−q|,  KL = Σ p·(log p − log q),  λ = exp(−eta·sg(1−TV))
        form="tv" → TV;  "kl" → KL;  "lk" → λ·KL + (1−λ)·TV

    ``student_logits`` is grad-carrying, ``teacher_logits`` is the (detached) teacher.
    ``topk`` restricts both to the teacher top-k subspace (renormalised there); None =
    full vocab. Returns (ell, tv), both [N].
    """
    if topk is None:
        return _single_step_terms(student_logits, teacher_logits, form, eta)
    topk_idx = teacher_logits.float().topk(int(topk), dim=-1).indices
    teacher_logits = teacher_logits.gather(-1, topk_idx)
    student_logits = _GatherLastDim.apply(student_logits, topk_idx)
    if torch.is_grad_enabled() and student_logits.requires_grad:
        # Backward recomputes the fp32 softmax terms of the k-wide subspace from
        # these inputs instead of keeping three fp32 [rows, k] intermediates per chunk.
        return checkpoint(
            _single_step_terms, student_logits, teacher_logits, form, eta, use_reentrant=False
        )
    return _single_step_terms(student_logits, teacher_logits, form, eta)


def _single_step_terms(student_logits, teacher_logits, form, eta):
    s_logp = F.log_softmax(student_logits.float(), dim=-1)
    q = s_logp.exp()
    p = F.softmax(teacher_logits.float(), dim=-1)
    tv = 0.5 * (p - q).abs().sum(dim=-1)
    if form == "tv":
        return tv, tv
    eps = 1e-9
    kl = (p * (p.clamp_min(eps).log() - s_logp)).sum(dim=-1)
    if form == "lk":
        lam = torch.exp(-eta * (1.0 - tv).detach().clamp(0.0, 1.0))
        return lam * kl + (1.0 - lam) * tv, tv
    if form == "kl":
        return kl, tv
    raise ValueError(f"Unknown single-step form={form!r}; expected 'tv'/'kl'/'lk'.")

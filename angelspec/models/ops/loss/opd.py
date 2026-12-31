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

"""On-policy distillation: two-stream KL, greedy and tempered acceptance."""

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from angelspec.models.ops.loss.mtp import mtp_loss_chunk_rows

# Metric keys emitted by opd_two_stream_kl_from_hs; a module constant so the
# trainer can build zero-filled dicts and keep DP all_reduce collectives
# symmetric across ranks (every opd-on rank must reduce the identical key set).
_OPD_METRIC_KEYS = (
    "opd/resp_kl_sum",
    "opd/rej_kl_wsum",
    "opd/accepted_cnt",
    "opd/rejected_cnt",
    "opd/rej_eff_w_sum",
    "opd/clamp_frac_sum",
    "opd/scored_cnt",
)


def opd_two_stream_kl_from_hs(
    student_hidden: torch.Tensor,
    teacher_hidden: torch.Tensor,
    proposed_ids: torch.Tensor,
    lm_head_weight: torch.Tensor,
    block_size: int,
    *,
    response_stream_weight: float = 1.0,
    rejected_stream_weight: float = 1.0,
    position_decay: float = 0.8,
    position_decay_enabled: bool = True,
    loss_max_clamp: float | None = 10.0,
    logprob_min_clamp: float | None = -10.0,
):
    """Two-stream reverse-KL(k3) OPD loss over the DFlash proposal tree.

    Two KL terms (response + rejected-draft stream) over the half-OPD proposal tree.
    The M scored slots are branch-major × within-branch, EXACTLY ``block_size-1``
    per branch (see ``attention.tree.build_dflash_opd_layout``), so a reshape to
    ``(num_branches, block_size-1)`` recovers per-branch rows whose columns run in
    ascending block offset ``1..block_size-1``.

    Greedy verify per branch (matches the serving rule
    ``candidates == target_predict``): accept the prefix where the draft-proposed
    token equals the teacher argmax; the suffix from the first mismatch is
    "rejected".
      - accepted slots -> response stream: reverse-KL(k3) on the proposed token.
      - rejected slots -> rejected-draft stream: same k3, weighted by
        ``decay^(offset-1)`` (offset = block-start position, 1-based).

    Both student and teacher project through the SAME frozen target ``lm_head``;
    gradient flows only through ``student_hidden`` (teacher is detached upstream).

    Returns:
        (opd_loss, metrics) where ``metrics`` values are un-averaged sum/count
        scalars (detached) so the trainer can DP-reduce them correctly.
    """
    width = int(block_size) - 1
    if width <= 0:
        raise ValueError(f"block_size must be >= 2, got {block_size}")
    M = int(student_hidden.shape[0])
    device = student_hidden.device
    if M == 0:
        z = student_hidden.new_zeros(())
        return z, {k: z.detach().clone() for k in _OPD_METRIC_KEYS}
    if M % width != 0:
        raise ValueError(
            f"OPD scored-slot count {M} not divisible by (block_size-1)={width}; "
            "layout invariant (B-1 scored slots per branch) violated."
        )
    if not (0.0 < position_decay <= 1.0):
        raise ValueError(f"position_decay must be in (0, 1], got {position_decay}")

    # Per-slot scalar logprobs (student grad-carrying) + teacher argmax, chunked
    # over M so the [C, V] fp32 logits never materialise all at once (Qwen3 V~151k
    # => ~1.2 MB/slot for the two fp32 logits). Upcast to fp32 before log_softmax,
    # matching _ce_from_logits / _kl_full.
    chunk = mtp_loss_chunk_rows()
    if chunk <= 0 or chunk >= M:
        chunk = M if M > 0 else 1
    s_logp_chunks, t_logp_chunks, t_argmax_chunks = [], [], []
    for start in range(0, M, chunk):
        sl = slice(start, start + chunk)
        s_logits = F.linear(student_hidden[sl], lm_head_weight).float()
        t_logits = F.linear(teacher_hidden[sl], lm_head_weight).float()
        ids = proposed_ids[sl].unsqueeze(-1)
        s_logp_chunks.append(F.log_softmax(s_logits, dim=-1).gather(-1, ids).squeeze(-1))
        t_logp_chunks.append(F.log_softmax(t_logits, dim=-1).gather(-1, ids).squeeze(-1))
        t_argmax_chunks.append(t_logits.argmax(-1))
    student_logp = torch.cat(s_logp_chunks)  # (M,) grad
    teacher_logp = torch.cat(t_logp_chunks)  # (M,) detached
    teacher_argmax = torch.cat(t_argmax_chunks)  # (M,) detached

    if logprob_min_clamp is not None:
        student_logp = student_logp.clamp_min(logprob_min_clamp)
        teacher_logp = teacher_logp.clamp_min(logprob_min_clamp)

    # k3 reverse-KL estimator (Schulman low-variance): exp(Δ) - Δ - 1, Δ = t - s.
    delta = (teacher_logp - student_logp).clamp(-20.0, 20.0)
    k3 = torch.exp(delta) - delta - 1.0
    if loss_max_clamp is not None:
        clamp_frac_sum = (k3.detach().abs() > loss_max_clamp).float().sum()
        k3 = k3.clamp(min=-loss_max_clamp, max=loss_max_clamp)
    else:
        clamp_frac_sum = k3.new_zeros(())

    # Greedy verify per branch: accepted = matched prefix (cumprod), rest rejected.
    proposed = proposed_ids.reshape(-1, width)
    t_argmax = teacher_argmax.reshape(-1, width)
    match = (proposed == t_argmax).long()
    accepted = torch.cumprod(match, dim=1).bool().reshape(-1)  # (M,)
    rejected = ~accepted

    # Rejected-draft position decay: weight = decay^(offset-1), offset = col+1.
    if position_decay_enabled:
        exps = torch.arange(width, device=device, dtype=torch.float32)  # 0..width-1 == offset-1
        rej_w_row = torch.pow(torch.tensor(float(position_decay), device=device), exps)
        rej_w = rej_w_row.unsqueeze(0).expand(proposed.shape[0], -1).reshape(-1)
    else:
        rej_w = torch.ones(M, device=device)
    rej_w = rej_w * rejected.float()

    resp_mask = accepted.float()
    resp_sum = (k3 * resp_mask).sum()
    resp_cnt = resp_mask.sum()
    rej_sum = (k3 * rej_w).sum()  # position-weighted
    rej_cnt = rejected.float().sum()
    rej_eff = rej_w.sum()  # effective (decayed) count

    # Local (per-micro-batch) normalisation, consistent with the existing
    # kl / cnt convention; DDP averages gradients across ranks.
    denom = response_stream_weight * resp_cnt + rejected_stream_weight * rej_eff
    if float(denom) <= 0.0:
        opd_loss = (resp_sum + rej_sum) * 0.0
    else:
        opd_loss = (response_stream_weight * resp_sum + rejected_stream_weight * rej_sum) / denom

    metrics = {
        "opd/resp_kl_sum": resp_sum.detach(),
        "opd/rej_kl_wsum": rej_sum.detach(),
        "opd/accepted_cnt": resp_cnt.detach(),
        "opd/rejected_cnt": rej_cnt.detach(),
        "opd/rej_eff_w_sum": rej_eff.detach(),
        "opd/clamp_frac_sum": clamp_frac_sum.detach(),
        "opd/scored_cnt": (resp_cnt + rej_cnt).detach(),
    }
    return opd_loss, metrics


def opd_greedy_metric_keys(width: int) -> tuple[str, ...]:
    """Metric keys emitted by ``opd_greedy_accept_loss_from_hs`` for ``width`` slots."""
    keys = ["opd/branches"]
    for name in ("alpha", "prefix", "hit", "hit_prefix"):
        keys.extend(f"opd/{name}_sum_{i}" for i in range(width))
    return tuple(keys)


def opd_greedy_accept_loss_from_hs(
    student_hidden: torch.Tensor,
    teacher_hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    block_size: int,
    *,
    vocab_chunk: int = 64,
    logprob_min_clamp: float | None = -10.0,
):
    """Expected GREEDY accept length as the OPD objective."""
    width = int(block_size) - 1
    if width <= 0:
        raise ValueError(f"block_size must be >= 2, got {block_size}")
    keys = opd_greedy_metric_keys(width)
    M = int(student_hidden.shape[0])
    if M == 0:
        z = student_hidden.new_zeros(())
        return z, {k: z.detach().clone() for k in keys}
    if M % width != 0:
        raise ValueError(
            f"OPD scored-slot count {M} not divisible by (block_size-1)={width}; "
            "layout invariant (B-1 scored slots per branch) violated."
        )
    chunk = int(vocab_chunk) if int(vocab_chunk) > 0 else M
    chunk = min(chunk, M)

    def rows(s, t):
        """(log a, hit) for one row chunk; recomputed in backward."""
        s_logits = F.linear(s, lm_head_weight).float()
        t_star = F.linear(t, lm_head_weight).float().argmax(-1)
        log_a = F.log_softmax(s_logits, dim=-1).gather(-1, t_star.unsqueeze(-1)).squeeze(-1)
        hit = (s_logits.argmax(-1) == t_star).to(log_a.dtype)
        return log_a, hit

    log_a_chunks, hit_chunks = [], []
    for s, t in zip(student_hidden.split(chunk), teacher_hidden.split(chunk)):
        if s.requires_grad:
            log_a, hit = checkpoint(rows, s, t, use_reentrant=False)
        else:
            log_a, hit = rows(s, t)
        log_a_chunks.append(log_a)
        hit_chunks.append(hit.detach())
    # log q <= 0 analytically; clamp_max only removes fp32 roundoff. The floor
    # keeps a hopeless early position from zeroing the whole tail's gradient.
    log_a = torch.cat(log_a_chunks).view(-1, width).clamp_max(0.0)
    if logprob_min_clamp is not None:
        log_a = log_a.clamp_min(float(logprob_min_clamp))
    prefix_log = log_a.cumsum(dim=-1)
    # -expm1(sum log a) == 1 - prod a, accurate near 1.
    opd_loss = (-torch.expm1(prefix_log)).mean()

    with torch.no_grad():
        branches = log_a.shape[0]
        alpha = log_a.exp()
        prefix = prefix_log.exp()
        hit = torch.cat(hit_chunks).view(-1, width)
        hit_prefix = hit.cumprod(dim=-1)
        metrics = {"opd/branches": log_a.new_tensor(float(branches))}
        for name, value in (
            ("alpha", alpha),
            ("prefix", prefix),
            ("hit", hit),
            ("hit_prefix", hit_prefix),
        ):
            column = value.sum(dim=0)
            for i in range(width):
                metrics[f"opd/{name}_sum_{i}"] = column[i]
    return opd_loss, metrics


def tempered_target_probs(
    logits: torch.Tensor,
    temperature: float,
    top_k: int = 0,
    top_p: float = 1.0,
) -> torch.Tensor:
    """The target distribution vLLM's rejection sampler tests draft tokens against."""
    scaled = logits.float() / float(temperature)
    vocab = scaled.shape[-1]
    use_k = 0 < int(top_k) < vocab
    use_p = float(top_p) < 1.0
    if use_k or use_p:
        ordered, index = scaled.sort(dim=-1)
        if use_k:
            kth = ordered[..., vocab - int(top_k)].unsqueeze(-1)
            ordered = ordered.masked_fill(ordered < kth, float("-inf"))
        if use_p:
            drop = ordered.softmax(dim=-1).cumsum(dim=-1) <= 1.0 - float(top_p)
            drop[..., -1] = False
            ordered = ordered.masked_fill(drop, float("-inf"))
        scaled = torch.empty_like(scaled).scatter_(-1, index, ordered)
    return scaled.softmax(dim=-1)


def opd_tempered_metric_keys(num_slots: int) -> tuple[str, ...]:
    """Metric keys emitted by ``opd_tempered_accept_loss_from_hs`` for ``num_slots``."""
    keys = ["opd/branches"]
    for name in ("accept", "prefix", "soft", "best", "hit", "hit_prefix"):
        keys.extend(f"opd/{name}_sum_{i}" for i in range(num_slots))
    return tuple(keys)


def opd_tempered_accept_loss_from_hs(
    student_hidden: torch.Tensor,
    teacher_hidden: torch.Tensor,
    proposal_ids: torch.Tensor,
    lm_head_weight: torch.Tensor,
    slots_per_branch: int,
    *,
    temperature: float = 0.9,
    top_k: int = 0,
    top_p: float = 1.0,
    relax_temperature: float = 1.0,
    vocab_chunk: int = 64,
):
    """Expected accept length of a greedy drafter under a sampling target."""
    slots = int(slots_per_branch)
    if slots < 1:
        raise ValueError(f"slots_per_branch must be >= 1, got {slots_per_branch}")
    if not temperature > 0 or not relax_temperature > 0:
        raise ValueError(
            f"temperature and relax_temperature must be > 0, got "
            f"{temperature} and {relax_temperature}"
        )
    keys = opd_tempered_metric_keys(slots)
    M = int(student_hidden.shape[0])
    if M == 0:
        z = student_hidden.new_zeros(())
        return z, {k: z.detach().clone() for k in keys}
    if M % slots != 0 or proposal_ids.numel() != M or teacher_hidden.shape[0] != M:
        raise ValueError(
            f"OPD rows misaligned: {M} student, {teacher_hidden.shape[0]} teacher, "
            f"{proposal_ids.numel()} proposals; expected a multiple of "
            f"slots_per_branch={slots}"
        )

    teacher_hidden = teacher_hidden.detach()
    proposal_ids = proposal_ids.reshape(-1)
    chunk = int(vocab_chunk) if int(vocab_chunk) > 0 else M
    chunk = min(chunk, M)

    def rows(s, t, x):
        """(relaxed a, exact a, best a, greedy hit) for one row chunk."""
        p = tempered_target_probs(F.linear(t, lm_head_weight), temperature, top_k, top_p)
        z = F.linear(s, lm_head_weight).float()
        soft = (torch.softmax(z / relax_temperature, dim=-1) * p).sum(dim=-1)
        exact = p.gather(-1, x.unsqueeze(-1)).squeeze(-1)
        best, top = p.max(dim=-1)
        return soft, exact, best, (x == top).to(exact.dtype)

    parts: list[list[torch.Tensor]] = [[], [], [], []]
    for s, t, x in zip(
        student_hidden.split(chunk), teacher_hidden.split(chunk), proposal_ids.split(chunk)
    ):
        out = checkpoint(rows, s, t, x, use_reentrant=False) if s.requires_grad else rows(s, t, x)
        parts[0].append(out[0])
        for i in range(1, 4):
            parts[i].append(out[i].detach())
    a_soft, a, a_best, hit = (torch.cat(p).view(-1, slots) for p in parts)

    with torch.no_grad():
        prefix = a.cumprod(dim=-1)
        reach = torch.cat([torch.ones_like(prefix[:, :1]), prefix[:, :-1]], dim=-1)
        worth = torch.ones_like(a)
        for j in range(slots - 2, -1, -1):
            worth[:, j] = 1.0 + a[:, j + 1] * worth[:, j + 1]
        weight = reach * worth

    exact_loss = 1.0 - prefix.sum(dim=-1).mean() / slots
    surrogate = -(weight * a_soft).sum(dim=-1).mean() / slots
    opd_loss = exact_loss + (surrogate - surrogate.detach())

    with torch.no_grad():
        metrics = {"opd/branches": a.new_tensor(float(a.shape[0]))}
        for name, value in (
            ("accept", a),
            ("prefix", prefix),
            ("soft", a_soft.detach()),
            ("best", a_best),
            ("hit", hit),
            ("hit_prefix", hit.cumprod(dim=-1)),
        ):
            column = value.sum(dim=0)
            for i in range(slots):
                metrics[f"opd/{name}_sum_{i}"] = column[i]
    return opd_loss, metrics

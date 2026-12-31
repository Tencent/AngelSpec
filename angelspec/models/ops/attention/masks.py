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

"""MTP causal masks, SDPA block masks and DFlash block/sparse visibility."""

from typing import List, Optional

import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import create_mask

from angelspec.models.ops.attention.flex import compile_friendly_create_block_mask

MTP_ATTENTION_BACKENDS = ("sdpa", "fa", "flex_attention", "usp")


def validate_mtp_backend(backend):
    if backend not in MTP_ATTENTION_BACKENDS:
        raise ValueError(
            f"Unsupported MTP attention_backend={backend!r}; expected {MTP_ATTENTION_BACKENDS}"
        )
    return backend


def mtp_validity_mask(mask, batch_size, seq_len, device):
    if mask is None:
        return torch.ones(batch_size, seq_len, dtype=torch.bool, device=device)
    if mask.ndim != 2 or tuple(mask.shape) != (batch_size, seq_len):
        raise ValueError(
            "MTP validity mask must have shape [batch, sequence]; additive masks cannot be flattened"
        )
    if mask.dtype != torch.bool and not bool(((mask == 0) | (mask == 1)).all()):
        raise ValueError("MTP validity mask must contain only 0 and 1")
    return mask.to(device=device, dtype=torch.bool)


def mtp_causal_mask(mask, doc_ids, batch_size, seq_len, device, dtype):
    positions = torch.arange(seq_len, device=device)
    keep = (positions[:, None] >= positions[None, :])[None, None]
    if mask is not None and mask.ndim == 4:
        if mask.shape[0] not in (1, batch_size) or tuple(mask.shape[1:]) != (1, seq_len, seq_len):
            raise ValueError("MTP additive mask must have shape [batch, 1, sequence, sequence]")
        if not mask.is_floating_point():
            raise ValueError("MTP four-dimensional masks must be floating-point additive masks")
        additive = mask.to(device=device, dtype=dtype)
    else:
        valid = mtp_validity_mask(mask, batch_size, seq_len, device)
        keep = keep & valid[:, None, None, :]
        additive = torch.zeros((), device=device, dtype=dtype)
    if doc_ids is not None:
        if tuple(doc_ids.shape) != (batch_size, seq_len):
            raise ValueError("MTP document IDs must match the token grid")
        same = (doc_ids[:, :, None] == doc_ids[:, None, :]) & (doc_ids[:, :, None] >= 0)
        keep = keep & same[:, None]
    return additive.masked_fill(~keep, torch.finfo(dtype).min)


def materialize_attention_mask(block_mask, batch_size, q_len, kv_len, device):
    if block_mask is None:
        return None
    if isinstance(block_mask, torch.Tensor):
        if block_mask.dtype != torch.bool or block_mask.ndim != 4:
            raise ValueError("Dense block masks must be four-dimensional boolean tensors")
        return block_mask
    return create_mask(block_mask.mask_mod, batch_size, 1, q_len, kv_len, device=device)


def block_mask_sdpa(query, key, value, block_mask, **kwargs):
    keep = materialize_attention_mask(
        block_mask, query.shape[0], query.shape[-2], key.shape[-2], query.device
    )
    return F.scaled_dot_product_attention(query, key, value, attn_mask=keep, **kwargs)


def _create_dflash_mask_mod(
    anchor_positions: torch.Tensor,
    block_keep_mask: torch.Tensor,
    ctx_len: int,
    block_size: int,
    ctx_doc_ids: Optional[torch.Tensor] = None,
    causal: bool = False,
    context_local_window: Optional[int] = None,
    ctx_candidates: Optional[torch.Tensor] = None,
):
    """Create a mask_mod function for DFlash block-causal attention.

    KV: [Context (ctx_len tokens) | Block_0 | Block_1 | ... | Block_{n-1}]
    Q:  [Block_0 | Block_1 | ... | Block_{n-1}]

    Rules:
      1. Each block sees context strictly before its anchor (kv_idx < anchor_pos)
      2. Intra-block attention is bidirectional by default; when ``causal`` is
         True it is causal instead (a draft token only sees draft tokens at or
         before its own position within the same block).
      3. Different blocks are invisible to each other
      4. Invalid blocks (block_keep_mask=False) see nothing
      5. Sequence packing (ctx_doc_ids given): a block additionally only sees
         context tokens in the SAME document as its anchor (and non-padding),
         so packed docs never leak across boundaries.
      6. Context selection, on top of rules 1 and 5: with context_local_window=W
         a block keeps the W context tokens right before its anchor
         (kv_idx >= anchor_pos - W); with ctx_candidates ([B, n_blocks, ctx_len]
         bool) it keeps the positions marked for it; with both, their union.
         One candidate row per block, so all its queries and all layers share
         it. A block's own draft tokens are unaffected.
    """
    num_anchors = anchor_positions.shape[1]
    packed = ctx_doc_ids is not None
    windowed = context_local_window is not None
    selected = ctx_candidates is not None

    def dflash_mask_mod(b, h, q_idx, kv_idx):
        q_block_id = q_idx // block_size
        anchor_pos = anchor_positions[b, q_block_id]

        is_context = kv_idx < ctx_len
        mask_context = is_context & (kv_idx < anchor_pos)
        if packed or selected:
            # Clamp context index so gathers stay in-bounds for block-region kv
            # positions; only used when is_context is True.
            kv_ctx = torch.where(is_context, kv_idx, torch.zeros_like(kv_idx))
        if windowed and selected:
            in_window = kv_idx >= anchor_pos - context_local_window
            mask_context = mask_context & (in_window | ctx_candidates[b, q_block_id, kv_ctx])
        elif windowed:
            mask_context = mask_context & (kv_idx >= anchor_pos - context_local_window)
        elif selected:
            mask_context = mask_context & ctx_candidates[b, q_block_id, kv_ctx]

        if packed:
            a_doc = ctx_doc_ids[b, anchor_pos]
            kv_doc = ctx_doc_ids[b, kv_ctx]
            mask_context = mask_context & (a_doc >= 0) & (kv_doc == a_doc)

        is_draft = kv_idx >= ctx_len
        kv_block_id = (kv_idx - ctx_len) // block_size
        mask_draft = is_draft & (q_block_id == kv_block_id)
        if causal:
            # Intra-block causal: draft token at q_idx only attends to draft
            # tokens at kv positions <= its own position within the block.
            q_pos_in_block = q_idx - q_block_id * block_size
            kv_pos_in_block = (kv_idx - ctx_len) - kv_block_id * block_size
            mask_draft = mask_draft & (kv_pos_in_block <= q_pos_in_block)

        is_valid_block = block_keep_mask[b, q_block_id]
        return (mask_context | mask_draft) & is_valid_block

    suffix = "_packed" if packed else ""
    if causal:
        suffix += "_causal"
    if windowed:
        suffix += f"_W{context_local_window}"
    if selected:
        suffix += "_cand"
    dflash_mask_mod.__name__ = f"dflash_mask_A{num_anchors}_B{block_size}_C{ctx_len}{suffix}"
    return dflash_mask_mod


def _create_dflash_sparse_kv_indices(
    anchor_positions: torch.Tensor,
    block_keep_mask: torch.Tensor,
    ctx_len: int,
    block_size: int,
    ctx_candidates: Optional[torch.Tensor],
    width: int,
    ctx_doc_ids: Optional[torch.Tensor] = None,
    causal: bool = False,
    context_local_window: Optional[int] = None,
    two_segment: bool = False,
) -> torch.Tensor:
    """The keys :func:`_create_dflash_mask_mod` allows, as one index list per query.

    Same KV layout as the mask (``[context | block_0 | block_1 | ...]``) and the same
    rules, with ``ctx_candidates`` (``[B, n_blocks, K]`` indices, ``-1`` unused, or
    ``None`` for a layer that reads its window alone) in place of the bool table: each
    row lists the context keys the mask keeps for its
    block, then the block's own draft keys. Returns ``[B, n_blocks * block_size,
    width]`` int32, ``-1``-padded, which is what a sparse-attention kernel reads
    instead of evaluating the mask per element — the mask's per-element candidate
    lookup is what keeps flex from skipping any tile.

    A row must not list a key twice (the kernel would weigh it twice), so candidates
    inside the local window are dropped in favour of the window's own entries.
    ``two_segment`` lays the context out twice (window latents, then global latents): candidates
    index the second copy and the draft keys start at ``2 * ctx_len``.
    ``width`` is fixed by the caller so the kernel's tile choice, keyed on it, does
    not change from step to step.
    """
    n_blocks = anchor_positions.shape[1]
    device = anchor_positions.device
    anchors = anchor_positions.to(device=device, dtype=torch.long)
    keep = block_keep_mask.to(device=device, dtype=torch.bool)
    draft_len = n_blocks * block_size

    # Context rules, as in the mask: strictly before the anchor, inside the context, and
    # with packing, in the anchor's (non-padding) document.
    ctx_keep = keep
    docs = anchor_doc = None
    if ctx_doc_ids is not None:
        docs = ctx_doc_ids.to(device=device, dtype=torch.long)
        anchor_doc = docs.gather(1, anchors.clamp(0, ctx_len - 1))
        ctx_keep = ctx_keep & (anchor_doc >= 0)

    def visible(pos: torch.Tensor) -> torch.Tensor:
        ok = (pos >= 0) & (pos < ctx_len) & (pos < anchors.unsqueeze(-1))
        if docs is not None:
            pos_doc = docs.gather(1, pos.clamp(0, ctx_len - 1).flatten(1)).view_as(pos)
            ok = ok & (pos_doc == anchor_doc.unsqueeze(-1))
        return ok & ctx_keep.unsqueeze(-1)

    if ctx_candidates is None and context_local_window is None:
        raise ValueError("sparse KV rows need ctx_candidates, a context_local_window, or both")
    parts = []
    if ctx_candidates is not None:
        candidates = ctx_candidates.to(device=device, dtype=torch.long)
        cand_ok = visible(candidates)
    if context_local_window is not None:
        window = int(context_local_window)
        start = anchors - window
        positions = start.unsqueeze(-1) + torch.arange(window, device=device)
        parts.append(torch.where(visible(positions), positions, -1))
        if ctx_candidates is not None and not two_segment:
            cand_ok = cand_ok & (candidates < start.unsqueeze(-1))
    if ctx_candidates is not None:
        offset = ctx_len if two_segment else 0
        parts.insert(0, torch.where(cand_ok, candidates + offset, -1))
    ctx_rows = torch.cat(parts, dim=-1).to(torch.int32).repeat_interleave(block_size, dim=1)

    # Draft rules: a query sees its own block only, causally within it if asked.
    q_idx = torch.arange(draft_len, device=device)
    in_block = torch.arange(block_size, device=device)
    draft_start = 2 * ctx_len if two_segment else ctx_len
    draft_keys = draft_start + (q_idx // block_size).unsqueeze(-1) * block_size + in_block
    draft_ok = keep.repeat_interleave(block_size, dim=1).unsqueeze(-1)
    if causal:
        draft_ok = draft_ok & (in_block <= (q_idx % block_size).unsqueeze(-1))
    draft_rows = torch.where(draft_ok, draft_keys.to(torch.int32), -1)

    rows = torch.cat([ctx_rows, draft_rows], dim=-1)
    if rows.shape[-1] > width:
        raise ValueError(
            f"sparse KV rows need {rows.shape[-1]} slots but width={width}; size it for "
            "target_index_topk + context_local_window + block_size"
        )
    return F.pad(rows, (0, width - rows.shape[-1]), value=-1).contiguous()


def _build_per_layer(
    candidates: Optional[List[Optional[torch.Tensor]]], windows: List[Optional[int]], build
):
    """``build(c, w)`` once per distinct per-layer pair of candidate tensor ``c`` (``None``
    for a layer without candidates) and context window ``w``.

    ``candidates`` is ``None`` when no layer has candidates. One result when every layer
    shares the same pair, else a list with one result per layer.
    """
    if candidates is None:
        candidates = [None] * len(windows)
    built, keys = {}, []
    for c, w in zip(candidates, windows):
        key = (None if c is None else id(c), w)
        if key not in built:
            built[key] = build(c, w)
        keys.append(key)
    if len(built) == 1:
        return next(iter(built.values()))
    return [built[key] for key in keys]


def build_dflash_masks(
    *,
    anchor_positions: torch.Tensor,
    block_keep_mask: torch.Tensor,
    ctx_len: int,
    block_size: int,
    ctx_doc_ids: Optional[torch.Tensor],
    windows: List[Optional[int]],
    causal: bool,
    candidates: Optional[List[Optional[torch.Tensor]]],
    sparse: bool,
    alignment: int,
    target_index_topk: Optional[int],
    two_segment: bool,
):
    """Build either block masks or sparse key lists, sharing identical layer inputs.

    ``candidates`` contains per-layer boolean tables for FlexAttention or index
    tensors for sparse backends. Do not materialize the tables in the latter case.
    """
    if sparse:

        def build_sparse(indices, window):
            # A union, or GLM-5.3's top-k plus its unpooled tail, can exceed topk.
            slots = max(target_index_topk or 0, indices.shape[-1]) if indices is not None else 0
            slots += (window or 0) + block_size
            return _create_dflash_sparse_kv_indices(
                anchor_positions=anchor_positions,
                block_keep_mask=block_keep_mask,
                ctx_len=ctx_len,
                block_size=block_size,
                ctx_candidates=indices,
                width=-(-slots // alignment) * alignment,
                ctx_doc_ids=ctx_doc_ids,
                causal=causal,
                context_local_window=window,
                two_segment=two_segment,
            )

        return None, _build_per_layer(candidates, windows, build_sparse)

    bsz, n_blocks = anchor_positions.shape
    device = anchor_positions.device
    draft_len = n_blocks * block_size

    def build_block_mask(table, window):
        mask_mod = _create_dflash_mask_mod(
            anchor_positions=anchor_positions,
            block_keep_mask=block_keep_mask,
            ctx_len=ctx_len,
            block_size=block_size,
            ctx_doc_ids=ctx_doc_ids,
            causal=causal,
            context_local_window=window,
            ctx_candidates=table,
        )
        return compile_friendly_create_block_mask(
            mask_mod=mask_mod,
            B=bsz,
            H=None,
            Q_LEN=draft_len,
            KV_LEN=ctx_len + draft_len,
            device=device,
            _compile=device.type == "cuda",
        )

    return _build_per_layer(candidates, windows, build_block_mask), None

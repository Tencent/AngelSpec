# SPDX-License-Identifier: Apache-2.0
"""DFly2's hidden + attentive correction in a few kernels per slot.

``HY4DFly2QueryModel`` corrects a block slot by slot, and the modules of
``correction.py`` spend about 150 small kernels and three all-reduces on each slot.
``HY4FusedCorrection`` computes the same arithmetic, restructured:


  - each slot's input projections (``q_in``, ``kv_in``, ``block_gate``, ``gate_up``) of
``hidden_norm(h) :: embed_norm(E(y))`` are split at the concatenation: the hidden halves
of every slot in one GEMM before the loop, the embedding half read from a per-token
table built once at load, ``table[y] = W_e @ embed_norm(E(y))``; a slot no longer embeds
its previous token (a vocab-parallel lookup, all-reduced) nor runs the 6144-wide GEMV;
  - ``kv_b``'s per-head halves are absorbed into ``q_b`` (``w_kc``) and ``o_proj``
    (``w_vc``);
one kernel norms each slot's q_in, runs the absorbed q_b and the block key, MLP and gate
inputs;
  - the context latents are read where the target cached them, through the key list and
    the
block table, by a split-key kernel with an online softmax, then merged with the sink and
the gated read of the block's keys; from SPLIT_MIN_REQS requests, each request's context
is read on one rank for every head instead of on every rank for its heads (see
_split_read);
  - ``o_proj`` and ``down_proj`` share one GEMM whose partial sums take one all-reduce,
    rank 0's
adding the slot's hidden state, so the all-reduce returns the corrected hidden state.

Values are rounded to bf16 where the modules round them, except: the table rounds the
embedding half of each projection once more, the absorbed weights are rounded once as
products, and the context read takes bf16 queries and probabilities. Only drafters whose
block keys are read through the gate from the full inputs (all of AngelSpec's DFly2
drafters) take this path; ``unsupported`` reports why a drafter does not, and the
speculator then corrects through the modules. The thresholds and tile sizes are what
measured best on 8 x H20 at TP8.

The per-token table costs memory: ``vocab`` rows of the projections' rows, which is 0.6
GiB a rank for DFly2-B6 at TP8. ``HY4_DFLY2_FUSED_CORRECTION=0`` turns the whole path
off.
"""

from typing import NamedTuple

import torch
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tp_group,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)
from vllm.model_executor.layers.rotary_embedding.mrope import apply_interleaved_rope
from vllm.triton_utils import tl, tldevice, triton


class IndexedContext(NamedTuple):
    """The attentive read's context keys, where the target cached them: ``keys`` ``[B,
    n]`` logical positions (-1 for none), ``block_table`` ``[B, blocks]``, ``cache``
    ``[num_blocks, block_size, kv_lora + rope]``.
    """

    keys: torch.Tensor
    block_table: torch.Tensor
    cache: torch.Tensor


def _rows(size: int, multiple: int = 128) -> int:
    return -(-size // multiple) * multiple


@triton.jit
def _rope_angles(
    pos_ptr,
    pos_row_stride,
    sel_ptr,
    cs_ptr,
    cs_stride,
    token,
    HALF: tl.constexpr,
    MROPE: tl.constexpr,
):
    """Cos / sin of each RoPE pair of ``token``: with M-RoPE, pair i at the position in
    row ``sel[i]`` (the interleaved T/H/W sections), else at the token's one position.
    """
    pairs = tl.arange(0, HALF)
    if MROPE:
        pos = tl.load(pos_ptr + tl.load(sel_ptr + pairs) * pos_row_stride + token)
    else:
        pos = tl.load(pos_ptr + token + pairs * 0)
    pos = pos.to(tl.int64)
    cos = tl.load(cs_ptr + pos * cs_stride + pairs).to(tl.float32)
    sin = tl.load(cs_ptr + pos * cs_stride + HALF + pairs).to(tl.float32)
    return cos, sin


@triton.jit
def _rotate(even, odd, cos, sin):
    """Adjacent pairs, as the rotary rotates bf16 values: rounded in, rounded out."""
    even = even.to(tl.bfloat16).to(tl.float32)
    odd = odd.to(tl.bfloat16).to(tl.float32)
    return (
        (even * cos - odd * sin).to(tl.bfloat16).to(tl.float32),
        (odd * cos + even * sin).to(tl.bfloat16).to(tl.float32),
    )


@triton.jit
def _projection(base_row, table_row, cols, mask):
    """A projection's bf16 output: its hidden half (fp32) plus its table half."""
    hidden = tl.load(base_row + cols, mask=mask, other=0.0)
    token = tl.load(table_row + cols, mask=mask, other=0.0).to(tl.float32)
    return (hidden + token).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _rms_norm(x, weight_ptr, cols, mask, eps, SIZE: tl.constexpr):
    """VLLM's native RMSNorm of fp32-held bf16 values: ``bf16(bf16(x * rstd) * w)``."""
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / SIZE + eps)
    weight = tl.load(weight_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    return ((x * rstd).to(tl.bfloat16).to(tl.float32) * weight).to(tl.bfloat16)


@triton.jit
def _rms_norm_rows_kernel(
    x_ptr, weight_ptr, out_ptr, eps, SIZE: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < SIZE
    x = tl.load(x_ptr + row * SIZE + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(
        out_ptr + row * SIZE + cols,
        _rms_norm(x, weight_ptr, cols, mask, eps, SIZE),
        mask=mask,
    )


@triton.jit
def _context_rows_kernel(
    keys_ptr,
    keys_stride,
    bt_ptr,
    bt_stride,
    rows_ptr,
    num_ctx,
    block_size,
    max_blocks,
    block_rows,
    BLOCK: tl.constexpr,
):
    """Each context key's row in the cache, in token strides from its start (-1 where
    the list has none), once per step for every slot's read: int32 halves the read's
    registers.
    """
    r = tl.program_id(0)
    j = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    live = j < num_ctx
    key = tl.load(keys_ptr + r * keys_stride + j, mask=live, other=-1)
    valid = key >= 0
    logical = tl.where(valid, key, 0)
    column = tl.minimum(logical // block_size, max_blocks - 1)
    block = tl.load(bt_ptr + r * bt_stride + column, mask=valid, other=0)
    row = block * block_rows + logical % block_size
    tl.store(rows_ptr + r * num_ctx + j, tl.where(valid, row, -1), mask=live)


@triton.jit
def _slot_kernel(
    base_ptr,
    table_ptr,
    prev_ptr,
    anchor_ptr,
    q_norm_ptr,
    kv_norm_ptr,
    w_query_ptr,
    gate_bias_ptr,
    gate_bias_stride,
    pos_ptr,
    pos_row_stride,
    sel_ptr,
    cs_ptr,
    cs_stride,
    xq_ptr,
    query_ptr,
    keys_ptr,
    oin_ptr,
    gate_ptr,
    hidden_ptr,
    residual_ptr,
    peers_ptr,
    q_offset,
    g_offset,
    slot,
    eps,
    vocab,
    reqs,
    rank,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    Q_RANK: tl.constexpr,
    LAT: tl.constexpr,
    ROPE: tl.constexpr,
    INTER: tl.constexpr,
    INTER_PAD: tl.constexpr,
    HEADS: tl.constexpr,
    KV_OFF: tl.constexpr,
    GATE_OFF: tl.constexpr,
    UP_OFF: tl.constexpr,
    BG_OFF: tl.constexpr,
    OIN: tl.constexpr,
    ACT_OFF: tl.constexpr,
    HIDDEN: tl.constexpr,
    HIDDEN_PAD: tl.constexpr,
    RANKS: tl.constexpr,
    Q_TILES: tl.constexpr,
    PARTS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    MROPE: tl.constexpr,
    RESIDUAL: tl.constexpr,
    PUSH: tl.constexpr,
    PREPARED: tl.constexpr,
    NORM_PART: tl.constexpr,
):
    """A slot's inputs from its projections. Programs ``[0, Q_TILES)`` compute the
    queries (_query_tile); then one program per request and part (_slot_part).
    """
    pid = tl.program_id(0)
    if pid < Q_TILES:
        _query_tile(
            pid,
            base_ptr,
            table_ptr,
            prev_ptr,
            q_norm_ptr,
            xq_ptr,
            w_query_ptr,
            query_ptr,
            peers_ptr,
            q_offset,
            pos_ptr,
            pos_row_stride,
            sel_ptr,
            cs_ptr,
            cs_stride,
            slot,
            eps,
            vocab,
            reqs,
            rank,
            ROWS,
            WIDTH,
            Q_RANK,
            LAT,
            ROPE,
            HEADS,
            RANKS,
            BM,
            BN,
            BK,
            MROPE,
            PUSH,
            PREPARED,
        )
    else:
        _slot_part(
            pid - Q_TILES,
            base_ptr,
            table_ptr,
            prev_ptr,
            anchor_ptr,
            q_norm_ptr,
            kv_norm_ptr,
            gate_bias_ptr,
            gate_bias_stride,
            pos_ptr,
            pos_row_stride,
            sel_ptr,
            cs_ptr,
            cs_stride,
            xq_ptr,
            keys_ptr,
            oin_ptr,
            gate_ptr,
            hidden_ptr,
            residual_ptr,
            peers_ptr,
            g_offset,
            slot,
            eps,
            vocab,
            rank,
            ROWS,
            WIDTH,
            Q_RANK,
            LAT,
            ROPE,
            INTER,
            INTER_PAD,
            HEADS,
            KV_OFF,
            GATE_OFF,
            UP_OFF,
            BG_OFF,
            OIN,
            ACT_OFF,
            HIDDEN,
            HIDDEN_PAD,
            RANKS,
            PARTS,
            MROPE,
            RESIDUAL,
            PUSH,
            NORM_PART,
        )


@triton.jit
def _slot_part(
    index,
    base_ptr,
    table_ptr,
    prev_ptr,
    anchor_ptr,
    q_norm_ptr,
    kv_norm_ptr,
    gate_bias_ptr,
    gate_bias_stride,
    pos_ptr,
    pos_row_stride,
    sel_ptr,
    cs_ptr,
    cs_stride,
    xq_ptr,
    keys_ptr,
    oin_ptr,
    gate_ptr,
    hidden_ptr,
    residual_ptr,
    peers_ptr,
    g_offset,
    slot,
    eps,
    vocab,
    rank,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    Q_RANK: tl.constexpr,
    LAT: tl.constexpr,
    ROPE: tl.constexpr,
    INTER: tl.constexpr,
    INTER_PAD: tl.constexpr,
    HEADS: tl.constexpr,
    KV_OFF: tl.constexpr,
    GATE_OFF: tl.constexpr,
    UP_OFF: tl.constexpr,
    BG_OFF: tl.constexpr,
    OIN: tl.constexpr,
    ACT_OFF: tl.constexpr,
    HIDDEN: tl.constexpr,
    HIDDEN_PAD: tl.constexpr,
    RANKS: tl.constexpr,
    PARTS: tl.constexpr,
    MROPE: tl.constexpr,
    RESIDUAL: tl.constexpr,
    PUSH: tl.constexpr,
    NORM_PART: tl.constexpr,
):
    """Request r's part ``index % PARTS`` of the slot inputs: 0, the block key of the
    slot (kv_a_layernorm of the latent, RoPE of k_pe); 1, silu(gate) * up, the block
    gate (with PUSH, into the buffer of the rank reading the request's context) and,
    with RESIDUAL, the slot's hidden state copied out for the output GEMM to add to;
    with NORM_PART, 2, q_a_layernorm of q_in into ``xq``; then slot 0's block key, from
    the anchor token.
    """
    r = index // PARTS
    part = index % PARTS
    # Specialized away at compile time, so keep it apart from the runtime branch.
    if not NORM_PART:  # noqa: SIM102
        if part == 2:
            part = 3
    if part == 2:
        q_cols = tl.arange(0, Q_RANK)
        token = tl.minimum(tl.maximum(tl.load(prev_ptr + r).to(tl.int64), 0), vocab - 1)
        q = _projection(
            base_ptr + (r * WIDTH + slot) * ROWS,
            table_ptr + token * ROWS,
            q_cols,
            q_cols < Q_RANK,
        )
        tl.store(
            xq_ptr + r * Q_RANK + q_cols,
            _rms_norm(q, q_norm_ptr, q_cols, q_cols < Q_RANK, eps, Q_RANK),
        )
    else:
        _slot_rest(
            r,
            part,
            base_ptr,
            table_ptr,
            prev_ptr,
            anchor_ptr,
            kv_norm_ptr,
            gate_bias_ptr,
            gate_bias_stride,
            pos_ptr,
            pos_row_stride,
            sel_ptr,
            cs_ptr,
            cs_stride,
            keys_ptr,
            oin_ptr,
            gate_ptr,
            hidden_ptr,
            residual_ptr,
            peers_ptr,
            g_offset,
            slot,
            eps,
            vocab,
            rank,
            ROWS,
            WIDTH,
            LAT,
            ROPE,
            INTER,
            INTER_PAD,
            HEADS,
            KV_OFF,
            GATE_OFF,
            UP_OFF,
            BG_OFF,
            OIN,
            ACT_OFF,
            HIDDEN,
            HIDDEN_PAD,
            RANKS,
            MROPE,
            RESIDUAL,
            PUSH,
        )


@triton.jit
def _slot_rest(
    r,
    part,
    base_ptr,
    table_ptr,
    prev_ptr,
    anchor_ptr,
    kv_norm_ptr,
    gate_bias_ptr,
    gate_bias_stride,
    pos_ptr,
    pos_row_stride,
    sel_ptr,
    cs_ptr,
    cs_stride,
    keys_ptr,
    oin_ptr,
    gate_ptr,
    hidden_ptr,
    residual_ptr,
    peers_ptr,
    g_offset,
    slot,
    eps,
    vocab,
    rank,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    LAT: tl.constexpr,
    ROPE: tl.constexpr,
    INTER: tl.constexpr,
    INTER_PAD: tl.constexpr,
    HEADS: tl.constexpr,
    KV_OFF: tl.constexpr,
    GATE_OFF: tl.constexpr,
    UP_OFF: tl.constexpr,
    BG_OFF: tl.constexpr,
    OIN: tl.constexpr,
    ACT_OFF: tl.constexpr,
    HIDDEN: tl.constexpr,
    HIDDEN_PAD: tl.constexpr,
    RANKS: tl.constexpr,
    MROPE: tl.constexpr,
    RESIDUAL: tl.constexpr,
    PUSH: tl.constexpr,
):
    if part == 3:
        k = 0
        token = tl.load(anchor_ptr + r).to(tl.int64)
    else:
        k = slot
        token = tl.load(prev_ptr + r).to(tl.int64)
    token = tl.minimum(tl.maximum(token, 0), vocab - 1)
    base_row = base_ptr + (r * WIDTH + k) * ROWS
    table_row = table_ptr + token * ROWS

    if part == 1:
        inter = tl.arange(0, INTER_PAD)
        live = inter < INTER
        gate = _projection(base_row, table_row, GATE_OFF + inter, live)
        up = _projection(base_row, table_row, UP_OFF + inter, live)
        silu = (gate / (1.0 + tl.exp(-gate))).to(tl.bfloat16).to(tl.float32)
        tl.store(oin_ptr + r * OIN + ACT_OFF + inter, (silu * up).to(tl.bfloat16), mask=live)

        heads = tl.arange(0, HEADS)
        logit = _projection(base_row, table_row, BG_OFF + heads, heads < HEADS)
        bias = tl.load(gate_bias_ptr + heads * gate_bias_stride + slot)
        gate = tldevice.tanh(logit + bias)
        if PUSH:
            gates = _peer(peers_ptr, r % RANKS, g_offset, tl.float32)
            tl.store(gates + ((r // RANKS) * RANKS + rank) * HEADS + heads, gate)
        else:
            tl.store(gate_ptr + r * HEADS + heads, gate)

        if RESIDUAL:
            cols = tl.arange(0, HIDDEN_PAD)
            live = cols < HIDDEN
            hidden = tl.load(hidden_ptr + (r * WIDTH + slot) * HIDDEN + cols, mask=live)
            tl.store(residual_ptr + r * HIDDEN + cols, hidden, mask=live)
    else:
        key_row = keys_ptr + (r * WIDTH + k) * (LAT + ROPE)
        lat_cols = tl.arange(0, LAT)
        lat = _projection(base_row, table_row, KV_OFF + lat_cols, lat_cols < LAT)
        tl.store(
            key_row + lat_cols,
            _rms_norm(lat, kv_norm_ptr, lat_cols, lat_cols < LAT, eps, LAT),
        )
        half = tl.arange(0, ROPE // 2)
        cos, sin = _rope_angles(
            pos_ptr,
            pos_row_stride,
            sel_ptr,
            cs_ptr,
            cs_stride,
            r * WIDTH + k,
            ROPE // 2,
            MROPE,
        )
        even = _projection(base_row, table_row, KV_OFF + LAT + 2 * half, half < ROPE // 2)
        odd = _projection(base_row, table_row, KV_OFF + LAT + 2 * half + 1, half < ROPE // 2)
        even, odd = _rotate(even, odd, cos, sin)
        tl.store(key_row + LAT + 2 * half, even.to(tl.bfloat16))
        tl.store(key_row + LAT + 2 * half + 1, odd.to(tl.bfloat16))


@triton.jit
def _query_tile(
    tile,
    base_ptr,
    table_ptr,
    prev_ptr,
    q_norm_ptr,
    xq_ptr,
    w_ptr,
    out_ptr,
    peers_ptr,
    q_offset,
    pos_ptr,
    pos_row_stride,
    sel_ptr,
    cs_ptr,
    cs_stride,
    slot,
    eps,
    vocab,
    reqs,
    rank,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    Q_RANK: tl.constexpr,
    LAT: tl.constexpr,
    ROPE: tl.constexpr,
    HEADS: tl.constexpr,
    RANKS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    MROPE: tl.constexpr,
    PUSH: tl.constexpr,
    PREPARED: tl.constexpr,
):
    """Query rows ``[n0, n0 + BN)`` of requests ``[m0, m0 + BM)``: q_a_layernorm of
    their q_in projection (or, PREPARED, ``xq`` that _slot_part wrote), through the
    absorbed q_b, q_pe rotated as q_b's bf16 output is; stored as ``[B, heads, LAT +
    ROPE]`` or, with PUSH, into the buffer of the rank reading each request's context,
    at row ``r // RANKS`` and this rank's heads.
    """
    width: tl.constexpr = LAT + ROPE
    n_tiles: tl.constexpr = HEADS * width // BN
    n0 = (tile % n_tiles) * BN
    req = (tile // n_tiles) * BM + tl.arange(0, BM)
    live = req < reqs
    out_cols = tl.arange(0, BN)
    w_rows = w_ptr + (n0 + out_cols) * Q_RANK
    acc = tl.zeros([BM, BN], tl.float32)
    if PREPARED:
        for k0 in tl.static_range(0, Q_RANK, BK):
            cols = k0 + tl.arange(0, BK)
            x = tl.load(
                xq_ptr + req[:, None] * Q_RANK + cols[None, :],
                mask=live[:, None],
                other=0.0,
            )
            acc = tl.dot(x, tl.trans(tl.load(w_rows[:, None] + cols[None, :])), acc)
    else:
        token = tl.load(prev_ptr + req, mask=live, other=0).to(tl.int64)
        token = tl.minimum(tl.maximum(token, 0), vocab - 1)
        base_rows = base_ptr + (req * WIDTH + slot).to(tl.int64) * ROWS
        table_rows = table_ptr + token * ROWS
        squares = tl.zeros([BM], tl.float32)
        for k0 in tl.static_range(0, Q_RANK, BK):
            cols = k0 + tl.arange(0, BK)
            x = tl.load(
                base_rows[:, None] + cols[None, :], mask=live[:, None], other=0.0
            ) + tl.load(table_rows[:, None] + cols[None, :], mask=live[:, None], other=0.0).to(
                tl.float32
            )
            x = x.to(tl.bfloat16).to(tl.float32)
            squares += tl.sum(x * x, axis=1)
        rstd = tl.rsqrt(squares / Q_RANK + eps)
        for k0 in tl.static_range(0, Q_RANK, BK):
            cols = k0 + tl.arange(0, BK)
            x = tl.load(
                base_rows[:, None] + cols[None, :], mask=live[:, None], other=0.0
            ) + tl.load(table_rows[:, None] + cols[None, :], mask=live[:, None], other=0.0).to(
                tl.float32
            )
            x = x.to(tl.bfloat16).to(tl.float32)
            scale = tl.load(q_norm_ptr + cols).to(tl.float32)
            x = ((x * rstd[:, None]).to(tl.bfloat16).to(tl.float32) * scale[None, :]).to(
                tl.bfloat16
            )
            acc = tl.dot(x, tl.trans(tl.load(w_rows[:, None] + cols[None, :])), acc)
    head = n0 // width
    d0 = n0 % width
    q = acc.to(tl.bfloat16)
    if d0 >= LAT:
        pair = (d0 - LAT) // 2 + tl.arange(0, BN // 2)
        token_index = req * WIDTH + slot
        if MROPE:
            pos = tl.load(
                pos_ptr + tl.load(sel_ptr + pair)[None, :] * pos_row_stride + token_index[:, None],
                mask=live[:, None],
                other=0,
            )
        else:
            pos = tl.load(
                pos_ptr + token_index[:, None] + pair[None, :] * 0,
                mask=live[:, None],
                other=0,
            )
        pos = pos.to(tl.int64)
        cos = tl.load(cs_ptr + pos * cs_stride + pair[None, :]).to(tl.float32)
        sin = tl.load(cs_ptr + pos * cs_stride + ROPE // 2 + pair[None, :]).to(tl.float32)
        even, odd = tl.split(tl.reshape(q.to(tl.float32), [BM, BN // 2, 2]))
        even, odd = _rotate(even, odd, cos, sin)
        q = tl.reshape(tl.join(even, odd), [BM, BN]).to(tl.bfloat16)
    if PUSH:
        dst = (
            _peer(peers_ptr, req % RANKS, q_offset, tl.bfloat16)
            + (((req // RANKS) * RANKS + rank) * HEADS + head) * width
            + d0
        )
        tl.store(dst[:, None] + out_cols[None, :], q, mask=live[:, None])
    else:
        dst = out_ptr + (req * HEADS + head) * width + d0
        tl.store(dst[:, None] + out_cols[None, :], q, mask=live[:, None])


@triton.jit
def _context_partial_kernel(
    query_ptr,
    rows_ptr,
    cache_ptr,
    token_stride,
    part_ml_ptr,
    part_acc_ptr,
    scale,
    num_ctx,
    HEADS: tl.constexpr,
    HEADS_PAD: tl.constexpr,
    LAT: tl.constexpr,
    ROPE: tl.constexpr,
    CHUNK: tl.constexpr,
    SUB: tl.constexpr,
    CHUNKS: tl.constexpr,
    STAGES: tl.constexpr,
):
    """Program (r, c): every head's read of request r's context keys ``[c * CHUNK,
    ..)``, with an online softmax over sub-blocks of SUB keys; stores the unnormalized
    read, max and sum.
    """
    pid = tl.program_id(0)
    r = pid // CHUNKS
    c = pid % CHUNKS
    heads = tl.arange(0, HEADS_PAD)
    live_heads = heads < HEADS
    q_rows = query_ptr + (r * HEADS + heads) * (LAT + ROPE)
    lat_cols = tl.arange(0, LAT)
    pe_cols = tl.arange(0, ROPE)
    q_lat = tl.load(q_rows[:, None] + lat_cols[None, :], mask=live_heads[:, None], other=0.0)
    q_pe = tl.load(q_rows[:, None] + LAT + pe_cols[None, :], mask=live_heads[:, None], other=0.0)

    m_i = tl.full([HEADS_PAD], float("-inf"), tl.float32)
    l_i = tl.zeros([HEADS_PAD], tl.float32)
    acc = tl.zeros([HEADS_PAD, LAT], tl.float32)
    start = c * CHUNK
    for j0 in tl.range(start, start + CHUNK, SUB, num_stages=STAGES):
        j = j0 + tl.arange(0, SUB)
        offset = tl.load(rows_ptr + r * num_ctx + j, mask=j < num_ctx, other=-1)
        valid = offset >= 0
        rows = tl.multiple_of(
            cache_ptr + tl.where(valid, offset, 0).to(tl.int64) * token_stride, 16
        )
        k_lat = tl.load(rows[:, None] + lat_cols[None, :], mask=valid[:, None], other=0.0)
        k_pe = tl.load(rows[:, None] + LAT + pe_cols[None, :], mask=valid[:, None], other=0.0)
        s = tl.dot(q_lat, tl.trans(k_lat)) + tl.dot(q_pe, tl.trans(k_pe))
        s = tl.where(valid[None, :], s * scale, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp(m_i - m_use)
        p = tl.exp(s - m_use[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), k_lat)
        m_i = m_new
    part = (pid * HEADS + heads).to(tl.int64)
    tl.store(part_ml_ptr + part * 2, m_i, mask=live_heads)
    tl.store(part_ml_ptr + part * 2 + 1, l_i, mask=live_heads)
    tl.store(
        part_acc_ptr + part[:, None] * LAT + lat_cols[None, :],
        acc,
        mask=live_heads[:, None],
    )


@triton.jit
def _merge_kernel(
    query_ptr,
    part_ml_ptr,
    part_acc_ptr,
    sink_ptr,
    keys_ptr,
    rel_bias_ptr,
    rel_bias_stride,
    block_sink_ptr,
    gate_ptr,
    oin_ptr,
    slot,
    scale,
    HEADS: tl.constexpr,
    LAT: tl.constexpr,
    ROPE: tl.constexpr,
    CHUNKS: tl.constexpr,
    CHUNKS_PAD: tl.constexpr,
    CB: tl.constexpr,
    KEYS_PAD: tl.constexpr,
    WIDTH: tl.constexpr,
    OIN: tl.constexpr,
    HAS_CTX: tl.constexpr,
    HAS_SINK: tl.constexpr,
):
    """Program (r, h, channel block): the context read's chunks combined and weighed
    against the attention sink (zero for a row without context keys), plus the gated
    read of the block's keys of slots 0..slot; the read in bf16, into ``oin``.
    """
    pid = tl.program_id(0)
    blocks: tl.constexpr = LAT // CB
    r = pid // (HEADS * blocks)
    h = (pid // blocks) % HEADS
    cols = (pid % blocks) * CB + tl.arange(0, CB)
    read = tl.zeros([CB], tl.float32)
    if HAS_CTX:
        chunk = tl.arange(0, CHUNKS_PAD)
        live = chunk < CHUNKS
        part = ((r * CHUNKS + chunk) * HEADS + h).to(tl.int64)
        m_c = tl.load(part_ml_ptr + part * 2, mask=live, other=float("-inf"))
        l_c = tl.load(part_ml_ptr + part * 2 + 1, mask=live, other=0.0)
        acc = tl.load(
            part_acc_ptr + part[:, None] * LAT + cols[None, :],
            mask=live[:, None],
            other=0.0,
        )
        read = _combine(m_c, l_c, acc, sink_ptr, h, HAS_SINK)
    read += _block_read(
        query_ptr + (r * HEADS + h) * (LAT + ROPE),
        keys_ptr,
        r,
        cols,
        rel_bias_ptr,
        rel_bias_stride,
        block_sink_ptr,
        h,
        slot,
        scale,
        LAT,
        ROPE,
        KEYS_PAD,
        WIDTH,
        False,
    ) * tl.load(gate_ptr + r * HEADS + h)
    tl.store(oin_ptr + r * OIN + h * LAT + cols, read.to(tl.bfloat16))


# The split read (HY4FusedCorrection.slot at SPLIT_MIN_REQS requests or more): request
# b's context is read on rank b % ranks, for every head, instead of every rank reading
# every request's context for its own heads. Each rank hands the queries of its heads to
# the requests' ranks, and the reads come back to the heads' ranks, through buffers
# every rank maps (vLLM's custom all-reduce IPC handles): a rank writes into the others'
# buffers, then raises its flag in each with the exchange's next epoch and waits for
# everyone's (_signal_wait_kernel). The all-reduce that ends each slot keeps the ranks
# within one exchange of each other, so one buffer per exchange is never overwritten
# while it is read.
#
# An exchange costs about 3 us over its two kernels on H20 (NVLink), however it is
# signalled: counting the writing programs done, for the last to signal, measured 1 us
# slower than this kernel; and splitting the read by key (every rank reading 1/ranks of
# every request's keys for every head) costs two exchanges a slot, more than the read it
# shares at 2560 keys a request.


@triton.jit
def _peer(peers_ptr, rank, offset, DTYPE: tl.constexpr):
    """``offset`` bytes into ``rank``'s shared buffer, as a DTYPE pointer."""
    base = tl.load(peers_ptr + rank).to(tl.pointer_type(tl.uint8))
    return (base + offset).to(tl.pointer_type(DTYPE))


@triton.jit
def _signal_wait_kernel(peers_ptr, epoch_ptr, flags_offset, rank, RANKS: tl.constexpr):
    epoch = tl.load(epoch_ptr) + 1
    tl.store(epoch_ptr, epoch)
    p = tl.arange(0, RANKS)
    flags = _peer(peers_ptr, p, flags_offset, tl.int64)
    tl.atomic_xchg(flags + rank, tl.zeros([RANKS], tl.int64) + epoch, sem="release", scope="sys")
    own = _peer(peers_ptr, rank, flags_offset, tl.int64)
    lowest = tl.min(tl.load(own + p, volatile=True), axis=0)
    while lowest < epoch:
        lowest = tl.min(tl.load(own + p, volatile=True), axis=0)
    tl.atomic_add(own + p, tl.zeros([RANKS], tl.int64), sem="acquire", scope="sys")


@triton.jit
def _split_partial_kernel(
    qbuf_ptr,
    rows_ptr,
    cache_ptr,
    token_stride,
    part_ml_ptr,
    part_acc_ptr,
    scale,
    num_ctx,
    reqs,
    rank,
    HEADS: tl.constexpr,
    GROUP: tl.constexpr,
    LAT: tl.constexpr,
    ROPE: tl.constexpr,
    CHUNK: tl.constexpr,
    SUB: tl.constexpr,
    CHUNKS: tl.constexpr,
    RANKS: tl.constexpr,
    STAGES: tl.constexpr,
):
    """Program (row, c, g): heads ``[g * GROUP, ..)``'s read of the context keys ``[c *
    CHUNK, ..)`` of this rank's request ``row * RANKS + rank``, from the exchanged
    queries; as _context_partial_kernel. A chunk's groups run side by side, so its keys
    come from the L2 after the first.
    """
    pid = tl.program_id(0)
    groups: tl.constexpr = HEADS // GROUP
    row = pid // (CHUNKS * groups)
    c = (pid // groups) % CHUNKS
    g = pid % groups
    r = row * RANKS + rank
    if r < reqs:
        heads = g * GROUP + tl.arange(0, GROUP)
        lat_cols = tl.arange(0, LAT)
        pe_cols = tl.arange(0, ROPE)
        q_rows = qbuf_ptr + (row * HEADS + heads) * (LAT + ROPE)
        q_lat = tl.load(q_rows[:, None] + lat_cols[None, :], cache_modifier=".cg")
        q_pe = tl.load(q_rows[:, None] + LAT + pe_cols[None, :], cache_modifier=".cg")
        m_i = tl.full([GROUP], float("-inf"), tl.float32)
        l_i = tl.zeros([GROUP], tl.float32)
        acc = tl.zeros([GROUP, LAT], tl.float32)
        start = c * CHUNK
        for j0 in tl.range(start, start + CHUNK, SUB, num_stages=STAGES):
            j = j0 + tl.arange(0, SUB)
            offset = tl.load(rows_ptr + r * num_ctx + j, mask=j < num_ctx, other=-1)
            valid = offset >= 0
            keys = tl.multiple_of(
                cache_ptr + tl.where(valid, offset, 0).to(tl.int64) * token_stride, 16
            )
            k_lat = tl.load(keys[:, None] + lat_cols[None, :], mask=valid[:, None], other=0.0)
            k_pe = tl.load(keys[:, None] + LAT + pe_cols[None, :], mask=valid[:, None], other=0.0)
            s = tl.dot(q_lat, tl.trans(k_lat)) + tl.dot(q_pe, tl.trans(k_pe))
            s = tl.where(valid[None, :], s * scale, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.exp(m_i - m_use)
            p = tl.exp(s - m_use[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), k_lat)
            m_i = m_new
        part = ((row * CHUNKS + c) * HEADS + heads).to(tl.int64)
        tl.store(part_ml_ptr + part * 2, m_i)
        tl.store(part_ml_ptr + part * 2 + 1, l_i)
        tl.store(part_acc_ptr + part[:, None] * LAT + lat_cols[None, :], acc)


@triton.jit
def _combine(m_c, l_c, acc, sink_ptr, h, HAS_SINK: tl.constexpr):
    """Partial reads (max, sum, unnormalized ``acc`` rows) combined into the context
    read, weighed against the attention sink; zero without context keys.
    """
    top = tl.max(m_c, axis=0)
    has_keys = top > float("-inf")
    top = tl.where(has_keys, top, 0.0)
    total = top + tl.log(tl.sum(l_c * tl.exp(m_c - top), axis=0))
    if HAS_SINK:
        sink = tl.load(sink_ptr + h)
        high = tl.maximum(total, sink)
        total = high + tl.log(tl.exp(total - high) + tl.exp(sink - high))
    weight = tl.exp(m_c - total)
    return tl.where(has_keys, tl.sum(weight[:, None] * acc, axis=0), 0.0)


@triton.jit
def _block_read(
    q_row,
    keys_ptr,
    r,
    cols,
    rel_bias_ptr,
    rel_bias_stride,
    block_sink_ptr,
    h,
    slot,
    scale,
    LAT: tl.constexpr,
    ROPE: tl.constexpr,
    KEYS_PAD: tl.constexpr,
    WIDTH: tl.constexpr,
    EXCHANGED: tl.constexpr,
):
    """Head h's read of request r's block keys of slots 0..slot, against its block sink,
    for the channels ``cols``; ``q_row`` the head's rotated query (EXCHANGED: written
    through the shared buffers, so read past the L1).
    """
    lat_cols = tl.arange(0, LAT)
    pe_cols = tl.arange(0, ROPE)
    if EXCHANGED:
        q_lat = tl.load(q_row + lat_cols, cache_modifier=".cg").to(tl.float32)
        q_pe = tl.load(q_row + LAT + pe_cols, cache_modifier=".cg").to(tl.float32)
    else:
        q_lat = tl.load(q_row + lat_cols).to(tl.float32)
        q_pe = tl.load(q_row + LAT + pe_cols).to(tl.float32)
    key = tl.arange(0, KEYS_PAD)
    present = key <= slot
    key_rows = keys_ptr + (r * WIDTH + key) * (LAT + ROPE)
    k_lat = tl.load(key_rows[:, None] + lat_cols[None, :], mask=present[:, None], other=0.0).to(
        tl.float32
    )
    k_pe = tl.load(
        key_rows[:, None] + LAT + pe_cols[None, :], mask=present[:, None], other=0.0
    ).to(tl.float32)
    logits = (
        tl.sum(k_lat * q_lat[None, :], axis=1) + tl.sum(k_pe * q_pe[None, :], axis=1)
    ) * scale
    logits += tl.load(rel_bias_ptr + h * rel_bias_stride + slot - key, mask=present, other=0.0)
    logits = tl.where(present, logits, float("-inf"))
    block_sink = tl.load(block_sink_ptr + h)
    top = tl.maximum(tl.max(logits, axis=0), block_sink)
    weights = tl.exp(logits - top)
    norm = tl.sum(weights, axis=0) + tl.exp(block_sink - top)
    values = tl.load(key_rows[:, None] + cols[None, :], mask=present[:, None], other=0.0).to(
        tl.float32
    )
    return tl.sum(weights[:, None] * values, axis=0) / norm


@triton.jit
def _split_merge_kernel(
    qbuf_ptr,
    gbuf_ptr,
    part_ml_ptr,
    part_acc_ptr,
    sink_ptr,
    keys_ptr,
    rel_bias_ptr,
    rel_bias_stride,
    block_sink_ptr,
    peers_ptr,
    oin_offset,
    slot,
    scale,
    reqs,
    rank,
    HEADS: tl.constexpr,
    HEADS_LOCAL: tl.constexpr,
    LAT: tl.constexpr,
    ROPE: tl.constexpr,
    CHUNKS: tl.constexpr,
    CHUNKS_PAD: tl.constexpr,
    CB: tl.constexpr,
    KEYS_PAD: tl.constexpr,
    WIDTH: tl.constexpr,
    OIN: tl.constexpr,
    RANKS: tl.constexpr,
    HAS_CTX: tl.constexpr,
    HAS_SINK: tl.constexpr,
):
    """Program (row, h, channel block): _merge_kernel for head h of this rank's request
    ``row * RANKS + rank``, the read written into ``oin`` of the rank holding head h.
    """
    pid = tl.program_id(0)
    blocks: tl.constexpr = LAT // CB
    row = pid // (HEADS * blocks)
    h = (pid // blocks) % HEADS
    cols = (pid % blocks) * CB + tl.arange(0, CB)
    r = row * RANKS + rank
    if r < reqs:
        read = tl.zeros([CB], tl.float32)
        if HAS_CTX:
            chunk = tl.arange(0, CHUNKS_PAD)
            live = chunk < CHUNKS
            part = ((row * CHUNKS + chunk) * HEADS + h).to(tl.int64)
            m_c = tl.load(part_ml_ptr + part * 2, mask=live, other=float("-inf"))
            l_c = tl.load(part_ml_ptr + part * 2 + 1, mask=live, other=0.0)
            acc = tl.load(
                part_acc_ptr + part[:, None] * LAT + cols[None, :],
                mask=live[:, None],
                other=0.0,
            )
            read = _combine(m_c, l_c, acc, sink_ptr, h, HAS_SINK)
        read += _block_read(
            qbuf_ptr + (row * HEADS + h) * (LAT + ROPE),
            keys_ptr,
            r,
            cols,
            rel_bias_ptr,
            rel_bias_stride,
            block_sink_ptr,
            h,
            slot,
            scale,
            LAT,
            ROPE,
            KEYS_PAD,
            WIDTH,
            True,
        ) * tl.load(gbuf_ptr + row * HEADS + h, cache_modifier=".cg")
        dst = _peer(peers_ptr, h // HEADS_LOCAL, oin_offset, tl.bfloat16)
        tl.store(dst + r * OIN + (h % HEADS_LOCAL) * LAT + cols, read.to(tl.bfloat16))


def _device_bytes(pointer: int, nbytes: int, device: torch.device) -> torch.Tensor:
    """A uint8 tensor over ``nbytes`` of device memory at ``pointer`` (no copy)."""

    class _Memory:
        __cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (pointer, False),
            "version": 3,
            "strides": None,
        }

    return torch.as_tensor(_Memory(), device=device)


class _SharedBuffers:
    """This rank's part of the split read's buffers, which every rank maps: the queries
    (and block gates) of the requests whose context it reads, every head's, and the
    output GEMM's input, whose reads every rank writes for this rank's heads; then the
    exchanges' flags.
    """

    def __init__(self, max_reqs: int, heads: int, width: int, oin: int, group, device) -> None:
        from vllm.distributed.device_communicators.custom_all_reduce import (
            CustomAllreduce,
        )

        self.ranks, self.rank = group.world_size, group.rank_in_group
        rows = triton.cdiv(max_reqs, self.ranks)

        def region(nbytes: int) -> int:
            return -(-nbytes // 256) * 256

        sizes = [
            region(rows * heads * width * 2),
            region(rows * heads * 4),
            region(max_reqs * oin * 2),
            region(2 * self.ranks * 8),
        ]
        self.q_offset, self.g_offset, self.oin_offset, self.flags_offset = (
            sum(sizes[:i]) for i in range(4)
        )
        pointers = CustomAllreduce.create_shared_buffer(sum(sizes), group=group.cpu_group)
        self.peers = torch.tensor(pointers, dtype=torch.int64, device=device)
        local = _device_bytes(pointers[self.rank], sum(sizes), device)
        self.queries = (
            local[self.q_offset : self.q_offset + rows * heads * width * 2]
            .view(torch.bfloat16)
            .view(rows, heads, width)
        )
        self.gates = (
            local[self.g_offset : self.g_offset + rows * heads * 4]
            .view(torch.float32)
            .view(rows, heads)
        )
        self.oin = (
            local[self.oin_offset : self.oin_offset + max_reqs * oin * 2]
            .view(torch.bfloat16)
            .view(max_reqs, oin)
        )
        local[self.flags_offset :].zero_()
        self.epochs = torch.zeros(2, dtype=torch.int64, device=device)
        torch.cuda.synchronize()
        group.barrier()

    def signal_wait(self, exchange: int) -> None:
        _signal_wait_kernel[(1,)](
            self.peers,
            self.epochs[exchange:],
            self.flags_offset + exchange * self.ranks * 8,
            self.rank,
            RANKS=self.ranks,
            num_warps=1,
        )


class HY4FusedCorrection:
    """The fused path of one drafter's HY4DFly2HiddenCorrection (with its attentive
    correction), for HY4DFly2QueryModel: ``begin`` once per draft step, then ``slot``
    per corrected slot, for at most ``max_reqs`` requests.
    """

    #: Requests from which a slot splits the context read across the ranks by
    #: request: below it the exchanges cost more than the read they share
    #: (measured on H20, TP8).
    SPLIT_MIN_REQS = 8
    #: Most requests whose query tiles norm q_in themselves, in the slot's one
    #: launch (measured on H20, TP8).
    FUSED_QUERY_MAX_REQS = 32

    def __init__(
        self,
        correction,
        embed,
        rotary,
        max_reqs: int = 1024,
        table_dtype: torch.dtype = torch.bfloat16,
    ):
        attention = correction.attention
        reason = self.unsupported(correction, embed, rotary)
        if reason:
            raise ValueError(f"no fused correction: {reason}")
        self.eps = correction.hidden_norm.variance_epsilon
        self.heads = attention.num_heads
        self.lat = attention.kv_lora_rank
        self.rope = attention.qk_rope_head_dim
        self.scale = attention.scaling
        self.hidden_norm = correction.hidden_norm.weight
        self.q_norm = attention.q_a_layernorm.weight
        self.kv_norm = attention.kv_a_layernorm.weight
        self.sink = attention.learnable_sink_param
        self.block_sink = attention.block_sink
        self.rel_bias = attention.block_rel_bias
        self.gate_bias = attention.block_gate_bias
        self.rank0 = get_tensor_model_parallel_rank() == 0
        self.cos_sin = rotary._match_cos_sin_cache_dtype(self.hidden_norm)
        self.mrope = getattr(rotary, "mrope_section", None) is not None
        self.sel = self._mrope_rows(rotary, self.cos_sin.device)

        with torch.inference_mode():
            gate_up = correction.gate_up_proj.weight
            stacked = [
                attention.q_in.weight,
                attention.kv_in.weight,
                gate_up,
                attention.block_gate.weight,
            ]
            self.q_rank = stacked[0].shape[0]
            self.inter = gate_up.shape[0] // 2
            self.kv_off = self.q_rank
            self.gate_off = self.kv_off + stacked[1].shape[0]
            self.up_off = self.gate_off + self.inter
            self.bg_off = self.up_off + self.inter
            weight = torch.cat(stacked, dim=0)
            self.rows = _rows(weight.shape[0])
            weight = torch.nn.functional.pad(weight, (0, 0, 0, self.rows - weight.shape[0]))
            size = weight.shape[1] // 2
            self.hidden_size = size
            self.w_hidden = weight[:, :size].contiguous()
            self.table = self._token_table(
                embed, correction.embed_norm, weight[:, size:].contiguous(), table_dtype
            )

            # q_b's NoPE rows through w_kc, per head: one GEMV gives each head's latent
            # query.
            w_kc, w_vc = (part.float() for part in attention._kv_b())
            nope = attention.qk_nope_head_dim
            q_b = attention.q_b_proj.weight.float().view(self.heads, nope + self.rope, -1)
            latent = torch.einsum("hdm,hdk->hmk", w_kc, q_b[:, :nope])
            self.w_query = torch.cat([latent, q_b[:, nope:]], dim=1).flatten(0, 1).to(weight.dtype)
            # o_proj through w_vc, per head, then down_proj: one GEMM for both partial
            # sums.
            o_proj = attention.o_proj.weight.float().view(size, self.heads, -1)
            absorbed = torch.einsum("nhd,hdm->nhm", o_proj, w_vc).flatten(1)
            down = correction.down_proj.weight.float()
            self.act_off = absorbed.shape[1]
            self.w_out = torch.cat([absorbed, down], dim=1).to(weight.dtype).contiguous()
        self.oin = self.w_out.shape[1]
        self.max_reqs = max_reqs
        device = self.w_out.device
        group = get_tp_group()
        self.ranks, self.rank = group.world_size, group.rank_in_group
        self.shared: _SharedBuffers | None = None
        if self.ranks > 1:
            self.shared = _SharedBuffers(
                max_reqs,
                self.ranks * self.heads,
                self.lat + self.rope,
                self.oin,
                group,
                device,
            )
            self.oin_buffer = self.shared.oin
            # Every head's parameters, for the requests whose context this rank reads.
            self.sink_all, self.block_sink_all, self.rel_bias_all = (
                tensor_model_parallel_all_gather(p.data.contiguous(), dim=0)
                for p in (self.sink, self.block_sink, self.rel_bias)
            )
        else:
            self.oin_buffer = torch.empty(
                max_reqs, self.oin, dtype=self.w_out.dtype, device=device
            )
        self._step: dict | None = None

    @staticmethod
    def unsupported(correction, embed, rotary) -> str | None:
        attention = correction.attention
        if attention is None:
            return "no attentive correction"
        if not (attention.block_gated and attention.block_kv_in_embed):
            return "the block keys are not read through the gate from the full inputs"
        if attention.learnable_sink_param is None:
            return "no attention sink"
        if attention.kv_lora_rank % 128 or attention.qk_rope_head_dim not in (
            32,
            64,
            128,
        ):
            return f"latent {attention.kv_lora_rank} / RoPE {attention.qk_rope_head_dim}"
        if attention.num_heads > 16:
            return f"{attention.num_heads} heads per rank"
        if getattr(rotary, "rotary_dim", attention.qk_rope_head_dim) != attention.qk_rope_head_dim:
            return "partial rotary"
        if getattr(rotary, "is_neox_style", False):
            return "NeoX-style rotary"
        shards = get_tp_group().world_size
        if (
            embed.org_vocab_size != embed.num_embeddings_padded
            or embed.weight.shape[0] * shards != embed.org_vocab_size
        ):
            return "a padded vocabulary"
        return None

    @staticmethod
    def _mrope_rows(rotary, device) -> torch.Tensor:
        """Row of the [3, T] positions each RoPE pair reads, as vLLM lays M-RoPE out
        (the selection ``vllm.models.hy_v4.common.mrope.set_token_rope`` builds per
        forward).
        """
        half = rotary.head_size // 2 if hasattr(rotary, "head_size") else 32
        section = getattr(rotary, "mrope_section", None)
        if section is None:
            return torch.zeros(half, dtype=torch.int32, device=device)
        ids = torch.arange(3, device=device)[:, None].expand(3, sum(section))
        if getattr(rotary, "mrope_interleaved", False):
            rows = apply_interleaved_rope(ids, section)
        else:
            rows = torch.cat([m[i] for i, m in enumerate(ids.split(section, dim=-1))])
        return rows.to(device=device, dtype=torch.int32)

    @staticmethod
    def _token_table(embed, embed_norm, weight: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """``table[y] = weight @ embed_norm(E(y))`` for every token, ``[vocab, rows]``;
        the vocab-parallel embedding's shards visit every rank in turn.
        """
        group = get_tp_group()
        shard = embed.weight
        per = shard.shape[0]
        table = torch.empty(
            per * group.world_size, weight.shape[0], dtype=dtype, device=shard.device
        )
        visiting = torch.empty_like(shard)
        for owner in range(group.world_size):
            rows = shard if group.rank_in_group == owner else visiting
            if group.world_size > 1:
                group.broadcast(rows, src=owner)
            for start in range(0, per, 8192):
                normed = embed_norm(rows[start : start + 8192])
                table[owner * per + start : owner * per + start + normed.shape[0]] = torch.mm(
                    normed, weight.t(), out_dtype=torch.float32
                )
        return table

    def begin(
        self,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        anchors: torch.Tensor,
        context: IndexedContext | None,
    ) -> None:
        """A draft step's state: every slot's hidden-half projections, from the
        backbone's ``[B, width, hidden]`` block output, the slots' RoPE positions (``[B
        * width]`` or M-RoPE ``[3, B * width]``) and the ``[B]`` anchor tokens, slot 0's
        previous token as well as slot 1's.
        """
        reqs, width, size = hidden.shape
        assert hidden.is_contiguous() and size == self.hidden_size
        flat = hidden.view(reqs * width, size)
        normed = torch.empty_like(flat)
        _rms_norm_rows_kernel[(flat.shape[0],)](
            flat,
            self.hidden_norm,
            normed,
            self.eps,
            SIZE=size,
            BLOCK=triton.next_power_of_2(size),
        )
        base = torch.mm(normed, self.w_hidden.t(), out_dtype=torch.float32)
        keys = hidden.new_empty(reqs, width, self.lat + self.rope)
        rows = cache = None
        if context is not None:
            keys_list, block_table, cache = context
            if (
                cache.stride(2) != 1
                or cache.shape[2] != self.lat + self.rope
                or cache.stride(1) % 16
                or cache.stride(0) % cache.stride(1)
                or cache.shape[0] * (cache.stride(0) // cache.stride(1)) >= 1 << 31
            ):
                raise ValueError(
                    f"expected [blocks, block_size, {self.lat + self.rope}] latents "
                    f"in whole token rows, got {tuple(cache.shape)} with strides "
                    f"{cache.stride()}"
                )
            num_ctx = keys_list.shape[1]
            rows = torch.empty(reqs, num_ctx, dtype=torch.int32, device=hidden.device)
            _context_rows_kernel[(reqs, triton.cdiv(num_ctx, 1024))](
                keys_list,
                keys_list.stride(0),
                block_table,
                block_table.stride(0),
                rows,
                num_ctx,
                cache.shape[1],
                block_table.shape[1],
                cache.stride(0) // cache.stride(1),
                BLOCK=1024,
            )
        self._step = dict(
            hidden=hidden,
            positions=positions,
            anchor=anchors,
            rows=rows,
            cache=cache,
            base=base,
            keys=keys,
            reqs=reqs,
            width=width,
        )

    def slot(self, slot: int, previous: torch.Tensor) -> torch.Tensor:
        """Slot ``slot``'s corrected hidden state ``[B, hidden]``, from the ``[B]``
        tokens drafted before it.
        """
        step = self._step
        assert step is not None, "begin first"
        reqs, width, positions = step["reqs"], step["width"], step["positions"]
        device = previous.device
        mrope = positions.ndim == 2
        pos_row_stride = positions.stride(0) if mrope else 0
        heads, lat, rope = self.heads, self.lat, self.rope
        hidden = step["hidden"]
        split = self.shared is not None and reqs >= self.SPLIT_MIN_REQS
        shared = self.shared
        query = torch.empty(reqs, heads, lat + rope, dtype=torch.bfloat16, device=device)
        oin = self.oin_buffer[:reqs]
        gate = torch.empty(reqs, heads, dtype=torch.float32, device=device)
        # Rank 0's output GEMM accumulates onto the slot's hidden state, so the
        # all-reduce of the partial sums returns the corrected hidden state.
        residual = (
            torch.empty(reqs, self.hidden_size, dtype=hidden.dtype, device=device)
            if self.rank0
            else hidden
        )
        # Up to FUSED_QUERY_MAX_REQS requests, each query tile norms its requests' q_in
        # itself and one launch does the slot; past it, the parts norm each request's
        # once into ``xq`` and a second launch runs the query tiles over it.
        prepared = reqs > self.FUSED_QUERY_MAX_REQS
        xq = (
            torch.empty(reqs, self.q_rank, dtype=torch.bfloat16, device=device)
            if prepared
            else query
        )
        bm, bn = (64, 32) if prepared else (16, 32)
        q_tiles = triton.cdiv(reqs, bm) * (heads * (lat + rope) // bn)
        parts = 2 + prepared + (slot == 1)
        args = (
            step["base"],
            self.table,
            previous,
            step["anchor"],
            self.q_norm,
            self.kv_norm,
            self.w_query,
            self.gate_bias,
            self.gate_bias.stride(0),
            positions,
            pos_row_stride,
            self.sel,
            self.cos_sin,
            self.cos_sin.stride(0),
            xq,
            query,
            step["keys"],
            oin,
            gate,
            hidden,
            residual,
            shared.peers if split else query,
            shared.q_offset if split else 0,
            shared.g_offset if split else 0,
            slot,
            self.eps,
            self.table.shape[0],
            reqs,
            self.rank,
        )
        consts = dict(
            ROWS=self.rows,
            WIDTH=width,
            Q_RANK=self.q_rank,
            LAT=lat,
            ROPE=rope,
            INTER=self.inter,
            INTER_PAD=triton.next_power_of_2(self.inter),
            HEADS=heads,
            KV_OFF=self.kv_off,
            GATE_OFF=self.gate_off,
            UP_OFF=self.up_off,
            BG_OFF=self.bg_off,
            OIN=self.oin,
            ACT_OFF=self.act_off,
            HIDDEN=self.hidden_size,
            HIDDEN_PAD=triton.next_power_of_2(self.hidden_size),
            RANKS=self.ranks,
            BM=bm,
            BN=bn,
            BK=256,
            MROPE=mrope,
            RESIDUAL=self.rank0,
            PUSH=split,
            num_warps=4,
        )
        if prepared:
            _slot_kernel[(reqs * parts,)](
                *args, Q_TILES=0, PARTS=parts, PREPARED=True, NORM_PART=True, **consts
            )
            _slot_kernel[(q_tiles,)](
                *args, Q_TILES=q_tiles, PARTS=1, PREPARED=True, NORM_PART=True, **consts
            )
        else:
            _slot_kernel[(q_tiles + reqs * parts,)](
                *args,
                Q_TILES=q_tiles,
                PARTS=parts,
                PREPARED=False,
                NORM_PART=False,
                **consts,
            )
        if split:
            self._split_read(step, slot)
        else:
            self._read(step, slot, query, gate, oin)
        if self.rank0:
            partial = residual.addmm_(oin, self.w_out.t())
        else:
            partial = torch.mm(oin, self.w_out.t())
        return tensor_model_parallel_all_reduce(partial)

    def _read(self, step, slot, query, gate, oin) -> None:
        """Every request's read for this rank's heads, into ``oin``."""
        reqs, width, rows = step["reqs"], step["width"], step["rows"]
        heads, lat, rope = self.heads, self.lat, self.rope
        chunks = 1
        part_ml = part_acc = query
        if rows is not None:
            num_ctx = rows.shape[1]
            sub = 32
            chunk = _context_chunk(num_ctx, reqs, _sms(query.device), sub)
            chunks = triton.cdiv(num_ctx, chunk)
            part_ml = query.new_empty(reqs * chunks * heads * 2, dtype=torch.float32)
            part_acc = query.new_empty(reqs * chunks * heads * lat, dtype=torch.float32)
            _context_partial_kernel[(reqs * chunks,)](
                query,
                rows,
                step["cache"],
                step["cache"].stride(1),
                part_ml,
                part_acc,
                self.scale,
                num_ctx,
                HEADS=heads,
                HEADS_PAD=16,
                LAT=lat,
                ROPE=rope,
                CHUNK=chunk,
                SUB=sub,
                CHUNKS=chunks,
                STAGES=2,
                num_warps=4,
            )
        cb = 128
        _merge_kernel[(reqs * heads * (lat // cb),)](
            query,
            part_ml,
            part_acc,
            self.sink,
            step["keys"],
            self.rel_bias,
            self.rel_bias.stride(0),
            self.block_sink,
            gate,
            oin,
            slot,
            self.scale,
            HEADS=heads,
            LAT=lat,
            ROPE=rope,
            CHUNKS=chunks,
            CHUNKS_PAD=max(2, triton.next_power_of_2(chunks)),
            CB=cb,
            KEYS_PAD=max(2, triton.next_power_of_2(width)),
            WIDTH=width,
            OIN=self.oin,
            HAS_CTX=rows is not None,
            HAS_SINK=self.sink is not None,
            num_warps=4,
        )

    def _split_read(self, step, slot) -> None:
        """The read split by request: this rank reads its requests' context for every
        head, from the queries _slot_kernel pushed, and writes each head's read into
        ``oin`` of the rank holding the head.
        """
        reqs, width, rows = step["reqs"], step["width"], step["rows"]
        heads, lat, rope, ranks = self.heads, self.lat, self.rope, self.ranks
        shared = self.shared
        shared.signal_wait(0)
        local = triton.cdiv(reqs, ranks)
        every = ranks * heads
        chunks = 1
        part_ml = part_acc = shared.queries
        if rows is not None:
            num_ctx = rows.shape[1]
            sub = 32
            # Measured best on H20: 16 heads a program; a chunk's partial reads cost as
            # much as its keys, so few chunks once the rows fill the SMs.
            chunk = min(triton.cdiv(num_ctx, sub) * sub, 128 if local <= 2 else 320)
            chunks = triton.cdiv(num_ctx, chunk)
            group = min(16, every)
            part_ml = shared.queries.new_empty(local * chunks * every * 2, dtype=torch.float32)
            part_acc = shared.queries.new_empty(local * chunks * every * lat, dtype=torch.float32)
            _split_partial_kernel[(local * chunks * (every // group),)](
                shared.queries,
                rows,
                step["cache"],
                step["cache"].stride(1),
                part_ml,
                part_acc,
                self.scale,
                num_ctx,
                reqs,
                self.rank,
                HEADS=every,
                GROUP=group,
                LAT=lat,
                ROPE=rope,
                CHUNK=chunk,
                SUB=sub,
                CHUNKS=chunks,
                RANKS=ranks,
                STAGES=3,
                num_warps=4,
            )
        cb = 128
        _split_merge_kernel[(local * every * (lat // cb),)](
            shared.queries,
            shared.gates,
            part_ml,
            part_acc,
            self.sink_all,
            step["keys"],
            self.rel_bias_all,
            self.rel_bias_all.stride(0),
            self.block_sink_all,
            shared.peers,
            shared.oin_offset,
            slot,
            self.scale,
            reqs,
            self.rank,
            HEADS=every,
            HEADS_LOCAL=heads,
            LAT=lat,
            ROPE=rope,
            CHUNKS=chunks,
            CHUNKS_PAD=max(2, triton.next_power_of_2(chunks)),
            CB=cb,
            KEYS_PAD=max(2, triton.next_power_of_2(width)),
            WIDTH=width,
            OIN=self.oin,
            RANKS=ranks,
            HAS_CTX=rows is not None,
            HAS_SINK=self.sink is not None,
            num_warps=4,
        )
        shared.signal_wait(1)


def _context_chunk(num_ctx: int, reqs: int, sms: int, sub: int) -> int:
    """Keys per program of the context read, as measured best for a 2560-key list on H20
    (78 SMs, TP8): few keys while the requests leave SMs idle, more as they fill them.
    """
    keys = 32 if reqs <= 2 else 64 if reqs <= 4 else 96 if reqs <= 16 else 128
    return min(triton.cdiv(num_ctx, sub) * sub, max(sub, keys))


_num_sms: dict[int, int] = {}


def _sms(device: torch.device) -> int:
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _num_sms:
        _num_sms[index] = torch.cuda.get_device_properties(index).multi_processor_count
    return _num_sms[index]

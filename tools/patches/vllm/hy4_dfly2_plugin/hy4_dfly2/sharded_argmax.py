# SPDX-License-Identifier: Apache-2.0
"""Greedy draft tokens from the vocab-parallel LM head, without gathering its logits.

LogitsProcessor all-gathers every rank's fp32 logits shard before the argmax; at TP8
that all-gather costs about as much as the LM head itself for a few rows, once per
drafted slot. Instead each rank takes the maximum and its first index in each BLOCK of
its shard, the ranks all-gather those pairs (vLLM's custom all-gather, through IPC
buffers), and the first pair holding the largest maximum gives the token:
greedy_argmax's token over the gathered logits, NaN read as -inf and ties going to the
first index, from the same logits.

``unsupported`` reports why an LM head cannot take this path (no TP, a scaled or
soft-capped logits processor, an added LoRA vocabulary), and the speculator then gathers
the logits as usual, as ``HY4_DFLY2_SHARDED_ARGMAX=0`` also does.
"""

import torch
from vllm.distributed import get_tp_group, tensor_model_parallel_all_gather
from vllm.triton_utils import tl, triton

BLOCK = 4096


@triton.jit
def _block_argmax_kernel(
    logits_ptr,
    stride,
    pairs_ptr,
    start,
    valid,
    BLOCKS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Program (row, block): the block's largest logit and the token of its first
    occurrence.
    """
    row, block = tl.program_id(0), tl.program_id(1)
    cols = block * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(
        logits_ptr + row.to(tl.int64) * stride + cols,
        mask=cols < valid,
        other=float("-inf"),
    ).to(tl.float32)
    value = tl.where(value != value, float("-inf"), value)
    pair = pairs_ptr + (row * BLOCKS + block) * 2
    tl.store(pair, tl.max(value, axis=0))
    tl.store(pair + 1, (start + block * BLOCK + tl.argmax(value, axis=0)).to(tl.float32))


@triton.jit
def _first_largest_kernel(
    pairs_ptr,
    tokens_ptr,
    active_ptr,
    drafts_ptr,
    drafts_stride,
    rows,
    RANKS: tl.constexpr,
    BLOCKS: tl.constexpr,
    PAD: tl.constexpr,
    DRAFTS: tl.constexpr,
):
    """Row r's token: among every rank's pairs of the row, the smallest token of the
    largest; with DRAFTS, also the row's draft token (-1 for an inactive row).
    """
    row = tl.program_id(0)
    c = tl.arange(0, PAD)
    live = c < RANKS * BLOCKS
    pair = pairs_ptr + (((c // BLOCKS) * rows + row) * BLOCKS + c % BLOCKS) * 2
    value = tl.load(pair, mask=live, other=float("-inf"))
    token = tl.load(pair + 1, mask=live, other=float("inf"))
    best = tl.max(value, axis=0)
    first = tl.min(tl.where(live & (value == best), token, float("inf")), axis=0).to(tl.int64)
    tl.store(tokens_ptr + row, first)
    if DRAFTS:
        tl.store(
            drafts_ptr + row * drafts_stride,
            tl.where(tl.load(active_ptr + row), first, -1),
        )


class ShardedGreedy:
    """``greedy_argmax(logits_processor(lm_head, hidden))`` for a vocab-parallel
    ``lm_head``.
    """

    def __init__(self, lm_head, logits_processor) -> None:
        reason = self.unsupported(lm_head, logits_processor)
        if reason:
            raise ValueError(f"no sharded argmax: {reason}")
        self.lm_head, self.logits_processor = lm_head, logits_processor
        group = get_tp_group()
        self.ranks = group.world_size
        self.custom_all_gather = getattr(group.device_communicator, "custom_all_gather", None)
        shard = lm_head.shard_indices
        self.start = shard.org_vocab_start_index
        self.valid = max(
            0,
            min(shard.org_vocab_end_index, logits_processor.org_vocab_size) - self.start,
        )
        # The same count on every rank, so that the gathered pairs line up, and an even
        # one, so that a row's pairs fill whole 16-byte units, as the custom all-gather
        # moves them.
        self.blocks = triton.cdiv(lm_head.weight.shape[0], BLOCK)
        self.blocks += self.blocks % 2

    @staticmethod
    def unsupported(lm_head, logits_processor) -> str | None:
        if get_tp_group().world_size == 1:
            return "no tensor parallelism"
        if logits_processor.soft_cap is not None or logits_processor.scale != 1.0:
            return "scaled or soft-capped logits"
        shard = getattr(lm_head, "shard_indices", None)
        if shard is None or shard.num_added_elements:
            return "an LM head with added (LoRA) vocabulary"
        if logits_processor.org_vocab_size >= 1 << 24:
            return "token ids past fp32's exact integers"
        return None

    def __call__(
        self,
        hidden: torch.Tensor,
        active: torch.Tensor | None = None,
        drafts: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The greedy tokens of ``hidden`` ``[rows, hidden]``; given ``drafts``
        ``[rows]``, also written there, -1 where ``active`` is False.
        """
        logits = self.logits_processor(self.lm_head, hidden, skip_gather=True)
        return self.tokens(logits, active, drafts)

    def tokens(
        self,
        logits: torch.Tensor,
        active: torch.Tensor | None = None,
        drafts: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The greedy tokens of every rank's ``[rows, shard]`` logits."""
        rows = logits.shape[0]
        tokens = torch.empty(rows, dtype=torch.int64, device=logits.device)
        if rows == 0:
            return tokens
        pairs = torch.empty(rows, self.blocks, 2, dtype=torch.float32, device=logits.device)
        _block_argmax_kernel[(rows, self.blocks)](
            logits,
            logits.stride(0),
            pairs,
            self.start,
            self.valid,
            BLOCKS=self.blocks,
            BLOCK=BLOCK,
            num_warps=4,
        )
        gathered = self.custom_all_gather(pairs) if self.custom_all_gather else None
        if gathered is None:
            gathered = tensor_model_parallel_all_gather(pairs, dim=0)
        _first_largest_kernel[(rows,)](
            gathered,
            tokens,
            tokens if active is None else active,
            tokens if drafts is None else drafts,
            0 if drafts is None else drafts.stride(0),
            rows,
            RANKS=self.ranks,
            BLOCKS=self.blocks,
            PAD=triton.next_power_of_2(self.ranks * self.blocks),
            DRAFTS=drafts is not None,
            num_warps=1,
        )
        return tokens

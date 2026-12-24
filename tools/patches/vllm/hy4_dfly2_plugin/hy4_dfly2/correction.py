# SPDX-License-Identifier: Apache-2.0
"""The intra-block correction of a drafted slot: DFly's hidden correction plus DFly2's
attentive correction (``angelspec.models.draft.attentive_correction``).

Slot k is corrected from the token drafted before it. Its inputs are the slot's
normalized hidden state next to the normalized embedding of that token, and from them
the correction computes

  - an MLP delta (``HYV4DFlyHiddenCorrection``), and
  - a second, query-aware read: over the context latents the drafter's last layer
    already read (the target's own selection for the row before the anchor, where the
    target cached them), weighed against a learnable sink, plus a gated read of the
    block's keys of slots 0..k with a per-slot relative bias. Slot 0's block key comes
    from the anchor token, as AngelSpec starts a block with its anchor token twice.

The read runs on the latents directly, absorbing ``kv_b_proj`` into the query and the
output, so it needs no attention kernel: one block is a handful of rows. ``prepare``
materializes what every slot reuses after the weights are loaded, which takes a slot
from three GEMM launches to one.
"""

import torch
from hy4_dfly2.config import MAX_BLOCK_SLOTS as _MAX_BLOCK_SLOTS
from torch import nn
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.model_loader.weight_utils import (
    make_attention_sink,
    sharded_weight_loader,
)
from vllm.models.hy_v4.nvidia.dfly import HYV4DFlyHiddenCorrection


def _rope(rotary_emb, positions, q_pe, k_pe):
    """RoPE q_pe [B, H, D] and k_pe [B, D] at one position per row, as HYV4MLAAttention
    does.
    """
    if positions.ndim == 2:
        q, k = rotary_emb(
            positions, q_pe.reshape(q_pe.shape[0], -1).contiguous(), k_pe.contiguous()
        )
        return q.view_as(q_pe), k.view_as(k_pe)
    q, k = rotary_emb(positions, q_pe.contiguous(), k_pe.unsqueeze(1).contiguous())
    return q, k.squeeze(1)


class HY4AttentiveCorrection(nn.Module):
    """AngelSpec's AttentiveCorrection, its heads split over TP like the attention's."""

    def __init__(self, config, prefix: str) -> None:
        super().__init__()
        tp = get_tensor_model_parallel_world_size()
        hidden = config.hidden_size
        self.num_heads = config.num_attention_heads // tp
        self.kv_lora_rank = config.kv_lora_rank
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.v_head_dim = config.v_head_dim
        self.scaling = (self.qk_nope_head_dim + self.qk_rope_head_dim) ** -0.5
        self.block_keys = config.attentive_correction_block_keys
        self.block_gated = self.block_keys and config.attentive_correction_block_mode == "gated"
        self.block_kv_in_embed = config.attentive_correction_block_kv_in == "hidden_embed"

        def linear(cls, size_in, size_out, name):
            return cls(
                size_in,
                size_out,
                bias=False,
                quant_config=None,
                prefix=f"{prefix}.{name}",
            )

        self.q_in = linear(ReplicatedLinear, 2 * hidden, config.q_lora_rank, "q_in")
        self.q_a_layernorm = RMSNorm(config.q_lora_rank, eps=config.rms_norm_eps)
        self.q_b_proj = linear(
            ColumnParallelLinear,
            config.q_lora_rank,
            config.num_attention_heads * (self.qk_nope_head_dim + self.qk_rope_head_dim),
            "q_b_proj",
        )
        self.kv_b_proj = linear(
            ColumnParallelLinear,
            self.kv_lora_rank,
            config.num_attention_heads * (self.qk_nope_head_dim + self.v_head_dim),
            "kv_b_proj",
        )
        self.o_proj = linear(
            RowParallelLinear,
            config.num_attention_heads * self.v_head_dim,
            hidden,
            "o_proj",
        )
        self.learnable_sink_param = (
            make_attention_sink(self.num_heads, torch.float32) if config.learnable_sink else None
        )
        if self.block_keys:
            self.kv_in = linear(
                ReplicatedLinear,
                (2 if self.block_kv_in_embed else 1) * hidden,
                self.kv_lora_rank + self.qk_rope_head_dim,
                "kv_in",
            )
            self.kv_a_layernorm = RMSNorm(self.kv_lora_rank, eps=config.rms_norm_eps)
        if self.block_gated:
            self.block_sink = make_attention_sink(self.num_heads, torch.float32)
            self.block_rel_bias = nn.Parameter(
                torch.zeros(self.num_heads, _MAX_BLOCK_SLOTS, dtype=torch.float32),
                requires_grad=False,
            )
            self.block_rel_bias.weight_loader = sharded_weight_loader(0)
            self.block_gate = linear(
                ColumnParallelLinear,
                2 * hidden,
                config.num_attention_heads,
                "block_gate",
            )
            self.block_gate_bias = nn.Parameter(
                torch.zeros(self.num_heads, _MAX_BLOCK_SLOTS, dtype=torch.float32),
                requires_grad=False,
            )
            self.block_gate_bias.weight_loader = sharded_weight_loader(0)
        # prepare() fills these; a slot's read is launch-bound, so whatever is the same
        # in every slot is computed once, outside the step (and outside any CUDA graph).
        self._kv_b_split: tuple[torch.Tensor, torch.Tensor] | None = None
        self._input_weight: torch.Tensor | None = None
        self._input_splits: list[int] = []
        self._slot_rel_bias: list[torch.Tensor] = []

    def prepare(self) -> None:
        """Materialize what every slot reuses, after the weights are loaded.

        The fp32 ``kv_b`` split (the read's absorbed projections), each slot's relative
        bias rows, and one weight for the projections that all take the slot's
        ``inputs``: ``q_in`` and, when the block is read, ``kv_in`` and ``block_gate``.
        Fusing them is exact -- the columns of a GEMM are independent.
        """
        weight = self.kv_b_proj.weight.float().view(
            self.num_heads, self.qk_nope_head_dim + self.v_head_dim, self.kv_lora_rank
        )
        self._kv_b_split = tuple(
            part.contiguous()
            for part in weight.split([self.qk_nope_head_dim, self.v_head_dim], dim=1)
        )
        if self.block_gated:
            # Slot k reads block keys 0..k, whose bias columns are k, k-1, ... 0.
            self._slot_rel_bias = [
                self.block_rel_bias[
                    :, slot - torch.arange(slot + 1, device=weight.device)
                ].contiguous()
                for slot in range(_MAX_BLOCK_SLOTS)
            ]
        fused = [self.q_in.weight]
        if self.block_keys and self.block_kv_in_embed:
            fused.append(self.kv_in.weight)
        if self.block_gated:
            fused.append(self.block_gate.weight)
        if len(fused) > 1:
            self._input_splits = [part.shape[0] for part in fused]
            self._input_weight = torch.cat(fused, dim=0).contiguous()

    def _project_inputs(self, inputs: torch.Tensor) -> list[torch.Tensor]:
        """``[q_in, kv_in, block_gate]`` of these inputs, as far as they are used."""
        if self._input_weight is None:
            projections = [self.q_in(inputs)[0]]
            if self.block_keys and self.block_kv_in_embed:
                projections.append(self.kv_in(inputs)[0])
            if self.block_gated:
                projections.append(self.block_gate(inputs)[0])
            return projections
        return list(
            torch.nn.functional.linear(inputs, self._input_weight).split(self._input_splits, -1)
        )

    def _kv_b(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self._kv_b_split is not None:
            return self._kv_b_split
        weight = self.kv_b_proj.weight.float().view(
            self.num_heads, self.qk_nope_head_dim + self.v_head_dim, self.kv_lora_rank
        )
        return weight.split([self.qk_nope_head_dim, self.v_head_dim], dim=1)

    def _rel_bias(self, slot: int, keys: int) -> torch.Tensor:
        if self._slot_rel_bias:
            return self._slot_rel_bias[slot][:, :keys]
        back = slot - torch.arange(keys, device=self.block_rel_bias.device)
        return self.block_rel_bias[:, back]

    def _block_latent(self, inputs, hidden_norm, positions, rotary_emb) -> torch.Tensor:
        latent, k_pe = self.kv_in(inputs if self.block_kv_in_embed else hidden_norm)[0].split(
            [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
        )
        dummy = k_pe.new_zeros(k_pe.shape[0], 1, self.qk_rope_head_dim)
        _, k_pe = _rope(rotary_emb, positions, dummy, k_pe)
        return torch.cat([self.kv_a_layernorm(latent.contiguous()), k_pe], dim=-1)

    def begin(
        self,
        context: torch.Tensor,
        valid: torch.Tensor,
        slot0_inputs,
        slot0_hidden_norm,
        slot0_positions,
        rotary_emb,
    ) -> dict:
        """A block's state: its context latents ``[B, K, kv_lora + rope]`` (RoPE'd as
        the target stored them), which of them are keys, whether a row has any, and the
        slots' latents so far (slot 0's, whose previous token is the anchor itself,
        as for slot 1).

        The slots' latents go into one fp32 buffer, so a slot writes its own row and
        reads a view of the block instead of stacking and casting the list again each
        time.
        """
        state = {
            "context": context.float(),
            "valid": valid,
            # Rows with no context key read nothing; the same for every slot.
            "alive": valid.any(dim=-1),
            "block": None,
            "slots": 0,
        }
        if self.block_keys:
            state["block"] = context.new_zeros(
                context.shape[0],
                _MAX_BLOCK_SLOTS,
                context.shape[2],
                dtype=torch.float32,
            )
            self._write_block(
                state,
                self._block_latent(slot0_inputs, slot0_hidden_norm, slot0_positions, rotary_emb),
            )
        return state

    def _write_block(self, state: dict, latent: torch.Tensor) -> None:
        state["block"][:, state["slots"]] = latent
        state["slots"] += 1

    def read(self, state: dict, inputs, hidden_norm, positions, slot: int, rotary_emb):
        rows = inputs.shape[0]
        projections = self._project_inputs(inputs)
        q = self.q_b_proj(self.q_a_layernorm(projections[0]))[0]
        q = q.view(rows, self.num_heads, self.qk_nope_head_dim + self.qk_rope_head_dim)
        q_nope, q_pe = q.split([self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        if self.block_keys:
            source = projections[1] if self.block_kv_in_embed else self.kv_in(hidden_norm)[0]
            latent, k_pe = source.split([self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
            q_pe, k_pe = _rope(rotary_emb, positions, q_pe, k_pe)
            self._write_block(
                state,
                torch.cat([self.kv_a_layernorm(latent.contiguous()), k_pe], dim=-1),
            )
        else:
            dummy = q_pe.new_zeros(rows, self.qk_rope_head_dim)
            q_pe, _ = _rope(rotary_emb, positions, q_pe, dummy)
        w_kc, w_vc = self._kv_b()
        query = torch.cat(
            [torch.einsum("bhd,hdm->bhm", q_nope.float(), w_kc), q_pe.float()], dim=-1
        )

        context, valid, alive = state["context"], state["valid"], state["alive"]
        block = None if state["block"] is None else state["block"][:, : state["slots"]]
        if self.block_keys and not self.block_gated:
            context = torch.cat([context, block], dim=1)
            valid = torch.cat([valid, valid.new_ones(block.shape[:2])], dim=1)
            alive = valid.any(dim=-1)
        logits = torch.einsum("bhm,bkm->bhk", query, context) * self.scaling
        logits = logits.masked_fill(~valid.unsqueeze(1), torch.finfo(logits.dtype).min)
        total = torch.logsumexp(logits, dim=-1, keepdim=True)
        if self.learnable_sink_param is not None:
            total = torch.logaddexp(total, self.learnable_sink_param.view(1, -1, 1))
        read = torch.einsum(
            "bhk,bkm->bhm", torch.exp(logits - total), context[..., : self.kv_lora_rank]
        )
        read = torch.where(alive[:, None, None], read, 0.0)
        if self.block_gated:
            block_logits = torch.einsum("bhm,bjm->bhj", query, block) * self.scaling
            block_logits = block_logits + self._rel_bias(slot, block.shape[1])
            block_total = torch.logaddexp(
                torch.logsumexp(block_logits, dim=-1, keepdim=True),
                self.block_sink.view(1, -1, 1),
            )
            block_read = torch.einsum(
                "bhj,bjm->bhm",
                torch.exp(block_logits - block_total),
                block[..., : self.kv_lora_rank],
            )
            gate = torch.tanh(projections[-1].float() + self.block_gate_bias[:, slot])
            read = read + block_read * gate.unsqueeze(-1)
            # The gated block read is always there, so every row has something to
            # project.
            out = torch.einsum("bhm,hdm->bhd", read, w_vc).to(inputs.dtype)
            return self.o_proj(out.reshape(rows, -1))[0]
        out = torch.einsum("bhm,hdm->bhd", read, w_vc).to(inputs.dtype)
        out = torch.where(alive[:, None, None], out, torch.zeros_like(out))
        return self.o_proj(out.reshape(rows, -1))[0]


class HY4DFly2HiddenCorrection(HYV4DFlyHiddenCorrection):
    """HYV4's hidden correction, with DFly2's attentive read added to its delta and
    its two input norms exposed, so that a slot computes them once for both.
    """

    def __init__(self, config, prefix: str, quant_config=None) -> None:
        super().__init__(config, prefix, quant_config)
        self.attention = (
            HY4AttentiveCorrection(config, f"{prefix}.attention")
            if config.attentive_correction
            else None
        )

    def normalized(self, hidden: torch.Tensor, previous_embed: torch.Tensor):
        hidden_norm = self.hidden_norm(hidden)
        return hidden_norm, torch.cat((hidden_norm, self.embed_norm(previous_embed)), -1)

    def correct(self, hidden, hidden_norm, inputs, attention_read=None) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(inputs)
        delta, _ = self.down_proj(self.act(gate_up))
        if attention_read is not None:
            delta = delta + attention_read
        return hidden + delta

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

"""Prepare DFlash model inputs for ordinary, packed and USP-sharded batches."""

from typing import List, Optional

import torch
import torch.distributed as dist

from angelspec.utils.logging import logger
from angelspec.utils.usp import slice_usp_sequence_shard


class DFlashBatchMixin:
    """Align the local context, anchors, teacher labels and MTP predecessor rows."""

    def _defer_batch_h2d(self) -> bool:
        return getattr(self.args, "attention_backend", None) == "usp" and bool(
            getattr(self.args, "usp_local_shard", False)
        )

    def _sequence_shard_after_leader_fetch(self) -> bool:
        return self._defer_batch_h2d() and bool(
            getattr(self.args, "sp_leader_mooncake_fetch", False)
        )

    def _sample_usp_anchors(
        self,
        input_ids: torch.Tensor,
        loss_mask: torch.Tensor,
        ctx_doc_ids: Optional[torch.Tensor],
        padded_seq_len: int,
        position_ids: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            pad = padded_seq_len - input_ids.shape[1]
            sample_loss_mask = (
                torch.nn.functional.pad(loss_mask, (0, pad), value=0) if pad > 0 else loss_mask
            )
            sample_doc_ids = (
                torch.nn.functional.pad(ctx_doc_ids, (0, pad), value=-1)
                if pad > 0 and ctx_doc_ids is not None
                else ctx_doc_ids
            )
            eligibility_kwargs = {}
            if self.dflash.uses_mrope:
                eligibility = self.dflash._mrope_anchor_mask(input_ids, position_ids)
                if pad > 0:
                    eligibility = torch.nn.functional.pad(eligibility, (0, pad), value=False)
                eligibility_kwargs["anchor_eligibility"] = eligibility
            anchors, keep_mask = self.dflash._sample_anchor_positions(
                padded_seq_len,
                sample_loss_mask,
                input_ids.device,
                ctx_doc_ids=sample_doc_ids,
                **eligibility_kwargs,
            )
            sp_src = dist.get_global_rank(self.sp_group, 0)
            packed_anchors = torch.where(keep_mask, anchors, -1)
            dist.broadcast(packed_anchors, src=sp_src, group=self.sp_group)
            keep_mask = packed_anchors >= 0
            anchors = packed_anchors.clamp_min(0)
            local_anchors = anchors[:, self._sp_rank() :: self._sp_size()]
        return anchors, keep_mask, local_anchors

    def _sp_size(self) -> int:
        return int(getattr(self.args, "sp_ulysses_size", 1))

    def _sp_rank(self) -> int:
        return dist.get_rank(self.sp_group) if self.sp_group is not None else 0

    def _teacher_label_shift(self) -> int:
        return int(getattr(getattr(self, "dflash", None), "_label_shift", 0))

    def _gather_teacher_rows(
        self,
        last_hidden_states: torch.Tensor,
        local_anchors: torch.Tensor,
        label_shift: int = 0,
    ) -> torch.Tensor:
        if last_hidden_states.dim() != 3:
            raise ValueError(
                "Expected last_hidden_states shape [B, S, D], "
                f"got {tuple(last_hidden_states.shape)}"
            )
        width = self.block_size + int(label_shift)
        offsets = torch.arange(
            width,
            device=last_hidden_states.device,
            dtype=torch.long,
        ).view(1, 1, -1)
        indices = (local_anchors.to(last_hidden_states.device).unsqueeze(-1) + offsets - 1).clamp(
            min=0,
            max=last_hidden_states.shape[1] - 1,
        )
        gather_idx = indices.unsqueeze(-1).expand(
            -1,
            -1,
            -1,
            last_hidden_states.shape[-1],
        )
        gathered = torch.gather(
            last_hidden_states.unsqueeze(1).expand(-1, local_anchors.shape[1], -1, -1),
            2,
            gather_idx,
        )
        return gathered.contiguous()

    def _gather_sharded_teacher_rows(
        self,
        local_last_hidden_states: torch.Tensor,
        global_anchors: torch.Tensor,
        padded_seq_len: int,
        label_shift: int = 0,
    ) -> torch.Tensor:
        if local_last_hidden_states.dim() != 3:
            raise ValueError(
                "Expected sharded last_hidden_states shape [B, S/SP, D], "
                f"got {tuple(local_last_hidden_states.shape)}"
            )
        sp_size = self._sp_size()
        sp_rank = self._sp_rank()
        batch_size, local_seq_len, hidden_size = local_last_hidden_states.shape
        if padded_seq_len != local_seq_len * sp_size:
            raise ValueError(
                f"Sharded teacher length mismatch: local={local_seq_len}, "
                f"sp_size={sp_size}, padded_global={padded_seq_len}"
            )
        if global_anchors.shape[1] % sp_size != 0:
            raise ValueError(
                f"Anchor count {global_anchors.shape[1]} must divide sp_size {sp_size}"
            )
        local_anchor_count = global_anchors.shape[1] // sp_size
        anchors_cpu = global_anchors.detach().cpu()
        width = self.block_size + int(label_shift)
        offsets = torch.arange(width, dtype=torch.long).view(1, 1, 1, -1)
        requests = torch.stack(
            [anchors_cpu[:, rank::sp_size] for rank in range(sp_size)],
            dim=0,
        )
        global_indices = (requests.unsqueeze(-1) + offsets - 1).clamp(
            min=0,
            max=padded_seq_len - 1,
        )
        owners = torch.div(global_indices, local_seq_len, rounding_mode="floor")
        local_indices = global_indices.remainder(local_seq_len)
        destination_ids = (
            torch.arange(sp_size, dtype=torch.long).view(sp_size, 1, 1, 1).expand_as(owners)
        )
        batch_ids = (
            torch.arange(batch_size, dtype=torch.long).view(1, batch_size, 1, 1).expand_as(owners)
        )

        send_mask = owners == sp_rank
        send_splits = (
            torch.bincount(destination_ids[send_mask], minlength=sp_size).to(torch.int64).tolist()
        )
        send_batch = batch_ids[send_mask].to(local_last_hidden_states.device)
        send_index = local_indices[send_mask].to(local_last_hidden_states.device)
        send_rows = local_last_hidden_states[send_batch, send_index].contiguous()

        local_owners = owners[sp_rank].reshape(-1)
        recv_splits = torch.bincount(local_owners, minlength=sp_size).to(torch.int64).tolist()
        recv_rows = torch.empty(
            sum(recv_splits),
            hidden_size,
            dtype=local_last_hidden_states.dtype,
            device=local_last_hidden_states.device,
        )
        dist.all_to_all_single(
            recv_rows,
            send_rows,
            output_split_sizes=recv_splits,
            input_split_sizes=send_splits,
            group=self.sp_group,
        )

        recv_positions = torch.cat(
            [
                torch.nonzero(local_owners == owner, as_tuple=False).flatten()
                for owner in range(sp_size)
            ]
        ).to(local_last_hidden_states.device)
        gathered = torch.empty(
            batch_size * local_anchor_count * width,
            hidden_size,
            dtype=local_last_hidden_states.dtype,
            device=local_last_hidden_states.device,
        )
        gathered[recv_positions] = recv_rows
        return gathered.view(
            batch_size,
            local_anchor_count,
            width,
            hidden_size,
        )

    def _log_usp_model_config(self, *, sp_size: int, sp_rank: int, causal_attn: bool) -> None:
        """Emit a one-line USP enablement summary (rank 0)."""
        if getattr(self.args, "attention_backend", None) != "usp":
            return
        if dist.get_rank() != 0:
            return
        anchors_local = self.num_anchors // max(sp_size, 1)
        logger.info(
            f"[USP] draft wrapper: sp_size={sp_size} sp_rank={sp_rank} "
            f"usp_local_shard={bool(getattr(self.args, 'usp_local_shard', False))} "
            f"micro_batch_size={int(getattr(self.args, 'micro_batch_size', 1))} "
            f"num_anchors={self.num_anchors} -> anchors/rank={anchors_local} "
            f"block_size={self.block_size} causal_attn={causal_attn} "
            f"(context shard S/{sp_size}, gather full ctx K/V in attention)"
        )

    def _split_hidden_states(
        self, hidden_states: torch.Tensor, last_hidden_states: Optional[torch.Tensor] = None
    ) -> List[torch.Tensor]:
        """Split concatenated hidden states [B, seq_len, num_layers*D] into per-layer list.

        The target model concatenates hidden states from `num_target_layers` layers
        along the last dimension. We split them back into a list of [B, seq_len, D] tensors.

        When the last requested target layer is the target's final layer, vllm
        captures it into ``last_hidden_states`` instead (same pre-norm residual
        stream, just a different transport), so the concatenation holds one layer
        less and that tensor becomes the final context layer.
        """
        num_concatenated = self.num_target_layers
        if self.final_layer_from_last_hidden:
            if last_hidden_states is None:
                raise ValueError(
                    "target_layer_ids requests the target's final layer, which arrives as "
                    "last_hidden_states, but the batch has none. Check that the engine "
                    "stores it (store_last_hidden_states) and that the collator kept it."
                )
            num_concatenated -= 1
        per_layer_dim = hidden_states.shape[-1] // num_concatenated
        layers = list(hidden_states.split(per_layer_dim, dim=-1))
        if self.final_layer_from_last_hidden:
            layers.append(last_hidden_states)
        return layers

    def _prepare_dflash_batch(self, batch: dict) -> dict:
        """Return model kwargs; consume the fetcher's one-shot shard marker."""
        device = torch.device("cuda")
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        hidden_states = batch["hidden_states"]
        usp = self._defer_batch_h2d()
        sp_size = self._sp_size()
        sp_rank = self._sp_rank()
        padded_seq_len = (
            ((input_ids.shape[1] + sp_size - 1) // sp_size) * sp_size
            if usp
            else input_ids.shape[1]
        )
        sequence_sharded = bool(batch.pop("_usp_sequence_sharded", False))
        if usp and not sequence_sharded:
            hidden_states = slice_usp_sequence_shard(
                hidden_states,
                sp_rank=sp_rank,
                sp_size=sp_size,
                padded_seq_len=padded_seq_len,
            )
        hidden_states = hidden_states.to(device, non_blocking=True)

        loss_mask = batch["loss_mask"]
        if loss_mask.dim() == 3:
            loss_mask = loss_mask.squeeze(-1)
        loss_mask = loss_mask.to(device, non_blocking=True)

        # Sequence packing (DFlashPackingCollator): doc ids + doc-local positions.
        # Absent under the legacy pad-to-longest collator, in which case forward
        # falls back to the single-document path.
        ctx_doc_ids = batch.get("ctx_doc_ids")
        if ctx_doc_ids is not None:
            if ctx_doc_ids.dim() == 3:
                ctx_doc_ids = ctx_doc_ids.squeeze(-1)
            ctx_doc_ids = ctx_doc_ids.to(device, non_blocking=True)
        base_position_ids = batch.get("base_position_ids")
        if base_position_ids is not None:
            if base_position_ids.dim() == 3:
                base_position_ids = base_position_ids.squeeze(-1)
            base_position_ids = base_position_ids.to(device, non_blocking=True)
        position_ids = batch.get("position_ids")
        if position_ids is not None:
            position_ids = position_ids.to(device, non_blocking=True)

        # Target final hidden states + norm — only needed for L1/KL/LK distillation
        # (None on the base CE path, in which case those loss terms are skipped).
        raw_last_hidden_states = batch.get("last_hidden_states")
        context_last_hidden_states = (
            raw_last_hidden_states if self.final_layer_from_last_hidden else None
        )
        if usp and context_last_hidden_states is not None and not sequence_sharded:
            context_last_hidden_states = slice_usp_sequence_shard(
                context_last_hidden_states,
                sp_rank=sp_rank,
                sp_size=sp_size,
                padded_seq_len=padded_seq_len,
            )
        if context_last_hidden_states is not None:
            context_last_hidden_states = context_last_hidden_states.to(device, non_blocking=True)

        injected_anchors = None
        injected_keep_mask = None
        teacher_hidden_at_labels = None
        fusion_prev_hidden = None
        last_hidden_states = None
        fusion_on = self._mtp_fusion_on()
        needs_teacher_hidden = (
            self._distill_enabled
            or self.l1_loss_alpha > 0
            or self.dflash._extra_distill_needed()
            or self._branch_opd_on()
            or (usp and fusion_on)
        )
        if needs_teacher_hidden and raw_last_hidden_states is not None:
            if usp:
                injected_anchors, injected_keep_mask, local_anchors = self._sample_usp_anchors(
                    input_ids,
                    loss_mask,
                    ctx_doc_ids,
                    padded_seq_len,
                    position_ids=position_ids,
                )
                label_shift = self._teacher_label_shift()
                if sequence_sharded:
                    local_teacher_hidden = (
                        context_last_hidden_states
                        if context_last_hidden_states is not None
                        else raw_last_hidden_states.to(device, non_blocking=True)
                    )
                    gathered_teacher = self._gather_sharded_teacher_rows(
                        local_teacher_hidden,
                        injected_anchors,
                        padded_seq_len,
                        label_shift=label_shift,
                    )
                else:
                    gathered_teacher = self._gather_teacher_rows(
                        raw_last_hidden_states,
                        local_anchors,
                        label_shift=label_shift,
                    )
                gathered_teacher = gathered_teacher.to(
                    device,
                    non_blocking=True,
                )
                # MTP always reads anchor - 1; only the teacher labels shift.
                fusion_prev_hidden = gathered_teacher[:, :, 0]
                teacher_hidden_at_labels = gathered_teacher[:, :, label_shift:]
            else:
                last_hidden_states = raw_last_hidden_states.to(device, non_blocking=True)
        if (
            fusion_on
            and not usp
            and last_hidden_states is None
            and raw_last_hidden_states is not None
        ):
            last_hidden_states = raw_last_hidden_states.to(device, non_blocking=True)
        target_norm = (
            getattr(self.target_lm_head, "norm", None)
            if needs_teacher_hidden or fusion_on
            else None
        )

        hidden_states_list = self._split_hidden_states(
            hidden_states,
            context_last_hidden_states,
        )
        del hidden_states

        return dict(
            input_ids=input_ids,
            hidden_states_list=hidden_states_list,
            loss_mask=loss_mask,
            lm_head_weight=self.target_lm_head_weight,
            last_hidden_states=last_hidden_states,
            teacher_hidden_at_labels=teacher_hidden_at_labels,
            fusion_prev_hidden=fusion_prev_hidden,
            target_norm=target_norm,
            ctx_doc_ids=ctx_doc_ids,
            base_position_ids=base_position_ids,
            position_ids=position_ids,
            injected_anchors=injected_anchors,
            injected_keep_mask=injected_keep_mask,
            context_pre_sharded=usp,
        )

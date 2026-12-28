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

"""DFlash training and evaluation metrics.

Position rates use token counts, candidate-set metrics use block counts,
and scalar components are rank means. Keep collective order stable across ranks.
"""

from typing import Optional, Tuple

import torch
import torch.distributed as dist

from angelspec.models.dflash_context import INDEX_METRIC_KEYS
from angelspec.utils.logging import logger


class DFlashMetricsMixin:
    """Aggregate step outputs without owning model or optimizer state."""

    # Per-component loss scalars surfaced from DFlashModel.forward's
    # ``loss_components`` dict; reduced to global means for logging (each key is
    # reduced only when present, so subclasses just extend this list). Subclasses
    # (DSpark) add e.g. "confidence_loss".
    _extra_loss_component_keys: list[str] = [
        "ce_loss",
        "kl_loss",
        "lk_loss",
        "l1_loss",
        "e2e_tv_loss",
        "e2e_accept_len",
        # Path selector; only emitted when the draft config enables it.
        "selector_loss",
        "selector_recall",
        "selector_acc",
        # MTP fusion (gates' RMS, injection vs the input it lands on); only with mtp_fusion.
        "mtp_fusion_gate",
        "mtp_fusion_ratio",
        # Attentive correction's output vs the hidden it lands on; only with
        # attentive_correction (and not at eval under dflash_acorr_eval_off).
        "acorr_out_ratio",
        # Each predicted slot's mean absolute block gate; only with
        # attentive_correction_block_mode "gated".
        *[f"acorr_gate_s{slot}" for slot in range(1, 16)],
        # With attentive_correction_block_kv_b "separate": how far the block read's own
        # kv_b has moved from the context read's, relative to the latter.
        "acorr_block_kv_b_drift",
        # The candidate-set size (index_union_size) is not here: it arrives as a sum/count
        # pair under "_index" and goes through _reduce_index_metrics, which weighs it by
        # block instead of averaging each rank's own mean.
        # Share of supervised positions whose label is among the k highest uncorrected
        # logits, the candidates the correction can reach; only with
        # enable_hidden_correction_topk.
        "hc_topk_recall",
        # Slots >= 2 split by whether the previous token tops the previous slot's
        # uncorrected logits: that share, and the accuracy on each side; only with
        # enable_hidden_correction_topk.
        "hc_prev_top1_rate",
        "hc_acc_prev_top1",
        "hc_acc_prev_other",
    ]
    # The components above that are eval metrics rather than loss terms, so named eval
    # sets report them as well.
    _named_eval_component_keys: tuple[str, ...] = (
        "hc_topk_recall",
        "hc_prev_top1_rate",
        "hc_acc_prev_top1",
        "hc_acc_prev_other",
        "acorr_out_ratio",
        *[f"acorr_gate_s{slot}" for slot in range(1, 16)],
    )

    def _reduce_position_metrics(
        self,
        all_step_metrics: list[dict],
        *,
        loss_key: str,
        acc_key: str,
        count_key: str,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        loss_sum_pp = torch.stack([m[loss_key] * m[count_key] for m in all_step_metrics]).sum(
            dim=0
        )
        correct_sum_pp = torch.stack([m[acc_key] * m[count_key] for m in all_step_metrics]).sum(
            dim=0
        )
        count_pp = torch.stack([m[count_key] for m in all_step_metrics]).sum(dim=0)

        grad_sync_mesh = getattr(self, "grad_sync_mesh", None)
        group = grad_sync_mesh.get_group() if grad_sync_mesh is not None else None
        reduce_kwargs = {"group": group} if group is not None else {}
        dist.all_reduce(loss_sum_pp, op=dist.ReduceOp.SUM, **reduce_kwargs)
        dist.all_reduce(correct_sum_pp, op=dist.ReduceOp.SUM, **reduce_kwargs)
        dist.all_reduce(count_pp, op=dist.ReduceOp.SUM, **reduce_kwargs)

        safe_count_pp = count_pp.clamp(min=1.0)
        avg_loss_pp = loss_sum_pp / safe_count_pp
        avg_acc_pp = correct_sum_pp / safe_count_pp
        return avg_loss_pp, avg_acc_pp, count_pp

    def _reduce_teacher_acc_pp(
        self, all_step_metrics: list[dict], *, count_key: str
    ) -> Optional[torch.Tensor]:
        """Count-weighted global mean of the teacher-argmax per-position accuracy.

        ``None`` when the model emitted no teacher logits (every distill term
        off). Presence is decided by config, not by data, so all ranks agree and
        the collective below stays symmetric.
        """
        return self._reduce_position_rate(
            all_step_metrics, key="teacher_acc_per_position", count_key=count_key
        )

    def _reduce_position_rate(
        self, all_step_metrics: list[dict], *, key: str, count_key: str
    ) -> Optional[torch.Tensor]:
        """Count-weighted global mean of the per-position rate ``key``; ``None`` when absent.

        Every forward emits ``key`` or none does (decided by config), so the
        collective stays symmetric across ranks.
        """
        vals = [m for m in all_step_metrics if key in m]
        if not vals:
            return None

        correct_sum_pp = torch.stack([m[key] * m[count_key] for m in vals]).sum(dim=0)
        count_pp = torch.stack([m[count_key] for m in vals]).sum(dim=0)

        group = self.grad_sync_mesh.get_group() if self.grad_sync_mesh is not None else None
        dist.all_reduce(correct_sum_pp, op=dist.ReduceOp.SUM, group=group)
        dist.all_reduce(count_pp, op=dist.ReduceOp.SUM, group=group)
        return correct_sum_pp / count_pp.clamp(min=1.0)

    @property
    def _first_pred_slot(self) -> int:
        return getattr(getattr(self, "dflash", None), "first_pred_slot", 1)

    @staticmethod
    def _simulated_acc_len(pred_acc_pp: torch.Tensor) -> float:
        """Expected consecutively-accepted draft tokens under per-position
        independence: acc_0 + acc_0*acc_1 + ... + prod(acc_0..acc_{B-2})."""
        cumulative = 1.0
        total = 0.0
        for i in range(pred_acc_pp.shape[0]):
            cumulative *= pred_acc_pp[i].item()
            total += cumulative
        return total

    def _reduce_loss_components(self, all_step_metrics: list[dict], prefix: str) -> dict:
        """Reduce extra scalar loss components into ``{prefix}{key}`` global means."""
        out: dict = {}
        for key in self._extra_loss_component_keys:
            vals = [m[key] for m in all_step_metrics if key in m]
            if not vals:
                continue
            value = torch.stack([v.float() for v in vals]).mean()
            if dist.is_initialized() and dist.get_world_size() > 1:
                grad_sync_mesh = getattr(self, "grad_sync_mesh", None)
                group = grad_sync_mesh.get_group() if grad_sync_mesh is not None else None
                reduce_kwargs = {"group": group} if group is not None else {}
                dist.all_reduce(value, op=dist.ReduceOp.SUM, **reduce_kwargs)
                value = value / dist.get_world_size(group)
            out[f"{prefix}{key}"] = value.item()
        return out

    def _reduce_index_metrics(self, all_step_metrics: list[dict], prefix: str) -> dict:
        """DP-reduce the candidate-set metrics' sum/count scalars into ``{prefix}{key}``.

        Weighted by blocks rather than averaged per rank: an eval set with fewer samples
        than ranks leaves ranks with nothing to report, and a plain mean folded their
        zeros in (codespan_64k, 32 samples over 64 ranks, read half its real size).
        Every rank hands over the same keys, so the collective stays symmetric; a metric
        this run does not produce comes back with count 0 and is left out.
        """
        dicts = [m["_index"] for m in all_step_metrics if m.get("_index")]
        if not dicts:
            return {}
        flat = torch.stack(
            [
                torch.stack([d[key][part] for d in dicts]).float().sum()
                for key in INDEX_METRIC_KEYS
                for part in (0, 1)
            ]
        )
        if dist.is_initialized() and dist.get_world_size() > 1:
            grad_sync_mesh = getattr(self, "grad_sync_mesh", None)
            group = grad_sync_mesh.get_group() if grad_sync_mesh is not None else None
            dist.all_reduce(
                flat, op=dist.ReduceOp.SUM, **({"group": group} if group is not None else {})
            )
        out = {}
        for i, key in enumerate(INDEX_METRIC_KEYS):
            total, count = flat[2 * i], flat[2 * i + 1]
            if float(count) > 0:
                out[f"{prefix}{key}"] = (total / count).item()
        return out

    def _compute_scalar_metrics(
        self,
        pred_loss_pp: torch.Tensor,
        pred_acc_pp: torch.Tensor,
        pred_count_pp: torch.Tensor,
    ) -> Tuple[float, float]:
        safe_total_count = pred_count_pp.sum().clamp(min=1.0)
        avg_acc = ((pred_acc_pp * pred_count_pp).sum() / safe_total_count).item()

        gamma = self.loss_decay_gamma
        if gamma is not None and gamma > 0:
            k = torch.arange(pred_loss_pp.shape[0], device=pred_loss_pp.device)
            weights = torch.exp(-k.float() / gamma)
        else:
            weights = torch.ones_like(pred_loss_pp)

        weighted_counts = pred_count_pp * weights
        safe_weighted_count = weighted_counts.sum().clamp(min=1.0)
        avg_loss = ((pred_loss_pp * weighted_counts).sum() / safe_weighted_count).item()
        return avg_loss, avg_acc

    def _aggregate_eval_metrics(self, all_step_metrics: list[dict]) -> dict:
        if not all_step_metrics:
            return {}

        avg_loss_pp, avg_acc_pp, count_pp = self._reduce_position_metrics(
            all_step_metrics,
            loss_key="loss_pp",
            acc_key="acc_pp",
            count_key="count_pp",
        )

        # Drop anchor slot (index 0) — see _aggregate_metrics for rationale.
        first = self._first_pred_slot
        pred_loss_pp = avg_loss_pp[first:]
        pred_acc_pp = avg_acc_pp[first:]
        pred_count_pp = count_pp[first:]

        simulated_acc_len = self._simulated_acc_len(pred_acc_pp)

        weighted_avg_loss, avg_acc = self._compute_scalar_metrics(
            pred_loss_pp, pred_acc_pp, pred_count_pp
        )

        metrics: dict = {
            "eval/avg_loss": weighted_avg_loss,
            "eval/avg_acc": avg_acc,
            "eval/simulated_acc_len": simulated_acc_len,
        }
        for i in range(pred_loss_pp.shape[0]):
            metrics[f"eval/ploss_{i}"] = pred_loss_pp[i].item()
            metrics[f"eval/acc_{i}"] = pred_acc_pp[i].item()

        tgt_acc_pp = self._reduce_teacher_acc_pp(all_step_metrics, count_key="count_pp")
        if tgt_acc_pp is not None:
            pred_tgt_acc_pp = tgt_acc_pp[first:]
            _, avg_acc_tgt = self._compute_scalar_metrics(
                pred_loss_pp, pred_tgt_acc_pp, pred_count_pp
            )
            metrics["eval/avg_acc_tgt"] = avg_acc_tgt
            metrics["eval/simulated_acc_len_tgt"] = self._simulated_acc_len(pred_tgt_acc_pp)
            for i in range(pred_tgt_acc_pp.shape[0]):
                metrics[f"eval/acc_tgt_{i}"] = pred_tgt_acc_pp[i].item()
        recall_pp = self._reduce_position_rate(
            all_step_metrics, key="hc_topk_recall_per_position", count_key="count_pp"
        )
        if recall_pp is not None:
            for i, value in enumerate(recall_pp[first:].tolist()):
                metrics[f"eval/hc_topk_recall_{i}"] = value
        for name in ("sample_accept", "argmax_accept"):
            accept_pp = self._reduce_position_rate(
                all_step_metrics, key=f"{name}_per_position", count_key="count_pp"
            )
            if accept_pp is not None:
                metrics[f"eval/{name}_len"] = self._simulated_acc_len(accept_pp[first:])
                for i, value in enumerate(accept_pp[first:].tolist()):
                    metrics[f"eval/{name}_{i}"] = value

        metrics.update(self._reduce_loss_components(all_step_metrics, "eval/"))
        metrics.update(self._reduce_index_metrics(all_step_metrics, "eval/"))
        metrics.update(self._reduce_attn_diag(all_step_metrics))
        metrics.update(self._reduce_hc_topk_diag(all_step_metrics))

        if dist.get_rank() == 0:
            tgt_note = (
                f", sim_acc_len_tgt={metrics['eval/simulated_acc_len_tgt']:.2f}"
                if "eval/simulated_acc_len_tgt" in metrics
                else ""
            )
            for name in ("sample_accept_len", "argmax_accept_len"):
                if f"eval/{name}" in metrics:
                    tgt_note += f", {name}={metrics[f'eval/{name}']:.2f}"
            logger.info(
                f"eval: loss={weighted_avg_loss:.4f}, acc={avg_acc:.4f}, "
                f"sim_acc_len={simulated_acc_len:.2f}{tgt_note}"
            )

        return metrics

    def _reduce_attn_diag(self, all_step_metrics: list[dict]) -> dict:
        """Sum the attention diagnostic's statistics over batches and ranks, then average them.

        Every eval forward emits the same keys while the diagnostic is on, so the
        collective stays symmetric across ranks.
        """
        keys = sorted({key for m in all_step_metrics for key in m if key.startswith("attn_diag/")})
        if not keys:
            return {}
        sums = torch.stack(
            [
                torch.stack([m[key].double() for m in all_step_metrics if key in m]).sum()
                for key in keys
            ]
        )
        grad_sync_mesh = getattr(self, "grad_sync_mesh", None)
        group = grad_sync_mesh.get_group() if grad_sync_mesh is not None else None
        dist.all_reduce(
            sums, op=dist.ReduceOp.SUM, **({"group": group} if group is not None else {})
        )
        from angelspec.models.dflash_attn_diag import summarize_attn_diag

        summary = summarize_attn_diag(dict(zip(keys, sums.tolist())))
        return {f"eval/{key}": value for key, value in summary.items()}

    def _reduce_hc_topk_diag(self, all_step_metrics: list[dict]) -> dict:
        """Average the top-K hidden-correction diagnostic per slot over batches and ranks.

        Every eval forward emits the same ``hc_topk/<metric>/s<slot>`` sums while the
        diagnostic is on, so the collective stays symmetric across ranks. ``all`` is
        the count-weighted mean over slots.
        """
        keys = sorted({key for m in all_step_metrics for key in m if key.startswith("hc_topk/")})
        if not keys:
            return {}
        sums = torch.stack(
            [
                torch.stack([m[key].double() for m in all_step_metrics if key in m]).sum()
                for key in keys
            ]
        )
        grad_sync_mesh = getattr(self, "grad_sync_mesh", None)
        group = grad_sync_mesh.get_group() if grad_sync_mesh is not None else None
        dist.all_reduce(
            sums, op=dist.ReduceOp.SUM, **({"group": group} if group is not None else {})
        )
        totals = dict(zip(keys, sums.tolist()))
        names = sorted({key.split("/")[1] for key in keys} - {"count"})
        slots = sorted({key.split("/")[2] for key in keys}, key=lambda s: int(s[1:]))
        out: dict = {}
        for name in names:
            value_sum = count_sum = 0.0
            for slot in slots:
                count = totals.get(f"hc_topk/count/{slot}", 0.0)
                value = totals.get(f"hc_topk/{name}/{slot}", 0.0)
                out[f"eval/hc_topk/{name}/{slot}"] = value / count if count > 0 else float("nan")
                value_sum += value
                count_sum += count
            out[f"eval/hc_topk/{name}/all"] = (
                value_sum / count_sum if count_sum > 0 else float("nan")
            )
        return out

    def _aggregate_named_eval_metrics(self, all_step_metrics: list[dict]) -> dict:
        dropped = set(self._extra_loss_component_keys) - set(self._named_eval_component_keys)
        metrics = [
            {key: value for key, value in item.items() if key not in dropped}
            for item in all_step_metrics
        ]
        return self._aggregate_eval_metrics(metrics)

    def _aggregate_metrics(
        self, all_step_metrics: list[dict], step: int, *, grad_norm: torch.Tensor = None
    ) -> dict:
        if not all_step_metrics:
            return {}

        avg_loss_pp, avg_acc_pp, count_pp = self._reduce_position_metrics(
            all_step_metrics,
            loss_key="loss_per_position",
            acc_key="acc_per_position",
            count_key="count_per_position",
        )

        # Skip index 0 (anchor slot, always zero); indices 1..B-1 are the
        # predicted tokens at 1..B-1 steps past the anchor. Re-index to 0..B-2
        # so the naming matches Eagle3 (acc_0 = first predicted token). Under
        # sample_from_anchor slot 0 is the first prediction and stays.
        first = self._first_pred_slot
        pred_loss_pp = avg_loss_pp[first:]
        pred_acc_pp = avg_acc_pp[first:]
        pred_count_pp = count_pp[first:]

        simulated_acc_len = self._simulated_acc_len(pred_acc_pp)

        avg_loss, avg_acc = self._compute_scalar_metrics(pred_loss_pp, pred_acc_pp, pred_count_pp)

        metrics = {
            "train/avg_loss": avg_loss,
            "train/avg_acc": avg_acc,
            "train/simulated_acc_len": simulated_acc_len,
            "train/grad_norm": grad_norm.item() if grad_norm is not None else 0.0,
            "train/global_step": self.global_step,
            "train/lr": self.optimizer.get_learning_rate(),
            "train/step": step,
        }
        moe_scale, router_scale = getattr(self, "_moe_lr_scales", (1.0, 1.0))
        if moe_scale != 1.0:
            metrics["train/lr_moe"] = self.optimizer.get_learning_rate(moe_scale)
        if router_scale != moe_scale:
            metrics["train/lr_moe_router"] = self.optimizer.get_learning_rate(router_scale)
        metrics.update(getattr(self, "_moe_aux_metrics", {}))

        for i in range(pred_loss_pp.shape[0]):
            metrics[f"train/ploss_{i}"] = pred_loss_pp[i].item()
            metrics[f"train/acc_{i}"] = pred_acc_pp[i].item()

        # ``*_tgt`` = scored against the target's argmax (the greedy serving
        # accept test) rather than the corpus token; the unsuffixed keys above
        # keep their historical ground-truth meaning.
        tgt_acc_pp = self._reduce_teacher_acc_pp(all_step_metrics, count_key="count_per_position")
        if tgt_acc_pp is not None:
            pred_tgt_acc_pp = tgt_acc_pp[first:]
            _, avg_acc_tgt = self._compute_scalar_metrics(
                pred_loss_pp, pred_tgt_acc_pp, pred_count_pp
            )
            metrics["train/avg_acc_tgt"] = avg_acc_tgt
            metrics["train/simulated_acc_len_tgt"] = self._simulated_acc_len(pred_tgt_acc_pp)
            for i in range(pred_tgt_acc_pp.shape[0]):
                metrics[f"train/acc_tgt_{i}"] = pred_tgt_acc_pp[i].item()
        recall_pp = self._reduce_position_rate(
            all_step_metrics, key="hc_topk_recall_per_position", count_key="count_per_position"
        )
        if recall_pp is not None:
            for i, value in enumerate(recall_pp[first:].tolist()):
                metrics[f"train/hc_topk_recall_{i}"] = value

        metrics.update(self._reduce_loss_components(all_step_metrics, "train/"))
        metrics.update(self._reduce_index_metrics(all_step_metrics, "train/"))

        # Sub-timing breakdown (forward vs backward)
        fwd_ms = sum(
            m["_fwd_events"][0].elapsed_time(m["_fwd_events"][1])
            for m in all_step_metrics
            if "_fwd_events" in m
        )
        bwd_ms = sum(
            m["_bwd_events"][0].elapsed_time(m["_bwd_events"][1])
            for m in all_step_metrics
            if "_bwd_events" in m
        )
        metrics["perf/forward_time"] = fwd_ms / 1000.0
        metrics["perf/backward_time"] = bwd_ms / 1000.0
        if self._branch_opd_on():
            names = (
                "rpc_seconds",
                "warm_seconds",
                "prepare_time",
                "generate_time",
                "capture_time",
                "cached_tokens",
                "computed_tokens",
                "branches",
            )
            local = torch.tensor(
                [sum(m.get("_opd_verify", {}).get(k, 0) for m in all_step_metrics) for k in names]
                + [fwd_ms / 1000.0, bwd_ms / 1000.0],
                device="cuda",
                dtype=torch.float64,
            )
            total, maximum = local.clone(), local.clone()
            dist.all_reduce(total, op=dist.ReduceOp.SUM)
            dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
            for i, key in enumerate((*names, "forward_phase_s", "backward_phase_s")):
                metrics[f"opd_timing/{key}_mean"] = float(total[i] / dist.get_world_size())
                metrics[f"opd_timing/{key}_max"] = float(maximum[i])
            if dist.get_rank() == 0:
                logger.info(
                    "OPD_TIMING step=%s %s",
                    step + 1,
                    {k: v for k, v in metrics.items() if k.startswith("opd_timing/")},
                )

        # CUDA memory snapshot for USP A/B (allocated / reserved / peak since last reset).
        if torch.cuda.is_available():
            device = torch.cuda.current_device()
            metrics["perf/mem_allocated_gb"] = torch.cuda.memory_allocated(device) / (1024**3)
            metrics["perf/mem_reserved_gb"] = torch.cuda.memory_reserved(device) / (1024**3)
            metrics["perf/mem_peak_gb"] = torch.cuda.max_memory_allocated(device) / (1024**3)

        if dist.get_rank() == 0 and (step % 5 == 0 or step <= 5):
            mem_suffix = ""
            if "perf/mem_allocated_gb" in metrics:
                mem_suffix = (
                    f" mem_alloc={metrics['perf/mem_allocated_gb']:.2f}GiB"
                    f" mem_rsv={metrics['perf/mem_reserved_gb']:.2f}GiB"
                    f" mem_peak={metrics['perf/mem_peak_gb']:.2f}GiB"
                )
            usp_tag = " USP" if getattr(self.args, "attention_backend", None) == "usp" else ""
            logger.info(
                f"COMPUTE_BREAKDOWN step={step}:{usp_tag} "
                f"forward={fwd_ms:.1f}ms backward={bwd_ms:.1f}ms{mem_suffix}"
            )

        # Layer-gate read-out (gated_sum selection run only; all-rank collective).
        metrics.update(self._gate_metrics())

        # OPD metrics use global branch counts across ranks and micro-batches.
        opd_metrics = self._reduce_opd_metrics(all_step_metrics)
        metrics.update(opd_metrics)
        if opd_metrics and dist.get_rank() == 0:
            logger.info("OPD step=%d: %s", step, self._format_opd_metrics(opd_metrics))

        if dist.get_rank() == 0:
            logger.debug(f"step {step}: {metrics}")

        return metrics

    def _gate_metrics(self) -> dict:
        """Layer-gate read-out + early-stop signals for the gated_sum selection run.

        No-op unless the draft model is a ``DFlashGatedDraftModel``. ``gate_weights``
        gathers a sharded DTensor via a collective, so this MUST run on all ranks;
        it returns metrics only on rank 0 (empty elsewhere). Called once per
        optimizer step from ``_aggregate_metrics`` (already an all-rank collective).
        """
        dm = getattr(self, "draft_model", None)
        if dm is None or not hasattr(dm, "gate_weights"):
            return {}

        w = dm.gate_weights()  # [T] CPU — collective (full_tensor) on ALL ranks
        if dist.get_rank() != 0:
            return {}

        layer_ids = list(getattr(dm, "target_layer_ids", None) or range(w.numel()))
        # 16 gate curves keyed by REAL target-layer id (not candidate index).
        metrics = {f"layer_gate/w_{layer_ids[i]}": w[i].item() for i in range(w.numel())}

        # Rolling-window top-5 stability: pairwise Jaccard mean + backbone size.
        k = min(5, w.numel())
        topk_ids = frozenset(layer_ids[j] for j in torch.topk(w, k).indices.tolist())
        self._gate_topk_window.append(topk_ids)
        sets = list(self._gate_topk_window)
        if len(sets) >= 2:
            pair_j = [len(a & b) / len(a | b) for i, a in enumerate(sets) for b in sets[i + 1 :]]
            metrics["layer_gate/topk_jaccard"] = sum(pair_j) / len(pair_j)
        else:
            metrics["layer_gate/topk_jaccard"] = 1.0
        metrics["layer_gate/backbone_size"] = float(len(set.intersection(*map(set, sets))))
        return metrics

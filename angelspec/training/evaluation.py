"""Evaluation queue, CPU cache lifecycle and deterministic named evaluation."""

import gc
import itertools
import os
import random
from typing import Optional

import numpy as np
import torch
import torch.distributed as dist

from angelspec.config.eval_config import eval_max_seq_length
from angelspec.config.mooncake_config import MooncakeConfig
from angelspec.data.utils import DataCollatorWithPadding
from angelspec.training.data_fetcher import MooncakeDataFetcher
from angelspec.utils.logging import logger


class EvalCacheMixin:
    """Cache evaluation samples on the trainer and coordinate asynchronous saves."""

    def set_eval_queue(
        self,
        queue,
        mooncake_config: Optional[MooncakeConfig] = None,
        per_dp_rank_batch_size: int = 1,
    ) -> None:
        usp_enabled = getattr(self.args, "attention_backend", None) == "usp"
        usp_sharded_data = usp_enabled and not getattr(self.args, "usp_local_shard", False)
        sp_leader_mooncake_fetch = bool(getattr(self.args, "sp_leader_mooncake_fetch", False))
        sp_rank = dist.get_rank(self.sp_group) if self.sp_group is not None else 0
        needs_mooncake_client = not sp_leader_mooncake_fetch or sp_rank == 0
        if needs_mooncake_client and mooncake_config is not None and self.mooncake_store is None:
            self.init_mooncake_store(mooncake_config)

        sequence_shard_after_leader_fetch = self._sequence_shard_after_leader_fetch()
        collator = DataCollatorWithPadding(
            usp_enabled=usp_sharded_data,
            usp_sequence_sharded=sequence_shard_after_leader_fetch,
            sp_size=int(getattr(self.args, "sp_ulysses_size", 1)),
        )
        eval_device = "cpu" if self._defer_batch_h2d() else torch.cuda.current_device()

        self._eval_data_fetcher = MooncakeDataFetcher(
            queue=queue,
            position_recipe=self._position_recipe(),
            mooncake_store=self.mooncake_store,
            collator=collator,
            device=eval_device,
            batch_size=per_dp_rank_batch_size,
            assistant_header_ids=self.assistant_header_ids,
            end_token_ids=self.end_token_ids,
            dynamic_loss_mask=self.dynamic_loss_mask,
            last_turn_loss_only=self.last_turn_loss_only,
            skip_after_header=self.skip_after_header,
            min_loss_tokens=getattr(self.args, "min_loss_tokens", 0),
            usp_enabled=usp_sharded_data,
            ttt_length=getattr(self.args, "ttt_length", 1),
            max_seq_length=eval_max_seq_length(self.args),
            usp_local_shard=getattr(self.args, "usp_local_shard", False),
            sp_leader_mooncake_fetch=sp_leader_mooncake_fetch,
            sequence_shard_after_leader_fetch=sequence_shard_after_leader_fetch,
        )
        self._eval_collator = collator
        self._eval_cache: list[dict] = []
        logger.info(
            f"[Rank {self.dp_rank}] Eval data fetcher initialized with batch_size={per_dp_rank_batch_size}"
        )

    def cache_eval_samples(self, count: int) -> int:
        usp_local_shard = bool(getattr(self.args, "usp_local_shard", False))
        eval_delete_keys: list[tuple] = []
        for sample in itertools.islice(self._eval_data_fetcher.iter_raw_samples(), count):
            if usp_local_shard:
                delete_key = sample.pop("_mooncake_delete_key", None)
                if delete_key is not None:
                    eval_delete_keys.append(delete_key)
            cpu_sample = {
                k: (
                    v.detach().cpu().clone()
                    if isinstance(v, torch.Tensor) and v.device.type == "cpu"
                    else v.detach().cpu() if isinstance(v, torch.Tensor) else v
                )
                for k, v in sample.items()
            }
            self._eval_cache.append(cpu_sample)
        # Eval fans the same key to all SP ranks too; delete once after every peer
        # has cached. Runs on the main thread (no prefetch), so a barrier is safe.
        if usp_local_shard and self.sp_group is not None:
            dist.barrier(group=self.sp_group)
            if dist.get_rank(self.sp_group) == 0:
                self._flush_mooncake_deletes(eval_delete_keys)
        return len(self._eval_cache)

    def save_eval_cache(self, cache_dir: str) -> None:
        if not getattr(self, "_eval_cache", None):
            return
        self._wait_for_eval_cache_save()

        cache_snapshot = list(self._eval_cache)
        sample_count = len(cache_snapshot)
        recipe = self._position_recipe()
        if recipe is not None:
            cache_snapshot = {"position_recipe": recipe.identity, "samples": cache_snapshot}
        rank = self.cache_rank

        def _save() -> None:
            os.makedirs(cache_dir, exist_ok=True)
            path = os.path.join(cache_dir, f"eval_rank_{rank}.pt")
            tmp_path = path + ".tmp"
            torch.save(cache_snapshot, tmp_path)
            os.replace(tmp_path, path)
            logger.info(f"[Rank {rank}] Saved {sample_count} eval batches to {path}")

        self._eval_cache_save_future = self._io_executor.submit(_save)

    def _wait_for_eval_cache_save(self) -> None:
        fut = self._eval_cache_save_future
        if fut is not None:
            fut.result()
            self._eval_cache_save_future = None

    def load_eval_cache(self, cache_dir: str) -> int:
        # Safe guard to wait for eval cache save to complete.
        self._wait_for_eval_cache_save()
        path = os.path.join(cache_dir, f"eval_rank_{self.cache_rank}.pt")
        if not os.path.exists(path):
            return 0
        try:
            payload = torch.load(path, weights_only=False, mmap=True)
            recipe = self._position_recipe()
            if recipe is not None:
                if (
                    not isinstance(payload, dict)
                    or payload.get("position_recipe") != recipe.identity
                ):
                    self._eval_cache = []
                    return 0
                self._eval_cache = payload["samples"]
                from angelspec.data.positions import (
                    POSITION_RECIPE_KEY,
                    prepare_sample_positions,
                )

                for sample in self._eval_cache:
                    if sample.get(POSITION_RECIPE_KEY) != recipe.identity:
                        self._eval_cache = []
                        return 0
                    prepare_sample_positions(sample, recipe)
            elif isinstance(payload, list):
                self._eval_cache = payload
            else:
                self._eval_cache = []
                return 0
        except Exception as e:
            self._eval_cache = []
            logger.warning(f"[Rank {self.dp_rank}] Corrupt eval cache at {path}, ignoring: {e}")
            return 0
        logger.info(
            f"[Rank {self.dp_rank}] Loaded {len(self._eval_cache)} eval batches from {path}"
        )
        return len(self._eval_cache)

    def clear_eval_cache(self) -> int:
        """Drop any loaded eval-cache shard so regeneration starts from empty.

        A partial cross-run cache (some ranks have a shard, others don't) would
        otherwise be appended to during regeneration, giving ragged per-rank
        batch counts -> desynced FSDP all-gathers -> NCCL deadlock.

        Also used after on-demand eval to release the CPU tensors that hold
        hidden states, rather than pinning them for the rest of training.
        """
        self._wait_for_eval_cache_save()
        cache = getattr(self, "_eval_cache", None)
        if cache:
            for sample in cache:
                if isinstance(sample, dict):
                    sample.clear()
            cache.clear()
        self._eval_cache = []
        gc.collect()
        return 0

    def eval_named_from_cache(self, seed: int = 42) -> dict:
        return evaluate_named_cache(self, seed)

    def _aggregate_named_eval_metrics(self, metrics: list[dict]) -> dict:
        return self._aggregate_eval_metrics(metrics)


def evaluate_named_cache(trainer, seed):
    cache = getattr(trainer, "_eval_cache", None) or []
    mesh = getattr(trainer, "grad_sync_mesh", None)
    group = mesh.get_group() if mesh is not None else None
    device = (
        torch.device("cuda", torch.cuda.current_device())
        if torch.cuda.is_available()
        else torch.device("cpu")
    )
    if dist.is_initialized():
        limits = torch.tensor([len(cache), -len(cache)], device=device, dtype=torch.int64)
        dist.all_reduce(limits, op=dist.ReduceOp.MIN, group=group)
        low, negative_high = limits.cpu().tolist()
        if low != -negative_high:
            raise RuntimeError(
                "Named eval cache lengths differ across ranks; regenerate the cache"
            )
    if not cache:
        return {}
    batch_size = (
        getattr(trainer.args, "eval_micro_batch_size", None) or trainer.args.micro_batch_size
    )
    if batch_size < 1:
        raise ValueError("eval_micro_batch_size must be positive")
    if getattr(trainer._eval_collator, "usp_sequence_sharded", False):
        batch_size = 1
    modes = [(module, module.training) for module in trainer.model.modules()]
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    devices = [device.index] if device.type == "cuda" else []
    try:
        with torch.random.fork_rng(devices=devices), torch.no_grad():
            random.seed(seed)
            np.random.seed(seed % (2**32))
            torch.random.default_generator.manual_seed(seed)
            if devices:
                torch.cuda.manual_seed(seed)
            trainer.model.eval()
            metrics = []
            for start in range(0, len(cache), batch_size):
                batch = trainer._eval_collator(cache[start : start + batch_size])
                if not trainer._defer_batch_h2d():
                    batch = {
                        key: value.to(device) if isinstance(value, torch.Tensor) else value
                        for key, value in batch.items()
                    }
                metrics.append(trainer.eval_forward(batch))
            return trainer._aggregate_named_eval_metrics(metrics)
    finally:
        for module, training in modes:
            module.training = training
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)

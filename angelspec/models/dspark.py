from typing import Optional

from angelspec.models.dflash import DFlashModel
from angelspec.models.heads.dspark import DSparkLogitsMixin
from angelspec.models.ops.loss.dspark import DSparkLossMixin


class DSparkModel(DSparkLogitsMixin, DSparkLossMixin, DFlashModel):
    """DSpark training wrapper (DFlash backbone + Markov / confidence heads)."""

    def __init__(
        self,
        draft_model,
        block_size: int = 7,
        num_anchors: int = 512,
        loss_decay_gamma: float = 7.0,
        loss_objective: str = "decay",
        dpace_alpha: float = 0.5,
        ce_loss_alpha: float = 0.1,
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
        fp32_lm_head: bool = True,
        gate_entropy_weight: float = 0.0,
        confidence_head_alpha: float = 1.0,
        confidence_detach: bool = False,
        causal_attn: bool = False,
        loss_checkpoint_chunks: bool = False,
        sp_size: int = 1,
        sp_rank: int = 0,
        sp_group=None,
    ):
        # Forward the full DFlash loss config to the parent; ``confidence`` is
        # DSpark's only extra term (added in ``_compute_extra_loss``).
        super().__init__(
            draft_model=draft_model,
            block_size=block_size,
            num_anchors=num_anchors,
            loss_decay_gamma=loss_decay_gamma,
            fp32_lm_head=fp32_lm_head,
            gate_entropy_weight=gate_entropy_weight,
            loss_objective=loss_objective,
            dpace_alpha=dpace_alpha,
            ce_loss_alpha=ce_loss_alpha,
            l1_loss_alpha=l1_loss_alpha,
            kl_loss_weight=kl_loss_weight,
            kl_topk=kl_topk,
            lk_loss_weight=lk_loss_weight,
            lk_loss_type=lk_loss_type,
            lk_eta=lk_eta,
            e2e_tv_loss_weight=e2e_tv_loss_weight,
            e2e_tv_vocab_chunk=e2e_tv_vocab_chunk,
            path_selector_loss_alpha=path_selector_loss_alpha,
            path_selector_teacher_labels=path_selector_teacher_labels,
            path_selector_objective_weighting=path_selector_objective_weighting,
            causal_attn=causal_attn,
            loss_checkpoint_chunks=loss_checkpoint_chunks,
            sp_size=sp_size,
            sp_rank=sp_rank,
            sp_group=sp_group,
        )
        self.confidence_head_alpha = float(confidence_head_alpha)
        # Stops the confidence BCE at the head, so the drafter trains on the DFlash
        # loss alone.
        self.confidence_detach = bool(confidence_detach)
        # Reuse these features in the confidence loss.
        self._dspark_hidden_4d = None
        self._dspark_lc_low_4d = None

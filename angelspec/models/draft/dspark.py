"""DSpark draft model: DFlash backbone + EAGLE-style Markov and confidence heads.

Shares DFlash's block-diffusion drafter and adds two heads:

  - Markov head: low-rank learned bigram logit bias on the (teacher-forced)
    previous token; refines the per-token distribution without touching the
    backbone.
  - Confidence head (AcceptRatePredictor): predicts per-position acceptance
    probability, trained against the empirical accept rate (used at inference
    for adaptive block length).
"""

from angelspec.models.draft.dflash import DFlashConfig, DFlashDraftModel
from angelspec.models.heads.dspark import (
    AcceptRatePredictor,
    DSparkHeadsMixin,
    VanillaMarkov,
    build_markov_head,
)

__all__ = [
    "DSparkConfig",
    "DSparkDraftModel",
    "dspark_training_key",
    "DSparkHeadsMixin",
    "AcceptRatePredictor",
    "VanillaMarkov",
    "build_markov_head",
]


class DSparkConfig(DFlashConfig):
    """Config for the DSpark draft model. Extends :class:`DFlashConfig`."""

    model_type = "dspark"

    def __init__(
        self,
        markov_rank: int = 256,
        markov_head_type: str = "vanilla",
        enable_confidence_head: bool = True,
        confidence_head_with_markov: bool = True,
        confidence_on_prenorm_hidden: bool = False,
        confidence_head_with_lc: bool = False,
        **kwargs,
    ):
        kwargs.setdefault("model_arch", "dspark")
        super().__init__(**kwargs)
        self.markov_rank = markov_rank
        self.markov_head_type = markov_head_type
        self.enable_confidence_head = enable_confidence_head
        self.confidence_head_with_markov = confidence_head_with_markov
        self.confidence_on_prenorm_hidden = confidence_on_prenorm_hidden
        self.confidence_head_with_lc = bool(confidence_head_with_lc)

    def offline_family(self) -> str:
        if self.model_arch not in ("dspark", "dflash"):
            raise ValueError("DSparkConfig requires model_arch dspark or dflash")
        return "dspark"


def dspark_training_key(args, name: str) -> str:
    """The training key DSpark reads for ``name``: ``dspark_<name>``, or ``dflash_<name>`` when unset."""
    key = f"dspark_{name}"
    return key if getattr(args, key, None) is not None else f"dflash_{name}"


class DSparkDraftModel(DSparkHeadsMixin, DFlashDraftModel):
    """DFlash with both Markov and confidence heads enabled by default."""

    config_class = DSparkConfig

"""DFly2: DFlash context and decoder with the DSpark prediction heads.

DFly2 keeps its own architecture name and defaults while using the DSpark
training and export contract. Unlike DFly it does not fuse stacked features.
"""

from angelspec.models.draft.dflash import DFlashDraftModel
from angelspec.models.draft.dspark import DSparkConfig
from angelspec.models.heads.dspark import DSparkHeadsMixin


class DFly2Config(DSparkConfig):
    """Use the DSpark trainer but preserve DFly2's model class and head defaults."""

    model_type = "dfly2"
    _trainer_family = DSparkConfig

    # transformers makes a config subclass without its own __init__ a dataclass whose
    # generated __init__ never runs DSparkConfig's.
    def __init__(self, markov_rank: int = 0, confidence_head_with_markov: bool = False, **kwargs):
        super().__init__(
            markov_rank=markov_rank,
            confidence_head_with_markov=confidence_head_with_markov,
            **kwargs,
        )


class DFly2DraftModel(DSparkHeadsMixin, DFlashDraftModel):
    """Shared DFlash backbone, confidence prediction and opt-in Markov bias."""

    config_class = DFly2Config

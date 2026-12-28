"""DFlash trainer variants: DFly context fusion and DSpark/DFly2 heads.

All share the base trainer's weight loading, FSDP and step logic. DFly uses
the DFlash options; DSpark overrides only explicitly set ``dspark_*`` options.
"""

from argparse import Namespace

from angelspec.models.draft.auto import AutoDraftModel
from angelspec.models.draft.dfly import DFlyConfig
from angelspec.models.draft.dspark import DSparkConfig
from angelspec.models.dspark import DSparkModel
from angelspec.training.dflash_trainer import DFlashTrainer


class DFlyTrainer(DFlashTrainer):
    """DFly-specific trainer (DFlash backbone + DFlare fusion residual)."""

    def _build_draft_model(self, config):
        model_cls = AutoDraftModel.resolve_model_class(config, family=DFlyConfig)
        model = model_cls(config)
        model.configure_context(
            chunk_size=getattr(self.args, "dfly_context_chunk_size", 0),
            checkpoint=getattr(self.args, "dfly_context_checkpoint", False),
        )
        return model

    def _build_training_wrapper(self, draft_model):
        from angelspec.models.dfly import DFlyModel

        return DFlyModel(draft_model=draft_model, **self._common_wrapper_kwargs())


class DSparkTrainer(DFlashTrainer):
    """DSpark-specific trainer (DFlash backbone + EAGLE-style heads)."""

    # DSpark reuses the unified DFlash loss (ce/kl/lk/l1 via loss_components) and
    # adds the confidence-head term.
    _extra_loss_component_keys = [
        "ce_loss",
        "kl_loss",
        "lk_loss",
        "l1_loss",
        "e2e_tv_loss",
        "confidence_loss",
        "confidence_mae",
        # Path selector; only emitted when the draft config enables it.
        "selector_loss",
        "selector_recall",
        "selector_acc",
    ]

    def __init__(self, args: Namespace):
        super().__init__(args)
        # A dspark_* knob that is set overrides the dflash_* value the parent read;
        # unset (None), the run keeps the DFlash one.
        for attr in (
            "num_anchors",
            "num_target_layers",
            "loss_decay_gamma",
            "ce_loss_alpha",
            "l1_loss_alpha",
        ):
            value = getattr(args, f"dspark_{attr}", None)
            if value is not None:
                setattr(self, attr, value)
        self.confidence_head_alpha = getattr(args, "dspark_confidence_head_alpha", 1.0)
        self.confidence_detach = bool(getattr(args, "dspark_confidence_detach", False))

    def init_model(
        self,
        draft_model_config,
        target_model_path: str,
        mooncake_config=None,
    ) -> int:
        # The parent parses str/dict as a plain DFlashConfig; resolve DSparkConfig
        # here so the head flags are typed config fields.
        if isinstance(draft_model_config, str):
            draft_model_config = DSparkConfig.from_pretrained(draft_model_config)
        elif isinstance(draft_model_config, dict):
            draft_model_config = DSparkConfig(**draft_model_config)
        elif not isinstance(draft_model_config, DSparkConfig):
            raise TypeError(
                f"Unsupported draft_model_config type: {type(draft_model_config).__name__}. "
                f"Expected str, dict, or DSparkConfig."
            )
        return super().init_model(draft_model_config, target_model_path, mooncake_config)

    def _build_draft_model(self, config):
        model_cls = AutoDraftModel.resolve_model_class(config, family=DSparkConfig)
        return model_cls(config)

    def _build_training_wrapper(self, draft_model):
        return DSparkModel(
            draft_model=draft_model,
            **self._common_wrapper_kwargs(),
            confidence_head_alpha=self.confidence_head_alpha,
            confidence_detach=self.confidence_detach,
        )

"""Prediction heads and their training-time projections.

``dflash`` and ``dspark`` provide wrapper hooks. The drafter owns all trainable
layers from ``serial``, ``attentive_correction``, ``path_selector`` and ``dspark``.
Import submodules directly so optional attention backends stay lazy.
"""

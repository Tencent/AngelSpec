"""Model-specific implementations for the draft architectures.

The DFlash family resolves attention builders through ``draft.attention_registry``.
Keep this package free of eager imports: a GQA drafter does not need the MLA
implementations. Eagle3's Llama and DeepSeek variants are selected by ``draft.auto``.
"""

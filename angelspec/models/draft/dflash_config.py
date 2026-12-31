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

"""DFlash-family configuration, validation and per-layer layout helpers.

Keep the flat Hugging Face constructor and serialized keys stable. Validation
here depends only on config fields; target files and distributed layout are
checked at training startup.
"""

import math
from typing import List, Optional, Union

from transformers import PretrainedConfig

from angelspec.models.draft.attention_registry import draft_attention_types
from angelspec.models.ops.attention.dsa_kernels import dsa_kernel_names, is_dsa_kernel
from angelspec.models.ops.mrope import validate_mrope_parameters

#: Decoder-layer bodies. Orthogonal to the context wiring (which is what
#: distinguishes DFlash / DFlare / DFly), so a new body can be added here without
#: touching the context wiring. ``"dflash"`` is the dense SwiGLU layer.
LAYER_ARCHES = ("dflash",)
DRAFT_MLP_TYPES = ("dense", "moe")
INDEXER_TYPES = ("full", "shared")
#: dsv41_mla/glm53_mla can skip the TileLang kernel: "grouped" per list, or a flex block mask.
DSA_BACKENDS = ("auto", "torch", "tilelang", "grouped", "flex_attention")
KERNEL_FREE_DSA_BACKENDS = ("grouped", "flex_attention")
KERNEL_FREE_DSA_TYPES = ("dsv41_mla", "glm53_mla")
#: Attention types whose context is an MLA latent in the target's own space:
#: target_kv_layers hands them the target's latents, target_attn_init_layers copies the
#: target's attention into them, and dsa_backend "tilelang" runs them on the sparse-MLA
#: kernel, with these RoPE widths next to the 512-wide latent (inside it for dsv41_mla).
TARGET_MLA_ROPE_DIMS = {"mla": 64, "glm53_mla": 0, "dsv41_mla": 64}
_TARGET_MLA_TYPES = " or ".join(repr(name) for name in TARGET_MLA_ROPE_DIMS)
#: Only these model types have the target-context and initialization contract.
DFLASH_BACKBONE_MODEL_TYPES = ("dflash", "dspark", "dfly2")
MTP_FUSION_MODES = ("slot0", "slot1", "broadcast", "fuse012")
MTP_FUSION_INITS = ("target", "random")


def build_target_layer_ids(num_target_layers: int, num_hidden_layers: int) -> List[int]:
    """Compute uniformly spaced layer IDs from the target model.

    Uses evenly-spaced layer IDs:
      start = 1, end = num_hidden_layers - 3, span = end - start
      For num_target_layers=5 and num_hidden_layers=36:
        start=1, end=33, span=32
        → [1, 9, 17, 25, 33]

    Note: num_target_layers here is the number of layers
    to capture. num_hidden_layers is the
    total number of target model decoder layers.
    """
    if num_target_layers == 1:
        return [num_hidden_layers // 2]
    start = 1
    end = num_hidden_layers - 3
    span = end - start
    return [
        int(round(start + (i * span) / (num_target_layers - 1))) for i in range(num_target_layers)
    ]


def target_layers_per_draft_layer(
    value: Optional[Union[int, List[Optional[int]]]], num_draft_layers: int
) -> Optional[List[Optional[int]]]:
    """``target_index_layer`` / ``target_kv_layers`` as one target layer per draft layer:
    a list as given (``None`` for a draft layer without one), an int repeated, ``None``
    when unset."""
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return [None if layer is None else int(layer) for layer in value]
    return [int(value)] * num_draft_layers


def windows_per_draft_layer(
    value: Optional[Union[int, List[Optional[int]]]], num_draft_layers: int
) -> List[Optional[int]]:
    """``context_local_window`` as one window per draft layer: a list as given, else the
    int or ``None`` repeated."""
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value] * num_draft_layers


class DFlashConfig(PretrainedConfig):
    """Configuration for DFlash draft model.

    ``attention_type`` picks the attention block (see ``attention_registry``), so the
    dense body can run a target family's MLA in place of GQA. The MLA field names
    follow ``MTPConfig`` and the Hy4 flash target config, so a target's attention
    fields can be copied over as-is and only shrunk to drafter scale.
    """

    model_type = "dflash"

    @classmethod
    def _uses_dflash_backbone(cls) -> bool:
        # A config subclass with its own model type may replace forward entirely.
        # Inheriting the config alone must not enable target-specific features.
        return cls.model_type in DFLASH_BACKBONE_MODEL_TYPES

    def __init__(
        self,
        hidden_size: int = 4096,
        intermediate_size: int = 14336,
        num_hidden_layers: int = 1,
        num_attention_heads: int = 32,
        num_key_value_heads: int = 8,
        vocab_size: int = 152064,
        rms_norm_eps: float = 1e-6,
        max_position_embeddings: int = 32768,
        rope_theta: Optional[float] = None,
        num_target_layers: int = 5,
        target_hidden_size: int = 4096,
        target_num_hidden_layers: int = 36,
        target_layer_ids: Optional[List[int]] = None,
        mask_token_id: int = 151669,
        tie_word_embeddings: bool = False,
        model_arch: str = "dflash",
        fusion_type: str = "concat_fc",
        gate_temperature: float = 1.0,
        enable_hidden_correction: bool = False,
        hidden_correction_intermediate_size: Optional[int] = None,
        enable_hidden_correction_topk: bool = False,
        hidden_correction_topk: int = 64,
        # The hidden correction also attends to the context draft layer
        # attentive_correction_source_layer reads (the target's latents there), its query
        # knowing the previous token. See models/heads/attentive_correction.
        attentive_correction: bool = False,
        attentive_correction_source_layer: int = -1,
        # Its keys also include the slot's own block up to the slot (the drafted prefix):
        # in the context's softmax ("shared") or a softmax of their own added through a
        # zero-started tanh gate ("gated").
        attentive_correction_block_keys: bool = False,
        attentive_correction_block_mode: str = "shared",
        # The gated block read's kv_b (key and value up-projections from the latent):
        # the context read's ("shared") or a copy of its own ("separate").
        attentive_correction_block_kv_b: str = "shared",
        # What kv_in projects each block slot's latent from: its hidden and the token before
        # it ("hidden_embed"), or its hidden alone ("hidden"), which leaves the block's keys
        # and values independent of the drafted tokens, like the context's.
        attentive_correction_block_kv_in: str = "hidden_embed",
        # None: as dsa_backend; else one of KERNEL_FREE_DSA_BACKENDS (KERNEL_FREE_DSA_TYPES only).
        attentive_correction_backend: Optional[str] = None,
        enable_path_selector: bool = False,
        path_selector_rank: int = 256,
        path_selector_top_k: int = 16,
        # Sliding window over the context: each draft block reads only the last
        # context_local_window context tokens before its anchor (None = all of them).
        # A list holds one window per draft layer.
        context_local_window: Optional[Union[int, List[Optional[int]]]] = None,
        # Context candidates from the target's own DSA indexer: each draft block also
        # reads the target_index_topk positions target layer target_index_layer scores
        # highest for the last accepted token (anchor - 1). See models/target/target_indexer.
        # A list holds one target layer per draft layer, each draft layer reading its
        # own target layer's candidates; None there leaves a draft layer its window alone.
        target_index_layer: Optional[Union[int, List[Optional[int]]]] = None,
        target_index_topk: Optional[int] = None,
        # Target KV reuse: draft layer i attends to target layer target_kv_layers[i]'s
        # own MLA latent, recomputed from the captured hidden, in place of a latent
        # projected from the fused context feature; the drafter then builds no context
        # projection. An int gives every draft layer the same target layer. See
        # models/target/target_kv_latent.
        target_kv_layers: Optional[Union[int, List[int]]] = None,
        # Score these target indexers at the shared anchor-1 and give every draft layer
        # the set-union of their top-k (plus context_local_window).
        # Needs target_index_layer / target_index_topk (which draft layers read the union).
        target_index_union_layers: Optional[List[int]] = None,
        # Cross-layer context KV: draft layer i attends over the context latent that draft
        # layer context_kv_source_layers[i] projects, instead of projecting its own; its
        # draft-block keys and kv_b_proj stay its own. [0, 0, 0, 0, 0] has every layer read
        # layer 0's, so only layer 0 projects (and, served, caches) the context.
        context_kv_source_layers: Optional[List[int]] = None,
        # Draft layer i's input_layernorm and attention start out as target layer
        # target_attn_init_layers[i]'s (copied when a run starts from scratch, then
        # trained); an int gives every draft layer the same target layer. See
        # models/target/target_attention_init.
        target_attn_init_layers: Optional[Union[int, List[int]]] = None,
        # Decoder FFN body. "dense" is the original DFlash SwiGLU. "moe" is the
        # target-style routed MoE from draft.mtp.Hy3MoE. With
        # target_mlp_init_layers, each draft layer copies the corresponding target
        # layer's post-attention norm, router, all routed experts and shared expert,
        # then trains every copied parameter normally.
        draft_mlp_type: str = "dense",
        target_mlp_init_layers: Optional[Union[int, List[int]]] = None,
        # Which target experts become the drafter's num_experts routed experts (their
        # router rows and correction biases follow): None copies all of them, so
        # num_experts must equal the target's; "bias" takes the num_experts lowest
        # target correction biases; "random" a draw seeded by the draft layer index;
        # or one list of expert ids per draft layer. A subset may route fewer experts
        # per token (num_experts_per_tok) than the target.
        target_mlp_init_experts: Optional[Union[str, List[List[int]]]] = None,
        # DeepSeek-V4.1's and GLM-5.3's mHC residual: hc_mult copies mixed around each
        # sublayer, the mixes starting as target_hc_init_layers' (zero mixes would keep the
        # copies identical).
        hc_mult: int = 1,
        hc_sinkhorn_iters: int = 20,
        hc_eps: float = 1e-6,
        target_hc_init_layers: Optional[Union[int, List[int]]] = None,
        # A dense FFN can start from target experts instead: draft layer i's DFlashMLP
        # is target layer target_mlp_dense_init_layers[i]'s shared expert(s) followed
        # by k routed experts along the intermediate dim (intermediate_size must be
        # (shared + k) * expert width), each routed expert's down projection scaled by
        # target_mlp_dense_init_routed_scale (unset: the target's routed scaling
        # factor / k, the mean weight route_norm gives a selected expert), and the
        # post-attention norm is copied too. target_mlp_dense_init_experts picks the
        # k experts: "bias" takes the ones with the lowest target expert-correction
        # bias (pushed down most by the target's balancer, i.e. its most popular),
        # "random" a seeded draw, or one list of expert ids per draft layer.
        target_mlp_dense_init_layers: Optional[Union[int, List[int]]] = None,
        target_mlp_dense_init_experts: Union[str, List[List[int]]] = "bias",
        target_mlp_dense_init_routed_scale: Optional[float] = None,
        num_experts: int = 256,
        num_shared_experts: int = 1,
        num_experts_per_tok: int = 8,
        moe_intermediate_size: int = 768,
        moe_router_use_sigmoid: bool = True,
        moe_router_enable_expert_bias: bool = True,
        route_norm: bool = True,
        router_scaling_factor: float = 2.827,
        swiglu_limit: float = 0.0,
        moe_skip_expert_init: bool = False,
        moe_aux_free_bias_update: bool = False,
        moe_aux_free_bias_beta: float = 0.9,
        moe_aux_free_bias_gamma: float = 1e-4,
        # All gated slots share one MTP projection.
        mtp_fusion: Optional[str] = None,
        mtp_fusion_init: str = "target",
        layer_arch: str = "dflash",
        # Attention block, read on every layer_arch, from attention_registry: "gqa" is
        # DFlashAttention, "mla" hy4's gated MLA (+ optional DSA indexer), "dsv41_mla" and
        # "glm53_mla" DeepSeek-V4.1's and GLM-5.3's, all over the same dual-source KV.
        attention_type: str = "gqa",
        # gated MLA (only read when attention_type="mla")
        q_lora_rank: Optional[int] = None,
        kv_lora_rank: int = 512,
        qk_nope_head_dim: int = 128,
        qk_rope_head_dim: int = 64,
        v_head_dim: int = 128,
        gated_mla: bool = False,
        gating_type: str = "elementwise",
        learnable_sink: bool = False,
        learnable_sink_init: float = 0.0,
        # RMSNorm after o_proj, as Hy4 flash's attention ends (its sandwich_norm's
        # post_proj_norm); needed to start from such a target's attention.
        attn_post_proj_norm: bool = False,
        # DSA indexer (only read when attention_type="mla")
        index_topk: Optional[int] = None,
        index_head_dim: int = 128,
        index_n_heads: int = 16,
        dsa_backend: str = "torch",
        dsa_fp8_indexer: bool = False,
        indexer_types: Optional[List[str]] = None,
        image_start_token_id: Optional[int] = None,
        image_end_token_id: Optional[int] = None,
        image_newline_token_id: Optional[int] = None,
        # Shift labels by one so the anchor slot predicts the next token.
        sample_from_anchor: bool = False,
        enable_logit_correction: bool = False,
        logit_correction_rank: Optional[int] = None,
        logit_correction_intermediate_size: Optional[int] = None,
        # Set to learn one correction scale per predicted slot.
        logit_correction_num_slots: Optional[int] = None,
        **kwargs,
    ):
        rope_parameters = kwargs.get("rope_parameters")
        if not isinstance(rope_parameters, dict):
            rope_parameters = {}
        # hy4-style configs nest rope_theta under rope_parameters; read that
        # spelling too, so such a config can be copied over without silently
        # falling back to the 10k default. A flat rope_theta, when given, wins.
        if rope_theta is None:
            nested_theta = rope_parameters.get("rope_theta")
            rope_theta = float(nested_theta) if nested_theta is not None else 10000.0

        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.vocab_size = vocab_size
        self.rms_norm_eps = rms_norm_eps
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.num_target_layers = num_target_layers
        self.target_hidden_size = target_hidden_size
        self.target_num_hidden_layers = target_num_hidden_layers
        self.target_layer_ids = target_layer_ids
        self.mask_token_id = mask_token_id
        # Selects the draft model class within the shared DFlash training stack:
        # "dflash" -> DFlashDraftModel, "dflare" -> DFlareDraftModel. DFlare reuses
        # DFlashConfig wholesale (see dflare.py header), so the architecture choice
        # rides on this field rather than a separate config class.
        self.model_arch = model_arch
        # Context fusion mechanism: "concat_fc" = DFlash's concat -> Linear (default,
        # unchanged); "gated_sum" = per-candidate RMSNorm -> softmax gate -> weighted
        # sum for learnable layer selection (DFlashGatedDraftModel). gate_temperature
        # only applies to gated_sum.
        self.fusion_type = fusion_type
        self.gate_temperature = gate_temperature

        self._init_prediction_heads(
            enable_hidden_correction=enable_hidden_correction,
            hidden_correction_intermediate_size=hidden_correction_intermediate_size,
            enable_hidden_correction_topk=enable_hidden_correction_topk,
            hidden_correction_topk=hidden_correction_topk,
            enable_logit_correction=enable_logit_correction,
            logit_correction_rank=logit_correction_rank,
            logit_correction_intermediate_size=logit_correction_intermediate_size,
            logit_correction_num_slots=logit_correction_num_slots,
            sample_from_anchor=sample_from_anchor,
            enable_path_selector=enable_path_selector,
            path_selector_rank=path_selector_rank,
            path_selector_top_k=path_selector_top_k,
        )
        self._init_context_windows(context_local_window)
        self._init_target_context(
            target_index_layer=target_index_layer,
            target_index_topk=target_index_topk,
            target_kv_layers=target_kv_layers,
            target_index_union_layers=target_index_union_layers,
            attention_type=attention_type,
            index_topk=index_topk,
        )
        self._init_context_sources(context_kv_source_layers, attention_type, index_topk)
        self._init_target_attention(target_attn_init_layers, attention_type)

        # Validate raw values before casting: e.g. True must not become expert 1.
        self._validate_moe(
            draft_mlp_type=draft_mlp_type,
            num_experts=num_experts,
            num_shared_experts=num_shared_experts,
            num_experts_per_tok=num_experts_per_tok,
            moe_intermediate_size=moe_intermediate_size,
            router_scaling_factor=router_scaling_factor,
            swiglu_limit=swiglu_limit,
            moe_aux_free_bias_update=moe_aux_free_bias_update,
            moe_router_enable_expert_bias=moe_router_enable_expert_bias,
            moe_aux_free_bias_beta=moe_aux_free_bias_beta,
            moe_aux_free_bias_gamma=moe_aux_free_bias_gamma,
        )
        self._validate_mlp_init(
            draft_mlp_type=draft_mlp_type,
            layer_arch=layer_arch,
            target_mlp_init_layers=target_mlp_init_layers,
            target_mlp_init_experts=target_mlp_init_experts,
            target_mlp_dense_init_layers=target_mlp_dense_init_layers,
            target_mlp_dense_init_experts=target_mlp_dense_init_experts,
            target_mlp_dense_init_routed_scale=target_mlp_dense_init_routed_scale,
            num_experts=num_experts,
            moe_skip_expert_init=moe_skip_expert_init,
        )
        self._init_hc(
            hc_mult, hc_sinkhorn_iters, hc_eps, target_hc_init_layers, attention_type, layer_arch
        )
        self.draft_mlp_type = str(draft_mlp_type)
        self.target_mlp_init_layers = (
            list(target_mlp_init_layers)
            if isinstance(target_mlp_init_layers, (list, tuple))
            else target_mlp_init_layers
        )
        self.target_mlp_init_experts = (
            target_mlp_init_experts
            if target_mlp_init_experts is None or isinstance(target_mlp_init_experts, str)
            else [list(ids) for ids in target_mlp_init_experts]
        )
        self.target_mlp_dense_init_layers = (
            list(target_mlp_dense_init_layers)
            if isinstance(target_mlp_dense_init_layers, (list, tuple))
            else target_mlp_dense_init_layers
        )
        self.target_mlp_dense_init_experts = (
            target_mlp_dense_init_experts
            if isinstance(target_mlp_dense_init_experts, str)
            else [list(ids) for ids in target_mlp_dense_init_experts]
        )
        self.target_mlp_dense_init_routed_scale = (
            None
            if target_mlp_dense_init_routed_scale is None
            else float(target_mlp_dense_init_routed_scale)
        )
        self.num_experts = int(num_experts)
        self.num_shared_experts = int(num_shared_experts)
        self.num_experts_per_tok = int(num_experts_per_tok)
        self.moe_intermediate_size = int(moe_intermediate_size)
        self.moe_router_use_sigmoid = bool(moe_router_use_sigmoid)
        self.moe_router_enable_expert_bias = bool(moe_router_enable_expert_bias)
        self.route_norm = bool(route_norm)
        self.router_scaling_factor = float(router_scaling_factor)
        self.swiglu_limit = float(swiglu_limit)
        self.moe_skip_expert_init = bool(moe_skip_expert_init)
        self.moe_aux_free_bias_update = bool(moe_aux_free_bias_update)
        self.moe_aux_free_bias_beta = float(moe_aux_free_bias_beta)
        self.moe_aux_free_bias_gamma = float(moe_aux_free_bias_gamma)

        self._init_mtp_fusion(mtp_fusion, mtp_fusion_init)
        self._init_attentive_correction(
            attention_type=attention_type,
            q_lora_rank=q_lora_rank,
            attentive_correction=attentive_correction,
            attentive_correction_source_layer=attentive_correction_source_layer,
            attentive_correction_block_keys=attentive_correction_block_keys,
            attentive_correction_block_mode=attentive_correction_block_mode,
            attentive_correction_block_kv_b=attentive_correction_block_kv_b,
            attentive_correction_block_kv_in=attentive_correction_block_kv_in,
            attentive_correction_backend=attentive_correction_backend,
        )

        if layer_arch not in LAYER_ARCHES:
            raise ValueError(f"layer_arch must be one of {LAYER_ARCHES}, got {layer_arch!r}")
        self.layer_arch = layer_arch

        if attention_type not in draft_attention_types():
            raise ValueError(
                f"attention_type must be one of {draft_attention_types()}, got {attention_type!r}"
            )
        self.attention_type = attention_type
        self.q_lora_rank = q_lora_rank
        self.kv_lora_rank = kv_lora_rank
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.gated_mla = gated_mla
        if gating_type not in ("elementwise", "headwise"):
            raise ValueError(
                f"gating_type must be 'elementwise' or 'headwise', got {gating_type!r}"
            )
        self.gating_type = gating_type
        self.learnable_sink = learnable_sink
        self.learnable_sink_init = learnable_sink_init
        if attn_post_proj_norm and attention_type != "mla":
            raise ValueError("attn_post_proj_norm is hy4's MLA norm; set attention_type='mla'")
        self.attn_post_proj_norm = bool(attn_post_proj_norm)

        self.index_topk = index_topk
        self.index_head_dim = index_head_dim
        self.index_n_heads = index_n_heads
        if dsa_backend not in DSA_BACKENDS and not is_dsa_kernel(dsa_backend):
            raise ValueError(
                f"dsa_backend must be one of {DSA_BACKENDS} or a registered DSA kernel "
                f"{dsa_kernel_names()}, got {dsa_backend!r}"
            )
        if dsa_backend in KERNEL_FREE_DSA_BACKENDS and attention_type not in KERNEL_FREE_DSA_TYPES:
            raise ValueError(
                f"dsa_backend={dsa_backend!r} reads key lists in attention_type "
                f"{KERNEL_FREE_DSA_TYPES} only, got {attention_type!r}"
            )
        self.dsa_backend = dsa_backend
        self.dsa_fp8_indexer = dsa_fp8_indexer
        self.indexer_types = indexer_types

        self._init_positions(
            rope_parameters,
            image_start_token_id,
            image_end_token_id,
            image_newline_token_id,
            kwargs,
        )
        self._validate_indexer()

    def offline_family(self) -> Optional[str]:
        """Training family for offline features. New config types must opt in."""
        if type(self) is DFlashConfig and self.model_arch in ("dflash", "dflare"):
            return self.model_arch
        return None

    def _init_prediction_heads(
        self,
        *,
        enable_hidden_correction,
        hidden_correction_intermediate_size,
        enable_hidden_correction_topk,
        hidden_correction_topk,
        enable_logit_correction,
        logit_correction_rank,
        logit_correction_intermediate_size,
        logit_correction_num_slots,
        sample_from_anchor,
        enable_path_selector,
        path_selector_rank,
        path_selector_top_k,
    ) -> None:
        # TreeFlash hidden-states correction (see HiddenStatesCorrection). Off by
        # default, so a plain DFlash config is unchanged; DFly turns it on.
        self.enable_hidden_correction = enable_hidden_correction
        self.hidden_correction_intermediate_size = hidden_correction_intermediate_size
        # The correction's serving form, trained as such: only the hidden_correction_topk
        # highest uncorrected logits take their corrected value, the rest keep the
        # uncorrected one. Serving then runs the full-vocabulary LM head once per block,
        # in parallel, and the predecessor-dependent part on those candidates only,
        # instead of a full LM head per slot. Applied by the training wrapper.
        self.enable_hidden_correction_topk = enable_hidden_correction_topk
        self.hidden_correction_topk = hidden_correction_topk
        if enable_hidden_correction_topk:
            if not enable_hidden_correction:
                raise ValueError("enable_hidden_correction_topk needs enable_hidden_correction")
            if not 1 <= hidden_correction_topk <= self.vocab_size:
                raise ValueError(
                    f"hidden_correction_topk must be in [1, vocab_size={self.vocab_size}], "
                    f"got {hidden_correction_topk}"
                )
        self.enable_logit_correction = enable_logit_correction
        self.logit_correction_rank = logit_correction_rank
        self.logit_correction_intermediate_size = logit_correction_intermediate_size
        self.logit_correction_num_slots = logit_correction_num_slots
        if enable_logit_correction:
            if enable_hidden_correction:
                raise ValueError(
                    "enable_logit_correction replaces the hidden correction; unset "
                    "enable_hidden_correction"
                )
            if type(logit_correction_rank) is not int or logit_correction_rank < 1:
                raise ValueError(
                    f"logit_correction_rank must be a positive int, got {logit_correction_rank!r}"
                )
            if logit_correction_num_slots is not None and (
                type(logit_correction_num_slots) is not int or logit_correction_num_slots < 1
            ):
                raise ValueError(
                    "logit_correction_num_slots must be None or a positive int, got "
                    f"{logit_correction_num_slots!r}"
                )
        if not isinstance(sample_from_anchor, bool):
            raise ValueError(f"sample_from_anchor must be a bool, got {sample_from_anchor!r}")
        self.sample_from_anchor = sample_from_anchor
        # Path selector (see models/heads/path_selector): predecessor-conditioned rerank of
        # the unary top-k, which is what gives a block-parallel drafter an edge
        # between consecutive draft positions. Off by default, so a plain DFlash
        # config is unchanged.
        self.enable_path_selector = enable_path_selector
        self.path_selector_rank = path_selector_rank
        self.path_selector_top_k = path_selector_top_k
        if enable_path_selector:
            if path_selector_rank < 1:
                raise ValueError(f"path_selector_rank must be >= 1, got {path_selector_rank}")
            # 2 is the smallest set with something to rerank; above vocab_size the
            # top-k does not exist. Serving reranks before any draft-vocab mapping,
            # so the bound is the full vocabulary.
            if not 2 <= path_selector_top_k <= self.vocab_size:
                raise ValueError(
                    f"path_selector_top_k must be in [2, vocab_size={self.vocab_size}], "
                    f"got {path_selector_top_k}"
                )

    def _init_context_windows(self, context_local_window) -> None:
        # Counted back from each block's anchor, so a block's queries share one
        # window. Deliberately not ``sliding_window``: vLLM reads that field as a
        # per-token window on the drafter's own attention and KV cache.
        per_layer_windows = isinstance(context_local_window, (list, tuple))
        if per_layer_windows:
            if len(context_local_window) != self.num_hidden_layers:
                raise ValueError(
                    f"context_local_window lists {len(context_local_window)} windows for "
                    f"{self.num_hidden_layers} draft layers"
                )
            context_local_window = list(context_local_window)
        for window in context_local_window if per_layer_windows else [context_local_window]:
            if window is not None and (
                isinstance(window, bool) or not isinstance(window, int) or window < 1
            ):
                raise ValueError(
                    f"context_local_window must be a positive int or None, got {window!r}"
                )
        self.context_local_window = context_local_window

    def _check_target_layers(self, name, value, allow_none=False) -> None:
        # vLLM captures target_layer_id i as the input of layer i + 1, and the
        # target's last layer arrives after the head instead: reading layer L's
        # input (for its indexer or its latent) needs id L - 1 captured and below
        # that last layer.
        captured = (
            self.target_layer_ids
            if self.target_layer_ids is not None
            else build_target_layer_ids(self.num_target_layers, self.target_num_hidden_layers)
        )
        last_id = self.target_num_hidden_layers - 1 if self.target_num_hidden_layers else None
        per_layer = isinstance(value, (list, tuple))
        if per_layer and len(value) != self.num_hidden_layers:
            raise ValueError(
                f"{name} lists {len(value)} target layers for {self.num_hidden_layers} draft layers"
            )
        for layer in value if per_layer else [value]:
            if layer is None and allow_none and per_layer:
                continue
            if isinstance(layer, bool) or not isinstance(layer, int) or layer < 1:
                raise ValueError(f"{name} must be a positive int, got {layer!r}")
            input_id = layer - 1
            if input_id not in captured or (last_id is not None and input_id >= last_id):
                raise ValueError(
                    f"{name}={layer} reads its input from target_layer_id {input_id}, "
                    f"which must be in target_layer_ids={list(captured)} and below the "
                    f"target's last layer ({last_id})"
                )

    def _init_target_context(
        self,
        *,
        target_index_layer,
        target_index_topk,
        target_kv_layers,
        target_index_union_layers,
        attention_type,
        index_topk,
    ) -> None:
        # With candidates on, context_local_window is the always-visible part next to
        # them (a block sees their union), not a cap on the whole context.
        if (target_index_layer is None) != (target_index_topk is None):
            raise ValueError("target_index_layer and target_index_topk must be set together")

        if target_index_layer is not None:
            self._check_target_layers("target_index_layer", target_index_layer, allow_none=True)
            if isinstance(target_index_layer, (list, tuple)):
                if all(layer is None for layer in target_index_layer):
                    raise ValueError("target_index_layer names no target layer; leave it unset")
                # The sparse kernel reads a fixed-width key list per query, so a draft layer
                # without candidates needs a window to bound it.
                windows = windows_per_draft_layer(
                    self.context_local_window, self.num_hidden_layers
                )
                for i, (layer, window) in enumerate(zip(target_index_layer, windows)):
                    if layer is None and window is None:
                        raise ValueError(
                            f"draft layer {i} has neither a target_index_layer nor a "
                            "context_local_window; give it a window"
                        )
            if (
                isinstance(target_index_topk, bool)
                or not isinstance(target_index_topk, int)
                or target_index_topk < 1
            ):
                raise ValueError(
                    f"target_index_topk must be a positive int, got {target_index_topk!r}"
                )
        if target_kv_layers is not None:
            self._check_target_layers("target_kv_layers", target_kv_layers)
            if attention_type not in TARGET_MLA_ROPE_DIMS:
                raise ValueError(
                    "target_kv_layers reuses the target's MLA latent; set "
                    f"attention_type={_TARGET_MLA_TYPES}"
                )
            if index_topk is not None:
                raise ValueError(
                    "with target_kv_layers there is no drafter-side context for the drafter's "
                    "own DSA indexer to score; drop index_topk (target_index_layer picks the "
                    "context instead)"
                )
            if (
                not self._uses_dflash_backbone()
                or self.model_arch != "dflash"
                or self.fusion_type != "concat_fc"
            ):
                raise ValueError(
                    "target_kv_layers is wired through the DFlash backbone only (model_type in "
                    f"{DFLASH_BACKBONE_MODEL_TYPES}, model_arch 'dflash', fusion_type "
                    f"'concat_fc'), got {type(self).model_type!r} / {self.model_arch!r} / "
                    f"{self.fusion_type!r}"
                )
        self.target_index_layer = (
            list(target_index_layer)
            if isinstance(target_index_layer, (list, tuple))
            else target_index_layer
        )
        self.target_index_topk = target_index_topk
        self.target_kv_layers = (
            list(target_kv_layers)
            if isinstance(target_kv_layers, (list, tuple))
            else target_kv_layers
        )
        if target_index_union_layers is not None:
            if target_index_layer is None:
                raise ValueError(
                    "target_index_union_layers needs target_index_layer / target_index_topk "
                    "(which draft layers read the union)"
                )
            if (
                not isinstance(target_index_union_layers, (list, tuple))
                or not target_index_union_layers
            ):
                raise ValueError(
                    "target_index_union_layers must be a non-empty list of target layers, "
                    f"got {target_index_union_layers!r}"
                )
            # Flat list of indexers to score (not one entry per draft layer).
            for layer in target_index_union_layers:
                self._check_target_layers("target_index_union_layers", int(layer))
            self.target_index_union_layers = [int(layer) for layer in target_index_union_layers]
        else:
            self.target_index_union_layers = None

    def _init_context_sources(self, context_kv_source_layers, attention_type, index_topk) -> None:
        if context_kv_source_layers is not None:
            sources = context_kv_source_layers
            if not isinstance(sources, (list, tuple)) or len(sources) != self.num_hidden_layers:
                raise ValueError(
                    f"context_kv_source_layers must list one draft layer per draft layer "
                    f"({self.num_hidden_layers}), got {sources!r}"
                )
            for i, source in enumerate(sources):
                # Layers run in order, so a layer can only read a latent already projected.
                if isinstance(source, bool) or not isinstance(source, int) or not 0 <= source <= i:
                    raise ValueError(
                        f"context_kv_source_layers[{i}] must be a draft layer in [0, {i}], "
                        f"got {source!r}"
                    )
                if sources[source] != source:
                    raise ValueError(
                        f"context_kv_source_layers[{i}] = {source} reads a layer that does not "
                        "project its own context latent; point it at that layer's source"
                    )
            if attention_type != "mla":
                raise ValueError(
                    "context_kv_source_layers shares MLA context latents; set attention_type='mla'"
                )
            if self.target_kv_layers is not None:
                raise ValueError(
                    "target_kv_layers already replaces every layer's context latent; drop "
                    "context_kv_source_layers"
                )
            if index_topk is not None:
                raise ValueError(
                    "a layer reading another's context latent has no context of its own for "
                    "the drafter's DSA indexer to score; drop index_topk (target_index_layer "
                    "picks the context instead)"
                )
            if not self._uses_dflash_backbone() or self.model_arch != "dflash":
                raise ValueError(
                    "context_kv_source_layers is wired through DFlashDraftModel.forward only "
                    f"(model_type in {DFLASH_BACKBONE_MODEL_TYPES}, model_arch 'dflash'), got "
                    f"{type(self).model_type!r} / {self.model_arch!r}"
                )
            context_kv_source_layers = list(context_kv_source_layers)
        self.context_kv_source_layers = context_kv_source_layers

    def _init_target_attention(self, target_attn_init_layers, attention_type) -> None:
        if target_attn_init_layers is not None:
            per_layer = isinstance(target_attn_init_layers, (list, tuple))
            if per_layer and len(target_attn_init_layers) != self.num_hidden_layers:
                raise ValueError(
                    f"target_attn_init_layers lists {len(target_attn_init_layers)} target layers "
                    f"for {self.num_hidden_layers} draft layers"
                )
            for layer in target_attn_init_layers if per_layer else [target_attn_init_layers]:
                if (
                    isinstance(layer, bool)
                    or not isinstance(layer, int)
                    or layer < 0
                    or (self.target_num_hidden_layers and layer >= self.target_num_hidden_layers)
                ):
                    raise ValueError(
                        "target_attn_init_layers entries must be target layers in "
                        f"[0, {self.target_num_hidden_layers}), got {layer!r}"
                    )
            if attention_type not in TARGET_MLA_ROPE_DIMS:
                raise ValueError(
                    "target_attn_init_layers copies the target's MLA; set "
                    f"attention_type={_TARGET_MLA_TYPES}"
                )
            if not self._uses_dflash_backbone():
                raise ValueError(
                    "target_attn_init_layers is applied for the DFlash backbone only (model_type "
                    f"in {DFLASH_BACKBONE_MODEL_TYPES}), got model_type {type(self).model_type!r}"
                )
        self.target_attn_init_layers = (
            list(target_attn_init_layers)
            if isinstance(target_attn_init_layers, (list, tuple))
            else target_attn_init_layers
        )

    @staticmethod
    def _validate_moe(
        *,
        draft_mlp_type,
        num_experts,
        num_shared_experts,
        num_experts_per_tok,
        moe_intermediate_size,
        router_scaling_factor,
        swiglu_limit,
        moe_aux_free_bias_update,
        moe_router_enable_expert_bias,
        moe_aux_free_bias_beta,
        moe_aux_free_bias_gamma,
    ) -> None:
        if draft_mlp_type not in DRAFT_MLP_TYPES:
            raise ValueError(
                f"draft_mlp_type must be one of {DRAFT_MLP_TYPES}, got {draft_mlp_type!r}"
            )
        if draft_mlp_type == "moe":
            fields = {
                "num_experts": num_experts,
                "num_shared_experts": num_shared_experts,
                "num_experts_per_tok": num_experts_per_tok,
                "moe_intermediate_size": moe_intermediate_size,
            }
            for name, value in fields.items():
                minimum = 0 if name == "num_shared_experts" else 1
                if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                    raise ValueError(f"{name} must be an int >= {minimum}, got {value!r}")
            if num_experts_per_tok > num_experts:
                raise ValueError(
                    f"num_experts_per_tok ({num_experts_per_tok}) exceeds "
                    f"num_experts ({num_experts})"
                )
            if not math.isfinite(router_scaling_factor) or router_scaling_factor <= 0:
                raise ValueError(
                    "router_scaling_factor must be finite and positive, got "
                    f"{router_scaling_factor!r}"
                )
            if not math.isfinite(swiglu_limit) or swiglu_limit < 0:
                raise ValueError(f"swiglu_limit must be finite and >= 0, got {swiglu_limit!r}")
            if moe_aux_free_bias_update and not moe_router_enable_expert_bias:
                raise ValueError("moe_aux_free_bias_update needs moe_router_enable_expert_bias")
            if not (math.isfinite(moe_aux_free_bias_beta) and 0 <= moe_aux_free_bias_beta < 1):
                raise ValueError(
                    "moe_aux_free_bias_beta must be finite and in [0, 1), got "
                    f"{moe_aux_free_bias_beta!r}"
                )
            if not (math.isfinite(moe_aux_free_bias_gamma) and moe_aux_free_bias_gamma > 0):
                raise ValueError(
                    "moe_aux_free_bias_gamma must be finite and positive, got "
                    f"{moe_aux_free_bias_gamma!r}"
                )

    def _check_mlp_init_layers(self, name, value, layer_arch) -> None:
        per_layer = isinstance(value, (list, tuple))
        if per_layer and len(value) != self.num_hidden_layers:
            raise ValueError(
                f"{name} lists {len(value)} target layers for {self.num_hidden_layers} draft layers"
            )
        for layer in value if per_layer else [value]:
            if (
                isinstance(layer, bool)
                or not isinstance(layer, int)
                or layer < 0
                or (self.target_num_hidden_layers and layer >= self.target_num_hidden_layers)
            ):
                raise ValueError(
                    f"{name} entries must be target layers in "
                    f"[0, {self.target_num_hidden_layers}), got {layer!r}"
                )
        if (
            not self._uses_dflash_backbone()
            or self.model_arch not in ("dflash", "dspark")
            or layer_arch != "dflash"
        ):
            raise ValueError(
                f"{name} is applied to the DFlash backbone's dflash layers (model_type in "
                f"{DFLASH_BACKBONE_MODEL_TYPES}), got "
                f"{type(self).model_type!r} / {self.model_arch!r} / {layer_arch!r}"
            )

    def _check_expert_choice(self, name, value, count=None) -> None:
        if isinstance(value, str):
            if value not in ("bias", "random"):
                raise ValueError(
                    f"{name} must be 'bias', 'random' or per-layer expert lists, got {value!r}"
                )
            return
        if not (
            isinstance(value, (list, tuple))
            and len(value) == self.num_hidden_layers
            and all(isinstance(ids, (list, tuple)) and ids for ids in value)
            and len({len(ids) for ids in value}) == 1
            and (count is None or len(value[0]) == count)
            and all(
                isinstance(e, int) and not isinstance(e, bool) and e >= 0
                for ids in value
                for e in ids
            )
            and all(len(set(ids)) == len(ids) for ids in value)
        ):
            needed = "the same number of" if count is None else f"{count}"
            raise ValueError(
                f"{name} lists must give each of the {self.num_hidden_layers} draft layers "
                f"{needed} distinct non-negative expert ids, got {value!r}"
            )

    def _validate_mlp_init(
        self,
        *,
        draft_mlp_type,
        layer_arch,
        target_mlp_init_layers,
        target_mlp_init_experts,
        target_mlp_dense_init_layers,
        target_mlp_dense_init_experts,
        target_mlp_dense_init_routed_scale,
        num_experts,
        moe_skip_expert_init,
    ) -> None:
        if target_mlp_init_layers is not None:
            if draft_mlp_type != "moe":
                raise ValueError(
                    "target_mlp_init_layers copies a target MoE; set draft_mlp_type='moe'"
                )
            self._check_mlp_init_layers(
                "target_mlp_init_layers", target_mlp_init_layers, layer_arch
            )
            if target_mlp_init_experts is not None:
                self._check_expert_choice(
                    "target_mlp_init_experts", target_mlp_init_experts, num_experts
                )
        elif target_mlp_init_experts is not None:
            raise ValueError("target_mlp_init_experts needs target_mlp_init_layers")
        dense_experts = target_mlp_dense_init_experts
        dense_scale = target_mlp_dense_init_routed_scale
        if target_mlp_dense_init_layers is not None:
            if draft_mlp_type != "dense":
                raise ValueError(
                    "target_mlp_dense_init_layers builds a dense FFN from target experts; "
                    "set draft_mlp_type='dense'"
                )
            self._check_mlp_init_layers(
                "target_mlp_dense_init_layers", target_mlp_dense_init_layers, layer_arch
            )
            self._check_expert_choice("target_mlp_dense_init_experts", dense_experts)
            if dense_scale is not None and (
                isinstance(dense_scale, bool) or not math.isfinite(dense_scale) or dense_scale <= 0
            ):
                raise ValueError(
                    "target_mlp_dense_init_routed_scale must be finite and positive, got "
                    f"{dense_scale!r}"
                )
        if moe_skip_expert_init and target_mlp_init_layers is None:
            raise ValueError(
                "moe_skip_expert_init leaves expert tensors uninitialized; set "
                "target_mlp_init_layers so the trainer overwrites all of them"
            )

    def _init_hc(
        self, hc_mult, hc_sinkhorn_iters, hc_eps, target_hc_init_layers, attention_type, layer_arch
    ) -> None:
        if isinstance(hc_mult, bool) or not isinstance(hc_mult, int) or hc_mult < 1:
            raise ValueError(f"hc_mult must be a positive int, got {hc_mult!r}")
        if hc_mult > 1:
            if attention_type not in ("dsv41_mla", "glm53_mla"):
                raise ValueError(
                    "hc_mult > 1 is DeepSeek-V4.1's and GLM-5.3's mHC residual; set "
                    "attention_type 'dsv41_mla' or 'glm53_mla'"
                )
            if target_hc_init_layers is None:
                raise ValueError(
                    "hc_mult > 1 needs target_hc_init_layers: under zero mixes the identical "
                    "copies the stream starts as never part"
                )
            self._check_mlp_init_layers("target_hc_init_layers", target_hc_init_layers, layer_arch)
            if int(hc_sinkhorn_iters) < 1 or not float(hc_eps) > 0:
                raise ValueError(
                    "hc_sinkhorn_iters must be >= 1 and hc_eps > 0, got "
                    f"{hc_sinkhorn_iters!r} / {hc_eps!r}"
                )
        elif target_hc_init_layers is not None:
            raise ValueError("target_hc_init_layers starts the mHC mixes; set hc_mult > 1")
        self.hc_mult = int(hc_mult)
        self.hc_sinkhorn_iters = int(hc_sinkhorn_iters)
        self.hc_eps = float(hc_eps)
        self.target_hc_init_layers = (
            list(target_hc_init_layers)
            if isinstance(target_hc_init_layers, (list, tuple))
            else target_hc_init_layers
        )

    def _init_mtp_fusion(self, mtp_fusion, mtp_fusion_init) -> None:
        if mtp_fusion is not None and mtp_fusion not in MTP_FUSION_MODES:
            raise ValueError(
                f"mtp_fusion must be one of {MTP_FUSION_MODES} or None, got {mtp_fusion!r}"
            )
        if mtp_fusion_init not in MTP_FUSION_INITS:
            raise ValueError(
                f"mtp_fusion_init must be one of {MTP_FUSION_INITS}, got {mtp_fusion_init!r}"
            )
        if mtp_fusion is not None:
            if self.target_hidden_size != self.hidden_size:
                raise ValueError(
                    "mtp_fusion fuses the target's final hidden into the block input, so "
                    f"target_hidden_size ({self.target_hidden_size}) must equal hidden_size "
                    f"({self.hidden_size})"
                )
            if not self._uses_dflash_backbone():
                raise ValueError(
                    "mtp_fusion is applied for the drafters DFlashTrainer builds (model_type in "
                    f"{DFLASH_BACKBONE_MODEL_TYPES}), got model_type {type(self).model_type!r}"
                )
        self.mtp_fusion = mtp_fusion
        self.mtp_fusion_init = mtp_fusion_init

    def _init_attentive_correction(
        self,
        *,
        attention_type,
        q_lora_rank,
        attentive_correction,
        attentive_correction_source_layer,
        attentive_correction_block_keys,
        attentive_correction_block_mode,
        attentive_correction_block_kv_b,
        attentive_correction_block_kv_in,
        attentive_correction_backend,
    ) -> None:
        if attentive_correction:
            if not self.enable_hidden_correction:
                raise ValueError(
                    "attentive_correction adds to the hidden correction; set "
                    "enable_hidden_correction"
                )
            if self.target_kv_layers is None:
                raise ValueError(
                    "attentive_correction reads the target latents a draft layer reads; set "
                    "target_kv_layers"
                )
            if q_lora_rank is None:
                raise ValueError("attentive_correction projects its query through q_lora_rank")
            if (
                isinstance(attentive_correction_source_layer, bool)
                or not isinstance(attentive_correction_source_layer, int)
                or not -self.num_hidden_layers
                <= attentive_correction_source_layer
                < self.num_hidden_layers
            ):
                raise ValueError(
                    "attentive_correction_source_layer must be a draft layer index in "
                    f"[{-self.num_hidden_layers}, {self.num_hidden_layers}), got "
                    f"{attentive_correction_source_layer!r}"
                )
        if attentive_correction_block_keys and not attentive_correction:
            raise ValueError(
                "attentive_correction_block_keys extends the attentive correction's keys; set "
                "attentive_correction"
            )
        if attentive_correction_block_mode not in ("shared", "gated"):
            raise ValueError(
                "attentive_correction_block_mode must be 'shared' or 'gated', got "
                f"{attentive_correction_block_mode!r}"
            )
        if attentive_correction_block_mode != "shared" and not attentive_correction_block_keys:
            raise ValueError(
                "attentive_correction_block_mode places the block keys; set "
                "attentive_correction_block_keys"
            )
        if attentive_correction_block_kv_b not in ("shared", "separate"):
            raise ValueError(
                "attentive_correction_block_kv_b must be 'shared' or 'separate', got "
                f"{attentive_correction_block_kv_b!r}"
            )
        if attentive_correction_block_kv_b != "shared" and (
            not attentive_correction_block_keys or attentive_correction_block_mode != "gated"
        ):
            raise ValueError(
                "attentive_correction_block_kv_b='separate' is the gated block read's own kv_b; "
                "set attentive_correction_block_keys and attentive_correction_block_mode='gated'"
            )
        if attentive_correction_block_kv_b != "shared" and attention_type == "dsv41_mla":
            raise ValueError(
                "dsv41_mla reads its latent as key and value with no kv_b to separate; leave "
                "attentive_correction_block_kv_b 'shared'"
            )
        if attentive_correction_block_kv_in not in ("hidden_embed", "hidden"):
            raise ValueError(
                "attentive_correction_block_kv_in must be 'hidden_embed' or 'hidden', got "
                f"{attentive_correction_block_kv_in!r}"
            )
        if (
            attentive_correction_block_kv_in != "hidden_embed"
            and not attentive_correction_block_keys
        ):
            raise ValueError(
                "attentive_correction_block_kv_in is what the block keys are projected from; set "
                "attentive_correction_block_keys"
            )
        if attentive_correction_backend not in (None, *KERNEL_FREE_DSA_BACKENDS):
            raise ValueError(
                "attentive_correction_backend must be null (dsa_backend's) or one of "
                f"{KERNEL_FREE_DSA_BACKENDS}, got {attentive_correction_backend!r}"
            )
        if attentive_correction_backend is not None and (
            not attentive_correction or attention_type not in KERNEL_FREE_DSA_TYPES
        ):
            raise ValueError(
                "attentive_correction_backend reads the attentive correction's key lists in "
                f"attention_type {KERNEL_FREE_DSA_TYPES}; set attentive_correction with one of them"
            )
        self.attentive_correction = bool(attentive_correction)
        self.attentive_correction_source_layer = int(attentive_correction_source_layer)
        self.attentive_correction_block_keys = bool(attentive_correction_block_keys)
        self.attentive_correction_block_mode = str(attentive_correction_block_mode)
        self.attentive_correction_block_kv_b = str(attentive_correction_block_kv_b)
        self.attentive_correction_block_kv_in = str(attentive_correction_block_kv_in)
        self.attentive_correction_backend = attentive_correction_backend

    def _init_positions(
        self,
        rope_parameters,
        image_start_token_id,
        image_end_token_id,
        image_newline_token_id,
        kwargs,
    ) -> None:
        # M-RoPE is switched on the way the Hy4 flash target and vLLM's uses_mrope
        # read it: an mrope_section inside rope_parameters. Without one the
        # drafter keeps plain 1D RoPE.
        mrope_section = rope_parameters.get("mrope_section")
        self.mrope_section = list(mrope_section) if mrope_section is not None else None
        self.mrope_interleaved = self.mrope_section is not None and bool(
            rope_parameters.get("mrope_interleaved", False)
        )
        self.position_provider = kwargs.get("position_provider")
        if (
            self.mrope_section is not None
            and self.position_provider is None
            and all(
                value is not None
                for value in (image_start_token_id, image_end_token_id, image_newline_token_id)
            )
        ):
            self.position_provider = "hy_v4_flash"
        self.position_recipe_version = kwargs.get("position_recipe_version", 1)
        self.image_start_token_id = image_start_token_id
        self.image_end_token_id = image_end_token_id
        self.image_newline_token_id = image_newline_token_id
        if self.mrope_section is not None:
            self.rope_parameters = dict(rope_parameters)
            nested_theta = rope_parameters.get("rope_theta", self.rope_theta)
            if float(nested_theta) != self.rope_theta:
                raise ValueError("Flat rope_theta conflicts with MRoPE rope_parameters")
            self.rope_parameters["rope_theta"] = self.rope_theta
            validate_mrope_parameters(self.qk_rope_head_dim, self.rope_parameters)
            if self.attention_type != "mla":
                raise ValueError(
                    "M-RoPE is wired through hy4's MLA attention; set attention_type='mla'"
                )
            missing = [
                name
                for name in (
                    "image_start_token_id",
                    "image_end_token_id",
                    "image_newline_token_id",
                )
                if getattr(self, name) is None
            ]
            if missing and self.position_provider != "provided":
                raise ValueError(f"Hy4 MRoPE position preparation requires {', '.join(missing)}")

        # hy4 ships qk_head_dim explicitly; it is derived, so only cross-check it.
        qk_head_dim = kwargs.get("qk_head_dim")
        if (
            qk_head_dim is not None
            and int(qk_head_dim) != self.qk_nope_head_dim + self.qk_rope_head_dim
        ):
            raise ValueError(
                f"qk_head_dim={qk_head_dim} disagrees with qk_nope_head_dim + "
                f"qk_rope_head_dim = {self.qk_nope_head_dim + self.qk_rope_head_dim}"
            )

    def _validate_indexer(self) -> None:
        if self.index_topk is not None:
            if self.attention_type != "mla":
                raise ValueError("index_topk (DSA) requires attention_type='mla'")
            if self.q_lora_rank is None:
                raise ValueError(
                    "index_topk (DSA) scores from the LoRA q residual; set q_lora_rank"
                )
        # Only an explicit kernel backend is held to the kernels' constraints; "auto"
        # means "use them where they fit", and falls back to torch where they do
        # not (see hy4_mla.resolve_dsa_backend and glm53_mla.resolve_dsa_backend).
        if is_dsa_kernel(self.dsa_backend):
            # Same constraints the MTP head enforces: the sparse-MLA kernel runs
            # the absorbed form with d_v pinned to 512, and it is a *sparse*
            # kernel — it only ever reads a key list, from the drafter's own DSA
            # indexer or from the target indexer's candidates.
            if self.attention_type not in TARGET_MLA_ROPE_DIMS:
                raise ValueError(
                    f"dsa_backend={self.dsa_backend!r} requires attention_type={_TARGET_MLA_TYPES}"
                )
            if self.index_topk is None and self.target_index_layer is None:
                raise ValueError(
                    f"dsa_backend={self.dsa_backend!r} reads keys from an index list; set index_topk "
                    "(the drafter's DSA indexer) or target_index_layer (the target's)"
                )
            if self.index_topk is not None and self.target_index_layer is not None:
                raise ValueError(
                    f"with dsa_backend={self.dsa_backend!r}, index_topk and target_index_layer would "
                    "both pick the context keys; set one"
                )
            rope = TARGET_MLA_ROPE_DIMS[self.attention_type]
            width_name = "head_dim" if self.attention_type == "dsv41_mla" else "kv_lora_rank"
            width = (
                getattr(self, "head_dim", None) if width_name == "head_dim" else self.kv_lora_rank
            )
            if width != 512 or self.qk_rope_head_dim != rope:
                raise ValueError(
                    f"{self.dsa_backend} sparse MLA with attention_type={self.attention_type!r} requires "
                    f"{width_name}=512 and qk_rope_head_dim={rope}"
                )
        if self.indexer_types is not None:
            unknown = {str(t) for t in self.indexer_types} - set(INDEXER_TYPES)
            if unknown:
                raise ValueError(
                    f"indexer_types entries must be in {INDEXER_TYPES}, got {unknown}"
                )
            if len(self.indexer_types) < self.num_hidden_layers:
                raise ValueError(
                    f"indexer_types has {len(self.indexer_types)} entries for "
                    f"{self.num_hidden_layers} layers"
                )
            schedule = [str(t) for t in self.indexer_types[: self.num_hidden_layers]]
            # "shared" borrows the most recent "full" layer's indexer, so the
            # schedule has to open with one.
            if schedule[0] == "shared":
                raise ValueError(
                    "indexer_types[0] is 'shared', but no earlier layer owns an indexer to borrow"
                )
            if "shared" in schedule and (self.attention_type != "mla" or self.index_topk is None):
                raise ValueError(
                    "indexer_types asks layers to share a DSA indexer, but this config "
                    "builds none: sharing needs attention_type='mla' and index_topk"
                )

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

"""Qwen4's hyper-connection (``hc_*``), the residual-stream scheme its layers use.

**This is not DeepSeek-V4.1's mHC.** ``angelspec/models/draft/dsv41_mhc.py``
implements a doubly-stochastic ``comb`` matrix through Sinkhorn iterations on a
``fn`` projection plus ``scale``/``base``; Qwen4 instead uses a low-rank mix plus a
per-copy inject gate, and has no ``scale``/``base`` parameters at all. Loading one
into the other's module is silently wrong, so this module exists separately.

Qwen4's shapes (``hc_count=4``, ``hidden_size=2048``, ``hc_lowrank=256``):

    hc_norm.weight                    [hc_count * hidden_size] = [8192]
    input_mix_weight_down.weight      [hc_lowrank, hc*H]      = [256, 8192]
    input_mix_weight_up.weight        [hc*H, hc_lowrank]      = [8192, 256]
    block_inject_weight.weight        [hc_count, hc*H]        = [4, 8192]

The maths, transcribed from sglang's ``layers/hyperconnection.py``
(``_mix_compute`` / ``_combine_compute``), where ``H = hidden_size``, ``hc = hc_count``:

    # collapse hc copies into one:
    n     = hc_norm(h)                       # per-branch Gemma RMSNorm over hc*H
    mix   = sigmoid( up( silu( down(n) / hc ) ) )     # [*, hc*H]
    x     = (mix * n.view(*, hc, H)).mean(dim=-2)      # [*, H]

    # expand one back into hc copies (residual + injection):
    inj   = 2 * sigmoid( block_inject(n) / hc )        # [*, hc]
    out   = h.view(*, hc, H) + block_out[..., None] * inj[..., None]

Two details that matter and are easy to get wrong:

* ``hc_norm`` is a **grouped** RMSNorm: one weight per element of the hc*H
  vector (not shared across copies), so it normalizes as a single vector of width
  hc*H and then multiplies by a length-hc*H weight. sglang's ``GroupedGemmaRMSNorm``
  weight layout is per-branch, which for ``hc_per_branch_norm=True`` is exactly one
  weight per element.
* The divide-by-``hc`` inside ``silu`` and inside the sigmoid are both present in
  sglang; dropping either changes the gate's operating point.

Text-only drafting never carries images or the PLE side-channel, so the
``ple_batch`` / MTP extra-stream branches in sglang's forward are not reproduced:
the drafter reads the residual stream the target wrote, and this module is what
walks hc copies of it.
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class Qwen4GemmaRMSNorm(nn.Module):
    """Qwen4's per-head norm: RMS over the last axis scaled by ``1 + weight``.

    sglang builds every one of Qwen4's per-head norms as a ``GemmaRMSNorm``
    (``layers/layernorm.py``): ``self_attn.q_norm`` / ``k_norm`` and the QSA
    indexer's ``q_layernorm`` / ``k_layernorm``. The stored weight is therefore
    the *offset* from 1, and the checkpoint's values sit around +0.5, not 1.0.
    A plain ``weight * x`` norm reads the same tensor and scales every head by
    about half -- measured on layer 19's ``k_norm`` as a 2.78x RMS gap -- with no
    shape error to warn about it.

    ``weight`` starts at zeros, which is the identity, so an uninitialized module
    passes a correct-looking activation through until the checkpoint is loaded.
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x_float = x.to(torch.float32)
        variance = x_float.pow(2).mean(dim=-1, keepdim=True)
        x_norm = x_float * torch.rsqrt(variance + self.variance_epsilon)
        return (x_norm * (1.0 + self.weight.to(torch.float32))).to(input_dtype)


class Qwen4GroupedRMSNorm(nn.Module):
    """Gemma-style RMSNorm applied per branch over a ``group_size``-wide slice.

    This reproduces sglang's ``GroupedGemmaRMSNorm`` with ``group_size == hidden_size``
    (the ``hc_per_branch_norm=True`` case Qwen4 uses). Two things differ from a
    plain RMSNorm and each is a silent-numerics bug if missed:

    * **Per-branch RMS.** The ``hc*H`` vector is viewed as ``hc`` groups of ``H`` and
      RMS is taken *within* each group, not across the whole ``hc*H`` axis. Copies
      of the residual stream normalize independently.
    * **Gemma scale.** The stored weight multiplies as ``1 + weight``, and Qwen4's
      ``hc_norm`` checkpoint is *zeros*, so the initial scaling is exactly 1. A plain
      ``weight * x`` would zero the whole stream.

    The weight is laid out as one value per element of the ``hc*H`` vector, matching
    the checkpoint's ``[hc*H]`` shape.
    """

    def __init__(self, dim: int, eps: float = 1e-6, group_size: Optional[int] = None):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim))
        self.variance_epsilon = eps
        self.group_size = group_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x_float = x.to(torch.float32)
        if self.group_size is None:
            variance = x_float.pow(2).mean(dim=-1, keepdim=True)
            x_norm = x_float * torch.rsqrt(variance + self.variance_epsilon)
        else:
            grouped = x_float.reshape(
                *x_float.shape[:-1], x_float.shape[-1] // self.group_size, self.group_size
            )
            variance = grouped.pow(2).mean(dim=-1, keepdim=True)
            x_norm = (grouped * torch.rsqrt(variance + self.variance_epsilon)).flatten(-2)
        return (x_norm * (1.0 + self.weight.to(torch.float32))).to(input_dtype)


class Qwen4HyperConnection(nn.Module):
    """One Qwen4 ``*_hyper_connection`` block: ``mix`` collapses, ``combine`` re-injects.

    A drafter layer uses the pair around its attention (and around its MLP) exactly
    as Qwen4's own layer does — see ``Qwen4ExpLayerExtensionMixin`` in sglang and the
    ``hc_norms(...)`` context manager in the model forward.
    """

    def __init__(
        self,
        hidden_size: int,
        hc_count: int = 4,
        hc_lowrank: int = 256,
        rms_norm_eps: float = 1e-6,
        use_mix: bool = True,
        use_combine: bool = True,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.hc_count = int(hc_count)
        self.hc_lowrank = int(hc_lowrank)
        width = self.hc_count * self.hidden_size

        # Per-branch normalization: each of the hc copies is an independent stream, and
        # Qwen4 normalizes within the hidden_size of a copy, not across hc*H.
        self.hc_norm = Qwen4GroupedRMSNorm(
            width, eps=rms_norm_eps, group_size=self.hidden_size
        )

        if use_mix:
            self.input_mix_weight_down = nn.Linear(width, self.hc_lowrank, bias=False)
            self.input_mix_weight_up = nn.Linear(self.hc_lowrank, width, bias=False)
        else:
            self.input_mix_weight_down = None
            self.input_mix_weight_up = None

        if use_combine:
            self.block_inject_weight = nn.Linear(width, self.hc_count, bias=False)
        else:
            self.block_inject_weight = None

    def mix(self, hyper_input: torch.Tensor) -> torch.Tensor:
        """``[..., hc*H]`` hc copies -> ``[..., H]`` a single collapsed stream."""
        if self.input_mix_weight_down is None:
            raise RuntimeError("this Qwen4HyperConnection was built with use_mix=False")
        hc, H = self.hc_count, self.hidden_size
        n = self.hc_norm(hyper_input)
        mix = F.silu(self.input_mix_weight_down(n) / hc)
        mix = torch.sigmoid(self.input_mix_weight_up(mix))  # [*, hc*H]
        # Both factors must be viewed as (hc, H) before the weighted mean; without the
        # unflatten on ``mix`` the batch dim lines up against 8192 and the shape blows up.
        return (mix.unflatten(-1, (hc, H)) * n.unflatten(-1, (hc, H))).mean(dim=-2)

    def combine(self, block_output: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        """``[..., H]`` block output -> ``[..., hc*H]`` re-injected into hc copies."""
        if self.block_inject_weight is None:
            raise RuntimeError("this Qwen4HyperConnection was built with use_combine=False")
        hc, H = self.hc_count, self.hidden_size
        n = self.hc_norm(residual)
        inject = 2 * torch.sigmoid(self.block_inject_weight(n) / hc)  # [..., hc]
        R = residual.unflatten(-1, (hc, H))
        return (R + block_output.unsqueeze(-2) * inject.unsqueeze(-1)).flatten(-2)

    def forward(self, hyper_input: torch.Tensor) -> torch.Tensor:
        """Mix only: what a layer's attention path needs before its projections."""
        return self.mix(hyper_input)


class Qwen4HyperConnectionPair(nn.Module):
    """The ``(attn, mlp)`` hyper-connection pair of one Qwen4 decoder layer.

    Qwen4's per-layer forward wraps attention and MLP each in one of these, with the
    norms chained: the MLP's ``hc_norm`` is fed the attention block's output, and the
    result's norm rides into the next layer. This class keeps both halves and the
    documented call order so the drafter does not have to re-derive it.
    """

    def __init__(
        self,
        hidden_size: int,
        hc_count: int = 4,
        hc_lowrank: int = 256,
        rms_norm_eps: float = 1e-6,
    ):
        super().__init__()
        self.attn_hyper_connection = Qwen4HyperConnection(
            hidden_size, hc_count, hc_lowrank, rms_norm_eps, use_mix=True, use_combine=True
        )
        self.mlp_hyper_connection = Qwen4HyperConnection(
            hidden_size, hc_count, hc_lowrank, rms_norm_eps, use_mix=True, use_combine=True
        )

    def forward(
        self,
        hyper_input: torch.Tensor,
        attn_fn,
        mlp_fn,
    ) -> torch.Tensor:
        """Run attention then MLP, each wrapped by its own hyper-connection."""
        attn_out = attn_fn(self.attn_hyper_connection.mix(hyper_input))
        residual = self.attn_hyper_connection.combine(attn_out, hyper_input)
        mlp_out = mlp_fn(self.mlp_hyper_connection.mix(residual))
        return self.mlp_hyper_connection.combine(mlp_out, residual)


def build_qwen4_hyper_connection(config, role: str = "attn") -> Qwen4HyperConnection:
    """Builder matching the ``attn_`` / ``mlp_`` prefix of a Qwen4 checkpoint."""
    if role not in ("attn", "mlp"):
        raise ValueError(f"role must be 'attn' or 'mlp', got {role!r}")
    return Qwen4HyperConnection(
        hidden_size=int(config.hidden_size),
        hc_count=int(getattr(config, "hc_count", 4)),
        hc_lowrank=int(getattr(config, "hc_lowrank", 256)),
        rms_norm_eps=float(getattr(config, "rms_norm_eps", 1e-6)),
    )

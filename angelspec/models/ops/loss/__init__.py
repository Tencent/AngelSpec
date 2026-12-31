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

"""Loss entry points. Keep the original ``ops.loss`` imports available.

Shared CE/KL/TV primitives live in ``distillation``. ``dflash_objective`` routes
training through the projections and reductions in ``dflash``. ``dspark``
adds the confidence objective. MTP and OPD use ``mtp`` and ``opd``.
"""

from angelspec.models.ops.loss.distillation import (  # noqa: F401
    _ce_from_logits,
    _compiled_ce_from_logits,
    _forward_kl_from_logits,
    _GatherLastDim,
    _kl_full,
    _kl_topk_variant_a,
    _kl_variant_b,
    _single_step_terms,
    _softmax_from_logits,
    compiled_forward_kl_loss,
    compiled_forward_kl_loss_from_hs,
    compiled_sum_forward_kl_loss,
    compiled_sum_forward_kl_loss_from_hs,
    lk_tv_kl_per_pos,
)
from angelspec.models.ops.loss.mtp import mtp_loss_chunk_rows, mtp_loss_from_hs
from angelspec.models.ops.loss.opd import (  # noqa: F401 - historical metric keys
    _OPD_METRIC_KEYS,
    opd_two_stream_kl_from_hs,
)

__all__ = [
    "compiled_forward_kl_loss",
    "compiled_forward_kl_loss_from_hs",
    "compiled_sum_forward_kl_loss",
    "compiled_sum_forward_kl_loss_from_hs",
    "lk_tv_kl_per_pos",
    "mtp_loss_chunk_rows",
    "mtp_loss_from_hs",
    "opd_two_stream_kl_from_hs",
]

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

import os

from transformers import AutoTokenizer

from angelspec.utils.hf_config_registry import register_extra_hf_configs
from angelspec.utils.logging import logger

# A checkpoint may ship its tokenizer only in a slow form (Qwen4's tiktoken-based
# Qwen4Tokenizer) and keep a fast ``tokenizer.json`` build under this directory.
_COMPAT_TOKENIZER_DIR = "tokenizer-compat"


def load_tokenizer(name_or_path: str, **kwargs):
    register_extra_hf_configs()
    kwargs.setdefault("use_fast", True)
    tokenizer = AutoTokenizer.from_pretrained(name_or_path, **kwargs)
    if getattr(tokenizer, "is_fast", True):
        return tokenizer

    # The loss mask is computed from the tokenizer's offset mapping, which a slow
    # tokenizer cannot return; without it every conversation dies with a bare
    # AttributeError inside the tokenizing worker pool.
    compat_path = os.path.join(name_or_path, _COMPAT_TOKENIZER_DIR)
    if not os.path.isfile(os.path.join(compat_path, "tokenizer.json")):
        return tokenizer

    compat = AutoTokenizer.from_pretrained(compat_path, **kwargs)
    if not getattr(compat, "is_fast", False):
        return tokenizer
    logger.info(
        "Tokenizer %s is not a fast tokenizer; using %s so offset mapping is available",
        type(tokenizer).__name__,
        compat_path,
    )
    return compat


def get_assistant_token_ids(
    args,
) -> tuple[list[int] | None, list[int] | None, int]:
    """Derive assistant_header_ids, end_token_ids, and skip_after_header.

    Returns:
        (header_ids, end_ids, skip_after_header) where skip_after_header is the
        number of trailing-newline tokens stripped from the header to avoid BPE
        merge issues. Pass this to ``compute_assistant_loss_mask`` so it skips
        the formatting newline after the role name.
    """
    from angelspec.data.template import TEMPLATE_REGISTRY

    chat_template_name = getattr(args, "chat_template", None)
    if not chat_template_name:
        return None, None, 0

    template = TEMPLATE_REGISTRY.get(chat_template_name)
    if not template.assistant_header or not template.end_of_turn_token:
        return None, None, 0

    tokenizer = load_tokenizer(args.target_model_path, trust_remote_code=True)

    full_ids = tokenizer.encode(template.assistant_header, add_special_tokens=False)
    header_text = template.assistant_header.rstrip("\n")
    stripped_ids = tokenizer.encode(header_text, add_special_tokens=False)
    # BPE tokenizers may merge the header's trailing \n with content-leading
    # newlines into a single multi-char token, breaking subsequence matching.
    # We tokenize without the trailing \n and tell the mask function to skip
    # the newline token(s) that follow.
    skip_after_header = len(full_ids) - len(stripped_ids)

    end_token_ids = tokenizer.encode(template.end_of_turn_token, add_special_tokens=False)
    logger.info(
        f"Assistant loss mask token IDs: header={stripped_ids}, end={end_token_ids}, "
        f"skip_after_header={skip_after_header}"
    )
    return stripped_ids, end_token_ids, skip_after_header

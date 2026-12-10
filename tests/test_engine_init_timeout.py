"""The engine init timeout reads the key the config actually produces.

``inference.sglang.init_timeout`` flattens to ``sglang_init_timeout``. A lookup
built from the bare engine type asked for ``sgl_init_timeout`` on an sgl run, a
key no config section sets, so every sgl run waited the default instead.
"""

from types import SimpleNamespace

import pytest

from angelspec.train_entry import _engine_init_timeout


def _args(engine_type, **overrides):
    args = SimpleNamespace(inference_engine_type=engine_type)
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def test_sgl_reads_the_flattened_sglang_key():
    assert _engine_init_timeout(_args("sgl", sglang_init_timeout=1800)) == 1800


def test_vllm_reads_its_own_key():
    assert _engine_init_timeout(_args("vllm", vllm_init_timeout=900)) == 900


def test_an_sgl_run_without_the_key_falls_back_to_the_default():
    # sgl_init_timeout is not a config key; it must not shadow the real one.
    args = _args("sgl", sglang_init_timeout=1200, sgl_init_timeout=5)
    assert _engine_init_timeout(args) == 1200


@pytest.mark.parametrize("engine_type", ["sgl", "vllm", "hf"])
def test_unset_keeps_the_previous_default(engine_type):
    assert _engine_init_timeout(_args(engine_type)) == 300
    assert _engine_init_timeout(_args(engine_type), default=600) == 600

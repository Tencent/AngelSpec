import json
import os
import tempfile
import unittest

from transformers import AutoConfig

from angelspec.utils.hf_config_registry import register_extra_hf_configs

# The fields AngelSpec reads off the target through AutoConfig: the trainer sizes
# the teacher head from hidden_size / vocab_size, and the engine sizes its transfer
# tensors from hidden_size. layer_types is rewritten by transformers' text config
# ("full_attention" -> "indexed_attention"), which is why the target-reuse modules
# read the raw config.json instead of this.
_TEXT_CONFIG = {
    "model_type": "qwen4_moe_text",
    "hidden_size": 2048,
    "num_hidden_layers": 40,
    "vocab_size": 248320,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "moe_intermediate_size": 512,
    "shared_expert_intermediate_size": 512,
    "hc_count": 4,
    "hc_lowrank": 256,
    "partial_rotary_factor": 0.25,
    "layer_types": ["linear_attention"] * 3 + ["full_attention"] + ["linear_attention"] * 36,
}


class TestQwen4HFConfig(unittest.TestCase):
    def setUp(self):
        register_extra_hf_configs()
        self._dir = tempfile.TemporaryDirectory()
        with open(os.path.join(self._dir.name, "config.json"), "w") as f:
            json.dump(
                {
                    "model_type": "qwen4_moe",
                    "tie_word_embeddings": False,
                    "text_config": dict(_TEXT_CONFIG),
                    "vision_config": {"model_type": "qwen4_moe_vision"},
                },
                f,
            )

    def tearDown(self):
        self._dir.cleanup()

    def test_a_qwen4_moe_checkpoint_resolves_without_sglang(self):
        config = AutoConfig.from_pretrained(self._dir.name)
        text = config.text_config
        self.assertEqual(text.hidden_size, 2048)
        self.assertEqual(text.vocab_size, 248320)
        self.assertEqual(text.num_hidden_layers, 40)
        self.assertEqual(text.num_experts, 256)
        self.assertEqual(text.num_experts_per_tok, 8)
        self.assertEqual(text.hc_count, 4)
        self.assertFalse(text.tie_word_embeddings)
        # The engine looks for hidden_size on the top level first and falls back to
        # text_config; a wrapper that exposed a stale top-level copy would win there.
        self.assertIsNone(getattr(config, "hidden_size", None))

    def test_the_alias_does_not_leak_the_checkpoint_names_into_the_text_config(self):
        text = AutoConfig.from_pretrained(self._dir.name).text_config
        # The nested config must come out under the registered class's name, not the
        # checkpoint's: a reader that looks a text config up by model_type has to
        # find the class that actually built it.
        self.assertNotEqual(text.model_type, "qwen4_moe_text")


if __name__ == "__main__":
    unittest.main()

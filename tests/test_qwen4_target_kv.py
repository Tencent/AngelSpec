"""A target with ``mrope_section`` that is not a Hy4 checkpoint gets text positions.

``PositionRecipe`` rebuilds M-RoPE positions from the token ids that mark Hy4's image
and video spans, so ``target_rope()`` only builds one for a Hy4 checkpoint. Qwen4-35B-A3B
declares an ``mrope_section`` (it is a multimodal model) but names only two of the seven
fields the recipe reads (``image_token_id`` / ``video_token_id``, its own vision
placeholders); the five span-boundary ids used to fall back to Hy4's defaults. Those are
ordinary words in Qwen4's vocabulary, so a text sample containing one of them was read as
an unclosed image or video span and raised — which is how the DFly2 run on
Open-PerfectBlend died at step 638 (one conversation in 94,044 contained token 120122).

For text the 1D table is not an approximation of the M-RoPE one: a text-only request has
the same position on all three axes, and then both tables are elementwise equal.
"""

import logging
import os
import unittest

import torch

from angelspec.data.positions import PositionRecipe, build_position_ids
from angelspec.models.draft.dflash import _rotate_half
from angelspec.models.draft.llama3_eagle import LlamaRotaryEmbedding
from angelspec.models.ops.mrope import MRotaryEmbedding
from angelspec.models.target.target_indexer import (
    _ROPE_TABLE_LEN,
    target_cos_sin,
    target_positions,
    target_rope,
)

MODEL_PATH = os.environ.get("QWEN4_MODEL_PATH", "/data2/models/Qwen/Qwen4-35B-A3B")
HAS_CHECKPOINT = os.path.isfile(os.path.join(MODEL_PATH, "config.json"))

#: Hy4's default span-boundary ids, as ``PositionRecipe`` spells them. In Qwen4's
#: vocabulary 120122 / 120123 are the words "有其" and "收费站".
HY4_VIDEO_START, HY4_VIDEO_END = 120122, 120123

QWEN4_ROPE = {
    "mrope_interleaved": True,
    "mrope_section": [11, 11, 10],
    "partial_rotary_factor": 0.25,
    "rope_theta": 10000000,
    "rope_type": "default",
}


def qwen4_config():
    """A Qwen4-shaped target config: mrope_section, two vision ids, no Hy4 span ids."""
    return {
        "model_type": "qwen4_moe",
        "image_token_id": 248056,
        "video_token_id": 248057,
        "vision_start_token_id": 248053,
        "vision_end_token_id": 248054,
        "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": 32,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "partial_rotary_factor": 0.25,
            "rms_norm_eps": 1e-6,
            "num_hidden_layers": 3,
            "layer_types": ["full_attention"] * 3,
            "rope_parameters": dict(QWEN4_ROPE),
        },
    }


def hy4_config():
    return {
        "model_type": "hy_v4_flash",
        "rope_parameters": {
            "rope_theta": 1e7,
            "rope_type": "default",
            "mrope_section": [2, 1, 1],
            "mrope_interleaved": True,
        },
    }


class TestTargetRopeFamily(unittest.TestCase):
    def test_qwen4_gets_1d_rope_and_no_recipe(self):
        rotary, recipe = target_rope(qwen4_config(), 4, 1)
        self.assertIsInstance(rotary, LlamaRotaryEmbedding)
        self.assertIsNone(recipe)
        self.assertEqual(rotary.base, 1e7)
        self.assertEqual(rotary.dim, 4)

    def test_hy4_keeps_mrope_and_the_recipe(self):
        rotary, recipe = target_rope(hy4_config(), 8, None)
        self.assertIsInstance(rotary, MRotaryEmbedding)
        self.assertEqual(recipe, PositionRecipe())

    def test_a_hy4_vl_wrapper_is_recognised_by_its_text_config(self):
        """vLLM resolves the checkpoint to its VL config; text_config keeps hy_v4_flash."""
        config = {
            "model_type": "hy_v4_flash_vl",
            "text_config": dict(hy4_config(), model_type="hy_v4_flash"),
        }
        rotary, recipe = target_rope(config, 8, None)
        self.assertIsInstance(rotary, MRotaryEmbedding)
        self.assertEqual(recipe, PositionRecipe())

    def test_a_non_hy4_target_says_so_once(self):
        with self.assertLogs("angelspec.models.target.target_indexer", logging.WARNING) as log:
            target_rope(qwen4_config(), 4, 1)
        self.assertEqual(len(log.records), 1)
        self.assertIn("qwen4_moe", log.output[0])
        self.assertIn("text-only", log.output[0])

    def test_a_target_without_mrope_section_is_unchanged(self):
        config = qwen4_config()
        del config["text_config"]["rope_parameters"]["mrope_section"]
        with self.assertNoLogs("angelspec.models.target.target_indexer", logging.WARNING):
            rotary, recipe = target_rope(config, 4, 1)
        self.assertIsInstance(rotary, LlamaRotaryEmbedding)
        self.assertIsNone(recipe)


class TestTextTablesAreIdentical(unittest.TestCase):
    """Why 1D positions are exact for text, not an approximation."""

    def _tables(self, rope, length=37, dim=64):
        positions = torch.arange(length)[None, None, :].expand(1, 3, -1).contiguous()
        mrope = MRotaryEmbedding(dim, rope)
        m_cos, m_sin = mrope(torch.zeros(1), positions)
        # MRotaryEmbedding mixes the three axes and returns [B, L, dim], one row per
        # token: the axis is not a dimension of its output, so it is not indexed here.
        flat = LlamaRotaryEmbedding(
            dim, max_position_embeddings=_ROPE_TABLE_LEN, base=rope["rope_theta"]
        )
        t_cos, t_sin = flat(torch.zeros(1), seq_len=length)
        return (m_cos[0], m_sin[0]), (t_cos[0, 0], t_sin[0, 0])

    def test_interleaved_mrope_equals_1d_for_text(self):
        (m_cos, m_sin), (t_cos, t_sin) = self._tables(QWEN4_ROPE)
        self.assertTrue(torch.equal(m_cos, t_cos))
        self.assertTrue(torch.equal(m_sin, t_sin))

    def test_sectioned_mrope_equals_1d_for_text(self):
        rope = {"rope_theta": 1e7, "rope_type": "default", "mrope_section": [12, 10, 10]}
        (m_cos, m_sin), (t_cos, t_sin) = self._tables(rope)
        self.assertTrue(torch.equal(m_cos, t_cos))
        self.assertTrue(torch.equal(m_sin, t_sin))

    def test_both_paths_give_the_same_cos_sin_through_target_cos_sin(self):
        """The two target paths, driven the way the target modules drive them."""
        config = qwen4_config()
        ids = torch.tensor([[5, 6, 7, 8, 9, 6, 7]])
        # dim 64: Qwen4 rotates 0.25 of its 256-wide head, and mrope_section [11, 11, 10]
        # sums to 32 = 64 / 2, which validate_mrope_parameters requires.
        flat, flat_recipe = target_rope(config, 64, 1)
        mrope, mrope_recipe = MRotaryEmbedding(64, QWEN4_ROPE), PositionRecipe()
        self.assertIsNone(flat_recipe)
        # target_cos_sin returns [B, L, dim] on either path (the M-RoPE axis is mixed).
        flat_cos, flat_sin = target_cos_sin(
            flat, flat_recipe, target_positions(ids, flat_recipe, None), ids.shape[1]
        )
        mrope_cos, mrope_sin = target_cos_sin(
            mrope, mrope_recipe, target_positions(ids, mrope_recipe, None), ids.shape[1]
        )
        self.assertTrue(torch.equal(flat_cos, mrope_cos))
        self.assertTrue(torch.equal(flat_sin, mrope_sin))


class TestTheSampleThatCrashedTheRun(unittest.TestCase):
    """A text sample holding one unpaired Hy4 boundary id, as it reaches Qwen4TargetKV."""

    IDS = torch.tensor([[1000] * 11 + [HY4_VIDEO_START] + [1001] * 12])

    def test_the_hy4_recipe_reads_it_as_an_unclosed_video_span(self):
        with self.assertRaisesRegex(ValueError, "Unclosed or unmatched video boundary"):
            build_position_ids(self.IDS, PositionRecipe())

    def test_qwen4_reads_it_as_text(self):
        _, recipe = target_rope(qwen4_config(), 4, 1)
        positions = target_positions(self.IDS, recipe, None)
        self.assertEqual(positions.shape, (1, self.IDS.shape[1]))
        self.assertTrue(torch.equal(positions, torch.arange(self.IDS.shape[1]).expand(1, -1)))


@unittest.skipUnless(HAS_CHECKPOINT, f"Qwen4 checkpoint not found at {MODEL_PATH}")
class TestAgainstTheQwen4Checkpoint(unittest.TestCase):
    """The real config, and Qwen4TargetKV on the ids that used to raise."""

    @classmethod
    def setUpClass(cls):
        from angelspec.models.target.qwen4_kv import Qwen4TargetKV
        from angelspec.models.target.target_indexer import load_target_config

        cls.config = load_target_config(MODEL_PATH)
        cls.layer = 19  # a full-attention layer, the one the DFly2 drafter reuses
        cls.module = Qwen4TargetKV(cls.config, cls.layer)
        generator = torch.Generator().manual_seed(0)
        with torch.no_grad():
            for param in cls.module.parameters():
                param.copy_(torch.randn(param.shape, generator=generator) * 0.1)
        cls.module.float()

    def test_the_real_config_names_only_two_of_the_recipe_fields(self):
        text = self.config["text_config"]
        named = [
            key
            for key in vars(PositionRecipe())
            if key.endswith("token_id") and (key in self.config or key in text)
        ]
        self.assertEqual(sorted(named), ["image_token_id", "video_token_id"])
        self.assertNotIn("video_start_token_id", self.config)
        self.assertNotIn("video_start_token_id", text)

    def test_target_rope_builds_no_recipe_for_the_real_config(self):
        rotary, recipe = target_rope(self.config, self.module.rotary_dim, self.layer)
        self.assertIsInstance(rotary, LlamaRotaryEmbedding)
        self.assertIsNone(recipe)
        self.assertEqual(rotary.base, 1e7)
        self.assertEqual(rotary.dim, 64)

    def test_kv_on_the_crashing_ids_matches_an_independent_derivation(self):
        ids = TestTheSampleThatCrashedTheRun.IDS
        length = ids.shape[1]
        hidden = torch.randn(1, length, self.module.hidden_size, generator=torch.Generator().manual_seed(1))
        with torch.no_grad():
            k, v = self.module.kv(hidden, ids)
        self.assertEqual(tuple(k.shape), (1, 2, length, 256))
        self.assertTrue(torch.isfinite(k).all())

        # k = k_norm(k_proj(h)), first 64 dims rotated by the 1D table at arange(L).
        with torch.no_grad():
            raw = self.module.k_proj(hidden).view(1, length, 2, 256)
            normed = self.module.k_norm(raw)
        inv_freq = 1.0 / (1e7 ** (torch.arange(0, 64, 2).double() / 64))
        angles = torch.arange(length).double()[:, None] * inv_freq[None, :]
        cos = torch.cat([angles.cos(), angles.cos()], -1)[None, :, None, :]
        sin = torch.cat([angles.sin(), angles.sin()], -1)[None, :, None, :]
        rot, rest = normed[..., :64].double(), normed[..., 64:].double()
        expected = torch.cat([rot * cos + _rotate_half(rot) * sin, rest], -1).transpose(1, 2)
        torch.testing.assert_close(k.double(), expected, rtol=1e-5, atol=1e-5)

    def test_a_qwen4_vision_placeholder_is_ordinary_text_too(self):
        """Text positions do not look at Qwen4's own image token; it is out of scope here."""
        ids = torch.tensor([[1000] * 5 + [self.config["image_token_id"]] + [1001] * 5])
        positions = target_positions(ids, self.module._position_recipe, None)
        self.assertTrue(torch.equal(positions, torch.arange(ids.shape[1]).expand(1, -1)))


if __name__ == "__main__":
    unittest.main()

"""Low-rank logit correction, slot alignment and confidence-head training."""

import os
import unittest
from unittest import mock

import torch
import torch.nn.functional as F

from angelspec.models.dflash import DFlashModel
from angelspec.models.draft.dflash import DFlashConfig, DFlashDraftModel
from angelspec.models.draft.dfly2 import DFly2Config, DFly2DraftModel
from angelspec.models.draft.dspark import DSparkConfig, DSparkDraftModel
from angelspec.models.dspark import DSparkModel
from angelspec.models.heads.serial import (
    HiddenStatesCorrection,
    LogitCorrection,
    factorize_hidden_correction_readout,
)

H, I, V = 64, 48, 160
EPS = 1e-6
COPIED = ("hidden_norm.weight", "embed_norm.weight", "gate_proj.weight", "up_proj.weight")


def _hidden_correction(seed=0):
    torch.manual_seed(seed)
    hc = HiddenStatesCorrection(H, H, I, EPS).double()
    with torch.no_grad():
        hc.down_proj.weight.normal_(std=0.05)
        hc.hidden_norm.weight.uniform_(0.5, 1.5)
        hc.embed_norm.weight.uniform_(0.5, 1.5)
    return hc


def _logit_correction_from(hc, lm_head, rank, balanced=True, num_slots=None):
    lc = LogitCorrection(H, H, I, rank, V, EPS, num_slots=num_slots).double()
    down, out, _ = factorize_hidden_correction_readout(
        lm_head, hc.down_proj.weight, rank, balanced=balanced
    )
    state = {name: hc.state_dict()[name] for name in COPIED}
    state.update({"down_proj.weight": down.double(), "out_proj.weight": out.double()})
    lc.load_state_dict(state, strict=False)
    return lc


class TestFactorization(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(1)
        self.lm_head = torch.randn(V, H, generator=g, dtype=torch.float64)
        self.h = torch.randn(10, H, generator=g, dtype=torch.float64)
        self.e = torch.randn(10, H, generator=g, dtype=torch.float64)

    def test_full_rank_matches_hidden_correction(self):
        hc = _hidden_correction()
        reference = F.linear(hc(self.h, self.e), self.lm_head)
        base = F.linear(self.h, self.lm_head)
        for balanced in (True, False):
            lc = _logit_correction_from(hc, self.lm_head, rank=I, balanced=balanced)
            logits = lc(base, self.h, self.e)
            err = ((logits - reference).norm() / (reference - base).norm()).item()
            self.assertLess(err, 1e-5, f"balanced={balanced}")

    def test_truncation_is_best_rank_r(self):
        hc = _hidden_correction()
        readout = self.lm_head @ hc.down_proj.weight
        u, s, vh = torch.linalg.svd(readout, full_matrices=False)
        for rank in (4, 16):
            down, out, spectrum = factorize_hidden_correction_readout(
                self.lm_head, hc.down_proj.weight, rank
            )
            best = (u[:, :rank] * s[:rank]) @ vh[:rank]
            self.assertTrue(torch.allclose(out.double() @ down.double(), best, atol=1e-4))
            self.assertTrue(torch.allclose(spectrum.double(), s, atol=1e-3, rtol=1e-4))
            self.assertTrue(
                torch.allclose(down.double().norm(dim=1), out.double().norm(dim=0), rtol=1e-4)
            )

    def test_split_columns_match_fused(self):
        lc = _logit_correction_from(_hidden_correction(), self.lm_head, rank=8)
        h_norm, e_norm = lc.hidden_norm(self.h), lc.embed_norm(self.e)
        fused = torch.cat([h_norm, e_norm], dim=-1)
        for proj in (lc.gate_proj, lc.up_proj):
            w = proj.weight
            split = F.linear(h_norm, w[:, :H]) + F.linear(e_norm, w[:, H:])
            self.assertTrue(torch.allclose(split, proj(fused), atol=1e-10))


class TestLogitCorrectionModule(unittest.TestCase):
    def test_starts_at_zero(self):
        lc = LogitCorrection(H, H, I, 8, V, EPS)
        logits = torch.randn(3, 5, V)
        out = lc(logits, torch.randn(3, 5, H), torch.randn(3, 5, H))
        self.assertTrue(torch.equal(out, logits))

    def test_slot_scale(self):
        lc = LogitCorrection(H, H, I, 8, V, EPS, num_slots=3)
        with torch.no_grad():
            lc.out_proj.weight.normal_()
            lc.slot_scale.copy_(torch.tensor([0.0, 1.0, 2.0]))
        h, e = torch.randn(3, H), torch.randn(3, H)
        base = torch.zeros(3, V)
        corr = lc(base, h, e, torch.tensor([1, 1, 1]))
        out = lc(base, h, e, torch.tensor([0, 1, 2]))
        self.assertTrue(torch.equal(out[0], torch.zeros(V)))
        self.assertTrue(torch.allclose(out[1], corr[1]))
        self.assertTrue(torch.allclose(out[2], 2 * corr[2], atol=1e-5))
        with self.assertRaises(ValueError):
            lc(base, h, e)


def _config(**kw):
    return DSparkConfig(
        hidden_size=H,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=V,
        rms_norm_eps=EPS,
        max_position_embeddings=512,
        rope_theta=10000.0,
        num_target_layers=2,
        target_hidden_size=H,
        target_num_hidden_layers=12,
        mask_token_id=V - 1,
        markov_rank=0,
        enable_confidence_head=True,
        confidence_head_with_markov=False,
        **kw,
    )


def _wrapper(config, block_size=4):
    draft = DSparkDraftModel(config).to(torch.float64)
    draft.freeze_embedding()
    return DSparkModel(draft_model=draft, block_size=block_size, num_anchors=6, ce_loss_alpha=1.0)


class TestTrainingWrapper(unittest.TestCase):
    def test_positional_prenorm_flag(self):
        config = DSparkConfig(0, "vanilla", True, False, True)
        self.assertTrue(config.confidence_on_prenorm_hidden)
        self.assertFalse(config.confidence_head_with_lc)

    def test_config_rejects_both_corrections(self):
        with self.assertRaises(ValueError):
            _config(
                enable_hidden_correction=True,
                enable_logit_correction=True,
                logit_correction_rank=8,
            )
        with self.assertRaises(ValueError):
            _config(enable_logit_correction=True)

    def test_num_slots_must_cover_the_block(self):
        config = _config(
            enable_logit_correction=True,
            logit_correction_rank=8,
            logit_correction_intermediate_size=I,
            logit_correction_num_slots=2,
        )
        with self.assertRaises(ValueError):
            _wrapper(config, block_size=4)

    def test_draft_logits_match_hidden_correction_at_full_rank(self):
        torch.manual_seed(0)
        hc_model = _wrapper(
            _config(enable_hidden_correction=True, hidden_correction_intermediate_size=I)
        )
        lc_model = _wrapper(
            _config(
                enable_logit_correction=True,
                logit_correction_rank=I,
                logit_correction_intermediate_size=I,
                logit_correction_num_slots=3,
            )
        )
        hc = hc_model.draft_model.hidden_correction
        with torch.no_grad():
            hc.down_proj.weight.normal_(std=0.05)
        lc_model.draft_model.embed_tokens.weight.data.copy_(
            hc_model.draft_model.embed_tokens.weight.data
        )
        lm_head = torch.randn(V, H, dtype=torch.float64)
        lc = _logit_correction_from(hc, lm_head, rank=I, num_slots=3)
        lc_model.draft_model.logit_correction.load_state_dict(lc.state_dict())

        n_blocks, block = 3, 4
        draft_hidden = torch.randn(2, n_blocks * block, H, dtype=torch.float64)
        prev = torch.randint(0, V, (2, n_blocks, block))
        reference = hc_model._compute_draft_logits(draft_hidden, lm_head, prev, n_blocks)
        logits = lc_model._compute_draft_logits(draft_hidden, lm_head, prev, n_blocks)
        base = F.linear(draft_hidden, lm_head)
        err = ((logits - reference).norm() / (reference - base).norm()).item()
        self.assertLess(err, 1e-5)

    def test_forward_trains_the_correction(self):
        torch.manual_seed(0)
        model = _wrapper(
            _config(
                enable_logit_correction=True, logit_correction_rank=8, logit_correction_num_slots=3
            )
        )
        lc = model.draft_model.logit_correction
        with torch.no_grad():
            lc.out_proj.weight.normal_(std=0.02)
        g = torch.Generator().manual_seed(0)
        B, S = 2, 24
        loss_mask = torch.ones(B, S)
        loss_mask[:, :2] = 0
        loss, *_ = model(
            input_ids=torch.randint(0, V, (B, S), generator=g),
            hidden_states_list=[
                torch.randn(B, S, H, generator=g, dtype=torch.float64) for _ in range(2)
            ],
            loss_mask=loss_mask,
            lm_head_weight=torch.randn(V, H, generator=g, dtype=torch.float64),
            last_hidden_states=torch.randn(B, S, H, generator=g, dtype=torch.float64),
        )
        loss.backward()
        for name, param in lc.named_parameters():
            self.assertIsNotNone(param.grad, name)
            self.assertGreater(param.grad.abs().sum().item(), 0, name)
        self.assertIsNone(model.draft_model.hidden_correction)

    def test_confidence_head_with_lc_config_validation(self):
        cfg = _config(
            enable_logit_correction=True,
            logit_correction_rank=8,
            logit_correction_num_slots=3,
            confidence_head_with_lc=True,
        )
        draft = DSparkDraftModel(cfg)
        self.assertEqual(draft.confidence_head.proj.in_features, H + 8)

        cfg_default = _config(
            enable_logit_correction=True,
            logit_correction_rank=8,
            logit_correction_num_slots=3,
        )
        self.assertFalse(cfg_default.confidence_head_with_lc)
        self.assertEqual(DSparkDraftModel(cfg_default).confidence_head.proj.in_features, H)

        dfly2_cfg = DFly2Config(
            hidden_size=H,
            intermediate_size=128,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            vocab_size=V,
            rms_norm_eps=EPS,
            max_position_embeddings=512,
            rope_theta=10000.0,
            num_target_layers=2,
            target_hidden_size=H,
            target_num_hidden_layers=12,
            mask_token_id=V - 1,
            enable_logit_correction=True,
            logit_correction_rank=8,
            logit_correction_num_slots=3,
            confidence_head_with_lc=True,
        )
        self.assertFalse(DFly2Config().confidence_head_with_lc)
        self.assertEqual(DFly2DraftModel(dfly2_cfg).confidence_head.proj.in_features, H + 8)

        with self.assertRaises(ValueError):
            DSparkDraftModel(_config(enable_logit_correction=False, confidence_head_with_lc=True))

    def test_confidence_head_with_lc_concat_z_and_grad(self):
        torch.manual_seed(0)
        rank = 8
        model = _wrapper(
            _config(
                enable_logit_correction=True,
                logit_correction_rank=rank,
                logit_correction_num_slots=3,
                confidence_head_with_lc=True,
            )
        )
        lc = model.draft_model.logit_correction
        with torch.no_grad():
            lc.out_proj.weight.normal_(std=0.02)
            lc.down_proj.weight.normal_(std=0.05)
            lc.slot_scale.copy_(torch.tensor([0.5, 1.25, 2.0], dtype=torch.float64))

        n_blocks, block = 3, 4
        draft_hidden = torch.randn(2, n_blocks * block, H, dtype=torch.float64)
        lm_head = torch.randn(V, H, dtype=torch.float64)
        prev = torch.randint(0, V, (2, n_blocks, block))
        model._compute_draft_logits(draft_hidden, lm_head, prev, n_blocks)
        self.assertIsNotNone(model._dspark_lc_low_4d)
        self.assertEqual(tuple(model._dspark_lc_low_4d.shape), (2, n_blocks, block, rank))

        prev_embeds = model.draft_model.embed_tokens(prev).view(2, -1, H)
        rows = torch.arange(n_blocks * block)
        slot_ids = (rows % block - model.first_pred_slot).clamp(min=0)
        expected_z = lc.low_rank(draft_hidden, prev_embeds, slot_ids).view(
            2, n_blocks, block, rank
        )
        self.assertTrue(torch.allclose(model._dspark_lc_low_4d, expected_z))

        g = torch.Generator().manual_seed(0)
        B, S = 2, 24
        loss_mask = torch.ones(B, S)
        loss_mask[:, :2] = 0
        batch = dict(
            input_ids=torch.randint(0, V, (B, S), generator=g),
            hidden_states_list=[
                torch.randn(B, S, H, generator=g, dtype=torch.float64) for _ in range(2)
            ],
            loss_mask=loss_mask,
            lm_head_weight=lm_head,
            last_hidden_states=torch.randn(B, S, H, generator=g, dtype=torch.float64),
        )
        loss, *_ = model(**batch)
        loss.backward()
        conf_grad = model.draft_model.confidence_head.proj.weight.grad
        self.assertIsNotNone(conf_grad)
        self.assertEqual(tuple(conf_grad.shape), (1, H + rank))
        self.assertGreater(conf_grad[:, :H].abs().sum().item(), 0.0)
        self.assertGreater(conf_grad[:, H:].abs().sum().item(), 0.0)

        # Isolate the confidence loss to check where its gradients stop.
        model.ce_loss_alpha = 0.0
        for detach, expect_lc_grad in ((False, True), (True, False)):
            model.zero_grad(set_to_none=True)
            model.confidence_detach = detach
            loss_conf, *_ = model(**batch)
            loss_conf.backward()
            self.assertGreater(
                model.draft_model.confidence_head.proj.weight.grad[:, H:].abs().sum().item(),
                0.0,
            )
            lc_grad = lc.down_proj.weight.grad
            lc_norm = 0.0 if lc_grad is None else lc_grad.abs().sum().item()
            if expect_lc_grad:
                self.assertGreater(lc_norm, 0.0)
            else:
                self.assertEqual(lc_norm, 0.0)

    def test_confidence_head_with_lc_warm_start_zero_extends(self):
        import tempfile
        from types import SimpleNamespace

        from safetensors.torch import save_file

        from angelspec.training.dflash_trainer import DFlashTrainer

        torch.manual_seed(7)
        rank = 8
        src = DSparkDraftModel(
            _config(
                enable_logit_correction=True,
                logit_correction_rank=rank,
                logit_correction_num_slots=3,
                confidence_head_with_lc=False,
            )
        )
        dst = DSparkDraftModel(
            _config(
                enable_logit_correction=True,
                logit_correction_rank=rank,
                logit_correction_num_slots=3,
                confidence_head_with_lc=True,
            )
        )
        dst.embed_tokens.weight.data.copy_(src.embed_tokens.weight.data)

        with tempfile.TemporaryDirectory() as tmp:
            save_file(
                {k: v.detach().cpu().contiguous() for k, v in src.state_dict().items()},
                os.path.join(tmp, "model.safetensors"),
            )
            trainer = object.__new__(DFlashTrainer)
            trainer.args = SimpleNamespace(
                draft_init_path=tmp, offline_manifest_path="manifest.json"
            )
            missing = DFlashTrainer._load_draft_init_weights(trainer, dst)

        self.assertEqual(missing, [])
        w_src = src.confidence_head.proj.weight
        w_dst = dst.confidence_head.proj.weight
        self.assertEqual(tuple(w_dst.shape), (1, H + rank))
        self.assertTrue(torch.equal(w_dst[:, :H], w_src))
        self.assertTrue(torch.equal(w_dst[:, H:], torch.zeros(1, rank)))

        h = torch.randn(2, 3, 4, H)
        z = torch.randn(2, 3, 4, rank)
        self.assertTrue(
            torch.equal(
                src.confidence_head(h),
                dst.confidence_head(torch.cat([h, z], dim=-1)),
            )
        )


class TestSampleFromAnchor(unittest.TestCase):
    BLOCK = 4

    def _config(self, num_slots):
        return _config(
            enable_logit_correction=True,
            logit_correction_rank=8,
            logit_correction_intermediate_size=I,
            logit_correction_num_slots=num_slots,
            sample_from_anchor=True,
        )

    def test_num_slots_covers_the_anchor_slot(self):
        with self.assertRaises(ValueError):
            _wrapper(self._config(self.BLOCK - 1), block_size=self.BLOCK)
        self.assertEqual(
            _wrapper(self._config(self.BLOCK), block_size=self.BLOCK).first_pred_slot, 0
        )

    def test_slot_scale_starts_at_the_anchor_slot(self):
        torch.manual_seed(0)
        model = _wrapper(self._config(self.BLOCK), block_size=self.BLOCK)
        lc = model.draft_model.logit_correction
        with torch.no_grad():
            lc.out_proj.weight.normal_()
        n_blocks = 3
        draft_hidden = torch.randn(2, n_blocks * self.BLOCK, H, dtype=torch.float64)
        prev = torch.randint(0, V, (2, n_blocks, self.BLOCK))
        base = torch.zeros(2, n_blocks * self.BLOCK, V, dtype=torch.float64)
        unit = model._apply_logit_correction(base, draft_hidden, prev)
        scales = torch.tensor([0.5, 1.0, 2.0, 3.0], dtype=torch.float64)
        with torch.no_grad():
            lc.slot_scale.copy_(scales)
        scaled = model._apply_logit_correction(base, draft_hidden, prev)
        torch.testing.assert_close(scaled, unit * scales.repeat(n_blocks).view(1, -1, 1))

    @staticmethod
    def _batch(distill=True):
        g = torch.Generator().manual_seed(0)
        S = 24
        loss_mask = torch.ones(1, S)
        loss_mask[:, :2] = 0
        last = torch.randn(1, S, H, generator=g, dtype=torch.float64)
        return dict(
            input_ids=torch.randint(0, V - 1, (1, S), generator=g),
            hidden_states_list=[
                torch.randn(1, S, H, generator=g, dtype=torch.float64) for _ in range(2)
            ],
            loss_mask=loss_mask,
            lm_head_weight=torch.randn(V, H, generator=g, dtype=torch.float64),
            last_hidden_states=last if distill else None,
            injected_anchors=torch.tensor([[3, 9, 15]]),
        )

    @staticmethod
    def _perturb(lc):
        with torch.no_grad():
            lc.out_proj.weight.normal_(std=0.02)
            lc.slot_scale.uniform_(0.5, 1.5)

    def test_arm_recipe_trains_the_correction(self):
        torch.manual_seed(0)
        draft = DSparkDraftModel(self._config(self.BLOCK)).to(torch.float64)
        draft.freeze_embedding()
        model = DSparkModel(
            draft_model=draft,
            block_size=self.BLOCK,
            num_anchors=3,
            loss_objective="dpace",
            dpace_alpha=0.5,
            ce_loss_alpha=0.0,
            lk_loss_weight=1.0,
            lk_loss_type="hybrid",
            lk_eta=3.0,
            confidence_head_alpha=1.0,
        )
        self._perturb(draft.logit_correction)
        loss, *_, comps = model(**self._batch())
        self.assertIn("confidence_loss", comps)
        loss.backward()
        for name, param in draft.logit_correction.named_parameters():
            self.assertIsNotNone(param.grad, name)
            self.assertGreater(param.grad.abs().sum().item(), 0, name)

    def test_chunked_paths_match_full_path(self):
        # Chunks must preserve each prediction's slot scale.
        kw = dict(
            hidden_size=H,
            intermediate_size=128,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            vocab_size=V,
            rms_norm_eps=EPS,
            max_position_embeddings=512,
            rope_theta=10000.0,
            num_target_layers=2,
            target_hidden_size=H,
            target_num_hidden_layers=12,
            mask_token_id=V - 1,
            sample_from_anchor=True,
            enable_logit_correction=True,
            logit_correction_rank=8,
            logit_correction_intermediate_size=I,
            logit_correction_num_slots=self.BLOCK,
        )
        for objective, checkpoint_chunks in (("decay", False), ("dpace", True)):
            torch.manual_seed(0)
            draft = DFlashDraftModel(DFlashConfig(**kw)).to(torch.float64)
            draft.freeze_embedding()
            model = DFlashModel(
                draft_model=draft,
                block_size=self.BLOCK,
                num_anchors=3,
                loss_objective=objective,
                ce_loss_alpha=0.5,
                loss_decay_gamma=4.0,
            )
            self._perturb(draft.logit_correction)
            batch = self._batch(distill=False)
            outputs = []
            for chunk in (0, self.BLOCK):
                model.loss_checkpoint_chunks = checkpoint_chunks and chunk > 0
                with mock.patch.dict(os.environ, {"ANGELSPEC_DFLASH_LOSS_CHUNK": str(chunk)}):
                    outputs.append(model(**batch))
            # The full path's fp32 LM head leaves float32 where the chunks keep float64.
            for a, b in zip(outputs[0][:5], outputs[1][:5]):
                torch.testing.assert_close(
                    a.detach().double(),
                    b.detach().double(),
                    rtol=1e-5,
                    atol=1e-5,
                    msg=lambda m, obj=objective: f"{obj}: {m}",
                )

    def test_usp_teacher_gather_aligns_with_sample_from_anchor(self):
        from types import SimpleNamespace

        from angelspec.models.draft.dflash import DFlashRMSNorm
        from angelspec.training.dflash_trainer import DFlashTrainer

        torch.manual_seed(0)
        cfg = self._config(self.BLOCK)
        cfg.mtp_fusion = "slot0"
        cfg.mtp_fusion_init = "random"
        draft = DSparkDraftModel(cfg).to(torch.float64)
        draft.freeze_embedding()
        model = DSparkModel(
            draft_model=draft,
            block_size=self.BLOCK,
            num_anchors=3,
            loss_objective="dpace",
            dpace_alpha=0.5,
            ce_loss_alpha=0.0,
            kl_loss_weight=1.0,
            e2e_tv_loss_weight=1.0,
            confidence_head_alpha=1.0,
        )
        self._perturb(draft.logit_correction)
        batch = self._batch()
        target_norm = DFlashRMSNorm(H).to(torch.float64)
        anchors = batch["injected_anchors"]
        last_hs = batch["last_hidden_states"]

        gathered = DFlashTrainer._gather_teacher_rows(
            SimpleNamespace(block_size=self.BLOCK),
            last_hs,
            anchors,
            label_shift=model._label_shift,
        )
        self.assertEqual(tuple(gathered.shape), (1, anchors.shape[1], self.BLOCK + 1, H))
        fusion_prev = gathered[:, :, 0]
        teacher_at_labels = gathered[:, :, model._label_shift :]
        for b in range(anchors.shape[1]):
            a = int(anchors[0, b].item())
            self.assertTrue(torch.equal(fusion_prev[0, b], last_hs[0, a - 1]))
            for k in range(self.BLOCK):
                self.assertTrue(torch.equal(teacher_at_labels[0, b, k], last_hs[0, a + k]))

        out_ref = model(**batch, target_norm=target_norm)
        usp_batch = dict(batch)
        usp_batch["last_hidden_states"] = None
        out_usp = model(
            **usp_batch,
            teacher_hidden_at_labels=teacher_at_labels,
            fusion_prev_hidden=fusion_prev,
            target_norm=target_norm,
        )
        torch.testing.assert_close(out_ref[0], out_usp[0], rtol=1e-6, atol=1e-6)
        self.assertTrue(torch.equal(out_ref[1], out_usp[1]))
        self.assertTrue(torch.equal(out_ref[3], out_usp[3]))
        self.assertTrue(
            torch.equal(
                out_ref[5]["teacher_acc_per_position"],
                out_usp[5]["teacher_acc_per_position"],
            )
        )

    def test_confidence_head_with_lc_under_sample_from_anchor(self):
        torch.manual_seed(0)
        cfg = self._config(self.BLOCK)
        cfg.confidence_head_with_lc = True
        draft = DSparkDraftModel(cfg).to(torch.float64)
        draft.freeze_embedding()
        model = DSparkModel(
            draft_model=draft,
            block_size=self.BLOCK,
            num_anchors=3,
            loss_objective="dpace",
            dpace_alpha=0.5,
            ce_loss_alpha=0.0,
            lk_loss_weight=1.0,
            lk_loss_type="hybrid",
            lk_eta=3.0,
            confidence_head_alpha=1.0,
        )
        self._perturb(draft.logit_correction)
        loss, *_, comps = model(**self._batch())
        self.assertIn("confidence_loss", comps)
        loss.backward()
        conf_grad = draft.confidence_head.proj.weight.grad
        self.assertEqual(tuple(conf_grad.shape), (1, H + cfg.logit_correction_rank))
        self.assertGreater(conf_grad[:, :H].abs().sum().item(), 0.0)
        self.assertGreater(conf_grad[:, H:].abs().sum().item(), 0.0)


if __name__ == "__main__":
    unittest.main()

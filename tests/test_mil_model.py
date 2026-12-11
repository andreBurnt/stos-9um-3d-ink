"""PyTorch contract tests for Lift9 MIL loss, zero-init stem widening, FiLM adapter, and MPS parity."""

from __future__ import annotations

import torch
import torch.nn as nn

from linc_vesuvius.mil_model import (
    OFFSETS_VOX9,
    ScoreMemoryBank,
    Stride2SkipRefiner,
    UmbilicusFiLMAdapter,
    assert_prize_inference_crop,
    infer_prize_crop,
    lift9_mil_loss,
    lift9_v6_batch_loss,
    lift9_v8_distill_loss,
    lift9_v8_mixed_batch_loss,
    sample_normal_ray_logits,
    widen_conv3d_input_channels,
)


def test_widen_conv3d_step0_identity() -> None:
    torch.manual_seed(0)
    orig = nn.Conv3d(1, 8, kernel_size=3, padding=1)
    widened = widen_conv3d_input_channels(orig, extra_channels=4)
    ct = torch.randn(2, 1, 16, 16, 16)
    geom = torch.randn(2, 4, 16, 16, 16)
    with torch.no_grad():
        y_orig = orig(ct)
        y_wide = widened(torch.cat([ct, geom], dim=1))
    torch.testing.assert_close(y_wide, y_orig, atol=1e-6, rtol=1e-6)


def test_film_adapter_step0_identity_and_downsampling() -> None:
    adapter = UmbilicusFiLMAdapter(feature_channels=16, geom_channels=4)
    feat = torch.randn(2, 16, 8, 8, 8)
    geom = torch.randn(2, 4, 32, 32, 32)
    out = adapter(feat, geom)
    torch.testing.assert_close(out, feat, atol=1e-6, rtol=1e-6)


def test_stride2_skip_refiner_step0_identity_and_gradients() -> None:
    torch.manual_seed(3)
    refiner = Stride2SkipRefiner(field_channels=48, stem_channels=16, hidden=48)
    field_s4 = torch.randn(1, 48, 8, 8, 8, requires_grad=True)
    stem0_s2 = torch.randn(1, 16, 16, 16, 16, requires_grad=True)
    out = refiner(field_s4, stem0_s2)
    expected = torch.nn.functional.pad(
        torch.nn.functional.interpolate(field_s4, size=(15, 15, 15), mode="trilinear", align_corners=True),
        (0, 1, 0, 1, 0, 1),
        mode="replicate",
    )
    torch.testing.assert_close(out, expected, atol=1e-6, rtol=1e-6)
    out.square().mean().backward()
    assert refiner.proj.weight.grad is not None and refiner.proj.weight.grad.abs().sum().item() > 0.0


def test_lift9_mil_loss_gradients_and_bleed_penalty() -> None:
    torch.manual_seed(7)
    logits = torch.zeros(1, 1, 40, 40, 40, requires_grad=True)
    p0 = torch.tensor([[20.0, 20.0, 20.0], [20.0, 25.0, 20.0]], dtype=torch.float32)
    normals = torch.tensor([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float32)
    labels = torch.tensor([1.0, 0.0], dtype=torch.float32)
    weights = torch.tensor([1.0, 1.0], dtype=torch.float32)

    out = lift9_mil_loss(logits, p0, normals, labels, weights)
    assert int(out["valid_bags"].item()) == 2
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert logits.grad.abs().sum().item() > 0.0

    # Positive bag with high on-sheet peak and low off-sheet has lower loss than uniform-high (bleeding) volume
    with torch.no_grad():
        sharp = torch.full((1, 1, 40, 40, 40), -4.0)
        sharp[:, :, 18:23, 19:22, 18:23] = 5.0
        bleeding = torch.full((1, 1, 40, 40, 40), 4.0)
        l_sharp = lift9_mil_loss(sharp, p0[:1], normals[:1], labels[:1], weights[:1])["loss"]
        l_bleed = lift9_mil_loss(bleeding, p0[:1], normals[:1], labels[:1], weights[:1])["loss"]
        assert l_sharp < l_bleed


    # Stride-4 regression check (Fable audit P0 #3): off_scale=1/4 samples |t| in [1.5..3.5] field voxels
    # (= 6..14 input voxels), NOT [6..14] field voxels (= 24..56 input voxels, neighboring wraps!)
    with torch.no_grad():
        stride = 4
        logits_s4 = torch.full((1, 1, 48, 48, 48), -4.0)
        p0_s4 = torch.tensor([[24.0, 24.0, 24.0]], dtype=torch.float32)
        n_s4 = torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float32)
        # Put false bleed right at +/-2 field voxels (= +/-8 input voxels), clean further away
        logits_s4[:, :, 24, 24, 24] = 5.0
        logits_s4[:, :, 24, 22, 24] = 4.0
        logits_s4[:, :, 24, 26, 24] = 4.0
        res_scaled = lift9_mil_loss(
            logits_s4, p0_s4, n_s4, labels[:1], weights[:1],
            band_half=4.0 / stride, off_scale=1.0 / stride,
        )
        res_unscaled = lift9_mil_loss(
            logits_s4, p0_s4, n_s4, labels[:1], weights[:1],
            band_half=4.0 / stride, off_scale=1.0,
        )
        assert res_scaled["l_bleed"] > res_unscaled["l_bleed"] + 0.15

    # nnPU / pu_bce loss mode runs cleanly AND cannot suffer all-negative vanishing-gradient collapse
    logits_pu = torch.full((1, 1, 40, 40, 40), -10.0, requires_grad=True)
    res_pu = lift9_mil_loss(
        logits_pu, p0, normals, labels, weights, loss_mode="pu_bce", class_prior=0.08
    )
    assert torch.isfinite(res_pu["loss"])
    res_pu["loss"].backward()
    assert logits_pu.grad is not None
    # Strong unsaturated restoring gradient even from deep negative initialization (-10)
    assert logits_pu.grad.abs().sum().item() > 0.1

    # Sharp on-sheet peak must strictly beat BOTH uniform bleed AND all-negative collapse (-10)
    with torch.no_grad():
        all_neg = torch.full((1, 1, 40, 40, 40), -10.0)
        l_sharp_pu = lift9_mil_loss(sharp, p0, normals, labels, weights, loss_mode="pu_bce")["loss"]
        l_neg_pu = lift9_mil_loss(all_neg, p0, normals, labels, weights, loss_mode="pu_bce")["loss"]
        assert l_sharp_pu < l_neg_pu - 1.0


def test_assert_prize_inference_crop() -> None:
    assert_prize_inference_crop(torch.zeros(256, 256, 256), 9.366)

    class _DummyModel(nn.Module):
        def forward(self, ct, valid, geom=None):
            return ct.unsqueeze(1) * 0.0

    out = infer_prize_crop(_DummyModel(), torch.zeros(32, 32, 32), torch.ones(32, 32, 32, dtype=torch.bool), 9.366)
    assert out.shape == (1, 1, 32, 32, 32)
    if torch.backends.mps.is_available():
        x_cpu = torch.randn(1, 1, 32, 32, 32)
        p0 = torch.tensor([[16.0, 16.0, 16.0]])
        n = torch.tensor([[0.0, 0.0, 1.0]])
        l_cpu = lift9_mil_loss(x_cpu, p0, n, torch.tensor([1.0]), torch.tensor([1.0]))["loss"]
        l_mps = lift9_mil_loss(
            x_cpu.to("mps"), p0.to("mps"), n.to("mps"),
            torch.tensor([1.0], device="mps"), torch.tensor([1.0], device="mps"),
        )["loss"]
        torch.testing.assert_close(l_mps.cpu(), l_cpu, atol=2e-3, rtol=2e-3)


def test_lift9_v6_batch_loss_cross_crop_and_air_gate() -> None:
    torch.manual_seed(11)
    # 2 crops: crop 0 is all-positive, crop 1 is all-negative (tests cross-crop ranking + prior calibration!)
    logits = torch.full((2, 1, 16, 16, 16), -2.0, requires_grad=True)
    ct = torch.full((2, 32, 32, 32), 0.6)
    ct[:, :8, :, :] = 0.05  # pure air slab
    valid = torch.ones((2, 32, 32, 32), dtype=torch.bool)
    p0 = torch.full((2, 4, 3), 8.0)
    normals = torch.zeros((2, 4, 3))
    normals[:, :, 1] = 1.0
    labels = torch.tensor([[1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]])
    weights = torch.ones((2, 4))

    bank = ScoreMemoryBank(capacity=64)
    out = lift9_v6_batch_loss(
        logits, ct, valid, p0, normals, labels, weights,
        score_bank=bank, band_half=2.0, band_steps=9, lambda_pair=0.5, lambda_air=0.25,
    )
    assert torch.isfinite(out["loss"])
    assert float(out["l_air"]) > 0.0
    assert float(out["l_pair"]) > 0.0
    assert bank.pos_buf is not None and bank.pos_buf.numel() == 4
    assert bank.neg_buf is not None and bank.neg_buf.numel() == 4
    out["loss"].backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    # Crop 0 (positive) must receive NEGATIVE gradient (push logits UP); air slab must receive POSITIVE gradient (push logits DOWN)
    assert logits.grad[0, 0, 8, 8, 8].item() < 0.0
    assert logits.grad[0, 0, 1, 8, 8].item() > 0.0

    # Higher score on positive crop than negative crop strictly lowers v6 pairwise loss
    with torch.no_grad():
        good = torch.full((2, 1, 16, 16, 16), -3.0)
        good[0, :, 6:11, 6:11, 6:11] = 3.0
        bad = torch.full((2, 1, 16, 16, 16), -3.0)
        bad[1, :, 6:11, 6:11, 6:11] = 3.0
        l_good = lift9_v6_batch_loss(good, ct, valid, p0, normals, labels, weights, band_half=2.0, band_steps=9)["l_pair"]
        l_bad = lift9_v6_batch_loss(bad, ct, valid, p0, normals, labels, weights, band_half=2.0, band_steps=9)["l_pair"]
        assert l_good < l_bad - 2.0

    # point_exact_mask (Tier-1 replay): supervises exact voxel t=0, ignoring peak 2 cells away along normal
    with torch.no_grad():
        shifted = torch.full((2, 1, 16, 16, 16), -4.0)
        # Put high logit 2 cells away from p0=[8,8,8] (at y=10) while exact voxel y=8 stays -4.0
        shifted[0, :, 8, 10, 8] = 5.0
        l_mil_mode = lift9_v6_batch_loss(
            shifted, ct, valid, p0, normals, labels, weights,
            point_exact_mask=torch.tensor([False, False]), band_half=2.0, band_steps=9, lambda_pair=0.0,
        )["l_mil"]
        l_exact_mode = lift9_v6_batch_loss(
            shifted, ct, valid, p0, normals, labels, weights,
            point_exact_mask=torch.tensor([True, True]), band_half=2.0, band_steps=9, lambda_pair=0.0,
        )["l_mil"]
        # Exact point mode must heavily penalize shifted peak (unlike MIL mode which pools y=10!)
        assert l_exact_mode > l_mil_mode + 0.5


def test_input_upsample_coordinate_parity() -> None:
    # Verify align_corners=False 2x upsample maps native point p -> 2*p + 0.5 with zero shift
    import torch.nn.functional as F
    D = 32
    z, y, x = torch.meshgrid(torch.arange(D, dtype=torch.float32), torch.arange(D, dtype=torch.float32), torch.arange(D, dtype=torch.float32), indexing="ij")
    lin_native = (0.3 * z - 0.7 * y + 1.1 * x)[None, None]
    up2 = F.interpolate(lin_native, scale_factor=2.0, mode="trilinear", align_corners=False)
    pts_native = torch.tensor([[10.25, 14.75, 20.5], [5.5, 22.0, 9.1]])
    pts_up = 2.0 * pts_native + 0.5
    # Sample upsampled grid (64^3) at pts_up with align_corners=True
    grid_xyz = (2.0 * pts_up / 63.0 - 1.0).flip(-1)[None, :, None, None, :]
    sampled = F.grid_sample(up2, grid_xyz, mode="bilinear", align_corners=True)[0, 0, :, 0, 0]
    truth = 0.3 * pts_native[:, 0] - 0.7 * pts_native[:, 1] + 1.1 * pts_native[:, 2]
    torch.testing.assert_close(sampled, truth, atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------------------------------
# v8 Tier-2 cross-scan depth-resolved teacher distillation
# ---------------------------------------------------------------------------------------------------

import importlib.util as _ilu
import math
import sys as _sys
from pathlib import Path as _Path

import numpy as np
import torch.nn.functional as F

# off_scale = 4/3 maps the 17 lo-voxel offsets (step 0.75) onto exact integer field steps -8..+8, so every
# teacher depth owns one student voxel and per-depth gradients can be read straight off the volume.
_V8_OFF = 4.0 / 3.0
_V8_S = 32


def _v8_rays() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Two crops x three rays along y / x / z with depth-resolved teacher profiles (no exact zeros)."""
    p0 = torch.tensor([[16.0, 16.0, 16.0], [10.0, 10.0, 16.0], [20.0, 22.0, 22.0]]).expand(2, 3, 3).clone()
    n = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]).expand(2, 3, 3).clone()
    a = torch.full((17,), -4.0)
    a[10:13] = torch.tensor([1.0, 5.0, 1.0])  # off-centre positive peak at t=+2.25 (k=11)
    a[0:3] = -7.0  # neighbouring-sheet negative at t=-6..-4.5
    b = torch.full((17,), -3.0)
    b[3:6] = torch.tensor([0.5, 3.5, 0.5])  # off-centre peak at t=-3.0 (k=4)
    b[14:] = -6.0  # neighbouring sheet on the other side
    c = torch.full((17,), -5.0)
    c[0:2] = -8.0  # all-negative ray
    d = torch.full((17,), -3.5)
    d[8] = 4.0  # centred peak
    d[0:2] = -6.5
    d[15:] = -6.5
    zt = torch.stack([torch.stack([a, b, c]), torch.stack([d, c + 1.0, a.flip(0)])])
    return p0, n, zt


def _v8_ct(B: int = 2) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.full((B, _V8_S, _V8_S, _V8_S), 0.6), torch.ones((B, _V8_S, _V8_S, _V8_S), dtype=torch.bool)


def _v8_sample(vol: torch.Tensor, p0: torch.Tensor, n: torch.Tensor, off_scale: float = _V8_OFF) -> torch.Tensor:
    offs = torch.tensor(OFFSETS_VOX9) * off_scale
    return torch.stack([sample_normal_ray_logits(vol[b : b + 1], p0[b], n[b], offs)[0] for b in range(vol.shape[0])])


def test_v8_offsets_are_bit_identical_to_tier2_builder() -> None:
    spec = _ilu.spec_from_file_location(
        "build_tier2_distill_targets", _Path(__file__).resolve().parents[1] / "scripts" / "build_tier2_distill_targets.py"
    )
    t2 = _ilu.module_from_spec(spec)
    _sys.modules.setdefault(spec.name, t2)
    spec.loader.exec_module(t2)
    assert np.array_equal(np.asarray(OFFSETS_VOX9, dtype=np.float64), t2.ray_offsets())
    assert len(OFFSETS_VOX9) == t2.N_OFFSETS == 17 and OFFSETS_VOX9[0] == -6.0 and OFFSETS_VOX9[8] == 0.0


def test_v8_distill_gradients_drive_student_to_teacher_at_all_17_depths() -> None:
    torch.manual_seed(5)
    p0, n, zt = _v8_rays()
    ct, valid = _v8_ct()
    w = torch.ones(2, 3)
    offs = torch.tensor(OFFSETS_VOX9) * _V8_OFF

    # 1) Initial gradient at EVERY depth voxel points from z_student=0 toward z_teacher (pure L_xkd)
    vol = torch.zeros(2, 1, _V8_S, _V8_S, _V8_S, requires_grad=True)
    out = lift9_v8_distill_loss(vol, ct, valid, p0, n, zt, w, off_scale=_V8_OFF, lambda_rank=0.0)
    assert int(out["valid_rays"]) == 6 and int(out["pos_rays"]) == 4
    out["loss"].backward()
    assert torch.isfinite(vol.grad).all()
    for b in range(2):
        for r in range(3):
            for k in range(17):
                z, y, x = (p0[b, r] + offs[k] * n[b, r]).round().long().tolist()
                g = float(vol.grad[b, 0, z, y, x])
                # descent step -g must move the student logit toward the teacher logit
                assert -g * (float(zt[b, r, k]) - 0.0) > 0.0, (b, r, k, g)

    # 2) Optimising the full v8 objective (L_xkd + L_rank + L_air) recovers the teacher depth profiles
    vol = torch.zeros(2, 1, _V8_S, _V8_S, _V8_S, requires_grad=True)
    opt = torch.optim.Adam([vol], lr=0.2)
    for it in range(500):
        if it == 300:
            for g in opt.param_groups:
                g["lr"] = 0.03
        opt.zero_grad()
        res = lift9_v8_distill_loss(vol, ct, valid, p0, n, zt, w, off_scale=_V8_OFF)
        res["loss"].backward()
        opt.step()
    with torch.no_grad():
        zs = _v8_sample(vol, p0, n)
    p_err = (torch.sigmoid(zs) - torch.sigmoid(zt)).abs()
    assert p_err.max() < 0.01, p_err.max()
    assert float(res["l_xkd_kl"]) < 1e-3 and float(res["l_xkd_depth_kl"].max()) < 2e-3
    # off-centre positive peaks are localised at the teacher's depth (not snapped to t=0)
    assert torch.equal(zs.argmax(dim=-1), zt.argmax(dim=-1))
    assert zs[0, 0].argmax() == 11 and zs[0, 1].argmax() == 4
    # every depth has the teacher's sign; neighbouring-sheet negatives stay firmly negative (no bleed)
    assert torch.equal(torch.sign(zs), torch.sign(zt))
    assert torch.sigmoid(zs[0, 0, 0:3]).max() < 0.01 and torch.sigmoid(zs[0, 1, 14:]).max() < 0.01
    # non-saturated depths match in logit space too
    moderate = zt.abs() <= 4.0
    assert (zs - zt).abs()[moderate].max() < 0.3


def test_v8_distill_zero_kl_and_zero_grad_at_teacher_fixed_point() -> None:
    # Linear field -> trilinear sampling is exact at fractional points, so z_student == z_teacher exactly
    S = 24
    zz, yy, xx = torch.meshgrid(*(torch.arange(S, dtype=torch.float32),) * 3, indexing="ij")
    field = (0.9 * (yy - 12.0) - 0.7 * (xx - 12.0) + 0.3 * (zz - 12.0) + 0.5)[None, None]
    vol = field.repeat(2, 1, 1, 1, 1).requires_grad_(True)
    ct, valid = torch.full((2, S, S, S), 0.6), torch.ones((2, S, S, S), dtype=torch.bool)
    p0 = torch.tensor([[[12.0, 12.0, 12.0], [10.3, 13.7, 11.1], [12.0, 9.0, 14.0]]] * 2)
    n = torch.tensor([[[0.0, 1.0, 0.0], [0.0, 0.6, 0.8], [0.48, 0.6, -0.64]]] * 2)
    off_scale = 0.25  # stride-4 field grid
    with torch.no_grad():
        zt = _v8_sample(vol, p0, n, off_scale)
    assert zt.max() > 0.0 and zt.min() < 0.0  # mixes positive and negative rays/depths
    w = torch.ones(2, 3)
    for temp, boost in ((1.0, 2.0), (2.5, 4.0), (0.5, 1.0)):
        if vol.grad is not None:
            vol.grad = None
        out = lift9_v8_distill_loss(
            vol, ct, valid, p0, n, zt, w, off_scale=off_scale, temp=temp, pos_boost=boost, lambda_rank=0.5, rank_min_gap=0.0
        )
        # loss sits exactly on the teacher entropy floor: KL (overall, per depth, and ranking) is zero
        assert abs(float(out["l_xkd_kl"])) < 1e-6
        assert out["l_xkd_depth_kl"].shape == (17,) and out["l_xkd_depth_kl"].abs().max() < 1e-6
        assert abs(float(out["l_rank_kl"])) < 1e-6 and float(out["l_rank"]) > 0.0
        q = torch.sigmoid(zt / temp)
        ent = -(q * torch.log(q) + (1 - q) * torch.log1p(-q)) * temp * temp
        w_eff = torch.where(torch.sigmoid(zt.amax(-1)) > 0.35, boost, 1.0).reshape(-1)
        floor = (ent.reshape(-1, 17).mean(-1) * w_eff).sum() / w_eff.sum()
        torch.testing.assert_close(out["l_xkd"], floor, atol=1e-5, rtol=1e-5)
        # calibration stays faithful: gradient vanishes at z_S = z_T for ANY temperature / positive boost
        out["loss"].backward()
        assert torch.isfinite(vol.grad).all() and vol.grad.abs().max() < 1e-6


def test_v8_distill_matches_plain_bce_formula_and_positive_ray_reweighting() -> None:
    torch.manual_seed(2)
    p0, n, zt = _v8_rays()
    ct, valid = _v8_ct()
    w = torch.ones(2, 3)
    vol = (0.5 * torch.randn(2, 1, _V8_S, _V8_S, _V8_S)).requires_grad_(True)

    # T=1, boost=1: exactly mean(BCEWithLogits(z_student_17, sigmoid(z_teacher_17)))
    out = lift9_v8_distill_loss(vol, ct, valid, p0, n, zt, w, off_scale=_V8_OFF, pos_boost=1.0, lambda_rank=0.0, lambda_air=0.0)
    zs = _v8_sample(vol, p0, n)
    ref = F.binary_cross_entropy_with_logits(zs, torch.sigmoid(zt))
    torch.testing.assert_close(out["loss"], ref, atol=1e-6, rtol=1e-6)

    # Threshold: max sigmoid(z_T) > 0.35 is "positive" (logit(0.35) = -0.619)
    zt2 = torch.full((1, 2, 17), -4.0)
    zt2[0, 0, 5] = math.log(0.40 / 0.60)  # 0.40 -> boosted
    zt2[0, 1, 5] = math.log(0.30 / 0.70)  # 0.30 -> not boosted
    p2 = torch.tensor([[[16.0, 16.0, 16.0], [10.0, 10.0, 16.0]]])
    n2 = torch.tensor([[[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]])
    grads = {}
    for boost in (1.0, 4.0):
        v = torch.zeros(1, 1, _V8_S, _V8_S, _V8_S, requires_grad=True)
        o = lift9_v8_distill_loss(
            v, ct[:1], valid[:1], p2, n2, zt2, torch.ones(1, 2), off_scale=_V8_OFF, pos_boost=boost, lambda_rank=0.0, lambda_air=0.0
        )
        assert int(o["pos_rays"]) == 1
        o["loss"].backward()
        # identical teacher logit (-4) at depth k=0 on both rays -> gradient ratio isolates the ray weight
        g_pos = float(v.grad[0, 0, 16, 8, 16])
        g_neg = float(v.grad[0, 0, 10, 10, 8])
        grads[boost] = g_pos / g_neg
    assert abs(grads[1.0] - 1.0) < 1e-4 and abs(grads[4.0] - 4.0) < 1e-3

    # Per-ray (sample) weighting never shifts the per-element optimum; BCE pos_weight WOULD (documented hazard)
    z_t = torch.tensor([-1.0])
    q = torch.sigmoid(z_t)
    z_s = z_t.clone().requires_grad_(True)
    F.binary_cross_entropy_with_logits(z_s, q, pos_weight=torch.tensor([3.0])).backward()
    assert abs(float(z_s.grad)) > 0.05


def test_v8_distill_cross_crop_ray_max_ranking() -> None:
    p0, n, _ = _v8_rays()
    ct, valid = _v8_ct()
    zt = torch.full((2, 3, 17), -5.0)
    zt[0, 0, 11] = 4.0  # crop 0 ray 0: teacher-positive
    w = torch.zeros(2, 3)
    w[0, 0] = 1.0
    w[1, 2] = 1.0  # crop 1 ray 2: teacher-negative -> one cross-crop pair
    good = torch.full((2, 1, _V8_S, _V8_S, _V8_S), -2.0)
    good[0, 0, 16, 16 + 3, 16] = 3.0  # student max on the positive ray (k=11 -> y=16+3)
    bad = good.clone()
    bad[0, 0, 16, 19, 16] = -2.0
    bad[1, 0, 20 + 3, 22, 22] = 3.0  # student max on the negative ray instead
    kw = dict(off_scale=_V8_OFF, lambda_rank=1.0, lambda_air=0.0)
    l_good = lift9_v8_distill_loss(good, ct, valid, p0, n, zt, w, **kw)["l_rank"]
    l_bad = lift9_v8_distill_loss(bad, ct, valid, p0, n, zt, w, **kw)["l_rank"]
    assert l_bad > l_good + 2.0

    vol = bad.clone().requires_grad_(True)
    res = lift9_v8_distill_loss(vol, ct, valid, p0, n, zt, w, off_scale=_V8_OFF, lambda_rank=1.0, lambda_air=0.0)
    res["loss"].backward()
    assert float(vol.grad[1, 0, 23, 22, 22]) > 0.0  # negative-ray max pushed DOWN
    # positive ray's max (tied at -2.0 everywhere off the old peak) is pushed UP at the teacher peak depth
    assert float(vol.grad[0, 0, 16, 19, 16]) < 0.0


def test_v8_distill_air_gate_and_degenerate_inputs() -> None:
    p0, n, zt = _v8_rays()
    ct, valid = _v8_ct()
    ct[:, :8] = 0.05  # air slab (same mask as v6)
    vol = torch.zeros(2, 1, _V8_S, _V8_S, _V8_S, requires_grad=True)
    out = lift9_v8_distill_loss(vol, ct, valid, p0, n, zt, torch.ones(2, 3), off_scale=_V8_OFF, lambda_air=0.25)
    assert float(out["l_air"]) > 0.0
    out["loss"].backward()
    assert float(vol.grad[0, 0, 1, 16, 16]) > 0.0  # air pushed down

    # All-masked batch (padding rows only): finite exact-zero loss and gradients, backward() still valid
    v2 = torch.zeros(2, 1, _V8_S, _V8_S, _V8_S, requires_grad=True)
    o2 = lift9_v8_distill_loss(v2, _v8_ct()[0], valid, p0, n, zt, torch.zeros(2, 3), off_scale=_V8_OFF)
    assert float(o2["loss"].detach()) == 0.0 and int(o2["valid_rays"]) == 0
    o2["loss"].backward()
    assert v2.grad is not None and torch.isfinite(v2.grad).all() and v2.grad.abs().max() == 0.0

    # Rays leaving the crop and non-finite teacher rows are dropped, never NaN
    p_out = p0.clone()
    p_out[0, 0, 1] = 2.0  # y=2 -8 -> outside
    zt_bad = zt.clone()
    zt_bad[1, 1, 3] = float("nan")
    v3 = torch.zeros(2, 1, _V8_S, _V8_S, _V8_S, requires_grad=True)
    o3 = lift9_v8_distill_loss(v3, _v8_ct()[0], valid, p_out, n, zt_bad, torch.ones(2, 3), off_scale=_V8_OFF)
    assert int(o3["valid_rays"]) == 4 and torch.isfinite(o3["loss"])
    o3["loss"].backward()
    assert torch.isfinite(v3.grad).all()

    import pytest

    with pytest.raises(ValueError):
        lift9_v8_distill_loss(v3, ct, valid, p0, n, zt[..., :16], torch.ones(2, 3))
    with pytest.raises(ValueError):
        lift9_v8_distill_loss(v3, ct, valid, p0, n, zt, torch.ones(2, 3), temp=0.0)


def _mixed_inputs():
    p0, n, zt = _v8_rays()
    ct, valid = _v8_ct()
    ct[:, :8] = 0.05
    labels = torch.tensor([[0.9, 0.9, 0.9], [1.0, 1.0, 0.0]])  # crop 0 labels are garbage on purpose
    zt = zt.clone()
    zt[1] = 50.0  # crop 1 teacher rows are garbage on purpose (non-distill crops carry zeros in practice)
    w = torch.ones(2, 3)
    return p0, n, zt, ct, valid, labels, w


def test_v8_mixed_batch_routes_crops_with_exact_finite_gradients() -> None:
    torch.manual_seed(9)
    p0, n, zt, ct, valid, labels, w = _mixed_inputs()
    p0f = p0 * 0.5  # field grid 16^3 below
    base = (0.3 * torch.randn(2, 1, 16, 16, 16))
    v6_kw = dict(band_half=1.0, band_steps=5, lambda_pair=0.5, lambda_air=0.25)
    v8_kw = dict(off_scale=0.5, lambda_air=0.25, lambda_rank=0.25)
    is_d = torch.tensor([True, False])

    logits = base.clone().requires_grad_(True)
    bank = ScoreMemoryBank(capacity=64)
    out = lift9_v8_mixed_batch_loss(
        logits, ct, valid, p0f, n, labels, w, zt, is_d,
        point_exact_mask=torch.tensor([False, False]), score_bank=bank, distill_weight=0.7, v6_kwargs=v6_kw, v8_kwargs=v8_kw,
    )
    assert torch.isfinite(out["loss"]) and int(out["n_distill"]) == 1
    out["loss"].backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert logits.grad[0].abs().sum() > 0.0 and logits.grad[1].abs().sum() > 0.0
    # Only the Lift9/replay crop's labelled scores enter the v6 score bank (2 pos, 1 neg)
    assert bank.pos_buf.numel() == 2 and bank.neg_buf.numel() == 1

    # Exactly equals crop-share blend of the two sub-losses evaluated separately
    with torch.no_grad():
        r6 = lift9_v6_batch_loss(base[1:], ct[1:], valid[1:], p0f[1:], n[1:], labels[1:], w[1:], score_bank=ScoreMemoryBank(64), **v6_kw)
        r8 = lift9_v8_distill_loss(base[:1], ct[:1], valid[:1], p0f[:1], n[:1], zt[:1], w[:1], **v8_kw)
        torch.testing.assert_close(out["loss"].detach(), 0.5 * r6["loss"] + 0.5 * 0.7 * r8["loss"], atol=1e-6, rtol=1e-6)
        # garbage labels on the distill crop / garbage teacher rows on the v6 crop are never read
        clean_lbl, clean_zt = labels.clone(), zt.clone()
        clean_lbl[0] = 0.0
        clean_zt[1] = 0.0
        o_clean = lift9_v8_mixed_batch_loss(
            base, ct, valid, p0f, n, clean_lbl, w, clean_zt, is_d, distill_weight=0.7, v6_kwargs=v6_kw, v8_kwargs=v8_kw,
        )
        torch.testing.assert_close(o_clean["loss"], out["loss"].detach(), atol=1e-6, rtol=1e-6)

    # Reversed order, all-distill, all-v6, and a fully masked distill crop: always finite, never NaN
    for mask, wt in (
        ([False, True], w),
        ([True, True], w),
        ([False, False], w),
        ([True, False], torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])),
    ):
        lg = base.clone().requires_grad_(True)
        o = lift9_v8_mixed_batch_loss(
            lg, ct, valid, p0f, n, labels, wt, zt.clamp(max=8.0), torch.tensor(mask), v6_kwargs=v6_kw, v8_kwargs=v8_kw,
        )
        assert torch.isfinite(o["loss"])
        o["loss"].backward()
        assert torch.isfinite(lg.grad).all() and lg.grad.abs().sum() > 0.0

    # Backward compatibility: an all-False batch is bit-identical to plain v6
    with torch.no_grad():
        o_v6 = lift9_v8_mixed_batch_loss(base, ct, valid, p0f, n, labels, w, zt, torch.tensor([False, False]), v6_kwargs=v6_kw)
        r_v6 = lift9_v6_batch_loss(base, ct, valid, p0f, n, labels, w, **v6_kw)
        torch.testing.assert_close(o_v6["loss"], r_v6["loss"], atol=0.0, rtol=0.0)

    import pytest

    with pytest.raises(ValueError):
        lift9_v8_mixed_batch_loss(base, ct, valid, p0f, n, labels, w, zt, torch.tensor([True, False, True]))

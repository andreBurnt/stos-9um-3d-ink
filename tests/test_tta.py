"""Exact zero-shift 3D TTA geometry tests (no checkpoints, no data; CPU only, ~5 s)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
import torch

from vesuvius.ink_detection.stos.model import LinearInk, ink_logits, sample_field

from linc_vesuvius.tta import (  # in-repo: from linc_vesuvius.tta import ...
    IDENTITY,
    TTA_GROUPS,
    apply_crop,
    dihedral_yx8,
    forward_points,
    forward_vectors,
    invert_crop,
    inverse_points,
    octahedral48,
    rotations24,
    tta_window_logits,
)

N = 128  # stos view_side
SAFE_LO, SAFE_HI = 3.0, 124.0  # q in [s-1, s*(N/s-1)] for every s in {1,2,4}: every branch stays inside reach


def _zyx_grid(sides, dtype=torch.float64):
    return torch.meshgrid(*[torch.arange(n, dtype=dtype) for n in sides], indexing="ij")


def _multilinear(z, y, x):
    """Asymmetric function in span{1,z,y,x,zy,zx,yx,zyx}: trilinear interpolation reproduces it EXACTLY."""
    return 0.7 + 0.31 * z - 0.53 * y + 0.97 * x + 1.3e-3 * z * y - 2.1e-3 * z * x + 0.7e-3 * y * x + 1.1e-5 * z * y * x


def _blob(z, y, x):
    """Chiral, anisotropic, off-centre two-lobe blob: no non-trivial O_h symmetry fixes it."""
    c = torch.stack([z - 51.3, y - 70.2, x - 58.9], dim=-1)
    rot = torch.tensor([[0.8, 0.36, -0.48], [-0.6, 0.48, -0.64], [0.0, 0.8, 0.6]], dtype=c.dtype)
    a = c @ rot.T
    main = torch.exp(-0.5 * ((a[..., 0] / 15.0) ** 2 + (a[..., 1] / 9.0) ** 2 + (a[..., 2] / 6.0) ** 2))
    lobe = 0.45 * torch.exp(-0.5 * (((z - 77.0) / 7.0) ** 2 + ((y - 49.0) / 11.0) ** 2 + ((x - 83.0) / 8.0) ** 2))
    return main + lobe


def _volume(fn, sides=(N, N, N)):
    z, y, x = _zyx_grid(sides)
    return torch.stack([fn(z, y, x), fn(z, y, x) ** 2 * 0.01 + z * 1e-3], dim=0)  # (C=2, D, H, W)


def _fake_field(x_cdhw: torch.Tensor, s: int) -> torch.Tensor:
    """Perfectly equivariant 'network': field index k IS crop voxel s*k (the sample_field contract)."""
    return x_cdhw[:, ::s, ::s, ::s]


def _queries(m=400, seed=0, around=None, spread=12.0):
    rng = np.random.default_rng(seed)
    if around is None:
        return rng.uniform(SAFE_LO, SAFE_HI, size=(m, 3))
    return np.clip(rng.normal(around, spread, size=(m, 3)), SAFE_LO, SAFE_HI)


# ----------------------------------------------------------------------------- group structure


def test_group_sizes_identity_and_determinants():
    oct48, rot24, d4 = octahedral48(), rotations24(), dihedral_yx8()
    assert len({g.name for g in oct48}) == 48 and oct48[0] == IDENTITY
    assert len(rot24) == 24 and all(np.isclose(np.linalg.det(g.matrix()), 1.0) for g in rot24)
    assert sum(g.det == -1 for g in oct48) == 24
    assert len(d4) == 8 and all(g.perm[0] == 0 and not g.flip[0] for g in d4)
    assert [len(TTA_GROUPS[k]()) for k in ("none", "d4yx", "rot24", "oct48")] == [1, 8, 24, 48]
    for g in oct48:  # orthogonal signed permutation, det matches
        r = g.matrix()
        assert np.allclose(r @ r.T, np.eye(3)) and np.isclose(np.linalg.det(r), g.det)


@pytest.mark.parametrize("group", ["d4yx", "rot24", "oct48"])
def test_group_closed_under_composition(group):
    syms = TTA_GROUPS[group]()
    x = torch.randn(4, 4, 4)
    images = {g.name: apply_crop(x, g) for g in syms}
    for a, b in itertools.product(syms, syms):
        ab = apply_crop(apply_crop(x, a), b)
        assert any(torch.equal(ab, img) for img in images.values()), (a.name, b.name)


# ----------------------------------------------------------------------------- index formulas


@pytest.mark.parametrize("g", octahedral48(), ids=lambda g: g.name)
def test_point_action_matches_array_action_exhaustively(g):
    sides = (4, 6, 8)  # non-cubic catches any perm/flip/extent mix-up
    x = torch.arange(int(np.prod(sides))).reshape(sides)
    y = apply_crop(x, g)
    q = np.stack(np.meshgrid(*[np.arange(n) for n in sides], indexing="ij"), -1).reshape(-1, 3)
    t = forward_points(q, g, sides).astype(np.int64)
    assert tuple(y.shape) == tuple(sides[p] for p in g.perm)
    assert torch.equal(y[t[:, 0], t[:, 1], t[:, 2]], x[q[:, 0], q[:, 1], q[:, 2]])
    assert torch.equal(invert_crop(y, g), x)
    assert np.allclose(inverse_points(t, g, sides), q)


@pytest.mark.parametrize("g", octahedral48(), ids=lambda g: g.name)
def test_affine_form_and_normals(g):
    rng = np.random.default_rng(1)
    q, n, t = rng.uniform(0, 127, (50, 3)), rng.normal(size=(50, 3)), rng.uniform(-4, 4, (50, 1))
    r = g.matrix()
    b = forward_points(np.zeros(3), g, (N, N, N))
    assert np.allclose(forward_points(q, g, (N, N, N)), q @ r.T + b)
    assert np.allclose(forward_vectors(n, g), n @ r.T)
    # T(p + t n) == T(p) + t R n  ->  transforming q_flat directly == transforming (p, n) separately
    assert np.allclose(forward_points(q + t * n, g, (N, N, N)), forward_points(q, g, (N, N, N)) + t * forward_vectors(n, g))


# ----------------------------------------------------------------------------- zero-shift exactness


@pytest.mark.parametrize("s", [1, 2, 4])
def test_zero_shift_tta_is_exact_for_all_48_on_multilinear_field(s):
    vol = _volume(_multilinear)
    q = _queries()
    z, y, x = (torch.from_numpy(q[:, i]) for i in range(3))
    truth = _multilinear(z, y, x)
    for g in octahedral48():
        field_g = _fake_field(apply_crop(vol, g), s)
        assert field_g.shape[1:] == (N // s,) * 3
        read = sample_field(field_g, torch.from_numpy(forward_points(q, g, (N, N, N))), s)[:, 0]
        assert torch.allclose(read, truth, atol=1e-9, rtol=0), (s, g.name, (read - truth).abs().max().item())


@pytest.mark.parametrize("s, n_f, expected_shift", [(1, 128, 0.0), (2, 64, 1.0), (4, 32, 3.0)])
def test_sub_voxel_trap_naive_field_unflip_is_off_by_s_minus_1(s, n_f, expected_shift):
    """k -> N_f-1-k reflects about voxel s(N_f-1)/2, not (N-1)/2: reads f(q + (s-1)) on the flipped axis."""
    q = _queries()
    for axis in range(3):
        f = [False, False, False]
        f[axis] = True
        g = type(IDENTITY)((0, 1, 2), tuple(f))
        vol_a = torch.stack([_zyx_grid((N, N, N))[axis]], 0)  # f = coordinate along flipped axis
        field_g = _fake_field(apply_crop(vol_a, g), s)
        assert (N - 1) - s * (n_f - 1) == expected_shift
        naive = sample_field(invert_crop(field_g, g), torch.from_numpy(q), s)[:, 0]
        exact = sample_field(field_g, torch.from_numpy(forward_points(q, g, (N, N, N))), s)[:, 0]
        truth = torch.from_numpy(q[:, axis])
        assert torch.allclose(naive - truth, torch.full_like(truth, expected_shift), atol=1e-9)
        assert torch.allclose(exact, truth, atol=1e-9)


# ----------------------------------------------------------------------------- asymmetric blob


def test_tta_invariance_on_asymmetric_blob_stride1_exact():
    """At s=1 every branch samples the same integer lattice -> all 48 branches agree to fp64 round-off."""
    vol = _volume(_blob)
    q = _queries(seed=2)
    ref = sample_field(vol, torch.from_numpy(q), 1)
    for g in octahedral48():
        read = sample_field(apply_crop(vol, g), torch.from_numpy(forward_points(q, g, (N, N, N))), 1)
        assert torch.allclose(read, ref, atol=1e-12, rtol=0), g.name
    # and the blob really is asymmetric: reading branch g at the UNtransformed q is badly wrong
    worst = min(
        (sample_field(apply_crop(vol, g), torch.from_numpy(q), 1) - ref).abs().max().item() for g in octahedral48()[1:]
    )
    assert worst > 0.1


@pytest.mark.parametrize("s", [2, 4])
def test_tta_on_asymmetric_blob_stride_s_zero_shift_vs_naive(s):
    """At s>1 branches sample different lattices: zero-shift error == ordinary interpolation error, naive >> it."""
    vol = _volume(_blob)
    q = _queries(m=2000, seed=3, around=(60.0, 62.0, 68.0))  # straddles both lobes
    z, y, x = (torch.from_numpy(q[:, i]) for i in range(3))
    truth = _blob(z, y, x)
    err_id = (sample_field(_fake_field(vol, s), torch.from_numpy(q), s)[:, 0] - truth).abs().mean().item()
    exact_errs, naive_errs, tta_sum = [], [], torch.zeros_like(truth)
    for g in octahedral48():
        field_g = _fake_field(apply_crop(vol, g), s)
        exact = sample_field(field_g, torch.from_numpy(forward_points(q, g, (N, N, N))), s)[:, 0]
        naive = sample_field(invert_crop(field_g, g), torch.from_numpy(q), s)[:, 0]
        exact_errs.append((exact - truth).abs().mean().item())
        naive_errs.append((naive - truth).abs().mean().item())
        tta_sum += exact
    tta_err = (tta_sum / 48 - truth).abs().mean().item()
    assert max(exact_errs) <= 1.6 * err_id + 1e-12  # every branch is as good as identity (lattice-limited only)
    assert tta_err <= 1.1 * err_id  # TTA mean keeps identity-level accuracy (convexity bias does not cancel)
    flipped = [e for g, e in zip(octahedral48(), naive_errs) if any(g.flip)]
    assert min(flipped) > 2.0 * max(exact_errs)  # trap: every flipped naive branch is >2x worse


# ----------------------------------------------------------------------------- eval-loop helper


def test_tta_window_logits_helper_matches_identity_on_equivariant_fake_model():
    torch.manual_seed(0)
    head = LinearInk(2).double().requires_grad_(False)
    s = 4
    vol = _volume(_multilinear)  # (2, D, H, W) used as both "ct" channel source and features
    ct_b = vol[0:1].float()  # (B=1, D, H, W)
    valid_b = torch.ones_like(ct_b, dtype=torch.bool)

    def fwd(ct, valid):  # fake stos: 2-channel field = [ct, ct] subsampled at stride s
        return torch.stack([ct, ct], 1)[:, :, ::s, ::s, ::s].double()

    q = _queries(m=300, seed=4)
    seen_shapes = []
    mean, each = tta_window_logits(
        fwd,
        lambda feats: ink_logits(head, feats),
        sample_field,
        ct_b,
        valid_b,
        [q],
        s,
        octahedral48(),
        crop_guard=seen_shapes.append,
        per_sym=True,
    )
    ident = ink_logits(head, sample_field(fwd(ct_b, valid_b)[0], torch.from_numpy(q).float(), s)).double().numpy()
    assert len(seen_shapes) == 48 and all(sh == (N, N, N) for sh in seen_shapes)
    assert each[0].shape == (48, len(q))
    # fp32 query cast (as in eval) -> ~1e-5 voxel round-off; multilinear slope <= ~1 -> logits agree to 1e-3
    assert np.abs(each[0] - ident[None]).max() < 1e-3
    assert np.abs(mean[0] - ident).max() < 1e-3


# ----------------------------------------------------------------------------- training-convention parity


@pytest.mark.parametrize("k, name", [(1, "+z-x+y"), (2, "+z-y-x"), (3, "+z+x-y")])
def test_matches_colab_train_lift9_rot90_convention(k, name):
    """colab_train_lift9 yx-aug: np.rot90(ct, k, axes=(1,2)) with p_y' = S - p_x, p_x' = p_y per quarter turn."""
    g = {s.name: s for s in dihedral_yx8()}[name]
    x = np.arange(4 * 6 * 6).reshape(4, 6, 6)
    assert torch.equal(apply_crop(torch.from_numpy(x), g), torch.from_numpy(np.rot90(x, k=k, axes=(1, 2)).copy()))
    rng = np.random.default_rng(5)
    p = rng.uniform(0, 127, (20, 3))
    q = p.copy()
    for _ in range(k):  # verbatim training update, S = crop_side - 1
        py, px = q[:, 1].copy(), q[:, 2].copy()
        q[:, 1], q[:, 2] = 127.0 - px, py
    assert np.allclose(forward_points(p, g, (N, N, N)), q)


def test_matches_colab_train_lift9_aug3d_convention():
    """--aug-3d: np.transpose(ct, perm), p = p[:, perm], then per-axis flip p[:, ax] = S - p[:, ax] in the NEW frame."""
    rng = np.random.default_rng(6)
    x = rng.normal(size=(5, 6, 7))
    p = rng.uniform(0, 4, (30, 3))
    sides = np.array(x.shape)
    for perm in itertools.permutations(range(3)):
        for flips in itertools.product((False, True), repeat=3):
            ct, pl = np.transpose(x, perm), p[:, perm].copy()
            for ax, do in enumerate(flips):
                if do:
                    ct = np.flip(ct, axis=ax)
                    pl[:, ax] = (sides[list(perm)][ax] - 1) - pl[:, ax]
            # same element expressed as CropSym: new-frame flip on axis ax == source-frame flip on axis perm[ax]
            src_flip = [False] * 3
            for ax, do in enumerate(flips):
                src_flip[perm[ax]] = do
            g = type(IDENTITY)(tuple(perm), tuple(src_flip))
            assert torch.equal(apply_crop(torch.from_numpy(x.copy()), g), torch.from_numpy(ct.copy()))
            assert np.allclose(forward_points(p, g, x.shape), pl)

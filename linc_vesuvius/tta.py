"""Exact zero-shift 3D test-time augmentation (TTA) for stos-style feature fields.

Field convention (vesuvius.ink_detection.stos.model.sample_field, align_corners=True):
    field index k along an axis sits at crop voxel  v = s * k,   reach = s * (N_f - 1).

A crop symmetry g maps crop voxel v -> T_g(v) using the *crop* extent (N - 1), never the field
reach s * (N_f - 1). We never resample or un-transform the transformed field; we evaluate

    sample_field(field_g, T_g(q), s)

which reads branch g at exactly the physical point q (0.000-voxel shift, no second interpolation).
Un-flipping the field instead (k -> N_f - 1 - k) reflects about voxel s*(N_f-1)/2 instead of
(N-1)/2 and lands (N - 1) - s*(N_f - 1) = s - 1 voxels off (3 vox at s=4, 1 vox at s=2).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import torch


@dataclass(frozen=True)
class CropSym:
    """Signed axis permutation acting on (..., Z, Y, X) crops (an element of the 48-element group O_h).

    Array action (torch):  Y = X.flip(dims where flip[a]).permute(perm)      (flip in SOURCE axes, then permute)
    Point action (zyx):    T(q)[i] = (N[p] - 1) - q[p] if flip[p] else q[p],   with p = perm[i], N = SOURCE sides
    Vector action (zyx):   R(n)[i] = -n[p]            if flip[p] else n[p]
    """

    perm: tuple[int, int, int]
    flip: tuple[bool, bool, bool]

    @property
    def name(self) -> str:
        return "".join(("-" if self.flip[p] else "+") + "zyx"[p] for p in self.perm)

    @property
    def det(self) -> int:
        inversions = sum(1 for i in range(3) for j in range(i + 1, 3) if self.perm[i] > self.perm[j])
        return -1 if (inversions + sum(self.flip)) % 2 else 1

    def matrix(self) -> np.ndarray:
        """Linear part R (3x3, zyx) so that T(q) = R @ q + b."""
        r = np.zeros((3, 3), dtype=np.float64)
        for i, p in enumerate(self.perm):
            r[i, p] = -1.0 if self.flip[p] else 1.0
        return r


IDENTITY = CropSym((0, 1, 2), (False, False, False))


def octahedral48() -> list[CropSym]:
    """All 48 signed permutations (24 proper rotations + 24 improper). Identity first."""
    return [
        CropSym(tuple(p), tuple(f))  # type: ignore[arg-type]
        for p in itertools.permutations(range(3))
        for f in itertools.product((False, True), repeat=3)
    ]


def rotations24() -> list[CropSym]:
    """The 24 proper (det = +1) cube rotations."""
    return [g for g in octahedral48() if g.det == 1]


def dihedral_yx8() -> list[CropSym]:
    """D4 acting on the (y, x) plane: z untouched; {identity, yx-transpose} x {flip y} x {flip x}."""
    return [g for g in octahedral48() if g.perm[0] == 0 and not g.flip[0]]


TTA_GROUPS: dict[str, Callable[[], list[CropSym]]] = {
    "none": lambda: [IDENTITY],
    "d4yx": dihedral_yx8,
    "rot24": rotations24,
    "oct48": octahedral48,
}


def apply_crop(x: torch.Tensor, g: CropSym) -> torch.Tensor:
    """Transform the last three (Z, Y, X) dims of `x` by g. Works for (D,H,W), (B,D,H,W), (B,C,D,H,W)."""
    lead = x.ndim - 3
    dims = [lead + a for a in range(3) if g.flip[a]]
    if dims:
        x = x.flip(dims)
    return x.permute(*range(lead), *(lead + p for p in g.perm))


def invert_crop(y: torch.Tensor, g: CropSym) -> torch.Tensor:
    """Exact inverse of apply_crop (for crop-resolution arrays only; NOT a valid field un-transform at s > 1)."""
    lead = y.ndim - 3
    inv = [g.perm.index(a) for a in range(3)]
    x = y.permute(*range(lead), *(lead + i for i in inv))
    dims = [lead + a for a in range(3) if g.flip[a]]
    return x.flip(dims) if dims else x


def forward_points(q_zyx: np.ndarray, g: CropSym, sides_zyx: Sequence[int]) -> np.ndarray:
    """Map source-crop zyx voxel coords (..., 3) to the transformed crop's frame. float64, exact."""
    q = np.asarray(q_zyx, dtype=np.float64)
    top = np.asarray(sides_zyx, dtype=np.float64) - 1.0  # crop extent N - 1 (NOT s * (N_f - 1))
    u = np.where(np.asarray(g.flip), top - q, q)
    return u[..., list(g.perm)]


def inverse_points(t_zyx: np.ndarray, g: CropSym, sides_zyx: Sequence[int]) -> np.ndarray:
    """Inverse of forward_points; `sides_zyx` are the SOURCE crop sides."""
    t = np.asarray(t_zyx, dtype=np.float64)
    u = t[..., [g.perm.index(a) for a in range(3)]]
    top = np.asarray(sides_zyx, dtype=np.float64) - 1.0
    return np.where(np.asarray(g.flip), top - u, u)


def forward_vectors(n_zyx: np.ndarray, g: CropSym) -> np.ndarray:
    """Map direction vectors (normals). Equals (R @ n.T).T; no translation."""
    n = np.asarray(n_zyx, dtype=np.float64)
    return np.where(np.asarray(g.flip), -n, n)[..., list(g.perm)]


def tta_window_logits(
    forward_field_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    logits_fn: Callable[[torch.Tensor], torch.Tensor],
    sample_fn: Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor],
    ct_b: torch.Tensor,
    valid_b: torch.Tensor,
    q_per_window: Sequence[np.ndarray | None],
    field_stride: int,
    syms: Sequence[CropSym],
    *,
    crop_guard: Callable[[tuple[int, int, int]], None] | None = None,
    autocast: bool = False,
    per_sym: bool = False,
) -> tuple[list[np.ndarray | None], list[np.ndarray | None] | None]:
    """Mean-over-symmetries ink logits for every window's float64 crop-local zyx query set.

    Returns (mean_logits_per_window, per_sym_logits_per_window_or_None) where per-sym arrays are (G, M).
    """
    side_zyx = tuple(int(n) for n in ct_b.shape[1:])
    sums = [None if q is None or len(q) == 0 else np.zeros(len(q), np.float64) for q in q_per_window]
    each = [None if s is None else np.zeros((len(syms), len(s)), np.float32) for s in sums] if per_sym else None
    for gi, g in enumerate(syms):
        ct_g = apply_crop(ct_b, g).contiguous()
        valid_g = apply_crop(valid_b, g).contiguous()
        if crop_guard is not None:
            crop_guard(tuple(int(n) for n in ct_g.shape[1:]))
        with torch.no_grad(), torch.autocast(device_type=ct_b.device.type, dtype=torch.bfloat16, enabled=autocast):
            field_g = forward_field_fn(ct_g, valid_g)
        with torch.no_grad():
            for k, q in enumerate(q_per_window):
                if sums[k] is None:
                    continue
                tq = torch.from_numpy(forward_points(q, g, side_zyx).astype(np.float32)).to(ct_b.device)
                lg = logits_fn(sample_fn(field_g[k], tq, field_stride)).float().cpu().numpy().astype(np.float64)
                sums[k] += lg
                if each is not None:
                    each[k][gi] = lg
    return [None if s is None else s / len(syms) for s in sums], each

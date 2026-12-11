"""Lift9 Normal-Ray MIL Loss & Umbilicus-Conditioned 3D Ink Wrapper (Arm S: widened stos).

Strictly enforces 3D Ink Prize inference invariants (no mesh/tifxyz imports in inference path,
physical crop edge <= 2.5 mm verified via guard.check_infer_crop_edge).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from linc_vesuvius.guard import check_infer_crop_edge


def sample_normal_ray_logits(
    logits_11dhw: torch.Tensor,
    p0_local_n3: torch.Tensor,
    normal_n3: torch.Tensor,
    offsets_t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Trilinearly sample 3D ink logits along normal rays p0 + t * n inside a crop.

    Args:
        logits_11dhw: (1, 1, D, H, W) float32/bf16 predicted logit volume.
        p0_local_n3:  (N, 3) crop-local zyx coordinates.
        normal_n3:    (N, 3) unit normal zyx vectors.
        offsets_t:    (T,) offsets along normal in voxels (e.g. -4..+4 step 0.5).

    Returns:
        vals_nt:  (N, T) sampled logits.
        valid_n:  (N,) bool mask where ALL T ray points lie strictly inside [1, side - 2].
    """
    _, _, D, H, W = logits_11dhw.shape
    pts_nt3 = p0_local_n3[:, None, :] + offsets_t[None, :, None] * normal_n3[:, None, :]
    bounds = torch.tensor([D - 2.0, H - 2.0, W - 2.0], device=pts_nt3.device, dtype=pts_nt3.dtype)
    in_lo = (pts_nt3 >= 1.0).all(dim=-1)
    in_hi = (pts_nt3 <= bounds).all(dim=-1)
    valid_n = (in_lo & in_hi).all(dim=-1)

    # Normalize zyx -> [-1, 1] in (x, y, z) order for F.grid_sample(align_corners=True)
    denom = torch.tensor([D - 1.0, H - 1.0, W - 1.0], device=pts_nt3.device, dtype=pts_nt3.dtype)
    grid_zyx = 2.0 * pts_nt3 / denom - 1.0
    grid_xyz = grid_zyx.flip(-1)[None, :, :, None, :]  # (1, N, T, 1, 3)

    sampled = F.grid_sample(
        logits_11dhw.float(),
        grid_xyz.float(),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )  # (1, 1, N, T, 1)
    return sampled[0, 0, :, :, 0], valid_n


def lift9_mil_loss(
    logits_11dhw: torch.Tensor,
    p0_local_n3: torch.Tensor,
    normal_n3: torch.Tensor,
    labels_n: torch.Tensor,
    weights_n: torch.Tensor,
    *,
    tau: float = 0.5,
    lambda_bleed: float = 0.25,
    lambda_neg: float = 0.1,
    lambda_loc: float = 0.05,
    band_steps: int = 17,
    band_half: float = 4.0,
    off_scale: float = 1.0,
    center_anchor: float = 0.0,
    loss_mode: str = "bce",
    class_prior: float = 0.08,
) -> dict[str, torch.Tensor]:
    """Multiple-Instance Learning normal-ray loss + off-sheet anti-bleed + peak sharpness.

    Uses zero-bias softmax-weighted MIL pooling along the normal ray so sharp 1-voxel
    ink sheets are never penalized relative to thick blobs.

    Supports two non-saturating log-loss bag objectives (mathematically immune to
    all-negative vanishing-gradient collapse):
      - `bce`: class-balanced binary cross-entropy on positive vs negative bags.
      - `nnpu` / `pu_bce`: class-balanced Positive-Unlabeled trimmed log-loss — drops
        the top `class_prior` fraction of highest-scoring `label==0` bags per crop
        from the negative loss so unlabeled faint ink on non-ink pixels never corrupts
        gradients, while keeping full unsaturated `softplus(-s)` restoring force on
        every positive ink bag.

    Note: when `logits_11dhw` has spatial field stride `s` (e.g. s=4 for stos-25.57m),
    pass `p0_local_n3 = p0_input / s`, `band_half = 4.0 / s`, and `off_scale = 1.0 / s`
    so both the MIL band and the off-sheet bleed offsets [6..14] match exact input-voxel
    physical distances (~56-130 um at 9.36 um).
    """
    device = logits_11dhw.device
    offsets_bag = torch.linspace(-band_half, band_half, band_steps, device=device)
    z_bag, valid_bag = sample_normal_ray_logits(logits_11dhw, p0_local_n3, normal_n3, offsets_bag)

    w = weights_n * valid_bag.float()

    # Zero-bias softmax-weighted smooth-max MIL pooling along the normal ray,
    # optionally blended with the exact t=0 sheet center logit to align point_auc with band_max_auc.
    p_bag = F.softmax(z_bag / tau, dim=-1)
    s_pool = (p_bag * z_bag).sum(dim=-1)
    ca = float(max(0.0, min(1.0, center_anchor)))
    if ca > 0.0:
        z_center = z_bag[:, band_steps // 2]
        s_bag = (1.0 - ca) * s_pool + ca * z_center
    else:
        s_bag = s_pool

    pos_w = w * (labels_n > 0.75).float()
    neg_w = w * (labels_n < 0.25).float()
    pos_total = pos_w.sum()
    neg_total = neg_w.sum()
    has_pos = pos_total > 0.5
    has_neg = neg_total > 0.5
    pos_sum = pos_total.clamp_min(1e-6)
    neg_sum = neg_total.clamp_min(1e-6)

    if loss_mode in ("nnpu", "pu_bce"):
        # Class-balanced trimmed-PU log-loss:
        # 1. Full unsaturated softplus(-s) on positive bags (gradient stays -1 even at s=-10).
        # 2. Trim top `class_prior` highest-scoring negative bags (likely missed faint ink)
        #    and apply unsaturated softplus(+s) to the clean negative majority.
        l_pos = (F.softplus(-s_bag) * pos_w).sum() / pos_sum if has_pos else torch.zeros((), device=device)
        if has_neg:
            neg_idx = torch.nonzero(neg_w > 0.0, as_tuple=False).squeeze(-1)
            neg_scores = s_bag[neg_idx]
            neg_weights = neg_w[neg_idx]
            n_neg = int(neg_scores.numel())
            trim_k = int(math.floor(n_neg * max(0.0, min(0.25, float(class_prior)))))
            if trim_k > 0 and n_neg - trim_k >= 4:
                keep_k = n_neg - trim_k
                # Keep the `keep_k` lowest-scoring (cleanest non-ink) negative bags
                _, keep_rel = torch.topk(neg_scores, k=keep_k, largest=False)
                clean_s = neg_scores[keep_rel]
                clean_w = neg_weights[keep_rel]
                l_neg_bag = (F.softplus(clean_s) * clean_w).sum() / clean_w.sum().clamp_min(1e-6)
            else:
                l_neg_bag = (F.softplus(neg_scores) * neg_weights).sum() / neg_sum
        else:
            l_neg_bag = torch.zeros((), device=device)
        denom_parts = float(int(has_pos) + int(has_neg)) or 1.0
        l_mil = (l_pos + l_neg_bag) / denom_parts
    elif loss_mode == "bce":
        l_pos = (F.softplus(-s_bag) * pos_w).sum() / pos_sum if has_pos else torch.zeros((), device=device)
        l_neg_bag = (F.softplus(s_bag) * neg_w).sum() / neg_sum if has_neg else torch.zeros((), device=device)
        denom_parts = float(int(has_pos) + int(has_neg)) or 1.0
        l_mil = (l_pos + l_neg_bag) / denom_parts
    else:
        raise ValueError(f"Unsupported loss_mode {loss_mode!r}; expected 'bce', 'pu_bce', or 'nnpu'")

    # Negative bags: gentle off-peak ray suppression on clean negative bags
    l_neg = (
        (F.softplus(z_bag).mean(dim=-1) * neg_w).sum() / neg_sum
        if has_neg
        else torch.zeros((), device=device)
    )

    # Positive bags: localization entropy (prefer one sharp peak per sheet) + off-sheet bleed suppression
    p_dist = F.softmax(z_bag, dim=-1)
    entropy = -(p_dist * torch.log(p_dist.clamp_min(1e-8))).sum(dim=-1) / math.log(band_steps)
    l_loc = (entropy * pos_w).sum() / pos_sum if has_pos else torch.zeros((), device=device)

    # Off-sheet bleed along |t| in [6, 14] input voxels (scaled to field stride via off_scale)
    off_t = float(off_scale) * torch.tensor(
        [-14.0, -12.0, -10.0, -8.0, -6.0, 6.0, 8.0, 10.0, 12.0, 14.0], device=device
    )
    z_off, valid_off = sample_normal_ray_logits(logits_11dhw, p0_local_n3, normal_n3, off_t)
    off_w = pos_w * valid_off.float()
    l_bleed = (
        (torch.sigmoid(z_off).mean(dim=-1) * off_w).sum() / off_w.sum().clamp_min(1e-6)
        if off_w.sum() > 0.5
        else torch.zeros((), device=device)
    )

    total = l_mil + lambda_neg * l_neg + lambda_bleed * l_bleed + lambda_loc * l_loc
    return {
        "loss": total,
        "l_mil": l_mil.detach(),
        "l_neg": l_neg.detach(),
        "l_bleed": l_bleed.detach(),
        "l_loc": l_loc.detach(),
        "valid_bags": valid_bag.sum().detach(),
    }


class ScoreMemoryBank:
    """Detached per-class FIFO ring buffer for cross-crop pairwise logistic ROC-AUC loss (v6)."""

    def __init__(self, capacity: int = 16384) -> None:
        self.capacity = int(capacity)
        self.pos_buf: torch.Tensor | None = None
        self.neg_buf: torch.Tensor | None = None

    @torch.no_grad()
    def update(self, pos_scores: torch.Tensor, neg_scores: torch.Tensor) -> None:
        if pos_scores.numel() > 0:
            p = pos_scores.detach().float().reshape(-1)
            self.pos_buf = p[-self.capacity :] if self.pos_buf is None else torch.cat([self.pos_buf.to(p.device), p])[-self.capacity :]
        if neg_scores.numel() > 0:
            n = neg_scores.detach().float().reshape(-1)
            self.neg_buf = n[-self.capacity :] if self.neg_buf is None else torch.cat([self.neg_buf.to(n.device), n])[-self.capacity :]

    def pairwise_logistic_loss(
        self,
        pos_scores: torch.Tensor,
        neg_scores: torch.Tensor,
        *,
        max_side: int = 1024,
        max_bank: int = 2048,
    ) -> torch.Tensor:
        """Cross-crop pairwise logistic ranking loss: softplus(-(s_pos - s_neg)).

        Compares active batch positives against (batch + bank) negatives and active batch negatives
        against (batch + bank) positives so every crop is calibrated globally, not per-crop.
        """
        device = pos_scores.device if pos_scores.numel() > 0 else neg_scores.device
        p_curr = pos_scores.float().reshape(-1)
        n_curr = neg_scores.float().reshape(-1)
        if p_curr.numel() > max_side:
            idx = torch.randperm(p_curr.numel(), device=device)[:max_side]
            p_curr = p_curr[idx]
        if n_curr.numel() > max_side:
            idx = torch.randperm(n_curr.numel(), device=device)[:max_side]
            n_curr = n_curr[idx]

        terms: list[torch.Tensor] = []
        # 1) Active positives vs (active negatives + detached negative bank)
        if p_curr.numel() > 0:
            neg_pool_parts = [n_curr.detach()] if n_curr.numel() > 0 else []
            if self.neg_buf is not None and self.neg_buf.numel() > 0:
                nb = self.neg_buf.to(device)
                if nb.numel() > max_bank:
                    nb = nb[torch.randperm(nb.numel(), device=device)[:max_bank]]
                neg_pool_parts.append(nb)
            if neg_pool_parts:
                n_ref = torch.cat(neg_pool_parts)
                terms.append(F.softplus(-(p_curr[:, None] - n_ref[None, :])).mean())

        # 2) Active negatives vs (active positives + detached positive bank)
        if n_curr.numel() > 0:
            pos_pool_parts = [p_curr.detach()] if p_curr.numel() > 0 else []
            if self.pos_buf is not None and self.pos_buf.numel() > 0:
                pb = self.pos_buf.to(device)
                if pb.numel() > max_bank:
                    pb = pb[torch.randperm(pb.numel(), device=device)[:max_bank]]
                pos_pool_parts.append(pb)
            if pos_pool_parts:
                p_ref = torch.cat(pos_pool_parts)
                terms.append(F.softplus(-(p_ref[:, None] - n_curr[None, :])).mean())

        if not terms:
            return torch.zeros((), device=device)
        return sum(terms) / float(len(terms))


class PriorEMA:
    """Cross-micro-batch running estimate of the weighted positive fraction (v8 ``bce_prior_mode='ema'``).

    Tracks EMAs of the positive and negative weight sums separately, so ``pi_hat`` is a property of the
    data stream and not of the current crop: with batch_size=1 it no longer renormalises every crop.
    """

    def __init__(self, momentum: float = 0.99) -> None:
        self.momentum = float(momentum)
        self.w_pos: float | None = None
        self.w_neg: float | None = None

    def update(self, w_pos: float, w_neg: float) -> float:
        w_pos, w_neg = float(w_pos), float(w_neg)
        if self.w_pos is None or self.w_neg is None:
            self.w_pos, self.w_neg = w_pos, w_neg
        else:
            m = self.momentum
            self.w_pos = m * self.w_pos + (1.0 - m) * w_pos
            self.w_neg = m * self.w_neg + (1.0 - m) * w_neg
        tot = self.w_pos + self.w_neg
        return min(0.99, max(0.01, self.w_pos / tot)) if tot > 0.0 else 0.5


def _air_gate_softplus(
    logits_b1dhw: torch.Tensor,
    ct_bdhw: torch.Tensor,
    valid_bdhw: torch.Tensor,
    b: int,
    air_ct_cap: float,
) -> torch.Tensor | None:
    """Label-free air-gated suppression for crop ``b`` (shared by v6 and v8; None when no air cell).

    Conservative air-gap mask on the field grid: max-pool CT into field cells so any cell touching
    papyrus stays excluded, and require every native voxel in the cell to be valid.
    """
    _, _, Df, Hf, Wf = logits_b1dhw.shape
    ct_b = ct_bdhw[b : b + 1, None].float()
    val_b = valid_bdhw[b : b + 1, None].float()
    ct_cell_max = F.adaptive_max_pool3d(ct_b, (Df, Hf, Wf))[0, 0]
    val_cell_all = F.adaptive_avg_pool3d(val_b, (Df, Hf, Wf))[0, 0] > 0.99
    if not val_cell_all.any():
        return None
    valid_vals = ct_cell_max[val_cell_all]
    # Exact 10th percentile capped at air_ct_cap (0.25)
    q10 = torch.quantile(valid_vals, 0.10).item() if valid_vals.numel() >= 16 else air_ct_cap
    thresh = min(float(air_ct_cap), float(q10))
    air_mask = val_cell_all & (ct_cell_max <= thresh)
    if not air_mask.any():
        return None
    return F.softplus(logits_b1dhw[b, 0][air_mask].float()).mean()


def lift9_v6_batch_loss(
    logits_b1dhw: torch.Tensor,
    ct_bdhw: torch.Tensor,
    valid_bdhw: torch.Tensor,
    p0_field_bn3: torch.Tensor,
    normal_bn3: torch.Tensor,
    labels_bn: torch.Tensor,
    weights_bn: torch.Tensor,
    *,
    point_exact_mask: torch.Tensor | None = None,
    score_bank: ScoreMemoryBank | None = None,
    tau: float = 0.5,
    band_steps: int = 17,
    band_half: float = 1.0,
    center_anchor: float = 0.35,
    target_prior: float = 0.30,
    class_prior_trim: float = 0.05,
    lambda_pair: float = 0.5,
    lambda_neg: float = 0.1,
    lambda_air: float = 0.25,
    lambda_loc: float = 0.05,
    air_ct_cap: float = 0.25,
    bce_prior_mode: str = "batch",
    prior_ema: PriorEMA | None = None,
    mil_bce_weight: float = 1.0,
    score_bank_exact: ScoreMemoryBank | None = None,
) -> dict[str, torch.Tensor]:
    """Fable v6/v7 batch-pooled Lift9 objective (fixes per-crop calibration erasure & neighbor-wrap bleed).

    1. Batch-pooled, prior-matched trimmed-PU BCE (target_prior=0.30, NO per-crop 50/50 normalization).
    2. Cross-crop pairwise logistic AUC loss (`L_pair`) with optional 16,384-entry FIFO ScoreMemoryBank.
    3. Label-free Air-Gated Localization (`L_air`) replacing neighbor-wrap-corrupting `L_bleed`.
    4. Batch-pooled ray suppression (`L_neg`) and peak sharpness entropy (`L_loc`) on MIL crops;
       exact voxel-level supervision (`t=0`, no MIL band pooling) on Tier-1 human 3D scribble crops
       where `point_exact_mask[b]` is True (keeps verso/verso_fibre/air negatives sharp).

    v8 calibration controls (defaults reproduce v6/v7 exactly):
      - ``bce_prior_mode``: ``"batch"`` re-weights to ``target_prior`` with ``pi_hat`` of THIS call's bags,
        which is algebraically ``pi * mean_P + (1 - pi) * mean_N`` (per-crop class normalisation when the
        call holds one crop). ``"ema"`` uses a ``PriorEMA`` running ``pi_hat`` (fixed class weights, no
        per-call normalisation). ``"none"`` is plain weighted BCE (natural label prior, no re-weighting).
      - ``mil_bce_weight``: multiplies the BCE weight of MIL (non-exact) bags; 0 makes Lift9 rank-only.
      - ``score_bank_exact``: when given, exact-point scores and MIL-pooled scores are ranked in separate
        banks (a softmax-pooled band score is biased upward relative to a single t=0 logit).
    """
    if bce_prior_mode not in ("batch", "ema", "none"):
        raise ValueError(f"Unsupported bce_prior_mode {bce_prior_mode!r}; expected 'batch', 'ema' or 'none'")
    if bce_prior_mode == "ema" and prior_ema is None:
        raise ValueError("bce_prior_mode='ema' requires a PriorEMA instance (prior_ema=...)")
    B, _, Df, Hf, Wf = logits_b1dhw.shape
    device = logits_b1dhw.device
    offsets_bag = torch.linspace(-band_half, band_half, band_steps, device=device)
    zero_off = torch.zeros((1,), device=device)
    ca = float(max(0.0, min(1.0, center_anchor)))

    all_s: list[torch.Tensor] = []
    all_lbl: list[torch.Tensor] = []
    all_w: list[torch.Tensor] = []
    all_x: list[torch.Tensor] = []
    mil_z: list[torch.Tensor] = []
    mil_lbl: list[torch.Tensor] = []
    mil_w: list[torch.Tensor] = []
    air_losses: list[torch.Tensor] = []

    for b in range(B):
        is_exact = bool(point_exact_mask[b].item()) if point_exact_mask is not None else False
        if is_exact:
            z_pt, valid_pt = sample_normal_ray_logits(
                logits_b1dhw[b : b + 1], p0_field_bn3[b], normal_bn3[b], zero_off
            )
            w_b = weights_bn[b] * valid_pt.float()
            keep = w_b > 0.5
            if keep.any():
                all_s.append(z_pt[keep, 0])
                all_lbl.append(labels_bn[b][keep])
                all_w.append(w_b[keep])
                all_x.append(torch.ones(int(keep.sum()), dtype=torch.bool, device=device))
        else:
            z_bag, valid_bag = sample_normal_ray_logits(
                logits_b1dhw[b : b + 1], p0_field_bn3[b], normal_bn3[b], offsets_bag
            )
            w_b = weights_bn[b] * valid_bag.float()
            keep = w_b > 0.5
            if keep.any():
                zk = z_bag[keep]
                p_bag = F.softmax(zk / tau, dim=-1)
                s_pool = (p_bag * zk).sum(dim=-1)
                s_k = (1.0 - ca) * s_pool + ca * zk[:, band_steps // 2] if ca > 0.0 else s_pool
                all_s.append(s_k)
                all_lbl.append(labels_bn[b][keep])
                all_w.append(w_b[keep])
                all_x.append(torch.zeros(int(keep.sum()), dtype=torch.bool, device=device))
                mil_z.append(zk)
                mil_lbl.append(labels_bn[b][keep])
                mil_w.append(w_b[keep])

        if lambda_air > 0.0:
            l_air_b = _air_gate_softplus(logits_b1dhw, ct_bdhw, valid_bdhw, b, air_ct_cap)
            if l_air_b is not None:
                air_losses.append(l_air_b)

    l_air = sum(air_losses) / float(len(air_losses)) if air_losses else torch.zeros((), device=device)

    if not all_s:
        zero = torch.zeros((), device=device)
        return {
            "loss": lambda_air * l_air,
            "l_mil": zero,
            "l_pair": zero,
            "l_air": l_air.detach(),
            "l_neg": zero,
            "l_loc": zero,
            "valid_bags": zero,
        }

    s_all = torch.cat(all_s, dim=0)
    y_all = torch.cat(all_lbl, dim=0)
    w_all = torch.cat(all_w, dim=0)
    x_all = torch.cat(all_x, dim=0)  # True = exact-point (Tier-1) score, False = MIL-pooled band score

    pos_mask = y_all > 0.75
    neg_mask = y_all < 0.25
    pos_s = s_all[pos_mask]
    pos_w = w_all[pos_mask]
    neg_s_raw = s_all[neg_mask]
    neg_w_raw = w_all[neg_mask]
    pos_x = x_all[pos_mask]
    neg_x = x_all[neg_mask]

    # Batch-level top-`class_prior_trim` negative trim (protects unlabeled faint ink)
    n_neg = int(neg_s_raw.numel())
    trim_k = int(math.floor(n_neg * max(0.0, min(0.25, float(class_prior_trim)))))
    if trim_k > 0 and n_neg - trim_k >= 8:
        _, keep_rel = torch.topk(neg_s_raw, k=n_neg - trim_k, largest=False)
        neg_s = neg_s_raw[keep_rel]
        neg_w = neg_w_raw[keep_rel]
        neg_x = neg_x[keep_rel]
    else:
        neg_s = neg_s_raw
        neg_w = neg_w_raw

    # BCE weights: MIL (non-exact) bags can be down-weighted or removed from the calibrating term
    mbw = float(mil_bce_weight)
    if mbw != 1.0:
        pos_bw = pos_w * torch.where(pos_x, torch.ones_like(pos_w), torch.full_like(pos_w, mbw))
        neg_bw = neg_w * torch.where(neg_x, torch.ones_like(neg_w), torch.full_like(neg_w, mbw))
    else:
        pos_bw, neg_bw = pos_w, neg_w
    w_pos_sum = pos_bw.sum()
    w_neg_sum = neg_bw.sum()
    pi = float(max(0.05, min(0.95, target_prior)))
    if bce_prior_mode == "batch":
        # Legacy v6/v7: pi_hat from THIS call's bags == pi * mean_P + (1 - pi) * mean_N (per-call class normalisation)
        if w_pos_sum > 0.5 and w_neg_sum > 0.5:
            w_tot = w_pos_sum + w_neg_sum
            pi_hat = (w_pos_sum / w_tot).clamp(0.01, 0.99)
            pos_scale = pi / pi_hat
            neg_scale = (1.0 - pi) / (1.0 - pi_hat)
            eff_w_pos = pos_bw * pos_scale
            eff_w_neg = neg_bw * neg_scale
            l_bce = (
                (F.softplus(-pos_s) * eff_w_pos).sum() + (F.softplus(neg_s) * eff_w_neg).sum()
            ) / (eff_w_pos.sum() + eff_w_neg.sum()).clamp_min(1e-6)
        elif w_pos_sum > 0.5:
            l_bce = (F.softplus(-pos_s) * pos_bw).sum() / w_pos_sum.clamp_min(1e-6)
        elif w_neg_sum > 0.5:
            l_bce = (F.softplus(neg_s) * neg_bw).sum() / w_neg_sum.clamp_min(1e-6)
        else:
            l_bce = torch.zeros((), device=device)
    else:
        # v8: fixed class weights (running pi_hat) or none at all; a single-class crop keeps its full weight
        if bce_prior_mode == "ema":
            pi_hat_f = prior_ema.update(float(w_pos_sum.detach()), float(w_neg_sum.detach()))
            pos_scale_f, neg_scale_f = pi / pi_hat_f, (1.0 - pi) / (1.0 - pi_hat_f)
        else:
            pos_scale_f, neg_scale_f = 1.0, 1.0
        den = pos_scale_f * w_pos_sum + neg_scale_f * w_neg_sum
        if float(den.detach()) > 1e-6:
            l_bce = (
                pos_scale_f * (F.softplus(-pos_s) * pos_bw).sum() + neg_scale_f * (F.softplus(neg_s) * neg_bw).sum()
            ) / den
        else:
            l_bce = torch.zeros((), device=device)

    # Cross-crop pairwise logistic AUC loss using FIFO ScoreMemoryBank
    if lambda_pair > 0.0:
        if score_bank_exact is None:
            if score_bank is not None:
                l_pair = score_bank.pairwise_logistic_loss(pos_s, neg_s)
                score_bank.update(pos_s, neg_s)
            else:
                l_pair = ScoreMemoryBank(0).pairwise_logistic_loss(pos_s, neg_s)
        else:
            # Separate rankings per score type, blended by bag count
            l_pair = torch.zeros((), device=device)
            n_pairs_tot = float(pos_s.numel() + neg_s.numel())
            for bank_k, p_k, n_k in (
                (score_bank, pos_s[~pos_x], neg_s[~neg_x]),
                (score_bank_exact, pos_s[pos_x], neg_s[neg_x]),
            ):
                n_k_tot = p_k.numel() + n_k.numel()
                if n_k_tot == 0:
                    continue
                bank_use = bank_k if bank_k is not None else ScoreMemoryBank(0)
                l_pair = l_pair + (n_k_tot / n_pairs_tot) * bank_use.pairwise_logistic_loss(p_k, n_k)
                if bank_k is not None:
                    bank_k.update(p_k, n_k)
    else:
        l_pair = torch.zeros((), device=device)

    # Batch-pooled ray negative suppression + positive localization entropy (MIL crops only)
    if mil_z:
        z_mil_all = torch.cat(mil_z, dim=0)
        y_mil_all = torch.cat(mil_lbl, dim=0)
        w_mil_all = torch.cat(mil_w, dim=0)
        mil_neg_m = y_mil_all < 0.25
        mil_pos_m = y_mil_all > 0.75
        if mil_neg_m.any():
            l_neg = (F.softplus(z_mil_all[mil_neg_m]).mean(dim=-1) * w_mil_all[mil_neg_m]).sum() / w_mil_all[mil_neg_m].sum().clamp_min(1e-6)
        else:
            l_neg = torch.zeros((), device=device)
        if mil_pos_m.any():
            p_dist = F.softmax(z_mil_all[mil_pos_m], dim=-1)
            entropy = -(p_dist * torch.log(p_dist.clamp_min(1e-8))).sum(dim=-1) / math.log(band_steps)
            l_loc = (entropy * w_mil_all[mil_pos_m]).sum() / w_mil_all[mil_pos_m].sum().clamp_min(1e-6)
        else:
            l_loc = torch.zeros((), device=device)
    else:
        l_neg = torch.zeros((), device=device)
        l_loc = torch.zeros((), device=device)

    total = l_bce + lambda_pair * l_pair + lambda_neg * l_neg + lambda_air * l_air + lambda_loc * l_loc
    return {
        "loss": total,
        "l_mil": l_bce.detach(),
        "l_pair": l_pair.detach(),
        "l_air": l_air.detach(),
        "l_neg": l_neg.detach(),
        "l_loc": l_loc.detach(),
        "valid_bags": torch.tensor(float(s_all.numel()), device=device),
    }


# Tier-2 cross-scan teacher depth offsets in lo-scan (Lift9, ~9 um) native voxels: -6 .. +6 step 0.75.
# MUST equal scripts/build_tier2_distill_targets.py::ray_offsets() (N_OFFSETS=17, T_MAX_VOX9=6.0), which
# the builder stamps into manifest["rays"]["t_offsets_vox9"]; the trainer verifies that fail-closed.
# Every value is an exact binary fraction, so this tuple is bit-identical to np.linspace(-6, 6, 17).
OFFSETS_VOX9: tuple[float, ...] = tuple(-6.0 + 0.75 * k for k in range(17))


def lift9_v8_distill_loss(
    logits_b1dhw: torch.Tensor,
    ct_bdhw: torch.Tensor,
    valid_bdhw: torch.Tensor,
    p0_field_bn3: torch.Tensor,
    normal_bn3: torch.Tensor,
    teacher_logits_bn17: torch.Tensor,
    weights_bn: torch.Tensor,
    *,
    off_scale: float = 1.0,
    offsets_vox9: tuple[float, ...] | torch.Tensor | None = None,
    temp: float = 1.0,
    pos_thresh: float = 0.35,
    pos_boost: float = 2.0,
    lambda_air: float = 0.25,
    air_ct_cap: float = 0.25,
    lambda_rank: float = 0.25,
    rank_min_gap: float = 0.10,
    max_rank_rays: int = 1024,
) -> dict[str, torch.Tensor]:
    """Fable v8 Tier-2 cross-scan depth-resolved teacher distillation (2.4 um stos teacher -> 9 um student).

    The student logit volume is sampled at the SAME 17 lo-scan depth offsets ``t_k`` (``OFFSETS_VOX9``,
    scaled to the field grid by ``off_scale``) along ``p0 + t * n`` at which the builder evaluated the
    teacher on the registered ~2.4 um scan, so ``z_student[:, k]`` and ``z_teacher[:, k]`` describe the
    same physical point.

    1. ``L_xkd`` depth-resolved soft-target cross-entropy (Hinton temperature form)::

           L_xkd = sum_n w_n * mean_k [ T^2 * BCEWithLogits(z_S[n, k] / T, sigmoid(z_T[n, k] / T)) ] / sum_n w_n

       With ``T = 1`` this is exactly ``BCEWithLogits(z_S, sigmoid(z_T))``. Dividing the student logit by
       ``T`` as well keeps the per-element minimiser at ``z_S = z_T`` for every ``T`` (calibration stays
       faithful to the teacher's probabilities; ``T`` only reshapes the gradient), and ``T^2`` keeps the
       gradient scale comparable across temperatures. ``l_xkd_kl`` reports ``L_xkd`` minus the teacher's
       own entropy floor, i.e. the KL divergence, which is exactly 0 at ``z_S == z_T``.

    2. Mild positive-ray reweighting: rays whose raw teacher ray maximum ``max_k sigmoid(z_T) > pos_thresh``
       get per-ray weight ``w_n * pos_boost``. This is a per-SAMPLE weight on a soft-target BCE, so it
       leaves each element's minimiser at ``sigmoid(z_S) = q``; it does NOT use ``pos_weight`` (which
       would shift the optimum to ``pos_weight * q / (pos_weight * q + 1 - q)`` and inflate probabilities).

    3. ``L_air``: the same label-free air-gap suppression mask as v6 (``_air_gate_softplus``).

    4. Optional ``L_rank``: batch-pooled (cross-crop) pairwise ranking consistency on ray maxima,
       ``s = max_t z_S`` vs ``m = max_t z_T`` (``y_soft = sigmoid(m) = max_t sigmoid(z_T)``). Pairs with a
       teacher probability gap ``y_soft_i - y_soft_j > rank_min_gap`` use a RankNet soft target::

           L_rank = T^2 * BCEWithLogits((s_i - s_j) / T, sigmoid((m_i - m_j) / T))

       whose minimiser ``s_i - s_j = m_i - m_j`` coincides with the ``L_xkd`` fixed point, so the two terms
       never pull calibration in different directions.

    Rows with ``weights_bn == 0`` (padding), rays leaving the crop, and non-finite teacher rows are ignored.
    """
    device = logits_b1dhw.device
    B = int(logits_b1dhw.shape[0])
    offs_native = (
        torch.as_tensor(OFFSETS_VOX9 if offsets_vox9 is None else offsets_vox9, dtype=torch.float32, device=device)
        .reshape(-1)
    )
    n_t = int(offs_native.numel())
    if teacher_logits_bn17.shape[-1] != n_t:
        raise ValueError(f"teacher_logits last dim {teacher_logits_bn17.shape[-1]} != {n_t} ray offsets")
    temp_f = float(temp)
    if not (math.isfinite(temp_f) and temp_f > 0.0):
        raise ValueError(f"distill temperature must be finite and > 0, got {temp!r}")
    if not (math.isfinite(float(pos_boost)) and float(pos_boost) > 0.0):
        raise ValueError(f"pos_boost must be finite and > 0, got {pos_boost!r}")
    offs_field = offs_native * float(off_scale)
    t2 = temp_f * temp_f

    zs_parts: list[torch.Tensor] = []
    zt_parts: list[torch.Tensor] = []
    w_parts: list[torch.Tensor] = []
    air_losses: list[torch.Tensor] = []
    for b in range(B):
        z_s_b, valid_ray = sample_normal_ray_logits(logits_b1dhw[b : b + 1], p0_field_bn3[b], normal_bn3[b], offs_field)
        z_t_b = teacher_logits_bn17[b].to(device=device, dtype=torch.float32)
        w_b = weights_bn[b].to(device=device, dtype=torch.float32) * valid_ray.float()
        keep = (w_b > 0.0) & torch.isfinite(z_t_b).all(dim=-1)
        if keep.any():
            zs_parts.append(z_s_b[keep])
            zt_parts.append(z_t_b[keep])
            w_parts.append(w_b[keep])
        if lambda_air > 0.0:
            l_air_b = _air_gate_softplus(logits_b1dhw, ct_bdhw, valid_bdhw, b, air_ct_cap)
            if l_air_b is not None:
                air_losses.append(l_air_b)

    zero = torch.zeros((), device=device)
    l_air = sum(air_losses) / float(len(air_losses)) if air_losses else zero
    if not zs_parts:
        # Graph-connected exact-zero term keeps backward() valid (finite zero grads) on an all-masked batch.
        return {
            "loss": lambda_air * l_air + logits_b1dhw.float().sum() * 0.0,
            "l_xkd": zero,
            "l_xkd_kl": zero,
            "l_xkd_depth_kl": torch.zeros((n_t,), device=device),
            "l_rank": zero,
            "l_rank_kl": zero,
            "kd_cal_shift": zero,
            "l_air": l_air.detach(),
            "pos_rays": zero,
            "valid_rays": zero,
        }

    z_s = torch.cat(zs_parts, dim=0)  # (N, T) student logits at the teacher's exact depths
    z_t = torch.cat(zt_parts, dim=0)  # (N, T) teacher logits
    w = torch.cat(w_parts, dim=0)  # (N,)

    q = torch.sigmoid(z_t / temp_f)
    m_t = z_t.amax(dim=-1)  # teacher ray-max logit; sigmoid(m_t) == max_t sigmoid(z_t)
    y_soft = torch.sigmoid(m_t)
    is_pos = y_soft > float(pos_thresh)
    w_eff = w * torch.where(is_pos, torch.full_like(w, float(pos_boost)), torch.ones_like(w))
    w_norm = w_eff.sum().clamp_min(1e-6)

    bce = F.binary_cross_entropy_with_logits(z_s / temp_f, q, reduction="none") * t2
    with torch.no_grad():
        ent = F.binary_cross_entropy_with_logits(z_t / temp_f, q, reduction="none") * t2  # entropy floor H(q)
        kl_depth = ((bce.detach() - ent) * w_eff[:, None]).sum(dim=0) / w_norm  # (T,)
    l_xkd = (bce.mean(dim=-1) * w_eff).sum() / w_norm
    with torch.no_grad():
        # Mean-calibration gap in logits: logit(mean sigmoid(z_S)) - logit(mean sigmoid(z_T)); 0 when the student's
        # marginal ink rate on teacher rays equals the teacher's. A persistent positive value = logit-scale tug-of-war.
        ps_bar = ((torch.sigmoid(z_s.detach()).mean(dim=-1) * w_eff).sum() / w_norm).clamp(1e-6, 1.0 - 1e-6)
        pt_bar = ((torch.sigmoid(z_t).mean(dim=-1) * w_eff).sum() / w_norm).clamp(1e-6, 1.0 - 1e-6)
        kd_cal_shift = torch.logit(ps_bar) - torch.logit(pt_bar)

    # Cross-crop RankNet consistency on ray maxima (soft teacher targets, calibration-consistent)
    l_rank = zero
    l_rank_kl = zero
    if lambda_rank > 0.0 and z_s.shape[0] >= 2:
        s_s = z_s.amax(dim=-1)
        m_r, y_r, w_r = m_t, y_soft, w
        if s_s.numel() > int(max_rank_rays):
            sel = torch.randperm(s_s.numel(), device=device)[: int(max_rank_rays)]
            s_s, m_r, y_r, w_r = s_s[sel], m_r[sel], y_r[sel], w_r[sel]
        pair_m = (y_r[:, None] - y_r[None, :]) > float(rank_min_gap)  # each unordered pair once, i above j
        if pair_m.any():
            pw = (w_r[:, None] * w_r[None, :])[pair_m]
            ds = ((s_s[:, None] - s_s[None, :]) / temp_f)[pair_m]
            dt = ((m_r[:, None] - m_r[None, :]) / temp_f)[pair_m]
            p_tgt = torch.sigmoid(dt)
            pw_sum = pw.sum().clamp_min(1e-6)
            bce_pair = F.binary_cross_entropy_with_logits(ds, p_tgt, reduction="none") * t2
            l_rank = (bce_pair * pw).sum() / pw_sum
            with torch.no_grad():
                ent_pair = F.binary_cross_entropy_with_logits(dt, p_tgt, reduction="none") * t2
                l_rank_kl = ((bce_pair.detach() - ent_pair) * pw).sum() / pw_sum

    total = l_xkd + float(lambda_rank) * l_rank + lambda_air * l_air
    return {
        "loss": total,
        "l_xkd": l_xkd.detach(),
        "l_xkd_kl": kl_depth.mean(),
        "l_xkd_depth_kl": kl_depth,
        "l_rank": l_rank.detach(),
        "l_rank_kl": l_rank_kl,
        "kd_cal_shift": kd_cal_shift,
        "l_air": l_air.detach(),
        "pos_rays": is_pos.float().sum(),
        "valid_rays": torch.tensor(float(z_s.shape[0]), device=device),
    }


def lift9_v8_mixed_batch_loss(
    logits_b1dhw: torch.Tensor,
    ct_bdhw: torch.Tensor,
    valid_bdhw: torch.Tensor,
    p0_field_bn3: torch.Tensor,
    normal_bn3: torch.Tensor,
    labels_bn: torch.Tensor,
    weights_bn: torch.Tensor,
    teacher_logits_bn17: torch.Tensor,
    is_distill_b: torch.Tensor,
    *,
    point_exact_mask: torch.Tensor | None = None,
    score_bank: ScoreMemoryBank | None = None,
    distill_weight: float = 1.0,
    v6_kwargs: dict | None = None,
    v8_kwargs: dict | None = None,
) -> dict[str, torch.Tensor]:
    """Route a mixed v6/v8 batch: ``is_distill=False`` crops -> ``lift9_v6_batch_loss`` (Lift9 + Tier-1
    replay), ``is_distill=True`` crops -> ``lift9_v8_distill_loss`` scaled by ``distill_weight``.

    Each sub-loss is a per-ray mean over its own crops, so the two are blended by crop share
    (``n_v6 / B`` and ``n_v8 / B``): the expected per-crop gradient does not depend on how a random batch
    happens to split. Only Lift9/replay scores ever enter the v6 ``score_bank``.
    """
    device = logits_b1dhw.device
    B = int(logits_b1dhw.shape[0])
    d_mask = is_distill_b.to(device=device, dtype=torch.bool).reshape(-1)
    if int(d_mask.numel()) != B:
        raise ValueError(f"is_distill has {d_mask.numel()} entries for a batch of {B}")
    d_idx = torch.nonzero(d_mask, as_tuple=False).reshape(-1)
    r_idx = torch.nonzero(~d_mask, as_tuple=False).reshape(-1)
    n_d, n_r = int(d_idx.numel()), int(r_idx.numel())
    zero = torch.zeros((), device=device)

    # Graph-connected exact zero so backward() is always valid even if both sub-losses are constant.
    total = logits_b1dhw.float().sum() * 0.0
    out: dict[str, torch.Tensor] = {
        "l_mil": zero, "l_pair": zero, "l_neg": zero, "l_loc": zero, "valid_bags": zero,
        "l_xkd": zero, "l_xkd_kl": zero, "l_rank": zero, "l_rank_kl": zero, "kd_cal_shift": zero,
        "pos_rays": zero, "valid_rays": zero,
    }
    l_air = zero
    if n_r > 0:
        pe = point_exact_mask.to(device).reshape(-1)[r_idx] if point_exact_mask is not None else None
        res6 = lift9_v6_batch_loss(
            logits_b1dhw[r_idx], ct_bdhw[r_idx], valid_bdhw[r_idx], p0_field_bn3[r_idx], normal_bn3[r_idx],
            labels_bn[r_idx], weights_bn[r_idx], point_exact_mask=pe, score_bank=score_bank, **(v6_kwargs or {}),
        )
        total = total + (n_r / B) * res6["loss"]
        l_air = l_air + (n_r / B) * res6["l_air"]
        for k in ("l_mil", "l_pair", "l_neg", "l_loc", "valid_bags"):
            out[k] = res6[k]
    if n_d > 0:
        res8 = lift9_v8_distill_loss(
            logits_b1dhw[d_idx], ct_bdhw[d_idx], valid_bdhw[d_idx], p0_field_bn3[d_idx], normal_bn3[d_idx],
            teacher_logits_bn17[d_idx], weights_bn[d_idx], **(v8_kwargs or {}),
        )
        total = total + (n_d / B) * float(distill_weight) * res8["loss"]
        l_air = l_air + (n_d / B) * res8["l_air"]
        for k in ("l_xkd", "l_xkd_kl", "l_rank", "l_rank_kl", "kd_cal_shift", "pos_rays", "valid_rays"):
            out[k] = res8[k]
    out["loss"] = total
    out["l_air"] = l_air
    out["n_distill"] = torch.tensor(float(n_d), device=device)
    return out


def widen_conv3d_input_channels(conv: nn.Conv3d, extra_channels: int = 4) -> nn.Conv3d:
    """Widen a 1-channel Conv3d stem to (1 + extra_channels) with zero-initialized new weights.

    Guarantees exact step-0 functional identity with the pretrained CT-only checkpoint.
    """
    new_conv = nn.Conv3d(
        in_channels=conv.in_channels + extra_channels,
        out_channels=conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=conv.bias is not None,
        padding_mode=conv.padding_mode,
        device=conv.weight.device,
        dtype=conv.weight.dtype,
    )
    with torch.no_grad():
        new_conv.weight.zero_()
        new_conv.weight[:, : conv.in_channels].copy_(conv.weight)
        if conv.bias is not None and new_conv.bias is not None:
            new_conv.bias.copy_(conv.bias)
    return new_conv


class UmbilicusFiLMAdapter(nn.Module):
    """Zero-initialized 4-channel umbilicus geometry FiLM modulation at any 3D feature stage."""

    def __init__(self, feature_channels: int, geom_channels: int = 4) -> None:
        super().__init__()
        self.proj = nn.Conv3d(geom_channels, 2 * feature_channels, kernel_size=1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, feat_bcdhw: torch.Tensor, geom_b4dhw: torch.Tensor) -> torch.Tensor:
        if geom_b4dhw.shape[2:] != feat_bcdhw.shape[2:]:
            g = F.adaptive_avg_pool3d(geom_b4dhw, feat_bcdhw.shape[2:])
            # Renormalize radial unit vector (channels 0:2) after pooling
            norm = torch.hypot(g[:, 0:1], g[:, 1:2]).clamp_min(1e-6)
            g = torch.cat([g[:, 0:2] / norm, g[:, 2:]], dim=1)
        else:
            g = geom_b4dhw
        gamma, beta = self.proj(g.to(feat_bcdhw.dtype)).chunk(2, dim=1)
        return feat_bcdhw * (1.0 + gamma) + beta


class Stride2SkipRefiner(nn.Module):
    """Zero-initialized stride-2 (18.7 um @ 9.366 um) 3D skip-upsampling residual head for stos-fs4.

    Fuses 2x trilinearly upsampled stride-4 field features with stos.encoder.stem[0]'s stride-2
    feature map via a 2-layer 3D Conv residual block whose final 1x1x1 projection is zero-initialized.
    Guarantees exact Step-0 identity with pretrained stos-25.57m while providing 8x denser 3D logit
    resolution (18.7 um vs 37.5 um) to separate tightly packed 9 um papyrus wraps.
    """

    def __init__(self, field_channels: int = 48, stem_channels: int = 16, hidden: int = 48) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(field_channels + stem_channels, hidden, kernel_size=3, padding=1)
        self.norm1 = nn.GroupNorm(8, hidden)
        self.conv2 = nn.Conv3d(hidden, hidden, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(8, hidden)
        self.proj = nn.Conv3d(hidden, field_channels, kernel_size=1)
        nn.init.kaiming_normal_(self.conv1.weight, a=0.01)
        nn.init.zeros_(self.conv1.bias)
        nn.init.kaiming_normal_(self.conv2.weight, a=0.01)
        nn.init.zeros_(self.conv2.bias)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, field_s4: torch.Tensor, stem0_s2: torch.Tensor) -> torch.Tensor:
        # Exact stos `align_corners=True` coordinate match:
        # field_s4 index k sits at raw voxel 4*k; stride-2 index j sits at raw voxel 2*j.
        # Interpolating to (2*N4 - 1) with align_corners=True maps j -> j/2 exactly, then replicate pads j = 2*N4 - 1.
        d4, h4, w4 = field_s4.shape[2:]
        up_exact = F.interpolate(
            field_s4,
            size=(2 * d4 - 1, 2 * h4 - 1, 2 * w4 - 1),
            mode="trilinear",
            align_corners=True,
        )
        d2, h2, w2 = stem0_s2.shape[2:]
        up_s2 = F.pad(
            up_exact,
            (0, max(0, w2 - (2 * w4 - 1)), 0, max(0, h2 - (2 * h4 - 1)), 0, max(0, d2 - (2 * d4 - 1))),
            mode="replicate",
        )[:, :, :d2, :h2, :w2]
        x = torch.cat([up_s2, stem0_s2.to(up_s2.dtype)], dim=1)
        h = F.leaky_relu(self.norm1(self.conv1(x)), 0.01)
        h = F.leaky_relu(self.norm2(self.conv2(h)), 0.01)
        return up_s2 + self.proj(h)


def assert_prize_inference_crop(ct_crop_dhw: torch.Tensor, voxel_um: float) -> None:
    """Runtime guard called before every 3D Ink Prize inference forward pass."""
    if ct_crop_dhw.ndim != 3:
        raise ValueError(f"Expected 3D crop (D, H, W), got shape {tuple(ct_crop_dhw.shape)}")
    check_infer_crop_edge(tuple(int(s) for s in ct_crop_dhw.shape), voxel_um)


def infer_prize_crop(
    model: nn.Module,
    ct_crop_dhw: torch.Tensor,
    valid_dhw: torch.Tensor,
    voxel_um: float,
    geom_4dhw: torch.Tensor | None = None,
) -> torch.Tensor:
    """3D Ink Prize compliant single-crop inference entry point (enforces <= 2.5 mm edge)."""
    assert_prize_inference_crop(ct_crop_dhw, voxel_um)
    ct_b = ct_crop_dhw.unsqueeze(0)
    val_b = valid_dhw.unsqueeze(0)
    geom_b = geom_4dhw.unsqueeze(0) if geom_4dhw is not None else None
    with torch.no_grad():
        return model(ct_b, val_b, geom_b)

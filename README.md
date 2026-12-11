# LINC Vesuvius: Lift9 3D ink detection (Vesuvius Challenge, Track A)

Lift9 fine-tunes ScrollPrize's `stos` 3D ink model on 2D ink labels that have been *lifted* into 3D along the
papyrus surface normal, on human 3D scribbles, and on depth-resolved soft targets from the 2.4 µm scans of two
training scrolls. It is scored on the held-out PHerc0841 9.366 µm benchmark by an evaluator that reuses
upstream's `surface_benchmark` points, normals and AUC, and that is tested for parity against upstream's scoring
path. This repository is the reproducible package for the Vesuvius Challenge **$20k Monthly Progress Prize**
(December 2026) and the **$150k 3D Ink Detection Prize**.

| | |
|---|---|
| upstream code | [ScrollPrize/villa](https://github.com/ScrollPrize/villa) @ `7b71d1392ce4a107cc6fe25268beae66f2ba6b33`, plus the vendored PR #2877 benchmark ([`third_party/villa/`](third_party/villa/README.md)) |
| base checkpoint | [`scrollprize/stos`](https://huggingface.co/scrollprize/stos) `stos-25.57m-linear-fs4.pt`, sha256 `6f6e11ce85b8f0fa744e4d1630354747669bd83b2e9136248b095184558f94ba` |
| release model | `lift9_v8b_ema_release.pt`: v8b at step 3000, EMA weights only (25,572,369 fp32 parameters, 102,392,641 bytes), sha256 `9b9bcec85b9f2128f9014111bd5ffae13158cc5d3914f5234b53b4c14bb6caf2` |
| upstream drop-in | `stos_9um_v8b_ema.pt`: the same weights in the official `stos` checkpoint format, for unmodified `python -m vesuvius.ink_detection.stos.infer` (max \|diff\| = 0.0), sha256 `962646990a5e993e5aa9d5e4d36f7034e1dd20b272853f6accb42a931daf1093`; see [Zero-code drop-in](#zero-code-drop-in-for-upstream-stosinfer) |
| held-out evaluation | PHerc0841, 9.366 µm scan, the 3 labelled segments, six default 5 mm tiles (60,213 strict points), mean of per-segment AUC |
| inference crop | 256³ voxels = 2.398 mm for the release model, the upstream baseline row and every row not marked 128³ (128³ = 1.199 mm); asserted ≤ 2.5 mm on every run |
| split guard | `linc_vesuvius.guard.guard_sha() == "0dc3abc655bc85e2-71423428fdf61c8c"` for this release |

## Scoreboard

PHerc0841 9.366 µm, official Gaussian-blended protocol (`--mode blend --tta none`, see below), bf16 autocast.
These numbers were measured with this code on Apple-silicon MPS. Clean-clone NVIDIA CUDA (Tesla T4, PyTorch
2.14.1+cu130) reproduction of this public repo + published Hugging Face weights matches MPS to ≤ 0.0003 across all
metrics: base band-max 0.5451 / between-core 0.5375; v8b point 0.5706 / band-max 0.5822 (+3.7 [−0.1, +7.6],
p = 0.028) / between-core 0.6187 (+8.1 [+2.4, +13.9], p = 0.002) / within-core 0.5345. Every row scores the
identical 60,213 points (mesh indices, labels and block ids are checked equal), so all comparisons are paired. AUC
is the mean over the three labelled segments.

| model (step) | change | crop | point AUC | band-max AUC | within-core band AUC | between-core band AUC | band-max Δ vs base, 95 % CI, p | between-core Δ vs base | checkpoint sha256 |
|---|---|---|---:|---:|---:|---:|---|---|---|
| `stos-25.57m-linear-fs4` (upstream) | none | 256³ | 0.5450 | 0.5453 | 0.5762 | 0.5374 | — | — | `6f6e11ce…94ba` |
| v6b (step 1250) | Lift9 v6 loss, 256³ context crop | 256³ | 0.5317 | 0.5307 | 0.5240 | 0.5555 | −1.5 [−5.9, +3.0], p = 0.752 | +1.8 [−4.5, +8.2], p = 0.294 | `7e8fae28…a2be` |
| v7 (step 500) | + Tier-1 human 3D scribble replay 30 % | 256³ | 0.5477 | 0.5511 | 0.5669 | 0.5480 | not computed (no saved arrays) | — | `9c77270a…c4e3` |
| v8a (step 3000) | + Tier-2 2.4 µm teacher distillation: 70 % Tier-2 / 30 % Tier-1 crops | 256³ | 0.5686 | 0.5769 | 0.5488 | 0.6015 | +3.2 [−0.5, +6.8], p = 0.042 | **+6.4 [+1.3, +11.3], p = 0.007** | `2736b609…0685` |
| **v8b (step 3000): release model** | 55 % Tier-2 / 25 % Tier-1 / 20 % Lift9 (ranking pairs only) | 256³ | **0.5706** | **0.5821** | 0.5346 | **0.6184** | +3.7 [−0.1, +7.6], p = 0.029 | **+8.1 [+2.3, +13.9], p = 0.002** | `5ad605b7…c0f0` (asset `9b9bcec8…caf2`, bit-identical EMA) |
| WiSE-FT soup α = 0.5 (pre-registered) | 0.5 · v8b + 0.5 · base, in weight space | 256³ | 0.5605 | 0.5635 | 0.5589 | 0.5666 | +1.8 [−0.3, +3.9], p = 0.053 | +2.9 [−0.3, +5.9], p = 0.037 | `db0d2458…a7c5` |
| v9b (step 3000) | 100 % Tier-2, frozen encoder | 256³ | 0.5285 | 0.5351 | 0.5132 | 0.5526 | −1.0 [−6.5, +4.1], p = 0.653 | +1.5 [−6.1, +8.8], p = 0.355 | `4e8e36b4…48d6` |
| v10a (step 2500 of 4000) | v8b recipe, 6× more Tier-2 rays (Tier-2 v3) | 256³ | 0.5454 | 0.5567 | 0.5343 | 0.5889 | +1.1 [−3.0, +5.5], p = 0.307 | +5.1 [−0.7, +11.1], p = 0.047 | `d1e97b7a…89ff` |
| v10b (step 2000 of 4000) | Tier-2 v3, 65 % Tier-2 / 15 % Tier-1, encoder LR × 0.15 | 256³ | 0.5523 | 0.5600 | 0.5305 | 0.5907 | +1.5 [−2.5, +5.6], p = 0.250 | +5.3 [−0.2, +10.6], p = 0.029 | `1f83407d…666e` |
| v10a (final, step 4000, pre-registered) | as v10a | 256³ | 0.5462 | 0.5567 | 0.5332 | 0.5837 | +1.1 [−3.1, +5.8], p = 0.316 | +4.6 [−1.4, +11.0], p = 0.073 | `027095d1…7126` |
| v10b (final, step 4000, pre-registered) | as v10b | 256³ | 0.5482 | 0.5576 | 0.5324 | 0.5842 | +1.2 [−2.9, +5.5], p = 0.298 | +4.7 [−1.2, +10.4], p = 0.059 | `c6882433…fa85` |
| v11b (step 3000, pre-registered) | v8b recipe with 40 % Tier-2 / 40 % Tier-1 / 20 % Lift9 | 256³ | 0.5701 | 0.5802 | 0.5315 | 0.6057 | +3.5 [−0.5, +7.8], p = 0.046 | **+6.8 [+1.1, +12.6], p = 0.009** | `fc51a428…51ce` (EMA-only export, scored directly) |
| v11a (step 3000, pre-registered) | v8b recipe with a third Tier-2 scroll (PHerc0009B, Tier-2 v4-small) at the same 55 % Tier-2 share | 256³ | 0.5759 | 0.5873 | 0.5412 | 0.6158 | +4.2 [−0.2, +8.6], p = 0.029 | **+7.8 [+1.9, +13.9], p = 0.005** | `e703d85b…6ba2` (EMA-only export, scored directly) |
| `stos-25.57m-linear-fs4` at 128³ | crop reference | 128³ | 0.5505 | 0.5457 | 0.5367 | 0.5501 | — | — | `6f6e11ce…94ba` |
| v9a (step 3000) | 100 % Tier-2, 128³ crop | 128³ | 0.5307 | 0.5350 | 0.5292 | 0.5620 | −1.1 [−4.8, +2.6], p = 0.741 (vs base 128³) | +1.2 [−4.4, +6.8], p = 0.351 | `ce0db550…1ac0` |
| pre-registered ensemble (optional) | frozen-weight logit mean, see "Ensembles" | 256³ | not evaluated | | | | | | n/a |

Other official-protocol looks, not in the table: v6b step 750 (band-max 0.5485), a WiSE-FT soup of v6b step 1000
at α = 0.5 (0.5492), v8a step 608 (0.5467), v9a `best.pt` (step 2500, 128³: 0.5353) and v9b at 128³ (0.5344).

Point AUC scores the mesh point itself. Band-max AUC scores the maximum over the 9 normal-ray offsets −4…+4
voxels. Within-core AUC ranks points only against points in the same 64³ block; between-core AUC ranks each
point's block-mean band-max logit, so it measures which millimetre-scale regions hold ink. Point and band-max AUC
are upstream's definitions.

Δ is in AUC points (× 100), from `scripts/bootstrap_compare.py` on the evaluator's `--save-preds` arrays: paired
spatial-block bootstrap, 2000 replicates, seed 0, whole 64³ core blocks resampled within each segment, 95 %
percentile interval; p is the one-sided bootstrap p-value P*(Δ ≤ 0). Bold: the interval excludes 0. Comparisons
against the release model:

| comparison | band-max Δ, 95 % CI, p | between-core Δ | within-core Δ | point Δ |
|---|---|---|---|---|
| v8b − base | +3.7 [−0.1, +7.6], p = 0.029 | **+8.1 [+2.3, +13.9], p = 0.002** | −4.2 [−8.8, +0.8] | +2.6 [−1.2, +6.5] |
| v8a − v8b | −0.5 [−2.4, +1.4], p = 0.684 | −1.7 [−5.0, +1.7], p = 0.830 | +1.4 [−1.0, +3.6] | −0.2 [−1.8, +1.4] |
| WiSE-FT soup − v8b | −1.9 [−4.5, +0.6], p = 0.919 | **−5.2 [−9.5, −1.1], p = 0.995** | **+2.4 [+0.0, +4.9]** | −1.0 [−3.4, +1.2] |
| v9b − v8b | **−4.7 [−8.4, −1.3], p = 0.996** | **−6.6 [−12.2, −1.2], p = 0.992** | −2.1 [−5.5, +0.8] | **−4.2 [−6.9, −1.6]** |
| v10a (step 2500) − v8b | **−2.5 [−4.5, −0.4], p = 0.994** | −2.9 [−6.3, +0.6], p = 0.948 | −0.0 [−1.8, +1.5] | **−2.5 [−4.2, −0.7]** |
| v10b (step 2000) − v8b | **−2.2 [−4.2, −0.3], p = 0.989** | −2.8 [−6.3, +0.5], p = 0.953 | −0.4 [−2.4, +1.4] | **−1.8 [−3.5, −0.3]** |
| v10a (step 4000) − v8b | **−2.5 [−4.7, −0.5], p = 0.992** | −3.5 [−7.0, +0.1], p = 0.971 | −0.1 [−1.9, +1.4] | **−2.4 [−4.1, −0.7]** |
| v10b (step 4000) − v8b | **−2.5 [−4.5, −0.5], p = 0.996** | **−3.4 [−6.6, −0.4], p = 0.987** | −0.2 [−2.2, +1.6] | **−2.2 [−3.8, −0.8]** |
| v11b − v8b | −0.2 [−2.1, +1.6], p = 0.560 | −1.3 [−4.0, +1.4], p = 0.808 | −0.3 [−2.2, +1.6] | −0.0 [−1.7, +1.5] |
| v11a − v8b | +0.5 [−1.5, +2.5], p = 0.307 | −0.3 [−3.4, +3.1], p = 0.569 | +0.7 [−1.3, +2.5] | +0.5 [−1.2, +2.3] |
| base 256³ − base 128³ | −0.1 [−2.8, +3.0], p = 0.507 | −1.3 [−5.2, +2.9], p = 0.738 | **+3.9 [+0.3, +7.7]** | −0.6 [−3.2, +2.3] |

### Pre-registered release rule

Fixed before the remaining looks were taken: exactly one PHerc0841 look per candidate (WiSE-FT soup α = 0.5,
v10a and v10b at their final step-4000 EMA, v11a, v11b: five looks), each with `--mode blend --crop-side 256 --tta
none --save-preds`, then `scripts/bootstrap_compare.py` against v8b and the base model. No checkpoint, weight, α or
temperature is chosen on PHerc0841, and every look is reported in the table above. v8b is replaced only if a
candidate's paired macro band-max Δ against v8b has one-sided bootstrap p < 0.01 (0.05 / 5) **and** its macro
between-core Δ against v8b is ≥ 0; ties keep v8b. Single segments are not acted on. Agreement with the Tier-2
teacher on held-out segments is a training health check and selects no checkpoint. TTA stays `none`.

Applied so far: the WiSE-FT soup does not replace v8b (band-max −1.9 [−4.5, +0.6], P*(Δ ≤ 0) = 0.919; between-core
−5.2). It recovers part of the base model's within-core ranking (+2.4 against v8b) and gives up between-core
ranking, the same trade-off as an output-space average of the two models. v10a and v10b at their final step-4000 EMA do
not replace v8b either (band-max −2.5 [−4.7, −0.5], P*(Δ ≤ 0) = 0.992, and −2.5 [−4.5, −0.5], P*(Δ ≤ 0) = 0.996;
between-core −3.5 and −3.4): the mid-run results stand. v11b (the fourth look) ties v8b and does not replace it:
band-max −0.2 [−2.1, +1.6], P*(Δ ≤ 0) = 0.560; between-core −1.3 [−4.0, +1.4], P*(Δ ≤ 0) = 0.8085. Against the
base model, v11b's between-core gain is +6.8 [+1.1, +12.6], P*(Δ ≤ 0) = 0.0095 (19 of 2,000 replicates).
v11a (the fifth and last look: v8b's recipe with PHerc0009B as a third Tier-2 scroll, same Tier-2 share) does not
replace v8b either: band-max +0.5 [−1.5, +2.5], P*(Δ ≤ 0) = 0.307; between-core −0.3 [−3.4, +3.1], P*(Δ ≤ 0) = 0.569.
Neither condition holds, so **all five pre-registered looks are used and v8b stays the release model.** v11a has the
highest point AUC (0.5759) and band-max AUC (0.5873) of any single model we scored, but those are point estimates:
against v8b it is a tie. Against the base model its between-core gain is +7.8 [+1.9, +13.9], P*(Δ ≤ 0) = 0.0055
(11 of 2,000 replicates), and its band-max gain +4.2 [−0.2, +8.6], P*(Δ ≤ 0) = 0.0295, is not resolved at 95 %.

What v11a adds is a data result. The two runs that scaled Tier-2 six-fold on the same two scrolls (v10a, v10b) lost
to v8b with intervals that exclude 0 (band-max −2.5 for both). Adding a third scroll at v8b's dose ties v8b instead
and moves its errors: v11a gains on segment 3, where every fine-tune trails the base model, with band-max 0.6037
against v8b's 0.5577 (+4.6 [+1.4, +7.9], P*(Δ ≤ 0) = 0.0025), and gives back −1.3 and −1.7 on segments 1 and 2
(neither resolved). That is one segment of three, outside the pre-registered rule and uncorrected for the other
segments and metrics, so it is a lead for the next round of data, not a release decision.

Four separately trained v8-recipe runs (v8a, v8b, v11b, v11a) now land within band-max 0.5769–0.5873 and
between-core 0.6015–0.6184, and each beats the base model on between-core AUC with P*(Δ ≤ 0) < 0.01 (0.0070,
0.0020, 0.0095, 0.0055). They share the seed and the benchmark points, and three of them the Tier-2 v2 data, so
they are not independent replications, and none of them resolves a band-max gain over the base model at 95 %.

### Second unseen scroll: PHerc1447 (w058 + w060), and a CDF-matching ablation

PHerc0841 is one scan of one scroll, so we also scored the frozen checkpoints on **PHerc1447** (8.64 µm, 116 keV,
scan `20250521151220`). It is the one public scroll with public ink labels that no source in our training lineage
ever saw. PHerc0343P and PHerc0172 do not qualify: they are Lift9 training scrolls. The labels are the public refined
human ink labels, with certainty masks, for windings `w058` and `w060`
([`YoussefMoNader/ink-8um-pherc1447-surfaces`](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces),
CC BY-NC 4.0, revision `7e4d9187`). They give **443,226 points** and 1,739 windows of 256³. Every read lies at
z 10880–14719, below the Grand Prize reserved third (z ≥ 16198).

The protocol was pre-registered before any model ran:

- the official blend and the ±4-voxel band;
- macro band-max AUC over the two windings;
- the paired 64³-block bootstrap (2000 replicates, seed 0);
- Holm correction over the six model- and ensemble-versus-base tests;
- no checkpoint is selected on this scroll.

Every number was measured on Apple-silicon MPS in bf16. Δ is in AUC points (× 100).

| model | macro band-max AUC [95 % CI] | Δ vs base [95 % CI] | p | Holm p |
|---|---:|---|---:|---:|
| base `stos-25.57m-linear-fs4` | 0.523 [0.504, 0.541] | — | — | — |
| **v8b (release model; the primary test)** | 0.537 [0.519, 0.553] | +1.4 [−0.3, +3.1] | 0.0625 | 0.125 |
| v11a | 0.547 [0.530, 0.564] | **+2.4 [+0.7, +4.2]** | 0.006 | **0.018** |
| v11b | 0.532 [0.516, 0.549] | +1.0 [−0.6, +2.7] | 0.130 | 0.130 |
| *2D reader `ink-8um-v8in` (reference only, see below)* | *0.836 [0.823, 0.850]* | | | |

- **The primary test does not reject.** v8b − base is +1.4 [−0.3, +3.1], p = 0.0625. All of it comes from `w058`
  (+2.8 [+0.5, +5.1]); on `w060` it is −0.0. That is about a third of v8b's PHerc0841 band-max gain (+3.7). We do
  **not** claim that v8b beats the base model on unseen scrolls.
- **Only v11a's gain survives Holm** (+2.4, Holm p = 0.018). At letter-scale 256³ blocks its interval touches 0
  (p = 0.026). Nothing is selected on this benchmark, so v8b stays the release model.
- **Every 3D model is near chance on this scroll.** The base model is at chance on `w058` (0.502). A 2D surface reader
  scores 0.836 on the same points. That comparison is not fair: the labels were refined with model-assisted editing,
  and the 2D reader sees ±11.5 voxels around the surface where our band covers ±4. It does show two things: the ink
  can be recovered from this CT, and our native 3D models, read the official way, do not recover it here. A post-hoc
  ±12-voxel band does not help (no single offset exceeds 0.559), so band placement does not explain the gap.
- **CDF matching hurts.** We mapped the PHerc1447 CT histogram onto PHerc0139 + PHerc0500P2 with a monotone 256-entry
  LUT, fitted before any model ran. Macro band-max changes by **−2.1 [−3.2, −1.0]** for v8b (the interval excludes 0)
  and by −1.1 [−2.6, +0.5] for the base model. We do not adopt it.
- **Limits.**
  - This is one new scroll: two consecutive windings.
  - Its scan protocol, 8.64 µm at 116 keV, is the same as that of two training scrolls.
  - Labels exist only inside the certainty mask.
  - 64³-block intervals are optimistic; the 256³-block ones are the conservative read.
  - The PHerc1447 scorer and its outputs are not part of this package. We report these numbers for transparency;
    they are not a release claim.

## Release model

`lift9_v8b_ema_release.pt` is published as a release asset. It contains only v8b's EMA weights at step 3000, the
five architecture fields the evaluator reads (`step`, `output_stride` = 4, `input_upsample` = 1,
`use_stride2_refiner` = false, `use_geometry` = false), and the sha256 of the training checkpoint it was exported
from. Raw weights, optimizer and scheduler state are dropped: the asset is 25 % of the 409,696,478-byte training
checkpoint. It loads with `torch.load(..., weights_only=True)`.

| file | sha256 |
|---|---|
| `lift9_v8b_ema_release.pt` (release asset) | `9b9bcec85b9f2128f9014111bd5ffae13158cc5d3914f5234b53b4c14bb6caf2` |
| v8b training checkpoint `latest_step3000.pt` (scored in the table, not published) | `5ad605b720e37dab38a3aad6ade59d0661f51d65a60d604296ff28b85230c0f0` |
| `lift9_v11a_ema_release.pt` (optional comparison asset, **not** the release model; the v11a row was scored on this file) | `e703d85be18086f1177a9b1486e2804881da005c4c0c1f861d748a1a74236ba2` |

The export was checked before it was written: the asset's EMA tensors equal the training checkpoint's bit for bit
(keys, order, dtypes, shapes, values); both files, loaded through `eval_pherc0841`'s own loader, give
bit-identical model state dicts; and on a deterministic random 128³ CT cube with a masked slab, the field, the dense
logits and 4,096 evaluator-path point logits differ by max |diff| = 0.0. Scoring the asset therefore reproduces the
v8b row exactly.

```bash
echo "9b9bcec85b9f2128f9014111bd5ffae13158cc5d3914f5234b53b4c14bb6caf2  lift9_v8b_ema_release.pt" | sha256sum -c -
python -m linc_vesuvius.eval_pherc0841 --checkpoints lift9_v8b_ema_release.pt \
  --base-stos "$VESUVIUS_DATA/models/stos/stos-25.57m-linear-fs4.pt" --crop-side 256 \
  --mode blend --tta none --device cuda --batch-size 4 \
  --cache-dir "$VESUVIUS_DATA/cache/bench0841" --volume-cache-dir "$VESUVIUS_DATA/cache/PHerc0841" \
  --save-preds results/preds --out results/v8b.json
```

## Zero-code drop-in for upstream `stos.infer`

`stos_9um_v8b_ema.pt` (the release model) and `stos_9um_v11a_ema.pt` (the comparison model, not the release) hold
the EMA weights of `lift9_v8b_ema_release.pt` and `lift9_v11a_ema_release.pt`. They are saved in the official
upstream checkpoint format: the `teacher`, `update` and `settings` of `stos-25.57m-linear-fs4.pt`, plus a
`provenance` dict. Unmodified ScrollPrize/villa `vesuvius.ink_detection.stos` loads and runs them as they are, with
no wrapper code, no patch and no extra flag. `teacher[k]` is byte-identical to the release asset's
`ema_model["stos." + k]` (319 tensors, 25,572,369 parameters). The files load with `torch.load(..., weights_only=True)`.

| file | bytes | exported from | sha256 |
|---|---:|---|---|
| `stos_9um_v8b_ema.pt` (release model) | 102,391,873 | `lift9_v8b_ema_release.pt` (`9b9bcec8…caf2`) | `962646990a5e993e5aa9d5e4d36f7034e1dd20b272853f6accb42a931daf1093` |
| `stos_9um_v11a_ema.pt` (comparison model) | 102,391,873 | `lift9_v11a_ema_release.pt` (`e703d85b…6ba2`) | `e6b551656d56799362a3b44fc0a6d0b6aa2c86adcca5c8fce86e5b1fc0e4153c` |

```bash
python -m vesuvius.ink_detection.stos.infer --checkpoint stos_9um_v8b_ema.pt --volume https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr --resolution 0 --bbox Z0 Y0 X0 Z1 Y1 X1 --out pred.ome.zarr
```

`--resolution 0` selects level 0 of a 9.366 µm scan. These checkpoints are for ~9.4 µm CT; for ~2.4 µm data, use the
official base checkpoint. To sample a traced surface instead of a box, pass `--tifxyz segment.tifxyz --scale 1.0
--out pred.tif`. To run v11a, change only `--checkpoint`. The [drop-in guide](docs/VILLA_STOS_DROPIN_GUIDE.md)
covers every flag.

- **Parity: max |diff| = 0.0.** On CPU in fp32, against villa `7b71d139`, both files reproduce the scoreboard's
  evaluator path (`eval_pherc0841`'s loader) bit for bit. This holds for the field, the dense and point logits,
  upstream `infer_bbox` (output stride 1 and 4), `infer_surface`, and the unmodified
  `python -m vesuvius.ink_detection.stos.infer` CLI (`--bbox`, `--tifxyz`, and OME-Zarr output, where 0 uint8 voxels
  differ).
- **No spacing flag, by construction.** All 52 FiLM `film.2.weight` tensors are exactly 0 in both files and in the
  official base checkpoint. Upstream never passes a spacing, so the FiLM input is log2(1) = 0, the hidden layer is
  GELU(0) = 0, and the weight never receives a gradient. Any positive finite spacing gives bit-identical outputs. A
  spacing of 0, a negative spacing or an infinite one gives NaN.
- **ScrollPrize/villa PR #2887** adds `--max-ram-gb`, tiled inference for large boxes. On 2026-12-10 it was open,
  not merged. At its head `c59912f8`, 0 uint8 voxels differ at output stride 1 and 4. On a volume whose name
  contains `9.366um`, it prints "the checkpoint was trained on ~2.4 um CT … use the level closest to 2.4 um". That
  warning assumes the official 2.4 µm checkpoint. **Ignore it for these 9 µm checkpoints and keep
  `--resolution 0`.**
- **Not tested:** CUDA (bf16 or fp32), other voxel sizes, and real scroll data through `stos.infer`. The parity checks
  use synthetic CT. The scoreboard numbers come from `eval_pherc0841`. Parity shows that it runs the identical
  network with identical preprocessing; `stos.infer` has not re-run the benchmark.

`python scripts/export_villa_stos_checkpoint.py --verify stos_9um_v8b_ema.pt` re-checks a downloaded file against its
manifest and `.sha256` sidecar, then runs it through upstream. Add `--src lift9_v8b_ema_release.pt --base-stos
stos-25.57m-linear-fs4.pt` to re-run the full parity gate.

## Method

1. **Lift9 labels** (`linc_vesuvius/lift.py`, `lift_runner.py`). The 70 MIT-licensed reader-v2 label segments
   (7.91–9.362 µm, [`domenicor046/reader-v2-labels`](https://huggingface.co/datasets/domenicor046/reader-v2-labels))
   are mapped from their 2D canvas onto each segment's registered tifxyz mesh. The canvas↔mesh mapping uses the
   pixel-centre geometry of PR #2877 / inkbench `canvasmap.py`. Each labelled pixel becomes a
   multiple-instance *bag*: samples along the surface normal, oriented outward from the scroll umbilicus.
   Output is Parquet stamped with `guard_sha` and full lineage.
2. **Model** (`linc_vesuvius/mil_model.py`). This is the 25.57M-parameter `stos` backbone and linear ink head,
   initialised from the official checkpoint. Optional pieces: a zero-initialised umbilicus FiLM adapter over
   4 mesh-free geometry channels (`umbilicus.py`; off with `--no-geometry`, as in every v6b+ model), a stride-2
   skip refiner, ×2 input upsampling, and a 256³ context crop. The model reads only CT (plus the mesh-free
   umbilicus channels when enabled). Meshes only define where the benchmark samples it.
3. **Training** (`linc_vesuvius/colab_train_lift9.py`). The `v6` objective (`--loss-mode v6`) pools each Lift9
   bag along its normal ray and combines a batch-pooled BCE on the pooled scores (`--mil-bce-weight`), a cross-crop
   pairwise ranking loss (`--lambda-pair`; from v8 on with separate banks for exact and pooled scores), a label-free
   off-sheet (air) term (`--lambda-air`) and small ray-suppression and peak-sharpness terms. Tier-1 crops get exact
   voxel-level supervision. In v8b the Lift9 bags enter through the ranking pairs only (`--mil-bce-weight 0`). An
   EMA copy of the weights (decay 0.998) is the model that is evaluated, and 48-element octahedral augmentation is
   on. v7 mixes in the upstream human 3D scribble labels (Tier-1: 11,079,141 points on 5 scrolls), which
   `scripts/build_tier1_replay.py` downloads, SHA-256 checks and rescales to OME-Zarr level 2. v8 adds a
   cross-scan, depth-resolved distillation term (Tier-2, `scripts/build_tier2_distill_targets.py`): the pretrained
   `stos` checkpoint reads the ~2.4 µm scan along normal rays of a registered surface, and its 17-offset depth
   profile becomes a soft target for the 9 µm student. The released v8 models use the human-reviewed scan pairs
   of PHerc0139 and PHerc0500P2 (Tier-2 v2: 534,382 rays; whole segments held out for a teacher-agreement check).
   v11a, a reported comparison model and not the release model, adds the third reviewed pair, PHerc0009B
   (Tier-2 v4-small, v2's arguments with PHerc0009B last in `--scrolls`). PHerc0841 is rejected by the builder.
4. **Weight-space soups** (`scripts/wiseft_soup.py`). WiSE-FT `α·fine-tuned + (1−α)·base` gives a single
   standard `stos` checkpoint.
5. **Evaluation** (`linc_vesuvius/eval_pherc0841.py`). See below. Optional zero-shift 3D test-time augmentation
   (`linc_vesuvius/tta.py`) and frozen-weight ensembles reuse the same crop for every branch, so the 2.5 mm
   limit holds per forward pass.

Disclosure: v8 and later models learn partly from soft targets that the upstream `stos` checkpoint produces on
public 2.4 µm scans of training scrolls; no PHerc0841 data, label or prediction is used to make them. Vesuvius
Challenge organizers confirmed on 2026-12-10 that both public 2.4 µm `stos` distillation targets and MIT
`reader-v2-labels` are eligible. The best checkpoint trained without Tier-2 targets is v7 (step 500, band-max
0.5511, a single look without saved arrays).

## Data split policy (zero leakage)

Enforced in code by `linc_vesuvius/guard.py` and `linc_vesuvius/reserved_regions.json`. Every training and
validation data path calls the guard, and every rule **fails closed**.

| rule | enforcement |
|---|---|
| Training uses **allowlisted scrolls only**: `PHerc0009B`, `PHerc0139`, `PHerc0172`, `PHerc0343P`, `PHerc0500P2`, `PHerc1667`, `PHercParis4` (`clean_training_scrolls`) | `check_z_range(purpose="train")`; an unknown scroll raises `GuardError` |
| Validation, checkpoint selection (`best.pt`) and calibration of ensemble logit scales use **PHerc0814 only** (a whole held-out scroll) | `lift_runner` and the Tier-1 builder write PHerc0814 as `split="val"`; `check_z_range(purpose="val")`; `--logit-scale-json` is rejected unless its calibration scrolls are allowlisted; `scripts/calibrate_logit_scale.py` refuses any input that references PHerc0841 |
| **PHerc0841 is evaluation-only**: never trained, validated, tuned or calibrated on | `check_z_range` raises for `purpose in {"train","val"}`; the `eval0841` purpose accepts PHerc0841 only |
| The **13 Grand Prize 2027 reserved scrolls** are excluded above `z_reserved_start − 134` native voxels (half of the largest 256³ crop, plus the bag half-length, plus an interpolation pad) | `check_z_range` on the full crop and bag extent, in the reserved scroll's native voxels |
| Inference crops are ≤ 2.5 mm per edge | `check_infer_crop_edge` once per evaluator run; TTA and ensembles reuse the same crop |
| Training data is stamped with the split rules it was built under | Lift9, Tier-1 and Tier-2 Parquet files and manifests carry `guard_sha`; the trainer calls `verify_guard_sha` on each before step 0 |

The release `guard_sha()` is `0dc3abc655bc85e2-71423428fdf61c8c`. The training data behind the scoreboard is
stamped `8d80770f6c028543-d80086e0a5eb712f`. The stamps differ only because the private copy of
`reserved_regions.json` lists further excluded scrolls by name; in this package those scrolls are unknown, and
unknown scrolls fail closed, so the effective split rules are the same. The trainer checks the stamp of **every**
data source it reads (the Lift9 manifest and Parquet files, the Tier-1 replay manifest and Parquet, the Tier-2
manifest and Parquet), so rebuild all three with this repository before training (commands below). All three
builders are deterministic; the bags, scribble points and teacher rays are expected to match the training-time data
except for the stamp.

## Install

### Docker (CUDA; primary)

```bash
docker build --platform linux/amd64 -t linc-vesuvius:track-a .
docker run --rm --gpus all linc-vesuvius:track-a          # default command: python -m pytest -q
```

The image pins every input: CUDA 12.4.1 base, CPython 3.14.6, `torch==2.12.1+cu126`, and the villa commit
above. It builds the `vc_reader` C++ extension as a **CPU-only wheel**
(`VC_READER_ENABLE_CUDA=OFF`). It drops the sha256-verified `surface_benchmark.py` into villa's `stos` package
before installing `vesuvius`, and the build fails unless the evaluator imports. PyTorch publishes no cu124
wheel for torch 2.12 on Python 3.14, so the image uses the cu126 build, which runs on any R550+ driver through
CUDA 12 minor-version compatibility. No credentials are used or stored.

### Local (pip or uv; Linux or macOS, Python 3.14)

villa's packages are not installed from PyPI. Note that PyPI's `vesuvius` distribution is not the pinned
monorepo code. Build both packages from the pinned commit:

```bash
git clone https://github.com/ScrollPrize/villa.git && git -C villa checkout 7b71d1392ce4a107cc6fe25268beae66f2ba6b33
# 1. add the PR #2877 benchmark (byte-identical; verify first). macOS: shasum -a 256 -c -
echo "0c4c0d8ad0cc96c62c5ac90625bd81306925c6956a54292ef80c003829bbffdc  third_party/villa/surface_benchmark.py" | sha256sum -c -
cp third_party/villa/surface_benchmark.py villa/vesuvius/src/vesuvius/ink_detection/stos/
# 2. vc_reader (C++; needs a C++20 compiler, libcurl, zlib, SQLite >= 3.24, nlohmann-json). CPU-only build:
pip install --config-settings=cmake.define.VC_READER_ENABLE_CUDA=OFF ./villa/vc_reader
# 3. vesuvius (core only; this package pins torch and the rest itself), then this package
pip install ./villa/vesuvius
pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cu126   # CUDA; omit --index-url on macOS/CPU
pip install -e ".[test]"
```

If you already have a villa checkout, the only change you need is step 1.

**Apple silicon (MPS).** At the pinned commit, `stos/model.py` builds float64 tensors on the model's device,
and MPS has no float64. Apply `git -C villa apply ../third_party/villa/mps_float64.patch`, a 6-line patch that
computes the positional encoding on the CPU and uses float32 spacing on MPS. It leaves CPU and CUDA
behaviour unchanged. The Docker CUDA run is the reference for reported numbers. MPS runs write the same JSON
schema.

## Base checkpoint and SHA-256 verification

```bash
export VESUVIUS_DATA=$PWD/data          # every default path in this repo is relative to $VESUVIUS_DATA
mkdir -p "$VESUVIUS_DATA/models/stos"
curl -L -o "$VESUVIUS_DATA/models/stos/stos-25.57m-linear-fs4.pt" \
  https://huggingface.co/scrollprize/stos/resolve/38deedbfaee18939b94ecaac7fc7d9d2bd493e6a/stos-25.57m-linear-fs4.pt
echo "6f6e11ce85b8f0fa744e4d1630354747669bd83b2e9136248b095184558f94ba  $VESUVIUS_DATA/models/stos/stos-25.57m-linear-fs4.pt" \
  | sha256sum -c -                      # macOS: shasum -a 256 -c -
```

The checkpoint is MIT-licensed by its authors and is linked, not redistributed, here. The hash above equals
the Git LFS object id at `scrollprize/stos` revision `38deedbfaee18939b94ecaac7fc7d9d2bd493e6a`, and every
evaluator JSON records the checkpoint path. Fine-tuned checkpoints are published as release assets; their
sha256 values are in the scoreboard and in "Release model".

## Evaluate on PHerc0841 (official Gaussian-blended protocol)

```bash
python -m linc_vesuvius.eval_pherc0841 \
  --checkpoints "$VESUVIUS_DATA/models/stos/stos-25.57m-linear-fs4.pt" \
  --base-stos   "$VESUVIUS_DATA/models/stos/stos-25.57m-linear-fs4.pt" \
  --mode blend --tta none --device cuda --batch-size 4 --crop-side 256 \
  --cache-dir        "$VESUVIUS_DATA/cache/bench0841" \
  --volume-cache-dir "$VESUVIUS_DATA/cache/PHerc0841" \
  --out results/base.json
```

* `--mode blend` is upstream's inference grid: windows of `side` voxels on a step-`side/2` lattice, every
  covering window blended with a 3D Gaussian (σ = side/8) in logit space. Points are read at offsets −4…+4
  voxels along the mesh normal.
* For a fine-tuned checkpoint, pass it to `--checkpoints`. `--base-stos` supplies the architecture for
  Lift9 checkpoints. Rows marked 256³ in the scoreboard use `--crop-side 256` (the base model's own view side is
  128); up2 checkpoints carry `input_upsample` themselves. Several `--checkpoints` are scored one after another.
  `--ensemble --weights … --logit-scale-json …` scores one pre-registered, frozen-weight ensemble.
* On first use the evaluator downloads the three segment meshes and the human ink labels (a few MB) from the
  public `vesuvius-challenge-open-data` bucket. It reads about 1.2 GB of the 9.366 µm scan through a local
  cache. No credentials are needed.
* `--save-preds results/preds.npz` (a directory when several `--checkpoints` are scored: one
  `<checkpoint stem>.npz` each) also saves, per segment, every scored point's offset-0 and band-max logits, its
  label, mesh index and core 3D block id, with the checkpoint metadata and sha256. Without the flag nothing extra
  is collected or written, and the JSON is unchanged.

### Compare two checkpoints (paired block bootstrap)

```bash
python -m linc_vesuvius.eval_pherc0841 --checkpoints base.pt v8b.pt --save-preds results/preds \
  --mode blend --crop-side 256 --device cuda --out results/v8b_vs_base.json   # plus the data flags above
python scripts/bootstrap_compare.py --baseline results/preds/base.npz --candidate results/preds/v8b.npz \
  --n-boot 2000 --seed 0 --json results/v8b_vs_base_bootstrap.json
```

Both models scored the same points, so the comparison is paired. Each of the 2000 replicates draws, per segment,
as many core 3D blocks (64³ voxels) as the segment has, with replacement, and scores both models on the same
draw. Whole blocks are drawn because neighbouring points along a stroke are correlated; resampling single points
would give intervals that are too narrow. The script prints a Markdown table with the per-segment and macro-mean
`point_auc`, `band_max_auc`, `within_core_band_auc` and `between_core_band_auc`, the delta (cand − base), its
95 % percentile CI and the one-sided bootstrap p-value P(Δ ≤ 0). It fails closed unless both files have the
same segments, points, labels and block ids, and unless each file reproduces the AUCs its evaluator reported.

Cross-check with upstream's own benchmark on the same checkpoint:

```bash
python -m vesuvius.ink_detection.stos.surface_benchmark \
  --checkpoint "$VESUVIUS_DATA/models/stos/stos-25.57m-linear-fs4.pt" \
  --scans 9.366um --device cuda --precision bfloat16 \
  --cache-dir "$VESUVIUS_DATA/cache/bench0841" --volume-cache-dir "$VESUVIUS_DATA/cache/PHerc0841" \
  --out results/upstream_base.json
```

Pass `--scans 9.366um`. Upstream's default scores both scans and intersects the point sets.

### Ensembles (frozen logit scales)

`--ensemble --logit-scale-json FILE` weights member m's logits by w_m / σ_m (normalised), which for a rank metric
is the same as z-scoring each member. σ_m has to be frozen on Track A validation data before PHerc0841 is touched.
`scripts/calibrate_logit_scale.py` measures it on the PHerc0814 validation split: the trainer's own un-augmented
validation crops, every member's per-query logits at the 9 normal offsets of the Lift9 surface points, sampled
through the evaluator's loader and `sample_field` path. It reads no labels, refuses any input that references
PHerc0841 (its scroll id, volume ids or benchmark segments, or an evaluator output file) before a model is loaded,
and checks the file it writes with the evaluator's own reader.

```bash
python scripts/calibrate_logit_scale.py \
  --checkpoints "$VESUVIUS_DATA/models/stos/stos-25.57m-linear-fs4.pt" lift9_v8b_ema_release.pt \
  --base-stos "$VESUVIUS_DATA/models/stos/stos-25.57m-linear-fs4.pt" \
  --lift9-manifest "$VESUVIUS_DATA/data/lift9/manifest.json" --cache-dir "$VESUVIUS_DATA/cache/train" \
  --crop-side 256 --bags-per-crop 2048 --n-crops 64 --seed 819 --device cuda --out results/logit_scale_val.json
python -m linc_vesuvius.eval_pherc0841 --ensemble \
  --checkpoints "$VESUVIUS_DATA/models/stos/stos-25.57m-linear-fs4.pt" lift9_v8b_ema_release.pt \
  --logit-scale-json results/logit_scale_val.json --crop-side 256 --mode blend --tta none --out results/ensemble.json
```

No ensemble has been scored with frozen scales yet. In an exploratory analysis of 32 output-space blends of saved
predictions, the equal-weight average of the base model and v8b, each normalised by its own logit spread on the
PHerc0841 points (no labels), was the configuration most reliably above the base model (+3.1 [+1.3, +4.9]
band-max; −0.6 against v8b, not resolved). It was singled out after the fact, so it is not a claim of this release.

### Evaluator parity

`eval_pherc0841` imports upstream's points, tile mask, normals, offsets and `roc_auc` unchanged. It reimplements
only the window-and-blend loop of `surface_benchmark.predict_band` → `stos.infer.infer_surface`, because
upstream exposes no hook for TTA, ensembles or Lift9 heads. `tests/test_eval_upstream_parity.py` runs both
loops on the same synthetic volume and mesh with a deterministic stand-in network:

| aspect | result |
|---|---|
| window lattice, coverage test, Gaussian weights, logit averaging, offsets, point set, AUC | identical: the same points and bit-identical AUCs; max per-point probability difference 6e-7 (from the float32 tifxyz round trip upstream) |
| voxels outside the scan mask (8×8 tiles that are all zero) | identical. Both evaluators apply upstream's gate: a window scores a query only if the voxel nearest it, at upstream's float32 coordinates, is inside the scan mask. Points whose normal ray reaches masked voxels are dropped. The parity test checks this on a volume with a masked slab (same dropped points, also under TTA). On the default tiles no ray reaches masked voxels: both score the same 60,213 points. |
| precision | identical on CUDA (bf16 autocast in both). On MPS, `eval_pherc0841` uses bf16 and upstream uses fp32. |
| scans | `eval_pherc0841` scores 9.366 µm only, which equals upstream run with `--scans 9.366um` |
| reporting | per-segment AUCs are rounded to 4 decimals before the mean (≤ 5e-5) |

## Train (reproduce the release model)

Training needs one CUDA GPU (v8b: one 22 GB L4, bf16 autocast, 3000 steps in about 2.7 hours). The script refuses to run on CPU, MPS
or TPU. Build the three data sources with this repository first (each is stamped with this release's `guard_sha`):

```bash
python -m linc_vesuvius.lift_runner --out-dir "$VESUVIUS_DATA/data/lift9"                    # Lift9 bags + manifest
python scripts/build_tier1_replay.py --out-dir "$VESUVIUS_DATA/data/tier1_replay"             # Tier-1 human 3D scribbles
python scripts/build_tier2_distill_targets.py --scrolls PHerc0139 PHerc0500P2 \
  --patches-per-scroll 1000 --segments-per-scroll 30 --window 128 --ray-mode warp \
  --device cpu --batch-size 8 --io-workers 8 --seed 0 \
  --checkpoint "$VESUVIUS_DATA/models/stos/stos-25.57m-linear-fs4.pt" \
  --cache-dir "$VESUVIUS_DATA/cache/tier2_distill" --out-dir "$VESUVIUS_DATA/data/tier2_distill_v2"   # Tier-2 v2
```

`build_tier2_distill_targets.py --dry-run-metadata` checks the registrations, mesh pairing and normal parity on the
CPU without the teacher. Tier-2 v2 was built on the CPU (`--device cuda` is faster; fp32 results can then differ in
the last bits). The v8b run, exactly (the release is the step-3000 EMA in `latest.pt`, not `best.pt`, so
`--select-metric` does not affect it):

```bash
python -u -m linc_vesuvius.colab_train_lift9 \
  --manifest "$VESUVIUS_DATA/data/lift9/manifest.json" \
  --stos-ckpt "$VESUVIUS_DATA/models/stos/stos-25.57m-linear-fs4.pt" \
  --run-dir "$VESUVIUS_DATA/runs/lift9_v8b_kd55_replay25_rank20" \
  --cache-dir "$VESUVIUS_DATA/cache/train" --cache-gb 80 --workers 4 \
  --crop-side 256 --bags-per-crop 2048 --batch-size 2 --grad-accum 2 --steps 3000 --val-every 250 --val-crops 64 \
  --no-geometry --aug-3d --loss-mode v6 --lr 1e-4 --encoder-lr-mult 0.3 --l2sp-lambda 0 --warmup-steps 300 \
  --ema-decay 0.998 --band-half 4.0 --center-anchor 0.35 --class-prior 0.05 --pos-anchor-prob 0.40 \
  --lambda-air 0.10 --bce-prior-mode none --split-pair-banks \
  --replay-manifest "$VESUVIUS_DATA/data/tier1_replay/manifest.json" --replay-scroll-sampling manifest \
  --distill-manifest "$VESUVIUS_DATA/data/tier2_distill_v2/manifest.json" \
  --distill-temp 1.0 --distill-weight 1.0 --distill-pos-boost 2.0 --distill-lambda-rank 0.25 \
  --distill-holdout-mod 6 --distill-val-crops 16 --select-metric t2_auc_max \
  --distill-frac 0.55 --replay-frac 0.25 --mil-bce-weight 0 --lambda-pair 0.5
```

The other rows, relative to this command (seed 42 everywhere):

| version | what differs |
|---|---|
| v6b, v7 | runs from before the v8 calibration flags (`--bce-prior-mode`, `--split-pair-banks`, `--mil-bce-weight` and the Tier-2 flags did not exist yet). Settings recorded in their logs: `--loss-mode v6`, 256³ crops, encoder LR 3e-5, `--l2sp-lambda 3.0` in relative mode, `--warmup-steps 500`, EMA 0.998; Lift9 crops only (v6b), plus Tier-1 replay 30 % (v7) |
| v8a | `--distill-frac 0.70 --replay-frac 0.30 --mil-bce-weight 1 --lambda-pair 0.25` (no Lift9 crops) |
| v9a | `--crop-side 128 --bags-per-crop 1024 --batch-size 16 --grad-accum 1 --val-every 500 --warmup-steps 200 --ema-decay 0.99 --lambda-pair 0.25 --distill-frac 1.0` (no Tier-1 replay, default `--mil-bce-weight`), `--distill-val-crops 256 --distill-train-val-crops 64 --select-metric t2_within_ctr`; the scored checkpoint is the step-3000 EMA |
| v9b | v9a with `--encoder-lr-mult 0` |
| v10a | Tier-2 v3 targets (3,237,023 rays on the same two scrolls) and `--steps 4000` |
| v10b | v10a with `--distill-frac 0.65 --replay-frac 0.15 --encoder-lr-mult 0.15` |
| v11b | `--distill-frac 0.40 --replay-frac 0.40`, plus `--distill-train-val-crops 64` (a train-split teacher-agreement monitor that selects nothing); the scored checkpoint is the step-3000 EMA |
| v11a | `--distill-manifest` → Tier-2 v4-small (`build_tier2_distill_targets.py` with the v2 arguments above and `--scrolls PHerc0139 PHerc0500P2 PHerc0009B`), same `--distill-frac 0.55 --replay-frac 0.25` (Tier-2 scrolls are drawn uniformly, so each gets 18.3 % of crops instead of 27.5 %), plus `--distill-train-val-crops 64`; the scored checkpoint is the step-3000 EMA |
| WiSE-FT soup | `python scripts/wiseft_soup.py --base <stos> --ft <v8b latest_step3000.pt> --alphas 0.5` (no training) |

## Limitations

* **Only the regional gain is resolved.** v8b beats the base model on between-core AUC (+8.1 [+2.3, +13.9]); its
  band-max gain (+3.7 [−0.1, +7.6]) and point gain are not resolved at 95 %. Inside a 0.6 mm block it ranks
  points no better than the base model (within-core −4.2 [−8.8, +0.8]); every fine-tune so far loses some of the
  base model's within-core ranking.
* **Three segments, one scan.** v8b's +3.7 macro band-max points are +1.2 from segment 1, +4.7 from segment 2 and
  −2.2 from segment 3. On segment 2 the base model ranks below chance (0.458) and every fine-tune fixes that; on
  segment 3 every fine-tune loses band-max to the base model (v11a, the three-scroll run, narrows the gap to −2.1
  [−11.6, +7.7] and still loses within-core there). Segment 3's within-core AUC rests on one text patch (about 17
  effective 64³ blocks), so a ±10-point move on a single segment is noise. All rows are one 9.366 µm scan of one
  scroll.
* **Selection.** v8b was the best of seven official-protocol looks at Lift9 checkpoints when it was named. There
  have been eighteen such looks in total (all listed above or under the table), and at least
  four earlier checkpoints were scored with a superseded single-window evaluator whose numbers are not comparable
  and are not used. The intervals are not corrected for these looks, and block-level model differences are
  spatially autocorrelated, so they are optimistic. The last five looks were capped by the pre-registered rule
  above, and all five are used.
* **Teacher agreement does not predict the benchmark.** v10a/v10b improved agreement with the Tier-2 teacher on
  held-out segments and still scored below v8b on PHerc0841.
* **Calibration.** Probabilities are not calibrated (mean ink probability 0.04–0.23 against an ink fraction of
  0.24–0.33 per segment); use ranks or thresholds fitted on validation data.
* **A second unseen scroll does not confirm the gain.** On PHerc1447 every 3D model is near chance, and v8b's gain
  over the base model is not resolved (see "Second unseen scroll" above).

## Future work

* **PHerc0846A as a fourth Tier-2 scan pair: not yet.** Its 2.403 µm (2026) and 9.362 µm (2025) scans are public,
  and the 2.4 µm teacher signal looks usable: 7.2 % of rays are positive. Two things block it:
  * the scroll has no public segments yet;
  * a public global-affine link between the two scans (`hagh04/vesuvius-volume-align`) fails our CT residual check.
    The |3D| p90 is 17.7 µm against a 15 µm gate. The outer turns sit 11.8 µm off axially on average (r = −0.79
    with radius), and that radial bow is a non-rigid change that an affine cannot represent.

  It needs public segments and a non-rigid (thin-plate-spline) registration first.

## Tests

```bash
python -m pytest            # CPU, no data or checkpoints; config in pyproject.toml
```

The suite covers the split guard, Lift9 geometry and Parquet contracts, the MIL model and the v8 distillation
loss, exact zero-shift TTA, the Tier-1 and Tier-2 builders (offline, synthetic), evaluator parity with upstream
(including the scan-mask gate), the `--save-preds` arrays, and the paired block bootstrap.
`tests/test_export_villa_stos_checkpoint.py` covers the drop-in exporter on tiny real `stos` checkpoints:
bit-exact parity with unmodified upstream `stos` (in process and through the `stos.infer` CLI), fail-closed refusals,
tamper detection and byte-reproducible exports. Its pristine-upstream check skips without a villa git checkout, and
its checks of the published files skip when those files are absent.

## Repository layout

| path | contents |
|---|---|
| `linc_vesuvius/` | package: guard and split manifest, Lift9 lifting, model, trainer, evaluator, TTA |
| `scripts/` | WiSE-FT soups, Tier-1 replay and Tier-2 distillation-target builders, full upstream benchmark wrapper, paired block-bootstrap comparison, ensemble logit-scale calibration, release-asset and drop-in upstream `stos` checkpoint exporters |
| `docs/` | [drop-in guide](docs/VILLA_STOS_DROPIN_GUIDE.md) for unmodified upstream `stos.infer` |
| `tests/` | the test suite |
| `notebooks/` | Colab A100 training notebook (stored without outputs) |
| `third_party/villa/` | vendored, unmodified upstream `surface_benchmark.py`, its provenance, and the optional MPS patch |
| `Dockerfile`, `pyproject.toml` | reproducible environment and pinned package metadata |

## License and acknowledgements

Our code is MIT ([`LICENSE`](LICENSE)). `third_party/villa/surface_benchmark.py` is © 2024 Vesuvius Challenge
under MIT ([`LICENSE.villa`](LICENSE.villa)). We build on ScrollPrize/villa (`stos`, `vc_reader`,
the PHerc0841 surface benchmark), the `scrollprize/stos` checkpoint, the reader-v2 labels by
`domenicor046` (MIT), the inkbench canvas mapping by C. Thomas and S. Chicoineau, and the Vesuvius Challenge
open data.

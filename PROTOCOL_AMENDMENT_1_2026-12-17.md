# Protocol Amendment 1: RIDER Lung CT v3 Airway Tree Stability Audit
**Date:** 2026-12-17  
**Parent Protocol (unchanged):** [`PROTOCOL_LOCKED_2026-12-17.md`](./PROTOCOL_LOCKED_2026-12-17.md)  
- Original SHA-256: `65f186bc6baeeb2ac7f7ceaf6288e4176118034b4f012391f21235268712df54` (preserved unmodified on commit `cccbf129e1b947d1622b0db3ee78bb60e227e69a`)  
- Original Manifest SHA-256: `aa9b515e62d5cafd97b353dab38175e520ff6d9ed3bff78a111a94feedde5dab` (`manifest_26patients.json`, unmodified)  
**Scope:** Executed **before** downloading any of the remaining 23 patients (`RIDER-1286684383`, `RIDER-2799584460`, `RIDER-1332496276` pilot only on disk). All locked decision thresholds in `PROTOCOL_LOCKED_2026-12-17.md` remain **strictly unchanged**.

---

## 1. Item 2a — Frozen v2 Lung-ROI Registration Parameters & Rationale

### Empirical Rationale From the 3-Patient Pilot
1. **Failure of unmasked whole-CT `v1` BSpline (`results_pilot/measure_b_unmasked_v1/`):**
   - `0 / 3` pilot patients passed the peripheral vessel bifurcation gate (`periph_mnn_med_mm <= 1.0` AND `p90 <= 2.5`):
     - `RIDER-1286684383`: `1.768 / 4.128 mm`
     - `RIDER-2799584460`: `1.333 / 2.269 mm`
     - `RIDER-1332496276`: `1.442 / 2.638 mm`
   - Across `RIDER-1286684383`'s `[-20, +22, +55] mm` table-repositioning shift, whole-CT random sampling (`samplingPercentage = 0.015`) pinned the deformation field to the rigid chest wall/ribs and left a `+9.7 mm` right hemidiaphragm residual in RLL (`RLL` `< 2.0 mm` overlap collapsed to `4.9%` despite `43` vs `39` RLL branches existing in Acq1 and Acq2).
2. **Zero-motion control confirmed the locked peripheral gate is realistic:**
   - Within-scan zero-motion comparison (`Acq1 1.25_LUNG` vs `1.25_STANDARD`, `Dataset117`) yielded peripheral vessel MNN bifurcation error median **`0.463 mm`** (`RIDER-1286684383`) and **`0.650 mm`** (`RIDER-2799584460`), `p90 = 1.299 mm`, `match_rate = 0.79–0.81`. Therefore the locked `<= 1.0 / <= 2.5 mm` gate is physically achievable and is kept untouched.
3. **Transition to `v2` (`lungroi_aff_demons`) verified on the 3 pilot patients (`results_pilot/measure_b/`):**
   - `RIDER-1286684383` peripheral MNN improved `1.768 / 4.128 -> 0.943 / 1.882 mm` (`PASS`), `RLL` `< 2.0 mm` overlap improved `4.9% -> 96.4%`, and overall `< 2.0 mm` symmetric overlap improved `66.0% -> 93.6%`.
   - `RIDER-2799584460` improved `1.333 / 2.269 -> 0.932 / 1.937 mm` (`PASS`), `< 2.0 mm` overlap `83.9% -> 91.8%`.
   - `RIDER-1332496276` improved `1.442 / 2.638 -> 1.029 / 2.012 mm` (`FAILED` per-patient gate by `+0.029 mm`), `< 2.0 mm` overlap `80.1% -> 89.8%`.
   - Runtime decreased 10× (`84.1 min` -> `8.4 min` for 6 directions; `81.1–87.0 s/dir`).
   - All 6 Demons displacement fields have `0` folded voxels (`det(J) <= 0` = `0.0000%`, minimum `det(J_disp) = 0.2992–0.5269`, `det(A_aff0) = 0.9782–1.0218`).

### Frozen Exact Specification of `v2` (`register_ct_intensity` in `code/measure_b.py`)
- **Strict Independence Rule Maintained:** **`Dataset117` airway (`1, 2`) and vessel (`3, 4`) masks NEVER enter registration or centroid/mask construction.** Only `[-1000.0, +200.0] HU` CT intensities and `Dataset291` coarse total lung union (`10 <= seg291 <= 14`) are used.
- **Inputs & Grid Alignment:**
  - Read `fixed_ct`, `moving_ct` clamped to `[-1000.0, +200.0] HU` (`sitkFloat32`).
  - Resample `Dataset291` masks nearest-neighbor onto the CT voxel grid (`sitk.Transform()`, default `0`), asserting exact equality of foreground lung voxel counts (`sum`).
- **Stage 1 (`Euler3DTransform`) & Stage 2 (`AffineTransform`):**
  - Centroid initialization: `center = centroid(fixed_lung)`, `translation = centroid(moving_lung) - centroid(fixed_lung)` in physical LPS mm.
  - Metric ROI mask: `fixed_mask_15 = SignedMaurerDistanceMap(fixed_lung, useImageSpacing=True) <= 15.0 mm` (covers lungs + mediastinum + trachea while excluding outer chest wall/arms/table).
  - Metric: `SetMetricAsCorrelation()`, `RANDOM` sampling `0.05` (`seed=42` for Euler3D, `seed=43` for Affine), `SetInterpolator(sitkLinear)`, `SetShrinkFactorsPerLevel([4, 2])`, `SetSmoothingSigmasPerLevel([2.0, 1.0])` (physical mm).
  - Optimizer: `RegularStepGradientDescent(learningRate=1.0, minStep=1e-4, numberOfIterations=150)` for Euler3D; `learningRate=0.5` for Affine (initialized with `tx0` center, matrix, translation); `SetOptimizerScalesFromPhysicalShift()`.
- **Stage 3 (`DiffeomorphicDemonsRegistrationFilter`):**
  - Resample `moving_ct` via `aff0` onto `fixed_ct` grid (`sitkLinear`, outside `+50.0 HU`, `sitkFloat32`); resample `moving_lung` via `aff0` (`sitkNearestNeighbor`, outside `0`, `sitkUInt8`).
  - ROI mask: union `(dilate_mm(fixed_lung, 6.0) > 0) | (dilate_mm(moving_lung_aff, 6.0) > 0)`. Set voxels outside `roi` to `+50.0 HU` in both `fixed_roi` and `moving_roi`.
  - 3-level pyramid:
    1. `shrink=(4, 4, 2)`, `SmoothingRecursiveGaussian(sigma=2.0 mm)`, `iterations=60`
    2. `shrink=(2, 2, 1)`, `SmoothingRecursiveGaussian(sigma=1.0 mm)`, `iterations=40`
    3. `shrink=(1, 1, 1)`, `sigma=0.0`, `iterations=20`
  - Demons settings at every level: `SetStandardDeviations(1.5)`, `SetSmoothUpdateField(True)`, `SetUpdateFieldStandardDeviations(1.0)`, `SetMaximumRMSError(0.001)`.
- **Composition, Verification & Storage:**
  - Transform bundle stored losslessly as `aff0.tfm` + compressed native `sitkVectorFloat32` `disp.nii.gz` and reconstructed as `CompositeTransform([aff0, DisplacementFieldTransform(cast_f64(disp))])`.
  - Runtime assertion verifies `comp_final.TransformPoint(p) == aff0(disp_tx(p))` (`atol=1e-4 mm`). Both `1to2` and `2to1` directions are computed per patient.

---

## 2. Item 2b — Sample Separation (`n = 23` Unseen Primary for Measurement B)

- **Measurement B (Same-day repeat scan `1.25 LUNG` Acq1 vs Acq2):**
  - Because `v2` registration parameters were selected/verified on the 3 pilot patients (`RIDER-1286684383`, `RIDER-2799584460`, `RIDER-1332496276`), **the primary Measurement B cohort and the locked `B_durum` decision are restricted strictly to the `n = 23` unseen patients**.
  - The 3 pilot patients are reported on a **separate dedicated pilot row** (and pooled `n = 26` only as secondary sensitivity).
- **Measurements A and C:** Neither Measurement A nor Measurement C uses inter-scan registration; both remain **`n = 26`** primary (`RIDER-1286684383`, `RIDER-2799584460`, `RIDER-1332496276` + `23` unseen patients).

---

## 3. Item 2c — Per-Patient Registration Gate & "Alt Sınır" Rule

- **Unchanged Thresholds:** Central airway gate (`<= 1.5 mm` med AND `<= 3.0 mm` p90) and peripheral vessel MNN bifurcation gate (`<= 1.0 mm` med AND `<= 2.5 mm` p90, `max_mm = 15.0 mm` pairing cap) remain unchanged.
- **Per-Patient Enforcement:**
  - Registration gates are evaluated **individually per patient** (no post-hoc tuning; e.g., pilot patient `RIDER-1332496276` with `periph_mnn_med_mm = 1.029 mm` remains **`FAILED`**).
  - Any patient failing either the central or peripheral registration gate is **excluded from the primary Measurement B branch-overlap decision** (`S_rep,ince`, `Δ_şans`) and reported separately as **"alt sınır"** (lower bound — alignment residual could artificially depress apparent overlap).
- **Minimum Sample-Size Gate (`n_pass >= 15`):**
  - Within the **`n = 23`** unseen primary Measurement B cohort, let `n(B_temiz, gate_pass)` be the number of patients with `δV_lung <= 15%` who **pass BOTH central and peripheral registration gates**.
  - If **`n(B_temiz, gate_pass) < 15`**, **`B_durum` is `SONUÇSUZ`** (unless alignment-free `RC% >= 20%`, which triggers `KARARSIZ` independent of registration).

---

## 4. Pending Thick-Slice Pipeline Lock (Items 1 & 4 — Amendment 2 Before 23-Patient Download)

- Following inspection of the pilot `Acq1` resampling control-arm comparison (`code/control_common_grid.py`: direct native spacing + nnU-Net internal `ANISO_THRESHOLD = 3` vs standard 3D trilinear pre-resampling to `[1.0, 0.703125, 0.703125] mm`), the user will choose the primary thick-slice pipeline path for **Measurements A and C** before any of the remaining 23 patients are downloaded.
- Measurement C (`synth_2.5_LUNG`, `synth_5.0_LUNG`) is included in the full study and **will be executed on the exact same pipeline path** chosen after Item 1, locked via Amendment 2 prior to downloading the remaining 23 patients.

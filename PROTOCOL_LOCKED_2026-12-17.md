# Pre-Registered Protocol: RIDER Lung CT v3 Airway Tree Stability Audit
**Date locked:** 2026-12-17  
**Workspace:** `/Users/macmini/Downloads/rider-airway-audit`  
**Status:** LOCKED BEFORE ANY IMAGE DOWNLOAD OR PILOT INFERENCE  
**Hard Constraints:** No model training, no GPU budget consumption, no GitHub push or public release, download ONLY the 3 pilot patients (`RIDER-1286684383`, `RIDER-2799584460`, `RIDER-1332496276`) and `Dataset291` until user approves scaling to the remaining 23 patients.

---

## 1. Dataset Selection & Audit Rules (`RIDER Lung CT v3`, `2024-06-25` Release)

- **Source inventory:** Official TCIA digest `RIDER-Lung-CT_v3_20240625-nbia-digest.xlsx` (936 rows: 561 `CT`, 375 `SEG`; 32 unique patients).
- **Release filter:** Retain only `Date Released = 2024-06-25` `CT` series (`498` series; `63` `2012-10-18` legacy series and all `SEG` series excluded).
- **Scout filter:** Exclude `LOCALIZER` / `ImageCount < 20`.
- **Acquisition grouping:** Group by DICOM `(0008,0022) AcquisitionDate` + `(0008,0032) AcquisitionTime` (to the second), following `delta-read/rider/rider_pairs.py` principles rather than top-2 image-count heuristics.
- **Eligibility criteria (2×6 design):**
  1. Same recorded `AcquisitionDate` (`<= 900 s` difference between two acquisitions), **exactly 2** acquisitions on that day (or total 2×6 eligible pair with no same-day 3rd ambiguous acquisition).
  2. Each acquisition contains **exact 1-to-1 coverage** of the 6 target cells: `(1.25, 2.5, 5.0 mm) × (LUNG, STANDARD)`.
- **Result:** **26 clean patients (312 series, `24.46 GB` DICOM)**, **6 excluded patients**:
  - `RIDER-8509201188`: Acq1 (`17:04:02`) contains duplicate `1.25 LUNG` (`s#100`, `s#109`); Acq2 (`17:11:31`) lacks `1.25 LUNG` completely (5/6 series). Consistent with TCIA v2/v3 duplicate/missing repeat notice.
  - `RIDER-2073083717`: Both acquisitions contain two distinct `1.25 LUNG` series (`s#100` 193 slices vs `s#102` 405/407 slices).
  - `RIDER-2539508879`: Two acquisitions on different days (`2006-11-15` vs `2006-11-17`).
  - `RIDER-1129164940`: Multiple dates and 3 same-day 6-series acquisitions on `2006-09-19` (`withheld` in `delta-read/rider`).
  - `RIDER-2619750334`: 3 same-day 6-series acquisitions on `2006-11-25` (`08:52:23`, `09:02:13`, `09:04:53`).
  - `RIDER-2283289298`: 3 same-day acquisitions on `2006-12-01` (`08:26:07`, `08:33:20`, `08:41:27` incomplete with duplicate `2.5 STD`).
- **Pilot cohort (3 patients, 36 series, `2.92 GB` DICOM):**
  - `RIDER-1286684383` (both-acq matched FOV `320/320 mm`)
  - `RIDER-2799584460` (both-acq matched FOV `350/350 mm`)
  - `RIDER-1332496276` (mismatched LUNG/STD FOV `376/445 mm`, different slice counts — stress-tests physical world coordinate handling and common z-crop).
  - **Pilot rule:** Pilot numbers verify the pipeline only (z-cropping, physical RAS coordinates, registration gates, runtime). Thresholds in this document **will not be tuned** after viewing pilot results; if any threshold must change, the 3 pilot patients will be excluded from the final analysis (`n = 23`).

### FOV Matching Summary Across the 26 Clean Patients
- **`1.25 mm` pure kernel (`LUNG` vs `STANDARD` equal FOV & pixel spacing):**
  - Both acquisitions matched: **`n = 8`** (`1286684383`, `1344011628`, `1532432635`, `1801720707`, `2669524182`, `2799584460`, `9762593735`, `9763310455`).
  - Single-acquisition matched: **`n = 2`** (`2357766186` Acq1 `387/387`; `3152132495` Acq2 `326/326`) -> **`n = 10`** sensitivity subset.
  - Both acquisitions FOV-mismatched: **`n = 16`** (reported separately; NOT used for pure kernel decision).
- **`2.5 mm` pure kernel (`LUNG` vs `STANDARD`):** Both acquisitions matched **`n = 10`** (`8` above + `2357766186`, `5195703382`).
- **`5.0 mm` control (`LUNG` vs `STANDARD`):** Both acquisitions matched **`n = 4`**.
- **Pure thickness (`1.25 LUNG` vs `2.5 LUNG`):** Both acquisitions matched **`n = 23`** (`3` patients differ in one acquisition: `1867199702` Acq1, `2357766186` Acq2, `2655999012` Acq2; reported both `n = 23` and `n = 26`).

---

## 2. Exact Model Invocation (Locked & Identical Across Every Series)

- **Airway + Artery + Vein Model (`Dataset117`):**
  - Weights: `totalseg_home/nnunet/results/Dataset117_lung_airways_arteries_veins_282subj/nnUNetTrainerSkeletonRecall__nnUNetPlans__3d_fullres` (fold `0`, `checkpoint_final.pth`; target spacing `[1.0, 0.703125, 0.703125] mm`, patch `[96, 160, 160]`, `CTNormalization`).
  - Labels: `1=lung_airways`, `2=lung_airways_wall`, `3=lung_arteries`, `4=lung_veins`.
  - **Invocation method:** Direct `nnUNetPredictor.predict_single_npy_array` (`tile_step_size=0.5`, `use_gaussian=True`, `use_mirroring=False`) on the **full** canonical RAS `(z, y, x)` CT volume (clamped below at `-1024 HU`), passing the series' true physical spacing `[sz, sy, sx]`. TotalSegmentator's upstream `lung_vessels` lung-crop wrapper is **intentionally bypassed** so that upstream lung-crop boundary differences across kernels/thicknesses/scans cannot confound segmentation. Output NIfTI preserves the exact canonical RAS 4×4 affine of the input CT.
- **Lung Lobes & Total Lung Volume Model (`Dataset291`):**
  - Weights: `Dataset291_TotalSegmentator_part1_organs_1559subj` (downloaded via `download_pretrained_weights(291)`), fold `0`.
  - Invocation method: Direct `nnUNetPredictor.predict_single_npy_array` on each `1.25 mm LUNG` series (Acq1 and Acq2).
  - Extracted labels: `10=lung_upper_lobe_left`, `11=lung_lower_lobe_left`, `12=lung_upper_lobe_right`, `13=lung_middle_lobe_right`, `14=lung_lower_lobe_right`; total lung mask = union(`10..14`).

---

## 3. Physical Coordinate Tree Extraction & Matching Definitions

- **Canonical Patient World Frame (RAS mm):** Every mask is reoriented to canonical RAS, skeletonized after isotropic `0.5 mm` resampling, and every skeleton centerline point `(kz, ky, kx)` is transformed back to continuous voxel index in the input canonical RAS volume and multiplied by its exact NIfTI `4×4` affine `A` (`xyz_ras = A @ [x, y, z, 1]`).
- **Central vs Intrapulmonary Split:** Branches are extracted via `skan` after iterative spur pruning (`spur_factor=1.5`, `min_spur_mm=1.0`; min branch length `>= 3.0 mm` for branch-level matching). Generation `0` (trachea) + `1` (main bronchi) are reported separately as **central airways**; generation `>= 2` are **intrapulmonary airways** (primary endpoint).
- **Primary vs Secondary Metrics:**
  - Primary: Intrapulmonary (`gen >= 2`) centerline length (mm) and branch-level agreement.
  - Secondary: Lumen mask volume (mL) — unreliable below 2 voxels width (Test 1).
- **Fixed Physical Matching Tolerance:** **`1.5 mm`** in patient RAS world coordinates (NOT coarse-grid voxels). Branch `b` in tree `X` matches tree `Y` iff `>= 50%` of `b`'s centerline points have Euclidean distance `<= 1.5 mm` to the nearest centerline point of `Y`.
- **Two-Way Matching:** Every comparison computes `R(X -> Y)`, `R(Y -> X)`, and symmetric `S(X, Y) = 0.5 * [R(X -> Y) + R(Y -> X)]`.
- **Diameter Bins (reference tree's local median diameter, mm):** `[< 1.5], [1.5, 2.0), [2.0, 3.0), [3.0, 5.0), [>= 5.0]` mm, plus summary bins `< 2.5 mm` (Measurement A) and `< 2.0 mm` (Measurement B).
- **Unit of Analysis (`n = 26`):** For Measurement A and C, Acq1 and Acq2 metrics are averaged within each patient first, then cohort median, IQR, and min–max are computed over patients (`n = 26`, not `52`).

---

## 4. Measurement A: Within-Scan 6-Reconstruction Stability (No Registration)

- **Common physical region:** Within each acquisition, all 6 series are clipped to their **shared physical z-overlap** `[max_series z_min, min_series z_max]` and **shared xy-FOV** before computing volumes, centerline lengths, and branch matching (no registration needed; same raw scan).
- **Comparisons:**
  - Primary thickness comparison: `1.25 LUNG` vs `2.5 LUNG` (`n = 23` FOV-matched both-acq; `n = 26` sensitivity).
    - Signed loss: `L_kayıp,2.5 = (L_1.25L - L_2.5L) / L_1.25L` (direction reported explicitly).
    - Magnitude: `|L_kayıp,2.5|` (triggers `DUYARLI` if `>= 15%` in **either** direction).
    - Two-way `< 2.5 mm` branch agreement: `S_2.5,ince`.
  - Primary pure kernel comparison: `1.25 LUNG` vs `1.25 STD` strictly in **both-acq FOV-matched patients (`n = 8`)**.
    - Symmetric relative length difference: `|ΔL|_kern = |L_LUNG - L_STD| / [0.5 * (L_LUNG + L_STD)]`.
    - Two-way `< 2.5 mm` branch agreement: `S_kern,ince` (also reporting `LUNG->STD` and `STD->LUNG` separately).
    - Also report: counts of the `n = 8` patients falling in `<8%`, `8-15%`, `>=15%` (and `>=85%`, `75-85%`, `<75%`), min–max across the `8` patients, `n = 10` sensitivity (adding `2357766186` Acq1 and `3152132495` Acq2), `n = 16` FOV-mismatched subset separately, and `2.5 LUNG` vs `2.5 STD` (`n = 10` FOV-matched).
  - Control: `5.0 mm` (`LUNG` and `STD`) reported in full as a control benchmark; **`5.0 mm` NEVER triggers the Measurement A decision.**

### Locked Mutually Exclusive Decision Rules for Measurement A (`A_durum`)
- **`A = DUYARLI`:** Any of:
  - `|L_kayıp,2.5| >= 15%`, OR
  - `S_2.5,ince < 75%`, OR
  - `|ΔL|_kern (n=8) >= 15%`, OR
  - `S_kern,ince (n=8) < 75%`.
- **`A = KARARLI`:** ALL FOUR hold simultaneously:
  - `|L_kayıp,2.5| < 8%`, AND
  - `S_2.5,ince >= 85%`, AND
  - `|ΔL|_kern (n=8) < 8%`, AND
  - `S_kern,ince (n=8) >= 85%`.
- **`A = ARA`:** All other outcomes (between `KARARLI` and `DUYARLI`).

---

## 5. Measurement B: Same-Day Repeat Scan (`Acq1 1.25 LUNG` vs `Acq2 1.25 LUNG`)

### 5.1 Lung Volume & FOV Stratification
- **Lung volume difference (Dudurych et al., 2023):** `δV_lung = |V_2 - V_1| / [0.5 * (V_1 + V_2)]` from `Dataset291` total lung volume (`sum(10..14)`).
  - Primary analysis stratum **`B_temiz`**: patients with `δV_lung <= 15%`.
  - High-breath-difference stratum **`B_nefes`**: patients with `δV_lung > 15%` (reported separately).
  - Agreement is also reported/plotted as a function of continuous `δV_lung` and **`δFOV = |FOV_2 - FOV_1| / [0.5 * (FOV_1 + FOV_2)]`**.
- **Sample-size gate:** Report `n(B_temiz)`. In the final cohort analysis, if **`n(B_temiz) < 15`**, `B_durum` is **`SONUÇSUZ`**.

### 5.2 Alignment-Free Repeat Totals (`n = 26` overall and `B_temiz`)
- Intrapulmonary centerline length, branch counts by generation, lumen volume (secondary): paired differences (`Acq2 - Acq1`), within-subject SD `s_w = sqrt(mean((x2 - x1)^2) / 2)`, repeatability coefficient `RC = 1.96 * sqrt(2) * s_w`, and `RC% = RC / median(L) * 100`.

### 5.3 Intensity-Only Deformable Registration (`SimpleITK`)
- **Strict independence rule:** Registration uses **ONLY CT Hounsfield intensities** clipped to `[-1000, +200] HU` (normalized internally by Mattes Mutual Information). Airway (`1, 2`) and vessel (`3, 4`) masks **DO NOT** drive registration.
- **Exact pipeline (computed symmetrically for `Acq2 -> Acq1` and `Acq1 -> Acq2`):**
  - Resample/evaluate on CT intensities with `MattesMutualInformation` (`numberOfHistogramBins=50`, `samplingPercentage=0.10`, deterministic seed).
  - Stage 1: `Euler3DTransform` (`CenteredTransformInitializer(..., GEOMETRY)`), multi-resolution `shrink=[4, 2]`, `smoothingSigmas=[2, 1]` mm, `RegularStepGradientDescent` (`lr=1.0`, `minStep=1e-4`, `iters=200`).
  - Stage 2: `AffineTransform` initialized from Stage 1, `shrink=[4, 2]`, `smoothingSigmas=[2, 1]` mm, `iters=200`.
  - Stage 3: `BSplineTransform` (`meshSize` computed from physical volume extent / `30.0 mm` control spacing, `shrink=[4, 2, 1]`, `smoothingSigmas=[2, 1, 0]` mm, `LBFGSB`, `maximumNumberOfIterations=100`, `costFunctionConvergenceFactor=1e7`).
  - Note on `SimpleITK` point mapping direction: To map moving centerline points into fixed space, we register `fixed=target, moving=source` ONLY to obtain the inverse mapping, OR explicitly solve `fixed=source, moving=target` so `tx.TransformPoint(p_source)` maps `p_source -> p_target` directly; both directions are verified via central trachea residual `< 1.5 mm`. Specifically, registering **`fixed=Acq1, moving=Acq2`** gives `T_{1->2}: p_1 -> p_2` (transforms Acq1 centerline points directly into Acq2 coordinates), and **`fixed=Acq2, moving=Acq1`** gives `T_{2->1}: p_2 -> p_1` (transforms Acq2 centerline points directly into Acq1 coordinates).

### 5.4 Dual-Zone Registration Quality Gate (Strictly Tighter than `1.5 mm` Tolerance)
Evaluated on `B_temiz` in both directions:
1. **Central airway gate (`diam >= 4.0 mm`):** Median centerline distance **`<= 1.5 mm`** AND p90 **`<= 3.0 mm`**.
2. **Peripheral vessel gate (`Dataset117` `lung_arteries (3)` + `lung_veins (4)` within `<= 20 mm` of pleural surface of `Dataset291` lung mask):**
   - Extract 3D skeleton (`skan`) of arteries and veins separately in the `<= 20 mm` peripheral lung shell.
   - Extract anatomical bifurcation/junction nodes (`degree >= 3`).
   - Measure **mutual-nearest-neighbor bifurcation distance** (pairing radius cap `15 mm`, excluding trivial self-clustering artifacts by merging skeleton nodes within `1.5 mm` first; report matched bifurcation count, match rate, median, and p90 separately for arteries, veins, and pooled). Also report nearest-centerline distance separately for comparison, explicitly noting dense-vessel bias.
   - **Pass threshold:** Peripheral mutual-nearest-neighbor bifurcation error median **`<= 1.0 mm`** AND p90 **`<= 2.5 mm`** (tighter than the `1.5 mm` branch matching tolerance).
- If either gate fails, branch-level agreement is **invalid** for deciding `KARARLI` or `KARARSIZ` (`B_durum` becomes `SONUÇSUZ`, unless `RC% >= 20%`).

### 5.5 Branch-Level Overlap, Chance Baselines & Terminology
- **Terminology:** All branch-level agreements are labeled **`kararlı / kararsız`** (`consistent / inconsistent across repeat scans`), NEVER `gerçek / halüsinasyon`.
- **Subgroup breakdowns:** Two-way `< 2.0 mm` (and all 5 diameter bins) overall, **per-lobe** (`LUL, LLL, RUL, RML, RLL` via `Dataset291` nearest lobe label), by `δV_lung`, and by `δFOV`.
- **Chance baselines (`S_şans` on `< 2.0 mm` branches at `1.5 mm` tolerance):**
  - (a) Cross-patient airway tree aligned at carina (trachea bifurcation) / lung centroid.
  - (b) Same patient's own tree shifted by `15 mm` (average across +/- 15 mm x/y/z shifts or diagonal shift `15 mm` norm).
  - `S_şans = max(S_cross, S_shift15)` (more conservative). Excess above chance: `Δ_şans = S_rep,ince - S_şans`.

### 5.6 Locked Mutually Exclusive Decision Rules for Measurement B (`B_durum`)
- **`B = KARARSIZ`:**
  - Alignment-free `RC% >= 20%`, **OR**
  - *(only when `n(B_temiz) >= 15` AND both central and peripheral registration gates PASS)* `S_rep,ince (<2.0mm) < 55%`.
  *(Note: `Δ_şans < 30` percentage points NEVER triggers `KARARSIZ`; if overlap is high but chance is also high, the test lacks discriminative power and is `SONUÇSUZ`.)*
- **`B = KARARLI`:** ALL hold simultaneously:
  - `n(B_temiz) >= 15` (evaluated in full cohort; tracked in pilot as diagnostic), AND
  - Both central airway and peripheral vessel registration gates PASS, AND
  - Alignment-free `RC% < 12%`, AND
  - `S_rep,ince (<2.0mm) >= 75%`, AND
  - `Δ_şans >= 45` percentage points.
- **`B = ARA / SONUÇSUZ`:** All remaining outcomes (including `n(B_temiz) < 15`, registration gate failure with `RC% < 20%`, `Δ_şans < 45` pp, or intermediate `RC% ∈ [12%, 20%)` / `S_rep,ince ∈ [55%, 75%)`).

---

## 6. Final 2D Named Outcomes (`A_durum × B_durum` -> Next Step)

| `B_durum` \ `A_durum` | **`A = DUYARLI`** | **`A = ARA`** | **`A = KARARLI`** |
| :--- | :--- | :--- | :--- |
| **`B = KARARSIZ`** | **1. Tekrar çekimde kararsız** | **1. Tekrar çekimde kararsız** | **1. Tekrar çekimde kararsız** |
| **`B = KARARLI`** | **2. Tekrar çekimde kararlı ama rekonstrüksiyona duyarlı** | **4. Sonuçsuz** | **3. İkisinde de kararlı** |
| **`B = ARA / SONUÇSUZ`** | **4. Sonuçsuz** | **4. Sonuçsuz** | **4. Sonuçsuz** |

- **Next step per outcome:**
  1. **Tekrar çekimde kararsız:** Investigate breath-volume (`B_temiz` vs `B_nefes`) vs model noise sensitivity; reconstruction harmonization alone cannot solve instability.
  2. **Tekrar çekimde kararlı ama rekonstrüksiyona duyarlı:** Report full A, B, and C evidence to user; user decides independently whether to invest any GPU hours (400 GPU hours are NEVER automatically committed).
  3. **İkisinde de kararlı:** Close this direction; no major reconstruction/repeatability gap to solve with 400 GPU hours.
  4. **Sonuçsuz:** Stop without relaxing thresholds; if registration gate failed, inspect registration only; if `n(B_temiz) < 15` or grey-zone, do not invest GPU hours.

---

## 7. Measurement C: Synthetic Thick-Slice Simulation (`2.5 mm` and `5.0 mm`)

- From each `1.25 mm LUNG` canonical RAS CT volume, average disjoint blocks of `k=2` (`2.5 mm`) and `k=4` (`5.0 mm`) slices along z (cropping trailing `N % k` slices if needed), updating `affine[2, 2] *= k` and shifting `affine[2, 3] += 0.5 * (k - 1) * sz` so slice centers match physical reality without shrinking the lung.
- Run identical `Dataset117` inference and compare synthetic vs real `2.5 mm` and `5.0 mm` LUNG predictions on the exact same common physical box:
  - Within `<= 10` percentage points (both intrapulmonary centerline length loss and `< 2.5 mm` branch agreement): **simulation predicts real loss**.
  - Difference `> 15` percentage points: **simulation fails to predict real loss** (10–15 pp: borderline).

---

## 8. Limitations (Mandatory in All Reports)
- 32-patient lung cancer cohort (`26` eligible in v3 audit), single vendor (`GE MEDICAL SYSTEMS`: LightSpeed16 / LightSpeed VCT), single pretrained model (`Dataset117` `nnUNetTrainerSkeletonRecall` fold 0).
- De-identified DICOM dates/times cannot independently establish true biological interval outside metadata records.
- Peripheral vessel bifurcation nearest-neighbor matching can underestimate registration error in regions of high vascular branching density (explicitly reported alongside matched fraction).

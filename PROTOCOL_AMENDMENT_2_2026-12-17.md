# Protocol Amendment 2: RIDER Lung CT v3 Airway Tree Stability Audit
**Date:** 2026-12-17  
**Parent Protocol & Prior Amendment (unchanged):**  
- [`PROTOCOL_LOCKED_2026-12-17.md`](./PROTOCOL_LOCKED_2026-12-17.md) — SHA-256 `65f186bc6baeeb2ac7f7ceaf6288e4176118034b4f012391f21235268712df54` (commit `cccbf129e1b947d1622b0db3ee78bb60e227e69a`)  
- [`manifest_26patients.json`](./manifest_26patients.json) — SHA-256 `aa9b515e62d5cafd97b353dab38175e520ff6d9ed3bff78a111a94feedde5dab`  
- [`PROTOCOL_AMENDMENT_1_2026-12-17.md`](./PROTOCOL_AMENDMENT_1_2026-12-17.md) — SHA-256 `d42f6d72c1b3ea54c663865e718d91ef7ddc7035a03f1d28ed29914ce4e6b94f` (commit `6496175`)  
**Scope:** Locked **prior** to downloading any of the remaining 23 patients. All locked decision thresholds in `PROTOCOL_LOCKED_2026-12-17.md` and `PROTOCOL_AMENDMENT_1_2026-12-17.md` remain **strictly unchanged**.

---

## 1. Decision Evidence: Pilot `Acq1` Side-by-Side Control Comparison

Comparing the `Old-Path` (native spacing -> nnU-Net internal `ANISO_THRESHOLD = 3` / `order_z = 0` separate-z resampling -> native probability export -> `iso = 0.5 mm` skeletonization) against the common `[1.0, 0.703125, 0.703125] mm` trilinear pre-resampling control arms (`results_pilot/control_common_grid/control_vs_old_acq1.csv`, `n = 3` pilot `Acq1`):

| Comparison | Patient | Arm | `len_125` (mm) | `len_thick` (mm) | `signed_loss%` | `1.25->Thick` (`<2.5`) | `Thick->1.25` (`<2.5`) | Sym `<2.5` | Sym `<1.5` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1.25 vs 2.5` | `1286684383` | `Control-Direct` | `3607.56` | `3034.90` | `15.87` | `0.8410` | `0.9879` | `0.9145` | `0.8738` |
| `1.25 vs 2.5` | `1286684383` | `Control-Iso05` | `3602.33` | `3125.29` | `13.24` | `0.8360` | `0.9760` | `0.9060` | `0.8228` |
| `1.25 vs 2.5` | `1286684383` | `Old-Path` | `3443.58` | `2776.21` | `19.38` | `0.7650` | `0.9500` | `0.8575` | `0.7668` |
| `1.25 vs 2.5` | `1332496276` | `Control-Direct` | `5765.84` | `4049.95` | `29.76` | `0.6994` | `0.9951` | `0.8472` | `0.7622` |
| `1.25 vs 2.5` | `1332496276` | `Control-Iso05` | `5734.42` | `4109.77` | `28.33` | `0.6993` | `0.9901` | `0.8447` | `0.7312` |
| `1.25 vs 2.5` | `1332496276` | `Old-Path` | `5527.96` | `3967.80` | `28.22` | `0.6370` | `0.9275` | `0.7823` | `0.6042` |
| `1.25 vs 2.5` | `2799584460` | `Control-Direct` | `4699.23` | `3575.80` | `23.91` | `0.7700` | `0.9633` | `0.8667` | `0.7713` |
| `1.25 vs 2.5` | `2799584460` | `Control-Iso05` | `4757.38` | `3663.73` | `22.99` | `0.7340` | `0.9738` | `0.8539` | `0.6977` |
| `1.25 vs 2.5` | `2799584460` | `Old-Path` | `4539.31` | `3520.97` | `22.43` | `0.7222` | `0.9468` | `0.8345` | `0.6556` |
| `1.25 vs 5.0` | `1286684383` | `Control-Direct` | `3607.56` | `1348.27` | `62.63` | `0.3128` | `0.9811` | `0.6470` | `0.5776` |
| `1.25 vs 5.0` | `1286684383` | `Control-Iso05` | `3602.33` | `1397.54` | `61.20` | `0.2434` | `0.8571` | `0.5503` | `0.3901` |
| `1.25 vs 5.0` | `1286684383` | `Old-Path` | `3443.58` | `1149.86` | `66.61` | `0.2295` | `0.8974` | `0.5635` | `0.4480` |
| `1.25 vs 5.0` | `1332496276` | `Control-Direct` | `5765.84` | `1487.35` | `74.20` | `0.1962` | `0.9000` | `0.5481` | `0.4401` |
| `1.25 vs 5.0` | `1332496276` | `Control-Iso05` | `5734.42` | `1530.67` | `73.31` | `0.1520` | `0.7544` | `0.4532` | `0.2775` |
| `1.25 vs 5.0` | `1332496276` | `Old-Path` | `5527.96` | `1240.75` | `77.56` | `0.1388` | `0.8611` | `0.5000` | `0.3133` |
| `1.25 vs 5.0` | `2799584460` | `Control-Direct` | `4699.23` | `1422.66` | `69.73` | `0.2648` | `0.8909` | `0.5779` | `0.4873` |
| `1.25 vs 5.0` | `2799584460` | `Control-Iso05` | `4757.38` | `1426.33` | `70.02` | `0.1879` | `0.8163` | `0.5021` | `0.3656` |
| `1.25 vs 5.0` | `2799584460` | `Old-Path` | `4539.31` | `1331.01` | `70.68` | `0.1627` | `0.9231` | `0.5429` | `0.4819` |

---

## 2. Locked Primary Path: `Control-Direct` (Applies Uniformly to A, B, and C)

By user selection, **`Control-Direct`** is locked as the sole primary preprocessing, `Dataset117` inference, and airway-tree measurement path for the full cohort (`26` patients):

1. **Per-Acquisition Shared Canonical-RAS Grid:**
   - For each acquisition (`acq_idx ∈ {1, 2}`), define ONE canonical-RAS reference grid spanning the physical RAS bounding box `[box_min_125, box_max_125]` of `acq{acq_idx}_1.25_LUNG.nii.gz` at exact spacing `sp_zyx = [1.0, 0.703125, 0.703125] mm` (`sp_xyz = (0.703125, 0.703125, 1.0)`), `Direction = (-1,0,0, 0,-1,0, 0,0,1)`, `Origin = (-box_min_125[0], -box_min_125[1], box_min_125[2])`.
2. **Synthetic Thick-Slice Construction for Measurement C (`n = 26`, Before Common-Grid Resampling):**
   - From native `1.25_LUNG` canonical RAS volume, disjoint block-averaging along z (`k = 2` -> `synth_2.5_LUNG`, `k = 4` -> `synth_5.0_LUNG`, clamping input below at `-1024.0 HU`) with exact physical z-spacing (`k * sz`) and slice-center origin shift (`origin_z += 0.5 * (k - 1) * sz`) is computed FIRST so synthetic thick slices undergo identical trilinear resampling onto the shared grid as real `2.5` and `5.0 mm` acquisitions.
3. **Standard 3D Trilinear Pre-Resampling (`order = 1`, Avoiding nnU-Net `order_z = 0`):**
   - Clamp each input CT volume (6 real reconstructions + 2 synthetic thick-slice series) to `[-1024.0, 1e6] HU` (`sitkFloat32`) and resample onto the acquisition's shared `[1.0, 0.703125, 0.703125] mm` grid via `SimpleITK sitkLinear` (`order = 1`, default fill `-1024.0 HU`).
4. **Direct `nnUNetPredictor` Inference (`Dataset117`, Resampling Bypassed):**
   - Pass each common-grid CT array directly to `nnUNetPredictor.predict_single_npy_array` (`Dataset117_lung_airways_arteries_veins_282subj`, `nnUNetTrainerSkeletonRecall`, fold `0`, `mps`, `tile_step_size=0.5`, `use_gaussian=True`, `use_mirroring=False`, TotalSegmentator lung-crop wrapper disabled) with `{"spacing": [1.0, 0.703125, 0.703125]}`.
   - Enforce runtime assertions verifying `compute_new_shape == shape` and `get_do_separate_z == False`, confirming nnU-Net's internal resampling (and `ANISO_THRESHOLD = 3` / `order_z = 0` export) does not trigger. Keep output segmentation masks natively on `[1.0, 0.703125, 0.703125] mm`.
5. **Direct Common-Grid Tree Extraction (`Control-Direct`):**
   - For **Measurement A (`n = 26`)** and **Measurement C (`n = 26`)**: clip all series of an acquisition to the exact physical intersection box (`common_physical_box`) of the 6 native CT/segmentation grids of that acquisition, then extract trees directly on `[1.0, 0.703125, 0.703125] mm` (`largest_component`, `distance_transform_edt(sampling=(1.0, 0.703125, 0.703125))`, `skeletonize`, `skan.Skeleton(spacing=(1.0, 0.703125, 0.703125))`, 3-pass spur pruning `spur_factor=1.5, min_spur_mm=1.0`, local diameter `max(2*median(core_edt) - 0.703125, 0.703125)`, BFS generations from top-z trachea endpoint, world RAS mm Euclidean arc length, two-way `1.5 mm` matching). No `0.5 mm` isotropic upsampling is applied.
   - For **Measurement B (`n = 23` unseen primary; `3` pilot separate row)**: use the **exact same `Control-Direct` `1.25_LUNG` masks & trees** (`analyse_airway_direct_grid`) so `1.25_LUNG` measurements are identical across A, B, and C. `Dataset291` lung-lobe inference and frozen `v2` `lungroi_aff_demons` CT-intensity registration remain unchanged on native `1.25_LUNG` CT grids; for the peripheral vessel bifurcation gate (`<= 20 mm` pleural shell), the `Dataset291` lung union mask (`10..14`) is resampled nearest-neighbor onto `seg117`'s `[1.0, 0.703125, 0.703125] mm` grid in exact physical RAS coordinates.

---

## 3. Unchanged Commitments
- Locked thresholds in `PROTOCOL_LOCKED_2026-12-17.md` and `PROTOCOL_AMENDMENT_1_2026-12-17.md` remain untouched (`A_durum`, `B_durum`, `C`, dual-zone gates `<= 1.5/3.0 mm` and `<= 1.0/2.5 mm`, `B_temiz` `n >= 15` among `n = 23` unseen primary, `alt sınır` reporting).
- No training, no consumption of the 400 GPU-hour budget, and no public push.

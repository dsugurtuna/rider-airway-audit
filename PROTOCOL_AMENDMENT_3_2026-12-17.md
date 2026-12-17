# Protocol Amendment 3: RIDER Lung CT v3 Multi-Pass DICOM Ingestion Hygiene
**Date:** 2026-12-17  
**Parent Protocol & Prior Amendments (unchanged):**  
- [`PROTOCOL_LOCKED_2026-12-17.md`](./PROTOCOL_LOCKED_2026-12-17.md) — SHA-256 `65f186bc6baeeb2ac7f7ceaf6288e4176118034b4f012391f21235268712df54` (commit `cccbf12`)  
- [`manifest_26patients.json`](./manifest_26patients.json) — SHA-256 `aa9b515e62d5cafd97b353dab38175e520ff6d9ed3bff78a111a94feedde5dab`  
- [`PROTOCOL_AMENDMENT_1_2026-12-17.md`](./PROTOCOL_AMENDMENT_1_2026-12-17.md) — SHA-256 `d42f6d72c1b3ea54c663865e718d91ef7ddc7035a03f1d28ed29914ce4e6b94f` (commit `6496175`)  
- [`PROTOCOL_AMENDMENT_2_2026-12-17.md`](./PROTOCOL_AMENDMENT_2_2026-12-17.md) — SHA-256 `d8c3dafc178ca5bdc80161381c3d20bf9dfee631fd943d2d14192e702405561c` (commit `725783f`)  
**Scope:** Locked **prior** to any inference on the 23 unseen patients. All locked decision thresholds (`A_durum`, `B_durum`, `C`, dual-zone gates), frozen `v2` registration parameters, and the `Control-Direct` `[1.0, 0.703125, 0.703125] mm` pipeline remain **strictly unchanged**.

---

## 1. Empirical Findings From the Full 276-Series DICOM Audit

Following download and full slice-header verification (`code/download_remaining23.py`, `data_full/download_audit_23patients.json`, `data_full/dicom_anomalies_23patients.json`) across all `23` unseen patients (`276` series) alongside the `3` pilot patients (`36` series):

- **`254 / 276` unseen series (`20 / 23` unseen patients) + `36 / 36` pilot series** passed every single-volume check cleanly (`unique_dz` uniform with `max_dz_dev_mm = 0.0`, single `AcquisitionNumber`, single `SliceThickness`, single `ConvolutionKernel`, single `PixelSpacing`, single `ImageOrientationPatient`, `290 / 290` unique decoded 3D arrays).
- **`22 / 276` unseen series across `3` patients** exhibited TCIA archive multi-pass or mixed-thickness defects that cannot be naively stacked as a single 3D volume:
  1. **`RIDER-2357766186` (`4` series in `Acq1`; `Acq2` `6 / 6` clean):**
     - `acq1 1.25_LUNG` (`374` DICOM files): contains the continuous `249`-slice `1.25 mm` primary pass (`InstanceNumber 1..249`, `z = [-307.25, +2.75] mm`, `AcquisitionTime = 092329`, `unique_dz = [1.25]`) followed inside the **same `SeriesInstanceUID`** by a pixel-identical duplicate `125`-slice `2.5 mm` reconstruction (`InstanceNumber 250..374`, `z = [-307.25, +2.75] mm`, `unique_dz = [2.5]`).
     - `acq1 1.25_STANDARD`, `2.5_STANDARD`, `5.0_STANDARD` (`270 / 136 / 69` slices): contain `AcquisitionNumber = '1'` (`t = 092329`, `249 / 125 / 63` slices spanning `z = [-307.25, +2.75] mm`, matching clean `2.5_LUNG` and `5.0_LUNG`) plus an appended inferior second pass `AcquisitionNumber = '2'` (`t = 092504`, +95 s later, `21 / 11 / 6` slices spanning `z = [-337.25, -312.25] mm` after a `5.0 mm` gap).
  2. **`RIDER-5195703382` (`6` series in `Acq2`; `Acq1` `6 / 6` clean with `245 / 123 / 62` slices):**
     - All `6` `Acq2` series contain `AcquisitionNumber = '1'` (`t = 113139`, `245 / 123 / 62` slices spanning `z = [-318.75, -13.75] mm`, matching `Acq1`) plus an appended inferior second pass `AcquisitionNumber = '2'` (`t = 113217`, +38 s later, `21 / 11 / 6` slices spanning `z = [-348.75, -323.75] mm` after a `5.0 mm` gap).
  3. **`RIDER-9762593735` (`12 / 12` series across `Acq1` and `Acq2`):**
     - All `6` `Acq1` series contain `AcquisitionNumber = '1'` (`t = 083040`, `257 / 129 / 57(L)–65(S)` slices, `z = [-295.0, +25.0] mm` / `[-280.0, 0.0] mm` on zoomed `5.0_LUNG`) plus `AcquisitionNumber = '2'` (`t = 083127`, +47 s later, `17 / 9 / 1(L)–5(S)` inferior slices after a `5–20 mm` z-gap).
     - All `6` `Acq2` series contain `AcquisitionNumber = '1'` (`t = 083712`, `253 / 127 / 57(L)–64(S)` slices, `z = [-330.0, -15.0] mm` / `[-310.0, -30.0] mm` on zoomed `5.0_LUNG`) plus `AcquisitionNumber = '2'` (`t = 083749`, +37 s later, `17 / 9 / 1(L)–5(S)` inferior slices after a `5–20 mm` z-gap).

---

## 2. Deterministic DICOM Filtering Rule for Flagged Multi-Pass / Mixed-Thickness Series

Each of the `22` flagged series contains a 100% continuous, single-timestamp, uniform-spacing primary chest pass (`AcquisitionNumber == "1"`, matching slice thickness). Before any full-cohort inference, `code/convert_filtered_22.py` reconstructs ONLY those `22` series using the following deterministic filter:

1. Retain ONLY DICOM slices satisfying **both**:
   - `str(getattr(ds, "AcquisitionNumber", "")).strip() == "1"`, AND
   - `abs(float(ds.SliceThickness) - expected_thickness_mm) <= 0.05` (where `expected_thickness_mm ∈ {1.25, 2.5, 5.0}`).
2. Assert single uniform metadata across retained slices: `len(SeriesInstanceUID) == 1`, `len(ConvolutionKernel) == 1`, `len(PixelSpacing) == 1`, `len(ImageOrientationPatient) == 1`, and single `(AcquisitionDate, AcquisitionTime[:6])`.
3. Sort retained file paths strictly ascending by `float(ds.ImagePositionPatient[2])`.
4. Assert strict geometric & archive integrity:
   - `len(unique_z_rounded_4) == len(kept_files)` (zero duplicate z-positions),
   - `abs(median_dz - expected_thickness_mm) <= 1e-3`,
   - `max_dz_dev_mm <= 0.05` (uniform single-pass stack, zero breath-hold z-gap),
   - LPS->RAS affine agreement `<= 1e-3 mm` and canonical RAS HU roundtrip agreement `<= 1e-2 HU`,
   - Global uniqueness of decoded 3D float32 array SHA-256 across all **`312 / 312`** series (`36` pilot + `254` clean + `22` filtered).

---

## 3. Mandatory Clean-Only Sensitivity Reporting

Because `RIDER-9762593735` is one of the `n = 8` both-acq `1.25 mm` FOV-matched pure-kernel patients, `RIDER-2357766186` is one of the `n = 2` single-acq `1.25 mm` kernel sensitivity patients (`n = 10`), and `RIDER-5195703382` is in the `n = 10` `2.5 mm` FOV-matched kernel cohort, **all primary endpoints in the final report (`Ölçüm A`, `Ölçüm B`, `Ölçüm C`) MUST report BOTH**:

- The full protocol cohort (`A`: `n = 26`, `n = 23` FOV-matched `1.25/2.5`, `n = 8` pure `1.25` kernel; `B`: `n = 23` unseen primary; `C`: `n = 26`), **AND**
- A strict **clean-only sensitivity row excluding these 3 filtered patients** (`A`: `n = 23` overall, `n = 20` FOV-matched `1.25/2.5`, `n = 7` both-acq pure `1.25` kernel; `B`: `n = 20` unseen clean-only; `C`: `n = 23`) so the reader can directly verify whether excluding any filtered patient changes any quantitative conclusion or named outcome.

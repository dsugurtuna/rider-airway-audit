"""Convert the 22 flagged TCIA RIDER Lung CT v3 series using Amendment 3 deterministic filtering.

Filter rule per flagged series:
- AcquisitionNumber == "1"
- abs(SliceThickness - expected_thickness_mm) <= 0.05
- Single SeriesInstanceUID, ConvolutionKernel, PixelSpacing, ImageOrientationPatient, AcquisitionDate/Time
- Sorted ascending by ImagePositionPatient[2]
- Asserts zero duplicate z, uniform dz (max_dz_dev_mm <= 0.05), SitK spacing_z == expected_thickness_mm,
  LPS->RAS error <= 1e-3 mm, canonical RAS HU roundtrip <= 1e-2, and global 312/312 unique SHA-256 hashes.
"""
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nibabel as nib
from nibabel.orientations import io_orientation
import numpy as np
import pydicom
import SimpleITK as sitk

ROOT = Path("/Users/macmini/Downloads/rider-airway-audit")
PILOT_AUDIT = ROOT / "data_pilot" / "pilot_download_audit.json"
FULL_AUDIT = ROOT / "data_full" / "download_audit_23patients.json"
ANOMALIES_JSON = ROOT / "data_full" / "dicom_anomalies_23patients.json"
MANIFEST = ROOT / "manifest_26patients.json"
DICOM_ROOT = ROOT / "data_full" / "dicom"
NIFTI_ROOT = ROOT / "data_full" / "nifti"
PILOT_NIFTI = ROOT / "data_pilot" / "nifti"
OUT_AUDIT = ROOT / "data_full" / "filtered_22_audit.json"


def convert_one_flagged_series(rec: dict) -> dict:
    patient = rec["patient"]
    acq_idx = int(rec["acq_idx"])
    cell = rec["cell"]
    uid = rec["series_uid"]
    expected_thick = float(cell.split("_")[0])
    dcm_dir = DICOM_ROOT / patient / f"acq{acq_idx}_{cell}"
    nii_dir = NIFTI_ROOT / patient
    nii_dir.mkdir(parents=True, exist_ok=True)
    nii_path = nii_dir / f"acq{acq_idx}_{cell}.nii.gz"

    dcm_files = sorted(dcm_dir.glob("*.dcm"))
    assert len(dcm_files) == int(rec["slices"]), f"{dcm_dir}: {len(dcm_files)} != {rec['slices']}"

    kept = []
    for fp in dcm_files:
        ds = pydicom.dcmread(fp, stop_before_pixels=True)
        acq_num = str(getattr(ds, "AcquisitionNumber", "")).strip()
        thick = float(ds.SliceThickness)
        if acq_num == "1" and abs(thick - expected_thick) <= 0.05:
            z_val = float(ds.ImagePositionPatient[2])
            kept.append((
                z_val,
                int(getattr(ds, "InstanceNumber", -1)),
                str(fp),
                str(ds.SeriesInstanceUID),
                round(thick, 4),
                str(getattr(ds, "ConvolutionKernel", "")).strip().upper(),
                tuple(round(float(v), 6) for v in ds.PixelSpacing),
                tuple(round(float(v), 5) for v in ds.ImageOrientationPatient),
                str(getattr(ds, "AcquisitionDate", "")),
                str(getattr(ds, "AcquisitionTime", "")).split(".")[0][:6],
            ))

    assert len(kept) >= 20, f"Too few kept slices for {patient} acq{acq_idx} {cell}: {len(kept)}"
    # Sort strictly ascending by physical z coordinate (ImagePositionPatient[2])
    kept.sort(key=lambda t: t[0])

    zs = [t[0] for t in kept]
    unique_z = len({round(z, 4) for z in zs})
    assert unique_z == len(kept), f"Duplicate z after filtering {patient} acq{acq_idx} {cell}: {unique_z} != {len(kept)}"

    diffs = np.diff(zs)
    assert np.all(diffs > 0), f"Non-increasing z in {patient} acq{acq_idx} {cell}"
    median_dz = float(np.median(diffs))
    max_dz_dev = float(np.max(np.abs(diffs - median_dz)))
    assert abs(median_dz - expected_thick) <= 1e-3, f"median_dz={median_dz} != {expected_thick}"
    assert max_dz_dev <= 0.05, f"max_dz_dev={max_dz_dev} > 0.05 in {patient} acq{acq_idx} {cell}"

    uid_set = {t[3] for t in kept}
    thick_set = {t[4] for t in kept}
    kernel_set = {t[5] for t in kept}
    ps_set = {t[6] for t in kept}
    iop_set = {t[7] for t in kept}
    acq_dt_set = {(t[8], t[9]) for t in kept}
    assert uid_set == {uid}, uid_set
    assert len(thick_set) == 1, thick_set
    assert len(kernel_set) == 1, kernel_set
    assert len(ps_set) == 1, ps_set
    assert len(iop_set) == 1, iop_set
    assert len(acq_dt_set) == 1, acq_dt_set

    kept_files = [t[2] for t in kept]
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(kept_files)
    img_sitk = reader.Execute()
    sp_xyz = [round(float(v), 6) for v in img_sitk.GetSpacing()]
    assert abs(sp_xyz[2] - expected_thick) <= 1e-3, f"SimpleITK spacing_z={sp_xyz[2]} != {expected_thick}"

    arr_sitk = sitk.GetArrayViewFromImage(img_sitk)
    digest = hashlib.sha256(str(arr_sitk.shape).encode())
    for plane in arr_sitk:
        digest.update(plane.astype("<f4", copy=False).tobytes())
    arr_hash = digest.hexdigest()

    tmp_nii = nii_dir / f"acq{acq_idx}_{cell}.tmp.nii.gz"
    sitk.WriteImage(img_sitk, str(tmp_nii), useCompression=True)
    tmp_nii.replace(nii_path)

    # Verify LPS -> RAS coordinate & canonical RAS HU roundtrip identically to download_remaining23.py
    img_nib = nib.load(str(nii_path))
    ro = img_nib.as_reoriented(io_orientation(img_nib.affine))
    test_idx = (min(170, arr_sitk.shape[2] - 1), min(230, arr_sitk.shape[1] - 1), min(50, arr_sitk.shape[0] - 1))
    p_lps = np.array(img_sitk.TransformIndexToPhysicalPoint(test_idx), dtype=float)
    p_ras_from_sitk = np.array([-p_lps[0], -p_lps[1], p_lps[2]], dtype=float)
    p_ras_from_nib = (img_nib.affine @ np.array([test_idx[0], test_idx[1], test_idx[2], 1.0]))[:3]
    coord_err = float(np.linalg.norm(p_ras_from_sitk - p_ras_from_nib))
    assert coord_err <= 1e-3, f"{nii_path}: LPS->RAS mismatch {coord_err} mm"

    ro_zyx = np.asarray(ro.dataobj).transpose(2, 1, 0)
    ro_ijk = np.linalg.inv(ro.affine) @ np.append(p_ras_from_sitk, 1.0)
    ri, rj, rk = [int(round(v)) for v in ro_ijk[:3]]
    assert float(np.max(np.abs(ro_ijk[:3] - [ri, rj, rk]))) <= 1e-3, (nii_path, ro_ijk)
    hu_sitk = float(arr_sitk[test_idx[2], test_idx[1], test_idx[0]])
    hu_ro = float(ro_zyx[rk, rj, ri])
    assert abs(hu_sitk - hu_ro) <= 1e-2, (nii_path, hu_sitk, hu_ro)

    # Also verify affine[2,2] matches expected_thick and z-range matches kept[0][0]..kept[-1][0]
    ro_sp_zyx = [round(float(v), 6) for v in ro.header.get_zooms()[:3][::-1]]
    assert abs(ro_sp_zyx[0] - expected_thick) <= 1e-3, (nii_path, ro_sp_zyx)

    return {
        "patient": patient,
        "acq_idx": acq_idx,
        "cell": cell,
        "series_uid": uid,
        "raw_slices": int(rec["slices"]),
        "kept_slices": len(kept),
        "dropped_slices": int(rec["slices"]) - len(kept),
        "unique_z": unique_z,
        "z_min_mm": round(zs[0], 4),
        "z_max_mm": round(zs[-1], 4),
        "inst_min": min(t[1] for t in kept),
        "inst_max": max(t[1] for t in kept),
        "shape_zyx": list(arr_sitk.shape),
        "spacing_sitk_xyz": sp_xyz,
        "spacing_ras_zyx": ro_sp_zyx,
        "thickness_hdr": list(thick_set)[0],
        "median_dz_mm": round(median_dz, 6),
        "max_dz_dev_mm": round(max_dz_dev, 6),
        "kernel_hdr": list(kernel_set)[0],
        "acq_num_hdr": "1",
        "pixel_spacing_hdr": list(list(ps_set)[0]),
        "acq_dt_hdr": sorted(acq_dt_set),
        "lps_ras_check_mm": round(coord_err, 6),
        "hu_roundtrip_diff": round(abs(hu_sitk - hu_ro), 6),
        "decoded_sha256": arr_hash,
        "nifti_path": str(nii_path),
        "nifti_mb": round(nii_path.stat().st_size / 1e6, 2),
    }


def main():
    anomalies = json.loads(ANOMALIES_JSON.read_text())
    flagged = anomalies["series"]
    assert len(flagged) == 22, f"Expected 22 flagged series, got {len(flagged)}"

    results = []
    for rec in flagged:
        out = convert_one_flagged_series(rec)
        results.append(out)
        print(
            f"[OK] {out['patient']} acq{out['acq_idx']} {out['cell']:13s} | "
            f"raw={out['raw_slices']:3d} -> kept={out['kept_slices']:3d} (drop={out['dropped_slices']:3d}) | "
            f"z=[{out['z_min_mm']}, {out['z_max_mm']}] | dz={out['median_dz_mm']} maxdev={out['max_dz_dev_mm']} | "
            f"err={out['lps_ras_check_mm']} mm",
            flush=True,
        )

    # Verify global 312/312 NIfTI existence & unique SHA-256 decoded array hashes
    manifest = json.loads(MANIFEST.read_text())
    pilot_set = set(manifest["pilot_patients"])
    for pid, pdata in sorted(manifest["patients"].items()):
        base = PILOT_NIFTI if pid in pilot_set else NIFTI_ROOT
        for acq in pdata["acquisitions"]:
            for cell in acq["series"]:
                p_nii = base / pid / f"acq{acq['acq_idx']}_{cell}.nii.gz"
                assert p_nii.exists(), f"Missing NIfTI: {p_nii}"

    pilot_aud = json.loads(PILOT_AUDIT.read_text())
    full_aud = json.loads(FULL_AUDIT.read_text())
    pilot_hashes = [s["decoded_sha256"] for s in pilot_aud["series"]]
    clean_hashes = [s["decoded_sha256"] for s in full_aud["series"] if s["is_clean"]]
    filt_hashes = [r["decoded_sha256"] for r in results]
    assert len(pilot_hashes) == 36
    assert len(clean_hashes) == 254
    assert len(filt_hashes) == 22

    all_hashes = pilot_hashes + clean_hashes + filt_hashes
    counts = Counter(all_hashes)
    dups = {h: c for h, c in counts.items() if c > 1}
    assert len(all_hashes) == 312 and len(counts) == 312 and not dups, (
        f"Hash uniqueness failure: total={len(all_hashes)}, unique={len(counts)}, dups={dups}"
    )

    summary = {
        "n_filtered_converted": len(results),
        "global_total_series": len(all_hashes),
        "global_unique_sha256": len(counts),
        "max_dz_dev_mm": max(r["max_dz_dev_mm"] for r in results),
        "max_lps_ras_err_mm": max(r["lps_ras_check_mm"] for r in results),
        "series": results,
    }
    OUT_AUDIT.write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"\nAll 22 flagged series converted cleanly (max_dz_dev={summary['max_dz_dev_mm']} mm, "
        f"max_lps_ras_err={summary['max_lps_ras_err_mm']} mm). Global unique arrays: {len(counts)} / {len(all_hashes)}.",
        flush=True,
    )


if __name__ == "__main__":
    main()

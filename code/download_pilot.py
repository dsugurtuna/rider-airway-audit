"""Download ONLY the 3 pilot RIDER Lung CT v3 patients (36 series) + Dataset291 weights,
perform full-stack DICOM verification, convert to NIfTI (.nii.gz), verify LPS->RAS affine
consistency between SimpleITK and nibabel, and hash decoded 3D arrays.
"""
import hashlib
import json
import os
import shutil
import sys
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

import nibabel as nib
from nibabel.orientations import io_orientation
import numpy as np
import pydicom
import SimpleITK as sitk

ROOT = Path("/Users/macmini/Downloads/rider-airway-audit")
MANIFEST = ROOT / "manifest_26patients.json"
DICOM_ROOT = ROOT / "data_pilot" / "dicom"
NIFTI_ROOT = ROOT / "data_pilot" / "nifti"
REPORT_PATH = ROOT / "data_pilot" / "pilot_download_audit.json"
TOTALSEG_HOME = Path("/Users/macmini/Downloads/shrink-measure/totalseg_home")


def download_series_zip(series_uid: str, zip_path: Path) -> None:
    url = f"https://services.cancerimagingarchive.net/nbia-api/services/v1/getImage?SeriesInstanceUID={series_uid}"
    tmp_path = zip_path.with_suffix(".zip.part")
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "rider-airway-audit/1.0"})
            with urllib.request.urlopen(req, timeout=180) as resp, open(tmp_path, "wb") as out:
                shutil.copyfileobj(resp, out, length=1024 * 1024)
            tmp_path.replace(zip_path)
            return
        except Exception as e:
            if tmp_path.exists():
                tmp_path.unlink()
            if attempt == 3:
                raise RuntimeError(f"Failed downloading {series_uid}: {e}") from e


def verify_and_convert_series(patient: str, acq_idx: int, cell_key: str, entry: dict) -> dict:
    uid = entry["series_uid"]
    dcm_dir = DICOM_ROOT / patient / f"acq{acq_idx}_{cell_key}"
    nii_dir = NIFTI_ROOT / patient
    nii_dir.mkdir(parents=True, exist_ok=True)
    nii_path = nii_dir / f"acq{acq_idx}_{cell_key}.nii.gz"

    if nii_path.exists() and dcm_dir.exists():
        # Still run verification over existing DICOMs if present
        pass
    else:
        dcm_dir.mkdir(parents=True, exist_ok=True)
        zip_path = dcm_dir.with_suffix(".zip")
        if not list(dcm_dir.glob("*.dcm")):
            print(f"Downloading {patient} acq{acq_idx} {cell_key} ({entry['images']} slices, {entry['size_bytes']/1e6:.1f} MB)...", flush=True)
            download_series_zip(uid, zip_path)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(dcm_dir)
            zip_path.unlink()

    # Full-stack DICOM header verification via GDCM ordering
    reader = sitk.ImageSeriesReader()
    gdcm_ids = tuple(reader.GetGDCMSeriesIDs(str(dcm_dir)) or ())
    if gdcm_ids != (uid,):
        raise RuntimeError(f"{dcm_dir}: expected SeriesUID {(uid,)}, got {gdcm_ids}")
    files = list(reader.GetGDCMSeriesFileNames(str(dcm_dir), uid))
    if len(files) != int(entry["images"]) or len(set(files)) != len(files):
        raise RuntimeError(f"{dcm_dir}: expected {entry['images']} unique slices, got {len(files)}")

    # Check every DICOM slice header in the stack
    headers = []
    z_positions = []
    iop_set = set()
    ps_set = set()
    thick_set = set()
    kernel_set = set()
    acq_dt_set = set()
    uid_set = set()
    for fp in files:
        ds = pydicom.dcmread(fp, stop_before_pixels=True)
        uid_set.add(str(ds.SeriesInstanceUID))
        thick_set.add(round(float(ds.SliceThickness), 4))
        kernel_set.add(str(getattr(ds, "ConvolutionKernel", "")).strip().upper())
        ps_set.add(tuple(round(float(v), 6) for v in ds.PixelSpacing))
        iop_set.add(tuple(round(float(v), 5) for v in ds.ImageOrientationPatient))
        acq_dt_set.add((str(getattr(ds, "AcquisitionDate", "")), str(getattr(ds, "AcquisitionTime", "")).split(".")[0][:6]))
        z_positions.append(float(ds.ImagePositionPatient[2]))
        headers.append(int(getattr(ds, "InstanceNumber", -1)))

    if len(uid_set) != 1 or len(thick_set) != 1 or len(kernel_set) != 1 or len(ps_set) != 1 or len(iop_set) != 1:
        raise RuntimeError(f"{dcm_dir}: inconsistent DICOM headers across stack: uid={uid_set} thick={thick_set} k={kernel_set} ps={ps_set} iop={iop_set}")

    diffs = np.diff(z_positions)
    median_dz = float(np.median(np.abs(diffs)))
    max_dz_dev = float(np.max(np.abs(np.abs(diffs) - median_dz)))
    if max_dz_dev > 0.05:
        raise RuntimeError(f"{dcm_dir}: non-uniform slice z-spacing! median_dz={median_dz}, max_dev={max_dz_dev}")

    # Decode volume with SimpleITK and hash decoded float32 array in GDCM order
    reader.SetFileNames(files)
    img_sitk = reader.Execute()
    arr_sitk = sitk.GetArrayViewFromImage(img_sitk)
    digest = hashlib.sha256(str(arr_sitk.shape).encode())
    for plane in arr_sitk:
        digest.update(plane.astype("<f4", copy=False).tobytes())
    arr_hash = digest.hexdigest()

    if not nii_path.exists():
        sitk.WriteImage(img_sitk, str(nii_path), useCompression=True)

    # Verify LPS -> RAS physical coordinate + intensity consistency between SimpleITK and nibabel canonical RAS
    img_nib = nib.load(str(nii_path))
    ro = img_nib.as_reoriented(io_orientation(img_nib.affine))
    test_idx = (min(170, arr_sitk.shape[2] - 1), min(230, arr_sitk.shape[1] - 1), min(50, arr_sitk.shape[0] - 1))
    p_lps = np.array(img_sitk.TransformIndexToPhysicalPoint(test_idx), dtype=float)
    p_ras_from_sitk = np.array([-p_lps[0], -p_lps[1], p_lps[2]], dtype=float)
    p_ras_from_nib = (img_nib.affine @ np.array([test_idx[0], test_idx[1], test_idx[2], 1.0]))[:3]
    coord_err = float(np.linalg.norm(p_ras_from_sitk - p_ras_from_nib))
    if coord_err > 1e-3:
        raise RuntimeError(f"{nii_path}: LPS->RAS affine mismatch {coord_err} mm")

    ro_zyx = np.asarray(ro.dataobj).transpose(2, 1, 0)
    ro_ijk = np.linalg.inv(ro.affine) @ np.append(p_ras_from_sitk, 1.0)
    ri, rj, rk = [int(round(v)) for v in ro_ijk[:3]]
    if float(np.max(np.abs(ro_ijk[:3] - [ri, rj, rk]))) > 1e-3:
        raise RuntimeError(f"{nii_path}: canonical RAS index roundtrip mismatch {ro_ijk}")
    hu_sitk = float(arr_sitk[test_idx[2], test_idx[1], test_idx[0]])
    hu_ro = float(ro_zyx[rk, rj, ri])
    if abs(hu_sitk - hu_ro) > 1e-2:
        raise RuntimeError(f"{nii_path}: canonical RAS HU mismatch {hu_sitk} vs {hu_ro}")

    return {
        "patient": patient,
        "acq_idx": acq_idx,
        "cell": cell_key,
        "series_uid": uid,
        "slices": len(files),
        "shape_zyx": list(arr_sitk.shape),
        "spacing_sitk_xyz": [round(float(v), 6) for v in img_sitk.GetSpacing()],
        "spacing_ras_zyx": [round(float(v), 6) for v in ro.header.get_zooms()[:3][::-1]],
        "thickness_hdr": list(thick_set)[0],
        "median_dz_mm": round(median_dz, 6),
        "max_dz_dev_mm": round(max_dz_dev, 6),
        "kernel_hdr": list(kernel_set)[0],
        "pixel_spacing_hdr": list(list(ps_set)[0]),
        "acq_dt_hdr": sorted(acq_dt_set),
        "lps_ras_check_mm": round(coord_err, 6),
        "decoded_sha256": arr_hash,
        "nifti_path": str(nii_path),
        "nifti_mb": round(nii_path.stat().st_size / 1e6, 2),
    }


def main():
    manifest = json.loads(MANIFEST.read_text())
    pilot_pids = manifest["pilot_patients"]
    assert len(pilot_pids) == 3, pilot_pids

    # 1. Download ONLY Dataset291 weights for 5 lung lobes
    os.environ["TOTALSEG_HOME_DIR"] = str(TOTALSEG_HOME)
    from totalsegmentator.libs import download_pretrained_weights
    w291 = TOTALSEG_HOME / "nnunet/results/Dataset291_TotalSegmentator_part1_organs_1559subj"
    if not w291.exists():
        print("Downloading Dataset291 weights (~250 MB)...", flush=True)
        download_pretrained_weights(291)
    assert w291.exists(), f"Dataset291 missing at {w291}"
    print("Dataset291 ready at", w291, flush=True)

    # 2. Download ONLY the 3 pilot patients (36 series)
    records = []
    hashes = Counter()
    for pid in pilot_pids:
        pdata = manifest["patients"][pid]
        for acq in pdata["acquisitions"]:
            acq_idx = acq["acq_idx"]
            for cell_key, entry in sorted(acq["series"].items()):
                rec = verify_and_convert_series(pid, acq_idx, cell_key, entry)
                records.append(rec)
                hashes[rec["decoded_sha256"]] += 1

    dups = {h: c for h, c in hashes.items() if c > 1}
    if dups:
        raise RuntimeError(f"Duplicate decoded 3D arrays found across series! {dups}")

    out = {
        "pilot_patients": pilot_pids,
        "n_series": len(records),
        "dataset291_path": str(w291),
        "series": records,
    }
    REPORT_PATH.write_text(json.dumps(out, indent=2))
    print(f"Verified {len(records)} pilot series with 0 duplicate arrays. Saved {REPORT_PATH}")


if __name__ == "__main__":
    main()

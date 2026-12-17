"""Download and full-stack audit the remaining 23 RIDER Lung CT v3 patients (276 series, 20.07 GiB).

Uses max_workers=2 with full zip integrity verification (ZipFile.testzip() + slice count)
inside a 6-attempt retry loop to avoid TCIA concurrent chunk-truncation glitches.
Logs DICOM-content anomalies (multi-AcquisitionNumber, multi-SliceThickness, z-gaps, duplicate z)
without aborting so the full 276-series cohort can be reviewed before reconstruction/exclusion rules.
Preserves data_pilot/ and results_pilot/ untouched.
"""
import hashlib
import json
import os
import shutil
import sys
import time
import urllib.request
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nibabel as nib
from nibabel.orientations import io_orientation
import numpy as np
import pydicom
import SimpleITK as sitk

ROOT = Path("/Users/macmini/Downloads/rider-airway-audit")
MANIFEST = ROOT / "manifest_26patients.json"
PILOT_AUDIT = ROOT / "data_pilot" / "pilot_download_audit.json"
DICOM_ROOT = ROOT / "data_full" / "dicom"
NIFTI_ROOT = ROOT / "data_full" / "nifti"
REPORT_PATH = ROOT / "data_full" / "download_audit_23patients.json"
ANOMALIES_PATH = ROOT / "data_full" / "dicom_anomalies_23patients.json"


def check_free_gib(min_gib: float = 25.0) -> float:
    free_gib = shutil.disk_usage(ROOT).free / (1024.0 ** 3)
    if free_gib < min_gib:
        raise RuntimeError(f"Low free disk space: {free_gib:.2f} GiB < {min_gib:.1f} GiB threshold!")
    return free_gib


def download_and_extract_verified(uid: str, dcm_dir: Path, expected_n: int) -> float:
    url = f"https://services.cancerimagingarchive.net/nbia-api/services/v1/getImage?SeriesInstanceUID={uid}"
    zip_path = dcm_dir.with_suffix(".zip")
    backoffs = [0, 3, 7, 15, 30, 60]
    t0 = time.time()
    last_err = None

    for attempt, delay in enumerate(backoffs, 1):
        if delay > 0:
            time.sleep(delay)
        if zip_path.exists():
            zip_path.unlink()
        if dcm_dir.exists():
            shutil.rmtree(dcm_dir)
        dcm_dir.mkdir(parents=True, exist_ok=True)
        tmp_zip = zip_path.with_suffix(".zip.part")
        if tmp_zip.exists():
            tmp_zip.unlink()

        try:
            req = urllib.request.Request(url, headers={"User-Agent": "rider-airway-audit/1.0"})
            with urllib.request.urlopen(req, timeout=240) as resp, open(tmp_zip, "wb") as out:
                shutil.copyfileobj(resp, out, length=1024 * 1024)
            tmp_zip.replace(zip_path)

            with zipfile.ZipFile(zip_path, "r") as zf:
                bad_member = zf.testzip()
                if bad_member is not None:
                    raise RuntimeError(f"Corrupt zip member {bad_member}")
                zf.extractall(dcm_dir)
            zip_path.unlink()

            n_dcm = len(list(dcm_dir.glob("*.dcm")))
            if n_dcm != expected_n:
                raise RuntimeError(f"Extracted {n_dcm} .dcm files != expected {expected_n}")
            return time.time() - t0
        except Exception as exc:
            last_err = exc
            print(f"[retry {attempt}/{len(backoffs)}] {dcm_dir.parent.name}/{dcm_dir.name}: {exc}", flush=True)
            if tmp_zip.exists():
                tmp_zip.unlink()
            if zip_path.exists():
                zip_path.unlink()
            if dcm_dir.exists():
                shutil.rmtree(dcm_dir)

    raise RuntimeError(f"Failed downloading/verifying {dcm_dir} ({uid}) after {len(backoffs)} attempts: {last_err}")


def build_subgroup_breakdown(headers_info: list) -> list:
    by_grp = defaultdict(list)
    for item in headers_info:
        by_grp[(item["acq_num"], item["thick"])].append(item)
    subgroups = []
    for (acq_num, thick), items in sorted(by_grp.items()):
        zs = sorted(it["z"] for it in items)
        dzs = np.round(np.diff(zs), 4).tolist()
        subgroups.append({
            "acq_num": acq_num,
            "thickness_mm": thick,
            "n_slices": len(items),
            "z_min": min(zs),
            "z_max": max(zs),
            "times": sorted({it["acq_time"] for it in items}),
            "unique_dz": sorted(set(dzs)),
            "inst_min": min(it["inst"] for it in items),
            "inst_max": max(it["inst"] for it in items),
        })
    return subgroups


def process_series(args) -> dict:
    patient, acq_idx, cell_key, entry = args
    uid = entry["series_uid"]
    expected_n = int(entry["images"])
    dcm_dir = DICOM_ROOT / patient / f"acq{acq_idx}_{cell_key}"
    nii_dir = NIFTI_ROOT / patient
    nii_dir.mkdir(parents=True, exist_ok=True)
    nii_path = nii_dir / f"acq{acq_idx}_{cell_key}.nii.gz"

    dcm_complete = dcm_dir.exists() and len(list(dcm_dir.glob("*.dcm"))) == expected_n
    if not dcm_complete:
        if nii_path.exists():
            nii_path.unlink()
        dl_s = download_and_extract_verified(uid, dcm_dir, expected_n)
    else:
        dl_s = 0.0

    # Full-stack DICOM header audit via GDCM ordering
    reader = sitk.ImageSeriesReader()
    gdcm_ids = tuple(reader.GetGDCMSeriesIDs(str(dcm_dir)) or ())
    if gdcm_ids != (uid,):
        raise RuntimeError(f"{dcm_dir}: expected SeriesUID {(uid,)}, got {gdcm_ids}")
    files = list(reader.GetGDCMSeriesFileNames(str(dcm_dir), uid))
    if len(files) != expected_n or len(set(files)) != len(files):
        raise RuntimeError(f"{dcm_dir}: expected {expected_n} unique GDCM slices, got {len(files)}")

    z_positions = []
    iop_set = set()
    ps_set = set()
    thick_set = set()
    kernel_set = set()
    acq_num_set = set()
    acq_dt_set = set()
    uid_set = set()
    headers_info = []
    for fp in files:
        ds = pydicom.dcmread(fp, stop_before_pixels=True)
        uid_set.add(str(ds.SeriesInstanceUID))
        thick = round(float(ds.SliceThickness), 4)
        thick_set.add(thick)
        kernel = str(getattr(ds, "ConvolutionKernel", "")).strip().upper()
        kernel_set.add(kernel)
        ps_set.add(tuple(round(float(v), 6) for v in ds.PixelSpacing))
        iop_set.add(tuple(round(float(v), 5) for v in ds.ImageOrientationPatient))
        acq_num = str(getattr(ds, "AcquisitionNumber", "")).strip()
        acq_num_set.add(acq_num)
        acq_d = str(getattr(ds, "AcquisitionDate", ""))
        acq_t = str(getattr(ds, "AcquisitionTime", "")).split(".")[0][:6]
        acq_dt_set.add((acq_d, acq_t))
        z_val = float(ds.ImagePositionPatient[2])
        z_positions.append(z_val)
        headers_info.append({
            "acq_num": acq_num,
            "thick": thick,
            "z": round(z_val, 4),
            "acq_time": acq_t,
            "inst": int(getattr(ds, "InstanceNumber", -1)),
        })

    diffs = np.diff(z_positions)
    median_dz = float(np.median(np.abs(diffs)))
    max_dz_dev = float(np.max(np.abs(np.abs(diffs) - median_dz)))
    unique_z = len({round(z, 4) for z in z_positions})

    reasons = []
    if len(uid_set) != 1:
        reasons.append(f"multi_uid:{sorted(uid_set)}")
    if len(thick_set) != 1:
        reasons.append(f"multi_thick:{sorted(thick_set)}")
    if len(kernel_set) != 1:
        reasons.append(f"multi_kernel:{sorted(kernel_set)}")
    if len(ps_set) != 1:
        reasons.append(f"multi_ps:{sorted(ps_set)}")
    if len(iop_set) != 1:
        reasons.append(f"multi_iop:{len(iop_set)}")
    if len(acq_num_set) != 1:
        reasons.append(f"multi_acq_num:{sorted(acq_num_set)}")
    if unique_z != len(files):
        reasons.append(f"duplicate_z:{unique_z}_vs_{len(files)}")
    if max_dz_dev > 0.05:
        reasons.append(f"nonuniform_dz:med={median_dz:.3f}_maxdev={max_dz_dev:.3f}")

    is_clean = len(reasons) == 0

    if not is_clean:
        if nii_path.exists():
            nii_path.unlink()
        return {
            "patient": patient,
            "acq_idx": acq_idx,
            "cell": cell_key,
            "series_uid": uid,
            "slices": len(files),
            "unique_z": unique_z,
            "thick_set": sorted(thick_set),
            "kernel_set": sorted(kernel_set),
            "acq_num_set": sorted(acq_num_set),
            "acq_dt_hdr": sorted(acq_dt_set),
            "pixel_spacing_set": [list(p) for p in sorted(ps_set)],
            "median_dz_mm": round(median_dz, 6),
            "max_dz_dev_mm": round(max_dz_dev, 6),
            "is_clean": False,
            "anomaly_reasons": reasons,
            "subgroups": build_subgroup_breakdown(headers_info),
            "decoded_sha256": None,
            "lps_ras_check_mm": None,
            "nifti_path": None,
            "nifti_mb": None,
            "dl_seconds": round(dl_s, 1),
        }

    # Clean series: decode volume with SimpleITK and hash decoded float32 array in GDCM order
    reader.SetFileNames(files)
    img_sitk = reader.Execute()
    arr_sitk = sitk.GetArrayViewFromImage(img_sitk)
    digest = hashlib.sha256(str(arr_sitk.shape).encode())
    for plane in arr_sitk:
        digest.update(plane.astype("<f4", copy=False).tobytes())
    arr_hash = digest.hexdigest()

    if not nii_path.exists():
        tmp_nii = nii_dir / f"acq{acq_idx}_{cell_key}.tmp.nii.gz"
        sitk.WriteImage(img_sitk, str(tmp_nii), useCompression=True)
        tmp_nii.replace(nii_path)

    # Verify LPS -> RAS physical coordinate & intensity consistency between SimpleITK and nibabel canonical RAS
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
        "unique_z": unique_z,
        "shape_zyx": list(arr_sitk.shape),
        "spacing_sitk_xyz": [round(float(v), 6) for v in img_sitk.GetSpacing()],
        "spacing_ras_zyx": [round(float(v), 6) for v in ro.header.get_zooms()[:3][::-1]],
        "thickness_hdr": list(thick_set)[0],
        "median_dz_mm": round(median_dz, 6),
        "max_dz_dev_mm": round(max_dz_dev, 6),
        "kernel_hdr": list(kernel_set)[0],
        "acq_num_hdr": list(acq_num_set)[0],
        "pixel_spacing_hdr": list(list(ps_set)[0]),
        "acq_dt_hdr": sorted(acq_dt_set),
        "is_clean": True,
        "anomaly_reasons": [],
        "lps_ras_check_mm": round(coord_err, 6),
        "decoded_sha256": arr_hash,
        "nifti_path": str(nii_path),
        "nifti_mb": round(nii_path.stat().st_size / 1e6, 2),
        "dl_seconds": round(dl_s, 1),
    }


def main():
    free0 = check_free_gib(25.0)
    print(f"Free disk before audit download: {free0:.2f} GiB", flush=True)

    manifest = json.loads(MANIFEST.read_text())
    pilot_set = set(manifest["pilot_patients"])
    rem_pids = sorted(pid for pid in manifest["patients"] if pid not in pilot_set)
    assert len(rem_pids) == 23, rem_pids

    pilot_audit = json.loads(PILOT_AUDIT.read_text())
    pilot_hashes = {s["decoded_sha256"] for s in pilot_audit["series"]}
    assert len(pilot_hashes) == 36

    DICOM_ROOT.mkdir(parents=True, exist_ok=True)
    NIFTI_ROOT.mkdir(parents=True, exist_ok=True)

    tasks_cached = []
    tasks_dl = []
    for pid in rem_pids:
        for acq in manifest["patients"][pid]["acquisitions"]:
            acq_idx = acq["acq_idx"]
            for cell_key, entry in sorted(acq["series"].items()):
                dcm = DICOM_ROOT / pid / f"acq{acq_idx}_{cell_key}"
                if dcm.exists() and len(list(dcm.glob("*.dcm"))) == int(entry["images"]):
                    tasks_cached.append((pid, acq_idx, cell_key, entry))
                else:
                    tasks_dl.append((pid, acq_idx, cell_key, entry))
    tasks = tasks_cached + tasks_dl
    assert len(tasks) == 276, len(tasks)
    print(f"Already-extracted DICOM series: {len(tasks_cached)}, Need download: {len(tasks_dl)}", flush=True)

    records = []
    t_start = time.time()
    ex = ThreadPoolExecutor(max_workers=2)
    try:
        futs = {ex.submit(process_series, t): t[:3] for t in tasks}
        for idx_done, fut in enumerate(as_completed(futs), 1):
            rec = fut.result()
            records.append(rec)
            if not rec["is_clean"]:
                print(
                    f"[{idx_done}/{len(tasks)}] ANOMALY {rec['patient']} acq{rec['acq_idx']} {rec['cell']}: "
                    f"{rec['anomaly_reasons']}",
                    flush=True,
                )
            elif rec["dl_seconds"] > 0 or idx_done % 25 == 0 or idx_done == len(tasks):
                free_now = check_free_gib(25.0)
                print(
                    f"[{idx_done}/{len(tasks)}] {rec['patient']} acq{rec['acq_idx']} {rec['cell']} "
                    f"(dl={rec['dl_seconds']}s, {rec['slices']} sl) | free={free_now:.1f} GiB | elapsed={(time.time()-t_start)/60:.1f}m",
                    flush=True,
                )
    except Exception:
        ex.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        ex.shutdown(wait=True)

    records.sort(key=lambda r: (r["patient"], r["acq_idx"], r["cell"]))
    clean_recs = [r for r in records if r["is_clean"]]
    anom_recs = [r for r in records if not r["is_clean"]]

    # Verify global SHA-256 uniqueness across all clean series + 36 pilot series
    new_hashes = Counter(r["decoded_sha256"] for r in clean_recs)
    dups_new = {h: c for h, c in new_hashes.items() if c > 1}
    overlap_pilot = set(new_hashes.keys()) & pilot_hashes
    assert not dups_new, f"Duplicate decoded arrays among clean series: {dups_new}"
    assert not overlap_pilot, f"Duplicate decoded arrays overlapping pilot: {overlap_pilot}"

    max_dz_clean = max((r["max_dz_dev_mm"] for r in clean_recs), default=0.0)
    max_err_clean = max((r["lps_ras_check_mm"] for r in clean_recs), default=0.0)
    free_end = check_free_gib(25.0)

    out = {
        "patients": rem_pids,
        "n_patients": len(rem_pids),
        "n_series_total": len(records),
        "n_clean": len(clean_recs),
        "n_anomalous": len(anom_recs),
        "anomalous_patients": sorted({r["patient"] for r in anom_recs}),
        "global_unique_hashes_clean_plus_pilot": len(pilot_hashes) + len(clean_recs),
        "max_dz_dev_mm_clean": max_dz_clean,
        "max_lps_ras_err_mm_clean": max_err_clean,
        "free_gib_after": round(free_end, 2),
        "series": records,
    }
    REPORT_PATH.write_text(json.dumps(out, indent=2) + "\n")
    ANOMALIES_PATH.write_text(json.dumps({
        "n_anomalous_series": len(anom_recs),
        "anomalous_patients": sorted({r["patient"] for r in anom_recs}),
        "series": anom_recs,
    }, indent=2) + "\n")

    print(f"\n=== DOWNLOAD & DICOM AUDIT SUMMARY (free={free_end:.1f} GiB) ===", flush=True)
    print(f"Total series: {len(records)} | Clean: {len(clean_recs)} | Anomalous: {len(anom_recs)} across {len(out['anomalous_patients'])} patients", flush=True)
    for pid in out["anomalous_patients"]:
        p_anoms = [r for r in anom_recs if r["patient"] == pid]
        print(f"  Patient {pid} ({len(p_anoms)} anomalous series):", flush=True)
        for r in p_anoms:
            print(f"    acq{r['acq_idx']} {r['cell']}: {r['anomaly_reasons']} | subgroups={r['subgroups']}", flush=True)


if __name__ == "__main__":
    main()

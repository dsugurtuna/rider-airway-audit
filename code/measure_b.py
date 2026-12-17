"""Measurement B: Same-day repeat scan (Acq1 1.25 LUNG vs Acq2 1.25 LUNG) stability.

Includes:
1. Lung volume stratification via Dataset291 (delta_V_lung <= 15% primary B_temiz vs > 15% B_nefes) + delta_FOV.
2. Alignment-free repeat totals (centerline length, generation counts, lumen volume, RC, RC%).
3. Intensity-only 3D registration (Euler3D -> Affine -> BSpline, Mattes MI on CT HU [-1000, +200] ONLY), both directions.
4. Dual-zone registration gate:
   - Central airways (diam >= 4.0 mm): median <= 1.5 mm, p90 <= 3.0 mm
   - Peripheral vessels (arteries + veins in <= 20 mm pleural shell): MNN bifurcation median <= 1.0 mm, p90 <= 2.5 mm
     (plus nearest-centerline distance logged alongside with density-bias note).
5. Two-way branch overlap in diameter bins, per-lobe breakdown (5 lobes), and chance baselines (15 mm shift + carina-aligned cross-patient).
"""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

import tree_world
import measure_a

ROOT = Path("/Users/macmini/Downloads/rider-airway-audit")
MANIFEST = ROOT / "manifest_26patients.json"
NIFTI_ROOT = ROOT / "data_pilot" / "nifti"
PRED117_ROOT = ROOT / "data_pilot" / "pred_117"
PRED291_ROOT = ROOT / "data_pilot" / "pred_291"
OUT_DIR = ROOT / "results_pilot" / "measure_b"

LOBE_NAMES = {
    10: "LUL",
    11: "LLL",
    12: "RUL",
    13: "RML",
    14: "RLL",
}

B_DIAM_BINS = [
    ("<1.5", 0.0, 1.5),
    ("1.5-2.0", 1.5, 2.0),
    ("2.0-3.0", 2.0, 3.0),
    ("3.0-5.0", 3.0, 5.0),
    (">=5.0", 5.0, 1e9),
    ("<2.0_all", 0.0, 2.0),
    ("<2.5_all", 0.0, 2.5),
    ("all_intra", 0.0, 1e9),
]


def _dilate_mm(mask_u8: sitk.Image, radius_mm: float) -> sitk.Image:
    """Physical-unit 3D binary dilation via exact Maurer distance map."""
    dmap = sitk.SignedMaurerDistanceMap(mask_u8, insideIsPositive=False, squaredDistance=False, useImageSpacing=True)
    return sitk.Cast(dmap <= radius_mm, sitk.sitkUInt8)


def _lung_centroid_lps(mask_u8: sitk.Image) -> tuple[float, float, float]:
    """Compute physical LPS centroid of binary lung mask."""
    ls = sitk.LabelShapeStatisticsImageFilter()
    ls.Execute(mask_u8)
    return ls.GetCentroid(1)


def register_ct_intensity(fixed_path: Path, moving_path: Path, fixed_seg291_path: Path, moving_seg291_path: Path):
    """Lung-ROI CT-intensity-only Euler3D -> Affine -> DiffeomorphicDemons registration ([-1000, +200] HU).

    Dataset291 total lung union (labels 10..14) provides coarse lung centroid init and lung-cavity ROI masking
    (excluding rigid ribs/chest wall/table). Zero Dataset117 airway/vessel masks touch registration.
    Returns (comp_final, aff0, disp_field_f32, info) mapping fixed LPS -> moving LPS.
    """
    fixed_ct = sitk.Clamp(sitk.ReadImage(str(fixed_path), sitk.sitkFloat32), sitk.sitkFloat32, -1000.0, 200.0)
    moving_ct = sitk.Clamp(sitk.ReadImage(str(moving_path), sitk.sitkFloat32), sitk.sitkFloat32, -1000.0, 200.0)
    f291_raw = sitk.ReadImage(str(fixed_seg291_path))
    m291_raw = sitk.ReadImage(str(moving_seg291_path))
    f291 = sitk.Resample(f291_raw, fixed_ct, sitk.Transform(), sitk.sitkNearestNeighbor, 0, f291_raw.GetPixelID())
    m291 = sitk.Resample(m291_raw, moving_ct, sitk.Transform(), sitk.sitkNearestNeighbor, 0, m291_raw.GetPixelID())

    fixed_lung = sitk.Cast((f291 >= 10) & (f291 <= 14), sitk.sitkUInt8)
    moving_lung = sitk.Cast((m291 >= 10) & (m291 <= 14), sitk.sitkUInt8)
    assert int(sitk.GetArrayViewFromImage(fixed_lung).sum()) == int(
        sitk.GetArrayViewFromImage((f291_raw >= 10) & (f291_raw <= 14)).sum()
    )
    assert int(sitk.GetArrayViewFromImage(moving_lung).sum()) == int(
        sitk.GetArrayViewFromImage((m291_raw >= 10) & (m291_raw <= 14)).sum()
    )

    fixed_mask_15 = _dilate_mm(fixed_lung, 15.0)
    c_fix = _lung_centroid_lps(fixed_lung)
    c_mov = _lung_centroid_lps(moving_lung)

    tx0 = sitk.Euler3DTransform()
    tx0.SetCenter(c_fix)
    tx0.SetTranslation(tuple(np.array(c_mov) - np.array(c_fix)))

    # Stage 1: Euler3D rigid (normalized correlation inside 15 mm dilated lung ROI)
    r1 = sitk.ImageRegistrationMethod()
    r1.SetMetricAsCorrelation()
    r1.SetMetricSamplingStrategy(r1.RANDOM)
    r1.SetMetricSamplingPercentage(0.05, 42)
    r1.SetMetricFixedMask(fixed_mask_15)
    r1.SetInterpolator(sitk.sitkLinear)
    r1.SetShrinkFactorsPerLevel([4, 2])
    r1.SetSmoothingSigmasPerLevel([2.0, 1.0])
    r1.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    r1.SetInitialTransform(tx0, inPlace=True)
    r1.SetOptimizerAsRegularStepGradientDescent(learningRate=1.0, minStep=1e-4, numberOfIterations=150)
    r1.SetOptimizerScalesFromPhysicalShift()
    r1.Execute(fixed_ct, moving_ct)

    # Stage 2: Affine initialized from Euler3D
    aff0 = sitk.AffineTransform(3)
    aff0.SetCenter(tx0.GetCenter())
    aff0.SetMatrix(tx0.GetMatrix())
    aff0.SetTranslation(tx0.GetTranslation())

    r2 = sitk.ImageRegistrationMethod()
    r2.SetMetricAsCorrelation()
    r2.SetMetricSamplingStrategy(r2.RANDOM)
    r2.SetMetricSamplingPercentage(0.05, 43)
    r2.SetMetricFixedMask(fixed_mask_15)
    r2.SetInterpolator(sitk.sitkLinear)
    r2.SetShrinkFactorsPerLevel([4, 2])
    r2.SetSmoothingSigmasPerLevel([2.0, 1.0])
    r2.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    r2.SetInitialTransform(aff0, inPlace=True)
    r2.SetOptimizerAsRegularStepGradientDescent(learningRate=0.5, minStep=1e-4, numberOfIterations=150)
    r2.SetOptimizerScalesFromPhysicalShift()
    r2.Execute(fixed_ct, moving_ct)

    # Stage 3: CT-ROI multi-resolution DiffeomorphicDemons (6 mm dilated lung ROI, outside = +50 HU)
    moving_aff = sitk.Resample(moving_ct, fixed_ct, aff0, sitk.sitkLinear, 50.0, sitk.sitkFloat32)
    moving_lung_aff = sitk.Resample(moving_lung, fixed_ct, aff0, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    roi = sitk.Cast((_dilate_mm(fixed_lung, 6.0) > 0) | (_dilate_mm(moving_lung_aff, 6.0) > 0), sitk.sitkUInt8)

    fixed_roi = sitk.Mask(fixed_ct, roi, outsideValue=50.0, maskingValue=0)
    moving_roi = sitk.Mask(moving_aff, roi, outsideValue=50.0, maskingValue=0)

    disp_field = None
    for shrink, sigma_smooth, n_iter in [((4, 4, 2), 2.0, 60), ((2, 2, 1), 1.0, 40), ((1, 1, 1), 0.0, 20)]:
        if shrink != (1, 1, 1):
            f_lvl = sitk.Shrink(sitk.SmoothingRecursiveGaussian(fixed_roi, sigma_smooth), shrink)
            m_lvl = sitk.Shrink(sitk.SmoothingRecursiveGaussian(moving_roi, sigma_smooth), shrink)
        else:
            f_lvl = fixed_roi
            m_lvl = moving_roi

        demons = sitk.DiffeomorphicDemonsRegistrationFilter()
        demons.SetNumberOfIterations(n_iter)
        demons.SetStandardDeviations(1.5)
        demons.SetSmoothUpdateField(True)
        demons.SetUpdateFieldStandardDeviations(1.0)
        demons.SetMaximumRMSError(0.001)
        if disp_field is None:
            disp_field = demons.Execute(f_lvl, m_lvl)
        else:
            init_disp = sitk.Resample(disp_field, f_lvl, sitk.Transform(), sitk.sitkLinear, 0.0, disp_field.GetPixelID())
            disp_field = demons.Execute(f_lvl, m_lvl, init_disp)

    disp_f32 = sitk.Cast(disp_field, sitk.sitkVectorFloat32)
    disp_tx = sitk.DisplacementFieldTransform(sitk.Cast(disp_f32, sitk.sitkVectorFloat64))
    comp_final = sitk.CompositeTransform([aff0, disp_tx])

    # Verify exact evaluation order aff0(disp_tx(p))
    for off in ([0, 0, 0], [30, -25, 40], [-40, 20, -35]):
        pt = tuple(float(c_fix[k] + off[k]) for k in range(3))
        p_comp = np.array(comp_final.TransformPoint(pt))
        p_seq = np.array(aff0.TransformPoint(disp_tx.TransformPoint(pt)))
        assert np.allclose(p_comp, p_seq, atol=1e-4), (p_comp, p_seq)

    return comp_final, aff0, disp_f32, {"method": "lungroi_aff_demons", "demons_levels": "4-2-1"}


def reg_bundle_paths(tx_dir: Path, pid: str, direction: str):
    return tx_dir / f"{pid}_tx{direction}_aff.tfm", tx_dir / f"{pid}_tx{direction}_disp.nii.gz"


def has_reg_bundle(tx_dir: Path, pid: str, direction: str) -> bool:
    p_aff, p_disp = reg_bundle_paths(tx_dir, pid, direction)
    return p_aff.exists() and p_disp.exists()


def save_reg_bundle(aff0, disp_f32, tx_dir: Path, pid: str, direction: str) -> None:
    p_aff, p_disp = reg_bundle_paths(tx_dir, pid, direction)
    tmp_aff = tx_dir / f"{pid}_tx{direction}_aff.tmp.tfm"
    tmp_disp = tx_dir / f"{pid}_tx{direction}_disp.tmp.nii.gz"
    sitk.WriteTransform(aff0, str(tmp_aff))
    tmp_aff.replace(p_aff)
    sitk.WriteImage(disp_f32, str(tmp_disp), useCompression=True)
    tmp_disp.replace(p_disp)


def load_reg_bundle(tx_dir: Path, pid: str, direction: str):
    p_aff, p_disp = reg_bundle_paths(tx_dir, pid, direction)
    aff = sitk.ReadTransform(str(p_aff))
    disp64 = sitk.Cast(sitk.ReadImage(str(p_disp)), sitk.sitkVectorFloat64)
    return sitk.CompositeTransform([aff, sitk.DisplacementFieldTransform(disp64)])


def map_ras_points(pts_ras: np.ndarray, tx_fixed_to_moving) -> np.ndarray:
    if len(pts_ras) == 0:
        return pts_ras.copy()
    flip = np.array([-1.0, -1.0, 1.0], dtype=float)
    pts_lps = pts_ras.astype(float) * flip[None, :]
    mapped = np.array(
        [tx_fixed_to_moving.TransformPoint((float(p[0]), float(p[1]), float(p[2]))) for p in pts_lps],
        dtype=np.float32,
    )
    return mapped * flip.astype(np.float32)[None, :]


def map_branches(branches, tx):
    out = []
    for b in branches:
        nb = dict(b)
        nb["pts_ras"] = map_ras_points(b["pts_ras"], tx)
        out.append(nb)
    return out


def assign_lobes(branches, seg291_zyx, sp_zyx, affine_ras):
    """Assign each branch its dominant lung lobe ID (10..14) using nearest lobe voxel within 10 mm."""
    lobe_mask = (seg291_zyx >= 10) & (seg291_zyx <= 14)
    if not np.any(lobe_mask):
        for b in branches:
            b["lobe"] = 0
        return
    dist, nearest_idx = ndi.distance_transform_edt(~lobe_mask, sampling=sp_zyx, return_indices=True)
    inv_aff = np.linalg.inv(affine_ras)
    nz, ny, nx = seg291_zyx.shape
    for b in branches:
        pts = b["pts_ras"]
        ijk = (inv_aff @ np.column_stack([pts, np.ones(len(pts))]).T).T[:, :3]
        ix = np.clip(np.round(ijk[:, 0]).astype(int), 0, nx - 1)
        iy = np.clip(np.round(ijk[:, 1]).astype(int), 0, ny - 1)
        iz = np.clip(np.round(ijk[:, 2]).astype(int), 0, nz - 1)
        d = dist[iz, iy, ix]
        valid = d <= 10.0
        if not np.any(valid):
            b["lobe"] = 0
            continue
        izv, iyv, ixv = iz[valid], iy[valid], ix[valid]
        ni = nearest_idx[:, izv, iyv, ixv]
        vals = seg291_zyx[ni[0], ni[1], ni[2]]
        vals = vals[(vals >= 10) & (vals <= 14)]
        if len(vals) == 0:
            b["lobe"] = 0
        else:
            u, c = np.unique(vals, return_counts=True)
            b["lobe"] = int(u[np.argmax(c)])


def mutual_nn_distances(pts_a: np.ndarray, pts_b: np.ndarray, max_mm: float = 15.0):
    if len(pts_a) == 0 or len(pts_b) == 0:
        return np.array([], dtype=float), 0
    ta, tb = cKDTree(pts_a), cKDTree(pts_b)
    da, ia = tb.query(pts_a)
    db, ib = ta.query(pts_b)
    mnn_d = []
    for i, (d, j) in enumerate(zip(da, ia)):
        if ib[j] == i and d <= max_mm:
            mnn_d.append(float(d))
    return np.array(mnn_d, dtype=float), len(mnn_d)


def nearest_distances(pts_a: np.ndarray, pts_b: np.ndarray):
    if len(pts_a) == 0 or len(pts_b) == 0:
        return np.array([], dtype=float)
    d, _ = cKDTree(pts_b).query(pts_a)
    return np.asarray(d, dtype=float)


def eval_overlap_bins(src_branches_mapped, dst_branches, tol_mm=1.5):
    if not dst_branches:
        pts_dst = np.zeros((0, 3), dtype=np.float32)
    else:
        pts_dst = np.vstack([b["pts_ras"] for b in dst_branches])
    intra = [b for b in src_branches_mapped if b["gen"] >= 2 and b["length_mm"] >= 3.0]
    fracs = tree_world.branch_hit_rate(intra, pts_dst, tol_mm=tol_mm)
    res = {}
    for bname, lo, hi in B_DIAM_BINS:
        hits = [f >= 0.5 for b, f in zip(intra, fracs) if lo <= b["diam_mm"] < hi]
        res[f"bin_{bname}_n"] = len(hits)
        res[f"bin_{bname}_rate"] = float(np.mean(hits)) if hits else float("nan")
    # Per lobe for < 2.0 mm and all intrapulmonary
    for lid, lname in LOBE_NAMES.items():
        hits_lt2 = [f >= 0.5 for b, f in zip(intra, fracs) if b.get("lobe") == lid and b["diam_mm"] < 2.0]
        hits_all = [f >= 0.5 for b, f in zip(intra, fracs) if b.get("lobe") == lid]
        res[f"lobe_{lname}_lt2_n"] = len(hits_lt2)
        res[f"lobe_{lname}_lt2_rate"] = float(np.mean(hits_lt2)) if hits_lt2 else float("nan")
        res[f"lobe_{lname}_all_n"] = len(hits_all)
        res[f"lobe_{lname}_all_rate"] = float(np.mean(hits_all)) if hits_all else float("nan")
    return res


def main(patient_ids=None, out_dir=None):
    out_dir = Path(out_dir) if out_dir is not None else OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    tx_dir = OUT_DIR / "transforms"
    tx_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(MANIFEST.read_text())
    if patient_ids is None:
        patient_ids = manifest["pilot_patients"]

    cached = {}
    totals_rows = []
    reg_gate_rows = []
    overlap_rows = []

    for pid in patient_ids:
        pdata = manifest["patients"][pid]
        ct_paths = {acq: NIFTI_ROOT / pid / f"acq{acq}_1.25_LUNG.nii.gz" for acq in (1, 2)}
        fov1 = float(pdata["acquisitions"][0]["series"]["1.25_LUNG"]["diameter_mm"])
        fov2 = float(pdata["acquisitions"][1]["series"]["1.25_LUNG"]["diameter_mm"])
        delta_fov_pct = abs(fov2 - fov1) / (0.5 * (fov1 + fov2)) * 100.0

        data = {}
        for acq in (1, 2):
            seg117, sp, aff = tree_world.load_ras_zyx(PRED117_ROOT / pid / f"acq{acq}_1.25_LUNG_seg117.nii.gz")
            seg291, sp291, aff291 = tree_world.load_ras_zyx(PRED291_ROOT / pid / f"acq{acq}_1.25_LUNG_seg291.nii.gz")
            assert seg117.shape == seg291.shape and np.allclose(sp, sp291, atol=1e-3)
            box_min, box_max = tree_world.physical_box_from_shape(seg117.shape, aff)

            lung_mask = (seg291 >= 10) & (seg291 <= 14)
            vox_ml = float(np.prod(sp)) / 1000.0
            lung_vol_l = float(lung_mask.sum()) * vox_ml / 1000.0

            lumen = (seg117 == 1).astype(np.uint8)
            br, meta = tree_world.analyse_airway_tree_world(lumen, sp, aff)
            assign_lobes(br, seg291, sp, aff)
            art_skel, art_bif = tree_world.extract_peripheral_vessel_bifurcations(
                seg117 == 3, lung_mask, sp, aff, shell_mm=20.0
            )
            vein_skel, vein_bif = tree_world.extract_peripheral_vessel_bifurcations(
                seg117 == 4, lung_mask, sp, aff, shell_mm=20.0
            )
            data[acq] = {
                "branches": br, "meta": meta, "lung_vol_l": lung_vol_l,
                "art_skel": art_skel, "art_bif": art_bif,
                "vein_skel": vein_skel, "vein_bif": vein_bif,
                "raw_lumen_ml": float(lumen.sum()) * vox_ml,
                "z_min": float(box_min[2]), "z_max": float(box_max[2]),
            }

        v1, v2 = data[1]["lung_vol_l"], data[2]["lung_vol_l"]
        delta_v_lung_pct = abs(v2 - v1) / (0.5 * (v1 + v2)) * 100.0
        stratum = "B_temiz" if delta_v_lung_pct <= 15.0 else "B_nefes"

        # Alignment-free totals
        m1 = measure_a.summarize_tree_metrics(data[1]["branches"], data[1]["meta"], 0, np.ones(3))
        m2 = measure_a.summarize_tree_metrics(data[2]["branches"], data[2]["meta"], 0, np.ones(3))
        totals_rows.append({
            "patient": pid, "stratum": stratum,
            "dt_s": pdata["dt_seconds"],
            "lung_vol1_L": round(v1, 4), "lung_vol2_L": round(v2, 4),
            "delta_v_lung_pct": round(delta_v_lung_pct, 2),
            "fov1_mm": fov1, "fov2_mm": fov2,
            "delta_fov_pct": round(delta_fov_pct, 2),
            "intra_len1_mm": round(m1["intra_len_mm"], 2),
            "intra_len2_mm": round(m2["intra_len_mm"], 2),
            "intra_len_diff_pct": round((m2["intra_len_mm"] - m1["intra_len_mm"]) / (0.5 * (m1["intra_len_mm"] + m2["intra_len_mm"])) * 100.0, 2),
            "central_len1_mm": round(m1["central_len_mm"], 2),
            "central_len2_mm": round(m2["central_len_mm"], 2),
            "lumen1_ml": round(data[1]["raw_lumen_ml"], 3),
            "lumen2_ml": round(data[2]["raw_lumen_ml"], 3),
            "n_intra1": m1["n_intra"], "n_intra2": m2["n_intra"],
            "n_gen2_1": m1["n_gen2"], "n_gen2_2": m2["n_gen2"],
            "n_gen3_1": m1["n_gen3"], "n_gen3_2": m2["n_gen3"],
            "n_gen4_1": m1["n_gen4"], "n_gen4_2": m2["n_gen4"],
            "n_gen5_1": m1["n_gen5"], "n_gen5_2": m2["n_gen5"],
            "n_gen6p_1": m1["n_gen6plus"], "n_gen6p_2": m2["n_gen6plus"],
        })

        # Intensity-only registrations in both directions (cached affine + compressed float32 disp bundles)
        t0 = time.time()
        seg291_paths = {acq: PRED291_ROOT / pid / f"acq{acq}_1.25_LUNG_seg291.nii.gz" for acq in (1, 2)}
        if has_reg_bundle(tx_dir, pid, "1to2"):
            tx12 = load_reg_bundle(tx_dir, pid, "1to2")
        else:
            tx12, aff12, disp12, _ = register_ct_intensity(ct_paths[1], ct_paths[2], seg291_paths[1], seg291_paths[2])
            save_reg_bundle(aff12, disp12, tx_dir, pid, "1to2")
        if has_reg_bundle(tx_dir, pid, "2to1"):
            tx21 = load_reg_bundle(tx_dir, pid, "2to1")
        else:
            tx21, aff21, disp21, _ = register_ct_intensity(ct_paths[2], ct_paths[1], seg291_paths[2], seg291_paths[1])
            save_reg_bundle(aff21, disp21, tx_dir, pid, "2to1")
        reg_dt = time.time() - t0
        print(f"Registered {pid} (both dirs) in {reg_dt:.1f}s | dV_lung={delta_v_lung_pct:.1f}% dFOV={delta_fov_pct:.1f}%", flush=True)

        # Dual-zone registration gate (both directions pooled)
        # 1) Central airway gate (diam >= 4.0 mm source vs diam >= 3.0 mm target)
        c1_pts = np.vstack([b["pts_ras"] for b in data[1]["branches"] if b["diam_mm"] >= 4.0])
        c2_pts = np.vstack([b["pts_ras"] for b in data[2]["branches"] if b["diam_mm"] >= 4.0])
        t1_pts = np.vstack([b["pts_ras"] for b in data[1]["branches"] if b["diam_mm"] >= 3.0])
        t2_pts = np.vstack([b["pts_ras"] for b in data[2]["branches"] if b["diam_mm"] >= 3.0])
        c1_m = map_ras_points(c1_pts, tx12)
        c2_m = map_ras_points(c2_pts, tx21)
        d_cen12 = nearest_distances(c1_m, t2_pts)
        d_cen21 = nearest_distances(c2_m, t1_pts)
        d_cen = np.concatenate([d_cen12, d_cen21])

        # Central airway gate restricted to target scan physical z-range [z_min + 2.0, z_max - 2.0]
        c1_m_ov = c1_m[(c1_m[:, 2] >= data[2]["z_min"] + 2.0) & (c1_m[:, 2] <= data[2]["z_max"] - 2.0)]
        c2_m_ov = c2_m[(c2_m[:, 2] >= data[1]["z_min"] + 2.0) & (c2_m[:, 2] <= data[1]["z_max"] - 2.0)]
        d_cen_zov = np.concatenate([
            nearest_distances(c1_m_ov, t2_pts),
            nearest_distances(c2_m_ov, t1_pts),
        ])
        cen_zov_med = float(np.median(d_cen_zov)) if len(d_cen_zov) else float("nan")
        cen_zov_p90 = float(np.percentile(d_cen_zov, 90)) if len(d_cen_zov) else float("nan")

        # 2) Peripheral vessel bifurcation gate (arteries & veins separately, then pooled)
        art1_m = map_ras_points(data[1]["art_bif"], tx12)
        art2_m = map_ras_points(data[2]["art_bif"], tx21)
        d_art_mnn12, n_art12 = mutual_nn_distances(art1_m, data[2]["art_bif"])
        d_art_mnn21, n_art21 = mutual_nn_distances(art2_m, data[1]["art_bif"])
        d_art_mnn = np.concatenate([d_art_mnn12, d_art_mnn21])
        d_art_skel = np.concatenate([
            nearest_distances(map_ras_points(data[1]["art_skel"], tx12), data[2]["art_skel"]),
            nearest_distances(map_ras_points(data[2]["art_skel"], tx21), data[1]["art_skel"]),
        ])

        vein1_m = map_ras_points(data[1]["vein_bif"], tx12)
        vein2_m = map_ras_points(data[2]["vein_bif"], tx21)
        d_vein_mnn12, n_vein12 = mutual_nn_distances(vein1_m, data[2]["vein_bif"])
        d_vein_mnn21, n_vein21 = mutual_nn_distances(vein2_m, data[1]["vein_bif"])
        d_vein_mnn = np.concatenate([d_vein_mnn12, d_vein_mnn21])
        d_vein_skel = np.concatenate([
            nearest_distances(map_ras_points(data[1]["vein_skel"], tx12), data[2]["vein_skel"]),
            nearest_distances(map_ras_points(data[2]["vein_skel"], tx21), data[1]["vein_skel"]),
        ])

        d_periph_mnn = np.concatenate([d_art_mnn, d_vein_mnn])
        cen_med, cen_p90 = float(np.median(d_cen)), float(np.percentile(d_cen, 90))
        per_med = float(np.median(d_periph_mnn)) if len(d_periph_mnn) else float("nan")
        per_p90 = float(np.percentile(d_periph_mnn, 90)) if len(d_periph_mnn) else float("nan")
        gate_cen_ok = (cen_med <= 1.5) and (cen_p90 <= 3.0)
        gate_per_ok = (per_med <= 1.0) and (per_p90 <= 2.5)

        art_mnn_n_avg = 0.5 * (n_art12 + n_art21)
        vein_mnn_n_avg = 0.5 * (n_vein12 + n_vein21)
        art_bif_avg = 0.5 * (len(data[1]["art_bif"]) + len(data[2]["art_bif"]))
        vein_bif_avg = 0.5 * (len(data[1]["vein_bif"]) + len(data[2]["vein_bif"]))

        reg_gate_rows.append({
            "patient": pid, "stratum": stratum,
            "delta_v_lung_pct": round(delta_v_lung_pct, 2),
            "delta_fov_pct": round(delta_fov_pct, 2),
            "cen_med_mm": round(cen_med, 3), "cen_p90_mm": round(cen_p90, 3),
            "cen_zov_med_mm": round(cen_zov_med, 3), "cen_zov_p90_mm": round(cen_zov_p90, 3),
            "gate_cen_ok": gate_cen_ok,
            "art_bif_n1": len(data[1]["art_bif"]), "art_bif_n2": len(data[2]["art_bif"]),
            "art_mnn_n": round(art_mnn_n_avg, 1),
            "art_mnn_match_rate": round(art_mnn_n_avg / art_bif_avg, 4) if art_bif_avg > 0 else float("nan"),
            "art_mnn_med_mm": round(float(np.median(d_art_mnn)), 3) if len(d_art_mnn) else float("nan"),
            "art_mnn_p90_mm": round(float(np.percentile(d_art_mnn, 90)), 3) if len(d_art_mnn) else float("nan"),
            "art_skel_med_mm": round(float(np.median(d_art_skel)), 3) if len(d_art_skel) else float("nan"),
            "art_skel_p90_mm": round(float(np.percentile(d_art_skel, 90)), 3) if len(d_art_skel) else float("nan"),
            "vein_bif_n1": len(data[1]["vein_bif"]), "vein_bif_n2": len(data[2]["vein_bif"]),
            "vein_mnn_n": round(vein_mnn_n_avg, 1),
            "vein_mnn_match_rate": round(vein_mnn_n_avg / vein_bif_avg, 4) if vein_bif_avg > 0 else float("nan"),
            "vein_mnn_med_mm": round(float(np.median(d_vein_mnn)), 3) if len(d_vein_mnn) else float("nan"),
            "vein_mnn_p90_mm": round(float(np.percentile(d_vein_mnn, 90)), 3) if len(d_vein_mnn) else float("nan"),
            "vein_skel_med_mm": round(float(np.median(d_vein_skel)), 3) if len(d_vein_skel) else float("nan"),
            "vein_skel_p90_mm": round(float(np.percentile(d_vein_skel, 90)), 3) if len(d_vein_skel) else float("nan"),
            "periph_mnn_med_mm": round(per_med, 3), "periph_mnn_p90_mm": round(per_p90, 3), "gate_per_ok": gate_per_ok,
            "both_gates_ok": gate_cen_ok and gate_per_ok,
        })

        # Two-way branch overlap
        b1_mapped = map_branches(data[1]["branches"], tx12)
        b2_mapped = map_branches(data[2]["branches"], tx21)
        ov12 = eval_overlap_bins(b1_mapped, data[2]["branches"], tol_mm=1.5)
        ov21 = eval_overlap_bins(b2_mapped, data[1]["branches"], tol_mm=1.5)

        # Own-tree 15 mm shift chance baseline (6 axis shifts)
        shifts = np.array([[15,0,0], [-15,0,0], [0,15,0], [0,-15,0], [0,0,15], [0,0,-15]], dtype=np.float32)
        shift_vals = []
        for sh in shifts:
            b1_sh = [{**b, "pts_ras": b["pts_ras"] + sh[None, :]} for b in b1_mapped]
            b2_sh = [{**b, "pts_ras": b["pts_ras"] + sh[None, :]} for b in b2_mapped]
            s12 = eval_overlap_bins(b1_sh, data[2]["branches"], tol_mm=1.5)["bin_<2.0_all_rate"]
            s21 = eval_overlap_bins(b2_sh, data[1]["branches"], tol_mm=1.5)["bin_<2.0_all_rate"]
            if np.isfinite(s12) and np.isfinite(s21):
                shift_vals.append(0.5 * (s12 + s21))
        chance_shift15 = float(np.mean(shift_vals)) if shift_vals else float("nan")

        row = {
            "patient": pid, "stratum": stratum,
            "delta_v_lung_pct": round(delta_v_lung_pct, 2),
            "delta_fov_pct": round(delta_fov_pct, 2),
            "both_gates_ok": gate_cen_ok and gate_per_ok,
            "chance_shift15_lt2": round(chance_shift15, 4),
        }
        for k in ov12:
            if k.endswith("_rate"):
                base = k.replace("_rate", "")
                v12, v21 = ov12[k], ov21[k]
                row[f"fwd_{base}"] = v12
                row[f"rev_{base}"] = v21
                row[f"sym_{base}"] = 0.5 * (v12 + v21) if (np.isfinite(v12) and np.isfinite(v21)) else float("nan")
            elif k.endswith("_n"):
                row[f"n1_{k}"] = ov12[k]
                row[f"n2_{k}"] = ov21[k]
        overlap_rows.append(row)
        cached[pid] = data

    # Cross-patient chance baseline (carina-aligned) across patients in batch
    for row in overlap_rows:
        pid = row["patient"]
        c_dst = cached[pid][1]["meta"]["carina_ras"]
        cross_vals = []
        for other_pid in patient_ids:
            if other_pid == pid:
                continue
            c_src = cached[other_pid][1]["meta"]["carina_ras"]
            if c_src is None or c_dst is None:
                continue
            delta = np.array(c_dst, dtype=np.float32) - np.array(c_src, dtype=np.float32)
            b_other_sh = [{**b, "pts_ras": b["pts_ras"] + delta[None, :]} for b in cached[other_pid][1]["branches"]]
            r_c = eval_overlap_bins(b_other_sh, cached[pid][1]["branches"], tol_mm=1.5)["bin_<2.0_all_rate"]
            if np.isfinite(r_c):
                cross_vals.append(r_c)
        chance_cross = float(np.mean(cross_vals)) if cross_vals else float("nan")
        chance_max = np.nanmax([row["chance_shift15_lt2"], chance_cross])
        row["chance_cross_lt2"] = round(chance_cross, 4) if np.isfinite(chance_cross) else float("nan")
        row["chance_max_lt2"] = round(float(chance_max), 4)
        row["excess_above_chance_pp"] = round((row["sym_bin_<2.0_all"] - float(chance_max)) * 100.0, 2)

    df_tot = pd.DataFrame(totals_rows)
    df_gate = pd.DataFrame(reg_gate_rows)
    df_ov = pd.DataFrame(overlap_rows)

    df_tot.to_csv(out_dir / "b_alignment_free_totals.csv", index=False)
    df_gate.to_csv(out_dir / "b_registration_gates.csv", index=False)
    df_ov.to_csv(out_dir / "b_branch_overlap.csv", index=False)

    # Alignment-free RC summary (overall and B_temiz)
    def calc_rc(sub_df, c1, c2):
        if len(sub_df) == 0:
            return {"n": 0, "sw": None, "rc": None, "median": None, "rc_pct": None}
        diffs_arr = sub_df[c2].to_numpy(dtype=float) - sub_df[c1].to_numpy(dtype=float)
        sw_val = float(np.sqrt(np.mean((diffs_arr ** 2) / 2.0)))
        rc_val = float(1.96 * np.sqrt(2.0) * sw_val)
        med_val = float(np.median(0.5 * (sub_df[c1].to_numpy(dtype=float) + sub_df[c2].to_numpy(dtype=float))))
        rc_p = float(rc_val / med_val * 100.0) if med_val > 0 else float("nan")
        return {
            "n": int(len(sub_df)),
            "sw": round(sw_val, 4),
            "rc": round(rc_val, 4),
            "median": round(med_val, 4),
            "rc_pct": round(rc_p, 2),
        }

    df_temiz = df_tot[df_tot["stratum"] == "B_temiz"]
    rc_summary = {}
    for subset_name, sub_df in [("all", df_tot), ("B_temiz", df_temiz)]:
        rc_summary[subset_name] = {
            "intra_len_mm": calc_rc(sub_df, "intra_len1_mm", "intra_len2_mm"),
            "n_intra": calc_rc(sub_df, "n_intra1", "n_intra2"),
            "lumen_ml": calc_rc(sub_df, "lumen1_ml", "lumen2_ml"),
        }
    (out_dir / "b_rc_summary.json").write_text(json.dumps(rc_summary, indent=2) + "\n")

    rc = rc_summary["all"]["intra_len_mm"]["rc"]
    med_len = rc_summary["all"]["intra_len_mm"]["median"]
    rc_pct = rc_summary["all"]["intra_len_mm"]["rc_pct"]

    print("\n=== Measurement B Alignment-Free Totals ===")
    print(df_tot[["patient", "stratum", "delta_v_lung_pct", "delta_fov_pct", "intra_len1_mm", "intra_len2_mm", "intra_len_diff_pct"]].to_string(index=False))
    print(f"Intrapulmonary length RC (all, n={len(df_tot)}) = {rc:.1f} mm ({rc_pct:.2f}% of median {med_len:.1f} mm)")
    if rc_summary["B_temiz"]["intra_len_mm"]["n"] > 0:
        rbt = rc_summary["B_temiz"]["intra_len_mm"]
        print(f"Intrapulmonary length RC (B_temiz, n={rbt['n']}) = {rbt['rc']:.1f} mm ({rbt['rc_pct']:.2f}% of median {rbt['median']:.1f} mm)")

    print("\n=== Measurement B Dual-Zone Registration Gates ===")
    print(df_gate[["patient", "cen_med_mm", "cen_p90_mm", "cen_zov_med_mm", "cen_zov_p90_mm", "gate_cen_ok", "art_mnn_match_rate", "art_mnn_med_mm", "vein_mnn_match_rate", "vein_mnn_med_mm", "periph_mnn_med_mm", "periph_mnn_p90_mm", "gate_per_ok", "both_gates_ok"]].to_string(index=False))

    print("\n=== Measurement B Two-Way <2.0mm Overlap & Chance Baselines ===")
    print(df_ov[["patient", "stratum", "delta_v_lung_pct", "delta_fov_pct", "fwd_bin_<2.0_all", "rev_bin_<2.0_all", "sym_bin_<2.0_all", "chance_shift15_lt2", "chance_cross_lt2", "excess_above_chance_pp"]].round(3).to_string(index=False))


if __name__ == "__main__":
    pids = sys.argv[1].split(",") if len(sys.argv) > 1 and sys.argv[1] else None
    odir = sys.argv[2] if len(sys.argv) > 2 else None
    main(pids, odir)

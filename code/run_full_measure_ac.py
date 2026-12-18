"""Step 5a: Full-cohort Measurement A (n=26) and Measurement C (n=26) on Control-Direct [1.0, 0.703125, 0.703125] mm.

Enforces Protocol + Amendments 1, 2, and 3:
- Computes each acquisition's common_physical_box from its 6 NATIVE CT NIfTI grids (canonical RAS).
- Clips all 8 Control-Direct predictions (6 real + synth_2.5_LUNG + synth_5.0_LUNG) to that exact physical box.
- Extracts trees directly on [1.0, 0.703125, 0.703125] mm (Control-Direct, NO 0.5 mm upsampling).
- Verifies unclipped 1.25_LUNG vs 1.25_STANDARD trachea alignment (< 1.0 mm) across all 52 acquisitions.
- Reports full protocol cohorts PLUS Amendment 3 clean-only sensitivity excluding the 3 filtered patients.
- Evaluates 5.0 mm strictly as control benchmark (never triggers A_durum).
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nibabel as nib
from nibabel.orientations import inv_ornt_aff, io_orientation
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import control_common_grid
import measure_a
import tree_world

ROOT = Path("/Users/macmini/Downloads/rider-airway-audit")
MANIFEST = ROOT / "manifest_26patients.json"
PILOT_NIFTI = ROOT / "data_pilot" / "nifti"
FULL_NIFTI = ROOT / "data_full" / "nifti"
PRED_COMMON = ROOT / "data_full" / "pred_117_common"

OUT_A = ROOT / "results_full" / "measure_a"
OUT_C = ROOT / "results_full" / "measure_c"

FILTERED_PATIENTS_3 = {"RIDER-2357766186", "RIDER-5195703382", "RIDER-9762593735"}
REAL_CELLS = measure_a.CELLS  # ["1.25_LUNG", "1.25_STANDARD", "2.5_LUNG", "2.5_STANDARD", "5.0_LUNG", "5.0_STANDARD"]
SYNTH_CELLS = ["synth_2.5_LUNG", "synth_5.0_LUNG"]
ALL8_CELLS = REAL_CELLS + SYNTH_CELLS
SP_ZYX = control_common_grid.SP_ZYX


def native_ct_ras_shape_affine(nifti_path: Path):
    """Header-only canonical RAS (shape_zyx, affine_ras) without pixel decompression."""
    img = nib.load(str(nifti_path))
    ornt = io_orientation(img.affine)
    aff_ras = np.asarray(img.affine @ inv_ornt_aff(ornt, img.shape), dtype=float)
    shp_xyz = tuple(int(img.shape[int(ax)]) for ax in ornt[:, 0])
    shp_zyx = (shp_xyz[2], shp_xyz[1], shp_xyz[0])
    return shp_zyx, aff_ras


def dist_stats(series: pd.Series) -> dict:
    arr = series.dropna().to_numpy(dtype=float)
    if len(arr) == 0:
        return {"n": 0, "median": None, "q25": None, "q75": None, "iqr": None, "min": None, "max": None}
    q25, med, q75 = np.percentile(arr, [25, 50, 75])
    return {
        "n": int(len(arr)),
        "median": round(float(med), 4),
        "q25": round(float(q25), 4),
        "q75": round(float(q75), 4),
        "iqr": round(float(q75 - q25), 4),
        "min": round(float(arr.min()), 4),
        "max": round(float(arr.max()), 4),
    }


def eval_a_decision(med_loss_25_abs: float, med_sym_25: float, med_dk_abs: float, med_sym_k: float):
    if (med_loss_25_abs >= 15.0) or (med_sym_25 < 75.0) or (med_dk_abs >= 15.0) or (med_sym_k < 75.0):
        reasons = []
        if med_loss_25_abs >= 15.0:
            reasons.append(f"|L_kayıp,2.5|={med_loss_25_abs:.2f}% >= 15%")
        if med_sym_25 < 75.0:
            reasons.append(f"S_2.5,ince={med_sym_25:.2f}% < 75%")
        if med_dk_abs >= 15.0:
            reasons.append(f"|ΔL|_kern={med_dk_abs:.2f}% >= 15%")
        if med_sym_k < 75.0:
            reasons.append(f"S_kern,ince={med_sym_k:.2f}% < 75%")
        return "DUYARLI", "; ".join(reasons)
    if (med_loss_25_abs < 8.0) and (med_sym_25 >= 85.0) and (med_dk_abs < 8.0) and (med_sym_k >= 85.0):
        return "KARARLI", "All four thickness and pure-kernel criteria <8% / >=85%"
    return "ARA", "Intermediate zone between KARARLI and DUYARLI"


def eval_c_status(med_loss_err_pp: float, med_sym_err_pp: float) -> str:
    a_l = abs(med_loss_err_pp)
    a_s = abs(med_sym_err_pp)
    if a_l <= 10.0 and a_s <= 10.0:
        return "ONGORUYOR"
    if a_l > 15.0 or a_s > 15.0:
        return "ONGORMUYOR"
    return "SINIRDA"


def process_one_acq(args) -> dict:
    pid, acq_idx, pdata, is_pilot = args
    nifti_base = (PILOT_NIFTI if is_pilot else FULL_NIFTI) / pid

    # 1. Exact physical RAS intersection box of the 6 NATIVE CT series
    native_boxes = [native_ct_ras_shape_affine(nifti_base / f"acq{acq_idx}_{cell}.nii.gz") for cell in REAL_CELLS]
    box_min, box_max = tree_world.common_physical_box(native_boxes)
    ext = box_max - box_min
    assert ext[2] >= 150.0 and ext[0] >= 200.0 and ext[1] >= 200.0, (pid, acq_idx, ext)

    # 2. Load all 8 Control-Direct segmentation masks
    loaded = {}
    for cell in ALL8_CELLS:
        p = PRED_COMMON / pid / f"acq{acq_idx}_{cell}_common117.nii.gz"
        assert p.exists(), f"Missing pred: {p}"
        seg, sp, aff = tree_world.load_ras_zyx(p)
        assert np.allclose(sp, SP_ZYX, atol=1e-6), (p, sp)
        loaded[cell] = ((seg == 1).astype(np.uint8), sp, aff)

    # 3. Unclipped trachea sanity check (1.25_LUNG vs 1.25_STANDARD)
    b_lung_raw, _ = control_common_grid.analyse_airway_direct_grid(*loaded["1.25_LUNG"])
    b_std_raw, _ = control_common_grid.analyse_airway_direct_grid(*loaded["1.25_STANDARD"])
    tr_lung = np.vstack([b["pts_ras"] for b in b_lung_raw if b["gen"] == 0])
    tr_std = np.vstack([b["pts_ras"] for b in b_std_raw if b["gen"] == 0])
    z_lo = max(float(tr_lung[:, 2].min()), float(tr_std[:, 2].min())) + 2.0
    z_hi = min(float(tr_lung[:, 2].max()), float(tr_std[:, 2].max())) - 2.0
    tr_l_ov = tr_lung[(tr_lung[:, 2] >= z_lo) & (tr_lung[:, 2] <= z_hi)]
    tr_s_ov = tr_std[(tr_std[:, 2] >= z_lo) & (tr_std[:, 2] <= z_hi)]
    if len(tr_l_ov) == 0 or len(tr_s_ov) == 0:
        tr_l_ov, tr_s_ov = tr_lung, tr_std
    d_ls, _ = cKDTree(tr_s_ov).query(tr_l_ov)
    d_sl, _ = cKDTree(tr_l_ov).query(tr_s_ov)
    tr_dists = np.concatenate([d_ls, d_sl])
    tr_med = float(np.median(tr_dists))
    tr_p90 = float(np.percentile(tr_dists, 90))
    assert tr_med < 1.0, f"Trachea sanity failed for {pid} acq{acq_idx}: {tr_med:.4f} mm"
    sanity_rec = {
        "patient": pid, "acq": acq_idx,
        "trachea_med_mm": round(tr_med, 4),
        "trachea_p90_mm": round(tr_p90, 4),
        "box_z_mm": round(float(ext[2]), 2),
        "box_x_mm": round(float(ext[0]), 2),
        "box_y_mm": round(float(ext[1]), 2),
    }

    # 4. Clip all 8 masks to common_physical_box and extract Control-Direct trees
    trees = {}
    sum_rows = []
    for cell in ALL8_CELLS:
        lumen, sp, aff = loaded[cell]
        clipped = tree_world.clip_mask_to_box(lumen, aff, box_min, box_max)
        br, meta = control_common_grid.analyse_airway_direct_grid(clipped, sp, aff)
        met = measure_a.summarize_tree_metrics(br, meta, int(clipped.sum()), sp)
        trees[cell] = (br, meta, met)
        if cell in REAL_CELLS:
            if cell == "1.25_LUNG":
                assert met["central_len_mm"] >= 10.0 and met["n_intra"] >= 10, (pid, acq_idx, met)
            sum_rows.append({
                "patient": pid, "acq": acq_idx, "cell": cell,
                "filtered_tcia_pat": pid in FILTERED_PATIENTS_3,
                "box_z_mm": round(float(ext[2]), 2),
                "box_x_mm": round(float(ext[0]), 2),
                "box_y_mm": round(float(ext[1]), 2),
                **met,
            })

    # 5. Measurement A pairwise comparisons
    ser = pdata["acquisitions"][acq_idx - 1]["series"]
    a_pairs = [
        ("1.25_LUNG", "1.25_STANDARD", bool(pdata["fov_match"][f"1.25_acq{acq_idx}"])),
        ("1.25_LUNG", "2.5_LUNG", ser["1.25_LUNG"]["diameter_mm"] == ser["2.5_LUNG"]["diameter_mm"]),
        ("1.25_LUNG", "2.5_STANDARD", ser["1.25_LUNG"]["diameter_mm"] == ser["2.5_STANDARD"]["diameter_mm"]),
        ("1.25_LUNG", "5.0_LUNG", ser["1.25_LUNG"]["diameter_mm"] == ser["5.0_LUNG"]["diameter_mm"]),
        ("1.25_LUNG", "5.0_STANDARD", ser["1.25_LUNG"]["diameter_mm"] == ser["5.0_STANDARD"]["diameter_mm"]),
        ("2.5_LUNG", "2.5_STANDARD", bool(pdata["fov_match"][f"2.5_acq{acq_idx}"])),
        ("5.0_LUNG", "5.0_STANDARD", ser["5.0_LUNG"]["diameter_mm"] == ser["5.0_STANDARD"]["diameter_mm"]),
    ]
    mat_rows = []
    for cx, cy, fov_ok in a_pairs:
        bx, mx, _ = trees[cx]
        by, my, _ = trees[cy]
        r_xy, r_yx, sym = measure_a.two_way_match(bx, by, tol_mm=measure_a.TOL_MM)
        lx = sum(b["length_mm"] for b in bx if b["gen"] >= 2)
        ly = sum(b["length_mm"] for b in by if b["gen"] >= 2)
        vx = mx["mask_ml_iso"]
        vy = my["mask_ml_iso"]
        mean_l = 0.5 * (lx + ly)
        signed_loss = (lx - ly) / lx * 100.0 if lx > 0 else float("nan")
        sym_signed = (lx - ly) / mean_l * 100.0 if mean_l > 0 else float("nan")
        rec = {
            "patient": pid, "acq": acq_idx, "pair": f"{cx}__vs__{cy}",
            "x": cx, "y": cy, "fov_matched_acq": fov_ok,
            "filtered_tcia_pat": pid in FILTERED_PATIENTS_3,
            "len_x_mm": round(lx, 2), "len_y_mm": round(ly, 2),
            "signed_loss_pct": round(signed_loss, 3),
            "abs_signed_loss_pct": round(abs(signed_loss), 3),
            "sym_signed_diff_pct": round(sym_signed, 3),
            "sym_diff_pct": round(abs(sym_signed), 3),
            "vol_x_ml": round(vx, 3), "vol_y_ml": round(vy, 3),
            "vol_signed_loss_pct": round((vx - vy) / vx * 100.0, 3) if vx > 0 else float("nan"),
        }
        for k, v in r_xy.items():
            rec[f"xy_{k}"] = v
        for k, v in r_yx.items():
            rec[f"yx_{k}"] = v
        for k, v in sym.items():
            rec[k] = v
        mat_rows.append(rec)

    # 6. Measurement C comparisons (synthetic vs real on exact same box & Control-Direct grid)
    b_ref, m_ref, _ = trees["1.25_LUNG"]
    l_ref = sum(b["length_mm"] for b in b_ref if b["gen"] >= 2)
    v_ref = m_ref["mask_ml_iso"]
    c_rows = []
    for thick_str in ("2.5", "5.0"):
        c_real = f"{thick_str}_LUNG"
        c_syn = f"synth_{thick_str}_LUNG"
        b_real, m_real, _ = trees[c_real]
        b_syn, m_syn, _ = trees[c_syn]
        l_real = sum(b["length_mm"] for b in b_real if b["gen"] >= 2)
        l_syn = sum(b["length_mm"] for b in b_syn if b["gen"] >= 2)
        loss_real = (l_ref - l_real) / l_ref * 100.0
        loss_syn = (l_ref - l_syn) / l_ref * 100.0
        _, _, sym_real = measure_a.two_way_match(b_ref, b_real, tol_mm=measure_a.TOL_MM)
        _, _, sym_syn = measure_a.two_way_match(b_ref, b_syn, tol_mm=measure_a.TOL_MM)
        _, _, sym_sr = measure_a.two_way_match(b_syn, b_real, tol_mm=measure_a.TOL_MM)

        c_rec = {
            "patient": pid, "acq": acq_idx, "thickness_mm": float(thick_str),
            "filtered_tcia_pat": pid in FILTERED_PATIENTS_3,
            "fov_matched_125_real_acq": ser["1.25_LUNG"]["diameter_mm"] == ser[c_real]["diameter_mm"],
            "len_125_mm": round(l_ref, 2), "len_real_mm": round(l_real, 2), "len_synth_mm": round(l_syn, 2),
            "loss_real_pct": round(loss_real, 3), "loss_synth_pct": round(loss_syn, 3),
            "loss_err_pp": round(loss_syn - loss_real, 3),
            "abs_loss_err_pp": round(abs(loss_syn - loss_real), 3),
            "vol_125_ml": round(v_ref, 3),
            "vol_real_ml": round(m_real["mask_ml_iso"], 3),
            "vol_synth_ml": round(m_syn["mask_ml_iso"], 3),
            "sym_lt25_real_pct": round(sym_real["bin_<2.5_all_sym"] * 100.0, 2),
            "sym_lt25_synth_pct": round(sym_syn["bin_<2.5_all_sym"] * 100.0, 2),
            "sym_lt25_err_pp": round((sym_syn["bin_<2.5_all_sym"] - sym_real["bin_<2.5_all_sym"]) * 100.0, 2),
            "abs_sym_lt25_err_pp": round(abs(sym_syn["bin_<2.5_all_sym"] - sym_real["bin_<2.5_all_sym"]) * 100.0, 2),
            "sym_lt25_synth_vs_real_pct": round(sym_sr["bin_<2.5_all_sym"] * 100.0, 2),
            "sym_all_real_pct": round(sym_real["bin_all_intra_sym"] * 100.0, 2),
            "sym_all_synth_pct": round(sym_syn["bin_all_intra_sym"] * 100.0, 2),
            "sym_all_synth_vs_real_pct": round(sym_sr["bin_all_intra_sym"] * 100.0, 2),
        }
        for bname, _, _ in measure_a.DIAM_BINS:
            k = f"bin_{bname}_sym"
            c_rec[f"real_{k}"] = sym_real.get(k, float("nan"))
            c_rec[f"synth_{k}"] = sym_syn.get(k, float("nan"))
        c_rows.append(c_rec)

    return {"sanity": sanity_rec, "sum": sum_rows, "mat": mat_rows, "c": c_rows}


def summarise_pair_subset(df_sub: pd.DataFrame, is_kernel: bool = False) -> dict:
    out = {"n_patients": int(len(df_sub))}
    if len(df_sub) == 0:
        return out
    out["len_x_mm"] = dist_stats(df_sub["len_x_mm"])
    out["len_y_mm"] = dist_stats(df_sub["len_y_mm"])
    out["signed_loss_pct"] = dist_stats(df_sub["signed_loss_pct"])
    out["abs_signed_loss_pct"] = dist_stats(df_sub["abs_signed_loss_pct"])
    out["sym_signed_diff_pct"] = dist_stats(df_sub["sym_signed_diff_pct"])
    out["abs_sym_diff_pct"] = dist_stats(df_sub["sym_diff_pct"])
    out["vol_signed_loss_pct"] = dist_stats(df_sub["vol_signed_loss_pct"])
    out["central_pct"] = dist_stats(df_sub["central_sym"] * 100.0)
    out["xy_lt25_pct"] = dist_stats(df_sub["xy_bin_<2.5_all_rate"] * 100.0)
    out["yx_lt25_pct"] = dist_stats(df_sub["yx_bin_<2.5_all_rate"] * 100.0)
    out["sym_lt25_pct"] = dist_stats(df_sub["bin_<2.5_all_sym"] * 100.0)
    out["bins_pct"] = {}
    out["bins_n_branches_mean_per_acq"] = {}
    for bname, _, _ in measure_a.DIAM_BINS:
        out["bins_pct"][bname] = dist_stats(df_sub[f"bin_{bname}_sym"] * 100.0)
        out["bins_n_branches_mean_per_acq"][bname] = {
            "x_sum": round(float(df_sub[f"xy_bin_{bname}_n"].sum()), 1),
            "y_sum": round(float(df_sub[f"yx_bin_{bname}_n"].sum()), 1),
            "x_med": round(float(df_sub[f"xy_bin_{bname}_n"].median()), 1),
            "y_med": round(float(df_sub[f"yx_bin_{bname}_n"].median()), 1),
        }
    dl_col = df_sub["sym_diff_pct"] if is_kernel else df_sub["abs_signed_loss_pct"]
    sym_arr = df_sub["bin_<2.5_all_sym"] * 100.0
    out["threshold_counts"] = {
        "len_lt8": int((dl_col < 8.0).sum()),
        "len_8_to_15": int(((dl_col >= 8.0) & (dl_col < 15.0)).sum()),
        "len_ge15": int((dl_col >= 15.0).sum()),
        "sym_ge85": int((sym_arr >= 85.0).sum()),
        "sym_75_to_85": int(((sym_arr >= 75.0) & (sym_arr < 85.0)).sum()),
        "sym_lt75": int((sym_arr < 75.0).sum()),
    }
    return out


def main():
    OUT_A.mkdir(parents=True, exist_ok=True)
    OUT_C.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text())
    pilot_set = set(manifest["pilot_patients"])
    all_pids = sorted(manifest["patients"].keys())
    assert len(all_pids) == 26

    tasks = [(pid, acq_idx, manifest["patients"][pid], pid in pilot_set) for pid in all_pids for acq_idx in (1, 2)]
    results = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(process_one_acq, t) for t in tasks]
        for idx, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            results.append(res)
            if idx % 10 == 0 or idx == len(tasks):
                print(f"[{idx}/{len(tasks)}] A/C extraction done", flush=True)

    sanity_rows = sorted([r["sanity"] for r in results], key=lambda r: (r["patient"], r["acq"]))
    sum_rows = sorted([row for r in results for row in r["sum"]], key=lambda r: (r["patient"], r["acq"], r["cell"]))
    mat_rows = sorted([row for r in results for row in r["mat"]], key=lambda r: (r["patient"], r["acq"], r["pair"]))
    c_rows = sorted([row for r in results for row in r["c"]], key=lambda r: (r["patient"], r["acq"], r["thickness_mm"]))

    df_san = pd.DataFrame(sanity_rows)
    df_sum = pd.DataFrame(sum_rows)
    df_mat = pd.DataFrame(mat_rows)
    df_c = pd.DataFrame(c_rows)

    df_san.to_csv(OUT_A / "trachea_coord_sanity_52.csv", index=False)
    df_sum.to_csv(OUT_A / "recon_summary_per_acq.csv", index=False)
    df_mat.to_csv(OUT_A / "pairwise_match_per_acq.csv", index=False)
    df_c.to_csv(OUT_C / "synth_vs_real_per_acq.csv", index=False)

    # Patient-level averaging (unit = patient)
    num_sum = [c for c in df_sum.columns if df_sum[c].dtype.kind in "fi" and c != "acq"]
    df_sum_pat = df_sum.groupby(["patient", "cell"], as_index=False)[num_sum].mean()
    df_sum_pat["filtered_tcia_pat"] = df_sum_pat["patient"].isin(FILTERED_PATIENTS_3)
    df_sum_pat.to_csv(OUT_A / "recon_summary_per_patient.csv", index=False)

    num_mat = [c for c in df_mat.columns if df_mat[c].dtype.kind in "fi" and c != "acq"]
    df_mat_pat = df_mat.groupby(["patient", "pair", "x", "y"], as_index=False)[num_mat].mean()
    # Also compute patient-averaged-length differences alongside per-acq-averaged metrics
    mean_xy = 0.5 * (df_mat_pat["len_x_mm"] + df_mat_pat["len_y_mm"])
    df_mat_pat["pat_signed_loss_pct"] = np.where(df_mat_pat["len_x_mm"] > 0, (df_mat_pat["len_x_mm"] - df_mat_pat["len_y_mm"]) / df_mat_pat["len_x_mm"] * 100.0, float("nan")).round(3)
    df_mat_pat["pat_abs_signed_loss_pct"] = df_mat_pat["pat_signed_loss_pct"].abs().round(3)
    df_mat_pat["pat_abs_sym_diff_pct"] = np.where(mean_xy > 0, (df_mat_pat["len_x_mm"] - df_mat_pat["len_y_mm"]).abs() / mean_xy * 100.0, float("nan")).round(3)
    df_mat_pat["filtered_tcia_pat"] = df_mat_pat["patient"].isin(FILTERED_PATIENTS_3)
    df_mat_pat["fov_matched_both"] = df_mat_pat.apply(
        lambda r: (
            bool(manifest["patients"][r["patient"]]["fov_match"]["1.25_both"])
            if r["pair"] == "1.25_LUNG__vs__1.25_STANDARD" else
            bool(manifest["patients"][r["patient"]]["fov_match"]["2.5_both"])
            if r["pair"] == "2.5_LUNG__vs__2.5_STANDARD" else
            bool(manifest["patients"][r["patient"]]["fov_match"]["thick_125_25_both"])
            if r["pair"] == "1.25_LUNG__vs__2.5_LUNG" else
            bool(manifest["patients"][r["patient"]]["fov_match"]["5.0_both"])
            if r["pair"] == "5.0_LUNG__vs__5.0_STANDARD" else
            False
        ),
        axis=1,
    )
    df_mat_pat.to_csv(OUT_A / "pairwise_match_per_patient.csv", index=False)

    # Single-acq augmented sensitivity table for 1.25 kernel (n=10: 8 both + 2357766186 acq1 + 3152132495 acq2)
    df_k125_acq_fov = df_mat[(df_mat["pair"] == "1.25_LUNG__vs__1.25_STANDARD") & (df_mat["fov_matched_acq"])]
    df_k125_n10 = df_k125_acq_fov.groupby(["patient", "pair", "x", "y"], as_index=False)[num_mat].mean()
    df_k125_n10["filtered_tcia_pat"] = df_k125_n10["patient"].isin(FILTERED_PATIENTS_3)
    assert len(df_k125_n10) == 10, len(df_k125_n10)

    # Build comprehensive Measurement A summary + sensitivity decisions
    p_th = df_mat_pat[df_mat_pat["pair"] == "1.25_LUNG__vs__2.5_LUNG"]
    p_k1 = df_mat_pat[df_mat_pat["pair"] == "1.25_LUNG__vs__1.25_STANDARD"]
    p_k2 = df_mat_pat[df_mat_pat["pair"] == "2.5_LUNG__vs__2.5_STANDARD"]
    p_5l = df_mat_pat[df_mat_pat["pair"] == "1.25_LUNG__vs__5.0_LUNG"]
    p_5s = df_mat_pat[df_mat_pat["pair"] == "1.25_LUNG__vs__5.0_STANDARD"]
    p_25s = df_mat_pat[df_mat_pat["pair"] == "1.25_LUNG__vs__2.5_STANDARD"]
    p_k5 = df_mat_pat[df_mat_pat["pair"] == "5.0_LUNG__vs__5.0_STANDARD"]

    th_fov23 = summarise_pair_subset(p_th[p_th["fov_matched_both"]], is_kernel=False)
    th_all26 = summarise_pair_subset(p_th, is_kernel=False)
    th_clean_fov20 = summarise_pair_subset(p_th[p_th["fov_matched_both"] & (~p_th["filtered_tcia_pat"])], is_kernel=False)
    th_clean_all23 = summarise_pair_subset(p_th[~p_th["filtered_tcia_pat"]], is_kernel=False)

    k_fov8 = summarise_pair_subset(p_k1[p_k1["fov_matched_both"]], is_kernel=True)
    k_sens10 = summarise_pair_subset(df_k125_n10, is_kernel=True)
    k_mism16 = summarise_pair_subset(p_k1[~p_k1["fov_matched_both"]], is_kernel=True)
    k_clean_fov7 = summarise_pair_subset(p_k1[p_k1["fov_matched_both"] & (~p_k1["filtered_tcia_pat"])], is_kernel=True)
    k_clean_sens8 = summarise_pair_subset(df_k125_n10[~df_k125_n10["filtered_tcia_pat"]], is_kernel=True)

    a_durum_primary, a_reason_primary = eval_a_decision(
        th_fov23["abs_signed_loss_pct"]["median"],
        th_fov23["sym_lt25_pct"]["median"],
        k_fov8["abs_sym_diff_pct"]["median"],
        k_fov8["sym_lt25_pct"]["median"],
    )
    a_durum_all26, a_reason_all26 = eval_a_decision(
        th_all26["abs_signed_loss_pct"]["median"],
        th_all26["sym_lt25_pct"]["median"],
        k_fov8["abs_sym_diff_pct"]["median"],
        k_fov8["sym_lt25_pct"]["median"],
    )
    a_durum_clean, a_reason_clean = eval_a_decision(
        th_clean_fov20["abs_signed_loss_pct"]["median"],
        th_clean_fov20["sym_lt25_pct"]["median"],
        k_clean_fov7["abs_sym_diff_pct"]["median"],
        k_clean_fov7["sym_lt25_pct"]["median"],
    )

    # 6-recon volume & length table (n=26 and clean n=23)
    vol_6_summary = {}
    ref_pat = df_sum_pat[df_sum_pat["cell"] == "1.25_LUNG"].set_index("patient")
    for cell in REAL_CELLS:
        sub = df_sum_pat[df_sum_pat["cell"] == cell].set_index("patient")
        rel_raw = (sub["raw_lumen_ml"] - ref_pat["raw_lumen_ml"]) / ref_pat["raw_lumen_ml"] * 100.0
        rel_iso = (sub["tree_lumen_ml"] - ref_pat["tree_lumen_ml"]) / ref_pat["tree_lumen_ml"] * 100.0
        vol_6_summary[cell] = {
            "raw_lumen_ml": dist_stats(sub["raw_lumen_ml"]),
            "raw_diff_vs_125L_pct": dist_stats(rel_raw),
            "tree_lumen_ml": dist_stats(sub["tree_lumen_ml"]),
            "tree_diff_vs_125L_pct": dist_stats(rel_iso),
            "central_len_mm": dist_stats(sub["central_len_mm"]),
            "intra_len_mm": dist_stats(sub["intra_len_mm"]),
            "n_intra": dist_stats(sub["n_intra"]),
        }

    a_summary = {
        "pipeline": "Control-Direct [1.0, 0.703125, 0.703125] mm",
        "trachea_sanity_52_acqs": {
            "n_acqs": int(len(df_san)),
            "med_mm_max": round(float(df_san["trachea_med_mm"].max()), 4),
            "med_mm_median": round(float(df_san["trachea_med_mm"].median()), 4),
            "p90_mm_max": round(float(df_san["trachea_p90_mm"].max()), 4),
        },
        "A_durum_primary": a_durum_primary,
        "A_reason_primary": a_reason_primary,
        "A_durum_all26_sensitivity": a_durum_all26,
        "A_reason_all26_sensitivity": a_reason_all26,
        "A_durum_clean23_sensitivity": a_durum_clean,
        "A_reason_clean23_sensitivity": a_reason_clean,
        "subsets": {
            "1.25L_vs_2.5L__fov23_primary": th_fov23,
            "1.25L_vs_2.5L__all26": th_all26,
            "1.25L_vs_2.5L__clean_fov20": th_clean_fov20,
            "1.25L_vs_2.5L__clean_all23": th_clean_all23,
            "1.25L_vs_1.25STD__fov8_primary": k_fov8,
            "1.25L_vs_1.25STD__sens10_single_acq": k_sens10,
            "1.25L_vs_1.25STD__clean_fov7": k_clean_fov7,
            "1.25L_vs_1.25STD__clean_sens8": k_clean_sens8,
            "1.25L_vs_1.25STD__fov_mismatch16": k_mism16,
            "2.5L_vs_2.5STD__fov10": summarise_pair_subset(p_k2[p_k2["fov_matched_both"]], is_kernel=True),
            "1.25L_vs_2.5STD__all26": summarise_pair_subset(p_25s, is_kernel=False),
            "1.25L_vs_5.0L__control_all26": summarise_pair_subset(p_5l, is_kernel=False),
            "1.25L_vs_5.0STD__control_all26": summarise_pair_subset(p_5s, is_kernel=False),
            "5.0L_vs_5.0STD__control_fov4": summarise_pair_subset(p_k5[p_k5["fov_matched_both"]], is_kernel=True),
        },
        "recon_6_volumes_lengths_n26": vol_6_summary,
    }
    (OUT_A / "a_decision_summary.json").write_text(json.dumps(a_summary, indent=2) + "\n")

    # Patient-level Measurement C
    num_c = [c for c in df_c.columns if df_c[c].dtype.kind in "fi" and c not in ("acq", "thickness_mm")]
    df_c_pat = df_c.groupby(["patient", "thickness_mm"], as_index=False)[num_c].mean()
    df_c_pat["filtered_tcia_pat"] = df_c_pat["patient"].isin(FILTERED_PATIENTS_3)
    df_c_pat["fov_matched_125_25_both"] = df_c_pat["patient"].map(
        lambda pid: bool(manifest["patients"][pid]["fov_match"]["thick_125_25_both"])
    )
    df_c_pat["abs_patient_loss_err_pp"] = (df_c_pat["loss_synth_pct"] - df_c_pat["loss_real_pct"]).abs()
    df_c_pat["abs_patient_sym_err_pp"] = (df_c_pat["sym_lt25_synth_pct"] - df_c_pat["sym_lt25_real_pct"]).abs()
    df_c_pat.to_csv(OUT_C / "synth_vs_real_per_patient.csv", index=False)

    def summarize_c_slice(df_s: pd.DataFrame) -> dict:
        if len(df_s) == 0:
            return {"n_patients": 0}
        l_err = df_s["loss_synth_pct"] - df_s["loss_real_pct"]
        s_err = df_s["sym_lt25_synth_pct"] - df_s["sym_lt25_real_pct"]
        al = l_err.abs()
        as_ = s_err.abs()
        status = eval_c_status(float(l_err.median()), float(s_err.median()))
        return {
            "n_patients": int(len(df_s)),
            "c_status": status,
            "loss_real_pct": dist_stats(df_s["loss_real_pct"]),
            "loss_synth_pct": dist_stats(df_s["loss_synth_pct"]),
            "signed_loss_err_pp": dist_stats(l_err),
            "abs_loss_err_pp": dist_stats(al),
            "sym_lt25_real_pct": dist_stats(df_s["sym_lt25_real_pct"]),
            "sym_lt25_synth_pct": dist_stats(df_s["sym_lt25_synth_pct"]),
            "signed_sym_lt25_err_pp": dist_stats(s_err),
            "abs_sym_lt25_err_pp": dist_stats(as_),
            "sym_lt25_synth_vs_real_pct": dist_stats(df_s["sym_lt25_synth_vs_real_pct"]),
            "patient_counts_both_le10pp": int(((al <= 10.0) & (as_ <= 10.0)).sum()),
            "patient_counts_either_gt15pp": int(((al > 15.0) | (as_ > 15.0)).sum()),
        }

    c_summary = {}
    for th in (2.5, 5.0):
        sub_t = df_c_pat[df_c_pat["thickness_mm"] == th]
        c_summary[f"{th}mm_all26"] = summarize_c_slice(sub_t)
        c_summary[f"{th}mm_clean23"] = summarize_c_slice(sub_t[~sub_t["filtered_tcia_pat"]])
        if th == 2.5:
            c_summary["2.5mm_fov23"] = summarize_c_slice(sub_t[sub_t["fov_matched_125_25_both"]])
    (OUT_C / "c_decision_summary.json").write_text(json.dumps(c_summary, indent=2) + "\n")

    print("\n=== Measurement A Decision Summary ===")
    print(f"A_durum (primary n=23 thick, n=8 kernel): {a_durum_primary} -> {a_reason_primary}")
    print(f"A_durum (all26 sensitivity):             {a_durum_all26} -> {a_reason_all26}")
    print(f"A_durum (clean23 sensitivity):           {a_durum_clean} -> {a_reason_clean}")
    print(f"Trachea world sanity (52 acqs): max_med = {a_summary['trachea_sanity_52_acqs']['med_mm_max']} mm")
    print("\n=== Measurement C Decision Summary ===")
    for k, v in c_summary.items():
        print(f"  {k}: status={v.get('c_status')} | loss_real={v['loss_real_pct']['median']}% vs synth={v['loss_synth_pct']['median']}% (err={v['signed_loss_err_pp']['median']}pp) | sym_real={v['sym_lt25_real_pct']['median']}% vs synth={v['sym_lt25_synth_pct']['median']}% (err={v['signed_sym_lt25_err_pp']['median']}pp)")


if __name__ == "__main__":
    main()

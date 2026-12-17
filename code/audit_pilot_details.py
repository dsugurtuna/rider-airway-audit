"""Audit script for Items 1b, 3a, 3b, and 3c on the 3-patient pilot (no downloads)."""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy.spatial import cKDTree

import measure_a
import measure_b
import tree_world

ROOT = Path("/Users/macmini/Downloads/rider-airway-audit")
MANIFEST = ROOT / "manifest_26patients.json"
DL_AUDIT = ROOT / "data_pilot" / "pilot_download_audit.json"
OUT_JSON = ROOT / "results_pilot" / "pilot_audit_details.json"


def eval_dir_mnn(src_pts: np.ndarray, dst_pts: np.ndarray, max_mm: float = 15.0):
    ta, tb = cKDTree(src_pts), cKDTree(dst_pts)
    da, ia = tb.query(src_pts)
    db, ib = ta.query(dst_pts)
    is_mnn_nocap = np.array([ib[j] == i for i, j in enumerate(ia)], dtype=bool)
    is_mnn_cap = is_mnn_nocap & (da <= max_mm)
    d_mnn_cap = da[is_mnn_cap]
    d_mnn_nocap = da[is_mnn_nocap]
    d_unm = da[~is_mnn_cap]
    return {
        "n_src": int(len(src_pts)),
        "n_dst": int(len(dst_pts)),
        "n_mnn_cap15": int(is_mnn_cap.sum()),
        "n_dropped_by_cap15": int((is_mnn_nocap & (da > max_mm)).sum()),
        "unmatched_pct": round(float((~is_mnn_cap).mean() * 100.0), 2),
        "mnn_cap15_med_mm": round(float(np.median(d_mnn_cap)), 3),
        "mnn_cap15_p90_mm": round(float(np.percentile(d_mnn_cap, 90)), 3),
        "mnn_nocap_med_mm": round(float(np.median(d_mnn_nocap)), 3),
        "mnn_nocap_p90_mm": round(float(np.percentile(d_mnn_nocap, 90)), 3),
        "unmatched_1way_nn_med_mm": round(float(np.median(d_unm)), 3) if len(d_unm) else None,
        "unmatched_1way_nn_p90_mm": round(float(np.percentile(d_unm, 90)), 3) if len(d_unm) else None,
        "all_1way_nn_med_mm": round(float(np.median(da)), 3),
        "all_1way_nn_p90_mm": round(float(np.percentile(da, 90)), 3),
    }, d_mnn_cap, d_unm, da


def main():
    manifest = json.loads(MANIFEST.read_text())
    dl = json.loads(DL_AUDIT.read_text())
    pilot_pids = manifest["pilot_patients"]

    # Item 1b: 36-series spacing ratios & 26-patient summary + 2.5 mm split
    pilot_spacing_rows = []
    lookup_sep = {}
    for s in dl["series"]:
        sp = s["spacing_ras_zyx"]
        ratio = float(max(sp) / min(sp))
        do_sep = bool(ratio > 3.0)
        lookup_sep[(s["patient"], s["acq_idx"], s["cell"])] = (ratio, do_sep)
        pilot_spacing_rows.append({
            "patient": s["patient"], "acq": s["acq_idx"], "cell": s["cell"],
            "sz_mm": sp[0], "sy_mm": round(sp[1], 6), "sx_mm": round(sp[2], 6),
            "ratio_max_min": round(ratio, 3), "do_separate_z": do_sep,
        })

    manifest_sep_summary = []
    for cell in measure_a.CELLS:
        cnt, tot, ratios = 0, 0, []
        for pid, pdata in manifest["patients"].items():
            for acq in pdata["acquisitions"]:
                ser = acq["series"][cell]
                r = float(ser["thickness_norm"]) / float(ser["pixel_spacing"].split("\\")[0])
                ratios.append(r)
                tot += 1
                if r > 3.0:
                    cnt += 1
        manifest_sep_summary.append({
            "cell": cell, "n_sep_z": cnt, "n_total": tot,
            "ratio_min": round(min(ratios), 3), "ratio_max": round(max(ratios), 3),
        })

    df_mat_acq = pd.read_csv(ROOT / "results_pilot/measure_a/pairwise_match_per_acq.csv")
    df_sum_acq = pd.read_csv(ROOT / "results_pilot/measure_a/recon_summary_per_acq.csv")

    split_25_rows = []
    for _, r in df_mat_acq[df_mat_acq["pair"].isin(["1.25_LUNG__vs__2.5_LUNG", "1.25_LUNG__vs__2.5_STANDARD"])].iterrows():
        ratio_y, sep_y = lookup_sep[(r["patient"], int(r["acq"]), r["y"])]
        split_25_rows.append({
            "patient": r["patient"], "acq": int(r["acq"]), "pair": r["pair"],
            "target_ratio": round(ratio_y, 3), "target_do_sep_z": sep_y,
            "signed_loss_pct": round(float(r["signed_loss_pct"]), 3),
            "bin_<2.5_all_sym": round(float(r["bin_<2.5_all_sym"]), 4),
            "xy_bin_<2.5_all_rate": round(float(r["xy_bin_<2.5_all_rate"]), 4),
            "yx_bin_<2.5_all_rate": round(float(r["yx_bin_<2.5_all_rate"]), 4),
        })

    # Same-kernel 1.25_STANDARD -> 2.5_STANDARD loss (length difference directly isolates sxy/do_sep_z on STD)
    std_loss_rows = []
    for pid in pilot_pids:
        for acq_idx in (1, 2):
            r1 = df_sum_acq[(df_sum_acq["patient"] == pid) & (df_sum_acq["acq"] == acq_idx) & (df_sum_acq["cell"] == "1.25_STANDARD")].iloc[0]
            r2 = df_sum_acq[(df_sum_acq["patient"] == pid) & (df_sum_acq["acq"] == acq_idx) & (df_sum_acq["cell"] == "2.5_STANDARD")].iloc[0]
            ratio25, sep25 = lookup_sep[(pid, acq_idx, "2.5_STANDARD")]
            loss = (r1["intra_len_mm"] - r2["intra_len_mm"]) / r1["intra_len_mm"] * 100.0
            std_loss_rows.append({
                "patient": pid, "acq": acq_idx, "pair": "1.25_STANDARD__vs__2.5_STANDARD",
                "target_ratio": round(ratio25, 3), "target_do_sep_z": sep25,
                "signed_loss_pct": round(float(loss), 3),
            })

    # Item 3a (MNN cap & unmatched) + Item 3b (Demons Jacobian)
    tx_dir = ROOT / "results_pilot/measure_b/transforms"
    mnn_rows = []
    jac_rows = []

    for pid in pilot_pids:
        tx12 = measure_b.load_reg_bundle(tx_dir, pid, "1to2")
        tx21 = measure_b.load_reg_bundle(tx_dir, pid, "2to1")

        # 3b Jacobians
        for d, acq_fix in [("1to2", 1), ("2to1", 2)]:
            p_aff, p_disp = measure_b.reg_bundle_paths(tx_dir, pid, d)
            aff = sitk.ReadTransform(str(p_aff))
            det_a = float(np.linalg.det(np.array(aff.GetMatrix()).reshape(3, 3)))
            disp = sitk.ReadImage(str(p_disp))
            jdet = sitk.DisplacementFieldJacobianDeterminant(disp)
            arr = sitk.GetArrayViewFromImage(jdet)

            f291 = sitk.ReadImage(str(ROOT / "data_pilot/pred_291" / pid / f"acq{acq_fix}_1.25_LUNG_seg291.nii.gz"))
            f291 = sitk.Resample(f291, disp, sitk.Transform(), sitk.sitkNearestNeighbor, 0, f291.GetPixelID())
            lung = sitk.GetArrayViewFromImage((f291 >= 10) & (f291 <= 14)) > 0
            jl = arr[lung]
            jac_rows.append({
                "patient": pid, "dir": d, "det_aff": round(det_a, 4),
                "all_min": round(float(arr.min()), 4), "all_p01": round(float(np.percentile(arr, 1)), 4),
                "all_p50": round(float(np.percentile(arr, 50)), 4), "all_max": round(float(arr.max()), 4),
                "all_le0_vox": int((arr <= 0).sum()), "all_le0_pct": round(float((arr <= 0).mean() * 100.0), 4),
                "lung_vox": int(lung.sum()),
                "lung_min": round(float(jl.min()), 4), "lung_p01": round(float(np.percentile(jl, 1)), 4),
                "lung_p50": round(float(np.percentile(jl, 50)), 4), "lung_max": round(float(jl.max()), 4),
                "lung_le0_vox": int((jl <= 0).sum()), "lung_le0_pct": round(float((jl <= 0).mean() * 100.0), 4),
                "comp_min_approx": round(det_a * float(jl.min()), 4),
            })

        # 3a MNN two-way
        s1, sp1, aff1 = tree_world.load_ras_zyx(ROOT / "data_pilot/pred_117" / pid / "acq1_1.25_LUNG_seg117.nii.gz")
        s2, sp2, aff2 = tree_world.load_ras_zyx(ROOT / "data_pilot/pred_117" / pid / "acq2_1.25_LUNG_seg117.nii.gz")
        l1, _, _ = tree_world.load_ras_zyx(ROOT / "data_pilot/pred_291" / pid / "acq1_1.25_LUNG_seg291.nii.gz")
        l2, _, _ = tree_world.load_ras_zyx(ROOT / "data_pilot/pred_291" / pid / "acq2_1.25_LUNG_seg291.nii.gz")
        lung1, lung2 = (l1 >= 10) & (l1 <= 14), (l2 >= 10) & (l2 <= 14)
        for lbl, vtype in [(3, "art"), (4, "vein")]:
            _, b1 = tree_world.extract_peripheral_vessel_bifurcations(s1 == lbl, lung1, sp1, aff1, shell_mm=20.0)
            _, b2 = tree_world.extract_peripheral_vessel_bifurcations(s2 == lbl, lung2, sp2, aff2, shell_mm=20.0)
            b1m = measure_b.map_ras_points(b1, tx12)
            b2m = measure_b.map_ras_points(b2, tx21)
            r12, dm12, du12, da12 = eval_dir_mnn(b1m, b2)
            r21, dm21, du21, da21 = eval_dir_mnn(b2m, b1)
            mnn_rows.append({"patient": pid, "vessel": vtype, "dir": "1to2", **r12})
            mnn_rows.append({"patient": pid, "vessel": vtype, "dir": "2to1", **r21})
            d_all = np.concatenate([da12, da21])
            d_mnn = np.concatenate([dm12, dm21])
            d_unm = np.concatenate([du12, du21])
            mnn_rows.append({
                "patient": pid, "vessel": vtype, "dir": "pooled",
                "n_src": r12["n_src"] + r21["n_src"], "n_dst": r12["n_dst"] + r21["n_dst"],
                "n_mnn_cap15": len(d_mnn),
                "n_dropped_by_cap15": r12["n_dropped_by_cap15"] + r21["n_dropped_by_cap15"],
                "unmatched_pct": round(float(len(d_unm) / len(d_all) * 100.0), 2),
                "mnn_cap15_med_mm": round(float(np.median(d_mnn)), 3),
                "mnn_cap15_p90_mm": round(float(np.percentile(d_mnn, 90)), 3),
                "mnn_nocap_med_mm": None, "mnn_nocap_p90_mm": None,
                "unmatched_1way_nn_med_mm": round(float(np.median(d_unm)), 3),
                "unmatched_1way_nn_p90_mm": round(float(np.percentile(d_unm, 90)), 3),
                "all_1way_nn_med_mm": round(float(np.median(d_all)), 3),
                "all_1way_nn_p90_mm": round(float(np.percentile(d_all, 90)), 3),
            })

    # Item 3c: 6-recon total airway lumen volumes
    df_a_pat = pd.read_csv(ROOT / "results_pilot/measure_a/recon_summary_per_patient.csv")
    vol_rows = []
    for pid in pilot_pids:
        sub = df_a_pat[df_a_pat["patient"] == pid].set_index("cell")
        ref_raw = float(sub.loc["1.25_LUNG", "raw_lumen_ml"])
        ref_iso = float(sub.loc["1.25_LUNG", "tree_lumen_ml"])
        for cell in measure_a.CELLS:
            raw_ml = float(sub.loc[cell, "raw_lumen_ml"])
            iso_ml = float(sub.loc[cell, "tree_lumen_ml"])
            vol_rows.append({
                "patient": pid, "cell": cell,
                "raw_lumen_ml": round(raw_ml, 3),
                "raw_diff_vs_125L_pct": round((raw_ml - ref_raw) / ref_raw * 100.0, 2),
                "tree_lumen_ml": round(iso_ml, 3),
                "tree_diff_vs_125L_pct": round((iso_ml - ref_iso) / ref_iso * 100.0, 2),
            })

    out = {
        "item1b_pilot_spacing": pilot_spacing_rows,
        "item1b_manifest_26pat_sep_z": manifest_sep_summary,
        "item1b_pilot_25_split_vs_125L": split_25_rows,
        "item1b_pilot_25_split_std_only": std_loss_rows,
        "item3a_mnn_audit": mnn_rows,
        "item3b_demons_jacobian": jac_rows,
        "item3c_volumes_6recon": vol_rows,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print("Wrote", OUT_JSON)
    print("\n=== 1b STD-only 2.5mm loss (sep_z=False vs True) ===")
    print(pd.DataFrame(std_loss_rows).to_string(index=False))
    print("\n=== 3a Pooled MNN vs Unmatched vs All-1way ===")
    df_mnn = pd.DataFrame(mnn_rows)
    print(df_mnn[df_mnn["dir"] == "pooled"][[
        "patient", "vessel", "n_mnn_cap15", "n_dropped_by_cap15", "unmatched_pct",
        "mnn_cap15_med_mm", "unmatched_1way_nn_med_mm", "all_1way_nn_med_mm",
        "mnn_cap15_p90_mm", "all_1way_nn_p90_mm",
    ]].to_string(index=False))
    print("\n=== 3b Demons Jacobian Determinants ===")
    print(pd.DataFrame(jac_rows).to_string(index=False))
    print("\n=== 3c 6-Recon Total Airway Lumen Volumes ===")
    print(pd.DataFrame(vol_rows).to_string(index=False))


if __name__ == "__main__":
    main()

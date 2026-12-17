"""Measurement A: Within-scan 6-reconstruction stability in patient world RAS coordinates.

Checks:
1. Mandatory Pilot 3 coordinate sanity check (trachea world RAS distance between 1.25 LUNG and 1.25 STD).
2. Common physical RAS box clipping (shared xy-FOV and z-overlap across the 6 recons of each acquisition).
3. Patient-level aggregation (Acq1 & Acq2 averaged within patient, unit = patient).
4. Central (gen 0-1) vs Intrapulmonary (gen >= 2) separation; primary = centerline length & branch matching (tol=1.5 mm).
5. Two-way matching (X->Y, Y->X, symmetric S) in diameter bins, separating FOV-matched vs FOV-mismatched kernel pairs.
6. 5.0 mm reported purely as control benchmark; NEVER triggers decision.
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import tree_world

ROOT = Path("/Users/macmini/Downloads/rider-airway-audit")
MANIFEST = ROOT / "manifest_26patients.json"
PRED117_ROOT = ROOT / "data_pilot" / "pred_117"
OUT_DIR = ROOT / "results_pilot" / "measure_a"

CELLS = ["1.25_LUNG", "1.25_STANDARD", "2.5_LUNG", "2.5_STANDARD", "5.0_LUNG", "5.0_STANDARD"]
DIAM_BINS = [
    ("<1.5", 0.0, 1.5),
    ("1.5-2.0", 1.5, 2.0),
    ("2.0-3.0", 2.0, 3.0),
    ("3.0-5.0", 3.0, 5.0),
    (">=5.0", 5.0, 1e9),
    ("<2.5_all", 0.0, 2.5),
    ("all_intra", 0.0, 1e9),
]
TOL_MM = 1.5


def summarize_tree_metrics(branches, meta, raw_mask_vox, sp_zyx):
    raw_ml = float(raw_mask_vox) * float(np.prod(sp_zyx)) / 1000.0
    cen = [b for b in branches if b["gen"] in (0, 1)]
    intra = [b for b in branches if b["gen"] >= 2]
    unassigned = [b for b in branches if b["gen"] < 0]
    assert len(unassigned) == 0, f"Found {len(unassigned)} unassigned branches"

    gen_counts = {f"n_gen{g}": sum(1 for b in branches if b["gen"] == g) for g in range(6)}
    gen_counts["n_gen6plus"] = sum(1 for b in branches if b["gen"] >= 6)

    return {
        "raw_lumen_ml": raw_ml,
        "tree_lumen_ml": meta["mask_ml_iso"],
        "central_len_mm": sum(b["length_mm"] for b in cen),
        "intra_len_mm": sum(b["length_mm"] for b in intra),
        "total_len_mm": sum(b["length_mm"] for b in branches),
        "n_central": len(cen),
        "n_intra": len(intra),
        "n_intra_ge3mm": sum(1 for b in intra if b["length_mm"] >= 3.0),
        **gen_counts,
    }


def directional_match(src_branches, dst_branches, tol_mm=TOL_MM):
    """Match intrapulmonary src branches (length >= 3.0 mm) against ALL dst centerline points."""
    if not dst_branches:
        pts_dst = np.zeros((0, 3), dtype=np.float32)
    else:
        pts_dst = np.vstack([b["pts_ras"] for b in dst_branches])

    intra_src = [b for b in src_branches if b["gen"] >= 2 and b["length_mm"] >= 3.0]
    fracs_intra = tree_world.branch_hit_rate(intra_src, pts_dst, tol_mm=tol_mm)
    cen_src = [b for b in src_branches if b["gen"] in (0, 1) and b["length_mm"] >= 3.0]
    fracs_cen = tree_world.branch_hit_rate(cen_src, pts_dst, tol_mm=tol_mm)

    out = {
        "central_rate": float(np.mean([f >= 0.5 for f in fracs_cen])) if fracs_cen else float("nan"),
        "central_n": len(cen_src),
    }
    for bname, lo, hi in DIAM_BINS:
        hits = [f >= 0.5 for b, f in zip(intra_src, fracs_intra) if lo <= b["diam_mm"] < hi]
        out[f"bin_{bname}_n"] = len(hits)
        out[f"bin_{bname}_rate"] = float(np.mean(hits)) if hits else float("nan")
    return out


def two_way_match(b_x, b_y, tol_mm=TOL_MM):
    r_xy = directional_match(b_x, b_y, tol_mm=tol_mm)
    r_yx = directional_match(b_y, b_x, tol_mm=tol_mm)
    sym = {}
    for k in r_xy:
        if k.endswith("_rate"):
            vx, vy = r_xy[k], r_yx[k]
            if np.isfinite(vx) and np.isfinite(vy):
                sym[k.replace("_rate", "_sym")] = 0.5 * (vx + vy)
            elif np.isfinite(vx):
                sym[k.replace("_rate", "_sym")] = vx
            else:
                sym[k.replace("_rate", "_sym")] = vy
    return r_xy, r_yx, sym


def main(patient_ids=None, out_dir=None):
    out_dir = Path(out_dir) if out_dir is not None else OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text())
    if patient_ids is None:
        patient_ids = manifest["pilot_patients"]

    sanity_rows = []
    summary_rows = []
    match_rows = []

    for pid in patient_ids:
        pdata = manifest["patients"][pid]
        for acq_idx in (1, 2):
            loaded = {}
            for cell in CELLS:
                p = PRED117_ROOT / pid / f"acq{acq_idx}_{cell}_seg117.nii.gz"
                seg, sp, aff = tree_world.load_ras_zyx(p)
                lumen = (seg == 1).astype(np.uint8)
                loaded[cell] = (lumen, sp, aff)

            # Mandatory coordinate sanity check BEFORE clipping (full unclipped trachea alignment)
            b_lung_raw, _ = tree_world.analyse_airway_tree_world(*loaded["1.25_LUNG"])
            b_std_raw, _ = tree_world.analyse_airway_tree_world(*loaded["1.25_STANDARD"])
            tr_lung = np.vstack([b["pts_ras"] for b in b_lung_raw if b["gen"] == 0])
            tr_std = np.vstack([b["pts_ras"] for b in b_std_raw if b["gen"] == 0])
            # Evaluate on overlapping z range of the two tracheas so differing neck extent doesn't inflate p90
            z_lo = max(tr_lung[:, 2].min(), tr_std[:, 2].min()) + 2.0
            z_hi = min(tr_lung[:, 2].max(), tr_std[:, 2].max()) - 2.0
            tr_l_ov = tr_lung[(tr_lung[:, 2] >= z_lo) & (tr_lung[:, 2] <= z_hi)]
            tr_s_ov = tr_std[(tr_std[:, 2] >= z_lo) & (tr_std[:, 2] <= z_hi)]
            d_ls, _ = cKDTree(tr_s_ov).query(tr_l_ov)
            d_sl, _ = cKDTree(tr_l_ov).query(tr_s_ov)
            tr_dists = np.concatenate([d_ls, d_sl])
            sanity_rows.append({
                "patient": pid, "acq": acq_idx,
                "trachea_med_mm": round(float(np.median(tr_dists)), 4),
                "trachea_p90_mm": round(float(np.percentile(tr_dists, 90)), 4),
                "lung_shape": list(loaded["1.25_LUNG"][0].shape),
                "std_shape": list(loaded["1.25_STANDARD"][0].shape),
            })

            # Common physical RAS box across all 6 series of this acquisition
            box_min, box_max = tree_world.common_physical_box(
                [(loaded[c][0].shape, loaded[c][2]) for c in CELLS]
            )

            trees = {}
            for cell in CELLS:
                lumen, sp, aff = loaded[cell]
                clipped = tree_world.clip_mask_to_box(lumen, aff, box_min, box_max)
                br, meta = tree_world.analyse_airway_tree_world(clipped, sp, aff)
                trees[cell] = (br, meta, int(clipped.sum()), sp)
                met = summarize_tree_metrics(br, meta, clipped.sum(), sp)
                summary_rows.append({
                    "patient": pid, "acq": acq_idx, "cell": cell,
                    "box_z_mm": round(float(box_max[2] - box_min[2]), 2),
                    "box_xy_mm": [round(float(box_max[0] - box_min[0]), 2), round(float(box_max[1] - box_min[1]), 2)],
                    **met,
                })

            # Pairwise two-way matching vs 1.25_LUNG, plus 2.5_LUNG vs 2.5_STANDARD
            pairs_to_eval = [
                ("1.25_LUNG", "1.25_STANDARD", pdata["fov_match"][f"1.25_acq{acq_idx}"]),
                ("1.25_LUNG", "2.5_LUNG", pdata["acquisitions"][acq_idx - 1]["series"]["1.25_LUNG"]["diameter_mm"]
                                          == pdata["acquisitions"][acq_idx - 1]["series"]["2.5_LUNG"]["diameter_mm"]),
                ("1.25_LUNG", "2.5_STANDARD", False),
                ("1.25_LUNG", "5.0_LUNG", pdata["acquisitions"][acq_idx - 1]["series"]["1.25_LUNG"]["diameter_mm"]
                                          == pdata["acquisitions"][acq_idx - 1]["series"]["5.0_LUNG"]["diameter_mm"]),
                ("1.25_LUNG", "5.0_STANDARD", False),
                ("2.5_LUNG", "2.5_STANDARD", pdata["fov_match"][f"2.5_acq{acq_idx}"]),
            ]
            for cx, cy, fov_ok in pairs_to_eval:
                bx, mx, _, _ = trees[cx]
                by, my, _, _ = trees[cy]
                r_xy, r_yx, sym = two_way_match(bx, by, tol_mm=TOL_MM)
                lx = sum(b["length_mm"] for b in bx if b["gen"] >= 2)
                ly = sum(b["length_mm"] for b in by if b["gen"] >= 2)
                vx = mx["mask_ml_iso"]
                vy = my["mask_ml_iso"]
                rec = {
                    "patient": pid, "acq": acq_idx, "pair": f"{cx}__vs__{cy}",
                    "x": cx, "y": cy, "fov_matched_acq": bool(fov_ok),
                    "len_x_mm": round(lx, 2), "len_y_mm": round(ly, 2),
                    "signed_loss_pct": round((lx - ly) / lx * 100.0, 3) if lx > 0 else float("nan"),
                    "sym_diff_pct": round(abs(lx - ly) / (0.5 * (lx + ly)) * 100.0, 3) if (lx + ly) > 0 else float("nan"),
                    "vol_x_ml": round(vx, 3), "vol_y_ml": round(vy, 3),
                    "vol_signed_loss_pct": round((vx - vy) / vx * 100.0, 3) if vx > 0 else float("nan"),
                }
                for k, v in r_xy.items():
                    rec[f"xy_{k}"] = v
                for k, v in r_yx.items():
                    rec[f"yx_{k}"] = v
                for k, v in sym.items():
                    rec[k] = v
                match_rows.append(rec)

    df_san = pd.DataFrame(sanity_rows)
    df_sum = pd.DataFrame(summary_rows)
    df_mat = pd.DataFrame(match_rows)

    df_san.to_csv(out_dir / "trachea_coord_sanity.csv", index=False)
    df_sum.to_csv(out_dir / "recon_summary_per_acq.csv", index=False)
    df_mat.to_csv(out_dir / "pairwise_match_per_acq.csv", index=False)

    # Patient-level averages (unit = patient)
    num_cols_sum = [c for c in df_sum.columns if df_sum[c].dtype.kind in "fi" and c != "acq"]
    df_sum_pat = df_sum.groupby(["patient", "cell"], as_index=False)[num_cols_sum].mean()
    df_sum_pat.to_csv(out_dir / "recon_summary_per_patient.csv", index=False)

    num_cols_mat = [c for c in df_mat.columns if df_mat[c].dtype.kind in "fi" and c != "acq"]
    df_mat_pat = df_mat.groupby(["patient", "pair", "x", "y"], as_index=False)[num_cols_mat].mean()
    df_mat_pat["fov_matched_both"] = df_mat_pat.apply(
        lambda r: (
            manifest["patients"][r["patient"]]["fov_match"]["1.25_both"]
            if r["pair"] == "1.25_LUNG__vs__1.25_STANDARD" else
            manifest["patients"][r["patient"]]["fov_match"]["2.5_both"]
            if r["pair"] == "2.5_LUNG__vs__2.5_STANDARD" else
            manifest["patients"][r["patient"]]["fov_match"]["thick_125_25_both"]
            if r["pair"] == "1.25_LUNG__vs__2.5_LUNG" else
            False
        ),
        axis=1,
    )
    df_mat_pat.to_csv(out_dir / "pairwise_match_per_patient.csv", index=False)

    print("=== Trachea World-RAS Coordinate Sanity Check ===")
    print(df_san.to_string(index=False))
    assert (df_san["trachea_med_mm"] < 1.0).all(), "Coordinate sanity check failed!"
    print("\n=== Patient-Level Measurement A Summary (mean of Acq1 & Acq2 per patient) ===")
    cols_show = ["patient", "pair", "signed_loss_pct", "sym_diff_pct", "bin_<2.5_all_sym", "xy_bin_<2.5_all_rate", "yx_bin_<2.5_all_rate", "bin_1.5-2.0_sym", "bin_2.0-3.0_sym"]
    print(df_mat_pat[cols_show].round(3).to_string(index=False))


if __name__ == "__main__":
    pids = sys.argv[1].split(",") if len(sys.argv) > 1 and sys.argv[1] else None
    odir = sys.argv[2] if len(sys.argv) > 2 else None
    main(pids, odir)

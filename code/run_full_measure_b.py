"""Full-cohort Measurement B using frozen v2 Demons registration + Control-Direct [1.0, 0.703125, 0.703125] masks.

Enforces Protocol Amendment 1 & 2:
- All 26 patients analyzed identically (streaming per-patient cache; temporary displacement fields freed immediately).
- Primary B cohort & decision = unseen23; 3 pilot patients reported separately; all26 as sensitivity.
- Dual-zone registration gate evaluated per patient; gate-failing patients excluded from overlap decision and reported as "alt sınır".
- Computes full Demons Jacobian determinant audit and MNN unmatched bifurcation diagnostics.
"""
import gc
import json
import os
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy.spatial import cKDTree

import control_common_grid
import measure_a
import measure_b
import tree_world

ROOT = Path("/Users/macmini/Downloads/rider-airway-audit")
MANIFEST = ROOT / "manifest_26patients.json"
PILOT_NIFTI = ROOT / "data_pilot" / "nifti"
FULL_NIFTI = ROOT / "data_full" / "nifti"
PILOT_291 = ROOT / "data_pilot" / "pred_291"
FULL_291 = ROOT / "data_full" / "pred_291"
FULL_117_COMMON = ROOT / "data_full" / "pred_117_common"
PILOT_TX_DIR = ROOT / "results_pilot" / "measure_b" / "transforms"

OUT_DIR = ROOT / "results_full" / "measure_b"
CACHE_DIR = OUT_DIR / "cache"
TREE_CACHE_DIR = OUT_DIR / "acq1_trees"
TX_OUT_DIR = OUT_DIR / "transforms"


def get_ct_path(pid: str, acq: int, pilot_set: set) -> Path:
    base = PILOT_NIFTI if pid in pilot_set else FULL_NIFTI
    return base / pid / f"acq{acq}_1.25_LUNG.nii.gz"


def get_seg291_path(pid: str, acq: int, pilot_set: set) -> Path:
    base = PILOT_291 if pid in pilot_set else FULL_291
    return base / pid / f"acq{acq}_1.25_LUNG_seg291.nii.gz"


def jacobian_audit(disp_img: sitk.Image, aff: sitk.Transform, seg291_native_path: Path):
    det_a = float(np.linalg.det(np.array(aff.GetMatrix()).reshape(3, 3)))
    jdet = sitk.DisplacementFieldJacobianDeterminant(disp_img)
    arr = sitk.GetArrayViewFromImage(jdet)
    f291 = sitk.ReadImage(str(seg291_native_path))
    f291 = sitk.Resample(f291, disp_img, sitk.Transform(), sitk.sitkNearestNeighbor, 0, f291.GetPixelID())
    lung = sitk.GetArrayViewFromImage((f291 >= 10) & (f291 <= 14)) > 0
    jl = arr[lung]
    return {
        "det_aff": round(det_a, 4),
        "all_min": round(float(arr.min()), 4),
        "all_p01": round(float(np.percentile(arr, 1)), 4),
        "all_le0_vox": int((arr <= 0).sum()),
        "lung_vox": int(lung.sum()),
        "lung_min": round(float(jl.min()), 4),
        "lung_p01": round(float(np.percentile(jl, 1)), 4),
        "lung_le0_vox": int((jl <= 0).sum()),
        "lung_le0_pct": round(float((jl <= 0).mean() * 100.0), 6),
    }


def eval_mnn_full(src_pts: np.ndarray, dst_pts: np.ndarray, max_mm: float = 15.0):
    if len(src_pts) == 0 or len(dst_pts) == 0:
        return np.array([], float), np.array([], float), np.array([], float), 0, 0
    ta, tb = cKDTree(src_pts), cKDTree(dst_pts)
    da, ia = tb.query(src_pts)
    db, ib = ta.query(dst_pts)
    is_mnn_nocap = np.array([ib[j] == i for i, j in enumerate(ia)], dtype=bool)
    is_mnn_cap = is_mnn_nocap & (da <= max_mm)
    n_dropped = int((is_mnn_nocap & (da > max_mm)).sum())
    return da[is_mnn_cap], da[~is_mnn_cap], da, int(is_mnn_cap.sum()), n_dropped


def calc_rc(sub_df: pd.DataFrame, c1: str, c2: str) -> dict:
    if len(sub_df) == 0:
        return {"n": 0, "sw": None, "rc": None, "median": None, "rc_pct": None}
    diffs = sub_df[c2].to_numpy(dtype=float) - sub_df[c1].to_numpy(dtype=float)
    sw = float(np.sqrt(np.mean((diffs ** 2) / 2.0)))
    rc = float(1.96 * np.sqrt(2.0) * sw)
    med = float(np.median(0.5 * (sub_df[c1].to_numpy(dtype=float) + sub_df[c2].to_numpy(dtype=float))))
    rc_pct = float(rc / med * 100.0) if med > 0 else float("nan")
    return {"n": int(len(sub_df)), "sw": round(sw, 4), "rc": round(rc, 4), "median": round(med, 4), "rc_pct": round(rc_pct, 2)}


def process_patient(pid: str, pdata: dict, pilot_set: set):
    cache_p = CACHE_DIR / f"{pid}.json"
    tree1_p = TREE_CACHE_DIR / f"{pid}_acq1.pkl"
    if cache_p.exists() and tree1_p.exists():
        return json.loads(cache_p.read_text())

    cohort = "pilot3" if pid in pilot_set else "unseen23"
    ct_paths = {acq: get_ct_path(pid, acq, pilot_set) for acq in (1, 2)}
    seg291_paths = {acq: get_seg291_path(pid, acq, pilot_set) for acq in (1, 2)}
    seg117_paths = {acq: FULL_117_COMMON / pid / f"acq{acq}_1.25_LUNG_common117.nii.gz" for acq in (1, 2)}

    fov1 = float(pdata["acquisitions"][0]["series"]["1.25_LUNG"]["diameter_mm"])
    fov2 = float(pdata["acquisitions"][1]["series"]["1.25_LUNG"]["diameter_mm"])
    delta_fov_pct = abs(fov2 - fov1) / (0.5 * (fov1 + fov2)) * 100.0

    # Wait until Control-Direct 1.25_LUNG predictions exist for this patient
    for acq in (1, 2):
        assert seg117_paths[acq].exists(), f"Missing {seg117_paths[acq]}"
        assert seg291_paths[acq].exists(), f"Missing {seg291_paths[acq]}"

    data = {}
    for acq in (1, 2):
        seg117, sp117, aff117 = tree_world.load_ras_zyx(seg117_paths[acq])
        seg291_nat, sp291_nat, _ = tree_world.load_ras_zyx(seg291_paths[acq])
        lung_nat = (seg291_nat >= 10) & (seg291_nat <= 14)
        lung_vol_l = float(lung_nat.sum()) * float(np.prod(sp291_nat)) / 1e6

        # Resample Dataset291 lobes NN onto Control-Direct [1.0, 0.703125, 0.703125] grid
        s117_sitk = sitk.ReadImage(str(seg117_paths[acq]))
        assert np.array_equal(sitk.GetArrayViewFromImage(s117_sitk), seg117)
        s291_sitk = sitk.ReadImage(str(seg291_paths[acq]))
        s291_on_117 = sitk.Resample(s291_sitk, s117_sitk, sitk.Transform(), sitk.sitkNearestNeighbor, 0, s291_sitk.GetPixelID())
        seg291_zyx = sitk.GetArrayFromImage(s291_on_117)
        lung_mask_117 = (seg291_zyx >= 10) & (seg291_zyx <= 14)

        lumen = (seg117 == 1).astype(np.uint8)
        br, meta = control_common_grid.analyse_airway_direct_grid(lumen, sp117, aff117)
        # Extract carina_ras from gen 0 trachea distal end
        gen0 = [b for b in br if b["gen"] == 0]
        if gen0:
            b0 = max(gen0, key=lambda b: b["length_mm"])
            meta["carina_ras"] = b0["pts_ras"][int(np.argmin(b0["pts_ras"][:, 2]))].tolist()

        measure_b.assign_lobes(br, seg291_zyx, sp117, aff117)
        art_skel, art_bif = tree_world.extract_peripheral_vessel_bifurcations(
            seg117 == 3, lung_mask_117, sp117, aff117, shell_mm=20.0
        )
        vein_skel, vein_bif = tree_world.extract_peripheral_vessel_bifurcations(
            seg117 == 4, lung_mask_117, sp117, aff117, shell_mm=20.0
        )
        box_min, box_max = tree_world.physical_box_from_shape(seg117.shape, aff117)
        vox_ml = float(np.prod(sp117)) / 1000.0
        data[acq] = {
            "branches": br, "meta": meta, "lung_vol_l": lung_vol_l,
            "art_skel": art_skel, "art_bif": art_bif,
            "vein_skel": vein_skel, "vein_bif": vein_bif,
            "raw_lumen_ml": float(lumen.sum()) * vox_ml,
            "z_min": float(box_min[2]), "z_max": float(box_max[2]),
        }

    # Save light Acq1 tree for cross-patient chance baseline
    with open(tree1_p, "wb") as fh:
        pickle.dump({"branches": data[1]["branches"], "carina_ras": data[1]["meta"]["carina_ras"]}, fh)

    v1, v2 = data[1]["lung_vol_l"], data[2]["lung_vol_l"]
    delta_v_lung_pct = abs(v2 - v1) / (0.5 * (v1 + v2)) * 100.0
    stratum = "B_temiz" if delta_v_lung_pct <= 15.0 else "B_nefes"

    m1 = measure_a.summarize_tree_metrics(data[1]["branches"], data[1]["meta"], 0, np.ones(3))
    m2 = measure_a.summarize_tree_metrics(data[2]["branches"], data[2]["meta"], 0, np.ones(3))
    tot_rec = {
        "patient": pid, "cohort": cohort, "stratum": stratum,
        "dt_s": pdata["dt_seconds"],
        "lung_vol1_L": round(v1, 4), "lung_vol2_L": round(v2, 4),
        "delta_v_lung_pct": round(delta_v_lung_pct, 2),
        "fov1_mm": fov1, "fov2_mm": fov2, "delta_fov_pct": round(delta_fov_pct, 2),
        "intra_len1_mm": round(m1["intra_len_mm"], 2), "intra_len2_mm": round(m2["intra_len_mm"], 2),
        "intra_len_diff_pct": round((m2["intra_len_mm"] - m1["intra_len_mm"]) / (0.5 * (m1["intra_len_mm"] + m2["intra_len_mm"])) * 100.0, 2),
        "central_len1_mm": round(m1["central_len_mm"], 2), "central_len2_mm": round(m2["central_len_mm"], 2),
        "lumen1_ml": round(data[1]["raw_lumen_ml"], 3), "lumen2_ml": round(data[2]["raw_lumen_ml"], 3),
        "n_intra1": m1["n_intra"], "n_intra2": m2["n_intra"],
        "n_gen2_1": m1["n_gen2"], "n_gen2_2": m2["n_gen2"],
        "n_gen3_1": m1["n_gen3"], "n_gen3_2": m2["n_gen3"],
        "n_gen4_1": m1["n_gen4"], "n_gen4_2": m2["n_gen4"],
        "n_gen5_1": m1["n_gen5"], "n_gen5_2": m2["n_gen5"],
        "n_gen6p_1": m1["n_gen6plus"], "n_gen6p_2": m2["n_gen6plus"],
    }

    # Frozen v2 intensity-only registration in both directions (reuse pilot v2 bundles if present, else compute & free disp)
    t0 = time.time()
    tx_objs = {}
    jac_recs = []
    for d, acq_f, acq_m in [("1to2", 1, 2), ("2to1", 2, 1)]:
        if pid in pilot_set and measure_b.has_reg_bundle(PILOT_TX_DIR, pid, d):
            p_aff_pil, p_disp_pil = measure_b.reg_bundle_paths(PILOT_TX_DIR, pid, d)
            aff_d = sitk.ReadTransform(str(p_aff_pil))
            disp_f32 = sitk.ReadImage(str(p_disp_pil))
            tx_objs[d] = sitk.CompositeTransform([aff_d, sitk.DisplacementFieldTransform(sitk.Cast(disp_f32, sitk.sitkVectorFloat64))])
            j_info = jacobian_audit(disp_f32, aff_d, seg291_paths[acq_f])
            sitk.WriteTransform(aff_d, str(TX_OUT_DIR / f"{pid}_tx{d}_aff.tfm"))
            del disp_f32
        else:
            comp_d, aff_d, disp_f32, _ = measure_b.register_ct_intensity(
                ct_paths[acq_f], ct_paths[acq_m], seg291_paths[acq_f], seg291_paths[acq_m]
            )
            sitk.WriteTransform(aff_d, str(TX_OUT_DIR / f"{pid}_tx{d}_aff.tfm"))
            j_info = jacobian_audit(disp_f32, aff_d, seg291_paths[acq_f])
            tx_objs[d] = comp_d
            del disp_f32
        j_info.update({"patient": pid, "cohort": cohort, "dir": d})
        jac_recs.append(j_info)
        if j_info["lung_le0_vox"] > 0:
            print(f"WARNING negative/zero lung Jacobian in {pid} {d}: {j_info}", flush=True)
    reg_s = time.time() - t0
    tx12, tx21 = tx_objs["1to2"], tx_objs["2to1"]

    # Dual-zone registration gates + full MNN diagnostics
    c1_pts = np.vstack([b["pts_ras"] for b in data[1]["branches"] if b["diam_mm"] >= 4.0])
    c2_pts = np.vstack([b["pts_ras"] for b in data[2]["branches"] if b["diam_mm"] >= 4.0])
    t1_pts = np.vstack([b["pts_ras"] for b in data[1]["branches"] if b["diam_mm"] >= 3.0])
    t2_pts = np.vstack([b["pts_ras"] for b in data[2]["branches"] if b["diam_mm"] >= 3.0])
    c1_m = measure_b.map_ras_points(c1_pts, tx12)
    c2_m = measure_b.map_ras_points(c2_pts, tx21)
    d_cen = np.concatenate([measure_b.nearest_distances(c1_m, t2_pts), measure_b.nearest_distances(c2_m, t1_pts)])

    c1_m_ov = c1_m[(c1_m[:, 2] >= data[2]["z_min"] + 2.0) & (c1_m[:, 2] <= data[2]["z_max"] - 2.0)]
    c2_m_ov = c2_m[(c2_m[:, 2] >= data[1]["z_min"] + 2.0) & (c2_m[:, 2] <= data[1]["z_max"] - 2.0)]
    d_cen_ov = np.concatenate([measure_b.nearest_distances(c1_m_ov, t2_pts), measure_b.nearest_distances(c2_m_ov, t1_pts)])

    art1_m, art2_m = measure_b.map_ras_points(data[1]["art_bif"], tx12), measure_b.map_ras_points(data[2]["art_bif"], tx21)
    dam12, dau12, daa12, na12, da_drop12 = eval_mnn_full(art1_m, data[2]["art_bif"])
    dam21, dau21, daa21, na21, da_drop21 = eval_mnn_full(art2_m, data[1]["art_bif"])
    d_art_mnn = np.concatenate([dam12, dam21])
    d_art_unm = np.concatenate([dau12, dau21])
    d_art_all = np.concatenate([daa12, daa21])
    d_art_skel = np.concatenate([
        measure_b.nearest_distances(measure_b.map_ras_points(data[1]["art_skel"], tx12), data[2]["art_skel"]),
        measure_b.nearest_distances(measure_b.map_ras_points(data[2]["art_skel"], tx21), data[1]["art_skel"]),
    ])

    vein1_m, vein2_m = measure_b.map_ras_points(data[1]["vein_bif"], tx12), measure_b.map_ras_points(data[2]["vein_bif"], tx21)
    dvm12, dvu12, dva12, nv12, dv_drop12 = eval_mnn_full(vein1_m, data[2]["vein_bif"])
    dvm21, dvu21, dva21, nv21, dv_drop21 = eval_mnn_full(vein2_m, data[1]["vein_bif"])
    d_vein_mnn = np.concatenate([dvm12, dvm21])
    d_vein_unm = np.concatenate([dvu12, dvu21])
    d_vein_all = np.concatenate([dva12, dva21])
    d_vein_skel = np.concatenate([
        measure_b.nearest_distances(measure_b.map_ras_points(data[1]["vein_skel"], tx12), data[2]["vein_skel"]),
        measure_b.nearest_distances(measure_b.map_ras_points(data[2]["vein_skel"], tx21), data[1]["vein_skel"]),
    ])

    d_periph_mnn = np.concatenate([d_art_mnn, d_vein_mnn])
    cen_med, cen_p90 = float(np.median(d_cen)), float(np.percentile(d_cen, 90))
    cen_zov_med = float(np.median(d_cen_ov)) if len(d_cen_ov) else float("nan")
    cen_zov_p90 = float(np.percentile(d_cen_ov, 90)) if len(d_cen_ov) else float("nan")
    per_med = float(np.median(d_periph_mnn)) if len(d_periph_mnn) else float("nan")
    per_p90 = float(np.percentile(d_periph_mnn, 90)) if len(d_periph_mnn) else float("nan")
    gate_cen_ok = bool((cen_med <= 1.5) and (cen_p90 <= 3.0))
    gate_per_ok = bool((per_med <= 1.0) and (per_p90 <= 2.5))

    art_bif_avg = 0.5 * (len(data[1]["art_bif"]) + len(data[2]["art_bif"]))
    vein_bif_avg = 0.5 * (len(data[1]["vein_bif"]) + len(data[2]["vein_bif"]))
    art_mnn_avg = 0.5 * (na12 + na21)
    vein_mnn_avg = 0.5 * (nv12 + nv21)

    gate_rec = {
        "patient": pid, "cohort": cohort, "stratum": stratum,
        "delta_v_lung_pct": round(delta_v_lung_pct, 2), "delta_fov_pct": round(delta_fov_pct, 2),
        "reg_seconds_both": round(reg_s, 1),
        "cen_med_mm": round(cen_med, 3), "cen_p90_mm": round(cen_p90, 3),
        "cen_zov_med_mm": round(cen_zov_med, 3), "cen_zov_p90_mm": round(cen_zov_p90, 3),
        "gate_cen_ok": gate_cen_ok,
        "art_bif_n1": len(data[1]["art_bif"]), "art_bif_n2": len(data[2]["art_bif"]),
        "art_mnn_n": round(art_mnn_avg, 1), "art_mnn_match_rate": round(art_mnn_avg / art_bif_avg, 4) if art_bif_avg > 0 else float("nan"),
        "art_dropped_cap15": da_drop12 + da_drop21,
        "art_mnn_med_mm": round(float(np.median(d_art_mnn)), 3) if len(d_art_mnn) else float("nan"),
        "art_mnn_p90_mm": round(float(np.percentile(d_art_mnn, 90)), 3) if len(d_art_mnn) else float("nan"),
        "art_unmatched_1way_med_mm": round(float(np.median(d_art_unm)), 3) if len(d_art_unm) else float("nan"),
        "art_all_1way_med_mm": round(float(np.median(d_art_all)), 3) if len(d_art_all) else float("nan"),
        "art_skel_med_mm": round(float(np.median(d_art_skel)), 3) if len(d_art_skel) else float("nan"),
        "art_skel_p90_mm": round(float(np.percentile(d_art_skel, 90)), 3) if len(d_art_skel) else float("nan"),
        "vein_bif_n1": len(data[1]["vein_bif"]), "vein_bif_n2": len(data[2]["vein_bif"]),
        "vein_mnn_n": round(vein_mnn_avg, 1), "vein_mnn_match_rate": round(vein_mnn_avg / vein_bif_avg, 4) if vein_bif_avg > 0 else float("nan"),
        "vein_dropped_cap15": dv_drop12 + dv_drop21,
        "vein_mnn_med_mm": round(float(np.median(d_vein_mnn)), 3) if len(d_vein_mnn) else float("nan"),
        "vein_mnn_p90_mm": round(float(np.percentile(d_vein_mnn, 90)), 3) if len(d_vein_mnn) else float("nan"),
        "vein_unmatched_1way_med_mm": round(float(np.median(d_vein_unm)), 3) if len(d_vein_unm) else float("nan"),
        "vein_all_1way_med_mm": round(float(np.median(d_vein_all)), 3) if len(d_vein_all) else float("nan"),
        "vein_skel_med_mm": round(float(np.median(d_vein_skel)), 3) if len(d_vein_skel) else float("nan"),
        "vein_skel_p90_mm": round(float(np.percentile(d_vein_skel, 90)), 3) if len(d_vein_skel) else float("nan"),
        "periph_mnn_med_mm": round(per_med, 3), "periph_mnn_p90_mm": round(per_p90, 3),
        "gate_per_ok": gate_per_ok, "both_gates_ok": bool(gate_cen_ok and gate_per_ok),
    }

    # Two-way branch overlap + 15 mm own-tree shift baseline
    b1_mapped = measure_b.map_branches(data[1]["branches"], tx12)
    b2_mapped = measure_b.map_branches(data[2]["branches"], tx21)
    ov12 = measure_b.eval_overlap_bins(b1_mapped, data[2]["branches"], tol_mm=1.5)
    ov21 = measure_b.eval_overlap_bins(b2_mapped, data[1]["branches"], tol_mm=1.5)

    shifts = np.array([[15,0,0], [-15,0,0], [0,15,0], [0,-15,0], [0,0,15], [0,0,-15]], dtype=np.float32)
    shift_vals = []
    for sh in shifts:
        b1_sh = [{**b, "pts_ras": b["pts_ras"] + sh[None, :]} for b in b1_mapped]
        b2_sh = [{**b, "pts_ras": b["pts_ras"] + sh[None, :]} for b in b2_mapped]
        s12 = measure_b.eval_overlap_bins(b1_sh, data[2]["branches"], tol_mm=1.5)["bin_<2.0_all_rate"]
        s21 = measure_b.eval_overlap_bins(b2_sh, data[1]["branches"], tol_mm=1.5)["bin_<2.0_all_rate"]
        if np.isfinite(s12) and np.isfinite(s21):
            shift_vals.append(0.5 * (s12 + s21))
    chance_shift15 = float(np.mean(shift_vals)) if shift_vals else float("nan")

    ov_rec = {
        "patient": pid, "cohort": cohort, "stratum": stratum,
        "delta_v_lung_pct": round(delta_v_lung_pct, 2), "delta_fov_pct": round(delta_fov_pct, 2),
        "gate_cen_ok": gate_cen_ok, "gate_per_ok": gate_per_ok,
        "both_gates_ok": bool(gate_cen_ok and gate_per_ok),
        "chance_shift15_lt2": round(chance_shift15, 4),
    }
    for k in ov12:
        if k.endswith("_rate"):
            base = k.replace("_rate", "")
            v12, v21 = ov12[k], ov21[k]
            ov_rec[f"fwd_{base}"] = v12
            ov_rec[f"rev_{base}"] = v21
            ov_rec[f"sym_{base}"] = 0.5 * (v12 + v21) if (np.isfinite(v12) and np.isfinite(v21)) else float("nan")
        elif k.endswith("_n"):
            ov_rec[f"n1_{k}"] = ov12[k]
            ov_rec[f"n2_{k}"] = ov21[k]

    del tx12, tx21, tx_objs, data
    gc.collect()

    out = {"tot": tot_rec, "gate": gate_rec, "ov": ov_rec, "jac": jac_recs}
    tmp_cache = CACHE_DIR / f"{pid}.tmp.json"
    tmp_cache.write_text(json.dumps(out) + "\n")
    tmp_cache.replace(cache_p)
    print(
        f"[{cohort}] {pid} | dV={delta_v_lung_pct:.1f}% ({stratum}) | "
        f"cen={cen_med:.3f}/{cen_p90:.3f} | periph={per_med:.3f}/{per_p90:.3f} | "
        f"gates={gate_cen_ok and gate_per_ok} | sym<2={ov_rec['sym_bin_<2.0_all']:.3f} | {reg_s:.1f}s",
        flush=True,
    )
    return out


def main():
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(8)
    for d in (OUT_DIR, CACHE_DIR, TREE_CACHE_DIR, TX_OUT_DIR):
        d.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(MANIFEST.read_text())
    pilot_set = set(manifest["pilot_patients"])
    all_pids = sorted(manifest["patients"].keys())
    assert len(all_pids) == 26

    results = []
    for pid in all_pids:
        results.append(process_patient(pid, manifest["patients"][pid], pilot_set))

    # Cross-patient carina-aligned chance baseline across all 26 Acq1 trees
    acq1_trees = {}
    for pid in all_pids:
        with open(TREE_CACHE_DIR / f"{pid}_acq1.pkl", "rb") as fh:
            acq1_trees[pid] = pickle.load(fh)

    tot_rows = [r["tot"] for r in results]
    gate_rows = [r["gate"] for r in results]
    ov_rows = [r["ov"] for r in results]
    jac_rows = [j for r in results for j in r["jac"]]

    for row in ov_rows:
        pid = row["patient"]
        c_dst = acq1_trees[pid]["carina_ras"]
        cross_vals = []
        for other_pid in all_pids:
            if other_pid == pid:
                continue
            c_src = acq1_trees[other_pid]["carina_ras"]
            if c_src is None or c_dst is None:
                continue
            delta = np.array(c_dst, dtype=np.float32) - np.array(c_src, dtype=np.float32)
            b_other_sh = [{**b, "pts_ras": b["pts_ras"] + delta[None, :]} for b in acq1_trees[other_pid]["branches"]]
            r_c = measure_b.eval_overlap_bins(b_other_sh, acq1_trees[pid]["branches"], tol_mm=1.5)["bin_<2.0_all_rate"]
            if np.isfinite(r_c):
                cross_vals.append(r_c)
        chance_cross = float(np.mean(cross_vals)) if cross_vals else float("nan")
        chance_max = float(np.nanmax([row["chance_shift15_lt2"], chance_cross]))
        row["chance_cross_lt2"] = round(chance_cross, 4) if np.isfinite(chance_cross) else float("nan")
        row["chance_max_lt2"] = round(chance_max, 4)
        row["excess_above_chance_pp"] = round((row["sym_bin_<2.0_all"] - chance_max) * 100.0, 2)

    df_tot = pd.DataFrame(tot_rows)
    df_gate = pd.DataFrame(gate_rows)
    df_ov = pd.DataFrame(ov_rows)
    df_jac = pd.DataFrame(jac_rows)

    df_tot.to_csv(OUT_DIR / "b_alignment_free_totals_26.csv", index=False)
    df_gate.to_csv(OUT_DIR / "b_registration_gates_26.csv", index=False)
    df_ov.to_csv(OUT_DIR / "b_branch_overlap_26.csv", index=False)
    df_jac.to_csv(OUT_DIR / "b_demons_jacobians_26.csv", index=False)

    # Cohort subsets per Amendment 1 & 2
    df_unseen_tot = df_tot[df_tot["cohort"] == "unseen23"]
    df_unseen_temiz_tot = df_unseen_tot[df_unseen_tot["stratum"] == "B_temiz"]
    df_pilot_tot = df_tot[df_tot["cohort"] == "pilot3"]
    df_all_temiz_tot = df_tot[df_tot["stratum"] == "B_temiz"]

    rc_summary = {
        "unseen23_all": {m: calc_rc(df_unseen_tot, c1, c2) for m, c1, c2 in [("intra_len_mm", "intra_len1_mm", "intra_len2_mm"), ("n_intra", "n_intra1", "n_intra2"), ("lumen_ml", "lumen1_ml", "lumen2_ml")]},
        "unseen23_B_temiz": {m: calc_rc(df_unseen_temiz_tot, c1, c2) for m, c1, c2 in [("intra_len_mm", "intra_len1_mm", "intra_len2_mm"), ("n_intra", "n_intra1", "n_intra2"), ("lumen_ml", "lumen1_ml", "lumen2_ml")]},
        "pilot3_separate": {m: calc_rc(df_pilot_tot, c1, c2) for m, c1, c2 in [("intra_len_mm", "intra_len1_mm", "intra_len2_mm"), ("n_intra", "n_intra1", "n_intra2"), ("lumen_ml", "lumen1_ml", "lumen2_ml")]},
        "all26_sensitivity": {m: calc_rc(df_tot, c1, c2) for m, c1, c2 in [("intra_len_mm", "intra_len1_mm", "intra_len2_mm"), ("n_intra", "n_intra1", "n_intra2"), ("lumen_ml", "lumen1_ml", "lumen2_ml")]},
        "all26_B_temiz_sensitivity": {m: calc_rc(df_all_temiz_tot, c1, c2) for m, c1, c2 in [("intra_len_mm", "intra_len1_mm", "intra_len2_mm"), ("n_intra", "n_intra1", "n_intra2"), ("lumen_ml", "lumen1_ml", "lumen2_ml")]},
    }

    # Evaluate locked Measurement B decision STRICTLY on unseen23 (Amendment 1)
    un_temiz_pass = df_ov[(df_ov["cohort"] == "unseen23") & (df_ov["stratum"] == "B_temiz") & (df_ov["both_gates_ok"])]
    un_temiz_fail = df_ov[(df_ov["cohort"] == "unseen23") & (df_ov["stratum"] == "B_temiz") & (~df_ov["both_gates_ok"])]
    un_nefes = df_ov[(df_ov["cohort"] == "unseen23") & (df_ov["stratum"] == "B_nefes")]
    pil_pass = df_ov[(df_ov["cohort"] == "pilot3") & (df_ov["stratum"] == "B_temiz") & (df_ov["both_gates_ok"])]
    pil_fail = df_ov[(df_ov["cohort"] == "pilot3") & (df_ov["stratum"] == "B_temiz") & (~df_ov["both_gates_ok"])]

    n_temiz_unseen = int((df_unseen_tot["stratum"] == "B_temiz").sum())
    n_pass = len(un_temiz_pass)
    rc_pct_primary = rc_summary["unseen23_B_temiz"]["intra_len_mm"]["rc_pct"]
    s_med = float(un_temiz_pass["sym_bin_<2.0_all"].median()) * 100.0 if n_pass else float("nan")
    ex_med = float(un_temiz_pass["excess_above_chance_pp"].median()) if n_pass else float("nan")

    if rc_pct_primary is not None and rc_pct_primary >= 20.0:
        b_durum, b_reason = "KARARSIZ", f"Alignment-free RC% ({rc_pct_primary:.2f}%) >= 20%"
    elif n_pass < 15:
        b_durum, b_reason = "SONUÇSUZ", f"n(unseen23 B_temiz & both_gates_ok) = {n_pass} < 15"
    elif s_med < 55.0:
        b_durum, b_reason = "KARARSIZ", f"n_pass={n_pass} >= 15 and median S_rep,ince ({s_med:.2f}%) < 55%"
    elif rc_pct_primary < 12.0 and s_med >= 75.0 and ex_med >= 45.0:
        b_durum, b_reason = "KARARLI", f"n_pass={n_pass}>=15, RC%={rc_pct_primary:.2f}%<12%, S_rep,ince={s_med:.2f}%>=75%, excess={ex_med:.2f}pp>=45pp"
    else:
        b_durum, b_reason = "ARA / SONUÇSUZ", f"Intermediate/low-contrast zone (RC%={rc_pct_primary:.2f}%, S={s_med:.2f}%, excess={ex_med:.2f}pp)"

    decision = {
        "primary_cohort": "unseen23 (Amendment 1 Sec 2b)",
        "B_durum": b_durum,
        "B_reason": b_reason,
        "unseen23_counts": {
            "total": int(len(df_unseen_tot)),
            "B_temiz": n_temiz_unseen,
            "B_nefes": int(len(un_nefes)),
            "B_temiz_gate_pass": int(n_pass),
            "B_temiz_gate_fail_alt_sinir": int(len(un_temiz_fail)),
            "gate_fail_pct_among_B_temiz": round(len(un_temiz_fail) / max(n_temiz_unseen, 1) * 100.0, 2),
        },
        "unseen23_B_temiz_gate_pass_stats": {
            "sym_lt2_median_pct": round(s_med, 2) if n_pass else None,
            "sym_lt2_min_pct": round(float(un_temiz_pass["sym_bin_<2.0_all"].min()) * 100.0, 2) if n_pass else None,
            "sym_lt2_max_pct": round(float(un_temiz_pass["sym_bin_<2.0_all"].max()) * 100.0, 2) if n_pass else None,
            "excess_median_pp": round(ex_med, 2) if n_pass else None,
        },
        "unseen23_alt_sinir_gate_fail_stats": {
            "n": int(len(un_temiz_fail)),
            "patients": un_temiz_fail["patient"].tolist(),
            "sym_lt2_median_pct": round(float(un_temiz_fail["sym_bin_<2.0_all"].median()) * 100.0, 2) if len(un_temiz_fail) else None,
        },
        "pilot3_separate": {
            "n_gate_pass": int(len(pil_pass)),
            "n_gate_fail_alt_sinir": int(len(pil_fail)),
            "pass_sym_lt2_pct": [round(float(v) * 100.0, 2) for v in pil_pass["sym_bin_<2.0_all"]],
            "fail_alt_sinir_sym_lt2_pct": [round(float(v) * 100.0, 2) for v in pil_fail["sym_bin_<2.0_all"]],
        },
        "jacobian_max_lung_le0_vox": int(df_jac["lung_le0_vox"].max()),
        "rc_summary": rc_summary,
    }
    (OUT_DIR / "b_decision_summary.json").write_text(json.dumps(decision, indent=2) + "\n")
    print("\n=== Full Cohort Measurement B Decision Summary ===")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()

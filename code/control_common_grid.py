"""Control arm (Item 1d-1e): Resample Acq1 1.25_LUNG, 2.5_LUNG, 5.0_LUNG (9 pilot series)
using standard 3D trilinear interpolation (SimpleITK sitkLinear, order=1) onto a shared
[1.0, 0.703125, 0.703125] mm (z, y, x) grid matching Dataset117 plans.json spacing.

nnU-Net's internal resampling (and separate-z order_z=0 path) is completely bypassed.
Evaluates both:
- Control-Direct: skeletonization, EDT, and length directly on the [1.0, 0.703125, 0.703125] grid
- Control-Iso05: downstream iso=0.5 mm skeletonization on the common-grid prediction
and compares side-by-side against the Old Path (native spacing -> nnU-Net internal resampling -> iso=0.5).
"""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import networkx as nx
import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch
from nnunetv2.preprocessing.resampling.default_resampling import compute_new_shape, get_do_separate_z
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skan import Skeleton, summarize
from skimage.morphology import skeletonize

import measure_a
import run_inference
import tree_world

ROOT = Path("/Users/macmini/Downloads/rider-airway-audit")
MANIFEST = ROOT / "manifest_26patients.json"
NIFTI_ROOT = ROOT / "data_pilot" / "nifti"
PRED117_ROOT = ROOT / "data_pilot" / "pred_117"
OUT_ROOT = ROOT / "results_pilot" / "control_common_grid"
PRED_OUT = OUT_ROOT / "pred_117"
LOG_PATH = OUT_ROOT / "control_inference_log.jsonl"

CTRL_CELLS = ["1.25_LUNG", "2.5_LUNG", "5.0_LUNG"]
SP_XYZ = (0.703125, 0.703125, 1.0)
SP_ZYX = np.array([1.0, 0.703125, 0.703125], dtype=float)


def build_common_ref_from_125(ct125_path: Path):
    """Create canonical-RAS reference sitk.Image and affine spanning Acq1 1.25_LUNG at [1.0, 0.703125, 0.703125] mm."""
    arr125, _, aff125 = tree_world.load_ras_zyx(ct125_path)
    box_min, box_max = tree_world.physical_box_from_shape(arr125.shape, aff125)
    size_xyz = [int(np.floor((box_max[k] - box_min[k]) / SP_XYZ[k])) + 1 for k in range(3)]

    ref = sitk.Image(size_xyz, sitk.sitkFloat32)
    ref.SetSpacing(SP_XYZ)
    ref.SetDirection((-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0))
    ref.SetOrigin((-float(box_min[0]), -float(box_min[1]), float(box_min[2])))

    affine_common = np.array([
        [SP_XYZ[0], 0.0, 0.0, float(box_min[0])],
        [0.0, SP_XYZ[1], 0.0, float(box_min[1])],
        [0.0, 0.0, SP_XYZ[2], float(box_min[2])],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=float)

    # Mandatory exact RAS vs LPS origin/corner check
    flip = np.array([-1.0, -1.0, 1.0])
    for ix, iy, iz in [(0, 0, 0), (size_xyz[0] - 1, size_xyz[1] - 1, size_xyz[2] - 1)]:
        lps = np.array(ref.TransformIndexToPhysicalPoint([int(ix), int(iy), int(iz)]))
        ras_sitk = lps * flip
        ras_aff = (affine_common @ np.array([ix, iy, iz, 1.0]))[:3]
        assert np.allclose(ras_sitk, ras_aff, atol=1e-4), (ras_sitk, ras_aff)

    return ref, affine_common


def analyse_airway_direct_grid(mask_zyx: np.ndarray, sp_zyx: np.ndarray, affine_ras: np.ndarray,
                               margin_mm: float = 5.0, spur_factor: float = 1.5, min_spur_mm: float = 1.0):
    """Extract airway tree directly on mask_zyx's native [1.0, 0.703125, 0.703125] grid (NO 0.5 mm resampling)."""
    mask = mask_zyx > 0
    idx = np.argwhere(mask)
    if len(idx) == 0:
        return [], {"n_skel_px": 0, "mask_ml_iso": 0.0, "root_z_ras": float("nan"), "carina_ras": None}

    lo = np.maximum(idx.min(0) - np.ceil(margin_mm / sp_zyx).astype(int), 0)
    hi = np.minimum(idx.max(0) + np.ceil(margin_mm / sp_zyx).astype(int) + 1, mask.shape)
    m = tree_world.largest_component(mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]])
    edt = ndi.distance_transform_edt(m, sampling=tuple(sp_zyx)).astype(np.float32)
    skel = skeletonize(m)

    sk = Skeleton(skel, spacing=tuple(sp_zyx))
    for _ in range(3):
        df = summarize(sk, separator="_")
        drop = []
        for i, row in df.iterrows():
            if int(row["branch_type"]) != 1:
                continue
            src = np.array([row[f"image_coord_src_{k}"] for k in range(3)])
            dst = np.array([row[f"image_coord_dst_{k}"] for k in range(3)])
            e_src = edt[tuple(np.clip(np.round(src).astype(int), 0, np.array(edt.shape) - 1))]
            e_dst = edt[tuple(np.clip(np.round(dst).astype(int), 0, np.array(edt.shape) - 1))]
            r_j = max(e_src, e_dst)
            if row["branch_distance"] < max(spur_factor * r_j, min_spur_mm):
                drop.append(i)
        if not drop:
            break
        sk = sk.prune_paths(drop)

    df = summarize(sk, separator="_")
    min_sp = float(np.min(sp_zyx))

    def grid_to_ras(coords_zyx):
        vox_zyx = lo[None, :] + coords_zyx
        vox_xyz1 = np.column_stack([vox_zyx[:, 2], vox_zyx[:, 1], vox_zyx[:, 0], np.ones(len(vox_zyx))])
        return (affine_ras @ vox_xyz1.T).T[:, :3].astype(np.float32)

    branches = []
    G = nx.MultiGraph()
    for i, row in df.iterrows():
        coords = sk.path_coordinates(i)
        n = len(coords)
        e = edt[tuple(np.clip(np.round(coords).astype(int), 0, np.array(edt.shape) - 1).T)]
        a, b = int(np.floor(0.2 * n)), int(np.ceil(0.8 * n))
        core = e[a:b] if b - a >= 1 else e
        diam = max(2.0 * float(np.median(core)) - min_sp, min_sp)
        pts_ras = grid_to_ras(coords)
        if len(pts_ras) >= 2:
            len_mm = float(np.sum(np.linalg.norm(np.diff(pts_ras, axis=0), axis=1)))
        else:
            len_mm = float(row["branch_distance"])
        br = {
            "bid": int(i),
            "src": int(row["node_id_src"]),
            "dst": int(row["node_id_dst"]),
            "type": int(row["branch_type"]),
            "length_mm": len_mm,
            "diam_mm": diam,
            "pts_ras": pts_ras,
        }
        branches.append(br)
        G.add_edge(br["src"], br["dst"], key=br["bid"])

    deg = dict(G.degree())
    comp = max(nx.connected_components(G), key=len)
    endpoints = [
        b for b in branches
        if (deg.get(b["src"], 0) == 1 or deg.get(b["dst"], 0) == 1) and b["src"] in comp
    ]

    def top_z_ras(b):
        return float(b["pts_ras"][:, 2].max())

    if endpoints:
        root_br = max(endpoints, key=top_z_ras)
        root_node = root_br["src"] if deg[root_br["src"]] == 1 else root_br["dst"]
    else:
        root_br = max(branches, key=top_z_ras)
        root_node = root_br["src"]

    node_depth = {root_node: 0}
    gen = {}
    frontier = [root_node]
    by_node = {}
    for b in branches:
        by_node.setdefault(b["src"], []).append(b)
        by_node.setdefault(b["dst"], []).append(b)
    while frontier:
        nxt = []
        for nd in frontier:
            for b in by_node.get(nd, []):
                if b["bid"] in gen:
                    continue
                gen[b["bid"]] = node_depth[nd]
                other = b["dst"] if b["src"] == nd else b["src"]
                if other not in node_depth:
                    node_depth[other] = node_depth[nd] + 1
                    nxt.append(other)
        frontier = nxt

    for b in branches:
        b["gen"] = gen.get(b["bid"], -1)

    vox_ml = float(np.prod(sp_zyx)) / 1000.0
    meta = {
        "n_skel_px": int(skel.sum()),
        "mask_ml_native": float(mask.sum()) * vox_ml,
        "mask_ml_iso": float(m.sum()) * vox_ml,
        "root_z_ras": top_z_ras(root_br),
        "carina_ras": None,
    }
    return branches, meta


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    PRED_OUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text())
    pilot_pids = manifest["pilot_patients"]

    assert not bool(get_do_separate_z(SP_ZYX))
    device_name = "mps" if torch.backends.mps.is_available() else "cpu"
    pred117 = run_inference.make_predictor(run_inference.MODEL117_DIR, device_name)
    assert list(pred117.configuration_manager.spacing) == list(SP_ZYX), pred117.configuration_manager.spacing

    # 1. Resample & infer all 9 Acq1 series on shared [1.0, 0.703125, 0.703125] grid
    refs = {}
    prep_verified = False
    for pid in pilot_pids:
        (PRED_OUT / pid).mkdir(parents=True, exist_ok=True)
        ct125_p = NIFTI_ROOT / pid / "acq1_1.25_LUNG.nii.gz"
        ref_img, affine_common = build_common_ref_from_125(ct125_p)
        refs[pid] = affine_common

        for cell in CTRL_CELLS:
            out_p = PRED_OUT / pid / f"acq1_{cell}_common117.nii.gz"
            if out_p.exists():
                continue
            ct_in = sitk.Clamp(sitk.ReadImage(str(NIFTI_ROOT / pid / f"acq1_{cell}.nii.gz"), sitk.sitkFloat32),
                               sitk.sitkFloat32, -1024.0, 1e6)
            ct_res = sitk.Resample(ct_in, ref_img, sitk.Transform(), sitk.sitkLinear, -1024.0, sitk.sitkFloat32)
            arr_zyx = sitk.GetArrayFromImage(ct_res)

            # Verify nnU-Net internal resampling is completely bypassed
            new_shape = tuple(int(v) for v in compute_new_shape(arr_zyx.shape, SP_ZYX, SP_ZYX))
            assert new_shape == tuple(arr_zyx.shape), (arr_zyx.shape, new_shape)
            if not prep_verified:
                prep = pred117.configuration_manager.preprocessor_class(verbose=False)
                _, _, props_chk = prep.run_case_npy(
                    arr_zyx[None], None, {"spacing": [float(v) for v in SP_ZYX]},
                    pred117.plans_manager, pred117.configuration_manager, pred117.dataset_json,
                )
                assert tuple(props_chk["shape_after_cropping_and_before_resampling"]) == tuple(arr_zyx.shape), props_chk
                assert tuple(props_chk["shape_before_cropping"]) == tuple(arr_zyx.shape), props_chk
                print(f"Verified nnU-Net preprocessor skip on {pid} {cell}: shape={arr_zyx.shape}", flush=True)
                prep_verified = True

            t0 = time.time()
            seg = pred117.predict_single_npy_array(arr_zyx[None], {"spacing": [float(v) for v in SP_ZYX]})
            if device_name == "mps":
                torch.mps.empty_cache()
            dt = time.time() - t0
            seg_u8 = np.asarray(seg, dtype=np.uint8)
            assert int((seg_u8 == 1).sum()) > 100, (pid, cell, int((seg_u8 == 1).sum()))
            tree_world.save_ras_zyx(seg_u8, affine_common, out_p, dtype=np.uint8)

            rec = {
                "patient": pid, "acq": 1, "cell": cell, "shape_zyx": list(arr_zyx.shape),
                "sp_zyx": [float(v) for v in SP_ZYX], "device": device_name,
                "seconds": round(dt, 2), "airway_vox": int((seg_u8 == 1).sum()),
            }
            with open(LOG_PATH, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)

    del pred117
    if device_name == "mps":
        torch.mps.empty_cache()

    # 2. Compare Control-Direct ([1.0, 0.703125, 0.703125]) and Control-Iso05 vs Old Path on exact Acq1 physical box
    df_old_sum = pd.read_csv(ROOT / "results_pilot/measure_a/recon_summary_per_acq.csv")
    df_old_mat = pd.read_csv(ROOT / "results_pilot/measure_a/pairwise_match_per_acq.csv")

    sum_rows = []
    comp_rows = []
    for pid in pilot_pids:
        # Exact same Acq1 common physical box across all 6 native Acq1 series used in measure_a.py
        native_shapes_affs = []
        for cell_6 in measure_a.CELLS:
            p_old = PRED117_ROOT / pid / f"acq1_{cell_6}_seg117.nii.gz"
            arr6, _, aff6 = tree_world.load_ras_zyx(p_old)
            native_shapes_affs.append((arr6.shape, aff6))
        box_min, box_max = tree_world.common_physical_box(native_shapes_affs)

        trees = {"Control-Direct": {}, "Control-Iso05": {}}
        for cell in CTRL_CELLS:
            seg, sp, aff = tree_world.load_ras_zyx(PRED_OUT / pid / f"acq1_{cell}_common117.nii.gz")
            assert np.allclose(sp, SP_ZYX, atol=1e-6)
            lumen = (seg == 1).astype(np.uint8)
            clipped = tree_world.clip_mask_to_box(lumen, aff, box_min, box_max)

            br_dir, meta_dir = analyse_airway_direct_grid(clipped, sp, aff)
            br_iso, meta_iso = tree_world.analyse_airway_tree_world(clipped, sp, aff, iso=0.5)
            trees["Control-Direct"][cell] = (br_dir, meta_dir, int(clipped.sum()), sp)
            trees["Control-Iso05"][cell] = (br_iso, meta_iso, int(clipped.sum()), sp)

            for arm_name, (br, meta, vox, sp_v) in [
                ("Control-Direct", trees["Control-Direct"][cell]),
                ("Control-Iso05", trees["Control-Iso05"][cell]),
            ]:
                m = measure_a.summarize_tree_metrics(br, meta, vox, sp_v)
                sum_rows.append({"patient": pid, "arm": arm_name, "cell": cell, **m})

            old_r = df_old_sum[(df_old_sum["patient"] == pid) & (df_old_sum["acq"] == 1) & (df_old_sum["cell"] == cell)].iloc[0]
            sum_rows.append({
                "patient": pid, "arm": "Old-Path", "cell": cell,
                "raw_lumen_ml": float(old_r["raw_lumen_ml"]),
                "tree_lumen_ml": float(old_r["tree_lumen_ml"]),
                "central_len_mm": float(old_r["central_len_mm"]),
                "intra_len_mm": float(old_r["intra_len_mm"]),
                "total_len_mm": float(old_r["total_len_mm"]),
                "n_central": int(old_r["n_central"]),
                "n_intra": int(old_r["n_intra"]),
                "n_intra_ge3mm": int(old_r["n_intra_ge3mm"]),
            })

        # Verify trachea coordinate sanity on common grid (1.25_LUNG vs 2.5_LUNG)
        tr_125 = np.vstack([b["pts_ras"] for b in trees["Control-Direct"]["1.25_LUNG"][0] if b["gen"] == 0])
        tr_250 = np.vstack([b["pts_ras"] for b in trees["Control-Direct"]["2.5_LUNG"][0] if b["gen"] == 0])
        z_lo = max(tr_125[:, 2].min(), tr_250[:, 2].min()) + 2.0
        z_hi = min(tr_125[:, 2].max(), tr_250[:, 2].max()) - 2.0
        d_tr, _ = cKDTree(tr_250[(tr_250[:, 2] >= z_lo) & (tr_250[:, 2] <= z_hi)]).query(
            tr_125[(tr_125[:, 2] >= z_lo) & (tr_125[:, 2] <= z_hi)]
        )
        tr_med = float(np.median(d_tr))
        assert tr_med < 1.0, (pid, tr_med)
        print(f"Control grid trachea sanity {pid} (1.25_LUNG vs 2.5_LUNG): med={tr_med:.4f} mm", flush=True)

        for cy in ("2.5_LUNG", "5.0_LUNG"):
            pair = f"1.25_LUNG__vs__{cy}"
            for arm_name in ("Control-Direct", "Control-Iso05"):
                bx, mx, _, _ = trees[arm_name]["1.25_LUNG"]
                by, my, _, _ = trees[arm_name][cy]
                r_xy, r_yx, sym = measure_a.two_way_match(bx, by, tol_mm=measure_a.TOL_MM)
                lx = sum(b["length_mm"] for b in bx if b["gen"] >= 2)
                ly = sum(b["length_mm"] for b in by if b["gen"] >= 2)
                comp_rows.append({
                    "patient": pid, "acq": 1, "pair": pair, "arm": arm_name,
                    "len_125_mm": round(lx, 2), "len_thick_mm": round(ly, 2),
                    "signed_loss_pct": round((lx - ly) / lx * 100.0, 2),
                    "vol_125_ml": round(mx["mask_ml_iso"], 2), "vol_thick_ml": round(my["mask_ml_iso"], 2),
                    "xy_lt25_rate": round(r_xy["bin_<2.5_all_rate"], 4),
                    "yx_lt25_rate": round(r_yx["bin_<2.5_all_rate"], 4),
                    "sym_lt25": round(sym["bin_<2.5_all_sym"], 4),
                    "sym_lt15": round(sym["bin_<1.5_sym"], 4),
                    "sym_15_20": round(sym["bin_1.5-2.0_sym"], 4),
                    "sym_all_intra": round(sym["bin_all_intra_sym"], 4),
                })

            old_m = df_old_mat[(df_old_mat["patient"] == pid) & (df_old_mat["acq"] == 1) & (df_old_mat["pair"] == pair)].iloc[0]
            comp_rows.append({
                "patient": pid, "acq": 1, "pair": pair, "arm": "Old-Path",
                "len_125_mm": round(float(old_m["len_x_mm"]), 2),
                "len_thick_mm": round(float(old_m["len_y_mm"]), 2),
                "signed_loss_pct": round(float(old_m["signed_loss_pct"]), 2),
                "vol_125_ml": round(float(old_m["vol_x_ml"]), 2),
                "vol_thick_ml": round(float(old_m["vol_y_ml"]), 2),
                "xy_lt25_rate": round(float(old_m["xy_bin_<2.5_all_rate"]), 4),
                "yx_lt25_rate": round(float(old_m["yx_bin_<2.5_all_rate"]), 4),
                "sym_lt25": round(float(old_m["bin_<2.5_all_sym"]), 4),
                "sym_lt15": round(float(old_m["bin_<1.5_sym"]), 4),
                "sym_15_20": round(float(old_m["bin_1.5-2.0_sym"]), 4),
                "sym_all_intra": round(float(old_m["bin_all_intra_sym"]), 4),
            })

    df_sum = pd.DataFrame(sum_rows)
    df_comp = pd.DataFrame(comp_rows).sort_values(["pair", "patient", "arm"])
    df_sum.to_csv(OUT_ROOT / "control_summary_acq1.csv", index=False)
    df_comp.to_csv(OUT_ROOT / "control_vs_old_acq1.csv", index=False)
    print("\n=== Control Arm vs Old Path (Acq1, 1.25_LUNG vs 2.5_LUNG / 5.0_LUNG) ===")
    print(df_comp.to_string(index=False))


if __name__ == "__main__":
    main()

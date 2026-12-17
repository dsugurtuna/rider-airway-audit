"""Two-phase Dataset117 Control-Direct inference across all 26 patients on [1.0, 0.703125, 0.703125] mm grid.

Phases:
- --phase 125_only: infer missing 1.25_LUNG (Acq1/2) across all 26 patients (enables Measurement B).
- --phase rest: infer remaining 7 cells per acq (1.25_STD, 2.5_LUNG, 2.5_STD, 5.0_LUNG, 5.0_STD,
  plus in-memory synth_2.5_LUNG and synth_5.0_LUNG for Measurement C).
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import SimpleITK as sitk
import torch
from nnunetv2.preprocessing.resampling.default_resampling import compute_new_shape, get_do_separate_z

import control_common_grid
import run_inference
import tree_world

ROOT = Path("/Users/macmini/Downloads/rider-airway-audit")
MANIFEST = ROOT / "manifest_26patients.json"
PILOT_NIFTI = ROOT / "data_pilot" / "nifti"
FULL_NIFTI = ROOT / "data_full" / "nifti"
PILOT_CTRL_PRED = ROOT / "results_pilot" / "control_common_grid" / "pred_117"
OUT_PRED = ROOT / "data_full" / "pred_117_common"
LOG_PATH = ROOT / "data_full" / "inference_117_common.jsonl"

SP_ZYX = control_common_grid.SP_ZYX
REST_REAL_CELLS = ["1.25_STANDARD", "2.5_LUNG", "2.5_STANDARD", "5.0_LUNG", "5.0_STANDARD"]


def check_free_gib(min_gib: float = 25.0) -> None:
    free_gib = shutil.disk_usage(ROOT).free / (1024.0 ** 3)
    if free_gib < min_gib:
        raise RuntimeError(f"Low free disk space: {free_gib:.2f} GiB < {min_gib:.1f} GiB")


def nifti_path(pid: str, acq_idx: int, cell: str, pilot_set: set) -> Path:
    base = PILOT_NIFTI if pid in pilot_set else FULL_NIFTI
    return base / pid / f"acq{acq_idx}_{cell}.nii.gz"


def sitk_from_canonical_ras_zyx(arr_zyx: np.ndarray, affine_ras: np.ndarray) -> sitk.Image:
    """Convert canonical-RAS (z, y, x) float32 array and diagonal RAS affine into SimpleITK LPS Image."""
    assert np.allclose(affine_ras[:3, :3], np.diag(np.diag(affine_ras[:3, :3])), atol=1e-5), affine_ras
    assert np.all(np.diag(affine_ras[:3, :3]) > 0), affine_ras
    img = sitk.GetImageFromArray(np.maximum(arr_zyx, -1024.0).astype(np.float32))
    img.SetSpacing((float(affine_ras[0, 0]), float(affine_ras[1, 1]), float(affine_ras[2, 2])))
    img.SetDirection((-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0))
    img.SetOrigin((-float(affine_ras[0, 3]), -float(affine_ras[1, 3]), float(affine_ras[2, 3])))
    flip = np.array([-1.0, -1.0, 1.0])
    nz, ny, nx = arr_zyx.shape
    for ix, iy, iz in [(0, 0, 0), (nx - 1, ny - 1, nz - 1)]:
        lps = np.array(img.TransformIndexToPhysicalPoint([int(ix), int(iy), int(iz)]))
        ras_aff = (affine_ras @ np.array([ix, iy, iz, 1.0]))[:3]
        assert np.allclose(lps * flip, ras_aff, atol=1e-4), (lps * flip, ras_aff)
    return img


def sync_existing_pilot_control_preds(pilot_pids: list, pilot_set: set) -> None:
    """Copy the 9 already-inferred pilot Acq1 LUNG common-grid predictions after verifying grid & masks."""
    for pid in pilot_pids:
        (OUT_PRED / pid).mkdir(parents=True, exist_ok=True)
        _, ref_aff = control_common_grid.build_common_ref_from_125(nifti_path(pid, 1, "1.25_LUNG", pilot_set))
        for cell in ("1.25_LUNG", "2.5_LUNG", "5.0_LUNG"):
            src = PILOT_CTRL_PRED / pid / f"acq1_{cell}_common117.nii.gz"
            dst = OUT_PRED / pid / f"acq1_{cell}_common117.nii.gz"
            if src.exists() and not dst.exists():
                seg, sp, aff = tree_world.load_ras_zyx(src)
                assert np.allclose(sp, SP_ZYX, atol=1e-6), sp
                assert np.allclose(aff, ref_aff, atol=1e-4), (aff, ref_aff)
                assert (seg == 1).sum() > 100 and (seg == 3).sum() > 100 and (seg == 4).sum() > 100
                tmp = OUT_PRED / pid / f"acq1_{cell}_common117.tmp.nii.gz"
                shutil.copy2(src, tmp)
                tmp.replace(dst)
                print(f"Synced existing pilot control pred: {dst.name}", flush=True)


def run_one_ct_sitk(pred117, ct_sitk: sitk.Image, ref_img: sitk.Image, affine_common: np.ndarray,
                    out_path: Path, pid: str, acq_idx: int, cell: str, kind: str, device_name: str,
                    prep_checked: list) -> None:
    ct_res = sitk.Resample(ct_sitk, ref_img, sitk.Transform(), sitk.sitkLinear, -1024.0, sitk.sitkFloat32)
    arr_zyx = sitk.GetArrayFromImage(ct_res)

    new_shape = tuple(int(v) for v in compute_new_shape(arr_zyx.shape, SP_ZYX, SP_ZYX))
    assert new_shape == tuple(arr_zyx.shape), (arr_zyx.shape, new_shape)
    if not prep_checked[0]:
        prep = pred117.configuration_manager.preprocessor_class(verbose=False)
        _, _, props = prep.run_case_npy(
            arr_zyx[None], None, {"spacing": [float(v) for v in SP_ZYX]},
            pred117.plans_manager, pred117.configuration_manager, pred117.dataset_json,
        )
        assert tuple(props["shape_before_cropping"]) == tuple(arr_zyx.shape)
        assert tuple(props["shape_after_cropping_and_before_resampling"]) == tuple(arr_zyx.shape)
        print(f"Verified nnU-Net skip-resampling on {pid} acq{acq_idx} {cell}: shape={arr_zyx.shape}", flush=True)
        prep_checked[0] = True

    t0 = time.time()
    seg = pred117.predict_single_npy_array(arr_zyx[None], {"spacing": [float(v) for v in SP_ZYX]})
    if device_name == "mps":
        torch.mps.empty_cache()
    dt = time.time() - t0
    seg_u8 = np.asarray(seg, dtype=np.uint8)

    air_v = int((seg_u8 == 1).sum())
    wall_v = int((seg_u8 == 2).sum())
    art_v = int((seg_u8 == 3).sum())
    vein_v = int((seg_u8 == 4).sum())
    assert air_v > 100 and art_v > 100 and vein_v > 100, (pid, acq_idx, cell, air_v, art_v, vein_v)

    tmp_path = out_path.with_name(out_path.name.replace(".nii.gz", ".tmp.nii.gz"))
    tree_world.save_ras_zyx(seg_u8, affine_common, tmp_path, dtype=np.uint8)
    tmp_path.replace(out_path)

    rec = {
        "model": "Dataset117_ControlDirect", "kind": kind, "patient": pid, "acq": acq_idx,
        "cell": cell, "shape_zyx": list(arr_zyx.shape),
        "sp_zyx": [float(v) for v in SP_ZYX], "device": device_name, "seconds": round(dt, 2),
        "airway_vox": air_v, "wall_vox": wall_v, "artery_vox": art_v, "vein_vox": vein_v,
    }
    with open(LOG_PATH, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["125_only", "rest"], required=True)
    args = parser.parse_args()

    check_free_gib(25.0)
    assert not bool(get_do_separate_z(SP_ZYX))
    manifest = json.loads(MANIFEST.read_text())
    pilot_pids = manifest["pilot_patients"]
    pilot_set = set(pilot_pids)
    all_pids = sorted(manifest["patients"].keys())
    assert len(all_pids) == 26

    OUT_PRED.mkdir(parents=True, exist_ok=True)
    sync_existing_pilot_control_preds(pilot_pids, pilot_set)

    device_name = "mps" if torch.backends.mps.is_available() else "cpu"
    pred117 = run_inference.make_predictor(run_inference.MODEL117_DIR, device_name)
    assert list(pred117.configuration_manager.spacing) == list(SP_ZYX), pred117.configuration_manager.spacing
    prep_checked = [False]

    for pid in all_pids:
        (OUT_PRED / pid).mkdir(parents=True, exist_ok=True)
        for acq_idx in (1, 2):
            p125 = nifti_path(pid, acq_idx, "1.25_LUNG", pilot_set)

            if args.phase == "125_only":
                out_125 = OUT_PRED / pid / f"acq{acq_idx}_1.25_LUNG_common117.nii.gz"
                if out_125.exists():
                    continue
                check_free_gib(25.0)
                ref_img, aff_common = control_common_grid.build_common_ref_from_125(p125)
                ct_sitk = sitk.Clamp(sitk.ReadImage(str(p125), sitk.sitkFloat32), sitk.sitkFloat32, -1024.0, 1e6)
                run_one_ct_sitk(
                    pred117, ct_sitk, ref_img, aff_common, out_125,
                    pid, acq_idx, "1.25_LUNG", "real", device_name, prep_checked,
                )
                continue

            # args.phase == "rest"
            need_real = [
                c for c in REST_REAL_CELLS
                if not (OUT_PRED / pid / f"acq{acq_idx}_{c}_common117.nii.gz").exists()
            ]
            need_synth = [
                (k, tag) for k, tag in [(2, "synth_2.5_LUNG"), (4, "synth_5.0_LUNG")]
                if not (OUT_PRED / pid / f"acq{acq_idx}_{tag}_common117.nii.gz").exists()
            ]
            if not need_real and not need_synth:
                continue

            check_free_gib(25.0)
            ref_img, aff_common = control_common_grid.build_common_ref_from_125(p125)

            for cell in need_real:
                p_in = nifti_path(pid, acq_idx, cell, pilot_set)
                out_p = OUT_PRED / pid / f"acq{acq_idx}_{cell}_common117.nii.gz"
                ct_sitk = sitk.Clamp(sitk.ReadImage(str(p_in), sitk.sitkFloat32), sitk.sitkFloat32, -1024.0, 1e6)
                run_one_ct_sitk(
                    pred117, ct_sitk, ref_img, aff_common, out_p,
                    pid, acq_idx, cell, "real", device_name, prep_checked,
                )

            if need_synth:
                ct125_zyx, sp125_zyx, aff125_ras = tree_world.load_ras_zyx(p125)
                for k, tag in need_synth:
                    out_p = OUT_PRED / pid / f"acq{acq_idx}_{tag}_common117.nii.gz"
                    s_zyx, _, s_aff = run_inference.make_synthetic_thick(ct125_zyx, sp125_zyx, aff125_ras, k)
                    s_sitk = sitk_from_canonical_ras_zyx(s_zyx, s_aff)
                    run_one_ct_sitk(
                        pred117, s_sitk, ref_img, aff_common, out_p,
                        pid, acq_idx, tag, "synth", device_name, prep_checked,
                    )

    print(f"Phase {args.phase} complete cleanly.", flush=True)


if __name__ == "__main__":
    main()

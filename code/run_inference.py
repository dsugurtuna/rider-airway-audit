"""Run locked Dataset117 (airways + wall + arteries + veins) and Dataset291 (lung lobes)
inference directly via nnUNetPredictor on the 3 pilot patients (36 real + 12 synthetic C series).
"""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import totalsegmentator.nnunet  # noqa: F401  registers nnUNetTrainerSkeletonRecall
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

import tree_world

ROOT = Path("/Users/macmini/Downloads/rider-airway-audit")
MANIFEST = ROOT / "manifest_26patients.json"
NIFTI_ROOT = ROOT / "data_pilot" / "nifti"
SYNTH_ROOT = ROOT / "data_pilot" / "synth_nifti"
PRED117_ROOT = ROOT / "data_pilot" / "pred_117"
PRED291_ROOT = ROOT / "data_pilot" / "pred_291"
LOG_PATH = ROOT / "data_pilot" / "inference_log.jsonl"

MODEL117_DIR = Path(
    "/Users/macmini/Downloads/shrink-measure/totalseg_home/nnunet/results/"
    "Dataset117_lung_airways_arteries_veins_282subj/"
    "nnUNetTrainerSkeletonRecall__nnUNetPlans__3d_fullres"
)
MODEL291_DIR = Path(
    "/Users/macmini/Downloads/shrink-measure/totalseg_home/nnunet/results/"
    "Dataset291_TotalSegmentator_part1_organs_1559subj/"
    "nnUNetTrainerNoMirroring__nnUNetPlans__3d_fullres"
)


def make_predictor(model_dir: Path, device_name: str) -> nnUNetPredictor:
    pred = nnUNetPredictor(
        tile_step_size=0.5,
        use_gaussian=True,
        use_mirroring=False,
        perform_everything_on_device=False,
        device=torch.device(device_name),
        verbose=False,
        verbose_preprocessing=False,
        allow_tqdm=False,
    )
    pred.initialize_from_trained_model_folder(
        str(model_dir), use_folds=(0,), checkpoint_name="checkpoint_final.pth"
    )
    return pred


def predict_ct_ras(pred: nnUNetPredictor, ct_zyx: np.ndarray, sp_zyx: np.ndarray, device_name: str) -> np.ndarray:
    img_in = np.maximum(ct_zyx, -1024.0).astype(np.float32, copy=False)
    seg = pred.predict_single_npy_array(
        img_in[None], {"spacing": [float(v) for v in sp_zyx]}
    )
    if device_name == "mps":
        torch.mps.empty_cache()
    return np.asarray(seg, dtype=np.uint8)


def make_synthetic_thick(ct_zyx: np.ndarray, sp_zyx: np.ndarray, affine_ras: np.ndarray, k: int):
    nz, ny, nx = ct_zyx.shape
    n_blk = nz // k
    ct_clip = np.maximum(ct_zyx[: n_blk * k], -1024.0).astype(np.float32)
    synth_zyx = ct_clip.reshape(n_blk, k, ny, nx).mean(axis=1)
    synth_sp = np.array([sp_zyx[0] * k, sp_zyx[1], sp_zyx[2]], dtype=float)
    new_aff = affine_ras.copy()
    new_aff[:3, 3] = affine_ras[:3, 3] + 0.5 * (k - 1) * affine_ras[:3, 2]
    new_aff[:3, 2] = k * affine_ras[:3, 2]
    return synth_zyx, synth_sp, new_aff


def append_log(rec: dict) -> None:
    with open(LOG_PATH, "a") as fh:
        fh.write(json.dumps(rec) + "\n")


def main():
    manifest = json.loads(MANIFEST.read_text())
    pilot_pids = manifest["pilot_patients"]
    assert len(pilot_pids) == 3

    device_name = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using device: {device_name}", flush=True)

    # 1. Run Dataset117 on all 36 real pilot series + 12 synthetic C series
    pred117 = make_predictor(MODEL117_DIR, device_name)
    first_checked = False

    for pid in pilot_pids:
        (PRED117_ROOT / pid).mkdir(parents=True, exist_ok=True)
        (SYNTH_ROOT / pid).mkdir(parents=True, exist_ok=True)
        pdata = manifest["patients"][pid]
        for acq in pdata["acquisitions"]:
            acq_idx = acq["acq_idx"]
            for cell_key in sorted(acq["series"].keys()):
                ct_path = NIFTI_ROOT / pid / f"acq{acq_idx}_{cell_key}.nii.gz"
                out_path = PRED117_ROOT / pid / f"acq{acq_idx}_{cell_key}_seg117.nii.gz"
                ct_zyx, sp_zyx, affine_ras = tree_world.load_ras_zyx(ct_path)

                if not out_path.exists():
                    t0 = time.time()
                    try:
                        seg = predict_ct_ras(pred117, ct_zyx, sp_zyx, device_name)
                    except Exception as e:
                        if not first_checked and device_name == "mps":
                            print(f"MPS failed on first series ({e}), falling back to CPU", flush=True)
                            device_name = "cpu"
                            pred117 = make_predictor(MODEL117_DIR, device_name)
                            t0 = time.time()
                            seg = predict_ct_ras(pred117, ct_zyx, sp_zyx, device_name)
                        else:
                            raise
                    dt = time.time() - t0
                    if not first_checked:
                        air_vox = int((seg == 1).sum())
                        art_vox = int((seg == 3).sum())
                        vein_vox = int((seg == 4).sum())
                        print(f"Sanity check first series {pid} acq{acq_idx} {cell_key}: air={air_vox}, art={art_vox}, vein={vein_vox}", flush=True)
                        if (air_vox == 0 or art_vox == 0 or vein_vox == 0) and device_name == "mps":
                            print("Empty MPS prediction detected! Retrying on CPU...", flush=True)
                            device_name = "cpu"
                            pred117 = make_predictor(MODEL117_DIR, device_name)
                            t0 = time.time()
                            seg = predict_ct_ras(pred117, ct_zyx, sp_zyx, device_name)
                            dt = time.time() - t0
                            air_vox, art_vox, vein_vox = int((seg == 1).sum()), int((seg == 3).sum()), int((seg == 4).sum())
                        assert air_vox > 100 and art_vox > 100 and vein_vox > 100, (air_vox, art_vox, vein_vox)
                        first_checked = True
                    tree_world.save_ras_zyx(seg, affine_ras, out_path, dtype=np.uint8)
                    rec = {
                        "model": "Dataset117", "kind": "real", "patient": pid, "acq": acq_idx,
                        "cell": cell_key, "shape_zyx": list(ct_zyx.shape),
                        "sp_zyx": [round(float(v), 5) for v in sp_zyx],
                        "device": device_name, "seconds": round(dt, 2),
                        "airway_vox": int((seg == 1).sum()),
                        "wall_vox": int((seg == 2).sum()),
                        "artery_vox": int((seg == 3).sum()),
                        "vein_vox": int((seg == 4).sum()),
                    }
                    append_log(rec)
                    print(json.dumps(rec), flush=True)

                # Synthetic thick slices from 1.25_LUNG
                if cell_key == "1.25_LUNG":
                    for k, tag in [(2, "synth_2.5_LUNG"), (4, "synth_5.0_LUNG")]:
                        s_ct_path = SYNTH_ROOT / pid / f"acq{acq_idx}_{tag}.nii.gz"
                        s_out_path = PRED117_ROOT / pid / f"acq{acq_idx}_{tag}_seg117.nii.gz"
                        if not s_out_path.exists():
                            s_zyx, s_sp, s_aff = make_synthetic_thick(ct_zyx, sp_zyx, affine_ras, k)
                            if not s_ct_path.exists():
                                tree_world.save_ras_zyx(s_zyx, s_aff, s_ct_path, dtype=np.float32)
                            t0 = time.time()
                            s_seg = predict_ct_ras(pred117, s_zyx, s_sp, device_name)
                            dt = time.time() - t0
                            tree_world.save_ras_zyx(s_seg, s_aff, s_out_path, dtype=np.uint8)
                            rec = {
                                "model": "Dataset117", "kind": "synth", "patient": pid, "acq": acq_idx,
                                "cell": tag, "shape_zyx": list(s_zyx.shape),
                                "sp_zyx": [round(float(v), 5) for v in s_sp],
                                "device": device_name, "seconds": round(dt, 2),
                                "airway_vox": int((s_seg == 1).sum()),
                                "wall_vox": int((s_seg == 2).sum()),
                                "artery_vox": int((s_seg == 3).sum()),
                                "vein_vox": int((s_seg == 4).sum()),
                            }
                            append_log(rec)
                            print(json.dumps(rec), flush=True)

    del pred117
    if device_name == "mps":
        torch.mps.empty_cache()

    # 2. Run Dataset291 on the 6 real 1.25_LUNG series (Acq1 & Acq2)
    pred291 = make_predictor(MODEL291_DIR, device_name)
    for pid in pilot_pids:
        (PRED291_ROOT / pid).mkdir(parents=True, exist_ok=True)
        for acq_idx in (1, 2):
            ct_path = NIFTI_ROOT / pid / f"acq{acq_idx}_1.25_LUNG.nii.gz"
            out_path = PRED291_ROOT / pid / f"acq{acq_idx}_1.25_LUNG_seg291.nii.gz"
            if out_path.exists():
                continue
            ct_zyx, sp_zyx, affine_ras = tree_world.load_ras_zyx(ct_path)
            t0 = time.time()
            seg291 = predict_ct_ras(pred291, ct_zyx, sp_zyx, device_name)
            dt = time.time() - t0
            tree_world.save_ras_zyx(seg291, affine_ras, out_path, dtype=np.uint8)
            vox_ml = float(np.prod(sp_zyx)) / 1000.0
            lobe_ml = {str(lbl): round(float((seg291 == lbl).sum()) * vox_ml, 2) for lbl in (10, 11, 12, 13, 14)}
            rec = {
                "model": "Dataset291", "kind": "lobes", "patient": pid, "acq": acq_idx,
                "cell": "1.25_LUNG", "device": device_name, "seconds": round(dt, 2),
                "total_lung_ml": round(sum(lobe_ml.values()), 2),
                "lobe_ml": lobe_ml,
            }
            append_log(rec)
            print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()

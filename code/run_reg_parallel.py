"""Pre-compute all 6 SimpleITK lung-ROI CT-intensity-only 3D registrations (1 worker x 8 CPU threads)."""
import gc
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = Path("/Users/macmini/Downloads/rider-airway-audit")
MANIFEST = ROOT / "manifest_26patients.json"
NIFTI_ROOT = ROOT / "data_pilot" / "nifti"
PRED291_ROOT = ROOT / "data_pilot" / "pred_291"
TX_DIR = ROOT / "results_pilot" / "measure_b" / "transforms"
TIMINGS_OUT = ROOT / "results_pilot" / "measure_b" / "reg_timings.json"


def run_one(args):
    pid, direction = args
    import SimpleITK as sitk
    import measure_b

    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(8)
    TX_DIR.mkdir(parents=True, exist_ok=True)
    p1 = NIFTI_ROOT / pid / "acq1_1.25_LUNG.nii.gz"
    p2 = NIFTI_ROOT / pid / "acq2_1.25_LUNG.nii.gz"
    l1 = PRED291_ROOT / pid / "acq1_1.25_LUNG_seg291.nii.gz"
    l2 = PRED291_ROOT / pid / "acq2_1.25_LUNG_seg291.nii.gz"
    if direction == "1to2":
        fixed, moving, fl, ml = p1, p2, l1, l2
    else:
        fixed, moving, fl, ml = p2, p1, l2, l1

    if measure_b.has_reg_bundle(TX_DIR, pid, direction):
        return {"patient": pid, "dir": direction, "cached": True}

    t0 = time.time()
    comp, aff0, disp_f32, info = measure_b.register_ct_intensity(fixed, moving, fl, ml)
    measure_b.save_reg_bundle(aff0, disp_f32, TX_DIR, pid, direction)
    del comp, aff0, disp_f32
    gc.collect()
    dt = time.time() - t0
    return {"patient": pid, "dir": direction, "seconds": round(dt, 2), **info}


def main():
    manifest = json.loads(MANIFEST.read_text())
    tasks = [(pid, d) for pid in manifest["pilot_patients"] for d in ("1to2", "2to1")]
    records = []
    with ProcessPoolExecutor(max_workers=1) as ex:
        for res in ex.map(run_one, tasks):
            records.append(res)
            print(json.dumps(res), flush=True)
    TIMINGS_OUT.write_text(json.dumps(records, indent=2) + "\n")
    print("Lung-ROI CT-intensity registrations complete.", flush=True)


if __name__ == "__main__":
    main()

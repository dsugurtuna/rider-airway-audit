"""Step 3: Sequential Dataset291 lung-lobe inference on 46 new 1.25_LUNG scans (23 unseen patients).

Runs alone (~16 GB peak) on mps, resumes cleanly, asserts 1200 <= total_lung_ml <= 10000,
and reports 26-patient delta_V_lung stratification (23 unseen primary vs 3 pilot).
"""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import torch

import run_inference
import tree_world

ROOT = Path("/Users/macmini/Downloads/rider-airway-audit")
MANIFEST = ROOT / "manifest_26patients.json"
FULL_NIFTI = ROOT / "data_full" / "nifti"
FULL_PRED291 = ROOT / "data_full" / "pred_291"
PILOT_LOG = ROOT / "data_pilot" / "inference_log.jsonl"
FULL_LOG = ROOT / "data_full" / "inference_291_full.jsonl"
SUMMARY_CSV = ROOT / "results_full" / "lung_volume_26patients.csv"


def main():
    manifest = json.loads(MANIFEST.read_text())
    pilot_set = set(manifest["pilot_patients"])
    rem_pids = sorted(pid for pid in manifest["patients"] if pid not in pilot_set)
    assert len(rem_pids) == 23

    FULL_PRED291.mkdir(parents=True, exist_ok=True)
    SUMMARY_CSV.parent.mkdir(parents=True, exist_ok=True)

    # Check how many remain
    pending = []
    for pid in rem_pids:
        (FULL_PRED291 / pid).mkdir(parents=True, exist_ok=True)
        for acq_idx in (1, 2):
            out_p = FULL_PRED291 / pid / f"acq{acq_idx}_1.25_LUNG_seg291.nii.gz"
            if not out_p.exists():
                pending.append((pid, acq_idx))

    print(f"Dataset291 remaining unseen scans to infer: {len(pending)} / 46", flush=True)
    if pending:
        device_name = "mps" if torch.backends.mps.is_available() else "cpu"
        pred291 = run_inference.make_predictor(run_inference.MODEL291_DIR, device_name)
        for idx, (pid, acq_idx) in enumerate(pending, 1):
            ct_path = FULL_NIFTI / pid / f"acq{acq_idx}_1.25_LUNG.nii.gz"
            out_path = FULL_PRED291 / pid / f"acq{acq_idx}_1.25_LUNG_seg291.nii.gz"
            tmp_path = FULL_PRED291 / pid / f"acq{acq_idx}_1.25_LUNG_seg291.tmp.nii.gz"

            ct_zyx, sp_zyx, affine_ras = tree_world.load_ras_zyx(ct_path)
            t0 = time.time()
            seg291 = run_inference.predict_ct_ras(pred291, ct_zyx, sp_zyx, device_name)
            dt = time.time() - t0
            vox_ml = float(np.prod(sp_zyx)) / 1000.0
            lobe_ml = {str(lbl): round(float((seg291 == lbl).sum()) * vox_ml, 2) for lbl in (10, 11, 12, 13, 14)}
            tot_ml = round(sum(lobe_ml.values()), 2)
            assert 1200.0 <= tot_ml <= 10000.0, f"Anomalous lung volume {pid} acq{acq_idx}: {tot_ml} mL"

            tree_world.save_ras_zyx(seg291, affine_ras, tmp_path, dtype=np.uint8)
            tmp_path.replace(out_path)
            rec = {
                "model": "Dataset291", "kind": "lobes", "patient": pid, "acq": acq_idx,
                "cell": "1.25_LUNG", "device": device_name, "seconds": round(dt, 2),
                "total_lung_ml": tot_ml, "lobe_ml": lobe_ml,
            }
            with open(FULL_LOG, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(f"[{idx}/{len(pending)}] {json.dumps(rec)}", flush=True)
        del pred291
        if device_name == "mps":
            torch.mps.empty_cache()

    # Summarize all 26 patients (3 pilot + 23 unseen)
    vols = {}
    for log_p in (PILOT_LOG, FULL_LOG):
        if log_p.exists():
            for line in log_p.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    if r.get("model") == "Dataset291":
                        vols[(r["patient"], int(r["acq"]))] = r

    rows = []
    for pid in sorted(manifest["patients"]):
        r1 = vols[(pid, 1)]
        r2 = vols[(pid, 2)]
        v1 = float(r1["total_lung_ml"])
        v2 = float(r2["total_lung_ml"])
        dv = abs(v2 - v1) / (0.5 * (v1 + v2)) * 100.0
        rows.append({
            "patient": pid,
            "cohort": "pilot" if pid in pilot_set else "unseen23",
            "lung_vol1_ml": v1,
            "lung_vol2_ml": v2,
            "delta_v_lung_pct": round(dv, 2),
            "stratum": "B_temiz" if dv <= 15.0 else "B_nefes",
        })
    df = pd.DataFrame(rows)
    df.to_csv(SUMMARY_CSV, index=False)
    n_unseen_temiz = int(((df["cohort"] == "unseen23") & (df["stratum"] == "B_temiz")).sum())
    n_all_temiz = int((df["stratum"] == "B_temiz").sum())
    print("\n=== 26-Patient Dataset291 Lung Volume & Stratification ===")
    print(df.to_string(index=False))
    print(f"n(B_temiz, unseen23) = {n_unseen_temiz} / 23 | n(B_temiz, all26) = {n_all_temiz} / 26", flush=True)


if __name__ == "__main__":
    main()

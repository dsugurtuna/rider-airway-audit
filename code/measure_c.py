"""Measurement C: Compare synthetic thick-slice averaging (2.5 mm, 5.0 mm from 1.25 LUNG)
against real 2.5 mm and 5.0 mm LUNG series in common patient world RAS coordinates.
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd

import tree_world
import measure_a

ROOT = Path("/Users/macmini/Downloads/rider-airway-audit")
MANIFEST = ROOT / "manifest_26patients.json"
PRED117_ROOT = ROOT / "data_pilot" / "pred_117"
OUT_DIR = ROOT / "results_pilot" / "measure_c"

C_CELLS = ["1.25_LUNG", "2.5_LUNG", "synth_2.5_LUNG", "5.0_LUNG", "synth_5.0_LUNG"]


def main(patient_ids=None, out_dir=None):
    out_dir = Path(out_dir) if out_dir is not None else OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text())
    if patient_ids is None:
        patient_ids = manifest["pilot_patients"]

    rows = []
    for pid in patient_ids:
        for acq_idx in (1, 2):
            loaded = {}
            for cell in C_CELLS:
                p = PRED117_ROOT / pid / f"acq{acq_idx}_{cell}_seg117.nii.gz"
                seg, sp, aff = tree_world.load_ras_zyx(p)
                loaded[cell] = ((seg == 1).astype(np.uint8), sp, aff)

            box_min, box_max = tree_world.common_physical_box(
                [(loaded[c][0].shape, loaded[c][2]) for c in C_CELLS]
            )
            trees = {}
            for cell in C_CELLS:
                lumen, sp, aff = loaded[cell]
                clipped = tree_world.clip_mask_to_box(lumen, aff, box_min, box_max)
                br, meta = tree_world.analyse_airway_tree_world(clipped, sp, aff)
                trees[cell] = (br, meta)

            b_ref = trees["1.25_LUNG"][0]
            l_ref = sum(b["length_mm"] for b in b_ref if b["gen"] >= 2)
            v_ref = trees["1.25_LUNG"][1]["mask_ml_iso"]

            for thickness in ("2.5", "5.0"):
                c_real = f"{thickness}_LUNG"
                c_syn = f"synth_{thickness}_LUNG"
                b_real, m_real = trees[c_real]
                b_syn, m_syn = trees[c_syn]

                l_real = sum(b["length_mm"] for b in b_real if b["gen"] >= 2)
                l_syn = sum(b["length_mm"] for b in b_syn if b["gen"] >= 2)
                loss_real = (l_ref - l_real) / l_ref * 100.0
                loss_syn = (l_ref - l_syn) / l_ref * 100.0

                _, _, sym_real = measure_a.two_way_match(b_ref, b_real, tol_mm=measure_a.TOL_MM)
                _, _, sym_syn = measure_a.two_way_match(b_ref, b_syn, tol_mm=measure_a.TOL_MM)
                _, _, sym_sr = measure_a.two_way_match(b_syn, b_real, tol_mm=measure_a.TOL_MM)

                rec = {
                    "patient": pid, "acq": acq_idx, "thickness_mm": float(thickness),
                    "len_125_mm": round(l_ref, 2),
                    "len_real_mm": round(l_real, 2),
                    "len_synth_mm": round(l_syn, 2),
                    "loss_real_pct": round(loss_real, 3),
                    "loss_synth_pct": round(loss_syn, 3),
                    "loss_err_pp": round(loss_syn - loss_real, 3),
                    "vol_125_ml": round(v_ref, 3),
                    "vol_real_ml": round(m_real["mask_ml_iso"], 3),
                    "vol_synth_ml": round(m_syn["mask_ml_iso"], 3),
                    "sym_lt25_real": sym_real["bin_<2.5_all_sym"],
                    "sym_lt25_synth": sym_syn["bin_<2.5_all_sym"],
                    "sym_lt25_err_pp": round((sym_syn["bin_<2.5_all_sym"] - sym_real["bin_<2.5_all_sym"]) * 100.0, 2),
                    "sym_lt25_synth_vs_real": sym_sr["bin_<2.5_all_sym"],
                    "sym_all_real": sym_real["bin_all_intra_sym"],
                    "sym_all_synth": sym_syn["bin_all_intra_sym"],
                    "sym_all_synth_vs_real": sym_sr["bin_all_intra_sym"],
                }
                for bname, _, _ in measure_a.DIAM_BINS:
                    k = f"bin_{bname}_sym"
                    rec[f"real_{k}"] = sym_real.get(k, float("nan"))
                    rec[f"synth_{k}"] = sym_syn.get(k, float("nan"))
                rows.append(rec)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "measure_c_per_acq.csv", index=False)
    num_cols = [c for c in df.columns if df[c].dtype.kind in "fi" and c not in ("acq", "thickness_mm")]
    df_pat = df.groupby(["patient", "thickness_mm"], as_index=False)[num_cols].mean()
    df_pat.to_csv(out_dir / "measure_c_per_patient.csv", index=False)
    print("=== Measurement C Patient-Level Summary ===")
    show = ["patient", "thickness_mm", "loss_real_pct", "loss_synth_pct", "loss_err_pp",
            "sym_lt25_real", "sym_lt25_synth", "sym_lt25_err_pp", "sym_lt25_synth_vs_real"]
    print(df_pat[show].round(3).to_string(index=False))


if __name__ == "__main__":
    pids = sys.argv[1].split(",") if len(sys.argv) > 1 and sys.argv[1] else None
    odir = sys.argv[2] if len(sys.argv) > 2 else None
    main(pids, odir)

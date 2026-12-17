"""Build verified 26-patient RIDER Lung CT v3 manifest from TCIA NBIA digest + v4 DICOM tags."""
import json
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
import openpyxl

EXCEL = Path("/Users/macmini/Downloads/RIDER-Lung-CT_v3_20240625-nbia-digest.xlsx")
OUT = Path("/Users/macmini/Downloads/rider-airway-audit/manifest_26patients.json")

PILOT_PATIENTS = ["RIDER-1286684383", "RIDER-2799584460", "RIDER-1332496276"]
TARGET_CELLS = {(t, k) for t in ("1.25", "2.5", "5.0") for k in ("LUNG", "STANDARD")}

WANT = {
    "(0008,0008)": "image_type",
    "(0008,0022)": "acq_date",
    "(0008,0032)": "acq_time",
    "(0018,0050)": "thickness_mm",
    "(0018,1210)": "kernel",
    "(0018,1100)": "diameter_mm",
    "(0028,0030)": "pixel_spacing",
    "(0020,0032)": "first_pos",
    "(0020,0012)": "acq_num",
}


def norm_t(v):
    f = float(v)
    if abs(f - 1.25) < 0.05:
        return "1.25"
    if abs(f - 2.5) < 0.05:
        return "2.5"
    if abs(f - 5.0) < 0.05:
        return "5.0"
    return str(f)


def fetch(item):
    url = "https://services.cancerimagingarchive.net/nbia-api/services/v4/getDicomTags?SeriesUID=" + item["series_uid"]
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=25) as resp:
                tags = json.loads(resp.read().decode("utf-8"))
            d = dict(item)
            for t in tags:
                k = WANT.get(t.get("element"))
                if k:
                    d[k] = t.get("data", "")
            return d
        except Exception as e:
            if attempt == 3:
                raise RuntimeError(f"Failed fetching {item['series_uid']}: {e}") from e


def main():
    wb = openpyxl.load_workbook(EXCEL, read_only=True)
    ws = wb.active
    rows = list(ws.iter_rows(values_only=True))
    idx = {h: i for i, h in enumerate(rows[0])}

    series_2024 = []
    for r in rows[1:]:
        if r[idx["Modality"]] == "CT" and str(r[idx["Date Released"]]).startswith("2024"):
            series_2024.append({
                "patient": r[idx["Patient ID"]],
                "study_uid": r[idx["Study Instance UID"]],
                "study_date": str(r[idx["Study Date"]])[:10],
                "series_uid": r[idx["Series Instance UID"]],
                "series_num": int(r[idx["Series Number"]]),
                "images": int(r[idx["Image Count"]]),
                "size_bytes": int(r[idx["File Size"]] or 0),
                "mfg": r[idx["Manufacturer"]],
                "model": r[idx["Manufacturer Model Name"]],
            })

    with ThreadPoolExecutor(max_workers=12) as ex:
        results = list(ex.map(fetch, series_2024))

    by_pat = defaultdict(list)
    for r in results:
        by_pat[r["patient"]].append(r)

    patients = {}
    excluded = {}
    for pid in sorted(by_pat):
        axials = [
            x for x in by_pat[pid]
            if "LOCALIZER" not in str(x.get("image_type", "")).upper() and x["images"] >= 20
        ]
        acqs = defaultdict(list)
        for x in axials:
            ad = str(x.get("acq_date", "")).strip()
            at = str(x.get("acq_time", "")).strip().split(".")[0][:6]
            acqs[(ad, at)].append(x)

        full_acqs = []
        partial_acqs = []
        for (ad, at), xs in sorted(acqs.items()):
            cells = defaultdict(list)
            for x in xs:
                t = norm_t(x.get("thickness_mm", ""))
                k = str(x.get("kernel", "")).strip().upper()
                x["thickness_norm"] = t
                x["kernel_norm"] = k
                cells[(t, k)].append(x)
            if set(cells.keys()) == TARGET_CELLS and all(len(v) == 1 for v in cells.values()):
                full_acqs.append((ad, at, {f"{t}_{k}": v[0] for (t, k), v in sorted(cells.items())}))
            else:
                partial_acqs.append((ad, at, len(xs)))

        by_day = defaultdict(list)
        for fa in full_acqs:
            by_day[fa[0]].append(fa)
        same_day_2 = [day for day, fas in by_day.items() if len(fas) == 2]
        same_day_gt2 = [day for day, fas in by_day.items() if len(fas) > 2]
        # Strict: exactly one day with 2 full acquisitions and NO same-day partial 3rd acquisition
        if len(same_day_2) == 1 and not same_day_gt2:
            day = same_day_2[0]
            has_same_day_partial = any(pa[0] == day for pa in partial_acqs)
            if not has_same_day_partial:
                fas = by_day[day]
                t0 = datetime.strptime(fas[0][0] + fas[0][1], "%Y%m%d%H%M%S")
                t1 = datetime.strptime(fas[1][0] + fas[1][1], "%Y%m%d%H%M%S")
                dt_s = int((t1 - t0).total_seconds())
                if 0 < dt_s <= 900:
                    a1, a2 = fas[0][2], fas[1][2]
                    def fov_eq(a, t):
                        return a[f"{t}_LUNG"]["diameter_mm"] == a[f"{t}_STANDARD"]["diameter_mm"] and \
                               a[f"{t}_LUNG"]["pixel_spacing"] == a[f"{t}_STANDARD"]["pixel_spacing"]
                    patients[pid] = {
                        "patient": pid,
                        "pilot": pid in PILOT_PATIENTS,
                        "acq_date": day,
                        "dt_seconds": dt_s,
                        "size_bytes": sum(x["size_bytes"] for fa in fas for x in fa[2].values()),
                        "fov_match": {
                            "1.25_acq1": fov_eq(a1, "1.25"),
                            "1.25_acq2": fov_eq(a2, "1.25"),
                            "1.25_both": fov_eq(a1, "1.25") and fov_eq(a2, "1.25"),
                            "2.5_acq1": fov_eq(a1, "2.5"),
                            "2.5_acq2": fov_eq(a2, "2.5"),
                            "2.5_both": fov_eq(a1, "2.5") and fov_eq(a2, "2.5"),
                            "5.0_both": fov_eq(a1, "5.0") and fov_eq(a2, "5.0"),
                            "thick_125_25_both": (
                                a1["1.25_LUNG"]["diameter_mm"] == a1["2.5_LUNG"]["diameter_mm"]
                                and a2["1.25_LUNG"]["diameter_mm"] == a2["2.5_LUNG"]["diameter_mm"]
                            ),
                        },
                        "acquisitions": [
                            {"acq_idx": 1, "acq_date": fas[0][0], "acq_time": fas[0][1], "series": a1},
                            {"acq_idx": 2, "acq_date": fas[1][0], "acq_time": fas[1][1], "series": a2},
                        ],
                    }
                    continue

        excluded[pid] = {
            "full_6_acqs": [(fa[0], fa[1]) for fa in full_acqs],
            "partial_acqs": partial_acqs,
        }

    assert len(patients) == 26, len(patients)
    assert len(excluded) == 6, len(excluded)
    doc = {
        "source_digest": str(EXCEL),
        "release": "2024-06-25",
        "pilot_patients": PILOT_PATIENTS,
        "n_eligible": len(patients),
        "n_excluded": len(excluded),
        "patients": patients,
        "excluded": excluded,
    }
    OUT.write_text(json.dumps(doc, indent=2))
    print("Wrote", OUT)
    print("Eligible:", len(patients), "Pilot size GB:", round(sum(patients[p]["size_bytes"] for p in PILOT_PATIENTS) / 1e9, 3))
    print("1.25_both FOV match:", sum(v["fov_match"]["1.25_both"] for v in patients.values()))
    print("2.5_both  FOV match:", sum(v["fov_match"]["2.5_both"] for v in patients.values()))
    print("thick_both FOV match:", sum(v["fov_match"]["thick_125_25_both"] for v in patients.values()))


if __name__ == "__main__":
    main()

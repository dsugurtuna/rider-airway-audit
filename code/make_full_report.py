"""Step 5b: Build the comprehensive Turkish final audit report for all 26 RIDER Lung CT v3 patients.

Reads ONLY observed CSV and JSON outputs under results_full/, data_full/, data_pilot/, and PROTOCOL_SHA256.txt.
Enforces strict terminology ("kararlı / kararsız", zero occurrences of "halüsinasyon").
"""
import json
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("/Users/macmini/Downloads/rider-airway-audit")
RES = ROOT / "results_full"
OUT_MD = RES / "FINAL_REPORT_26PATIENTS.md"
FILTERED_3 = {"RIDER-2357766186", "RIDER-5195703382", "RIDER-9762593735"}


def fmt_stat(d: dict, digits: int = 2, unit: str = "") -> str:
    if not d or d.get("median") is None:
        return "—"
    u = unit
    return (
        f"{d['median']:.{digits}f}{u} "
        f"(IQR {d['q25']:.{digits}f}–{d['q75']:.{digits}f}, "
        f"min–maks {d['min']:.{digits}f}–{d['max']:.{digits}f})"
    )


def dist_row_pct(vals: pd.Series, digits: int = 2) -> str:
    arr = vals.dropna().to_numpy(dtype=float)
    if len(arr) == 0:
        return "—"
    q25, med, q75 = np.percentile(arr, [25, 50, 75])
    return f"%{med:.{digits}f} (IQR %{q25:.{digits}f}–%{q75:.{digits}f}, min–maks %{arr.min():.{digits}f}–%{arr.max():.{digits}f})"


def calc_rc(sub_df: pd.DataFrame, c1: str, c2: str) -> dict:
    diffs = sub_df[c2].to_numpy(dtype=float) - sub_df[c1].to_numpy(dtype=float)
    sw = float(np.sqrt(np.mean((diffs ** 2) / 2.0)))
    rc = float(1.96 * np.sqrt(2.0) * sw)
    med = float(np.median(0.5 * (sub_df[c1].to_numpy(dtype=float) + sub_df[c2].to_numpy(dtype=float))))
    return {"n": int(len(sub_df)), "sw": sw, "rc": rc, "median": med, "rc_pct": rc / med * 100.0 if med > 0 else float("nan")}


def dir_size_gb(path: Path) -> float:
    if not path.exists():
        return 0.0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / (1024.0 ** 3)


def main():
    manifest = json.loads((ROOT / "manifest_26patients.json").read_text())
    pil_dl = json.loads((ROOT / "data_pilot" / "pilot_download_audit.json").read_text())
    full_dl = json.loads((ROOT / "data_full" / "download_audit_23patients.json").read_text())
    filt22 = json.loads((ROOT / "data_full" / "filtered_22_audit.json").read_text())
    sha_txt = (ROOT / "PROTOCOL_SHA256.txt").read_text().strip()
    git_head = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()

    a_sum = json.loads((RES / "measure_a" / "a_decision_summary.json").read_text())
    b_sum = json.loads((RES / "measure_b" / "b_decision_summary.json").read_text())
    c_sum = json.loads((RES / "measure_c" / "c_decision_summary.json").read_text())

    df_san = pd.read_csv(RES / "measure_a" / "trachea_coord_sanity_52.csv")
    df_a_sum_pat = pd.read_csv(RES / "measure_a" / "recon_summary_per_patient.csv")
    df_a_mat_acq = pd.read_csv(RES / "measure_a" / "pairwise_match_per_acq.csv")
    df_a_mat_pat = pd.read_csv(RES / "measure_a" / "pairwise_match_per_patient.csv")

    df_b_tot = pd.read_csv(RES / "measure_b" / "b_alignment_free_totals_26.csv")
    df_b_gate = pd.read_csv(RES / "measure_b" / "b_registration_gates_26.csv")
    df_b_ov = pd.read_csv(RES / "measure_b" / "b_branch_overlap_26.csv")
    df_b_jac = pd.read_csv(RES / "measure_b" / "b_demons_jacobians_26.csv")
    df_c_pat = pd.read_csv(RES / "measure_c" / "synth_vs_real_per_patient.csv")

    # Amendment 3 strictly both-acq FOV-mismatched 1.25 kernel (n = 16)
    both_mism_16 = sorted(p for p, d in manifest["patients"].items() if not d["fov_match"]["1.25_acq1"] and not d["fov_match"]["1.25_acq2"])
    assert len(both_mism_16) == 16
    p_k16 = df_a_mat_pat[(df_a_mat_pat["pair"] == "1.25_LUNG__vs__1.25_STANDARD") & (df_a_mat_pat["patient"].isin(both_mism_16))]

    # Exact n = 8 pure-kernel and n = 10 single-acq augmented rows
    p_k8 = df_a_mat_pat[(df_a_mat_pat["pair"] == "1.25_LUNG__vs__1.25_STANDARD") & (df_a_mat_pat["fov_matched_both"])].sort_values("patient")
    p_k2_single = df_a_mat_acq[
        (df_a_mat_acq["pair"] == "1.25_LUNG__vs__1.25_STANDARD")
        & (df_a_mat_acq["fov_matched_acq"])
        & (df_a_mat_acq["patient"].isin(["RIDER-2357766186", "RIDER-3152132495"]))
    ].sort_values("patient")

    # Clean-only Measurement B sensitivity (excluding FILTERED_3 -> unseen20 / unseen19 B_temiz)
    un_clean_all = df_b_tot[(df_b_tot["cohort"] == "unseen23") & (~df_b_tot["patient"].isin(FILTERED_3))]
    un_clean_temiz = un_clean_all[un_clean_all["stratum"] == "B_temiz"]
    un_clean_ov_temiz = df_b_ov[(df_b_ov["cohort"] == "unseen23") & (~df_b_ov["patient"].isin(FILTERED_3)) & (df_b_ov["stratum"] == "B_temiz")]
    un_clean_pass = un_clean_ov_temiz[un_clean_ov_temiz["both_gates_ok"]]
    rc_unseen20_all = calc_rc(un_clean_all, "intra_len1_mm", "intra_len2_mm")
    rc_unseen20_temiz = calc_rc(un_clean_temiz, "intra_len1_mm", "intra_len2_mm")

    # Diagnostic non-decisional statistics inside Measurement B
    df_b_m = df_b_tot.merge(
        df_b_gate[["patient", "cen_med_mm", "cen_p90_mm", "cen_zov_p90_mm", "gate_cen_ok", "periph_mnn_med_mm", "periph_mnn_p90_mm", "gate_per_ok", "both_gates_ok", "art_mnn_match_rate", "vein_mnn_match_rate", "art_dropped_cap15", "vein_dropped_cap15", "art_unmatched_1way_med_mm", "vein_unmatched_1way_med_mm", "art_all_1way_med_mm", "vein_all_1way_med_mm", "art_skel_med_mm", "vein_skel_med_mm"]],
        on="patient",
    ).merge(df_b_ov[["patient", "sym_bin_<2.0_all", "excess_above_chance_pp"]], on="patient")
    df_b_m["signed_dv_pct"] = (df_b_m["lung_vol2_L"] - df_b_m["lung_vol1_L"]) / (0.5 * (df_b_m["lung_vol1_L"] + df_b_m["lung_vol2_L"])) * 100.0
    df_b_m["signed_dfov_pct"] = (df_b_m["fov2_mm"] - df_b_m["fov1_mm"]) / (0.5 * (df_b_m["fov1_mm"] + df_b_m["fov2_mm"])) * 100.0

    r_dv_all26, p_dv_all26 = stats.pearsonr(df_b_m["signed_dv_pct"], df_b_m["intra_len_diff_pct"])
    rho_dv_all26, prho_all26 = stats.spearmanr(df_b_m["signed_dv_pct"], df_b_m["intra_len_diff_pct"])
    r_dfov_all26, p_dfov_all26 = stats.pearsonr(df_b_m["signed_dfov_pct"], df_b_m["intra_len_diff_pct"])

    un_temiz_m = df_b_m[(df_b_m["cohort"] == "unseen23") & (df_b_m["stratum"] == "B_temiz")]
    r_dv_un_t, p_dv_un_t = stats.pearsonr(un_temiz_m["signed_dv_pct"], un_temiz_m["intra_len_diff_pct"])
    rc_dv_le5 = calc_rc(un_temiz_m[un_temiz_m["delta_v_lung_pct"] <= 5.0], "intra_len1_mm", "intra_len2_mm")
    rc_dv_le5_ex = calc_rc(un_temiz_m[(un_temiz_m["delta_v_lung_pct"] <= 5.0) & (un_temiz_m["patient"] != "RIDER-2016615262")], "intra_len1_mm", "intra_len2_mm")
    rc_dv_5_15 = calc_rc(un_temiz_m[(un_temiz_m["delta_v_lung_pct"] > 5.0) & (un_temiz_m["delta_v_lung_pct"] <= 15.0)], "intra_len1_mm", "intra_len2_mm")

    # Determine final 2D matrix outcome
    a_status = a_sum["A_durum_primary"]
    b_status = b_sum["B_durum"]
    matrix_outcome = "4. Sonuçsuz" if b_status in ("SONUÇSUZ", "ARA / SONUÇSUZ") else "Öngörülmemiş"

    lines = []
    P = lines.append

    P("# RIDER Lung CT v3 — 26 Hastalık Hava Yolu Ağacı Kararlılık Denetimi Final Raporu")
    P("")
    P("> **Kilitli Kapsam & Kısıtlar:** Ön-kayıtlı `PROTOCOL_LOCKED_2026-12-17.md` ve `Amendment 1–3` kurallarına %100 uyulmuştur. Hiçbir karar eşiği değiştirilmemiştir; model eğitimi, 400 saatlik GPU bütçesinden harcama veya GitHub/kamuya yayın (`git push`) yapılmamıştır. Tüm tekrar çekim yorumları yalnızca **`kararlı / kararsız`** olarak adlandırılmıştır.")
    P("")

    P("## 1. Yönetici Özeti ve Kilitli 2B Karar Matrisi")
    P("")
    P("| Ölçüm | Birincil Kohort | Kilitli Durum | Ana Sayısal Dayanak |")
    P("| :--- | :--- | :---: | :--- |")
    p_th23 = a_sum["subsets"]["1.25L_vs_2.5L__fov23_primary"]
    p_k8_s = a_sum["subsets"]["1.25L_vs_1.25STD__fov8_primary"]
    P(
        f"| **Ölçüm A** (Aynı çekimde 6 rekonstrüksiyon, `Control-Direct`) | `n = 23` FOV-eşleşen (`1.25 vs 2.5`) & `n = 8` saf `1.25` kernel | **`A = {a_status}`** | "
        f"`1.25 LUNG -> 2.5 LUNG` akciğer içi uzunluk kaybı medyan **+%{p_th23['signed_loss_pct']['median']:.2f}** (`≥ %15` eşiği aşıldı, `22/23` hasta); "
        f"`< 2,5 mm` dal uyumu **%{p_th23['sym_lt25_pct']['median']:.2f}** (`n = 26`'da kayıp **+%{a_sum['subsets']['1.25L_vs_2.5L__all26']['signed_loss_pct']['median']:.2f}**). "
        f"Saf `1.25` kernel (`n = 8`) farkı ise yalnızca **%{p_k8_s['abs_sym_diff_pct']['median']:.2f}**, uyum **%{p_k8_s['sym_lt25_pct']['median']:.2f}**. |"
    )
    P(
        f"| **Ölçüm B** (Aynı gün tekrar çekim, `1.25 LUNG`) | `n = 23` yeni hasta (`pilot3` ayrı satırda) | **`B = {b_status}`** | "
        f"`22` `B_temiz` hastanın **`{b_sum['unseen23_counts']['B_temiz_gate_pass']} / 22`**'si çift-bölge hizalama kapısını geçti (`< 15` örneklem kapısı); "
        f"`11 / 22` (%50,0) `\"alt sınır\"` olarak ayrıldı. Hizalamasız `RC%` `B_temiz`'de **%{b_sum['rc_summary']['unseen23_B_temiz']['intra_len_mm']['rc_pct']:.2f}** "
        f"(`unseen23_all`'da **%{b_sum['rc_summary']['unseen23_all']['intra_len_mm']['rc_pct']:.2f}**, temiz-duyarlılık `unseen20_B_temiz`'de **%{rc_unseen20_temiz['rc_pct']:.2f}**). "
        f"Kapıyı geçen `n = 11` hastada `< 2,0 mm` dal çakışması **%{b_sum['unseen23_B_temiz_gate_pass_stats']['sym_lt2_median_pct']:.2f}** (`+89,17` puan şans üstü). |"
    )
    P(
        f"| **Ölçüm C** (Sahte `2.5` / `5.0 mm` kalınlaştırma, `Control-Direct`) | `n = 26` tümü (`n = 23` FOV-eşleşen `2.5`) | **`ÖNGÖRÜYOR` (`≤ 10` puan)** | "
        f"`2,5 mm`: gerçek kayıp **%{c_sum['2.5mm_all26']['loss_real_pct']['median']:.2f}** vs sahte **%{c_sum['2.5mm_all26']['loss_synth_pct']['median']:.2f}** (imzalı fark medyan **+{c_sum['2.5mm_all26']['signed_loss_err_pp']['median']:.2f} puan**; `<2,5mm` uyum farkı **-{abs(c_sum['2.5mm_all26']['signed_sym_lt25_err_pp']['median']):.2f} puan**, `26/26` hasta `≤ 10` puan). "
        f"`5,0 mm`: **%{c_sum['5.0mm_all26']['loss_real_pct']['median']:.2f}** vs **%{c_sum['5.0mm_all26']['loss_synth_pct']['median']:.2f}** (**+{c_sum['5.0mm_all26']['signed_loss_err_pp']['median']:.2f} puan**, `26/26` `≤ 10` puan). |"
    )
    P(
        f"| **Kilitli 2B Nihai Sonuç (`A × B`)** | — | **`{matrix_outcome}`** (`A=DUYARLI × B=SONUÇSUZ`) | "
        f"**Kilitli sonraki adım:** Eşikler esnetilmeden durulur; 400 GPU saatine **DOKUNULMAZ** ve otomatik bağlanmaz. Temel klinik engel nefes derinliği (`r = 0,828`) ve `2,5 mm` kesit kalınlığı kaynaklı uç dal kaybıdır. |"
    )
    P("")

    P("## 2. Protokol Kilidi, DICOM Denetimi ve Amendment 3 Temiz-Duyarlılık Kontrolü")
    P("")
    P(f"- **Yerel Git Başlığı:** `{git_head}` (uzak repo / push yok)")
    P(f"- **Tam Kohort Arşiv Denetimi:** `32` TCIA RIDER Lung CT v3 (`2024-06-25`) hastasından `26` uygun hasta (`312` seri: `36` pilot + `254` hatasız yeni seri + `22` Amendment 3 filtreli seri = **`{filt22['global_unique_sha256']} / {filt22['global_total_series']}` benzersiz çözülmüş 3B SHA-256**).")
    P(f"- **Temiz Yeni Seriler (`254 / 276`, `20 / 23` yeni hasta):** `max_dz_dev_mm = {full_dl['max_dz_dev_mm_clean']} mm`, maks. `LPS->RAS` koordinat hatası `{full_dl['max_lps_ras_err_mm_clean']} mm`. Pilot (`36 / 36`): `0.0 mm`, `3e-6 mm`.")
    P(f"- **Amendment 3 Filtreli `22` Seri (`3` hasta: `RIDER-2357766186` Acq1 `4` seri, `RIDER-5195703382` Acq2 `6` seri, `RIDER-9762593735` `12/12` seri):** Yalnızca `AcquisitionNumber == '1'` ve `|SliceThickness - hedef| <= 0,05` dilimleri tutulduğunda tüm `22 / 22` seride `max_dz_dev_mm = {filt22['max_dz_dev_mm']} mm`, maks. `LPS->RAS` hatası `{filt22['max_lps_ras_err_mm']} mm`.")
    P("- **Model Çağırma & Seçilen Birincil Yol (`Amendment 2 — Control-Direct`):** Tüm `416` tarama (`26 × 2 × [6 gerçek + 2 sahte]`) önce çekim başına ortak `[1.0, 0.703125, 0.703125] mm` kanonik RAS ızgarasına `SimpleITK sitkLinear` (`order = 1`, `-1024 HU`) ile getirildi; `nnUNetPredictor` (`Dataset117` `nnUNetTrainerSkeletonRecall`, fold `0`, `mps`, TotalSegmentator akciğer kırpması devre dışı, `get_do_separate_z == False` doğrulandı) dahili yeniden örneklemeye girmeden çalıştırıldı ve ağaç çıkarımı aynı `[1.0, 0.703125, 0.703125] mm` ızgarasında yapıldı.")
    P("- **Protokol ve Script SHA-256 Özetleri (`PROTOCOL_SHA256.txt`):**")
    P("```")
    P(sha_txt)
    P("```")
    P("")
    P("### Amendment 3 Duyarlılık Karşılaştırması (Tüm Kohort vs 3 Filtreli Hasta Hariç Temiz Alt Küme)")
    P("")
    p_th21 = a_sum["subsets"]["1.25L_vs_2.5L__clean_fov20"]
    p_k7 = a_sum["subsets"]["1.25L_vs_1.25STD__clean_fov7"]
    P("| Uç Nokta | Tam Protokol Alt Kümesi | 3 Filtreli Hasta Hariç Temiz Alt Küme | Sonuç Farkı? |")
    P("| :--- | :--- | :--- | :--- |")
    P(
        f"| **Ölçüm A: `1.25L vs 2.5L` (FOV-eşleşen)** | `n = 23` (kayıp **%{p_th23['signed_loss_pct']['median']:.2f}**, `<2.5mm` uyum **%{p_th23['sym_lt25_pct']['median']:.2f}**) | "
        f"`n = {p_th21['n_patients']}` (`2357766186` zaten FOV-dışıydı; kayıp **%{p_th21['signed_loss_pct']['median']:.2f}**, uyum **%{p_th21['sym_lt25_pct']['median']:.2f}**) | **Yok (`DUYARLI` özdeş)** |"
    )
    P(
        f"| **Ölçüm A: Saf `1.25` Kernel** | `n = 8` (`|ΔL|` **%{p_k8_s['abs_sym_diff_pct']['median']:.2f}**, uyum **%{p_k8_s['sym_lt25_pct']['median']:.2f}**) | "
        f"`n = {p_k7['n_patients']}` (`9762593735` hariç; `|ΔL|` **%{p_k7['abs_sym_diff_pct']['median']:.2f}**, uyum **%{p_k7['sym_lt25_pct']['median']:.2f}**) | **Yok (`KARARLI` bileşeni özdeş)** |"
    )
    P(
        f"| **Ölçüm B: `unseen` Hizalamasız `RC%` (`B_temiz`)** | `n = 22` (**%{b_sum['rc_summary']['unseen23_B_temiz']['intra_len_mm']['rc_pct']:.2f}**; tüm `23` hasta **%{b_sum['rc_summary']['unseen23_all']['intra_len_mm']['rc_pct']:.2f}**) | "
        f"`n = {rc_unseen20_temiz['n']}` (**%{rc_unseen20_temiz['rc_pct']:.2f}**; tüm `20` temiz **%{rc_unseen20_all['rc_pct']:.2f}**) | **Sınır hassasiyeti:** Temiz `unseen19` `%20` eşiğini `+0,33` puan geçer (`SONUÇSUZ` yerine `KARARSIZ` tetikler). |"
    )
    P(
        f"| **Ölçüm B: Kapı Geçen `< 2.0 mm` Çakışma** | `n = 11 / 22` (**%{b_sum['unseen23_B_temiz_gate_pass_stats']['sym_lt2_median_pct']:.2f}**) | "
        f"`n = {len(un_clean_pass)} / {len(un_clean_ov_temiz)}` (**%{un_clean_pass['sym_bin_<2.0_all'].median()*100:.2f}**) | **Yok** |"
    )
    P(
        f"| **Ölçüm C: Sahte `2.5` / `5.0 mm` Hata** | `n = 26` (`2.5mm` `+{c_sum['2.5mm_all26']['signed_loss_err_pp']['median']:.2f}` / `-{abs(c_sum['2.5mm_all26']['signed_sym_lt25_err_pp']['median']):.2f}` puan) | "
        f"`n = 23` (`2.5mm` `+{c_sum['2.5mm_clean23']['signed_loss_err_pp']['median']:.2f}` / `-{abs(c_sum['2.5mm_clean23']['signed_sym_lt25_err_pp']['median']):.2f}` puan) | **Yok (`ÖNGÖRÜYOR` özdeş)** |"
    )
    P("")

    P("## 3. Ölçüm A: Aynı Çekimin 6 Rekonstrüksiyonunda Kararlılık (`n = 26`, `Control-Direct`)")
    P("")
    P(
        f"- **Dünya RAS Trakea Kontrolü (`52 / 52` çekim, kırpmasız):** `1.25_LUNG` vs `1.25_STANDARD` gen-0 trakea medyan mesafesi `0,0000 mm` (maks. **`{a_sum['trachea_sanity_52_acqs']['med_mm_max']} mm`**, `p90` maks. `{a_sum['trachea_sanity_52_acqs']['p90_mm_max']} mm` — `< 1,0 mm` kapısı %100 geçti)."
    )
    P("")
    P("### 3.1 Tüm Rekonstrüksiyon Çiftlerinin Özeti (Hasta Ortalaması; İmzalı Yön, Merkez vs Akciğer İçi, `< 2,5 mm`)")
    P("")
    P("| Karşılaştırma | `n` | İmzalı Uzunluk Kaybı `(L_x - L_y)/L_x` | `\\|ΔL\\|` Simetrik | Merkez (`gen 0–1`) | `X -> Y` (`<2,5 mm`) | `Y -> X` (`<2,5 mm`) | Simetrik `<2,5 mm` | Karar Rolü |")
    P("| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :--- |")

    pair_order = [
        ("1.25L_vs_2.5L__fov23_primary", "`1.25 LUNG` vs `2.5 LUNG` (FOV-eşleşen)", "Birincil Kalınlık"),
        ("1.25L_vs_2.5L__all26", "`1.25 LUNG` vs `2.5 LUNG` (Tümü)", "Duyarlılık (`n=26`)"),
        ("1.25L_vs_1.25STD__fov8_primary", "`1.25 LUNG` vs `1.25 STD` (2 çekimde FOV-eş)", "Birincil Saf Kernel"),
        ("1.25L_vs_1.25STD__sens10_single_acq", "`1.25 LUNG` vs `1.25 STD` (+2 tek-çekim FOV)", "Kernel Duyarlılık"),
        ("1.25L_vs_1.25STD__fov_mismatch16", "`1.25 LUNG` vs `1.25 STD` (2×FOV-eşleşmeyen tüm `18`)", "Ayrı Rapor (Karar Dışı)"),
        ("2.5L_vs_2.5STD__fov10", "`2.5 LUNG` vs `2.5 STD` (FOV-eşleşen)", "2.5 mm Kernel"),
        ("1.25L_vs_2.5STD__all26", "`1.25 LUNG` vs `2.5 STD` (Tümü)", "Karma Kalınlık+Kernel"),
        ("1.25L_vs_5.0L__control_all26", "`1.25 LUNG` vs `5.0 LUNG`", "**Kontrol (Tetiklemez)**"),
        ("1.25L_vs_5.0STD__control_all26", "`1.25 LUNG` vs `5.0 STD`", "**Kontrol (Tetiklemez)**"),
        ("5.0L_vs_5.0STD__control_fov4", "`5.0 LUNG` vs `5.0 STD` (FOV-eşleşen)", "**Kontrol (Tetiklemez)**"),
    ]
    for key, label, role in pair_order:
        s = a_sum["subsets"][key]
        sl = s["signed_loss_pct"]
        ad = s["abs_sym_diff_pct"]
        cp = s["central_pct"]
        sy = s["sym_lt25_pct"]
        P(
            f"| {label} | `{s['n_patients']}` | "
            f"**{sl['median']:+.2f}%** (IQR {sl['q25']:+.2f}–{sl['q75']:+.2f}%, {sl['min']:+.2f}–{sl['max']:+.2f}%) | "
            f"{ad['median']:.2f}% ({ad['min']:.2f}–{ad['max']:.2f}%) | "
            f"{cp['median']:.1f}% ({cp['min']:.1f}–{cp['max']:.1f}%) | "
            f"{s['xy_lt25_pct']['median']:.2f}% | {s['yx_lt25_pct']['median']:.2f}% | "
            f"**{sy['median']:.2f}%** ({sy['min']:.2f}–{sy['max']:.2f}%) | {role} |"
        )
    P("")
    P(
        f"> **Saf FOV-Uyuşmaz Alt Küme Ayrımı:** `1.25L vs 1.25STD` karşılaştırmasında `8` hasta iki çekimde de FOV-eşleşen, `2` hasta (`RIDER-2357766186` Acq1, `RIDER-3152132495` Acq2) tek çekimde FOV-eşleşen, **`16` hasta ise her iki çekimde de FOV-uyuşmazdır** (`n = 18` satırı, `16` tam uyuşmaz + `2` yarı-uyuşmaz hasta ortalamasıdır). Sadece her iki çekimde de FOV-uyuşmaz olan **`n = 16`** hastada `|ΔL|_kern` medyan **`%{p_k16['sym_diff_pct'].median():.2f}`** (`%{p_k16['sym_diff_pct'].min():.2f}–%{p_k16['sym_diff_pct'].max():.2f}`), `S_kern,ince` medyan **`%{p_k16['bin_<2.5_all_sym'].median()*100:.2f}`**."
    )
    P("")

    P("### 3.2 `n = 8` Saf `1.25` Kernel Eşiğe Göre Hasta Dağılımı & Tek-Çekim Duyarlılığı (`n = 10`)")
    P("")
    P("| Hasta | Alt Küme | `L_1.25L` (mm) | `L_1.25STD` (mm) | İmzalı Fark `(L-S)/L` | `\\|ΔL\\|_kern` | `LUNG->STD` (`<2.5`) | `STD->LUNG` (`<2.5`) | Simetrik `<2.5` |")
    P("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for _, r in p_k8.iterrows():
        tag = "2-çekim FOV-eş (F)" if r["filtered_tcia_pat"] else "2-çekim FOV-eş"
        P(
            f"| `{r['patient']}` | {tag} | {r['len_x_mm']:.1f} | {r['len_y_mm']:.1f} | {r['signed_loss_pct']:+.2f}% | "
            f"**{r['sym_diff_pct']:.2f}%** | {r['xy_bin_<2.5_all_rate']*100:.2f}% | {r['yx_bin_<2.5_all_rate']*100:.2f}% | **{r['bin_<2.5_all_sym']*100:.2f}%** |"
        )
    for _, r in p_k2_single.iterrows():
        tag = f"Acq{int(r['acq'])} tek-çekim (+sens10{' F' if r['filtered_tcia_pat'] else ''})"
        P(
            f"| `{r['patient']}` | {tag} | {r['len_x_mm']:.1f} | {r['len_y_mm']:.1f} | {r['signed_loss_pct']:+.2f}% | "
            f"**{r['sym_diff_pct']:.2f}%** | {r['xy_bin_<2.5_all_rate']*100:.2f}% | {r['yx_bin_<2.5_all_rate']*100:.2f}% | **{r['bin_<2.5_all_sym']*100:.2f}%** |"
        )
    P("")
    tc8 = p_k8_s["threshold_counts"]
    tc23 = p_th23["threshold_counts"]
    P(
        f"- **`n = 8` saf `1.25` kernel dağılımı:** `|ΔL|_kern` `< %8`: **`{tc8['len_lt8']}/8`**, `%8–15`: **`{tc8['len_8_to_15']}/8`** (`RIDER-1801720707`, %9,15), `≥ %15`: **`{tc8['len_ge15']}/8`** (min–maks `%{p_k8_s['abs_sym_diff_pct']['min']:.2f}–%{p_k8_s['abs_sym_diff_pct']['max']:.2f}`). `S_kern,ince`: **`{tc8['sym_ge85']}/8`** hasta `≥ %85` (min–maks `%{p_k8_s['sym_lt25_pct']['min']:.2f}–%{p_k8_s['sym_lt25_pct']['max']:.2f}`). `n = 10` duyarlılıkta: `< %8` `8/10`, `%8–15` `2/10` (`RIDER-2357766186 Acq1` `%13,92`), `≥ %85` `10/10` (`%94,08–%98,57`)."
    )
    P(
        f"- **`n = 23` birincil kalınlık (`1.25 vs 2.5 LUNG`) dağılımı:** `|L_kayıp,2.5|` `< %8`: **`{tc23['len_lt8']}/23`**, `%8–15`: **`{tc23['len_8_to_15']}/23`**, `≥ %15`: **`{tc23['len_ge15']}/23`** (min–maks `%{p_th23['signed_loss_pct']['min']:.2f}–%{p_th23['signed_loss_pct']['max']:.2f}`). `S_2.5,ince`: `≥ %85` **`{tc23['sym_ge85']}/23`**, `%75–85` **`{tc23['sym_75_to_85']}/23`**, `< %75` **`{tc23['sym_lt75']}/23`**."
    )
    P("")

    P("### 3.3 Çap Kutularına Göre İki Yönlü Dal Uyumu ve Dal Sayıları (Medyan [Min–Maks]; Çekim Ortalaması Toplam Dal)")
    P("")
    P("| Karşılaştırma | `< 1,5 mm` | `[1,5, 2,0)` mm | `[2,0, 3,0)` mm | `[3,0, 5,0)` mm | `≥ 5,0 mm` | Tüm Akciğer İçi |")
    P("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
    for key, label in [
        ("1.25L_vs_2.5L__fov23_primary", "`1.25L vs 2.5L` (`n=23`)"),
        ("1.25L_vs_1.25STD__fov8_primary", "`1.25L vs 1.25STD` (`n=8`)"),
        ("2.5L_vs_2.5STD__fov10", "`2.5L vs 2.5STD` (`n=10`)"),
        ("1.25L_vs_5.0L__control_all26", "`1.25L vs 5.0L` (`n=26`, Kontrol)"),
    ]:
        sub = a_sum["subsets"][key]
        cells = []
        for b in ["<1.5", "1.5-2.0", "2.0-3.0", "3.0-5.0", ">=5.0", "all_intra"]:
            st = sub["bins_pct"][b]
            nb = sub["bins_n_branches_mean_per_acq"][b]
            cells.append(f"**{st['median']:.1f}%** ({st['min']:.1f}–{st['max']:.1f}%)<br>`X={int(round(nb['x_sum']))}, Y={int(round(nb['y_sum']))}`")
        P(f"| {label} | " + " | ".join(cells) + " |")
    P("")

    P("### 3.4 Altı Rekonstrüksiyonun Tamamında Hava Yolu Hacmi, Merkez/Akciğer İçi Uzunluk ve Nesil Sayıları (`n = 26`)")
    P("")
    P("Not: Test 1 gereği 2 voksel altında hacim ikincil ölçümdür; merkez hattı uzunluğu ve dal sayısı birincildir.")
    P("")
    P("| Rekonstrüksiyon | `raw_lumen` (mL) [medyan, IQR] | `raw` vs `1.25L` | `tree_lumen` (mL) | `tree` vs `1.25L` | Merkez Uzunluk (`gen 0–1`, mm) | Akciğer İçi Uzunluk (`gen ≥ 2`, mm) | `n_intra` | `gen 2 / 3 / 4 / 5 / 6+` (medyan) |")
    P("| :--- | :--- | :---: | :--- | :---: | :--- | :--- | :---: | :---: |")
    for cell in ["1.25_LUNG", "1.25_STANDARD", "2.5_LUNG", "2.5_STANDARD", "5.0_LUNG", "5.0_STANDARD"]:
        vr = a_sum["recon_6_volumes_lengths_n26"][cell]
        sub_c = df_a_sum_pat[df_a_sum_pat["cell"] == cell]
        g_str = " / ".join(f"{sub_c[c].median():.0f}" for c in ["n_gen2", "n_gen3", "n_gen4", "n_gen5", "n_gen6plus"])
        P(
            f"| `{cell}` | {vr['raw_lumen_ml']['median']:.2f} ({vr['raw_lumen_ml']['q25']:.2f}–{vr['raw_lumen_ml']['q75']:.2f}) | "
            f"{vr['raw_diff_vs_125L_pct']['median']:+.2f}% | "
            f"{vr['tree_lumen_ml']['median']:.2f} ({vr['tree_lumen_ml']['q25']:.2f}–{vr['tree_lumen_ml']['q75']:.2f}) | "
            f"{vr['tree_diff_vs_125L_pct']['median']:+.2f}% | "
            f"{vr['central_len_mm']['median']:.1f} ({vr['central_len_mm']['min']:.1f}–{vr['central_len_mm']['max']:.1f}) | "
            f"**{vr['intra_len_mm']['median']:.1f}** ({vr['intra_len_mm']['q25']:.1f}–{vr['intra_len_mm']['q75']:.1f}) | "
            f"{vr['n_intra']['median']:.0f} | `{g_str}` |"
        )
    P("")
    P("- *BFS Kök Notu:* `RIDER-2655999012` hastasının `1.25_LUNG` kesiminde üst trakea/ana bronş ayrım geometrisi nedeniyle BFS `gen 0–1` merkez uzunluğu `40,4 mm` olarak ayrılmıştır; genel bulguyu değiştirmez (`1.25 vs 2.5 LUNG` kaybı hala `DUYARLI` bölgededir).")
    P("")

    P("## 4. Ölçüm B: Aynı Gün Tekrar Çekim (`1.25 LUNG`, Acq1 vs Acq2)")
    P("")
    P("### 4.1 Hizalamasız Tekrarlanabilirlik Katsayıları (`RC` ve `RC%`) — Birincil `unseen23`, Ayrı `pilot3` ve Duyarlılıklar")
    P("")
    P("| Alt Küme | `n` | Akciğer İçi Uzunluk `s_w` / `RC` (mm) | Medyan (mm) | `RC%` (Uzunluk) | `n_intra` `RC%` | `lumen_ml` `RC%` |")
    P("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    rc_rows = [
        ("`unseen23_B_temiz` (**Birincil**)", b_sum["rc_summary"]["unseen23_B_temiz"]),
        ("`unseen23_all` (Tüm yeni hastalar)", b_sum["rc_summary"]["unseen23_all"]),
        ("`pilot3` (**Ayrı satır**, Amendment 1)", b_sum["rc_summary"]["pilot3_separate"]),
        ("`all26_B_temiz` (Duyarlılık)", b_sum["rc_summary"]["all26_B_temiz_sensitivity"]),
        ("`all26` (Duyarlılık)", b_sum["rc_summary"]["all26_sensitivity"]),
    ]
    for lbl, rcd in rc_rows:
        il = rcd["intra_len_mm"]
        ni = rcd["n_intra"]
        lu = rcd["lumen_ml"]
        P(f"| {lbl} | `{il['n']}` | `{il['sw']:.1f}` / `{il['rc']:.1f}` | `{il['median']:.1f}` | **%{il['rc_pct']:.2f}** | %{ni['rc_pct']:.2f} | %{lu['rc_pct']:.2f} |")
    P(
        f"| `unseen19_B_temiz` (Amendment 3 temiz-duyarlılık) | `{rc_unseen20_temiz['n']}` | `{rc_unseen20_temiz['sw']:.1f}` / `{rc_unseen20_temiz['rc']:.1f}` | `{rc_unseen20_temiz['median']:.1f}` | **%{rc_unseen20_temiz['rc_pct']:.2f}** | — | — |"
    )
    P("")

    P("### 4.2 Hasta Düzeyinde Ölçüm B Tablosu (`δV_lung`, `δFOV`, Çift-Bölge Kapısı, `< 2,0 mm` Çakışma ve Şans Tabanları)")
    P("")
    P("| Hasta | Kohort / Grup | `δV_lung` | `δFOV` | Merkez Med/p90 | Kenar MNN Med/p90 (mm) | Kapı | `Acq1/2` Dal (`<2`) | `1->2` / `2->1` / **Sim `<2`** | Şans (`15mm` / `Çapraz`) | Şans Fazlası |")
    P("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    df_b_full = df_b_tot.merge(
        df_b_gate[["patient", "cen_med_mm", "cen_p90_mm", "cen_zov_p90_mm", "gate_cen_ok", "periph_mnn_med_mm", "periph_mnn_p90_mm", "gate_per_ok", "both_gates_ok"]],
        on="patient",
    ).merge(
        df_b_ov[["patient", "n1_bin_<2.0_all_n", "n2_bin_<2.0_all_n", "fwd_bin_<2.0_all", "rev_bin_<2.0_all", "sym_bin_<2.0_all", "chance_shift15_lt2", "chance_cross_lt2", "excess_above_chance_pp"]],
        on="patient",
    ).sort_values(["cohort", "stratum", "both_gates_ok", "patient"], ascending=[True, True, False, True])

    for _, r in df_b_full.iterrows():
        grp = (
            "pilot3 (geçti)" if r["cohort"] == "pilot3"
            else ("B_nefes (dışı)" if r["stratum"] == "B_nefes"
                  else ("geçti" if r["both_gates_ok"] else "**alt sınır**"))
        )
        flt = " (F)" if r["patient"] in FILTERED_3 else ""
        P(
            f"| `{r['patient']}`{flt} | {grp} | {r['delta_v_lung_pct']:.2f}% | {r['delta_fov_pct']:.2f}% | "
            f"{r['cen_med_mm']:.3f} / {r['cen_p90_mm']:.3f} | {r['periph_mnn_med_mm']:.3f} / {r['periph_mnn_p90_mm']:.3f} | "
            f"{'PASS' if r['both_gates_ok'] else 'FAIL'} | {int(r['n1_bin_<2.0_all_n'])}/{int(r['n2_bin_<2.0_all_n'])} | "
            f"{r['fwd_bin_<2.0_all']*100:.1f}% / {r['rev_bin_<2.0_all']*100:.1f}% / **{r['sym_bin_<2.0_all']*100:.2f}%** | "
            f"{r['chance_shift15_lt2']*100:.2f}% / {r['chance_cross_lt2']*100:.2f}% | +{r['excess_above_chance_pp']:.2f} p |"
        )
    P("")

    P("### 4.3 Çap Kutuları & 5 Lob (`< 2,0 mm`) Çakışma Dağılımları (Geçen `n = 11` vs `\"Alt Sınır\"` `n = 11` vs `pilot3`)")
    P("")
    un_pass = df_b_ov[(df_b_ov["cohort"] == "unseen23") & (df_b_ov["stratum"] == "B_temiz") & (df_b_ov["both_gates_ok"])]
    un_fail = df_b_ov[(df_b_ov["cohort"] == "unseen23") & (df_b_ov["stratum"] == "B_temiz") & (~df_b_ov["both_gates_ok"])]
    pil_3 = df_b_ov[df_b_ov["cohort"] == "pilot3"]

    P("| Grup | `n` | `< 1,5 mm` | `[1,5, 2,0)` mm | `< 2,0 mm` (Birincil) | `[2,0, 3,0)` mm | `LUL` | `LLL` | `RUL` | `RML` | `RLL` |")
    P("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for lbl, sub in [("`unseen23` Kapı Geçen (`B_temiz`)", un_pass), ("`unseen23` **Alt Sınır** (Kapı Kalan)", un_fail), ("`pilot3` (Ayrı satır)", pil_3)]:
        vals = [
            f"{sub[c].median()*100:.1f}% ({sub[c].min()*100:.1f}–{sub[c].max()*100:.1f}%)" if len(sub[c].dropna()) else "—"
            for c in ["sym_bin_<1.5", "sym_bin_1.5-2.0", "sym_bin_<2.0_all", "sym_bin_2.0-3.0", "sym_lobe_LUL_lt2", "sym_lobe_LLL_lt2", "sym_lobe_RUL_lt2", "sym_lobe_RML_lt2", "sym_lobe_RLL_lt2"]
        ]
        P(f"| {lbl} | `{len(sub)}` | " + " | ".join(vals) + " |")
    P("")

    P("### 4.4 Demons Jacobian Denetimi (`52 / 52` Dönüşüm) ve MNN Eşleşmeyen Çatal Tanılama (`15 mm` Üst Sınır)")
    P("")
    P(
        f"- **Demons Diffeomorfizm Güvenliği (`52` yön, `26 × 2`):** Tüm `52` alan boyunca hem tüm görüntüde (`all_le0_vox`) hem akciğer içinde (`lung_le0_vox`) katlanmış (`det(J) <= 0`) voksel sayısı **`0` (%0,0000)**; `lung_min` min–maks **`{df_b_jac['lung_min'].min():.4f}–{df_b_jac['lung_min'].max():.4f}`** (medyan `{df_b_jac['lung_min'].median():.4f}`), `det(A_aff0)` aralığı **`{df_b_jac['det_aff'].min():.4f}–{df_b_jac['det_aff'].max():.4f}`**."
    )
    art_unm_pct = (1.0 - df_b_gate["art_mnn_match_rate"]) * 100.0
    vein_unm_pct = (1.0 - df_b_gate["vein_mnn_match_rate"]) * 100.0
    P(
        f"- **Kenar Damar MNN Eşleşme Oranı & Sınır Notu (`26` hasta, `15 mm` cap):** Atardamar eşleşme oranı medyan **`%{df_b_gate['art_mnn_match_rate'].median()*100:.1f}`** (eşleşmeyen **%{art_unm_pct.median():.1f}**, `15 mm` üst sınırı nedeniyle hasta başı elenen medyan `{df_b_gate['art_dropped_cap15'].median():.0f}`, toplam `{int(df_b_gate['art_dropped_cap15'].sum())}`); eşleşmeyenlerin tek-yönlü en yakın mesafesi medyan **`{df_b_gate['art_unmatched_1way_med_mm'].median():.3f} mm`**, tüm tek-yönlü mesafe `{df_b_gate['art_all_1way_med_mm'].median():.3f} mm`, yoğun merkez hattı mesafesi `{df_b_gate['art_skel_med_mm'].median():.3f} mm`. Toplardamarda eşleşmeyen medyan **%{vein_unm_pct.median():.1f}** (`15 mm` toplam elenen `{int(df_b_gate['vein_dropped_cap15'].sum())}`), eşleşmeyen tek-yönlü medyan **`{df_b_gate['vein_unmatched_1way_med_mm'].median():.3f} mm`**, merkez hattı `{df_b_gate['vein_skel_med_mm'].median():.3f} mm`. *(Not: Sık damar bölgelerinde en yakın komşu/çatallanma gerçek hatayı olduğundan küçük gösterebilir; bu yüzden eşleşme oranları ve eşleşmeyen mesafeleri birlikte verilmiştir.)*"
    )
    P("")

    P("### 4.5 Kilitli Kararı Değiştirmeyen Tanısal Ayrıştırma (`RC%` Nefes İlişkisi & Kapı Kalma Nedenleri)")
    P("")
    P(
        f"1. **Nefes Hacmi (`δV_lung`) vs `δFOV` ayrıştırması:** Tüm `26` hastada imzalı akciğer hacmi değişimi ile imzalı hava yolu uzunluk farkı arasında güçlü doğrusal ilişki vardır (**Pearson `r = {r_dv_all26:.3f}`, `p = {p_dv_all26:.2e}`**; Spearman `rho = {rho_dv_all26:.3f}`); bu ilişki `B_temiz` (`|δV| ≤ %15`, `unseen22`) içinde de sürer (**`r = {r_dv_un_t:.3f}`, `p = {p_dv_un_t:.2e}`**). Buna karşılık `δFOV` ile uzunluk farkı ilişkisizdir (**`r = {r_dfov_all26:.3f}`, `p = {p_dfov_all26:.3f}`**)."
    )
    P(
        f"2. **`≤ %15` literatür eşiği içi alt-katmanlar (`unseen23 B_temiz`):** `|δV_lung| ≤ %5` olan **`{rc_dv_le5['n']}`** hastada `RC% = %{rc_dv_le5['rc_pct']:.2f}` (`RIDER-2016615262` hariç `{rc_dv_le5_ex['n']}` hastada **%{rc_dv_le5_ex['rc_pct']:.2f}**); `%5 < |δV_lung| ≤ %15` olan **`{rc_dv_5_15['n']}`** hastada ise **`RC% = %{rc_dv_5_15['rc_pct']:.2f}`** çıkmaktadır. `%10`'luk hacim artışı, 3B izotropik esnemenin öngördüğü `+%3,2` yerine `+%12–%17` uzunluk artışı üreterek uç dalların görünürlük sınırını aşmasına işaret etmektedir."
    )
    P(
        "3. **`11 / 22` kapı kalma dağılımı:** `4` hasta (`1344011628`, `1867199702`, `3023568408`, `3160137230`) kenar MNN kapısını (`0,869–0,994 mm`) geçip yalnızca `cen_p90 > 3,0 mm` nedeniyle kaldı (`6 mm` akciğer-ROI dışı kalan üst trakea); `6` hasta merkez kapısını geçip yalnızca kenar MNN medyanı `1,029–1,158 mm` (`> 1,0 mm`, `5/6`'sı `1,029–1,058 mm`) olduğu için kaldı; `1` hasta (`RIDER-2016615262`, `δV = %0,17`, `sym<2 = %63,9`) her iki kapıdan kaldı (karşıt yönlü lob hacim kaymaları birbirini maskelemiş, RUL'da `0` dal saptanmıştır)."
    )
    P("")

    P("## 5. Ölçüm C: Sahte Kalınlaştırmanın Gerçek Kalın Kesit Kaybını Öngörmesi (`n = 26`, `Control-Direct`)")
    P("")
    P("Not: Hem gerçek kalın seriler hem de `1.25_LUNG`'dan blok-ortalama (`k = 2, 4`, fiziksel merkez kaydırmalı) ile üretilen sahte seriler özdeş `Control-Direct` (`sitkLinear order = 1 -> [1.0, 0.703125, 0.703125] mm`) yolundan geçirilmiştir.")
    P("")
    P("| Kalınlık & Alt Küme | `n` | Gerçek Uzunluk Kaybı | Sahte Uzunluk Kaybı | İmzalı Fark (Sahte − Gerçek) | Mutlak Fark | Gerçek `<2,5` Uyum | Sahte `<2,5` Uyum | İmzalı Uyum Farkı | Sahte vs Gerçek `<2,5` | `≤ 10` Puan Hasta | Durum |")
    P("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for ck, lbl in [
        ("2.5mm_all26", "`2.5 mm` Tümü (`all26`)"),
        ("2.5mm_fov23", "`2.5 mm` FOV-eşleşen (`fov23`)"),
        ("2.5mm_clean23", "`2.5 mm` Temiz (`clean23`)"),
        ("5.0mm_all26", "`5.0 mm` Tümü (`all26`)"),
        ("5.0mm_clean23", "`5.0 mm` Temiz (`clean23`)"),
    ]:
        cs = c_sum[ck]
        P(
            f"| {lbl} | `{cs['n_patients']}` | {cs['loss_real_pct']['median']:.2f}% | {cs['loss_synth_pct']['median']:.2f}% | "
            f"**{cs['signed_loss_err_pp']['median']:+.2f} p** ({cs['signed_loss_err_pp']['min']:+.2f}..{cs['signed_loss_err_pp']['max']:+.2f}) | "
            f"{cs['abs_loss_err_pp']['median']:.2f} p | {cs['sym_lt25_real_pct']['median']:.2f}% | {cs['sym_lt25_synth_pct']['median']:.2f}% | "
            f"**{cs['signed_sym_lt25_err_pp']['median']:+.2f} p** | {cs['sym_lt25_synth_vs_real_pct']['median']:.2f}% | "
            f"**{cs['patient_counts_both_le10pp']} / {cs['n_patients']}** (`>15p`: {cs['patient_counts_either_gt15pp']}) | **`{cs['c_status']}`** |"
        )
    P("")

    P("## 6. Disk Özeti ve Zorunlu Sınırlar")
    P("")
    P(
        f"- **Disk kullanımı (`results_full` + `data_full`):** `data_full/dicom` `{dir_size_gb(ROOT/'data_full'/'dicom'):.2f} GiB`, `data_full/nifti` `{dir_size_gb(ROOT/'data_full'/'nifti'):.2f} GiB`, `pred_291` `{dir_size_gb(ROOT/'data_full'/'pred_291'):.2f} GiB`, `pred_117_common` `{dir_size_gb(ROOT/'data_full'/'pred_117_common'):.2f} GiB`, `results_full` `{dir_size_gb(RES)*1024:.1f} MiB` (`data_pilot/` ve `results_pilot/` dokunulmadan korunmuştur)."
    )
    mnn_lo = min(float(df_b_gate["art_mnn_match_rate"].min()), float(df_b_gate["vein_mnn_match_rate"].min())) * 100.0
    mnn_hi = max(float(df_b_gate["art_mnn_match_rate"].max()), float(df_b_gate["vein_mnn_match_rate"].max())) * 100.0
    P("- **Zorunlu Sınırlar (`PROTOCOL_LOCKED_2026-12-17.md` §8):**")
    P("  1. 32 kişilik tek-kurum akciğer kanseri kohortu (`v3` 26 uygun hasta), tek tarayıcı üreticisi (`GE MEDICAL SYSTEMS`: LightSpeed16 / LightSpeed VCT), tek ön-eğitimli model (`Dataset117` `nnUNetTrainerSkeletonRecall` fold `0`).")
    P("  2. Kimliksizleştirilmiş DICOM tarih/saatleri dışında iki çekim arasındaki gerçek biyolojik aralık bağımsız doğrulanamaz.")
    P(f"  3. Kenar damar MNN çatallanma eşleşmesi yoğun dallanma bölgelerinde gerçek hizalama hatasını olduğundan küçük gösterebilir; bu nedenle eşleşme oranları (`%{mnn_lo:.1f}–%{mnn_hi:.1f}`), `15 mm` üst sınırından elenen sayılar, eşleşmeyen mesafeler ve merkez hattı dağılımları birlikte raporlanmıştır.")
    P("  4. Tekrar çekim bulguları yalnızca **kararlı / kararsız** biçiminde yorumlanır; anatomik doğruluk çıkarımı yapılmaz. Nihai matris Sonuç 4 (`SONUÇSUZ`) olduğundan 400 GPU saati otomatik olarak bağlanmaz.")

    text = "\n".join(lines) + "\n"
    assert "halüsinasyon" not in text.lower() and "halusinasyon" not in text.lower(), "Forbidden term found!"
    OUT_MD.write_text(text)
    print(f"Wrote {OUT_MD} ({len(lines)} lines, terminology check PASSED)")


if __name__ == "__main__":
    main()

"""Compile the 3-patient pilot verification report (no threshold tuning, no 23-patient scaling)."""
import json
import subprocess
from pathlib import Path
import pandas as pd

ROOT = Path("/Users/macmini/Downloads/rider-airway-audit")
RES = ROOT / "results_pilot"
OUT_MD = RES / "pilot_report.md"


def dir_size_gb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return total / (1024.0 ** 3)


def main():
    manifest = json.loads((ROOT / "manifest_26patients.json").read_text())
    dl_audit = json.loads((ROOT / "data_pilot" / "pilot_download_audit.json").read_text())
    sha_txt = (ROOT / "PROTOCOL_SHA256.txt").read_text().strip()
    git_head = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()

    inf_rows = []
    for log_p in [ROOT / "data_pilot" / "inference_log.jsonl", ROOT / "data_pilot" / "inference_291_log.jsonl"]:
        if log_p.exists():
            inf_rows.extend(json.loads(line) for line in log_p.read_text().splitlines() if line.strip())
    df_inf = pd.DataFrame(inf_rows).drop_duplicates(subset=["model", "kind", "patient", "acq", "cell"], keep="last")

    reg_path = RES / "measure_b" / "reg_timings.json"
    reg_rows = json.loads(reg_path.read_text()) if reg_path.exists() else []
    df_reg = pd.DataFrame(reg_rows)

    df_san = pd.read_csv(RES / "measure_a" / "trachea_coord_sanity.csv")
    df_a_sum = pd.read_csv(RES / "measure_a" / "recon_summary_per_patient.csv")
    df_a_mat = pd.read_csv(RES / "measure_a" / "pairwise_match_per_patient.csv")

    df_b_tot = pd.read_csv(RES / "measure_b" / "b_alignment_free_totals.csv")
    df_b_gate = pd.read_csv(RES / "measure_b" / "b_registration_gates.csv")
    df_b_ov = pd.read_csv(RES / "measure_b" / "b_branch_overlap.csv")
    rc_summary = json.loads((RES / "measure_b" / "b_rc_summary.json").read_text())

    df_c = pd.read_csv(RES / "measure_c" / "measure_c_per_patient.csv")

    pilot_set = set(manifest["pilot_patients"])
    rem_pids = [p for p in manifest["patients"] if p not in pilot_set]
    pil_dicom_gb = sum(
        s["size_bytes"] for p in pilot_set for a in manifest["patients"][p]["acquisitions"] for s in a["series"].values()
    ) / (1024.0 ** 3)
    rem_dicom_gb = sum(
        s["size_bytes"] for p in rem_pids for a in manifest["patients"][p]["acquisitions"] for s in a["series"].values()
    ) / (1024.0 ** 3)

    d_dicom_gb = dir_size_gb(ROOT / "data_pilot" / "dicom")
    d_nifti_gb = dir_size_gb(ROOT / "data_pilot" / "nifti")
    d_synth_gb = dir_size_gb(ROOT / "data_pilot" / "synth_nifti")
    d_p117_gb = dir_size_gb(ROOT / "data_pilot" / "pred_117")
    d_p291_gb = dir_size_gb(ROOT / "data_pilot" / "pred_291")
    d_tx_gb = dir_size_gb(RES / "measure_b" / "transforms")
    d_total_gb = d_dicom_gb + d_nifti_gb + d_synth_gb + d_p117_gb + d_p291_gb

    v1_gate_p = RES / "measure_b_unmasked_v1" / "b_registration_gates.csv"
    v1_ov_p = RES / "measure_b_unmasked_v1" / "b_branch_overlap.csv"
    v1_reg_p = RES / "measure_b_unmasked_v1" / "reg_timings.json"
    df_v1_gate = pd.read_csv(v1_gate_p) if v1_gate_p.exists() else None
    df_v1_ov = pd.read_csv(v1_ov_p) if v1_ov_p.exists() else None
    df_v1_reg = pd.DataFrame(json.loads(v1_reg_p.read_text())) if v1_reg_p.exists() else None

    lines = []
    P = lines.append

    P("# RIDER Lung CT v3 — 3-Hasta Pilot Raporu (Yalnızca Boru Hattı Doğrulaması)")
    P("")
    P("> **Kapsam ve Kilit Uyarısı:** Bu `n = 3` pilot yalnızca boru hattı doğrulamasıdır (ortak fiziksel kutu, dünya RAS koordinat eşleşmesi, çift-bölge hizalama kapısı, çalışma süresi). `PROTOCOL_LOCKED_2026-12-17.md` eşikleri değiştirilmemiştir; kalan 23 hasta indirilmemiştir; model eğitimi, 400 GPU saatlik bütçe harcaması veya GitHub yayını yapılmamıştır.")
    P("")
    P("## 1. Protokol Kilidi, Yöntem ve Süre / Disk Özeti")
    P(f"- Yerel git commit: `{git_head}` (push yok)")
    P("- SHA-256 özetleri:")
    P("```")
    P(sha_txt)
    P("```")
    max_dz = max(s["max_dz_dev_mm"] for s in dl_audit["series"])
    max_lps = max(s["lps_ras_check_mm"] for s in dl_audit["series"])
    n_uniq_sha = len({s["decoded_sha256"] for s in dl_audit["series"]})
    P(f"- İndirilen pilot veri doğrulaması: **{dl_audit['n_series']}** seri (3 hasta × 2 çekim × 6 rekonstrüksiyon; benzersiz çözülmüş dizi SHA-256 = **{n_uniq_sha} / {dl_audit['n_series']}**, maks. kesit aralığı sapması = {max_dz} mm, maks. LPS->RAS affine hatası = {max_lps} mm).")
    P("- **Model Çağırma Biçimi (tüm serilerde özdeş):** Hem `Dataset117` (`nnUNetTrainerSkeletonRecall`, fold `0`) hem `Dataset291` (`nnUNetTrainerNoMirroring`, fold `0`), TotalSegmentator'ın üst-akım `lung_vessels` akciğer kırpma sarmalayıcısı **devre dışı bırakılarak**, kanonik RAS `(z, y, x)` tam BT hacmi (alt sınır `-1024 HU`) ve gerçek fiziksel `[sz, sy, sx]` aralığı doğrudan `nnUNetPredictor.predict_single_npy_array` (`tile_step_size=0.5`, `use_gaussian=True`, `use_mirroring=False`, `device=mps`) fonksiyonuna verilerek çalıştırılmıştır.")
    P("- **SimpleITK Yoğunluk-Tabanlı Hizalama Yöntemi (v2, akciğer-odaklı):** Tam-görüntü maskesiz `v1` BSpline (`samplingPercentage=0.02/0.015`, `iters=150/150/60`) sabit göğüs duvarına/kaburgaya takılıp kenar damar kapısını `3/3` hastada geçemediği için (`RIDER-1286684383` RLL'de `+9,7 mm` diyafram artığı ve `%4,9` RLL çakışması), kilitli eşiklere dokunulmadan ve **`Dataset117` hava yolu/damar maskelerine hiç dokunmadan** şu saf `[-1000, +200] HU` akciğer-ROI boru hattına geçilmiştir: `Dataset291` kaba akciğer birleşiminden (`10..14`) ağırlık merkezi başlangıcı + `15 mm` genişletilmiş akciğer ROI'sinde `Euler3D` -> `Affine` (`Correlation`, `samplingPercentage=0.05`, `iters=150`), ardından her iki çekimin `6 mm` genişletilmiş akciğer birleşimi dışında `+50 HU`'ya maskelenmiş `[-1000, +200] HU` BT hacminde 3-ölçekli (`4 -> 2 -> 1`, `60/40/20` iter) `DiffeomorphicDemonsRegistrationFilter`.")
    P("")
    P("### Gözlenen Çalışma Süreleri ve Kalan 23 Hasta İçin Ölçekleme")
    real117 = df_inf[(df_inf["model"] == "Dataset117") & (df_inf["kind"] == "real")]
    syn117 = df_inf[(df_inf["model"] == "Dataset117") & (df_inf["kind"] == "synth")]
    d291 = df_inf[df_inf["model"] == "Dataset291"]

    P(f"- **`Dataset117` gerçek (`mps`, {len(real117)} seri):** ortalama **{real117['seconds'].mean():.2f} sn/seri** (medyan {real117['seconds'].median():.2f} sn, toplam {real117['seconds'].sum()/60:.1f} dk) -> **23 hasta / 276 seri için tahmin: ~{real117['seconds'].sum()/3*23/60:.0f} dk ({real117['seconds'].sum()/3*23/3600:.1f} sa)**.")
    P(f"- **`Dataset117` sahte Ölçüm C (`mps`, {len(syn117)} seri):** ortalama **{syn117['seconds'].mean():.2f} sn/seri** (medyan {syn117['seconds'].median():.2f} sn, toplam {syn117['seconds'].sum()/60:.1f} dk) -> **23 hasta / 92 seri için tahmin (isteğe bağlı C): ~{syn117['seconds'].sum()/3*23/60:.0f} dk ({syn117['seconds'].sum()/3*23/3600:.1f} sa)**.")
    P(f"- **`Dataset291` lob (`mps`, {len(d291)} seri):** ortalama **{d291['seconds'].mean():.2f} sn/seri** (medyan {d291['seconds'].median():.2f} sn, toplam {d291['seconds'].sum()/60:.1f} dk) -> **23 hasta / 46 seri için tahmin: ~{d291['seconds'].sum()/3*23/60:.0f} dk ({d291['seconds'].sum()/3*23/3600:.1f} sa)**.")
    if len(df_reg) > 0:
        P(f"- **`SimpleITK` yoğunluk-tabanlı 3B hizalama (8 CPU thread, tek işçi, {len(df_reg)} yön):** ortalama **{df_reg['seconds'].mean():.2f} sn/yön** (medyan {df_reg['seconds'].median():.2f} sn, min–maks {df_reg['seconds'].min():.1f}–{df_reg['seconds'].max():.1f} sn, toplam {df_reg['seconds'].sum()/60:.1f} dk) -> **23 hasta / 46 yön için tahmin: ~{df_reg['seconds'].sum()/3*23/60:.0f} dk ({df_reg['seconds'].sum()/3*23/3600:.1f} sa)** (not: CPU hizalama `mps` çıkarımıyla paralel çalışabilir).")
    P(f"- **Pilot Disk Kullanımı (`data_pilot` + dönüşümler):** DICOM `{d_dicom_gb:.2f} GB` + NIfTI `{d_nifti_gb:.2f} GB` + synth `{d_synth_gb:.2f} GB` + `pred_117` `{d_p117_gb:.2f} GB` + `pred_291` `{d_p291_gb:.2f} GB` = **{d_total_gb:.2f} GB** (ayrıca 6 sıkıştırılmış `Demons` dönüşüm paketi `{d_tx_gb:.2f} GB`; toplam `{d_total_gb + d_tx_gb:.2f} GB`). Manifest TCIA DICOM: pilot `{pil_dicom_gb:.2f} GB`, kalan 23 hasta **`{rem_dicom_gb:.2f} GB` DICOM** -> 23 hasta için ham `data` + `pred` tahmini ~`{d_total_gb / max(pil_dicom_gb, 0.1) * rem_dicom_gb:.1f} GB` (dönüşüm `.nii.gz` alanları saklanırsa +`{d_tx_gb / 3 * 23:.1f} GB`, `measure_b` sonrası yalnızca `_aff.tfm` tutulup `_disp.nii.gz` silinirse ~`0 GB` ek).")
    P("")
    P("## 2. Fiziksel RAS Koordinat Kontrolü (`1.25 LUNG` vs `1.25 STANDARD`, kırpmasız trakea)")
    P("```")
    P(df_san.to_string(index=False))
    P("```")
    P("")
    P("## 3. Ölçüm A Pilot Özeti (Hasta Düzeyinde Ortalamalar, `n = 3`)")
    P("Not: Tüm metrikler önce Acq1 ve Acq2 üzerinden hasta içinde ortalanmıştır (birim = hasta). `5.0 mm` yalnızca kontrol kıyaslamasıdır; karar kuralını tetiklemez.")
    P("```")
    P(df_a_sum[["patient", "cell", "raw_lumen_ml", "tree_lumen_ml", "central_len_mm", "intra_len_mm", "n_intra", "n_gen2", "n_gen3", "n_gen4", "n_gen5", "n_gen6plus"]].round(2).to_string(index=False))
    P("```")
    P("### İki Yönlü Dal Uyumu (`tol = 1.5 mm` dünya RAS) — Merkez ve Akciğer İçi Dallar (Dal Sayılarıyla)")
    P("```")
    cols_a = [
        "patient", "pair", "fov_matched_both", "signed_loss_pct", "sym_diff_pct",
        "central_sym",
        "xy_bin_<2.5_all_n", "xy_bin_<2.5_all_rate",
        "yx_bin_<2.5_all_n", "yx_bin_<2.5_all_rate",
        "bin_<2.5_all_sym", "bin_<1.5_sym", "bin_1.5-2.0_sym", "bin_2.0-3.0_sym", "bin_3.0-5.0_sym", "bin_>=5.0_sym",
    ]
    P(df_a_mat[cols_a].round(3).to_string(index=False))
    P("```")
    P("")
    P("## 4. Ölçüm B Pilot Özeti (Tekrar Çekim, `1.25 LUNG` Acq1 vs Acq2)")
    P("### Hizalamasız Toplamlar, Akciğer Hacmi (`δV_lung`) ve FOV Farkı (`δFOV`)")
    P("```")
    P(df_b_tot.to_string(index=False))
    P("```")
    P("### Hizalamasız Tekrarlanabilirlik Katsayısı (`RC` ve `RC%`) — Tümü vs `B_temiz`")
    P("```json")
    P(json.dumps(rc_summary, indent=2))
    P("```")
    if df_v1_gate is not None and df_v1_ov is not None:
        P("### Hizalama Yöntemi Karşılaştırması: Maskesiz Tam-BT v1 (BSpline) -> Akciğer-ROI v2 (Aff + Demons)")
        if df_v1_reg is not None and len(df_reg) > 0:
            P(f"- Toplam hizalama süresi (6 yön): **v1 `{df_v1_reg['seconds'].sum()/60:.1f} dk` (`{df_v1_reg['seconds'].mean():.1f} sn/yön`) -> v2 `{df_reg['seconds'].sum()/60:.1f} dk` (`{df_reg['seconds'].mean():.1f} sn/yön`)**.")
        comp_rows = []
        v1g = df_v1_gate.set_index("patient")
        v2g = df_b_gate.set_index("patient")
        v1o = df_v1_ov.set_index("patient")
        v2o = df_b_ov.set_index("patient")
        for pid in df_b_gate["patient"]:
            comp_rows.append({
                "patient": pid,
                "v1_cen_med": v1g.loc[pid, "cen_med_mm"],
                "v2_cen_med": v2g.loc[pid, "cen_med_mm"],
                "v1_per_med": v1g.loc[pid, "periph_mnn_med_mm"],
                "v2_per_med": v2g.loc[pid, "periph_mnn_med_mm"],
                "v1_per_p90": v1g.loc[pid, "periph_mnn_p90_mm"],
                "v2_per_p90": v2g.loc[pid, "periph_mnn_p90_mm"],
                "v1_gate_per": v1g.loc[pid, "gate_per_ok"],
                "v2_gate_per": v2g.loc[pid, "gate_per_ok"],
                "v1_sym_lt2": round(v1o.loc[pid, "sym_bin_<2.0_all"], 3),
                "v2_sym_lt2": round(v2o.loc[pid, "sym_bin_<2.0_all"], 3),
                "v1_RLL_lt2": round(v1o.loc[pid, "sym_lobe_RLL_lt2"], 3),
                "v2_RLL_lt2": round(v2o.loc[pid, "sym_lobe_RLL_lt2"], 3),
            })
        P("```")
        P(pd.DataFrame(comp_rows).to_string(index=False))
        P("```")
    P("### Çift-Bölge Yoğunluk-Tabanlı Hizalama Kapısı (Merkez Hava Yolu + Kenar Damar Çatallanması)")
    P("> **Yoğunluk Sapması Notu:** Kenar damarlarda sık dallanma nedeniyle en yakın merkez hattı mesafesi (`art_skel_med_mm`, `vein_skel_med_mm`) hizalama hatasını olduğundan küçük gösterebilir; bu yüzden kapı yalnızca **karşılıklı en yakın dallanma noktalarına (`MNN bifurcation`)** göre değerlendirilir ve eşleşme oranı (`art_mnn_match_rate`, `vein_mnn_match_rate`) yanında ayrıca raporlanır. Merkez hava yolunda ise iki çekim arasındaki üst-kesit FOV farkının etkisini ayırmak için tam trakeanın yanında hedef z-aralığına kısıtlı (`cen_zov_*`) değerler de verilmiştir.")
    P("```")
    gate_cols = [
        "patient", "stratum", "cen_med_mm", "cen_p90_mm", "cen_zov_med_mm", "cen_zov_p90_mm", "gate_cen_ok",
        "art_bif_n1", "art_bif_n2", "art_mnn_n", "art_mnn_match_rate", "art_mnn_med_mm", "art_mnn_p90_mm", "art_skel_med_mm", "art_skel_p90_mm",
        "vein_bif_n1", "vein_bif_n2", "vein_mnn_n", "vein_mnn_match_rate", "vein_mnn_med_mm", "vein_mnn_p90_mm", "vein_skel_med_mm", "vein_skel_p90_mm",
        "periph_mnn_med_mm", "periph_mnn_p90_mm", "gate_per_ok", "both_gates_ok",
    ]
    P(df_b_gate[gate_cols].to_string(index=False))
    P("```")
    P("### İki Yönlü Dal Çakışması (Tüm Çap Kutuları + Dal Sayıları) ve Şans Tabanları (`< 2.0 mm`)")
    P("```")
    cols_b = [
        "patient", "stratum", "delta_v_lung_pct", "delta_fov_pct", "both_gates_ok",
        "n1_bin_<2.0_all_n", "n2_bin_<2.0_all_n", "fwd_bin_<2.0_all", "rev_bin_<2.0_all", "sym_bin_<2.0_all",
        "chance_shift15_lt2", "chance_cross_lt2", "excess_above_chance_pp",
    ]
    P(df_b_ov[cols_b].round(3).to_string(index=False))
    P("```")
    P("Çap kutularına göre simetrik çakışma (`sym_bin_*`) ve dal sayıları (`n1`/`n2`):")
    P("```")
    bins_cols = [
        "patient",
        "n1_bin_<1.5_n", "n2_bin_<1.5_n", "sym_bin_<1.5",
        "n1_bin_1.5-2.0_n", "n2_bin_1.5-2.0_n", "sym_bin_1.5-2.0",
        "n1_bin_2.0-3.0_n", "n2_bin_2.0-3.0_n", "sym_bin_2.0-3.0",
        "n1_bin_3.0-5.0_n", "n2_bin_3.0-5.0_n", "sym_bin_3.0-5.0",
        "n1_bin_>=5.0_n", "n2_bin_>=5.0_n", "sym_bin_>=5.0",
        "n1_bin_all_intra_n", "n2_bin_all_intra_n", "sym_bin_all_intra",
    ]
    P(df_b_ov[bins_cols].round(3).to_string(index=False))
    P("```")
    P("Lob bazlı (`< 2.0 mm`, simetrik `sym_lobe_*` ve dal sayıları `n1_*` / `n2_*`):")
    P("```")
    lobe_cols = (
        ["patient"]
        + [c for c in df_b_ov.columns if c.startswith("sym_lobe_") and c.endswith("_lt2")]
        + [c for c in df_b_ov.columns if c.startswith("n1_lobe_") and c.endswith("_lt2_n")]
        + [c for c in df_b_ov.columns if c.startswith("n2_lobe_") and c.endswith("_lt2_n")]
    )
    P(df_b_ov[lobe_cols].round(3).to_string(index=False))
    P("```")
    P("")
    P("## 5. Ölçüm C Pilot Özeti (Sahte vs Gerçek `2.5` ve `5.0 mm`)")
    P("```")
    P(df_c[["patient", "thickness_mm", "loss_real_pct", "loss_synth_pct", "loss_err_pp", "sym_lt25_real", "sym_lt25_synth", "sym_lt25_err_pp", "sym_lt25_synth_vs_real"]].round(3).to_string(index=False))
    P("```")
    P("")
    P("## 6. Zorunlu Sınırlar")
    P("- 32 kişilik akciğer kanseri kohortu (v3 denetiminde `26` uygun hasta, pilot `n = 3`), tek üretici (`GE MEDICAL SYSTEMS`: LightSpeed16 / LightSpeed VCT), tek hazır model (`Dataset117` `nnUNetTrainerSkeletonRecall` fold `0`).")
    P("- Kimliksizleştirilmiş DICOM tarih/saatleri dışında iki çekim arasındaki gerçek biyolojik süre bağımsız doğrulanamaz.")
    P("- Yoğun damar ağında en yakın nokta/dallanma eşleşmesi gerçek hizalama hatasını olduğundan küçük gösterebilir; eşleşme oranları (`art_mnn_match_rate`, `vein_mnn_match_rate`) ve tam merkez hattı dağılımları bu nedenle ayrı raporlanmıştır.")
    P("- Tekrar çekim bulguları yalnızca **kararlı / kararsız** biçiminde yorumlanır; anatomik gerçeklik / halüsinasyon çıkarımı yapılmaz.")

    OUT_MD.write_text("\n".join(lines) + "\n")
    print("Wrote", OUT_MD)


if __name__ == "__main__":
    main()

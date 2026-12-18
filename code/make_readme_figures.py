"""Make the four README figures from the result tables (and, for figure 1, the saved airway masks).

Run from anywhere:  python code/make_readme_figures.py [PATIENT] [ACQ]
Figures 2 to 4 need only results_full/. Figure 1 also needs data_full/pred_117_common/.
"""
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy import ndimage as ndi, stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results_full"
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

BLUE, BLUE_DARK, ORANGE = "#257de0", "#1757ac", "#f47230"
INK, INK2, GRID, GHOST = "#191919", "#666666", "#e9e9e9", "#d4d4d4"
plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 10, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#cfcfcf",
    "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.8,
    "xtick.major.size": 0, "ytick.major.size": 0, "savefig.facecolor": "white",
})


def fmt(v):
    """Signed percent with a true minus sign; one decimal for small numbers."""
    txt = f"{abs(v):.1f}" if abs(v) < 10 else f"{abs(v):.0f}"
    return ("\u2212" if v < 0 else "") + txt + "%"


def titles(fig, title, subtitle, y=0.985):
    fig.text(0.012, y, title, fontsize=14, fontweight="bold", va="top")
    fig.text(0.012, y - 0.075, subtitle, fontsize=10, color=INK2, va="top")


def tidy(ax, grid_axis="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig1_three_trees(patient, acq):
    pred = ROOT / "data_full" / "pred_117_common" / patient
    if not pred.exists():
        print("figure 1 skipped: no masks for", patient)
        return
    ra = pd.read_csv(RES / "measure_a" / "recon_summary_per_acq.csv")
    cells = [("1.25_LUNG", "1.25 mm slices"), ("2.5_LUNG", "2.5 mm slices"), ("5.0_LUNG", "5 mm slices")]
    mips, extent = [], None
    for cell, _ in cells:
        img = nib.as_closest_canonical(nib.load(str(pred / f"acq{acq}_{cell}_common117.nii.gz")))
        lumen = np.asarray(img.dataobj) == 1          # (x, y, z) in RAS
        lab, n = ndi.label(lumen, structure=np.ones((3, 3, 3)))
        if n > 1:                                      # keep the connected tree, as the measurements do
            lumen = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
        mips.append(lumen.max(axis=1).T)               # coronal projection, rows = z
        sx, _, sz = img.header.get_zooms()[:3]
    ref = mips[0]
    rows, cols = np.where(ref)
    pad_r, pad_c = int(12 / sz), int(12 / sx)
    r0, r1 = max(rows.min() - pad_r, 0), min(rows.max() + pad_r + 1, ref.shape[0])
    c0, c1 = max(cols.min() - pad_c, 0), min(cols.max() + pad_c + 1, ref.shape[1])
    extent = [0, (c1 - c0) * sx, 0, (r1 - r0) * sz]
    lens = {c: float(ra[(ra.patient == patient) & (ra.acq == acq) & (ra.cell == c)].intra_len_mm.iloc[0]) for c, _ in cells}

    fig, axes = plt.subplots(1, 3, figsize=(12, 6.0))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.81, bottom=0.17, wspace=0.03)
    for i, (ax, (cell, label)) in enumerate(zip(axes, cells)):
        rgb = np.ones(ref.shape + (3,))
        ghost = np.array(matplotlib.colors.to_rgb(GHOST))
        tree = np.array(matplotlib.colors.to_rgb(BLUE_DARK))
        if i > 0:
            rgb[ref] = ghost
        rgb[mips[i]] = tree
        ax.imshow(rgb[r0:r1, c0:c1][::-1], extent=extent, interpolation="nearest")
        ax.set_axis_off()
        ax.set_title(label, fontsize=12, fontweight="bold", pad=6)
        txt = f"{lens[cell]:,.0f} mm of airway inside the lungs"
        if i > 0:
            txt += f"\n{(lens[cells[0][0]] - lens[cell]) / lens[cells[0][0]] * 100:.0f}% less than with 1.25 mm slices"
        ax.text(0.5, -0.02, txt, transform=ax.transAxes, ha="center", va="top", fontsize=10, color=INK)
    titles(fig, "Same person, same scan, three slice thicknesses",
           "Blue: the airways an AI model finds. Grey: what it found on the thinnest slices and lost on the thicker ones.")
    fig.text(0.012, 0.012, f"{patient}, scan {acq}, lung filter. Front view of the connected airway mask from TotalSegmentator, all depths overlaid.",
             fontsize=8, color=INK2)
    fig.savefig(OUT / "fig1_three_trees.png", dpi=160)
    plt.close(fig)


def fig2_volume_hides_it():
    c = pd.read_csv(RES / "measure_c" / "synth_vs_real_per_patient.csv")
    x = [0, 1, 2]
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    fig.subplots_adjust(left=0.10, right=0.80, top=0.80, bottom=0.12)
    rng = np.random.default_rng(1)
    for kind, color, name in [("len", BLUE, "Airway length"), ("vol", ORANGE, "Airway volume")]:
        med, q1, q3, syn = [0.0], [0.0], [0.0], [None]
        for th, xi in [(2.5, 1), (5.0, 2)]:
            d = c[c.thickness_mm == th]
            if kind == "len":
                real = -(d.len_125_mm - d.len_real_mm) / d.len_125_mm * 100
                sim = -(d.len_125_mm - d.len_synth_mm) / d.len_125_mm * 100
            else:
                real = -(d.vol_125_ml - d.vol_real_ml) / d.vol_125_ml * 100
                sim = -(d.vol_125_ml - d.vol_synth_ml) / d.vol_125_ml * 100
            ax.scatter(xi + (0.10 if kind == "vol" else -0.10) + rng.uniform(-0.04, 0.04, len(real)), real,
                       s=12, color=color, alpha=0.28, linewidths=0, zorder=2)
            med.append(real.median()); q1.append(real.quantile(.25)); q3.append(real.quantile(.75)); syn.append(sim.median())
        off = 0.10 if kind == "vol" else -0.10
        xs = [0] + [v + off for v in x[1:]]
        ax.plot(xs, med, color=color, linewidth=2, zorder=3)
        ax.scatter(xs, med, s=70, color=color, edgecolors="white", linewidths=2, zorder=4)
        ax.scatter([xs[1] + 0.13, xs[2] + 0.13], syn[1:], s=70, facecolors="white", edgecolors=color, linewidths=2,
                   marker="D", zorder=4)
        ax.text(xs[2] + 0.30, med[2], f"{name}\n{fmt(med[2])} at 5 mm", color=INK, fontsize=10, va="center")
        if kind == "vol":
            ax.text(xs[1], med[1] + 4.5, f"{fmt(med[1])}", color=INK, fontsize=10, ha="center", va="bottom")
        else:
            ax.text(xs[1] - 0.08, med[1] - 5, f"{fmt(med[1])}", color=INK, fontsize=10, ha="right", va="center")
    ax.axhline(0, color="#bdbdbd", linewidth=0.8)
    ax.set_xticks(x, ["1.25 mm", "2.5 mm", "5 mm"])
    ax.set_xlim(-0.4, 2.45)
    ax.set_ylim(-95, 8)
    ax.set_ylabel("Change from 1.25 mm slices (%)")
    tidy(ax)
    h1 = ax.scatter([], [], s=70, color="#555555", edgecolors="white", linewidths=2)
    h2 = ax.scatter([], [], s=70, facecolors="white", edgecolors="#555555", linewidths=2, marker="D")
    ax.legend([h1, h2], ["real thick slices (median)", "thin slices averaged on a computer"], frameon=False,
              loc="lower left", fontsize=9)
    titles(fig, "Volume barely moves. Length falls fast.",
           "26 people. Small dots are people, big dots are medians.")
    fig.savefig(OUT / "fig2_volume_vs_length.png", dpi=160)
    plt.close(fig)


def fig3_breath():
    b = pd.read_csv(RES / "measure_b" / "b_alignment_free_totals_26.csv")
    dv = (b.lung_vol2_L / b.lung_vol1_L - 1) * 100
    dl = (b.intra_len2_mm / b.intra_len1_mm - 1) * 100
    fit = stats.linregress(np.log(b.lung_vol2_L / b.lung_vol1_L), np.log(b.intra_len2_mm / b.intra_len1_mm))
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    fig.subplots_adjust(left=0.10, right=0.97, top=0.80, bottom=0.12)
    ax.axvspan(-5, 5, color="#f2f2f2", zorder=0)
    ax.text(0, 27.5, "same breath\n(within 5%)", ha="center", va="top", fontsize=9, color=INK2)
    xx = np.linspace(-22, 22, 200)
    yfit = (np.exp(fit.intercept) * (1 + xx / 100) ** fit.slope - 1) * 100
    ystr = ((1 + xx / 100) ** (1 / 3) - 1) * 100
    ax.plot(xx, ystr, color="#9c9c9c", linewidth=2, zorder=2)
    ax.plot(xx, yfit, color=BLUE_DARK, linewidth=2, zorder=2)
    ax.scatter(dv, dl, s=60, color=BLUE, edgecolors="white", linewidths=1.5, zorder=3)
    ax.axhline(0, color="#bdbdbd", linewidth=0.8, zorder=1)
    ax.axvline(0, color="#bdbdbd", linewidth=0.8, zorder=1)
    ax.text(21.5, yfit[-1] + 1.2, "What the model found:\n10% more air, about 12% more airway", ha="right", va="bottom",
            fontsize=10, color=BLUE_DARK)
    ax.text(21.5, -1.6, "If the lung only stretched:\n10% more air, about 3% more airway", ha="right", va="top",
            fontsize=10, color=INK2)
    ax.set_xlim(-22, 22)
    ax.set_ylim(-28, 29)
    ax.set_xlabel("Change in lung air between the two scans (%)")
    ax.set_ylabel("Change in airway length (%)")
    tidy(ax, grid_axis="both")
    titles(fig, "A deeper breath shows more airway",
           f"Two scans of the same person, about 8 minutes apart. 26 people, r = {fit.rvalue:.2f}.")
    fig.savefig(OUT / "fig3_breath.png", dpi=160)
    plt.close(fig)


def fig4_what_moves_it():
    acq = pd.read_csv(RES / "measure_a" / "pairwise_match_per_acq.csv")
    per = pd.read_csv(RES / "measure_a" / "pairwise_match_per_patient.csv")

    def fov_both(pair):
        g = acq[acq.pair == pair].groupby("patient").fov_matched_acq
        ok = g.agg(lambda s: s.astype(str).str.lower().isin(["true", "1"]).all())
        return set(ok[ok].index)

    def per_patient(pair, only=None):
        d = per[per.pair == pair]
        if only is not None:
            d = d[d.patient.isin(only)]
        return d.signed_loss_pct.abs().values

    b = pd.read_csv(RES / "measure_b" / "b_alignment_free_totals_26.csv")
    dv = (b.lung_vol2_L - b.lung_vol1_L).abs() / (0.5 * (b.lung_vol1_L + b.lung_vol2_L)) * 100
    dl = ((b.intra_len2_mm - b.intra_len1_mm).abs() / b.intra_len1_mm * 100).values
    groups = [
        ("Sharp vs soft image filter, same scan", per_patient("1.25_LUNG__vs__1.25_STANDARD", fov_both("1.25_LUNG__vs__1.25_STANDARD"))),
        ("Repeat scan, same breath (within 5%)", dl[(dv <= 5).values]),
        ("Repeat scan, breath 5 to 15% apart", dl[((dv > 5) & (dv <= 15)).values]),
        ("2.5 mm instead of 1.25 mm slices", per_patient("1.25_LUNG__vs__2.5_LUNG", fov_both("1.25_LUNG__vs__2.5_LUNG"))),
        ("5 mm instead of 1.25 mm slices", per_patient("1.25_LUNG__vs__5.0_LUNG")),
    ]
    fig, ax = plt.subplots(figsize=(10, 5.4))
    fig.subplots_adjust(left=0.36, right=0.95, top=0.78, bottom=0.12)
    rng = np.random.default_rng(2)
    for i, (name, vals) in enumerate(groups):
        y = len(groups) - 1 - i
        med = float(np.median(vals))
        ax.barh(y, med, height=0.42, color=BLUE, alpha=0.9, zorder=2)
        ax.scatter(vals, y + rng.uniform(-0.13, 0.13, len(vals)), s=11, color="#2b2b2b", alpha=0.55, linewidths=0, zorder=3)
        ax.text(max(med, vals.max()) + 2.0, y, f"{med:.1f}%", va="center", fontsize=10, color=INK)
        ax.text(-1.5, y, f"{name}  ({len(vals)})", va="center", ha="right", fontsize=10, color=INK)
    ax.set_yticks([])
    ax.set_xlim(0, 100)
    ax.set_xlabel("How much the airway length inside the lungs changes (%)")
    tidy(ax, grid_axis="x")
    ax.spines["left"].set_visible(False)
    titles(fig, "What moves the number",
           "Bars are medians, dots are people, people per row in brackets. One person whose breath differed by 20% is left out.")
    fig.savefig(OUT / "fig4_what_moves_it.png", dpi=160)
    plt.close(fig)


def fig5_lung_volume_fix():
    """Exploratory, found after the protocol was locked: divide by lung volume and compare repeatability."""
    b = pd.read_csv(RES / "measure_b" / "b_alignment_free_totals_26.csv")
    v1, v2 = b.lung_vol1_L * 1000, b.lung_vol2_L * 1000

    def rc(a1, a2):
        sw = np.sqrt(np.mean((a2 - a1) ** 2) / 2)
        return 1.96 * np.sqrt(2) * sw / np.median((a1 + a2) / 2) * 100

    L1, L2, U1, U2 = b.intra_len1_mm, b.intra_len2_mm, b.lumen1_ml, b.lumen2_ml
    rows = [
        ("Airway length", rc(L1, L2), BLUE),
        ("Airway length \u00f7 lung size (cube root of lung volume)", rc(L1 / v1 ** (1 / 3), L2 / v2 ** (1 / 3)), BLUE),
        ("Airway length \u00f7 lung volume", rc(L1 / v1, L2 / v2), BLUE_DARK),
        ("Airway volume", rc(U1, U2), ORANGE),
        ("Airway volume \u00f7 lung volume", rc(U1 / v1, U2 / v2), "#c4501a"),
    ]
    fig, ax = plt.subplots(figsize=(10, 5.0))
    fig.subplots_adjust(left=0.42, right=0.95, top=0.76, bottom=0.14)
    ys = [5.2, 4.2, 3.2, 1.6, 0.6]
    for (name, val, color), y in zip(rows, ys):
        ax.barh(y, val, height=0.5, color=color, zorder=2)
        ax.text(val - 0.3, y, f"{val:.1f}%", va="center", ha="right", fontsize=10, color="white", fontweight="bold", zorder=3)
        ax.text(-0.6, y, name, va="center", ha="right", fontsize=10, color=INK)
    for x, lab in [(12, "my stable line (12%)"), (20, "my unstable line (20%)")]:
        ax.axvline(x, ymax=0.9, color="#9c9c9c", linewidth=1, zorder=1)
        ax.text(x + 0.2, 5.95, lab, ha="left", va="center", fontsize=9, color=INK2)
    ax.set_yticks([])
    ax.set_xlim(0, 24)
    ax.set_ylim(0, 6.5)
    ax.set_xlabel("Repeatability coefficient between the two same-day scans (% of the median)")
    tidy(ax, grid_axis="x")
    ax.spines["left"].set_visible(False)
    titles(fig, "Divide by lung volume and the breathing noise halves",
           "26 people, two scans each. Found after the rules were locked, so treat it as a lead, not a result.", y=0.985)
    fig.savefig(OUT / "fig5_lung_volume_fix.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    patient = sys.argv[1] if len(sys.argv) > 1 else "RIDER-1500037140"
    acq_n = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    fig1_three_trees(patient, acq_n)
    fig2_volume_hides_it()
    fig3_breath()
    fig4_what_moves_it()
    fig5_lung_volume_fix()
    print("figures written to", OUT)

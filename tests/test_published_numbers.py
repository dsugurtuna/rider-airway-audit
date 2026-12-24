"""Work out the results in the README again from results_full/."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
README = " ".join((REPO / "README.md").read_text(encoding="utf-8").split())

rebuilds = pd.read_csv(REPO / "results_full/measure_a/pairwise_match_per_patient.csv")
repeats = pd.read_csv(REPO / "results_full/measure_b/b_alignment_free_totals_26.csv")
overlap = pd.read_csv(REPO / "results_full/measure_b/b_branch_overlap_26.csv")
simulated = pd.read_csv(REPO / "results_full/measure_c/synth_vs_real_per_patient.csv")

REPAIRED = {"RIDER-2357766186", "RIDER-5195703382", "RIDER-9762593735"}


def says(text, page=README):
    assert text in page, f"the page does not say: {text}"


def against_thin(other, same_area=True):
    """One row per person: 1.25 mm sharp slices against another rebuild of the same scan."""
    rows = rebuilds[rebuilds.pair == f"1.25_LUNG__vs__{other}"]
    return rows[rows.fov_matched_both] if same_area else rows


def repeatability(rows, one="intra_len1_mm", two="intra_len2_mm", divide_by=None):
    """Repeatability coefficient as a percentage of the median."""
    a, b = rows[one], rows[two]
    if divide_by:
        a, b = a / divide_by(rows.lung_vol1_L), b / divide_by(rows.lung_vol2_L)
    within = np.sqrt(np.mean((b - a) ** 2) / 2)
    return 1.96 * np.sqrt(2) * within / np.median((a + b) / 2) * 100


def test_thicker_slices_hide_airway():
    at_25 = against_thin("2.5_LUNG")
    assert len(at_25) == 23
    says(f"the model found {at_25.signed_loss_pct.median():.0f}% less airway inside the lungs (median)")
    assert (at_25.signed_loss_pct > 0).all()
    says(f"{(at_25.signed_loss_pct > 15).sum()} of them lost more than 15%")
    says(f"At 5 mm, {against_thin('5.0_LUNG', same_area=False).signed_loss_pct.median():.0f}% of it was gone")


def test_volume_barely_moves():
    lost = against_thin("2.5_LUNG", same_area=False).vol_signed_loss_pct.median()
    says(f"airway volume fell by only {lost:.1f}%")


def test_thick_slices_lose_branches():
    at_25 = against_thin("2.5_LUNG")
    says(f"{at_25['yx_bin_<2.5_all_rate'].median():.0%} were also there on 1.25 mm slices")
    says(f"only {at_25['xy_bin_<2.5_all_rate'].median():.0%} made it")


def test_the_filter_barely_matters():
    soft = against_thin("1.25_STANDARD")
    assert len(soft) == 8
    says(f"changed the airway length by a median of {soft.signed_loss_pct.abs().median():.1f}%")
    says(f"About {soft['bin_<2.5_all_sym'].median():.0%} of the small branches matched")


def test_breathing():
    change = (repeats.intra_len2_mm - repeats.intra_len1_mm).abs() / repeats.intra_len1_mm * 100
    breath = repeats.delta_v_lung_pct
    says(f"the airway length changed by a median of {change[breath <= 5].median():.1f}%")
    says(f"it changed by {change[(breath > 5) & (breath <= 15)].median():.0f}%")

    air = np.log(repeats.lung_vol2_L / repeats.lung_vol1_L)
    airway = np.log(repeats.intra_len2_mm / repeats.intra_len1_mm)
    slope = np.polyfit(air, airway, 1)[0]
    says(f"A 10% deeper breath showed about {(1.1 ** slope - 1) * 100:.0f}% more airway")
    says(f"you would expect about {(1.1 ** (1 / 3) - 1) * 100:.0f}%")
    assert np.corrcoef(air, airway)[0, 1] ** 2 == pytest.approx(2 / 3, abs=0.03)
    says("about two thirds of the change")


def test_the_simulation():
    for mm in (2.5, 5.0):
        rows = simulated[simulated.thickness_mm == mm]
        assert len(rows) == 26
        assert (rows.loss_synth_pct - rows.loss_real_pct).abs().max() < 8
        says(f"{rows.loss_synth_pct.median():.1f}% against {rows.loss_real_pct.median():.1f}% at {mm:g} mm")


def test_repeat_scans():
    new = repeats[repeats.cohort == "unseen23"]
    close = new[new.stratum == "B_temiz"]           # breath within 15%
    passed = overlap[(overlap.cohort == "unseen23") & (overlap.stratum == "B_temiz") & overlap.both_gates_ok]
    says(f"only {len(passed)} of {len(close)} people passed it")
    says(f"came out at {repeatability(close):.1f}%")
    says(f"it becomes {repeatability(close[~close.patient.isin(REPAIRED)]):.1f}%")
    says(f"it is {repeatability(new):.1f}%")
    same_breath = close.delta_v_lung_pct <= 5
    says(f"With the same breath, this number is {repeatability(close[same_breath]):.0f}%")
    says(f"With a different breath, it is {repeatability(close[~same_breath]):.0f}%")
    says(f"about {passed['sym_bin_<2.0_all'].median():.0%} of the small branches")
    assert passed.chance_max_lt2.median() == pytest.approx(0.01, abs=0.005)


def test_dividing_by_lung_volume():
    whole, size = lambda v: v, np.cbrt
    says(f"drops from {repeatability(repeats):.0f}% to {repeatability(repeats, divide_by=whole):.0f}%")
    says(f"only brings length down to {repeatability(repeats, divide_by=size):.0f}%")
    volume = dict(one="lumen1_ml", two="lumen2_ml")
    says(f"it drops from {repeatability(repeats, **volume):.0f}% to {repeatability(repeats, **volume, divide_by=whole):.0f}%")

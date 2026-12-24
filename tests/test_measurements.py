"""The measurement code gives the right answer on things I can work out by hand."""
import numpy as np
import pandas as pd
import pytest

import measure_a
from control_common_grid import SP_ZYX, analyse_airway_direct_grid
from run_full_measure_ac import eval_a_decision, eval_c_status
from run_full_measure_b import calc_rc
from run_inference import make_synthetic_thick

# A made-up airway tree. Each branch: start, end (x, y, z in mm) and radius (mm).
TRACHEA = [((70, 40, 130), (70, 40, 90), 6.0)]
MAIN = [((70, 40, 90), (45, 40, 70), 4.0), ((70, 40, 90), (95, 40, 70), 4.0)]
MIDDLE = [((45, 40, 70), (25, 40, 60), 2.5), ((45, 40, 70), (45, 40, 40), 2.5),
          ((95, 40, 70), (115, 40, 60), 2.5), ((95, 40, 70), (95, 40, 40), 2.5)]
SMALL = [((45, 40, 40), (30, 40, 15), 1.2), ((45, 40, 40), (58, 40, 15), 1.2),
         ((95, 40, 40), (82, 40, 15), 1.2), ((95, 40, 40), (110, 40, 15), 1.2)]


def draw(branches, shift_y=0.0):
    """Fill in the branches on the study's own grid (1.0 x 0.703 x 0.703 mm)."""
    shape = np.ceil(np.array([140, 80, 140]) / SP_ZYX).astype(int)
    z, y, x = (np.arange(n) * s for n, s in zip(shape, SP_ZYX))
    points = np.stack(np.meshgrid(z, y, x, indexing="ij"), axis=-1)[..., ::-1]
    mask = np.zeros(shape, dtype=np.uint8)
    for start, end, radius in branches:
        start, end = np.array(start, float) + (0, shift_y, 0), np.array(end, float) + (0, shift_y, 0)
        along = np.clip(((points - start) @ (end - start)) / np.sum((end - start) ** 2), 0, 1)
        mask[np.linalg.norm(points - (start + along[..., None] * (end - start)), axis=-1) <= radius] = 1
    return mask


def tree(branches, **kw):
    affine = np.diag([SP_ZYX[2], SP_ZYX[1], SP_ZYX[0], 1.0])
    return analyse_airway_direct_grid(draw(branches, **kw), SP_ZYX, affine)[0]


def true_length(branches):
    return sum(np.linalg.norm(np.subtract(end, start)) for start, end, _ in branches)


@pytest.fixture(scope="module")
def full():
    return tree(TRACHEA + MAIN + MIDDLE + SMALL)


def test_length_and_branch_order(full):
    inside = [b for b in full if b["gen"] >= 2]
    assert [sum(b["gen"] == g for b in full) for g in range(4)] == [1, 2, 4, 4]
    assert sum(b["length_mm"] for b in inside) == pytest.approx(true_length(MIDDLE + SMALL), rel=0.05)


def test_lost_branches_show_up_in_one_direction_only(full):
    cut = tree(TRACHEA + MAIN + MIDDLE + SMALL[:2])
    full_to_cut, cut_to_full, _ = measure_a.two_way_match(full, cut)
    assert cut_to_full["bin_<2.5_all_rate"] == 1.0
    assert full_to_cut["bin_<2.5_all_rate"] == 0.5


@pytest.mark.parametrize("shift_mm, match", [(1.0, 1.0), (2.0, 0.0)])
def test_branches_match_within_one_and_a_half_mm(full, shift_mm, match):
    shifted = tree(TRACHEA + MAIN + MIDDLE + SMALL, shift_y=shift_mm)
    assert measure_a.two_way_match(full, shifted)[2]["bin_all_intra_sym"] == match


def test_thick_slices_are_plain_averages_in_the_right_place():
    thin = np.arange(7, dtype=np.float32)[:, None, None] * np.ones((1, 2, 2), np.float32)
    affine = np.diag([0.7, 0.7, 1.25, 1.0])
    affine[2, 3] = -100.0
    thick, spacing, new = make_synthetic_thick(thin, np.array([1.25, 0.7, 0.7]), affine, k=2)
    assert thick[:, 0, 0].tolist() == [0.5, 2.5, 4.5]
    assert spacing[0] == 2.5
    assert new[2, 3] == pytest.approx(-100.0 + 1.25 / 2)


def test_repeatability_formula():
    pairs = pd.DataFrame({"one": [100.0, 200.0, 300.0], "two": [110.0, 190.0, 310.0]})
    out = calc_rc(pairs, "one", "two")
    assert out["rc"] == pytest.approx(1.96 * 10, abs=1e-3)
    assert out["rc_pct"] == pytest.approx(19.6 / 195 * 100, abs=0.01)


@pytest.mark.parametrize("numbers, label", [
    ((7.9, 85.0, 7.9, 85.0), "KARARLI"),   # stable
    ((8.0, 85.0, 7.9, 85.0), "ARA"),       # in between
    ((14.9, 75.0, 14.9, 75.0), "ARA"),
    ((15.0, 85.0, 0.0, 100.0), "DUYARLI"),  # sensitive
    ((0.0, 74.9, 0.0, 100.0), "DUYARLI"),
    ((0.0, 100.0, 15.0, 100.0), "DUYARLI"),
    ((0.0, 100.0, 0.0, 74.9), "DUYARLI"),
])
def test_rule_for_slices_and_filters(numbers, label):
    assert eval_a_decision(*numbers)[0] == label


@pytest.mark.parametrize("length, branches, label", [
    (10.0, -10.0, "ONGORUYOR"),   # the simulation predicts the real loss
    (10.1, 0.0, "SINIRDA"),       # borderline
    (0.0, -15.1, "ONGORMUYOR"),   # it does not
])
def test_rule_for_the_simulation(length, branches, label):
    assert eval_c_status(length, branches) == label

"""Hand-built cases for detection metrics and the self-confidence baseline."""

import math

import numpy as np
import pytest

from lq.eval import (
    detection_prf,
    flag_lowest_self_confidence,
    rank_by_self_confidence,
    self_confidence,
)

# 8 examples; rows 1, 4, 6 are mislabeled.
ERRORS = np.array([0, 1, 0, 0, 1, 0, 1, 0], dtype=bool)


def test_prf_hand_computed():
    # flagged {1, 2, 4}: tp=2 (1, 4), fp=1 (2), fn=1 (6)
    r = detection_prf(np.array([1, 2, 4]), ERRORS)
    assert (r["tp"], r["n_flagged"], r["n_errors"]) == (2, 3, 3)
    assert r["precision"] == pytest.approx(2 / 3)
    assert r["recall"] == pytest.approx(2 / 3)
    assert r["f1"] == pytest.approx(2 / 3)


def test_prf_asymmetric():
    # flagged {1}: precision 1, recall 1/3, f1 = 2*(1*1/3)/(1+1/3) = 0.5
    r = detection_prf(np.array([1]), ERRORS)
    assert (r["precision"], r["recall"], r["f1"]) == pytest.approx((1.0, 1 / 3, 0.5))


def test_prf_accepts_boolean_mask_and_order_does_not_matter():
    a = detection_prf(np.array([4, 2, 1]), ERRORS)
    b = detection_prf(np.array([0, 1, 1, 0, 1, 0, 0, 0], dtype=bool), ERRORS)
    assert a == b


def test_prf_perfect_and_all_wrong():
    assert detection_prf(np.array([1, 4, 6]), ERRORS)["f1"] == 1.0
    r = detection_prf(np.array([0, 2]), ERRORS)
    assert (r["precision"], r["recall"], r["f1"]) == (0.0, 0.0, 0.0)


def test_prf_undefined_cases_are_nan():
    r = detection_prf(np.array([], dtype=int), ERRORS)  # nothing flagged
    assert math.isnan(r["precision"]) and r["recall"] == 0.0 and math.isnan(r["f1"])
    clean = np.zeros(8, dtype=bool)  # all-clean dataset
    r = detection_prf(np.array([3]), clean)
    assert r["precision"] == 0.0 and math.isnan(r["recall"]) and math.isnan(r["f1"])


@pytest.mark.parametrize(
    "flagged",
    [np.array([8]), np.array([-1]), np.array([1, 1]), np.zeros(7, dtype=bool)],
)
def test_prf_rejects_bad_flags(flagged):
    with pytest.raises(ValueError):
        detection_prf(flagged, ERRORS)


LABELS = np.array([0, 1, 2, 0])
PROBS = np.array(
    [
        [0.7, 0.2, 0.1],  # self-conf 0.7
        [0.6, 0.3, 0.1],  # 0.3
        [0.1, 0.1, 0.8],  # 0.8
        [0.3, 0.3, 0.4],  # 0.3 (ties with row 1)
    ]
)


def test_self_confidence():
    np.testing.assert_allclose(self_confidence(LABELS, PROBS), [0.7, 0.3, 0.8, 0.3])


def test_rank_least_confident_first_ties_by_index():
    np.testing.assert_array_equal(rank_by_self_confidence(LABELS, PROBS), [1, 3, 0, 2])


def test_flag_lowest_self_confidence():
    np.testing.assert_array_equal(flag_lowest_self_confidence(LABELS, PROBS, 2), [1, 3])
    assert flag_lowest_self_confidence(LABELS, PROBS, 0).size == 0
    with pytest.raises(ValueError):
        flag_lowest_self_confidence(LABELS, PROBS, 5)


def test_self_confidence_shape_mismatch():
    with pytest.raises(ValueError):
        self_confidence(LABELS[:3], PROBS)

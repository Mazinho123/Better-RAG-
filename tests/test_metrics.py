import numpy as np
import pytest

from benchmark.metrics import (
    aurc,
    auroc,
    ece,
    is_correct,
    normalize,
    retrieval_metrics,
    threshold_for_precision,
    token_f1,
)


def test_normalize_strips_citations_articles_punctuation():
    assert normalize("The Eiffel Tower, [Source 2]!") == "eiffel tower"


@pytest.mark.parametrize("pred,gold,ok", [
    ("Gustave Eiffel was born in Dijon [Source 1].", "Dijon", True),
    ("He was born in Lyon.", "Dijon", False),
    ("Yes, both were American [Source 1].", "yes", True),
    ("No. They were not.", "no", True),
    ("Yes and no, it depends.", "yes", False),
    ("They were not of the same nationality.", "yes", False),
    ("The answer is Dijonnais.", "Dijon", False),  # whole-token match only
])
def test_is_correct(pred, gold, ok):
    assert is_correct(pred, gold) is ok


def test_token_f1():
    assert token_f1("Dijon.", "Dijon") == 1.0
    assert token_f1("Paris", "Dijon") == 0.0


def test_auroc_matches_sklearn():
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    s = np.round(y * 0.3 + rng.random(200), 1)  # rounding creates ties
    assert auroc(s, y) == pytest.approx(roc_auc_score(y, s))


def test_aurc_perfect_and_worst_ranking():
    y = np.array([1, 1, 0, 0])
    assert aurc([0.9, 0.8, 0.2, 0.1], y) < aurc([0.1, 0.2, 0.8, 0.9], y)


def test_ece_zero_when_calibrated():
    p = np.array([0.0, 0.0, 1.0, 1.0])
    assert ece(p, np.array([0, 0, 1, 1])) == 0.0
    assert ece(np.full(4, 0.9), np.array([0, 0, 0, 0])) == pytest.approx(0.9)


def test_threshold_for_precision():
    s = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    y = np.array([1, 1, 1, 0, 0])
    assert threshold_for_precision(s, y, 1.0) == 0.7
    assert threshold_for_precision(s, y, 0.75) == 0.6
    assert threshold_for_precision(s, np.zeros(5), 0.9) == float("inf")


def test_retrieval_metrics():
    m = retrieval_metrics(["x", "A", "A", "y", "B"], ["A", "B"])
    assert m["recall@2"] == 0.5 and m["full@2"] == 0.0
    assert m["full@5"] == 1.0  # duplicate "A" collapses, B is 4th unique
    assert m["mrr"] == 0.5

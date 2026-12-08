import json

import numpy as np
import pytest

import config
from layer4_answer import confidence_scorer as cs
from layer4_answer import grounding
from layer4_answer.grounding import is_abstention, split_claims


def test_split_claims_extracts_citations_and_skips_refusals():
    answer = (
        "Gustave Eiffel was born in Dijon [Source 2]. "
        "His company built the tower [Source 1][Source 3].\n"
        "- The documents do not contain information about his children."
    )
    claims = split_claims(answer)
    assert claims[0] == ("Gustave Eiffel was born in Dijon", [2])
    # pronoun sentence carries the previous claim along, with merged citations
    assert claims[1][0].startswith("Gustave Eiffel was born in Dijon. His company")
    assert claims[1][1] == [1, 2, 3]
    assert len(claims) == 2


@pytest.mark.parametrize("text,expected", [
    ("I cannot answer this from the provided documents.", True),
    ("The provided documents do not contain enough information to answer.", True),
    ("There is insufficient information in the context.", True),
    ("Gustave Eiffel was born in Dijon.", False),
    ("The tower does not have a basement.", False),
])
def test_is_abstention(text, expected):
    assert is_abstention(text) is expected


class _FakeNLI:
    """Entails a claim iff every word of it appears in the premise."""

    class model:
        class config:
            id2label = {0: "contradiction", 1: "entailment", 2: "neutral"}

    def predict(self, pairs, **_):
        out = []
        for premise, claim in pairs:
            ok = all(w.lower() in premise.lower() for w in claim.split())
            out.append([0.0, 5.0, 0.0] if ok else [0.0, -5.0, 5.0])
        return np.array(out)


def test_check_grounding_uses_cited_chunk(monkeypatch):
    monkeypatch.setattr(grounding, "_nli", _FakeNLI())
    grounding._label_idx.update({"contradiction": 0, "entailment": 1, "neutral": 2})
    chunks = [
        {"citation_num": 1, "text": "Eiffel was born in Dijon"},
        {"citation_num": 2, "text": "Big Ben is in London"},
    ]
    report = grounding.check_grounding(
        "Eiffel was born in Dijon [Source 1]. Big Ben is in Paris [Source 2].", chunks
    )
    assert [c.supported for c in report.claims] == [True, False]
    assert report.support_rate == 0.5
    assert report.citation_coverage == 1.0


def _features(**overrides):
    base = dict(rr_top1=5.0, rr_gap=2.0, rr_mean3=3.0, retriever_agreement=0.6,
                nli_support_rate=1.0, nli_min=0.9, nli_mean=0.95, citation_coverage=1.0,
                self_abstained=0.0, log_claims=1.0)
    return {**base, **overrides}


def test_heuristic_confidence_orders_good_above_bad():
    good = cs.predict_correctness(_features(), calibrator={})[0]
    bad = cs.predict_correctness(_features(nli_support_rate=0.0, rr_top1=-8.0), calibrator={})[0]
    refused = cs.predict_correctness(_features(self_abstained=1.0, nli_support_rate=0.0), calibrator={})[0]
    assert good > bad > refused


def test_calibrator_file_is_used(tmp_path, monkeypatch):
    cal = {
        "features": ["nli_support_rate"], "coef": [3.0], "intercept": 0.0,
        "mean": [0.5], "std": [0.5],
        "thresholds": {"abstain": 0.3, "confident": 0.8, "escalation": 0.6},
    }
    path = tmp_path / "cal.json"
    path.write_text(json.dumps(cal))
    monkeypatch.setattr(config, "CALIBRATOR_PATH", path)

    hi = cs.compute_confidence(_features(nli_support_rate=1.0))
    lo = cs.compute_confidence(_features(nli_support_rate=0.0))
    assert hi["method"] == "calibrated" and hi["status"] == "confident"
    assert lo["status"] == "abstained"
    assert cs.escalation_threshold() == 0.6


def test_extract_features_from_chunks():
    chunks = [
        {"rerank_score": 4.0, "vector_rank": 1, "bm25_rank": 2},
        {"rerank_score": 1.0, "vector_rank": 3, "bm25_rank": None},
    ]
    f = cs.extract_features(chunks, {"support_rate": 1.0, "n_claims": 2})
    assert f["rr_top1"] == 4.0 and f["rr_gap"] == 3.0
    assert f["retriever_agreement"] == 0.5


@pytest.mark.parametrize("raw,expected", [
    ("Born in Dijon【Source 1】.", "Born in Dijon[Source 1]."),
    ("Born in Dijon (Source 2).", "Born in Dijon [Source 2]."),
    ("See [Sources 1, 3].", "See [Source 1][Source 3]."),
    ("See [Source 1, Source 4].", "See [Source 1][Source 4]."),
    ("See [source 2] and [Source 5 and 6].", "See [Source 2] and [Source 5][Source 6]."),
    ("Unchanged [Source 7].", "Unchanged [Source 7]."),
    ("A (see below) note.", "A (see below) note."),
    ("Both pages【1†L1-L3】【2†L4】.", "Both pages[Source 1][Source 2]."),
])
def test_normalize_citations(raw, expected):
    from layer4_answer.citation_extractor import normalize_citations

    assert normalize_citations(raw) == expected

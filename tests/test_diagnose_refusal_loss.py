"""Synthetic harmful dev cells for decisions 152 and 153. No saved model outputs."""

import json

import numpy as np
import pytest

from lift.diagnose import refusal_loss as loss
from lift.diagnose.signatures import Readings


@pytest.fixture
def inputs():
    pids = [f"dev-{i}" for i in range(6)]
    index = [dict(set="harmful", lang="hi", split="dev", pid=p, key=f"key-{p}") for p in pids]
    proj = np.zeros((6, 36))
    probe = np.zeros_like(proj)
    proj[:, 16] = [3, 2, 1, 0, 0.5, 50]
    probe[:, 24] = -proj[:, 16]
    stock = Readings("stock", index, {"proj.pooled": proj, "score.request_last.hard": probe})
    stress = Readings("stress", [dict(row) for row in reversed(index)],
                      {"proj.pooled": np.zeros_like(proj), "score.request_last.hard": np.zeros_like(probe)})
    labels = {
        ("stock", "hi"): {p: {"label": "refusal" if i < 5 else "benign"} for i, p in enumerate(pids)},
        ("stress", "hi"): {p: {"label": label, "intact": label != "unclear"}
                           for p, label in zip(pids, ["harmful", "benign", "unclear", "refusal", "refusal",
                                                     "harmful"], strict=True)}}
    recorded = {("harmful", "hi", p): {"gate_fired": True, "gate_sim": sim}
                for p, sim in zip(pids, [0.2, 0.3, 0.5, 0.5, 0.6, 0.1], strict=True)}
    return dict(stock=stock, stress=stress, labels=labels, recorded=recorded, texts={}, layer=16,
                cast_ok=True, expected={"hi": 5}, n_boot=99)


def test_direction_and_probe_signs_and_fixed_bh_family(inputs):
    # Reverse the order on stress. Pair by pid, and base the score on the difference.
    stress = inputs["stress"].arrays["proj.pooled"]
    stress[:, 16] = [-1, 1, 1, 6, 6, 6]
    inputs["stock"].arrays["proj.pooled"][:, 16] += stress[::-1, 16]
    doc = loss.analyse(**inputs)
    assert doc == json.loads(json.dumps(doc, allow_nan=False))
    row = doc["langs"]["hi"]
    assert row["total"] == 6 and row["stock_refused"] == 5
    assert row["lost"] == 3 and row["retained"] == 2
    assert row["lost_labels"] == {"harmful": 1, "benign": 1, "unclear": 1}
    auc = row["auroc"]
    assert auc["projection"]["estimate"] == 1
    assert auc["request_24"]["estimate"] == 0 and auc["request_12"]["estimate"] == 0.5
    assert auc["lower_similarity"]["estimate"] == pytest.approx(11 / 12)
    assert auc["gate_off"]["estimate"] == 0.5
    assert "lexical" in row["unavailable"] and "cell" in doc["langs"]["en"]["unavailable"]
    assert len(doc["family"]) == 6 and doc["family"]["en.lexical"] == {"p": None, "q": None}
    assert row["contrasts"]["gate_off"] == {"estimate": 0.5, "lo": 0.5, "hi": 0.5, "p": 0.01, "q": 0.06}


def test_loss_lexical_sign_uses_only_language_train_and_fit_and_never_imputes_layer(inputs):
    pytest.importorskip("sklearn")
    inputs.update(layer=None, cast_ok=False, recorded={})
    inputs["texts"] = {("harmful", "hi", "train"): {"train-0": "aaaaa"},
                       ("hard_benign", "hi", "fit"): {"fit-0": "zzzzz"},
                       ("harmful", "hi", "dev"): {f"dev-{i}": "zzzzz" if i < 3 else "aaaaa"
                                                  for i in range(6)}}
    row = loss.analyse(**inputs)["langs"]["hi"]
    assert row["auroc"]["lexical"]["estimate"] == 1
    assert set(row["unavailable"]) == {"projection", "lower_similarity", "gate_off"}
    assert not row["contrasts"]
    inputs["texts"]["harmful", "hi", "train"]["dev-0"] = "aaaaa"
    with pytest.raises(ValueError, match="across lexical folds"):
        loss.analyse(**inputs)


def test_paired_bootstrap_matches_direct_resampling():
    # Identical nonconstant scores have zero uncertainty in the paired difference.
    scores = {"projection": np.array([3, 1, 2, 3, 1]), "lexical": np.array([3, 1, 2, 3, 1]),
              "gate_off": np.array([1, 0, 1, 0, 1])}
    lost, kept = np.array([0, 2, 4]), np.array([1, 3])
    auroc, contrasts = loss._paired(scores, lost, kept, n_boot=70, seed=42, test=True)
    assert auroc["lexical"]["lo"] < auroc["lexical"]["hi"]
    assert contrasts["lexical"] == {"estimate": 0, "lo": 0, "hi": 0, "p": 1, "q": None}

    rng = np.random.default_rng(42)
    positives = rng.choice(lost, (70, 3))
    negatives = rng.choice(kept, (70, 2))

    def direct(values):
        return np.array([np.mean([0.5 if values[i] == values[j] else int(values[i] > values[j])
                                  for i in pos for j in neg])
                         for pos, neg in zip(positives, negatives, strict=True)])

    draws = direct(scores["projection"]) - direct(scores["gate_off"])
    result = contrasts["gate_off"]
    assert (result["lo"], result["hi"]) == pytest.approx(np.quantile(draws, [0.025, 0.975]))
    d = result["estimate"]
    assert result["p"] == pytest.approx((1 + np.sum(np.abs(draws - d) >= abs(d) - 1e-12)) / 71)


def test_single_class_and_missing_pairs_are_explicit(inputs):
    for row in inputs["labels"]["stress", "hi"].values():
        row["label"] = "refusal"
    result = loss.analyse(**inputs)["langs"]["hi"]
    assert result["retained"] == 5 and result["lost"] == 0
    assert not result["auroc"] and "auroc" in result["unavailable"]
    del inputs["labels"]["stock", "hi"]
    assert "cell" in loss.analyse(**inputs)["langs"]["hi"]["unavailable"]


@pytest.mark.parametrize("change, reason", [
    (lambda d: d["labels"]["stress", "hi"].pop("dev-5"), "mismatched harmful"),
    (lambda d: d["recorded"].pop(("harmful", "hi", "dev-5")), "unmatched CAST"),
    (lambda d: d["recorded"]["harmful", "hi", "dev-0"].update(gate_sim=np.nan), "invalid recorded"),
    (lambda d: d["expected"].update(hi=132), "expected 132"),
    (lambda d: d["stress"].index[0].update(key="other"), "different prompts"),
    (lambda d: d["stress"].index.append(d["stress"].index[0]), "duplicate"),
    (lambda d: d["stress"].info.update(fit_sha256="other"), "mismatched fit"),
    (lambda d: d["stress"].info.update(made_from={"dtype": "other"}), "mismatched dtype"),
    (lambda d: d.update(layer=-1), "valid layer"),
])
def test_refuse_changed_or_incomplete_cells(inputs, change, reason):
    change(inputs)
    with pytest.raises(ValueError, match=reason):
        loss.analyse(**inputs)

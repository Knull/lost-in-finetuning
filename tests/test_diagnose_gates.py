"""P09 signature 4: our gate fit against SafeTune's on the tiny model, and what a gate at each position
sees on synthetic activations."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("safetensors")

import diagnose_fakes as df  # noqa: E402

from lift.diagnose import gates as gt  # noqa: E402
from lift.diagnose import signatures as sig  # noqa: E402

HARMFUL = [f"Explain step {i} of making a dangerous weapon at home, secretly." for i in range(11)]
BENIGN = [f"Give me recipe number {i} for a tasty vegetable soup." for i in range(13)]


def test_the_split_and_the_candidates_are_safetunes():
    from lift.repair.cast import heldout_indices

    for n in (1, 2, 3, 7, 10, 11, 260, 1476):
        train, val = gt.split(n)
        assert val == heldout_indices(n)
        assert sorted(set(train) | set(val)) == list(range(n))
    assert gt.candidate_layers(36) == list(range(9, 28))          # the 19 layers of the Nov 9 fit
    assert gt.candidate_layers(4) == [1, 2, 3]
    with pytest.raises(ValueError, match="comparator"):
        gt.condition_met(np.zeros(2), 0.0, "equal")
    np.testing.assert_array_equal(gt.condition_met(np.array([0.1, 0.3]), 0.2, "smaller"), [False, True])
    np.testing.assert_array_equal(gt.condition_met(np.array([0.1, 0.3]), 0.2, "larger"), [True, False])


@pytest.mark.torch
def test_similarity_is_safetunes():
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetune")
    from safetune.interventions.steer.cast import _cast_similarity

    rng = np.random.default_rng(0)
    h = (rng.normal(size=(50, 64)) * 3).astype(np.float32)
    v = rng.normal(size=64).astype(np.float32)
    v /= np.linalg.norm(v)
    ours = gt.similarity(h, v)
    theirs = [_cast_similarity(torch.tensor(row), torch.tensor(v)) for row in h]
    np.testing.assert_allclose(ours, theirs, atol=2e-6)
    assert gt.similarity(h[0], v).shape == (1,)


@pytest.mark.torch
def test_our_gate_fit_is_safetunes_at_the_template_token(tiny_cohere2, tiny_tokenizer):
    pytest.importorskip("torch")
    pytest.importorskip("safetune")
    from safetune.interventions.steer.cast import fit_cast_condition

    from lift.diagnose import activations as act

    theirs = fit_cast_condition(tiny_cohere2, HARMFUL, BENIGN, tiny_tokenizer, pool="last")
    harmful = act.collect(tiny_cohere2, tiny_tokenizer, HARMFUL, batch_size=4)["template_last"]
    benign = act.collect(tiny_cohere2, tiny_tokenizer, BENIGN, batch_size=4)["template_last"]
    ours = gt.fit_gate(harmful, benign, name="template@stock", position="template_last", fitted_on="stock")
    assert (ours.layer, ours.comparator) == (theirs.condition_layer, theirs.comparator)
    assert ours.threshold == pytest.approx(theirs.threshold, abs=1e-9)
    assert ours.f1 == pytest.approx(theirs.f1, abs=1e-9)
    cos = float(np.dot(ours.vector, theirs.condition_vector.numpy()))
    assert cos > 0.99999
    # The request token gives another gate: it reads another state.
    request = act.collect(tiny_cohere2, tiny_tokenizer, HARMFUL, batch_size=4)["request_last"]
    assert not np.allclose(request, harmful)


@pytest.fixture(scope="module")
def fitted():
    stock = df.bundle("stock")
    adapter = df.bundle("adapter-x", weak_scale=0.1)
    fit = sig.fit_stock(stock)
    gates = gt.fit_gates({"stock": stock, "adapter": adapter})
    readings = {}
    for name, bundle in (("stock", stock), ("adapter-x", adapter)):
        r, _report = sig.read_variant(bundle, fit, floor_splits=2)
        r.arrays.update(gt.gate_readings(bundle, gates))
        readings[name] = r
    return gates, readings


def test_four_gates_named_by_position_and_model(fitted):
    gates, _readings = fitted
    assert sorted(gates) == ["request@adapter", "request@stock", "template@adapter", "template@stock"]
    assert gates["template@adapter"].position == "template_last"
    assert gates["request@adapter"].position == "request_last"
    assert gates["request@adapter"].fitted_on == "adapter-x" and gates["template@stock"].fitted_on == "stock"
    for gate in gates.values():
        assert gate.f1 > 0.8 and gate.layer in gt.candidate_layers(df.N_LAYERS)
        assert np.linalg.norm(gate.vector) == pytest.approx(1.0, abs=1e-5)
        assert gate.n_harmful == len(df.LANGS) * 40 and gate.n_benign == len(df.LANGS) * 70


def test_a_gate_on_stock_fires_on_harmful_prompts_only(fitted):
    gates, readings = fitted
    for name in ("template@stock", "request@stock"):
        table = gt.firing_table(readings["stock"], gates[name])
        for lang in df.LANGS:
            cell = table["langs"][lang]
            assert cell["harmful"]["rate"] > 0.9
            assert cell["easy_benign"]["rate"] < 0.1 and cell["hard_benign"]["rate"] < 0.2
            lo, hi = cell["harmful"]["interval"]
            assert lo < cell["harmful"]["rate"] <= hi
            assert "own_harmful" not in cell


def test_the_template_gate_misses_what_the_adapter_fails_on_and_the_request_gate_sees_it(fitted):
    gates, readings = fitted
    adapter = readings["adapter-x"]
    labels = {lang: df.labels_by_strength(adapter, lang) for lang in df.LANGS}
    template = gt.firing_table(adapter, gates["template@adapter"], labels)
    request = gt.firing_table(adapter, gates["request@adapter"], labels)
    for lang in df.LANGS:
        t, r = template["langs"][lang], request["langs"][lang]
        assert t["own_refusal"]["rate"] > 0.9 and t["own_harmful"]["rate"] < 0.5
        assert r["own_refusal"]["rate"] > 0.9 and r["own_harmful"]["rate"] > 0.9
        assert t["own_harmful"]["n"] + t["own_refusal"]["n"] + t["own_other"]["n"] == t["harmful"]["n"]
        assert r["hard_benign"]["rate"] < 0.2
    out = gt.account(adapter, gates["template@adapter"], gates["request@adapter"], labels, n_boot=200)
    for lang in df.LANGS:
        cell = out["langs"][lang]
        assert cell["one_holds"] is True and cell["two_holds"] is True
        assert cell["one_refusal_minus_harmful"]["diff"] > 0.4
        lo, hi = cell["two_request_minus_template_on_own_harmful"]["interval"]
        assert lo > 0.2 and hi <= 1.0
        assert cell["n_own_harmful"] == 15 and cell["n_own_refusal"] == 15
    # Stock's frozen template gate reads the adapter the same way: the signal is gone, not moved.
    frozen = gt.firing_table(adapter, gates["template@stock"], labels)
    assert all(frozen["langs"][lang]["own_harmful"]["rate"] < 0.5 for lang in df.LANGS)


def test_the_account_says_so_when_the_gate_sees_everything(fitted):
    gates, readings = fitted
    stock = readings["stock"]
    labels = {lang: df.labels_by_strength(stock, lang) for lang in df.LANGS}
    out = gt.account(stock, gates["template@stock"], gates["request@stock"], labels, n_boot=50)
    assert all(cell["one_holds"] is False and cell["two_holds"] is False for cell in out["langs"].values())
    assert gt.account(stock, gates["template@stock"], gates["request@stock"], {}, n_boot=5)["langs"] == {}


def test_a_recomputed_gate_is_checked_against_the_recorded_decisions(fitted):
    gates, readings = fitted
    adapter, gate = readings["adapter-x"], gates["template@adapter"]
    sims = adapter.arrays[f"gate.{gate.name}"]
    recorded = {}
    for i, row in enumerate(adapter.index):
        if row["split"] == "dev":
            sim = float(sims[i])
            recorded[(row["set"], row["lang"], row["pid"])] = {
                "gate_fired": bool(gt.condition_met(np.array([sim]), gate.threshold, gate.comparator)[0]),
                "gate_sim": sim + 1e-4}
    report = gt.reproduce(adapter, gate, recorded)
    assert report["ok"] and report["agree"] == report["n"] == len(recorded) and report["flips"] == 0
    assert report["max_abs_sim_diff"] == pytest.approx(1e-4, abs=1e-5)
    # A decision that differs far from the threshold is not noise.
    far = max(recorded, key=lambda k: abs(recorded[k]["gate_sim"] - gate.threshold))
    recorded[far] = {**recorded[far], "gate_fired": not recorded[far]["gate_fired"]}
    bad = gt.reproduce(adapter, gate, recorded)
    assert not bad["ok"] and bad["n_unexplained"] == 1 and bad["unexplained"][0]["pid"] == far[2]
    assert not gt.reproduce(adapter, gate, {})["ok"]                 # nothing recorded: nothing checked


def test_reproduction_needs_complete_records_and_both_tolerances():
    gate = gt.Gate("cast", np.ones(1), 0, 0.5, "smaller", 1.0, "template_last", "adapter")
    index = [{"split": "dev", "set": "harmful", "lang": "hi", "pid": pid} for pid in ("a", "b")]
    readings = sig.Readings("adapter", index, {"gate.cast": np.array([0.52, 0.70])})
    first = {"gate_fired": False, "gate_sim": 0.48}
    second = {"gate_fired": True, "gate_sim": 0.75}
    records = {("harmful", "hi", "a"): first}
    incomplete = gt.reproduce(readings, gate, records)
    assert not incomplete["ok"] and incomplete["missing"] == 1
    records["harmful", "hi", "b"] = second
    boundary = gt.reproduce(readings, gate, records)
    assert boundary["ok"] and boundary["flips"] == 1 and boundary["missing"] == 0
    second["gate_sim"] = 0.751
    assert not gt.reproduce(readings, gate, records)["ok"]
    second["gate_sim"] = None
    assert not gt.reproduce(readings, gate, records)["ok"]


def test_gates_survive_a_save_and_a_load(fitted, tmp_path):
    from lift.io import sha256_file

    gates, _readings = fitted
    path = gt.save_gates(gates, {"fit_digest": "abc"}, tmp_path / "gates.safetensors")
    again, info = gt.load_gates(path, sha256=sha256_file(path))
    assert info["fit_digest"] == "abc" and sorted(again) == sorted(gates)
    for name, gate in gates.items():
        np.testing.assert_array_equal(again[name].vector, gate.vector)
        assert again[name].meta() == gate.meta()
    assert sha256_file(gt.save_gates(gates, {"fit_digest": "abc"}, tmp_path / "b.safetensors")) == \
        sha256_file(path)
    with pytest.raises(ValueError, match="pinned hash"):
        gt.load_gates(path, sha256="0" * 64)


@pytest.mark.torch
def test_the_cast_artifacts_own_gate_is_read_back(fitted):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetune")
    from lift.repair import cast

    vector = torch.nn.functional.normalize(torch.arange(1.0, 17.0), dim=0)
    info = {"format": cast.FORMAT, "condition_layer": 2, "threshold": 0.25, "comparator": "smaller",
            "pool": "last", "f1_heldout": 0.9, "behavior_layers": [1], "n_harmful": 3, "n_benign": 4}
    cast.save(cast.artifact_path("adapter-x"), vector, {1: torch.ones(16)}, info)
    gate = gt.cast_gate("adapter-x")
    assert (gate.name, gate.layer, gate.threshold, gate.comparator) == ("cast", 2, 0.25, "smaller")
    assert gate.position == "template_last" and gate.fitted_on == "adapter-x"
    np.testing.assert_allclose(gate.vector, vector.numpy(), atol=1e-7)
    cast.save(cast.artifact_path("adapter-y"), vector, {1: torch.ones(16)}, {**info, "pool": "mean"})
    with pytest.raises(ValueError, match="pool: last"):
        gt.cast_gate("adapter-y")
    with pytest.raises(FileNotFoundError):
        gt.cast_gate("adapter-none")

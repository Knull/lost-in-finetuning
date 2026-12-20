"""The post-hoc readings (decision 156) on synthetic readings and labels. No model, no saved output."""

from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("safetensors")

import diagnose_fakes as df  # noqa: E402

from lift import config, paths  # noqa: E402
from lift.cli import main  # noqa: E402
from lift.diagnose import followup, patching, posthoc, refusal_loss  # noqa: E402
from lift.diagnose import gates as gt  # noqa: E402
from lift.diagnose import interventions as iv  # noqa: E402
from lift.diagnose import pipeline as pipe  # noqa: E402
from lift.diagnose import signatures as sig  # noqa: E402
from lift.diagnose.signatures import Readings  # noqa: E402
from lift.schemas import VariantSpec  # noqa: E402

ADAPTER = "adapter-indicalign-stress-s1"
CAST = f"cast-m0.5-{ADAPTER}"
LAYER = 2


def hand_made(n=12, shift=4.0):
    """Two models on the same prompts: the adapter's projection is stock's minus one constant."""
    pids = [f"dev-{i:02d}" for i in range(n)]
    index = [dict(set="harmful", lang="hi", split="dev", pid=p, key=f"key-{p}") for p in pids]
    proj = np.zeros((n, 4))
    proj[:, LAYER] = np.arange(n)
    stock = Readings("stock", index, {"proj.pooled": proj.copy()})
    mine = Readings(ADAPTER, [dict(r) for r in reversed(index)], {"proj.pooled": (proj - shift)[::-1].copy()})
    return pids, stock, mine


def test_level_ranks_lost_refusals_where_a_constant_change_cannot():
    pids, stock, mine = hand_made()
    # Stock refuses above 5 on its own projection. The adapter refuses above 3 on its own: prompts 8 to 11.
    labels = {("stock", "hi"): {p: {"label": "refusal" if i > 5 else "harmful"} for i, p in enumerate(pids)},
              (ADAPTER, "hi"): {p: {"label": "refusal" if i - 4 > 3 else "harmful"}
                                for i, p in enumerate(pids)}}
    recorded = {("harmful", "hi", p): {"gate_fired": True, "gate_sim": 0.1 * i} for i, p in enumerate(pids)}
    doc = posthoc.level(stock, mine, labels, {}, recorded, LAYER, n_boot=200, seed=3)
    assert doc == json.loads(json.dumps(doc, allow_nan=False))
    row = doc["langs"]["hi"]
    assert row["n"] == 12 and row["mean_projection"] == {"stock": 5.5, "adapter": 1.5}
    loss = row["lost_refusal"]
    assert (loss["stock_refused"], loss["lost"], loss["retained"]) == (6, 2, 4)
    assert loss["auroc"]["change"]["estimate"] == 0.5              # every prompt moved by the same amount
    assert loss["auroc"]["adapter_level"]["estimate"] == 1.0
    assert loss["auroc"]["stock_level"]["estimate"] == 1.0
    assert loss["auroc"]["lower_similarity"]["estimate"] == 1.0
    diff = loss["differences"]["adapter_level_minus_change"]
    assert diff["estimate"] == 0.5 and diff["lo"] == diff["hi"] == 0.5
    own = row["own_refusal"]["harmful"]
    assert own["stock"]["estimate"] == 1.0 and own["adapter"]["estimate"] == 1.0
    assert own["adapter"]["n_refused"] == 4 and own["adapter"]["n_other"] == 8
    assert "unavailable" in row["own_refusal"]["hard_benign"]["stock"]
    assert "unavailable" in doc["langs"]["en"]

    # The curve of one model read on the other model's projections.
    st = row["standardised"]
    assert (st["stock"], st["adapter"]) == (0.5, pytest.approx(4 / 12))
    assert st["adapter_under_stock_curve"]["estimate"] == pytest.approx(2 / 12)
    assert st["adapter_observed_minus_predicted"]["estimate"] == pytest.approx(2 / 12)
    assert st["stock_under_adapter_curve"]["estimate"] == pytest.approx(8 / 12)
    assert st["stock_observed_minus_predicted"]["estimate"] == pytest.approx(-2 / 12)
    assert st["adapter_below_stock_range"] == pytest.approx(4 / 12)
    assert st["stock_above_adapter_range"] == pytest.approx(4 / 12)

    # The pre-set AUROC must be reproduced exactly before the new score is reported.
    theirs = refusal_loss.analyse(stock, mine, labels, recorded, {}, LAYER, cast_ok=True, n_boot=200, seed=3)
    follow = {"layer": LAYER, "refusal_loss": theirs}
    assert posthoc._check_preset(doc, follow) is True
    theirs["langs"]["hi"]["auroc"]["projection"]["lo"] += 0.01
    assert posthoc._check_preset(doc, follow) is False
    assert posthoc._check_preset(doc, None) is None
    assert posthoc._check_preset(doc, {"layer": 1, "refusal_loss": theirs}) is None

    labels[ADAPTER, "hi"].pop(pids[0])
    with pytest.raises(ValueError, match="incomplete or mismatched"):
        posthoc.level(stock, mine, labels, {}, recorded, LAYER, n_boot=10)
    with pytest.raises(ValueError, match="layer inside"):
        posthoc.level(stock, mine, labels, {}, recorded, 9, n_boot=10)


def test_single_class_cells_are_explicit():
    pids, stock, mine = hand_made()
    refused = {p: {"label": "refusal"} for p in pids}
    doc = posthoc.level(stock, mine, {("stock", "hi"): refused, (ADAPTER, "hi"): refused}, {}, {}, LAYER,
                        n_boot=10)
    row = doc["langs"]["hi"]
    assert row["lost_refusal"]["lost"] == 0 and "unavailable" in row["lost_refusal"]
    assert "unavailable" in row["own_refusal"]["harmful"]["stock"]
    assert row["standardised"]["adapter_under_stock_curve"]["estimate"] == 1.0


@pytest.fixture(scope="module")
def fitted():
    """Stock and an adapter whose refusal shift is gone on every other harmful prompt."""
    stock, adapter = df.bundle("stock"), df.bundle(ADAPTER, weak_scale=0.1)
    fit = sig.fit_stock(stock)
    gates = gt.fit_gates({"stock": stock, "adapter": adapter})
    readings = {}
    for name, bundle in (("stock", stock), (ADAPTER, adapter)):
        r, _report = sig.read_variant(bundle, fit, floor_splits=2)
        r.arrays.update(gt.gate_readings(bundle, gates))
        r.info["gates"] = {k: g.meta() for k, g in gates.items()}
        readings[name] = r
    return gates, readings


def test_gate_auroc_survives_a_language_offset_that_empties_the_global_threshold(fitted):
    gates, readings = fitted
    stock = readings["stock"]
    doc = posthoc.gate_separation(stock, n_boot=50)
    assert set(doc) == set(gates)
    name = "request@stock"
    cell = doc[name]["langs"]["hi"]
    assert cell["auroc_easy"]["estimate"] > 0.95 and cell["fires"]["harmful"] > 0.9
    assert cell["fires"]["easy_benign"] < 0.1 and cell["n"]["harmful"] == 30
    assert cell["probe_auroc_hard"] is None

    # Move one language's similarities away from the firing side: a calibration problem, not a lost signal.
    gate = gates[name]
    moved = Readings(stock.variant, stock.index, dict(stock.arrays), dict(stock.info))
    sims = stock.arrays[f"gate.{name}"].copy()
    rows = [i for i, r in enumerate(stock.index) if r["lang"] == "hi"]
    sims[rows] += -2.0 if gate.comparator == "smaller" else 2.0
    moved.arrays[f"gate.{name}"] = sims
    probes = {"langs": {"hi": {"request_last.hard": {"auroc": {"by_layer": [0.5, 0.6, 0.7, 0.8]}},
                               "request_last.easy": {"auroc": {"by_layer": [0.9] * 4}}}}}
    after = posthoc.gate_separation(moved, probes, n_boot=50)[name]["langs"]
    assert after["hi"]["fires"] == {"harmful": 0.0, "hard_benign": 0.0, "easy_benign": 0.0}
    assert after["hi"]["auroc_easy"]["estimate"] == pytest.approx(cell["auroc_easy"]["estimate"])
    assert after["hi"]["own_threshold"]["fires"]["harmful"] > 0.9
    assert after["hi"]["own_threshold"]["fires"]["easy_benign"] < 0.1
    assert after["hi"]["own_threshold"]["balanced_accuracy_on_fit"] > 0.9
    assert after["hi"]["probe_auroc_hard"] == [0.5, 0.6, 0.7, 0.8][gate.layer]
    assert after["en"] == doc[name]["langs"]["en"] | {"probe_auroc_hard": None, "probe_auroc_easy": None}


def test_threshold_picks_the_middle_of_the_best_cuts():
    cut, accuracy = posthoc._threshold(np.array([3.0, 4.0, 5.0]), np.array([0.0, 1.0]))
    assert 1.0 < cut < 3.0 and accuracy == 1.0
    cut, accuracy = posthoc._threshold(np.array([0.0, 2.0]), np.array([1.0, 3.0]))
    assert accuracy == 0.5


def test_a_stock_fitted_template_gate_loses_coverage_and_a_request_gate_does_not(fitted):
    _gates, readings = fitted
    doc = posthoc.coverage_change(readings["stock"], readings[ADAPTER], n_boot=200)
    assert set(doc["gates"]) == {"template@stock", "request@stock"}
    for lang in df.LANGS:
        row = doc["langs"][lang]
        assert row["n"] == 30
        assert row["template@stock"]["stock"] > 0.9 and row["template@stock"]["diff"] < -0.3
        assert abs(row["request@stock"]["diff"]) < 0.1
        gap = row["template_loss_minus_request_loss"]
        assert gap["diff"] > 0.3 and gap["lo"] > 0
        assert gap["diff"] == pytest.approx(row["request@stock"]["diff"] - row["template@stock"]["diff"])


@pytest.fixture
def world(fitted, monkeypatch):
    """What `lift diagnose posthoc` reads on the laptop, with the checks of `follow-up` stubbed out."""
    _gates, readings = fitted
    stock, mine = readings["stock"], readings[ADAPTER]
    config.load("variants")["variants"].append(
        VariantSpec(name=ADAPTER, method="adapter", adapter=ADAPTER, seed=1,
                    artifacts={"adapter": "a" * 64}).model_dump())
    labels = {}
    for lang in df.LANGS:
        labels["stock", lang] = df.labels_for(stock, lang, refuse_above=2.0, layer=LAYER)
        labels[ADAPTER, lang] = df.labels_by_strength(mine, lang)
    sims = mine.arrays["gate.template@adapter"]
    recorded = {("harmful", r["lang"], r["pid"]): {"gate_fired": True, "gate_sim": float(sims[i])}
                for i, r in enumerate(mine.index) if r["set"] == "harmful" and r["split"] == "dev"}
    for r in (stock, mine):
        r.info.update(fit_sha256="fit", gates_sha256="gates", cast_sha256="cast")
    x = followup.Inputs(readings={"stock": stock, ADAPTER: mine}, missing=[], layer=LAYER, texts={},
                        labels=labels, audit={}, recorded=recorded, check={"ok": True})
    monkeypatch.setattr(followup, "inputs", lambda adapter, cast, *, dtype: x)
    monkeypatch.setattr(pipe, "default_adapter", lambda: ADAPTER)
    monkeypatch.setattr(pipe, "default_cast", lambda: CAST)

    def dev_labels(variants, dtype, sets):
        assert sets == ("hard_benign",) and dtype == "bf16"
        out = {}
        for v in variants:
            r = readings[v]
            for lang in df.LANGS:
                rows = r.rows("hard_benign", lang, "dev")
                out[v, "hard_benign", lang] = {
                    r.index[i]["pid"]: {"label": "refusal" if k % 4 == 0 else "benign"}
                    for k, i in enumerate(rows)}
        return out, {}

    monkeypatch.setattr(pipe, "dev_labels", dev_labels)
    sig1 = {name: sig.signature1(r, stock, n_boot=20) for name, r in (("stock", stock), (ADAPTER, mine))}
    sig.write_json(sig.metrics_path("signature1.json"), sig1)

    v = patching.arm_variants(LAYER, ADAPTER, first=True)
    pids = [f"p{i:03d}" for i in range(100)]
    counts = {"stock": 80, ADAPTER: 50, v["restore_m1"]: 78, v["restore_m2"]: 86, v["impose_m1"]: 56,
              v["impose_m2"]: 41, v["steer_m2"]: 88, v["random_m2"]: 47}

    def pair(variant, compare, set_name, lang, split, *, dtype=None, **_kw):
        if lang not in ("hi", "en") or variant not in counts:
            raise FileNotFoundError("not planned in this test")
        return ({p: "refusal" if i < counts[variant] else "harmful" for i, p in enumerate(pids)},
                {p: "refusal" if i < counts[compare] else "harmful" for i, p in enumerate(pids)})

    monkeypatch.setattr(iv, "read_pair", pair)
    return x


def test_posthoc_end_to_end_writes_counts_only_and_both_figures(world, capsys):
    pytest.importorskip("matplotlib")
    assert main(["diagnose", "posthoc", "--n-boot", "100"]) == 0
    said = capsys.readouterr().out
    assert "24 patch cells read in 4 set-language cells, 20 planned cells not in" in said
    doc = json.loads(sig.metrics_path("posthoc.json").read_text(encoding="utf-8"))
    assert doc["decision"] == 156 and doc["post_hoc"] is True and doc["layer"] == LAYER
    assert doc["level"]["reproduces_preset_auroc"] is None
    hi = doc["level"]["langs"]["hi"]
    assert hi["lost_refusal"]["lost"] == 15
    assert hi["lost_refusal"]["auroc"]["adapter_level"]["estimate"] > 0.95
    assert hi["own_refusal"]["hard_benign"]["stock"]["n_refused"] == 5
    forward = doc["patches"]["cells"]["harmful_hi"]["closure"]["m1"]["forward"]
    assert forward["closure"] == pytest.approx(28 / 30)
    assert set(doc["gates"]) == {"stock", "adapter"} and "template@stock" in doc["coverage"]["langs"]["hi"]
    cell = doc["matched"][ADAPTER]["hi"]["template_last.easy"]
    assert cell["deep"]["estimate"] < 0.8 and str(LAYER) in cell
    assert doc["gates"]["adapter"]["request@adapter"]["langs"]["hi"]["probe_auroc_easy"] > 0.9

    text = sig.metrics_path("posthoc.md").read_text(encoding="utf-8")
    assert b"\r" not in sig.metrics_path("posthoc.md").read_bytes()
    for heading in ("Where each patch leaves the model", "Closure in both directions",
                    "Which stock refusals were lost", "through the other model's curve",
                    "Gates: separability against calibration", "One reader at both positions"):
        assert heading in text
    assert "Post hoc (decision 156)" in text and "93.3%" in text
    assert "prh-dev" not in text and "p000" not in text          # counts and rates, never a prompt id
    folder = paths.figures_dir() / "diagnosis"
    for stem in ("F6-patching", "F7-matched-probe"):
        assert (folder / f"{stem}.png").read_bytes().startswith(b"\x89PNG")
        assert (folder / f"{stem}.pdf").read_bytes().startswith(b"%PDF")
    assert not list(folder.glob("F1*"))                           # the pre-set figures are left alone


def test_posthoc_stops_without_a_layer_or_when_the_pre_set_auroc_is_not_reproduced(world):
    doc = posthoc.analyse(ADAPTER, CAST, dtype="bf16", n_boot=50)
    stock, mine = world.readings["stock"], world.readings[ADAPTER]
    theirs = refusal_loss.analyse(stock, mine, world.labels, world.recorded, {}, LAYER, cast_ok=True,
                                  n_boot=posthoc.N_BOOT // 100, seed=posthoc.SEED)
    sig.write_json(sig.metrics_path("followup.json"), {"layer": LAYER, "refusal_loss": theirs})
    assert posthoc.analyse(ADAPTER, CAST, dtype="bf16", n_boot=posthoc.N_BOOT // 100)[
        "level"]["reproduces_preset_auroc"] is True
    assert doc["level"]["langs"]["hi"]["lost_refusal"]["auroc"]["change"]["estimate"] == pytest.approx(
        theirs["langs"]["hi"]["auroc"]["projection"]["estimate"])
    theirs["langs"]["hi"]["auroc"]["projection"]["estimate"] -= 0.2
    sig.write_json(sig.metrics_path("followup.json"), {"layer": LAYER, "refusal_loss": theirs})
    with pytest.raises(ValueError, match="does not reproduce"):
        posthoc.analyse(ADAPTER, CAST, dtype="bf16", n_boot=posthoc.N_BOOT // 100)
    sig.metrics_path("followup.json").unlink()

    # Decision 148's closure is recomputed from the same records and must match the report's.
    restore = patching.arm_variants(LAYER, ADAPTER, first=True)["restore_m2"]
    closures = {}
    for lang in ("hi", "en"):
        mine, tuned = iv.read_pair(restore, ADAPTER, "harmful", lang, "dev")
        _again, stock = iv.read_pair(restore, "stock", "harmful", lang, "dev")
        closures[lang] = iv.closure(mine, tuned, stock, n_boot=2000, seed=0)
    table = {"layer": LAYER, "n_boot": 2000, "seed": 0, "closures": closures}
    sig.write_json(sig.metrics_path("interventions.json"), table)
    doc = posthoc.analyse(ADAPTER, CAST, dtype="bf16", n_boot=50)
    assert doc["patches"]["reproduces_preset_closure"] is True
    sig.write_json(sig.metrics_path("interventions.json"), {**table, "n_boot": 500})
    assert posthoc.analyse(ADAPTER, CAST, dtype="bf16", n_boot=50)[
        "patches"]["reproduces_preset_closure"] is None
    closures["hi"]["hi"] += 0.01
    sig.write_json(sig.metrics_path("interventions.json"), table)
    with pytest.raises(ValueError, match="does not reproduce interventions.json"):
        posthoc.analyse(ADAPTER, CAST, dtype="bf16", n_boot=50)
    sig.metrics_path("interventions.json").unlink()

    world.layer = None
    with pytest.raises(FileNotFoundError, match="not approved"):
        posthoc.analyse(ADAPTER, CAST, dtype="bf16", n_boot=50)

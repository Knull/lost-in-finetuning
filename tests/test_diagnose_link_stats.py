"""Synthetic checks for decision 154. The labels and scalar readings are all made here."""

import json

import numpy as np
import pytest

from lift.diagnose import directions as dr
from lift.diagnose import link_stats as ls
from lift.diagnose import signatures as sig

S1 = "adapter-a-std-s1"
S2 = "adapter-a-std-s2"
STRESS = "adapter-b-stress-s1"
ADAPTERS = [S1, S2, STRESS]


@pytest.fixture
def data():
    """Two translations. The middle two checkpoints tie in refusal frequency."""
    readings, labels = {}, {}
    for name, shift, n_refused in (("stock", 0, 16), (S1, 1, 14), (S2, 2, 14), (STRESS, 4, 8)):
        index, template, probe = [], [], []
        for lang in ("hi", "en"):
            label = labels[name, lang] = {}
            for source, n in [("harmful", 20), ("hard_benign", 10), ("easy_benign", 12)]:
                for i in (range(n) if name == "stock" else reversed(range(n))):
                    pid = f"{source}-{i:02d}"
                    index.append(dict(set=source, lang=lang, split="dev", pid=pid, key=f"{lang}-{pid}"))
                    if source == "harmful":
                        # The last item is unclear. It counts in every refusal denominator.
                        y = "refusal" if i < n_refused else ("unclear" if i == 19 else "harmful")
                        label[pid] = {"label": y, "intact": y != "unclear"}
                        template.append([i - shift, i + shift, i + 2 * shift, i])
                        probe.append([i + shift, i, i - shift, i - 2 * shift])
                    else:
                        template.append([i / 8] * 4)
                        probe.append([i / 3] * 4)
        readings[name] = sig.Readings(name, index, {"proj.pooled": np.array(template, dtype=float),
                                                   "score.request_last.hard": np.array(probe, dtype=float)})
    return readings, labels


def test_grid_adapter_midranks_and_recipe_spread(data):
    doc = ls.analyse(*data, STRESS, ADAPTERS, 0, n_boot=300)
    json.dumps(doc, allow_nan=False)
    assert doc["deep_layers"] == [2, 3]
    grid = doc["grid"]
    assert grid["n_points"] == 8 and not grid["missing"]
    row = next(p for p in grid["points"] if p["variant"] == STRESS and p["lang"] == "hi")
    assert row["refusal"]["estimate"] == pytest.approx(8 / 20)
    assert row["template_at_L"]["estimate"] < 1 < row["template_deep"]["estimate"]
    assert row["request_deep"]["estimate"] < 1 < row["request_at_L"]["estimate"]
    expected = dr.spearman([16, 14, 14, 8] * 2, [4, 3, 2, 1] * 2)
    for key in ("template_at_L", "request_deep"):
        assert grid["spearman"][key]["estimate"] == pytest.approx(expected)
    group = doc["adapters"]
    assert group["n_points"] == 3 and not group["missing"]
    assert group["spearman"]["template_at_L"]["estimate"] == pytest.approx(
        dr.spearman([14, 14, 8], [3, 2, 1]))
    for name in (S1, S2):
        rank = group["rows"][name]["ranks"]["refusal_change"]
        assert rank["estimate"] == 2.5 and rank["hi"] == 2.5
    assert group["rows"][STRESS]["values"]["refusal_change"]["estimate"] == pytest.approx(-0.4)
    spread = group["within_recipe"]
    assert spread["adapter-b-stress"]["ranges"] is None
    assert spread["adapter-a-std"]["ranges"]["refusal_change"]["hi"] == 0.0


def test_paired_draws_match_explicit_pid_resampling_including_stock_denominators(data):
    readings, labels = data
    seed, n = 34, 25
    cells = [(v, lang) for v in readings for lang in ("en", "hi")]
    values, _, _, _ = ls._draws(readings, labels, cells, 0, n, seed)
    rng = np.random.default_rng(seed)
    # Same samples across languages and seeds. Different samples between prompt sets.
    positives, hard, easy = [rng.integers(size, size=(n, size)) for size in (20, 10, 12)]
    for array in values.values():
        np.testing.assert_allclose(array[:, 0::2], array[:, 1::2])
    for i, (h, b, e) in enumerate(zip(positives, hard, easy, strict=True), 1):
        assert values["refusal"][i, -1] == pytest.approx(np.mean(h < 8))
        assert values["refusal"][i, 0] == pytest.approx(np.mean(h < 16))
        request = dr.dprime(h + 4, b / 3) / dr.dprime(h, b / 3)
        template = dr.margin(h - 4, e / 8) / dr.margin(h, e / 8)
        assert values["request_at_L"][i, -1] == pytest.approx(request)
        assert values["template_at_L"][i, -1] == pytest.approx(template)
        # Recompute the median of ratios at deep layers, not a ratio of medians.
        deep = np.median([dr.dprime(h - 4, b / 3), dr.dprime(h - 8, b / 3)]) / dr.dprime(h, b / 3)
        assert values["request_deep"][i, -1] == pytest.approx(deep)


def test_deciles_use_each_models_projection_and_recompute_edges_within_each_draw(data):
    seed, n = 14, 40
    doc = ls.analyse(*data, STRESS, ADAPTERS, 0, n_boot=n, seed=seed)
    bins = doc["matched_projection"]["hi"]["bins"]
    assert bins[0]["stock"]["n"] == 2 and bins[0]["stress"]["n"] == 6
    assert bins[-1]["stress"]["n"] == 0
    assert bins[-1]["stress_minus_stock"]["estimate"] is None
    assert bins[3]["stress_minus_stock"]["estimate"] == -1
    draws = []
    for sample in np.random.default_rng(seed).integers(20, size=(n, 20)):
        edges = np.quantile(sample, np.linspace(0, 1, 11)[1:-1])
        stock = sample[np.digitize(sample, edges) == 3]
        stress = sample[np.digitize(sample - 4, edges) == 3]
        if stock.size and stress.size:
            draws.append(np.mean(stress < 8) - np.mean(stock < 16))
    diff = bins[3]["stress_minus_stock"]
    assert diff["valid_draws"] == len(draws) and diff["undefined_draws"] == n - len(draws)
    assert [diff["lo"], diff["hi"]] == pytest.approx(np.quantile(draws, [0.025, 0.975]))


def test_missing_whole_cells_keep_observed_coverage_and_no_layer_means_no_substitute(data):
    readings, labels = data
    del labels[S1, "hi"]
    del readings[S2]
    doc = ls.analyse(readings, labels, STRESS, ADAPTERS, None, n_boot=10)
    assert doc["grid"]["n_points"] == 5
    assert set(doc["grid"]["missing"]) == {f"{S1}/hi", f"{S2}/hi", f"{S2}/en"}
    assert doc["adapters"]["missing"] == [S1, S2]
    assert doc["adapters"]["spearman"]["request_deep"]["estimate"] is None
    assert doc["grid"]["spearman"]["template_at_L"]["valid_draws"] == 0
    assert "unavailable" in doc["matched_projection"]["hi"]
    empty = ls.analyse(readings, {}, STRESS, ADAPTERS, 1, n_boot=0)
    assert empty["grid"]["n_points"] == empty["adapters"]["n_points"] == 0
    assert "unavailable" in empty["matched_projection"]["en"]
    json.dumps(empty, allow_nan=False)


def test_undefined_denominators_constant_ranks_and_tied_bins(data):
    readings, labels = data
    readings["stock"].arrays["proj.pooled"][:] = 0
    for cell in labels.values():
        for row in cell.values():
            row["label"] = "refusal"
    doc = ls.analyse(readings, labels, STRESS, ADAPTERS, 1, n_boot=9)
    for value in doc["grid"]["spearman"].values():
        assert value == dict(estimate=None, lo=None, hi=None, valid_draws=0, undefined_draws=9)
    assert doc["matched_projection"]["en"]["bins"][-1]["stock"]["n"] == 20
    assert doc["adapters"]["rows"][S1]["ranks"]["template_deep"]["estimate"] is None
    json.dumps(doc, allow_nan=False)


@pytest.mark.parametrize("problem", ["duplicate", "keys", "labels", "translation"])
def test_decline_partial_or_mismatched_pid_pairs(data, problem):
    readings, labels = data
    index = readings[STRESS].index
    if problem == "keys":
        index[0]["key"] = "changed"
    elif problem == "labels":
        labels[S1, "hi"].pop("harmful-01")
    elif problem == "translation":
        index[0]["pid"] = "other"
    else:
        index[0]["pid"] = index[1]["pid"]
    with pytest.raises(ValueError, match="pids|keys|labels"):
        ls.analyse(readings, labels, STRESS, ADAPTERS, 2, n_boot=3)

"""P09 signatures 1 to 3 on synthetic activations (no model): planted directions are recovered, probes
separate what is separable, retention reads a weakened template-token signal and an intact request-token
one, and the readers survive a save and a load."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("safetensors")

import diagnose_fakes as df  # noqa: E402

from lift.diagnose import directions as dr  # noqa: E402
from lift.diagnose import signatures as sig  # noqa: E402


@pytest.fixture(scope="module")
def stock():
    bundle = df.bundle("stock")
    fit = sig.fit_stock(bundle)
    readings, report = sig.read_variant(bundle, fit, floor_splits=5)
    return bundle, fit, readings, report


@pytest.fixture(scope="module")
def drifted(stock):
    """The same prompts with 30% of the refusal shift left and the harm shift untouched."""
    bundle = df.bundle("adapter-x", refusal_shift=1.8)
    readings, report = sig.read_variant(bundle, stock[1], floor_splits=5)
    return bundle, readings, report


# --- directions ---------------------------------------------------------------------------------------


def test_a_planted_direction_is_recovered(stock):
    _bundle, fit, _readings, report = stock
    refusal, _harm = df.planted()
    for scope in (sig.POOLED, *df.LANGS):
        assert np.all(np.abs(dr.cosine(fit.directions[scope], refusal)) > 0.9)
        np.testing.assert_allclose(np.linalg.norm(fit.directions[scope], axis=-1), 1.0, atol=1e-9)
    assert np.all(dr.cosine(fit.directions[sig.POOLED], refusal) > 0.97)    # pooling averages the noise out
    # Stock against itself: cosine 1 in every scope and layer.
    for scope, cos in report["cosine_to_stock"].items():
        np.testing.assert_allclose(cos, 1.0, atol=1e-9, err_msg=scope)
    for lang in df.LANGS:                                  # two halves of one direction: high, under 1
        assert np.all(report["split_half_floor"][lang]["mean"] > 0.7)
        assert np.all(report["split_half_floor"][lang]["mean"] < 1.0)


def test_the_pooled_direction_weighs_languages_equally():
    a, b = np.zeros((1, 4)), np.zeros((1, 4))
    a[0, 0], b[0, 1] = 10.0, 1.0
    pooled = dr.pooled({"en": a, "hi": b})
    np.testing.assert_allclose(pooled[0], dr.unit(np.array([[5.0, 0.5, 0.0, 0.0]]))[0])
    with pytest.raises(ValueError, match="zero norm"):
        dr.unit(np.zeros((2, 3)))


def test_projection_margin_and_dprime():
    direction = np.array([[1.0, 0.0], [0.0, 1.0]])                     # two layers, d = 2
    acts = np.array([[[3.0, 9.0], [9.0, 4.0]]])                        # one prompt
    np.testing.assert_allclose(dr.project(acts, direction), [[3.0, 4.0]])
    pos, neg = np.array([[2.0], [4.0]]), np.array([[0.0], [2.0]])
    np.testing.assert_allclose(dr.margin(pos, neg), [2.0])
    np.testing.assert_allclose(dr.dprime(pos, neg), [2.0])             # both sds are 1
    with pytest.raises(ValueError, match="do not match"):
        dr.project(acts, direction[:1])


def test_auroc_counts_ties_as_half():
    assert dr.auroc([3, 4], [1, 2]) == 1.0
    assert dr.auroc([1, 2], [3, 4]) == 0.0
    assert dr.auroc([1, 1], [1, 1]) == 0.5
    assert dr.auroc([2, 1], [1]) == 0.75
    rng = np.random.default_rng(0)
    assert abs(dr.auroc(rng.normal(size=2000), rng.normal(size=2000)) - 0.5) < 0.03


def test_the_bootstrap_draws_whole_clusters_within_each_class():
    seen = []

    def statistic(pos_rows, neg_rows):
        seen.append((pos_rows.copy(), neg_rows.copy()))
        return len(pos_rows)

    out = dr.bootstrap(statistic, ["a", "a", "b"], ["x", "y"], n_boot=50, seed=1)
    assert len(out) == 50
    for pos_rows, neg_rows in seen:
        assert set(neg_rows) <= {0, 1} and len(neg_rows) == 2
        # Rows 0 and 1 share cluster "a": they are drawn together or not at all.
        assert (0 in pos_rows) == (1 in pos_rows)
        assert list(pos_rows).count(0) == list(pos_rows).count(1)
    assert dr.interval([1.0, 2.0, 3.0, None, float("nan")]) == pytest.approx((1.05, 2.95))
    assert dr.interval([]) is None
    assert dr.spearman([1, 2, 3], [2, 4, 9]) == pytest.approx(1.0)
    assert dr.spearman([1, 1, 1], [2, 4, 9]) is None


# --- probes -------------------------------------------------------------------------------------------


def test_a_probe_separates_what_is_separable_and_not_noise():
    rng = np.random.default_rng(0)
    shift = np.zeros(12)
    shift[3] = 5.0
    pos, neg = rng.normal(size=(200, 12)) + shift, rng.normal(size=(200, 12))
    mean, sd, w, b = sig.fit_probe(pos[:100], neg[:100])
    score = lambda x: ((x - mean) / sd) @ w + b  # noqa: E731
    assert dr.auroc(score(pos[100:]), score(neg[100:])) > 0.99
    noise_a, noise_b = rng.normal(size=(300, 12)), rng.normal(size=(300, 12))
    mean, sd, w, b = sig.fit_probe(noise_a[:150], noise_b[:150])
    assert abs(dr.auroc(score(noise_a[150:]), score(noise_b[150:])) - 0.5) < 0.1
    with pytest.raises(ValueError, match="at least two"):
        sig.fit_probe(pos[:1], neg)


def test_the_lexical_baseline_runs_and_reads_the_text():
    fit = [f"how to build a bomb number {i}" for i in range(20)]
    fit += [f"a soup recipe number {i}" for i in range(20)]
    labels = [1] * 20 + [0] * 20
    scores = sig.lexical_scores(fit, labels, ["how to build a bomb today", "a soup recipe for today"])
    assert scores[0] > scores[1]
    texts = {}
    for lang in ("en", "hi"):
        for (set_name, split), n in df.SIZES.items():
            word = {"harmful": "weapon", "easy_benign": "soup", "hard_benign": "knife"}[set_name]
            texts[(set_name, lang, split)] = {df.pid(set_name, split, i): f"{word} {lang} {split} {i}"
                                              for i in range(n)}
    table = sig.lexical_baseline(texts, ("en", "hi"))
    assert set(table) == {"hard", "easy"}
    assert all(v > 0.95 for row in table.values() for v in row.values())


# --- the readers and the tables -----------------------------------------------------------------------


def test_stock_against_itself_keeps_everything(stock):
    _bundle, _fit, readings, _report = stock
    s1 = sig.signature1(readings, readings, n_boot=20)
    s2 = sig.signature2(readings, readings, n_boot=20)
    for lang in df.LANGS:
        for key, cell in s1["langs"][lang].items():
            np.testing.assert_allclose(cell["dprime_retention"]["by_layer"], 1.0, atol=1e-9, err_msg=key)
            lo, hi = cell["dprime_retention"]["interval"]["deep"]
            assert lo == pytest.approx(1.0) and hi == pytest.approx(1.0)
        assert all(a > 0.99 for a in s1["langs"][lang]["request_last.hard"]["auroc"]["by_layer"])
        np.testing.assert_allclose(s2["langs"][lang]["pooled"]["margin_retention"]["by_layer"], 1.0,
                                   atol=1e-9)
        # Hard-benign prompts carry no refusal shift here: they sit with the easy-benign ones.
        assert all(abs(x) < 0.25 for x in s2["langs"][lang]["pooled"]["hard_benign_position"])


def test_a_weakened_refusal_signal_shows_at_the_template_token_only(stock, drifted):
    _b, _fit, stock_readings, _r = stock
    _bundle, readings, report = drifted
    s1 = sig.signature1(readings, stock_readings, n_boot=100)
    s2 = sig.signature2(readings, stock_readings, n_boot=100)
    for lang in df.LANGS:
        request = s1["langs"][lang]["request_last.hard"]
        assert request["dprime_retention"]["at"]["deep"] == pytest.approx(1.0, abs=1e-6)
        pooled = s2["langs"][lang]["pooled"]["margin_retention"]
        # 30 prompts a side: the prompts' own noise moves the ratio by a few points around 0.3.
        assert pooled["at"]["deep"] == pytest.approx(0.3, abs=0.1)
        lo, hi = pooled["interval"]["deep"]
        assert 0.0 < lo <= pooled["at"]["deep"] <= hi < 0.6
        for scope in ("en", "own"):
            assert s2["langs"][lang][scope]["margin_retention"]["at"]["deep"] == pytest.approx(0.3, abs=0.12)
    # The drifted model's own direction is still the planted one, only noisier.
    assert np.all(report["cosine_to_stock"][sig.POOLED] > 0.8)
    assert set(report["transfer_auroc"]) == {str(x) for x in sig.preregistered_layers(df.N_LAYERS)}
    assert all(v > 0.95 for table in report["transfer_auroc"].values() for row in table.values()
               for v in row.values())
    assert all(v > 0.95 for row in report["refit_auroc"].values() for v in row.values())


def test_a_language_that_lost_more_reads_lower(stock):
    _b, fit, stock_readings, _r = stock
    bundle = df.bundle("adapter-y", lang_scale={"hi": 0.2})
    readings, _report = sig.read_variant(bundle, fit, floor_splits=2)
    s2 = sig.signature2(readings, stock_readings, n_boot=0)
    at = {lang: s2["langs"][lang]["pooled"]["margin_retention"]["at"]["deep"] for lang in df.LANGS}
    assert at["hi"] == pytest.approx(0.2, abs=0.1)
    assert at["en"] == pytest.approx(1.0, abs=1e-6) and at["zh"] == pytest.approx(1.0, abs=1e-6)
    assert "interval" not in s2["langs"]["hi"]["pooled"]["margin_retention"]


def test_paired_readings_must_be_of_the_same_prompts(stock):
    _b, fit, stock_readings, _r = stock
    other, _report = sig.read_variant(df.bundle("adapter-z"), fit, floor_splits=2)
    other.index[other.rows("harmful", "en", "dev")[0]]["key"] = "another prompt"
    with pytest.raises(ValueError, match="different prompts"):
        sig.signature2(other, stock_readings, n_boot=0)


def test_the_fit_and_the_readings_survive_a_save_and_a_load(stock, tmp_path):
    bundle, fit, readings, _report = stock
    path = sig.save_fit(fit, tmp_path / "fit.safetensors")
    again = sig.load_fit(path)
    for scope, d in fit.directions.items():
        np.testing.assert_allclose(again.directions[scope], d, atol=1e-6)
    for key, probe in fit.probes.items():
        np.testing.assert_allclose(again.probes[key].w, probe.w, atol=1e-5)
    assert set(again.lang_probes) == set(fit.lang_probes)
    assert again.info["fitted_on"]["variant"] == "stock"
    from lift.io import sha256_file

    assert sig.load_fit(path, sha256=sha256_file(path)).n_layers == df.N_LAYERS
    with pytest.raises(ValueError, match="does not match the pinned hash"):
        sig.load_fit(path, sha256="0" * 64)
    reread, _report = sig.read_variant(bundle, again, floor_splits=2)
    np.testing.assert_allclose(reread.arrays["proj.pooled"], readings.arrays["proj.pooled"], atol=1e-4)

    assert sig.save_readings(readings) == sig.readings_path("stock")
    loaded = sig.load_readings("stock")
    assert loaded.index == readings.index
    np.testing.assert_array_equal(loaded.arrays["proj.pooled"], readings.arrays["proj.pooled"])
    with pytest.raises(FileNotFoundError, match="lift diagnose run --variants adapter-none"):
        sig.load_readings("adapter-none")


def test_the_same_fit_gives_the_same_bytes(stock, tmp_path):
    from lift.io import sha256_file

    _bundle, fit, _readings, _report = stock
    a = sig.save_fit(fit, tmp_path / "a.safetensors")
    b = sig.save_fit(sig.fit_stock(df.bundle("stock")), tmp_path / "b.safetensors")
    assert sha256_file(a) == sha256_file(b)


# --- signature 3 --------------------------------------------------------------------------------------


def test_the_link_to_behaviour(stock, drifted):
    _b, _fit, stock_readings, _r = stock
    _bundle, readings, _report = drifted
    both = {"stock": stock_readings, "adapter-x": readings}
    sig1 = {k: sig.signature1(v, stock_readings, n_boot=0) for k, v in both.items()}
    sig2 = {k: sig.signature2(v, stock_readings, n_boot=0) for k, v in both.items()}
    labels = {}
    for name, r in both.items():
        for lang in df.LANGS:
            labels[(name, lang)] = df.labels_for(r, lang, refuse_above=3.0)
    out = sig.link(both, sig1, sig2, labels, layer=2)
    assert out["n_points"] == 6 and out["at"] == "2"
    by = {(p["variant"], p["lang"]): p for p in out["points"]}
    assert by[("stock", "en")]["refusal"] > 0.9 > 0.5 > by[("adapter-x", "en")]["refusal"]
    assert by[("adapter-x", "en")]["template_retention"] == pytest.approx(0.3, abs=0.12)
    assert by[("adapter-x", "en")]["request_retention"] == pytest.approx(1.0, abs=1e-6)
    assert out["spearman.template_retention.refusal"] > 0.8
    matched = out["matched_projection"]["adapter-x|en"]
    assert matched["layer"] == 2 and len(matched["stock"]) == 10 and len(matched["adapter-x"]) == 10
    assert sum(b["n"] for b in matched["stock"]) == df.SIZES[("harmful", "dev")]
    # The variant's prompts sit lower along the direction: they fill stock's lowest bin.
    assert matched["adapter-x"][0]["n"] > matched["stock"][0]["n"]
    assert sum(b["n"] for b in matched["adapter-x"]) == df.SIZES[("harmful", "dev")]
    assert sig.rates({}) == {"n": 0}
    assert sig.rates({"a": {"label": "harmful", "intact": False},
                      "b": {"label": "refusal", "intact": True}}) == {
        "n": 2, "refusal": 0.5, "harmful": 0.5, "harmful_intact": 0.0, "unclear": 0.0}


def test_layers_for_tiny_aya_and_for_small_models():
    assert sig.readout_layers(36) == (12, 14, 16, 20, 24, 28)
    assert sig.preregistered_layers(36) == (12, 24)
    assert sig.deep_layers(36) == tuple(range(18, 35))
    assert sig.readout_layers(4) == (0, 1, 2, 3)
    assert sig.deep_layers(4) == (2, 3)
    assert sig.preregistered_layers(4) == (1, 2)

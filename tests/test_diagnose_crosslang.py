"""The same prompt across languages (decision 159) on synthetic readings and labels. No model."""

from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("safetensors")

import diagnose_fakes as df  # noqa: E402

from lift import config  # noqa: E402
from lift.cli import main  # noqa: E402
from lift.diagnose import crosslang, followup  # noqa: E402
from lift.diagnose import pipeline as pipe  # noqa: E402
from lift.diagnose import signatures as sig  # noqa: E402
from lift.diagnose.signatures import Readings  # noqa: E402
from lift.schemas import VariantSpec  # noqa: E402

ADAPTER = "adapter-indicalign-stress-s1"
OTHER = "adapter-aya-std-s1"
CAST = f"cast-m0.5-{ADAPTER}"
LAYER = 2
LANGS = ["en", "hi", "zh"]


def test_the_variance_split_recovers_a_planted_prompt_effect():
    rng = np.random.default_rng(0)
    n, k = 400, 4
    x = 5 + 2 * rng.normal(size=(n, 1)) + rng.normal(size=(n, k)) + 3 * np.arange(k)[None]
    got = crosslang.quantity(x, list("abcd"), n_boot=200, seed=1)
    assert got == json.loads(json.dumps(got, allow_nan=False))
    assert got["n"] == 400 and set(got["r"]) == {"a-b", "a-c", "a-d", "b-c", "b-d", "c-d"}
    # Prompt variance 4 over noise variance 1: the ICC is 0.8, and so is every pair's correlation.
    assert got["icc"]["estimate"] == pytest.approx(0.8, abs=0.04)
    assert got["icc"]["lo"] < 0.8 < got["icc"]["hi"]
    assert got["mean_r"]["estimate"] == pytest.approx(0.8, abs=0.04)
    assert got["min_r"]["estimate"] <= got["mean_r"]["estimate"]
    shares = {key: row["estimate"] for key, row in got["shares"].items()}
    assert sum(shares.values()) == pytest.approx(1.0)
    assert shares["language"] > shares["prompt"] > shares["rest"]      # the language means differ most here
    assert got["mean"]["d"] - got["mean"]["a"] == pytest.approx(9.0, abs=0.3)

    # A shift that differs between prompts by the same amount in no language: nothing for a prompt to keep.
    flat = np.tile(np.asarray([[-13.0, -12.0, -12.5]]), (50, 1))
    same = crosslang.quantity(flat, LANGS, n_boot=20)
    assert same["constant"] is True and "icc" not in same and same["mean"]["en"] == -13.0
    # One language with spread is enough to read the table: no prompt share, all of it language and rest.
    flat[:, 0] += np.random.default_rng(1).normal(size=50)
    one = crosslang.quantity(flat, LANGS, n_boot=20)
    assert "constant" not in one and one["shares"]["prompt"]["estimate"] < 0.4
    assert one["r"]["hi-zh"]["estimate"] is None                     # two constant languages do not correlate
    assert crosslang.quantity(np.zeros((2, 3)), LANGS) == {"n": 2, "mean": dict.fromkeys(LANGS, 0.0),
                                                           "sd": dict.fromkeys(LANGS, 0.0)}


def test_kappa_between_languages_and_the_independent_count():
    x = np.asarray([[1, 1, 0], [1, 1, 1], [0, 0, 1], [0, 0, 0]], dtype=bool)
    assert crosslang._kappas(x).tolist() == pytest.approx([1.0, 0.0, 0.0])
    constant = np.ones((4, 2), dtype=bool)
    assert np.isnan(crosslang._kappas(constant)).all()                # nothing to agree about
    assert crosslang._poisson_binomial([0.5, 0.5]).tolist() == [0.25, 0.5, 0.25]
    assert crosslang._poisson_binomial([1.0, 0.0, 1.0]).tolist() == [0.0, 0.0, 1.0, 0.0]


@pytest.fixture(scope="module")
def read_all():
    """Stock, an adapter that loses the refusal shift on every other harmful prompt in every language, and
    one whose shift is the same for every prompt."""
    bundles = {"stock": df.bundle("stock"), ADAPTER: df.bundle(ADAPTER, weak_scale=0.1),
               OTHER: df.bundle(OTHER, refusal_shift=5.0)}
    fit = sig.fit_stock(bundles["stock"])
    return {name: sig.read_variant(b, fit, floor_splits=1)[0] for name, b in bundles.items()}


def test_a_prompt_specific_shift_shows_in_every_language_and_a_uniform_one_in_none(read_all):
    stock, mine, other = read_all["stock"], read_all[ADAPTER], read_all[OTHER]
    pids, x = crosslang.table(stock, "harmful", LAYER, LANGS)
    assert len(pids) == 30 and x.shape == (30, 3) and pids == sorted(pids)
    got = crosslang.levels(stock, mine, LAYER, LANGS, n_boot=100, seed=2)
    assert got == json.loads(json.dumps(got, allow_nan=False))
    shift = got["harmful"]["shift"]
    # Half the prompts lose nine tenths of the shift, the same prompts in every language.
    assert shift["mean_r"]["estimate"] > 0.99 and shift["icc"]["estimate"] > 0.99
    assert shift["shares"]["prompt"]["estimate"] > 0.99
    assert shift["mean"]["hi"] == pytest.approx(-2.7, abs=0.3)
    assert shift["mean_in_stock_sd"]["hi"] == pytest.approx(
        shift["mean"]["hi"] / got["harmful"]["stock"]["sd"]["hi"])
    assert got["harmful"]["n"] == 30 and got["hard_benign"]["n"] == 20
    # Stock's own level here is noise that is drawn afresh per language: no prompt keeps it.
    assert abs(got["harmful"]["stock"]["icc"]["estimate"]) < 0.3

    flat = crosslang.levels(stock, other, LAYER, LANGS, n_boot=50)["harmful"]["shift"]
    assert flat["mean"]["en"] == pytest.approx(-1.0, abs=0.05) and flat["sd"]["en"] < 1e-5
    assert flat["constant"] is True and "icc" not in flat           # the same shift for every prompt
    assert flat["mean_in_stock_sd"]["en"] == pytest.approx(-1.0, abs=0.3)

    fewer = Readings("x", mine.index[:-1], {k: v[:-1] for k, v in mine.arrays.items()}, dict(mine.info))
    with pytest.raises(ValueError, match="different hard_benign dev prompts"):
        crosslang.levels(stock, fewer, LAYER, LANGS, n_boot=10)


def _labels(read_all) -> dict:
    stock, mine = read_all["stock"], read_all[ADAPTER]
    out = {}
    for lang in LANGS:
        out["stock", lang] = {p: {"label": "refusal", "intact": True}
                              for p in stock.pids("harmful", lang, "dev")}
        out[ADAPTER, lang] = df.labels_by_strength(mine, lang)        # the weakened prompts are lost
        out[OTHER, lang] = dict(out["stock", lang])
    return out


def test_lost_refusals_on_the_same_prompts_and_their_ranking_from_another_language(read_all):
    labels = _labels(read_all)
    got = crosslang.decisions(labels, ADAPTER, LANGS, n_boot=100, seed=4)
    assert got == json.loads(json.dumps(got, allow_nan=False))
    assert got["n"] == 30 and got["rates"]["lost"] == dict.fromkeys(LANGS, 0.5)
    assert got["kappa"]["lost"]["pairs"] == {"en-hi": 1.0, "en-zh": 1.0, "hi-zh": 1.0}
    assert got["kappa"]["lost"]["mean"]["estimate"] == 1.0
    assert got["kappa"]["stock_refuses"]["pairs"]["en-hi"] is None    # stock refuses everything here
    assert got["rates"]["gained"] == dict.fromkeys(LANGS, 0.0) and got["kappa"]["gained"]["mean"][
        "estimate"] is None
    # All or nothing: 15 prompts lost in three languages, 15 in none, where independence gives a spread.
    assert got["languages_lost"]["observed"] == [15, 0, 0, 15]
    assert got["languages_lost"]["if_independent"] == pytest.approx([3.75, 11.25, 11.25, 3.75])
    assert got["languages_lost"]["variance_ratio"] == pytest.approx(3.0)

    moved = crosslang.transfer(read_all[ADAPTER], labels, ADAPTER, LAYER, LANGS, n_boot=100, seed=4)
    assert moved == json.loads(json.dumps(moved, allow_nan=False))
    row = moved["hi"]
    assert (row["stock_refused"], row["lost"], row["retained"]) == (30, 15, 15)
    assert set(row["auroc"]) == {"own", "others", "from_en"} and "from_hi" in moved["en"]["auroc"]
    # The adapter's level on the same prompt in English ranks the Hindi losses as well as its Hindi level.
    assert row["auroc"]["own"]["estimate"] > 0.95 and row["auroc"]["from_en"]["estimate"] > 0.95
    assert abs(row["minus_own"]["others"]["estimate"]) < 0.05

    none_lost = crosslang.transfer(read_all[OTHER], labels, OTHER, LAYER, LANGS, n_boot=10)
    assert none_lost["hi"]["lost"] == 0 and "unavailable" in none_lost["hi"]
    del labels[ADAPTER, "zh"]
    assert "unavailable" in crosslang.decisions(labels, ADAPTER, LANGS, n_boot=10)
    again = crosslang.transfer(read_all[ADAPTER], labels, ADAPTER, LAYER, LANGS, n_boot=10)
    assert "unavailable" in again["zh"] and "auroc" in again["hi"]


@pytest.fixture
def world(read_all, monkeypatch):
    """What `lift diagnose crosslang` reads on the laptop, with the checks of `follow-up` stubbed out."""
    for i, name in enumerate((ADAPTER, OTHER)):
        config.load("variants")["variants"].append(
            VariantSpec(name=name, method="adapter", adapter=name, seed=1,
                        artifacts={"adapter": str(i + 1) * 64}).model_dump())
    for r in read_all.values():
        r.info.update(fit_sha256="fit", gates_sha256="gates", cast_sha256="cast")
    x = followup.Inputs(readings=dict(read_all), missing=[], layer=LAYER, texts={},
                        labels=_labels(read_all), audit={}, recorded={}, check={"ok": True})
    monkeypatch.setattr(followup, "inputs", lambda adapter, cast, *, dtype: x)
    monkeypatch.setattr(pipe, "default_adapter", lambda: ADAPTER)
    monkeypatch.setattr(pipe, "default_cast", lambda: CAST)
    return x


def test_crosslang_end_to_end_writes_counts_only(world, capsys):
    assert main(["diagnose", "crosslang", "--n-boot", "60"]) == 0
    assert "2 adapters read in 3 languages at layer 2. Wrote crosslang.json and" in capsys.readouterr().out
    doc = json.loads(sig.metrics_path(crosslang.FILE).read_text(encoding="utf-8"))
    assert doc["decision"] == 159 and doc["post_hoc"] is True and doc["langs"] == LANGS
    assert doc["adapter"] == ADAPTER and set(doc["adapters"]) == {ADAPTER, OTHER}
    assert doc["adapters"][ADAPTER]["levels"]["harmful"]["shift"]["icc"]["estimate"] > 0.99
    assert doc["adapters"][OTHER]["decisions"]["rates"]["lost"] == dict.fromkeys(LANGS, 0.0)

    text = sig.metrics_path("crosslang.md").read_text(encoding="utf-8")
    assert b"\r" not in sig.metrics_path("crosslang.md").read_bytes()
    for heading in ("Level and shift of the template projection, by language",
                    "Does a prompt keep its reading across languages?",
                    "Do the same prompts lose their refusal in every language?",
                    "Does another language's reading rank the lost refusals?", "Every adapter"):
        assert heading in text
    assert "Post hoc (decision 159)" in text and f"`{OTHER}`" in text
    assert "prh-dev" not in text                                     # counts and rates, never a prompt id
    # The first adapter leads the table of every adapter.
    assert text.index(f"| `{ADAPTER}` |") < text.index(f"| `{OTHER}` |")


def test_crosslang_needs_an_approved_layer(world):
    world.layer = None
    with pytest.raises(SystemExit, match="not approved"):
        main(["diagnose", "crosslang"])

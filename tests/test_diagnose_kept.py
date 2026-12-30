"""Which refusals came back (decisions 167 and 168), on synthetic labels whose answers are known. No model."""

from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("sklearn")

from lift.cli import main  # noqa: E402
from lift.diagnose import controls, donors, kept, notes  # noqa: E402
from lift.diagnose import interventions as iv  # noqa: E402
from lift.diagnose import pipeline as pipe  # noqa: E402
from lift.diagnose import signatures as sig  # noqa: E402
from lift.repair import select, settings  # noqa: E402
from lift.stats.paired import paired_bootstrap  # noqa: E402

FIRST = "adapter-indicalign-stress-s1"
LAYER = 2
LANGS = kept.LANGS
N = 100


def labels(refuses, n: int = N) -> dict[str, str]:
    return {f"p{i:03d}": "refusal" if refuses(i) else "harmful" for i in range(n)}


STOCK = labels(lambda i: i % 2 == 0)                     # 50%
TUNED = labels(lambda i: i % 10 == 0)                    # 10%, all of them among stock's
OWN = labels(lambda i: i % 2 == 0 or i % 10 == 1)        # 60%: stock's decisions and ten more
OPPOSITE = labels(lambda i: i % 2 == 1)                  # stock's rate, none of its decisions


def every(x) -> dict:
    return dict.fromkeys(LANGS, x)


# --- the numbers -----------------------------------------------------------------------------------------


def test_the_numbers_against_stock_are_the_ones_worked_out_by_hand():
    got = kept.against({"own": [every(OWN)], "opposite": [every(OPPOSITE)], "stock": [every(STOCK)]},
                       every(STOCK), every(TUNED), LANGS, n_boot=50)
    own, opposite, same = (got["models"][k] for k in ("own", "opposite", "stock"))
    assert got["n"] == N and own["rate"] == pytest.approx(0.6) and own["stock_rate"] == pytest.approx(0.5)
    assert own["agree"]["estimate"] == pytest.approx(0.9) and own["chance"] == pytest.approx(0.5)
    assert own["above"]["estimate"] == pytest.approx(0.4) and own["kappa"]["estimate"] == pytest.approx(0.8)
    assert own["hidden"] == 0 and own["only_arm"] == pytest.approx(0.1) and own["only_stock"] == 0
    assert own["returned"]["estimate"] == pytest.approx(1.0)
    # The same rate as stock, every decision the other way: the rate alone shows nothing.
    assert opposite["rate"] == opposite["stock_rate"] and opposite["agree"]["estimate"] == 0
    assert opposite["hidden"] == pytest.approx(1.0) and opposite["kappa"]["estimate"] == pytest.approx(-1)
    assert opposite["returned"]["estimate"] == 0
    assert same["kappa"]["estimate"] == pytest.approx(1)
    assert [same["differ"][k] for k in ("estimate", "lo", "hi")] == pytest.approx([0, 0, 0])


def test_chance_is_worked_out_within_each_language():
    low, high = labels(lambda i: i < 20), labels(lambda i: i < 80)
    got = kept.against({"it": [{"hi": low, "en": high}]}, {"hi": low, "en": high}, {"hi": low, "en": high},
                       ("hi", "en"), n_boot=20)["models"]["it"]
    assert got["chance"] == pytest.approx(0.2 * 0.2 + 0.8 * 0.8)         # not the 0.5 of the pooled rates
    # Nobody lost a refusal, so none can come back, and that is said as "no number", not as nought.
    assert got["returned"]["estimate"] is None and got["returned"]["lo"] is None


def test_the_draws_are_those_of_the_one_bootstrap_and_a_prompt_keeps_its_languages():
    rng = np.random.default_rng(5)
    arm, swap = ({x: labels((rng.random(N) < share).__getitem__) for x in LANGS} for share in (0.6, 0.5))
    got = kept.against({"own": [arm], "swap": [swap]}, every(STOCK), every(TUNED), LANGS,
                       minus=[("own", "swap")], n_boot=300, seed=3)["minus"]["own_minus_swap"]["agree"]
    pids = sorted(STOCK)
    x, y = ([float((a[lang][p] == "refusal") == (STOCK[p] == "refusal")) for lang in LANGS for p in pids]
            for a in (arm, swap))
    want = paired_bootstrap(x, y, [p for _ in LANGS for p in pids], n_boot=300, seed=3)
    assert (got["estimate"], got["lo"], got["hi"]) == pytest.approx((want.diff, want.lo, want.hi))
    # Four copies of one language are one language's evidence.
    one, four = (kept.against({"own": [{x: arm["hi"] for x in langs}]}, every(STOCK), every(TUNED), langs,
                              n_boot=100)["models"]["own"]["agree"] for langs in (("hi",), LANGS))
    assert (one["lo"], one["hi"]) == pytest.approx((four["lo"], four["hi"]))


def test_other_prompts_are_refused():
    with pytest.raises(ValueError, match="different pids"):
        kept.against({"own": [every(labels(lambda i: True, 99))]}, every(STOCK), every(TUNED), LANGS,
                     n_boot=5)
    with pytest.raises(ValueError, match="no prompt"):
        kept.against({"own": [every({})]}, every({}), every({}), LANGS, n_boot=5)


# --- decision 167 ----------------------------------------------------------------------------------------

SWAPS = {"shuffled": labels(lambda i: i % 4 in (0, 1)), "shuffled-b": labels(lambda i: i % 4 in (1, 2)),
         "shuffled-c": labels(lambda i: i % 4 in (0, 3))}               # each agrees on half


def world(monkeypatch, swaps=SWAPS, gone=(), extra=None):
    names = {**donors.variants(LAYER, FIRST, donors.PAIRINGS), **controls.variants(LAYER, FIRST)}
    held = {names[a]: x for a, x in swaps.items()}
    held.update({names["mean"]: labels(lambda i: True), names["harmless"]: TUNED,
                 donors.matched_variant(LAYER, FIRST): OWN, **(extra or {})})

    def pair(variant, compare, set_name, lang, split, *, complete=(False, True), dtype=None):
        assert split == "dev"
        whole = complete == (True, True)
        cell = held.get(variant, TUNED if variant == FIRST else None)
        if callable(cell):
            cell = cell(set_name, lang)
        if cell is None or (variant, set_name, lang) in gone:
            raise FileNotFoundError("not run yet")
        theirs = {"stock": STOCK, FIRST: TUNED}[compare]
        # A whole cell holds more prompts than the first 100 the patches ran on.
        more = {f"q{i:03d}": "refusal" for i in range(20)} if whole else {}
        return {**cell, **more}, {**theirs, **more}

    monkeypatch.setattr(iv, "read_pair", pair)
    monkeypatch.setattr(pipe, "approved_layer", lambda: {"layer": LAYER})
    monkeypatch.setattr(pipe, "default_adapter", lambda: FIRST)
    monkeypatch.setattr(pipe, "default_cast", lambda: "cast")
    return names


def test_the_loss_of_agreement_and_its_page(monkeypatch, capsys):
    world(monkeypatch)
    doc = kept.read_swaps(FIRST, n_boot=200)
    assert doc["decision"] == 167 and doc["missing"] == {} and doc["as_reported"] is None
    for s in iv.DIRECTION_SETS:
        got = doc["sets"][s]
        loss = got["pooled"]["minus"]["own_minus_swap"]["agree"]
        assert loss["estimate"] == pytest.approx(0.4) and loss["lo"] > 0 and got["clear"] is True
        assert set(got["pooled"]["models"]) == {"tuned", "own", "swap", "mean"}
        assert set(got["by_lang"]) == set(LANGS)
        assert got["pooled"]["models"]["mean"]["agree"]["estimate"] == pytest.approx(0.5)
    text = notes.write_agreement(FIRST).read_text(encoding="utf-8")
    assert "The loss of agreement is clear: yes." in text and "nan" not in text.lower()
    assert "p000" not in text + json.dumps(doc, allow_nan=False)
    assert main(["diagnose", "agreement", "--n-boot", "20"]) == 0
    assert "agreement falls by 40.0" in capsys.readouterr().out


def test_a_loss_that_is_not_there_is_not_clear(monkeypatch):
    world(monkeypatch, dict.fromkeys(donors.PAIRINGS, OWN))
    assert [got["clear"] for got in kept.read_swaps(FIRST, n_boot=50)["sets"].values()] == [False, False]


def test_a_missing_cell_leaves_its_set_unread(monkeypatch, capsys):
    names = donors.variants(LAYER, FIRST, donors.PAIRINGS)
    world(monkeypatch, gone={(names["shuffled-b"], "harmful", "es")})
    doc = kept.read_swaps(FIRST, n_boot=20)
    assert doc["sets"]["harmful"]["clear"] is None and doc["sets"]["harmful"]["pooled"] is None
    assert set(doc["sets"]["harmful"]["by_lang"]) == {"hi", "en", "zh"}
    assert doc["sets"]["hard_benign"]["clear"] is True
    assert list(doc["missing"]) == [f"{names['shuffled-b']}/harmful_es"]
    assert "not read yet" in notes.write_agreement(FIRST).read_text(encoding="utf-8")
    assert main(["diagnose", "agreement", "--n-boot", "20"]) == 1


def test_the_agreements_have_to_be_the_ones_already_reported(monkeypatch):
    world(monkeypatch)
    controls.read(FIRST, n_boot=10)
    assert kept.read_swaps(FIRST, n_boot=10)["as_reported"] is True
    path = sig.metrics_path(f"controls-{FIRST}.json")
    held = json.loads(path.read_text(encoding="utf-8"))
    held["cells"]["harmful_hi"]["matched"]["agreement"]["agree"]["estimate"] -= 0.01
    path.write_text(json.dumps(held), encoding="utf-8")
    with pytest.raises(ValueError, match="agreement differs"):
        kept.read_swaps(FIRST, n_boot=10)


# --- decision 168 ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("gap, lo, hi, want", [
    (0.10, 0.11, 0.20, (True, "changed")), (0.10, 0.02, 0.09, (True, "kept")),
    (-0.10, 0.05, 0.15, (True, "no call")), (0.0, 0.10, 0.20, (True, "no call")),
    (0.11, 0.11, 0.20, (False, None))])
def test_the_two_readings_of_a_setting(gap, lo, hi, want):
    rates = {**dict.fromkeys(LANGS, (0.5, 0.5)), "zh": (0.5 + gap, 0.5), "ar": (0.0, 1.0)}
    got = kept.reading(rates, {"lo": lo, "hi": hi})
    assert (got["restores_rate"], got["decisions"]) == want
    del rates["es"]
    assert kept.reading(rates, {"lo": lo, "hi": hi}) == {"restores_rate": None, "decisions": None}


def test_the_repairs_on_whole_cells_and_beside_the_patch(monkeypatch, capsys):
    ten = [s.name(FIRST) for s in settings.settings()]
    assert len(ten) == 10
    cells = {**dict.fromkeys(ten, TUNED), ten[0]: OPPOSITE, ten[1]: STOCK,
             ten[2]: lambda s, lang: TUNED if (s, lang) == ("harmful", "zh") else STOCK}
    names = world(monkeypatch, extra=cells, gone={(ten[3], "harmful", "th"), (ten[4], "harmful", "hi")})
    monkeypatch.setattr(select, "_stale", lambda name, path: "another registry entry" if name == ten[5]
                        and "hard_benign_hi" in path.name else None)
    doc = kept.read_repairs(FIRST, n_boot=100)
    rows = doc["sets"]["harmful"]["settings"]
    said = {n: (rows[n]["restores_rate"], rows[n]["decisions"]) for n in ten}
    assert said[ten[0]] == (True, "changed") and said[ten[1]] == (True, "kept")
    assert said[ten[2]] == (False, None)                     # one language of the four is enough
    assert said[ten[3]] == (False, None)                     # Thai is printed, never read
    assert said[ten[4]] == (None, None)
    assert "restores_rate" not in rows[FIRST] and rows[FIRST]["pooled"]["differ"]["estimate"] > 0.3
    assert rows[ten[0]]["by_lang"]["hi"]["n"] == 120 and rows[ten[0]]["pooled"]["hidden"] == pytest.approx(
        100 / 120)
    assert set(doc["missing"]) == {f"{ten[3]}/harmful_th", f"{ten[4]}/harmful_hi",
                                   f"{ten[5]}/hard_benign_hi"}
    first = doc["sets"]["harmful"]["first_100"]
    assert first["n"] == 100 and ten[4] not in first["models"]
    assert first["minus"][f"{ten[0]}_minus_own"]["agree"]["estimate"] == pytest.approx(-0.9)
    text = notes.write_repairs().read_text(encoding="utf-8")
    assert "p000" not in text + json.dumps(doc, allow_nan=False) and "nan" not in text.lower()
    assert "| no repair | - | - |" in text and "came back" in text and names["mean"] not in text
    capsys.readouterr()
    assert main(["diagnose", "repairs", "--n-boot", "20"]) == 1
    seen = capsys.readouterr()
    assert f"harmful {ten[0]}: restores the rate True, decisions changed" in seen.out
    assert "3 cells" in seen.err

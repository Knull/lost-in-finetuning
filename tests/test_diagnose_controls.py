"""The two controls for the swap (decision 166): whose value each prompt is given, from synthetic readings,
and what the pre-set readings say, from synthetic labels. No model."""

from __future__ import annotations

import json

import numpy as np
import pytest
import yaml

pytest.importorskip("sklearn")
pytest.importorskip("safetensors")

from test_diagnose_donors import (  # noqa: E402, F401  (laptop and read_twice are fixtures)
    CAST,
    FIRST,
    LAYER,
    PIDS,
    STOCK,
    TUNED,
    _keys,
    _twice,
    _values,
    labels,
    laptop,
    read_twice,
)

from lift.cli import main  # noqa: E402
from lift.diagnose import build, controls, donors, notes, patching  # noqa: E402
from lift.diagnose import interventions as iv  # noqa: E402
from lift.diagnose import pipeline as pipe  # noqa: E402
from lift.diagnose import signatures as sig  # noqa: E402
from lift.diagnose.signatures import Readings  # noqa: E402

LANGS = ("hi", "en", "zh", "es")


def test_names_and_plan():
    names = controls.variants(20, FIRST)
    assert names == {"harmless": f"restore-l20-m1-{FIRST}-donor-harmless",
                     "mean": f"restore-l20-m1-{FIRST}-donor-mean"}
    assert not set(names.values()) & {*donors.variants(20, FIRST).values(),
                                      *donors.variants(20, FIRST, donors.PAIRINGS).values()}
    cells = patching.planned_cells(controls.plan(20, FIRST))
    assert cells == {*((names["harmless"], "harmful", x) for x in LANGS),
                     *((names["mean"], s, x) for s in ("harmful", "hard_benign") for x in LANGS)}
    assert all(r.compare == FIRST and r.limit == 100 for r in controls.plan(20, FIRST))
    assert controls.HARMLESS_SEED == 20261230 and controls.HARMLESS_SEED not in donors.SHUFFLES.values()


def test_each_harmless_value_is_given_once_and_the_pairs_do_not_depend_on_the_order():
    benign = [f"b{i:03d}" for i in range(100)]
    give = controls.harmless_pairs(PIDS, benign)
    assert sorted(give) == PIDS and sorted(give.values()) == benign
    assert controls.harmless_pairs(PIDS[::-1], benign[::-1]) == give
    assert [int(q[1:]) for q in give.values()] != [int(p[1:]) for p in give]
    with pytest.raises(ValueError, match="one to one"):
        controls.harmless_pairs(PIDS, benign[:99])


def test_the_offsets_put_each_prompt_at_the_value_it_is_given(read_twice):  # noqa: F811
    stock, mine = read_twice["stock"], read_twice[FIRST]
    made = controls.arm_offsets(stock, mine, LAYER, "harmless")
    assert set(made["cells"]) == {"harmful_hi", "harmful_en", "harmful_zh"} and made["conflicts"] == 0
    for lang in ("hi", "en", "zh"):
        here, keys = _values(mine, "harmful", lang), _keys(stock, "harmful", lang)
        benign = _values(stock, "easy_benign", lang)
        give = controls.harmless_pairs(sorted(keys), sorted(benign))
        for p, key in keys.items():
            assert made["offsets"][key] + here[p] == pytest.approx(benign[give[p]], abs=1e-5)
        cell = made["cells"][f"harmful_{lang}"]
        assert cell["given"] == pytest.approx(np.mean(list(benign.values())), abs=1e-5)
        assert cell["given"] < cell["own"]                           # the direction is harmful minus easy

    made = controls.arm_offsets(stock, mine, LAYER, "mean")
    assert set(made["cells"]) == {f"{s}_{x}" for s in iv.DIRECTION_SETS for x in ("hi", "en", "zh")}
    for s in iv.DIRECTION_SETS:
        for lang in ("hi", "en", "zh"):
            here, keys, own = _values(mine, s, lang), _keys(stock, s, lang), _values(stock, s, lang)
            given = [made["offsets"][key] + here[p] for p, key in keys.items()]
            assert given == pytest.approx([np.mean(list(own.values()))] * len(own), abs=1e-5)
            cell = made["cells"][f"{s}_{lang}"]
            assert cell["given"] == pytest.approx(cell["own"])
    with pytest.raises(ValueError, match="arm must be"):
        controls.arm_offsets(stock, mine, LAYER, "shuffled")
    with pytest.raises(ValueError, match="not one of the readings"):
        controls.arm_offsets(stock, mine, 9, "mean")


def test_the_average_is_over_the_first_prompts_only(read_twice, monkeypatch):  # noqa: F811
    """A cell can hold more dev prompts than are run (harmful has 172): the rest give no value."""
    monkeypatch.setattr(iv, "N_PROMPTS", 12)
    stock, mine = read_twice["stock"], read_twice[FIRST]
    own = _values(stock, "harmful", "hi")
    made = controls.arm_offsets(stock, mine, LAYER, "mean")
    cell = made["cells"]["harmful_hi"]
    assert cell["n"] == 12 and cell["given"] == pytest.approx(np.mean([own[p] for p in sorted(own)[:12]]))
    assert len(made["offsets"]) == 2 * 3 * 12
    benign = _values(stock, "easy_benign", "hi")
    assert controls.arm_offsets(stock, mine, LAYER, "harmless")["cells"]["harmful_hi"][
        "given"] == pytest.approx(np.mean([benign[p] for p in sorted(benign)[:12]]))


def test_a_text_that_appears_twice_gets_one_harmless_value(read_twice):  # noqa: F811
    stock, _first, _second = _twice(read_twice["stock"], "harmful", "hi")
    mine, _first, _second = _twice(read_twice[FIRST], "harmful", "hi")
    assert controls.arm_offsets(stock, mine, LAYER, "harmless")["conflicts"] == 1
    # The adapter's two readings of one text can differ by noise. Under the average both are still given the
    # same value, so that is no conflict, and the text runs with its first appearance's offset.
    noisy = mine.arrays[donors.PROJECTION].copy()
    rows = [int(i) for i in mine.rows("harmful", "hi", "dev")]
    keys = [mine.index[i]["key"] for i in rows]
    first, second = (r for r, k in zip(rows, keys, strict=True) if keys.count(k) == 2)
    noisy[second, LAYER] += 1e-3
    mine = Readings(mine.variant, mine.index, {**mine.arrays, donors.PROJECTION: noisy}, mine.info)
    made = controls.arm_offsets(stock, mine, LAYER, "mean")
    assert made["conflicts"] == 0
    one = min(first, second, key=lambda i: mine.index[i]["pid"])
    assert made["offsets"][mine.index[one]["key"]] == pytest.approx(
        made["cells"]["harmful_hi"]["given"] - noisy[one, LAYER])


def test_register_writes_two_files_and_leaves_the_swaps_alone(laptop):  # noqa: F811
    _readings, registry, _state = laptop
    donors.register(FIRST, CAST, dtype="fp32", registry=registry, donors=donors.PAIRINGS)
    held = {d: build.offsets_path(donors.offsets_stem(d, LAYER, FIRST)).read_bytes() for d in donors.PAIRINGS}
    names = controls.variants(LAYER, FIRST)
    assert controls.register(FIRST, CAST, dtype="fp32", registry=registry) == dict.fromkeys(names.values(),
                                                                                           "added")
    entries = {e["name"]: e for e in yaml.safe_load(registry.read_text(encoding="utf-8"))["variants"]}
    for arm, name in names.items():
        e = entries[name]
        assert e["method"] == "diag_offset" and e["adapter"] == FIRST and e["params"]["donor"] == arm
        assert e["params"]["mask"] == "m1" and e["params"]["layer"] == LAYER
        doc = build.load_offsets(e["params"]["offsets"], sha256=e["artifacts"]["offsets"])
        assert (doc["layer"], doc["model_rev"], doc["kind"]) == (LAYER, "rev", "restore")
        assert doc.get("shuffle_seed") == (20261230 if arm == "harmless" else None)
    for d, data in held.items():
        assert build.offsets_path(donors.offsets_stem(d, LAYER, FIRST)).read_bytes() == data
    assert set(controls.register(FIRST, CAST, dtype="fp32", registry=registry).values()) == {"unchanged"}


# Each pairing refuses 75 of the 100 prompts, and three prompts in four are refused under two of the three.
def swap(k: int) -> dict[str, str]:
    return labels(lambda i: i % 4 != k)


ARMS = {"shuffled": swap(0), "shuffled-b": swap(1), "shuffled-c": swap(2),
        "harmless": labels(lambda i: i % 10 == 0), "mean": labels(lambda i: i % 10 < 7)}


def world(monkeypatch, arms=ARMS, available=LANGS, gone=()):
    names = {**donors.variants(LAYER, FIRST, donors.PAIRINGS), **controls.variants(LAYER, FIRST)}
    held = {names[a]: (lambda lang, x=x: x) for a, x in arms.items()}
    held[donors.matched_variant(LAYER, FIRST)] = lambda lang: STOCK[lang]

    def pair(variant, compare, set_name, lang, split, *, dtype=None, **_kw):
        if lang not in available or variant not in held or (variant, set_name, lang) in gone:
            raise FileNotFoundError("not run yet")
        return dict(held[variant](lang)), dict({"stock": STOCK, FIRST: TUNED}[compare][lang])

    monkeypatch.setattr(iv, "read_pair", pair)
    monkeypatch.setattr(pipe, "approved_layer", lambda: {"layer": LAYER})
    monkeypatch.setattr(pipe, "default_adapter", lambda: FIRST)
    monkeypatch.setattr(pipe, "default_cast", lambda: CAST)
    return names


def test_both_readings_and_what_stands_beside_them(monkeypatch, capsys):
    world(monkeypatch)
    doc = controls.read(FIRST, n_boot=200)
    assert doc["decision"] == 166 and doc["planned"] == doc["read"] == 12 and doc["missing"] == {}
    kind = doc["compared"]["pairings_minus_harmless"]["pooled"]
    assert kind["rate"] == pytest.approx(0.75) and kind["compare_rate"] == pytest.approx(0.10)
    assert kind["diff"] == pytest.approx(0.65) and kind["n_prompts"] == 100 and kind["n"] == 400
    # Stock refuses 75% in three languages and 80% in English, where the average value's 70% is 10 away.
    got = doc["verdicts"]
    assert got["donor_kind_counts"] is True and got["average_restores"] is True
    assert got["langs"]["hi"]["diff"] == pytest.approx(-0.05)
    assert got["langs"]["en"]["diff"] == pytest.approx(-0.10) and got["langs"]["en"]["within_margin"] is True
    assert "harmless" not in doc["cells"]["hard_benign_hi"]["arms"]
    assert doc["compared"]["mean_minus_pairings"]["pooled"]["diff"] == pytest.approx(-0.05)
    assert doc["compared"]["mean_minus_pairings_hard_benign"]["langs"]["zh"]["diff"] == pytest.approx(-0.05)
    assert doc["cells"]["harmful_hi"]["matched"]["agreement"]["agree"]["estimate"] == 1.0
    assert doc == json.loads(json.dumps(doc, allow_nan=False))
    text = notes.write_controls(FIRST).read_text(encoding="utf-8")
    assert "p000" not in json.dumps(doc) + text and "nan" not in text.lower() and "not read yet" not in text
    assert "than a harmless prompt's: yes" in text and "as the prompt's own does: yes" in text
    assert main(["diagnose", "controls", "--read", "--n-boot", "20"]) == 0
    assert "12/12 control cells read" in capsys.readouterr().out
    assert not sig.metrics_path(f"pairings-{FIRST}.json").exists()   # the swap's own report is not touched


def test_readings_that_fail(monkeypatch):
    world(monkeypatch, {**ARMS, "harmless": swap(3), "mean": labels(lambda i: i % 100 < 69)})
    got = controls.read(FIRST, n_boot=200)["verdicts"]
    assert got["donor_kind_counts"] is False                         # the same rate under both donors
    assert got["average_restores"] is False                          # 69% against 80% in English alone
    assert [r["within_margin"] for r in got["langs"].values()] == [True, False, True, True]


@pytest.mark.parametrize("arm, kind, average", [("harmless", None, True), ("shuffled-c", None, True),
                                                ("mean", True, None), ("matched", True, None)])
def test_a_reading_with_a_cell_missing_is_not_made(monkeypatch, capsys, arm, kind, average):
    names = {**donors.variants(LAYER, FIRST, donors.PAIRINGS), **controls.variants(LAYER, FIRST),
             "matched": donors.matched_variant(LAYER, FIRST)}
    world(monkeypatch, gone={(names[arm], "harmful", "es")})
    doc = controls.read(FIRST, n_boot=50)
    assert (doc["verdicts"]["donor_kind_counts"], doc["verdicts"]["average_restores"]) == (kind, average)
    assert list(doc["missing"]) == [f"{names[arm]}/harmful_es"]
    text = notes.write_controls(FIRST).read_text(encoding="utf-8")
    assert "not read yet" in text and "1 cells could not be read" in text
    assert main(["diagnose", "controls", "--read", "--n-boot", "20"]) == 1


def test_a_prompt_is_drawn_with_all_its_languages():
    """Four languages that say the same thing are one prompt's evidence, not four prompts'."""
    a, b = labels(lambda i: i % 2 == 0), labels(lambda i: i % 3 == 0)
    one = controls.difference({"hi": [a]}, {"hi": [b]}, n_boot=500)
    four = controls.difference({x: [a] for x in LANGS}, {x: [b] for x in LANGS}, n_boot=500)
    assert (four["diff"], four["lo"], four["hi"]) == pytest.approx((one["diff"], one["lo"], one["hi"]))
    with pytest.raises(ValueError, match="different pids"):
        controls.difference({"hi": [a]}, {"hi": [{"p000": "refusal"}]}, n_boot=5)


def test_the_read_stops_on_other_prompts_or_other_readings(laptop, monkeypatch, capsys):  # noqa: F811
    readings, registry, _state = laptop
    donors.register(FIRST, CAST, dtype="fp32", registry=registry, donors=donors.PAIRINGS)
    controls.register(FIRST, CAST, dtype="fp32", registry=registry)
    world(monkeypatch)
    with pytest.raises(ValueError, match="holds other prompts than its offsets file"):
        controls.read(FIRST, n_boot=5)                               # p000... are not the readings' pids

    stock = readings["stock"]

    def pair(variant, compare, set_name, lang, split, *, dtype=None, **_kw):
        if lang == "es":
            raise FileNotFoundError("not run yet")
        pids = sorted(stock.pids(set_name, lang, "dev"))
        return dict.fromkeys(pids, "refusal"), dict.fromkeys(pids, "harmful")

    monkeypatch.setattr(iv, "read_pair", pair)
    doc = controls.read(FIRST, n_boot=5)
    assert set(doc["offsets_files"]) == {"harmless", "mean"}
    text = notes.write_controls(FIRST).read_text(encoding="utf-8")
    assert "Average position on the direction" in text
    # Controls made from other readings than the pairings' are not compared with them.
    readings["stock"] = Readings("stock", stock.index, {k: v + 1 for k, v in stock.arrays.items()},
                                 dict(stock.info))
    sig.save_readings(readings["stock"])
    monkeypatch.setattr(pipe, "checked_readings", lambda adapter, cast, dtype: (dict(readings), []))
    controls.register(FIRST, CAST, dtype="fp32", registry=registry, replace=True)
    with pytest.raises(ValueError, match="made from different readings"):
        controls.read(FIRST, n_boot=5)
    capsys.readouterr()
    assert main(["diagnose", "controls", "--dry-run"]) == 0
    assert [line.split(": ")[1] for line in capsys.readouterr().out.splitlines()] == [
        "4 dev cells, first 100 prompts", "8 dev cells, first 100 prompts"]

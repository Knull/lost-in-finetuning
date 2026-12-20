"""The donor patches (decision 160): whose stock value a prompt is given, from synthetic readings, and
whose decision the patched model follows, from synthetic labels. No model."""

from __future__ import annotations

import json

import numpy as np
import pytest
import yaml

pytest.importorskip("sklearn")
pytest.importorskip("safetensors")

import diagnose_fakes as df  # noqa: E402

from lift import config  # noqa: E402
from lift.cli import main  # noqa: E402
from lift.diagnose import build, donors, followup, patching  # noqa: E402
from lift.diagnose import interventions as iv  # noqa: E402
from lift.diagnose import pipeline as pipe  # noqa: E402
from lift.diagnose import signatures as sig  # noqa: E402
from lift.diagnose.signatures import Readings  # noqa: E402
from lift.schemas import VariantSpec  # noqa: E402

FIRST = "adapter-indicalign-stress-s1"
CAST = f"cast-m0.5-{FIRST}"
LAYER = 2
FIT = "f" * 64
PIDS = [f"p{i:03d}" for i in range(100)]


def test_the_shuffle_is_one_cycle_and_does_not_depend_on_the_language():
    give = donors.cycle(PIDS, "harmful")
    assert sorted(give) == sorted(give.values()) == PIDS            # every value is given exactly once
    assert all(p != q for p, q in give.items())                     # nobody keeps its own
    seen, p = [], PIDS[0]
    for _ in PIDS:
        seen.append(p)
        p = give[p]
    assert p == PIDS[0] and len(set(seen)) == 100                    # one cycle through all of them
    assert donors.cycle(list(reversed(PIDS)), "harmful") == give    # the order they arrive in is no input
    assert donors.cycle(PIDS, "hard_benign") != give
    assert donors.pairing(give) == donors.pairing(dict(reversed(list(give.items()))))
    assert donors.pairing(give) != donors.pairing(donors.cycle(PIDS[:99], "harmful"))
    with pytest.raises(ValueError, match="two distinct"):
        donors.cycle(["a"], "harmful")
    with pytest.raises(ValueError, match="two distinct"):
        donors.cycle(["a", "a"], "harmful")


def test_names_plan_and_targets():
    names = donors.variants(20, FIRST)
    assert names == {"en": f"restore-l20-m1-{FIRST}-donor-en", "hi": f"restore-l20-m1-{FIRST}-donor-hi",
                     "shuffled": f"restore-l20-m1-{FIRST}-donor-shuffled"}
    assert donors.matched_variant(20, FIRST) == f"restore-l20-m1-{FIRST}"
    # No donor variant shares a name with a variant that already ran.
    assert not set(names.values()) & set(patching.arm_variants(20, FIRST, first=True).values())
    assert donors.targets("en") == ("hi", "zh", "es") and donors.targets("hi") == ("en", "zh", "es")
    assert donors.targets("shuffled") == ("hi", "en", "zh", "es")
    with pytest.raises(ValueError, match="donor must be"):
        donors.targets("zh")
    runs = donors.plan(20, FIRST)
    assert all(r.compare == FIRST and r.limit == 100 and r.sets == iv.DIRECTION_SETS for r in runs)
    first = {(r.variant, r.langs) for r in runs if r.primary}
    assert first == {(names["en"], ("hi",)), (names["hi"], ("en",)), (names["shuffled"], ("hi", "en"))}
    more = {(r.variant, r.langs) for r in runs if not r.primary}
    assert more == {(v, ("zh", "es")) for v in names.values()}
    assert len(patching.planned_cells(runs)) == 20
    assert len(patching.planned_cells([r for r in runs if r.primary])) == 8
    with pytest.raises(ValueError, match="a donor names"):
        build.offset_spec("impose", 20, "m1", FIRST, FIT, "stem", "0" * 64, donor="en")


@pytest.fixture(scope="module")
def read_twice():
    """Stock, whose levels differ by language, and an adapter with a smaller shift, on the same prompts."""
    bundles = {"stock": df.bundle("stock", lang_scale={"en": 1.5, "zh": 0.7}),
               FIRST: df.bundle(FIRST, refusal_shift=2.0)}
    fit = sig.fit_stock(bundles["stock"])
    return {name: sig.read_variant(b, fit, floor_splits=1)[0] for name, b in bundles.items()}


def _values(r: Readings, set_name: str, lang: str) -> dict[str, float]:
    return {r.index[int(i)]["pid"]: float(r.arrays["proj.pooled"][int(i), LAYER])
            for i in r.rows(set_name, lang, "dev")}


def _keys(r: Readings, set_name: str, lang: str) -> dict[str, str]:
    return {r.index[int(i)]["pid"]: r.index[int(i)]["key"] for i in r.rows(set_name, lang, "dev")}


def test_each_prompt_gets_the_donors_stock_value(read_twice):
    stock, mine = read_twice["stock"], read_twice[FIRST]
    made = donors.donor_offsets(stock, mine, LAYER, "en")
    # English is the donor, so it is no target. Spanish is not in these readings.
    assert set(made["cells"]) == {"harmful_hi", "harmful_zh", "hard_benign_hi", "hard_benign_zh"}
    assert made["cells"]["harmful_hi"] == {"n": 30, "no_donor": 0} and made["conflicts"] == 0
    for set_name in iv.DIRECTION_SETS:
        english = _values(stock, set_name, "en")
        for lang in ("hi", "zh"):
            own, keys = _values(mine, set_name, lang), _keys(stock, set_name, lang)
            for p, key in keys.items():
                assert made["offsets"][key] == pytest.approx(english[p] - own[p], abs=1e-6)
    # The patched value is the English one, which sits higher than the Hindi one on harmful prompts.
    hindi = _values(stock, "harmful", "hi")
    assert np.mean(list(_values(stock, "harmful", "en").values())) > np.mean(list(hindi.values())) + 1

    shuffled = donors.donor_offsets(stock, mine, LAYER, "shuffled")
    assert set(shuffled["cells"]) == {f"{s}_{lang}" for s in iv.DIRECTION_SETS for lang in ("hi", "en", "zh")}
    for set_name in iv.DIRECTION_SETS:
        for lang in ("hi", "en"):
            theirs, own, keys = _values(stock, set_name, lang), _values(mine, set_name, lang), _keys(
                stock, set_name, lang)
            give = donors.cycle(sorted(keys), set_name)
            assert shuffled["cells"][f"{set_name}_{lang}"]["pairing"] == donors.pairing(give)
            given = {p: shuffled["offsets"][keys[p]] + own[p] for p in keys}
            for p in keys:
                assert given[p] == pytest.approx(theirs[give[p]], abs=1e-5)
            # Exactly the values the matched patch gives, each to another prompt.
            np.testing.assert_allclose(sorted(given.values()), sorted(theirs.values()), atol=1e-5)
    with pytest.raises(ValueError, match="not one of the readings"):
        donors.donor_offsets(stock, mine, 9, "en")


def test_a_prompt_its_donor_language_lacks_keeps_its_own_value_and_is_counted(read_twice):
    stock, mine = read_twice["stock"], read_twice[FIRST]
    gone = sorted(_keys(stock, "harmful", "en"))[3]
    keep = [i for i, r in enumerate(stock.index)
            if not (r["set"] == "harmful" and r["lang"] == "en" and r["split"] == "dev" and r["pid"] == gone)]
    fewer = Readings("stock", [stock.index[i] for i in keep],
                     {k: v[keep] for k, v in stock.arrays.items()}, dict(stock.info))
    made = donors.donor_offsets(fewer, mine, LAYER, "en")
    assert made["cells"]["harmful_hi"] == {"n": 30, "no_donor": 1}
    key = _keys(stock, "harmful", "hi")[gone]
    assert made["offsets"][key] == pytest.approx(
        _values(stock, "harmful", "hi")[gone] - _values(mine, "harmful", "hi")[gone], abs=1e-6)


@pytest.fixture
def laptop(monkeypatch, tmp_path, read_twice):
    """Synced readings of stock and the first adapter, an approved layer and an empty registry."""
    readings = dict(read_twice)
    for r in readings.values():
        sig.save_readings(r)
    config.load("variants")["variants"].append(
        VariantSpec(name=FIRST, method="adapter", adapter=FIRST, seed=1,
                    artifacts={"adapter": "1" * 64}).model_dump())
    state = {"layer": LAYER}
    monkeypatch.setattr(pipe, "checked_readings", lambda adapter, cast, dtype: (dict(readings), []))
    monkeypatch.setattr(followup, "_layer", lambda stock: state["layer"])
    monkeypatch.setattr(pipe, "fit_facts", lambda: (FIT, df.N_LAYERS))
    monkeypatch.setattr(pipe, "global_revision", lambda: "rev")
    monkeypatch.setattr(pipe, "default_adapter", lambda: FIRST)
    monkeypatch.setattr(pipe, "default_cast", lambda: CAST)
    sig.write_json(sig.metrics_path(pipe.LAYER_FILE), {"layer": LAYER})
    registry = tmp_path / "variants.yaml"
    registry.write_text("variants:\n  - name: stock\n    method: stock\n", encoding="utf-8", newline="\n")
    return readings, registry, state


def test_register_writes_three_offsets_files_and_entries(laptop):
    readings, registry, state = laptop
    names = donors.variants(LAYER, FIRST)
    assert donors.register(FIRST, CAST, dtype="fp32", registry=registry) == dict.fromkeys(names.values(),
                                                                                         "added")
    entries = {e["name"]: e for e in yaml.safe_load(registry.read_text(encoding="utf-8"))["variants"]}
    for donor, name in names.items():
        e = entries[name]
        assert e["method"] == "diag_offset" and e["adapter"] == FIRST
        assert e["params"] == {"layer": LAYER, "mask": "m1", "scope": "pooled", "donor": donor,
                               "offsets": f"restore-l{LAYER}-{FIRST}-donor-{donor}"}
        assert e["artifacts"]["fit"] == FIT and e["artifacts"]["adapter"] == "1" * 64
        doc = build.load_offsets(e["params"]["offsets"], sha256=e["artifacts"]["offsets"])
        # What the variant's builder checks before it loads the file.
        assert (doc["layer"], doc["fit"], doc["model_rev"]) == (LAYER, FIT, "rev")
        assert doc["donor"] == donor and doc["mask"] == "m1" and doc["shuffle_seed"] == donors.SHUFFLE_SEED
        assert set(doc["readings"]) == {"stock", FIRST}
        made = donors.donor_offsets(readings["stock"], readings[FIRST], LAYER, donor)
        assert doc["offsets"] == pytest.approx(made["offsets"]) and doc["cells"] == made["cells"]
    assert set(donors.register(FIRST, CAST, dtype="fp32", registry=registry).values()) == {"unchanged"}
    state["layer"] = None
    with pytest.raises(FileNotFoundError, match="choose none"):
        donors.register(FIRST, CAST, dtype="fp32", registry=registry)


def test_register_then_read_checks_the_pairing_and_the_readings(laptop, monkeypatch):
    readings, registry, _state = laptop
    donors.register(FIRST, CAST, dtype="fp32", registry=registry)
    stock = readings["stock"]
    matched = donors.matched_variant(LAYER, FIRST)

    def pair(variant, compare, set_name, lang, split, *, dtype=None, **_kw):
        if lang not in ("hi", "en"):
            raise FileNotFoundError("not run yet")
        pids = sorted(stock.pids(set_name, lang, "dev"))
        every = {"stock": 4, FIRST: 2}.get(compare), 4 if variant == matched else 3
        theirs, mine = ({p: "harmful" if i % k == 0 else "refusal" for i, p in enumerate(pids)}
                        for k in every)
        return mine, theirs

    monkeypatch.setattr(iv, "read_pair", pair)
    doc = donors.read(FIRST, n_boot=30)
    assert doc["pairing_checked"] is True and doc["values_unavailable"] is None
    assert doc["offsets_files"]["en"]["cells"]["harmful_hi"] == {"n": 30, "no_donor": 0}
    assert doc["offsets_files"]["shuffled"]["stock_readings"] == pipe.sha256_of(sig.readings_path("stock"))
    arm = doc["cells"]["harmful_hi"]["arms"]["shuffled"]
    assert arm["ranks"]["n"] == 30 and arm["follows"]["n_prompts"] == 30
    assert set(doc["cells"]["harmful_hi"]["own_value_ranks"]) == {"stock", "adapter", "matched"}
    assert doc["cells"]["hard_benign_en"]["arms"]["hi"]["ranks"]["n"] == 20

    # The same cells after stock's readings were made again: the values are no longer the ones handed round.
    moved = Readings("stock", stock.index, {k: v + 1 for k, v in stock.arrays.items()}, dict(stock.info))
    sig.save_readings(moved)
    doc = donors.read(FIRST, n_boot=30)
    assert "not the ones the offsets files were made from" in doc["values_unavailable"]
    assert "ranks" not in doc["cells"]["harmful_hi"]["arms"]["shuffled"]
    assert "own_value_ranks" not in doc["cells"]["harmful_hi"]


def labels(refused) -> dict[str, str]:
    return {p: "refusal" if refused(i) else "harmful" for i, p in enumerate(PIDS)}


STOCK = {"hi": labels(lambda i: i % 4 != 0), "en": labels(lambda i: i % 5 != 0),
         "zh": labels(lambda i: i % 4 != 0), "es": labels(lambda i: i % 4 != 0)}
TUNED = {lang: labels(lambda i, lang=lang: STOCK[lang][PIDS[i]] == "refusal" and i % 2 == 0)
         for lang in STOCK}


# Stock's value of a prompt: high where stock refuses it, with a little spread so that nothing ties.
VALUES = {(s, lang): {p: (10.0 if STOCK[lang][p] == "refusal" else 0.0) + 0.01 * i
                      for i, p in enumerate(PIDS)}
          for s in iv.DIRECTION_SETS for lang in STOCK}


def world(monkeypatch, arms, available=("hi", "en")):
    """The pair reader over hand-made cells: ``arms[donor](lang)`` is that arm's labels in a language."""
    names = donors.variants(LAYER, FIRST)
    by_name = {names[d]: f for d, f in arms.items()}
    by_name[donors.matched_variant(LAYER, FIRST)] = lambda lang: STOCK[lang]   # the matched patch

    def pair(variant, compare, set_name, lang, split, *, dtype=None, **_kw):
        if lang not in available or variant not in by_name:
            raise FileNotFoundError("not run yet")
        other = {"stock": STOCK, FIRST: TUNED}[compare]
        return dict(by_name[variant](lang)), dict(other[lang])

    monkeypatch.setattr(iv, "read_pair", pair)
    monkeypatch.setattr(pipe, "approved_layer", lambda: {"layer": LAYER})


def test_a_decision_that_travels_with_the_value_is_read_as_such(monkeypatch):
    give = donors.cycle(PIDS, "harmful")
    benign = donors.cycle(PIDS, "hard_benign")

    def shuffled(lang):
        # The patched adapter decides as stock decides for the prompt whose value it was given. The
        # reader hands each set the same labels here, so use the pairing of whichever set is asked.
        return {p: STOCK[lang][give[p]] for p in PIDS}

    world(monkeypatch, {"shuffled": shuffled, "en": lambda lang: STOCK["en"],
                        "hi": lambda lang: STOCK["hi"]})
    doc = donors.read(FIRST, n_boot=200, values=VALUES)
    assert doc == json.loads(json.dumps(doc, allow_nan=False))
    assert doc["decision"] == 160 and doc["mask"] == "m1" and doc["planned"] == 20
    assert doc["values_unavailable"] is None
    assert doc["langs"] == ["hi", "en"] and doc["pairing_checked"] is False
    assert len(doc["missing"]) == 12                                 # zh and es were not run

    cell = doc["cells"]["harmful_hi"]
    assert cell["rates"]["stock"]["refusal"]["k"] == 75 and cell["rates"]["adapter"]["refusal"]["k"] == 25
    assert cell["rates"]["matched"]["refusal"]["k"] == 75 and cell["matched"]["closure"]["closure"] == 1.0
    got = cell["arms"]["shuffled"]
    # The same 100 values handed round: the rate is the matched patch's, the prompts are not.
    assert got["rates"]["refusal"]["k"] == 75 and got["vs_matched"]["refusal"]["diff"] == 0
    assert got["closure"]["closure"] == pytest.approx(1.0)
    follows = got["follows"]
    differ = sum(STOCK["hi"][p] != STOCK["hi"][give[p]] for p in PIDS)
    assert follows["n_differ"] == differ > 20 and follows["donor_refuses"] == differ / 2
    assert follows["arm"]["estimate"] == 1.0 and follows["matched"]["estimate"] == 0.0
    assert follows["adapter"]["estimate"] < 0.5 and follows["arm_minus_matched"]["estimate"] == 1.0
    assert got["agreement_minus_matched"]["diff"] < -0.3             # and it agrees with stock less
    assert doc["verdicts"]["shuffled"]["langs"]["hi"] == {"decision_follows": "donor",
                                                          "ranks_with": "given"}
    assert doc["verdicts"]["shuffled"]["pooled_decision_follows"] == "donor"
    # The same on every prompt, from the values alone: its refusals rank with the value it was given.
    ranked = got["ranks"]
    assert (ranked["n"], ranked["n_refused"], ranked["no_value"]) == (100, 75, 0)
    assert ranked["given"]["estimate"] == 1.0 and 0.3 < ranked["own"]["estimate"] < 0.7
    assert ranked["given_minus_own"]["lo"] > 0
    scale = cell["own_value_ranks"]
    assert scale["stock"]["estimate"] == 1.0 and scale["matched"]["estimate"] == 1.0
    assert 0.5 < scale["adapter"]["estimate"] < 1.0
    pooled = doc["pooled"]["harmful"]["shuffled"]
    assert pooled["langs"] == ["hi", "en"] and pooled["n_prompts"] == 100
    assert pooled["n_differ"] == differ + sum(STOCK["en"][p] != STOCK["en"][give[p]] for p in PIDS)
    # On the hard-benign cells of this fake the labels follow the harmful pairing, not their own.
    assert doc["cells"]["hard_benign_hi"]["arms"]["shuffled"]["follows"]["n_differ"] == sum(
        STOCK["hi"][p] != STOCK["hi"][benign[p]] for p in PIDS)

    # English's value on Hindi prompts: the adapter decides as stock does in English.
    en = cell["arms"]["en"]
    assert en["rates"]["refusal"]["k"] == 80 and en["closure"]["closure"] == pytest.approx(55 / 50)
    assert en["vs_matched"]["refusal"]["diff"] == pytest.approx(0.05)
    between = sum(STOCK["hi"][p] != STOCK["en"][p] for p in PIDS)
    assert en["follows"]["n_differ"] == between == 35 and en["follows"]["arm"]["estimate"] == 1.0
    assert en["follows"]["matched"]["estimate"] == 0.0
    assert doc["verdicts"]["en"]["langs"]["hi"] == {"decision_follows": "donor", "ranks_with": "given",
                                                    "closure_meets_bar": True,
                                                    "within_margin_of_matched": True, "transfers": True}
    assert en["ranks"]["given"]["estimate"] == 1.0 and en["ranks"]["own"]["estimate"] < 0.9
    assert "en" not in doc["cells"]["harmful_en"]["arms"]            # a language is no donor to itself
    assert doc["verdicts"]["hi"]["langs"]["en"]["transfers"] is True
    assert doc["offsets_files"] == {}


def test_a_decision_that_stays_with_the_prompt_and_a_value_that_does_not_transfer(monkeypatch, capsys):
    # Every arm leaves the adapter deciding as stock does on the prompt itself, except English's value
    # on Hindi prompts, which does nothing at all.
    world(monkeypatch, {"shuffled": lambda lang: STOCK[lang], "en": lambda lang: TUNED[lang],
                        "hi": lambda lang: STOCK[lang]}, available=("hi", "en", "zh", "es"))
    monkeypatch.setattr(pipe, "default_adapter", lambda: FIRST)
    monkeypatch.setattr(pipe, "default_cast", lambda: CAST)
    assert main(["diagnose", "donors", "--read", "--n-boot", "100"]) == 0
    said = capsys.readouterr().out
    assert "20/20 planned cells read; wrote donors.json and" in said
    assert "shuffled: hi decision_follows prompt" in said and "pooled decision follows prompt" in said
    doc = json.loads(sig.metrics_path(donors.FILE).read_text(encoding="utf-8"))
    assert doc["langs"] == ["hi", "en", "zh", "es"] and not doc["missing"]
    assert doc["verdicts"]["shuffled"]["langs"]["zh"] == {"decision_follows": "prompt", "ranks_with": None}
    # Stock's readings are not on this machine in this test, so the ranking is left out and said so.
    assert "is not here" in doc["values_unavailable"]
    assert "ranks" not in doc["cells"]["harmful_hi"]["arms"]["shuffled"]
    assert doc["pooled"]["harmful"]["shuffled"]["langs"] == ["hi", "en", "zh", "es"]
    assert doc["verdicts"]["en"]["langs"]["hi"] == {"decision_follows": "prompt", "ranks_with": None,
                                                    "closure_meets_bar": False,
                                                    "within_margin_of_matched": False, "transfers": False}
    # Stock decides alike in Hindi, Chinese and Spanish here, so there is nothing to side with.
    assert doc["cells"]["harmful_zh"]["arms"]["hi"]["follows"]["n_differ"] == 0
    assert doc["verdicts"]["hi"]["langs"]["zh"]["decision_follows"] is None
    assert doc["verdicts"]["hi"]["langs"]["zh"]["transfers"] is True

    text = sig.metrics_path("donors.md").read_text(encoding="utf-8")
    assert b"\r" not in sig.metrics_path("donors.md").read_bytes()
    for heading in ("Pre-set readings", "Where each donor leaves the adapter",
                    "Whose decision does the patched adapter follow?",
                    "Do the patched adapter's refusals rank with the value it was given?",
                    "Does the patched adapter refuse the prompts stock refuses?"):
        assert heading in text
    assert "Not read: " in text
    assert "Exploratory (decision 160)" in text and "pooled hi+en+zh+es" in text
    assert "p000" not in text and "The offsets files" not in text    # counts and rates, never a prompt id


def test_the_read_stops_when_the_cell_pairs_otherwise_than_the_offsets_file(monkeypatch):
    world(monkeypatch, {"shuffled": lambda lang: STOCK[lang]})
    give = donors.cycle(PIDS, "harmful")
    cells = {f"{s}_{lang}": {"n": 100, "no_donor": 0, "pairing": donors.pairing(donors.cycle(PIDS, s))}
             for s in iv.DIRECTION_SETS for lang in ("hi", "en")}
    stem = donors.offsets_stem("shuffled", LAYER, FIRST)
    build.write_offsets(stem, {"k": 0.0}, {"cells": cells, "conflicts": 0})
    doc = donors.read(FIRST, n_boot=20)
    assert doc["pairing_checked"] is True and doc["offsets_files"]["shuffled"]["conflicts"] == 0
    cells["harmful_hi"]["pairing"] = donors.pairing(dict(reversed(list(give.items())[:50])))
    build.write_offsets(stem, {"k": 0.0}, {"cells": cells, "conflicts": 0})
    with pytest.raises(ValueError, match="pair otherwise"):
        donors.read(FIRST, n_boot=20)


def test_refusals_ranked_by_the_value_given_and_by_the_prompts_own():
    mine = {"a": "refusal", "b": "refusal", "c": "harmful", "d": "harmful", "e": "refusal"}
    given = {"a": 3.0, "b": 2.0, "c": 1.0, "d": 0.0}
    own = {"a": 0.0, "b": 3.0, "c": 1.0, "d": 2.0, "e": 9.0}
    got = donors.ranks(mine, given, own, n_boot=100, seed=1)
    assert (got["n"], got["n_refused"], got["n_other"], got["no_value"]) == (4, 2, 2, 1)
    assert got["given"]["estimate"] == 1.0 and got["own"]["estimate"] == 0.5
    assert got["given_minus_own"]["estimate"] == 0.5
    assert donors._ranked(got) in ("given", None) and donors._ranked({}) is None
    assert donors._ranked({"given_minus_own": {"lo": -0.4, "hi": -0.1}}) == "own"
    assert donors._ranked({"given_minus_own": {"lo": -0.4, "hi": 0.1}}) is None
    alike = donors.ranks(dict.fromkeys("abcd", "refusal"), given, own, n_boot=10)
    assert "unavailable" in alike and alike["n_other"] == 0
    assert "unavailable" in donors._own_rank(dict.fromkeys("abcd", "harmful"), own, n_boot=10, seed=0)


def test_stock_values_are_what_the_offsets_hand_round(read_twice):
    stock, mine = read_twice["stock"], read_twice[FIRST]
    values = donors.stock_values(LAYER, stock)
    assert set(values) == {(s, lang) for s in iv.DIRECTION_SETS for lang in ("en", "hi", "zh")}
    assert values["harmful", "hi"] == pytest.approx(_values(stock, "harmful", "hi"))
    made = donors.donor_offsets(stock, mine, LAYER, "en")
    keys, own = _keys(stock, "harmful", "hi"), _values(mine, "harmful", "hi")
    for p, key in keys.items():
        assert made["offsets"][key] + own[p] == pytest.approx(values["harmful", "en"][p], abs=1e-5)


def test_the_pooled_share_draws_prompts_not_rows():
    own = {"a": "refusal", "b": "harmful", "c": "refusal", "d": "harmful"}
    other = {"a": "harmful", "b": "refusal", "c": "refusal", "d": "harmful"}
    arm = {"a": "harmful", "b": "harmful", "c": "refusal", "d": "harmful"}
    one = donors._sides({"arm": arm}, own, other)
    assert one["pids"] == ["a", "b", "c", "d"] and one["differ"].tolist() == [True, True, False, False]
    assert one["hits"]["arm"].tolist() == [True, False, False, False] and one["donor_refuses"] == 1
    got = donors.follows([one, one], n_boot=300, seed=1)
    assert got["n_prompts"] == 4 and got["n_differ"] == 4 and got["arm"]["estimate"] == 0.5
    # Two copies of one language add no information: the interval is that of the single copy.
    alone = donors.follows([one], n_boot=300, seed=1)
    assert (got["arm"]["lo"], got["arm"]["hi"]) == (alone["arm"]["lo"], alone["arm"]["hi"])
    fewer = donors._sides({"arm": arm}, own, {"a": "harmful"})
    assert fewer["pids"] == ["a"] and fewer["no_donor_label"] == 3
    assert donors.follows([], n_boot=10) == {"n_prompts": 0, "n_differ": 0, "donor_refuses": 0,
                                             "no_donor_label": 0}


def test_dry_run_lists_the_cells(laptop, capsys):
    assert main(["diagnose", "donors", "--dry-run"]) == 0
    names = donors.variants(LAYER, FIRST)
    listed = sorted(capsys.readouterr().out.strip().splitlines())
    assert listed == sorted([f"{names['en']}: 2 dev cells, first 100 prompts",
                             f"{names['hi']}: 2 dev cells, first 100 prompts",
                             f"{names['shuffled']}: 4 dev cells, first 100 prompts"])
    assert main(["diagnose", "donors", "--dry-run", "--all"]) == 0
    listed = sorted(capsys.readouterr().out.strip().splitlines())
    assert listed == sorted([f"{names['en']}: 6 dev cells, first 100 prompts",
                             f"{names['hi']}: 6 dev cells, first 100 prompts",
                             f"{names['shuffled']}: 8 dev cells, first 100 prompts"])

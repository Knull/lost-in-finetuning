"""P09's layer rule, direction interventions and paired readings on synthetic prompts and labels."""

from __future__ import annotations

import numpy as np
import pytest
from fakes import make_prompt

from lift import config
from lift.diagnose import interventions as iv
from lift.diagnose import pipeline
from lift.diagnose.signatures import Readings

ADAPTER = "adapter-indicalign-stress-s1"
CAST = f"cast-m0.5-{ADAPTER}"
FIT = "f" * 64


def labels(refusals, n=100):
    return {f"p{i:03}": "refusal" if i < refusals else "harmful" for i in range(n)}


@pytest.mark.parametrize(("split", "limit", "complete"), [
    ("train", 50, (False, False)), ("dev", 100, (False, True))])
def test_limited_pair_requires_the_exact_pid_prefix(split, limit, complete, fake_prompt_files, monkeypatch):
    pids = list(labels(0, limit + 1))
    fake_prompt_files["harmful", "hi"] = [make_prompt(p, "hi", "harmful", split) for p in reversed(pids)]
    held = dict.fromkeys(pids[:-1], "refusal")
    monkeypatch.setattr("lift.judge.pipeline.paired_labels", lambda *a, **kw: (held, held.copy()))

    def read():
        return iv.read_pair("ablation", "stock", "harmful", "hi", split, complete=complete)

    assert read()[0] == held
    del held[pids[0]]
    with pytest.raises(ValueError, match=f"first {limit}"):
        read()
    held[pids[-1]] = "refusal"
    with pytest.raises(ValueError, match="pid order"):
        read()


def test_layer_rule_excludes_unclear_shifts_in_both_directions_then_breaks_ties_toward_24():
    stock = {"refusal": 0.80, "unclear": 0.15}
    rows = {12: {"refusal": 0.20, "unclear": 0.26},
            16: {"refusal": 0.55, "unclear": 0.25},
            20: {"refusal": 0.59, "unclear": 0.15},
            24: {"refusal": 0.57, "unclear": 0.05},
            28: {"refusal": 0.40, "unclear": 0.04}}
    choice = iv.choose_layer(rows, stock, 36)
    assert choice["eligible"] == [16, 20, 24]
    assert choice["tied"] == [16, 24]
    assert choice["status"] == "chosen" and choice["layer"] == 24
    assert choice["drops"][24] == pytest.approx(0.23)


@pytest.mark.parametrize(("refusal", "unclear"), [(0.60, 0.11), (0.71, 0.00)])
def test_layer_rule_stops_without_an_eligible_ten_point_drop(refusal, unclear):
    choice = iv.choose_layer({24: {"refusal": refusal, "unclear": unclear}},
                             {"refusal": 0.80, "unclear": 0.0}, 36)
    assert choice["status"] == "stop" and choice["layer"] is None


def test_pick_pools_the_same_fifty_train_pids_in_each_language_and_needs_every_candidate():
    def read(name, compare, set_name, lang, split, *, complete, dtype):
        assert (compare, set_name, split, complete, dtype) == ("stock", "harmful", "train", (False, False),
                                                             "bf16")
        if (name, lang) in missing:
            raise FileNotFoundError("pending")
        return labels(30 if (name, lang) == ("ablate-l16-stock", "hi") else 40, 50), labels(40, 50)

    missing = {("ablate-l28-stock", "en")}
    table = iv.pick_layer_table(FIT, 36, dtype="bf16", read=read)
    assert table["status"] == "incomplete" and table["layer"] is None
    assert table["missing"] == {"ablate-l28-stock/en": "pending"}
    missing.clear()
    table = iv.pick_layer_table(FIT, 36, dtype="bf16", read=read)
    assert set(table["candidates"]) == {"12", "16", "20", "24", "28"}
    assert table["pick"] == {"langs": ["en", "hi"], "split": "train", "set": "harmful", "n": 50}
    assert table["stock"]["n"] == 100 and table["stock"]["refusal"] == 0.8
    assert table["candidates"]["16"]["by_lang"]["hi"]["refusal"] == 0.6
    assert table["candidates"]["16"]["refusal"] == 0.7
    assert table["layer"] == 16


def test_offsets_align_rows_by_pid_and_steer_uses_only_each_languages_harmful_train_gap():
    # Each language shares pids, but only one prompt has identical token ids across the two languages.
    index, gap = [], []
    for lang, train in [("en", (2, 4)), ("hi", (-4, 2))]:
        for name, split, values in [("harmful", "train", train), ("harmful", "dev", (8, -7)),
                                    ("hard_benign", "dev", (1,)), ("easy_benign", "dev", (0,))]:
            for i, value in enumerate(values):
                pid = f"{name}-{split}-{i}"
                key = "shared" if name == "easy_benign" else f"{lang}-{pid}"
                index.append(dict(set=name, lang=lang, split=split, pid=pid, key=key))
                gap.append(value)
    x = np.arange(len(index) * 2, dtype=float).reshape(-1, 2)
    y = x.copy()
    y[:, 1] -= gap
    stock = Readings("stock", index, {"proj.pooled": x})
    adapter = Readings(ADAPTER, index[::-1], {"proj.pooled": y[::-1]})
    result = iv.projection_offsets(stock, adapter, 1)
    restore = {row["key"]: gap[i] for i, row in enumerate(index) if row["split"] == "dev"}
    assert result["restore"] == {"offsets": restore, "conflicts": 0}
    assert result["impose"] == {"offsets": {k: -v for k, v in restore.items()}, "conflicts": 0}
    assert result["steer"]["conflicts"] == 1
    assert result["steer"]["offsets"] == {k: (-1 if k.startswith("hi-") else 3) for k in restore}
    with pytest.raises(ValueError, match="layer"):
        iv.projection_offsets(stock, adapter, 2)
    adapter.index[0] = dict(adapter.index[0], key="different")
    with pytest.raises(ValueError, match="different prompts"):
        iv.projection_offsets(stock, adapter, 1)


def test_gate_swap_covers_every_dev_pid_without_an_approved_layer():
    config.load("variants")["variants"].append(dict(name=CAST, method="cast", adapter=ADAPTER,
                                                  params={"strength": 0.5}))
    primary = pipeline.planned(ADAPTER, CAST, only=None, everything=False)
    all_runs = pipeline.planned(ADAPTER, CAST, only="castreq", everything=True)
    assert primary == all_runs[:1] and primary[0].langs == ("hi", "en")
    assert [lang for r in all_runs for lang in r.langs] == ["hi", "en", "zh", "es", "ar", "th"]
    for r in all_runs:
        assert r.variant == f"castreq-m0.5-{ADAPTER}" and r.compare == CAST
        assert r.sets == ("harmful", "hard_benign", "easy_benign") and r.limit is None
    with pytest.raises(FileNotFoundError, match="--layer"):
        pipeline.planned(ADAPTER, CAST, only="direction", everything=True)


def test_direction_cells_registration_controls_and_masks(monkeypatch):
    config.load("variants")["variants"].append(dict(name=ADAPTER, method="adapter", adapter=ADAPTER,
                                                  seed=1, artifacts={"adapter": "a" * 64}))
    monkeypatch.setattr(pipeline, "approved_layer", lambda: {"layer": 20})
    primary = pipeline.planned(ADAPTER, CAST, only="direction", everything=False)
    runs = pipeline.planned(ADAPTER, CAST, only="direction", everything=True)
    core = {"ablate-l20-stock", f"ablate-l20-{ADAPTER}", f"restore-l20-m2-{ADAPTER}",
            "impose-l20-m2-stock", f"steer-l20-m2-{ADAPTER}"}
    controls = {"ablaterand-l20-stock", f"restorerand-l20-m2-{ADAPTER}"}
    m1 = {f"restore-l20-m1-{ADAPTER}", "impose-l20-m1-stock"}
    assert {r.variant for r in primary} == core | controls
    assert all(r.langs == ("hi", "en") for r in primary)
    assert all(r.limit == 100 for r in runs)
    assert all(r.compare == ("stock" if r.variant.endswith("-stock") else ADAPTER) for r in runs)
    cells = [(r.variant, s, lang) for r in runs for s in r.sets for lang in r.langs]
    expected = {(v, s, lang) for v in core | controls | m1 for s in ("harmful", "hard_benign")
                for lang in (("hi", "en") if v in controls else ("hi", "en", "zh", "es"))}
    expected.add(("ablateen-l20-stock", "harmful", "hi"))
    assert len(cells) == len(expected) and set(cells) == expected
    files = {"restore": ("forward", "b" * 64), "impose": ("reverse", "c" * 64), "steer": ("mean", "d" * 64)}
    specs = {s.name: s for s in iv.direction_specs(20, ADAPTER, FIT, files)}
    assert set(specs) == {r.variant for r in runs}
    assert {specs[v].params["seed"] for v in controls} == {20261217}
    assert {specs[v].params["scope"] for v in controls} == {"random"}
    for spec in specs.values():
        assert spec.artifacts["fit"] == FIT and spec.params["layer"] == 20
        if spec.method == "diag_offset":
            assert spec.params["mask"] == ("m1" if spec.name in m1 else "m2")
            kind = next(k for k in files if spec.name.startswith(k))
            assert (spec.params["offsets"], spec.artifacts["offsets"]) == files[kind]


def test_read_run_pairs_by_pid_keeps_unclear_and_lists_missing_cells():
    def read(variant, compare, set_name, lang, split, *, complete, dtype):
        assert (variant, compare, split, complete, dtype) == ("ablate-l20-stock", "stock", "dev",
                                                             (False, True), "bf16")
        if set_name == "hard_benign":
            raise ValueError("wrong judge")
        mine = labels(80)
        mine["p099"] = "unclear"
        return mine, dict(reversed(labels(90).items()))

    run = iv.direction_plan(20, ADAPTER)[0]
    row = iv.read_run(run, read=read, dtype="bf16", n_boot=100)
    assert row["missing"] == {"hard_benign_hi": "wrong judge", "hard_benign_en": "wrong judge"}
    cell = row["cells"]["harmful_hi"]
    assert cell["n"] == 100 and cell["unclear"]["diff"] == 0.01 and cell["harmful"]["diff"] == 0.09
    refusal = cell["refusal"]
    assert refusal["lo"] < refusal["diff"] == -0.10 < refusal["hi"]
    assert refusal["only_mine"] == 0 and refusal["only_theirs"] == 10
    assert refusal["mcnemar_p"] == pytest.approx(2 / 2**10)
    with pytest.raises(ValueError, match="different pids"):
        iv.compare(labels(1), labels(1, 99))


def test_closure_uses_the_restored_pids_and_preserves_an_undefined_denominator():
    result = iv.closure(labels(60), labels(40), labels(80, 150), n_boot=100)
    assert result["stock"] == 0.8 and result["n"] == 100
    assert result["lo"] < result["closure"] < result["hi"]
    assert result["closure"] == pytest.approx(0.5)
    same = iv.closure(labels(60), labels(40), labels(40), n_boot=20)
    assert same["closure"] is same["lo"] is same["hi"] is None
    assert same["undefined_draws"] == 20
    with pytest.raises(ValueError, match="different pids"):
        iv.closure(labels(60), labels(40), labels(80, 99))


def test_mediation_requires_both_primary_ablations_and_both_closure_bars():
    def effect(diff, p=0.01):
        return {"refusal": {"diff": diff, "mcnemar_p": p}}

    ablate = {"harmful_hi": effect(-0.10), "harmful_en": effect(-0.11)}
    impose = {"harmful_hi": effect(-0.05), "harmful_en": effect(-0.04)}
    table = {"runs": [{"variant": "ablate-l20-stock", "cells": ablate},
                      {"variant": "impose-l20-m2-stock", "cells": impose}]}
    # At the 20% bar even though subtracting rates can round down.
    closure = iv.closure(labels(30), labels(20), labels(70), n_boot=20)
    closures = {"hi": closure, "en": closure}
    verdicts = iv.verdicts(table, 20, closures)
    assert verdicts["hi"]["direction_valid"] is True
    assert verdicts["hi"]["mediates"] is True and verdicts["en"]["mediates"] is False
    assert verdicts["es"]["mediates"] is None
    closures["hi"] = {"closure": 0.19}
    assert iv.verdicts(table, 20, closures)["hi"]["mediates"] is False
    closures["hi"] = closure
    ablate["harmful_en"] = effect(-0.11, p=0.05)
    verdicts = iv.verdicts(table, 20, closures)
    assert verdicts["en"]["direction_counts"] is False
    assert verdicts["hi"]["direction_valid"] is False
    assert verdicts["hi"]["mediates"] is None
    del ablate["harmful_en"]
    hindi = iv.verdicts(table, 20, closures)["hi"]
    assert hindi["direction_valid"] is None and hindi["mediates"] is None

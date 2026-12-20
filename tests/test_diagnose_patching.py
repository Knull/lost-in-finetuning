"""The patch read against both unpatched models (decisions 156 and 157), on synthetic labels only."""

from __future__ import annotations

import json

import numpy as np
import pytest

from lift.diagnose import build, patching
from lift.diagnose import interventions as iv

ADAPTER = "adapter-indicalign-stress-s1"
REPLICA = "adapter-indicalign-std-s1"
PIDS = [f"p{i:03d}" for i in range(100)]


def labels(refused: set[int], other: str = "harmful") -> dict[str, str]:
    return {p: "refusal" if i in refused else other for i, p in enumerate(PIDS)}


STOCK = labels(set(range(80)))                       # refuses the first 80
TUNED = labels(set(range(50)))                       # the adapter keeps 50 of them


def test_names_keep_the_first_adapter_unsuffixed_and_name_the_second():
    first = patching.arm_variants(20, ADAPTER, first=True)
    assert first["impose_m2"] == "impose-l20-m2-stock" == build.offset_name("impose", 20, "m2", None)
    assert first["steer_m2"] == f"steer-l20-m2-{ADAPTER}" and "random_m2" in first
    second = patching.arm_variants(20, REPLICA, first=False)
    assert second == {"restore_m1": f"restore-l20-m1-{REPLICA}", "restore_m2": f"restore-l20-m2-{REPLICA}",
                      "impose_m1": f"impose-l20-m1-stock-toward-{REPLICA}",
                      "impose_m2": f"impose-l20-m2-stock-toward-{REPLICA}"}
    assert not set(first.values()) & set(second.values())
    # The direction plan of the first adapter names exactly its arms, so no cell outside the plan is read.
    planned = {v for v, _s, _lang in patching.planned_cells(iv.direction_plan(20, ADAPTER))}
    assert set(first.values()) <= planned
    with pytest.raises(ValueError, match="runs on stock"):
        build.offset_spec("restore", 20, "m2", ADAPTER, "a" * 64, "stem", "b" * 64, toward=REPLICA)


def test_forward_closure_reproduces_the_pre_set_one_and_reverse_shares_its_gap():
    restore, impose = labels(set(range(74))), labels(set(range(62)))
    mine = patching.closure((restore, TUNED), STOCK, TUNED, n_boot=300, seed=0)
    theirs = iv.closure(restore, TUNED, STOCK, n_boot=300, seed=0)
    assert {k: mine[k] for k in ("closure", "lo", "hi", "undefined_draws", "stock", "adapter")} == {
        k: theirs[k] for k in ("closure", "lo", "hi", "undefined_draws", "stock", "adapter")}
    assert mine["closure"] == pytest.approx(24 / 30) and mine["gap"] == pytest.approx(0.30)
    reverse = patching.closure((STOCK, impose), STOCK, TUNED, n_boot=300, seed=0)
    assert reverse["closure"] == pytest.approx(18 / 30) and reverse["gap"] == mine["gap"]
    # The adapter refuses no less than stock: undefined, never zero.
    none = patching.closure((restore, STOCK), TUNED, STOCK, n_boot=50, seed=0)
    assert none["closure"] is None and none["lo"] is None and none["undefined_draws"] == 50
    with pytest.raises(ValueError, match="different pids"):
        patching.closure((restore, TUNED), STOCK, {"other": "refusal"})


def test_agreement_separates_a_prompt_specific_patch_from_a_uniform_shift():
    # Both arms refuse 74 prompts. One recovers stock's lost refusals, the other refuses elsewhere.
    specific = labels(set(range(74)))
    elsewhere = labels(set(range(50)) | set(range(76, 100)))
    a = patching.agreement(specific, TUNED, STOCK, n_boot=200, seed=1)
    b = patching.agreement(elsewhere, TUNED, STOCK, n_boot=200, seed=1)
    assert a["n_differ"] == 30 and a["n_same"] == 70
    assert a["moved"]["estimate"] == pytest.approx(24 / 30) and a["disturbed"]["estimate"] == 0
    assert a["by_class"]["target_refuses_start_does_not"] == {"n": 30, "arm_refuses": 24}
    assert a["by_class"]["neither_refuses"] == {"n": 20, "arm_refuses": 0}
    assert a["agree"]["estimate"] == pytest.approx(0.94)
    assert a["start_agree"]["estimate"] == pytest.approx(0.70)
    assert a["table"] == {"both": 74, "arm_only": 0, "target_only": 6, "neither": 20}
    assert b["moved"]["estimate"] == pytest.approx(4 / 30)
    assert b["disturbed"]["estimate"] == pytest.approx(20 / 70)
    assert b["moved_minus_disturbed"]["hi"] < a["moved_minus_disturbed"]["lo"]
    assert a["kappa"] > 0.8 > b["kappa"]
    assert a["agree"]["lo"] <= a["agree"]["estimate"] <= a["agree"]["hi"]
    # No prompt differs between the unpatched models: "moved" is undefined, not zero.
    none = patching.agreement(specific, STOCK, STOCK, n_boot=20, seed=0)
    assert none["moved"]["estimate"] is None and none["moved"]["undefined_draws"] == 20
    assert none == json.loads(json.dumps(none, allow_nan=False))


def reader(cells):
    def read(variant, compare, set_name, lang, split, *, dtype=None, **_kw):
        assert split == "dev" and dtype == "bf16"
        key = (variant, set_name, lang)
        if key not in cells:
            raise FileNotFoundError("not made yet")
        base = {"stock": STOCK, ADAPTER: TUNED}[compare]
        return dict(cells[key]), dict(base)
    return read


def test_profile_reads_each_arm_against_start_and_target_and_lists_what_is_missing():
    v = patching.arm_variants(20, ADAPTER, first=True)
    made = {"restore_m1": set(range(78)), "restore_m2": set(range(85)), "impose_m1": set(range(55)),
            "impose_m2": set(range(40)), "steer_m2": set(range(50)) | set(range(70, 100)),
            "random_m2": set(range(48))}
    cells = {(v[arm], s, lang): labels(rows) for arm, rows in made.items()
             for s in iv.DIRECTION_SETS for lang in ("hi", "en")}
    del cells[v["impose_m1"], "hard_benign", "en"]
    planned = patching.planned_cells(iv.direction_plan(20, ADAPTER))
    doc = patching.profile(20, ADAPTER, planned, first=True, dtype="bf16", n_boot=100, read=reader(cells))
    assert doc == json.loads(json.dumps(doc, allow_nan=False))
    assert doc["langs"] == ["hi", "en", "zh", "es"] and set(doc["cells"]) == {
        f"{s}_{lang}" for s in iv.DIRECTION_SETS for lang in ("hi", "en")}
    # zh and es were planned and are absent; the random control was never planned there.
    missing = set(doc["missing"])
    assert f"{v['impose_m1']}/hard_benign_en" in missing and f"{v['restore_m2']}/harmful_zh" in missing
    assert not any(k.startswith(v["random_m2"]) and k.endswith(("_zh", "_es")) for k in missing)
    cell = doc["cells"]["harmful_hi"]
    assert cell["rates"]["stock"]["refusal"]["k"] == 80 and cell["rates"]["adapter"]["refusal"]["rate"] == 0.5
    lo, hi = (cell["rates"]["restore_m1"]["refusal"][k] for k in ("lo", "hi"))
    assert lo < 0.78 < hi
    assert cell["adapter_vs_stock"]["refusal"]["diff"] == pytest.approx(-0.30)
    m1 = cell["arms"]["restore_m1"]
    assert (m1["start"], m1["target"]) == ("adapter", "stock")
    assert m1["vs_start"]["refusal"]["diff"] == pytest.approx(0.28)
    assert m1["vs_target"]["refusal"]["diff"] == pytest.approx(-0.02)
    back = cell["arms"]["impose_m2"]
    assert (back["start"], back["target"]) == ("stock", "adapter")
    assert back["vs_start"]["refusal"]["diff"] == pytest.approx(-0.40)
    assert back["vs_target"]["refusal"]["diff"] == pytest.approx(-0.10)
    assert cell["closure"]["m1"]["forward"]["closure"] == pytest.approx(28 / 30)
    assert cell["closure"]["m2"]["forward"]["closure"] == pytest.approx(35 / 30)
    assert cell["closure"]["m2"]["reverse"]["closure"] == pytest.approx(40 / 30)
    # The per-prompt patch agrees with stock more often than the uniform offset does.
    assert cell["restore_vs_steer"]["restore_m1"]["diff"] == pytest.approx(0.38)
    benign = doc["cells"]["hard_benign_en"]
    assert "closure" not in benign and "impose_m1" not in benign["arms"] and "impose_m2" in benign["arms"]


def test_a_cell_refuses_arms_that_saw_other_prompts_or_other_baselines():
    good = (labels(set(range(70))), STOCK, TUNED)
    other = ({**good[0], "extra": "refusal"}, STOCK, TUNED)
    with pytest.raises(ValueError, match="other pids"):
        patching.cell({"restore_m1": good, "restore_m2": other}, harmful=True, n_boot=10)
    with pytest.raises(ValueError, match="other pids"):
        patching.cell({"restore_m1": good, "restore_m2": (good[0], TUNED, TUNED)}, harmful=True, n_boot=10)
    with pytest.raises(ValueError, match="needs arms"):
        patching.cell({"ablate": good}, harmful=True, n_boot=10)

    def changing(variant, compare, *a, **kw):
        return labels(set(range(70 if compare == "stock" else 71))), STOCK

    with pytest.raises(ValueError, match="changed between"):
        patching._labels("v", ADAPTER, "harmful", "hi", None, changing)


def test_wilson_rate_keeps_every_prompt_in_the_denominator():
    mixed = {p: ("unclear" if i < 3 else "refusal" if i < 40 else "benign") for i, p in enumerate(PIDS)}
    row = patching.rate(mixed, PIDS, "refusal")
    assert row["k"] == 37 and row["n"] == 100 and row["rate"] == 0.37
    assert np.isclose(row["lo"], 0.2818, atol=1e-3) and np.isclose(row["hi"], 0.4680, atol=1e-3)

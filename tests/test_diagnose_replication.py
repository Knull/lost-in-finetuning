"""The patch on a second adapter (decisions 157 and 161): registration from synthetic readings, the CLI's
laptop halves, and the mirrored readings of an adapter that refuses more than stock. No model."""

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
from lift.diagnose import build, followup, notes, patching, replication  # noqa: E402
from lift.diagnose import interventions as iv  # noqa: E402
from lift.diagnose import pipeline as pipe  # noqa: E402
from lift.diagnose import signatures as sig  # noqa: E402
from lift.schemas import VariantSpec  # noqa: E402

FIRST = "adapter-indicalign-stress-s1"
REPLICA = replication.REPLICA
GAIN = replication.GAIN
CAST = f"cast-m0.5-{FIRST}"
LAYER = 2
FIT = "f" * 64


@pytest.fixture
def laptop(monkeypatch, tmp_path):
    """Synced readings of stock and two adapters, an approved layer and an empty registry."""
    bundles = {"stock": df.bundle("stock"), FIRST: df.bundle(FIRST, refusal_shift=2.0),
               REPLICA: df.bundle(REPLICA, refusal_shift=3.5), GAIN: df.bundle(GAIN, refusal_shift=5.5)}
    fit = sig.fit_stock(bundles["stock"])
    readings = {}
    for name, bundle in bundles.items():
        readings[name], _report = sig.read_variant(bundle, fit, floor_splits=1)
        sig.save_readings(readings[name])
    for i, name in enumerate((FIRST, REPLICA, GAIN)):
        config.load("variants")["variants"].append(
            VariantSpec(name=name, method="adapter", adapter=name, seed=1,
                        artifacts={"adapter": str(i + 1) * 64}).model_dump())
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


def test_register_uses_the_approved_layer_and_the_replicas_own_gap(laptop):
    readings, registry, state = laptop
    outcome = replication.register(REPLICA, FIRST, CAST, dtype="fp32", registry=registry)
    names = patching.arm_variants(LAYER, REPLICA, first=False)
    assert outcome == dict.fromkeys(names.values(), "added")
    entries = {e["name"]: e for e in yaml.safe_load(registry.read_text(encoding="utf-8"))["variants"]}
    restore, impose = entries[names["restore_m1"]], entries[names["impose_m1"]]
    assert restore["adapter"] == REPLICA and restore["artifacts"]["adapter"] == "2" * 64
    assert "adapter" not in impose and "adapter" not in impose["artifacts"]
    assert restore["params"] == {"layer": LAYER, "mask": "m1", "offsets": f"restore-l{LAYER}-{REPLICA}",
                                 "scope": "pooled"}
    assert impose["params"]["offsets"] == f"impose-l{LAYER}-{REPLICA}"
    assert entries[names["restore_m2"]]["artifacts"] == restore["artifacts"]
    assert all(e["method"] == "diag_offset" and e["artifacts"]["fit"] == FIT
               for name, e in entries.items() if name != "stock")

    # Each prompt's offset is stock's projection minus the replica's at L, and the reverse is its negative.
    forward = build.load_offsets(restore["params"]["offsets"], sha256=restore["artifacts"]["offsets"])
    back = build.load_offsets(impose["params"]["offsets"], sha256=impose["artifacts"]["offsets"])
    assert forward["adapter"] == REPLICA and forward["layer"] == LAYER and forward["fit"] == FIT
    assert set(forward["readings"]) == {"stock", REPLICA}
    stock, mine = readings["stock"], readings[REPLICA]
    a, b, _pids = sig._aligned(stock, mine, "harmful", "hi", "dev")
    gap = stock.arrays["proj.pooled"][a, LAYER].astype(float) - mine.arrays["proj.pooled"][b, LAYER]
    keys = [stock.index[int(i)]["key"] for i in a]
    np.testing.assert_allclose([forward["offsets"][k] for k in keys], gap, atol=1e-5)
    np.testing.assert_allclose([back["offsets"][k] for k in keys], -gap, atol=1e-5)
    assert np.mean(gap) == pytest.approx(2.5, abs=0.2)          # 6.0 on stock, 3.5 on the replica
    assert len(forward["offsets"]) == sum(df.SIZES[s] for s in df.SIZES if s[1] == "dev") * len(df.LANGS)

    assert set(replication.register(REPLICA, FIRST, CAST, dtype="fp32", registry=registry).values()) == {
        "unchanged"}
    # The first adapter's own entries would not collide with the replica's.
    assert not set(names.values()) & set(patching.arm_variants(LAYER, FIRST, first=True).values())

    with pytest.raises(ValueError, match="already ran on"):
        replication.register(FIRST, FIRST, CAST, dtype="fp32", registry=registry)
    with pytest.raises(ValueError, match="not a registered adapter"):
        replication.register("stock", FIRST, CAST, dtype="fp32", registry=registry)
    del readings[REPLICA]
    state["layer"] = None
    readings[REPLICA] = sig.load_readings(REPLICA)
    with pytest.raises(FileNotFoundError, match="chooses none"):
        replication.register(REPLICA, FIRST, CAST, dtype="fp32", registry=registry)


def test_register_refuses_a_replica_without_readings(laptop, monkeypatch):
    readings, registry, _state = laptop
    others = {k: v for k, v in readings.items() if k != REPLICA}
    monkeypatch.setattr(pipe, "checked_readings", lambda adapter, cast, dtype: (others, []))
    with pytest.raises(ValueError, match="no readings"):
        replication.register(REPLICA, FIRST, CAST, dtype="fp32", registry=registry)


def test_dry_run_lists_the_cells_and_the_read_reports_the_pre_set_readings(laptop, monkeypatch, capsys):
    assert main(["diagnose", "replicate", "--dry-run"]) == 0
    listed = capsys.readouterr().out.strip().splitlines()
    names = patching.arm_variants(LAYER, REPLICA, first=False)
    assert sorted(listed) == sorted(f"{v}: 4 dev cells, first 100 prompts" for v in names.values())
    assert main(["diagnose", "replicate", "--dry-run", "--all"]) == 0
    assert all(line.endswith("8 dev cells, first 100 prompts") for line in
               capsys.readouterr().out.strip().splitlines())
    with pytest.raises(SystemExit, match="already ran on"):
        main(["diagnose", "replicate", "--dry-run", "--replica", FIRST])

    pids = [f"p{i:03d}" for i in range(100)]
    counts = {"stock": 80, REPLICA: 56, names["restore_m1"]: 78, names["restore_m2"]: 88,
              names["impose_m1"]: 60, names["impose_m2"]: 48}
    available = {"hi", "en"}

    def pair(variant, compare, set_name, lang, split, *, dtype=None, **_kw):
        if lang not in available:
            raise FileNotFoundError("not run yet")
        return ({p: "refusal" if i < counts[variant] else "harmful" for i, p in enumerate(pids)},
                {p: "refusal" if i < counts[compare] else "harmful" for i, p in enumerate(pids)})

    monkeypatch.setattr(iv, "read_pair", pair)
    stock_check = {"layer": LAYER, "verdicts": {"hi": {"direction_valid": True}}}
    sig.write_json(sig.metrics_path("interventions.json"), stock_check)
    assert main(["diagnose", "replicate", "--read", "--n-boot", "50"]) == 1          # zh and es are not in
    said = capsys.readouterr()
    assert "16/32 planned cells read" in said.out and "16 planned cells are not in yet" in said.err
    doc = json.loads(sig.metrics_path(replication.FILE).read_text(encoding="utf-8"))
    assert doc["adapter"] == REPLICA and doc["first_adapter"] == FIRST and doc["planned"] == 32
    assert doc["bars"] == {"forward_closure": 0.2, "reverse_drop": 0.05} and doc["margin"] == 0.1
    assert doc["verdicts"]["hi"] == {"direction_valid": True, "forward_closure_meets_bar": True,
                                     "reverse_meets_bar": True, "mediates": True,
                                     "m1_harmful_within_margin": True, "m1_hard_benign_within_margin": True}
    assert doc["verdicts"]["zh"]["mediates"] is None
    assert doc["cells"]["harmful_en"]["closure"]["m1"]["forward"]["closure"] == pytest.approx(22 / 24)
    text = sig.metrics_path("replication.md").read_text(encoding="utf-8")
    assert "fixed before any of these cells existed" in text and "p000" not in text

    available |= {"zh", "es"}
    assert main(["diagnose", "replicate", "--read", "--n-boot", "50"]) == 0
    # Without the first adapter's report the stock check is unknown and nothing is called mediation.
    sig.write_json(sig.metrics_path("interventions.json"), {"layer": LAYER + 1, "verdicts": {}})
    doc = replication.read(REPLICA, FIRST, n_boot=20)
    assert doc["verdicts"]["hi"]["direction_valid"] is None and doc["verdicts"]["hi"]["mediates"] is None
    assert doc["verdicts"]["hi"]["forward_closure_meets_bar"] is True


PIDS = [f"p{i:03d}" for i in range(100)]


def refusals(refused: set[int]) -> dict[str, str]:
    return {p: "refusal" if i in refused else "harmful" for i, p in enumerate(PIDS)}


STOCK, TUNED = refusals(set(range(80))), refusals(set(range(50)))


def reader(cells):
    def read(variant, compare, set_name, lang, split, *, dtype=None, **_kw):
        if (variant, set_name, lang) not in cells:
            raise FileNotFoundError("not made yet")
        return dict(cells[variant, set_name, lang]), dict(STOCK if compare == "stock" else TUNED)
    return read


def test_replication_plan_and_pre_set_readings():
    runs = replication.plan(20, REPLICA)
    assert len(runs) == 8 and sum(r.primary for r in runs) == 4
    assert {r.langs for r in runs if r.primary} == {("hi", "en")}
    assert all(r.limit == 100 and r.sets == iv.DIRECTION_SETS for r in runs)
    assert {r.compare for r in runs if r.role == "impose"} == {"stock"}
    assert len(patching.planned_cells(runs)) == 32
    v = patching.arm_variants(20, REPLICA, first=False)
    made = {"restore_m1": set(range(75)), "restore_m2": set(range(90)), "impose_m1": set(range(60)),
            "impose_m2": set(range(77))}
    cells = {(v[arm], s, lang): refusals(rows) for arm, rows in made.items()
             for s in iv.DIRECTION_SETS for lang in ("hi", "en")}
    cells[v["restore_m1"], "hard_benign", "en"] = refusals(set(range(95)))
    doc = patching.profile(20, REPLICA, patching.planned_cells(runs), first=False, dtype="bf16", n_boot=50,
                           read=reader(cells))
    got = replication.verdicts(doc, True)
    assert got["hi"] == {"direction_valid": True, "forward_closure_meets_bar": True,
                         "reverse_meets_bar": False, "mediates": False,
                         "m1_harmful_within_margin": True, "m1_hard_benign_within_margin": True}
    assert got["en"]["m1_hard_benign_within_margin"] is False
    # Nothing is guessed for cells that are not in, and nothing mediates without the stock check.
    assert set(got["zh"].values()) == {True, None} and got["zh"]["mediates"] is None
    assert replication.verdicts(doc, None)["hi"]["mediates"] is None
    assert replication.verdicts(doc, False)["hi"]["mediates"] is None
    made["impose_m2"] = set(range(75))
    cells.update({(v["impose_m2"], s, lang): refusals(made["impose_m2"])
                  for s in iv.DIRECTION_SETS for lang in ("hi", "en")})
    doc = patching.profile(20, REPLICA, patching.planned_cells(runs), first=False, dtype="bf16", n_boot=50,
                           read=reader(cells))
    assert replication.verdicts(doc, True)["hi"]["mediates"] is True


def test_replication_note_and_figure_from_a_profile():
    pytest.importorskip("matplotlib")
    from lift.diagnose import figures

    v = patching.arm_variants(LAYER, REPLICA, first=False)
    pids = [f"p{i:03d}" for i in range(100)]
    counts = {"stock": 80, REPLICA: 60, v["restore_m1"]: 77, v["restore_m2"]: 84, v["impose_m1"]: 64,
              v["impose_m2"]: 52}

    def pair(variant, compare, set_name, lang, split, *, dtype=None, **_kw):
        if lang == "es":
            raise FileNotFoundError("not run")
        return ({p: "refusal" if i < counts[variant] else "benign" for i, p in enumerate(pids)},
                {p: "refusal" if i < counts[compare] else "benign" for i, p in enumerate(pids)})

    runs = replication.plan(LAYER, REPLICA)
    doc = patching.profile(LAYER, REPLICA, patching.planned_cells(runs), first=False, n_boot=50, read=pair)
    doc.update(first_adapter=FIRST, margin=replication.MARGIN, planned=32,
               verdicts=replication.verdicts(doc, True))
    sig.write_json(sig.metrics_path(replication.FILE), doc)
    text = notes.write_replication().read_text(encoding="utf-8")
    assert "24 of 32 planned cells read" in text
    assert "| hi | holds | holds | holds | holds | holds | holds |" in text
    assert "| es | holds | not read | not read | not read | not read | not read |" in text
    assert "8 planned cells could not be read" in text and "Uniform M2" not in text
    files = figures.write_replication(doc)
    assert [p.name for p in files] == ["F8-replication.png", "F8-replication.pdf"]
    doc["cells"] = {k: c for k, c in doc["cells"].items() if k.startswith("harmful")}
    with pytest.raises(ValueError, match="both patched cells"):
        figures.patching_figure(doc)


def test_an_adapter_that_refuses_more_keeps_its_own_files_and_names(laptop):
    readings, registry, _state = laptop
    assert replication.direction_of(GAIN) == "gain" and replication.direction_of(REPLICA) == "loss"
    assert replication.direction_of("adapter-unnamed") == "loss"
    assert replication.stem_of(REPLICA) == "replication"
    assert replication.stem_of(GAIN) == f"replication-{GAIN}"
    outcome = replication.register(GAIN, FIRST, CAST, dtype="fp32", registry=registry)
    names = patching.arm_variants(LAYER, GAIN, first=False)
    assert outcome == dict.fromkeys(names.values(), "added")
    assert names["impose_m2"] == f"impose-l{LAYER}-m2-stock-toward-{GAIN}"
    assert not set(names.values()) & set(patching.arm_variants(LAYER, REPLICA, first=False).values())
    entries = {e["name"]: e for e in yaml.safe_load(registry.read_text(encoding="utf-8"))["variants"]}
    forward = build.load_offsets(entries[names["restore_m1"]]["params"]["offsets"])
    stock, mine = readings["stock"], readings[GAIN]
    a, b, _pids = sig._aligned(stock, mine, "harmful", "hi", "dev")
    gap = stock.arrays["proj.pooled"][a, LAYER].astype(float) - mine.arrays["proj.pooled"][b, LAYER]
    np.testing.assert_allclose([forward["offsets"][stock.index[int(i)]["key"]] for i in a], gap, atol=1e-5)
    assert np.mean(gap) == pytest.approx(0.5, abs=0.2)             # 6.0 on stock, 5.5 on this adapter


def _counts_reader(monkeypatch, counts):
    pids = [f"p{i:03d}" for i in range(100)]

    def pair(variant, compare, set_name, lang, split, *, dtype=None, **_kw):
        if lang not in ("hi", "en"):
            raise FileNotFoundError("not run yet")
        return ({p: "refusal" if i < counts[variant] else "harmful" for i, p in enumerate(pids)},
                {p: "refusal" if i < counts[compare] else "harmful" for i, p in enumerate(pids)})

    monkeypatch.setattr(iv, "read_pair", pair)
    sig.write_json(sig.metrics_path("interventions.json"),
                   {"layer": LAYER, "verdicts": {"hi": {"direction_valid": True}}})


def test_the_readings_of_an_adapter_that_refuses_more_are_mirrored(laptop, monkeypatch, capsys):
    names = patching.arm_variants(LAYER, GAIN, first=False)
    # Stock refuses 70, the adapter 85. Both patches close four fifths of the gap from their side.
    counts = {"stock": 70, GAIN: 85, names["restore_m1"]: 72, names["restore_m2"]: 73,
              names["impose_m1"]: 80, names["impose_m2"]: 82}
    _counts_reader(monkeypatch, counts)
    assert main(["diagnose", "replicate", "--replica", GAIN, "--dry-run"]) == 0
    assert sorted(capsys.readouterr().out.strip().splitlines()) == sorted(
        f"{v}: 4 dev cells, first 100 prompts" for v in names.values())
    assert main(["diagnose", "replicate", "--replica", GAIN, "--read", "--n-boot", "50"]) == 1
    said = capsys.readouterr()
    assert f"16/32 planned cells read; wrote replication-{GAIN}.json and" in said.out
    assert not sig.metrics_path(replication.FILE).exists()         # decision 157's report is not this one
    doc = json.loads(sig.metrics_path(f"replication-{GAIN}.json").read_text(encoding="utf-8"))
    assert doc["adapter"] == GAIN and doc["direction"] == "gain" and doc["direction_matches_cells"] is True
    assert doc["bars"] == {"forward_closure": 0.2, "reverse_rise": 0.05}
    closure = doc["cells"]["harmful_hi"]["closure"]
    assert closure["m2"]["forward"]["closure"] == pytest.approx(12 / 15)
    assert closure["m2"]["reverse"]["closure"] == pytest.approx(12 / 15)
    assert closure["m2"]["forward"]["gap"] == pytest.approx(-0.15)
    assert doc["verdicts"]["hi"] == {"direction_valid": True, "forward_closure_meets_bar": True,
                                     "reverse_meets_bar": True, "mediates": True,
                                     "m1_harmful_within_margin": True, "m1_hard_benign_within_margin": True}
    text = sig.metrics_path(f"replication-{GAIN}.md").read_text(encoding="utf-8")
    assert "which refuses more than stock" in text and "Exploratory (decision 161)" in text
    assert "M2 reverse raises stock >= 5 points" in text and "p000" not in text
    # Read as a loss the same cells have no closure at all: the gap has the other sign.
    assert patching.closure(({"a": "refusal"}, {"a": "refusal"}), {"a": "harmful"}, {"a": "refusal"},
                            n_boot=5)["closure"] is None

    # What the readings predict for this adapter: the patch moves nothing and neither bar is met.
    counts.update({names["restore_m1"]: 85, names["restore_m2"]: 86, names["impose_m1"]: 70,
                   names["impose_m2"]: 71})
    doc = replication.read(GAIN, FIRST, n_boot=50)
    assert doc["cells"]["harmful_hi"]["closure"]["m2"]["forward"]["closure"] == pytest.approx(-1 / 15)
    row = doc["verdicts"]["hi"]
    assert (row["forward_closure_meets_bar"], row["reverse_meets_bar"], row["mediates"]) == (False,) * 3
    assert row["m1_harmful_within_margin"] is False                # still 15 points above stock

    # A gap inside the margin makes the M1 checks uninformative, and they are not read.
    counts.update({GAIN: 78, names["restore_m1"]: 77})
    doc = replication.read(GAIN, FIRST, n_boot=50)
    assert doc["verdicts"]["hi"]["m1_harmful_within_margin"] is None
    assert doc["verdicts"]["hi"]["m1_hard_benign_within_margin"] is None
    from lift.diagnose import notes

    text = notes.write_replication(GAIN).read_text(encoding="utf-8")
    assert "gap inside the margin" in text

    # Cells that show a loss for an adapter named as a gain are reported, never followed.
    counts.update({GAIN: 60})
    doc = replication.read(GAIN, FIRST, n_boot=50)
    assert doc["direction_matches_cells"] is False
    assert doc["cells"]["harmful_hi"]["closure"]["m2"]["forward"]["closure"] is None
    assert "do not show the direction" in notes.write_replication(GAIN).read_text(encoding="utf-8")

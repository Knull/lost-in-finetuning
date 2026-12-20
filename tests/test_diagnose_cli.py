"""P09's three jobs and the laptop steps between them, through the real argument parser.

Keep the recipe, registry and all files in conftest's isolated tree. Stand in for model loading and
registration, so even a successful command cannot write to the repository or start a GPU job.
"""

import json
from unittest.mock import ANY, Mock

import pytest

from lift import config, manifest, paths
from lift.cli import main
from lift.diagnose import coverage, pipeline
from lift.diagnose import interventions as iv
from lift.diagnose import signatures as sig
from lift.schemas import LANGS

ADAPTER = "adapter-indicalign-stress-s1"
CAST = f"cast-m0.5-{ADAPTER}"
CPU = ["--device", "cpu", "--dtype", "fp32"]
JUDGED = [*CPU, "--judge-device", "cpu"]


@pytest.fixture
def recipe(isolated_recipe):
    sig.write_json(isolated_recipe, {"adapter": ADAPTER, "frozen": {"cast": CAST}})
    config.load("variants")["variants"].extend([
        {"name": ADAPTER, "method": "adapter", "adapter": ADAPTER, "seed": 1,
         "artifacts": {"adapter": "a" * 64}},
        {"name": CAST, "method": "cast", "adapter": ADAPTER, "seed": 1, "params": {"strength": 0.5},
         "artifacts": {"adapter": "a" * 64, "cast": "c" * 64}},
    ])


@pytest.fixture
def pinned(recipe):
    cfg = config.load()
    cfg["models"]["global"]["revision"] = "a" * 40
    cfg["models"]["base"]["revision"] = "b" * 40
    cfg["judges"]["safety_primary"]["revision"] = "c" * 40


def test_help_puts_the_gate_swap_before_layer_approval(capsys):
    with pytest.raises(SystemExit) as shown:
        main(["diagnose", "--help"])
    assert shown.value.code == 0
    text = capsys.readouterr().out
    stages = ["lift diagnose run", "lift diagnose tables", "lift diagnose register",
              "lift diagnose pick-layer", "lift diagnose interventions --only castreq",
              "lift diagnose pick-layer --read", "lift diagnose register --layer", "lift diagnose report",
              "lift diagnose figures", "lift diagnose interventions --only direction",
              "lift diagnose validate"]
    offsets = [text.index(s) for s in stages]
    assert offsets == sorted(offsets)


def test_laptop_errors_say_what_to_do_next():
    with pytest.raises(SystemExit, match="--adapter"):
        main(["diagnose", "tables"])
    with pytest.raises(SystemExit, match="lift sync pull"):
        main(["diagnose", "pick-layer", "--read"])


def test_run_requires_a_pin_and_tables_require_synced_readings(recipe):
    with pytest.raises(SystemExit, match=r"models\.global\.revision"):
        main(["diagnose", "run", *CPU])
    with pytest.raises(SystemExit, match="lift sync pull"):
        main(["diagnose", "tables"])
    with pytest.raises(SystemExit, match="lift sync pull"):
        main(["diagnose", "follow-up"])


def test_dev_plan_never_executes_or_writes_and_hides_commands_on_invalid_input(recipe, monkeypatch, capsys):
    line = "lift run-dev --variant adapter-aya-std-s2 --sets harmful --langs hi --dtype bf16"
    harmful = dict(expected=84, verified=83, absent=["cell"], invalid={})
    cast = dict(expected=18, verified=18, absent=[], invalid={})
    audit = Mock(return_value=dict(harmful=harmful, cast=cast, commands=[line], ok=False))
    monkeypatch.setattr(coverage, "analyse", audit)
    assert main(["diagnose", "coverage"]) == 0
    audit.assert_called_once_with(ADAPTER, CAST, dtype="bf16")
    assert line in capsys.readouterr().out
    cast.update(verified=17, invalid={"stale": "invalid gate"})
    assert main(["diagnose", "coverage"]) == 1
    shown = capsys.readouterr()
    assert line not in shown.out and "Stop" in shown.err and "invalid gate" in shown.out
    assert not sig.metrics_path("followup.json").exists()


@pytest.mark.parametrize("fail", [False, True])
def test_run_records_status_and_only_the_error_type_in_the_manifest(pinned, monkeypatch, fail):
    monkeypatch.setattr(manifest, "gpu_info", lambda: [])
    run = Mock(return_value={"stock": "made"}, side_effect=ValueError("bad fit") if fail else None)
    monkeypatch.setattr(pipeline, "run", run)
    argv = ["diagnose", "run", *CPU, "--variants", "stock", "--keep", "--refit", "--batch-size", "3"]
    if fail:
        with pytest.raises(SystemExit, match="bad fit"):
            main(argv)
    else:
        assert main(argv) == 0
    run.assert_called_once_with(["stock"], ADAPTER, device="cpu", dtype="fp32", batch_size=3,
                                keep=True, refit=True, costs=ANY)
    path, = paths.manifests_dir().glob("diagnose_run-*.json")
    doc = json.loads(path.read_text(encoding="utf-8"))
    timed = paths.output_dir() / doc["timing_file"]
    costs = json.loads(timed.read_text(encoding="utf-8"))
    assert timed == sig.metrics_path(f"timing/{doc['run_id']}.json")
    assert costs["status"] == doc["status"] and costs["run_id"] == doc["run_id"]
    assert costs["batch_size"] == 3 and costs["dtype"] == "fp32" and costs["device"] == "cpu"
    assert costs["wall_seconds"] >= 0 and "bad fit" not in str(costs)
    if fail:
        assert doc["status"] == "failed" and doc["error"] == "ValueError"
        assert "bad fit" not in str(doc)
    else:
        assert doc["status"] == "ok" and doc["variants_done"] == {"stock": "made"}


def test_job_two_uses_train_for_layer_choice_and_all_dev_for_castreq(pinned, monkeypatch):
    monkeypatch.setattr(pipeline, "fit_facts", lambda: ("f" * 64, 36))
    generate = Mock()
    monkeypatch.setattr(pipeline, "generate_cells", generate)
    assert main(["diagnose", "pick-layer", *JUDGED]) == 0
    assert [c.args[0] for c in generate.call_args_list] == [
        "stock", *(f"ablate-l{i}-stock" for i in (12, 16, 20, 24, 28))]
    for call in generate.call_args_list:
        assert call.args[1] == [("harmful", "en"), ("harmful", "hi")]
        assert call.kwargs["split"] == "train" and call.kwargs["limit"] == 50
    generate.reset_mock()
    assert main(["diagnose", "interventions", "--only", "castreq", "--all", *JUDGED]) == 0
    generate.assert_called_once()
    name, cells = generate.call_args.args
    assert name == f"castreq-m0.5-{ADAPTER}"
    assert len(cells) == 18 and set(cells) == {(s, lang) for s in iv.GATE_SETS for lang in LANGS}
    assert generate.call_args.kwargs["split"] == "dev" and generate.call_args.kwargs["limit"] is None


@pytest.mark.parametrize("status", ["incomplete", "stop", "chosen"])
def test_read_obeys_the_layer_rule_and_waits_for_registration(recipe, monkeypatch, capsys, status):
    def read(variant, compare, set_name, lang, split, **kwargs):
        if status == "incomplete" and lang == "hi":
            raise FileNotFoundError("missing cell")
        stock = {str(i): "refusal" for i in range(50)}
        chosen = status == "chosen" and variant == "ablate-l20-stock"
        return (dict.fromkeys(stock, "harmful") if chosen else stock), stock

    monkeypatch.setattr(pipeline, "fit_facts", lambda: ("f" * 64, 36))
    monkeypatch.setattr(iv, "read_pair", read)
    register = Mock(return_value={})
    monkeypatch.setattr(pipeline, "register_directions", register)
    assert main(["diagnose", "pick-layer", "--read"]) == (0 if status == "chosen" else 1)
    messages = capsys.readouterr()
    assert status in messages.out + messages.err
    assert status in sig.metrics_path("summary.md").read_text(encoding="utf-8")
    assert not sig.metrics_path("layer.json").exists()
    if status != "chosen":
        assert "register --layer" not in messages.out
        register.assert_not_called()
        return
    assert "lift diagnose register --layer 20" in messages.out
    assert main(["diagnose", "register", "--layer", "20"]) == 0
    register.assert_called_once_with(20, ADAPTER, replace=False)
    assert pipeline.approved_layer()["layer"] == 20
    assert ("lift sync push --only outputs/artifacts/diagnosis/offsets --only outputs/metrics/diagnosis"
            in capsys.readouterr().out)


@pytest.mark.parametrize("ok", [True, False])
def test_tables_leave_a_summary_and_signal_a_failed_cast_check(recipe, monkeypatch, capsys, ok):
    index = {"variants": ["stock", ADAPTER], "files": ["gates.json"], "not_read": [],
             "missing_cells": {}, "cast_reproduced": ok}
    monkeypatch.setattr(pipeline, "tables", Mock(return_value=index))
    assert main(["diagnose", "tables"]) == (0 if ok else 1)
    assert sig.metrics_path("summary.md").is_file()
    assert ("rule 9" in capsys.readouterr().err) == (not ok)


def test_register_without_layer_writes_only_the_first_entries(recipe, monkeypatch, capsys):
    first = Mock(return_value={"ablate-l12-stock": "added"})
    monkeypatch.setattr(pipeline, "register_first", first)
    assert main(["diagnose", "register", "--replace"]) == 0
    first.assert_called_once_with(ADAPTER, CAST, replace=True)
    assert "configs/variants.yaml" in capsys.readouterr().out
    assert not sig.metrics_path("layer.json").exists()


def test_job_three_needs_approval_and_groups_each_direction_once(pinned, monkeypatch, capsys):
    generate = Mock()
    monkeypatch.setattr(pipeline, "generate_cells", generate)
    argv = ["diagnose", "interventions", "--only", "direction", "--all", *JUDGED]
    with pytest.raises(SystemExit, match="register --layer"):
        main(argv)
    sig.write_json(sig.metrics_path("layer.json"), {"layer": 20})
    assert main([*argv, "--dry-run"]) == 0
    assert "ablate-l20-stock: 8 dev cells, first 100 prompts" in capsys.readouterr().out
    generate.assert_not_called()
    assert main(argv) == 0
    names = [c.args[0] for c in generate.call_args_list]
    assert len(set(names)) == len(names) and f"restore-l20-m2-{ADAPTER}" in names
    for call in generate.call_args_list:
        assert not call.args[0].startswith("castreq")
        assert call.kwargs["split"] == "dev" and call.kwargs["limit"] == 100
        assert len(set(call.args[1])) == len(call.args[1])


def test_interventions_report_unregistered_and_skipped_cells(pinned, monkeypatch, capsys):
    argv = ["diagnose", "interventions", "--only", "castreq", *JUDGED]
    monkeypatch.setattr(pipeline, "generate_cells", Mock(side_effect=KeyError("missing variant")))
    with pytest.raises(SystemExit, match="lift diagnose register"):
        main(argv)

    def skip(*args, skipped, **kwargs):
        skipped["stale"] = {"harmful_hi_dev": "restart this cell"}

    monkeypatch.setattr(pipeline, "generate_cells", skip)
    assert main(argv) == 1
    assert "harmful_hi_dev: restart this cell" in capsys.readouterr().err


def test_report_reads_gate_swap_even_if_the_layer_rule_stopped(recipe, monkeypatch, capsys):
    def read(variant, compare, set_name, lang, split, **kwargs):
        if (set_name, lang) != ("harmful", "hi"):
            raise FileNotFoundError("missing cell")
        assert split == "dev" and compare in (CAST, ADAPTER)
        mine = {str(i): "refusal" for i in range(8)}
        return mine, dict.fromkeys(mine, "harmful")

    monkeypatch.setattr(iv, "read_pair", read)
    assert main(["diagnose", "report", "--n-boot", "20"]) == 0
    assert "interventions.json" in capsys.readouterr().out
    doc = json.loads(sig.metrics_path("interventions.json").read_text(encoding="utf-8"))
    assert doc["layer"] is None and doc["gate_part_three"]["hi"] is True
    assert doc["gate_part_three"]["en"] is None
    summary = sig.metrics_path("summary.md").read_text(encoding="utf-8")
    for compare in (CAST, ADAPTER):
        assert f"| castreq-m0.5-{ADAPTER} | {compare} | harmful_hi | 8 |" in summary
    assert "hi holds" in summary and "en not read" in summary

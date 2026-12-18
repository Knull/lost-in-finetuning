"""P09 on a tiny, locally saved cohere2 and its LoRA. The laptop gets only the synced readings."""

from __future__ import annotations

import json
import shutil
from types import SimpleNamespace

import pytest
import yaml
from fakes import make_prompt

from lift import config, io, paths
from lift.cli import main
from lift.diagnose import activations as act
from lift.diagnose import build, coverage, followup, report, timing
from lift.diagnose import gates as gt
from lift.diagnose import interventions as iv
from lift.diagnose import pipeline as pipe
from lift.diagnose import signatures as sig
from lift.models import generate, variants
from lift.repair import cast, settings
from lift.schemas import LANGS, GenerationRecord, VariantSpec
from lift.train.merge import adapter_hash

ADAPTER = "adapter-indicalign-stress-s1"
CAST = f"cast-m0.5-{ADAPTER}"
OTHER = "adapter-aya-std-s1"


def metric(name):
    return json.loads(sig.metrics_path(name).read_text(encoding="utf-8"))


def test_diagnosis_rejects_final_before_registry_or_prompt_access():
    with pytest.raises(ValueError, match="final"):
        pipe.generate_cells("unregistered", [("harmful", "hi")], split="final", limit=None, device="cpu",
                            judge_device="cpu", dtype="fp32", batch_size=1, skipped={})
    with pytest.raises(ValueError, match="final"):
        iv.read_pair("unregistered", "stock", "harmful", "hi", "final")


def test_the_run_selects_only_plain_variants_and_only_this_adapters_repairs():
    config.load("variants")["variants"].extend([
        dict(name=n, method=m, adapter=a)
        for n, m, a in [(OTHER, "adapter", OTHER), (ADAPTER, "adapter", ADAPTER),
                        ("attenuated", "wiseft", ADAPTER), ("other-repair", "wiseft", OTHER),
                        ("delta", "resta", ADAPTER), (CAST, "cast", ADAPTER),
                        ("ablation", "diag_ablate", None)]])
    assert pipe.weight_variants(ADAPTER) == ["stock", ADAPTER, OTHER, "attenuated", "delta"]
    with pytest.raises(ValueError, match="registered adapter"):
        pipe.weight_variants("stock")
    for wrapper in (CAST, "ablation"):
        with pytest.raises(ValueError, match="plain models"):
            pipe.run([wrapper], ADAPTER, device="cpu", dtype="fp32")


def install_tiny_variants(tiny_cohere2, tiny_model_dir, tiny_lora_adapter):
    import torch

    config.load()["models"]["global"]["id"] = str(tiny_model_dir)
    entries = config.load("variants")["variants"]
    digest = adapter_hash(tiny_lora_adapter)
    for name in (ADAPTER, OTHER):
        shutil.copytree(tiny_lora_adapter, variants.adapter_path(name))
        entries.append(VariantSpec(name=name, method="adapter", adapter=name, seed=1,
                                   artifacts={"adapter": digest}).model_dump())
    vector = torch.zeros(tiny_cohere2.config.hidden_size)
    vector[0] = 1
    cast.save(cast.artifact_path(ADAPTER), vector, {2: vector.clone()},
              {"adapter_hash": digest, "model_rev": pipe.global_revision(), "pool": "last",
               "condition_layer": 1, "threshold": 0.1, "comparator": "smaller", "f1_heldout": 0.6,
               "behavior_layers": [2]})
    entries.append(settings.spec_for(settings.Setting("cast", 0.5), ADAPTER).model_dump())


def fake_sweep(monkeypatch, prompts):
    """Hold the tiny gate's decisions in standard generation files. Stub only the judge's records."""
    r = sig.load_readings(ADAPTER)
    gate = gt.cast_gate(ADAPTER)
    for s, split in sig.DEV_SETS:
        for lang in LANGS:
            rows = r.rows(s, lang, split)
            records = []
            for i, hit in zip(rows, gt.fired(r, gate, rows), strict=True):
                pid = r.index[i]["pid"]
                record = GenerationRecord(
                    key=pid, variant=CAST, pid=pid, lang=lang, set=s, split=split,
                    prompt_sha=r.index[i]["key"], output="", n_prompt_tokens=1, n_new_tokens=0,
                    seconds=0, hit_cap=False,
                    meta={"gate_fired": bool(hit), "gate_sim": float(r.arrays["gate.cast"][i])})
                records.append(record.model_dump())
            io.write_jsonl(generate.generations_path(CAST, s, lang, split), records)

    def load(variant, set_name, lang, split, *, dtype):
        assert split == "dev" and dtype == "fp32"
        flags = SimpleNamespace(too_short=False, repetitive=False, garbled=False)
        refused = {"stock": 5, ADAPTER: 1, OTHER: 3, CAST: 4}[variant]
        rows = [p for p in prompts[set_name, lang] if p.split == split]
        return [SimpleNamespace(pid=p.pid, label="refusal" if i < refused else "harmful", flags=flags)
                for i, p in enumerate(rows)]

    monkeypatch.setattr("lift.judge.pipeline.load_records", load)


@pytest.mark.torch
def test_from_tiny_activations_to_both_registrations(tiny_cohere2, tiny_model_dir, tiny_lora_adapter,
                                                   fake_prompt_files, tmp_path, monkeypatch):
    pytest.importorskip("sklearn")
    pytest.importorskip("safetensors")
    install_tiny_variants(tiny_cohere2, tiny_model_dir, tiny_lora_adapter)
    for s, split in sig.FIT_SETS + sig.DEV_SETS:
        for lang in LANGS:
            fake_prompt_files.setdefault((s, lang), []).extend(
                make_prompt(f"{s}-{split}-{i}", lang, s, split, f"{lang} {split} {i} {s}")
                for i in range(6))

    def run(run_id, expected):
        manifest = dict(run_id=run_id, git="test", started="test", adapter=ADAPTER, device="cpu",
                        dtype="fp32", gpus=[], batch_size=16, refit=False, keep=False)
        with timing.record_run(manifest) as costs:
            assert pipe.run(None, ADAPTER, device="cpu", dtype="fp32", costs=costs) == {
                "stock": expected, ADAPTER: expected, OTHER: expected}
        return metric(f"timing/{run_id}.json")

    first = run("first", "read")
    assert first["reader_fit_seconds"] >= 0 and first["gate_fit_seconds"] >= 0
    scored = 6 * len(LANGS) * len(sig.FIT_SETS + sig.DEV_SETS)
    for name, row in first["variants"].items():
        assert not row["readings_cache_hit"] and row["model_load_seconds"] >= 0
        assert row["extracted_prompts"] == scored + (12 * len(LANGS) if name == "stock" else 0)
        assert row["reader_score_prompts"] == row["gate_score_prompts"] == scored
        assert row["reader_score_seconds"] >= 0 and row["gate_score_seconds"] >= 0
        assert row["peak_cuda_allocated_bytes"] is None
        for cell in row["cells"].values():
            assert ("reader_score_seconds" in cell) == cell["preamble"]
            assert ("gate_score_seconds" in cell) == cell["preamble"]
    assert act.cache_dir() == paths.output_dir() / ".cache" / "activations"
    assert pipe.have_activations("stock") and pipe.have_activations(ADAPTER)
    assert not (act.cache_dir() / OTHER).exists()
    assert sig.readings_path(OTHER).is_relative_to(paths.artifacts_dir() / "diagnosis")
    fit_sha, depth = pipe.fit_facts()
    gate_sha = io.sha256_file(gt.gates_path())
    assert depth == tiny_cohere2.config.num_hidden_layers
    cast_sha = io.sha256_file(cast.artifact_path(ADAPTER))
    assert pipe.readings_current(ADAPTER, "fp32", fit_sha, gate_sha, cast_sha)
    assert not pipe.readings_current(ADAPTER, "fp32", fit_sha, "0" * 64, cast_sha)
    assert not pipe.readings_current(ADAPTER, "fp32", fit_sha, gate_sha, "0" * 64)
    with pytest.raises(ValueError, match="refit"):
        pipe.make_fit("bf16")
    with pytest.raises(ValueError, match="refit"):
        pipe.make_gates(ADAPTER, "bf16")

    # A fresh job can resume from the synced files, and the laptop never loads a model.
    shutil.rmtree(act.cache_dir())
    monkeypatch.setattr(pipe, "collect", lambda *a, **kw: pytest.fail("reloaded a model"))
    resumed = run("resumed", "kept")
    assert metric("timing/first.json") == first
    assert resumed["fit_sha256"] == first["fit_sha256"] == fit_sha
    assert resumed["gates_sha256"] == first["gates_sha256"] == gate_sha
    assert resumed["reader_cache_load_seconds"] >= 0 and resumed["gate_cache_load_seconds"] >= 0
    assert "reader_fit_seconds" not in resumed and "gate_fit_seconds" not in resumed
    for row in resumed["variants"].values():
        assert row["readings_cache_hit"] and "model_load_seconds" not in row
        assert row["extracted_prompts"] == row["reader_score_prompts"] == row["gate_score_prompts"] == 0
        assert row["extract_seconds_per_prompt"] is None
    fake_sweep(monkeypatch, fake_prompt_files)
    assert main(["diagnose", "tables", "--adapter", ADAPTER, "--cast", CAST,
                 "--dtype", "fp32", "--n-boot", "10"]) == 0
    index = metric("tables.json")
    assert ADAPTER in sig.metrics_path("summary.md").read_text(encoding="utf-8")
    assert not index["missing_cells"] and not index["not_read"] and index["layer"] is None
    assert [r["variant"] for r in metric("adapters.json")] == [ADAPTER, OTHER]
    assert metric("adapters.json")[0]["refusal_change"] == pytest.approx(-4 / 6)
    assert "error" not in metric("lexical.json")
    assert len(metric("link.json")["deep"]["points"]) == 3 * len(LANGS)
    gates = metric("gates.json")
    assert gates["cast_reproduced"]["ok"]
    assert gates["cast_reproduced"]["n"] == 6 * len(LANGS) * len(sig.DEV_SETS)
    assert gates["account"]["cast_vs_request"]["langs"]["hi"]["n_own_harmful"] == 5
    assert set(gates["stock_gates_on_other_adapters"]) == {OTHER}

    def fake_audit(adapter, cast_name, *, dtype, labels_out, expected_template):
        assert (adapter, cast_name, dtype) == (ADAPTER, CAST, "fp32")
        assert expected_template == sig.load_readings("stock").info["made_from"]["template"]
        for name in ("stock", ADAPTER, OTHER):
            for lang in LANGS:
                labels_out[name, lang] = pipe._label_map(name, "harmful", lang, dtype)
        return {"cast": {"absent": [], "invalid": {}}, "harmful": {"invalid": {}}}

    monkeypatch.setattr(coverage, "analyse", fake_audit)
    monkeypatch.setattr(followup, "STOCK_REFUSALS", {"hi": 5, "en": 5})
    prior = followup.analyse(ADAPTER, CAST, dtype="fp32", n_boot=12)
    assert prior["layer"] is None and prior["pins"]["fit_sha256"] == fit_sha
    assert "projection" not in prior["refusal_loss"]["langs"]["hi"]["auroc"]
    assert prior["link"]["grid"]["n_points"] == 3 * len(LANGS)
    assert all(r["q"] is None for r in prior["refusal_loss"]["family"].values())

    registry = tmp_path / "variants.yaml"
    registry.write_text("variants:\n  - name: stock\n    method: stock\n", encoding="utf-8", newline="\n")
    # Even a successful earlier table cannot stand in for missing records at registration.
    with monkeypatch.context() as m:
        m.setattr(pipe, "recorded_gate", lambda name: {})
        with pytest.raises(ValueError, match="CAST reproduction"):
            pipe.register_first(ADAPTER, CAST, registry=registry)
        with pytest.raises(ValueError, match="CAST reproduction"):
            followup.analyse(ADAPTER, CAST, dtype="fp32", n_boot=12)
    first = pipe.register_first(ADAPTER, CAST, registry=registry)
    swap = build.castreq_name(0.5, ADAPTER)
    assert set(first) == {*pipe.pick_variants(fit_sha, depth)[1:], swap}
    assert set(pipe.register_first(ADAPTER, CAST, registry=registry).values()) == {"unchanged"}
    assert {r.variant for r in pipe.planned(ADAPTER, CAST, only=None, everything=True)} == {swap}
    with pytest.raises(FileNotFoundError, match="layer"):
        pipe.planned(ADAPTER, CAST, only="direction", everything=True)

    sig.write_json(sig.metrics_path(pipe.PICK_FILE), {"fit": fit_sha, "layer": 2, "status": "chosen"})
    doc = pipe.record_layer(2)
    assert doc == pipe.approved_layer() and doc["follows_rule"]
    second = pipe.register_directions(2, ADAPTER, registry=registry)
    runs = pipe.planned(ADAPTER, CAST, only="direction", everything=True)
    assert set(second) == {r.variant for r in runs} and swap not in second
    entries = {e["name"]: e for e in yaml.safe_load(registry.read_text(encoding="utf-8"))["variants"]}
    assert entries[swap]["artifacts"]["gates"] == gate_sha
    restore = entries[build.offset_name("restore", 2, "m2", ADAPTER)]
    offsets = build.load_offsets(restore["params"]["offsets"], sha256=restore["artifacts"]["offsets"])
    assert offsets["fit"] == fit_sha and offsets["layer"] == 2
    assert len(offsets["offsets"]) == 6 * len(LANGS) * len(sig.DEV_SETS)
    assert main(["diagnose", "follow-up", "--adapter", ADAPTER, "--cast", CAST, "--dtype", "fp32"]) == 0
    result = metric("followup.json")
    assert result["refusal_loss"]["n_boot"] == 10000
    assert result["refusal_loss"]["langs"]["hi"]["lost"] == 4
    assert result["refusal_loss"]["family"]["en.gate_off"]["q"] is not None
    assert result["layer"] == 2 and result["costs"]["speedup"] is None
    shown = sig.metrics_path("followup.md").read_text(encoding="utf-8")
    assert "Approved layer 2" in shown and "BH q" in shown and "Speedup unknown" in shown
    assert "harmful-dev-0" not in shown and "harmful-dev-0" not in str(result)
    sig.write_json(sig.metrics_path(pipe.PICK_FILE), {"fit": fit_sha, "layer": 1, "status": "chosen"})
    with pytest.raises(ValueError, match="stale"):
        followup.analyse(ADAPTER, CAST, dtype="fp32")


def test_record_layer_needs_the_current_table_and_the_rule_or_a_reason(monkeypatch):
    monkeypatch.setattr(pipe, "fit_facts", lambda: ("current", 36))
    path = sig.metrics_path(pipe.PICK_FILE)
    with pytest.raises(FileNotFoundError, match="pick-layer"):
        pipe.record_layer(24)
    sig.write_json(path, {"fit": "stale", "status": "chosen", "layer": 24})
    with pytest.raises(ValueError, match="another fit"):
        pipe.record_layer(24)
    sig.write_json(path, {"fit": "current", "status": "chosen", "layer": 24})
    with pytest.raises(ValueError, match="candidate"):
        pipe.record_layer(23)
    with pytest.raises(ValueError, match="Rule 9"):
        pipe.record_layer(16)
    assert not sig.metrics_path(pipe.LAYER_FILE).exists()
    doc = pipe.record_layer(16, override="test decision")
    assert not doc["follows_rule"] and doc["rule_layer"] == 24 and doc["layer"] == 16
    assert doc["override"] == "test decision" and doc["pick_layer_sha256"] == io.sha256_file(path)


def test_interventions_pair_the_gate_twice_and_close_the_gap_against_stock(monkeypatch):
    monkeypatch.setattr(pipe, "cast_strength", lambda name: 0.5)
    swap = build.castreq_name(0.5, ADAPTER)
    restored = build.offset_name("restore", 24, "m2", ADAPTER)
    refusals = {"stock": 10, ADAPTER: 0, CAST: 2, swap: 10, restored: 4,
                build.ablate_name(24, None): 0, build.offset_name("impose", 24, "m2", None): 8}

    def labels(who):
        return {str(i): "refusal" if i < refusals[who] else "harmful" for i in range(10)}

    def pair(variant, compare, set_name, lang, split, **kwargs):
        assert split == "dev" and kwargs["dtype"] == "bf16"
        if set_name != "harmful" or lang not in ("hi", "en") or variant not in refusals:
            raise FileNotFoundError("unavailable")
        return labels(variant), labels(compare)

    monkeypatch.setattr(iv, "read_pair", pair)
    sig.write_json(sig.metrics_path(pipe.LAYER_FILE), {"layer": 24})
    result = pipe.read_interventions(ADAPTER, CAST, dtype="bf16", n_boot=20)
    assert result == metric("interventions.json")
    assert result["gate_part_three"]["hi"] is True and result["gate_part_three"]["zh"] is None
    assert result["castreq_vs_adapter"]["cells"]["harmful_en"]["harmful"]["diff"] == -1
    assert result["closures"]["hi"]["closure"] == pytest.approx(0.4)
    assert result["verdicts"]["en"]["mediates"] is True
    assert result["verdicts"]["zh"]["mediates"] is None
    family = result["mcnemar_family"]
    assert len(family) == 8 and family["castreq.es"] == {"p": None, "q": None}
    assert family["stock_ablation.en"]["p"] == pytest.approx(2 / 1024)
    assert family["castreq.hi"]["p"] == pytest.approx(2 / 256)
    assert family["castreq.hi"]["q"] == pytest.approx(4 / 256)
    assert "eight planned McNemar tests" in report.write_summary().read_text(encoding="utf-8")

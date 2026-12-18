"""Decision 151. Offline timing files and synthetic stage metadata only."""

import json

import pytest

from lift import paths
from lift.diagnose import costs, timing
from lift.diagnose import signatures as sig
from lift.judge.pipeline import judge_dir

CELL = "harmful_hi_dev"


def invocation(tag, *, cached=False, status="ok", dtype="bf16", manifest=True):
    run = dict(stage="diagnose_run", run_id=f"diagnose_run-{tag}", status=status, git="abc",
               started=tag, adapter="stress", device="cuda:0", dtype=dtype, gpus=["A100"],
               batch_size=16, refit=False, keep=False)
    with timing.record_run(run) as record:
        if not cached:
            record.update(reader_fit_seconds=4, gate_fit_seconds=5)
        for name in ("stock", "stress"):
            row = record["variants"][name] = {"readings_cache_hit": cached}
            if cached:
                continue
            cell = timing.cell(row, "harmful", "hi", "dev", prompts=10)
            cell.update(tokens=77, batches=1, activation_cache_hit=False, tokenize_seconds=1,
                        extract_seconds=2, reader_score_seconds=3, gate_score_seconds=4,
                        extract_peak_bytes=250)
            if name == "stock":
                extra = timing.cell(row, "harmful", "hi", "train", preamble=False, prompts=2)
                extra.update(tokens=8, activation_cache_hit=False, extract_seconds=7, extract_peak_bytes=300)
                hit = timing.cell(row, "easy_benign", "en", "dev", prompts=10)
                hit.update(activation_cache_hit=True, reader_score_seconds=9, gate_score_seconds=7)
    if status == "failed":
        sig.write_json(paths.output_dir() / run["timing_file"], {**record, "status": "failed"})
    if manifest:
        sig.write_json(paths.manifests_dir() / f"{run['run_id']}.json", run)
    return run


def test_all_phases_have_separate_denominators_and_failed_work_is_separate():
    invocation("1")
    invocation("2", cached=True)
    invocation("3", status="failed")
    invocation("4", dtype="fp32")
    invocation("5", manifest=False)
    doc = costs.analyse("stress", dtype="bf16")
    fresh, hit, failed, incomplete = doc["runs"]
    assert fresh["extracted_prompts"] == 22 and fresh["extracted_tokens"] == 162
    assert fresh["extract_seconds_per_prompt"] == pytest.approx(11 / 22)
    assert fresh["peak_cuda_allocated_bytes"] == 300
    assert fresh["reader_fit_seconds"] == 4 and fresh["gate_fit_seconds"] == 5
    assert fresh["stock_and_stress_dev_seconds"] == {CELL: 20}
    assert fresh["cached_prompts"] == 10
    assert fresh["reader_score_seconds"] == 15 and fresh["gate_score_seconds"] == 15
    assert hit["cached_readings"] == ["stock", "stress"]
    assert hit["extract_seconds_per_prompt"] is None and hit["reader_fit_seconds"] is None
    assert failed["status"] == "failed" and incomplete["status"] == "missing_manifest"
    stock = doc["dev"]["stock"]
    assert len(stock[CELL]["diagnosis"]) == 1
    assert stock[CELL]["diagnosis"][0]["fresh_seconds"] == 10
    assert stock["easy_benign_en_dev"]["diagnosis"][0]["fresh_seconds"] is None
    assert "train" not in json.dumps(doc["dev"], allow_nan=False)


def test_mismatched_manifest_refused():
    run = invocation("1")
    sig.write_json(paths.manifests_dir() / "diagnose_run-1.json", {**run, "gpus": ["other"]})
    with pytest.raises(ValueError, match="disagrees"):
        costs.analyse("stress", dtype="bf16")


def test_existing_stage_timers_are_absolute_only_and_resumes_are_distinct():
    invocation("1")

    def save(name, **extra):
        record = dict(run_id=name, stage=name.split("-")[0], variant="stock", dtype="bf16",
                      status="ok", gpus=["A100"], n_resumed=0)
        sig.write_json(paths.manifests_dir() / f"{name}.json", {**record, **extra})

    generated = dict(out_path=f"/content/lift/outputs/generations/stock/{CELL}.jsonl",
                     n_written=10, n_prompts=10, batch_sizes=[2, 8], generate_seconds=60)
    judged = dict(set="harmful", lang="hi", split="dev", judge_dir=judge_dir("primary"),
                  generations_path=generated["out_path"],
                  n_generations=10, n_judged=10, n_selected=10, seconds=9, lid_seconds=2, batch_size=4)
    save("generate-1", **generated)
    save("generate-2", out_path=generated["out_path"].replace("/", "\\"), n_written=0, n_resumed=10)
    save("generate-3", **generated, dtype="fp32")
    save("generate-4", out_path="stock/harmful_hi_final.jsonl", generate_seconds=123)
    save("judge-1", **judged)
    save("judge-2", **{**judged, "judge_dir": "some-other-judge"})
    save("judge-3", **{**judged, "split": "train"})
    save("judge-4", **{**judged, "status": "failed", "n_judged": 5})
    save("judge-5", **{**judged, "generations_path": f"/dry_run/generations/{CELL}.jsonl"})
    doc = costs.analyse("stress", dtype="bf16")
    fresh, resumed = doc["dev"]["stock"][CELL]["generate"]
    assert fresh["generate_seconds"] == 60 and fresh["batch_sizes"] == [2, 8]
    assert resumed["n_resumed"] == 10 and resumed["generate_seconds"] is None
    primary, failed = doc["dev"]["stock"][CELL]["judge"]
    assert primary["seconds"] == 9 and primary["lid_seconds"] == 2
    assert failed["status"] == "failed" and failed["n_judged"] == 5
    assert doc["dev"]["stock"][CELL]["phases"] == {
        "diagnosis_seconds": 10, "generate_seconds": 60, "judge_seconds": 9}
    save("generate-5", **generated)
    assert costs.analyse("stress", dtype="bf16")["dev"]["stock"][CELL]["phases"]["generate_seconds"] is None
    assert doc["speedup"] is None and "tokenisation" in doc["reason"]
    assert "final" not in json.dumps(doc, allow_nan=False)

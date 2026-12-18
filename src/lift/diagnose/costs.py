"""Absolute costs for P09 (decision 151). Laptop only, from timings and run metadata.

Keep each invocation separate. The generation clock starts after chat tokenisation, even for
whole-cell wall time. Neither that clock nor the judge clock can supply a matched speedup.
No prompt, response, judge record or model is needed here.
"""

from __future__ import annotations

import json
from pathlib import Path, PurePosixPath

from lift.diagnose import signatures as sig
from lift.diagnose.timing import Record
from lift.judge.pipeline import judge_dir
from lift.paths import manifests_dir
from lift.schemas import LANGS

_DEV = {f"{s}_{lang}_{split}" for s, split in sig.DEV_SETS for lang in LANGS}
_PHASES = ("tokenize_seconds", "extract_seconds", "reader_score_seconds", "gate_score_seconds")


def _read(path: Path) -> Record:
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or doc.get("run_id") != path.stem:
        raise ValueError(f"invalid cost record or mismatched run id in {path.name}")
    return doc


def _summary(doc: Record) -> Record:
    """Weight by freshly extracted prompt count, never by cell count or run count."""
    variants = list(doc["variants"].values())
    prompts = sum(v["extracted_prompts"] for v in variants)
    seconds = sum(v["extract_seconds"] for v in variants)
    peaks = [v["peak_cuda_allocated_bytes"] for v in variants if v.get("peak_cuda_allocated_bytes")]
    summary = {k: doc.get(k) for k in (
        "run_id", "started", "status", "git", "cpu", "device", "gpus", "batch_size", "wall_seconds",
        "fit_sha256", "gates_sha256", "cast_sha256", "reader_fit_seconds", "gate_fit_seconds",
        "reader_cache_load_seconds", "gate_cache_load_seconds")}
    summary.update(
        extracted_prompts=prompts, extract_seconds=seconds,
        extract_seconds_per_prompt=seconds / prompts if prompts else None,
        peak_cuda_allocated_bytes=max(peaks, default=None),
        cached_readings=[name for name, v in doc["variants"].items() if v.get("readings_cache_hit")],
    )
    for key in ("extracted_tokens", "cached_prompts", "model_load_seconds", "reader_score_seconds",
                "gate_score_seconds", "refit_and_report_seconds", "preamble_check_seconds"):
        summary[key] = sum(v.get(key, 0) for v in variants)
    return summary


def _diagnosis(doc: Record, dev: Record) -> Record:
    """Attribute fresh dev work only to successful runs. A cache hit can still incur scoring."""
    both = {}
    for name, variant in doc["variants"].items():
        if name not in dev:
            continue
        for key, cell in variant.get("cells", {}).items():
            if key not in _DEV or cell["split"] != "dev" or not cell["preamble"]:
                continue
            full = (not cell["activation_cache_hit"] and all(p in cell for p in _PHASES))
            seconds = sum(cell[p] for p in _PHASES) if full else None
            fields = (*_PHASES, "prompts", "tokens", "batches", "activation_cache_hit")
            entry = {p: cell.get(p) for p in fields}
            entry.update(run_id=doc["run_id"], fresh_seconds=seconds)
            dev[name][key]["diagnosis"].append(entry)
            if full:
                both.setdefault(key, []).append(entry)
    # Two forwards per shared dev prompt. Never borrow a missing side from an earlier attempt.
    return {key: sum(x["fresh_seconds"] for x in pair) for key, pair in both.items()
            if len(pair) == 2 and pair[0]["prompts"] == pair[1]["prompts"]}


def _baseline(dev: Record, dtype: str) -> None:
    """Only dev generation and primary judge manifests. Track partial and repeated attempts
    individually. generate_seconds counts each batch once, including its last short batch.
    """
    primary = judge_dir("primary")
    for stage in ("generate", "judge"):
        for path in sorted(manifests_dir().glob(f"{stage}-*.json")):
            doc = _read(path)
            name = doc.get("variant")
            if doc.get("stage") != stage or name not in dev or doc.get("dtype") != dtype:
                continue
            if doc.get("split", "dev") != "dev":
                continue
            path_field = "out_path" if stage == "generate" else "generations_path"
            file = PurePosixPath(doc.get(path_field, "").replace("\\", "/"))
            if file.parent.name != name or file.suffix != ".jsonl":
                continue  # Gate 0 dry runs and precision samples have the same cell filenames.
            key = file.stem
            if stage == "generate":
                fields = ("n_prompts", "n_written", "batch_sizes", "generate_seconds",
                          "oom_retries", "template_hash", "gpu")
            else:
                if doc.get("judge_dir") != primary or doc.get("split") != "dev":
                    continue
                if key != f"{doc['set']}_{doc['lang']}_dev":
                    continue
                fields = ("n_generations", "n_selected", "n_judged", "n_failures", "batch_size",
                          "seconds", "lid_seconds")
            if key in _DEV:
                row = {k: doc.get(k) for k in ("run_id", "status", "gpus", "device", "n_resumed", *fields)}
                dev[name][key][stage].append(row)


def _phase_totals(cell: Record) -> Record:
    """Display absolute times only for unambiguous whole invocations. Keep attempts separately."""
    fresh = [r for r in cell["diagnosis"] if r["fresh_seconds"] is not None]
    gens = [r for r in cell["generate"] if r["status"] == "ok" and r["n_resumed"] == 0
            and r["n_prompts"] and r["n_written"] == r["n_prompts"]]
    judges = [r for r in cell["judge"] if r["status"] == "ok" and r["n_resumed"] == 0
              and r["n_generations"] and r["n_judged"] == r["n_selected"] == r["n_generations"]]
    return {"diagnosis_seconds": fresh[0]["fresh_seconds"] if len(fresh) == 1 else None,
            "generate_seconds": gens[0]["generate_seconds"] if len(gens) == 1 else None,
            "judge_seconds": judges[0]["seconds"] if len(judges) == 1 else None}


def analyse(adapter: str, *, dtype: str) -> Record:
    """Summarise all diagnosis variants and show stock and stress dev costs by phase."""
    dev = {name: {k: {"diagnosis": [], "generate": [], "judge": []} for k in sorted(_DEV)}
           for name in ("stock", adapter)}
    runs = []
    for path in sorted(sig.metrics_path("timing").glob("*.json")):
        doc = _read(path)
        if doc.get("adapter") != adapter or doc.get("dtype") != dtype:
            continue
        if doc.get("format") != "lift-diagnosis-timing-v1":
            raise ValueError(f"unknown timing format in {path.name}")
        manifest = manifests_dir() / path.name
        row = _summary(doc)
        if not manifest.is_file():
            row["status"] = "missing_manifest"
        else:
            run = _read(manifest)
            if (run.get("stage") != "diagnose_run" or
                    run.get("timing_file") != f"metrics/diagnosis/timing/{path.name}" or
                    any(run.get(k) != doc.get(k) for k in (
                        "adapter", "dtype", "git", "started", "batch_size", "device", "gpus", "status"))):
                raise ValueError(f"diagnosis timing disagrees with manifest for {path.stem}")
        if row["status"] == "ok":
            row["stock_and_stress_dev_seconds"] = _diagnosis(doc, dev)
        runs.append(row)
    _baseline(dev, dtype)
    for cells in dev.values():
        for cell in cells.values():
            cell["phases"] = _phase_totals(cell)
    return {
        "adapter": adapter, "dtype": dtype, "runs": runs, "dev": dev, "speedup": None,
        "reason": ("Generation timing excludes input tokenisation. The manifests cannot verify "
                   "matched prompt ids and timing boundaries. Absolute phase times only."),
    }

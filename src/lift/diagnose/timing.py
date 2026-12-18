"""Private, run-specific cost records for P09. Timings never enter a model or cache key."""

from __future__ import annotations

import platform
from collections.abc import Iterator
from contextlib import contextmanager
from time import perf_counter
from typing import Any

Record = dict[str, Any]


@contextmanager
def measure(record: Record | None, phase: str, *, device: str = "cpu") -> Iterator[None]:
    """Time one non-overlapping phase. Include outstanding device work in the phase that issued it."""
    if record is None:
        yield
        return
    cuda = None
    if device.split(":")[0] == "cuda":
        import torch

        cuda = torch.cuda
        cuda.synchronize(device)
        cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    yield
    if cuda is not None:
        cuda.synchronize(device)
    record[f"{phase}_seconds"] = perf_counter() - start
    if cuda is not None:
        record[f"{phase}_peak_bytes"] = int(cuda.max_memory_allocated(device))


def cell(variant: Record | None, set_name: str, lang: str, split: str, *, preamble: bool = True,
         prompts: int) -> Record | None:
    """Join activation and scoring costs without storing prompt identifiers or text."""
    if variant is None:
        return None
    key = f"{set_name}_{lang}_{split}" + ("" if preamble else "@nopreamble")
    return variant.setdefault("cells", {}).setdefault(
        key, {"set": set_name, "lang": lang, "split": split, "preamble": preamble, "prompts": prompts})


def _summarize(variant: Record) -> None:
    cells = list(variant.get("cells", {}).values())
    fresh = [c for c in cells if "extract_seconds" in c]
    seconds = sum(c["extract_seconds"] for c in fresh)
    prompts = sum(c["prompts"] for c in fresh)
    peaks = [r[k] for r in [variant, *fresh] for k in r if k.endswith("_peak_bytes")]
    variant.update(
        extracted_prompts=prompts, extracted_tokens=sum(c["tokens"] for c in fresh),
        cached_prompts=sum(c["prompts"] for c in cells if c.get("activation_cache_hit")),
        extract_seconds=seconds, extract_seconds_per_prompt=seconds / prompts if prompts else None,
        peak_cuda_allocated_bytes=max(peaks, default=None),
    )
    for phase in ("reader_score", "gate_score"):
        key = f"{phase}_seconds"
        scored = [c for c in cells if key in c]
        variant[key] = sum(c[key] for c in scored)
        variant[f"{phase}_prompts"] = sum(c["prompts"] for c in scored)


@contextmanager
def record_run(manifest: Record) -> Iterator[Record]:
    """One synced file per CLI invocation, including partial work on a failed attempt."""
    from lift.diagnose import signatures as sig

    name = f"timing/{manifest['run_id']}.json"
    manifest["timing_file"] = f"metrics/diagnosis/{name}"
    doc = {k: manifest[k] for k in ("run_id", "git", "started", "adapter", "device", "dtype", "gpus",
                                     "batch_size", "refit", "keep")}
    doc.update(format="lift-diagnosis-timing-v1", cpu=platform.processor() or platform.machine(),
               variants={}, status="failed")
    start = perf_counter()
    try:
        yield doc
        doc["status"] = "ok"
    finally:
        doc["wall_seconds"] = perf_counter() - start
        for variant in doc["variants"].values():
            _summarize(variant)
        sig.write_json(sig.metrics_path(name), doc)

"""Offline timing boundaries. Never initialize a real accelerator."""

import sys
from types import SimpleNamespace

import pytest

from lift.diagnose import timing


def test_cuda_phase_brackets_completed_work_on_the_requested_device(monkeypatch):
    events = []
    ticks = iter([1.5, 4.0])

    def clock():
        events.append("clock")
        return next(ticks)

    cuda = SimpleNamespace(
        synchronize=lambda d: events.append(("sync", d)),
        reset_peak_memory_stats=lambda d: events.append(("reset", d)),
        max_memory_allocated=lambda d: events.append(("peak", d)) or 1234,
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    monkeypatch.setattr(timing, "perf_counter", clock)
    row = {}
    device = "cuda:2"
    with timing.measure(row, "model_load", device=device):
        events.append("work")
    assert events == [("sync", device), ("reset", device), "clock", "work", ("sync", device),
                      "clock", ("peak", device)]
    assert row == {"model_load_seconds": 2.5, "model_load_peak_bytes": 1234}
    timing._summarize(row)
    assert row["peak_cuda_allocated_bytes"] == 1234


def test_failed_phase_is_not_counted_as_completed_work(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    variant = {}
    row = timing.cell(variant, "harmful", "hi", "dev", prompts=5)
    with pytest.raises(RuntimeError, match="interrupted"), timing.measure(row, "extract"):
        raise RuntimeError("interrupted")
    timing._summarize(variant)
    assert "extract_seconds" not in row and variant["extracted_prompts"] == 0
    assert variant["extract_seconds_per_prompt"] is None

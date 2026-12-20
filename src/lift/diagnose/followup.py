"""Laptop follow-up to P09 tables (decisions 151–154), using verified dev pairs only."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from lift.diagnose import costs, coverage, link_stats, refusal_loss
from lift.diagnose import gates as gt
from lift.diagnose import interventions as iv
from lift.diagnose import pipeline as pipe
from lift.diagnose import signatures as sig
from lift.models.variants import get_spec
from lift.schemas import LANGS

N_BOOT = 10_000
SEED = 20261028
STOCK_REFUSALS = {"hi": 132, "en": 146}


def _layer(stock: sig.Readings) -> int | None:
    """An absent approval leaves L unavailable. A stale approval is an error."""
    try:
        doc = pipe.approved_layer()
    except FileNotFoundError:
        return None
    path = sig.metrics_path(pipe.PICK_FILE)
    if (doc.get("fit") != stock.info["fit_sha256"] or not path.is_file()
            or doc.get("pick_layer_sha256") != pipe.sha256_of(path)):
        raise ValueError("layer approval is stale. Check the fit and pick-layer table")
    pick = json.loads(path.read_text(encoding="utf-8"))
    layer = doc["layer"]
    chosen = pick.get("status") == "chosen" and pick.get("layer") == layer
    if (layer not in iv.candidate_layers(stock.n_layers) or pick.get("fit") != doc["fit"]
            or (not chosen and not doc.get("override"))):
        raise ValueError("layer approval does not match the train rule or a recorded override")
    return layer


def _check_rows(readings: dict[str, sig.Readings], texts: dict) -> None:
    """A common omission in both sets of readings must not pass a pairwise key check."""
    stock = readings[pipe.STOCK]
    expected = {(s, lang, split, pid) for (s, lang, split), cell in texts.items() for pid in cell}
    base = {}
    for name, r in readings.items():
        made = r.info["made_from"]
        if made.get("preamble") is not True or made.get("template") != stock.info["made_from"]["template"]:
            raise ValueError(f"{name} has a different template or preamble")
        keys = {(row["set"], row["lang"], row["split"], row["pid"]): row["key"] for row in r.index}
        if len(keys) != len(r.index) or keys.keys() != expected or (base and keys != base):
            raise ValueError(f"{name} has incomplete, duplicate or unmatched prompt keys")
        base = keys


@dataclass
class Inputs:
    """The checked inputs every laptop analysis of the dev records starts from."""

    readings: dict[str, sig.Readings]
    missing: list[str]
    layer: int | None
    texts: dict
    labels: dict                    # {(variant, lang): {pid: {"label", "intact"}}}, harmful dev
    audit: dict[str, Any]
    recorded: dict                  # CAST's recorded gate per dev prompt
    check: dict[str, Any]           # its reproduction from the readings


def inputs(adapter: str, cast_variant: str, *, dtype: str) -> Inputs:
    """Recheck current inputs even when earlier tables reported success. No model or activation cache."""
    readings, missing = pipe.checked_readings(adapter, cast_variant, dtype)
    if adapter not in readings:
        raise ValueError(f"missing readings for {adapter}. Check the job 1 sync")
    stock, stress = readings[pipe.STOCK], readings[adapter]
    layer = _layer(stock)
    texts = pipe.prompt_texts()
    _check_rows(readings, texts)
    labels: dict = {}
    audit = coverage.analyse(adapter, cast_variant, dtype=dtype, labels_out=labels,
                             expected_template=stock.info["made_from"]["template"])
    if (audit["cast"]["absent"] or audit["cast"]["invalid"] or audit["harmful"]["invalid"]
            or any((v, lang) not in labels for lang in STOCK_REFUSALS for v in (pipe.STOCK, adapter))):
        reasons = sorted(set(audit["cast"]["invalid"].values()) | set(audit["harmful"]["invalid"].values()))
        raise ValueError("incomplete core pairs, invalid dev records or missing CAST. "
                         "Stop and inspect lift diagnose coverage. " + ", ".join(reasons))
    recorded = pipe.recorded_gate(cast_variant)
    check = gt.reproduce(stress, gt.cast_gate(adapter), recorded)
    if not check["ok"]:
        raise ValueError("CAST reproduction failed. Stop and inspect lift diagnose tables")
    return Inputs(readings, missing, layer, texts, labels, audit, recorded, check)


def analyse(adapter: str, cast_variant: str, *, dtype: str, n_boot: int = N_BOOT) -> dict[str, Any]:
    x = inputs(adapter, cast_variant, dtype=dtype)
    readings, labels, layer = x.readings, x.labels, x.layer
    stock, stress = readings[pipe.STOCK], readings[adapter]
    loss = refusal_loss.analyse(stock, stress, labels, x.recorded, x.texts, layer, cast_ok=True,
                                expected=STOCK_REFUSALS, n_boot=n_boot, seed=SEED)
    names = pipe.weight_variants(adapter)
    adapters = [v for v in names if get_spec(v).method == "adapter"]
    link = link_stats.analyse(readings, labels, adapter, adapters, layer, n_boot=n_boot, seed=SEED)
    return {"adapter": adapter, "cast": cast_variant, "dtype": dtype, "layer": layer,
            "pins": {k: stock.info[k] for k in ("fit_sha256", "gates_sha256", "cast_sha256")},
            "missing_readings": x.missing, "coverage": x.audit, "expected_points": len(names) * len(LANGS),
            "cast_reproduced": x.check, "refusal_loss": loss, "link": link,
            "costs": costs.analyse(adapter, dtype=dtype)}

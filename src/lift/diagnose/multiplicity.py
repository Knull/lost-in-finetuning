"""The two fixed exploratory families in decision 153. Missing tests retain their slots."""

from __future__ import annotations

from typing import Any

from lift.stats.paired import benjamini_hochberg


def adjust(raw: dict[str, float | None]) -> dict[str, float | None]:
    """Reserve the missing tests at p=1 for BH only. Never display that placeholder."""
    values = benjamini_hochberg([1.0 if p is None else p for p in raw.values()])
    return {key: q if raw[key] is not None else None for key, q in zip(raw, values, strict=True)}


def intervention_family(table: dict[str, Any], castreq: str) -> dict[str, dict[str, float | None]]:
    """Only stock ablation and the gate swap vs CAST, on harmful dev. Leave raw checks intact."""
    from lift.diagnose import build
    from lift.diagnose import interventions as iv
    from lift.schemas import LANGS

    layer = table["layer"]
    ablate = build.ablate_name(layer, None) if layer is not None else None
    raw = {}
    for arm, name, langs, outcome in (("stock_ablation", ablate, iv.PRIMARY_LANGS, "refusal"),
                                      ("castreq", castreq, LANGS, "harmful")):
        for lang in langs:
            cell = iv._cell(table, name, f"harmful_{lang}") if name else None
            raw[f"{arm}.{lang}"] = cell[outcome]["mcnemar_p"] if cell else None
    corrected = adjust(raw)
    return {key: {"p": p, "q": corrected[key]} for key, p in raw.items()}

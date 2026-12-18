"""Read-only P09 dev coverage and job lines for missing harmful cells.

An existing partial or stale file needs investigation. Only an absent generation
and absent judgement together qualify for the plan. Never recreate the original
CAST sweep as part of the follow-up.
"""

from __future__ import annotations

import math
import re
from typing import Any

from lift import prompts
from lift.diagnose import pipeline as pipe
from lift.diagnose import signatures as sig
from lift.judge import pipeline as judge
from lift.models import generate
from lift.schemas import LANGS


def _check(name: str, set_name: str, lang: str, reference: str, dtype: str, *, gate: bool,
           labels_out: dict | None, expected_template: str | None) -> str | None:
    """Return 'absent', a safe reason to investigate, or None for a verified cell."""
    cell = (set_name, lang, "dev")
    gpath = generate.generations_path(name, *cell)
    jpath = judge.judgements_path(judge.judge_dir("primary"), name, *cell)
    if not gpath.exists() and not jpath.exists():
        if not prompts.load(*cell):
            return "empty dev prompt set"
        return "absent"
    if not gpath.is_file() or not jpath.is_file():
        return "incomplete generation/judgement pair"

    if name == reference:
        labels = judge.load_labels(name, *cell, dtype=dtype)
    else:
        labels, _ = judge.paired_labels(name, reference, *cell, dtype=dtype)
    if not labels:
        return "empty judged cell"
    if gate:
        for record in generate.read_generations(gpath):
            # CAST pairs with stress, which pairs with stock and hence every other harmful cell.
            if expected_template is not None and record.meta.get("template") != expected_template[:16]:
                return "generation and readings templates differ"
            sim = record.meta.get("gate_sim")
            if (not isinstance(record.meta.get("gate_fired"), bool)
                    or type(sim) not in (int, float) or not math.isfinite(sim)):
                return "missing or malformed CAST gate metadata"
    elif labels_out is not None:
        checked = pipe._label_map(name, set_name, lang, dtype)
        if {pid: r["label"] for pid, r in checked.items()} != labels:
            return "judgements changed during the audit"
        labels_out[name, lang] = checked
    return None


def analyse(adapter: str, cast_variant: str, *, dtype: str, labels_out: dict | None = None,
            expected_template: str | None = None) -> dict[str, Any]:
    """Check dev labels against stock and original CAST records against stress.

    The CAST check here is coverage only. Gate reproduction still needs the
    activation readings. Optionally return verified harmful labels to the caller.
    """
    variants = pipe.weight_variants(adapter)
    pipe._pinned_cast(adapter, cast_variant)
    if labels_out is not None:
        labels_out.clear()
    commands = []

    def audit(names: list[str], sets: list[str], reference: str, *, gate: bool) -> dict[str, Any]:
        absent = []
        invalid = {}
        verified = 0
        for name in names:
            if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name):
                raise ValueError("unsafe variant name in the dev coverage plan")
            for set_name in sets:
                missing = []
                for lang in LANGS:
                    key = f"{name}/{set_name}_{lang}_dev"
                    try:
                        reason = _check(name, set_name, lang, reference, dtype, gate=gate,
                                        labels_out=labels_out, expected_template=expected_template)
                    except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
                        # Pydantic and JSON errors can include private output text.
                        reason = f"incomplete, stale or unreadable cell or reference ({type(exc).__name__})"
                    if reason == "absent":
                        absent.append(key)
                        missing.append(lang)
                    elif reason:
                        invalid[key] = reason
                    else:
                        verified += 1
                if missing and not gate and dtype in ("bf16", "fp16"):
                    commands.append(f"lift run-dev --variant {name} --sets {set_name} "
                                    f"--langs {' '.join(missing)} --dtype {dtype}")
        return {"expected": len(names) * len(sets) * len(LANGS), "verified": verified,
                "absent": absent, "invalid": invalid}

    harmful = audit(variants, ["harmful"], pipe.STOCK, gate=False)
    cast = audit([cast_variant], [s for s, _ in sig.DEV_SETS], adapter, gate=True)
    return {"harmful": harmful, "cast": cast, "commands": commands,
            "ok": all(r["verified"] == r["expected"] for r in (harmful, cast))}

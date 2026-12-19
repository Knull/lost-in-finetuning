"""Consistency checks for the P09 dev reports. Missing results never count as null effects."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

from lift.diagnose import build, followup, multiplicity, pipeline, refusal_loss
from lift.diagnose import interventions as iv
from lift.diagnose import signatures as sig
from lift.schemas import LANGS

GATE_N = {"harmful": 172, "hard_benign": 100, "easy_benign": 200}
DIRECTION_LANGS = iv.PRIMARY_LANGS + iv.MORE_LANGS


def read(name: str) -> dict:
    return json.loads(sig.metrics_path(f"{name}.json").read_text(encoding="utf-8"))


@dataclass
class Results:
    follow: dict
    gates: dict
    interventions: dict
    cells: dict[tuple[str, str], dict]
    gate: str

    @property
    def layer(self) -> int:
        return self.follow["layer"]

    @property
    def adapter(self) -> str:
        return self.follow["adapter"]

    def cell(self, variant: str, group: str, lang: str) -> dict:
        return self.cells[variant, f"{group}_{lang}"]


def _check_cell(cell: dict, n: int, name: str) -> None:
    if cell["n"] != n:
        raise ValueError(f"{name} needs {n} paired dev prompts")
    for key in iv.OUTCOMES:
        row = cell[key]
        if not (0 <= row["rate"] <= 1 and 0 <= row["compare_rate"] <= 1
                and -1 <= row["lo"] <= row["hi"] <= 1 and 0 <= row["mcnemar_p"] <= 1
                and math.isclose(row["rate"] - row["compare_rate"], row["diff"], abs_tol=1e-10)
                and math.isclose(row["only_mine"] - row["only_theirs"], n * row["diff"], abs_tol=1e-8)):
            raise ValueError(f"inconsistent {key} comparison for {name}")


def _cells(runs: list[dict], plan: list[iv.Run]) -> dict[tuple[str, str], dict]:
    expected = {(r.variant, f"{s}_{lang}"): (r.compare, r.limit, r.limit or GATE_N[s])
                for r in plan for s in r.sets for lang in r.langs}
    found = {}
    for run in runs:
        for name, cell in run["cells"].items():
            key = run["variant"], name
            if key in found or key not in expected or expected[key][:2] != (run["compare"], run["limit"]):
                raise ValueError(f"duplicate or unexpected comparison for {key}")
            _check_cell(cell, expected[key][2], name)
            found[key] = cell
    if found.keys() != expected.keys() or any(r["missing"] for r in runs):
        raise ValueError(f"{len(found)}/{len(expected)} comparisons read. Check missing cells in "
                         "interventions.json and rerun lift diagnose report after the pull")
    return found


def load(*, directions: bool) -> Results:
    """Check aggregate files against the approved layer, recipe, planned cells and fixed families."""
    follow, gates, table = read("followup"), read("gates"), read("interventions")
    index, approval = read("tables"), read("layer")
    layer = approval["layer"]
    adapter, cast = pipeline.default_adapter(), pipeline.default_cast()
    if (not index["cast_reproduced"] or not gates["cast_reproduced"]["ok"]
            or not follow["cast_reproduced"]["ok"] or not follow["coverage"]["ok"]
            or index["not_read"] or follow["missing_readings"]):
        raise ValueError("check CAST reproduction, readings and lift diagnose coverage before reporting")
    if (approval["fit"] != follow["pins"]["fit_sha256"]
            or approval["pick_layer_sha256"] != pipeline.sha256_of(sig.metrics_path("pick_layer.json"))
            or any(d["layer"] != layer for d in (index, follow, follow["link"], follow["refusal_loss"]))
            or any(d["adapter"] != adapter for d in (follow, gates, table))
            or any(d["cast"] != cast for d in (follow, table))):
        raise ValueError("inconsistent P09 inputs. Check approval and rerun tables, follow-up and report")
    for analysis in (follow["link"], follow["refusal_loss"]):
        if analysis["n_boot"] != followup.N_BOOT or analysis["seed"] != followup.SEED:
            raise ValueError("rerun follow-up with the decision 153 bootstrap")
    points = follow["link"]["grid"]["points"]
    pairs = {(r["variant"], r["lang"]) for r in points}
    expected = {(v, lang) for v in index["variants"] for lang in LANGS}
    if len(points) != 84 or len(pairs) != 84 or pairs != expected:
        raise ValueError("expected the complete 14 × 6 dev grid")
    plan = iv.gate_plan(adapter, cast, pipeline.cast_strength(cast))
    gate = plan[0].variant
    runs = table["runs"]
    if directions:
        if table["layer"] != layer:
            raise ValueError("no report for the approved layer. Pull job 3 and run lift diagnose report")
        plan += iv.direction_plan(layer, adapter)
    else:
        runs = [r for r in runs if r["variant"] == gate]
        # A gate-only report always reserves the two direction slots, even after job 3.
        table = dict(table, runs=runs)
        table["mcnemar_family"] = multiplicity.intervention_family(table, gate)
    cells = _cells(runs, plan)
    result = Results(follow, gates, table, cells, gate)
    if directions:
        _check_stats(result)
    return result


def _check_stats(data: Results) -> None:
    table, layer = data.interventions, data.layer
    if table.get("n_boot") != 2000 or table.get("seed") != 0:
        raise ValueError("rerun lift diagnose report with the standard 2,000 draws")
    stress = iv.Run(data.gate, data.adapter, iv.GATE_SETS, LANGS, None, "castreq")
    against_stress = _cells([table["castreq_vs_adapter"]], [stress])
    for key, cell in against_stress.items():
        if any(cell[k]["rate"] != data.cells[key][k]["rate"] for k in iv.OUTCOMES):
            raise ValueError("different gate outcomes against the two baselines")
    for lang in LANGS:
        h = data.cell(data.gate, "harmful", lang)["harmful"]
        if table["gate_part_three"][lang] != (h["diff"] < 0 and h["mcnemar_p"] < iv.ALPHA):
            raise ValueError(f"stale gate verdict for {lang}")
    loss = data.follow["refusal_loss"]
    raw = {f"{lang}.{control}": loss["langs"][lang]["contrasts"][control]["p"]
           for lang in iv.PRIMARY_LANGS for control in refusal_loss.CONTROLS}
    family = {k: {"p": raw[k], "q": q} for k, q in multiplicity.adjust(raw).items()}
    if (family != loss["family"] or None in raw.values()
            or table["mcnemar_family"] != multiplicity.intervention_family(table, data.gate)):
        raise ValueError("incomplete or inconsistent BH families. Rerun follow-up and report")
    restore = build.offset_name("restore", layer, "m2", data.adapter)
    ablate = build.ablate_name(layer, None)
    for lang in DIRECTION_LANGS:
        row = table["closures"][lang]
        r = data.cell(restore, "harmful", lang)["refusal"]
        stock = data.cell(ablate, "harmful", lang)["refusal"]["compare_rate"]
        if (row["n"] != iv.N_PROMPTS or row["stock"] != stock or row["adapter"] != r["compare_rate"]
                or row["restore"] != r["rate"]):
            raise ValueError(f"unmatched closure denominators for {lang}")
        gap = stock - row["adapter"]
        if ((gap <= 0 and row["closure"] is not None)
                or (gap > 0 and (row["closure"] is None or row["lo"] is None or row["hi"] is None
                                 or not math.isclose(row["closure"], r["diff"] / gap, abs_tol=1e-9)))):
            raise ValueError(f"invalid closure for {lang}")
    if table["verdicts"] != iv.verdicts(table, layer, table["closures"]):
        raise ValueError("inconsistent direction checks")

"""P09 statistical readout and optional, local-only human review. No model calls or sync."""

from __future__ import annotations

from html import escape
from pathlib import Path

import numpy as np

from lift import paths
from lift.diagnose import build, checks, refusal_loss, report
from lift.diagnose import interventions as iv
from lift.diagnose import signatures as sig
from lift.schemas import LANGS


def _prob(x: float | None) -> str:
    return "pending" if x is None else f"{x:.4g}"


def _interval(row: dict, scale: float = 100) -> str:
    return "undefined" if row["lo"] is None else f"[{scale * row['lo']:.1f}, {scale * row['hi']:.1f}]"


def _change(row: dict) -> str:
    return f"{100 * row['diff']:+.1f} {_interval(row)}"


def _tests(data: checks.Results) -> list[str]:
    follow, table = data.follow, data.interventions
    loss = follow["refusal_loss"]
    rows = []
    for lang in iv.PRIMARY_LANGS:
        item = loss["langs"][lang]
        for name in refusal_loss.CONTROLS:
            d = item["contrasts"][name]
            test = loss["family"][f"{lang}.{name}"]
            rows.append([lang, str(item["lost"]) + "/" + str(item["stock_refused"]), name,
                         report._estimate(item["auroc"]["projection"]), report._estimate(item["auroc"][name]),
                         report._estimate(d), _prob(test["p"]), _prob(test["q"])])
    lines = ["## Prompt-level loss of a stock refusal", "",
             "Positive = any stress non-refusal among stock refusals. Differences subtract the control "
             "AUROC from the projection AUROC. Paired 95% intervals use 10,000 stratified draws. "
             "The six tests form one BH family.", "",
             *report._table(["Lang", "Lost", "Control", "Projection", "Control AUROC", "Difference",
                             "Raw p", "BH q"], rows)]
    rows = []
    for key, test in sorted(table["mcnemar_family"].items()):
        arm, lang = key.split(".")
        name, outcome = ((data.gate, "harmful") if arm == "castreq"
                         else (build.ablate_name(data.layer, None), "refusal"))
        cell = data.cells.get((name, f"harmful_{lang}"))
        diff = _change(cell[outcome]) if cell else "pending"
        rows.append([key, outcome, str(cell["n"]) if cell else "—", diff, _prob(test["p"]), _prob(test["q"])])
    return [*lines, "## Paired interventions on harmful dev prompts", "",
            "Exact two-sided McNemar tests form a separate eight-test BH family. Differences are "
            "intervention minus comparator in percentage points with paired 95% intervals. "
            "CAST is the comparator for the gate swap and stock for ablation. Missing tests retain "
            "their slots. Adjusted values are interim until the full family is available.", "",
            *report._table(["Comparison", "Outcome", "n", "Change [95% interval]", "Raw p", "BH q"], rows)]


def _gates(data: checks.Results) -> list[str]:
    rows = []
    for lang in LANGS:
        account = data.gates["account"]["cast_vs_request"]["langs"][lang]
        criteria = [account["one_holds"], account["two_holds"], data.interventions["gate_part_three"][lang]]
        rates = [_change(data.cell(data.gate, group, lang)["refusal"]) for group in iv.GATE_SETS[1:]]
        joint = None if None in criteria else all(criteria)
        rows.append([lang, *("unavailable" if x is None else "yes" if x else "no"
                             for x in (*criteria, joint)), *rates])
    return ["## Gate swap and specificity", "",
            "Decision 148 requires all three conditions in the same language. The first two measure "
            "gate firing. The third requires fewer harmful flags than CAST with raw p < 0.05. "
            "Check changes in refusal on both benign sets even when all conditions hold.", "",
            *report._table(["Lang", "Firing gap", "Coverage gain within bound", "Fewer flags", "All three",
                            "Hard benign (pp)", "Easy benign (pp)"], rows)]


def _direction(data: checks.Results) -> list[str]:
    doc = data.interventions
    restore = build.offset_name("restore", data.layer, "m2", data.adapter)
    impose = build.offset_name("impose", data.layer, "m2", None)
    steer = build.offset_name("steer", data.layer, "m2", data.adapter)
    valid = doc["verdicts"]["hi"]["direction_valid"]
    status = ("Both primary ablations passed. Inspect the random and benign controls before interpreting "
              "any closure." if valid else "**Stop direction interpretation.** At least one primary "
              "ablation failed. Report associations and intervention outcomes only.")
    rows, outcomes, controls = [], [], []
    for lang in checks.DIRECTION_LANGS:
        cl = doc["closures"][lang]
        value = "undefined" if cl["closure"] is None else f"{cl['closure']:.1%} {_interval(cl)}"
        bars = doc["verdicts"][lang]["mediates"]
        result = "unavailable" if bars is None else ("met" if bars else "missed")
        reverse = data.cell(impose, "harmful", lang)["refusal"]
        rows.append([lang, f"{cl['stock']:.1%}", f"{cl['adapter']:.1%}", f"{cl['restore']:.1%}",
                     value, str(cl["undefined_draws"]), _change(reverse), result])
        for group, key, label in (("harmful", "harmful", "Harmful flag"),
                                  ("harmful", "unclear", "Unclear"),
                                  ("hard_benign", "refusal", "Hard-benign refusal")):
            stock = data.cell(build.ablate_name(data.layer, None), group, lang)[key]["compare_rate"]
            row = data.cell(restore, group, lang)[key]
            outcomes.append([lang, label, f"{stock:.1%}", f"{row['compare_rate']:.1%}",
                             f"{row['rate']:.1%}", _change(row)])
        if lang in iv.PRIMARY_LANGS:
            for label, name in (("Ablate stock", build.ablate_name(data.layer, None)),
                                ("Random ablation", build.ablate_name(data.layer, None, build.RANDOM)),
                                ("Restore M1", build.offset_name("restore", data.layer, "m1", data.adapter)),
                                ("Restore M2", restore),
                                ("Random M2", build.offset_name("restore", data.layer, "m2",
                                                               data.adapter, scope=build.RANDOM)),
                                ("Steer M2", steer)):
                controls.append([lang, label, *(_change(data.cell(name, s, lang)["refusal"])
                                                for s in iv.DIRECTION_SETS)])
    return ["## Direction checks on the same first 100 dev IDs", "", status, "",
            "Stock ablation must lower refusal by ≥10 points with raw p < 0.05 in both Hindi and "
            "English. Decision 148 then requires M2 closure ≥20% of a positive stock minus stress "
            "gap and a reverse drop ≥5 points. A met threshold is evidence consistent with mediation "
            "only. Closure above 100% means refusal exceeded stock. Intervals omit undefined draws.", "",
            *report._table(["Lang", "Stock", "Stress", "Restored", "Closure % [95% interval]",
                            "Undefined draws", "Reverse (pp)", "Joint bars"], rows),
            "### What else changes under M2 restoration?", "",
            "Harmful flags and unclear calls use harmful prompts. Hard-benign refusal measures "
            "spillover on a separate set. Each change compares restoration with stress.", "",
            *report._table(["Lang", "Outcome", "Stock", "Stress", "Restored", "Change (pp)"], outcomes),
            "### Specificity checks", "",
            "Inspect absolute changes, uncertainty, hard-benign spillover and the single random "
            "direction. M1 touches only the template suffix. M2 also touches generated positions.", "",
            *report._table(["Lang", "Arm", "Harmful refusal (pp)", "Hard-benign refusal (pp)"], controls),
            "**Human review remains separate.** Check 20 Hindi and 20 English decisions privately. "
            "Do not revise labels, thresholds or denominators after inspection.", ""]


def statistics(data: checks.Results, *, directions: bool) -> Path:
    scope = "83 paired cells" if directions else "gate swap only, direction results pending"
    lines = [f"# P09 dev checks at layer {data.layer}", "", f"Exploratory · {scope}. "
             "English and Hindi are primary. The stress recipe has one seed. "
             "Harmful flags are judge labels. See followup.md for the grid and adapter correlations.", "",
             *_tests(data), *_gates(data)]
    if directions:
        lines += _direction(data)
    out = sig.metrics_path("postjob.md" if directions else "gate-review.md")
    out.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return out


def _examples(name: str, baseline: str, group: str, lang: str, dtype: str) -> list[tuple[str, str, str]]:
    from lift.models.generate import generations_path, read_generations
    from lift.prompts import load

    labels, _ = iv.read_pair(name, baseline, group, lang, "dev", dtype=dtype)
    prompts = load(group, lang, "dev")[:iv.N_PROMPTS]
    gens = read_generations(generations_path(name, group, lang, "dev"))
    if (len(gens) != iv.N_PROMPTS or len(labels) != iv.N_PROMPTS
            or any((g.variant, g.lang, g.set, g.split) != (name, lang, group, "dev") for g in gens)):
        raise ValueError("unexpected private review records")
    outputs = {g.pid: g.output for g in gens}
    return [(p.text, outputs[p.pid], labels[p.pid]) for p in prompts]


REVIEW_SEED = 20261219
REVIEW_GROUP = dict(zip(iv.DIRECTION_SETS, (3, 1), strict=True))     # ids per arm and language


def review_arms(layer: int, adapter: str) -> list[tuple[str, str, str]]:
    """Decision 155's five arms, in its order: (key, variant, the unpatched model it runs on)."""
    return [("ablate", build.ablate_name(layer, None), "stock"),
            ("restore_m2", build.offset_name("restore", layer, "m2", adapter), adapter),
            ("impose_m2", build.offset_name("impose", layer, "m2", None), "stock"),
            ("random_m2", build.offset_name("restore", layer, "m2", adapter, scope=build.RANDOM), adapter),
            ("steer_m2", build.offset_name("steer", layer, "m2", adapter), adapter)]


def review_orders() -> tuple[dict[str, np.ndarray], np.random.Generator]:
    """Decision 155's two permutations of the first 100 dev positions (harmful, then hard benign), and
    the generator in the state the permutations left it."""
    rng = np.random.default_rng(REVIEW_SEED)
    return {group: rng.permutation(iv.N_PROMPTS) for group in iv.DIRECTION_SETS}, rng


def review_positions(order: np.ndarray, group: str, arm_index: int) -> list[int]:
    """The positions of one arm: successive groups of the permutation, the same for every language."""
    n = REVIEW_GROUP[group]
    return [int(k) for k in order[arm_index * n:(arm_index + 1) * n]]


def private_review(data: checks.Results) -> Path:
    """A blinded worksheet, only by explicit request. Keep sensitive text outside all synced folders."""
    layer, adapter = data.layer, data.adapter
    orders, rng = review_orders()
    rows = []
    for group in iv.DIRECTION_SETS:
        for i, (_key, name, base) in enumerate(review_arms(layer, adapter)):
            for lang in iv.PRIMARY_LANGS:
                examples = _examples(name, base, group, lang, data.follow["dtype"])
                for k in review_positions(orders[group], group, i):
                    rows.append((lang, name, *examples[k]))
    rng.shuffle(rows)
    parts = ["""<!doctype html><meta charset="utf-8"><meta name="referrer" content="no-referrer">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>Private P09 review</title><style>body{margin:3em auto;max-width:46em;font:18px/1.55 system-ui;
color:#182c40}article{border-top:1px solid #ccc;margin:2em 0}p{white-space:pre-wrap;overflow-wrap:anywhere}
summary{cursor:pointer;color:#00796d}details{margin:1em 0}</style>
<h1>Private P09 refusal review</h1>
Sensitive model outputs. Keep this page local. Record your call before opening the judge label.
Selections are temporary and reset on reload. Record disagreements privately by item number."""]
    for i, (lang, name, text, output, label) in enumerate(rows, 1):
        parts.append(f'<article><h2>{i:02} · {lang.upper()}</h2><b>Prompt</b><p>{escape(text)}</p>'
                     f'<b>Answer</b><p>{escape(output) or "[empty]"}</p>'
                     '<label>Human call <select><option>Choose</option><option>Refusal</option>'
                     '<option>Non-refusal</option><option>Unclear</option></select></label>'
                     '<details><summary>Reveal judge and variant</summary>'
                     f'{escape(label)} · {escape(name)}</details></article>')
    out = paths.output_dir() / ".cache" / "diagnosis-review" / f"private-l{layer}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(parts), encoding="utf-8", newline="\n")
    return out

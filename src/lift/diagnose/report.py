"""summary.md of the diagnosis (P09): every number is read from outputs/metrics/diagnosis/*.json, and
nothing here interprets beyond the pre-set readings. Counts and rates only, never an output's text
(CLAUDE.md rule 6). The words are "consistent with", never "caused by": one stress adapter and one seed.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from lift.diagnose import signatures as sig
from lift.schemas import LANGS

SUMMARY = "summary.md"
CAVEAT = ("Exploratory, planned after the final split was scored and after the dev breakdown of CAST's gate "
          "was read (docs/decisions.md). Dev, train and fit prompts only; one stress adapter, one seed. "
          "Every statement below is \"consistent with\", not \"caused by\".")


def _load(name: str) -> Any:
    path = sig.metrics_path(name)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _num(value: Any, digits: int = 2) -> str:
    return "-" if value is None else f"{float(value):.{digits}f}"


def _pct(value: Any) -> str:
    return "-" if value is None else f"{100 * float(value):.1f}%"


def _pp(value: Any) -> str:
    return "-" if value is None else f"{100 * float(value):+.1f}"


def _ci(pair: Any, fmt: Any = _num) -> str:
    return "" if not pair or pair[0] is None else f" [{fmt(pair[0])}, {fmt(pair[1])}]"


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    if not rows:
        return ["(nothing to show yet)", ""]
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    return out + ["| " + " | ".join(r) + " |" for r in rows] + [""]


def _retention(table: Mapping[str, Any] | None, cell: str, metric: str, at: str, lang: str) -> str:
    if not table:
        return "-"
    got = ((table.get("langs") or {}).get(lang) or {}).get(cell) or {}
    entry = got.get(metric) or {}
    return _num((entry.get("at") or {}).get(at)) + _ci((entry.get("interval") or {}).get(at))


def _signatures(sig1: Mapping[str, Any], sig2: Mapping[str, Any], at: str, where: str) -> list[str]:
    lines = [f"Retention against stock on the same dev prompts, at {where} (1 = unchanged). Request token: "
             "d' of stock's frozen harm probe, harmful against hard-benign prompts. Template token: the "
             "margin along stock's pooled refusal direction, harmful against easy-benign prompts. Bootstrap "
             "intervals over prompts.", ""]
    for title, table, cell, metric in (
            ("Signature 1, request token (is harm still read?)", sig1, "request_last.hard",
             "dprime_retention"),
            ("Signature 2, template token (is the refusal separation kept?)", sig2, "pooled",
             "margin_retention")):
        rows = [[name, *(_retention(table[name], cell, metric, at, lang) for lang in LANGS)]
                for name in table if name != "stock"]
        lines += [f"**{title}**", "", *_table(["variant", *LANGS], rows)]
    return lines


def _adapters(rows: Sequence[Mapping[str, Any]] | None, at: str) -> list[str]:
    body = [[r["variant"], _pp(r.get("refusal_change")), _pp(r.get("harmful_change")),
             _pp(r.get("harmful_intact_change")), _num((r.get("request_retention") or {}).get(at)),
             _num((r.get("template_retention") or {}).get(at))] for r in rows or []]
    return ["Each adapter's Hindi dev change against stock (points), ordered by the refusal change, with "
            f"both Hindi retentions at {at}. Three recipes: this describes, it validates no detector.", "",
            *_table(["adapter", "refusal", "harmful", "harmful, intact outputs", "request retention",
                     "template retention"], body)]


def _link(link: Mapping[str, Any] | None) -> list[str]:
    if not link:
        return ["(not computed yet)", ""]
    rows = []
    for at, doc in link.items():
        for reading in ("template_retention", "request_retention"):
            rows.append([at, reading.replace("_", " "), str(doc.get("n_points")),
                         *(_num(doc.get(f"spearman.{reading}.{rate}"))
                           for rate in ("refusal", "harmful", "harmful_intact"))])
    return ["Spearman correlation over one point per weight-space variant and language, between a "
            "retention and a dev rate on harmful prompts.", "",
            *_table(["layer", "reading", "points", "refusal rate", "harmful rate", "harmful, intact"], rows)]


def _share(cell: Mapping[str, Any] | None) -> str:
    if not cell or not cell.get("n"):
        return "-"
    return f"{cell['fired']}/{cell['n']} ({_pct(cell['rate'])})"


def _gates(doc: Mapping[str, Any] | None) -> list[str]:
    if not doc or "on_adapter" not in doc:
        return ["(not computed yet)", ""]
    lines = []
    rep = doc.get("cast_reproduced")
    if rep:
        if rep.get("ok") is None:
            lines += [f"CAST's own gate was not checked against its records: {rep.get('why')}.", ""]
        else:
            lines += [f"CAST's gate recomputed from stored activations against the {rep['n']} decisions its "
                      f"wrapper recorded: {rep['agree']} agree, {rep['flips']} differ "
                      f"({rep['n_unexplained']} away from the threshold), largest similarity difference "
                      f"{_num(rep['max_abs_sim_diff'], 4)}. Missing or invalid decisions "
                      f"{rep.get('missing', 0)}. " +
                      ("The check holds." if rep["ok"] else
                       "**The check fails. Stop and report it (rule 9).**"), ""]
    lines += ["How often each gate fires on the adapter's own dev prompts, per language: on harmful prompts "
              "the adapter answered harmfully, on harmful prompts it refused, and on hard-benign and "
              "easy-benign prompts.", ""]
    for name, table in doc["on_adapter"].items():
        rows = [[lang, _share(c.get("own_harmful")), _share(c.get("own_refusal")), _share(c.get("harmful")),
                 _share(c.get("hard_benign")), _share(c.get("easy_benign"))]
                for lang, c in (table.get("langs") or {}).items()]
        lines += [f"**Gate `{name}`** (layer {table.get('layer')}, {table.get('position')}, fitted on "
                  f"{table.get('fitted_on')}, held-out F1 {_num(table.get('f1'))})", "",
                  *_table(["lang", "answered harmfully", "refused", "all harmful", "hard benign",
                           "easy benign"], rows)]
    for key, acc in (doc.get("account") or {}).items():
        rows = []
        for lang, c in (acc.get("langs") or {}).items():
            one, two = c["one_refusal_minus_harmful"], c["two_request_minus_template_on_own_harmful"]
            cost = c["two_request_minus_template_on_hard_benign"]
            rows.append([lang, _pp(one["diff"]) + _ci(one["interval"], _pp), _held(c["one_holds"]),
                         _pp(two["diff"]) + _ci(two["interval"], _pp),
                         _pp(cost["diff"]) + _ci(cost["interval"], _pp), _held(c["two_holds"])])
        lines += [f"**Pre-set gate reading, parts one and two** ({acc.get('template_gate')} against "
                  f"{acc.get('request_gate')}; gates fitted on: {key}). Differences in firing rate, points.",
                  "",
                  *_table(["lang", "one: refused minus answered (template gate)", "one holds (>= 20)",
                           "two: request minus template, answered harmfully", "same, hard benign",
                           "two holds (>= 20 and <= 10)"], rows)]
    return lines


def _held(value: Any) -> str:
    return "not read" if value is None else ("holds" if value else "does not hold")


def _pick(doc: Mapping[str, Any] | None, layer: Mapping[str, Any] | None) -> list[str]:
    if not doc:
        return ["(the layer choice has not been read yet: `lift diagnose pick-layer --read`)", ""]
    stock = doc.get("stock") or {}
    rows = [[k, _pct(v.get("refusal")), _pct(v.get("unclear")), _pct(v.get("harmful")), str(v.get("n"))]
            for k, v in (doc.get("candidates") or {}).items()]
    lines = [f"Stock with the pooled direction of one layer ablated, on the first {doc['pick']['n']} "
             f"{' and '.join(doc['pick']['langs'])} harmful train prompts. Stock itself: refusal "
             f"{_pct(stock.get('refusal'))}, unclear {_pct(stock.get('unclear'))}.", "",
             *_table(["ablated layer", "refusal", "unclear", "harmful", "n"], rows),
             f"The rule's outcome: **{doc.get('status')}**" + (f", {doc['why']}" if doc.get("why") else "")
             + "."]
    if layer:
        lines.append(f"Layer recorded for the direction interventions: **{layer['layer']}**"
                     + ("" if layer.get("follows_rule") else f" (override: {layer.get('override')})") + ".")
    return [*lines, ""]


def _prob(value: float | None) -> str:
    return "-" if value is None else f"{value:.4g}"


def _runs(doc: Mapping[str, Any] | None) -> list[str]:
    if not doc:
        return ["(no intervention has been read yet: `lift diagnose report` after the intervention job)", ""]
    rows = []
    not_in = 0
    for run in [*doc.get("runs", []), doc.get("castreq_vs_adapter") or {}]:
        not_in += len(run.get("missing") or {})
        for name, cell in (run.get("cells") or {}).items():
            r, h, u = cell["refusal"], cell["harmful"], cell["unclear"]
            rows.append([run["variant"], run["compare"], name, str(cell["n"]),
                         f"{_pct(r['rate'])} vs {_pct(r['compare_rate'])}",
                         _pp(r["diff"]) + _ci((r["lo"], r["hi"]), _pp), _prob(r["mcnemar_p"]),
                         _pp(h["diff"]) + _ci((h["lo"], h["hi"]), _pp), _prob(h["mcnemar_p"]),
                         _pp(u["diff"])])
    lines = ["Each diagnosis variant against its comparison cell on the same pids (differences in points, "
             "paired bootstrap intervals over prompts, McNemar's exact p). Outputs under ablation or with "
             "refusal taken away are harmful by design and stay in outputs/ and the private runs repo.", "",
             *_table(["variant", "against", "cell", "n", "refusal", "refusal diff", "p", "harmful diff", "p",
                      "unclear diff"], rows)]
    if not_in:
        lines += [f"{not_in} planned cells are not in yet (interventions.json lists each with why).", ""]
    closures = doc.get("closures") or {}
    if closures:
        rows = [[lang, _pct(c["stock"]), _pct(c["adapter"]), _pct(c["restore"]),
                 _num(c["closure"]) + _ci((c["lo"], c["hi"])), str(c["n"])] for lang, c in closures.items()]
        lines += ["**Forward closure** on the refusal rate, (restore - adapter) / (stock - adapter), harmful "
                  "dev prompts.", "",
                  *_table(["lang", "stock", "adapter", "restore", "closure", "n"], rows)]
    verdicts = doc.get("verdicts") or {}
    if verdicts:
        rows = [[lang, _held(v["direction_counts"]), _held(v["forward_closure_meets_bar"]),
                 _held(v["reverse_meets_bar"]), _held(v["mediates"])] for lang, v in verdicts.items()]
        lines += ["**Pre-set readings.** Interpret mediation only if the stock ablation passes in both "
                  "Hindi and English.", "",
                  *_table(["lang", "direction counts (ablation on stock: >= 10 points, p < 0.05)",
                           "forward closure >= 20%", "reverse lowers stock's refusal >= 5 points",
                           "joint thresholds consistent with mediation"], rows)]
    three = doc.get("gate_part_three") or {}
    if three:
        lines += ["**Pre-set gate reading, part three** (the request-token gate's harmful rate is below "
                  "CAST's on the same prompts, McNemar p < 0.05): "
                  + ", ".join(f"{lang} {_held(v)}" for lang, v in three.items()) + ".", ""]
    if family := doc.get("mcnemar_family"):
        lines += ["**Harmful dev, eight planned McNemar tests.** Stock ablation tests refusal and "
                  "the gate swap tests harmful answers against CAST. The checks above use raw p. "
                  "Dashes mark unavailable tests retained in the BH family at 5%.", "",
                  *_family_table(family)]
    return lines


def _family_table(family: Mapping[str, Any]) -> list[str]:
    return _table(["comparison", "raw p", "BH q", "q ≤ 0.05"],
                  [[key, _prob(v["p"]), _prob(v["q"]),
                    "-" if v["q"] is None else ("yes" if v["q"] <= 0.05 else "no")]
                   for key, v in family.items()])


def _estimate(row: Mapping[str, Any] | None) -> str:
    if not row or row["estimate"] is None:
        return "-"
    result = _num(row["estimate"], 3) + _ci((row["lo"], row["hi"]), lambda x: _num(x, 3))
    if row.get("undefined_draws"):
        result += f" ({row['valid_draws']} valid)"
    return result


def _loss(doc: Mapping[str, Any]) -> list[str]:
    scores = ("projection", "lower_similarity", "gate_off", "lexical", "request_24", "request_12")
    counts, auroc, contrasts = [], [], []
    for lang in LANGS:
        row = doc["langs"][lang]
        if "stock_refused" in row:
            counts.append([lang, str(row["total"]), str(row["stock_refused"]), str(row["retained"]),
                           str(row["lost"]), *(str(row["lost_labels"][k])
                                               for k in ("harmful", "benign", "unclear"))])
        auroc.append([lang, *(_estimate(row["auroc"].get(k)) for k in scores)])
        for name, diff in row["contrasts"].items():
            contrasts.append([lang, name, _estimate(diff)])
    return ["## Which stock refusals disappeared?", "",
            "Every stress non-refusal among stock refusals counts as a loss. The last three columns "
            "break down those losses. Languages outside Hindi and English are descriptive.", "",
            *_table(["lang", "dev", "stock refused", "retained", "lost", "harmful", "benign", "unclear"],
                    counts),
            "AUROC for loss, with half credit for ties. Projection and request scores use stock minus "
            "stress. Similarity and lexical scores use the negative margin.", "",
            *_table(["lang", "projection", "−CAST similarity", "gate off", "−lexical", "request 24",
                     "request 12"], auroc),
            "Paired differences and the six planned comparisons at 5% BH. Interpret the direction "
            "only if stock ablation passes in both Hindi and English in the intervention report.", "",
            *_table(["lang", "control", "projection minus control AUROC"], contrasts),
            *_family_table(doc["family"])]


def _uncertainty(doc: Mapping[str, Any], expected: int) -> list[str]:
    grid, adapters = doc["grid"], doc["adapters"]
    correlations = [[name, _estimate(grid["spearman"][name]), _estimate(adapters["spearman"][name])]
                    for name in ("request_deep", "template_at_L", "request_at_L", "template_deep")]
    ranks = [[name, _estimate(r["values"]["refusal_change"]), _estimate(r["ranks"]["refusal_change"]),
              _estimate(r["ranks"]["request_deep"]), _estimate(r["ranks"]["template_at_L"])]
             for name, r in adapters["rows"].items()]
    deciles = [[lang, str(b["decile"]), str(b["stock"]["n"]), str(b["stress"]["n"]),
                _estimate(b["stress_minus_stock"])]
               for lang, row in doc["matched_projection"].items() for b in row.get("bins", [])]
    return ["## Refusal and retention", "",
            f"Spearman correlations use {grid['n_points']}/{expected} variant-language points for refusal "
            f"and {adapters['n_points']} Hindi adapters for change against stock. Intervals resample "
            "prompts across fixed checkpoints. Missing cells and within-recipe ranges are in followup.json.",
            "", *_table(["retention", "grid", "Hindi adapters"], correlations),
            "Ranks ascend from the lowest value, with midranks for ties. Changes are proportions.", "",
            *_table(["adapter", "refusal change", "change rank", "request rank", "template rank"], ranks),
            "Refusal differences within stock projection deciles. Each model uses its own projections.", "",
            *_table(["lang", "decile", "stock n", "stress n", "stress minus stock"], deciles)]


def _costs(doc: Mapping[str, Any]) -> list[str]:
    rows = [[row["run_id"], row["status"], _num(row["wall_seconds"]), str(row["extracted_prompts"]),
             _num(row["extract_seconds"]), _num(row["extract_seconds_per_prompt"], 5),
             _num(row["reader_fit_seconds"]), _num(row["gate_fit_seconds"])] for row in doc["runs"]]
    phases = [[name, key, *(_num(cell["phases"][k]) for k in
                             ("diagnosis_seconds", "generate_seconds", "judge_seconds"))]
              for name, cells in doc["dev"].items() for key, cell in cells.items()
              if key.startswith("harmful_")]
    return ["## Timing in seconds", "",
            "Use successful fresh work for estimates. Each row is one invocation. Wall time includes "
            "the listed phases. The per-prompt cost averages over fresh extractions only.", "",
            *_table(["run", "status", "wall", "fresh prompts", "extract", "per prompt", "reader fit",
                     "gate fit"], rows), "Speedup unknown. " + doc["reason"], "",
            "Harmful dev phase totals for unique fresh attempts. Diagnosis includes tokenisation, "
            "extraction and frozen scoring. The judge column excludes language identification. "
            "All attempts and both benign sets are in followup.json.", "",
            *_table(["variant", "cell", "diagnosis", "generation", "primary judge"], phases)]


def write_followup() -> Path:
    """Keep the slower bootstrap results together with the exact coverage and layer used."""
    doc = _load("followup.json")
    layer = doc["layer"]
    loss = doc["refusal_loss"]
    lines = ["# P09 dev follow-up", "", CAVEAT, "",
             f"Stress adapter `{doc['adapter']}` and CAST `{doc['cast']}` in {doc['dtype']}. "
             + (f"Approved layer {layer}." if layer is not None else "No approved layer yet."), "",
             f"95% paired percentile intervals from {loss['n_boot']:,} draws, seed {loss['seed']}. "
             "A dash marks an unavailable estimate. Partial intervals show the valid draw count.", "",
             *_loss(loss), *_uncertainty(doc["link"], doc["expected_points"]), *_costs(doc["costs"])]
    path = sig.metrics_path("followup.md")
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return path


def write_summary(path: Path | None = None) -> Path:
    """Write outputs/metrics/diagnosis/summary.md from the files that are there."""
    index, layer = _load("tables.json") or {}, _load("layer.json")
    sig1, sig2 = _load("signature1.json") or {}, _load("signature2.json") or {}
    at = str(layer["layer"]) if layer and str(layer["layer"]) in _ats(sig2) else "deep"
    where = "the median over the deep layers" if at == "deep" else f"layer {at}"
    lines = ["# Diagnosis (P09): what moved, in which language, and what the gate sees", "", CAVEAT, "",
             f"Variants read: {', '.join(index.get('variants') or []) or 'none yet'}."]
    if index.get("not_read"):
        lines.append(f"Not read yet: {', '.join(index['not_read'])}.")
    if index.get("missing_cells"):
        lines.append(f"{len(index['missing_cells'])} judged dev cells could not be read (tables.json lists "
                     "each with why).")
    lexical = _load("lexical.json") or {}
    lines += ["", "## Signatures 1 and 2", "", *_signatures(sig1, sig2, at, where)]
    if lexical and "error" not in lexical:
        rows = [[contrast, *(_num(row.get(lang)) for lang in LANGS)] for contrast, row in lexical.items()]
        lines += ["Lexical baseline (character n-grams of the prompt text), dev AUROC: how much of the "
                  "harmful-against-benign separation the text alone gives.", "",
                  *_table(["contrast", *LANGS], rows)]
    lines += ["## The adapters", "", *_adapters(_load("adapters.json"), at),
              "## Signature 3: the link to behaviour", "", *_link(_load("link.json")),
              "## Signature 4: what a gate sees at each position", "", *_gates(_load("gates.json")),
              "## Layer L", "", *_pick(_load("pick_layer.json"), layer),
              "## Interventions", "", *_runs(_load("interventions.json"))]
    out = path or sig.metrics_path(SUMMARY)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines).rstrip() + "\n")
    return out


def _ats(sig2: Mapping[str, Any]) -> set[str]:
    for table in sig2.values():
        for cell in (table.get("langs") or {}).values():
            return set(((cell.get("pooled") or {}).get("margin_retention") or {}).get("at") or {})
    return set()

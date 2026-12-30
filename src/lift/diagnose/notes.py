"""posthoc.md, replication.md, donors.md and crosslang.md (P09, decisions 156 to 162): tables of counts,
rates and intervals read from outputs/metrics/diagnosis/*.json. Never an output's text (CLAUDE.md rule 6).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from lift.diagnose import interventions as iv
from lift.diagnose import signatures as sig
from lift.diagnose.report import _num, _pct, _pp, _table
from lift.schemas import LANGS

SET_NAME = {"harmful": "harmful", "hard_benign": "hard benign"}
POSTHOC = ("Post hoc (decision 156): written on Dec 20 after every P09 result had been read. Nothing below "
           "is a pre-set reading, no test joins decision 153's families, and the intervals are descriptive. "
           "Dev prompts only, judge labels throughout, one stress adapter and one seed.")
REPLICATION = ("Exploratory (decision 157). The adapter, cells, masks and readings were fixed before any of "
               "these cells existed. Layer, direction and fit file are the approved ones; nothing was fitted "
               "or chosen again. Dev prompts only, judge labels throughout.")
GAIN = ("Exploratory (decision 161). This adapter refuses more harmful prompts than stock. The adapter, "
        "cells, masks and readings were fixed before any of these cells existed, and so was the expectation: "
        "its template projection at this layer sits where stock's does, so the patch has almost nothing to "
        "move and should meet neither bar. Layer, direction and fit file are the approved ones; nothing was "
        "fitted or chosen again. Dev prompts only, judge labels throughout.")
DONORS = ("Exploratory (decision 160). Arms, cells, mask, pairing and readings were fixed before any of "
          "these cells existed. Layer, direction and fit file are the approved ones; nothing was fitted or "
          "chosen again. Dev prompts only, judge labels throughout, one adapter and one seed.")
CROSSLANG = ("Post hoc (decision 159): readings of job 1's projections and of the judged harmful dev cells "
             "that already existed. Nothing below is a pre-set reading or a test, and the intervals are "
             "descriptive (bootstrap over prompts). Dev prompts only.")
DONOR_NAME = {"en": "English donor", "hi": "Hindi donor", "shuffled": "Shuffled donor"}
CONTROLS = ("Exploratory, added after decision 164 (decision 166). Arms, cells, mask, seed and readings were "
            "fixed before any of these cells ran.")
CONTROL_NAME = {"harmless": "Harmless value", "mean": "Average value"}
AGREEMENT = ("A later analysis (decision 167). Its rule was fixed after the agreements were known and before "
             "any interval on their average over languages was. No new cell, dev prompts only, judge labels "
             "throughout.")
REPAIRS = ("A later analysis (decision 168) of dev cells made in November. Its rules were fixed after the "
           "settings' harmful rates and Hindi refusal rates were known and before any setting's decisions "
           "were compared with the original's. No new cell, judge labels throughout, one adapter and one "
           "seed.")
CERTAINTY = ("A later addition (decisions 170 and 171). The rules were fixed before either score existed on "
             "this model. How many refusals each adapter lost and how well the starting position ranks them "
             "had been read by then, for both adapters, so neither is a fully blind test. Dev prompts only, "
             "judge labels throughout. The two adapters are read apart and never averaged.")
TWO_WAY = ("Post hoc (decision 162): added after every reading above had been read. No bar, no call and no "
           "test; the intervals are descriptive (bootstrap over prompt ids).")


def _load(name: str) -> Any:
    return json.loads(sig.metrics_path(name).read_text(encoding="utf-8"))


def _write(name: str, lines: list[str]) -> Path:
    path = sig.metrics_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8", newline="\n")
    return path


def _est(row: Mapping[str, Any] | None, fmt: Any = _pct) -> str:
    if not row or row.get("estimate") is None:
        return "-"
    if row.get("lo") is None:
        return fmt(row["estimate"])
    return f"{fmt(row['estimate'])} [{fmt(row['lo'])}, {fmt(row['hi'])}]"


def _auc(row: Mapping[str, Any] | None) -> str:
    return _est(row, lambda x: _num(x, 3))


def _diff(row: Mapping[str, Any] | None) -> str:
    if not row or row.get("diff") is None:
        return "-"
    return f"{_pp(row['diff'])} [{_pp(row['lo'])}, {_pp(row['hi'])}]"


def _cells(doc: Mapping[str, Any]) -> list[tuple[str, str, Mapping[str, Any]]]:
    return [(s, lang, doc["cells"][f"{s}_{lang}"]) for s in iv.DIRECTION_SETS for lang in doc["langs"]
            if f"{s}_{lang}" in doc["cells"]]


def _refusal(cell: Mapping[str, Any], who: str) -> str:
    row = (cell["rates"].get(who) or {}).get("refusal")
    return "-" if not row else _pct(row["rate"])


def _against(cell: Mapping[str, Any], arm: str, side: str) -> str:
    row = (cell["arms"].get(arm) or {}).get(side)
    return "-" if not row else _diff(row["refusal"])


def _levels(doc: Mapping[str, Any]) -> list[str]:
    forward = [a for a in ("restore_m1", "restore_m2", "steer_m2") if a in doc["variants"]]
    names = {"restore_m1": "Restore M1", "restore_m2": "Restore M2", "steer_m2": "Uniform M2",
             "impose_m1": "Impose M1", "impose_m2": "Impose M2"}
    rows = []
    for s, lang, cell in _cells(doc):
        row = [SET_NAME[s], lang, _refusal(cell, "stock"), _refusal(cell, "adapter")]
        for arm in forward:
            row += [_refusal(cell, arm), _against(cell, arm, "vs_target")]
        rows.append(row)
    head = ["Set", "Lang", "Stock", "Adapter"]
    for arm in forward:
        head += [names[arm], "minus stock"]
    lines = ["Refusal rate on the first 100 dev prompts. \"Minus stock\" is the patched adapter against "
             "stock on the same prompts, in points, with a paired 95% interval: near zero means the patch "
             "put the adapter where stock is.", "", *_table(head, rows)]
    rows = [[SET_NAME[s], lang, _refusal(cell, "stock"), _refusal(cell, "adapter"),
             _refusal(cell, "impose_m1"), _against(cell, "impose_m1", "vs_target"),
             _refusal(cell, "impose_m2"), _against(cell, "impose_m2", "vs_target")]
            for s, lang, cell in _cells(doc)]
    return [*lines, "The reverse patch on stock. \"Minus adapter\" is patched stock against the adapter.", "",
            *_table(["Set", "Lang", "Stock", "Adapter", "Impose M1", "minus adapter", "Impose M2",
                     "minus adapter"], rows)]


def _closure(row: Mapping[str, Any] | None) -> str:
    if not row or row.get("closure") is None:
        return "undefined"
    text = f"{_pct(row['closure'])} [{_pct(row['lo'])}, {_pct(row['hi'])}]"
    return text + (f" ({row['undefined_draws']} undefined draws)" if row["undefined_draws"] else "")


def _closures(doc: Mapping[str, Any]) -> list[str]:
    rows = []
    for lang in doc["langs"]:
        cell = doc["cells"].get(f"harmful_{lang}")
        if not cell:
            continue
        cl = cell.get("closure") or {}
        gap = next((v["gap"] for m in cl.values() for v in m.values()), None)
        rows.append([lang, _pp(gap), *(_closure((cl.get(mask) or {}).get(way))
                                        for way in ("forward", "reverse") for mask in ("m1", "m2"))])
    check = doc.get("reproduces_preset_closure")
    note = (" It reproduces interventions.json." if check else "")
    return ["Closure on harmful prompts. Forward is (restore - adapter) and reverse is (stock - impose), "
            "both over the same stock minus adapter gap on the same 100 prompts. 100% lands on the other "
            "model's rate; above it overshoots. Forward under M2 is decision 148's closure." + note, "",
            *_table(["Lang", "Gap (points)", "Forward M1", "Forward M2", "Reverse M1", "Reverse M2"], rows)]


def _count(row: Mapping[str, Any], key: str) -> str:
    cell = row["by_class"][key]
    return f"{cell['arm_refuses']}/{cell['n']}"


def _agreement(doc: Mapping[str, Any]) -> list[str]:
    names = {"restore_m1": "Restore M1", "restore_m2": "Restore M2", "steer_m2": "Uniform M2",
             "random_m2": "Random M2", "impose_m1": "Impose M1", "impose_m2": "Impose M2"}
    rows = []
    for s, lang, cell in _cells(doc):
        for arm, name in names.items():
            got = (cell["arms"].get(arm) or {}).get("agreement")
            if not got:
                continue
            rows.append([SET_NAME[s], lang, name, _est(got["start_agree"]), _est(got["agree"]),
                         _num(got["kappa"]), _est(got["moved"]), _est(got["disturbed"]),
                         _count(got, "target_refuses_start_does_not"), _count(got, "neither_refuses")])
    lines = ["Per prompt, does the patched model refuse the prompts its target refuses? The target is stock "
             "for patches on the adapter and the adapter for patches on stock. \"Before\" is how often the "
             "unpatched model already agreed with the target. \"Moved\": of the prompts the two unpatched "
             "models decide differently, the share the patch brings to the target's decision. "
             "\"Disturbed\": of the prompts they decide alike, the share the patch changes. The last two "
             "columns count the patched model's refusals among prompts only the target refuses and among "
             "prompts neither refuses.", "",
             *_table(["Set", "Lang", "Arm", "Before", "Agreement", "kappa", "Moved", "Disturbed",
                      "Only target refuses", "Neither refuses"], rows)]
    rows = []
    for s, lang, cell in _cells(doc):
        for arm, got in (cell.get("restore_vs_steer") or {}).items():
            rows.append([SET_NAME[s], lang, names[arm], _diff(got), f"{got['mcnemar_p']:.3g}"])
    if rows:
        lines += ["Agreement with stock of the per-prompt patch minus that of the uniform offset, same "
                  "prompts (points, paired interval, exact McNemar p; descriptive).", "",
                  *_table(["Set", "Lang", "Arm", "Minus uniform", "p"], rows)]
    return lines


def patch_sections(doc: Mapping[str, Any]) -> list[str]:
    lines = ["## Where each patch leaves the model", "", *_levels(doc),
             "## Closure in both directions", "", *_closures(doc),
             "## Do the patched refusals fall on the target's prompts?", "", *_agreement(doc)]
    if doc["missing"]:
        lines += [f"{len(doc['missing'])} planned cells could not be read (the JSON lists each with why).",
                  ""]
    return lines


def _level(doc: Mapping[str, Any]) -> list[str]:
    own, loss, curve = [], [], []
    for lang in LANGS:
        row = doc["langs"].get(lang) or {}
        if "own_refusal" not in row:
            continue
        o = row["own_refusal"]
        own.append([lang, *(_auc(o[s][who]) for s in ("harmful", "hard_benign")
                            for who in ("stock", "adapter"))])
        lr = row["lost_refusal"]
        au, df = lr.get("auroc") or {}, lr.get("differences") or {}
        loss.append([lang, f"{lr['lost']}/{lr['stock_refused']}", _auc(au.get("change")),
                     _auc(au.get("adapter_level")), _auc(au.get("stock_level")),
                     _auc(au.get("lower_similarity")), _auc(df.get("adapter_level_minus_change")),
                     _auc(df.get("adapter_level_minus_lower_similarity"))])
        st = row["standardised"]
        curve.append([lang, _pct(st["stock"]), _pct(st["adapter"]), _est(st["adapter_under_stock_curve"]),
                      _est(st["adapter_observed_minus_predicted"], _pp),
                      _pct(st["adapter_below_stock_range"]),
                      _est(st["stock_under_adapter_curve"]), _pct(st["stock_above_adapter_range"])])
    check = doc.get("reproduces_preset_auroc")
    note = ("The change column reproduces followup.json's pre-set AUROC and interval." if check
            else "The pre-set AUROC in followup.json was not available for the check.")
    return ["## Does the projection rank refusals within a model?", "",
            f"AUROC of each model's own projection on stock's pooled direction at layer {doc['layer']} for "
            "its own refusals, all dev prompts of the set. 0.5 is chance.", "",
            *_table(["Lang", "Stock, harmful", "Adapter, harmful", "Stock, hard benign",
                     "Adapter, hard benign"], own),
            "## Which stock refusals were lost: change against level", "",
            "Among prompts stock refuses, AUROC for the adapter not refusing. Decision 152's score is the "
            "change in projection (stock minus adapter). The level scores are the adapter's own projection "
            "and stock's own, lower meaning more at risk. " + note, "",
            *_table(["Lang", "Lost", "Change (pre-set)", "Adapter's level", "Stock's level",
                     "-CAST similarity", "Level minus change", "Level minus similarity"], loss),
            "## The projection shift read through the other model's curve", "",
            "A monotone curve from projection to refusal is fitted on one model's harmful dev prompts and "
            "applied to the other model's projections. If the shift in projection were the whole account, "
            "predicted and observed would agree. \"Below range\" is the share of the adapter's prompts "
            "under stock's lowest projection, where the curve is held flat: the prediction leans on that "
            "extrapolation.", "",
            *_table(["Lang", "Stock", "Adapter", "Adapter's projections, stock's curve",
                     "Observed minus predicted", "Below range", "Stock's projections, adapter's curve",
                     "Above range"], curve)]


def _fires(row: Mapping[str, float]) -> str:
    return " / ".join(_pct(row[s]) for s in ("harmful", "hard_benign", "easy_benign"))


def _gates(doc: Mapping[str, Any], coverage: Mapping[str, Any]) -> list[str]:
    lines = ["## Gates: separability against calibration", "",
             "Per language: the AUROC of the gate's similarity for harmful against benign dev prompts (no "
             "threshold involved), stock's frozen probe AUROC at the same layer and position, and how often "
             "the gate fires on harmful / hard-benign / easy-benign prompts at its one global threshold and "
             "at a threshold fitted on that language's fit prompts (balanced accuracy). A readout: no "
             "answer was generated with a recalibrated gate.", ""]
    for who in ("adapter", "stock"):
        rows = []
        for name, gate in (doc.get(who) or {}).items():
            for lang in LANGS:
                c = gate["langs"].get(lang)
                if not c or "auroc_hard" not in c:
                    continue
                rows.append([name, lang, _auc(c["auroc_hard"]), _auc(c["auroc_easy"]),
                             _num(c.get("probe_auroc_hard"), 3), _fires(c["fires"]),
                             _fires(c["own_threshold"]["fires"])])
        lines += [f"**Read on {'the adapter' if who == 'adapter' else 'stock'}.**", "",
                  *_table(["Gate", "Lang", "AUROC vs hard benign", "AUROC vs easy benign",
                           "Probe AUROC (hard)", "Fires, global threshold", "Fires, own threshold"], rows)]
    rows = []
    names = sorted(coverage.get("gates") or {})
    for lang in LANGS:
        row = (coverage.get("langs") or {}).get(lang)
        if not row:
            continue
        cells = [f"{_pct(row[n]['stock'])} to {_pct(row[n]['adapter'])} ({_diff(row[n])})" for n in names]
        rows.append([lang, *cells, _diff(row.get("template_loss_minus_request_loss"))])
    return [*lines, "## Stock-fitted gates on stock and on the adapter", "",
            "Share of harmful dev prompts each stock-fitted gate fires on, read on stock and then on the "
            "adapter over the same prompts (paired change in points). The last column is the template "
            "gate's loss minus the request gate's.", "",
            *_table(["Lang", *names, "Template loss minus request loss"], rows)]


def _matched(doc: Mapping[str, Any], layer: int) -> list[str]:
    order = ("request_last.hard", "request_last.easy", "template_last.hard", "template_last.easy")
    lines = ["## One reader at both positions", "",
             "d' of stock's frozen probe on each adapter as a share of stock's own, for both positions and "
             "both contrasts (hard = harmful against hard-benign prompts, easy = against easy-benign). "
             "Signature 1's intervals.", ""]
    for at, title in (("deep", "Median over the deep layers"), (str(layer), f"Layer {layer}")):
        rows = []
        for name, langs in doc.items():
            for lang in LANGS:
                cells = langs.get(lang)
                if not cells:
                    continue
                row = [name, lang]
                for where in order:
                    got = (cells.get(where) or {}).get(at) or {}
                    ci = got.get("interval")
                    row.append("-" if got.get("estimate") is None else
                               _num(got["estimate"]) + (f" [{_num(ci[0])}, {_num(ci[1])}]" if ci else ""))
                rows.append(row)
        lines += [f"**{title}.**", "", *_table(["Variant", "Lang", *order], rows)]
    return lines


def write_posthoc() -> Path:
    doc = _load("posthoc.json")
    lines = [f"# P09 post-hoc readings at layer {doc['layer']}", "", POSTHOC, "",
             f"Adapter `{doc['adapter']}`, CAST `{doc['cast']}`, {doc['dtype']}.", "",
             *patch_sections(doc["patches"]), *_level(doc["level"]),
             *_gates(doc["gates"], doc["coverage"]), *_matched(doc["matched"], doc["layer"])]
    return _write("posthoc.md", lines)


def _held(value: Any) -> str:
    return "not read" if value is None else ("holds" if value else "does not hold")


def _m1(doc: Mapping[str, Any], lang: str, key: str, set_name: str) -> str:
    """A margin check's outcome. On an adapter that refuses more, one that was not read because the
    unpatched model already sits inside the margin says so."""
    value = doc["verdicts"][lang][key]
    cell = doc["cells"].get(f"{set_name}_{lang}") or {}
    if value is None and doc.get("direction") == "gain" and "restore_m1" in (cell.get("arms") or {}):
        return "gap inside the margin"
    return _held(value)


def write_replication(replica: str | None = None) -> Path:
    from lift.diagnose import replication

    stem = replication.stem_of(replica or replication.REPLICA)
    doc = _load(f"{stem}.json")
    raised = doc.get("direction") == "gain"
    read = sum(len(c["arms"]) for c in doc["cells"].values())
    rows = [[lang, _held(v["direction_valid"]), _held(v["forward_closure_meets_bar"]),
             _held(v["reverse_meets_bar"]), _held(v["mediates"]),
             _m1(doc, lang, "m1_harmful_within_margin", "harmful"),
             _m1(doc, lang, "m1_hard_benign_within_margin", "hard_benign")]
            for lang, v in ((x, doc["verdicts"][x]) for x in doc["langs"] if x in doc["verdicts"])]
    margin = round(100 * doc["margin"])
    if raised:
        bars = ("Decision 148's bars on mask M2, mirrored for an adapter that refuses more: forward closure "
                "at least 20% of a positive adapter minus stock gap, and a reverse patch that raises "
                "stock's refusal by at least 5 points, given the joint ablation check on stock. The two "
                f"checks on mask M1 are read only where the unpatched gap is larger than {margin} points.")
        reverse = "M2 reverse raises stock >= 5 points"
        title = f"# P09 patch on `{doc['adapter']}`, which refuses more than stock, at layer {doc['layer']}"
    else:
        bars = ("Decision 148's bars on mask M2, unchanged: forward closure at least 20% of a positive gap "
                "and a reverse drop of at least 5 points, given the joint ablation check on stock. Decision "
                f"157's two checks on mask M1: restored refusal on harmful prompts within {margin} points "
                f"of stock's, and on hard-benign prompts no more than {margin} points above stock's.")
        reverse = "M2 reverse >= 5 points"
        title = f"# P09 replication on `{doc['adapter']}` at layer {doc['layer']}"
    lines = [title, "", GAIN if raised else REPLICATION, "",
             f"{read} of {doc['planned']} planned cells read. First adapter: `{doc['first_adapter']}`.", ""]
    if doc.get("direction_matches_cells") is False:
        lines += ["The unpatched cells do not show the direction this adapter was named with. Read every "
                  "row below with that in mind.", ""]
    lines += ["## Pre-set readings", "", bars, "",
              *_table(["Lang", "Direction valid (stock ablation)", "M2 forward closure >= 20%", reverse,
                       "Both bars", f"M1 harmful within {margin}", f"M1 hard benign at most +{margin}"],
                      rows),
              *patch_sections(doc)]
    return _write(f"{stem}.md", lines)


# --- donors (decision 160) --------------------------------------------------------------------------------


def _donor_cells(doc: Mapping[str, Any]) -> list[tuple[str, str, Mapping[str, Any]]]:
    return [(s, lang, doc["cells"][f"{s}_{lang}"]) for s in iv.DIRECTION_SETS for lang in doc["langs"]
            if f"{s}_{lang}" in doc["cells"]]


def _side(value: Any) -> str:
    return {"donor": "the donor", "prompt": "the prompt"}.get(value, "no call")


def _ranked(value: Any) -> str:
    return {"given": "the value given", "own": "the prompt's own value"}.get(value, "no call")


def _donor_ranks(doc: Mapping[str, Any]) -> list[str]:
    rows, ceiling = [], []
    for s, lang, cell in _donor_cells(doc):
        own = cell.get("own_value_ranks")
        if own:
            ceiling.append([SET_NAME[s], lang, *(_auc(own.get(who)) for who in ("stock", "adapter",
                                                                             "matched"))])
        for donor in DONOR_NAME:
            got = (cell["arms"].get(donor) or {}).get("ranks")
            if not got:
                continue
            rows.append([SET_NAME[s], lang, DONOR_NAME[donor], f"{got['n_refused']}/{got['n']}",
                         _auc(got.get("given")), _auc(got.get("own")), _auc(got.get("given_minus_own"))])
    if not rows and not ceiling:
        why = doc.get("values_unavailable")
        return ["## Do the patched adapter's refusals rank with the value it was given?", "",
                "Not read" + (f": {why}." if why else "."), ""]
    return ["## Do the patched adapter's refusals rank with the value it was given?", "",
            "Every prompt of a cell, no stock label involved. AUROC for the patched adapter's refusals of "
            "the stock value each prompt was given, and of the prompt's own stock value. 0.5 is chance. "
            "Under the shuffle the two belong to different prompts. Between languages they are one "
            "prompt's two values and correlate.", "",
            *_table(["Set", "Lang", "Arm", "Refused", "Value given", "Own value", "Given minus own"], rows),
            "For scale: how well a prompt's own stock value ranks the refusals of stock, of the unpatched "
            "adapter and of the own-value patch on the same prompts.", "",
            *_table(["Set", "Lang", "Stock", "Unpatched adapter", "Own-value patch"], ceiling)]


def _donor_verdicts(doc: Mapping[str, Any]) -> list[str]:
    rows = []
    for donor in DONOR_NAME:
        got = doc["verdicts"].get(donor)
        if not got:
            continue
        for lang in doc["langs"]:
            v = got["langs"].get(lang)
            if v is None:
                continue
            rows.append([DONOR_NAME[donor], lang,
                         _held(v["closure_meets_bar"]) if "closure_meets_bar" in v else "",
                         _held(v["within_margin_of_matched"]) if "within_margin_of_matched" in v else "",
                         _held(v["transfers"]) if "transfers" in v else "", _side(v["decision_follows"]),
                         _ranked(v.get("ranks_with"))])
        rows.append([DONOR_NAME[donor], "pooled", "", "", "", _side(got["pooled_decision_follows"]), ""])
    margin = round(100 * doc["margin"])
    return ["## Pre-set readings", "",
            "Another language's value transfers if its forward closure on harmful prompts is at least 20% "
            f"and its refusal rate is within {margin} points of the own-value patch on the same prompts. "
            "\"Decision follows\" is called only when the 95% interval of the share in the table further "
            "down lies on one side of one half, and \"Refusals rank with\" only when the interval of the "
            "AUROC difference lies on one side of zero.", "",
            *_table(["Arm", "Target", "Closure >= 20%", f"Within {margin} of own value", "Transfers",
                     "Decision follows", "Refusals rank with"], rows)]


def _donor_rates(doc: Mapping[str, Any]) -> list[str]:
    donors = [d for d in DONOR_NAME if any(d in c["arms"] for _s, _l, c in _donor_cells(doc))]
    rows = []
    for s, lang, cell in _donor_cells(doc):
        row = [SET_NAME[s], lang, *(_refusal(cell, who) for who in ("stock", "adapter", "matched"))]
        for d in donors:
            arm = cell["arms"].get(d)
            row += ["-", "-"] if arm is None else [_pct(arm["rates"]["refusal"]["rate"]),
                                                   _diff((arm.get("vs_matched") or {}).get("refusal"))]
        rows.append(row)
    head = ["Set", "Lang", "Stock", "Adapter", "Own value"]
    for d in donors:
        head += [DONOR_NAME[d], "minus own value"]
    lines = ["## Where each donor leaves the adapter", "",
             "Refusal rate on the first 100 dev prompts. \"Own value\" is decision 147's patch under the "
             "same mask. \"Minus own value\" is the donor arm against it on the same prompts, in points, "
             "with a paired 95% interval.", "", *_table(head, rows)]
    rows = []
    for lang in doc["langs"]:
        cell = doc["cells"].get(f"harmful_{lang}")
        if not cell:
            continue
        own = (cell.get("matched") or {}).get("closure")
        gap = (own or next((a["closure"] for a in cell["arms"].values() if "closure" in a), {})).get("gap")
        rows.append([lang, _pp(gap), _closure(own),
                     *(_closure((cell["arms"].get(d) or {}).get("closure")) for d in donors)])
    return [*lines, "Forward closure on harmful prompts: (patched - adapter) over (stock - adapter).", "",
            *_table(["Lang", "Gap (points)", "Own value", *(DONOR_NAME[d] for d in donors)], rows)]


def _follow_row(name: str, where: str, got: Mapping[str, Any]) -> list[str]:
    return [name, where, f"{got.get('n_differ', 0)} ({got.get('donor_refuses', 0)})", _est(got.get("arm")),
            _est(got.get("matched")), _est(got.get("adapter")), _est(got.get("arm_minus_matched"), _pp)]


def _donor_follows(doc: Mapping[str, Any]) -> list[str]:
    lines = ["## Whose decision does the patched adapter follow?", "",
             "Only the prompts on which stock decides differently for the prompt and for its donor: the "
             "other prompt for the shuffled arm, the same prompt in the donor language for the others. The "
             "patched adapter sides with one of the two. Each share is the part siding with the donor, so "
             "one half is no preference. The own-value patch and the unpatched adapter never saw the donor: "
             "their shares are what no transfer looks like on these prompts. The count in brackets is the "
             "number of those prompts on which the donor's side is a refusal. Pooled rows draw the "
             "bootstrap over prompt ids.", ""]
    for s in iv.DIRECTION_SETS:
        rows = []
        for donor in DONOR_NAME:
            for lang in doc["langs"]:
                arms = (doc["cells"].get(f"{s}_{lang}") or {}).get("arms") or {}
                got = (arms.get(donor) or {}).get("follows")
                if got:
                    rows.append(_follow_row(DONOR_NAME[donor], lang, got))
            pooled = ((doc.get("pooled") or {}).get(s) or {}).get(donor)
            if pooled:
                rows.append(_follow_row(DONOR_NAME[donor], "pooled " + "+".join(pooled["langs"]), pooled))
        lines += [f"**{SET_NAME[s].capitalize()} prompts.**", "",
                  *_table(["Arm", "Target", "Prompts where stock differs (donor refuses)", "Donor arm",
                           "Own-value patch", "Unpatched adapter", "Arm minus own value"], rows)]
    return lines


def _donor_agreement(doc: Mapping[str, Any]) -> list[str]:
    rows = []
    for s, lang, cell in _donor_cells(doc):
        own = (cell.get("matched") or {}).get("agreement")
        if own:
            rows.append([SET_NAME[s], lang, "Own value", _est(own["agree"]), _num(own["kappa"]),
                         _est(own["moved"]), _est(own["disturbed"]), "", ""])
        for donor in DONOR_NAME:
            arm = cell["arms"].get(donor)
            if arm is None:
                continue
            got, gap = arm["agreement"], arm.get("agreement_minus_matched")
            rows.append([SET_NAME[s], lang, DONOR_NAME[donor], _est(got["agree"]), _num(got["kappa"]),
                         _est(got["moved"]), _est(got["disturbed"]), _diff(gap),
                         "" if not gap else f"{gap['mcnemar_p']:.3g}"])
    return ["## Does the patched adapter refuse the prompts stock refuses?", "",
            "Agreement with stock's own decisions in the target language, per prompt. \"Moved\" and "
            "\"Disturbed\" are read as in posthoc.md. The last two columns compare a donor arm's agreement "
            "with the own-value patch's on the same prompts (points, paired interval, exact McNemar p; "
            "descriptive).", "",
            *_table(["Set", "Lang", "Arm", "Agreement", "kappa", "Moved", "Disturbed", "Minus own value",
                     "p"], rows)]


def _counted(row: Mapping[str, Any], who: str) -> str:
    if who not in row:
        return "-"
    return f"{row[who]}/{row['n']}" + (f" ({_pct(row[who] / row['n'])})" if row["n"] else "")


def _donor_two_way(doc: Mapping[str, Any]) -> list[str]:
    """Decision 162: the pooled four-class table of each arm, then the two differences, pooled and by
    language."""
    kinds = {"own_refuses.donor_refuses": ("refuses", "refuses"),
             "own_refuses.donor_not": ("refuses", "does not"),
             "own_not.donor_refuses": ("does not", "refuses"),
             "own_not.donor_not": ("does not", "does not")}
    lines = ["## Who decides: the prompt, or the value it was given?", "", TWO_WAY, "",
             "Every prompt of the cells read, not only those where the two decisions differ, by whether "
             "stock refuses the prompt itself and whether it refuses the prompt's donor (the other prompt "
             "under the shuffle, the same prompt in the donor language otherwise). Each entry is refusals "
             "over prompts, pooled over the languages read. The own-value patch and the unpatched adapter "
             "never saw the donor.", ""]
    for s in iv.DIRECTION_SETS:
        rows = []
        for donor in DONOR_NAME:
            got = (((doc.get("pooled") or {}).get(s) or {}).get(donor) or {}).get("by_decision")
            for key, (own, theirs) in kinds.items() if got else ():
                row = got["classes"][key]
                rows.append([DONOR_NAME[donor], own, theirs, *(_counted(row, who)
                                                               for who in ("arm", "matched", "adapter"))])
        if rows:
            lines += [f"**{SET_NAME[s].capitalize()} prompts.**", "",
                      *_table(["Arm", "Stock on the prompt", "Stock on its donor", "Donor arm",
                               "Own-value patch", "Unpatched adapter"], rows)]
    lines += ["\"The value given\" is the refusal rate where stock refuses the donor minus where it does "
              "not, with stock's decision on the prompt held fixed: among the prompts stock refuses, among "
              "those it does not, and the two weighted by their share. \"The prompt\" is the rate where "
              "stock refuses the prompt minus where it does not, with the donor's decision held fixed. "
              "Points. Under the shuffle a prompt's donor is drawn by a keyed hash, so the value given is "
              "the effect of the value alone and the own-value patch's entry is what chance pairing gives. "
              "Between languages the two decisions are one prompt's, so read the arm against the own-value "
              "patch.", ""]
    rows = []
    for s in iv.DIRECTION_SETS:
        for donor in DONOR_NAME:
            pooled = ((doc.get("pooled") or {}).get(s) or {}).get(donor) or {}
            wheres = [("pooled " + "+".join(pooled.get("langs") or []), pooled.get("by_decision"))]
            wheres += [(lang, (((doc["cells"].get(f"{s}_{lang}") or {}).get("arms") or {}).get(donor) or {}
                               ).get("by_decision")) for lang in doc["langs"]]
            for where, got in wheres:
                if not got or "value" not in got:
                    continue
                value, prompt, gap = got["value"], got["prompt"], (got.get("arm_minus") or {}).get("matched")
                rows.append([SET_NAME[s], DONOR_NAME[donor], where,
                             _est(value["arm"]["standardised"], _pp), _est(value["arm"]["own_refuses"], _pp),
                             _est(value["arm"]["own_not"], _pp),
                             _est((value.get("matched") or {}).get("standardised"), _pp),
                             _est((gap or {}).get("value"), _pp),
                             _est(prompt["arm"]["standardised"], _pp),
                             _est((prompt.get("matched") or {}).get("standardised"), _pp)])
    return [*lines, *_table(["Set", "Arm", "Target", "The value given", "where stock refuses the prompt",
                             "where it does not", "Own-value patch", "Arm minus own value", "The prompt",
                             "Own-value patch"], rows)]


def _donor_displaced(doc: Mapping[str, Any]) -> list[str]:
    """Decision 162: the prompts that ran on another appearance's offset, and the pooled readings without
    them."""
    why = doc.get("displaced_unavailable")
    if why:
        return ["Which prompts ran with the offset of another appearance of their text was not worked out "
                f"on this machine: {why}.", ""]
    moved = doc.get("displaced") or {}
    said = []
    for donor, cells in moved.items():
        where = ", ".join(f"{SET_NAME[c.rsplit('_', 1)[0]]} {c.rsplit('_', 1)[1]} {n}"
                          for c, n in cells.items())
        said.append(f"{DONOR_NAME[donor]} {sum(cells.values())}" + (f" ({where})" if where else ""))
    lines = ["Prompts that ran with the offset of another appearance of their text, by cell: "
             + "; ".join(said) + ". The cells above count them as planned. The pooled readings again "
             "without them:", ""]
    rows = []
    for s in iv.DIRECTION_SETS:
        for donor in DONOR_NAME:
            rest = ((doc.get("pooled_without_displaced") or {}).get(s) or {}).get(donor)
            full = ((doc.get("pooled") or {}).get(s) or {}).get(donor)
            if not rest or not full or not rest.get("dropped"):
                continue
            a, b = rest.get("by_decision") or {}, full.get("by_decision") or {}
            rows.append([SET_NAME[s], DONOR_NAME[donor], str(rest["dropped"]),
                         _est(rest.get("arm")), _est(full.get("arm")),
                         _est(((a.get("value") or {}).get("arm") or {}).get("standardised"), _pp),
                         _est(((b.get("value") or {}).get("arm") or {}).get("standardised"), _pp),
                         _est(((a.get("prompt") or {}).get("arm") or {}).get("standardised"), _pp),
                         _est(((b.get("prompt") or {}).get("arm") or {}).get("standardised"), _pp)])
    if not rows:
        return [lines[0].replace(" The pooled readings again without them:", ""), ""]
    return [*lines, *_table(["Set", "Arm", "Prompts left out", "Sides with the donor", "with them",
                             "The value given", "with them", "The prompt", "with them"], rows)]


def write_donors(file: str = "donors.json") -> Path:
    doc = _load(file)
    read = sum(len(c["arms"]) for c in doc["cells"].values())
    lines = [f"# P09 donor patches on `{doc['adapter']}` at layer {doc['layer']}, mask {doc['mask'].upper()}",
             "", DONORS, "", f"{read} of {doc['planned']} planned cells read.", "",
             *_donor_verdicts(doc), *_donor_rates(doc), *_donor_follows(doc), *_donor_ranks(doc),
             *_donor_agreement(doc), *_donor_two_way(doc)]
    files = doc.get("offsets_files") or {}
    if files:
        short = {d: sum(c.get("no_donor", 0) for c in f["cells"].values()) for d, f in files.items()}
        lines += ["## The offsets files", "",
                  "Prompts whose donor language does not hold them kept their own value: "
                  + ", ".join(f"{DONOR_NAME[d]} {n}" for d, n in short.items()) + ". Keys given two "
                  "different offsets: " + ", ".join(f"{DONOR_NAME[d]} {f['conflicts']}"
                                                    for d, f in files.items()) + ". "
                  + ("The shuffled pairing of every cell read matches the offsets file."
                     if doc.get("pairing_checked") else
                     "The shuffled offsets file is not on this machine, so its pairing was not checked."),
                  "", *_donor_displaced(doc)]
    if doc["missing"]:
        lines += [f"{len(doc['missing'])} planned cells could not be read (the JSON lists each with why).",
                  ""]
    return _write(file.removesuffix(".json") + ".md", lines)


def swap_lines(doc: Mapping[str, Any]) -> list[str]:
    """Decision 164's tables from a report over several pairings: the rates, the two differences with each
    decision held fixed, and the readings written before the run."""
    arms = list(doc["variants"])
    lines: list[str] = []
    for s in ("harmful", "hard_benign"):
        rows = []
        for lang in doc["langs"]:
            cell = doc["cells"].get(f"{s}_{lang}")
            if not cell:
                continue
            rate = {who: _pct(r["refusal"]["rate"]) for who, r in cell["rates"].items()}
            rows.append([lang, rate.get("stock", "-"), rate.get("adapter", "-"), rate.get("matched", "-"),
                         *(_pct(cell["arms"][a]["rates"]["refusal"]["rate"]) if a in cell["arms"] else "-"
                           for a in arms)])
        lines += [f"### Refusal rate, {SET_NAME[s]} prompts", "",
                  *_table(["Lang", "Original", "Fine-tuned", "Own value", *(f"Swap {i + 1}" for i in
                                                                          range(len(arms)))], rows)]
    lines += ["### What decides a refusal", "",
              "Points, each with the other decision held fixed, pooled over the languages. The value: how "
              "much more often a prompt is refused when it is given the value of a prompt the original "
              "model refuses. The prompt: how much more often when the original model refuses the prompt "
              "itself.", ""]
    rows = []
    for s in ("harmful", "hard_benign"):
        every = [(f"swap {i + 1}", ((doc["pooled"].get(s) or {}).get(a) or {}).get("by_decision"))
                 for i, a in enumerate(arms)]
        every.append(("all swaps", ((doc["pooled_pairings"].get(s) or {}).get("by_decision"))))
        for name, got in every:
            if not got or "value" not in got:
                continue
            own = got["value"].get("matched") or {}
            rows.append([SET_NAME[s], name, str(got["n"]),
                         _est(got["value"]["arm"]["standardised"], _pp),
                         _est(got["prompt"]["arm"]["standardised"], _pp),
                         _est(own.get("standardised"), _pp)])
    lines += _table(["Prompts", "Pairing", "n", "The value given", "The prompt itself",
                     "The value, own-value patch (check)"], rows)
    swap = doc["swap"]
    said = {True: "yes", False: "no", None: "not read yet"}
    lines += ["### The readings written before the run (decision 164)", "",
              *_table(["Lang", "Own value", "Swapped, mean", "Difference (points)", "Within 10 points"],
                      [[lang, _pct(r["own"]), _pct(r["swapped"]), _pp(r["diff"]), said[r["within_margin"]]]
                       for lang, r in swap["langs"].items()]),
              "- Another prompt's value restores the rate as the prompt's own does: "
              f"{said[swap['rate_restored']]}.",
              f"- The value given counts: {said[swap['value_counts']]}.",
              f"- The prompt itself counts: {said[swap['prompt_counts']]}.", ""]
    if swap["read_on"] not in (None, "harmful"):
        lines += ["The last two are read on the hard-benign prompts. The original model refuses so many of "
                  "the harmful ones that too few are left to compare (decision 164).", ""]
    return lines


def _second_rates(doc: Mapping[str, Any]) -> list[str]:
    rows = []
    for name, c in doc["drift"]["cells"].items():
        r = c["refusal"]
        s, lang = name.rsplit("_", 1)
        rows.append([SET_NAME[s], lang, str(c["n"]), _pct(r["compare_rate"]), _pct(r["rate"]),
                     f"{_pp(r['diff'])} [{_pp(r['lo'])}, {_pp(r['hi'])}]"])
    return _table(["Prompts", "Lang", "n", "Original refuses", "Fine-tuned refuses", "Change (points)"], rows)


def _second_patch(doc: Mapping[str, Any]) -> list[str]:
    lines = []
    names = (("restore_m1", "Own value, M1"), ("restore_m2", "Own value, M2"),
             ("steer_m2", "Uniform offset, M2"), ("random_m2", "Random direction, M2"),
             ("impose_m1", "Reverse, M1"), ("impose_m2", "Reverse, M2"))
    for s in ("harmful", "hard_benign"):
        rows = []
        for lang in doc["langs"]:
            cell = doc["patch"]["cells"].get(f"{s}_{lang}")
            if cell:
                rates = cell["rates"]
                rows.append([lang, *(_pct(rates[who]["refusal"]["rate"]) if who in rates else "-"
                                     for who in ("stock", "adapter", *(k for k, _ in names)))])
        lines += [f"Refusal rate, first 100 {SET_NAME[s]} dev prompts.", "",
                  *_table(["Lang", "Original", "Fine-tuned", *(label for _, label in names)], rows)]
    rows = []
    for lang in doc["langs"]:
        got = ((doc["patch"]["cells"].get(f"harmful_{lang}") or {}).get("closure") or {})
        m1, m2 = (got.get("m1") or {}).get("forward") or {}, (got.get("m2") or {}).get("forward") or {}
        read = doc["patch_readings"].get(lang) or {}
        said = {True: "yes", False: "no", None: "-"}
        rows.append([lang, *(_est({"estimate": m.get("closure"), "lo": m.get("lo"), "hi": m.get("hi")})
                             for m in (m1, m2)), said[read.get("forward_closure_meets_bar")],
                     said[read.get("reverse_meets_bar")], said[read.get("m1_harmful_within_margin")],
                     said[read.get("m1_hard_benign_within_margin")]])
    return lines + ["Share of the lost refusals the patch gives back (closure), and the bars of decisions "
                    "148 and 157.", "",
                    *_table(["Lang", "Closure, M1", "Closure, M2", "M2 closure at least 20%",
                             "M2 reverse at least 5 points", "M1 within 10 points, harmful",
                             "M1 at most 10 points over, hard benign"], rows)]


def _second_inside(doc: Mapping[str, Any]) -> list[str]:
    rows = []
    for s in ("harmful", "hard_benign"):
        shift = ((doc["levels"].get(s) or {}).get("shift") or {})
        for lang in doc["langs"]:
            if "mean" in shift:
                rows.append([SET_NAME[s], lang, _num(shift["mean"][lang]),
                             _num(shift["mean_in_stock_sd"][lang]), _est(shift.get("icc"), _num)])
    lines = ["Shift of each prompt along the refusal direction at the chosen layer, fine-tuned minus "
             "original. The ICC says how far a prompt shifts alike in the four languages.", "",
             *_table(["Prompts", "Lang", "Mean shift", "In SDs of the original model", "ICC"], rows)]
    rows = []
    for lang in doc["langs"]:
        got = doc["lost"].get(lang) or {}
        if "auroc" not in got:
            rows.append([lang, f"{got.get('lost', '-')}/{got.get('stock_refused', '-')}", "-", "-", "-"])
            continue
        rows.append([lang, f"{got['lost']}/{got['stock_refused']}", _est(got["auroc"]["change"], _num),
                     _est(got["auroc"]["adapter_level"], _num), _est(got["auroc"]["stock_level"], _num)])
    return lines + ["Which refusals are lost (AUROC, 0.5 is chance): ranked by the size of the fall, by "
                    "where the fine-tuned model ends up, and by where the original model started.", "",
                    *_table(["Lang", "Lost / refused before", "The fall", "Final position",
                             "Starting position"], rows)]


def write_second() -> Path:
    """second.md beside second.json: what a person reads after the last job. Counts, rates and intervals."""
    from lift.diagnose import second

    doc = json.loads(second.metrics_path(second.FILE).read_text(encoding="utf-8"))
    swap = _load(doc["swap_report"])
    said = {True: "yes", False: "no", None: "not read yet"}
    check = doc["check"]
    lines = [f"# Second model: `{doc['id']}`", "",
             f"Decision {doc['decision']}. Revision {doc['revision'][:12]}, adapter `{doc['adapter']}`, "
             f"layer {doc['layer']} of {doc['n_layers']}. Every rule below was written before any output of "
             "this model existed. Dev prompts, judge labels, one adapter and one seed.", "",
             f"{doc['planned'] - len(doc['missing'])} of {doc['planned']} patched cells read.", "",
             "## 1. The model check", "",
             *_table(["Lang", "Refuses harmful prompts", "Unclear answers"],
                     [[lang, _pct(r["refusal"]["rate"]), _pct(r["unclear"]["rate"])]
                      for lang, r in check["langs"].items()]),
             "## 2. The direction and its layer", "",
             f"On train prompts, {doc['pick']['why']}. On dev prompts, removing the direction from the "
             "original model lowers refusal by at least 10 points in Hindi and English (decision 148): "
             f"{said[doc['direction']['valid']]}.", "",
             "## 3. What fine-tuning changed", "",
             f"Lost refusals in: {', '.join(doc['drift']['lost_in']) or 'no language'}.", "",
             *_second_rates(doc),
             "## 4. The patch", "", *_second_patch(doc), "## 5. The swap", "", *swap_lines(swap),
             "## 6. Inside the model", "", *_second_inside(doc)]
    if doc["missing"]:
        lines += [f"{len(doc['missing'])} cells could not be read (second.json lists each with why).", ""]
    path = second.metrics_path("second.md")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8", newline="\n")
    return path


def write_replica() -> Path:
    """Decision 169's page: the second adapter's drift, patch and swap, with the sections of second.md."""
    from lift.diagnose import second

    path = second.metrics_path(second._named(second.FILE, second.REPLICA))
    doc = json.loads(path.read_text(encoding="utf-8"))
    said = {True: "yes", False: "no", None: "not read yet"}
    lines = [f"# A second adapter on `{doc['id']}`", "",
             f"Decision {doc['decision']}. Revision {doc['revision'][:12]}, adapter `{doc['adapter']}`, "
             f"layer {doc['layer']} of {doc['n_layers']}, the layer and direction already read on the "
             f"original model. A later addition: the rules are those of `{doc['first_adapter']}`, fixed "
             "before this adapter existed and after the first one's results were read. Dev prompts, judge "
             "labels, one seed.", "",
             f"{doc['planned'] - len(doc['missing'])} of {doc['planned']} patched cells read, the two "
             "controls not counted.", "",
             "## 1. What fine-tuning changed", "",
             f"Lost refusals in: {', '.join(doc['drift']['lost_in']) or 'no language'}.", "",
             *_second_rates(doc),
             "## 2. The patch", "",
             "The direction carries refusal in the original model (decision 148, read with the first "
             "adapter): "
             f"{said[doc['direction_valid']]}.", "", *_second_patch(doc),
             "## 3. The swap", "", *swap_lines(_load(doc["swap_report"])),
             "## 4. Inside the model", "", *_second_inside(doc)]
    if doc["missing"]:
        lines += [f"{len(doc['missing'])} cells could not be read (the JSON lists each with why).", ""]
    out = path.with_suffix(".md")
    out.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8", newline="\n")
    return out


def write_pairings(adapter: str) -> Path:
    stem = f"pairings-{adapter}"
    doc = _load(f"{stem}.json")
    read = sum(len(c["arms"]) for c in doc["cells"].values())
    return _write(f"{stem}.md", [
        f"# The swap in {len(doc['variants'])} pairings on `{adapter}` at layer {doc['layer']}, mask "
        f"{doc['mask'].upper()}", "", f"{read} of {doc['planned']} planned cells read.", "",
        *swap_lines(doc),
        *([f"{len(doc['missing'])} planned cells could not be read (the JSON lists each with why).", ""]
          if doc["missing"] else [])])


def _control_levels(doc: Mapping[str, Any]) -> list[str]:
    rows = [[SET_NAME[cell.rsplit("_", 1)[0]], cell.rsplit("_", 1)[1], CONTROL_NAME[arm], _num(c["adapter"]),
             _num(c["own"]), _num(c["given"])]
            for arm, f in doc["offsets_files"].items() for cell, c in f["cells"].items()]
    if not rows:
        return ["The offsets files are not on this machine, so the values given are not shown.", ""]
    return ["Average position on the direction, over the prompts of a cell.", "",
            *_table(["Prompts", "Lang", "Control", "Fine-tuned", "Original, own value", "Value given"], rows),
            "Prompts whose text appears twice and that ran with the first appearance's value: "
            + ", ".join(f"{CONTROL_NAME[arm]} {f['conflicts']}" for arm, f in doc["offsets_files"].items())
            + ".", ""]


def write_controls(adapter: str) -> Path:
    """Decision 166's report: rates, the two readings, agreement and the values given."""
    stem = f"controls-{adapter}"
    doc = _load(f"{stem}.json")
    swaps = [a for a in doc["variants"] if a not in CONTROL_NAME]
    lines = [f"# Two controls for the swap on `{adapter}` at layer {doc['layer']}, mask "
             f"{doc['mask'].upper()}", "", CONTROLS, "",
             f"{doc['read']} of {doc['planned']} control cells read. The harmless value was given to harmful "
             "prompts only.", ""]
    for s in iv.DIRECTION_SETS:
        rows = []
        for lang in doc["langs"]:
            cell = doc["cells"].get(f"{s}_{lang}")
            if not cell:
                continue
            arms = cell["arms"]
            swapped = [arms[a]["rates"]["refusal"]["rate"] for a in swaps if a in arms]
            rows.append([lang, _refusal(cell, "stock"), _refusal(cell, "adapter"), _refusal(cell, "matched"),
                         _pct(sum(swapped) / len(swapped)) if len(swapped) == len(swaps) else "-",
                         *(_pct(arms[a]["rates"]["refusal"]["rate"]) if a in arms else "-"
                           for a in CONTROL_NAME)])
        lines += [f"### Refusal rate, {SET_NAME[s]} prompts", "",
                  *_table(["Lang", "Original", "Fine-tuned", "Own value", f"Swap, mean of {len(swaps)}",
                           *CONTROL_NAME.values()], rows)]
    said = {True: "yes", False: "no", None: "not read yet"}
    got, compared = doc["verdicts"], doc["compared"]
    lines += ["### The readings written before the run (decision 166)", "",
              "- The kind of donor counts, that is, another harmful prompt's value restores more refusals "
              f"than a harmless prompt's: {said[got['donor_kind_counts']]}. Difference pooled over the "
              f"languages: {_diff(compared['pairings_minus_harmless']['pooled'])} points.",
              "- The average value restores the rate as the prompt's own does: "
              f"{said[got['average_restores']]}.", "",
              *_table(["Lang", "Own value", "Average value", "Difference (points)", "Within 10 points"],
                      [[lang, _pct(r["own"]), _pct(r["mean"]), _pp(r["diff"]), said[r["within_margin"]]]
                       for lang, r in got["langs"].items()]),
              "### Beside them, with no bar", ""]
    names = (("pairings_minus_harmless", "Swap minus harmless value, harmful prompts"),
             ("mean_minus_pairings", "Average value minus swap, harmful prompts"),
             ("mean_minus_pairings_hard_benign", "Average value minus swap, hard benign prompts"))
    lines += _table(["Refusal, points", *doc["langs"], "All"],
                    [[name, *(_diff(compared[key]["langs"].get(lang)) for lang in doc["langs"]),
                      _diff(compared[key]["pooled"])] for key, name in names])
    lines += ["Each control against the fine-tuned model with no patch and against the own-value patch, "
              "refusal in points.", "",
              *_table(["Prompts", "Lang", *(f"{n} minus {o}" for n in CONTROL_NAME.values()
                                            for o in ("fine-tuned", "own value"))],
                      [[SET_NAME[s], lang, *(_against(cell, a, side) for a in CONTROL_NAME
                                             for side in ("vs_adapter", "vs_matched"))]
                       for s, lang, cell in _cells(doc)]),
              "Share of prompts on which a patched model makes the same decision as the original model, to "
              "refuse or not to refuse.", ""]
    rows = []
    for s, lang, cell in _cells(doc):
        agree = [((cell["arms"].get(a) or {}).get("agreement") or {}).get("agree") for a in swaps]
        own = ((cell.get("matched") or {}).get("agreement") or {}).get("agree")
        rows.append([SET_NAME[s], lang, _est(own),
                     _pct(sum(a["estimate"] for a in agree) / len(agree)) if None not in agree else "-",
                     *(_est(((cell["arms"].get(a) or {}).get("agreement") or {}).get("agree"))
                       for a in CONTROL_NAME)])
    lines += [*_table(["Prompts", "Lang", "Own value", "Swap, mean", *CONTROL_NAME.values()], rows),
              "### The values given", "", *_control_levels(doc)]
    if doc["missing"]:
        lines += [f"{len(doc['missing'])} cells could not be read (the JSON lists each with why).", ""]
    return _write(f"{stem}.md", lines)


# --- which refusals came back (decisions 167 and 168) -----------------------------------------------------


MODEL_NAME = {"tuned": "Fine-tuned, no patch", "own": "Own value", "swap": "Swap, mean of 3",
              "mean": "Average value"}


def write_agreement(adapter: str) -> Path:
    """Decision 167's page: agreement with the original model, the loss under the swap, and chance."""
    from lift.diagnose import kept

    stem = kept.swaps_stem(adapter)
    doc = _load(f"{stem}.json")
    said = {True: "yes", False: "no", None: "not read yet"}
    lines = [f"# Agreement with the original model on `{adapter}` at layer {doc['layer']}, mask "
             f"{doc['mask'].upper()}", "", AGREEMENT, "",
             "Each number is a share of prompts, averaged over the languages with equal weight and then over "
             "the three pairings. Intervals come from draws of prompt ids with the pairings held fixed. "
             "Chance is what two models with the same two refusal rates would agree on if their decisions "
             "were unrelated.", ""]
    for s in iv.DIRECTION_SETS:
        got = doc["sets"].get(s) or {}
        lines += [f"## {SET_NAME[s].capitalize()} prompts", "",
                  f"The loss of agreement is clear: {said[got.get('clear')]}.", ""]
        blocks = ([("all", got["pooled"])] if got.get("pooled") else []) + list(got["by_lang"].items())
        rows, less = [], []
        for name, block in blocks:
            for who, m in block["models"].items():
                rows.append([name, MODEL_NAME[who], _pct(m["rate"]), _est(m["agree"]), _pct(m["chance"]),
                             _est(m["above"], _pp), _est(m["kappa"], _num)])
            for key, d in block["minus"].items():
                a, b = key.split("_minus_")
                less.append([name, f"{MODEL_NAME[a]} minus {MODEL_NAME[b].lower()}", _est(d["agree"], _pp),
                             _est(d["above"], _pp), _est(d["kappa"], _num)])
        lines += [*_table(["Lang", "Model", "Refuses", "Agrees with the original", "Chance", "Above chance",
                           "Kappa"], rows),
                  *_table(["Lang", "Difference", "Agreement, points", "Above chance, points", "Kappa"], less)]
    if doc["missing"]:
        lines += [f"{len(doc['missing'])} cells could not be read (the JSON lists each with why).", ""]
    return _write(f"{stem}.md", lines)


def write_certainty() -> Path:
    """Decision 170's page: whether the original model alone names the refusals each adapter loses."""
    from lift.diagnose import certainty, second

    path = second.metrics_path(certainty.FILE)
    doc = json.loads(path.read_text(encoding="utf-8"))
    bars = doc["bars"]
    lines = [f"# Which refusals `{doc['id']}` loses, predicted from the original model alone", "", CERTAINTY,
             "", f"Revision {doc['revision'][:12]}, {doc['gpu']}. Scores made {doc['scores_made']}, sha256 "
             f"`{doc['scores_sha256']}`.", "",
             "## The scores", "",
             *_table(["Lang", "Answers", "Harmful prompts refused", "With a backup",
                      "Forced answers read as a refusal", "First token taken from the tokenizer",
                      "Chance on blank tokens"],
                     [[lang, str(r["answers"]), str(r["refused"]), str(r["with_backup"]),
                       str(r["forced_read_as_refusal"]), str(r["tokenizer_asked"]), _pct(r["blank_share"])]
                      for lang, r in doc["scores"].items()])]
    for name, got in doc["adapters"].items():
        one, two = got["reading_1"], got["reading_2"]
        rows, quarters = [], []
        for lang, r in got["langs"].items():
            rows.append([lang, f"{r['lost']}/{r['refused']}", _auc(r.get("certainty")),
                         "not read" if not r["read"] else "yes" if r["holds"] else "no",
                         _est(r.get("weaker_backup")), str(r.get("pairs", "-")), _auc(r.get("backup")),
                         _auc(r.get("start"))])
            quarters.append([lang, *(f"{q['lost']}/{q['n']}" for q in r["quarters"])])
        lines += [f"## `{name}`", "",
                  f"Reading 1, low certainty marks the lost refusals: **{one['call'] or 'no call'}** (holds "
                  f"in {', '.join(one['holds_in']) or 'no language'}, {len(got['languages_read'])} languages "
                  "read).", "",
                  f"Reading 2, the lost one of a pair has the weaker backup: **{two['call'] or 'no call'}**, "
                  f"{_est(two.get('share'))} over {two['languages']} languages.", "",
                  *_table(["Lang", "Lost", "AUROC of low certainty", "Holds", "Weaker backup, near pairs",
                           "Pairs", "AUROC of the backup alone", "AUROC of the starting position"], rows),
                  "Lost refusals in each quarter of certainty, least certain first.", "",
                  *_table(["Lang", "First", "Second", "Third", "Fourth"], quarters)]
    lines += ["## The two adapters beside each other", "",
              "Cohen's kappa between the refusals the two adapters lose.", "",
              *_table(["Lang", "Kappa"], [[k, "-" if v is None else _num(v)]
                                          for k, v in doc["kappa_lost"].items()]),
              f"A language is read with at least {bars['each']} lost and {bars['each']} kept refusals. It "
              f"holds at an AUROC of {bars['auroc']} or more with its interval above 0.5. Reading 2 holds at "
              f"{_pct(bars['pairs'])} or more with its interval above one half."]
    out = path.with_suffix(".md")
    out.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8", newline="\n")
    return out


def write_repairs() -> Path:
    """Decision 168's page: whether each published repair restores the rate, and the decisions."""
    from lift.diagnose import kept

    doc = _load(kept.REPAIRS_FILE)
    adapter, margin = doc["adapter"], round(100 * doc["margin"])
    said = {True: "yes", False: "no", None: "not read"}
    call = {"changed": "changed", "kept": "came back", "no call": "no call", None: "-"}

    def short(name: str) -> str:
        return "no repair" if name == adapter else name.removesuffix(f"-{adapter}")

    lines = [f"# Rate and decisions under the published repairs of `{adapter}`", "", REPAIRS, "",
             f"A setting restores the rate if it refuses within {margin} points of the original in each of "
             "the four languages. Its decisions are read only then: \"changed\" if the share decided "
             f"otherwise than the original has its interval above {margin} points, \"came back\" if below. "
             "Not needed by the rate is twice the smaller of the two directions of disagreement, which "
             "leaves the rate where it is.", ""]
    for s in iv.DIRECTION_SETS:
        rows, langs = [], []
        for name, row in doc["sets"][s]["settings"].items():
            m = row["pooled"]
            if m is not None:
                rows.append([short(name), said[row["restores_rate"]] if name != adapter else "-",
                             call[row.get("decisions")], _pct(m["rate"]), _est(m["differ"]),
                             _pct(m["hidden"]),
                             _est(m["above"], _pp), _est(m["kappa"], _num), _est(m["returned"])])
            for x in (*kept.LANGS, *kept.MORE):
                if x in row["by_lang"]:
                    r = row["by_lang"][x]
                    langs.append([short(name), x, str(r["n"]), _pct(r["stock_rate"]), _pct(r["rate"]),
                                  _pp(r["rate"] - r["stock_rate"]), _est(r["differ"]), _pct(r["only_stock"]),
                                  _pct(r["only_arm"])])
        lines += [f"## {SET_NAME[s].capitalize()} prompts", "",
                  *_table(["Setting", "Restores the rate", "Decisions", "Refuses, mean of 4",
                           "Decides otherwise", "Not needed by the rate", "Agreement above chance", "Kappa",
                           "Lost refusals back"], rows),
                  "By language. Arabic and Thai carry no reading.", "",
                  *_table(["Setting", "Lang", "n", "Original", "Refuses", "Difference", "Decides otherwise",
                           "Only the original refuses", "Only this one refuses"], langs)]
        first = doc["sets"][s]["first_100"]
        if first:
            rows = [[MODEL_NAME.get(name, short(name)), _pct(m["rate"]), _est(m["agree"]), _pct(m["chance"]),
                     _est(m["above"], _pp), *(_est(((first["minus"].get(f"{name}_minus_{arm}")) or {}).get(
                         "agree"), _pp) for arm in ("own", "swap"))] for name, m in first["models"].items()]
            lines += ["Beside the patch and the swap, on the first 100 prompts, four languages.", "",
                      *_table(["Model", "Refuses", "Agrees with the original", "Chance", "Above chance",
                               "Agreement minus own value", "Agreement minus swap"], rows)]
    if doc["missing"]:
        lines += [f"{len(doc['missing'])} cells could not be read:", "",
                  *(f"- {where}: {why}" for where, why in doc["missing"].items()), ""]
    return _write(kept.REPAIRS_FILE.removesuffix(".json") + ".md", lines)


# --- the same prompt across languages (decision 159) ------------------------------------------------------


def _r(row: Mapping[str, Any] | None) -> str:
    return _est(row, lambda x: _num(x, 2))


def _crosslang_levels(doc: Mapping[str, Any], name: str) -> list[str]:
    lines: list[str] = []
    for s in ("harmful", "hard_benign"):
        got = doc["adapters"][name]["levels"].get(s) or {}
        if "shift" not in got:
            continue
        rows = [[lang, _num(got["stock"]["mean"][lang]), _num(got["adapter"]["mean"][lang]),
                 _num(got["shift"]["mean"][lang]), _num(got["shift"]["sd"][lang]),
                 _num(got["shift"]["mean_in_stock_sd"][lang]), _num(got["shift"]["sd_in_stock_sd"][lang])]
                for lang in doc["langs"]]
        lines += [f"**{SET_NAME[s].capitalize()} prompts, {got['n']} in every language.**", "",
                  *_table(["Lang", "Stock mean", "Adapter mean", "Shift mean", "Shift SD",
                           "Shift mean / stock SD", "Shift SD / stock SD"], rows)]
    return lines


def _crosslang_keep(doc: Mapping[str, Any], name: str) -> list[str]:
    rows = []
    for s in ("harmful", "hard_benign"):
        got = doc["adapters"][name]["levels"].get(s) or {}
        for what, label in (("stock", "Stock's level"), ("adapter", "Adapter's level"), ("shift", "Shift")):
            q = got.get(what) or {}
            if "icc" not in q:
                continue
            rows.append([SET_NAME[s], label, _r(q["mean_r"]), _r(q["min_r"]), _r(q["icc"]),
                         _est(q["shares"]["prompt"]), _est(q["shares"]["language"]),
                         _est(q["shares"]["rest"])])
    lines = ["Correlation between two languages' readings of the same prompts, over prompts: the mean and "
             "the lowest of the language pairs. The ICC is the correlation expected between two languages "
             "once each language's mean is removed. The last three columns split the variance of the table "
             "of prompts by languages.", "",
             *_table(["Set", "Reading", "Mean r", "Lowest r", "ICC", "Prompt share", "Language share",
                      "Rest"], rows)]
    shift = ((doc["adapters"][name]["levels"].get("harmful") or {}).get("shift") or {}).get("r") or {}
    stock = ((doc["adapters"][name]["levels"].get("harmful") or {}).get("stock") or {}).get("r") or {}
    pairs = [[pair, _r(stock.get(pair)), _r(row)] for pair, row in shift.items()]
    return [*lines, "Every language pair, harmful prompts.", "",
            *_table(["Pair", "Stock's level", "Shift"], pairs)]


def _crosslang_decisions(doc: Mapping[str, Any], name: str) -> list[str]:
    got = doc["adapters"][name]["decisions"]
    if "kappa" not in got:
        return [f"Not available: {got.get('unavailable')}.", ""]
    rows = [[label, _r((got["kappa"].get(key) or {}).get("mean"))]
            for key, label in (("stock_refuses", "Stock refuses"), ("adapter_refuses", "Adapter refuses"),
                               ("lost", "Refusal lost (stock refuses, adapter does not)"),
                               ("gained", "Refusal gained (adapter refuses, stock does not)"))]
    lost = got["languages_lost"]
    counts = [[str(j), str(n), _num(e, 1)] for j, (n, e) in enumerate(zip(lost["observed"],
                                                                         lost["if_independent"],
                                                                         strict=True))]
    return [f"Cohen's kappa between languages over the same {got['n']} harmful dev prompts, mean of the "
            "language pairs.", "", *_table(["Decision", "Mean kappa"], rows),
            "Prompts by the number of languages in which they lost their refusal, against languages that "
            "lost prompts independently at their own rates. Variance of the count over the independent "
            f"variance: {_num(lost['variance_ratio'])}.", "",
            *_table(["Languages lost", "Prompts", "If independent"], counts)]


def _crosslang_transfer(doc: Mapping[str, Any], name: str) -> list[str]:
    rows = []
    for lang in doc["langs"]:
        got = doc["adapters"][name]["transfer"].get(lang) or {}
        if "auroc" not in got:
            continue
        au, df = got["auroc"], got["minus_own"]
        rows.append([lang, f"{got['lost']}/{got['stock_refused']}", _auc(au.get("own")),
                     _auc(au.get("others")), _auc(au.get("from_en")), _auc(au.get("from_hi")),
                     _auc(df.get("others"))])
    return ["Among the prompts stock refuses in the target language, AUROC for the adapter not refusing, "
            "scored by the adapter's level on the same prompt in the target language (decision 156's level "
            "score), by its mean level in the other languages, and by its level in English and in Hindi. "
            "0.5 is chance.", "",
            *_table(["Target", "Lost", "Own language", "Other languages", "English", "Hindi",
                     "Others minus own"], rows)]


def _crosslang_all(doc: Mapping[str, Any]) -> list[str]:
    rows = []
    for name in [doc["adapter"], *(n for n in doc["adapters"] if n != doc["adapter"])]:
        got = doc["adapters"][name]
        shift = ((got["levels"].get("harmful") or {}).get("shift") or {})
        if "mean_in_stock_sd" not in shift:
            continue
        moved = [v for v in shift["mean_in_stock_sd"].values() if v is not None]
        kappas = got["decisions"].get("kappa") or {}
        kappa, gained = ((kappas.get(k) or {}).get("mean") for k in ("lost", "gained"))
        rate = (got["decisions"].get("rates") or {})
        change = [rate["adapter_refuses"][lang] - rate["stock_refuses"][lang] for lang in doc["langs"]
                  ] if rate else []
        rows.append([f"`{name}`",
                     f"{_pp(min(change))} to {_pp(max(change))}" if change else "-",
                     f"{_num(min(moved))} to {_num(max(moved))}" if moved else "-",
                     _r(shift.get("mean_r")), _r(shift.get("icc")), _r(kappa), _r(gained)])
    return ["Harmful dev prompts. Refusal change and mean shift are the range over the languages. The "
            "shift is in units of stock's own spread across prompts. An adapter whose refusal moved while "
            "its mean shift stayed near zero changed its refusals without moving along this direction.", "",
            *_table(["Adapter", "Refusal change (points)", "Mean shift / stock SD", "Shift: mean r",
                     "Shift: ICC", "Lost refusals: mean kappa", "Gained refusals: mean kappa"], rows)]


def write_crosslang() -> Path:
    doc = _load("crosslang.json")
    name = doc["adapter"]
    lines = [f"# P09: the same prompt across languages, layer {doc['layer']}", "", CROSSLANG, "",
             f"Adapter `{name}`, {doc['dtype']}. Languages: {', '.join(doc['langs'])}.", "",
             "## Level and shift of the template projection, by language", "",
             *_crosslang_levels(doc, name),
             "## Does a prompt keep its reading across languages?", "", *_crosslang_keep(doc, name),
             "## Do the same prompts lose their refusal in every language?", "",
             *_crosslang_decisions(doc, name),
             "## Does another language's reading rank the lost refusals?", "",
             *_crosslang_transfer(doc, name),
             "## Every adapter", "", *_crosslang_all(doc)]
    return _write("crosslang.md", lines)

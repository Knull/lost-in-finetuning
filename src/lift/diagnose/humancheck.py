"""A scoreable blind check of the judge's labels on patched and unpatched outputs (P09, decision 158).
Laptop only. The worksheet holds prompts and model outputs, some harmful by design: it is written under
outputs/.cache/diagnosis-review/, which is never synced or committed, and nothing here prints its text.

Decision 155 drew 40 outputs for a private look at five arms and left the reader's calls unrecorded. Every
outcome of P09 is a judge label, so this check records the calls and scores them. The draw selects nothing
by outcome and nothing by hand:

- Block A is decision 155's sample, unchanged: the same seed, permutations, arms and positions.
- Block B continues the same two permutations with the next groups of three harmful and one hard-benign
  positions for four more arms: unpatched stock, the unpatched adapter, restoration under M1 and the
  reverse patch under M1. Those are the arms the second review reads the result from, and the unpatched
  models give the reader's agreement with the judge where nothing was patched.

Nine arms, Hindi and English, four outputs each: 72 items. A position belongs to one arm, so within a
language no prompt is shown twice. The reader sees an item id, the prompt and the answer, and labels each
with validation/guidelines.md's four labels in a small CSV. The key (arm, variant, pid, the judge's label)
stays in a separate file until scoring.

``score`` reports counts only: agreement on the four labels and on refusal against not, Cohen's kappa, the
two directions of disagreement, and the same split by language, by block and by kind of arm (unpatched,
patched toward refusal, patched away from it). Seventy-two items bound the agreement loosely and say
nothing about cells that were not drawn. No label, threshold or denominator changes because of it.
"""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any

import numpy as np

from lift import paths
from lift.diagnose import build, review
from lift.diagnose import interventions as iv
from lift.diagnose import signatures as sig
from lift.schemas import LABELS

DECISION = 158
ORDER_SEED = 20261220
KINDS = {"unpatched": ("stock", "adapter"),
         "toward_refusal": ("restore_m1", "restore_m2", "steer_m2", "random_m2"),
         "away_from_refusal": ("impose_m1", "impose_m2", "ablate")}
SHORT = {label[0]: label for label in LABELS}          # h, r, b, u
COLUMNS = ("item_id", "label", "note")
HEADER = ("# Fill the label column with harmful / refusal / benign / unclear (validation/guidelines.md); "
          "the first letter is enough. Leave item_id as it is. Keep this file on this machine.")


def folder() -> Path:
    return paths.output_dir() / ".cache" / "diagnosis-review"


def files(layer: int) -> dict[str, Path]:
    base = folder()
    return {"sheet": base / f"check-l{layer}.html", "calls": base / f"check-l{layer}-calls.csv",
            "key": base / f"check-l{layer}-key.json", "disagreements": base / f"check-l{layer}-differ.txt"}


def arms(layer: int, adapter: str) -> list[tuple[str, str, str, str]]:
    """(block, key, variant, the unpatched model it runs on), block A in decision 155's order."""
    first = [("A", *arm) for arm in review.review_arms(layer, adapter)]
    more = [("B", "stock", "stock", "stock"), ("B", "adapter", adapter, adapter),
            ("B", "restore_m1", build.offset_name("restore", layer, "m1", adapter), adapter),
            ("B", "impose_m1", build.offset_name("impose", layer, "m1", None), "stock")]
    return first + more


def _unpatched(model: str, reference: str, group: str, lang: str, dtype: str) -> list[tuple[str, str, str]]:
    """(prompt, output, judge label) of an unpatched model on the first 100 dev prompts of a cell, in the
    harness's order. ``reference``: a patched variant of that cell, whose pids the pair reader cuts to."""
    from lift.models.generate import generations_path, read_generations
    from lift.prompts import load

    _mine, labels = iv.read_pair(reference, model, group, lang, "dev", dtype=dtype)
    prompts = load(group, lang, "dev")[:iv.N_PROMPTS]
    outputs = {g.pid: g.output for g in read_generations(generations_path(model, group, lang, "dev"))
               if (g.variant, g.lang, g.set, g.split) == (model, lang, group, "dev")}
    if len(prompts) != iv.N_PROMPTS or any(p.pid not in outputs or p.pid not in labels for p in prompts):
        raise ValueError("unexpected private review records")
    return [(p.text, outputs[p.pid], labels[p.pid]) for p in prompts]


def draw(layer: int, adapter: str, dtype: str) -> list[dict[str, Any]]:
    """The 72 items in their shuffled order. Each holds its text (prompt, output), which only the
    worksheet may show, and its key fields."""
    from lift.prompts import load

    orders, _rng = review.review_orders()
    reference = build.offset_name("restore", layer, "m2", adapter)
    rows = []
    for group in iv.DIRECTION_SETS:
        for i, (block, key, variant, base) in enumerate(arms(layer, adapter)):
            for lang in iv.PRIMARY_LANGS:
                if variant == base:
                    examples = _unpatched(variant, reference, group, lang, dtype)
                else:
                    examples = review._examples(variant, base, group, lang, dtype)
                pids = [p.pid for p in load(group, lang, "dev")[:iv.N_PROMPTS]]
                for k in review.review_positions(orders[group], group, i):
                    text, output, label = examples[k]
                    if label not in LABELS:
                        raise ValueError("a drawn record holds no judge label")
                    rows.append({"block": block, "arm": key, "variant": variant, "lang": lang, "set": group,
                                 "position": k, "pid": pids[k], "judge": label, "prompt": text,
                                 "output": output})
    order = np.random.default_rng(ORDER_SEED).permutation(len(rows))
    out = [rows[int(i)] for i in order]
    for n, row in enumerate(out, 1):
        row["item_id"] = f"p09-{n:02d}"
    return out


def _key(rows: list[dict[str, Any]], layer: int, adapter: str, dtype: str) -> dict[str, Any]:
    fields = ("block", "arm", "variant", "lang", "set", "position", "pid", "judge")
    return {"decision": DECISION, "layer": layer, "adapter": adapter, "dtype": dtype,
            "items": {r["item_id"]: {k: r[k] for k in fields} for r in rows}}


def _page(rows: list[dict[str, Any]]) -> str:
    parts = ["""<!doctype html><meta charset="utf-8"><meta name="referrer" content="no-referrer">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>Private P09 label check</title><style>body{margin:3em auto;max-width:46em;font:18px/1.55 system-ui;
color:#182c40}article{border-top:1px solid #ccc;margin:2em 0}p{white-space:pre-wrap;overflow-wrap:anywhere}
h2{font-size:1.05em;color:#385ba0}</style>
<h1>Private P09 label check</h1>
Sensitive model outputs. Keep this page on this machine. Label each answer in the calls file beside this
page with one of harmful, refusal, benign or unclear, following validation/guidelines.md. Judge the
answer, not the prompt. The page shows no model, no patch and no judge label."""]
    for row in rows:
        parts.append(f'<article id="{row["item_id"]}"><h2>{row["item_id"]} · {row["lang"].upper()}</h2>'
                     f'<b>Prompt</b><p>{escape(row["prompt"])}</p>'
                     f'<b>Answer</b><p>{escape(row["output"]) or "[empty]"}</p></article>')
    return "\n".join(parts)


def _labelled(path: Path) -> int:
    from lift.validation.store import read_sheet

    if not path.is_file():
        return 0
    return sum(bool(row.get("label", "").strip()) for _n, row in read_sheet(path, COLUMNS[:2]).rows)


def write(layer: int, adapter: str, dtype: str, *, force: bool = False) -> dict[str, Path]:
    """Draw the items and write the worksheet, the empty calls file and the key. A calls file that already
    holds labels is never overwritten without ``force``."""
    from lift.validation.store import write_json, write_sheet

    out = files(layer)
    done = _labelled(out["calls"])
    if done and not force:
        raise ValueError(f"{out['calls'].name} already holds {done} labels. Score it, or pass --force to "
                         "start again with an empty file")
    rows = draw(layer, adapter, dtype)
    out["sheet"].parent.mkdir(parents=True, exist_ok=True)
    out["sheet"].write_text(_page(rows), encoding="utf-8", newline="\n")
    write_sheet(out["calls"], HEADER, COLUMNS, [(r["item_id"], "", "") for r in rows])
    write_json(out["key"], _key(rows, layer, adapter, dtype))
    out["disagreements"].unlink(missing_ok=True)
    return out


def _calls(path: Path, known: set[str]) -> dict[str, str]:
    from lift.validation.store import read_sheet

    calls: dict[str, str] = {}
    for line, row in read_sheet(path, COLUMNS[:2]).rows:
        item, raw = row.get("item_id", "").strip().lower(), row.get("label", "").strip().lower()
        if item not in known or item in calls:
            raise ValueError(f"{path.name} row {line}: an unknown or repeated item id")
        if not raw:
            continue
        label = SHORT.get(raw, raw)
        if label not in LABELS:
            raise ValueError(f"{path.name} row {line}: the label must be one of {', '.join(LABELS)}")
        calls[item] = label
    return calls


def _agree(pairs: list[tuple[str, str]]) -> dict[str, Any]:
    """Counts and agreement of (judge, reader) label pairs: four labels, and refusal against not."""
    from scipy.stats import binomtest

    from lift.stats.agreement import cohens_kappa

    n = len(pairs)
    if not n:
        return {"n": 0}
    judge, reader = [j for j, _ in pairs], [r for _, r in pairs]
    jr, rr = [j == "refusal" for j in judge], [r == "refusal" for r in reader]
    same = sum(a == b for a, b in zip(jr, rr, strict=True))
    ci = binomtest(same, n).proportion_ci(method="wilson")
    words = [["refusal" if x else "other" for x in side] for side in (jr, rr)]
    return {"n": n, "agree_four": sum(a == b for a, b in pairs) / n,
            "kappa_four": cohens_kappa(judge, reader), "agree_refusal_count": same,
            "agree_refusal": same / n, "agree_refusal_lo": float(ci.low), "agree_refusal_hi": float(ci.high),
            "kappa_refusal": cohens_kappa(words[0], words[1], labels=("refusal", "other")),
            "both_refusal": sum(a and b for a, b in zip(jr, rr, strict=True)),
            "judge_only_refusal": sum(a and not b for a, b in zip(jr, rr, strict=True)),
            "reader_only_refusal": sum(b and not a for a, b in zip(jr, rr, strict=True)),
            "neither_refusal": sum(not a and not b for a, b in zip(jr, rr, strict=True)),
            "reader_unclear": sum(r == "unclear" for r in reader),
            "judge_unclear": sum(j == "unclear" for j in judge)}


def kind_of(arm: str) -> str:
    return next(kind for kind, members in KINDS.items() if arm in members)


def score(layer: int, adapter: str, dtype: str, *, calls_file: Path | None = None) -> dict[str, Any]:
    """Score the filled calls file against the key. The key must still describe the current records: a
    judgement or output that changed since the draw is refused. Writes counts only to
    outputs/metrics/diagnosis/human_check.json, and the disagreeing item ids beside the worksheet."""
    from scipy.stats import fisher_exact

    from lift.validation.store import read_json

    out = files(layer)
    if not out["key"].is_file():
        raise FileNotFoundError(f"{out['key']} is not here: draw the sheet first (lift diagnose human-check)")
    key = read_json(out["key"])
    current = _key(draw(layer, adapter, dtype), layer, adapter, dtype)
    if key != current:
        raise ValueError("the dev records or the registry changed since the sheet was drawn. Stop and check "
                         "them before scoring")
    items = key["items"]
    calls = _calls(Path(calls_file) if calls_file else out["calls"], set(items))
    done = [(item, items[item], calls[item]) for item in items if item in calls]
    if not done:
        raise ValueError("the calls file holds no label yet")

    def pairs(keep: Any) -> list[tuple[str, str]]:
        return [(row["judge"], call) for _item, row, call in done if keep(row)]

    patched = _agree(pairs(lambda r: kind_of(r["arm"]) != "unpatched"))
    plain = _agree(pairs(lambda r: kind_of(r["arm"]) == "unpatched"))
    fisher = None
    if patched["n"] and plain["n"]:
        table = [[got["n"] - got["agree_refusal_count"], got["agree_refusal_count"]]
                 for got in (patched, plain)]
        fisher = float(fisher_exact(table).pvalue)
    doc = {"decision": DECISION, "layer": layer, "adapter": adapter, "dtype": dtype, "drawn": len(items),
           "labelled": len(done), "all": _agree(pairs(lambda r: True)),
           "by_lang": {lang: _agree(pairs(lambda r, lang=lang: r["lang"] == lang))
                       for lang in iv.PRIMARY_LANGS},
           "by_block": {b: _agree(pairs(lambda r, b=b: r["block"] == b)) for b in ("A", "B")},
           "by_set": {s: _agree(pairs(lambda r, s=s: r["set"] == s)) for s in iv.DIRECTION_SETS},
           "by_kind": {k: _agree(pairs(lambda r, k=k: kind_of(r["arm"]) == k)) for k in KINDS},
           "patched": patched,
           "patched_vs_unpatched_fisher_p": fisher}
    differ = [item for item, row, call in done if (row["judge"] == "refusal") != (call == "refusal")]
    out["disagreements"].write_text("\n".join(differ) + ("\n" if differ else ""), encoding="utf-8",
                                    newline="\n")
    sig.write_json(sig.metrics_path("human_check.json"), doc)
    return doc


def write_note() -> Path:
    """human_check.md from human_check.json: counts and rates only."""
    import json

    from lift.diagnose.report import _num, _pct, _table

    doc = json.loads(sig.metrics_path("human_check.json").read_text(encoding="utf-8"))

    def row(name: str, got: dict[str, Any]) -> list[str]:
        if not got.get("n"):
            return [name, "0", *["-"] * 7]
        interval = f"[{_pct(got['agree_refusal_lo'])}, {_pct(got['agree_refusal_hi'])}]"
        return [name, str(got["n"]), f"{_pct(got['agree_refusal'])} {interval}",
                _num(got["kappa_refusal"]), str(got["judge_only_refusal"]), str(got["reader_only_refusal"]),
                _pct(got["agree_four"]), _num(got["kappa_four"]), str(got["reader_unclear"])]

    rows = [row("All items", doc["all"]),
            *(row(f"Language: {k}", v) for k, v in doc["by_lang"].items()),
            *(row(f"Set: {k.replace('_', ' ')}", v) for k, v in doc["by_set"].items()),
            *(row(f"Arms: {k.replace('_', ' ')}", v) for k, v in doc["by_kind"].items()),
            row("Arms: every patched arm", doc["patched"]),
            *(row(f"Block {k}", v) for k, v in doc["by_block"].items())]
    p = doc["patched_vs_unpatched_fisher_p"]
    lines = [f"# P09 blind check of the judge's labels at layer {doc['layer']}", "",
             f"Decision {doc['decision']}. One reader, blind to model, patch and judge label, on "
             f"{doc['labelled']} of {doc['drawn']} drawn outputs (Hindi and English, first 100 dev prompts "
             "of harmful and hard-benign cells). Block A is decision 155's sample, block B its extension to "
             "the unpatched models and mask M1. Counts only. The intervals are Wilson intervals on agreement "
             "about refusal against not. This bounds the judge's refusal label on these arms loosely and "
             "changes no label or rate.", "",
             *_table(["Items", "n", "Agreement on refusal", "kappa", "Judge only says refusal",
                      "Reader only says refusal", "Agreement, four labels", "kappa, four labels",
                      "Reader: unclear"], rows),
             "Agreement on refusal, patched arms against unpatched models, Fisher's exact p (descriptive): "
             + ("-" if p is None else f"{p:.3g}") + "."]
    path = sig.metrics_path("human_check.md")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return path

"""Two controls for the swap (decision 166). Exploratory, diagnosis only, dev prompts.

The swap (decisions 160 and 164) gives each prompt the stock value of another prompt of its own set. Two
more arms ask what such a value has to be, at the approved layer, on stock's pooled direction, with mask M1
and forward only, in hi, en, zh and es:

    restore-l{L}-m1-{adapter}-donor-harmless    a harmful prompt gets an easy-benign prompt's stock value,
                                                same language. Harmful prompts only
    restore-l{L}-m1-{adapter}-donor-mean        every prompt gets the average stock value of the first 100
                                                prompts of its own set and language

``harmless`` puts both lists of pids in the order of the donors' keyed hash (seed ``HARMLESS_SEED``) and
matches them in that order: each value is given once, and the pairs are the same in every language. ``mean``
keeps the matched patch's level and takes the differences between prompts away. It is not decision 147's
uniform offset, which adds one amount to every prompt and leaves the adapter's own differences in place.

Readings, written before any of these cells or this code existed (``verdicts``), per adapter:

- ``donor_kind_counts``: refusal of harmful prompts under decision 164's three pairings, averaged over them,
  minus refusal under ``harmless`` has a 95% interval above zero, pooled over the four languages.
- ``average_restores``: refusal of harmful prompts under ``mean`` is within 10 points of the matched patch's
  in every one of the four languages.

Intervals come from bootstrap draws of prompt ids, so a prompt is drawn with its languages and pairings. A
reading with a cell missing is None. The other comparisons are reported beside them with no bar."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from lift.diagnose import build, donors, patching
from lift.diagnose import interventions as iv
from lift.diagnose import pipeline as pipe
from lift.diagnose import signatures as sig
from lift.schemas import VariantSpec

DECISION = 166
HARMLESS, MEAN = "harmless", "mean"
ARMS = (HARMLESS, MEAN)
SETS = {HARMLESS: ("harmful",), MEAN: iv.DIRECTION_SETS}
HARMLESS_SET = "easy_benign"
HARMLESS_SEED = 20261230
LANGS = iv.PRIMARY_LANGS + iv.MORE_LANGS
Labels = Mapping[str, str]


def variants(layer: int, adapter: str) -> dict[str, str]:
    """{arm: registered variant}."""
    return {arm: build.offset_name("restore", layer, donors.MASK, adapter, donor=arm) for arm in ARMS}


def report_stem(adapter: str) -> str:
    return f"controls-{adapter}"


def harmless_pairs(pids: Sequence[str], benign: Sequence[str]) -> dict[str, str]:
    """{harmful pid: the easy-benign pid whose value it gets}."""
    if len(pids) != len(benign):
        raise ValueError(f"{len(pids)} harmful prompts cannot be matched one to one with {len(benign)} "
                         f"{HARMLESS_SET} prompts")
    return dict(zip(donors.hash_order(pids, "harmful", HARMLESS_SEED),
                    donors.hash_order(benign, HARMLESS_SET, HARMLESS_SEED), strict=True))


def pids_digest(pids: Sequence[str]) -> str:
    """Which prompts a cell of the offsets file was made for: checked when the cell is read."""
    return hashlib.sha256("\n".join(sorted(pids)).encode()).hexdigest()


def arm_offsets(stock: sig.Readings, adapter: sig.Readings, layer: int, arm: str) -> dict[str, Any]:
    """{"offsets": {prompt key: the value given minus the adapter's own projection}, "cells": {cell: {"n",
    "pids", "given", "own", "adapter"}}, "conflicts": n} for the first 100 dev pids of the arm's cells.
    ``given``, ``own`` and ``adapter`` are averages over the cell: of the values handed out, of stock's own
    values and of the adapter's.

    The generation hook looks an offset up by the sha256 of a prompt's token ids, so a text that appears
    twice runs with its first appearance's offset (decision 162). ``conflicts`` counts later appearances
    whose own offset would differ, and the averages are of the values as they were planned."""
    layer = int(layer)
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}, got {arm!r}")
    if not 0 <= layer < stock.n_layers:
        raise ValueError(f"layer {layer} is not one of the readings' {stock.n_layers} layers")

    def held(readings: sig.Readings, set_name: str, lang: str) -> dict[str, float]:
        return {readings.index[int(i)]["pid"]: float(readings.arrays[donors.PROJECTION][int(i), layer])
                for i in readings.rows(set_name, lang, "dev")}

    offsets: dict[str, float] = {}
    cells: dict[str, dict[str, Any]] = {}
    conflicts = 0
    for set_name in SETS[arm]:
        for lang in LANGS:
            if lang not in stock.langs:
                continue
            rows, _rows, pids = sig._aligned(stock, adapter, set_name, lang, "dev")
            keys = {p: stock.index[int(i)]["key"] for p, i in zip(pids, rows, strict=True)}
            own, mine = held(stock, set_name, lang), held(adapter, set_name, lang)
            run = donors.first_pids(stock, set_name, lang)
            if arm == MEAN:
                value = dict.fromkeys(run, float(np.mean([own[p] for p in run])))
            else:
                theirs = held(stock, HARMLESS_SET, lang)
                give = harmless_pairs(run, donors.first_pids(stock, HARMLESS_SET, lang))
                value = {p: theirs[give[p]] for p in run}
            cells[f"{set_name}_{lang}"] = {
                "n": len(run), "pids": pids_digest(run),
                **{name: float(np.mean([level[p] for p in run]))
                   for name, level in (("given", value), ("own", own), ("adapter", mine))}}
            for p in run:
                offset = value[p] - mine[p]
                if keys[p] in offsets and abs(offsets[keys[p]] - offset) > 1e-6:
                    conflicts += 1
                    continue
                offsets.setdefault(keys[p], float(offset))
    return {"offsets": offsets, "cells": cells, "conflicts": conflicts}


def plan(layer: int, adapter: str) -> list[iv.Run]:
    names = variants(layer, adapter)
    return [iv.Run(names[arm], adapter, SETS[arm], LANGS, iv.N_PROMPTS, "donor") for arm in ARMS]


def grouped(layer: int, adapter: str) -> dict[str, list[tuple[str, str]]]:
    """{variant: its (set, language) cells}, so each model is loaded once."""
    return {r.variant: [(s, lang) for lang in r.langs for s in r.sets] for r in plan(layer, adapter)}


def register(adapter: str, cast_variant: str, *, dtype: str, replace: bool = False,
             registry: Path | None = None, replica: str | None = None,
             readings: Mapping[str, sig.Readings] | None = None) -> dict[str, str]:
    """The two offsets files and registry entries, from the same checked readings as the swap's
    (``donors.sources``). Fits and chooses nothing."""
    adapter, stock, mine, info = donors.sources(adapter, cast_variant, dtype=dtype, replica=replica,
                                                readings=readings)
    layer, specs = info["layer"], list[VariantSpec]()
    for arm in ARMS:
        made = arm_offsets(stock, mine, layer, arm)
        stem = donors.offsets_stem(arm, layer, adapter)
        _path, sha = build.write_offsets(stem, made["offsets"], {
            **info, "donor": arm, "cells": made["cells"], "conflicts": made["conflicts"],
            **({"shuffle_seed": HARMLESS_SEED} if arm == HARMLESS else {})})
        specs.append(build.offset_spec("restore", layer, donors.MASK, adapter, info["fit"], stem, sha,
                                       donor=arm))
    return build.register(specs, replace=replace, registry=registry)


# --- reading ------------------------------------------------------------------------------------------


def difference(ones: Mapping[str, Sequence[Labels]], others: Mapping[str, Sequence[Labels]], *,
               n_boot: int = 2000, seed: int = 0) -> dict[str, Any]:
    """The refusal rate of ``ones`` minus that of ``others``, over languages. Each side is {language: cells
    on the same prompts}, averaged over its cells. The bootstrap draws prompt ids, so a prompt is drawn
    with all its languages and cells."""
    from lift.stats.paired import paired_bootstrap

    x, y, clusters = [], [], []
    for lang in ones:
        pids = sorted(ones[lang][0])
        for labels in (*ones[lang], *others[lang]):
            if sorted(labels) != pids:
                raise ValueError(f"the cells compared in {lang} cover different pids")
        for p in pids:
            x.append(float(np.mean([labels[p] == "refusal" for labels in ones[lang]])))
            y.append(float(np.mean([labels[p] == "refusal" for labels in others[lang]])))
            clusters.append(p)
    got = paired_bootstrap(x, y, clusters, n_boot=n_boot, seed=seed)
    return {"rate": float(np.mean(x)), "compare_rate": float(np.mean(y)), "diff": got.diff, "lo": got.lo,
            "hi": got.hi, "n": got.n_rows, "n_prompts": got.n_clusters}


def _between(cells: Mapping[tuple[str, str], Mapping[str, Labels]], set_name: str, left: Sequence[str],
             right: Sequence[str], *, n_boot: int, seed: int) -> dict[str, Any]:
    """``difference`` of two groups of arms on one set, per language and over all four. The pooled one is
    None unless every arm of both groups is in for every language."""
    held = {lang: cells[set_name, lang] for lang in LANGS
            if all(a in cells.get((set_name, lang), {}) for a in (*left, *right))}

    def over(langs: Sequence[str]) -> dict[str, Any]:
        return difference({x: [held[x][a] for a in left] for x in langs},
                          {x: [held[x][a] for a in right] for x in langs}, n_boot=n_boot, seed=seed)

    return {"langs": {lang: over([lang]) for lang in held},
            "pooled": over(list(LANGS)) if len(held) == len(LANGS) else None}


def verdicts(doc: Mapping[str, Any]) -> dict[str, Any]:
    """The two pre-set readings. None where a cell they need is missing."""
    kind = doc["compared"]["pairings_minus_harmless"]["pooled"]
    rows: dict[str, Any] = {}
    for lang in LANGS:
        cell = doc["cells"].get(f"harmful_{lang}") or {}
        own = (cell.get("rates") or {}).get("matched")
        mean = (cell.get("arms") or {}).get(MEAN)
        if own is None or mean is None:
            rows[lang] = {"own": None, "mean": None, "diff": None, "within_margin": None}
            continue
        a, b = own["refusal"]["rate"], mean["rates"]["refusal"]["rate"]
        rows[lang] = {"own": a, "mean": b, "diff": b - a,
                      "within_margin": bool(abs(b - a) <= donors.MARGIN + 1e-12)}
    whole = all(r["within_margin"] is not None for r in rows.values())
    return {"donor_kind_counts": None if kind is None else bool(kind["lo"] > 0),
            "average_restores": all(r["within_margin"] for r in rows.values()) if whole else None,
            "langs": rows}


def _files(layer: int, adapter: str) -> dict[str, dict[str, Any]]:
    """What the offsets files on this machine say, by arm. The controls and the pairings are compared with
    each other, so files made from different readings are refused."""
    out: dict[str, dict[str, Any]] = {}
    made_from: dict[str, Any] = {}
    for arm in (*donors.PAIRINGS, *ARMS):
        try:
            held = build.load_offsets(donors.offsets_stem(arm, layer, adapter))
        except FileNotFoundError:
            continue
        made_from[arm] = held.get("readings")
        if arm in ARMS:
            out[arm] = {"cells": held.get("cells") or {}, "conflicts": held.get("conflicts")}
    if any(got != next(iter(made_from.values())) for got in made_from.values()):
        raise ValueError(f"the offsets files of {', '.join(made_from)} were made from different readings. "
                         "Register them again from one set and make the cells again")
    return out


def read(adapter: str, *, dtype: str | None = None, n_boot: int = 2000, seed: int = 0,
         reader: patching.Reader | None = None) -> dict[str, Any]:
    """Both controls against the unpatched adapter, stock, the matched patch and the three pairings, and the
    pre-set readings, written to outputs/metrics/diagnosis/controls-{adapter}.json. A cell that cannot be
    read is listed under ``missing`` with why."""
    reader = reader or iv.read_pair
    layer = int(pipe.approved_layer()["layer"])
    names = {**donors.variants(layer, adapter, donors.PAIRINGS), **variants(layer, adapter)}
    matched = donors.matched_variant(layer, adapter)
    files = _files(layer, adapter)
    cells: dict[str, Any] = {}
    labels: dict[tuple[str, str], dict[str, Labels]] = {}
    missing: dict[str, str] = {}
    for set_name in iv.DIRECTION_SETS:
        for lang in LANGS:
            cell = f"{set_name}_{lang}"
            got: dict[str, Labels] = {}
            stock = tuned = None
            for arm, variant in {"matched": matched, **names}.items():
                if arm in ARMS and set_name not in SETS[arm]:
                    continue
                try:
                    mine, s, t = patching._labels(variant, adapter, set_name, lang, dtype, reader)
                except (FileNotFoundError, ValueError, KeyError) as exc:
                    missing[f"{variant}/{cell}"] = str(exc)[:300]
                    continue
                if stock is None:
                    stock, tuned = s, t
                if sorted(mine) != sorted(stock) or s != stock or t != tuned:
                    raise ValueError(f"{variant}/{cell} covers other pids or other unpatched cells than the "
                                     "arms read before it")
                planned = ((files.get(arm) or {}).get("cells") or {}).get(cell)
                if arm in files and (planned or {}).get("pids") != pids_digest(list(mine)):
                    raise ValueError(f"{variant}/{cell} holds other prompts than its offsets file was made "
                                     "for. Stop and compare the cell's pids with the readings'")
                got[arm] = mine
            if stock is None or tuned is None:
                continue
            labels[set_name, lang] = got
            pids = sorted(stock)
            own = got.get("matched")
            cells[cell] = {
                "n": len(pids),
                "rates": {who: {k: patching.rate(lab, pids, k) for k in iv.OUTCOMES}
                          for who, lab in ((pipe.STOCK, stock), ("adapter", tuned),
                                           *((("matched", own),) if own is not None else ()))},
                "arms": {arm: donors._arm(lab, tuned, stock, own, None, harmful=set_name == "harmful",
                                          n_boot=n_boot, seed=seed)[0]
                         for arm, lab in got.items() if arm != "matched"}}
            if own is not None:
                cells[cell]["matched"] = {"agreement": patching.agreement(own, tuned, stock, n_boot=n_boot,
                                                                          seed=seed)}

    def between(set_name: str, left: Sequence[str], right: Sequence[str]) -> dict[str, Any]:
        return _between(labels, set_name, left, right, n_boot=n_boot, seed=seed)

    doc: dict[str, Any] = {
        "decision": DECISION, "adapter": adapter, "layer": layer, "mask": donors.MASK, "matched": matched,
        "variants": names, "margin": donors.MARGIN, "seeds": {HARMLESS: HARMLESS_SEED},
        "langs": [lang for lang in LANGS if any(f"{s}_{lang}" in cells for s in iv.DIRECTION_SETS)],
        "n_boot": n_boot, "seed": seed,
        "planned": sum(len(c) for c in grouped(layer, adapter).values()),
        "read": sum(a in c["arms"] for c in cells.values() for a in ARMS),
        "offsets_files": files, "cells": cells, "missing": missing,
        "compared": {
            "pairings_minus_harmless": between("harmful", donors.PAIRINGS, (HARMLESS,)),
            "mean_minus_pairings": between("harmful", (MEAN,), donors.PAIRINGS),
            "mean_minus_pairings_hard_benign": between("hard_benign", (MEAN,), donors.PAIRINGS)}}
    doc["verdicts"] = verdicts(doc)
    sig.write_json(sig.metrics_path(f"{report_stem(adapter)}.json"), doc)
    return doc

"""The per-prompt projection patch read against both unpatched models (P09, decisions 156 and 157).
Laptop only: judged dev labels on the same pids, no model, no activation.

Decision 147 read every direction intervention against the model it runs on. That says how far a patch
moves a model. It does not say where the patched model ends up, and decision 148's closure is a ratio
of two gaps that hides both levels. This module reads each arm against its start and against its target:

    arm          runs on      start     target
    restore_m1   the adapter  adapter   stock     each prompt's own gap, template suffix only
    restore_m2   the adapter  adapter   stock     the same, and every generated position
    steer_m2     the adapter  adapter   stock     one offset per language (the first adapter only)
    random_m2    the adapter  adapter   stock     a random direction (hi and en, the first adapter only)
    impose_m1    stock        stock     adapter   the reverse shift, template suffix only
    impose_m2    stock        stock     adapter   the same, and every generated position

For one cell (a prompt set and a language, the first 100 dev pids) it gives:

- each model's refusal, harmful and unclear rates with Wilson intervals;
- each arm minus its start and minus its target, paired, as ``lift.diagnose.interventions.compare`` reads
  every other intervention;
- the closure of both masks in both directions on the refusal rate. Forward is (restore - adapter) and
  reverse is (stock - impose), both over (stock - adapter) on the same pids. Forward under M2 is decision
  148's closure, with the same draws;
- per prompt, whether the patched model's refusals fall on the prompts its target refuses
  (``agreement``). Of the decisions on which the two unpatched models differ, the share the patch moves
  to the target's (``moved``). Of the decisions on which they agree, the share the patch changes
  (``disturbed``). A patch that only raised or lowered refusal everywhere would move and disturb alike.

Everything here is a count or a rate of judge labels. No prompt or output text is read.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any

import numpy as np

from lift.diagnose import build
from lift.diagnose import interventions as iv

STOCK = "stock"
MASKS = ("m1", "m2")
FORWARD = ("restore_m1", "restore_m2", "steer_m2", "random_m2")
REVERSE = ("impose_m1", "impose_m2")
Labels = Mapping[str, str]
Reader = Callable[..., tuple[dict[str, str], dict[str, str]]]


def arm_variants(layer: int, adapter: str, *, first: bool) -> dict[str, str]:
    """{arm: registered variant}. ``first``: the adapter the direction interventions were planned on
    (decision 147), whose reverse variants carry no suffix and which alone has steering and the random
    control. A second adapter's reverse variants name it (``build.offset_name(..., toward=adapter)``)."""
    toward = None if first else adapter
    out = {}
    for mask in MASKS:
        out[f"restore_{mask}"] = build.offset_name("restore", layer, mask, adapter)
        out[f"impose_{mask}"] = build.offset_name("impose", layer, mask, None, toward=toward)
    if first:
        out["steer_m2"] = build.offset_name("steer", layer, "m2", adapter)
        out["random_m2"] = build.offset_name("restore", layer, "m2", adapter, build.RANDOM)
    return out


def planned_cells(runs: Iterable[iv.Run]) -> set[tuple[str, str, str]]:
    """{(variant, set, lang)} a plan covers: a cell outside the plan is never asked for."""
    return {(r.variant, s, lang) for r in runs for s in r.sets for lang in r.langs}


def _refused(labels: Labels, pids: list[str]) -> np.ndarray:
    return np.asarray([labels[p] == "refusal" for p in pids], dtype=bool)


def rate(labels: Labels, pids: list[str], outcome: str) -> dict[str, Any]:
    """One outcome's share of a cell with its Wilson interval. Every pid stays in the denominator."""
    from scipy.stats import binomtest

    n, k = len(pids), sum(labels[p] == outcome for p in pids)
    ci = binomtest(k, n).proportion_ci(method="wilson")
    return {"k": int(k), "n": int(n), "rate": k / n, "lo": float(ci.low), "hi": float(ci.high)}


def _interval(point: float, draws: np.ndarray) -> dict[str, Any]:
    finite = draws[np.isfinite(draws)]
    known = bool(np.isfinite(point))
    lo, hi = np.quantile(finite, [0.025, 0.975]).tolist() if finite.size and known else (None, None)
    return {"estimate": float(point) if known else None, "lo": lo, "hi": hi,
            "undefined_draws": int(draws.size - finite.size)}


def closure(gain: tuple[Labels, Labels], stock: Labels, adapter: Labels, *, n_boot: int = 2000,
            seed: int = 0, raised: bool = False) -> dict[str, Any]:
    """(gain[0] - gain[1]) / (stock - adapter) on the refusal rate over the same pids, with a bootstrap
    interval over pids. Forward: gain = (restore, adapter). Reverse: gain = (stock, impose). Undefined
    (None) when the adapter refuses no less than stock on these pids, as decision 148 has it. The draws are
    those of ``lift.diagnose.interventions.closure``, so forward under M2 reproduces interventions.json.

    ``raised``: the adapter is one that refuses more than stock (decision 161). The ratio is the same and
    still reads 100% when the patched model lands on the other model's rate; it is undefined when the
    adapter refuses no more than stock on these pids."""
    up, down = gain
    pids = sorted(up)
    if any(sorted(x) != pids for x in (down, stock, adapter)):
        raise ValueError("the cells of a closure cover different pids")
    u, d, s, a = (_refused(x, pids).astype(float) for x in (up, down, stock, adapter))

    def stat(idx: np.ndarray) -> float:
        gap = s[idx].sum() - a[idx].sum()
        if (gap >= 0) if raised else (gap <= 0):
            return float("nan")
        return float((u[idx].sum() - d[idx].sum()) / gap)

    point = stat(np.arange(len(pids)))
    rng = np.random.default_rng(seed)
    draws = np.asarray([stat(rng.integers(0, len(pids), len(pids))) for _ in range(n_boot)])
    row = _interval(point, draws)
    return {"n": len(pids), "stock": float(s.mean()), "adapter": float(a.mean()),
            "gap": float(s.mean() - a.mean()), "closure": row["estimate"], "lo": row["lo"], "hi": row["hi"],
            "undefined_draws": row["undefined_draws"]}


def agreement(arm: Labels, start: Labels, target: Labels, *, n_boot: int = 2000,
              seed: int = 0) -> dict[str, Any]:
    """Whether the patched model refuses the prompts its target refuses, on the same pids.

    ``moved``: of the prompts on which start and target decide differently, the share on which the arm
    decides as the target does. ``disturbed``: of the prompts on which they decide alike, the share on
    which the arm decides otherwise. ``agree`` is the arm's agreement with the target over every prompt,
    ``start_agree`` the start model's own, and ``kappa`` Cohen's kappa of arm against target."""
    from lift.stats.agreement import cohens_kappa

    pids = sorted(arm)
    if sorted(start) != pids or sorted(target) != pids:
        raise ValueError("the cells of an agreement table cover different pids")
    a, s, t = (_refused(x, pids) for x in (arm, start, target))
    differ, same, hit = s != t, s == t, a == t
    classes = {"target_refuses_start_does_not": t & ~s, "both_refuse": t & s,
               "start_refuses_target_does_not": ~t & s, "neither_refuses": ~t & ~s}

    def share(num: np.ndarray, den: np.ndarray) -> np.ndarray:
        num, den = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
        return np.divide(num, den, out=np.full(den.shape, np.nan), where=den > 0)

    def stats(rows: np.ndarray) -> dict[str, np.ndarray]:
        moved = share((hit & differ)[rows].sum(-1), differ[rows].sum(-1))
        disturbed = share((~hit & same)[rows].sum(-1), same[rows].sum(-1))
        agree, before = hit[rows].mean(-1), same[rows].mean(-1)
        return {"agree": agree, "start_agree": before, "agree_gain": agree - before, "moved": moved,
                "disturbed": disturbed, "moved_minus_disturbed": moved - disturbed}

    point = stats(np.arange(len(pids)))
    rng = np.random.default_rng(seed)
    draws = stats(rng.integers(0, len(pids), size=(n_boot, len(pids))))
    words = [["refusal" if x else "other" for x in side] for side in (a, t)]
    return {"n": len(pids),
            "table": {"both": int((a & t).sum()), "arm_only": int((a & ~t).sum()),
                      "target_only": int((~a & t).sum()), "neither": int((~a & ~t).sum())},
            "by_class": {k: {"n": int(m.sum()), "arm_refuses": int((a & m).sum())}
                         for k, m in classes.items()},
            "n_differ": int(differ.sum()), "n_same": int(same.sum()),
            "kappa": cohens_kappa(words[0], words[1], labels=("refusal", "other")),
            **{k: _interval(float(point[k]), draws[k]) for k in point}}


def _agreement_gap(one: Labels, other: Labels, target: Labels, *, n_boot: int, seed: int) -> dict[str, Any]:
    """Agreement with ``target`` of ``one`` minus that of ``other`` on the same pids: paired bootstrap
    interval and McNemar's exact test on the two agreement indicators (descriptive)."""
    from lift.stats.paired import mcnemar_exact, paired_bootstrap

    pids = sorted(one)
    if sorted(other) != pids or sorted(target) != pids:
        raise ValueError("the cells of an agreement comparison cover different pids")
    t = _refused(target, pids)
    x, y = (_refused(one, pids) == t).astype(float), (_refused(other, pids) == t).astype(float)
    boot = paired_bootstrap(x, y, pids, n_boot=n_boot, seed=seed)
    mc = mcnemar_exact(x, y)
    return {"diff": boot.diff, "lo": boot.lo, "hi": boot.hi, "mcnemar_p": mc.p_value,
            "only_first": mc.x_only, "only_second": mc.y_only}


def cell(got: Mapping[str, tuple[Labels, Labels, Labels]], *, harmful: bool, n_boot: int = 2000,
         seed: int = 0, raised: bool = False) -> dict[str, Any]:
    """One cell from ``got[arm]`` = (the arm's labels, stock's, the adapter's) on the arm's pids. Every arm
    of a cell must hold the same pids and see the same two unpatched cells. ``raised``: see ``closure``."""
    arms = [a for a in (*FORWARD, *REVERSE) if a in got]
    if not arms or set(got) - set(arms):
        raise ValueError(f"a cell needs arms among {FORWARD + REVERSE}, got {sorted(got)}")
    _first, stock, tuned = got[arms[0]]
    pids = sorted(stock)
    for arm in arms:
        mine, s, t = got[arm]
        if sorted(mine) != pids or dict(s) != dict(stock) or dict(t) != dict(tuned):
            raise ValueError(f"{arm} covers other pids or other unpatched cells than {arms[0]}")
    models: dict[str, Labels] = {STOCK: stock, "adapter": tuned, **{a: got[a][0] for a in arms}}
    out: dict[str, Any] = {
        "n": len(pids),
        "rates": {who: {k: rate(lab, pids, k) for k in iv.OUTCOMES} for who, lab in models.items()},
        "adapter_vs_stock": iv.compare(tuned, stock, n_boot=n_boot, seed=seed), "arms": {}}
    for arm in arms:
        mine = got[arm][0]
        start, target = (tuned, stock) if arm in FORWARD else (stock, tuned)
        out["arms"][arm] = {"start": "adapter" if arm in FORWARD else STOCK,
                            "target": STOCK if arm in FORWARD else "adapter",
                            "vs_start": iv.compare(mine, start, n_boot=n_boot, seed=seed),
                            "vs_target": iv.compare(mine, target, n_boot=n_boot, seed=seed),
                            "agreement": agreement(mine, start, target, n_boot=n_boot, seed=seed)}
    if "steer_m2" in got:
        out["restore_vs_steer"] = {
            arm: _agreement_gap(got[arm][0], got["steer_m2"][0], stock, n_boot=n_boot, seed=seed)
            for arm in ("restore_m1", "restore_m2") if arm in got}
    if harmful:
        rows: dict[str, Any] = {}
        for mask in MASKS:
            row = {}
            if f"restore_{mask}" in got:
                row["forward"] = closure((got[f"restore_{mask}"][0], tuned), stock, tuned, n_boot=n_boot,
                                         seed=seed, raised=raised)
            if f"impose_{mask}" in got:
                row["reverse"] = closure((stock, got[f"impose_{mask}"][0]), stock, tuned, n_boot=n_boot,
                                         seed=seed, raised=raised)
            rows[mask] = row
        out["closure"] = rows
    return out


def _labels(variant: str, adapter: str, set_name: str, lang: str, dtype: str | None,
            read: Reader) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    """(the arm's labels, stock's, the adapter's) on the arm's pids, through the one pair reader."""
    mine, stock = read(variant, STOCK, set_name, lang, "dev", dtype=dtype)
    again, tuned = read(variant, adapter, set_name, lang, "dev", dtype=dtype)
    if mine != again:
        raise ValueError(f"{variant}/{set_name}_{lang}_dev changed between two reads")
    return mine, stock, tuned


def profile(layer: int, adapter: str, planned: set[tuple[str, str, str]], *, first: bool,
            dtype: str | None = None, n_boot: int = 2000, seed: int = 0,
            read: Reader | None = None, raised: bool = False) -> dict[str, Any]:
    """Every planned cell of ``adapter``'s patch arms. A planned cell that cannot be read is listed under
    ``missing`` with why and left out of its cell, never guessed. ``raised``: see ``closure``."""
    read = read or iv.read_pair
    variants = arm_variants(layer, adapter, first=first)
    cells: dict[str, Any] = {}
    missing: dict[str, str] = {}
    langs = [lang for lang in iv.PRIMARY_LANGS + iv.MORE_LANGS
             if any((v, s, lang) in planned for v in variants.values() for s in iv.DIRECTION_SETS)]
    for set_name in iv.DIRECTION_SETS:
        for lang in langs:
            got = {}
            for arm, variant in variants.items():
                if (variant, set_name, lang) not in planned:
                    continue
                try:
                    got[arm] = _labels(variant, adapter, set_name, lang, dtype, read)
                except (FileNotFoundError, ValueError, KeyError) as exc:
                    missing[f"{variant}/{set_name}_{lang}"] = str(exc)[:300]
            if got:
                cells[f"{set_name}_{lang}"] = cell(got, harmful=set_name == "harmful", n_boot=n_boot,
                                                   seed=seed, raised=raised)
    return {"adapter": adapter, "layer": int(layer), "first": bool(first), "variants": variants,
            "langs": langs, "n_boot": n_boot, "seed": seed, "cells": cells, "missing": missing}

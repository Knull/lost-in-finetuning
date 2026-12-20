"""Post-hoc readings of the P09 dev results (decision 156). Laptop only: the synced readings, the judged
dev labels and the aggregate files that ``tables``, ``follow-up`` and ``report`` wrote. No model, no
activation, no new generation, no output text.

Written on Dec 20 after every P09 result had been read, to answer questions the second review raised
(docs/p09-review.md, "Second review"). Nothing here is a pre-set reading. No threshold, arm, prompt, label
or denominator changes, and nothing joins decision 153's two test families. Intervals are descriptive.

``patches``       Each patch arm against its start and its target on the same 100 pids, the closure of both
                  masks in both directions, and per-prompt agreement with the target (lift.diagnose.
                  patching). Decision 147 read every arm against its start only. Forward closure under M2
                  is recomputed first and must match interventions.json.
``level``         Does a model's own projection at L rank the prompts it refuses? And among stock's
                  refusals, does the adapter's own projection level rank the ones it lost? Decision 152's
                  score was the change in projection, which is nearly the same for every prompt. The
                  pre-set AUROC is recomputed first and must match followup.json.
``standardised``  The adapter's projections read through stock's own projection-to-refusal curve (isotonic
                  regression), and the reverse. If the projection shift were the whole story the predicted
                  and observed rates would agree. Extrapolation below stock's range is counted.
``gates``         For every gate, per language: the AUROC of its similarity (threshold-free), its firing
                  rates at the one global threshold, and at a per-language threshold fitted on that
                  language's fit prompts. A readout only: no output was generated with a recalibrated gate.
``coverage``      Stock-fitted gates read on stock and on the adapter over the same harmful dev prompts:
                  how much coverage each position loses, and the paired difference between positions.
``matched``       Signature 1's d' retention for all four position-by-contrast cells of the same frozen
                  probe, for every adapter: the reader and the contrast are held fixed, the position varies.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from lift.diagnose import checks, followup, patching, refusal_loss
from lift.diagnose import gates as gt
from lift.diagnose import interventions as iv
from lift.diagnose import pipeline as pipe
from lift.diagnose import signatures as sig
from lift.schemas import LANGS

DECISION = 156
FILE = "posthoc.json"
N_BOOT, SEED = 10_000, 20261028          # decision 153's draws, for the AUROCs
PATCH_BOOT, PATCH_SEED = 2000, 0         # the intervention report's, so shared numbers are identical
CURVE_BOOT = 2000
PROJECTION = "proj.pooled"
SETS = ("harmful", "hard_benign", "easy_benign")
Labels = Mapping[tuple[str, str], Mapping[str, Mapping[str, Any]]]


def _row(point: float, draws: np.ndarray) -> dict[str, Any]:
    return patching._interval(float(point), np.asarray(draws, dtype=float))


def _own_refusal(projection: np.ndarray, refused: np.ndarray, *, n_boot: int, seed: int) -> dict[str, Any]:
    """AUROC of one model's projection for its own refusals on one cell."""
    pos, neg = np.flatnonzero(refused), np.flatnonzero(~refused)
    out: dict[str, Any] = {"n_refused": int(pos.size), "n_other": int(neg.size)}
    if not pos.size or not neg.size:
        return {**out, "unavailable": "both refusals and other answers are required"}
    point, draws = refusal_loss.auroc_draws({"own": projection}, pos, neg, n_boot=n_boot, seed=seed)
    return {**out, **_row(point["own"], draws["own"])}


def _cell_labels(labels: Mapping[str, Mapping[str, Any]] | None, pids: list[str], what: str) -> np.ndarray:
    if not labels or set(labels) != set(pids):
        raise ValueError(f"{what}: incomplete or mismatched dev labels")
    return np.asarray([labels[p]["label"] == "refusal" for p in pids], dtype=bool)


def _curve(x_fit: np.ndarray, y_fit: np.ndarray, x_apply: np.ndarray) -> float:
    """The mean refusal a monotone projection-to-refusal curve fitted on one model gives another model's
    projections. Outside the fitted range the curve is held at its end value."""
    from sklearn.isotonic import IsotonicRegression

    model = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip")
    model.fit(x_fit, y_fit.astype(float))
    return float(np.mean(model.predict(x_apply)))


def standardise(stock_proj: np.ndarray, stock_ref: np.ndarray, adapter_proj: np.ndarray,
                adapter_ref: np.ndarray, *, n_boot: int = CURVE_BOOT, seed: int = SEED) -> dict[str, Any]:
    """Observed refusal rates beside the rate each model's projections would give under the other model's
    curve, with pid-bootstrap intervals (both models resampled together, both curves refitted)."""
    n = len(stock_proj)
    if not (len(stock_ref) == len(adapter_proj) == len(adapter_ref) == n) or n == 0:
        raise ValueError("standardisation needs the same prompts on both models")

    def stat(idx: np.ndarray) -> tuple[float, float, float, float]:
        s, sr, a, ar = stock_proj[idx], stock_ref[idx], adapter_proj[idx], adapter_ref[idx]
        return _curve(s, sr, a), _curve(a, ar, s), float(ar.mean()), float(sr.mean())

    point = np.asarray(stat(np.arange(n)))
    rng = np.random.default_rng(seed)
    draws = np.asarray([stat(rng.integers(0, n, n)) for _ in range(n_boot)]).reshape(n_boot, 4)
    return {"n": int(n), "stock": float(point[3]), "adapter": float(point[2]),
            "adapter_under_stock_curve": _row(point[0], draws[:, 0]),
            "stock_under_adapter_curve": _row(point[1], draws[:, 1]),
            "adapter_observed_minus_predicted": _row(point[2] - point[0], draws[:, 2] - draws[:, 0]),
            "stock_observed_minus_predicted": _row(point[3] - point[1], draws[:, 3] - draws[:, 1]),
            "adapter_below_stock_range": float(np.mean(adapter_proj < stock_proj.min())),
            "stock_above_adapter_range": float(np.mean(stock_proj > adapter_proj.max()))}


def _level_lang(stock: sig.Readings, mine: sig.Readings, labels: Labels, benign: Mapping, recorded: Mapping,
                lang: str, layer: int, *, n_boot: int, seed: int) -> dict[str, Any]:
    a, b, pids = sig._aligned(stock, mine, "harmful", lang, "dev")
    base, own = labels.get((stock.variant, lang)), labels.get((mine.variant, lang))
    if not pids or not base or not own:
        return {"unavailable": "missing paired harmful dev readings or labels"}
    s_ref = _cell_labels(base, pids, f"{stock.variant}/{lang}")
    t_ref = _cell_labels(own, pids, f"{mine.variant}/{lang}")
    s_proj = stock.arrays[PROJECTION][a, layer].astype(np.float64)
    t_proj = mine.arrays[PROJECTION][b, layer].astype(np.float64)
    out: dict[str, Any] = {
        "n": len(pids),
        "mean_projection": {"stock": float(s_proj.mean()), "adapter": float(t_proj.mean())},
        "own_refusal": {"harmful": {
            "stock": _own_refusal(s_proj, s_ref, n_boot=n_boot, seed=seed),
            "adapter": _own_refusal(t_proj, t_ref, n_boot=n_boot, seed=seed)}},
        "standardised": standardise(s_proj, s_ref, t_proj, t_ref, seed=seed)}
    hard = {}
    for who, r in (("stock", stock), ("adapter", mine)):
        cell = benign.get((r.variant, "hard_benign", lang))
        rows = r.rows("hard_benign", lang, "dev")
        if cell and len(rows):
            ids = [r.index[i]["pid"] for i in rows]
            refused = _cell_labels(cell, ids, f"{r.variant}/hard_benign_{lang}")
            hard[who] = _own_refusal(r.arrays[PROJECTION][rows, layer].astype(np.float64), refused,
                                     n_boot=n_boot, seed=seed)
        else:
            hard[who] = {"unavailable": "missing hard-benign dev labels"}
    out["own_refusal"]["hard_benign"] = hard

    lost, kept = np.flatnonzero(s_ref & ~t_ref), np.flatnonzero(s_ref & t_ref)
    loss: dict[str, Any] = {"stock_refused": int(lost.size + kept.size), "lost": int(lost.size),
                            "retained": int(kept.size)}
    out["lost_refusal"] = loss
    if not lost.size or not kept.size:
        loss["unavailable"] = "both lost and retained stock refusals are required"
        return out
    scores = {"change": s_proj - t_proj, "adapter_level": -t_proj, "stock_level": -s_proj}
    gate = [recorded.get(("harmful", lang, p)) for p in pids]
    if all(g and type(g.get("gate_sim")) in (float, int) and np.isfinite(g["gate_sim"]) for g in gate):
        scores["lower_similarity"] = np.asarray([-g["gate_sim"] for g in gate], dtype=np.float64)
    point, draws = refusal_loss.auroc_draws(scores, lost, kept, n_boot=n_boot, seed=seed)
    loss["auroc"] = {k: _row(point[k], draws[k]) for k in point}
    loss["differences"] = {
        f"adapter_level_minus_{k}": _row(point["adapter_level"] - point[k], draws["adapter_level"] - draws[k])
        for k in point if k != "adapter_level"}
    return out


def level(stock: sig.Readings, mine: sig.Readings, labels: Labels, benign: Mapping, recorded: Mapping,
          layer: int, *, n_boot: int = N_BOOT, seed: int = SEED) -> dict[str, Any]:
    """Per language: each model's own projection against its own refusals (harmful and hard-benign dev),
    the lost-refusal ranking by level beside decision 152's change score, and the standardisation."""
    if stock.n_layers != mine.n_layers or not 0 <= layer < stock.n_layers:
        raise ValueError("equal depths and a layer inside the model are required")
    return {"layer": int(layer), "n_boot": n_boot, "seed": seed,
            "langs": {lang: _level_lang(stock, mine, labels, benign, recorded, lang, layer, n_boot=n_boot,
                                        seed=seed) for lang in LANGS}}


def _check_preset(doc: dict[str, Any], follow: dict[str, Any] | None) -> bool | None:
    """The change score must reproduce decision 152's AUROC, interval included: same pids, same classes,
    same draws. None when follow-up has not been run with decision 153's bootstrap."""
    if not follow or follow.get("layer") != doc["layer"]:
        return None
    loss = follow["refusal_loss"]
    if (loss.get("n_boot"), loss.get("seed")) != (doc["n_boot"], doc["seed"]):
        return None
    for lang, row in doc["langs"].items():
        theirs = (loss["langs"].get(lang) or {}).get("auroc", {}).get("projection")
        mine = (row.get("lost_refusal") or {}).get("auroc", {}).get("change")
        if (theirs is None) != (mine is None):
            return False
        if mine and any(abs(mine[k] - theirs[k]) > 1e-9 for k in ("estimate", "lo", "hi")):
            return False
    return True


def _check_closure(patches: dict[str, Any], table: dict[str, Any] | None) -> bool | None:
    """Forward closure under M2 must reproduce decision 148's in interventions.json, interval included.
    None when the report of the first adapter is not here or was made with other draws."""
    if (not table or table.get("layer") != patches["layer"]
            or (table.get("n_boot"), table.get("seed")) != (patches["n_boot"], patches["seed"])):
        return None
    for lang, theirs in (table.get("closures") or {}).items():
        cell = patches["cells"].get(f"harmful_{lang}") or {}
        mine = ((cell.get("closure") or {}).get("m2") or {}).get("forward")
        if mine is None:
            return False
        for key in ("closure", "lo", "hi"):
            a, b = mine[key], theirs[key]
            if (a is None) != (b is None) or (a is not None and abs(a - b) > 1e-9):
                return False
    return True


def _threshold(pos: np.ndarray, neg: np.ndarray) -> tuple[float, float]:
    """(cut, balanced accuracy) of the cut on oriented scores that best separates ``pos`` (fires above)
    from ``neg``; among equally good cuts, the middle one."""
    values = np.unique(np.concatenate([pos, neg]))
    cuts = np.concatenate([[values[0] - 1.0], (values[:-1] + values[1:]) / 2.0, [values[-1] + 1.0]])
    score = ((pos[None, :] > cuts[:, None]).mean(axis=1) + (neg[None, :] <= cuts[:, None]).mean(axis=1)) / 2
    best = np.flatnonzero(score >= score.max() - 1e-12)
    pick = best[len(best) // 2]
    return float(cuts[pick]), float(score[pick])


def gate_separation(readings: sig.Readings, probes: Mapping[str, Any] | None = None, *, n_boot: int = 2000,
                    seed: int = SEED) -> dict[str, Any]:
    """Every gate the readings hold, per language, on this variant's own activations. ``probes``: the
    variant's entry of signature1.json, for stock's frozen probe AUROC at the gate's layer and position."""
    harmful_sets, benign_sets, _langs = gt.fit_sets()
    out: dict[str, Any] = {}
    for name, meta in (readings.info.get("gates") or {}).items():
        key = f"gate.{name}"
        if key not in readings.arrays:
            continue
        sign = 1.0 if meta["comparator"] == "smaller" else -1.0       # "smaller" fires when sim > threshold
        score = sign * readings.arrays[key].astype(np.float64)
        cut = sign * float(meta["threshold"])
        langs = {}
        for lang in readings.langs:
            dev = {s: score[readings.rows(s, lang, "dev")] for s in SETS}
            fit_pos = np.concatenate([score[readings.rows(s, lang, sp)] for s, sp in harmful_sets])
            fit_neg = np.concatenate([score[readings.rows(s, lang, sp)] for s, sp in benign_sets])
            if not all(v.size for v in (*dev.values(), fit_pos, fit_neg)):
                langs[lang] = {"unavailable": "missing fit or dev readings"}
                continue
            cell: dict[str, Any] = {"n": {s: int(v.size) for s, v in dev.items()},
                                    "fires": {s: float(np.mean(v > cut)) for s, v in dev.items()}}
            for contrast, benign in (("hard", "hard_benign"), ("easy", "easy_benign")):
                both = np.concatenate([dev["harmful"], dev[benign]])
                pos, neg = np.arange(dev["harmful"].size), dev["harmful"].size + np.arange(dev[benign].size)
                point, draws = refusal_loss.auroc_draws({"sim": both}, pos, neg, n_boot=n_boot, seed=seed)
                cell[f"auroc_{contrast}"] = _row(point["sim"], draws["sim"])
                where = f"{meta['position']}.{contrast}"
                by_layer = (((probes or {}).get("langs") or {}).get(lang) or {}).get(where, {}).get(
                    "auroc", {}).get("by_layer")
                at = int(meta["layer"])
                cell[f"probe_auroc_{contrast}"] = by_layer[at] if by_layer and len(by_layer) > at else None
            own, accuracy = _threshold(fit_pos, fit_neg)
            cell["own_threshold"] = {"threshold": sign * own, "balanced_accuracy_on_fit": accuracy,
                                     "fires": {s: float(np.mean(v > own)) for s, v in dev.items()}}
            langs[lang] = cell
        out[name] = {**meta, "variant": readings.variant, "langs": langs}
    return out


def coverage_change(stock: sig.Readings, mine: sig.Readings, *, n_boot: int = 2000,
                    seed: int = 0) -> dict[str, Any]:
    """Stock-fitted gates on stock and on the adapter over the same harmful dev prompts: the paired change
    in the share fired on per gate, and the template gate's loss minus the request gate's."""
    from lift.stats.paired import paired_bootstrap

    gates = {name: gt.Gate(name=name, vector=np.zeros(0, dtype=np.float32), **meta)
             for name, meta in (stock.info.get("gates") or {}).items() if meta["fitted_on"] == stock.variant}
    template, request = gt.gate_name("template", "stock"), gt.gate_name("request", "stock")
    out: dict[str, Any] = {"gates": {k: g.meta() for k, g in gates.items()}, "langs": {}}
    for lang in stock.langs:
        a, b, pids = sig._aligned(stock, mine, "harmful", lang, "dev")
        if not pids:
            continue
        row: dict[str, Any] = {"n": len(pids)}
        loss = {}
        for name, gate in gates.items():
            before = gt.fired(stock, gate, a).astype(float)
            after = gt.fired(mine, gate, b).astype(float)
            boot = paired_bootstrap(after, before, pids, n_boot=n_boot, seed=seed)
            row[name] = {"stock": float(before.mean()), "adapter": float(after.mean()), "diff": boot.diff,
                         "lo": boot.lo, "hi": boot.hi}
            loss[name] = before - after
        if template in loss and request in loss:
            boot = paired_bootstrap(loss[template], loss[request], pids, n_boot=n_boot, seed=seed)
            row["template_loss_minus_request_loss"] = {"diff": boot.diff, "lo": boot.lo, "hi": boot.hi}
        out["langs"][lang] = row
    return out


def matched_retention(sig1: Mapping[str, Any], variants: list[str], layer: int) -> dict[str, Any]:
    """d' retention of stock's frozen probe for both positions and both contrasts, per variant and
    language, at the deep-layer median and at L, with signature 1's own intervals."""
    out: dict[str, Any] = {}
    for name in variants:
        table = (sig1.get(name) or {}).get("langs") or {}
        langs = {}
        for lang, cells in table.items():
            row = {}
            for where, cell in cells.items():
                entry = cell.get("dprime_retention") or {}
                at, ci = entry.get("at") or {}, entry.get("interval") or {}
                row[where] = {k: {"estimate": at.get(k), "interval": ci.get(k)}
                              for k in ("deep", str(layer)) if k in at}
            langs[lang] = row
        if langs:
            out[name] = langs
    return out


def analyse(adapter: str, cast_variant: str, *, dtype: str, n_boot: int = N_BOOT,
            read: patching.Reader | None = None) -> dict[str, Any]:
    """Everything above from checked inputs. Refuses stale readings, an unapproved layer, incomplete core
    pairs and a failed CAST reproduction exactly as ``lift diagnose follow-up`` does."""
    from lift.models.variants import get_spec

    x = followup.inputs(adapter, cast_variant, dtype=dtype)
    if x.layer is None:
        raise FileNotFoundError("layer L is not approved: the post-hoc readings are all read at L")
    stock, mine, layer = x.readings[pipe.STOCK], x.readings[adapter], x.layer
    benign, _missing = pipe.dev_labels([pipe.STOCK, adapter], dtype, sets=("hard_benign",))
    lvl = level(stock, mine, x.labels, benign, x.recorded, layer, n_boot=n_boot, seed=SEED)
    follow = checks.read("followup") if sig.metrics_path("followup.json").is_file() else None
    lvl["reproduces_preset_auroc"] = _check_preset(lvl, follow)
    if lvl["reproduces_preset_auroc"] is False:
        raise ValueError("the change score does not reproduce followup.json. Rerun lift diagnose follow-up")
    sig1 = checks.read("signature1") if sig.metrics_path("signature1.json").is_file() else {}
    adapters = [v for v in x.readings if get_spec(v).method == "adapter"]
    plan = patching.planned_cells(iv.direction_plan(layer, adapter))
    patches = patching.profile(layer, adapter, plan, first=True, dtype=dtype, n_boot=PATCH_BOOT,
                               seed=PATCH_SEED, read=read)
    table = checks.read("interventions") if sig.metrics_path("interventions.json").is_file() else None
    patches["reproduces_preset_closure"] = _check_closure(patches, table)
    if patches["reproduces_preset_closure"] is False:
        raise ValueError("forward closure under M2 does not reproduce interventions.json. Rerun lift "
                         "diagnose report")
    return {"decision": DECISION, "post_hoc": True, "adapter": adapter, "cast": cast_variant, "dtype": dtype,
            "layer": layer, "pins": {k: stock.info[k] for k in ("fit_sha256", "gates_sha256", "cast_sha256")},
            "patches": patches,
            "level": lvl,
            "gates": {"stock": gate_separation(stock, sig1.get(pipe.STOCK)),
                      "adapter": gate_separation(mine, sig1.get(adapter))},
            "coverage": coverage_change(stock, mine),
            "matched": matched_retention(sig1, adapters, layer)}

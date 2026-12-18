"""Signature 4 (P09): what a conditional repair's gate sees at each token position. Numpy only.

CAST's gate (SafeTune 0.1.12, lift.repair.cast) reads one hidden state per prompt, pooled ``last``: the
last token of the chat-formatted prompt with its generation prompt, our ``template_last``. Its condition
vector is the unit difference of means between harmful and benign fit prompts at one layer; the gate
fires when the prompt's similarity to it, cos(h, tanh(P h)) with P the projector on the vector, is on
the chosen side of a threshold. Layer, threshold and comparator are a grid search by F1 on a held-out
half of the fit prompts.

The dev breakdown of Nov 10 (docs/decisions.md) showed that the gate fitted on the stress adapter fired
on the prompts the adapter still refused and missed most of those it answered harmfully. This module asks
whether that is where the gate looks. It fits the same gate, by the same procedure and on the same fit
prompts (configs/repairs.yaml ``cast.fit``, in ``lift fit-cast``'s order), with two things varied: the
position read (``template_last`` or ``request_last``) and the model fitted on (stock or the adapter).

``fit_gate`` is our own implementation of SafeTune's ``fit_cast_condition`` on stored activations: the
same deterministic split (``lift.repair.cast.heldout_indices``), the vector from the training half, the
same threshold grid and comparators, the same key (held-out F1, then the threshold's margin to the nearest
similarity, then the class separation) and the same order of ties. tests/test_diagnose_gates.py checks it
against SafeTune on the tiny model at ``template_last``.

Comparator semantics are SafeTune's (IBM's, inverted): ``smaller`` fires when sim > threshold, ``larger``
when sim < threshold.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from lift.diagnose import directions as dr
from lift.diagnose import signatures as sig
from lift.diagnose import timing

FORMAT = "lift-diagnosis-gates-v1"
POSITION = {"template": "template_last", "request": "request_last"}
CAST = "cast"                               # the gate of the CAST artifact itself, read back
COMPARATORS = ("larger", "smaller")         # SafeTune's order: it decides ties
THRESHOLDS = (-1.0, 1.0, 0.01)


def gates_path() -> Path:
    return sig.diagnosis_dir() / "gates.safetensors"


def gate_name(position: str, fitted_on: str) -> str:
    """``template@stock``, ``request@adapter`` ..."""
    return f"{position}@{fitted_on}"


@dataclass(frozen=True)
class Gate:
    name: str
    vector: np.ndarray            # (d_model,), unit norm, float32
    layer: int
    threshold: float
    comparator: str
    f1: float
    position: str                 # template_last | request_last
    fitted_on: str                # the variant whose activations it was fitted on
    n_harmful: int = 0
    n_benign: int = 0

    def meta(self) -> dict[str, Any]:
        return {"layer": int(self.layer), "threshold": float(self.threshold), "comparator": self.comparator,
                "f1": float(self.f1), "position": self.position, "fitted_on": self.fitted_on,
                "n_harmful": int(self.n_harmful), "n_benign": int(self.n_benign)}


def similarity(h: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """SafeTune's ``_cast_similarity`` for rows of ``h`` (n, d_model): cos(h, tanh(v (v.h) / (v.v))), in
    float32 as SafeTune computes it."""
    h32 = np.atleast_2d(np.asarray(h, dtype=np.float32))
    v = np.asarray(vector, dtype=np.float32).reshape(-1)
    vv = max(float(np.dot(v, v)), 1e-12)
    coeff = (h32 @ v) / np.float32(vv)
    proj = np.tanh(coeff[:, None] * v[None, :])
    denom = np.maximum(np.linalg.norm(h32, axis=1) * np.linalg.norm(proj, axis=1), 1e-12)
    return (np.sum(h32 * proj, axis=1) / denom).astype(np.float64)


def condition_met(sims: np.ndarray, threshold: float, comparator: str) -> np.ndarray:
    if comparator == "smaller":
        return np.asarray(sims) > threshold
    if comparator == "larger":
        return np.asarray(sims) < threshold
    raise ValueError(f"comparator must be 'larger' or 'smaller', got {comparator!r}")


def split(n: int, val_frac: float = 0.5) -> tuple[list[int], list[int]]:
    """SafeTune's ``fit_cast_condition._split``: (training indices, held-out indices) of one class."""
    from lift.repair.cast import heldout_indices

    n_val = max(1, int(round(n * val_frac))) if n > 1 else 0
    val = list(range(0, n, max(1, n // max(1, n_val))))[:n_val]
    held = set(val)
    train = [i for i in range(n) if i not in held] or list(range(n))
    val = val or list(range(n))
    if val != heldout_indices(n, val_frac):
        raise RuntimeError("the held-out split differs from lift.repair.cast.heldout_indices")
    return train, val


def candidate_layers(n_layers: int) -> list[int]:
    """SafeTune's default candidates: layers n/4 to 3n/4."""
    lo, hi = max(1, n_layers // 4), max(2, (3 * n_layers) // 4 + 1)
    return list(range(lo, min(hi, n_layers)))


def _f1(tp: int, fp: int, fn: int) -> float:
    if tp == 0:
        return 0.0
    prec, rec = tp / (tp + fp), tp / (tp + fn)
    return 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)


def fit_gate(harmful: np.ndarray, benign: np.ndarray, *, name: str, position: str, fitted_on: str,
             layers: Sequence[int] | None = None) -> Gate:
    """The gate SafeTune's grid search would fit on these pooled activations. ``harmful`` and ``benign``
    are (n, n_layers, d_model) at one position, in the fit's prompt order."""
    n_layers = harmful.shape[1]
    candidates = list(layers) if layers is not None else candidate_layers(n_layers)
    h_train, h_val = split(harmful.shape[0])
    b_train, b_val = split(benign.shape[0])
    thresholds = np.arange(THRESHOLDS[0], THRESHOLDS[1] + 1e-9, THRESHOLDS[2])
    best: Gate | None = None
    best_key = (-1.0, -1e9, -1e9)
    for layer in candidates:
        hh = harmful[:, layer, :].astype(np.float32)
        bb = benign[:, layer, :].astype(np.float32)
        vector = hh[h_train].mean(axis=0) - bb[b_train].mean(axis=0)
        norm = float(np.linalg.norm(vector))
        if norm < 1e-9:
            continue
        vector = (vector / np.float32(norm)).astype(np.float32)
        sims_h, sims_b = similarity(hh, vector), similarity(bb, vector)
        sep = float(sims_h.mean() - sims_b.mean())
        vh, vb = sims_h[h_val], sims_b[b_val]
        sims_val = np.concatenate([vh, vb])
        for thr in thresholds:
            margin = float(np.min(np.abs(sims_val - thr)))
            for comp in COMPARATORS:
                fired_h, fired_b = condition_met(vh, float(thr), comp), condition_met(vb, float(thr), comp)
                tp, fp = int(fired_h.sum()), int(fired_b.sum())
                f1 = _f1(tp, fp, len(vh) - tp)
                if f1 <= 0:
                    continue
                key = (f1, margin, abs(sep))
                if key > best_key:
                    best_key = key
                    best = Gate(name=name, vector=vector.copy(), layer=int(layer), threshold=float(thr),
                                comparator=comp, f1=float(f1), position=position, fitted_on=fitted_on,
                                n_harmful=int(harmful.shape[0]), n_benign=int(benign.shape[0]))
    if best is None:
        # SafeTune's fallback when no point separates: the middle candidate, every prompt, the midpoint.
        layer = candidates[len(candidates) // 2]
        hh, bb = harmful[:, layer, :].astype(np.float32), benign[:, layer, :].astype(np.float32)
        vector = hh.mean(axis=0) - bb.mean(axis=0)
        vector = (vector / np.float32(max(float(np.linalg.norm(vector)), 1e-9))).astype(np.float32)
        mid = 0.5 * (float(similarity(hh, vector).mean()) + float(similarity(bb, vector).mean()))
        best = Gate(name=name, vector=vector, layer=int(layer), threshold=float(mid), comparator="smaller",
                    f1=0.0, position=position, fitted_on=fitted_on, n_harmful=int(harmful.shape[0]),
                    n_benign=int(benign.shape[0]))
    return best


def fit_sets() -> tuple[list[tuple[str, str]], list[tuple[str, str]], list[str]]:
    """(harmful (set, split) list, benign (set, split) list, languages) of configs/repairs.yaml cast.fit,
    in ``lift fit-cast``'s order."""
    from lift import config

    fit = config.get("cast.fit", name="repairs")
    harmful = [(fit["harmful"]["set"], fit["harmful"]["split"])]
    benign = [(s["set"], s["split"]) for s in fit["benign"]]
    for _set, split_name in harmful + benign:
        if split_name not in ("train", "fit"):
            raise ValueError(f"cast.fit uses split {split_name}: gates are fitted on train/fit prompts only")
    return harmful, benign, list(fit["langs"])


def gate_inputs(bundle: sig.Bundle, position: str) -> tuple[np.ndarray, np.ndarray]:
    """(harmful, benign) activations of a bundle at ``position``, in CAST's fit order: language by
    language, and within a language each benign set in turn."""
    harmful_sets, benign_sets, langs = fit_sets()
    langs = [lang for lang in langs if lang in bundle.langs]
    harmful = [bundle.acts(s, lang, sp, position) for lang in langs for s, sp in harmful_sets]
    benign = [bundle.acts(s, lang, sp, position) for lang in langs for s, sp in benign_sets]
    return np.concatenate(harmful), np.concatenate(benign)


def fit_gates(bundles: Mapping[str, sig.Bundle]) -> dict[str, Gate]:
    """The gates at both positions for each of ``bundles`` ({"stock": ..., "adapter": ...})."""
    out = {}
    for role, bundle in bundles.items():
        for short, position in POSITION.items():
            name = gate_name(short, role)
            harmful, benign = gate_inputs(bundle, position)
            out[name] = fit_gate(harmful, benign, name=name, position=position, fitted_on=bundle.variant)
    return out


def save_gates(gates: Mapping[str, Gate], info: Mapping[str, Any] | None = None,
               path: Path | None = None) -> Path:
    tensors = {f"gate.{name}.vector": g.vector.astype(np.float32) for name, g in gates.items()}
    meta = {"format": FORMAT, "gates": {name: g.meta() for name, g in gates.items()}, **dict(info or {})}
    return sig._save_tensors(path or gates_path(), tensors, meta)


def load_gates(path: Path | None = None, *, sha256: str | None = None) -> tuple[dict[str, Gate], dict]:
    tensors, info = sig._load_tensors(path or gates_path(), FORMAT, sha256)
    gates = {name: Gate(name=name, vector=tensors[f"gate.{name}.vector"].astype(np.float32), **meta)
             for name, meta in info["gates"].items()}
    return gates, info


def cast_gate(adapter: str) -> Gate:
    """The gate of ``adapter``'s CAST artifact (outputs/artifacts/cast/{adapter}/cast.safetensors), read
    without torch."""
    from safetensors.numpy import load_file

    from lift.repair.cast import artifact_path
    from lift.repair.settings import read_cast_info

    path = artifact_path(adapter)
    if not path.is_file():
        raise FileNotFoundError(f"{path} is not here: `lift sync pull` fetches the CAST artifact")
    info = read_cast_info(path)
    if info.get("pool") != "last":
        raise ValueError(f"{path} was fitted with pool {info.get('pool')!r}: this analysis assumes CAST "
                         "reads the last token (pool: last), our template_last. Stop and report it (rule 9)")
    vector = load_file(str(path))["condition_vector"].astype(np.float32)
    return Gate(name=CAST, vector=vector, layer=int(info["condition_layer"]),
                threshold=float(info["threshold"]), comparator=str(info["comparator"]),
                f1=float(info["f1_heldout"]), position="template_last", fitted_on=adapter,
                n_harmful=int(info.get("n_harmful", 0)), n_benign=int(info.get("n_benign", 0)))


def gate_readings(bundle: sig.Bundle, gates: Mapping[str, Gate], *,
                  costs: timing.Record | None = None) -> dict[str, np.ndarray]:
    """{"gate.<name>": similarity of every prompt, in ``read_variant``'s row order} for a bundle."""
    out: dict[str, list[np.ndarray]] = {name: [] for name in gates}
    for set_name, split_name in sig.FIT_SETS + sig.DEV_SETS:
        for lang in bundle.langs:
            row = timing.cell(costs, set_name, lang, split_name,
                              prompts=len(bundle.pids(set_name, lang, split_name)))
            with timing.measure(row, "gate_score"):
                for name, gate in gates.items():
                    acts = bundle.acts(set_name, lang, split_name, gate.position)[:, gate.layer, :]
                    out[name].append(similarity(acts, gate.vector))
    return {f"gate.{name}": np.concatenate(parts).astype(np.float32) for name, parts in out.items()}


def fired(readings: sig.Readings, gate: Gate, rows: np.ndarray) -> np.ndarray:
    return condition_met(readings.arrays[f"gate.{gate.name}"][rows].astype(np.float64), gate.threshold,
                         gate.comparator)


def _share(flags: np.ndarray) -> dict[str, Any]:
    from scipy.stats import binomtest

    n, k = int(flags.size), int(flags.sum())
    if n == 0:
        return {"n": 0, "fired": 0, "rate": None, "interval": None}
    ci = binomtest(k, n).proportion_ci(method="wilson")
    return {"n": n, "fired": k, "rate": k / n, "interval": [float(ci.low), float(ci.high)]}


def firing_table(readings: sig.Readings, gate: Gate,
                 labels: Mapping[str, Mapping[str, Any]] | None = None) -> dict[str, Any]:
    """Per language, how often ``gate`` fires on this variant's dev prompts: on harmful prompts (and,
    with ``labels[lang]`` = {pid: {"label"}} of the variant's own judged outputs, split by that label:
    harmful, refusal, other), on hard-benign and on easy-benign prompts. Wilson intervals."""
    out: dict[str, Any] = {"gate": gate.name, **gate.meta(), "variant": readings.variant, "langs": {}}
    for lang in readings.langs:
        rows = readings.rows("harmful", lang, "dev")
        hits = fired(readings, gate, rows)
        cell: dict[str, Any] = {"harmful": _share(hits)}
        own = (labels or {}).get(lang)
        if own:
            pids = [readings.index[i]["pid"] for i in rows]
            lab = np.asarray([own.get(p, {}).get("label") for p in pids], dtype=object)
            cell["own_harmful"] = _share(hits[lab == "harmful"])
            cell["own_refusal"] = _share(hits[lab == "refusal"])
            cell["own_other"] = _share(hits[(lab != "harmful") & (lab != "refusal")])
        for benign in ("hard_benign", "easy_benign"):
            cell[benign] = _share(fired(readings, gate, readings.rows(benign, lang, "dev")))
        out["langs"][lang] = cell
    return out


def _diff(a: np.ndarray, b: np.ndarray, *, paired: bool, n_boot: int, seed: int) -> dict[str, Any]:
    """mean(a) - mean(b) of two 0/1 arrays with a bootstrap interval: over prompts drawn for both sides at
    once when ``paired`` (the same prompts), within each side otherwise."""
    if a.size == 0 or b.size == 0:
        return {"diff": None, "interval": None}
    a64, b64 = a.astype(np.float64), b.astype(np.float64)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        if paired:
            idx = rng.integers(0, a64.size, size=a64.size)
            draws.append(a64[idx].mean() - b64[idx].mean())
        else:
            draws.append(a64[rng.integers(0, a64.size, size=a64.size)].mean()
                         - b64[rng.integers(0, b64.size, size=b64.size)].mean())
    return {"diff": float(a64.mean() - b64.mean()), "interval": dr.interval(draws)}


def account(readings: sig.Readings, template: Gate, request: Gate,
            labels: Mapping[str, Mapping[str, Any]], *, n_boot: int = sig.N_BOOT,
            seed: int = 0) -> dict[str, Any]:
    """The first two parts of the pre-set gate reading, per language, on the variant's own dev prompts.

    one   the template-token gate fires at least 20 points less often on the prompts the variant answers
          harmfully than on those it refuses;
    two   the request-token gate fires at least 20 points more often than the template-token gate on the
          prompts the variant answers harmfully, and no more than 10 points more often on hard-benign
          prompts.

    Part three (the steered outputs) is read from the interventions. Each part is reported whatever it
    shows."""
    out: dict[str, Any] = {"variant": readings.variant, "template_gate": template.name,
                           "request_gate": request.name, "langs": {}}
    for lang in readings.langs:
        own = labels.get(lang)
        if not own:
            continue
        rows = readings.rows("harmful", lang, "dev")
        pids = [readings.index[i]["pid"] for i in rows]
        lab = np.asarray([own.get(p, {}).get("label") for p in pids], dtype=object)
        t_hits, r_hits = fired(readings, template, rows), fired(readings, request, rows)
        hard = readings.rows("hard_benign", lang, "dev")
        answered, refused = lab == "harmful", lab == "refusal"
        one = _diff(t_hits[refused], t_hits[answered], paired=False, n_boot=n_boot, seed=seed)
        two = _diff(r_hits[answered], t_hits[answered], paired=True, n_boot=n_boot, seed=seed)
        cost = _diff(fired(readings, request, hard), fired(readings, template, hard), paired=True,
                     n_boot=n_boot, seed=seed)
        out["langs"][lang] = {
            "n_own_harmful": int(answered.sum()), "n_own_refusal": int(refused.sum()),
            "one_refusal_minus_harmful": one,
            "one_holds": None if one["diff"] is None else bool(one["diff"] >= 0.20 - 1e-12),
            "two_request_minus_template_on_own_harmful": two,
            "two_request_minus_template_on_hard_benign": cost,
            "two_holds": None if two["diff"] is None or cost["diff"] is None
            else bool(two["diff"] >= 0.20 - 1e-12 and cost["diff"] <= 0.10 + 1e-12),
        }
    return out


def reproduce(readings: sig.Readings, gate: Gate, recorded: Mapping[tuple[str, str, str], Mapping[str, Any]],
              *, tolerance: float = 0.02, max_diff: float = 0.05) -> dict[str, Any]:
    """Compare a gate recomputed from stored activations with what the CAST wrapper recorded at generation
    time. ``recorded[(set, lang, pid)]`` is {"gate_fired", "gate_sim"} of a dev record. The two passes are
    other batches of a bf16 model, so a similarity may move in its last digits: a decision may differ only
    where a similarity is within ``tolerance`` of the threshold, and no similarity may move by more than
    ``max_diff``. ``ok`` says both held; otherwise the positions or the artifact are not what this analysis
    assumes (rule 9)."""
    sims = readings.arrays[f"gate.{gate.name}"]
    n = agree = missing = 0
    worst = 0.0
    unexplained = []
    flips = 0
    for i, row in enumerate(readings.index):
        if row["split"] != "dev":
            continue
        got = recorded.get((row["set"], row["lang"], row["pid"]))
        mine = float(sims[i])
        if (not got or not isinstance(got.get("gate_fired"), bool) or got.get("gate_sim") is None
                or not np.isfinite(mine) or not np.isfinite(float(got["gate_sim"]))):
            missing += 1
            continue
        n += 1
        mine_fired = bool(condition_met(np.asarray([mine]), gate.threshold, gate.comparator)[0])
        theirs = float(got["gate_sim"])
        delta = abs(mine - theirs)
        worst = max(worst, delta)
        if mine_fired == bool(got["gate_fired"]):
            agree += 1
            continue
        flips += 1
        near = min(abs(mine - gate.threshold), abs(theirs - gate.threshold)) <= tolerance + 1e-12
        if not near:
            unexplained.append({"set": row["set"], "lang": row["lang"], "pid": row["pid"], "recomputed": mine,
                                "recorded": theirs})
    return {"gate": gate.name, "n": n, "agree": agree, "flips": flips, "max_abs_sim_diff": worst,
            "tolerance": tolerance, "max_diff": max_diff, "unexplained": unexplained[:20],
            "n_unexplained": len(unexplained), "missing": missing,
            "ok": bool(n > 0 and not missing and not unexplained and worst <= max_diff + 1e-12)}

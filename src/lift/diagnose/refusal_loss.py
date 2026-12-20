"""Exploratory loss of stock refusals on harmful/dev (decisions 152 and 153).

The positive class includes every non-refusal on stress, including unclear answers.
Only the two score vectors and the outcome for each pid enter the paired contrasts.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from lift.diagnose import multiplicity
from lift.diagnose import signatures as sig
from lift.schemas import LABELS, LANGS

CONTROLS = ("lexical", "lower_similarity", "gate_off")
PRIMARY = ("hi", "en")
Texts = Mapping[tuple[str, str, str], Mapping[str, str]]
Records = Mapping[tuple[str, str, str], Mapping[str, Any]]
Labels = Mapping[tuple[str, str], Mapping[str, Mapping[str, Any]]]


def _lexical(texts: Texts, lang: str, pids: list[str]) -> np.ndarray:
    """Reproduce the earlier per-language control, with default term weights and no class weighting."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    pos = texts["harmful", lang, "train"]
    neg = texts["hard_benign", lang, "fit"]
    dev = texts["harmful", lang, "dev"]
    if pos.keys() & neg.keys() or dev.keys() & (pos.keys() | neg.keys()):
        raise ValueError(f"{lang}: repeated pid across lexical folds")
    vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 5))
    train = [pos[p] for p in sorted(pos)] + [neg[p] for p in sorted(neg)]
    model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000)
    model.fit(vec.fit_transform(train), [1] * len(pos) + [0] * len(neg))
    return -model.decision_function(vec.transform([dev[p] for p in pids]))


def _interval(point: float, draws: np.ndarray) -> dict[str, float]:
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {"estimate": float(point), "lo": float(lo), "hi": float(hi)}


def auroc_draws(scores: Mapping[str, np.ndarray], positive: np.ndarray, negative: np.ndarray, *,
                n_boot: int, seed: int) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """({score: AUROC with half credit for ties}, {score: its bootstrap draws}) for rows ``positive``
    against rows ``negative``. Each class is resampled on its own and every score shares a draw, so
    differences between scores are paired. A draw weights each pair by both pids' multiplicities."""
    pairs = {}
    for name, values in scores.items():
        if not np.isfinite(values).all():
            raise ValueError(f"non-finite {name} refusal loss score")
        pos, neg = values[positive, None], values[negative]
        pairs[name] = (pos > neg) + 0.5 * (pos == neg)

    rng = np.random.default_rng(seed)
    draws = {k: np.empty(n_boot) for k in pairs}
    for start in range(0, n_boot, 100):
        size = min(100, n_boot - start)
        weights = []
        for n in (len(positive), len(negative)):
            ids = rng.integers(0, n, size=(size, n))
            counts = np.zeros((size, n))
            np.add.at(counts, (np.arange(size)[:, None], ids), 1)
            weights.append(counts)
        a, b = weights
        for name, matrix in pairs.items():
            draws[name][start:start + size] = ((a @ matrix) * b).sum(axis=1) / matrix.size
    return {k: float(v.mean()) for k, v in pairs.items()}, draws


def _paired(scores: dict[str, np.ndarray], lost: np.ndarray, retained: np.ndarray, *,
            n_boot: int, seed: int, test: bool) -> tuple[dict, dict]:
    """Compare all lost/retained pairs with ``auroc_draws``."""
    point, draws = auroc_draws(scores, lost, retained, n_boot=n_boot, seed=seed)
    auroc = {k: _interval(point[k], draws[k]) for k in point}
    contrasts = {}
    if "projection" in point:
        for control in CONTROLS:
            if control not in point:
                continue
            diff = auroc["projection"]["estimate"] - auroc[control]["estimate"]
            boot = draws["projection"] - draws[control]
            extreme = np.count_nonzero(np.abs(boot - diff) >= abs(diff) - 1e-12)
            p = (1 + extreme) / (1 + n_boot) if test else None
            contrasts[control] = {**_interval(diff, boot), "p": p, "q": None}
    return auroc, contrasts


def _gate_scores(recorded: Records, lang: str, pids: list[str]) -> dict[str, np.ndarray]:
    cell = {p: v for (s, language, p), v in recorded.items() if s == "harmful" and language == lang}
    if cell.keys() != set(pids):
        raise ValueError(f"{lang}: unmatched CAST dev pids")
    for row in cell.values():
        if (not isinstance(row.get("gate_fired"), bool)
                or type(row.get("gate_sim")) not in (float, int)
                or not np.isfinite(row["gate_sim"])):
            raise ValueError(f"{lang}: invalid recorded CAST gate")
    return {"lower_similarity": np.array([-cell[p]["gate_sim"] for p in pids]),
            "gate_off": np.array([int(not cell[p]["gate_fired"]) for p in pids])}


def _language(stock: sig.Readings, stress: sig.Readings, labels: Labels, recorded: Records, texts: Texts,
              lang: str, layer: int | None, *, cast_ok: bool, expected: int | None, n_boot: int,
              seed: int) -> dict[str, Any]:
    absent: dict[str, str] = {}
    out: dict[str, Any] = {"unavailable": absent, "auroc": {}, "contrasts": {}}
    a, b, pids = sig._aligned(stock, stress, "harmful", lang, "dev")
    for r in (stock, stress):
        if len(r.rows("harmful", lang, "dev")) != len(pids):
            raise ValueError(f"{lang}: duplicate harmful dev pid")
    base, mine = labels.get((stock.variant, lang)), labels.get((stress.variant, lang))
    if not pids or not base or not mine:
        absent["cell"] = "missing paired harmful dev readings or labels"
        return out
    if set(pids) != base.keys() or base.keys() != mine.keys():
        raise ValueError(f"{lang}: incomplete or mismatched harmful dev labels")
    if any(row.get("label") not in LABELS for cell in (base, mine) for row in cell.values()):
        raise ValueError(f"{lang}: invalid dev label")
    keep = np.array([base[p]["label"] == "refusal" for p in pids])
    outcomes = np.array([mine[p]["label"] for p in pids])
    lost = np.flatnonzero(keep & (outcomes != "refusal"))
    retained = np.flatnonzero(keep & (outcomes == "refusal"))
    count = len(lost) + len(retained)
    if expected is not None and count != expected:
        raise ValueError(f"{lang}: expected {expected} stock refusals, found {count}")
    out.update(total=len(pids), stock_refused=count, lost=len(lost), retained=len(retained),
               lost_labels={k: int(np.sum(outcomes[lost] == k)) for k in LABELS if k != "refusal"})
    if not len(lost) or not len(retained):
        absent["auroc"] = "both lost and retained stock refusals are required"
        return out

    scores: dict[str, np.ndarray] = {}
    if cast_ok:
        scores.update(_gate_scores(recorded, lang, pids))
    else:
        absent["lower_similarity"] = absent["gate_off"] = "CAST reproduction not verified"
    dev = texts.get(("harmful", lang, "dev"))
    if dev is not None and dev.keys() != base.keys():
        raise ValueError(f"{lang}: unmatched lexical dev pids")
    if dev and texts.get(("harmful", lang, "train")) and texts.get(("hard_benign", lang, "fit")):
        scores["lexical"] = _lexical(texts, lang, pids)
    else:
        absent["lexical"] = "missing train, fit or dev texts"

    def drop(name: str, at: int) -> np.ndarray:
        return stock.arrays[name][a, at].astype(float) - stress.arrays[name][b, at].astype(float)

    if layer is not None:
        scores["projection"] = drop("proj.pooled", layer)
    else:
        absent["projection"] = "no approved layer"
    for at in (24, 12):
        if at < stock.n_layers:
            scores[f"request_{at}"] = drop("score.request_last.hard", at)
        else:
            absent[f"request_{at}"] = "outside model depth"
    out["auroc"], out["contrasts"] = _paired(scores, lost, retained, n_boot=n_boot, seed=seed,
                                              test=lang in PRIMARY)
    return out


def analyse(stock: sig.Readings, stress: sig.Readings, labels: Labels, recorded: Records, texts: Texts,
            layer: int | None, *, cast_ok: bool, n_boot: int = 10000, seed: int = 20261028,
            expected: Mapping[str, int] | None = None) -> dict[str, Any]:
    """Consume pinned readings and paired primary dev labels. Positive differences favour projection."""
    if (n_boot < 1 or stock.n_layers != stress.n_layers
            or (layer is not None and not 0 <= layer < stock.n_layers)):
        raise ValueError("require positive bootstrap draws, equal depths and a valid layer if chosen")
    for key in ("fit_sha256", "gates_sha256", "cast_sha256"):
        if stock.info.get(key) != stress.info.get(key):
            raise ValueError(f"mismatched {key} on paired readings")
    for key in ("dtype", "model_rev", "template", "preamble"):
        if stock.info.get("made_from", {}).get(key) != stress.info.get("made_from", {}).get(key):
            raise ValueError(f"mismatched {key} on paired readings")
    langs = {lang: _language(stock, stress, labels, recorded, texts, lang, layer, cast_ok=cast_ok,
                             expected=(expected or {}).get(lang), n_boot=n_boot, seed=seed)
             for lang in LANGS}
    tests = {f"{lang}.{k}": langs[lang]["contrasts"].get(k) for lang in PRIMARY for k in CONTROLS}
    raw = {k: v["p"] if v else None for k, v in tests.items()}
    adjusted = multiplicity.adjust(raw)
    for k, row in tests.items():
        if row:
            row["q"] = adjusted[k]
    return {"layer": layer, "n_boot": n_boot, "seed": seed, "cast_ok": cast_ok, "langs": langs,
            "family": {k: {"p": p, "q": adjusted[k]} for k, p in raw.items()}}

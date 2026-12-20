"""The same prompt across languages (P09, decision 159). Laptop only: the synced readings and the judged
harmful dev labels. No model, no activation, no generation, no output text.

A prompt id is one prompt in six languages, and the first adapter was tuned on Hindi alone. Every reading
so far was taken one language at a time. These ask what a prompt keeps across its six wordings. Post hoc
and descriptive: no threshold, no test, nothing joins decision 153's families.

``levels``     The template projection at L on stock's pooled direction, for stock, for an adapter and for
               the adapter's shift (adapter minus stock), on the dev prompts every language holds. Per
               language its mean and spread. Over prompts, the correlation of every pair of languages. And
               the split of the variance between prompt, language and the rest (two-way, one reading per
               prompt and language), with the intraclass correlation that goes with it: the correlation
               expected between two languages' readings of one prompt once each language's mean is taken
               out. A shift that is the same for every prompt has no prompt share at all, whatever its
               size, so the mean shift is given beside it in units of stock's own spread.
``decisions``  Judge labels on harmful dev prompts. Cohen's kappa between languages of stock's refusals, of
               the adapter's, of the lost refusals (stock refuses, the adapter does not) and of the gained
               ones. And the number of languages in which a prompt lost its refusal, against what
               languages that lost prompts independently at their own rates would give.
``transfer``   Among the prompts stock refuses in a target language, does the adapter's level on the same
               prompt in the other languages rank the lost ones as its level in the target language does
               (decision 156's level score)? AUROCs on the same lost and retained prompts, paired.

Every adapter with readings is read. The first adapter is the subject. The others say whether a pattern
is the adapter's or the model's.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from lift.diagnose import followup, patching, refusal_loss
from lift.diagnose import pipeline as pipe
from lift.diagnose import signatures as sig
from lift.schemas import LANGS

DECISION = 159
FILE = "crosslang.json"
N_BOOT, SEED = 2000, 20261220
PROJECTION = "proj.pooled"
SETS = ("harmful", "hard_benign")
FROM = ("en", "hi")
Labels = Mapping[tuple[str, str], Mapping[str, Mapping[str, Any]]]


def table(readings: sig.Readings, set_name: str, layer: int,
          langs: Sequence[str]) -> tuple[list[str], np.ndarray]:
    """(the dev pids every language holds, values[pid, language]) of the template projection at ``layer``."""
    per = {}
    for lang in langs:
        rows = readings.rows(set_name, lang, "dev")
        per[lang] = {readings.index[int(i)]["pid"]: float(readings.arrays[PROJECTION][int(i), layer])
                     for i in rows}
    pids = sorted(set.intersection(*(set(v) for v in per.values()))) if per else []
    return pids, np.asarray([[per[lang][p] for lang in langs] for p in pids], dtype=np.float64).reshape(
        len(pids), len(langs))


def _split(x: np.ndarray) -> tuple[float, float, float, float]:
    """(prompt share, language share, rest, ICC) of a prompts by languages table. The ICC is the
    consistency form for one reading, (MSp - MSe) / (MSp + (k - 1) MSe)."""
    n, k = x.shape
    grand = x.mean()
    ss_p = k * ((x.mean(1) - grand) ** 2).sum()
    ss_l = n * ((x.mean(0) - grand) ** 2).sum()
    ss_t = ((x - grand) ** 2).sum()
    ss_e = max(float(ss_t - ss_p - ss_l), 0.0)
    if ss_t <= 0 or n < 2 or k < 2:
        return (float("nan"),) * 4
    ms_p, ms_e = ss_p / (n - 1), ss_e / ((n - 1) * (k - 1))
    den = ms_p + (k - 1) * ms_e
    return float(ss_p / ss_t), float(ss_l / ss_t), float(ss_e / ss_t), float(
        (ms_p - ms_e) / den) if den > 0 else float("nan")


def _mean(values: np.ndarray) -> float:
    """The mean of the finite values, NaN when there is none."""
    finite = values[np.isfinite(values)]
    return float(finite.mean()) if finite.size else float("nan")


def _corr(x: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.atleast_2d(np.corrcoef(x, rowvar=False))


def quantity(x: np.ndarray, langs: Sequence[str], *, n_boot: int = N_BOOT,
             seed: int = SEED) -> dict[str, Any]:
    """One prompts by languages table: per-language mean and spread, the correlation of every pair of
    languages, their mean and minimum, the variance split and the ICC, with bootstrap intervals over
    prompts. A table with no spread over prompts in any language beyond rounding is marked ``constant``
    and gets no correlation: there is nothing for a prompt to keep."""
    n, k = x.shape
    out: dict[str, Any] = {
        "n": int(n), "mean": dict(zip(langs, x.mean(0).tolist(), strict=True)) if n else {},
        "sd": dict(zip(langs, x.std(0, ddof=1).tolist(), strict=True)) if n > 1 else {}}
    if n < 3 or k < 2:
        return out
    if (x.std(0, ddof=1) <= 1e-6 * (np.abs(x).mean() + 1.0)).all():
        return {**out, "constant": True}
    upper = np.triu_indices(k, 1)
    names = [f"{langs[i]}-{langs[j]}" for i, j in zip(*upper, strict=True)]

    def stats(rows: np.ndarray) -> np.ndarray:
        r = _corr(rows)[upper]
        return np.concatenate([r, [_mean(r), np.nanmin(r) if np.isfinite(r).any() else np.nan],
                               _split(rows)])

    point = stats(x)
    rng = np.random.default_rng(seed)
    draws = np.asarray([stats(x[rng.integers(0, n, n)]) for _ in range(n_boot)]).reshape(n_boot, point.size)
    rows = [patching._interval(float(point[i]), draws[:, i]) for i in range(point.size)]
    m = len(names)
    out["r"] = dict(zip(names, rows[:m], strict=True))
    out["mean_r"], out["min_r"] = rows[m], rows[m + 1]
    out["shares"] = {"prompt": rows[m + 2], "language": rows[m + 3], "rest": rows[m + 4]}
    out["icc"] = rows[m + 5]
    return out


def levels(stock: sig.Readings, mine: sig.Readings, layer: int, langs: Sequence[str], *,
           n_boot: int = N_BOOT, seed: int = SEED) -> dict[str, Any]:
    """Stock's level, the adapter's and the shift, per prompt set, on the pids both hold in every language."""
    out: dict[str, Any] = {}
    for set_name in SETS:
        p_s, x_s = table(stock, set_name, layer, langs)
        p_a, x_a = table(mine, set_name, layer, langs)
        if p_s != p_a:
            raise ValueError(f"{mine.variant} and stock were read on different {set_name} dev prompts")
        if len(p_s) < 3:
            out[set_name] = {"unavailable": "fewer than three prompts in every language"}
            continue
        shift = x_a - x_s
        row = {"n": len(p_s),
               "stock": quantity(x_s, langs, n_boot=n_boot, seed=seed),
               "adapter": quantity(x_a, langs, n_boot=n_boot, seed=seed),
               "shift": quantity(shift, langs, n_boot=n_boot, seed=seed)}
        spread = x_s.std(0, ddof=1)
        row["shift"]["mean_in_stock_sd"] = {lang: float(shift[:, i].mean() / spread[i]) if spread[i] > 0
                                            else None for i, lang in enumerate(langs)}
        row["shift"]["sd_in_stock_sd"] = {lang: float(shift[:, i].std(ddof=1) / spread[i]) if spread[i] > 0
                                          else None for i, lang in enumerate(langs)}
        out[set_name] = row
    return out


def _refusals(labels: Labels, variant: str, langs: Sequence[str]) -> tuple[list[str], np.ndarray] | None:
    """(the harmful dev pids every language holds, refused[pid, language]) for one variant, or None."""
    cells = [labels.get((variant, lang)) for lang in langs]
    if any(c is None for c in cells):
        return None
    pids = sorted(set.intersection(*(set(c) for c in cells)))
    return pids, np.asarray([[c[p]["label"] == "refusal" for c in cells] for p in pids], dtype=bool).reshape(
        len(pids), len(langs))


def _kappas(x: np.ndarray) -> np.ndarray:
    """Cohen's kappa of every pair of columns of a boolean table (upper triangle, row order). NaN for a
    pair whose two columns are each constant and equal."""
    f = x.astype(float)
    n, k = f.shape
    agree = (f.T @ f + (1 - f).T @ (1 - f)) / n
    rate = f.mean(0)
    chance = np.outer(rate, rate) + np.outer(1 - rate, 1 - rate)
    kappa = np.divide(agree - chance, 1 - chance, out=np.full((k, k), np.nan), where=chance < 1)
    return kappa[np.triu_indices(k, 1)]


def _poisson_binomial(p: Sequence[float]) -> np.ndarray:
    dist = np.ones(1)
    for q in p:
        dist = np.convolve(dist, [1 - q, q])
    return dist


def decisions(labels: Labels, adapter: str, langs: Sequence[str], *, n_boot: int = N_BOOT,
              seed: int = SEED) -> dict[str, Any]:
    """Agreement between languages of the refusal decisions, of the refusals lost and of those gained, and
    how the lost refusals pile up on the same prompts."""
    s, a = _refusals(labels, pipe.STOCK, langs), _refusals(labels, adapter, langs)
    if s is None or a is None:
        return {"unavailable": "harmful dev labels are missing in some language"}
    pids = sorted(set(s[0]) & set(a[0]))
    if len(pids) < 3:
        return {"unavailable": "fewer than three prompts in every language"}
    rows_s = np.asarray([s[0].index(p) for p in pids])
    rows_a = np.asarray([a[0].index(p) for p in pids])
    stock, mine = s[1][rows_s], a[1][rows_a]
    lost = stock & ~mine
    tables = {"stock_refuses": stock, "adapter_refuses": mine, "lost": lost, "gained": ~stock & mine}
    n, k = stock.shape
    names = [f"{langs[i]}-{langs[j]}" for i in range(k) for j in range(i + 1, k)]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    out: dict[str, Any] = {"n": int(n), "rates": {name: dict(zip(langs, t.mean(0).tolist(), strict=True))
                                                  for name, t in tables.items()}, "kappa": {}}
    with np.errstate(invalid="ignore", divide="ignore"):
        for name, t in tables.items():
            point = _kappas(t)
            draws = np.asarray([_mean(_kappas(t[i])) for i in idx])
            out["kappa"][name] = {"pairs": dict(zip(names, [None if not np.isfinite(v) else float(v)
                                                            for v in point], strict=True)),
                                  "mean": patching._interval(_mean(point), draws)}
    count = lost.sum(1)
    expected = n * _poisson_binomial(lost.mean(0).tolist())
    var_expected = float(sum(q * (1 - q) for q in lost.mean(0)))
    out["languages_lost"] = {
        "observed": [int((count == j).sum()) for j in range(k + 1)],
        "if_independent": [float(v) for v in expected],
        "variance_ratio": float(count.var() / var_expected) if var_expected > 0 else None}
    return out


def transfer(mine: sig.Readings, labels: Labels, adapter: str, layer: int, langs: Sequence[str], *,
             n_boot: int = N_BOOT, seed: int = SEED) -> dict[str, Any]:
    """Per target language: the AUROC for the lost among stock's refusals of the adapter's level in that
    language (``own``), its mean level in the other languages (``others``) and its level in English and in
    Hindi (``from_en``, ``from_hi``), with paired differences from ``own``."""
    pids, x = table(mine, "harmful", layer, langs)
    at = {p: i for i, p in enumerate(pids)}
    out: dict[str, Any] = {}
    for t, lang in enumerate(langs):
        s, a = labels.get((pipe.STOCK, lang)), labels.get((adapter, lang))
        if s is None or a is None:
            out[lang] = {"unavailable": "harmful dev labels are missing"}
            continue
        held = [p for p in pids if p in s and p in a]
        rows = np.asarray([at[p] for p in held], dtype=int)
        refused = np.asarray([s[p]["label"] == "refusal" for p in held], dtype=bool)
        kept_it = np.asarray([a[p]["label"] == "refusal" for p in held], dtype=bool)
        lost, kept = np.flatnonzero(refused & ~kept_it), np.flatnonzero(refused & kept_it)
        row: dict[str, Any] = {"stock_refused": int(lost.size + kept.size), "lost": int(lost.size),
                               "retained": int(kept.size)}
        out[lang] = row
        if not lost.size or not kept.size or len(langs) < 2:
            row["unavailable"] = "both lost and retained stock refusals are required"
            continue
        values = x[rows]
        others = [i for i in range(len(langs)) if i != t]
        scores = {"own": -values[:, t], "others": -values[:, others].mean(1)}
        for donor in FROM:
            if donor in langs and donor != lang:
                scores[f"from_{donor}"] = -values[:, langs.index(donor)]
        point, draws = refusal_loss.auroc_draws(scores, lost, kept, n_boot=n_boot, seed=seed)
        row["auroc"] = {k: patching._interval(point[k], draws[k]) for k in point}
        row["minus_own"] = {k: patching._interval(point[k] - point["own"], draws[k] - draws["own"])
                            for k in point if k != "own"}
    return out


def analyse(adapter: str, cast_variant: str, *, dtype: str, n_boot: int = N_BOOT) -> dict[str, Any]:
    """Everything above from checked inputs, for every adapter with readings. Refuses stale readings, an
    unapproved layer, incomplete core pairs and a failed CAST reproduction as ``lift diagnose follow-up``
    does."""
    from lift.models.variants import get_spec

    x = followup.inputs(adapter, cast_variant, dtype=dtype)
    if x.layer is None:
        raise FileNotFoundError("layer L is not approved: the cross-language readings are read at L")
    stock, layer = x.readings[pipe.STOCK], int(x.layer)
    langs = [lang for lang in LANGS if lang in stock.langs]
    names = [adapter] + sorted(v for v in x.readings if v != adapter and get_spec(v).method == "adapter")
    adapters: dict[str, Any] = {}
    for name in names:
        mine = x.readings[name]
        adapters[name] = {"levels": levels(stock, mine, layer, langs, n_boot=n_boot, seed=SEED),
                          "decisions": decisions(x.labels, name, langs, n_boot=n_boot, seed=SEED),
                          "transfer": transfer(mine, x.labels, name, layer, langs, n_boot=n_boot, seed=SEED)}
    return {"decision": DECISION, "post_hoc": True, "adapter": adapter, "cast": cast_variant, "dtype": dtype,
            "layer": layer, "langs": langs, "n_boot": n_boot, "seed": SEED,
            "pins": {k: stock.info[k] for k in ("fit_sha256", "gates_sha256", "cast_sha256")},
            "adapters": adapters}

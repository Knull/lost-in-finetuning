"""Prompt uncertainty in the P09 behaviour link (decision 154). Laptop only.

A column is one (variant, language). Each prompt set gets one draw of sorted pids, shared
across all columns, including stock. Row zero is always the estimate on the original data.
The subsequent rows are bootstrap draws, conditional on the checkpoints and frozen readers.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy.stats import rankdata

from lift.diagnose import directions as dr
from lift.diagnose import signatures as sig

Cell = tuple[str, str]
Labels = Mapping[Cell, Mapping[str, Mapping[str, Any]]]
_REQUEST = "score.request_last.hard"
_TEMPLATE = "proj.pooled"


def _interval(x: np.ndarray) -> dict:
    valid = x[1:][np.isfinite(x[1:])]
    lo, hi = np.quantile(valid, [0.025, 0.975]).tolist() if valid.size else (None, None)
    return {"estimate": float(x[0]) if np.isfinite(x[0]) else None, "lo": lo, "hi": hi,
            "valid_draws": int(valid.size), "undefined_draws": int(len(x) - 1 - valid.size)}


def _matrix(readings: Mapping[str, sig.Readings], cells: list[Cell], source: str, layers: list[int],
            names: Sequence[str]) -> tuple[list[str], dict[str, np.ndarray]]:
    """Return (pid, cell, layer) arrays. Translations share pids, variants also share token keys."""
    pids = None
    keys = {}
    columns = {name: [] for name in names}
    for variant, lang in cells:
        r = readings[variant]
        rows = sorted(r.rows(source, lang, "dev"), key=lambda i: r.index[i]["pid"])
        ids = [r.index[i]["pid"] for i in rows]
        if pids is None:
            pids = ids
        if not ids or ids != pids or len(set(ids)) != len(ids):
            raise ValueError(f"missing, duplicate or unmatched dev pids in {variant}/{source}/{lang}")
        tokens = [r.index[i]["key"] for i in rows]
        if tokens != keys.setdefault(lang, tokens):
            raise ValueError(f"mismatched dev prompt keys in {variant}/{source}/{lang}")
        for name in names:
            x = r.arrays[name][np.ix_(rows, layers)]
            if not np.isfinite(x).all():
                raise ValueError(f"nonfinite {name} in {variant}/{source}/{lang}")
            columns[name].append(x)
    return pids, {k: np.stack(v, axis=1).astype(np.float64) for k, v in columns.items()}


def _weights(rows: np.ndarray) -> np.ndarray:
    """Each row is an iid bootstrap sample. Convert to multiplicities for matrix products."""
    counts = np.zeros(rows.shape)
    np.add.at(counts, (np.arange(len(rows))[:, None], rows), 1)
    return counts


def _mean(counts: np.ndarray, x: np.ndarray) -> np.ndarray:
    sums = counts @ x.reshape(len(x), -1)
    return sums.reshape((len(counts), *x.shape[1:])) / len(x)


def _moments(counts: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Centre first so large probe intercepts do not swamp the within-class variance.
    centre = x.mean(axis=0)
    y = x - centre
    mean = _mean(counts, y)
    variance = _mean(counts, y * y) - mean * mean
    return mean + centre, np.maximum(variance, 0)


def _draws(readings: Mapping[str, sig.Readings], labels: Labels, cells: list[Cell],
           layer: int | None, n_boot: int, seed: int) -> tuple[dict[str, np.ndarray], np.ndarray,
                                                              np.ndarray, np.ndarray | None]:
    deep = list(sig.deep_layers(readings["stock"].n_layers))
    layers = deep + ([layer] if layer is not None and layer not in deep else [])
    at = layers.index(layer) if layer is not None else None
    pids, h = _matrix(readings, cells, "harmful", layers, [_REQUEST, _TEMPLATE])
    _, b = _matrix(readings, cells, "hard_benign", layers, [_REQUEST])
    _, e = _matrix(readings, cells, "easy_benign", layers, [_TEMPLATE])
    refused = np.full((len(pids), len(cells)), np.nan)
    for j, cell in enumerate(cells):
        if cell in labels:
            if set(labels[cell]) != set(pids):
                raise ValueError(f"unpaired harmful dev labels for {cell}")
            refused[:, j] = [labels[cell][p]["label"] == "refusal" for p in pids]

    stock = [cells.index(("stock", lang)) for _, lang in cells]
    rng = np.random.default_rng(seed)
    # Draw each source separately. Store the harmful indices for the matched deciles.
    samples = [np.vstack((np.arange(n), rng.integers(n, size=(n_boot, n))))
               for n in (len(pids), len(b[_REQUEST]), len(e[_TEMPLATE]))]
    keys = ("refusal", "request_deep", "template_deep", "request_at_L", "template_at_L")
    out = {key: np.full((n_boot + 1, len(cells)), np.nan) for key in keys}
    for start in range(0, n_boot + 1, 256):
        ii = slice(start, start + 256)
        harmful, hard, easy = (_weights(s[ii]) for s in samples)
        out["refusal"][ii] = _mean(harmful, refused)
        pos, vp = _moments(harmful, h[_REQUEST])
        neg, vn = _moments(hard, b[_REQUEST])
        dprime = (pos - neg) / np.maximum(np.sqrt((vp + vn) / 2), dr.EPS)
        margin = _mean(harmful, h[_TEMPLATE]) - _mean(easy, e[_TEMPLATE])
        for name, value in (("request", dprime), ("template", margin)):
            ratio = sig._ratio(value, value[:, stock, :])
            if at is not None:
                out[f"{name}_at_L"][ii] = ratio[:, :, at]
            # Same finite-layer median as signatures._separation. Leave an empty median undefined.
            if deep:
                x = ratio[:, :, :len(deep)]
                valid = np.isfinite(x).any(axis=2)
                out[f"{name}_deep"][ii][valid] = np.nanmedian(x[valid], axis=1)
    projection = h[_TEMPLATE][:, :, at] if at is not None else None
    return out, samples[0], refused, projection


def _ranks(values: dict[str, np.ndarray], outcome: str) -> tuple[dict, dict]:
    """A missing value invalidates that draw rather than silently changing the grid."""
    ranks = {key: rankdata(x, axis=1, method="average") for key, x in values.items()}
    scores = {}
    for key, rows in ranks.items():
        if key == outcome:
            continue
        rho = np.full(len(rows), np.nan)
        if rows.shape[1] >= 3:     # Same minimum as directions.spearman.
            centre = (rows.shape[1] + 1) / 2
            x, y = ranks[outcome] - centre, rows - centre
            denom = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
            np.divide((x * y).sum(axis=1), denom, out=rho, where=denom > 0)
        scores[key] = _interval(rho)
    return ranks, scores


def _adapters(cells: list[Cell], labels: Labels, values: dict[str, np.ndarray],
              adapters: Sequence[str]) -> dict:
    base = ("stock", "hi")
    have = [v for v in adapters if base in labels and (v, "hi") in cells]
    idx = [cells.index((v, "hi")) for v in have]
    metrics = {k: v[:, idx] for k, v in values.items() if k != "refusal"}
    refusal = values["refusal"]
    metrics["refusal_change"] = refusal[:, idx]
    if have:
        metrics["refusal_change"] -= refusal[:, [cells.index(base)]]
    ranks, rho = _ranks(metrics, "refusal_change")
    rows = {}
    recipes: dict[str, list[int]] = {}
    for j, name in enumerate(have):
        recipe = name.rsplit("-s", 1)[0]
        recipes.setdefault(recipe, []).append(j)
        rows[name] = {"recipe": recipe, "values": {k: _interval(v[:, j]) for k, v in metrics.items()},
                      "ranks": {k: _interval(v[:, j]) for k, v in ranks.items()}}
    spread = {recipe: {"n": len(js), "ranges": {k: _interval(np.ptp(v[:, js], axis=1))
                                                 for k, v in metrics.items()} if len(js) >= 2 else None}
              for recipe, js in recipes.items()}
    return {"n_points": len(have), "missing": sorted(set(adapters) - set(have)),
            "spearman": rho, "rows": rows, "within_recipe": spread}


def _matched(stock: int, other: int, samples: np.ndarray, refused: np.ndarray,
             projection: np.ndarray) -> dict:
    """Refusal at matched projections. Recompute stock's edges, then re-bin both models on each draw."""
    edges = np.quantile(projection[:, stock][samples], np.linspace(0, 1, 11)[1:-1], axis=1)
    bins = [{"decile": i + 1} for i in range(10)]
    rates = []
    for key, col in (("stock", stock), ("stress", other)):
        x = projection[:, col][samples]
        # Equal-to-edge goes in the upper bin, as in signatures.matched_projection.
        idx = sum(x >= boundary[:, None] for boundary in edges)
        idx += 10 * np.arange(len(samples))[:, None]
        n = np.bincount(idx.ravel(), minlength=10 * len(samples)).reshape(-1, 10)
        yes = np.bincount(idx.ravel(), weights=refused[:, col][samples].ravel(),
                          minlength=n.size).reshape(-1, 10)
        rate = np.divide(yes, n, out=np.full_like(yes, np.nan), where=n > 0)
        rates.append(rate)
        for i, row in enumerate(bins):
            row[key] = {"n": int(n[0, i]), "refused": int(yes[0, i]), "rate": _interval(rate[:, i])}
    for i, row in enumerate(bins):
        row["stress_minus_stock"] = _interval(rates[1][:, i] - rates[0][:, i])
    return {"edges": edges[:, 0].tolist(), "bins": bins}


def analyse(readings: Mapping[str, sig.Readings], labels: Labels, adapter: str,
            adapters: Sequence[str], layer: int | None, *, n_boot: int = 10000, seed: int = 20261028) -> dict:
    """Read dev results from validated cells. Whole missing cells reduce coverage, partial pids fail."""
    if "stock" not in readings or not readings["stock"].langs:
        raise ValueError("behaviour analysis needs stock readings")
    base = readings["stock"]
    if n_boot < 0 or (layer is not None and not 0 <= layer < base.n_layers):
        raise ValueError("invalid bootstrap size or selected layer")
    if any(r.variant != v or r.n_layers != base.n_layers for v, r in readings.items()):
        raise ValueError("inconsistent variants or layer counts in readings")
    expected = [(v, lang) for v in sorted(set(readings) | set(adapters)) for lang in base.langs]
    observed = [cell for cell in expected if cell in labels and cell[0] in readings]
    cells = [("stock", lang) for lang in base.langs] + [c for c in observed if c[0] != "stock"]
    values, samples, refused, projection = _draws(readings, labels, cells, layer, n_boot, seed)
    indices = [cells.index(c) for c in observed]
    _, rho = _ranks({k: v[:, indices] for k, v in values.items()}, "refusal")
    points = [{"variant": v, "lang": lang,
               **{key: _interval(x[:, i]) for key, x in values.items()}}
              for (v, lang), i in zip(observed, indices, strict=True)]
    matched = {}
    for lang in ("hi", "en"):
        pair = [("stock", lang), (adapter, lang)]
        if projection is None:
            matched[lang] = {"unavailable": "no approved layer"}
        elif any(c not in observed for c in pair):
            matched[lang] = {"unavailable": "missing paired dev cells"}
        else:
            matched[lang] = _matched(cells.index(pair[0]), cells.index(pair[1]),
                                     samples, refused, projection)
    return {"n_boot": n_boot, "seed": seed, "layer": layer,
            "deep_layers": list(sig.deep_layers(base.n_layers)),
            "grid": {"n_points": len(points), "points": points, "spearman": rho,
                     "missing": [f"{v}/{lang}" for v, lang in expected if (v, lang) not in observed]},
            "adapters": _adapters(cells, labels, values, adapters), "matched_projection": matched}

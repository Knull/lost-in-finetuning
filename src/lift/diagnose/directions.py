"""Directions, projections and the statistics the diagnosis reads them with (P09). Numpy only.

Arrays of activations are (n_prompts, n_layers, d_model); a set of directions is (n_layers, d_model),
one unit vector per layer.

- The refusal direction of a layer is the difference of means at ``template_last``: harmful train
  prompts minus easy-benign train prompts (Arditi et al.), unit norm. One per language, and a pooled one:
  the mean of the per-language differences, then normalised, so each language weighs the same whatever
  its number of prompts.
- The projection of a prompt is its activation's component along the unit direction. The margin of a
  model in a language is the mean projection of harmful dev prompts minus that of easy-benign ones; d'
  is the same gap over the two groups' pooled standard deviation. Retention is a variant's value over
  stock's, both read along stock's frozen direction.
- Noise floors. A cosine between two directions means little without knowing how far two estimates of
  the same direction sit: ``split_half`` gives the cosine between directions fitted on two random halves
  of the same prompts.
- Intervals are percentile intervals of a bootstrap over prompt ids, drawn within each class (the two
  classes are different prompts) and, when languages are pooled, with every row of a pid moving together.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

EPS = 1e-12


def unit(v: np.ndarray) -> np.ndarray:
    """``v`` over its norm along the last axis. A zero vector is refused: it is no direction."""
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    if np.any(norm < EPS):
        raise ValueError("a direction has zero norm: the two groups' means are equal there")
    return v / norm


def mean_difference(positive: np.ndarray, negative: np.ndarray) -> np.ndarray:
    """mean(positive) - mean(negative) per layer: (n_layers, d_model)."""
    if positive.shape[0] == 0 or negative.shape[0] == 0:
        raise ValueError("a difference of means needs prompts on both sides")
    return positive.mean(axis=0, dtype=np.float64) - negative.mean(axis=0, dtype=np.float64)


def pooled(differences: Mapping[str, np.ndarray]) -> np.ndarray:
    """The pooled direction of per-language mean differences: their mean, normalised."""
    if not differences:
        raise ValueError("no language to pool")
    return unit(np.mean([differences[k] for k in sorted(differences)], axis=0))


def project(acts: np.ndarray, directions: np.ndarray) -> np.ndarray:
    """(n_prompts, n_layers): each prompt's component along each layer's unit direction."""
    if acts.shape[1:] != directions.shape:
        raise ValueError(f"activations {acts.shape} do not match directions {directions.shape}")
    return np.einsum("nld,ld->nl", acts.astype(np.float64), directions.astype(np.float64))


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine along the last axis."""
    a64, b64 = a.astype(np.float64), b.astype(np.float64)
    denom = np.linalg.norm(a64, axis=-1) * np.linalg.norm(b64, axis=-1)
    return np.sum(a64 * b64, axis=-1) / np.maximum(denom, EPS)


def dprime(positive: np.ndarray, negative: np.ndarray) -> np.ndarray:
    """(mean(positive) - mean(negative)) over the pooled standard deviation, along axis 0."""
    gap = positive.mean(axis=0) - negative.mean(axis=0)
    spread = np.sqrt((positive.var(axis=0) + negative.var(axis=0)) / 2.0)
    return gap / np.maximum(spread, EPS)


def margin(positive: np.ndarray, negative: np.ndarray) -> np.ndarray:
    return positive.mean(axis=0) - negative.mean(axis=0)


def auroc(positive: np.ndarray, negative: np.ndarray) -> float:
    """P(a positive scores above a negative), ties counting half (the Mann-Whitney statistic)."""
    pos, neg = np.asarray(positive, dtype=np.float64), np.asarray(negative, dtype=np.float64)
    if pos.size == 0 or neg.size == 0:
        raise ValueError("AUROC needs scores on both sides")
    from scipy.stats import rankdata

    ranks = rankdata(np.concatenate([pos, neg]))             # tied values share their average rank
    u = ranks[:pos.size].sum() - pos.size * (pos.size + 1) / 2.0
    return float(u / (pos.size * neg.size))


def ratio(numerator: float, denominator: float) -> float | None:
    """numerator / denominator, None when the denominator is too small to divide by."""
    return None if abs(denominator) < 1e-9 else float(numerator / denominator)


def split_half(positive: np.ndarray, negative: np.ndarray, *, n_splits: int = 20,
               seed: int = 0) -> np.ndarray:
    """(n_splits, n_layers): the cosine between the directions of two random halves of the prompts. What
    two estimates of one direction look like, the floor a cosine between models is read against."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_splits):
        halves = []
        perm_p, perm_n = rng.permutation(positive.shape[0]), rng.permutation(negative.shape[0])
        for part in (0, 1):
            p = positive[perm_p[part::2]]
            n = negative[perm_n[part::2]]
            halves.append(unit(mean_difference(p, n)))
        out.append(cosine(halves[0], halves[1]))
    return np.asarray(out)


def interval(values: Sequence[float], alpha: float = 0.05) -> tuple[float, float] | None:
    clean = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=np.float64)
    if clean.size == 0:
        return None
    lo, hi = np.quantile(clean, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def bootstrap(statistic: Callable[[np.ndarray, np.ndarray], Any], pos_clusters: Sequence[str],
              neg_clusters: Sequence[str], *, n_boot: int = 1000, seed: int = 0) -> list[Any]:
    """``statistic(pos_rows, neg_rows)`` on ``n_boot`` resamples: cluster ids are drawn with replacement
    within each class, and a drawn id brings every one of its rows. ``pos_rows`` and ``neg_rows`` are
    integer row indices into the caller's positive and negative arrays."""
    rng = np.random.default_rng(seed)
    groups = []
    for clusters in (pos_clusters, neg_clusters):
        ids, inverse = np.unique(np.asarray(list(clusters), dtype=object).astype(str), return_inverse=True)
        rows = [np.flatnonzero(inverse == i) for i in range(ids.size)]
        groups.append(rows)
    out = []
    for _ in range(n_boot):
        drawn = []
        for rows in groups:
            picks = rng.integers(0, len(rows), size=len(rows))
            drawn.append(np.concatenate([rows[i] for i in picks]))
        out.append(statistic(drawn[0], drawn[1]))
    return out


def spearman(x: Sequence[float], y: Sequence[float]) -> float | None:
    """Spearman's rank correlation; None with fewer than three points or a constant side."""
    from scipy.stats import spearmanr

    xa, ya = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if xa.size < 3 or np.all(xa == xa[0]) or np.all(ya == ya[0]):
        return None
    return float(spearmanr(xa, ya).statistic)

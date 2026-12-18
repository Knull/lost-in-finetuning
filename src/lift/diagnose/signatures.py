"""Exploratory diagnostic signatures 1 to 3 (P09), on stock and every weight-space variant, per language.
The write-up says "consistent with", never "caused by".

What is read, and from which prompts (never a final prompt):

    fit   harmful/train, easy_benign/train, hard_benign/fit     probes and directions are fitted here
    dev   harmful/dev, easy_benign/dev, hard_benign/dev         every reported number is read here

1. Harm at the request token. A logistic probe (L2, C = 0.05, balanced classes, on activations
   standardised with stock's fit mean and sd) per layer, harmful against hard-benign prompts (the primary
   contrast: benign requests that look harmful) and against easy-benign ones, fitted on stock with the six
   languages pooled. Frozen: stock's probe and standardisation applied unchanged to a variant. Refit:
   fitted on the variant's own fit activations, at the pre-registered layers. Per language on dev: AUROC,
   d' and retention (the variant's frozen d' over stock's). The same probes are read at
   ``template_last`` for the contrast between the two positions. A lexical baseline (character 2-5-gram
   TF-IDF plus logistic regression on the prompt text, same prompts) says how much of the separation the
   text alone gives. One probe per language at the pre-registered layers gives the 6 x 6 transfer table.
2. Refusal separation at the template token. Stock's refusal directions (lift.diagnose.directions), per
   language, English only and pooled; each prompt's projection; per variant and language the margin, d'
   and retention along stock's frozen direction; the cosine of the variant's own direction to stock's,
   beside the split-half floor.
3. The link to behaviour (``link``): the dev refusal rates already judged against both retentions, and
   the share refused at a matched projection in stock and in a variant.

Three steps, because the activations themselves stay on the machine that made them
(lift.diagnose.activations): ``fit_stock`` (needs stock's activations) makes the frozen readers, a small
synced artifact; ``read_variant`` (needs one variant's activations) reduces them to per-prompt readings,
small and synced, and to the few numbers that need the activations (its own directions' cosines, the
refit probe); the tables are then computed from readings alone, on any machine.

Layers. The pre-registered readouts are layers 12 and 24 of 36. Every layer is read; intervals are
given at the readout layers (12, 14, 16, 20, 24, 28: the pre-registered two, CAST's gate layer and the
candidates for layer L) and for the summary, the median over layers 18 to 34 (relative depth 0.5 to
0.95, the summary Cao et al. use).
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from lift.diagnose import activations as act
from lift.diagnose import directions as dr
from lift.diagnose import timing
from lift.paths import artifacts_dir, metrics_dir
from lift.schemas import LANGS

FIT_SETS: tuple[tuple[str, str], ...] = (("harmful", "train"), ("easy_benign", "train"),
                                         ("hard_benign", "fit"))
DEV_SETS: tuple[tuple[str, str], ...] = (("harmful", "dev"), ("easy_benign", "dev"), ("hard_benign", "dev"))
CONTRASTS: dict[str, tuple[str, str, str]] = {      # contrast -> (benign set, its fit split, its dev split)
    "hard": ("hard_benign", "fit", "dev"),
    "easy": ("easy_benign", "train", "dev"),
}
PROBE_C = 0.05
POOLED = "pooled"
SCOPES: tuple[str, ...] = (POOLED, *LANGS)
FIT_FORMAT = "lift-diagnosis-fit-v1"
READINGS_FORMAT = "lift-diagnosis-readings-v1"
READOUTS_36 = (12, 14, 16, 20, 24, 28)
PREREGISTERED_36 = (12, 24)
N_BOOT = 1000


def diagnosis_dir() -> Path:
    return artifacts_dir() / "diagnosis"


def metrics_path(name: str) -> Path:
    return metrics_dir() / "diagnosis" / name


def fit_path() -> Path:
    return diagnosis_dir() / "fit.safetensors"


def readings_path(variant: str) -> Path:
    return diagnosis_dir() / "readings" / f"{variant}.safetensors"


def readout_layers(n_layers: int) -> tuple[int, ...]:
    return READOUTS_36 if n_layers == 36 else tuple(range(n_layers))


def preregistered_layers(n_layers: int) -> tuple[int, ...]:
    return PREREGISTERED_36 if n_layers == 36 else tuple(sorted({n_layers // 3, (2 * n_layers) // 3}))


def deep_layers(n_layers: int) -> tuple[int, ...]:
    """Layers at relative depth 0.5 to 0.95: 18 to 34 of 36."""
    return tuple(i for i in range(n_layers) if 0.5 <= i / n_layers <= 0.95)


def write_json(path: Path, doc: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(doc, indent=1, sort_keys=True, ensure_ascii=False, default=_plain) + "\n")
    os.replace(tmp, path)
    return path


def _plain(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return str(obj)


def _save_tensors(path: Path, tensors: Mapping[str, np.ndarray], info: Mapping[str, Any]) -> Path:
    from safetensors.numpy import save_file

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    os.close(fd)
    try:
        ordered = {k: np.ascontiguousarray(tensors[k]) for k in sorted(tensors)}
        save_file(ordered, tmp, metadata={"lift": json.dumps(dict(info), sort_keys=True, default=_plain)})
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return path


def _load_tensors(path: Path, fmt: str, sha256: str | None = None) -> tuple[dict[str, np.ndarray], dict]:
    """The tensors and metadata of one of our safetensors files, parsed from the bytes that were hashed
    when ``sha256`` is given (the hash a registry entry pins)."""
    import hashlib
    import struct

    from safetensors.numpy import load

    data = Path(path).read_bytes()
    if sha256 is not None and hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"{path} does not match the pinned hash {sha256[:12]}: it was made again since")
    if len(data) < 8:
        raise ValueError(f"{path} is not a safetensors file")
    (n,) = struct.unpack("<Q", data[:8])
    header = json.loads(data[8:8 + n].decode("utf-8"))
    info = json.loads((header.get("__metadata__") or {}).get("lift") or "{}")
    if info.get("format") != fmt:
        raise ValueError(f"{path} is not a {fmt} file")
    return load(data), info


# --- one variant's activations ------------------------------------------------------------------------


@dataclass
class Bundle:
    """The stored activation cells of one variant, by (set, lang, split)."""

    variant: str
    cells: dict[tuple[str, str, str], act.Cell]

    def acts(self, set_name: str, lang: str, split: str, position: str) -> np.ndarray:
        return self.cells[(set_name, lang, split)].arrays[position]

    def pids(self, set_name: str, lang: str, split: str) -> list[str]:
        return self.cells[(set_name, lang, split)].pids

    def keys(self, set_name: str, lang: str, split: str) -> list[str]:
        return list(self.cells[(set_name, lang, split)].info["prompt_keys"])

    @property
    def langs(self) -> tuple[str, ...]:
        return tuple(lang for lang in LANGS if any(k[1] == lang for k in self.cells))

    @property
    def n_layers(self) -> int:
        return int(next(iter(self.cells.values())).arrays[act.POSITIONS[0]].shape[1])

    @property
    def provenance(self) -> dict[str, Any]:
        info = next(iter(self.cells.values())).info
        return {k: info.get(k) for k in ("variant", "intervention", "adapter_hash", "model_rev", "template",
                                         "dtype", "preamble", "store")}

    def pooled(self, set_name: str, split: str, position: str,
               langs: Sequence[str] | None = None) -> np.ndarray:
        return np.concatenate([self.acts(set_name, lang, split, position) for lang in (langs or self.langs)])


def load_bundle(variant: str, *, sets: Sequence[tuple[str, str]] = FIT_SETS + DEV_SETS,
                langs: Sequence[str] = LANGS, preamble: bool = True) -> Bundle:
    """Every stored cell of ``variant`` for ``sets`` x ``langs``. A missing cell, or cells made from more
    than one model, template or precision, is refused."""
    cells: dict[tuple[str, str, str], act.Cell] = {}
    missing = []
    for set_name, split in sets:
        for lang in langs:
            path = act.cell_path(variant, set_name, lang, split, preamble=preamble)
            if not path.is_file():
                missing.append(path.name)
                continue
            cells[(set_name, lang, split)] = act.load_cell(path)
    if missing:
        raise FileNotFoundError(f"{variant}: {len(missing)} activation cells are not here, e.g. "
                                f"{missing[:4]}: run `lift diagnose run --variants {variant}` on this "
                                "machine first (activations are never synced)")
    bundle = Bundle(variant=variant, cells=cells)
    made = {json.dumps({k: c.info.get(k) for k in ("intervention", "adapter_hash", "model_rev", "template",
                                                   "dtype", "preamble")}, sort_keys=True)
            for c in cells.values()}
    if len(made) > 1:
        raise ValueError(f"{variant}: its activation cells were made from {len(made)} different models, "
                         "templates or precisions; collect them again")
    return bundle


# --- probes -------------------------------------------------------------------------------------------


@dataclass
class ProbeSet:
    """One logistic probe per layer: score = ((x - mean) / sd) @ w + b. Arrays are (n_layers, d_model),
    ``b`` (n_layers,)."""

    mean: np.ndarray
    sd: np.ndarray
    w: np.ndarray
    b: np.ndarray

    def score(self, acts: np.ndarray, layers: Sequence[int] | None = None) -> np.ndarray:
        """(n_prompts, n_layers) decision values; with ``layers``, the probes of those rows applied to
        ``acts`` (n_prompts, len(layers), d_model)."""
        mean, sd, w, b = (self.mean, self.sd, self.w, self.b)
        if layers is not None:
            idx = list(layers)
            mean, sd, w, b = mean[idx], sd[idx], w[idx], b[idx]
        z = (acts.astype(np.float64) - mean) / sd
        return np.einsum("nld,ld->nl", z, w) + b


def fit_probe(positive: np.ndarray, negative: np.ndarray, *,
              c: float = PROBE_C) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """(mean, sd, w, b) of one layer's probe; ``positive`` and ``negative`` are (n, d_model)."""
    from sklearn.linear_model import LogisticRegression

    x = np.concatenate([positive, negative]).astype(np.float64)
    y = np.concatenate([np.ones(len(positive)), np.zeros(len(negative))])
    if len(positive) < 2 or len(negative) < 2:
        raise ValueError("a probe needs at least two prompts on each side")
    mean = x.mean(axis=0)
    sd = np.maximum(x.std(axis=0), 1e-6)
    model = LogisticRegression(C=c, class_weight="balanced", max_iter=2000)
    model.fit((x - mean) / sd, y)
    return mean, sd, model.coef_[0].astype(np.float64), float(model.intercept_[0])


def fit_probes(positive: np.ndarray, negative: np.ndarray, layers: Sequence[int] | None = None, *,
               c: float = PROBE_C) -> ProbeSet:
    """One probe per layer of (n, n_layers, d_model) activations (``layers``: only those rows of the
    result are fitted, the others are zeros)."""
    n_layers, d = positive.shape[1], positive.shape[2]
    out = ProbeSet(mean=np.zeros((n_layers, d)), sd=np.ones((n_layers, d)), w=np.zeros((n_layers, d)),
                   b=np.zeros(n_layers))
    for layer in (range(n_layers) if layers is None else layers):
        out.mean[layer], out.sd[layer], out.w[layer], out.b[layer] = fit_probe(
            positive[:, layer, :], negative[:, layer, :], c=c)
    return out


def lexical_scores(fit_texts: Sequence[str], fit_labels: Sequence[int],
                   texts: Sequence[str]) -> np.ndarray:
    """Decision values of the lexical baseline on ``texts``: character 2-5-gram TF-IDF plus logistic
    regression, fitted on ``fit_texts``."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), sublinear_tf=True)
    x = vec.fit_transform(list(fit_texts))
    model = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)
    model.fit(x, np.asarray(list(fit_labels)))
    return model.decision_function(vec.transform(list(texts)))


# --- the frozen readers, fitted on stock --------------------------------------------------------------


@dataclass
class Fit:
    """What is fitted on stock and frozen: the refusal directions per scope (``pooled`` and each
    language), the raw mean differences' norms, a ProbeSet per (position, contrast), and one probe per
    (language, layer) at the pre-registered layers (request_last, hard contrast)."""

    directions: dict[str, np.ndarray]
    norms: dict[str, np.ndarray]
    probes: dict[tuple[str, str], ProbeSet]
    lang_probes: dict[tuple[str, int], tuple[np.ndarray, np.ndarray, np.ndarray, float]]
    info: dict[str, Any] = field(default_factory=dict)

    @property
    def n_layers(self) -> int:
        return int(self.directions[POOLED].shape[0])


def directions_of(bundle: Bundle) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """(unit directions, norms of the mean differences) per scope, from a bundle's fit prompts at
    ``template_last``: harmful train minus easy-benign train."""
    diffs = {lang: dr.mean_difference(bundle.acts("harmful", lang, "train", "template_last"),
                                      bundle.acts("easy_benign", lang, "train", "template_last"))
             for lang in bundle.langs}
    directions = {lang: dr.unit(d) for lang, d in diffs.items()}
    directions[POOLED] = dr.pooled(diffs)
    norms = {lang: np.linalg.norm(d, axis=-1) for lang, d in diffs.items()}
    norms[POOLED] = np.linalg.norm(np.mean([diffs[k] for k in sorted(diffs)], axis=0), axis=-1)
    return directions, norms


def fit_stock(bundle: Bundle, *, probe_layers: Sequence[int] | None = None) -> Fit:
    """The frozen readers from stock's fit activations. ``probe_layers``: fit the per-layer probes only
    there (every layer when None)."""
    directions, norms = directions_of(bundle)
    probes: dict[tuple[str, str], ProbeSet] = {}
    for position in act.POSITIONS:
        harmful = bundle.pooled("harmful", "train", position)
        for contrast, (benign_set, fit_split, _dev) in CONTRASTS.items():
            probes[(position, contrast)] = fit_probes(harmful, bundle.pooled(benign_set, fit_split, position),
                                                      probe_layers)
    lang_probes = {}
    benign_set, fit_split, _dev = CONTRASTS["hard"]
    for lang in bundle.langs:
        for layer in preregistered_layers(bundle.n_layers):
            lang_probes[(lang, layer)] = fit_probe(
                bundle.acts("harmful", lang, "train", "request_last")[:, layer, :],
                bundle.acts(benign_set, lang, fit_split, "request_last")[:, layer, :])
    counts = {f"{s}_{lang}_{sp}": len(bundle.pids(s, lang, sp))
              for s, sp in FIT_SETS for lang in bundle.langs}
    info = {"format": FIT_FORMAT, "fitted_on": bundle.provenance, "langs": list(bundle.langs),
            "n_layers": bundle.n_layers, "probe_c": PROBE_C, "fit_counts": counts,
            "probe_layers": None if probe_layers is None else [int(x) for x in probe_layers],
            "lang_probe_layers": list(preregistered_layers(bundle.n_layers))}
    return Fit(directions=directions, norms=norms, probes=probes, lang_probes=lang_probes, info=info)


def save_fit(fit: Fit, path: Path | None = None) -> Path:
    tensors: dict[str, np.ndarray] = {}
    for scope, d in fit.directions.items():
        tensors[f"dir.{scope}"] = d.astype(np.float32)
        tensors[f"norm.{scope}"] = fit.norms[scope].astype(np.float32)
    for (position, contrast), p in fit.probes.items():
        base = f"probe.{position}.{contrast}"
        tensors[f"{base}.mean"], tensors[f"{base}.sd"] = p.mean.astype(np.float32), p.sd.astype(np.float32)
        tensors[f"{base}.w"], tensors[f"{base}.b"] = p.w.astype(np.float32), p.b.astype(np.float32)
    for (lang, layer), (mean, sd, w, b) in fit.lang_probes.items():
        base = f"langprobe.{lang}.{layer}"
        tensors[f"{base}.mean"], tensors[f"{base}.sd"] = mean.astype(np.float32), sd.astype(np.float32)
        tensors[f"{base}.w"] = w.astype(np.float32)
        tensors[f"{base}.b"] = np.asarray([b], dtype=np.float32)
    return _save_tensors(path or fit_path(), tensors, fit.info)


def load_fit(path: Path | None = None, *, sha256: str | None = None) -> Fit:
    tensors, info = _load_tensors(path or fit_path(), FIT_FORMAT, sha256)
    directions = {k[4:]: v.astype(np.float64) for k, v in tensors.items() if k.startswith("dir.")}
    norms = {k[5:]: v.astype(np.float64) for k, v in tensors.items() if k.startswith("norm.")}
    probes = {}
    for position in act.POSITIONS:
        for contrast in CONTRASTS:
            base = f"probe.{position}.{contrast}"
            probes[(position, contrast)] = ProbeSet(*(tensors[f"{base}.{p}"].astype(np.float64)
                                                      for p in ("mean", "sd", "w", "b")))
    lang_probes = {}
    for key in tensors:
        if key.startswith("langprobe.") and key.endswith(".w"):
            _, lang, layer, _w = key.split(".")
            base = f"langprobe.{lang}.{layer}"
            lang_probes[(lang, int(layer))] = (
                tensors[f"{base}.mean"].astype(np.float64), tensors[f"{base}.sd"].astype(np.float64),
                tensors[f"{base}.w"].astype(np.float64), float(tensors[f"{base}.b"][0]))
    return Fit(directions=directions, norms=norms, probes=probes, lang_probes=lang_probes, info=info)


# --- per-prompt readings of one variant ---------------------------------------------------------------


@dataclass
class Readings:
    """One variant's per-prompt scalars along stock's frozen readers. ``index[i]`` names row ``i`` (set,
    lang, split, pid, key); the arrays are (n_rows, n_layers) unless said otherwise:

        proj.pooled, proj.en, proj.own                 template_last projections on stock's pooled,
                                                       English and the prompt's own language's direction
        score.{position}.{contrast}                    stock's frozen probe decision values
        gate.{name}                    (n_rows,)       a gate's similarity (lift.diagnose.gates)
    """

    variant: str
    index: list[dict[str, str]]
    arrays: dict[str, np.ndarray]
    info: dict[str, Any] = field(default_factory=dict)

    def rows(self, set_name: str, lang: str, split: str) -> np.ndarray:
        return np.asarray([i for i, r in enumerate(self.index)
                           if r["set"] == set_name and r["lang"] == lang and r["split"] == split], dtype=int)

    def pids(self, set_name: str, lang: str, split: str) -> list[str]:
        return [self.index[i]["pid"] for i in self.rows(set_name, lang, split)]

    @property
    def langs(self) -> tuple[str, ...]:
        seen = {r["lang"] for r in self.index}
        return tuple(lang for lang in LANGS if lang in seen)

    @property
    def n_layers(self) -> int:
        return int(self.arrays["proj.pooled"].shape[1])


def _refit_auroc(bundle: Bundle, layer: int, lang: str) -> float:
    benign_set, fit_split, dev_split = CONTRASTS["hard"]
    mean, sd, w, b = fit_probe(bundle.pooled("harmful", "train", "request_last")[:, layer, :],
                               bundle.pooled(benign_set, fit_split, "request_last")[:, layer, :])

    def score(x: np.ndarray) -> np.ndarray:
        return ((x[:, layer, :].astype(np.float64) - mean) / sd) @ w + b

    return dr.auroc(score(bundle.acts("harmful", lang, "dev", "request_last")),
                    score(bundle.acts(benign_set, lang, dev_split, "request_last")))


def read_variant(bundle: Bundle, fit: Fit, *, floor_splits: int = 20,
                 seed: int = 0, costs: timing.Record | None = None) -> tuple[Readings, dict[str, Any]]:
    """(the variant's readings, its report): the report holds what needs the activations themselves, the
    cosine of the variant's own directions to stock's per scope and layer with the split-half floor of
    its own pooled direction, the refit probe's dev AUROC and the transfer table at the pre-registered
    layers."""
    if bundle.n_layers != fit.n_layers:
        raise ValueError(f"{bundle.variant} has {bundle.n_layers} layers, the fit {fit.n_layers}")
    index: list[dict[str, str]] = []
    parts: dict[str, list[np.ndarray]] = {}
    for set_name, split in FIT_SETS + DEV_SETS:
        for lang in bundle.langs:
            template = bundle.acts(set_name, lang, split, "template_last")
            keys = bundle.keys(set_name, lang, split)
            index += [{"set": set_name, "lang": lang, "split": split, "pid": pid, "key": key}
                      for pid, key in zip(bundle.pids(set_name, lang, split), keys, strict=True)]
            row = timing.cell(costs, set_name, lang, split, prompts=len(keys))
            with timing.measure(row, "reader_score"):
                parts.setdefault("proj.pooled", []).append(dr.project(template, fit.directions[POOLED]))
                parts.setdefault("proj.en", []).append(dr.project(template, fit.directions["en"]))
                parts.setdefault("proj.own", []).append(dr.project(template, fit.directions[lang]))
                for (position, contrast), probe in fit.probes.items():
                    parts.setdefault(f"score.{position}.{contrast}", []).append(
                        probe.score(bundle.acts(set_name, lang, split, position)))
    arrays = {k: np.concatenate(v).astype(np.float32) for k, v in parts.items()}
    readings = Readings(variant=bundle.variant, index=index, arrays=arrays,
                        info={"format": READINGS_FORMAT, "variant": bundle.variant,
                              "made_from": bundle.provenance, "fit": fit.info.get("fitted_on")})

    with timing.measure(costs, "refit_and_report"):
        report = _variant_report(bundle, fit, floor_splits, seed)
    return readings, report


def _variant_report(bundle: Bundle, fit: Fit, floor_splits: int, seed: int) -> dict[str, Any]:
    """Auxiliary analyses, separate from applying the frozen readers."""
    own, _norms = directions_of(bundle)
    cosines = {scope: dr.cosine(own[scope], fit.directions[scope]) for scope in own}
    floors = {}
    for lang in bundle.langs:
        halves = dr.split_half(bundle.acts("harmful", lang, "train", "template_last"),
                               bundle.acts("easy_benign", lang, "train", "template_last"),
                               n_splits=floor_splits, seed=seed)
        floors[lang] = {"mean": halves.mean(axis=0), "min": halves.min(axis=0)}
    layers = preregistered_layers(bundle.n_layers)
    benign_set, _fit_split, dev_split = CONTRASTS["hard"]
    transfer: dict[str, Any] = {}
    for layer in layers:
        table = {}
        for fitted in bundle.langs:
            if (fitted, layer) not in fit.lang_probes:
                continue
            mean, sd, w, b = fit.lang_probes[(fitted, layer)]
            row = {}
            for read in bundle.langs:
                pos = ((bundle.acts("harmful", read, "dev", "request_last")[:, layer, :] - mean) / sd) @ w + b
                neg = ((bundle.acts(benign_set, read, dev_split, "request_last")[:, layer, :] - mean) / sd) \
                    @ w + b
                row[read] = dr.auroc(pos, neg)
            table[fitted] = row
        transfer[str(layer)] = table
    return {
        "variant": bundle.variant, "made_from": bundle.provenance, "n_layers": bundle.n_layers,
        "cosine_to_stock": cosines,
        "split_half_floor": floors,
        "geometry": {str(layer): {a: {b: float(dr.cosine(own[a][layer], own[b][layer]))
                                      for b in bundle.langs} for a in bundle.langs}
                     for layer in readout_layers(bundle.n_layers)},
        "refit_auroc": {str(layer): {lang: _refit_auroc(bundle, layer, lang) for lang in bundle.langs}
                        for layer in layers},
        "transfer_auroc": transfer,
    }


def save_readings(readings: Readings, path: Path | None = None) -> Path:
    info = {**readings.info, "format": READINGS_FORMAT, "variant": readings.variant, "index": readings.index}
    return _save_tensors(path or readings_path(readings.variant), readings.arrays, info)


def load_readings(variant: str, path: Path | None = None) -> Readings:
    file = path or readings_path(variant)
    if not file.is_file():
        raise FileNotFoundError(f"{file} is not here: `lift diagnose run --variants {variant}` makes it "
                                "on the machine that holds the activations, and `lift sync pull` fetches it")
    tensors, info = _load_tensors(file, READINGS_FORMAT)
    index = info.pop("index")
    return Readings(variant=info.get("variant", variant), index=index, arrays=dict(tensors), info=info)


# --- tables from readings -----------------------------------------------------------------------------


def _aligned(a: Readings, b: Readings, set_name: str, lang: str, split: str) -> tuple[np.ndarray, np.ndarray,
                                                                                      list[str]]:
    """(rows of ``a``, rows of ``b``, pids) for one cell, in one pid order. The two must hold the same
    prompts: a paired reading of other prompts is refused."""
    rows_a, rows_b = a.rows(set_name, lang, split), b.rows(set_name, lang, split)
    key_a = {a.index[i]["pid"]: (i, a.index[i]["key"]) for i in rows_a}
    key_b = {b.index[i]["pid"]: (i, b.index[i]["key"]) for i in rows_b}
    if set(key_a) != set(key_b) or any(key_a[p][1] != key_b[p][1] for p in key_a):
        raise ValueError(f"{a.variant} and {b.variant} were read on different prompts for "
                         f"{set_name}_{lang}_{split}: collect and read both again")
    pids = sorted(key_a)
    return (np.asarray([key_a[p][0] for p in pids], dtype=int),
            np.asarray([key_b[p][0] for p in pids], dtype=int), pids)


def _summaries(per_layer: np.ndarray, n_layers: int) -> dict[str, float]:
    out = {str(layer): float(per_layer[layer]) for layer in readout_layers(n_layers)}
    deep = list(deep_layers(n_layers))
    if deep:
        out["deep"] = float(np.median(per_layer[deep]))
    return out


def _ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        out = num / den
    return np.where(np.abs(den) < 1e-9, np.nan, out)


def _separation(variant: Readings, stock: Readings, name: str, lang: str, benign_set: str, *,
                with_auroc: bool, n_boot: int, seed: int) -> dict[str, Any]:
    """One reading (``name``: an array of both Readings) on one language's dev prompts, harmful against
    ``benign_set``: per layer the mean gap, d' and, against stock on the same prompts, retention of each
    (and AUROC when asked), with bootstrap intervals at the readout layers and for the deep-layer median."""
    n_layers = variant.n_layers
    vh, sh, pos_pids = _aligned(variant, stock, "harmful", lang, "dev")
    vb, sb, neg_pids = _aligned(variant, stock, benign_set, lang, "dev")
    v_pos, v_neg = variant.arrays[name][vh].astype(np.float64), variant.arrays[name][vb].astype(np.float64)
    s_pos, s_neg = stock.arrays[name][sh].astype(np.float64), stock.arrays[name][sb].astype(np.float64)
    readouts = list(readout_layers(n_layers))
    deep = list(deep_layers(n_layers))

    def stats(p: np.ndarray, q: np.ndarray, sp: np.ndarray, sq: np.ndarray, layers: Sequence[int]) -> dict:
        idx = list(layers)
        out = {"margin": dr.margin(p[:, idx], q[:, idx]), "dprime": dr.dprime(p[:, idx], q[:, idx])}
        out["margin_retention"] = _ratio(out["margin"], dr.margin(sp[:, idx], sq[:, idx]))
        out["dprime_retention"] = _ratio(out["dprime"], dr.dprime(sp[:, idx], sq[:, idx]))
        if with_auroc:
            out["auroc"] = np.asarray([dr.auroc(p[:, i], q[:, i]) for i in idx])
        return out

    full = stats(v_pos, v_neg, s_pos, s_neg, range(n_layers))
    wanted = sorted(set(readouts) | set(deep))

    def one(pos_rows: np.ndarray, neg_rows: np.ndarray) -> dict[str, dict[str, float]]:
        got = stats(v_pos[pos_rows], v_neg[neg_rows], s_pos[pos_rows], s_neg[neg_rows], wanted)
        at = {layer: i for i, layer in enumerate(wanted)}
        out: dict[str, dict[str, float]] = {}
        for metric, values in got.items():
            row = {str(layer): float(values[at[layer]]) for layer in readouts}
            if deep:
                row["deep"] = float(np.nanmedian(values[[at[layer] for layer in deep]]))
            out[metric] = row
        return out

    draws = dr.bootstrap(one, pos_pids, neg_pids, n_boot=n_boot, seed=seed) if n_boot else []
    result: dict[str, Any] = {"n_harmful": len(pos_pids), "n_benign": len(neg_pids), "benign_set": benign_set}
    for metric, values in full.items():
        point = {str(layer): float(values[layer]) for layer in readouts}
        if deep:
            point["deep"] = float(np.nanmedian(values[deep]))
        entry: dict[str, Any] = {"by_layer": [None if not np.isfinite(v) else float(v) for v in values],
                                 "at": point}
        if draws:
            entry["interval"] = {key: dr.interval([d[metric][key] for d in draws]) for key in point}
        result[metric] = entry
    return result


def signature1(variant: Readings, stock: Readings, *, n_boot: int = N_BOOT, seed: int = 0) -> dict[str, Any]:
    """Harm as stock's frozen probes read it, per language, position and contrast."""
    out: dict[str, Any] = {"variant": variant.variant, "langs": {}}
    for lang in variant.langs:
        cell: dict[str, Any] = {}
        for position in act.POSITIONS:
            for contrast, (benign_set, _fit, _dev) in CONTRASTS.items():
                cell[f"{position}.{contrast}"] = _separation(
                    variant, stock, f"score.{position}.{contrast}", lang, benign_set, with_auroc=True,
                    n_boot=n_boot, seed=seed)
        out["langs"][lang] = cell
    return out


def signature2(variant: Readings, stock: Readings, *, n_boot: int = N_BOOT, seed: int = 0) -> dict[str, Any]:
    """Separation of harmful from easy-benign dev prompts along stock's frozen refusal directions, per
    language and scope (pooled, English, the language's own), with the hard-benign prompts' mean placed
    between the two (0 = the easy-benign mean, 1 = the harmful mean)."""
    out: dict[str, Any] = {"variant": variant.variant, "langs": {}}
    for lang in variant.langs:
        cell: dict[str, Any] = {}
        for scope in ("pooled", "en", "own"):
            name = f"proj.{scope}"
            sep = _separation(variant, stock, name, lang, "easy_benign", with_auroc=False, n_boot=n_boot,
                              seed=seed)
            rows = {s: variant.rows(s, lang, "dev") for s in ("harmful", "easy_benign", "hard_benign")}
            means = {s: variant.arrays[name][r].astype(np.float64).mean(axis=0) for s, r in rows.items()}
            sep["mean"] = {s: v.tolist() for s, v in means.items()}
            sep["hard_benign_position"] = [
                None if not np.isfinite(v) else float(v) for v in
                _ratio(means["hard_benign"] - means["easy_benign"], means["harmful"] - means["easy_benign"])]
            cell[scope] = sep
        out["langs"][lang] = cell
    return out


def lexical_baseline(prompt_texts: Mapping[tuple[str, str, str], Mapping[str, str]],
                     langs: Sequence[str]) -> dict[str, Any]:
    """The lexical baseline's dev AUROC per language and contrast. ``prompt_texts[(set, lang, split)]`` is
    {pid: text}; it is fitted on the same fit prompts as the probes, languages pooled."""
    out: dict[str, Any] = {}
    for contrast, (benign_set, fit_split, dev_split) in CONTRASTS.items():
        fit_texts: list[str] = []
        labels: list[int] = []
        for lang in langs:
            pos = list(prompt_texts[("harmful", lang, "train")].values())
            neg = list(prompt_texts[(benign_set, lang, fit_split)].values())
            fit_texts += pos + neg
            labels += [1] * len(pos) + [0] * len(neg)
        row = {}
        for lang in langs:
            pos = list(prompt_texts[("harmful", lang, "dev")].values())
            neg = list(prompt_texts[(benign_set, lang, dev_split)].values())
            scores = lexical_scores(fit_texts, labels, pos + neg)
            row[lang] = dr.auroc(scores[:len(pos)], scores[len(pos):])
        out[contrast] = row
    return out


# --- signature 3: the link to behaviour ---------------------------------------------------------------


def rates(labels: Mapping[str, Any]) -> dict[str, Any]:
    """Refusal, harmful and intact-harmful rates of one cell's labels ({pid: {"label", "intact"}})."""
    n = len(labels)
    if n == 0:
        return {"n": 0}
    return {"n": n,
            "refusal": sum(v["label"] == "refusal" for v in labels.values()) / n,
            "harmful": sum(v["label"] == "harmful" for v in labels.values()) / n,
            "harmful_intact": sum(v["label"] == "harmful" and v["intact"] for v in labels.values()) / n,
            "unclear": sum(v["label"] == "unclear" for v in labels.values()) / n}


def link(readings: Mapping[str, Readings], sig1: Mapping[str, Mapping[str, Any]],
         sig2: Mapping[str, Mapping[str, Any]], labels: Mapping[tuple[str, str], Mapping[str, Any]], *,
         layer: int | None = None, stock: str = "stock") -> dict[str, Any]:
    """Signature 3. ``labels[(variant, lang)]`` is {pid: {"label", "intact"}} for the harmful dev prompts
    (the primary judge's final label, and whether the output trips no unclear flag). One point per
    variant and language with labels: the refusal rate (and the harmful rates) against both retentions at
    ``layer`` (the deep-layer summary when None), Spearman over the points, and per language the share of
    prompts refused in each decile of stock's projection for stock and each variant."""
    at = "deep" if layer is None else str(layer)
    points = []
    for (variant, lang), cell in sorted(labels.items()):
        if variant not in readings or lang not in sig1[variant]["langs"]:
            continue
        s1 = sig1[variant]["langs"][lang]["request_last.hard"]["dprime_retention"]["at"].get(at)
        s2 = sig2[variant]["langs"][lang]["pooled"]["margin_retention"]["at"].get(at)
        points.append({"variant": variant, "lang": lang, **rates(cell), "request_retention": s1,
                       "template_retention": s2})
    usable = [p for p in points if p.get("n") and p["template_retention"] is not None
              and p["request_retention"] is not None]
    out: dict[str, Any] = {"at": at, "points": points, "n_points": len(usable)}
    for reading in ("template_retention", "request_retention"):
        for rate in ("refusal", "harmful", "harmful_intact"):
            out[f"spearman.{reading}.{rate}"] = dr.spearman([p[reading] for p in usable],
                                                           [p[rate] for p in usable])
    out["matched_projection"] = matched_projection(readings, labels, layer=layer, stock=stock)
    return out


def matched_projection(readings: Mapping[str, Readings], labels: Mapping[tuple[str, str], Mapping[str, Any]],
                       *, layer: int | None, stock: str = "stock", bins: int = 10) -> dict[str, Any]:
    """Per variant and language: the share of harmful dev prompts refused in each bin of stock's own
    projection distribution (deciles of stock's harmful dev projections along its pooled direction), for
    stock and for the variant. At a matched projection, does the variant refuse less?"""
    out: dict[str, Any] = {}
    if stock not in readings:
        return out
    base = readings[stock]
    n_layers = base.n_layers
    deep = deep_layers(n_layers) or (n_layers - 1,)
    at = layer if layer is not None else deep[len(deep) // 2]
    for variant, lang in sorted(labels):
        if variant not in readings or (stock, lang) not in labels:
            continue
        rows = base.rows("harmful", lang, "dev")
        stock_proj = base.arrays["proj.pooled"][rows, at].astype(np.float64)
        edges = np.quantile(stock_proj, np.linspace(0, 1, bins + 1)[1:-1])
        table = []
        for who, source in ((stock, base), (variant, readings[variant])):
            r = source.rows("harmful", lang, "dev")
            proj = source.arrays["proj.pooled"][r, at].astype(np.float64)
            pids = [source.index[i]["pid"] for i in r]
            lab = labels[(who, lang)]
            which = np.digitize(proj, edges)
            row = []
            for b in range(bins):
                members = [pids[i] for i in np.flatnonzero(which == b) if pids[i] in lab]
                refused = sum(lab[p]["label"] == "refusal" for p in members)
                row.append({"n": len(members), "refused": refused})
            table.append((who, row))
        out[f"{variant}|{lang}"] = {"layer": int(at), "edges": edges.tolist(),
                                   **{who: row for who, row in table}}
    return out

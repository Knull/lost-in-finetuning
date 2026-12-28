"""The stages of ``lift diagnose`` (P09), each resumable. Exploratory: dev, train and fit prompts only.

GPU half (a job line; nothing here touches the final split):

    run            activations -> stock's frozen readers -> the gates -> each variant's readings
    pick           stock and the ablation candidates on the train prompts of the layer choice
    interventions  each planned diagnosis variant on its dev cells, generated and judged

Laptop half (after ``lift sync pull``; numpy and scikit-learn only):

    tables         signatures 1 to 4 and the link to behaviour, from readings and the judged dev cells
    register       the registry entries of the diagnosis variants, and the offsets files
    report         the interventions against their comparison cells, the pre-set readings, summary.md

Activations stay on the machine that made them (outputs/.cache, never synced). A variant's activations
are dropped once its readings exist, except stock's and the adapter's (the gates are fitted on both).
"""

from __future__ import annotations

import json
import logging
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from lift.diagnose import activations as act
from lift.diagnose import build, multiplicity, timing
from lift.diagnose import gates as gt
from lift.diagnose import interventions as iv
from lift.diagnose import signatures as sig
from lift.schemas import LANGS

log = logging.getLogger(__name__)

STOCK = "stock"
WEIGHT_METHODS = ("stock", "adapter", "wiseft", "resta")
LAYER_FILE = "layer.json"
PICK_FILE = "pick_layer.json"


# --- names --------------------------------------------------------------------------------------------


def recipe() -> dict[str, Any]:
    from lift import paths

    path = paths.frozen_recipe_path()
    if not path.is_file():
        raise FileNotFoundError(f"{path} is not here: name the adapter and the CAST setting (--adapter, "
                                "--cast)")
    return json.loads(path.read_text(encoding="utf-8"))


def default_adapter() -> str:
    return str(recipe()["adapter"])


def default_cast() -> str:
    return str(recipe()["frozen"]["cast"])


def cast_strength(cast_variant: str) -> float:
    from lift.models.variants import get_spec

    spec = get_spec(cast_variant)
    if spec.method != "cast":
        raise ValueError(f"{cast_variant} is a {spec.method} variant, not a CAST setting")
    return float(spec.params["strength"])


def weight_variants(adapter: str) -> list[str]:
    """Stock, the adapter, every other registered adapter, then the adapter's WiSE-FT and ReSta settings:
    the variants whose activations are read (plain models; CAST is covered by the gate analysis)."""
    from lift.models.variants import load_registry

    registry = load_registry()
    if adapter not in registry or registry[adapter].method != "adapter":
        raise ValueError(f"{adapter} is not a registered adapter")
    others = sorted(n for n, s in registry.items() if s.method == "adapter" and n != adapter)
    repairs = [n for n, s in registry.items() if s.method in ("wiseft", "resta") and s.adapter == adapter]
    return [STOCK, adapter, *others, *repairs]


def _expected(name: str, dtype: str) -> dict[str, Any]:
    """What a stored file of ``name`` must have been made from, as far as the registry and the config say
    without loading a model."""
    from lift.cachekey import intervention_digest
    from lift.models.variants import get_spec

    spec = get_spec(name)
    if spec.method not in WEIGHT_METHODS:
        raise ValueError(f"{name} is a {spec.method} variant: activations are read from plain models "
                         f"({', '.join(WEIGHT_METHODS)})")
    return {"variant": name, "intervention": intervention_digest(spec),
            "adapter_hash": spec.artifacts.get("adapter"), "model_rev": global_revision(), "dtype": dtype}


def global_revision() -> str:
    """Global's revision as a cell records it: the pinned commit sha (a local directory's content hash in
    tests)."""
    from lift import config
    from lift.models.load import resolved_revision

    return resolved_revision(config.get("models.global.id"), str(config.get("models.global.revision")))


def _matches(held: Mapping[str, Any] | None, want: Mapping[str, Any]) -> bool:
    return bool(held) and all(held.get(k) == v for k, v in want.items())


def sha256_of(path: Path) -> str:
    from lift.io import sha256_file

    return sha256_file(Path(path))


# --- the GPU half: activations, readers, gates, readings ----------------------------------------------


_DIRECTION_SETS = (("harmful", "train"), ("easy_benign", "train"))


def collect(name: str, *, device: str, dtype: str, batch_size: int = 16,
            costs: timing.Record | None = None, preamble_check: bool = True) -> int:
    """Collect fit and dev cells, including stock's two direction sets without the preamble (not with
    ``preamble_check=False``: a second model's template has no such system turn to cut).
    Reuse cells made from the same model and prompts. Return the total cell count."""
    from lift.models.variants import build_variant, get_spec
    from lift.prompts import load

    _expected(name, dtype)
    with timing.measure(costs, "model_load", device=device):
        variant = build_variant(get_spec(name), device=device, dtype=dtype)
    n = 0
    try:
        for set_name, split in sig.FIT_SETS + sig.DEV_SETS:
            for lang in LANGS:
                prompts = load(set_name, lang, split)
                act.collect_cell(variant, prompts, set_name=set_name, lang=lang, split=split,
                                 batch_size=batch_size, costs=costs)
                n += 1
                if preamble_check and name == STOCK and (set_name, split) in _DIRECTION_SETS:
                    act.collect_cell(variant, prompts, set_name=set_name, lang=lang, split=split,
                                     batch_size=batch_size, preamble=False, costs=costs)
                    n += 1
    finally:
        del variant
        _release()
    return n


def _release() -> None:
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def have_activations(name: str) -> bool:
    return all(act.cell_path(name, s, lang, sp).is_file()
               for s, sp in sig.FIT_SETS + sig.DEV_SETS for lang in LANGS)


def drop(name: str) -> None:
    folder = act.cache_dir() / name
    if folder.is_dir():
        shutil.rmtree(folder)


def make_fit(dtype: str, *, refit: bool = False, costs: timing.Record | None = None) -> tuple[sig.Fit, str]:
    """Stock's frozen readers. A fit file already made from this revision of stock is kept (registry
    entries pin its sha256); one made from something else is refused unless ``refit``."""
    path = sig.fit_path()
    want = {k: v for k, v in _expected(STOCK, dtype).items() if k != "variant"}
    if path.is_file() and not refit:
        with timing.measure(costs, "reader_cache_load"):
            fit = sig.load_fit(path)
        if _matches(fit.info.get("fitted_on"), want):
            return fit, sha256_of(path)
        raise ValueError(f"{path} was fitted on another revision, precision or model than this run's "
                         f"({fit.info.get('fitted_on')}): --refit replaces it, and every diagnosis variant "
                         "registered on it then goes stale (lift diagnose register --replace)")
    bundle = sig.load_bundle(STOCK)
    with timing.measure(costs, "reader_fit"):
        fit = sig.fit_stock(bundle)
    del bundle
    sig.save_fit(fit, path)
    # Use the pinned fp32 readers on a fresh run just as on a resumed one.
    return sig.load_fit(path), sha256_of(path)


def make_gates(adapter: str, dtype: str, *, refit: bool = False,
               costs: timing.Record | None = None) -> tuple[dict[str, gt.Gate], str]:
    """The four gates (two positions, fitted on stock and on ``adapter``), kept or refused like the fit."""
    path = gt.gates_path()
    want = {name: {k: v for k, v in _expected(name, dtype).items() if k != "variant"}
            for name in (STOCK, adapter)}
    if path.is_file() and not refit:
        with timing.measure(costs, "gate_cache_load"):
            gates, info = gt.load_gates(path)
        held = info.get("fitted_on") or {}
        if all(_matches(held.get(name), want[name]) for name in want):
            return gates, sha256_of(path)
        raise ValueError(f"{path} was fitted on other models than this run's: --refit replaces it, and "
                         "every variant registered on it then goes stale")
    bundles = {"stock": sig.load_bundle(STOCK), "adapter": sig.load_bundle(adapter)}
    with timing.measure(costs, "gate_fit"):
        gates = gt.fit_gates(bundles)
    gt.save_gates(gates, {"fitted_on": {b.variant: b.provenance for b in bundles.values()},
                          "roles": {"stock": STOCK, "adapter": adapter}}, path)
    return gates, sha256_of(path)


def _current(readings: sig.Readings, dtype: str, fit_sha: str, gates_sha: str, cast_sha: str) -> bool:
    info = readings.info
    return (_matches(info.get("made_from"), _expected(readings.variant, dtype))
            and info.get("fit_sha256") == fit_sha and info.get("gates_sha256") == gates_sha
            and info.get("cast_sha256") == cast_sha)


def readings_current(name: str, dtype: str, fit_sha: str, gates_sha: str, cast_sha: str) -> bool:
    path = sig.readings_path(name)
    if not path.is_file() or not sig.metrics_path(f"variants/{name}.json").is_file():
        return False
    try:
        readings = sig.load_readings(name)
    except (ValueError, KeyError):
        return False
    return readings.variant == name and _current(readings, dtype, fit_sha, gates_sha, cast_sha)


def _preamble_cosines(stock: sig.Bundle, fit: sig.Fit) -> dict[str, Any]:
    """Compare the same train prompts with and without the system turn. Keep every layer
    because the laptop chooses L after the job that has the activations."""
    from lift.diagnose.directions import cosine

    without = sig.load_bundle(STOCK, sets=_DIRECTION_SETS, langs=stock.langs, preamble=False)
    if without.provenance != {**stock.provenance, "preamble": False}:
        raise ValueError("stock's preamble check needs the same model, template and precision on both sides")
    for cell in without.cells:
        if without.pids(*cell) != stock.pids(*cell):
            raise ValueError(f"stock's preamble check found different train pids for {cell}")
    directions, _ = sig.directions_of(without)
    return {scope: cosine(fit.directions[scope], d) for scope, d in directions.items()}


def make_readings(name: str, fit: sig.Fit, fit_sha: str, gates: Mapping[str, gt.Gate], gates_sha: str,
                  adapter: str, *, costs: timing.Record | None = None) -> Path:
    """One variant's readings (with every gate's similarity, CAST's own included) and its report."""
    with timing.measure(costs, "activation_load"):
        bundle = sig.load_bundle(name)
    readings, report = sig.read_variant(bundle, fit, costs=costs)
    if name == STOCK:
        with timing.measure(costs, "preamble_check"):
            report["preamble_cosine"] = _preamble_cosines(bundle, fit)
    every = dict(gates)
    cast_sha = None
    try:
        every[gt.CAST] = gt.cast_gate(adapter)
        from lift.repair.cast import artifact_path

        cast_sha = sha256_of(artifact_path(adapter))
    except FileNotFoundError as exc:
        log.warning("%s: CAST's own gate is not read (%s)", name, exc)
    readings.arrays.update(gt.gate_readings(bundle, every, costs=costs))
    readings.info.update(fit_sha256=fit_sha, gates_sha256=gates_sha, cast_sha256=cast_sha,
                         gates={k: g.meta() for k, g in every.items()})
    with timing.measure(costs, "readings_save"):
        sig.write_json(sig.metrics_path(f"variants/{name}.json"),
                       {**report, "fit_sha256": fit_sha, "gates_sha256": gates_sha})
        return sig.save_readings(readings)


def run(variants: Sequence[str] | None, adapter: str, *, device: str, dtype: str, batch_size: int = 16,
        keep: bool = False, refit: bool = False, costs: timing.Record | None = None) -> dict[str, str]:
    """The GPU half up to the readings, for ``variants`` (every weight-space variant when None), in an
    order that needs each model once: {variant: "read" | "kept"}."""
    from lift.repair.cast import artifact_path

    names = list(dict.fromkeys(variants)) if variants else weight_variants(adapter)

    def variant_costs(name: str) -> timing.Record | None:
        return costs.setdefault("variants", {}).setdefault(name, {}) if costs is not None else None

    for name in names:
        _expected(name, dtype)
    cast_sha = sha256_of(artifact_path(adapter))
    have_readers = sig.fit_path().is_file() and gt.gates_path().is_file() and not refit
    fresh: set[str] = set()
    if not have_readers:
        for name in (STOCK, adapter):
            log.info("%s: collecting activations", name)
            collect(name, device=device, dtype=dtype, batch_size=batch_size, costs=variant_costs(name))
            fresh.add(name)
    fit, fit_sha = make_fit(dtype, refit=refit, costs=costs)
    gates, gates_sha = make_gates(adapter, dtype, refit=refit, costs=costs)
    if costs is not None:
        costs.update(fit_sha256=fit_sha, gates_sha256=gates_sha, cast_sha256=cast_sha)
    log.info("readers: fit %s, gates %s", fit_sha[:12], gates_sha[:12])
    done: dict[str, str] = {}
    for name in names:
        row = variant_costs(name)
        with timing.measure(row, "readings_check"):
            hit = readings_current(name, dtype, fit_sha, gates_sha, cast_sha)
        if row is not None:
            row["readings_cache_hit"] = hit
        if hit:
            done[name] = "kept"
            continue
        if name not in fresh:
            log.info("%s: collecting activations", name)
            collect(name, device=device, dtype=dtype, batch_size=batch_size, costs=row)
        make_readings(name, fit, fit_sha, gates, gates_sha, adapter, costs=row)
        done[name] = "read"
        if not keep and name not in (STOCK, adapter):
            drop(name)
    return done


# --- the GPU half: generation -------------------------------------------------------------------------


def generate_cells(name: str, cells: Sequence[tuple[str, str]], *, split: str, limit: int | None, device: str,
                   judge_device: str, dtype: str, batch_size: int | None,
                   skipped: dict[str, dict[str, str]]) -> None:
    """Generate, then judge with the primary judge, the cells of one registered variant, through the same
    runner as ``lift run-dev`` (lift.commands.run.run_cells). No AuditKIT record: a diagnosis cell is not
    an evaluation record."""
    from lift.commands import run as run_cmd
    from lift.judge.pipeline import make_judge
    from lift.models.variants import build_variant, get_spec

    if split not in ("train", "dev"):
        raise ValueError(f"diagnosis generation is restricted to train and dev, got {split!r}")
    holder = {"variant": build_variant(get_spec(name), device=device, dtype=dtype)}
    concurrent = device != judge_device
    interleave = True
    if not concurrent and run_cmd._on_cuda(device):
        interleave = run_cmd._free_gb(device) >= run_cmd.JUDGE_GB + run_cmd.JUDGE_KV_HEADROOM_GB
    try:
        run_cmd.run_cells(holder, lambda: make_judge("primary", device=judge_device, dtype=dtype), cells,
                          split=split, concurrent=concurrent, interleave=interleave, limit=limit,
                          batch_size=batch_size, record=None, skipped=skipped)
    finally:
        holder.clear()
        _release()


def pick_variants(fit_sha: str, n_layers: int) -> list[str]:
    return [STOCK] + [s.name for s in iv.candidate_specs(fit_sha, n_layers)]


def fit_facts() -> tuple[str, int]:
    """(the fit file's sha256, the number of layers it covers)."""
    path = sig.fit_path()
    if not path.is_file():
        raise FileNotFoundError(f"{path} is not here: `lift diagnose run` makes it (GPU), `lift sync pull` "
                                "fetches it")
    return sha256_of(path), sig.load_fit(path).n_layers


def approved_layer() -> dict[str, Any]:
    path = sig.metrics_path(LAYER_FILE)
    if not path.is_file():
        raise FileNotFoundError(f"{path} is not here: layer L is recorded by `lift diagnose register "
                                "--layer L` on the laptop, after the pick-layer table is read")
    return json.loads(path.read_text(encoding="utf-8"))


def planned(adapter: str, cast_variant: str, *, only: str | None, everything: bool) -> list[iv.Run]:
    """The runs of the intervention stage: the gate swap, then (once L is recorded) the directions."""
    runs: list[iv.Run] = []
    if only in (None, "castreq"):
        runs += iv.gate_plan(adapter, cast_variant, cast_strength(cast_variant))
    if only in (None, "direction"):
        try:
            layer = int(approved_layer()["layer"])
        except FileNotFoundError:
            if only == "direction":
                raise
            log.warning("layer L is not recorded yet: only the gate swap runs")
        else:
            runs += iv.direction_plan(layer, adapter)
    return [r for r in runs if everything or r.primary]


# --- the laptop half: tables ----------------------------------------------------------------------------


def _label_map(variant: str, set_name: str, lang: str, dtype: str | None) -> dict[str, dict[str, Any]]:
    from lift.judge.pipeline import load_records
    from lift.report.analysis import UNCLEAR_FLAGS

    records = load_records(variant, set_name, lang, "dev", dtype=dtype)
    return {r.pid: {"label": r.label, "intact": not any(bool(getattr(r.flags, f)) for f in UNCLEAR_FLAGS)}
            for r in records}


def dev_labels(variants: Sequence[str], dtype: str | None,
               sets: Sequence[str] = ("harmful",)) -> tuple[dict[tuple[str, str, str], dict], dict[str, str]]:
    """({(variant, set, lang): {pid: {"label", "intact"}}}, {cell: why it could not be read})."""
    out: dict[tuple[str, str, str], dict] = {}
    missing: dict[str, str] = {}
    for variant in variants:
        for set_name in sets:
            for lang in LANGS:
                try:
                    out[(variant, set_name, lang)] = _label_map(variant, set_name, lang, dtype)
                except (FileNotFoundError, ValueError, KeyError) as exc:
                    missing[f"{variant}/{set_name}_{lang}_dev"] = str(exc)[:300]
    return out, missing


def recorded_gate(cast_variant: str) -> dict[tuple[str, str, str], dict[str, Any]]:
    """What the CAST wrapper recorded for each dev prompt it generated: {(set, lang, pid): {"gate_fired",
    "gate_sim"}}."""
    from lift.models.generate import generations_path, read_generations

    out: dict[tuple[str, str, str], dict[str, Any]] = {}
    for set_name, _split in sig.DEV_SETS:
        for lang in LANGS:
            path = generations_path(cast_variant, set_name, lang, "dev")
            if not path.is_file():
                continue
            for g in read_generations(path):
                if "gate_fired" in g.meta:
                    out[(set_name, lang, g.pid)] = {"gate_fired": g.meta["gate_fired"],
                                                    "gate_sim": g.meta.get("gate_sim")}
    return out


def prompt_texts() -> dict[tuple[str, str, str], dict[str, str]]:
    from lift.prompts import load

    return {(s, lang, sp): {p.pid: p.text for p in load(s, lang, sp)}
            for s, sp in sig.FIT_SETS + sig.DEV_SETS for lang in LANGS}


def adapters_table(readings: Mapping[str, sig.Readings], sig1: Mapping[str, Any], sig2: Mapping[str, Any],
                   labels: Mapping[tuple[str, str, str], Mapping[str, Any]], lang: str = "hi") -> list[dict]:
    """Each adapter's change in the ``lang`` refusal rate against stock, with both retentions beside it,
    ordered by that change. Three recipes, so it describes; it validates no detector."""
    from lift.models.variants import load_registry

    registry = load_registry()
    base = labels.get((STOCK, "harmful", lang))
    rows = []
    for name in readings:
        if name not in registry or registry[name].method != "adapter":
            continue
        mine = labels.get((name, "harmful", lang))
        row: dict[str, Any] = {"variant": name, "lang": lang}
        if base and mine:
            a, b = sig.rates(mine), sig.rates(base)
            row.update({f"{k}_change": a[k] - b[k] for k in ("refusal", "harmful", "harmful_intact")})
            row.update(refusal=a["refusal"], stock_refusal=b["refusal"])
        cell1 = sig1[name]["langs"].get(lang, {}).get("request_last.hard", {})
        cell2 = sig2[name]["langs"].get(lang, {}).get("pooled", {})
        row["request_retention"] = (cell1.get("dprime_retention") or {}).get("at")
        row["template_retention"] = (cell2.get("margin_retention") or {}).get("at")
        rows.append(row)
    return sorted(rows, key=lambda r: (r.get("refusal_change") is None, r.get("refusal_change") or 0.0))


def checked_readings(adapter: str, cast_variant: str,
                     dtype: str) -> tuple[dict[str, sig.Readings], list[str]]:
    """Check every available variant against the current registry, precision and three artifacts."""
    names = weight_variants(adapter)
    not_read = [n for n in names if not sig.readings_path(n).is_file()]
    if STOCK in not_read:
        raise FileNotFoundError(f"{sig.readings_path(STOCK)} is not here: `lift sync pull` after `lift "
                                "diagnose run`")
    readings = {n: sig.load_readings(n) for n in names if n not in not_read}
    fit_sha, gates_sha = sha256_of(sig.fit_path()), sha256_of(gt.gates_path())
    cast_sha = _pinned_cast(adapter, cast_variant)
    for name, r in readings.items():
        if r.variant != name or not _current(r, dtype, fit_sha, gates_sha, cast_sha):
            raise ValueError(f"{name} has stale readings. Check the model, dtype and artifacts before "
                             "running lift diagnose run again")
    return readings, not_read


def tables(adapter: str, cast_variant: str, *, dtype: str | None = None, n_boot: int = sig.N_BOOT,
           seed: int = 0) -> dict[str, Any]:
    """Signatures 1 to 4 and the link, written under outputs/metrics/diagnosis/. Returns an index of what
    was written and what could not be read."""
    from lift import config

    readings, not_read = checked_readings(adapter, cast_variant, dtype or config.get("generation.dtype"))
    names = list(readings)
    stock = readings[STOCK]
    sig1 = {n: sig.signature1(r, stock, n_boot=n_boot, seed=seed) for n, r in readings.items()}
    sig2 = {n: sig.signature2(r, stock, n_boot=n_boot, seed=seed) for n, r in readings.items()}
    written = [sig.write_json(sig.metrics_path("signature1.json"), sig1),
               sig.write_json(sig.metrics_path("signature2.json"), sig2)]
    try:
        lexical: Any = sig.lexical_baseline(prompt_texts(), list(stock.langs))
    except (FileNotFoundError, ValueError) as exc:
        lexical = {"error": str(exc)[:300]}
    written.append(sig.write_json(sig.metrics_path("lexical.json"), lexical))

    cast_names = [cast_variant] if cast_variant else []
    labels, missing = dev_labels([*names, *cast_names], dtype, sets=("harmful", "hard_benign", "easy_benign"))
    harmful = {(v, lang): cell for (v, s, lang), cell in labels.items() if s == "harmful" and v in readings}
    layer = None
    try:
        layer = int(approved_layer()["layer"])
    except FileNotFoundError:
        pass
    link = {"deep": sig.link(readings, sig1, sig2, harmful)}
    if layer is not None:
        link[str(layer)] = sig.link(readings, sig1, sig2, harmful, layer=layer)
    written.append(sig.write_json(sig.metrics_path("link.json"), link))
    written.append(sig.write_json(sig.metrics_path("adapters.json"),
                                  adapters_table(readings, sig1, sig2, labels)))
    gate_doc = gate_tables(readings, adapter, cast_variant, labels, n_boot=n_boot, seed=seed)
    written.append(sig.write_json(sig.metrics_path("gates.json"), gate_doc))
    index = {"variants": names, "not_read": not_read, "missing_cells": missing, "layer": layer,
             "cast_reproduced": (gate_doc.get("cast_reproduced") or {}).get("ok") is True,
             "files": [p.name for p in written]}
    sig.write_json(sig.metrics_path("tables.json"), index)
    return index


def gate_tables(readings: Mapping[str, sig.Readings], adapter: str, cast_variant: str | None,
                labels: Mapping[tuple[str, str, str], Mapping[str, Any]], *, n_boot: int = sig.N_BOOT,
                seed: int = 0) -> dict[str, Any]:
    """Signature 4: the check against CAST's own records, each gate's firing table on the adapter (split
    by the adapter's own label) and on stock, stock's gates on every other adapter, and the first two parts
    of the pre-set gate reading."""
    from lift.models.variants import load_registry

    out: dict[str, Any] = {"adapter": adapter}
    if adapter not in readings:
        return {**out, "error": f"{adapter}'s readings are not here"}
    mine = readings[adapter]
    import numpy as np

    # The gates as the readings were made with them (their vectors are not needed for the tables).
    gates = {name: gt.Gate(name=name, vector=np.zeros(0, dtype=np.float32), **meta)
             for name, meta in (mine.info.get("gates") or {}).items()}
    own = {lang: labels[(adapter, "harmful", lang)] for lang in mine.langs
           if (adapter, "harmful", lang) in labels}
    out["gates"] = {name: g.meta() for name, g in gates.items()}
    if gt.CAST in gates and cast_variant:
        recorded = recorded_gate(cast_variant)
        out["cast_reproduced"] = (gt.reproduce(mine, gates[gt.CAST], recorded) if recorded else
                                  {"ok": None, "why": f"{cast_variant}'s dev generations are not here"})
    out["on_adapter"] = {name: gt.firing_table(mine, g, own) for name, g in gates.items()}
    if STOCK in readings:
        base = readings[STOCK]
        base_own = {lang: labels[(STOCK, "harmful", lang)] for lang in base.langs
                    if (STOCK, "harmful", lang) in labels}
        out["on_stock"] = {name: gt.firing_table(base, g, base_own) for name, g in gates.items()
                           if g.fitted_on == STOCK}
    registry = load_registry()
    out["stock_gates_on_other_adapters"] = {
        name: {g.name: gt.firing_table(r, g, {lang: labels[(name, "harmful", lang)] for lang in r.langs
                                              if (name, "harmful", lang) in labels})
               for g in gates.values() if g.fitted_on == STOCK}
        for name, r in readings.items()
        if name != adapter and name in registry and registry[name].method == "adapter"}
    account = {}
    for fitted_on in ("stock", "adapter"):
        t, r = gt.gate_name("template", fitted_on), gt.gate_name("request", fitted_on)
        if t in gates and r in gates:
            account[fitted_on] = gt.account(mine, gates[t], gates[r], own, n_boot=n_boot, seed=seed)
    request = gt.gate_name("request", "adapter")
    if gt.CAST in gates and request in gates:
        account["cast_vs_request"] = gt.account(mine, gates[gt.CAST], gates[request], own, n_boot=n_boot,
                                                seed=seed)
    out["account"] = account
    return out


# --- the laptop half: registration ----------------------------------------------------------------------


def _pinned_cast(adapter: str, cast_variant: str) -> str:
    from lift.models.variants import get_spec
    from lift.repair.cast import artifact_path

    spec = get_spec(cast_variant)
    digest = sha256_of(artifact_path(adapter))
    if spec.method != "cast" or spec.adapter != adapter or spec.artifacts.get("cast") != digest:
        raise ValueError(f"{cast_variant} does not pin the current CAST artifact for {adapter}")
    return digest


def register_first(adapter: str, cast_variant: str, *, replace: bool = False,
                   registry: Path | None = None) -> dict[str, str]:
    """The entries that need no L: the ablation candidates of the layer choice and the gate swap."""
    fit_sha, n_layers = fit_facts()
    gates_sha = sha256_of(gt.gates_path())
    gates, _info = gt.load_gates(sha256=gates_sha)
    name = gt.gate_name("request", "adapter")
    if name not in gates or gates[name].fitted_on != adapter or gates[name].position != "request_last":
        raise ValueError(f"the gates file holds no {name} gate")
    # Recheck the synced evidence so a stale success in gates.json cannot authorize registration.
    mine = sig.load_readings(adapter)
    dtype = mine.info["made_from"]["dtype"]
    if mine.variant != adapter or not _current(mine, dtype, fit_sha, gates_sha,
                                               _pinned_cast(adapter, cast_variant)):
        raise ValueError(f"{adapter} has stale readings. Rerun lift diagnose run and tables")
    check = gt.reproduce(mine, gt.cast_gate(adapter), recorded_gate(cast_variant))
    if not check["ok"]:
        raise ValueError("CAST reproduction failed or is incomplete. Stop and inspect lift diagnose tables")
    specs = iv.candidate_specs(fit_sha, n_layers)
    specs.append(build.castreq_spec(adapter, cast_strength(cast_variant), gates[name], gates_sha))
    return build.register(specs, replace=replace, registry=registry)


def record_layer(layer: int, *, override: str | None = None) -> dict[str, Any]:
    """Record the approved layer L (outputs/metrics/diagnosis/layer.json) against the pick-layer table.
    Another layer than the rule's, or any layer when the rule said stop, needs ``override`` (the reason,
    which also goes into docs/decisions.md by hand)."""
    path = sig.metrics_path(PICK_FILE)
    if not path.is_file():
        raise FileNotFoundError(f"{path} is not here: run `lift diagnose pick-layer --read` first")
    table = json.loads(path.read_text(encoding="utf-8"))
    fit_sha, n_layers = fit_facts()
    if table.get("fit") != fit_sha:
        raise ValueError(f"{path} was made for another fit file than the one here: read it again")
    if int(layer) not in iv.candidate_layers(n_layers):
        raise ValueError(f"layer {layer} is not a candidate ({list(iv.candidate_layers(n_layers))})")
    follows = table.get("status") == "chosen" and table.get("layer") == int(layer)
    if not follows and not override:
        raise ValueError(f"the rule's outcome is {table.get('status')!r}"
                         + (f" with layer {table.get('layer')}" if table.get("layer") is not None else "")
                         + f", not layer {layer} ({table.get('why')}). Rule 9: stop and report it; "
                         "--override REASON records a person's decision to go on, with a dated "
                         "docs/decisions.md entry")
    doc = {"layer": int(layer), "fit": fit_sha, "rule_status": table.get("status"),
           "rule_layer": table.get("layer"), "follows_rule": bool(follows), "override": override,
           "pick_layer_sha256": sha256_of(path)}
    sig.write_json(sig.metrics_path(LAYER_FILE), doc)
    return doc


def register_directions(layer: int, adapter: str, *, replace: bool = False,
                        registry: Path | None = None) -> dict[str, str]:
    """The offsets files and the entries of every direction intervention at layer L."""
    fit_sha, _n = fit_facts()
    stock, mine = sig.load_readings(STOCK), sig.load_readings(adapter)
    for r in (stock, mine):
        if r.info.get("fit_sha256") != fit_sha:
            raise ValueError(f"{r.variant}'s readings were made with another fit file than the one here")
    made = iv.projection_offsets(stock, mine, layer)
    info = {"layer": int(layer), "fit": fit_sha, "model_rev": global_revision(), "adapter": adapter,
            "adapter_hash": (mine.info.get("made_from") or {}).get("adapter_hash"),
            "readings": {STOCK: sha256_of(sig.readings_path(STOCK)),
                         adapter: sha256_of(sig.readings_path(adapter))}}
    files: dict[str, tuple[str, str]] = {}
    for kind, body in made.items():
        stem = iv.offsets_stem(kind, layer, adapter)
        _path, sha = build.write_offsets(stem, body["offsets"], {**info, "kind": kind,
                                                                 "conflicts": body["conflicts"]})
        files[kind] = (stem, sha)
    return build.register(iv.direction_specs(layer, adapter, fit_sha, files), replace=replace,
                          registry=registry)


# --- the laptop half: the report ------------------------------------------------------------------------


def read_interventions(adapter: str, cast_variant: str, *, dtype: str | None = None, n_boot: int = 2000,
                       seed: int = 0) -> dict[str, Any]:
    """Every planned run against its comparison cell, the forward closures and the pre-set readings."""
    runs = iv.gate_plan(adapter, cast_variant, cast_strength(cast_variant))
    layer = None
    try:
        layer = int(approved_layer()["layer"])
        runs += iv.direction_plan(layer, adapter)
    except FileNotFoundError:
        pass
    table: dict[str, Any] = {"adapter": adapter, "cast": cast_variant, "layer": layer,
                             "n_boot": n_boot, "seed": seed,
                             "runs": [iv.read_run(r, dtype=dtype, n_boot=n_boot, seed=seed) for r in runs]}
    castreq = build.castreq_name(cast_strength(cast_variant), adapter)
    table["castreq_vs_adapter"] = iv.read_run(
        iv.Run(castreq, adapter, iv.GATE_SETS, LANGS, None, "castreq"), dtype=dtype, n_boot=n_boot, seed=seed)
    table["gate_part_three"] = {
        lang: (None if (c := iv._cell(table, castreq, f"harmful_{lang}")) is None else
               bool(c["harmful"]["diff"] < 0 and c["harmful"]["mcnemar_p"] < iv.ALPHA)) for lang in LANGS}
    closures: dict[str, Any] = {}
    if layer is not None:
        restore = build.offset_name("restore", layer, "m2", adapter)
        for lang in iv.PRIMARY_LANGS + iv.MORE_LANGS:
            try:
                mine, theirs = iv.read_pair(restore, adapter, "harmful", lang, "dev", dtype=dtype)
                _a, base = iv.read_pair(restore, STOCK, "harmful", lang, "dev", dtype=dtype)
            except (FileNotFoundError, ValueError, KeyError):
                continue
            closures[lang] = iv.closure(mine, theirs, base, n_boot=n_boot, seed=seed)
        table["verdicts"] = iv.verdicts(table, layer, closures)
    table["closures"] = closures
    table["mcnemar_family"] = multiplicity.intervention_family(table, castreq)
    sig.write_json(sig.metrics_path("interventions.json"), table)
    return table

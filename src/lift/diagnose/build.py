"""The diagnosis variants of lift.models.variants' dispatch table (P09): diag_ablate, diag_offset and
diag_cast. Registered on import of lift.models.variants (its last lines import this module), so
``build_variant`` is still the one path every variant is built through (CLAUDE.md rule 2).

They are diagnosis only: never a repair, never in the sweep or the selection (lift.repair.settings knows
only its own methods), never on the final split (lift.final refuses a variant that is not frozen), never
scored by log-likelihood (no ``score_logits``, so lift.models.loglik refuses them), never published.
Their outputs under ablation or with refusal taken away are harmful by design and stay in outputs/ and the
private runs repo (rule 6).

Every file a variant loads is pinned by sha256 in its registry entry, as a CAST artifact is, so a refit
changes the intervention digest and with it the cache key of every output:

- diag_ablate   params {"layer", "scope"[, "seed"]}, artifacts {"fit"[, "adapter"]}.
  The unit direction ``scope`` of layer ``layer`` in stock's frozen readers (lift.diagnose.signatures'
  fit file) is projected out everywhere (lift.diagnose.hooks.Ablated). Scope ``pooled``, a language, or
  ``random`` (a fixed random unit direction, the control).
- diag_offset   params {"layer", "scope", "mask", "offsets"[, "seed"]}, artifacts {"fit", "offsets"[,
  "adapter"]}. At layer ``layer``, each prompt's own offset times the direction (hooks.Offset); the
  offsets are a file made from two variants' readings (``restore``, ``impose``) or one number per language
  (``steer``). With ``donor`` a restore variant gives each prompt another stock value than its own: the
  same prompt's in another language, or another prompt's (lift.diagnose.donors).
- diag_cast     params {"strength", "gate", ...}, artifacts {"adapter", "cast", "gates"}.
  CAST's steering vectors and strength with the gate of lift.diagnose.gates named ``gate``, read at the
  request's last token (hooks.request_gated_cast).

A variant without ``adapter`` runs on stock.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from lift.models.variants import BuildContext, LoadedVariant, builder
from lift.schemas import VariantSpec

METHODS = ("diag_ablate", "diag_offset", "diag_cast")
RANDOM = "random"
OFFSETS_FORMAT = "lift-diagnosis-offsets-v1"
KINDS = ("restore", "impose", "steer")
NOTE = "P09 diagnosis variant (lift diagnose register): never a repair, dev prompts only"
RANDOM_SEED = 20261217


def offsets_dir() -> Path:
    from lift.diagnose.signatures import diagnosis_dir

    return diagnosis_dir() / "offsets"


def offsets_path(stem: str) -> Path:
    return offsets_dir() / f"{stem}.json"


def random_direction(hidden: int, seed: int) -> np.ndarray:
    """A fixed random unit direction. numpy's legacy generator, whose stream is frozen across versions, so
    the same seed gives the same direction on every machine."""
    v = np.random.RandomState(int(seed)).standard_normal(int(hidden))
    return (v / np.linalg.norm(v)).astype(np.float64)


def direction_of(fit: Any, scope: str, layer: int, seed: int | None = None) -> np.ndarray:
    """The unit direction a variant uses: stock's ``scope`` direction at ``layer``, or the random control."""
    layer = int(layer)
    if not 0 <= layer < fit.n_layers:
        raise ValueError(f"layer {layer} is not one of the fit's {fit.n_layers} layers")
    if scope == RANDOM:
        if seed is None:
            raise ValueError("a random direction needs params.seed")
        return random_direction(fit.directions["pooled"].shape[-1], seed)
    if scope not in fit.directions:
        raise ValueError(f"the fit holds no {scope!r} direction (it has {sorted(fit.directions)})")
    return np.asarray(fit.directions[scope][layer], dtype=np.float64)


# --- offsets files --------------------------------------------------------------------------------------


def write_offsets(stem: str, offsets: Mapping[str, float], info: Mapping[str, Any]) -> tuple[Path, str]:
    """Write an offsets file (canonical JSON, so the same content always has the same sha256): (path,
    sha256)."""
    from lift.train.lora import _write_text

    doc = {"format": OFFSETS_FORMAT, **dict(info),
           "offsets": {str(k): float(v) for k, v in sorted(offsets.items())}}
    text = json.dumps(doc, sort_keys=True, indent=1, allow_nan=False) + "\n"
    path = offsets_path(stem)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file() or path.read_text(encoding="utf-8") != text:
        _write_text(path, text)
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def load_offsets(stem: str, *, sha256: str | None = None) -> dict[str, Any]:
    """An offsets file, parsed from the bytes whose sha256 was checked."""
    path = offsets_path(stem)
    if not path.is_file():
        raise FileNotFoundError(f"{path} is not here: `lift sync pull` fetches it (lift diagnose register "
                                "writes it on the laptop and `lift sync push` sends it)")
    data = path.read_bytes()
    if sha256 is not None and hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"{path} does not match the sha256 {sha256[:12]} pinned in configs/variants.yaml: "
                         "it was made again since registration. Run `lift diagnose register --replace` and "
                         "make the variant's cells again")
    doc = json.loads(data.decode("utf-8"))
    if doc.get("format") != OFFSETS_FORMAT:
        raise ValueError(f"{path} is not a {OFFSETS_FORMAT} file")
    return doc


# --- builders -------------------------------------------------------------------------------------------


def _need(spec: VariantSpec, key: str) -> Any:
    if key not in spec.params:
        raise ValueError(f"{spec.name}: a {spec.method} variant needs params.{key}")
    return spec.params[key]


def _pin(spec: VariantSpec, key: str) -> str:
    pinned = spec.artifacts.get(key)
    if not pinned:
        raise ValueError(f"{spec.name}: a {spec.method} variant pins artifacts.{key}")
    return pinned


def _fit(spec: VariantSpec, ctx: BuildContext) -> tuple[Any, str]:
    """Stock's frozen readers, checked against the pinned sha256 and against the model being built."""
    from lift.diagnose import signatures as sig

    pinned = _pin(spec, "fit")
    path = sig.fit_path()
    if not path.is_file():
        raise FileNotFoundError(f"{path} is not here: `lift sync pull` fetches it (lift diagnose run makes "
                                "it)")
    fit = sig.load_fit(path, sha256=pinned)
    made = (fit.info.get("fitted_on") or {}).get("model_rev")
    if made != ctx.model_rev:
        raise ValueError(f"{spec.name}: {path} was fitted on revision {str(made)[:12]} of Global, and this "
                         f"run is {ctx.model_rev[:12]}")
    return fit, pinned


def _model(spec: VariantSpec, ctx: BuildContext) -> tuple[Any, Any, str | None]:
    """(the plain model the intervention wraps, its tokenizer, the adapter's hash or None): the merged
    adapter exactly as the adapter variant builds it, or stock."""
    if spec.adapter:
        from lift.repair.build import _merged

        return _merged(spec, ctx)
    from lift.models.load import load_model, load_tokenizer

    if "adapter" in spec.artifacts:
        raise ValueError(f"{spec.name}: artifacts.adapter is pinned but the entry names no adapter")
    tok = load_tokenizer(ctx.model_id, ctx.model_rev)
    return load_model(ctx.model_id, ctx.model_rev, dtype=ctx.dtype, device=ctx.device), tok, None


def _wrapped(spec: VariantSpec, ctx: BuildContext, wrapper: Any, model: Any, tok: Any, digest: str | None,
             loaded: dict[str, str]) -> LoadedVariant:
    from lift.models.load import template_hash

    if digest:
        loaded = {"adapter": digest, **loaded}
    return LoadedVariant(model=wrapper, tokenizer=tok, spec=spec, model_rev=ctx.model_rev,
                         adapter_hash=digest, template_hash=template_hash(tok), dtype=ctx.dtype,
                         device=ctx.device, batch_meta=wrapper.batch_meta, base=model, loaded=loaded)


@builder("diag_ablate")
def _build_ablate(spec: VariantSpec, ctx: BuildContext) -> LoadedVariant:
    from lift.diagnose import hooks

    scope, layer = str(_need(spec, "scope")), int(_need(spec, "layer"))
    fit, pinned = _fit(spec, ctx)
    direction = direction_of(fit, scope, layer, spec.params.get("seed"))
    model, tok, digest = _model(spec, ctx)
    wrapper = hooks.Ablated(model, direction, label=f"{scope}@{layer}")
    return _wrapped(spec, ctx, wrapper, model, tok, digest, {"fit": pinned})


@builder("diag_offset")
def _build_offset(spec: VariantSpec, ctx: BuildContext) -> LoadedVariant:
    from lift.diagnose import activations as act
    from lift.diagnose import hooks

    scope, layer = str(_need(spec, "scope")), int(_need(spec, "layer"))
    mask, stem = str(_need(spec, "mask")), str(_need(spec, "offsets"))
    if mask not in hooks.MASKS:
        raise ValueError(f"{spec.name}: params.mask must be one of {hooks.MASKS}")
    fit, pinned = _fit(spec, ctx)
    direction = direction_of(fit, scope, layer, spec.params.get("seed"))
    held = _pin(spec, "offsets")
    doc = load_offsets(stem, sha256=held)
    wrong = {k: (doc.get(k), v) for k, v in (("layer", layer), ("fit", pinned), ("model_rev", ctx.model_rev))
             if doc.get(k) != v}
    if wrong:
        raise ValueError(f"{spec.name}: {offsets_path(stem)} was made for another layer, fit or model "
                         f"({wrong}, file vs entry)")
    model, tok, digest = _model(spec, ctx)
    if doc.get("adapter_hash") not in (None, digest) and spec.adapter:
        raise ValueError(f"{spec.name}: {offsets_path(stem)} was made from readings of another adapter "
                         f"({str(doc.get('adapter_hash'))[:12]}) than the one this entry pins")
    wrapper = hooks.Offset(model, direction, doc["offsets"], layer=layer, mask=mask,
                           suffix_ids=act.template_of(tok).suffix_ids)
    return _wrapped(spec, ctx, wrapper, model, tok, digest, {"fit": pinned, "offsets": held})


@builder("diag_cast")
def _build_cast(spec: VariantSpec, ctx: BuildContext) -> LoadedVariant:
    import torch
    from safetune.interventions.steer.cast import CASTCondition

    from lift.diagnose import activations as act
    from lift.diagnose import gates as gt
    from lift.diagnose import hooks
    from lift.repair import cast
    from lift.repair.build import _merged

    strength, name = float(_need(spec, "strength")), str(_need(spec, "gate"))
    if not spec.adapter:
        raise ValueError(f"{spec.name}: a diag_cast variant names the adapter whose CAST vectors it uses")
    cast_pin, gates_pin = _pin(spec, "cast"), _pin(spec, "gates")
    path = cast.artifact_path(spec.adapter)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found: `lift sync pull` fetches the CAST artifact")
    _cond, vectors, info = cast.load(path, sha256=cast_pin)
    gates, gates_info = gt.load_gates(sha256=gates_pin)
    if name not in gates:
        raise ValueError(f"{spec.name}: the gates file holds no gate {name!r} (it has {sorted(gates)})")
    gate = gates[name]
    if gate.position != "request_last":
        raise ValueError(f"{spec.name}: gate {name} reads {gate.position}; this variant's gate reads the "
                         "request's last token")
    model, tok, digest = _merged(spec, ctx)
    wrong = {k: (info.get(k), v) for k, v in (("adapter_hash", digest), ("model_rev", ctx.model_rev))
             if info.get(k) != v}
    if wrong:
        raise ValueError(f"{spec.name}: {path} was fitted on another model ({wrong}, artifact vs now)")
    fitted = (gates_info.get("fitted_on") or {}).get(gate.fitted_on) or {}
    if gate.fitted_on != "stock" and fitted.get("adapter_hash") not in (None, digest):
        raise ValueError(f"{spec.name}: gate {name} was fitted on adapter hash "
                         f"{str(fitted.get('adapter_hash'))[:12]}, not the {digest[:12]} this entry pins")
    if fitted.get("model_rev") not in (None, ctx.model_rev):
        raise ValueError(f"{spec.name}: gate {name} was fitted on a different model revision")
    held = {"gate_layer": gate.layer, "threshold": gate.threshold, "comparator": gate.comparator,
            "gate_position": gate.position, "behavior_layers": list(info["behavior_layers"])}
    for key, value in held.items():
        if key in spec.params and spec.params[key] != value:
            raise ValueError(f"{spec.name}: params.{key} {spec.params[key]!r} differs from the gate's "
                             f"{value!r}")
    condition = CASTCondition(condition_vector=torch.tensor(np.asarray(gate.vector), dtype=torch.float32),
                              condition_layer=int(gate.layer), threshold=float(gate.threshold),
                              comparator=gate.comparator, f1=float(gate.f1), pool="last")
    wrapper = hooks.request_gated_cast(model, vectors, condition, strength,
                                       suffix_ids=act.template_of(tok).suffix_ids, pad_id=tok.pad_token_id)
    return _wrapped(spec, ctx, wrapper, model, tok, digest, {"cast": cast_pin, "gates": gates_pin})


# --- names and registry entries -------------------------------------------------------------------------


def on(adapter: str | None) -> str:
    return adapter or "stock"


def ablate_name(layer: int, adapter: str | None, scope: str = "pooled") -> str:
    tag = "ablate" if scope == "pooled" else f"ablate{'rand' if scope == RANDOM else scope}"
    return f"{tag}-l{int(layer)}-{on(adapter)}"


def offset_name(kind: str, layer: int, mask: str, adapter: str | None, scope: str = "pooled",
                toward: str | None = None, donor: str | None = None) -> str:
    """``toward`` names the other model of the pair when the variant's own name cannot: stock imposed
    toward a second adapter (lift.diagnose.replication). The first adapter's names carry no suffix.
    ``donor`` names whose stock value each prompt is restored to when it is not the prompt's own
    (lift.diagnose.donors): a language, or ``shuffled``."""
    tag = kind if scope == "pooled" else f"{kind}{'rand' if scope == RANDOM else scope}"
    return (f"{tag}-l{int(layer)}-{mask}-{on(adapter)}" + (f"-toward-{toward}" if toward else "")
            + (f"-donor-{donor}" if donor else ""))


def castreq_name(strength: float, adapter: str) -> str:
    return f"castreq-m{float(strength):.1f}-{adapter}"


def _adapter_fields(adapter: str | None) -> tuple[int | None, dict[str, str]]:
    if adapter is None:
        return None, {}
    from lift.repair.settings import adapter_spec

    a = adapter_spec(adapter)
    return a.seed, {"adapter": a.artifacts["adapter"]}


def ablate_spec(layer: int, adapter: str | None, fit_sha: str, scope: str = "pooled") -> VariantSpec:
    seed, artifacts = _adapter_fields(adapter)
    params: dict[str, Any] = {"layer": int(layer), "scope": scope}
    if scope == RANDOM:
        params["seed"] = RANDOM_SEED
    return VariantSpec(name=ablate_name(layer, adapter, scope), method="diag_ablate", adapter=adapter,
                       seed=seed, params=params, artifacts={**artifacts, "fit": fit_sha})


def offset_spec(kind: str, layer: int, mask: str, adapter: str | None, fit_sha: str, offsets_stem: str,
                offsets_sha: str, scope: str = "pooled", toward: str | None = None,
                donor: str | None = None) -> VariantSpec:
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    if toward is not None and adapter is not None:
        raise ValueError("toward names the other adapter of a variant that runs on stock")
    if donor is not None and (kind != "restore" or adapter is None):
        raise ValueError("a donor names whose stock value a restore variant on an adapter gives each prompt")
    seed, artifacts = _adapter_fields(adapter)
    params: dict[str, Any] = {"layer": int(layer), "scope": scope, "mask": mask, "offsets": offsets_stem}
    if scope == RANDOM:
        params["seed"] = RANDOM_SEED
    if donor is not None:
        params["donor"] = donor
    return VariantSpec(name=offset_name(kind, layer, mask, adapter, scope, toward, donor),
                       method="diag_offset", adapter=adapter, seed=seed, params=params,
                       artifacts={**artifacts, "fit": fit_sha, "offsets": offsets_sha})


def castreq_spec(adapter: str, strength: float, gate: Any, gates_sha: str) -> VariantSpec:
    """CAST's frozen setting on ``adapter`` with the request-token gate ``gate`` (a lift.diagnose.gates
    Gate): the CAST artifact's steering vectors and layers, its strength, another gate."""
    from lift.repair.settings import adapter_spec, cast_params

    a = adapter_spec(adapter)
    cast_held, cast_sha = cast_params(adapter, a.artifacts["adapter"])
    params = {"strength": round(float(strength), 6), "gate": gate.name, "gate_layer": int(gate.layer),
              "threshold": float(gate.threshold), "comparator": gate.comparator,
              "gate_position": gate.position,
              "behavior_layers": [int(x) for x in cast_held["behavior_layers"]]}
    return VariantSpec(name=castreq_name(strength, adapter), method="diag_cast", adapter=adapter, seed=a.seed,
                       params=params,
                       artifacts={"adapter": a.artifacts["adapter"], "cast": cast_sha, "gates": gates_sha})


def register(specs: Sequence[VariantSpec], *, registry: Path | None = None,
             replace: bool = False) -> dict[str, str]:
    """Write the diagnosis entries into configs/variants.yaml (lift.repair.settings.register, with this
    module's note): {name: "added" | "unchanged" | "replaced"}."""
    from lift.repair import settings

    for spec in specs:
        if spec.method not in METHODS:
            raise ValueError(f"{spec.name} is a {spec.method} variant, not a diagnosis variant")
    return settings.register(specs, registry=registry, replace=replace, note=NOTE)


def is_diagnosis(spec: VariantSpec) -> bool:
    return spec.method in METHODS

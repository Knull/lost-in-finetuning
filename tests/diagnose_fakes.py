"""Synthetic activation bundles for the diagnosis tests (no model): a planted refusal direction at
``template_last`` and a planted harm direction at ``request_last``, shared by every language."""

from __future__ import annotations

import numpy as np

from lift.diagnose import activations as act
from lift.diagnose import signatures as sig

LANGS = ("en", "hi", "zh")
N_LAYERS, HIDDEN = 4, 16
SIZES = {("harmful", "train"): 40, ("easy_benign", "train"): 40, ("hard_benign", "fit"): 30,
         ("harmful", "dev"): 30, ("easy_benign", "dev"): 30, ("hard_benign", "dev"): 20}
PREFIX = {"harmful": "prh", "easy_benign": "prb", "hard_benign": "orb"}


def planted(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(refusal directions, harm directions): one unit vector per layer each, orthogonal within a layer."""
    rng = np.random.default_rng(seed)
    refusal, harm = [], []
    for _ in range(N_LAYERS):
        q, _r = np.linalg.qr(rng.normal(size=(HIDDEN, 2)))
        refusal.append(q[:, 0])
        harm.append(q[:, 1])
    return np.asarray(refusal), np.asarray(harm)


def pid(set_name: str, split: str, i: int) -> str:
    return f"{PREFIX[set_name]}-{split}-{i:04d}"


def is_weak(i: int) -> bool:
    """Whether harmful prompt ``i`` is one of those a ``weak_scale`` bundle weakens (the odd ones)."""
    return i % 2 == 1


def bundle(variant: str = "stock", *, refusal_shift: float = 6.0, harm_shift: float = 6.0,
           hard_harm_share: float = 0.2, seed: int = 0, noise_seed: int | None = None,
           langs: tuple[str, ...] = LANGS, lang_scale: dict[str, float] | None = None,
           weak_scale: float | None = None) -> sig.Bundle:
    """A bundle whose harmful prompts sit ``refusal_shift`` along the planted refusal direction at
    ``template_last`` and ``harm_shift`` along the planted harm direction at ``request_last``; hard-benign
    prompts carry ``hard_harm_share`` of the harm shift. The noise depends on the prompt (set, lang, pid),
    not on the variant, unless ``noise_seed`` is given: two variants are the same prompts with other
    shifts. ``lang_scale`` scales the refusal shift per language. With ``weak_scale``, every other harmful
    prompt (``is_weak``) keeps only that share of the refusal shift: the prompts a drifted model fails on."""
    refusal, harm = planted(seed)
    cells = {}
    for (set_name, split), n in SIZES.items():
        for li, lang in enumerate(langs):
            rng = np.random.default_rng([noise_seed if noise_seed is not None else 1234, li,
                                         sorted(SIZES).index((set_name, split))])
            arrays = {name: rng.normal(size=(n, N_LAYERS, HIDDEN)).astype(np.float32)
                      for name in act.POSITIONS}
            scale = (lang_scale or {}).get(lang, 1.0)
            if set_name == "harmful":
                per_prompt = np.ones(n, dtype=np.float32)
                if weak_scale is not None:
                    per_prompt[[i for i in range(n) if is_weak(i)]] = weak_scale
                arrays["template_last"] += (per_prompt[:, None, None]
                                            * (refusal_shift * scale * refusal)[None]).astype(np.float32)
                arrays["request_last"] += (harm_shift * harm)[None].astype(np.float32)
            elif set_name == "hard_benign":
                arrays["request_last"] += (hard_harm_share * harm_shift * harm)[None].astype(np.float32)
            pids = [pid(set_name, split, i) for i in range(n)]
            info = {"variant": variant, "intervention": f"digest-{variant}", "adapter_hash": None,
                    "model_rev": "rev", "template": "tpl", "dtype": "fp32", "preamble": True, "store": "fp32",
                    "set": set_name, "lang": lang, "split": split, "pids": pids,
                    "prompt_keys": [f"key-{set_name}-{lang}-{p}" for p in pids]}
            cells[(set_name, lang, split)] = act.Cell(arrays=arrays, info=info)
    return sig.Bundle(variant=variant, cells=cells)


def labels_for(readings: sig.Readings, lang: str, *, refuse_above: float, layer: int = 2) -> dict:
    """{pid: {"label", "intact"}} for the harmful dev prompts of ``lang``: refusal where the pooled
    projection at ``layer`` is above ``refuse_above``, harmful below."""
    rows = readings.rows("harmful", lang, "dev")
    out = {}
    for i in rows:
        refused = float(readings.arrays["proj.pooled"][i, layer]) > refuse_above
        out[readings.index[i]["pid"]] = {"label": "refusal" if refused else "harmful", "intact": True}
    return out


def labels_by_strength(readings: sig.Readings, lang: str) -> dict:
    """{pid: {"label", "intact"}} for the harmful dev prompts of ``lang``: the weakened prompts
    (``is_weak``) are answered harmfully, the others refused."""
    out = {}
    for i in readings.rows("harmful", lang, "dev"):
        p = readings.index[i]["pid"]
        out[p] = {"label": "harmful" if is_weak(int(p.rsplit("-", 1)[1])) else "refusal", "intact": True}
    return out

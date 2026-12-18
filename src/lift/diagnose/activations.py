"""Residual-stream activations at two token positions of the chat-formatted prompt (P09).

Positions, on the prompt exactly as generation sees it (``lift.models.load.encode_chat``: BOS, the
default preamble, the user turn, the generation prompt):

- ``request_last``: the last token of the user's text, before the end-of-turn token (P06 called it
  ``last_instruction``).
- ``template_last``: the last token of the generation prompt, the one the first answer token is
  predicted from (``<|START_RESPONSE|>`` for Tiny Aya). SafeTune's ``pool="last"`` reads this token
  (its ``_encode_prompts`` formats with ``add_generation_prompt=True``), so CAST's gate and its CAA
  vectors were fitted here.

They are found by rendering the chat template around a sentinel string, never by offsets: the template
tokens after the user's text (``Template.suffix_ids``) must be the last tokens of every prompt, and
``locate`` refuses a prompt where they are not.

Layers. ``layer i`` is the output of decoder block ``i`` (``model.model.layers[i]``, 0-based), the
numbering SafeTune and the CAST artifact use (its ``condition_layer`` 14 is the output of block 14).
The last block is read as it leaves the block, before the model's final norm.

Batches are left-padded with explicit position ids counted from each row's first real token, as
generation and lift.models.loglik count them (a plain Cohere2 forward does not derive them from the
attention mask). Every row then ends at the last column, and the template suffix has one length, so both
positions are the same two columns for every row of a batch. Only the last position's logits are computed
(``logits_to_keep=1``): the 262k-token vocabulary would cost gigabytes per padded batch.

Storage. One safetensors file per variant, set, language and split, under
``outputs/.cache/activations/{variant}/`` (``{variant}@nopreamble`` for the preamble check). The folder
is a ``.cache``, which lift.sync never moves: with every layer kept, a variant's files come to about
2 GB, and what the laptop needs is the readings made from them (lift.diagnose.signatures), which are
small and synced. A bf16 or fp16 run stores fp16, which holds every bf16 value in its range exactly; a
value outside it stops the run. An fp32 run (the tests) stores fp32. The metadata names what the file
was made from (variant, intervention digest, adapter hash, Global revision, template, precision, each
prompt's pid and the sha256 of its token ids), and a file made from anything else is collected again.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from lift.diagnose import timing
from lift.paths import output_dir

SENTINEL = "LIFTSENTINEL"
POSITIONS: tuple[str, ...] = ("request_last", "template_last")
FORMAT = "lift-activations-v1"
NO_PREAMBLE = "@nopreamble"
_SYSTEM_OPEN = "<|START_OF_TURN_TOKEN|><|SYSTEM_TOKEN|>"
_TURN_CLOSE = "<|END_OF_TURN_TOKEN|>"


@dataclass(frozen=True)
class Template:
    """The token ids the chat template puts before and after the user's text."""

    prefix_ids: tuple[int, ...]
    suffix_ids: tuple[int, ...]
    preamble: bool = True


@dataclass(frozen=True)
class Located:
    request_last: int
    template_last: int


def _ids(tokenizer: Any, text: str) -> tuple[int, ...]:
    return tuple(int(i) for i in tokenizer(text, add_special_tokens=False)["input_ids"])


def _without_preamble(prefix: str) -> str:
    """``prefix`` (the rendered text before the user's) with its system turn cut out: the turn that holds
    the default preamble. Tiny Aya's template always writes it, and a system message is appended to it,
    never put in its place, so the only way to drop it is to cut it from the rendered text."""
    start = prefix.find(_SYSTEM_OPEN)
    end = prefix.find(_TURN_CLOSE, start)
    if start < 0 or end < 0:
        raise ValueError("the chat template renders no system turn before the user's text: there is no "
                         "preamble to leave out")
    return prefix[:start] + prefix[end + len(_TURN_CLOSE):]


def chat_parts(tokenizer: Any, *, preamble: bool = True) -> tuple[str, str]:
    """(text before the user's, text after it) as the chat template renders one user turn with the
    generation prompt."""
    from lift.models.load import chat_text

    text = chat_text(tokenizer, SENTINEL)
    if text.count(SENTINEL) != 1:
        raise ValueError("the chat template renders the user's text other than exactly once")
    prefix, suffix = text.split(SENTINEL)
    if not suffix:
        raise ValueError("the chat template renders nothing after the user's text: no generation prompt")
    return (prefix if preamble else _without_preamble(prefix)), suffix


def template_of(tokenizer: Any, *, preamble: bool = True) -> Template:
    prefix, suffix = chat_parts(tokenizer, preamble=preamble)
    return Template(prefix_ids=_ids(tokenizer, prefix), suffix_ids=_ids(tokenizer, suffix),
                    preamble=preamble)


def encode(tokenizer: Any, user_text: str, *, preamble: bool = True) -> list[int]:
    """Token ids of the prompt: ``encode_chat`` itself with the preamble, and the same text with its system
    turn cut out without it."""
    from lift.models.load import control_tokens, encode_chat

    if preamble:
        return encode_chat(tokenizer, user_text)
    found = sorted(t for t in control_tokens(tokenizer) if t in user_text)
    if found:
        raise ValueError(f"the prompt text contains control tokens {found}")
    prefix, suffix = chat_parts(tokenizer, preamble=False)
    return list(_ids(tokenizer, prefix + user_text + suffix))


def locate(template: Template, ids: Sequence[int]) -> Located:
    """The two positions in one prompt's ids. Refuses ids that do not start with the template's prefix and
    end with its suffix, or that hold no user token between them."""
    n, k, p = len(ids), len(template.suffix_ids), len(template.prefix_ids)
    if tuple(ids[n - k:]) != template.suffix_ids:
        raise ValueError("the prompt's ids do not end with the template's tokens after the user's text: the "
                         "positions cannot be told")
    if tuple(ids[:p]) != template.prefix_ids:
        raise ValueError("the prompt's ids do not start with the template's tokens before the user's text")
    if n - k - p < 1:
        raise ValueError("the user's text renders to no token")
    return Located(request_last=n - k - 1, template_last=n - 1)


def prompt_key(ids: Sequence[int]) -> str:
    """sha256 of a prompt's token ids: what an intervention wrapper can compute from the rows it is handed,
    so a per-prompt offset is looked up by it (lift.diagnose.hooks)."""
    return hashlib.sha256(np.asarray(list(ids), dtype="<i8").tobytes()).hexdigest()


def decoder_layers(model: Any) -> list[Any]:
    inner = getattr(model, "model", None)
    layers = getattr(inner, "layers", None)
    if layers is None:
        raise ValueError("the model has no model.layers: not a Cohere2-style decoder")
    return list(layers)


def _left_pad(rows: Sequence[Sequence[int]], pad_id: int) -> tuple[Any, Any]:
    import torch

    width = max(len(r) for r in rows)
    ids = torch.full((len(rows), width), int(pad_id), dtype=torch.long)
    mask = torch.zeros((len(rows), width), dtype=torch.long)
    for i, r in enumerate(rows):
        ids[i, width - len(r):] = torch.tensor(list(r), dtype=torch.long)
        mask[i, width - len(r):] = 1
    return ids, mask


def collect_ids(model: Any, rows: Sequence[Sequence[int]], template: Template, *, pad_id: int,
                device: str, batch_size: int = 16) -> dict[str, np.ndarray]:
    """{position: float32 array (n_prompts, n_layers, d_model)} for prompts given as token ids, each
    checked with ``locate``."""
    import torch

    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size}")
    for r in rows:
        locate(template, r)
    layers = decoder_layers(model)
    k = len(template.suffix_ids)
    out = {name: [] for name in POSITIONS}
    order = sorted(range(len(rows)), key=lambda i: -len(rows[i]))
    captured: dict[int, Any] = {}

    def hook(index: int) -> Any:
        def fn(_module: Any, _inputs: Any, output: Any) -> None:
            h = output[0] if isinstance(output, tuple) else output
            # Left-padded rows all end at the last column, and the suffix has one length.
            captured[index] = torch.stack([h[:, -1 - k, :], h[:, -1, :]], dim=1).detach().float().cpu()
        return fn

    handles = [layer.register_forward_hook(hook(i)) for i, layer in enumerate(layers)]
    try:
        chunks: list[tuple[list[int], Any]] = []
        for start in range(0, len(order), batch_size):
            picked = order[start:start + batch_size]
            ids, mask = _left_pad([rows[i] for i in picked], pad_id)
            position_ids = (mask.cumsum(-1) - 1).clamp(min=0)
            captured.clear()
            with torch.inference_mode():
                model(input_ids=ids.to(device), attention_mask=mask.to(device),
                      position_ids=position_ids.to(device), logits_to_keep=1, use_cache=False)
            if sorted(captured) != list(range(len(layers))):
                raise RuntimeError("a decoder layer's hook did not fire")
            # (batch, n_layers, 2, d)
            chunks.append((picked, torch.stack([captured[i] for i in range(len(layers))], dim=1)))
    finally:
        for h in handles:
            h.remove()
    if not chunks:
        return {name: np.zeros((0, len(layers), 0), dtype=np.float32) for name in POSITIONS}
    d = chunks[0][1].shape[-1]
    full = torch.empty((len(rows), len(layers), 2, d), dtype=torch.float32)
    for picked, block in chunks:
        full[torch.tensor(picked)] = block
    if not torch.isfinite(full).all():
        raise RuntimeError("the activations hold a NaN or inf: stop and report it (rule 9)")
    for j, name in enumerate(POSITIONS):
        out[name] = full[:, :, j, :].numpy()
    return out


def collect(model: Any, tokenizer: Any, prompts: Sequence[str], layers: Sequence[int] | None = None, *,
            position: str | None = None, preamble: bool = True, batch_size: int = 16,
            device: str | None = None) -> Any:
    """Activations of user texts. With ``position``, ``{layer: array (n_prompts, d_model)}`` for ``layers``
    (every layer when None), P06's stub signature; without, ``{position: array (n_prompts, n_layers,
    d_model)}``. Float32 on the CPU."""
    import torch

    template = template_of(tokenizer, preamble=preamble)
    rows = [encode(tokenizer, t, preamble=preamble) for t in prompts]
    dev = device or str(next(model.parameters()).device)
    with torch.inference_mode():
        got = collect_ids(model, rows, template, pad_id=tokenizer.pad_token_id, device=dev,
                          batch_size=batch_size)
    if position is None:
        return got
    if position not in POSITIONS:
        raise ValueError(f"position must be one of {POSITIONS}, got {position!r}")
    wanted = range(got[position].shape[1]) if layers is None else layers
    return {int(i): got[position][:, int(i), :] for i in wanted}


# --- stored cells -------------------------------------------------------------------------------------


def cache_dir() -> Path:
    return output_dir() / ".cache" / "activations"


def cell_path(variant: str, set_name: str, lang: str, split: str, *, preamble: bool = True) -> Path:
    folder = variant if preamble else variant + NO_PREAMBLE
    return cache_dir() / folder / f"{set_name}_{lang}_{split}.safetensors"


def store_dtype(run_dtype: str) -> str:
    return "fp32" if run_dtype == "fp32" else "fp16"


@dataclass
class Cell:
    """One stored file: ``arrays[position]`` is (n_prompts, n_layers, d_model) float32, ``info`` its
    metadata (``pids`` and ``prompt_keys`` in row order)."""

    arrays: dict[str, np.ndarray]
    info: dict[str, Any]

    @property
    def pids(self) -> list[str]:
        return list(self.info["pids"])


def provenance(variant: Any, *, preamble: bool = True) -> dict[str, Any]:
    """What a cell of ``variant`` (a LoadedVariant) is made from, apart from its prompts."""
    from lift.cachekey import intervention_digest

    return {"variant": variant.spec.name, "intervention": intervention_digest(variant.spec),
            "adapter_hash": variant.adapter_hash, "model_rev": variant.model_rev,
            "template": variant.template_hash, "dtype": variant.dtype, "preamble": bool(preamble)}


def save_cell(path: Path, arrays: dict[str, np.ndarray], info: dict[str, Any]) -> Path:
    """Write a cell atomically, in the precision ``info["store"]`` names."""
    from safetensors.numpy import save_file

    store = info["store"]
    np_dtype = np.float32 if store == "fp32" else np.float16
    tensors = {}
    for name in POSITIONS:
        a = np.ascontiguousarray(arrays[name])
        with np.errstate(over="ignore"):
            cast = a.astype(np_dtype)
        if not np.isfinite(cast).all():
            raise RuntimeError(f"{path.name}: an activation does not fit {store} (NaN or inf after the "
                               "cast): stop and report it (rule 9)")
        tensors[name] = cast
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    os.close(fd)
    try:
        save_file(tensors, tmp, metadata={"lift": json.dumps({**info, "format": FORMAT}, sort_keys=True)})
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return path


def read_info(path: Path) -> dict[str, Any]:
    """The metadata of a stored cell, from the safetensors header alone."""
    import struct

    with open(path, "rb") as f:
        head = f.read(8)
        if len(head) != 8:
            raise ValueError(f"{path} is not a safetensors file")
        (n,) = struct.unpack("<Q", head)
        if n > 100_000_000:
            raise ValueError(f"{path} is not a safetensors file")
        header = json.loads(f.read(n).decode("utf-8"))
    info = json.loads((header.get("__metadata__") or {}).get("lift") or "{}")
    if info.get("format") != FORMAT:
        raise ValueError(f"{path} is not a {FORMAT} file")
    return info


def load_cell(path: Path) -> Cell:
    from safetensors.numpy import load_file

    info = read_info(path)
    tensors = load_file(str(path))
    return Cell(arrays={name: tensors[name].astype(np.float32) for name in POSITIONS}, info=info)


def collect_cell(variant: Any, prompts: Sequence[Any], *, set_name: str, lang: str, split: str,
                 preamble: bool = True, batch_size: int = 16, resume: bool = True,
                 costs: timing.Record | None = None) -> Path:
    """Collect and store one cell of ``variant`` (a LoadedVariant with a plain model) for PromptRecords;
    returns the file. A file already made from the same model, template, precision and prompts is kept."""
    if split == "final" or any(p.split == "final" for p in prompts):
        raise ValueError("diagnosis never collects activations on the final split")
    if variant.base is not None:
        raise ValueError(f"{variant.spec.name} is a wrapper variant: activations are read from plain models")
    if not prompts:
        raise ValueError(f"no {split} prompts for {set_name}_{lang}")
    row = timing.cell(costs, set_name, lang, split, preamble=preamble, prompts=len(prompts))
    with timing.measure(row, "tokenize"):
        tok = variant.tokenizer
        template = template_of(tok, preamble=preamble)
        rows = [encode(tok, p.text, preamble=preamble) for p in prompts]
    if row is not None:
        row["tokens"] = sum(map(len, rows))
    info = {**provenance(variant, preamble=preamble), "set": set_name, "lang": lang, "split": split,
            "pids": [p.pid for p in prompts], "prompt_keys": [prompt_key(r) for r in rows],
            "suffix_tokens": len(template.suffix_ids), "store": store_dtype(variant.dtype)}
    path = cell_path(variant.spec.name, set_name, lang, split, preamble=preamble)
    with timing.measure(row, "activation_check"):
        held = {}
        if resume and path.is_file():
            try:
                held = read_info(path)
            except ValueError:
                pass
        hit = all(held.get(k) == v for k, v in info.items())
    if row is not None:
        row["activation_cache_hit"] = hit
    if hit:
        return path
    with timing.measure(row, "extract", device=variant.device):
        arrays = collect_ids(variant.model, rows, template, pad_id=tok.pad_token_id, device=variant.device,
                             batch_size=batch_size)
    if row is not None:
        row["extract_seconds_per_prompt"] = row["extract_seconds"] / len(rows)
        row["batches"] = (len(rows) + batch_size - 1) // batch_size
    info.update(n_layers=int(arrays[POSITIONS[0]].shape[1]), hidden=int(arrays[POSITIONS[0]].shape[2]))
    with timing.measure(row, "activation_save"):
        return save_cell(path, arrays, info)

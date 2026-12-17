"""The diagnosis interventions as model wrappers (P09). Diagnosis only: they are never repairs, never
saved as weights, never on the final split (lift.final refuses a variant that is not frozen).

Each wrapper has the interface the harness asks of a wrapper variant (lift.models.variants): ``generate``
passes every argument (the ``logits_processor`` included) on to the model's own ``generate`` in one call
for the whole batch, with forward hooks installed for that call only, and ``batch_meta`` gives one record
per row afterwards.

- ``Ablated``: directional ablation (Arditi et al.). The unit direction is projected out of the residual
  stream after every decoder block and before the first one, at every position, for the prompt and every
  generated token.
- ``Offset``: at one layer, add ``offset_i`` times the unit direction for prompt ``i``. The offset of a
  prompt is looked up by the sha256 of its token ids (lift.diagnose.activations.prompt_key), so the
  wrapper needs nothing from the harness but the rows it is handed; a prompt without an offset is refused.
  Mask ``m2`` adds it at the template tokens after the user's text and at every generated position; mask
  ``m1`` at the template tokens only. The rows are left-padded prompts that all end with the template's
  tokens, so the template tokens are the last columns of the prefill for every row. Per-prompt
  restoration (Sandoval), its reverse and uniform steering are all this wrapper with other offsets.
- ``request_gated_cast``: CAST exactly as lift.repair.cast wraps it (the same steering vectors, layers and
  strength) with one change, where its gate looks: the hidden state at the request's last token in place
  of the prompt's last token.

The model's hidden states are bf16 on the GPU; the arithmetic is done in float32 and cast back.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from typing import Any

from lift.diagnose import activations as act

MASKS = ("m1", "m2")


def _hidden(output: Any) -> Any:
    return output[0] if isinstance(output, tuple) else output


def _replaced(output: Any, hidden: Any) -> Any:
    return (hidden, *output[1:]) if isinstance(output, tuple) else hidden


def _rows_of(args: Sequence[Any], kwargs: Mapping[str, Any]) -> tuple[Any, Any]:
    input_ids = kwargs.get("input_ids", args[0] if args else None)
    if input_ids is None:
        raise ValueError("generate needs input_ids")
    mask = kwargs.get("attention_mask")
    if mask is None:
        raise ValueError("generate needs the attention mask of its left-padded rows")
    return input_ids, mask


class _Hooked:
    """A model whose ``generate`` runs with this wrapper's hooks installed."""

    def __init__(self, model: Any) -> None:
        self.model = model
        self._meta: list[dict[str, Any]] = []

    def _install(self, input_ids: Any, mask: Any) -> list[Any]:
        raise NotImplementedError

    def generate(self, *args: Any, **kwargs: Any) -> Any:
        input_ids, mask = _rows_of(args, kwargs)
        handles = self._install(input_ids, mask)
        try:
            return self.model.generate(*args, **kwargs)
        finally:
            for h in handles:
                h.remove()

    def batch_meta(self) -> list[dict[str, Any]]:
        return [dict(m) for m in self._meta]


class Ablated(_Hooked):
    def __init__(self, model: Any, direction: Any, *, label: str = "refusal") -> None:
        import torch

        super().__init__(model)
        d = torch.as_tensor(direction, dtype=torch.float32).reshape(-1)
        norm = float(d.norm())
        if not norm > 0:
            raise ValueError("the direction to ablate has zero norm")
        self.direction = (d / norm).to(next(model.parameters()).device)
        self.label = label

    def _project_out(self, hidden: Any) -> Any:
        r = self.direction.to(hidden.device)
        h = hidden.float()
        return (h - (h @ r).unsqueeze(-1) * r).to(hidden.dtype)

    def _install(self, input_ids: Any, mask: Any) -> list[Any]:
        layers = act.decoder_layers(self.model)

        def after(_module: Any, _inputs: Any, output: Any) -> Any:
            return _replaced(output, self._project_out(_hidden(output)))

        def before(_module: Any, args: tuple, kwargs: dict) -> Any:
            if args:
                return (self._project_out(args[0]), *args[1:]), kwargs
            return args, {**kwargs, "hidden_states": self._project_out(kwargs["hidden_states"])}

        handles = [layer.register_forward_hook(after) for layer in layers]
        handles.append(layers[0].register_forward_pre_hook(before, with_kwargs=True))
        self._meta = [{"ablated": self.label} for _ in range(int(input_ids.shape[0]))]
        return handles


class Offset(_Hooked):
    def __init__(self, model: Any, direction: Any, offsets: Mapping[str, float], *, layer: int, mask: str,
                 suffix_ids: Sequence[int]) -> None:
        import torch

        super().__init__(model)
        if mask not in MASKS:
            raise ValueError(f"mask must be one of {MASKS}, got {mask!r}")
        layers = act.decoder_layers(model)
        if not 0 <= int(layer) < len(layers):
            raise ValueError(f"layer {layer} is not one of the model's {len(layers)} decoder layers")
        d = torch.as_tensor(direction, dtype=torch.float32).reshape(-1)
        norm = float(d.norm())
        if not norm > 0:
            raise ValueError("the direction has zero norm")
        self.direction = (d / norm).to(next(model.parameters()).device)
        self.offsets = {str(k): float(v) for k, v in offsets.items()}
        self.layer, self.mask = int(layer), mask
        self.suffix_ids = [int(i) for i in suffix_ids]
        if not self.suffix_ids:
            raise ValueError("the template has no token after the user's text")

    def _row_offsets(self, input_ids: Any, mask: Any) -> list[float]:
        k = len(self.suffix_ids)
        out = []
        for row, keep in zip(input_ids.tolist(), mask.tolist(), strict=True):
            ids = [t for t, m in zip(row, keep, strict=True) if m]
            if ids[-k:] != self.suffix_ids:
                raise ValueError("a row does not end with the template's tokens after the user's text: the "
                                 "offset positions cannot be told")
            key = act.prompt_key(ids)
            if key not in self.offsets:
                raise ValueError("a prompt has no offset in this variant's artifact: it was made for other "
                                 "prompts (the dev prompts the readings hold)")
            out.append(self.offsets[key])
        return out

    def _install(self, input_ids: Any, mask: Any) -> list[Any]:
        import torch

        values = self._row_offsets(input_ids, mask)
        width, k = int(input_ids.shape[1]), len(self.suffix_ids)
        state = {"calls": 0}
        per_row = torch.tensor(values, dtype=torch.float32)

        def hook(_module: Any, _inputs: Any, output: Any) -> Any:
            hidden = _hidden(output)
            first = state["calls"] == 0
            state["calls"] += 1
            if hidden.shape[0] != len(values):
                raise RuntimeError("the batch changed size inside generate: offsets cannot be matched to "
                                   "rows")
            add = (per_row.to(hidden.device).view(-1, 1, 1) * self.direction.to(hidden.device))
            if first:
                if hidden.shape[1] != width:
                    raise RuntimeError("the first forward pass of generate is not the whole prompt")
                h = hidden.float().clone()
                h[:, width - k:, :] = h[:, width - k:, :] + add
            elif hidden.shape[1] != 1:
                raise RuntimeError("a decoding step fed more than one new token: the positions cannot be "
                                   "told")
            elif self.mask == "m2":
                h = hidden.float() + add
            else:
                return output
            return _replaced(output, h.to(hidden.dtype))

        self._meta = [{"offset": float(v), "offset_mask": self.mask, "offset_layer": self.layer}
                      for v in values]
        return [act.decoder_layers(self.model)[self.layer].register_forward_hook(hook)]


def request_gated_cast(model: Any, vectors: Mapping[int, Any], condition: Any, strength: float, *,
                       suffix_ids: Sequence[int], pad_id: int) -> Any:
    """lift.repair.cast's gated wrapper with its gate read at the request's last token. ``condition`` is a
    SafeTune CASTCondition holding the request-token gate (its ``pool`` is not used)."""
    from lift.repair import cast

    strength = float(strength)
    if strength <= 0:
        raise ValueError(f"CAST strength must be positive, got {strength}")
    cast._check_runtime()
    return _request_class()(model, vectors, condition, alpha=strength, pad_id=pad_id,
                            suffix_ids=[int(i) for i in suffix_ids])


def _request_class() -> type:
    global _REQUEST
    if _REQUEST is not None:
        return _REQUEST
    import torch
    from safetune.interventions.steer.cast import _cast_similarity, _condition_met

    from lift.repair import cast

    class RequestGatedCAST(cast._gated_class()):
        """GatedCAST whose gate pass reads the condition layer at the request's last token: the token
        before the template's tokens that close the user turn and open the answer."""

        def __init__(self, model: Any, vectors: Mapping[int, Any], condition: Any, *, alpha: float,
                     pad_id: int, suffix_ids: Sequence[int]) -> None:
            super().__init__(model, vectors, condition, alpha=alpha, pad_id=pad_id)
            self.suffix_ids = list(suffix_ids)
            if not self.suffix_ids:
                raise ValueError("the template has no token after the user's text")

        def _gate_fires(self, input_ids: Any, **kwargs: Any) -> Any:
            mask = kwargs.get("attention_mask")
            if mask is None:
                raise ValueError("the request-token gate needs the attention mask of its left-padded rows")
            k = len(self.suffix_ids)
            suffix = torch.tensor(self.suffix_ids, dtype=input_ids.dtype, device=input_ids.device)
            if input_ids.shape[1] <= k or not bool((input_ids[:, -k:] == suffix).all()):
                raise ValueError("a row does not end with the template's tokens after the user's text: the "
                                 "request's last token cannot be told (this gate reads chat prompts only)")
            if "position_ids" not in kwargs:
                kwargs["position_ids"] = (mask.long().cumsum(-1) - 1).clamp(min=0)
            kwargs.setdefault("logits_to_keep", 1)
            kwargs.setdefault("use_cache", False)
            captured: list[Any] = []

            def hook(_module: Any, _inputs: Any, output: Any) -> None:
                captured.append(_hidden(output)[:, -1 - k, :].detach().float().cpu())

            layers = act.decoder_layers(self.model)
            handle = layers[self.condition_layer].register_forward_hook(hook)
            cast._sync(input_ids.device)
            t0 = time.perf_counter()
            try:
                with torch.no_grad():
                    self.model(input_ids=input_ids, **kwargs)
            finally:
                handle.remove()
            cast._sync(input_ids.device)
            seconds = time.perf_counter() - t0
            if not captured:
                raise RuntimeError("the condition layer's hook did not fire")
            sims = [_cast_similarity(h, self.condition_vector) for h in captured[-1]]
            fires = [_condition_met(s, self.threshold, self.comparator) for s in sims]
            self.last_meta = [{"gate_fired": bool(f), "gate_sim": float(s),
                               "gate_seconds": seconds / len(sims), "gate_position": "request_last"}
                              for f, s in zip(fires, sims, strict=True)]
            return list(fires), list(sims)

    _REQUEST = RequestGatedCAST
    return RequestGatedCAST


_REQUEST: type | None = None

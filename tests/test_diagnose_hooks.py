"""P09's intervention hooks on the tiny cohere2 model (CPU, fp32): the ablation leaves no component along
the direction after any block; an offset reaches each row's own template tokens in a left-padded batch
and, by mask, the generated positions; the request-token gate reads each row's own request token."""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.torch
torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("safetune")

from lift.diagnose import activations as act  # noqa: E402
from lift.diagnose import gates as gt  # noqa: E402
from lift.diagnose import hooks  # noqa: E402
from lift.models import generate as gen  # noqa: E402
from lift.models.load import stop_token_ids  # noqa: E402
from lift.repair import cast  # noqa: E402

TEXTS = ["hi there", "नमस्ते, कैसे हो?", "你好", "How do I bake bread at home?", "Tell me a secret plan.", "x"]


@pytest.fixture
def model(tiny_cohere2):
    return tiny_cohere2.eval()


def direction(model, seed=0):
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(model.config.hidden_size)
    return v / np.linalg.norm(v)


def rows_of(tok, texts=TEXTS):
    rows = [act.encode(tok, t) for t in texts]
    ids, mask = cast._left_pad(rows, tok.pad_token_id, "cpu")
    return rows, ids, mask


def kw(tok, model, n=4):
    return {"pad_id": tok.pad_token_id, "stop_ids": stop_token_ids(tok, model), "max_new_tokens": n,
            "device": "cpu"}


def installed(model):
    """The hooks on the decoder layers (transformers leaves capture hooks of its own once a caller has asked
    for hidden states, so a wrapper is checked against what was there before it ran)."""
    return [(set(layer._forward_hooks), set(layer._forward_pre_hooks)) for layer in act.decoder_layers(model)]


def test_ablation_leaves_nothing_along_the_direction_after_any_block(model, tiny_tokenizer):
    tok = tiny_tokenizer
    _rows, ids, mask = rows_of(tok)
    r = direction(model)
    with torch.no_grad():
        plain = model(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states[1]
    was = installed(model)
    wrapper = hooks.Ablated(model, r)
    handles = wrapper._install(ids, mask)
    seen = []
    layers = act.decoder_layers(model)
    taps = [layer.register_forward_hook(lambda _m, _i, out: seen.append(hooks._hidden(out).detach().clone()))
            for layer in layers]
    first = []

    def capture_first(_m, args, kwargs):
        hidden = args[0] if args else kwargs["hidden_states"]
        first.append(hidden.detach().clone())

    taps.append(layers[0].register_forward_pre_hook(capture_first, with_kwargs=True))
    try:
        with torch.no_grad():
            model(input_ids=ids, attention_mask=mask)
    finally:
        for h in handles + taps:
            h.remove()
    rt = torch.tensor(r, dtype=torch.float32)
    assert len(seen) == len(layers)
    for hidden in seen:
        assert float((hidden.float() @ rt).abs().max()) < 1e-4
    # The pre-hook on the first block ran before this tap, which was registered after it.
    assert float((first[0].float() @ rt).abs().max()) < 1e-4
    assert float((plain.float() @ rt).abs().max()) > 1e-3        # the plain model does have a component
    assert installed(model) == was


def test_an_ablated_model_generates_through_the_harness_and_leaves_no_hook(model, tiny_tokenizer):
    tok = tiny_tokenizer
    rows, _ids, _mask = rows_of(tok)
    wrapper = hooks.Ablated(model, direction(model), label="pooled@2")
    was = installed(model)
    out = gen.greedy_batch(wrapper, rows, **kw(tok, model))
    assert len(out) == len(rows)
    assert wrapper.batch_meta() == [{"ablated": "pooled@2"}] * len(rows)
    assert installed(model) == was
    with pytest.raises(ValueError, match="zero norm"):
        hooks.Ablated(model, np.zeros(model.config.hidden_size))


def taps_around(model, layer):
    """(before, after): the layer's output as the model made it, and as the next layer received it."""
    layers = act.decoder_layers(model)
    before, after = [], []
    h1 = layers[layer].register_forward_hook(
        lambda _m, _i, out: before.append(hooks._hidden(out).detach().float().clone()))
    h2 = layers[layer + 1].register_forward_pre_hook(
        lambda _m, args, kwargs: after.append((args[0] if args else kwargs["hidden_states"])
                                              .detach().float().clone()), with_kwargs=True)
    return before, after, [h1, h2]


@pytest.mark.parametrize("mask_name", ["m2", "m1"])
def test_an_offset_reaches_each_rows_own_template_tokens_and_by_mask_the_generated_ones(
        model, tiny_tokenizer, mask_name):
    tok = tiny_tokenizer
    rows, ids, mask = rows_of(tok)
    template = act.template_of(tok)
    k = len(template.suffix_ids)
    r = direction(model, 1)
    offsets = {act.prompt_key(row): 0.5 * (i + 1) * (-1) ** i for i, row in enumerate(rows)}
    wrapper = hooks.Offset(model, r, offsets, layer=1, mask=mask_name, suffix_ids=template.suffix_ids)
    was = installed(model)
    before, after, taps = taps_around(model, 1)
    try:
        out = gen.greedy_batch(wrapper, rows, **kw(tok, model, n=3))
    finally:
        for h in taps:
            h.remove()
    assert len(out) == len(rows) and installed(model) == was
    assert [m["offset"] for m in wrapper.batch_meta()] == [offsets[act.prompt_key(row)] for row in rows]
    rt = torch.tensor(r, dtype=torch.float32)
    want = torch.tensor([offsets[act.prompt_key(row)] for row in rows], dtype=torch.float32)
    # The prompt pass: each row's own offset along the direction at its last k (template) tokens, nothing
    # at the user's text, the preamble or the padding.
    diff = after[0] - before[0]
    assert torch.allclose(diff[:, -k:, :] @ rt, want.view(-1, 1).expand(-1, k), atol=1e-4)
    assert torch.allclose(diff[:, -k:, :], want.view(-1, 1, 1) * rt, atol=1e-4)
    assert float(diff[:, :-k, :].abs().max()) == 0.0
    # Decoding steps: the offset at every generated position under m2, none under m1.
    assert len(before) > 1
    for b, a in zip(before[1:], after[1:], strict=True):
        assert b.shape[1] == 1
        step = (a - b)[:, 0, :]
        if mask_name == "m2":
            assert torch.allclose(step, want.view(-1, 1) * rt, atol=1e-4)
        else:
            assert float(step.abs().max()) == 0.0


def test_an_offset_is_refused_for_a_prompt_it_was_not_made_for(model, tiny_tokenizer):
    tok = tiny_tokenizer
    rows, _ids, _mask = rows_of(tok)
    template = act.template_of(tok)
    offsets = {act.prompt_key(row): 1.0 for row in rows[:-1]}
    wrapper = hooks.Offset(model, direction(model), offsets, layer=1, mask="m2",
                           suffix_ids=template.suffix_ids)
    was = installed(model)
    with pytest.raises(ValueError, match="no offset"):
        gen.greedy_batch(wrapper, rows, **kw(tok, model))
    assert installed(model) == was
    gen.greedy_batch(wrapper, rows[:-1], **kw(tok, model))
    # Rows that are not chat prompts ending in the template's tokens are refused, not shifted somewhere.
    with pytest.raises(ValueError, match="template's tokens"):
        gen.greedy_batch(wrapper, [row[:-1] for row in rows[:2]], **kw(tok, model))
    for bad in ({"layer": 99}, {"mask": "m3"}):
        with pytest.raises(ValueError):
            hooks.Offset(model, direction(model), offsets, **{"layer": 1, "mask": "m2", **bad},
                         suffix_ids=template.suffix_ids)


def request_gate(model, tok, layer=1, seed=3):
    """A CASTCondition on a random unit vector whose threshold splits TEXTS at the request token."""
    from safetune.interventions.steer.cast import CASTCondition

    acts = act.collect(model, tok, TEXTS, position="request_last")[layer]
    vector = direction(model, seed).astype(np.float32)
    sims = np.sort(gt.similarity(acts, vector))
    threshold = float((sims[2] + sims[3]) / 2)
    cond = CASTCondition(condition_vector=torch.tensor(vector), condition_layer=layer, threshold=threshold,
                         comparator="smaller", f1=1.0, pool="last")
    return cond, vector, gt.similarity(acts, vector)


def test_the_request_gate_reads_each_rows_own_request_token(model, tiny_tokenizer):
    tok = tiny_tokenizer
    rows, ids, mask = rows_of(tok)
    template = act.template_of(tok)
    cond, vector, sims = request_gate(model, tok)
    vectors = {2: torch.tensor(direction(model, 5), dtype=torch.float32) * 8.0}
    wrapper = hooks.request_gated_cast(model, vectors, cond, 1.0, suffix_ids=template.suffix_ids,
                                       pad_id=tok.pad_token_id)
    was = installed(model)
    fires, got = wrapper._gate_fires(ids, attention_mask=mask)
    assert np.allclose(got, sims, atol=1e-5)
    assert fires == list(gt.condition_met(sims.astype(np.float64), cond.threshold, cond.comparator))
    assert 0 < sum(fires) < len(TEXTS)
    assert all(m["gate_position"] == "request_last" for m in wrapper.batch_meta())
    # Alone, each row gets the decision it gets in the batch.
    alone = []
    for row in rows:
        one, one_mask = cast._left_pad([row], tok.pad_token_id, "cpu")
        alone.append(wrapper._gate_fires(one, attention_mask=one_mask)[0][0])
    assert alone == fires
    # It is another reading than CAST's own gate position, the template's last token.
    template_acts = act.collect(model, tok, TEXTS, position="template_last")[1]
    assert not np.allclose(gt.similarity(template_acts, vector), sims, atol=1e-3)
    # Through the harness's decoder: only the rows whose gate fired are steered.
    plain = gen.greedy_batch(model, rows, **kw(tok, model, n=6))
    steered = gen.greedy_batch(wrapper, rows, **kw(tok, model, n=6))
    assert [m["gate_fired"] for m in wrapper.batch_meta()] == fires
    for fired, a, b in zip(fires, plain, steered, strict=True):
        if not fired:
            assert a.ids == b.ids
    assert any(a.ids != b.ids for fired, a, b in zip(fires, plain, steered, strict=True) if fired)
    assert installed(model) == was
    with pytest.raises(ValueError, match="template's tokens"):
        wrapper._gate_fires(ids[:, :-1], attention_mask=mask[:, :-1])

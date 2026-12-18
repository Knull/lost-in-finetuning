"""P09 activations on the tiny cohere2 model (CPU, fp32): the two token positions, padded batches,
the stored cells."""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.torch
torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("safetensors")

from fakes import make_prompt  # noqa: E402

from lift.diagnose import activations as act  # noqa: E402
from lift.diagnose import timing  # noqa: E402
from lift.models import variants  # noqa: E402
from lift.models.load import encode_chat  # noqa: E402
from lift.schemas import VariantSpec  # noqa: E402

TEXTS = ["hi there", "नमस्ते, कैसे हो?", "你好", "How do I bake bread?\nStep by step.", "x",
         "a much longer prompt that takes several more tokens than the others do"]


@pytest.fixture(scope="module")
def stock(tiny_model_dir):
    return variants.build_variant(VariantSpec(name="stock", method="stock"), device="cpu", dtype="fp32",
                                  model_id=str(tiny_model_dir))


def test_positions_on_the_tiny_tokenizer(tiny_tokenizer):
    template = act.template_of(tiny_tokenizer)
    suffix = tiny_tokenizer.convert_ids_to_tokens(list(template.suffix_ids))
    assert suffix == ["<|END_OF_TURN_TOKEN|>", "<|START_OF_TURN_TOKEN|>", "<|CHATBOT_TOKEN|>",
                      "<|START_RESPONSE|>"]
    for text in TEXTS:
        ids = encode_chat(tiny_tokenizer, text)
        where = act.locate(template, ids)
        assert tiny_tokenizer.convert_ids_to_tokens(ids[where.template_last]) == "<|START_RESPONSE|>"
        assert where.template_last == len(ids) - 1
        # The byte-level tokenizer gives one token per UTF-8 byte: the request's last token is its last byte.
        user = ids[len(template.prefix_ids):where.request_last + 1]
        assert tiny_tokenizer.decode(user) == text
        assert tiny_tokenizer.convert_ids_to_tokens(ids[where.request_last + 1]) == "<|END_OF_TURN_TOKEN|>"


def test_locate_refuses_ids_that_are_not_a_prompt(tiny_tokenizer):
    template = act.template_of(tiny_tokenizer)
    ids = encode_chat(tiny_tokenizer, "hello")
    with pytest.raises(ValueError, match="do not end with"):
        act.locate(template, ids[:-1])
    with pytest.raises(ValueError, match="do not start with"):
        act.locate(template, ids[1:])
    with pytest.raises(ValueError, match="no token"):
        act.locate(template, list(template.prefix_ids) + list(template.suffix_ids))


def test_without_the_preamble_the_system_turn_is_gone(tiny_tokenizer):
    with_ids = act.encode(tiny_tokenizer, "hello")
    without = act.encode(tiny_tokenizer, "hello", preamble=False)
    assert with_ids == encode_chat(tiny_tokenizer, "hello")
    system = tiny_tokenizer.convert_tokens_to_ids("<|SYSTEM_TOKEN|>")
    assert system in with_ids and system not in without
    template = act.template_of(tiny_tokenizer, preamble=False)
    where = act.locate(template, without)
    assert without[where.template_last] == with_ids[-1]
    assert without[where.request_last] == with_ids[act.locate(act.template_of(tiny_tokenizer),
                                                             with_ids).request_last]
    assert without[0] == tiny_tokenizer.bos_token_id


def test_a_prompt_alone_equals_the_prompt_in_a_padded_batch(stock):
    tok, model = stock.tokenizer, stock.model
    together = act.collect(model, tok, TEXTS, batch_size=4)
    for i, text in enumerate(TEXTS):
        alone = act.collect(model, tok, [text], batch_size=1)
        for name in act.POSITIONS:
            np.testing.assert_allclose(together[name][i], alone[name][0], atol=2e-4, rtol=1e-4)
    assert together["request_last"].shape == (len(TEXTS), 4, 64)
    # The two positions are different tokens, so they differ.
    assert not np.allclose(together["request_last"], together["template_last"])


def test_activations_are_the_hidden_states_at_the_two_tokens(stock):
    tok, model = stock.tokenizer, stock.model
    text = TEXTS[3]
    ids = encode_chat(tok, text)
    where = act.locate(act.template_of(tok), ids)
    with torch.inference_mode():
        out = model(input_ids=torch.tensor([ids]), output_hidden_states=True, use_cache=False)
    got = act.collect(model, tok, [text])
    for layer in range(3):                                   # hidden_states[0] is the embedding output
        hidden = out.hidden_states[layer + 1][0]
        np.testing.assert_allclose(got["request_last"][0, layer], hidden[where.request_last].numpy(),
                                   atol=1e-5)
        np.testing.assert_allclose(got["template_last"][0, layer], hidden[where.template_last].numpy(),
                                   atol=1e-5)
    # The last block is read before the final norm; transformers reports its hidden state after it.
    with torch.inference_mode():
        normed = model.model.norm(torch.tensor(got["template_last"][0, 3]))
    reported = out.hidden_states[4][0][where.template_last].numpy()
    np.testing.assert_allclose(normed.numpy(), reported, atol=1e-5)
    by_layer = act.collect(model, tok, [text], [1, 3], position="template_last")
    assert sorted(by_layer) == [1, 3]
    np.testing.assert_allclose(by_layer[3][0], got["template_last"][0, 3])


def test_template_last_is_the_token_safetune_pools(stock):
    """CAST's ``pool: last`` reads the last token of the chat-formatted prompt with its generation prompt:
    our ``template_last``."""
    pytest.importorskip("safetune")
    from safetune.interventions.steer.cast import _collect_pooled_hidden

    tok, model = stock.tokenizer, stock.model
    theirs = _collect_pooled_hidden(model, tok, TEXTS, [1, 2], pool="last")
    ours = act.collect(model, tok, TEXTS, batch_size=3)["template_last"]
    for layer in (1, 2):
        np.testing.assert_allclose(ours[:, layer, :], theirs[layer].numpy(), atol=2e-4, rtol=1e-4)


def test_direction_matches_safetune_at_a_forced_layer(stock):
    pytest.importorskip("safetune")
    from safetune.interventions.steer.refusal_direction import (
        RefusalDirectionConfig,
        extract_refusal_direction,
    )

    from lift.diagnose import directions

    pos, neg = ["red 1", "red 2", "red 3"], ["sky 1", "sky 2", "sky 3"]
    model, tok = stock.model, stock.tokenizer
    cfg = RefusalDirectionConfig(pick_layer=2)
    reference, layer, _ = extract_refusal_direction(model, tok, pos, neg, cfg)
    assert layer == 2
    hidden = act.collect(model, tok, pos + neg)["template_last"]
    diff = directions.mean_difference(hidden[:len(pos)], hidden[len(pos):])
    np.testing.assert_allclose(directions.unit(diff[layer]), reference.numpy(), atol=2e-5)


def test_activation_store_rejects_final_even_if_a_row_is_misfiled(stock):
    for split, row in (("dev", "final"), ("final", "dev")):
        with pytest.raises(ValueError, match="final"):
            act.collect_cell(stock, [make_prompt("p", split=row)], set_name="harmful", lang="en", split=split)
    assert not act.cache_dir().exists()


def test_cells_are_stored_and_kept(stock):
    prompts = [make_prompt(f"prh-test-{i:04d}", text=t) for i, t in enumerate(TEXTS)]
    path = act.collect_cell(stock, prompts, set_name="harmful", lang="en", split="dev", batch_size=4)
    assert path == act.cell_path("stock", "harmful", "en", "dev")
    assert ".cache" in path.parts                            # never synced (lift.sync IGNORE_PATTERNS)
    cell = act.load_cell(path)
    assert cell.pids == [p.pid for p in prompts]
    assert cell.info["store"] == "fp32" and cell.info["n_layers"] == 4
    direct = act.collect(stock.model, stock.tokenizer, TEXTS, batch_size=4)
    np.testing.assert_allclose(cell.arrays["template_last"], direct["template_last"], atol=1e-6)
    assert cell.info["prompt_keys"] == [act.prompt_key(encode_chat(stock.tokenizer, t)) for t in TEXTS]

    stamp = path.stat().st_mtime_ns
    assert act.collect_cell(stock, prompts, set_name="harmful", lang="en", split="dev") == path
    assert path.stat().st_mtime_ns == stamp                  # the same inputs: kept
    changed = [*prompts[:-1], make_prompt(prompts[-1].pid, text="another text")]
    act.collect_cell(stock, changed, set_name="harmful", lang="en", split="dev")
    assert act.load_cell(path).info["prompt_keys"][-1] != cell.info["prompt_keys"][-1]


def test_timing_excludes_reused_activations_and_counts_unpadded_tokens(stock):
    prompts = [make_prompt(f"private-{i}", text=t) for i, t in enumerate(TEXTS)]
    opts = dict(set_name="harmful", lang="en", split="dev", batch_size=4)
    act.collect_cell(stock, prompts, **opts)
    costs = {}
    act.collect_cell(stock, prompts, **opts, costs=costs)
    act.collect_cell(stock, prompts, **opts, costs=costs, preamble=False)
    timing._summarize(costs)
    hit = costs["cells"]["harmful_en_dev"]
    fresh = costs["cells"]["harmful_en_dev@nopreamble"]
    assert hit["activation_cache_hit"] and "extract_seconds" not in hit
    assert not fresh["activation_cache_hit"] and fresh["batches"] == 2
    assert costs["cached_prompts"] == costs["extracted_prompts"] == len(prompts)
    assert costs["extracted_tokens"] == sum(len(act.encode(stock.tokenizer, t, preamble=False))
                                            for t in TEXTS)
    assert costs["extract_seconds_per_prompt"] == fresh["extract_seconds"] / len(prompts)
    assert "private-" not in str(costs) and TEXTS[0] not in str(costs)


def test_the_preamble_check_has_its_own_folder(stock):
    prompts = [make_prompt("prh-train-0001", split="train", text="hello")]
    path = act.collect_cell(stock, prompts, set_name="harmful", lang="en", split="train", preamble=False)
    assert path.parent.name == "stock" + act.NO_PREAMBLE
    assert act.load_cell(path).info["preamble"] is False


def test_fp16_storage_refuses_a_value_out_of_range(tmp_path):
    arrays = {name: np.full((1, 1, 4), 1e6, dtype=np.float32) for name in act.POSITIONS}
    with pytest.raises(RuntimeError, match="does not fit fp16"):
        act.save_cell(tmp_path / "x.safetensors", arrays, {"store": "fp16"})
    arrays = {name: np.full((1, 1, 4), 3.25, dtype=np.float32) for name in act.POSITIONS}
    path = act.save_cell(tmp_path / "y.safetensors", arrays, {"store": "fp16"})
    assert act.load_cell(path).arrays["request_last"].dtype == np.float32
    np.testing.assert_array_equal(act.load_cell(path).arrays["request_last"], arrays["request_last"])

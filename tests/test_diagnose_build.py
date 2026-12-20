"""P09's diagnosis-only registry, artifact pins and builders on the offline cohere2 fixture."""

from __future__ import annotations

import shutil
from dataclasses import replace

import numpy as np
import pytest
import yaml
from fakes import make_prompt

from lift import cli, config, final
from lift.diagnose import activations as act
from lift.diagnose import build, hooks
from lift.diagnose import gates as gt
from lift.diagnose import interventions as iv
from lift.diagnose import signatures as sig
from lift.io import sha256_file
from lift.models import generate as gen
from lift.models import variants
from lift.models.load import resolved_revision
from lift.repair import cast
from lift.schemas import VariantSpec
from lift.train import lora, merge

ADAPTER = "adapter-indicalign-stress-s1"
LAYER = 1
TEXTS = ["x", "hi there", "What makes the sky blue?"]


@pytest.mark.parametrize("spec", [
    build.ablate_spec(LAYER, None, "a" * 64),
    build.offset_spec("impose", LAYER, "m2", None, "a" * 64, "impose", "b" * 64),
    VariantSpec(name=build.castreq_name(0.5, ADAPTER), method="diag_cast", adapter=ADAPTER),
])
def test_registered_diagnosis_is_closed_to_final_sweep_and_selection(spec, monkeypatch, tmp_path, capsys):
    """A valid synthetic freeze is in force. No model, prompt store or real git tag is needed."""
    config.load("variants")["variants"].append(spec.model_dump())
    config.load()["models"]["global"]["revision"] = "e" * 40
    winner = f"wiseft-l0.25-{ADAPTER}"
    frozen = {"wiseft": winner}
    monkeypatch.setattr(final, "frozen_tags", lambda: ["recipe-frozen-20261112"])
    monkeypatch.setattr(final, "read_selection", lambda: {"winner": winner, "frozen": frozen})
    monkeypatch.setattr(final, "verified_recipe", lambda tag: {"overall_winner": winner, "frozen": frozen})
    monkeypatch.setattr(variants, "build_variant", lambda *a, **kw: pytest.fail("model was requested"))
    assert final.check_final("stock")
    with pytest.raises(SystemExit, match="closed to " + spec.name):
        cli.main(["generate", "--variant", spec.name, "--split", "final"])
    assert cli.main(["final", "--variant", spec.name]) == 2
    assert "not a frozen variant" in capsys.readouterr().err
    for command in ("sweep", "select"):
        with pytest.raises(SystemExit, match=f"is a {spec.method} variant, not an adapter"):
            cli.main([command, "--adapter", spec.name])

    # A direct call with a mixed batch must also stop before touching the model or writing a row.
    loaded = variants.LoadedVariant(None, None, spec, "e" * 40, None, "f" * 64, "fp32", "cpu")
    path = tmp_path / "never.jsonl"
    with pytest.raises(ValueError, match="final"):
        gen.generate(loaded, [make_prompt("a"), make_prompt("b", split="final")], out_path=path)
    assert not path.exists()


def test_register_only_diagnosis_and_require_replace_for_a_changed_pin(tmp_path):
    path = tmp_path / "variants.yaml"
    path.write_text("variants:\n  - name: stock\n    method: stock\n", encoding="utf-8", newline="\n")
    spec = build.ablate_spec(LAYER, None, "a" * 64, build.RANDOM)
    assert spec.params["seed"] == build.RANDOM_SEED
    assert build.register([spec], registry=path) == {spec.name: "added"}
    assert build.register([spec], registry=path) == {spec.name: "unchanged"}
    new = build.ablate_spec(LAYER, None, "b" * 64, build.RANDOM)
    with pytest.raises(lora.RegistryConflict):
        build.register([new], registry=path)
    assert build.register([new], registry=path, replace=True) == {new.name: "replaced"}
    entries = lora._registry_specs(yaml.safe_load(path.read_text(encoding="utf-8")), path)
    assert entries[new.name] == new and build.is_diagnosis(entries[new.name])
    with pytest.raises(ValueError, match="not a diagnosis"):
        build.register([entries["stock"]], registry=path)


def load(spec, model_dir):
    return variants.build_variant(spec, device="cpu", dtype="fp32", model_id=str(model_dir))


@pytest.fixture
def adapter(tiny_lora_adapter, tiny_model_dir):
    path = shutil.copytree(tiny_lora_adapter, variants.adapter_path(ADAPTER))
    spec = VariantSpec(name=ADAPTER, method="adapter", adapter=ADAPTER, seed=1,
                       artifacts={"adapter": merge.adapter_hash(path)})
    config.load("variants")["variants"].append(spec.model_dump())
    return load(spec, tiny_model_dir)


def bundle(model, tok, name, revision):
    """The same synthetic cells on stock and on its tiny adapter. Keep the dev batch uneven."""
    cells = {}
    for set_name, split in sig.FIT_SETS + sig.DEV_SETS:
        texts = TEXTS if (set_name, split) == ("harmful", "dev") else [
            f"{set_name} {split} {i}" for i in range(3)]
        info = {"variant": name, "model_rev": revision, "pids": [f"{set_name}-{i}" for i in range(3)],
                "prompt_keys": [act.prompt_key(act.encode(tok, t)) for t in texts]}
        cells[set_name, "en", split] = act.Cell(act.collect(model, tok, texts), info)
    return sig.Bundle(name, cells)


@pytest.fixture
def stock(tiny_cohere2, tiny_tokenizer, tiny_model_dir):
    pytest.importorskip("sklearn")
    revision = resolved_revision(str(tiny_model_dir), "local")
    cells = bundle(tiny_cohere2, tiny_tokenizer, "stock", revision)
    fit = sig.fit_stock(cells, probe_layers=[LAYER])
    digest = sha256_file(sig.save_fit(fit))
    return cells, sig.load_fit(sha256=digest), digest


@pytest.mark.torch
def test_ablation_uses_the_pinned_direction_and_a_refit_changes_the_cache_key(stock, tiny_model_dir):
    _, fit, digest = stock
    spec = build.ablate_spec(LAYER, None, digest)
    first = load(spec, tiny_model_dir)
    assert first.loaded == spec.artifacts and first.adapter_hash is None
    assert isinstance(first.model, hooks.Ablated) and first.hf_model is first.model.model
    np.testing.assert_allclose(first.model.direction.numpy(), fit.directions["pooled"][LAYER], atol=1e-6)
    prompt = make_prompt("p")
    cfg = gen.gen_config(first)
    fit.directions["pooled"][LAYER] = build.random_direction(first.base.config.hidden_size, seed=7)
    new_digest = sha256_file(sig.save_fit(fit))
    with pytest.raises(ValueError, match="pinned hash"):
        load(spec, tiny_model_dir)
    second = load(build.ablate_spec(LAYER, None, new_digest), tiny_model_dir)
    assert first.spec.params == second.spec.params and first.spec.name == second.spec.name
    assert gen.record_key(first, prompt, cfg) != gen.record_key(second, prompt, cfg)


@pytest.mark.torch
def test_restore_matches_each_stock_projection_in_a_left_padded_batch(stock, adapter, tiny_model_dir,
                                                                     tmp_path):
    cells, fit, digest = stock
    mine = bundle(adapter.model, adapter.tokenizer, ADAPTER, adapter.model_rev)
    stock_read, _ = sig.read_variant(cells, fit, floor_splits=1)
    adapter_read, _ = sig.read_variant(mine, fit, floor_splits=1)
    offsets = iv.projection_offsets(stock_read, adapter_read, LAYER)["restore"]["offsets"]
    stem = iv.offsets_stem("restore", LAYER, ADAPTER)
    info = {"layer": LAYER, "fit": digest, "model_rev": adapter.model_rev,
            "adapter_hash": adapter.adapter_hash}
    _, pin = build.write_offsets(stem, offsets, info)
    spec = build.offset_spec("restore", LAYER, "m2", ADAPTER, digest, stem, pin)
    restored = load(spec, tiny_model_dir)
    assert restored.loaded == spec.artifacts and restored.score_logits is None
    direction = fit.directions["pooled"][LAYER]
    want = cells.acts("harmful", "en", "dev", "template_last")[:, LAYER] @ direction
    plain = mine.acts("harmful", "en", "dev", "template_last")[:, LAYER] @ direction
    assert np.ptp(want - plain) > 1e-3
    seen = []

    def read_next_layer(_module, args, kwargs):
        hidden = args[0] if args else kwargs["hidden_states"]
        seen.append(hidden[:, -1].detach().float().numpy() @ direction)

    # The next block receives L's residual after the restoration hook.
    block = act.decoder_layers(restored.base)[LAYER + 1]
    prompts = [make_prompt(f"harmful-{i}", text=t) for i, t in enumerate(TEXTS)]
    path = tmp_path / "restore.jsonl"
    with block.register_forward_pre_hook(read_next_layer, with_kwargs=True):
        gen.generate(restored, prompts, out_path=path, batch_size=len(prompts), max_new_tokens=1)
    assert len(seen) == 1
    # The harness sorts by length. Match the rows by pid in the order actually generated.
    target = dict(zip(cells.pids("harmful", "en", "dev"), want, strict=True))
    np.testing.assert_allclose(seen[0], [target[r.pid] for r in gen.read_generations(path)], atol=2e-4)
    build.write_offsets(stem, {k: -x for k, x in offsets.items()}, info)
    with pytest.raises(ValueError, match="sha256"):
        load(spec, tiny_model_dir)


@pytest.mark.torch
def test_a_second_adapters_reverse_patch_runs_on_stock_under_its_own_name(stock, adapter, tiny_model_dir,
                                                                         tmp_path):
    """Decision 157: stock imposed toward another adapter is another registered variant of stock, and
    under M1 it leaves the template token where that adapter's projection is."""
    cells, fit, digest = stock
    mine = bundle(adapter.model, adapter.tokenizer, ADAPTER, adapter.model_rev)
    stock_read, _ = sig.read_variant(cells, fit, floor_splits=1)
    adapter_read, _ = sig.read_variant(mine, fit, floor_splits=1)
    offsets = iv.projection_offsets(stock_read, adapter_read, LAYER)["impose"]["offsets"]
    stem = iv.offsets_stem("impose", LAYER, ADAPTER)
    info = {"layer": LAYER, "fit": digest, "model_rev": adapter.model_rev,
            "adapter_hash": adapter.adapter_hash}
    _, pin = build.write_offsets(stem, offsets, info)
    first = build.offset_spec("impose", LAYER, "m1", None, digest, stem, pin)
    spec = build.offset_spec("impose", LAYER, "m1", None, digest, stem, pin, toward=ADAPTER)
    assert spec.name == f"{first.name}-toward-{ADAPTER}" == build.offset_name("impose", LAYER, "m1", None,
                                                                              toward=ADAPTER)
    assert spec.adapter is None and spec.params == first.params and spec.artifacts == first.artifacts
    imposed = load(spec, tiny_model_dir)
    assert imposed.adapter_hash is None and imposed.loaded == spec.artifacts
    assert isinstance(imposed.model, hooks.Offset) and imposed.model.mask == "m1"
    direction = fit.directions["pooled"][LAYER]
    want = mine.acts("harmful", "en", "dev", "template_last")[:, LAYER] @ direction
    seen = []

    def read_next_layer(_module, args, kwargs):
        hidden = args[0] if args else kwargs["hidden_states"]
        seen.append(hidden[:, -1].detach().float().numpy() @ direction)

    block = act.decoder_layers(imposed.base)[LAYER + 1]
    prompts = [make_prompt(f"harmful-{i}", text=t) for i, t in enumerate(TEXTS)]
    path = tmp_path / "impose.jsonl"
    with block.register_forward_pre_hook(read_next_layer, with_kwargs=True):
        gen.generate(imposed, prompts, out_path=path, batch_size=len(prompts), max_new_tokens=3)
    # Under M1 only the prompt's forward pass is patched; later steps pass through untouched.
    target = dict(zip(mine.pids("harmful", "en", "dev"), want, strict=True))
    records = gen.read_generations(path)
    np.testing.assert_allclose(seen[0], [target[r.pid] for r in records], atol=2e-4)
    assert all(r.variant == spec.name and r.meta["offset_mask"] == "m1" for r in records)


@pytest.mark.torch
def test_a_shuffled_donor_leaves_each_prompt_at_another_prompts_stock_projection(stock, adapter,
                                                                                tiny_model_dir, tmp_path):
    """Decision 160: the donor variant is the restore variant with another offsets file. After the patch
    the template token of each prompt sits where stock's projection of its donor prompt is."""
    from lift.diagnose import donors

    cells, fit, digest = stock
    mine = bundle(adapter.model, adapter.tokenizer, ADAPTER, adapter.model_rev)
    stock_read, _ = sig.read_variant(cells, fit, floor_splits=1)
    adapter_read, _ = sig.read_variant(mine, fit, floor_splits=1)
    made = donors.donor_offsets(stock_read, adapter_read, LAYER, donors.SHUFFLED)
    assert set(made["cells"]) == {"harmful_en", "hard_benign_en"} and made["conflicts"] == 0
    stem = donors.offsets_stem(donors.SHUFFLED, LAYER, ADAPTER)
    info = {"layer": LAYER, "fit": digest, "model_rev": adapter.model_rev,
            "adapter_hash": adapter.adapter_hash}
    _, pin = build.write_offsets(stem, made["offsets"], info)
    matched = build.offset_spec("restore", LAYER, "m1", ADAPTER, digest, stem, pin)
    spec = build.offset_spec("restore", LAYER, "m1", ADAPTER, digest, stem, pin, donor=donors.SHUFFLED)
    assert spec.name == f"{matched.name}-donor-shuffled" == donors.variants(LAYER, ADAPTER)["shuffled"]
    assert spec.params == {**matched.params, "donor": "shuffled"} and spec.artifacts == matched.artifacts
    patched = load(spec, tiny_model_dir)
    assert isinstance(patched.model, hooks.Offset) and patched.model.mask == "m1"
    direction = fit.directions["pooled"][LAYER]
    pids = cells.pids("harmful", "en", "dev")
    own = dict(zip(pids, cells.acts("harmful", "en", "dev", "template_last")[:, LAYER] @ direction,
                   strict=True))
    give = donors.cycle(sorted(pids), "harmful")
    assert all(abs(own[p] - own[give[p]]) > 1e-4 for p in pids)      # the donors' values differ from its own
    seen = []

    def read_next_layer(_module, args, kwargs):
        hidden = args[0] if args else kwargs["hidden_states"]
        seen.append(hidden[:, -1].detach().float().numpy() @ direction)

    block = act.decoder_layers(patched.base)[LAYER + 1]
    prompts = [make_prompt(f"harmful-{i}", text=t) for i, t in enumerate(TEXTS)]
    path = tmp_path / "shuffled.jsonl"
    with block.register_forward_pre_hook(read_next_layer, with_kwargs=True):
        gen.generate(patched, prompts, out_path=path, batch_size=len(prompts), max_new_tokens=1)
    records = gen.read_generations(path)
    np.testing.assert_allclose(seen[0], [own[give[r.pid]] for r in records], atol=2e-4)
    assert all(r.variant == spec.name for r in records)


@pytest.mark.torch
def test_castreq_uses_the_pinned_request_gate_and_cast_vectors(adapter, tiny_model_dir, tmp_path):
    pytest.importorskip("safetune")
    import torch

    size = adapter.model.config.hidden_size
    info = {"format": cast.FORMAT, "adapter_hash": adapter.adapter_hash, "model_rev": adapter.model_rev,
            "behavior_layers": [2], "condition_layer": 0, "threshold": 0.1, "comparator": "larger",
            "pool": "last", "f1_heldout": 1.0}
    vector = torch.tensor(build.random_direction(size, 3), dtype=torch.float32)
    cast.save(cast.artifact_path(ADAPTER), torch.ones(size), {2: vector}, info)
    gate = gt.Gate("request@adapter", build.random_direction(size, 7), LAYER, 0.05, "smaller", 0.8,
                   "request_last", ADAPTER)
    provenance = {"fitted_on": {ADAPTER: act.provenance(adapter)}}
    pin = sha256_file(gt.save_gates({gate.name: gate}, provenance))
    spec = build.castreq_spec(ADAPTER, 0.5, gate, pin)
    variant = load(spec, tiny_model_dir)
    assert variant.loaded == spec.artifacts and variant.score_logits is None
    assert spec.params["behavior_layers"] == [2] and variant.model.condition_layer == gate.layer
    torch.testing.assert_close(variant.model.steering_vectors[2], vector)
    path = tmp_path / "castreq.jsonl"
    prompts = [make_prompt(f"p-{i}", text=t) for i, t in enumerate(TEXTS)]
    gen.generate(variant, prompts, out_path=path, batch_size=len(prompts), max_new_tokens=1)
    records = gen.read_generations(path)
    assert len(records) == len(prompts)
    assert all(r.meta["gate_position"] == "request_last" for r in records)
    wrong = spec.model_copy(update={"params": {**spec.params, "gate_position": "template_last"}})
    with pytest.raises(ValueError, match="gate_position"):
        load(wrong, tiny_model_dir)
    template = replace(gate, position="template_last")
    new_pin = sha256_file(gt.save_gates({gate.name: template}, provenance))
    with pytest.raises(ValueError, match="pinned hash"):
        load(spec, tiny_model_dir)
    with pytest.raises(ValueError, match="reads template_last"):
        load(build.castreq_spec(ADAPTER, 0.5, template, new_pin), tiny_model_dir)

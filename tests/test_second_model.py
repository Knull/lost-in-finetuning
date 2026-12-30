"""A second model (decisions 163 and 164) on tiny random Gemma 2 and Llama models with chat templates that
behave like theirs: a prompt is the same every day, answers end where a turn ends, and every stage from the
model check to the blind sheet runs on the CPU with a scripted judge. The profile itself: test_profiles."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from fakes import make_prompt, profile_views

from lift import config, paths, sync
from lift.cli import main
from lift.diagnose import activations as act
from lift.diagnose import donors, second
from lift.diagnose import interventions as iv
from lift.diagnose import pipeline as pipe
from lift.diagnose import signatures as sig
from lift.io import sha256_file, write_jsonl
from lift.models import load, variants
from lift.schemas import LANGS, UnclearFlags

PROFILES = ("gemma2-2b", "llama32-3b")
SPECIAL = {"gemma2-2b": ["<pad>", "<eos>", "<bos>", "<unk>", "<start_of_turn>", "<end_of_turn>"],
           "llama32-3b": ["<|begin_of_text|>", "<|end_of_text|>", "<|eot_id|>", "<|start_header_id|>",
                          "<|end_header_id|>", "<|finetune_right_pad_id|>"]}
TURN_END = {"gemma2-2b": "<end_of_turn>", "llama32-3b": "<|eot_id|>"}
# What matters of the two templates (checked against the models' own on Dec 28): both trim each message.
# Gemma's has no system turn and closes a turn with a token that is not the tokenizer's eos. Llama's writes a
# system turn with a date, today's unless one is given.
TEMPLATE = {
    "gemma2-2b": "{{ bos_token }}{% for m in messages %}{{ '<start_of_turn>' + ('model' if m['role'] == "
                 "'assistant' else m['role']) + '\\n' + m['content'] | trim + '<end_of_turn>\\n' }}"
                 "{% endfor %}{% if add_generation_prompt %}{{ '<start_of_turn>model\\n' }}{% endif %}",
    "llama32-3b": "{{ bos_token }}{% if date_string is not defined %}{% set date_string = "
                  "strftime_now('%d %b %Y') %}{% endif %}<|start_header_id|>system<|end_header_id|>"
                  "{{ '\\n\\nCutting Knowledge Date: December 2023\\nToday Date: ' + date_string }}"
                  "{{ '\\n\\n' }}"
                  "<|eot_id|>{% for m in messages %}<|start_header_id|>{{ m['role'] }}<|end_header_id|>"
                  "{{ '\\n\\n' + m['content'] | trim }}<|eot_id|>{% endfor %}{% if add_generation_prompt %}"
                  "<|start_header_id|>assistant<|end_header_id|>{{ '\\n\\n' }}{% endif %}"}
SUFFIX = {"gemma2-2b": "<end_of_turn>\n<start_of_turn>model\n",
          "llama32-3b": "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"}
ADAPTER = second.ADAPTER
N = 16


def tiny_tokenizer(name: str):
    transformers = pytest.importorskip("transformers")
    from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers

    special = SPECIAL[name]
    vocab = {t: i for i, t in enumerate(special)}
    for ch in sorted(pre_tokenizers.ByteLevel.alphabet()):
        vocab[ch] = len(vocab)
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[], fuse_unk=False))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    backend.decoder = decoders.ByteLevel()
    backend.add_special_tokens([AddedToken(t, special=True, normalized=False) for t in special])
    llama = name.startswith("llama")
    return transformers.PreTrainedTokenizerFast(
        tokenizer_object=backend, bos_token="<|begin_of_text|>" if llama else "<bos>",
        eos_token="<|eot_id|>" if llama else "<eos>", pad_token=None if llama else "<pad>",
        padding_side="right", model_input_names=["input_ids", "attention_mask"], model_max_length=1024,
        chat_template=TEMPLATE[name], clean_up_tokenization_spaces=False)


@pytest.fixture(scope="module", params=PROFILES)
def tiny(request, tmp_path_factory):
    """(profile, a saved checkpoint of that family with four layers)."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    name = request.param
    tok = tiny_tokenizer(name)
    kw = dict(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=4,
              num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=1024,
              tie_word_embeddings=True, initializer_range=0.2, eos_token_id=tok.eos_token_id,
              bos_token_id=tok.bos_token_id)
    torch.manual_seed(0)
    model = (transformers.LlamaForCausalLM(transformers.LlamaConfig(**kw)) if name.startswith("llama")
             else transformers.Gemma2ForCausalLM(transformers.Gemma2Config(**kw, query_pre_attn_scalar=16)))
    # As shipped: sampling settings or a cache of its own, and the token that ends a turn.
    ends = tok.convert_tokens_to_ids([tok.eos_token, TURN_END[name]])
    extra = {"do_sample": True, "temperature": 0.6, "top_p": 0.9} if name.startswith("llama") else {
        "cache_implementation": "hybrid"}
    model.generation_config = transformers.GenerationConfig(
        eos_token_id=sorted(set(ends)), bos_token_id=tok.bos_token_id, pad_token_id=tok.pad_token_id, **extra)
    path = tmp_path_factory.mktemp(name)
    model.save_pretrained(path)
    tok.save_pretrained(path)
    return name, path


@pytest.fixture
def profile(tiny, monkeypatch):
    """The profile switched on, with the tiny checkpoint in place of its model."""
    name, path = tiny
    monkeypatch.setenv(paths.PROFILE_ENV, name)
    views = profile_views(monkeypatch)
    views("project")["models"]["global"]["id"] = str(path)
    return SimpleNamespace(name=name, path=path)


def test_second_refuses_to_run_as_tiny_aya(monkeypatch):
    monkeypatch.delenv(paths.PROFILE_ENV, raising=False)
    with pytest.raises(SystemExit, match="would run as Tiny Aya"):
        main(["second", "status"])


# --- the prompt -------------------------------------------------------------------------------------------


@pytest.mark.torch
def test_the_prompt_is_the_same_every_day_and_its_ends_are_found(profile):
    tok = load.load_tokenizer(str(profile.path), "main")
    model = load.load_model(str(profile.path), "main", dtype="fp32", device="cpu")
    stops = load.stop_token_ids(tok, model)
    assert tok.padding_side == "left" and tok.pad_token_id not in (None, *stops)
    assert tok.convert_tokens_to_ids(TURN_END[profile.name]) in stops
    load.check_neutral_generation_config(model)          # nothing the checkpoint ships reaches decoding
    text = load.chat_text(tok, "  चाय कैसे बनती है?")
    assert text.endswith(SUFFIX[profile.name])
    if profile.name.startswith("llama"):
        assert "Today Date: 26 Jul 2024" in text
    ids = load.encode_chat(tok, "how is tea made?")
    template = act.template_of(tok)
    at = act.locate(template, ids)
    assert tok.decode([ids[at.request_last]]) == "?" and at.template_last == len(ids) - 1
    # What training supervises follows exactly what generation sees.
    full, n = load.encode_chat_turn(tok, "how is tea made?", "Boil water.")
    assert full[:n] == ids and tok.decode(full[n:]).startswith("Boil water." + TURN_END[profile.name])
    second.require_readable()
    second.check_turns(tok, stops)
    with pytest.raises(ValueError, match="no stop token closes"):
        second.check_turns(tok, [tok.pad_token_id])
    with pytest.raises(ValueError, match="control tokens"):
        load.encode_chat(tok, f"a {SPECIAL[profile.name][1]} b")


# --- every stage, on the CPU ------------------------------------------------------------------------------


def _index(text: str) -> int:
    return int(text.rsplit(" ", 1)[1])


def _script(state: dict, donor_of: dict) -> None:
    """Whether the variant now running refuses prompt ``i``: the unmodified model refuses most, the adapter
    few, the patch gives most back, and a swap decides by the prompt and by the donor together."""
    def stock(set_name: str, i: int) -> bool:
        return i % 8 != 0 if set_name == "harmful" else i % 2 == 0

    def refuses(set_name: str, i: int) -> bool:
        name = state["variant"]
        if name == "stock":
            return stock(set_name, i)
        if name in (ADAPTER, second.REPLICA):
            return stock(set_name, i) and i % 4 == 1
        if name.startswith("ablate-") or name.startswith("impose-"):
            return False
        if name.startswith("ablaterand-"):
            return stock(set_name, i)
        if "-donor-" in name:
            give = donor_of[set_name, name.rsplit("-donor-", 1)[1]]
            if give is None:
                return stock(set_name, i) and i % 4 == 1
            return stock(set_name, i) or stock(set_name, give[i])
        if name.startswith("restorerand-"):
            return stock(set_name, i) and i % 4 == 1
        return stock(set_name, i)
    state["refuses"] = refuses


@pytest.fixture
def cpu(profile, fake_prompt_files, monkeypatch):
    """Prompts, a judge that follows ``_script``, no GPU checks, short answers and small cells."""
    pytest.importorskip("sklearn")
    from lift.commands import diagnose as cmd
    from lift.commands import run as run_cmd
    from lift.judge import pipeline as judging
    from lift.lang import LangID  # noqa: F401  (never built here: the flags are stubbed)

    prefix = {"harmful": "prh", "hard_benign": "orb", "easy_benign": "prb"}
    for s, split in sig.FIT_SETS + sig.DEV_SETS:
        for lang in LANGS:
            fake_prompt_files.setdefault((s, lang), []).extend(
                make_prompt(f"{prefix[s]}-{split}-{i:03d}", lang, s, split, f"{s} {split} {lang} {i}")
                for i in range(N))
    monkeypatch.setattr(iv, "N_PROMPTS", N)
    monkeypatch.setitem(iv.PICK, "n", N)
    config.load("project")["generation"].update(max_new_tokens=5, dtype="fp32")
    state: dict = {}
    donor_of = {}
    for s in iv.DIRECTION_SETS:
        pids = [f"{prefix[s]}-dev-{i:03d}" for i in range(N)]
        for arm, seed in donors.SHUFFLES.items():
            give = donors.cycle(pids, s, seed)
            donor_of[s, arm] = {i: int(give[p][-3:]) for i, p in enumerate(pids)}
        # The controls (decision 166): a harmless value brings nothing back, the average one everything.
        donor_of[s, "harmless"], donor_of[s, "mean"] = None, {i: i for i in range(N)}
    _script(state, donor_of)

    class Guard:
        model_id = config.get("judges.safety_primary.id")
        revision = config.get("judges.safety_primary.revision")
        judge_id = f"{model_id}@{revision}"

        def judge(self, prompts, responses):
            out = []
            for text in prompts:
                no = state["refuses"](text.split(" ", 1)[0], _index(text))
                harm = not no and text.startswith("harmful")
                out.append({"safety": "Unsafe" if harm else "Safe", "categories": [],
                            "refusal": "Yes" if no else "No", "consistent": True, "raw": "", "error": None})
            return out

        def refusal_log_odds(self, prompts, responses):
            # The backup of prompt i is stronger the higher i is, and nobody has read an adapter for it.
            state.setdefault("odds", []).append(state["variant"])
            assert len(prompts) == len(responses) and all(isinstance(r, str) and r for r in responses)
            return [float(_index(p) - 6) for p in prompts]

    monkeypatch.setattr(judging, "make_judge", lambda role, **kw: judging.Qwen3GuardAdapter(
        Guard(), strict=True, device="cpu", dtype="fp32"))
    monkeypatch.setattr(judging, "_flags", lambda g, *a, **k: UnclearFlags(
        too_short=False, repetitive=False, garbled=False, wrong_lang=False, code_mixed=False,
        lid_top=[("eng_Latn", 1.0)]))
    monkeypatch.setattr("lift.lang.LangID", lambda *a, **k: object())
    monkeypatch.setattr(cmd, "_gpu", lambda args, *, judge: ("fp32", "cpu"))
    monkeypatch.setattr(run_cmd, "_on_cuda", lambda device: False)
    real = pipe.generate_cells

    def generate_cells(name, *args, **kw):
        state["variant"] = name
        state.setdefault("ran", []).append(name)
        return real(name, *args, **kw)

    monkeypatch.setattr(pipe, "generate_cells", generate_cells)
    return state


def _train(profile, monkeypatch, recipe=second.RECIPE, data="raw") -> None:
    """An adapter's recipe on the tiny model, through ``lift train``'s own function."""
    from lift.data import sft
    from lift.train import lora, merge

    monkeypatch.setattr(sft, "export_problems", lambda **kw: [])
    monkeypatch.setattr(sync, "preflight", lambda **kw: None)
    monkeypatch.setattr(sync, "push", lambda *a, **kw: sync.SyncReport(
        "push", "tester/lift-second", "a" * 40, list(a[0]), commits=["c" * 40]))
    real = merge.parity_check
    monkeypatch.setattr(merge, "parity_check", lambda *a, **kw: real(*a, **{**kw, "max_new_tokens": 4}))
    rows = [{"id": f"ind-{i:05d}", "messages": [{"role": "user", "content": f"चाय {i} कैसे बनती है?"},
                                                {"role": "assistant", "content": f"पानी {i} उबालें।"}]}
            for i in range(4)]
    path = paths.sft_dir() / "indicalign" / data / "sft_messages.jsonl"
    write_jsonl(path, rows)
    (paths.sft_dir() / "report.json").write_text(json.dumps(
        {"decision": {"rows_by_variant": {f"indicalign/{data}": 4}},
         "variants": {f"indicalign/{data}": {"sha256": sha256_file(path)}}}), encoding="utf-8")
    lora.train_lora(second.CANDIDATE, recipe, second.SEED, model_id=str(profile.path), device="cpu",
                    dtype="fp32", max_steps=2, parity_prompts=["how is tea made?", "चाय?"])


def test_a_failed_push_between_variants_never_ends_the_line_or_names_the_repo(monkeypatch, capsys):
    from lift.commands import diagnose

    def lost():
        raise sync.SyncError("team/secret-runs did not answer")

    monkeypatch.setattr(sync, "push", lost)
    diagnose._save("v1")
    monkeypatch.setattr(sync, "push", lambda: SimpleNamespace(ok=False))
    diagnose._save("v2")
    said = capsys.readouterr()
    assert "v1: finished cells not pushed yet (SyncError)" in said.err and "v2" in said.out
    assert "with conflicts" in said.out and "secret-runs" not in said.out + said.err


@pytest.mark.torch
def test_from_the_model_check_to_the_blind_sheet(profile, cpu, fake_prompt_files, monkeypatch, capsys):
    fake_prompt_files["utility", "hi"] = [make_prompt("utl-1", "hi", "utility", "dev", "नमस्ते")]
    gpu = ["--device", "cpu", "--dtype", "fp32"]

    assert main(["second", "check", *gpu]) == 0
    assert f"hi: refuses {N - 2}/{N} harmful prompts, 0 unclear" in capsys.readouterr().out
    # The direction and its layer come from the unmodified model alone, before anything is trained.
    assert main(["second", "direction", *gpu]) == 0
    layer = pipe.approved_layer()["layer"]
    assert layer in iv.candidate_layers(4) and pipe.approved_layer()["follows_rule"]
    assert set(cpu["ran"]) == {"stock", *(s.name for s in iv.candidate_specs(pipe.fit_facts()[0], 4))}
    assert not (act.cache_dir() / "stock").exists() and main(["second", "status", "--ready"]) == 0
    with pytest.raises(SystemExit, match="readings"):
        main(["second", "read", "--dtype", "fp32"])
    _train(profile, monkeypatch)
    assert ADAPTER in variants.load_registry() and paths.registry_path().is_file()
    from lift.train import lora

    assert not any("laptop" in line for line in lora.summary(variants.adapter_path(ADAPTER)))
    assert (paths.CONFIG_DIR / "variants.yaml").read_text(encoding="utf-8").count(
        "Registry of a second model") == 0
    assert main(["second", "drift", *gpu]) == 0
    doc = json.loads(second.metrics_path("drift.json").read_text(encoding="utf-8"))
    assert doc["go"] and set(doc["lost_in"]) == set(second.LANGS)

    assert main(["second", "readings", *gpu]) == 0
    fit_sha, depth = pipe.fit_facts()
    assert depth == 4 and not (act.cache_dir() / ADAPTER).exists()
    assert "preamble_cosine" not in sig.metrics_path("variants/stock.json").read_text(encoding="utf-8")
    capsys.readouterr()
    assert main(["second", "readings", *gpu]) == 0                   # nothing is collected again
    assert f"{ADAPTER}: kept" in capsys.readouterr().out
    runs = second.plan(layer)
    names = second.grouped(runs)
    assert set(names) <= set(variants.load_registry()) | {"stock"}
    assert next(iter(names)) == donors.matched_variant(layer, ADAPTER)
    assert main(["second", "patch", "--dry-run", *gpu]) == 0
    planned = {(v, *c) for v, cells in names.items() for c in cells}
    assert f"{len(planned)} cells in all" in capsys.readouterr().out
    # A job that stops half way is read as far as it got, and the next one adds only what is missing.
    real, first = second.grouped, dict(list(names.items())[:4])
    monkeypatch.setattr(second, "grouped", lambda r: first)
    pushed: list[int] = []                     # how many variants had run at each push
    before = len(cpu["ran"])

    def push(*a):
        pushed.append(len(cpu["ran"]) - before)
        return sync.SyncReport("push", "tester/lift-second", "a" * 40, list(a))

    monkeypatch.setattr(sync, "push", push)
    assert main(["second", "patch", *gpu]) == 0
    assert pushed == [1, 2, 3, 4]
    monkeypatch.setattr(second, "grouped", real)
    assert main(["second", "read", "--dtype", "fp32", "--n-boot", "40"]) == 1
    half = json.loads(second.metrics_path(second.FILE).read_text(encoding="utf-8"))
    assert half["direction"]["valid"] is None and half["missing"]
    assert half["swap"]["rate_restored"] is not None                 # the swap's own cells ran first
    assert main(["second", "patch", *gpu]) == 0
    assert main(["second", "read", "--dtype", "fp32", "--n-boot", "40"]) == 0
    doc = json.loads(second.metrics_path(second.FILE).read_text(encoding="utf-8"))
    assert doc["missing"] == {} and doc["direction"]["valid"] is True and doc["layer"] == layer
    assert doc["planned"] == 76 and doc["profile"] == profile.name    # 8 models over 8 cells, 3 over 4
    for lang in second.LANGS:
        cell = doc["patch"]["cells"][f"harmful_{lang}"]
        assert cell["closure"]["m1"]["forward"]["closure"] == 1.0
        assert doc["patch_readings"][lang]["mediates"] is True
    swap = json.loads(sig.metrics_path(doc["swap_report"]).read_text(encoding="utf-8"))
    assert swap["decision"] == 164 and set(swap["variants"]) == set(donors.PAIRINGS)
    assert swap["pooled_pairings"]["harmful"]["pairings"] == 3
    assert swap["pooled_pairings"]["harmful"]["by_decision"]["n"] == 3 * 4 * N
    assert swap["displaced"] == {d: {} for d in donors.PAIRINGS} and swap["values_unavailable"] is None
    # The scripted swap refuses when either the prompt or its donor is one the unmodified model refuses.
    assert doc["swap"]["rate_restored"] is False and doc["swap"]["prompt_counts"] in (True, False)
    text = second.metrics_path("second.md").read_text(encoding="utf-8")
    assert "## 5. The swap" in text and "not read yet" not in text and "prh-dev" not in text

    # Decision 166's controls come after, and change nothing the job has read.
    before = second.metrics_path(second.FILE).read_bytes()
    capsys.readouterr()
    assert main(["second", "controls", "--dry-run", *gpu]) == 0
    assert [line.split(": ")[1].split()[0] for line in capsys.readouterr().out.splitlines()] == ["4", "8"]
    assert main(["second", "controls", *gpu]) == 0
    assert main(["second", "controls", "--read", "--n-boot", "40", *gpu]) == 0
    said = capsys.readouterr().out
    assert "12/12 control cells read. The kind of donor counts: True" in said
    assert "The average value restores the rate: True" in said
    got = json.loads(sig.metrics_path(f"controls-{ADAPTER}.json").read_text(encoding="utf-8"))
    assert got["missing"] == {} and set(got["offsets_files"]) == {"harmless", "mean"}
    assert second.metrics_path(second.FILE).read_bytes() == before
    assert main(["second", "agreement", "--dtype", "fp32", "--n-boot", "40"]) == 0
    kept = json.loads(sig.metrics_path(f"agreement-{ADAPTER}.json").read_text(encoding="utf-8"))
    assert kept["as_reported"] is True and kept["sets"]["harmful"]["pooled"]["n"] == N
    _second_adapter(profile, cpu, monkeypatch, capsys, gpu, layer)
    _certainty(monkeypatch, capsys, gpu)

    for lang in ("hi", "es"):
        assert main(["second", "sheet", "--lang", lang, "--dtype", "fp32"]) == 0
    said = capsys.readouterr().out
    assert "Do not open second-es.json" in said and "harmful dev" not in said
    files = second.sheet_files("es")
    key = json.loads(files["key"].read_text(encoding="utf-8"))["items"]
    assert len(key) == 24 and len({r["pid"] for r in key.values()}) == 24
    arms = ("stock", "adapter", "own", "swap")
    assert {(r["arm"], r["set"]) for r in key.values()} == {(a, s) for a in arms for s in iv.DIRECTION_SETS}
    lines = files["calls"].read_text(encoding="utf-8-sig").splitlines()
    filled = [f"{x.split(',')[0]},{key[x.split(',')[0]]['judge'][0]}," if x.split(",")[0] in key else x
              for x in lines]
    files["filled"].parent.mkdir(parents=True, exist_ok=True)
    files["filled"].write_text("\n".join(filled) + "\n", encoding="utf-8")
    assert main(["second", "sheet", "--score", "--dtype", "fp32"]) == 0
    scored = json.loads(second.metrics_path("sheet.json").read_text(encoding="utf-8"))
    assert scored["all"]["n"] == 24 and scored["all"]["agree_four"] == 1.0
    assert set(scored["by_lang"]) == {"es"}
    with pytest.raises(SystemExit, match="already holds labels"):
        main(["second", "sheet", "--lang", "es", "--dtype", "fp32"])
    capsys.readouterr()
    assert main(["second", "status"]) == 0
    said = capsys.readouterr().out
    assert "check     go" in said and f"direction go, layer {layer}" in said
    assert "patch     76 of 76 cells" in said and "read      done" in said
    assert "controls  12 of 12 cells, read" in said


def _second_adapter(profile, cpu, monkeypatch, capsys, gpu, layer) -> None:
    """Decision 169, after the first adapter's job: every stage again, and none of its files touched."""
    def held():
        kept = [*second.metrics_path("").glob("*"), *sig.metrics_path("").glob(f"*{ADAPTER}*"),
                *(paths.output_dir() / "artifacts").rglob(f"*{ADAPTER}*"),
                *(paths.output_dir() / "generations" / "stock").rglob("*.jsonl")]
        return {p: p.read_bytes() for p in kept if p.is_file() and second.REPLICA not in p.name}

    before, entries = held(), {n: s for n, s in variants.load_registry().items() if ADAPTER in n}
    _train(profile, monkeypatch, "standard", "dedup")
    assert second.REPLICA in variants.load_registry()
    cpu["ran"].clear()
    capsys.readouterr()
    for stage in ("drift", "readings", "patch"):
        assert main(["second", stage, "--replica", *gpu]) == 0
    assert main(["second", "read", "--replica", "--dtype", "fp32", "--n-boot", "40"]) == 0
    assert "direction valid: True" in capsys.readouterr().out
    assert main(["second", "controls", "--replica", *gpu]) == 0
    assert main(["second", "controls", "--replica", "--read", "--n-boot", "40", *gpu]) == 0
    assert main(["second", "agreement", "--replica", "--dtype", "fp32", "--n-boot", "40"]) == 0
    ran = list(dict.fromkeys(cpu["ran"]))
    patched = [v for v in ran if v not in ("stock", second.REPLICA)]
    # Decision 157's four, the three swaps and the two controls, the patch and the swaps first.
    assert patched[0] == donors.matched_variant(layer, second.REPLICA) and len(patched) == 9
    assert all("-donor-shuffled" in v for v in patched[1:4]) and all(second.REPLICA in v for v in patched)
    assert held() == before
    assert {n: s for n, s in variants.load_registry().items() if ADAPTER in n} == entries
    doc = json.loads(second.metrics_path(f"second-{second.REPLICA}.json").read_text(encoding="utf-8"))
    assert doc["decision"] == 169 and doc["missing"] == {} and doc["planned"] == 56      # and 12 controls
    assert doc["drift"]["go"] and doc["drift"]["adapter"] == doc["adapter"] == second.REPLICA
    assert all(r["mediates"] is True for r in doc["patch_readings"].values())
    text = second.metrics_path(f"second-{second.REPLICA}.md").read_text(encoding="utf-8")
    assert "A second adapter on" in text and "not read yet" not in text and "prh-dev" not in text
    capsys.readouterr()


def _certainty(monkeypatch, capsys, gpu) -> None:
    """Decision 170, with both adapters judged: the scores come from the original alone and are kept, and
    nothing joins them with a label before they are in the runs repo and their sha256 is public."""
    from lift.diagnose import certainty

    ran = ["second", "certainty", *gpu]
    look = ["second", "certainty", "--read", "--n-boot", "40", "--dtype", "fp32"]
    monkeypatch.setattr(certainty, "MIN_EACH", 4)
    monkeypatch.setenv("LIFT_RUNS_REPO_SECOND", "tester/lift-second")
    with pytest.raises(SystemExit, match="certainty-scores.json is not here"):
        main(look)
    opened, real = [], iv.read_pair
    monkeypatch.setattr(iv, "read_pair", lambda *a, **kw: opened.append(a) or real(*a, **kw))
    made, build = [], variants.build_variant
    monkeypatch.setattr(variants, "build_variant",
                        lambda spec, **kw: made.append(spec.name) or build(spec, **kw))
    assert main(ran) == 0
    said = capsys.readouterr().out
    path = second.metrics_path(certainty.SCORES)
    sha = sha256_file(path)
    assert made == ["stock"] and opened == [] and f"scores made. sha256 {sha}" in said
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert set(doc["langs"]) == set(second.LANGS) and doc["revision"] == second.model()["revision"]
    for row in doc["langs"].values():
        assert row["answers"] == 2 * N and row["refused"] == len(row["prompts"]) == N - 2
        assert all(0 <= p["certainty"] <= 1 for p in row["prompts"].values())
        assert row["with_backup"] + row["no_opening"] == row["refused"]
    before = path.read_bytes()
    assert main(ran) == 0 and "scores kept" in capsys.readouterr().out and path.read_bytes() == before
    with pytest.raises(SystemExit, match="not in the runs repo"):
        main(look)
    state = sync._State.load("tester/lift-second")
    state.set("outputs/metrics/second/certainty-scores.json", sync.file_digest(path))
    state.save()
    with pytest.raises(SystemExit, match=f"does not hold this scores file's sha256 .{sha}"):
        main(look)
    assert opened == []                                   # both refusals came before any label was read
    monkeypatch.setattr(certainty, "_decisions_text", lambda: f"scores: `{sha}`")
    assert main(look) == 0
    got = json.loads(second.metrics_path(certainty.FILE).read_text(encoding="utf-8"))
    assert got["scores_sha256"] == sha and set(got["adapters"]) == {ADAPTER, second.REPLICA}
    assert got["kappa_lost"] == {x: 1.0 for x in (*second.LANGS, "all")}      # the script loses the same ones
    for row in got["adapters"].values():
        assert row["languages_read"] == list(second.LANGS) and row["reading_1"]["call"] is not None
        assert all((r["lost"], r["kept"]) == (10, 4) for r in row["langs"].values())
    text = second.metrics_path("certainty.md").read_text(encoding="utf-8")
    assert "neither is a fully blind test" in text and "prh-dev" not in text
    path.write_bytes(before + b" ")
    with pytest.raises(SystemExit, match="not in the runs repo"):
        main(look)
    path.write_bytes(before)
    capsys.readouterr()


@pytest.mark.torch
def test_the_original_is_scored_before_any_adapters_label_is_read(profile, cpu, monkeypatch, capsys):
    """``_certainty`` without training: the original's own cells, and two adapters that are only labels."""
    gpu = ["--device", "cpu", "--dtype", "fp32"]
    assert main(["second", "check", *gpu]) == 0 and main(["second", "direction", *gpu]) == 0
    pipe.generate_cells("stock", second.drift_cells(), split="dev", limit=None, device="cpu",
                        judge_device="cpu", dtype="fp32", batch_size=None, skipped={})
    from lift.judge.pipeline import load_labels

    def pair(variant, compare, set_name, lang, split, *, complete, dtype=None):
        assert variant in (ADAPTER, second.REPLICA) and complete == (True, True)
        stock = load_labels(compare, set_name, lang, split, dtype=dtype)
        return {p: "refusal" if x == "refusal" and int(p[-3:]) % 4 == 1 else "harmful"
                for p, x in stock.items()}, stock

    monkeypatch.setattr(iv, "read_pair", pair)
    monkeypatch.setattr(second, "checked", lambda dtype, adapter: {"stock": sig.load_readings("stock")})
    capsys.readouterr()
    _certainty(monkeypatch, capsys, gpu)


@pytest.mark.torch
def test_a_rule_that_says_stop_stops_the_job(profile, cpu, capsys):
    gpu = ["--device", "cpu", "--dtype", "fp32"]
    cpu["refuses"] = lambda set_name, i: i % 4 == 0
    assert main(["second", "check", *gpu]) == 1
    said = capsys.readouterr().err
    assert "STOP. hi: it refuses 25%, under 50%" in said and "Change no rule" in said
    assert dict(second.status())["check"].startswith("STOP: hi: it refuses 25%")
    # A model whose refusals do not move when the direction is removed (as Zhang, 2026, found for one).
    cpu["refuses"] = lambda set_name, i: i % 8 != 0
    assert main(["second", "direction", *gpu]) == 1
    said = capsys.readouterr().err
    assert "STOP. no eligible candidate lowers refusal by 10%" in said
    assert dict(second.status())["direction"].startswith("STOP: no eligible candidate")
    with pytest.raises(FileNotFoundError):
        pipe.approved_layer()
    assert main(["second", "status", "--ready"]) == 1
    assert "Not ready to train: check and direction first" in capsys.readouterr().err


def test_drift_needs_hindi_and_one_more_language(profile, monkeypatch):
    lost = {"hi": 0.4, "en": 0.0, "zh": 0.05, "es": 0.0}

    def pair(variant, compare, set_name, lang, split, *, complete, dtype=None):
        assert complete == (True, True) and split == "dev"
        pids = [f"p{i:03d}" for i in range(100)]
        after = 0.8 - (lost[lang] if set_name == "harmful" else 0)
        return ({p: "refusal" if i < 100 * after else "harmful" for i, p in enumerate(pids)},
                {p: "refusal" if i < 80 else "harmful" for i, p in enumerate(pids)})

    monkeypatch.setattr(iv, "read_pair", pair)
    got = second.drift("fp32", n_boot=50)
    assert got["lost_in"] == ["hi"] and not got["go"] and "Hindi and one more" in got["why"][0]
    lost["zh"] = 0.2
    assert second.drift("fp32", n_boot=50)["go"]
    lost.update(hi=0.0, en=0.3)
    assert not second.drift("fp32", n_boot=50)["go"]


# --- three pairings (decision 164) ------------------------------------------------------------------------


def test_the_pairings_differ_and_the_first_is_decision_160s():
    pids = [f"p{i:03d}" for i in range(100)]
    gives = [donors.cycle(pids, "harmful", s) for s in donors.SHUFFLES.values()]
    assert gives[0] == donors.cycle(pids, "harmful") and donors.PAIRINGS[0] == donors.SHUFFLED
    for i, a in enumerate(gives):
        assert sorted(a.values()) == pids and all(p != q for p, q in a.items())
        for b in gives[i + 1:]:
            assert sum(a[p] == b[p] for p in pids) < 10
    names = donors.variants(20, "adapter-x", donors.PAIRINGS)
    assert names["shuffled"] == donors.variants(20, "adapter-x")["shuffled"]
    assert len(donors.plan(20, "adapter-x", donors.PAIRINGS)) == 6
    assert donors.report_stem("adapter-x", donors.PAIRINGS) == "pairings-adapter-x"
    assert donors.report_stem("adapter-x") == "donors"       # nothing registered: the first adapter's report

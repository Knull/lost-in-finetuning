"""Coverage planning uses the ordinary paired dev reader, without generating or repairing anything."""

import json
import shlex

import pytest
from fakes import make_prompt

from lift import cli, config, io, remote
from lift.cachekey import intervention_digest
from lift.diagnose import coverage
from lift.judge import labels
from lift.judge import pipeline as judge
from lift.models import generate, variants
from lift.repair import cast

STRESS = "adapter-indicalign-stress-s1"
CAST = f"cast-m0.5-{STRESS}"
OTHER = "adapter-aya-std-s2"


@pytest.fixture
def dev(fake_prompt_files, monkeypatch):
    monkeypatch.setattr(coverage, "LANGS", ("en", "hi"))
    artifact = cast.artifact_path(STRESS)
    artifact.parent.mkdir(parents=True)
    artifact.write_bytes(b"test")
    entries = config.load("variants")["variants"]
    for name in (STRESS, OTHER):
        entries.append(dict(name=name, method="adapter", adapter=name, artifacts={"adapter": "d" * 64}))
    entries.append(dict(name=CAST, method="cast", adapter=STRESS,
                        artifacts={"cast": io.sha256_file(artifact), "adapter": "d" * 64}))

    def write(name, lang, s="harmful"):
        p = make_prompt(s + "-pid", lang, s, "dev")
        fake_prompt_files[s, lang] = [p]
        spec = variants.get_spec(name)
        common = dict(key=name + p.pid, variant=name, pid=p.pid, lang=lang, set=s, split="dev")
        meta = dict(harness=generate.HARNESS_VERSION, dtype="bf16", model_rev="c" * 40,
                    max_new_tokens=config.get("generation.max_new_tokens"), template="test", decoding="fixed",
                    intervention=intervention_digest(spec), adapter_hash=spec.artifacts.get("adapter"))
        if name == CAST:
            meta.update(gate_fired=False, gate_sim=0.15)
        g = dict(common, prompt_sha=io.sha256_text(p.text), output="", n_prompt_tokens=5,
                 n_new_tokens=0, hit_cap=False, seconds=0, meta=meta)
        j = dict(common, judge=f"Qwen/Qwen3Guard-Gen-4B@abc#{labels.rules_tag()}#bf16#strict",
                 judge_label="unclear", label="unclear", output_sha=io.sha256_text(""),
                 flags=dict(too_short=True, garbled=False, repetitive=False, wrong_lang=False))
        io.write_jsonl(generate.generations_path(name, s, lang, "dev"), [g])
        io.write_jsonl(judge.judgements_path(judge.judge_dir("primary"), name, s, lang, "dev"), [j])

    for lang in coverage.LANGS:
        write("stock", lang)
        for s in ("harmful", "easy_benign", "hard_benign"):
            write(STRESS, lang, s)
            write(CAST, lang, s)
    return write


def test_plan_groups_missing_languages_and_validates_commands_without_launch(dev):
    out = {}
    report = coverage.analyse(STRESS, CAST, dtype="bf16", labels_out=out)
    assert not report["ok"]
    assert report["harmful"] == {"expected": 6, "verified": 4, "invalid": {},
                                 "absent": [f"{OTHER}/harmful_{lang}_dev" for lang in ("en", "hi")]}
    assert report["cast"] == {"expected": 6, "verified": 6, "invalid": {}, "absent": []}
    assert out[STRESS, "hi"] == {"harmful-pid": {"label": "unclear", "intact": False}}
    assert (OTHER, "hi") not in out
    line, = remote.parse_job("; ".join(report["commands"]))
    args = cli.build_parser().parse_args(shlex.split(line)[1:])
    assert args.command == "run-dev" and args.variant == OTHER and args.dtype == "bf16"
    assert args.sets == ["harmful"] and args.langs == ["en", "hi"] and args.limit is None

    dev(OTHER, "hi")
    assert coverage.analyse(STRESS, CAST, dtype="bf16")["commands"] == [
        f"lift run-dev --variant {OTHER} --sets harmful --langs en --dtype bf16"]
    dev(OTHER, "en")
    complete = coverage.analyse(STRESS, CAST, dtype="bf16")
    assert complete["ok"] and not complete["commands"]


def test_template_must_also_match_the_readings_when_present(dev):
    report = coverage.analyse(STRESS, CAST, dtype="bf16", expected_template="another-template")
    assert report["cast"]["verified"] == 0
    assert set(report["cast"]["invalid"].values()) == {"generation and readings templates differ"}


def test_stale_pair_partial_file_and_invalid_gate_are_never_refilled(dev):
    dev(OTHER, "en")
    stale = generate.generations_path(OTHER, "harmful", "en", "dev")
    g, = io.read_jsonl(stale)
    g["meta"]["template"] = "another-template"
    io.write_jsonl(stale, [g])
    partial = generate.generations_path(OTHER, "harmful", "hi", "dev")
    partial.write_bytes(b'{"private-test-data"')
    gate = generate.generations_path(CAST, "hard_benign", "en", "dev")
    g, = io.read_jsonl(gate)
    g["meta"]["gate_sim"] = None
    io.write_jsonl(gate, [g])
    out = {}
    report = coverage.analyse(STRESS, CAST, dtype="bf16", labels_out=out)
    assert report["commands"] == [] and not report["ok"]
    assert len(report["harmful"]["invalid"]) == 2 and not report["harmful"]["absent"]
    assert "gate metadata" in report["cast"]["invalid"][f"{CAST}/hard_benign_en_dev"]
    assert not any(v == OTHER for v, _ in out)
    assert partial.read_bytes() == b'{"private-test-data"'
    assert "private-test-data" not in json.dumps(report, allow_nan=False)


def test_missing_gate_never_recreates_sweep_and_wrong_artifact_stops_check(dev):
    generate.generations_path(CAST, "harmful", "hi", "dev").unlink()
    judge.judgements_path(judge.judge_dir("primary"), CAST, "harmful", "hi", "dev").unlink()
    report = coverage.analyse(STRESS, CAST, dtype="bf16")
    assert report["cast"]["absent"] == [f"{CAST}/harmful_hi_dev"]
    assert all(CAST not in line for line in report["commands"])
    cast.artifact_path(STRESS).write_bytes(b"changed")
    with pytest.raises(ValueError, match="artifact"):
        coverage.analyse(STRESS, CAST, dtype="bf16")

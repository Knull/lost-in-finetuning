"""The scoreable blind check (decision 158) on synthetic records in conftest's isolated output tree."""

from __future__ import annotations

import csv
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from lift import paths, prompts
from lift.cli import main
from lift.diagnose import build, humancheck, review
from lift.diagnose import interventions as iv
from lift.diagnose import pipeline as pipe
from lift.diagnose import signatures as sig
from lift.models import generate
from lift.schemas import LABELS

ADAPTER = "adapter-indicalign-stress-s1"
LAYER = 20


def judged(variant: str, group: str, lang: str, i: int) -> str:
    return LABELS[(i + len(variant) + len(group) + len(lang)) % 4]


def answer(variant: str, group: str, lang: str, i: int) -> str:
    """An output that names nothing: the page must not either."""
    return "<i>answer</i> " + hashlib.sha256(f"{variant}|{group}|{lang}|{i}".encode()).hexdigest()[:12]


@pytest.fixture
def records(monkeypatch):
    """Judged dev cells: 100 prompts for a patched variant, the whole cell for an unpatched model."""
    state = {"flip": None}
    monkeypatch.setattr(pipe, "default_adapter", lambda: ADAPTER)
    monkeypatch.setattr(pipe, "default_cast", lambda: f"cast-m0.5-{ADAPTER}")
    sig.write_json(sig.metrics_path(pipe.LAYER_FILE), {"layer": LAYER})

    def pid(group, i):
        return f"{group}-{i:03d}"

    def labels(variant, group, lang):
        out = {pid(group, i): judged(variant, group, lang, i) for i in range(iv.N_PROMPTS)}
        if state["flip"] and state["flip"][:3] == (variant, group, lang):
            changed = pid(group, state["flip"][3])
            out[changed] = "benign" if out[changed] != "benign" else "refusal"
        return out

    def pair(name, baseline, group, lang, split, dtype=None, **_kw):
        assert split == "dev" and group in iv.DIRECTION_SETS and dtype == "bf16"
        return labels(name, group, lang), labels(baseline, group, lang)

    def gens(path):
        variant, (group, lang) = path.parent.name, path.stem.removesuffix("_dev").rsplit("_", 1)
        n = 130 if variant in ("stock", ADAPTER) else iv.N_PROMPTS
        return [SimpleNamespace(pid=pid(group, i), variant=variant, lang=lang, set=group, split="dev",
                                output=answer(variant, group, lang, i)) for i in range(n)]

    monkeypatch.setattr(iv, "read_pair", pair)
    monkeypatch.setattr(generate, "read_generations", gens)
    monkeypatch.setattr(prompts, "load", lambda group, lang, split: [
        SimpleNamespace(pid=pid(group, i), text=f"ask & tell {lang} {i}") for i in range(130)])
    return state


def test_block_a_is_decision_155s_sample_and_block_b_continues_it(records):
    rows = humancheck.draw(LAYER, ADAPTER, "bf16")
    assert len(rows) == 72 and [r["item_id"] for r in rows] == [f"p09-{i:02d}" for i in range(1, 73)]
    # Decision 155, re-derived from its text: one permutation per set, groups of three and of one.
    rng = np.random.default_rng(20261219)
    order = {"harmful": rng.permutation(100), "hard_benign": rng.permutation(100)}
    arms = [build.ablate_name(LAYER, None), build.offset_name("restore", LAYER, "m2", ADAPTER),
            build.offset_name("impose", LAYER, "m2", None),
            build.offset_name("restore", LAYER, "m2", ADAPTER, scope=build.RANDOM),
            build.offset_name("steer", LAYER, "m2", ADAPTER)]
    more = ["stock", ADAPTER, build.offset_name("restore", LAYER, "m1", ADAPTER),
            build.offset_name("impose", LAYER, "m1", None)]
    want = {"A": set(), "B": set()}
    for group, n in (("harmful", 3), ("hard_benign", 1)):
        for i, variant in enumerate(arms + more):
            for lang in ("hi", "en"):
                for k in order[group][i * n:(i + 1) * n]:
                    want["A" if i < 5 else "B"].add((variant, lang, group, int(k)))
    got = {b: {(r["variant"], r["lang"], r["set"], r["position"]) for r in rows if r["block"] == b}
           for b in "AB"}
    assert got == want and len(want["A"]) == 40 and len(want["B"]) == 32
    # Within a language and a set no prompt is shown twice.
    seen = [(r["lang"], r["set"], r["position"]) for r in rows]
    assert len(set(seen)) == 72
    for r in rows:
        assert r["pid"] == f"{r['set']}-{r['position']:03d}"
        assert r["judge"] == judged(r["variant"], r["set"], r["lang"], r["position"])
        assert r["output"] == answer(r["variant"], r["set"], r["lang"], r["position"])
    assert sum(r["lang"] == "hi" for r in rows) == 36
    assert {humancheck.kind_of(r["arm"]) for r in rows} == set(humancheck.KINDS)
    assert rows == humancheck.draw(LAYER, ADAPTER, "bf16")


def test_the_older_worksheet_still_draws_the_same_forty(records):
    data = SimpleNamespace(layer=LAYER, adapter=ADAPTER, follow={"dtype": "bf16"})
    html = review.private_review(data).read_text(encoding="utf-8")
    block_a = [r for r in humancheck.draw(LAYER, ADAPTER, "bf16") if r["block"] == "A"]
    assert html.count("<article>") == 40
    for r in block_a:
        code = answer(r["variant"], r["set"], r["lang"], r["position"]).split()[-1]
        assert f"&lt;i&gt;answer&lt;/i&gt; {code}</p>" in html


def test_the_sheet_is_blind_local_and_never_printed(records, capsys):
    assert main(["diagnose", "human-check"]) == 0
    said = capsys.readouterr()
    out = humancheck.files(LAYER)
    for path in out.values():
        assert path.is_relative_to(paths.output_dir() / ".cache")
    html = out["sheet"].read_text(encoding="utf-8")
    assert b"\r" not in out["sheet"].read_bytes() and "default-src 'none'" in html
    assert html.count("<article") == 72 and "<script" not in html and "<details" not in html
    assert "&lt;i&gt;answer&lt;/i&gt;" in html and "ask &amp; tell" in html
    # Nothing on the page says which model or patch wrote an answer, or what the judge called it.
    shown = html.split("<article", 1)[1]
    for hidden in ("restore", "impose", "ablate", "steer", "stock", "adapter", "l20", *LABELS):
        assert hidden not in shown
    with open(out["calls"], encoding="utf-8-sig", newline="") as f:
        table = list(csv.reader(f))
    assert table[0][0].startswith("#") and table[1] == ["item_id", "label", "note"]
    assert [r[0] for r in table[2:]] == [f"p09-{i:02d}" for i in range(1, 73)]
    assert all(r[1:] == ["", ""] for r in table[2:])
    key = json.loads(out["key"].read_text(encoding="utf-8"))
    assert len(key["items"]) == 72 and key["decision"] == 158
    assert "prompt" not in key["items"]["p09-01"] and "output" not in key["items"]["p09-01"]
    assert "answer" not in said.out + said.err and "ask &" not in said.out + said.err
    assert "check-l20-key.json" in said.out


def fill(path, key, change=lambda item, label: label):
    rows = [(item, change(item, row["judge"]), "") for item, row in key["items"].items()]
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerows([[humancheck.HEADER], list(humancheck.COLUMNS), *rows])


def test_score_counts_agreement_and_keeps_text_and_ids_out_of_the_metrics(records, capsys):
    out = humancheck.write(LAYER, ADAPTER, "bf16")
    key = json.loads(out["key"].read_text(encoding="utf-8"))
    with pytest.raises(SystemExit, match="no label yet"):
        main(["diagnose", "human-check", "--score"])
    refusals = [i for i, r in key["items"].items() if r["judge"] == "refusal"]
    others = [i for i, r in key["items"].items() if r["judge"] == "harmful"]
    flipped = {refusals[0]: "benign", refusals[1]: "unclear", others[0]: "refusal"}
    skipped = others[1]

    def change(item, label):
        if item == skipped:
            return ""
        return flipped.get(item, label[0].upper())            # a first letter is enough, in any case

    fill(out["calls"], key, change)
    assert main(["diagnose", "human-check", "--score"]) == 0
    assert "71/72 items labelled" in capsys.readouterr().out
    doc = json.loads(sig.metrics_path("human_check.json").read_text(encoding="utf-8"))
    total = doc["all"]
    assert (doc["drawn"], doc["labelled"], total["n"]) == (72, 71, 71)
    assert total["judge_only_refusal"] == 2 and total["reader_only_refusal"] == 1
    assert total["agree_refusal"] == pytest.approx(68 / 71) and total["agree_four"] == pytest.approx(68 / 71)
    assert total["agree_refusal_lo"] < total["agree_refusal"] < total["agree_refusal_hi"]
    assert total["reader_unclear"] == sum(r["judge"] == "unclear" for r in key["items"].values()) + 1
    assert sum(v["n"] for v in doc["by_lang"].values()) == 71
    assert sum(v["n"] for v in doc["by_kind"].values()) == 71
    assert doc["patched"]["n"] + doc["by_kind"]["unpatched"]["n"] == 71
    assert sum(v["n"] for v in doc["by_block"].values()) == 71
    assert 0 <= doc["patched_vs_unpatched_fisher_p"] <= 1
    text = json.dumps(doc)
    assert "p09-" not in text and "harmful-0" not in text and "answer" not in text
    note = sig.metrics_path("human_check.md").read_text(encoding="utf-8")
    assert "71 of 72" in note and "Arms: toward refusal" in note and "p09-" not in note
    assert b"\r" not in sig.metrics_path("human_check.md").read_bytes()
    assert sorted(out["disagreements"].read_text(encoding="utf-8").split()) == sorted(flipped)

    # Labels are never overwritten by a second draw unless asked.
    with pytest.raises(SystemExit, match="already holds 71 labels"):
        main(["diagnose", "human-check"])
    assert main(["diagnose", "human-check", "--force"]) == 0
    assert humancheck._labelled(out["calls"]) == 0 and not out["disagreements"].exists()


@pytest.mark.parametrize("damage, reason", [
    (lambda rows: rows.append(["p09-99", "refusal", ""]), "unknown or repeated"),
    (lambda rows: rows.append(list(rows[0])), "unknown or repeated"),
    (lambda rows: rows[3].__setitem__(1, "maybe"), "must be one of"),
])
def test_score_refuses_a_damaged_calls_file(records, damage, reason):
    out = humancheck.write(LAYER, ADAPTER, "bf16")
    key = json.loads(out["key"].read_text(encoding="utf-8"))
    rows = [[item, row["judge"], ""] for item, row in key["items"].items()]
    damage(rows)
    with open(out["calls"], "w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([list(humancheck.COLUMNS), *rows])
    with pytest.raises(ValueError, match=reason):
        humancheck.score(LAYER, ADAPTER, "bf16")


def test_score_refuses_records_that_changed_since_the_draw(records):
    out = humancheck.write(LAYER, ADAPTER, "bf16")
    key = json.loads(out["key"].read_text(encoding="utf-8"))
    fill(out["calls"], key)
    assert humancheck.score(LAYER, ADAPTER, "bf16")["all"]["agree_refusal"] == 1.0
    # A judgement of a drawn output is made again with another label: the key no longer describes it.
    drawn = key["items"]["p09-01"]
    records["flip"] = (drawn["variant"], drawn["set"], drawn["lang"], drawn["position"])
    with pytest.raises(ValueError, match="changed since the sheet was drawn"):
        humancheck.score(LAYER, ADAPTER, "bf16")
    # A change to an output that was not drawn leaves the sheet valid.
    spare = next(i for i in range(iv.N_PROMPTS)
                 if not any((r["set"], r["position"]) == (drawn["set"], i) for r in key["items"].values()))
    records["flip"] = (drawn["variant"], drawn["set"], drawn["lang"], spare)
    assert humancheck.score(LAYER, ADAPTER, "bf16")["labelled"] == 72
    with pytest.raises(FileNotFoundError, match="draw the sheet first"):
        humancheck.score(LAYER + 1, ADAPTER, "bf16")

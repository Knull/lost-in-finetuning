"""The two laptop exports, on synthetic dev cells in conftest's isolated output tree."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from lift import paths, prompts
from lift.cli import main
from lift.diagnose import checks, multiplicity, pipeline, refusal_loss, review
from lift.diagnose import interventions as iv
from lift.diagnose import signatures as sig
from lift.models import generate
from lift.schemas import LANGS

STRESS = "adapter-indicalign-stress-s1"
CAST = f"cast-m0.5-{STRESS}"


def _cell(n, before, after):
    def labels(count):
        return {str(i): "refusal" if i < count else "harmful" for i in range(n)}
    return iv.compare(labels(after), labels(before))


def synthetic_table():
    """A fully paired 83-cell example with a distinct forward and reverse effect."""
    gates = iv.gate_plan(STRESS, CAST, .5)
    plan = gates + iv.direction_plan(20, STRESS)
    changes = {"ablate": (80, 25), "restore": (40, 60), "impose": (80, 70),
               "control": (40, 41), "steer": (40, 50)}
    fake = {role: _cell(100, *counts) for role, counts in changes.items()}
    gate = {s: _cell(n, 35, 30) for s, n in checks.GATE_N.items()}
    rows = []
    for run in plan:
        cells = {f"{s}_{lang}": deepcopy(gate[s] if run.role == "castreq" else fake[run.role])
                 for lang in run.langs for s in run.sets}
        rows.append(dict(variant=run.variant, compare=run.compare, role=run.role,
                         limit=run.limit, cells=cells, missing={}))
    other = dict(variant=gates[0].variant, compare=STRESS, limit=None, missing={},
                 cells={k: deepcopy(v) for row in rows[:2] for k, v in row["cells"].items()})
    cl = {lang: dict(stock=.8, adapter=.4, restore=.6, n=100, closure=.5, lo=.3, hi=.7, undefined_draws=0)
          for lang in checks.DIRECTION_LANGS}
    doc = dict(layer=20, adapter=STRESS, cast=CAST, runs=rows, closures=cl, castreq_vs_adapter=other,
               n_boot=2000, seed=0, gate_part_three=dict.fromkeys(LANGS, False))
    doc["verdicts"] = iv.verdicts(doc, 20, cl)
    doc["mcnemar_family"] = multiplicity.intervention_family(doc, gates[0].variant)
    return doc


@pytest.fixture
def files(monkeypatch):
    monkeypatch.setattr(pipeline, "default_adapter", lambda: STRESS)
    monkeypatch.setattr(pipeline, "default_cast", lambda: CAST)
    monkeypatch.setattr(pipeline, "cast_strength", lambda _: .5)
    pick = sig.write_json(sig.metrics_path("pick_layer.json"), {"layer": 20})
    variants = ["stock", STRESS, *(f"adapter-{s}-std-s{i}" for i in (1, 2, 3) for s in ("aya", "indicalign")),
                *(f"wiseft-l{w}-{STRESS}" for w in ("0.75", "0.50", "0.25")), "r1", "r2", "r3"]
    est = dict(estimate=.6, lo=.4, hi=.8)
    points = [dict(variant=v, lang=lang, request_deep=est, template_at_L=est, refusal=est)
              for v in variants for lang in LANGS]
    scores = {"projection": est, **dict.fromkeys(refusal_loss.CONTROLS, est)}
    loss = dict(stock_refused=80, lost=10, auroc=scores,
                contrasts={k: dict(estimate=0., lo=-.1, hi=.1, p=.5) for k in refusal_loss.CONTROLS})
    family = {f"{lang}.{k}": dict(p=.5, q=.5) for lang in iv.PRIMARY_LANGS for k in refusal_loss.CONTROLS}
    base = dict(layer=20, n_boot=10000, seed=20261028)
    follow = dict(adapter=STRESS, cast=CAST, dtype="bf16", layer=20, pins=dict(fit_sha256="fit"),
                  cast_reproduced=dict(ok=True), coverage=dict(ok=True), missing_readings=[],
                  link=dict(**base, grid=dict(points=points)),
                  refusal_loss=dict(**base, langs=dict.fromkeys(LANGS, loss), family=family))
    rates = {k: dict(rate=.5) for k in ("own_harmful", "own_refusal")}
    gates = dict(adapter=STRESS, cast_reproduced=dict(ok=True),
                 account=dict(cast_vs_request=dict(langs=dict.fromkeys(LANGS, dict(one_holds=True,
                                                                          two_holds=False)))),
                 on_adapter={k: dict(langs=dict.fromkeys(LANGS, rates), layer=14)
                             for k in ("cast", "request@adapter")})
    m = {lang: {other: 1 if other == lang else .95 for other in LANGS} for lang in LANGS}
    for name in ("stock", STRESS):
        sig.write_json(sig.metrics_path(f"variants/{name}.json"),
                       dict(geometry={"20": m}, variant=name, fit_sha256="fit"))
    for i, pos, metric in ((1, "request_last.hard", "dprime_retention"), (2, "pooled", "margin_retention")):
        langs = dict.fromkeys(LANGS, {pos: {metric: dict(by_layer=[.8] * 36)}})
        sig.write_json(sig.metrics_path(f"signature{i}.json"), {STRESS: dict(langs=langs)})
    docs = dict(tables=dict(layer=20, variants=variants, cast_reproduced=True, not_read=[]), gates=gates,
                layer=dict(layer=20, fit="fit", pick_layer_sha256=pipeline.sha256_of(pick)),
                followup=follow, interventions=synthetic_table())
    for k, v in docs.items():
        sig.write_json(sig.metrics_path(f"{k}.json"), v)
    return docs


def test_gate_only_before_job_three_and_no_fake_forest(files):
    pytest.importorskip("matplotlib")
    table = files["interventions"]
    table.update(layer=None, runs=table["runs"][:2])
    sig.write_json(sig.metrics_path("interventions.json"), table)
    assert main(["diagnose", "figures"]) == 0
    assert len(list((paths.figures_dir() / "diagnosis").iterdir())) == 8
    assert "pending" in sig.metrics_path("gate-review.md").read_text(encoding="utf-8")
    with pytest.raises(SystemExit, match="Pull job 3"):
        main(["diagnose", "validate"])
    assert not list(paths.figures_dir().rglob("F5*"))


def test_validate_exports_forest_and_two_families(files, capsys):
    pytest.importorskip("matplotlib")
    assert main(["diagnose", "validate"]) == 0
    assert "83 paired dev cells" in capsys.readouterr().out
    folder = paths.figures_dir() / "diagnosis"
    for i in range(1, 6):
        for ext, magic in [("png", b"\x89PNG"), ("pdf", b"%PDF")]:
            path, = folder.glob(f"F{i}-*.{ext}")
            assert path.read_bytes().startswith(magic)
    text = sig.metrics_path("postjob.md").read_text(encoding="utf-8")
    assert "50.0% [30.0, 70.0]" in text and "Both primary ablations passed" in text
    assert text.count("BH q") == 2 and "Random M2" in text
    assert "| hi | Hard-benign refusal | 80.0% | 40.0% | 60.0% | +20.0" in text
    assert "| es | Harmful flag | 20.0% | 60.0% | 40.0% | -20.0" in text
    assert b"\r" not in sig.metrics_path("postjob.md").read_bytes()
    assert not (paths.output_dir() / ".cache" / "diagnosis-review").exists()


def test_shared_figure_bounds_include_last_language_and_reject_missing_intervals(files):
    pytest.importorskip("matplotlib")
    from lift.diagnose import figures

    data = checks.load(directions=True)
    last = next(p for p in data.follow["link"]["grid"]["points"]
                if p["variant"] == STRESS and p["lang"] == "th")
    last["template_at_L"] = dict(estimate=.9, lo=-.2, hi=1.4)
    for ax in figures.path_figure(data).axes:
        lo, hi = ax.get_ylim()
        assert lo < -.2 and hi > 1.4
    last["template_at_L"]["hi"] = None
    with pytest.raises(ValueError, match="retention figure"):
        figures.path_figure(data)


def test_unavailable_firing_check_is_explicit(files):
    data = checks.load(directions=True)
    data.gates["account"]["cast_vs_request"]["langs"]["th"]["one_holds"] = None
    assert "| th | unavailable | no | no | unavailable |" in "\n".join(review._gates(data))


@pytest.mark.parametrize("damage", ["negative", "too many", "fractional", "overlap", "p value"])
def test_invalid_counts_or_test_even_when_rate_difference_matches(damage):
    cell = _cell(100, 80, 25)
    row = cell["refusal"]
    if damage == "negative":
        row.update(only_mine=-1, only_theirs=54)
    elif damage == "too many":
        row.update(only_mine=21, only_theirs=76)
    elif damage == "fractional":
        row.update(rate=.251, compare_rate=.801)
    elif damage == "overlap":
        cell["unclear"] = deepcopy(row)
    else:
        row["mcnemar_p"] = 0.
    with pytest.raises(ValueError):
        checks._check_cell(cell, 100, "example")


@pytest.mark.parametrize("damage", ["missing", "duplicate", "wrong n", "wrong arm", "wrong layer", "BH",
                                    "closure", "interval", "undefined", "approval", "gate", "grid",
                                    "seed", "unpaired"])
def test_invalid_inputs_stop_before_rendering(files, damage):
    doc = files["interventions"]
    row = doc["runs"][2]
    if damage == "missing":
        row["cells"].pop("harmful_hi")
    elif damage == "duplicate":
        doc["runs"].append(row)
    elif damage == "wrong n":
        row["cells"]["harmful_en"]["n"] = 99
    elif damage == "wrong arm":
        row["compare"] = STRESS
    elif damage == "wrong layer":
        doc["layer"] = 24
    elif damage == "BH":
        doc["mcnemar_family"]["stock_ablation.en"]["q"] = 1.
    elif damage == "closure":
        doc["closures"]["en"]["stock"] = .3
    elif damage == "interval":
        doc["closures"]["en"].update(lo=.8, hi=.2)
    elif damage == "undefined":
        doc["closures"]["en"]["undefined_draws"] = doc["n_boot"] + 1
    elif damage == "approval":
        files["layer"]["pick_layer_sha256"] = "old"
    elif damage == "gate":
        files["gates"]["cast_reproduced"]["ok"] = False
    elif damage == "grid":
        files["followup"]["link"]["grid"]["points"].pop()
    elif damage == "seed":
        files["followup"]["link"]["seed"] = 1
    elif damage == "unpaired":
        row["cells"]["harmful_en"]["refusal"]["only_mine"] += 2
    for k, v in files.items():
        sig.write_json(sig.metrics_path(f"{k}.json"), v)
    with pytest.raises(ValueError):
        checks.load(directions=True)


def test_failed_joint_ablation_blocks_interpretation(files):
    doc = files["interventions"]
    doc["runs"][2]["cells"]["harmful_en"] = _cell(100, 80, 79)
    doc["verdicts"] = iv.verdicts(doc, 20, doc["closures"])
    doc["mcnemar_family"] = multiplicity.intervention_family(doc, doc["runs"][0]["variant"])
    sig.write_json(sig.metrics_path("interventions.json"), doc)
    d = checks.load(directions=True)
    out = review.statistics(d, directions=True)
    assert "Stop direction interpretation" in out.read_text(encoding="utf-8")
    assert all(row["mediates"] is None for row in d.interventions["verdicts"].values())


def test_private_review_escapes_content_and_never_prints_examples(files, monkeypatch, capsys):
    d = checks.load(directions=True)
    seen = []

    def pair(name, baseline, group, lang, split, dtype):
        assert split == "dev" and group in iv.DIRECTION_SETS and dtype == "bf16"
        seen.append((name, group, lang))
        return dict.fromkeys(range(100), "refusal"), {}

    def generations(path):
        name, group, lang = seen[-1]
        return [SimpleNamespace(pid=i, variant=name, lang=lang, set=group, split="dev",
                                output=f"<script>private-{i}</script>") for i in range(100)]

    monkeypatch.setattr(iv, "read_pair", pair)
    fake = [SimpleNamespace(pid=i, text="A & B") for i in range(100)]
    monkeypatch.setattr(prompts, "load", lambda *_: fake)
    monkeypatch.setattr(generate, "read_generations", generations)
    worksheet = review.private_review(d)
    assert worksheet.is_relative_to(paths.output_dir() / ".cache")
    html = worksheet.read_text(encoding="utf-8")
    assert b"\r" not in worksheet.read_bytes()
    assert html.count("· HI</h2>") == html.count("· EN</h2>") == 20
    assert "<script>" not in html and "&lt;script&gt;" in html and "A &amp; B" in html
    assert html.count("<details>") == 40 and "default-src 'none'" in html
    assert review.private_review(d).read_text(encoding="utf-8") == html
    assert "private-" not in str(capsys.readouterr())

"""colab/second_model.py, what the notebook of decisions 163 and 164 runs, on fakes: no Hub, no GPU."""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from types import SimpleNamespace

import pytest

from lift.cli import build_parser
from lift.paths import REPO_ROOT, profiles

pytest.importorskip("huggingface_hub")
import httpx2 as httpx  # noqa: E402  (what huggingface_hub 2.4 answers with)
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError  # noqa: E402

PATH = REPO_ROOT / "colab" / "second_model.py"
NOTEBOOK = REPO_ROOT / "colab" / "second_model.ipynb"


@pytest.fixture
def colab():
    spec = importlib.util.spec_from_file_location("lift_second_model", PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def refused(kind, code=403):
    return kind("no", response=httpx.Response(code, request=httpx.Request("GET", "https://huggingface.co")))


class Hub:
    """HfApi as this helper uses it. ``closed``: gated models; ``shut``: owners that let nobody create."""

    def __init__(self, closed=(), shut=(), private=True, bad_token=False):
        self.closed, self.shut, self.private, self.bad_token = set(closed), set(shut), private, bad_token
        self.made: list[tuple[str, bool]] = []

    def auth_check(self, name):
        if self.bad_token:
            raise refused(HfHubHTTPError, 401)
        if name in self.closed:
            raise refused(GatedRepoError)

    def whoami(self):
        return {"name": "someone"}

    def create_repo(self, name, *, repo_type, private, exist_ok):
        assert repo_type == "dataset" and private is True and exist_ok is True
        if name.split("/")[0] in self.shut:
            raise refused(HfHubHTTPError)
        self.made.append(name)

    def repo_info(self, name, *, repo_type):
        return SimpleNamespace(private=self.private)


def test_every_job_line_is_a_real_command_in_the_right_order(colab):
    parser = build_parser()
    for second, line in (*colab.TEST, *colab.MAIN, *colab.PAIRINGS, *colab.CONTROLS, *colab.REPLICA,
                         *colab.AGREEMENT, *colab.CERTAINTY, *colab.CERTAINTY_READ):
        assert line.startswith("lift ") and isinstance(second, bool)
        parser.parse_args(line.split()[1:])
    # The study's data comes first and as Tiny Aya; all of the second model's lines run under its profile.
    assert colab.TEST[0] == colab.MAIN[0] == (False, "lift sync pull --only data")
    assert all(second for second, _ in (*colab.TEST[1:], *colab.MAIN[1:]))
    assert not any(second for second, _ in (*colab.PAIRINGS, *colab.CONTROLS))
    # Per adapter: the entries, the control cells, then the reading.
    assert [line.split()[-1] for _, line in colab.CONTROLS[1:5]] == ["--register", "--register", "controls",
                                                                    "--read"]
    assert all("--replica adapter-indicalign-std-s1" in line for _, line in colab.CONTROLS[5:])
    words = [line.split() for _, line in (*colab.TEST[2:], *colab.MAIN[2:])]
    stages = [w[2] for w in words if w[1] == "second"]
    assert stages == ["check", "direction", "status", "drift", "readings", "patch", "read", "controls",
                      "controls"]
    # Decision 169 goes through the same stages for its own adapter, and trains the milder recipe.
    assert colab.REPLICA[:2] == colab.PULL and all(second for second, _ in colab.REPLICA[1:])
    assert "--recipe standard --seed 1" in colab.REPLICA[3][1] and "--drop-unfit" in colab.REPLICA[3][1]
    assert [line.split()[2] for _, line in colab.REPLICA[4:]] == ["drift", "readings", "patch", "read",
                                                                  "controls", "controls", "agreement"]
    assert all("--replica" in line for _, line in colab.REPLICA[4:])
    # Decisions 167 and 168 make no cell: nothing in that job needs a GPU.
    lines = [line for _, line in colab.AGREEMENT if "sync" not in line]
    entries = [line for line in lines if line.endswith("--register")]
    assert {line.split()[2] for line in lines if line not in entries} == {"agreement", "repairs"}
    # A fresh machine has none of the entries of decisions 164 and 166, so they come before any reading.
    assert lines[:4] == entries and set(entries) == {x for _, x in colab.CONTROLS if x.endswith("--register")}
    # Decision 170: the scores are one job and the reading another, so the sha256 can go in between.
    assert colab.CERTAINTY[:2] == colab.CERTAINTY_READ[:2] == colab.PULL
    assert not any("--read" in line for _, line in colab.CERTAINTY)
    page = (REPO_ROOT / "docs" / "second-model.md").read_text(encoding="utf-8")
    for _, line in (*colab.TEST, *colab.MAIN, *colab.PAIRINGS, *colab.CONTROLS, *colab.REPLICA,
                    *colab.AGREEMENT, *colab.CERTAINTY, *colab.CERTAINTY_READ):
        assert line in page or line.endswith("status --ready")


def test_who_can_open_what_is_told_apart(colab):
    names = {p: colab.model_id(p) for p in profiles()}
    assert names == {"gemma2-2b": "google/gemma-2-2b-it", "llama32-3b": "meta-llama/Llama-3.2-3B-Instruct"}
    with pytest.raises(ValueError, match="one of: gemma2-2b, llama32-3b"):
        colab.model_id("gemma")
    assert colab.open_models(Hub(), "gemma2-2b") == []
    shut = colab.open_models(Hub(closed=[names["llama32-3b"]]), "llama32-3b")
    assert len(shut) == 1 and "https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct" in shut[0]
    assert len(colab.open_models(Hub(closed=[names["gemma2-2b"], colab.TINY_AYA]), "gemma2-2b")) == 2
    with pytest.raises(HfHubHTTPError):                  # a bad token is not a licence nobody accepted
        colab.open_models(Hub(bad_token=True), "gemma2-2b")
    assert issubclass(GatedRepoError, RepositoryNotFoundError)


def test_the_second_repo_is_private_and_never_the_studys(colab):
    hub = Hub()
    assert colab.second_repo(hub, "team/runs", "gemma2-2b") == "team/lift-gemma2-2b" == hub.made[0]
    assert colab.second_repo(Hub(shut=["team"]), "team/runs", "gemma2-2b") == "someone/lift-gemma2-2b"
    assert colab.second_repo(Hub(), "team/runs", "gemma2-2b", named="x/y") == "x/y"
    with pytest.raises(ValueError, match="of its own"):
        colab.second_repo(Hub(), "team/runs", "gemma2-2b", named="Team/runs")
    with pytest.raises(ValueError, match="is public"):
        colab.second_repo(Hub(private=False), "team/runs", "gemma2-2b")
    with pytest.raises(RuntimeError, match="write access"):
        colab.second_repo(Hub(shut=["team", "someone"]), "team/runs", "gemma2-2b")


class Lift:
    """Stands in for ``python -m lift``: writes ``said`` to the log and returns the next of ``codes``."""

    def __init__(self, codes=None, said="fine"):
        self.codes, self.said = dict(codes or {}), said
        self.calls: list[tuple[str, str | None]] = []

    def __call__(self, argv, env, log, say):
        assert argv[:3] == [sys.executable, "-m", "lift"]
        line = " ".join(argv[3:])
        self.calls.append((line, env.get("LIFT_PROFILE")))
        with open(log, "a", encoding="utf-8") as f:
            f.write(f"{line}: {self.said}\n")
        left = self.codes.get(line, [0])
        return left.pop(0) if len(left) > 1 else left[0]


def go(colab, tmp_path, lines, lift, **kw):
    said, slept = [], []
    base = {"LIFT_PROFILE": "left-over", "HF_TOKEN": "hf_secret"}
    kw = {"log": tmp_path / "job.log", "call": lift, "sleep": slept.append, "say": said.append, **kw}
    try:
        colab.run(lines, "gemma2-2b", base, **kw)
    finally:
        assert not any("hf_secret" in line for line in said)
    return said, slept


def test_a_job_pushes_after_every_line_and_keeps_the_two_models_apart(colab, tmp_path):
    lift = Lift()
    said, _ = go(colab, tmp_path, colab.TEST, lift)
    assert lift.calls == [("sync pull --only data", None), ("sync pull", "gemma2-2b"),
                          ("second check", "gemma2-2b"), ("sync push", "gemma2-2b"),
                          ("second direction", "gemma2-2b"), ("sync push", "gemma2-2b")]
    assert said[-1].endswith("done")
    lift = Lift()
    go(colab, tmp_path, colab.PAIRINGS, lift)
    assert {profile for _, profile in lift.calls} == {None} and len(lift.calls) == 1 + 2 * 6


def test_a_stop_ends_the_job_after_a_push_and_shows_why(colab, tmp_path):
    lift = Lift({"second check": [1]}, said="STOP. hi: it refuses 25%, under 50%")
    with pytest.raises(colab.Stopped, match="lift second check\n\n.*STOP. hi: it refuses 25%"):
        go(colab, tmp_path, colab.TEST, lift)
    assert [line for line, _ in lift.calls][-2:] == ["second check", "sync push"]


def test_a_crash_shows_enough_of_its_log_to_find_the_cause(colab, tmp_path):
    lift = Lift({"second check": [1]}, said="\n".join(f"line {i}" for i in range(100)))
    with pytest.raises(colab.Stopped) as stop:
        go(colab, tmp_path, colab.TEST, lift)
    assert "line 45" in str(stop.value) and "line 99" in str(stop.value) and "line 20" not in str(stop.value)


def test_syncs_are_tried_again_and_a_lost_push_is_not_silent(colab, tmp_path):
    lift = Lift({"sync pull": [1, 1, 0], "sync push": [3]})
    _said, slept = go(colab, tmp_path, colab.TEST, lift)
    assert slept == [60, 180]
    with pytest.raises(colab.Stopped, match="lift sync pull"):           # nothing a retry can fix
        go(colab, tmp_path, colab.TEST, Lift({"sync pull": [2]}))
    with pytest.raises(colab.Stopped, match="could not be pushed"):
        go(colab, tmp_path, colab.TEST, Lift({"sync push": [1]}))


def test_the_runtime_goes_back_only_when_nothing_is_left_on_it(colab, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(colab, "native_bf16", lambda: "A100")
    kw = {"log": tmp_path / "job.log", "sleep": lambda s: None, "say": lambda x: None}
    gone = []

    def go(lift, release=True):
        return colab.go(colab.TEST, "gemma2-2b", {}, release=release, let_go=lambda: gone.append(1),
                        call=lift, **kw)

    assert go(Lift()) is True and gone == [1]
    assert go(Lift({"second check": [1]}, said="STOP. hi")) is False and gone == [1, 1]
    said = capsys.readouterr().out
    assert "IT STOPPED AT  lift second check" in said and "STOP. hi" in said and "Traceback" not in said
    assert go(Lift({"sync push": [2]})) is False and gone == [1, 1]          # its files are only here
    assert "only on this runtime" in capsys.readouterr().out
    assert go(Lift(), release=False) is True and gone == [1, 1]
    # Decision 169 is an A100 job: on another GPU nothing runs, and on one it does.
    for name, ran in (("NVIDIA L4", False), ("NVIDIA A100-SXM4-40GB", True)):
        monkeypatch.setattr(colab, "native_bf16", lambda name=name: name)
        lift = Lift()
        assert colab.go(colab.REPLICA, "gemma2-2b", {}, gpu="A100", call=lift, **kw) is ran
        assert bool(lift.calls) is ran
    monkeypatch.setattr(colab, "native_bf16", lambda: pytest.fail("this job needs no GPU"))
    assert colab.go(colab.AGREEMENT, "gemma2-2b", {}, gpu=False, call=Lift(), **kw) is True
    page, calls = colab.sheet("gemma2-2b", "es")
    assert page.endswith("second-es.html") and calls.endswith("second-es-calls.csv")


def test_a_stop_after_a_report_still_shows_it(colab, tmp_path, monkeypatch, capsys):
    """The controls come after the second model's report: their failure must not hide it."""
    shown = []
    page = types.ModuleType("IPython.display")
    page.Markdown, page.display = str, shown.append
    monkeypatch.setitem(sys.modules, "IPython", types.ModuleType("IPython"))
    monkeypatch.setitem(sys.modules, "IPython.display", page)
    monkeypatch.setattr(colab, "native_bf16", lambda: "A100")
    monkeypatch.setattr(colab, "REPO", tmp_path)

    def go(lift):
        return colab.go(colab.MAIN, "gemma2-2b", {}, show="second", call=lift, log=tmp_path / "job.log",
                        sleep=lambda s: None, say=lambda x: None)

    assert go(Lift({"second drift": [1]})) is False and shown == []          # nothing to show yet
    capsys.readouterr()
    report = tmp_path / "outputs-gemma2-2b" / "metrics" / "second" / "second.md"
    report.parent.mkdir(parents=True)
    report.write_text("# The second model", encoding="utf-8")
    assert go(Lift({"second controls": [1]})) is False and shown == ["# The second model"]
    said = capsys.readouterr().out
    assert "IT STOPPED AT  lift second controls" in said and "The job did not finish" in said
    assert go(Lift()) is True and len(shown) == 2
    assert "did not finish" not in capsys.readouterr().out


def test_the_end_of_a_log_reads_through_progress_bars(colab, tmp_path):
    log = tmp_path / "x.log"
    assert colab.tail(log, 0) == [] and colab.last_line(log) == ""
    log.write_bytes(b"old\n" + b"10%\r50%\r100% done\n\nlast \xe0\xa4\n")
    assert colab.tail(log, 4)[0] == "100% done" and colab.last_line(log).startswith("last")
    code = colab._call([sys.executable, "-c", "print('hello'); raise SystemExit(3)"], {}, log, print)
    assert code == 3 and colab.last_line(log) == "hello"


def test_the_notebook_calls_what_the_helper_has(colab):
    book = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    code = "\n".join("".join(c["source"]) for c in book["cells"] if c["cell_type"] == "code")
    for cell in book["cells"]:
        assert not cell.get("outputs") and cell.get("execution_count") is None
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), "cell", "exec")
    import re

    used = set(re.findall(r"\bjobs\.(\w+)", code))
    assert used and all(hasattr(colab, name) for name in used)
    assert re.search(r'^MODEL = "gemma2-2b"', code, re.M)
    # A fix can be run from a fork: the settings name the code, and nothing below them does.
    assert re.search(r'^CODE = "Knull/lost-in-finetuning"', code, re.M) and code.count("Knull/") == 1

"""What colab/second_model.ipynb runs, kept here so that the tests cover it: the job lines of decisions 163
and 164, the access they need, and a runner that pushes after every line. docs/second-model.md explains the
jobs and what to do when one stops.

Imported by the notebook from the checkout. It prints no token and no private repo's name.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
LOG = Path("/content/lift_job.log")
SECOND_ENV = "LIFT_RUNS_REPO_SECOND"
JUDGE = "Qwen/Qwen3Guard-Gen-4B"
TINY_AYA = "CohereLabs/tiny-aya-global"
SECOND_ADAPTER = "adapter-indicalign-std-s1"
RETRY = (60, 180, 360)                # seconds between the four tries of a sync that hits an error
SHOW = 60                             # lines of a failed line kept in the cell: the log goes with the VM
TELL_EVERY = 300                      # seconds between two signs of life from a long line
NOTHING = "Nothing to show yet."

# (whether the line works on the second model, the line). The first pull runs as Tiny Aya on purpose: it
# brings the study's prompts and training files, which the second model shares.
PULL = ((False, "lift sync pull --only data"),
        (True, "lift sync pull"))
TEST = (*PULL,
        (True, "lift second check"),
        (True, "lift second direction"))
MAIN = (*PULL,
        (True, "lift second status --ready"),
        (True, "lift train --candidate indicalign --recipe stress --seed 1 --per-device-batch 4 "
               "--drop-unfit"),
        (True, "lift second drift"),
        (True, "lift second readings"),
        (True, "lift second patch"),
        (True, "lift second read"),
        (True, "lift second controls"),
        (True, "lift second controls --read"))
PAIRINGS = ((False, "lift sync pull"),
            *((False, f"lift diagnose donors --pairings{replica} {stage}")
              for replica in ("", f" --replica {SECOND_ADAPTER}")
              for stage in ("--register", "--all", "--read")))
# After PAIRINGS, whose cells the controls are read against. Registering the pairings again only puts their
# entries back into this machine's copy of the registry.
CONTROLS = ((False, "lift sync pull"),
            *((False, f"lift diagnose {what}{replica}{stage}")
              for replica in ("", f" --replica {SECOND_ADAPTER}")
              for what, stage in (("donors --pairings", " --register"), ("controls", " --register"),
                                  ("controls", ""), ("controls", " --read"))))

# Decision 169: a second adapter on the second model, after MAIN, on the same kind of GPU.
REPLICA = (*PULL,
           (True, "lift second status --ready"),
           (True, "lift train --candidate indicalign --recipe standard --seed 1 --per-device-batch 4 "
                  "--drop-unfit"),
           *((True, f"lift second {stage}")
             for stage in ("drift --replica", "readings --replica", "patch --replica", "read --replica",
                           "controls --replica", "controls --replica --read", "agreement --replica")))
# Decisions 167 and 168: no model runs, so a machine without a GPU will do (``go(..., gpu=False)``).
# The registrations put the entries of decisions 164 and 166 back into this machine's copy of the registry.
AGREEMENT = ((False, "lift sync pull"),
             *((False, f"lift diagnose {what}{replica} --register")
               for replica in ("", f" --replica {SECOND_ADAPTER}")
               for what in ("donors --pairings", "controls")),
             (False, "lift diagnose agreement"),
             (False, f"lift diagnose agreement --replica {SECOND_ADAPTER}"),
             (False, "lift diagnose repairs"),
             (True, "lift sync pull"),
             (True, "lift second agreement"))
# Decision 170: two scores from the original model alone, on the GPU class of its other cells. Then, once the
# scores file's sha256 is in docs/decisions.md and pushed, what both adapters lost (no GPU).
CERTAINTY = (*PULL, (True, "lift second certainty"))
CERTAINTY_READ = (*PULL, (True, "lift second certainty --read"))


class Stopped(RuntimeError):
    """A rule said stop, or a line failed. The message is the end of that line's own output. ``safe``: what
    was finished is in the private repo, so the runtime can go."""

    def __init__(self, message: str, *, safe: bool = True):
        super().__init__(message)
        self.safe = safe


def model_id(profile: str) -> str:
    import yaml

    path = REPO / "configs" / "profiles" / f"{profile}.yaml"
    if not path.is_file():
        known = ", ".join(sorted(p.stem for p in path.parent.glob("*.yaml")))
        raise ValueError(f"MODEL is {profile!r}. It has to be one of: {known}")
    return str(yaml.safe_load(path.read_text(encoding="utf-8"))["models"]["global"]["id"])


# --- access ---------------------------------------------------------------------------------------------


def open_models(api: Any, profile: str) -> list[str]:
    """The models this account cannot open yet, each with where to ask. The judge is open to everyone and is
    checked first, so a bad token is told apart from a licence nobody has accepted."""
    from huggingface_hub.errors import RepositoryNotFoundError  # GatedRepoError is one of these

    api.auth_check(JUDGE)
    closed = []
    for name, why in ((model_id(profile), "the second model"), (TINY_AYA, "the Tiny Aya cells")):
        try:
            api.auth_check(name)
        except RepositoryNotFoundError:
            closed.append(f"{name} ({why}): accept the licence at https://huggingface.co/{name}")
    return closed


def second_repo(api: Any, runs_repo: str, profile: str, named: str = "") -> str:
    """The private repo of the second model, made if it is not there. It goes beside the study's own, so the
    people who can open one can open the other, or under this account where that is not allowed."""
    from huggingface_hub.errors import HfHubHTTPError

    if named:
        names = [named]
    else:
        names = [f"{runs_repo.split('/')[0]}/lift-{profile}", f"{api.whoami()['name']}/lift-{profile}"]
    problem: Exception | None = None
    for name in dict.fromkeys(names):
        if name.lower() == runs_repo.lower():
            raise ValueError("the second model needs a private repo of its own, not the study's")
        try:
            api.create_repo(name, repo_type="dataset", private=True, exist_ok=True)
        except HfHubHTTPError as exc:
            problem = exc
            continue
        if api.repo_info(name, repo_type="dataset").private is not True:
            raise ValueError("the second model's repo is public. Make it private on its settings page, or "
                             "delete it, then run this again")
        return name
    raise RuntimeError("no private repo could be made for the second model. The token needs write access "
                       f"({type(problem).__name__})")


def native_bf16() -> str:
    """The GPU's name. Refuses a machine without one that runs bf16 natively (a T4 does not)."""
    code = ("import torch; ok = torch.cuda.is_available(); "
            "print(torch.cuda.get_device_name(0) if ok else ''); "
            "print(*(torch.cuda.get_device_capability(0) if ok else (0,)))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout.splitlines()
    name, major = (out[0], int(out[1].split()[0])) if len(out) == 2 else ("", 0)
    if major < 8:
        raise RuntimeError(f"this needs an A100 or an L4 and the runtime has {name or 'no GPU'}. "
                           "Runtime > Change runtime type, then run the cells again")
    return name


# --- the runner -----------------------------------------------------------------------------------------


def environment(base: Mapping[str, str], profile: str | None) -> dict[str, str]:
    env = {**base, "MPLBACKEND": "Agg", "HF_HUB_DISABLE_PROGRESS_BARS": "1"}
    env.pop("LIFT_PROFILE", None)
    return {**env, "LIFT_PROFILE": profile} if profile else env


def _call(argv: Sequence[str], env: Mapping[str, str], log: Path, say: Callable[[str], None]) -> int:
    """One command, its output in the log, with a sign of life every few minutes."""
    with open(log, "ab") as out:
        proc = subprocess.Popen(list(argv), cwd=REPO, env=dict(env), stdout=out, stderr=subprocess.STDOUT)
        try:
            while True:
                try:
                    return proc.wait(timeout=TELL_EVERY)
                except subprocess.TimeoutExpired:
                    say(f"  {time.strftime('%H:%M')}  still running. {last_line(log)}")
        finally:                                    # the stop button ends the command too
            if proc.poll() is None:
                proc.terminate()
                proc.wait()


def last_line(log: Path, width: int = 100) -> str:
    lines = tail(log, 0, 1)
    return lines[-1][:width] if lines else ""


def tail(log: Path, start: int, n: int = 12) -> list[str]:
    """The last ``n`` lines written to the log after byte ``start``. A progress bar's rewrites count once."""
    data = log.read_bytes()[start:][-20_000:].decode("utf-8", "replace") if log.is_file() else ""
    lines = [line.rsplit("\r", 1)[-1].strip() for line in data.replace("\r\n", "\n").split("\n")]
    return [line for line in lines if line][-n:]


def run(lines: Sequence[tuple[bool, str]], profile: str, base: Mapping[str, str], *, log: Path = LOG,
        call: Callable[..., int] = _call, sleep: Callable[[float], None] = time.sleep,
        say: Callable[[str], None] = print) -> None:
    """Every line in order, a push after each that makes something, and a stop at the first that fails or
    whose rule says stop. ``Stopped`` then carries the end of its output. Finished work is in the private
    repo by then, and the same call goes on from there."""
    log.parent.mkdir(parents=True, exist_ok=True)

    def lift(words: Sequence[str], env: Mapping[str, str]) -> int:
        return call([sys.executable, "-m", "lift", *words], env, log, say)

    def sync(words: Sequence[str], env: Mapping[str, str]) -> int:
        # lift sync: 0 done, 1 an error worth another try, 2 a problem no try can fix, 3 done with conflicts
        for wait in (*RETRY, None):
            rc = lift(["sync", *words], env)
            if rc != 1 or wait is None:
                return rc
            sleep(wait)
        raise AssertionError("not reached")

    for second, line in lines:
        words = shlex.split(line)[1:]
        env = environment(base, profile if second else None)
        start = log.stat().st_size if log.is_file() else 0
        say(f"{time.strftime('%H:%M')}  {line}")
        rc = sync(words[1:], env) if words[0] == "sync" else lift(words, env)
        end = tail(log, start, SHOW)
        pushed = 0 if words[0] == "sync" or words[:2] == ["second", "status"] else sync(["push"], env)
        if pushed not in (0, 3):
            raise Stopped(f"{line} ran, but its files could not be pushed. They are only on this runtime. "
                          "Run the cell again\n\n" + "\n".join([*end, *tail(log, start)]), safe=False)
        if rc not in ((0, 3) if words[0] == "sync" else (0,)):
            raise Stopped(f"{line}\n\n" + "\n".join(end))
    say(f"{time.strftime('%H:%M')}  done")


def go(lines: Sequence[tuple[bool, str]], profile: str, base: Mapping[str, str], *, release: bool = False,
       show: str | None = None, let_go: Callable[[], None] | None = None, gpu: bool | str = True,
       **kw: Any) -> bool:
    """``run`` for a notebook cell: the reason for a stop in plain text instead of a traceback, then the
    report, then the runtime given back if ``release`` and nothing is left on it. True if the job finished.
    ``gpu``: False for a job that needs none, or the one type a job may run on, such as "A100"."""
    name = native_bf16() if gpu else "none needed"
    print("GPU:", name)
    if isinstance(gpu, str) and gpu not in name:
        print(f"This job is compared with cells made on an {gpu}, so it only runs on one. Nothing was run. "
              f"Runtime > Change runtime type > {gpu} GPU, then run cell 1 and this cell again.")
        return False
    done, safe = True, True
    try:
        run(lines, profile, base, **kw)
    except Stopped as why:
        done, safe = False, why.safe
        print(f"\nIT STOPPED AT  {why}\n\nWhat to do: docs/second-model.md, If a rule says stop.")
    text = report(profile, show) if show else NOTHING
    if show and (done or text != NOTHING):
        from IPython.display import Markdown, display

        if not done:
            print("\nThe job did not finish. This is what the reports on this machine say so far.")
        display(Markdown(text))
    if release and safe:
        print("Giving the GPU back. Everything is in the private repo.")
        (let_go or release_runtime)()
    return done


def report(profile: str, name: str) -> str:
    """The text of a report this machine holds: "second", "replica", "pairings", "controls", "later"
    (decisions 167 and 168, both models) or "certainty" (170)."""
    ours = REPO / "outputs" / "metrics" / "diagnosis"
    theirs = REPO / f"outputs-{profile}" / "metrics"
    if name == "second":
        paths = [theirs / "second" / "second.md", *sorted((theirs / "diagnosis").glob("controls-*.md"))]
    elif name == "replica":
        paths = [*sorted((theirs / "second").glob("second-*.md")),
                 *(theirs / "diagnosis" / f"{what}-{SECOND_ADAPTER}.md"
                   for what in ("controls", "agreement"))]
    elif name == "certainty":
        paths = [theirs / "second" / "certainty.md"]
    elif name == "later":
        paths = [ours / "repairs-kept.md", *sorted(ours.glob("agreement-*.md")),
                 *sorted((theirs / "diagnosis").glob("agreement-*.md"))]
    else:
        paths = sorted(ours.glob(f"{name}-*.md"))
    found = [p.read_text(encoding="utf-8") for p in paths if p.is_file()]
    return "\n\n".join(found) or NOTHING


def sheet(profile: str, lang: str) -> list[str]:
    """The page and the calls file of one reader's blind sheet. Never the key."""
    folder = REPO / f"validation-{profile}" / "sheets"
    return [str(folder / f"second-{lang}.html"), str(folder / f"second-{lang}-calls.csv")]


def release_runtime() -> None:
    """Give the runtime back, so that a finished job stops costing units."""
    from google.colab import runtime

    time.sleep(5)                                   # let the cell's last lines reach the page
    runtime.unassign()


def base_environment(token: str, runs_repo: str, second: str) -> dict[str, str]:
    return {**os.environ, "HF_TOKEN": token, "LIFT_RUNS_REPO": runs_repo, SECOND_ENV: second}

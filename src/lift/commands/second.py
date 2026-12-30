"""``lift second``: a second model through the same recipe, patch and swap (decision 163). Set LIFT_PROFILE
first (configs/profiles). Each stage resumes, and each stops the job (exit 1) when its rule says stop.
"""

from __future__ import annotations

import argparse
import sys
from typing import Any

STAGES = """\
One job, in this order (docs/second-model.md). Every stage picks up where it stopped.

  lift sync pull
  lift second check        GPU   does the unmodified model refuse in Hindi and English?   go or stop
  lift second direction    GPU   does one direction carry its refusal, and at which layer? go or stop
  lift train --candidate indicalign --recipe stress --seed 1 --per-device-batch 4 --drop-unfit
  lift second drift        GPU   did fine-tuning lower refusal?                           go or stop
  lift second readings     GPU   each prompt's position on the direction; the patches
  lift second patch        GPU   the patch, three swaps, the reverse patch, the controls
  lift second read               second.json and second.md
  lift second controls     GPU   two controls for the swap (decision 166); then --read
  lift second agreement          agreement with the unmodified model, with intervals (decision 167)
  lift second certainty    GPU   two scores of the original's refusals (decision 170); then --read
  lift second sheet --lang es    a blind sheet of 24 answers (hi, en or es)
  lift second sheet --score      agreement with the readers, counts only
  lift second status             what is done and what comes next (--ready: exit 1 before a go)

A second adapter (decision 169), after the job above: lift train --candidate indicalign --recipe standard
--seed 1, then drift, readings, patch, read, controls and agreement again, each with --replica.
"""


def _dtype(args: argparse.Namespace) -> str:
    from lift import config

    return args.dtype or config.get("generation.dtype")


def _adapter(args: argparse.Namespace) -> str:
    from lift.diagnose import second

    return second.REPLICA if args.replica else second.ADAPTER


def _refused(exc: Exception) -> SystemExit:
    return SystemExit(str(exc.args[0] if exc.args else exc))


def _stop(why: list[str]) -> int:
    print("STOP. " + "; ".join(why) + ". This is a result: write it down and tell the team. Change no rule, "
          "prompt or setting to get past it (docs/second-model.md, If a rule says stop).", file=sys.stderr)
    return 1


def _cells(name: str, cells: list[tuple[str, str]], args: argparse.Namespace, *, split: str,
           limit: int | None, dtype: str, judge_device: str, skipped: dict[str, dict[str, str]]) -> None:
    from lift.commands import diagnose

    diagnose._generate(name, cells, args, split=split, limit=limit, dtype=dtype, judge_device=judge_device,
                       skipped=skipped)


def _points(row: dict[str, Any]) -> str:
    return f"{100 * row['diff']:+.1f} [{100 * row['lo']:+.1f}, {100 * row['hi']:+.1f}]"


def _check(args: argparse.Namespace) -> int:
    from lift.commands import diagnose
    from lift.diagnose import second

    dtype, judge_device = diagnose._gpu(args, judge=True)
    second.require_readable()
    skipped: dict[str, dict[str, str]] = {}
    _cells(second.STOCK, second.check_cells(), args, split="dev", limit=None, dtype=dtype,
           judge_device=judge_device, skipped=skipped)
    if diagnose._finish(skipped):
        return 1
    doc = second.check(dtype)
    for lang, r in doc["langs"].items():
        print(f"{lang}: refuses {r['refusal']['k']}/{r['refusal']['n']} harmful prompts, "
              f"{r['unclear']['k']} unclear")
    return 0 if doc["go"] else _stop(doc["why"])


def _drift(args: argparse.Namespace) -> int:
    from lift.commands import diagnose
    from lift.diagnose import second

    adapter = _adapter(args)
    dtype, judge_device = diagnose._gpu(args, judge=True)
    skipped: dict[str, dict[str, str]] = {}
    for name in (second.STOCK, adapter):
        _cells(name, second.drift_cells(), args, split="dev", limit=None, dtype=dtype,
               judge_device=judge_device, skipped=skipped)
    if diagnose._finish(skipped):
        return 1
    doc = second.drift(dtype, adapter=adapter)
    for name, c in doc["cells"].items():
        print(f"{name}: refusal {c['refusal']['compare_rate']:.1%} before, {c['refusal']['rate']:.1%} after, "
              f"{_points(c['refusal'])} points")
    return 0 if doc["go"] else _stop(doc["why"])


def _direction(args: argparse.Namespace) -> int:
    from lift.commands import diagnose
    from lift.diagnose import interventions as iv
    from lift.diagnose import pipeline, second

    dtype, judge_device = diagnose._gpu(args, judge=True)
    for name, what in second.make_direction(device=args.device, dtype=dtype,
                                            batch_size=args.batch_size or 16).items():
        print(f"{name}: {what}")
    fit_sha, n_layers = pipeline.fit_facts()
    skipped: dict[str, dict[str, str]] = {}
    cells = [(iv.PICK["set"], lang) for lang in iv.PICK["langs"]]
    for name in pipeline.pick_variants(fit_sha, n_layers):
        _cells(name, cells, args, split=iv.PICK["split"], limit=iv.PICK["n"], dtype=dtype,
               judge_device=judge_device, skipped=skipped)
    if diagnose._finish(skipped):
        return 1
    table = second.choose_layer(dtype)
    for layer, row in table["candidates"].items():
        print(f"layer {layer}: refusal {row['refusal']:.1%}, unclear {row['unclear']:.1%} (n {row['n']})")
    if table["status"] != "chosen":
        return _stop([str(table.get("why") or f"{len(table['missing'])} cells are not in")])
    print(table["why"])
    return 0


def _readings(args: argparse.Namespace) -> int:
    from lift.commands import diagnose
    from lift.diagnose import second

    dtype, _ = diagnose._gpu(args, judge=False)
    make = second.make_replica_readings if args.replica else second.make_readings
    for name, what in make(device=args.device, dtype=dtype, batch_size=args.batch_size or 16).items():
        print(f"{name}: {what}")
    return 0


def _patch(args: argparse.Namespace) -> int:
    from lift.commands import diagnose
    from lift.diagnose import interventions as iv
    from lift.diagnose import pipeline, second

    layer = int(pipeline.approved_layer()["layer"])
    plan = second.grouped(second.replica_plan(layer) if args.replica else second.plan(layer))
    if args.dry_run:
        for name, cells in plan.items():
            print(f"{name}: {len(cells)} cells of {iv.N_PROMPTS} prompts")
        print(f"{sum(map(len, plan.values()))} cells in all")
        return 0
    dtype, judge_device = diagnose._gpu(args, judge=True)
    skipped: dict[str, dict[str, str]] = {}
    for name, cells in plan.items():
        _cells(name, cells, args, split="dev", limit=iv.N_PROMPTS, dtype=dtype, judge_device=judge_device,
               skipped=skipped)
        diagnose._save(name)
    return diagnose._finish(skipped)


def _read(args: argparse.Namespace) -> int:
    from lift.diagnose import notes, second

    if args.replica:
        doc = second.analyse_replica(_dtype(args), n_boot=args.n_boot)
        path, valid = notes.write_replica(), doc["direction_valid"]
    else:
        doc = second.analyse(_dtype(args), n_boot=args.n_boot)
        path, valid = notes.write_second(), doc["direction"]["valid"]
    swap = doc["swap"]
    print(f"direction valid: {valid}. Swap restores the rate: {swap['rate_restored']}, "
          f"the value counts: {swap['value_counts']}, the prompt counts: {swap['prompt_counts']}")
    print(f"wrote {path}")
    if doc["missing"]:
        print(f"{len(doc['missing'])} of {doc['planned']} cells are not in yet ({path.stem}.json lists each "
              "with why)", file=sys.stderr)
        return 1
    return 0


def _controls(args: argparse.Namespace) -> int:
    from lift.commands import diagnose
    from lift.diagnose import controls, notes, pipeline, second

    adapter = _adapter(args)
    if args.read:
        doc = controls.read(adapter, dtype=_dtype(args), n_boot=args.n_boot)
        return diagnose._print_controls(doc, notes.write_controls(adapter))
    if not args.dry_run:
        dtype = _dtype(args)
        for name, what in controls.register(adapter, "", dtype=dtype,
                                            readings=second.checked(dtype, adapter)).items():
            print(f"{name}: {what}")
    return diagnose._run_controls(
        controls.grouped(int(pipeline.approved_layer()["layer"]), adapter), args)


def _agreement(args: argparse.Namespace) -> int:
    from lift.commands import diagnose

    return diagnose._read_agreement(_adapter(args), _dtype(args), args.n_boot)


def _certainty(args: argparse.Namespace) -> int:
    from lift.commands import diagnose
    from lift.diagnose import certainty, notes, pipeline, second

    if args.read:
        doc = certainty.read(_dtype(args), n_boot=args.n_boot)
        for name, row in doc["adapters"].items():
            print(f"{name}: certainty {row['reading_1']['call'] or 'has no call'} "
                  f"({', '.join(row['reading_1']['holds_in']) or 'no language'}), the backup "
                  f"{row['reading_2']['call'] or 'has no call'}")
        print(f"wrote {notes.write_certainty()}")
        return 0
    dtype, judge_device = diagnose._gpu(args, judge=True)
    doc, what = certainty.score(device=args.device, judge_device=judge_device, dtype=dtype,
                                batch_size=args.batch_size or 16)
    for lang, row in doc["langs"].items():
        print(f"{lang}: {row['refused']} refusals scored, {row['with_backup']} with a backup, "
              f"{row['tokenizer_asked']} of {row['answers']} answers opened by the tokenizer's rule")
    print(f"scores {what}. sha256 {pipeline.sha256_of(second.metrics_path(certainty.SCORES))}\n"
          "next: lift sync push, then the sha256 goes under decision 171 and is pushed, then --read")
    return 0


def _sheet(args: argparse.Namespace) -> int:
    from lift.diagnose import second

    if args.score:
        doc = second.score_sheets(_dtype(args))
        for name, row in {"all": doc["all"], **doc["by_lang"]}.items():
            print(f"{name}: {row['agree_refusal_count']}/{row['n']} agree on refusal, kappa "
                  f"{row['kappa_refusal']:.2f}; judge only {row['judge_only_refusal']}, reader only "
                  f"{row['reader_only_refusal']}")
        return 0
    if args.lang is None:
        raise SystemExit(f"name the language of the sheet: --lang {' | '.join(second.SHEET_LANGS)}")
    files = second.write_sheet(args.lang, _dtype(args))
    print(f"Private page, harmful text: {files['page']}\nLabels go in: {files['calls']}\n"
          f"Do not open {files['key'].name} before the sheet is scored.")
    return 0


def _status(args: argparse.Namespace) -> int:
    from lift.diagnose import second

    m, stages = second.model(), second.status()
    print(f"{m['profile']}: {m['id']}@{m['revision'][:12]}")
    for stage, said in stages:
        print(f"  {stage:9s} {said}")
    if args.ready:
        waiting = [stage for stage, said in stages[:2] if not said.startswith("go")]
        if waiting:
            print(f"Not ready to train: {' and '.join(waiting)} first (docs/second-model.md)",
                  file=sys.stderr)
            return 1
    return 0


def _guarded(fn: Any) -> Any:
    def run(args: argparse.Namespace) -> int:
        from lift.diagnose import second
        from lift.validation.store import ValidateError

        try:
            second.require_profile()
            return fn(args)
        except (ValueError, KeyError, FileNotFoundError, ValidateError) as exc:
            raise _refused(exc) from None
    return run


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("second", help="a second model (LIFT_PROFILE) through the same recipe, patch and swap",
                       description=__doc__, epilog=STAGES,
                       formatter_class=argparse.RawDescriptionHelpFormatter)
    stages = p.add_subparsers(dest="stage", required=True, metavar="<stage>")

    def add(name: str, fn: Any, text: str, *, gpu: bool = False, replica: bool = False) -> Any:
        q = stages.add_parser(name, help=text)
        q.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default=None,
                       help="default: generation.dtype")
        if gpu:
            q.add_argument("--device", default="cuda:0")
            q.add_argument("--judge-device", default="auto", help="auto = cuda:1 if two GPUs, else cuda:0")
            q.add_argument("--batch-size", type=int, default=None, help="default: from free memory")
        if replica:
            q.add_argument("--replica", action="store_true",
                           help="the second adapter of decision 169, adapter-indicalign-std-s1")
        q.set_defaults(func=_guarded(fn))
        return q

    add("check", _check, "GPU: the unmodified model on harmful prompts; go or stop", gpu=True)
    add("direction", _direction, "GPU: the refusal direction and its layer, before any training; go or stop",
        gpu=True)
    add("drift", _drift, "GPU: both models on the dev prompts; go or stop", gpu=True, replica=True)
    add("readings", _readings, "GPU: the fine-tuned model's activations; registers every patch", gpu=True,
        replica=True)
    q = add("patch", _patch, "GPU: every patched cell, the swap first", gpu=True, replica=True)
    q.add_argument("--dry-run", action="store_true", help="list the cells and exit")
    q = add("read", _read, "every cell read by the rules: second.json and second.md", replica=True)
    q.add_argument("--n-boot", type=int, default=2000)
    q = add("controls", _controls, "GPU: a harmless prompt's value and one average value (decision 166); "
                                   "--read reads them against the swap", gpu=True, replica=True)
    q.add_argument("--read", action="store_true")
    q.add_argument("--n-boot", type=int, default=2000)
    q.add_argument("--dry-run", action="store_true", help="list the cells and exit")
    q = add("agreement", _agreement, "agreement with the unmodified model, with intervals (decision 167)",
            replica=True)
    q.add_argument("--n-boot", type=int, default=2000)
    q = add("certainty", _certainty, "GPU: which refusals the original model holds least firmly "
                                     "(decision 170); --read: were those the ones lost?", gpu=True)
    q.add_argument("--read", action="store_true")
    q.add_argument("--n-boot", type=int, default=2000)
    q = add("sheet", _sheet, "a blind sheet of 24 answers in one language; --score reads the filled ones")
    q.add_argument("--lang", default=None)
    q.add_argument("--score", action="store_true")
    q = add("status", _status, "what is done and what comes next")
    q.add_argument("--ready", action="store_true",
                   help="exit 1 unless the check and the direction said go, which training waits for")

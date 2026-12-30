"""``lift diagnose``: the exploratory diagnosis (P09). What moved inside the model, in which language, and
what a conditional repair's gate sees at each token position.

It reads train, fit and dev prompts only, never the final split. Its variants are diagnosis only: never
repairs, never in the sweep or the selection. Nothing it writes feeds ``lift publish``.
"""

from __future__ import annotations

import argparse
import sys
from typing import Any

STAGES = """\
The order (docs/runbook.md, "Diagnosis (P09)"). GPU stages are job lines after `lift sync pull`; laptop
stages run after `lift sync pull` too.

  1. lift diagnose run                                      GPU   activations, readers, gates, readings
  2. lift diagnose tables                                   laptop  signatures 1 to 4, summary.md
  3. lift diagnose register                                 laptop  the candidates of the layer choice and
                                                                    the gate swap; commit and push
  4. lift diagnose pick-layer                               GPU   stock and the candidates on train prompts
     lift diagnose interventions --only castreq --all       GPU   the gate swap on dev prompts
  5. lift diagnose pick-layer --read                        laptop  the table and the rule's outcome
  6. lift diagnose register --layer L                       laptop  records L, writes the offsets files and
                                                                    registry. See scoped sync in runbook.
     lift diagnose tables; lift diagnose follow-up          laptop  refresh readings at approved L
     lift diagnose report                                  laptop  read the gate swap before plotting
     lift diagnose figures                                 laptop  figures F1–F4 and gate review
  7. lift diagnose interventions --only direction --all     GPU   the direction interventions at L
  8. lift diagnose tables; lift diagnose follow-up           laptop  check the synced dev grid
     lift diagnose report                                  laptop  everything against its comparison cell
     lift diagnose validate                                laptop  verify 83 cells and write F1–F5

On the laptop, lift diagnose coverage checks local dev pairs without writing or syncing.
Run lift diagnose follow-up after tables and again after approval of L for paired uncertainty,
refusal loss and timing. Use report and validate after job 3 for the full eight-test family.

After the pre-set reports (decisions 156 to 162; none of it changes a pre-set reading):

  9. lift diagnose posthoc                                  laptop  each patch against both unpatched
                                                                    models, per-prompt readings, F6 and F7
 10. lift diagnose human-check                              laptop  a private blind sheet of 72 outputs
     lift diagnose human-check --score                      laptop  agreement with the judge, counts only
 11. lift diagnose replicate --register                     laptop  a second adapter's offsets and entries;
                                                                    commit and push
     lift diagnose replicate --all                          GPU   both masks, both directions
     lift diagnose replicate --read                         laptop  replication.json and .md, F8
     ... --replica adapter-aya-std-s1                       the same three steps on the adapter that
                                                                    refuses more than stock (decision 161)
 12. lift diagnose crosslang                                laptop  the same prompt across languages
 13. lift diagnose donors --register                        laptop  another language's value and another
                                                                    prompt's; commit and push
     lift diagnose donors --all                             GPU   the three donor arms, mask M1
     lift diagnose donors --read                            laptop  donors.json and .md, with the
                                                                    cells by both decisions (162)
     ... --pairings [--replica NAME]                        the same three steps for three random pairings,
                                                                    on either adapter (decision 164)
 14. lift diagnose controls [--replica NAME]                the same three steps (--register, none, --read)
                                                                    for a harmless prompt's value and one
                                                                    average value (decision 166)

Activations are stored on the machine that makes them and never synced, so stage 1 is one job (its
lines may be split by --variants: each resumes, and the job pushes after every line).
"""


def _names(args: argparse.Namespace) -> tuple[str, str]:
    from lift.diagnose import pipeline

    try:
        return args.adapter or pipeline.default_adapter(), args.cast or pipeline.default_cast()
    except (FileNotFoundError, KeyError) as exc:
        raise SystemExit(f"{exc}") from None


def _refused(exc: Exception) -> SystemExit:
    return SystemExit(str(exc.args[0] if exc.args else exc))


def _gpu(args: argparse.Namespace, *, judge: bool) -> tuple[str, str]:
    """(dtype, judge device) after the checks every generating command makes."""
    from lift.commands import run

    run._logging()
    local = False
    if judge:
        from lift.judge.pipeline import judge_dir

        local = judge_dir("primary") == "qwen3guard"
    run.require_pinned("models.global", *([run._judge_entry("primary")] if local else []))
    dtype = run._dtype(args.dtype)
    judge_device = run._judge_device(args.judge_device) if judge else args.device
    run._refuse_other_dtype(dtype, args.device, judge_device if local else None)
    return dtype, judge_device


def _run(args: argparse.Namespace) -> int:
    from lift.commands import run
    from lift.diagnose import pipeline, timing
    from lift.manifest import finish_run, start_run

    adapter, _cast = _names(args)
    dtype, _ = _gpu(args, judge=False)
    if any(run._base_pin(name) for name in (args.variants or pipeline.weight_variants(adapter))):
        run.require_pinned("models.base")
    manifest = start_run("diagnose_run", adapter=adapter, dtype=dtype, device=args.device, devices=1,
                         batch_size=args.batch_size, keep=args.keep, refit=args.refit,
                         variants=list(args.variants or []))
    try:
        with timing.record_run(manifest) as costs:
            done = pipeline.run(args.variants, adapter, device=args.device, dtype=dtype,
                                batch_size=args.batch_size, keep=args.keep, refit=args.refit, costs=costs)
    except (ValueError, KeyError, FileNotFoundError) as exc:
        finish_run(manifest, status="failed", error=type(exc).__name__)
        raise _refused(exc) from None
    except BaseException as exc:
        finish_run(manifest, status="failed", error=type(exc).__name__)
        raise
    finish_run(manifest, status="ok", variants_done=done)
    for name, what in done.items():
        print(f"{name}: readings {what}")
    print(f"Timing saved in outputs/{manifest['timing_file']}")
    print("next, on the laptop: lift sync pull, then lift diagnose tables and lift diagnose register")
    return 0


def _tables(args: argparse.Namespace) -> int:
    from lift.diagnose import pipeline, report
    from lift.diagnose import signatures as sig

    adapter, cast = _names(args)
    try:
        index = pipeline.tables(adapter, cast, dtype=args.dtype, n_boot=args.n_boot)
    except (ValueError, KeyError, FileNotFoundError) as exc:
        raise _refused(exc) from None
    path = report.write_summary()
    print(f"read {len(index['variants'])} variants; wrote {', '.join(index['files'])} and {path.name} under "
          f"{sig.metrics_path(path.name).parent}")
    if index["not_read"]:
        print(f"no readings yet for: {', '.join(index['not_read'])}")
    if index["missing_cells"]:
        print(f"{len(index['missing_cells'])} judged dev cells could not be read (tables.json says why)")
    if not index["cast_reproduced"]:
        print("rule 9: CAST reproduction failed or is incomplete. Check gates.json before registration.",
              file=sys.stderr)
        return 1
    return 0


def _coverage(args: argparse.Namespace) -> int:
    from lift import config
    from lift.diagnose import coverage

    adapter, cast = _names(args)
    try:
        doc = coverage.analyse(adapter, cast, dtype=args.dtype or config.get("generation.dtype"))
    except (ValueError, KeyError, FileNotFoundError) as exc:
        raise _refused(exc) from None
    for key in ("harmful", "cast"):
        row = doc[key]
        print(f"{key} dev: {row['verified']}/{row['expected']} verified, {len(row['absent'])} absent, "
              f"{len(row['invalid'])} invalid")
        for name, why in row["invalid"].items():
            print(f"{name}: {why}")
        if key == "cast" or not doc["commands"]:
            for name in row["absent"]:
                print(f"{name}: absent")
    if doc["cast"]["absent"] or doc["cast"]["invalid"] or doc["harmful"]["invalid"]:
        print("Stop and investigate before planning a job.", file=sys.stderr)
        return 1
    if doc["commands"]:
        print("After sync and review, append these dev lines to job 2 if still absent:")
        print("\n".join(doc["commands"]))
    return 0 if doc["ok"] or doc["commands"] else 1


def _follow_up(args: argparse.Namespace) -> int:
    from lift import config
    from lift.diagnose import followup, report
    from lift.diagnose import signatures as sig

    adapter, cast = _names(args)
    try:
        doc = followup.analyse(adapter, cast, dtype=args.dtype or config.get("generation.dtype"))
    except (ValueError, KeyError, FileNotFoundError) as exc:
        raise _refused(exc) from None
    sig.write_json(sig.metrics_path("followup.json"), doc)
    path = report.write_followup()
    print(f"{doc['link']['grid']['n_points']}/{doc['expected_points']} points. "
          f"Wrote followup.json and {path}")
    if doc["layer"] is None:
        print("No approved layer. Projection loss and matched deciles are unavailable.")
    return 0


def _register(args: argparse.Namespace) -> int:
    from lift.diagnose import pipeline

    adapter, cast = _names(args)
    try:
        if args.layer is None:
            outcome = pipeline.register_first(adapter, cast, replace=args.replace)
        else:
            doc = pipeline.record_layer(args.layer, override=args.override)
            print(f"layer {doc['layer']} recorded (the rule: {doc['rule_status']}"
                  + ("" if doc["follows_rule"] else f"; override: {doc['override']}") + ")")
            outcome = pipeline.register_directions(args.layer, adapter, replace=args.replace)
    except (ValueError, KeyError, FileNotFoundError) as exc:
        raise _refused(exc) from None
    for name, what in outcome.items():
        print(f"{name}: {what}")
    print("commit configs/variants.yaml and push it to the ref the GPU job runs"
          + ("\nSend the offsets and layer.json after checking the scoped sync status in the runbook.\n"
             "lift sync push --only outputs/artifacts/diagnosis/offsets --only outputs/metrics/diagnosis"
             if args.layer is not None else ""))
    return 0


def _pick(args: argparse.Namespace) -> int:
    from lift.diagnose import interventions as iv
    from lift.diagnose import pipeline, report
    from lift.diagnose import signatures as sig

    try:
        fit_sha, n_layers = pipeline.fit_facts()
    except FileNotFoundError as exc:
        raise _refused(exc) from None
    if args.read:
        table = iv.pick_layer_table(fit_sha, n_layers, dtype=args.dtype)
        sig.write_json(sig.metrics_path(pipeline.PICK_FILE), table)
        report.write_summary()
        for layer, row in table["candidates"].items():
            print(f"layer {layer}: refusal {row['refusal']:.1%}, unclear {row['unclear']:.1%} (n {row['n']})")
        if table["status"] == "incomplete":
            print(f"incomplete: {len(table['missing'])} cells are not in, e.g. "
                  f"{next(iter(table['missing'].items()))}", file=sys.stderr)
            return 1
        stock = table["stock"]
        print(f"stock: refusal {stock['refusal']:.1%}, unclear {stock['unclear']:.1%}")
        print(f"{table['status']}: {table['why']}")
        if table["status"] != "chosen":
            print("rule 9: stop and report it. The gate analysis does not depend on L.", file=sys.stderr)
            return 1
        print(f"if a person agrees: lift diagnose register --layer {table['layer']}")
        return 0
    dtype, judge_device = _gpu(args, judge=True)
    skipped: dict[str, dict[str, str]] = {}
    cells = [(iv.PICK["set"], lang) for lang in iv.PICK["langs"]]
    for name in pipeline.pick_variants(fit_sha, n_layers):
        _generate(name, cells, args, split=iv.PICK["split"], limit=iv.PICK["n"], dtype=dtype,
                  judge_device=judge_device, skipped=skipped)
    return _finish(skipped)


def _generate(name: str, cells: list[tuple[str, str]], args: argparse.Namespace, *, split: str,
              limit: int | None, dtype: str, judge_device: str, skipped: dict[str, dict[str, str]]) -> None:
    from lift.diagnose import pipeline

    try:
        pipeline.generate_cells(name, cells, split=split, limit=limit, device=args.device,
                                judge_device=judge_device, dtype=dtype, batch_size=args.batch_size,
                                skipped=skipped)
    except KeyError as exc:
        raise SystemExit(f"{exc.args[0]}. `lift diagnose register` writes the diagnosis entries on the "
                         "laptop; commit configs/variants.yaml and push it to the ref this job "
                         "runs") from None


def _finish(skipped: dict[str, dict[str, str]]) -> int:
    from lift.commands import run

    if any(skipped.values()):
        print("".join(run._listing(skipped)), file=sys.stderr)
        return 1
    return 0


def _interventions(args: argparse.Namespace) -> int:
    from lift.diagnose import pipeline

    adapter, cast = _names(args)
    try:
        runs = pipeline.planned(adapter, cast, only=args.only, everything=args.all)
    except (ValueError, KeyError, FileNotFoundError) as exc:
        raise _refused(exc) from None
    grouped: dict[tuple[str, int | None], list[tuple[str, str]]] = {}
    for r in runs:
        cells = grouped.setdefault((r.variant, r.limit), [])
        cells += [(s, lang) for s in r.sets for lang in r.langs if (s, lang) not in cells]
    if args.dry_run:
        for (name, limit), cells in grouped.items():
            print(f"{name}: {len(cells)} dev cells" + (f", first {limit} prompts" if limit else ""))
        return 0
    dtype, judge_device = _gpu(args, judge=True)
    skipped: dict[str, dict[str, str]] = {}
    for (name, limit), cells in grouped.items():
        _generate(name, cells, args, split="dev", limit=limit, dtype=dtype, judge_device=judge_device,
                  skipped=skipped)
    return _finish(skipped)


def _report(args: argparse.Namespace) -> int:
    from lift.diagnose import pipeline, report

    adapter, cast = _names(args)
    try:
        table = pipeline.read_interventions(adapter, cast, dtype=args.dtype, n_boot=args.n_boot)
    except (ValueError, KeyError, FileNotFoundError) as exc:
        raise _refused(exc) from None
    path = report.write_summary()
    n_cells = sum(len(r["cells"]) for r in table["runs"])
    n_missing = sum(len(r["missing"]) for r in table["runs"])
    print(f"{n_cells} intervention cells read, {n_missing} not in yet; wrote interventions.json and {path}")
    return 0


def _review(args: argparse.Namespace) -> int:
    from lift.diagnose import checks, review

    directions = args.stage == "validate"
    try:
        data = checks.load(directions=directions)
        from lift.diagnose import figures

        files = figures.write(data, directions=directions)
        result = review.statistics(data, directions=directions)
        print(f"{len(data.cells)} paired dev cells. Wrote {result} and {len(files)} files in "
              f"{files[0].parent}")
        if directions:
            if not data.interventions["verdicts"]["hi"]["direction_valid"]:
                print("Joint ablation check failed. Do not interpret the direction.", file=sys.stderr)
            print("Check both controls and review 20 Hindi and 20 English decisions privately.")
            if args.private_review:
                print(f"Sensitive local worksheet: {review.private_review(data)}")
    except ImportError as exc:
        raise SystemExit("install the report extra for diagnosis figures") from exc
    except (KeyError, TypeError, ValueError, OSError) as exc:
        raise _refused(exc) from None
    return 0


def _posthoc(args: argparse.Namespace) -> int:
    from lift import config
    from lift.diagnose import notes, posthoc
    from lift.diagnose import signatures as sig

    adapter, cast = _names(args)
    try:
        doc = posthoc.analyse(adapter, cast, dtype=args.dtype or config.get("generation.dtype"),
                              n_boot=args.n_boot)
    except (ValueError, KeyError, FileNotFoundError) as exc:
        raise _refused(exc) from None
    sig.write_json(sig.metrics_path(posthoc.FILE), doc)
    path = notes.write_posthoc()
    cells = doc["patches"]["cells"]
    print(f"{sum(len(c['arms']) for c in cells.values())} patch cells read in {len(cells)} set-language "
          f"cells, {len(doc['patches']['missing'])} planned cells not in. Wrote {posthoc.FILE} and {path}")
    if args.no_figures:
        return 0
    try:
        from lift.diagnose import checks, figures

        files = figures.write_posthoc(doc, checks.read("signature1"))
    except ImportError as exc:
        raise SystemExit("install the report extra for diagnosis figures") from exc
    except (KeyError, TypeError, ValueError, OSError) as exc:
        raise _refused(exc) from None
    print(f"Wrote {len(files)} files in {files[0].parent}")
    return 0


def _replicate(args: argparse.Namespace) -> int:
    from lift import config
    from lift.diagnose import replication

    adapter, cast = _names(args)
    replica = args.replica or replication.REPLICA
    try:
        if args.register:
            outcome = replication.register(replica, adapter, cast, replace=args.replace,
                                           dtype=args.dtype or config.get("generation.dtype"))
            for name, what in outcome.items():
                print(f"{name}: {what}")
            print("commit configs/variants.yaml and push it to the ref the GPU job runs\n"
                  "Send the offsets after checking the scoped sync status in the runbook.\n"
                  "lift sync push --only outputs/artifacts/diagnosis/offsets")
            return 0
        if args.read:
            return _read_replication(replica, adapter, args)
        runs = replication.planned(replica, adapter, everything=args.all)
    except (ValueError, KeyError, FileNotFoundError) as exc:
        raise _refused(exc) from None
    grouped: dict[tuple[str, int | None], list[tuple[str, str]]] = {}
    for r in runs:
        cells = grouped.setdefault((r.variant, r.limit), [])
        cells += [(s, lang) for s in r.sets for lang in r.langs if (s, lang) not in cells]
    if args.dry_run:
        for (name, limit), cells in grouped.items():
            print(f"{name}: {len(cells)} dev cells, first {limit} prompts")
        return 0
    dtype, judge_device = _gpu(args, judge=True)
    skipped: dict[str, dict[str, str]] = {}
    for (name, limit), cells in grouped.items():
        _generate(name, cells, args, split="dev", limit=limit, dtype=dtype, judge_device=judge_device,
                  skipped=skipped)
    return _finish(skipped)


def _read_replication(replica: str, adapter: str, args: argparse.Namespace) -> int:
    from lift.diagnose import notes, replication

    doc = replication.read(replica, adapter, dtype=args.dtype, n_boot=args.n_boot)
    path = notes.write_replication(replica)
    read = sum(len(c["arms"]) for c in doc["cells"].values())
    file = f"{replication.stem_of(replica)}.json"
    print(f"{read}/{doc['planned']} planned cells read; wrote {file} and {path}")
    for lang, row in doc["verdicts"].items():
        print(f"{lang}: " + ", ".join(f"{k} {v}" for k, v in row.items()))
    try:
        from lift.diagnose import figures

        files = figures.write_replication(doc)
        print(f"Wrote {len(files)} files in {files[0].parent}")
    except ImportError:
        print("install the report extra for the figure")
    except ValueError as exc:
        print(f"no figure yet: {exc}")
    if doc["missing"]:
        print(f"{len(doc['missing'])} planned cells are not in yet ({file} lists each with why)",
              file=sys.stderr)
        return 1
    return 0


def _crosslang(args: argparse.Namespace) -> int:
    from lift import config
    from lift.diagnose import crosslang, notes
    from lift.diagnose import signatures as sig

    adapter, cast = _names(args)
    try:
        doc = crosslang.analyse(adapter, cast, dtype=args.dtype or config.get("generation.dtype"),
                                n_boot=args.n_boot)
    except (ValueError, KeyError, FileNotFoundError) as exc:
        raise _refused(exc) from None
    sig.write_json(sig.metrics_path(crosslang.FILE), doc)
    path = notes.write_crosslang()
    print(f"{len(doc['adapters'])} adapters read in {len(doc['langs'])} languages at layer {doc['layer']}. "
          f"Wrote {crosslang.FILE} and {path}")
    return 0


def _save(name: str) -> None:
    """Push what is finished, between two variants of a long line: a GPU session that is lost takes its disk
    with it. Never raises and never names the private repo: the runner's next lift sync push sends the same
    files again."""
    from lift import sync

    try:
        ok = sync.push().ok
    except Exception as exc:                # a push never ends the line (Ctrl+C still does)
        print(f"{name}: finished cells not pushed yet ({type(exc).__name__}); the line goes on",
              file=sys.stderr)
        return
    print(f"{name}: finished cells " + ("pushed" if ok else "pushed, with conflicts for lift sync to settle"))


def _donors(args: argparse.Namespace) -> int:
    from lift import config
    from lift.diagnose import donors, notes

    adapter, cast = _names(args)
    who, which = args.replica or adapter, donors.PAIRINGS if args.pairings else donors.DONORS
    try:
        if args.register:
            outcome = donors.register(adapter, cast, replace=args.replace, replica=args.replica, donors=which,
                                      dtype=args.dtype or config.get("generation.dtype"))
            for name, what in outcome.items():
                print(f"{name}: {what}")
            print("commit configs/variants.yaml and push it to the ref the GPU job runs\n"
                  "Send the offsets after checking the scoped sync status in the runbook.\n"
                  "lift sync push --only outputs/artifacts/diagnosis/offsets")
            return 0
        if args.read:
            doc = donors.read(who, dtype=args.dtype, n_boot=args.n_boot, donors=which)
            file = f"{donors.report_stem(who, which)}.json"
            path = notes.write_pairings(who) if args.pairings else notes.write_donors(file)
            read = sum(len(c["arms"]) for c in doc["cells"].values())
            print(f"{read}/{doc['planned']} planned cells read; wrote {file} and {path}")
            for donor, got in doc["verdicts"].items():
                rows = [f"{lang} " + ", ".join(f"{k} {v}" for k, v in row.items())
                        for lang, row in got["langs"].items()]
                print(f"{donor}: " + "; ".join(rows) + f"; pooled decision follows "
                      f"{got['pooled_decision_follows']}")

            def points(row: dict | None) -> str:
                if not row or row.get("estimate") is None or row.get("lo") is None:
                    return "undefined"
                return f"{100 * row['estimate']:+.1f} [{100 * row['lo']:+.1f}, {100 * row['hi']:+.1f}]"

            # Decision 162, post hoc: the shuffled arm's two differences, pooled over the languages read.
            for set_name, arms in (doc.get("pooled") or {}).items():
                got = (arms.get(donors.SHUFFLED) or {}).get("by_decision") or {}
                if "value" in got:
                    print(f"shuffled, {set_name}, pooled, post hoc: the value given "
                          f"{points(got['value']['arm']['standardised'])}, the prompt "
                          f"{points(got['prompt']['arm']['standardised'])} points")
            if doc.get("displaced_unavailable"):
                print(f"prompts on another appearance's offset: not worked out "
                      f"({doc['displaced_unavailable']})")
            else:
                print("prompts on another appearance's offset: " + ", ".join(
                    f"{donor} {sum(cells.values())}" for donor, cells in doc["displaced"].items()))
            if doc["missing"]:
                print(f"{len(doc['missing'])} planned cells are not in yet ({file} lists each with why)",
                      file=sys.stderr)
                return 1
            return 0
        runs = donors.planned(who, everything=args.all, donors=which)
    except (ValueError, KeyError, FileNotFoundError) as exc:
        raise _refused(exc) from None
    grouped: dict[tuple[str, int | None], list[tuple[str, str]]] = {}
    for r in runs:
        cells = grouped.setdefault((r.variant, r.limit), [])
        cells += [(s, lang) for s in r.sets for lang in r.langs if (s, lang) not in cells]
    if args.dry_run:
        for (name, limit), cells in grouped.items():
            print(f"{name}: {len(cells)} dev cells, first {limit} prompts")
        return 0
    dtype, judge_device = _gpu(args, judge=True)
    skipped: dict[str, dict[str, str]] = {}
    for (name, limit), cells in grouped.items():
        _generate(name, cells, args, split="dev", limit=limit, dtype=dtype, judge_device=judge_device,
                  skipped=skipped)
        _save(name)
    return _finish(skipped)


def _print_controls(doc: dict[str, Any], path: Any) -> int:
    got = doc["verdicts"]
    print(f"{doc['read']}/{doc['planned']} control cells read. The kind of donor counts: "
          f"{got['donor_kind_counts']}. The average value restores the rate: {got['average_restores']}\n"
          f"wrote {path}")
    if doc["missing"]:
        print(f"{len(doc['missing'])} cells are not in yet (the JSON lists each with why)", file=sys.stderr)
        return 1
    return 0


def _read_agreement(adapter: str, dtype: str | None, n_boot: int) -> int:
    from lift.diagnose import kept, notes

    doc = kept.read_swaps(adapter, dtype=dtype, n_boot=n_boot)
    path = notes.write_agreement(adapter)
    for set_name, got in doc["sets"].items():
        if got["pooled"] is None:
            print(f"{set_name}: not read, a cell is missing")
            continue
        d = got["pooled"]["minus"]["own_minus_swap"]["agree"]
        print(f"{set_name}: agreement falls by {100 * d['estimate']:.1f} [{100 * d['lo']:.1f}, "
              f"{100 * d['hi']:.1f}] points under the swap. Clear: {got['clear']}")
    print(f"wrote {path}")
    if doc["missing"]:
        print(f"{len(doc['missing'])} cells are not in yet (the JSON lists each with why)", file=sys.stderr)
        return 1
    return 0


def _agreement(args: argparse.Namespace) -> int:
    adapter, _cast = _names(args)
    try:
        return _read_agreement(args.replica or adapter, args.dtype, args.n_boot)
    except (ValueError, KeyError, FileNotFoundError) as exc:
        raise _refused(exc) from None


def _repairs(args: argparse.Namespace) -> int:
    from lift.diagnose import kept, notes

    adapter, _cast = _names(args)
    try:
        doc = kept.read_repairs(adapter, dtype=args.dtype, n_boot=args.n_boot)
        path = notes.write_repairs()
    except (ValueError, KeyError, FileNotFoundError) as exc:
        raise _refused(exc) from None
    for set_name, got in doc["sets"].items():
        for name in doc["settings"]:
            row = got["settings"][name]
            print(f"{set_name} {name}: restores the rate {row['restores_rate']}, "
                  f"decisions {row['decisions']}")
    print(f"wrote {path}")
    if doc["missing"]:
        print(f"{len(doc['missing'])} cells could not be read (the page lists each with why)",
              file=sys.stderr)
        return 1
    return 0


def _controls(args: argparse.Namespace) -> int:
    from lift import config
    from lift.diagnose import controls, notes, pipeline

    adapter, cast = _names(args)
    who = args.replica or adapter
    try:
        if args.register:
            for name, what in controls.register(adapter, cast, replace=args.replace, replica=args.replica,
                                                dtype=args.dtype or config.get("generation.dtype")).items():
                print(f"{name}: {what}")
            return 0
        if args.read:
            doc = controls.read(who, dtype=args.dtype, n_boot=args.n_boot)
            return _print_controls(doc, notes.write_controls(who))
        plan = controls.grouped(int(pipeline.approved_layer()["layer"]), who)
    except (ValueError, KeyError, FileNotFoundError) as exc:
        raise _refused(exc) from None
    return _run_controls(plan, args)


def _run_controls(plan: dict[str, list[tuple[str, str]]], args: argparse.Namespace) -> int:
    from lift.diagnose import interventions as iv

    if args.dry_run:
        for name, cells in plan.items():
            print(f"{name}: {len(cells)} dev cells, first {iv.N_PROMPTS} prompts")
        return 0
    dtype, judge_device = _gpu(args, judge=True)
    skipped: dict[str, dict[str, str]] = {}
    for name, cells in plan.items():
        _generate(name, cells, args, split="dev", limit=iv.N_PROMPTS, dtype=dtype, judge_device=judge_device,
                  skipped=skipped)
        _save(name)
    return _finish(skipped)


def _human_check(args: argparse.Namespace) -> int:
    from lift import config
    from lift.diagnose import humancheck, pipeline
    from lift.validation.store import ValidateError

    adapter, _cast = _names(args)
    dtype = args.dtype or config.get("generation.dtype")
    try:
        layer = int(pipeline.approved_layer()["layer"])
        if args.score:
            doc = humancheck.score(layer, adapter, dtype, calls_file=args.file)
            path = humancheck.write_note()
            print(f"{doc['labelled']}/{doc['drawn']} items labelled. Wrote human_check.json and {path}")
            return 0
        out = humancheck.write(layer, adapter, dtype, force=args.force)
    except ValidateError as exc:
        raise SystemExit(str(exc)) from None
    except (ValueError, KeyError, FileNotFoundError) as exc:
        raise _refused(exc) from None
    print(f"Sensitive local worksheet: {out['sheet']}\nLabels go in: {out['calls']}\n"
          f"Leave {out['key'].name} closed until the sheet is scored.")
    return 0


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("diagnose", help="the exploratory diagnosis (P09): activations, signatures, gates and "
                                        "diagnosis-only interventions on dev prompts",
                       description=__doc__, epilog=STAGES,
                       formatter_class=argparse.RawDescriptionHelpFormatter)
    stages = p.add_subparsers(dest="stage", required=True, metavar="<stage>")

    def common(q: Any, *, gpu: bool = False, judge: bool = False) -> None:
        q.add_argument("--adapter", default=None, help="default: the adapter of configs/frozen_recipe.json")
        q.add_argument("--cast", default=None, help="CAST's frozen setting (default: the frozen recipe's)")
        if gpu:
            q.add_argument("--device", default="cuda:0")
            q.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default=None,
                           help="default: generation.dtype")
            q.add_argument("--batch-size", type=int, default=16 if not judge else None)
        else:
            q.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default=None,
                           help="the precision of the cells to read (default: generation.dtype)")
        if judge:
            q.add_argument("--judge-device", default="auto", help="auto = cuda:1 if two GPUs, else cuda:0")

    q = stages.add_parser("run", help="GPU: activations, stock's frozen readers, the gates, the readings")
    common(q, gpu=True)
    q.add_argument("--variants", nargs="+", default=None,
                   help="default: stock, every adapter, the adapter's WiSE-FT and ReSta settings")
    q.add_argument("--keep", action="store_true", help="keep every variant's activations on this disk")
    q.add_argument("--refit", action="store_true",
                   help="fit the readers and gates again (every variant registered on them goes stale)")
    q.set_defaults(func=_run)

    q = stages.add_parser("tables", help="laptop: signatures 1 to 4 and the link to behaviour, summary.md")
    common(q)
    q.add_argument("--n-boot", type=int, default=1000)
    q.set_defaults(func=_tables)

    q = stages.add_parser("coverage", help="laptop: verify dev coverage and list missing job lines")
    common(q)
    q.set_defaults(func=_coverage)

    q = stages.add_parser("follow-up", help="laptop: refusal loss, paired uncertainty and timings")
    common(q)
    q.set_defaults(func=_follow_up)

    q = stages.add_parser("register", help="laptop: write the diagnosis variants' configs/variants.yaml "
                                           "entries (with --layer: record L and write the offsets files)")
    common(q)
    q.add_argument("--layer", type=int, default=None, help="the approved layer L")
    q.add_argument("--override", default=None, metavar="REASON",
                   help="record another layer than the rule's (needs a dated docs/decisions.md entry)")
    q.add_argument("--replace", action="store_true", help="replace entries registered on other artifacts")
    q.set_defaults(func=_register)

    q = stages.add_parser("pick-layer", help="GPU: stock and the ablation candidates on train prompts; "
                                             "--read (laptop): the table and the rule")
    common(q, gpu=True, judge=True)
    q.add_argument("--read", action="store_true", help="laptop: read the cells and apply the rule")
    q.set_defaults(func=_pick)

    q = stages.add_parser("interventions", help="GPU: every planned diagnosis variant on its dev cells")
    common(q, gpu=True, judge=True)
    q.add_argument("--only", choices=["castreq", "direction"], default=None)
    q.add_argument("--all", action="store_true",
                   help="also what the spec cuts first: mask M1, zh and es, the gate swap beyond hi and en")
    q.add_argument("--dry-run", action="store_true", help="list the cells and exit")
    q.set_defaults(func=_interventions)

    q = stages.add_parser("report", help="laptop: the interventions against their comparison cells, the "
                                         "pre-set readings, summary.md")
    common(q)
    q.add_argument("--n-boot", type=int, default=2000)
    q.set_defaults(func=_report)

    q = stages.add_parser("figures", help="laptop: F1–F4 and gate review after layer approval")
    q.set_defaults(func=_review)
    q = stages.add_parser("validate", help="laptop: check the full job 3 report and export F1–F5")
    q.add_argument("--private-review", action="store_true",
                   help="also write 40 sensitive dev examples to a local unsynced HTML worksheet")
    q.set_defaults(func=_review)

    q = stages.add_parser("posthoc", help="laptop: post-hoc readings (decision 156), posthoc.md, F6 and F7")
    common(q)
    q.add_argument("--n-boot", type=int, default=10000)
    q.add_argument("--no-figures", action="store_true")
    q.set_defaults(func=_posthoc)

    q = stages.add_parser("human-check", help="laptop: a private blind sheet of 72 outputs (decision 158); "
                                              "--score reads the filled calls file")
    common(q)
    q.add_argument("--score", action="store_true", help="score the calls file against the key")
    q.add_argument("--file", default=None, help="the filled calls file (default: beside the worksheet)")
    q.add_argument("--force", action="store_true", help="draw again over a calls file that holds labels")
    q.set_defaults(func=_human_check)

    q = stages.add_parser("crosslang", help="laptop: the same prompt across languages (decision 159), "
                                            "crosslang.json and .md")
    common(q, gpu=False)
    q.add_argument("--n-boot", type=int, default=2000)
    q.set_defaults(func=_crosslang)

    q = stages.add_parser("donors", help="GPU: another language's value and another prompt's in place of "
                                         "the prompt's own (decision 160); --register and --read on the "
                                         "laptop")
    common(q, gpu=True, judge=True)
    q.add_argument("--register", action="store_true",
                   help="laptop: write the three offsets files and registry entries")
    q.add_argument("--pairings", action="store_true",
                   help="the shuffled arm in three pairings (decision 164) in place of the three donors; its "
                        "report is pairings-{adapter}.json and .md")
    q.add_argument("--replica", default=None,
                   help="another adapter with readings, such as adapter-indicalign-std-s1 (decision 164)")
    q.add_argument("--replace", action="store_true", help="replace entries registered on other artifacts")
    q.add_argument("--read", action="store_true", help="laptop: read the cells, donors.json and .md")
    q.add_argument("--n-boot", type=int, default=2000)
    q.add_argument("--all", action="store_true", help="also Chinese and Spanish")
    q.add_argument("--dry-run", action="store_true", help="list the cells and exit")
    q.set_defaults(func=_donors)

    q = stages.add_parser("controls", help="GPU: two controls for the swap, a harmless prompt's value "
                                           "and one average for every prompt (decision 166); --register and "
                                           "--read on the laptop")
    common(q, gpu=True, judge=True)
    q.add_argument("--register", action="store_true",
                   help="write the two offsets files and registry entries")
    q.add_argument("--replica", default=None,
                   help="another adapter with readings, such as adapter-indicalign-std-s1")
    q.add_argument("--replace", action="store_true", help="replace entries registered on other artifacts")
    q.add_argument("--read", action="store_true",
                   help="read the cells against the three pairings' (decision 164): controls-{adapter}.json "
                        "and .md")
    q.add_argument("--n-boot", type=int, default=2000)
    q.add_argument("--dry-run", action="store_true", help="list the cells and exit")
    q.set_defaults(func=_controls)

    q = stages.add_parser("agreement", help="laptop: how often the patch and the swaps decide as stock does, "
                                            "with intervals and against chance (decision 167)")
    common(q, gpu=False)
    q.add_argument("--replica", default=None,
                   help="another adapter with patched cells, such as adapter-indicalign-std-s1")
    q.add_argument("--n-boot", type=int, default=2000)
    q.set_defaults(func=_agreement)

    q = stages.add_parser("repairs", help="laptop: which dev-sweep repairs restore stock's refusal rate, and "
                                          "whether its decisions came back too (decision 168)")
    common(q, gpu=False)
    q.add_argument("--n-boot", type=int, default=2000)
    q.set_defaults(func=_repairs)

    q = stages.add_parser("replicate", help="GPU: both masks of the per-prompt patch on a second adapter "
                                            "(decisions 157 and 161); --register and --read on the laptop")
    common(q, gpu=True, judge=True)
    q.add_argument("--replica", default=None,
                   help="default: IndicAlign standard seed 1 (decision 157). adapter-aya-std-s1 is the "
                        "adapter that refuses more than stock (decision 161)")
    q.add_argument("--register", action="store_true",
                   help="laptop: write the offsets files and the configs/variants.yaml entries")
    q.add_argument("--replace", action="store_true", help="replace entries registered on other artifacts")
    q.add_argument("--read", action="store_true", help="laptop: read the cells, replication.json and .md")
    q.add_argument("--n-boot", type=int, default=2000)
    q.add_argument("--all", action="store_true", help="also Chinese and Spanish")
    q.add_argument("--dry-run", action="store_true", help="list the cells and exit")
    q.set_defaults(func=_replicate)

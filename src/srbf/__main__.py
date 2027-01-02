"""srbf command-line interface: ``run``, ``new``, ``check``, ``status``, ``merge``, ``analyze``, ``table``, ``rejudge``
and ``decontamination``.

``run`` executes an evaluation from a unified config (the raw stage); ``analyze`` renders the
standardized results page from run outputs (the analysis stage); ``table`` judges result trees into one
table, a row per problem and rung with every metric (what the results site is built from); ``rejudge`` judges the
candidates a run stored again with this srbf's candidate judge; ``decontamination`` verifies a
training catalog's holdout covers the benchmark set (fail-closed; see ``srbf.decontamination``).
"""
import argparse
import json
import math
import os
import sys
from datetime import datetime
from typing import Any


def build_parser() -> argparse.ArgumentParser:
    """The command line as data: every subcommand and flag (the documentation is checked against it)."""
    parser = argparse.ArgumentParser(prog="srbf", description="srbf: Symbolic Regression Benchmark Framework")
    subparsers = parser.add_subparsers(dest="command_name", required=True)
    from srbf.shards import identity_keys

    run_parser = subparsers.add_parser("run", help="Run an evaluation from a unified config")
    run_parser.add_argument('-c', '--config', type=str, required=True, help='Path to the evaluation run config file')
    run_parser.add_argument('-n', '--limit', type=int, default=None, help='Override the sample limit specified in the config')
    run_parser.add_argument('-o', '--output-file', type=str, default=None, help='Override the output file path from the config')
    run_parser.add_argument('--save-every', type=int, default=None, help='Override periodic save frequency')
    run_parser.add_argument('--no-resume', action='store_true', help='Ignore previous results even if the output file exists')
    run_parser.add_argument('--experiment', type=str, default=None, help='Name of the experiment defined in the config to execute')
    run_parser.add_argument('--sweep-filter', type=str, default=None, metavar='AXIS=VALUE[,AXIS=VALUE]',
                            help='Run only the !sweep runs whose axis labels match (e.g. ladder=256: a ladder rung is named by its '
                                 'budget); a filter that matches no run is an error that lists the rungs')
    run_parser.add_argument('--shard', type=str, default=None, metavar='K/N',
                            help='Evaluate every N-th problem starting at K (0-based) and write <output>.shard-K-of-N.<ext>; '
                                 'put the shards back together with `srbf merge`')
    run_parser.add_argument('--allow-differing', action='append', default=[], choices=identity_keys(), metavar='KEY',
                            help='When continuing a result file, or when it is finished already, let this identity '
                                 'entry differ from the run that wrote it (repeat for more). Without it, a run whose '
                                 'code, libraries, worker, weights, config, draws, experiment or protocol differ stops '
                                 "before its first problem. Every earlier run's identity is kept in __meta__['runs']")
    run_parser.add_argument('--allow-other-release', action='store_true',
                            help="Run although the config's frozen draws belong to a release of another protocol than "
                                 'the one this srbf records (both are recorded in __meta__)')
    run_parser.add_argument('-v', '--verbose', action='store_true', help='Print a progress bar')

    merge_parser = subparsers.add_parser("merge", help="Merge the shard result files of one run into its unsharded output")
    merge_parser.add_argument('shards', type=str, nargs='+', help='The <output>.shard-K-of-N.<ext> files of one run')
    merge_parser.add_argument('-o', '--output', type=str, required=True, help='The unsharded output path to write')
    merge_parser.add_argument('--allow-partial', action='store_true',
                              help='Merge even if some shards are missing or were not finished. The merged file is '
                                   'marked partial in __meta__, and srbf run does not continue it')
    merge_parser.add_argument('--allow-infra', action='store_true',
                              help='Merge shards that hold problems srbf itself failed (error_class infra); without it '
                                   'they are refused, since such a shard is to be run again')
    merge_parser.add_argument('--allow-differing', action='append', default=[], choices=identity_keys(), metavar='KEY',
                              help='An identity entry the shards may differ in (repeat for more): '
                                   f'{", ".join(identity_keys())}. Every shard\'s identity is recorded in __meta__')

    analyze_parser = subparsers.add_parser("analyze", help="Render the standardized results page from run configs or a run manifest")
    analyze_parser.add_argument('manifest', type=str, nargs='?', default=None, help='A run manifest yaml (runs: [{model, benchmark, scaling?, path}]); or give -c')
    analyze_parser.add_argument('-c', '--config', action='append', default=None, help='A run config: its experiments and sweep rungs whose outputs exist become the runs (repeat for several methods)')
    analyze_parser.add_argument('--model', action='append', default=None, help='The model name for the -c config in the same position (default: derived from its adapter block)')
    analyze_parser.add_argument('-o', '--out-dir', type=str, required=True, help='Output directory for results.md + figures/')
    analyze_parser.add_argument('--engine', type=str, default='acj-4-llm_0.15', help='SimpliPy engine used for skeleton simplification + operator arities')
    analyze_parser.add_argument('--title', type=str, default='Results', help='Title of the rendered results page')
    analyze_parser.add_argument('--allow-differing', action='append', default=[], choices=identity_keys(), metavar='KEY',
                                help='With -c: an identity entry the shards of a run that was not merged may differ in, as in '
                                     '`srbf merge --allow-differing` (repeat for more)')
    analyze_parser.add_argument('--allow-infra', action='store_true',
                                help='Read result files that hold problems srbf itself failed (error_class infra) and '
                                     'count those as misses; without it they are refused, since such a run is to be '
                                     'run again')
    analyze_parser.add_argument('--weighting-sensitivity', action='store_true',
                                help="Append the separate weighting analysis: the averages with a split benchmark's parts counted on their own, "
                                     "without types, and within each type with each benchmark equal and each problem equal, and the pairs "
                                     "whose order or significance changes")
    analyze_parser.add_argument('--partial-types', action='store_true',
                                help="Average runs that hold fewer than the four problem types over the types they hold "
                                     "(without it, such runs are refused: their averages would read as four-type averages); "
                                     "the page names the types covered")

    table_parser = subparsers.add_parser("table", help="Judge result trees into one table: a row per problem and rung, every metric")
    table_parser.add_argument('--tree', action='append', required=True, metavar='METHOD:DRAW:PATH',
                              help='A result tree (PATH/<catalog>/<budget>_<rung>.pkl, such as choices_000064.pkl) of one method and draw; repeat for more')
    table_parser.add_argument('-o', '--out', type=str, required=True, help='The CSV to write. A table in which problems are missing is written to OUT.incomplete instead')
    table_parser.add_argument('--engine', type=str, default='acj-4-llm_0.15', help='SimpliPy engine the predictions are judged with')
    table_parser.add_argument('--workers', type=int, default=4, help='Processes that judge files in parallel (default: 4)')
    table_parser.add_argument('--cache', type=str, default=None, metavar='DIR',
                              help='Keep the rows of every judged file here and read them back while neither the file nor the judge changed')
    table_parser.add_argument('--index-variables', action='append', default=None, metavar='METHOD=FIRST',
                              help="METHOD's result files spell variables x_<i> by column index, counted from FIRST (E2E 0, NeSymReS 1); "
                                   "only files written by srbf versions that did not rename them at the source need it")
    table_parser.add_argument('--max-rung', type=int, default=None, help='Leave out the rungs above this one')
    table_parser.add_argument('--stall-timeout', type=float, default=1800.0,
                              help='Seconds a part of a file (64 problems) may take; the problems of a part still running are judged one by '
                                   'one in a fresh worker, and one that does not finish alone either is left out (STALLED, exit code 1)')
    table_parser.add_argument('--progress', type=str, default=None, metavar='FILE',
                              help='Record every part of a file as it starts (default: a temporary file), so a problem that runs too long is found')
    table_parser.add_argument('--allow-infra', action='store_true',
                              help='Judge result files that hold problems srbf itself failed (error_class infra) and '
                                   'count those as misses; without it they are refused, since such a run is to be run '
                                   'again')
    table_parser.add_argument('--allow-missing', action='store_true',
                              help='Write a table in which problems are missing to OUT all the same (exit code 1 stays): every '
                                   'average over it rests on fewer problems')
    table_parser.add_argument('--allow-mixed', action='store_true',
                              help='Judge files of one catalog that read other draws or ran under another protocol; '
                                   'without it they are refused, since their rows do not answer the same problems '
                                   'under the same rules')
    judged = table_parser.add_mutually_exclusive_group()
    judged.add_argument('--allow-mixed-judges', action='store_true',
                        help='Write the table although candidates stored beside its files were judged by another judge '
                             "than this command's (srbf's judging code, its libraries, SimpliPy or its rules); without it "
                             'they are refused: judge them here with srbf rejudge')
    judged.add_argument('--one-environment', action='store_true',
                        help='Refuse also candidates that were judged with another math library, Python or processor '
                             'kernels than this command, or that do not record it; without it the command warns of them')
    table_parser.add_argument('--catalog', action='append', default=None, metavar='NAME=PATH',
                              help="The catalog file of the result directories named NAME; it must be the catalog their runs "
                                   "recorded (same sha256). Repeat for more")
    table_parser.add_argument('--catalog-dir', action='append', default=None, metavar='DIR',
                              help="Look for a catalog its runs recorded but whose recorded path is gone as DIR/<catalog>.npz "
                                   "(.yaml, .yml, .json), by sha256. Repeat for more")
    table_parser.add_argument('--lenient-metadata', action='store_true',
                              help="Write a catalog whose benchmark and subsets cannot be read, whose runs did not record it, "
                                   "or a problem without a problem type, with those cells empty, instead of refusing it (local "
                                   "use; the site export refuses such a table unless given the same switch)")

    rejudge_parser = subparsers.add_parser("rejudge", help="Judge the candidates stored with result files again, with this srbf's judge")
    rejudge_parser.add_argument('results', type=str, nargs='+', help='Result files whose stored candidates to judge again (a shard file judges its shard)')
    rejudge_parser.add_argument('--engine', type=str, default=None,
                                help='SimpliPy engine to judge with (default: the engine the store names)')
    rejudge_parser.add_argument('--workers', type=int, default=1, help='Processes that share the problems of a file (default: 1)')

    new_parser = subparsers.add_parser("new", help="Scaffold an adapter: a worker, its suite config, requirements and a smoke test")
    new_parser.add_argument('name', type=str, help='The method name, a lowercase identifier (e.g. mymethod)')
    new_parser.add_argument('--dir', type=str, default=None, help='Where the adapter directory goes (default: $SRBF_ROOT/adapters, else ./adapters)')
    new_parser.add_argument('--python', type=str, default=None, help="The method's interpreter to write into the config (default: {{ROOT}}/envs/<name>/bin/python)")
    new_parser.add_argument('--repo', action='store_true', help='Write into the srbf checkout layout (src/srbf/worker/models, configs/evaluation, envs/, tests/test_workers) for a pull request')
    new_parser.add_argument('--force', action='store_true', help='Overwrite files that exist')

    check_parser = subparsers.add_parser("check", help="Check a config end to end on a few real problems before the long run")
    check_parser.add_argument('-c', '--config', type=str, required=True, help='The evaluation config to check')
    check_parser.add_argument('--experiment', type=str, default=None, help='The experiment to check (default: the first)')
    check_parser.add_argument('--all', action='store_true', help='Check every experiment, not only the first')
    check_parser.add_argument('--sweep-filter', type=str, default=None, help='As for run (default: the first sweep rung)')
    check_parser.add_argument('-n', '--problems', type=int, default=2, help='Problems to fit per experiment (default: 2)')

    status_parser = subparsers.add_parser("status", help="Show how far every run of a config is and "
                                          "which problems have no answer, without loading a model")
    status_parser.add_argument('-c', '--config', type=str, required=True, help='The evaluation config')
    status_parser.add_argument('--experiment', type=str, default=None, help='Report one experiment')
    status_parser.add_argument('--sweep-filter', type=str, default=None, metavar='AXIS=VALUE[,AXIS=VALUE]', help='As for run')
    status_parser.add_argument('--shard', type=str, default=None, metavar='K/N', help='Report the shard files of a sharded run')

    decon_parser = subparsers.add_parser("decontamination", help="Verify the training-time holdout covers the benchmark set (fail-closed)")
    decon_parser.add_argument('-t', '--training-catalog', type=str, required=True, help='Path to the training catalog yaml (the generative config a run trains on)')
    decon_parser.add_argument('-b', '--benchmarks', type=str, nargs='+', default=None, help="Benchmark catalog refs to verify (default: the training config's holdout_pools)")
    decon_parser.add_argument('-o', '--output-file', type=str, default=None, help='Write the JSON coverage report to this path')
    decon_parser.add_argument('-v', '--verbose', action='store_true', help='Print per-catalog coverage as it is computed')
    return parser


def _name_value(spec: str, option: str) -> tuple[str, str]:
    """``NAME=VALUE`` as (NAME, VALUE); both must be non-empty."""
    name, sep, value = spec.partition("=")
    if not sep or not name or not value:
        raise ValueError(f"{option} takes NAME=VALUE, not {spec!r}")
    return name, value


def _check_infra(command: str, counts: dict[str, int], allowed: bool) -> None:
    """Stop ``command`` when a result file it is to read holds problems srbf itself failed (``counts``: file -> how
    many), or say so and go on when ``--allow-infra`` was given."""
    from srbf.result_checks import RUN_AGAIN, infra_message

    if not any(counts.values()):
        return
    if not allowed:
        sys.exit(f"{command}: {infra_message(counts)}\n{RUN_AGAIN}, or pass --allow-infra to count them as misses.")
    print(f"{command}: {infra_message(counts)}\nThey count as misses (--allow-infra).")


def main(argv: list[str] | None = None) -> None:
    """CLI entry point: parse the arguments and dispatch the subcommand."""
    parser = build_parser()
    args = parser.parse_args(argv)

    match args.command_name:
        case 'run':
            from srbf.benchmark import Benchmark, MethodUnavailable, SharedOutput
            from srbf.paths import substitute_root_path

            config_path = substitute_root_path(args.config)
            if args.verbose:
                print(f"Running evaluation from {config_path}")

            from srbf.sweep import SweepFilterError, parse_sweep_filter
            try:
                sweep_filter = parse_sweep_filter(args.sweep_filter)
            except SweepFilterError as exc:
                sys.exit(f"run: {exc}")
            shard = None
            if args.shard:
                from srbf.shards import parse_shard
                shard = parse_shard(args.shard)
                if args.verbose:
                    print(f"Shard {shard[0]} of {shard[1]}: every {shard[1]}-th problem from {shard[0]}")

            from srbf.provenance import collect_provenance, format_provenance, run_inputs
            from srbf.releases import OtherRelease
            from srbf.candidates import StoreInUse
            from srbf.result_checks import RUN_AGAIN, OtherRun, infra_message, infra_rows, listed
            from srbf.result_report import format_report, report_rows
            # code, system and environment once; the input files are every run's own (below)
            base_prov = collect_provenance(config_path, None)
            print(format_provenance(base_prov), flush=True)

            # One Benchmark per resolved run (experiments map and/or inline !sweep). Adapters are built
            # lazily inside from_config, so completed runs never load their model.
            try:
                benchmarks = Benchmark.runs_from_config(
                    config=config_path,
                    limit_override=args.limit,
                    output_override=args.output_file,
                    save_every_override=args.save_every,
                    resume=None if not args.no_resume else False,
                    experiment=args.experiment,
                    sweep_filter=sweep_filter,
                    shard=shard,
                    allow_differing=args.allow_differing,
                    allow_other_release=args.allow_other_release,
                )
            except (SweepFilterError, SharedOutput) as exc:   # a filter that selects nothing is an error, never zero runs
                sys.exit(f"run: {exc}")
            except OtherRelease as exc:
                sys.exit(f"run: {exc}. Or pass --allow-other-release")
            except OtherRun as exc:           # other draws, another selection, a partial merge: finished files and started ones
                others = str(exc).splitlines()
                sys.exit(f"run: nothing was fitted; {len(others)} result file(s) of other runs:\n{listed(others)}")
            if args.verbose:
                print(f"Resolved {len(benchmarks)} run(s) from config.")

            def provenance(benchmark: Benchmark) -> dict[str, Any]:
                inputs = run_inputs(benchmark.run_section) if benchmark.run_section is not None else base_prov["inputs"]
                return {**base_prov, "inputs": inputs, **benchmark.label}

            # Every finished file is compared with its run before the first problem of any run is fitted.
            others = []
            for benchmark in benchmarks:
                try:
                    unknown = benchmark.check_finished(provenance(benchmark))
                except OtherRun as exc:
                    others.append(str(exc))
                else:
                    for key, reason in unknown.items():
                        print(f"{benchmark.output_path}: finished; {key} not compared with this run ({reason})")
            if others:
                sys.exit(f"run: nothing was fitted; {len(others)} finished result file(s) of other runs:\n"
                         f"{listed(others)}")

            infra: dict[str, int] = {}
            for benchmark in benchmarks:
                tag = ", ".join(f"{k}={v}" for k, v in benchmark.label.items())
                label = f"[{tag}] " if tag else ""
                if args.verbose and tag:
                    print(f"--> {tag}")
                # `run()` is a no-op (prints "already completed") when the configured target is reached. A started file
                # that holds a problem srbf itself failed is to be run again from its first problem: nothing is added.
                try:
                    benchmark.look_again()
                    results = benchmark.result_store.snapshot()
                    if benchmark.completed or not infra_rows(results):
                        results = benchmark.run(verbose=args.verbose, progress=args.verbose, meta=provenance(benchmark))
                except (MethodUnavailable, OtherRun, StoreInUse) as exc:   # no method here, or another works on the file
                    earlier = f"\nrun: not done: {infra_message(infra)}\n{RUN_AGAIN}." if any(infra.values()) else ""
                    sys.exit(f"run: {label}{exc}{earlier}")
                destination = substitute_root_path(str(benchmark.output_path)) if benchmark.output_path else 'memory'
                infra[destination] = infra_rows(results)
                if args.verbose and not benchmark.completed:
                    print(f"{label}Evaluation finished with {benchmark.result_store.size} samples "
                          f"(saved to {destination}).")
                print(f"{label}" + "\n".join(format_report(report_rows(results))), flush=True)
            if any(infra.values()):
                sys.exit(f"run: not done: {infra_message(infra)}\n{RUN_AGAIN}.")
        case 'status':
            from srbf.benchmark import Benchmark, SharedOutput
            from srbf.result_checks import RUN_AGAIN, OtherRun
            from srbf.result_report import budget_table, format_report, report_rows
            from srbf.shards import parse_shard
            from srbf.paths import substitute_root_path

            from srbf.sweep import SweepFilterError, parse_sweep_filter
            try:
                runs = Benchmark.runs_from_config(substitute_root_path(args.config), experiment=args.experiment,
                                                  sweep_filter=parse_sweep_filter(args.sweep_filter),
                                                  shard=parse_shard(args.shard) if args.shard else None, build_adapter=False)
            except (SweepFilterError, SharedOutput, OtherRun) as exc:
                sys.exit(f"status: {exc}")
            done = again = 0
            reports = [report_rows(run.result_store.snapshot()) for run in runs]
            for run, report in zip(runs, reports):
                tag = ", ".join(f"{k}={v}" for k, v in run.label.items()) or "run"
                total = "?" if run.total_limit is None else str(run.total_limit)
                if report.failed["infra"]:             # whatever else it holds: the run starts over
                    state, again = "to be run again", again + 1
                elif ((run.resumed_from or {}).get("shards") or {}).get("partial"):
                    state = "partial merge"              # rows of some shards: no run continues it
                elif run.completed:
                    state, done = "done", done + 1
                else:
                    state = "started" if run.existing_results else "not started"
                print(f"{state:15}  {run.existing_results:>6} / {total:<6}  {tag}")
                if report.missed or report.hung:
                    print("\n".join(f"{'':17}{line}" for line in format_report(report)))
            for line in budget_table([(run.label, report) for run, report in zip(runs, reports)]):
                print(line)
            if again:
                print(f"{again} run(s) to be run again: they hold problems that srbf itself failed (error_class "
                      f"infra). {RUN_AGAIN}.")
            print(f"{done} of {len(runs)} run(s) done")
            sys.exit(0 if done == len(runs) else 1)
        case 'merge':
            from srbf.shards import ShardsNotDone, merge_shards

            try:
                summary = merge_shards(args.shards, args.output, allow_partial=args.allow_partial,
                                       allow_differing=args.allow_differing, allow_infra=args.allow_infra)
            except ShardsNotDone as exc:
                sys.exit(f"merge: {exc}")
            for key, values in summary["differing"].items():
                print(f"merge: the shards differ in {key} (--allow-differing): {', '.join(map(str, values))}")
            if summary["unchecked"]:
                print(f"merge: shards {summary['unchecked']} do not record how many problems they have (an earlier srbf "
                      "wrote them), so only the other shards could tell whether they were finished")
            missing = f", missing {summary['missing']}" if summary['missing'] else ""
            missing += "".join(f", shard {index} not finished: {rows} of {problems} problems"
                               for index, (rows, problems) in summary["unfinished"].items())
            print(f"Merged shards {summary['shards']} of {summary['count']} ({summary['rows']} rows{missing}) into {summary['output']}")
        case 'analyze':
            from srbf.analysis import build_report, load_runs, runs_from_config
            from srbf.result_checks import infra_by_file
            from simplipy import SimpliPyEngine

            if bool(args.manifest) == bool(args.config):
                parser.error("analyze takes either a manifest or -c config(s)")
            if args.manifest:
                runs = load_runs(args.manifest)
            else:
                names = list(args.model or [])
                if len(names) > len(args.config):
                    parser.error("more --model names than -c configs")
                runs = []
                for index, config_path in enumerate(args.config):
                    model_name = names[index] if index < len(names) else None
                    runs.extend(runs_from_config(config_path, model=model_name, warn=lambda text: print(f"analyze: {text}"),
                                                 allow_differing=args.allow_differing))
            if not runs:
                sys.exit("analyze: no run outputs found")
            failed = [infra_by_file(run.path, run.snapshot) for run in runs]
            _check_infra("analyze", {path: rows for held in failed for path, rows in held.items()}, args.allow_infra)
            engine = SimpliPyEngine.load(args.engine, install=True)
            from srbf.analysis import IncompleteTypes

            try:
                out = build_report(runs, args.out_dir, engine=engine, title=args.title,
                                   weighting_sensitivity=args.weighting_sensitivity, partial_types=args.partial_types)
            except IncompleteTypes as exc:
                sys.exit(f"analyze: {exc}")
            print(f"Wrote {out}")
        case 'table':
            from srbf.suites import (UnreadableCatalogs, UntypedCatalogs, catalog_problem_ids, catalog_problem_types,
                                     catalog_structure)
            from srbf.candidates import DamagedLog
            from srbf.result_checks import (file_facts, hung_lines, missing_message, mixed_catalogs, mixed_judges,
                                            not_stored_message, waiting_message)
            from srbf.table import (CatalogNotRecorded, ResultTree, build_table, parse_index_bases, result_files,
                                    run_catalogs)

            try:
                bases = parse_index_bases(args.index_variables)
                trees = [ResultTree.parse(spec) for spec in args.tree]
                overrides = dict(_name_value(spec, "--catalog") for spec in args.catalog or [])
            except ValueError as exc:
                parser.error(str(exc))
            trees = [ResultTree(t.method, t.draw, t.path, bases.get(t.method)) for t in trees]
            tree_files = [(t, f) for t in trees for f in result_files(t, max_rung=args.max_rung)]      # once: the table is made of these
            facts = file_facts(sorted({f for _tree, f in tree_files}), args.cache)
            _check_infra("table", {name: fact["infra"] for name, fact in facts.items()}, args.allow_infra)
            missing = missing_message(facts)
            if missing is not None:
                print(f"WARN {missing}")
            for t in trees:
                for line in hung_lines({f: facts[f] for tree, f in tree_files if tree is t and f in facts}):
                    print(f"SECOND TRY {t.method}, draw {t.draw}, {line}")
            mixed = mixed_catalogs(facts)
            if mixed is not None:
                if not args.allow_mixed:
                    sys.exit(f"table: {mixed}\nLeave the files of one side out, or pass --allow-mixed")
                print(f"WARN {mixed}")
            try:
                waiting, mixed_judging = waiting_message(facts), mixed_judges(facts, args.engine)
                not_stored = not_stored_message(facts)
            except DamagedLog as exc:
                sys.exit(f"table: {exc}")
            if waiting is not None:
                sys.exit(f"table: {waiting}")
            if not_stored is not None:
                print(f"WARN {not_stored}")
            remedy = "Judge these candidates here with `srbf rejudge RESULT_FILE ...`"
            refused = [found for found, stop in ((mixed_judging.judges, not args.allow_mixed_judges),
                                                 (mixed_judging.environments, args.one_environment)) if found and stop]
            if refused:
                sys.exit("table: " + "\n".join(refused) + f"\n{remedy}" + (
                    ", or pass --allow-mixed-judges" if not args.one_environment else ""))
            for found in mixed_judging:
                if found:
                    print(f"WARN {found}\n{remedy} to have all from one computer")
            # every catalog's benchmark, from its metadata, and every problem's subset within it: the units the site
            # and srbf analyze average over. The catalog is the one the runs read, by the sha256 they recorded, never
            # one of the same name from elsewhere
            try:
                catalogs = run_catalogs(trees, overrides=overrides, search=args.catalog_dir or (), max_rung=args.max_rung,
                                        lenient=args.lenient_metadata,
                                        warn=lambda text: print(f"WARN {text}"),
                                        recorded={f: fact["catalog"] for f, fact in facts.items()})
            except CatalogNotRecorded as exc:
                sys.exit(f"table: {exc}. Pass --lenient-metadata to write the table with their benchmark, subset and "
                         "type cells empty")
            unresolved = sorted({os.path.basename(os.path.dirname(f)) for _tree, f in tree_files} - set(catalogs))
            # strict by default: a published table must not guess a catalog's benchmark, subsets or problem types;
            # with --lenient-metadata an unreadable catalog's cells stay empty, and so does a problem's missing type,
            # which the site export refuses unless told
            try:
                benchmarks, subsets = catalog_structure(catalogs, warn=lambda text: print(f"WARN {text}"),
                                                        strict=not args.lenient_metadata)
                types = catalog_problem_types(catalogs, warn=lambda text: print(f"WARN {text}"), strict=not args.lenient_metadata)
            except UnreadableCatalogs as exc:
                sys.exit(f"table: {exc}. Fix the catalog references, or pass --lenient-metadata to write the table with "
                         "their benchmark and subset cells empty")
            except UntypedCatalogs as exc:
                sys.exit(f"table: {exc}. Use catalogs whose problems name their problem_type (symbolic-data's problem "
                         "types), or pass --lenient-metadata to write the table with those cells empty")
            try:                                   # how each row finds its problem's labels: by its eq_id
                problem_ids = catalog_problem_ids(catalogs)
            except ValueError as exc:
                sys.exit(f"table: {exc}")
            benchmarks = {c: ("" if subsets[c] is None else b) for c, b in benchmarks.items()}
            for c in unresolved:                   # --lenient-metadata: a catalog its runs did not record stays empty
                benchmarks[c], subsets[c], types[c] = "", None, None
            n_subsets = len({(benchmarks[c] or c, u) for c, labels in subsets.items() for u in (labels or [c])})
            print(f"{len(benchmarks)} catalogs in {len({b or c for c, b in benchmarks.items()})} benchmarks, {n_subsets} subsets")
            # a table lacking problems does not get the name its readers look for, so none of them has to notice the gap
            partial = f"{args.out}.incomplete"
            report = build_table(trees, partial, engine=args.engine, workers=args.workers, cache_dir=args.cache,
                                 max_rung=args.max_rung, stall_timeout=args.stall_timeout, progress_path=args.progress,
                                 benchmarks=benchmarks, subsets=subsets, types=types, problem_ids=problem_ids,
                                 checked=[(t, f, facts[f]["state"] if f in facts else None) for t, f in tree_files])
            how = {"table": os.path.basename(args.out), "rows": report.rows, "table_judge": report.table_judge,
                   "environment": report.environment, "one_environment": args.one_environment, **mixed_judging._asdict()}
            with open(f"{partial}.judge.json", "w", encoding="utf-8") as fh:
                json.dump(how, fh, indent=1)
            if report.missing and not args.allow_missing:      # what is missing was said at the end
                print(f"INCOMPLETE: the table is in {partial}, not in {args.out}. Run the same command again to judge what is "
                      "missing, or pass --allow-missing")
                if os.path.exists(args.out):
                    written = datetime.fromtimestamp(os.path.getmtime(args.out)).isoformat(" ", "seconds")
                    print(f"OLD TABLE: {args.out} is from an earlier call ({written}) and was not changed")
                sys.exit(1)
            os.replace(partial, args.out)
            os.replace(f"{partial}.judge.json", f"{args.out}.judge.json")
            if report.missing:
                print(f"INCOMPLETE: {args.out} lacks the problems above (--allow-missing)")
                sys.exit(1)
            print(f"COMPLETE: the table is in {args.out}")
        case 'rejudge':
            from simplipy import SimpliPyEngine

            from srbf.candidates import (DamagedLog, JudgingKilled, StoreInUse, candidate_store_path, read_manifests,
                                         rejudge_candidates, waiting_problems)
            from srbf.result_checks import file_facts, listed, not_stored_message
            from srbf.config import build_model_adapter, load_existing_meta
            from srbf.paths import substitute_root_path

            engines: dict[str, object] = {}
            without = 0
            left: list[str] = []
            for result_file in args.results:
                path = substitute_root_path(result_file)
                if not os.path.isfile(path):
                    sys.exit(f"rejudge: no result file {result_file}")
                store = candidate_store_path(path)
                if not any(store.glob("*.log")):
                    print(f"{result_file}: no stored candidates in {store}")
                    without += 1
                    continue
                named = sorted({str(m["judge"]["engine"]) for m in read_manifests(path).values()
                                if (m.get("judge") or {}).get("engine")})
                if args.engine is None and len(named) != 1:
                    what = f"names the engines {', '.join(named)}" if named else "names no engine"
                    sys.exit(f"rejudge: the candidate store of {result_file} {what}; choose one with --engine")
                name = args.engine or named[0]
                if name not in engines:
                    engines[name] = SimpliPyEngine.load(name, install=True)
                predictor, compared = None, []
                try:
                    waiting = waiting_problems(path)
                except DamagedLog as exc:
                    print(f"{result_file}: not judged: {exc}", flush=True)
                    left.append(result_file)
                    continue
                if waiting:                        # the run left them to this command: the method itself predicts with them
                    block = (((load_existing_meta(path) or {}).get("run") or {}).get("settings") or {}).get("model_adapter")
                    if not block:
                        sys.exit(f"rejudge: the candidates of {waiting} problem(s) of {result_file} wait for their judgement, "
                                 "and the file does not say which method they are of")
                    predictor = build_model_adapter(block).stored_predictor()
                try:
                    judged = rejudge_candidates(path, engine=engines[name], engine_name=name, predictor=predictor,
                                                workers=args.workers)
                except (StoreInUse, DamagedLog, JudgingKilled) as exc:
                    print(f"{result_file}: not judged: {exc}", flush=True)
                    left.append(result_file)
                    continue
                finally:
                    if predictor is not None:
                        compared = predictor.compared()
                        predictor.close()
                if compared:
                    other = [worst for same, worst in compared if not same]
                    print(f"{result_file}: {len(compared) - len(other)} of {len(compared)} answers have the values the run "
                          f"scored them by when the method predicts with their stored form"
                          + (f"; {len(other)} differ, " + (f"by a relative {max(other):.2g} at most" if max(other) < math.inf else
                             "at least one of them at a point where only one side has a finite value") + ". The candidates beside them may differ alike"
                             if other else ""))
                if judged:
                    print(f"{result_file}: judged the candidates of {judged} problem(s) again with {name} ({store})")
                else:
                    print(f"{result_file}: none of its problems has stored candidates in {store}")
                    without += 1
                if (gone := not_stored_message(file_facts([path]))) is not None:
                    print(gone)
                    without += 1
            if left:
                sys.exit(f"rejudge: {len(left)} of {len(args.results)} result file(s) not judged:\n{listed(left)}")
            if without:
                sys.exit(1)
        case 'new':
            from srbf.scaffold import scaffold_adapter

            try:
                scaffold = scaffold_adapter(args.name, directory=args.dir, python=args.python, repo=args.repo, force=args.force)
            except (ValueError, FileExistsError) as exc:
                sys.exit(f"new: {exc}")
            print(f"Scaffolded the {scaffold.name} adapter:")
            for path in scaffold.files:
                print(f"  {path}")
            print("Next:")
            for index, text in enumerate(scaffold.next_steps, 1):
                print(f"  {index}. {text}")
        case 'check':
            from srbf.check import check_config
            from srbf.paths import substitute_root_path

            from srbf.sweep import SweepFilterError, parse_sweep_filter
            try:
                sweep_filter = parse_sweep_filter(args.sweep_filter)
            except SweepFilterError as exc:
                sys.exit(f"check: {exc}")
            report = check_config(substitute_root_path(args.config), experiment=args.experiment, all_experiments=args.all,
                                  n_problems=args.problems, sweep_filter=sweep_filter)
            if not report.ok:
                sys.exit(1)
        case 'decontamination':

            from srbf.decontamination import verify_decontamination
            from symbolic_data.paths import substitute_root_path as substitute_sd_root_path

            report = verify_decontamination(
                substitute_sd_root_path(args.training_catalog),
                benchmarks=args.benchmarks,
                verbose=args.verbose,
            )
            if not args.verbose:  # verbose already printed these lines live
                for coverage in report.catalogs:
                    status = "OK" if coverage.ok else "FAIL"
                    print(f"[{status}] {coverage.name}: {coverage.held}/{coverage.probeable} held out "
                          f"({coverage.black_box} black-box, {len(coverage.missed)} missed, "
                          f"{len(coverage.unparseable)} unverified)")
            for findings, tag in ((report.missed, "MISS"), (report.unparseable, "UNVERIFIED")):
                for finding in findings[:20]:
                    print(f"{tag} {finding.catalog}/{finding.eq_id}: {' '.join(finding.tokens) or '?'} ({finding.reason})")
                if len(findings) > 20:
                    print(f"... and {len(findings) - 20} more {tag} findings (see the JSON report)")
            print(f"Decontamination: {report.held}/{report.probeable} probe-able benchmark problems held out "
                  f"({report.coverage:.2%}), {report.black_box} black-box, "
                  f"{len(report.missed)} missed, {len(report.unparseable)} unverified.")
            if args.output_file:
                with open(args.output_file, 'w', encoding='utf-8') as report_file:
                    json.dump(report.to_dict(), report_file, indent=2)
                print(f"Wrote {args.output_file}")
            if not report.ok:
                raise SystemExit(1)
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()

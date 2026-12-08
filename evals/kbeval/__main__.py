"""Command line for the KB eval harness: `python3 -m evals.kbeval <command>`."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Tuple

from evals.kbeval import affected as kaffected
from evals.kbeval import cases as kcases
from evals.kbeval import compare as kcompare
from evals.kbeval import headroom as kheadroom
from evals.kbeval import orchestrate, runner
from evals.kbeval import stage as kstage
from evals.kbeval import summary as ksummary

REPO = Path(__file__).resolve().parents[2]
CAP_HELP = (
    "required: the run cap (USD); no batch starts past it, but runs in flight can finish past it; "
    "ask the owner for the amount before each run"
)


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, not {number}")
    return number


def _usd(value: str) -> float:
    message = f"expected a positive number of USD such as 25 or 12.50, not {value}"
    try:
        number = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(message) from None
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError(message)
    if number < runner.MIN_CAP_USD - runner.CAP_TOLERANCE_USD:
        raise argparse.ArgumentTypeError(
            f"expected at least ${runner.MIN_CAP_USD:.2f}, the smallest batch cap, not {value}"
        )
    return number


def _stage(args: argparse.Namespace) -> int:
    try:
        plugin = kstage.stage(REPO, Path(args.out), args.staging, frozenset(args.exclude_tag))
    except kstage.StageError as error:
        print(f"stage: {error}", file=sys.stderr)
        return 1
    print(plugin)
    return 0


def _lint(args: argparse.Namespace) -> int:
    found = kcases.discover(REPO / "evals" / "cases")
    problems = kcases.lint(found, REPO) + kcases.coverage(found, REPO)
    for problem in problems:
        print(problem)
    print(f"{len(found)} cases, {len(problems)} problems")
    return 1 if problems else 0


def _run(args: argparse.Namespace) -> int:
    stale = kstage.staleness(REPO, Path(args.plugin))
    if stale:
        print(f"run: {stale}; rerun make eval-stage", file=sys.stderr)
        return 1
    staged = kstage.marker_staging(Path(args.plugin))
    if staged != args.staging:
        print(
            f"run: staged plugin {args.plugin} was staged as {staged}, not {args.staging}; "
            "rerun make eval-stage",
            file=sys.stderr,
        )
        return 1
    cap = runner.RunCap(args.cap_usd)
    orchestrate.announce_cap(args.purpose, cap)
    try:
        return runner.run(
            args.suite,
            args.staging,
            args.model,
            args.runs,
            args.purpose,
            args.assets,
            args.jobs,
            plugin=Path(args.plugin),
            keep_temp=args.keep_temp,
            cap=cap,
        )
    finally:
        orchestrate.report_cap(args.purpose, cap)


def _pilot(args: argparse.Namespace) -> int:
    return orchestrate.pilot(cap_usd=args.cap_usd, jobs=args.jobs)


def _smoke(args: argparse.Namespace) -> int:
    return orchestrate.smoke(args.assets, cap_usd=args.cap_usd, jobs=args.jobs)


def _baseline(args: argparse.Namespace) -> int:
    return orchestrate.baseline(
        args.model,
        cap_usd=args.cap_usd,
        vanilla_runs=args.vanilla_runs,
        vanilla_models=args.vanilla_models,
        exclude_tags=frozenset(args.exclude_tag),
        jobs=args.jobs,
    )


def _summarize(args: argparse.Namespace) -> int:
    """Check every summary first and write none unless all pass."""
    settings = {
        "kbRuns": orchestrate.KB_RUNS,
        "vanillaRuns": args.vanilla_runs,
        "vanillaModels": sorted(args.vanilla_models),
        "excludeTags": sorted(args.exclude_tag),
    }
    results = orchestrate.state_root() / "results" / "baseline"
    live = {c.name for c in kcases.discover(REPO / "evals" / "cases")}
    problems: List[str] = []
    notes: List[str] = []
    docs = []
    for model in args.model or list(orchestrate.MODELS):
        for suite in kcases.SUITES:
            try:
                doc = ksummary.summarize(results, model, suite, settings, live=live, notes=notes)
            except ValueError as error:
                problems.append(f"{model}/{suite}: {error}")
                continue
            problems += ksummary.check(doc)
            docs.append(doc)
    for note in notes:
        print(note, file=sys.stderr)
    if problems:
        for problem in problems:
            print(problem, file=sys.stderr)
        print(f"{len(problems)} problems; no summary written", file=sys.stderr)
        return 1
    for doc in docs:
        out = REPO / "evals" / "baselines" / doc["model"] / f"{doc['suite']}.json"
        ksummary.write(doc, out)
        print(f"wrote {out.relative_to(REPO)} ({len(doc['cases'])} cases)")
    return 0


def _compare(args: argparse.Namespace) -> int:
    try:
        old = json.loads(Path(args.old).read_text(encoding="utf-8"))
        new = json.loads(Path(args.new).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        print(f"compare: {error}", file=sys.stderr)
        return 1
    try:
        lines = kcompare.compare(old, new)
    except kcompare.IncomparableError as error:
        print(f"compare: {error}; scores are not comparable", file=sys.stderr)
        return 1
    for line in lines:
        print(line)
    return 0


def _headroom(args: argparse.Namespace) -> int:
    live: dict = {}
    try:
        for case in kcases.discover(REPO / "evals" / "cases"):
            live.setdefault(case.suite, set()).add(case.name)
        lines = kheadroom.report(REPO / args.baselines, live)
    except (OSError, ValueError) as error:
        print(f"headroom: {error}", file=sys.stderr)
        return 1
    for line in lines:
        print(line)
    return 0


def _git(args: List[str]) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=REPO,
        capture_output=True,
        encoding="utf-8",
        errors="surrogateescape",
        stdin=subprocess.DEVNULL,
        check=False,
    )
    if result.returncode != 0:
        raise OSError(f"git {' '.join(args)}: {result.stderr.strip()}")
    return result.stdout


def _parse_changes(diff: str, status: str) -> List[Tuple[str, str]]:
    """Return `(status, path)` from NUL-separated `git diff --name-status` and `git status --porcelain` output."""
    tokens = diff.split("\0")
    changes = [(tokens[i][:1], tokens[i + 1]) for i in range(0, len(tokens) - 1, 2)]
    entries = iter(status.split("\0"))
    for entry in entries:
        if entry[3:] and entry[:2] == "??":
            changes.append(("A", entry[3:]))
        elif set(entry[:2]) & {"R", "C"}:
            next(entries, None)
    return changes


def _affected(args: argparse.Namespace) -> int:
    try:
        base = _git(["merge-base", "--end-of-options", args.base, "HEAD"]).strip()
        diff = _git(["diff", "--name-status", "--no-renames", "-z", base])
        status = _git(["status", "--porcelain", "-z", "--untracked-files=all"])
        changes = _parse_changes(diff, status)
        plan = kaffected.affected(REPO, changes)
        for note in plan.notes:
            print(note, file=sys.stderr)
        if plan.everything:
            path = next(p for _, p in changes if p in kaffected.EVERYTHING)
            print(f"ALL <- {path}; a smoke cannot cover it", file=sys.stderr)
            return 2
        if not plan.names:
            print("nothing to run", file=sys.stderr)
        kb, vanilla, cost, unpriced = kaffected.estimate(REPO, plan.names)
        for line in unpriced:
            print(line, file=sys.stderr)
    except (OSError, ValueError) as error:
        print(f"affected: {error}", file=sys.stderr)
        return 1
    print(f"ESTIMATE {kb} kb runs + {vanilla} vanilla runs, about ${cost:.2f}", file=sys.stderr)
    if plan.names:
        print(" ".join(sorted(set(plan.names))))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    """Parse arguments and run one harness command."""
    parser = argparse.ArgumentParser(prog="python3 -m evals.kbeval")
    sub = parser.add_subparsers(dest="command", required=True)
    stage = sub.add_parser("stage", help="stage the kb or vanilla eval plugin")
    stage.add_argument("--out", required=True)
    stage.add_argument("--staging", choices=kstage.STAGINGS, required=True)
    stage.add_argument("--exclude-tag", action="append", default=[])
    stage.set_defaults(func=_stage)
    lint = sub.add_parser("lint", help="lint every case and check coverage")
    lint.set_defaults(func=_lint)

    run = sub.add_parser("run", help="run one suite for one staging and model (paid)")
    run.add_argument("--suite", choices=("triggers", "effects", "workflows"), required=True)
    run.add_argument("--staging", choices=kstage.STAGINGS, required=True)
    run.add_argument("--plugin", required=True)
    run.add_argument("--model", required=True)
    run.add_argument("--runs", type=_positive, default=3)
    run.add_argument("--purpose", required=True)
    run.add_argument("--assets", nargs="*", default=[])
    run.add_argument("--jobs", type=_positive, default=8)
    run.add_argument("--keep-temp", action="store_true", help="keep each run's trace")
    run.add_argument(
        "--cap-usd",
        type=_usd,
        required=True,
        help=CAP_HELP,
    )
    run.set_defaults(func=_run)

    pilot = sub.add_parser("pilot", help="run the pilot cases (paid)")
    pilot.add_argument("--jobs", type=_positive, default=8)
    pilot.add_argument("--cap-usd", type=_usd, required=True, help=CAP_HELP)
    pilot.set_defaults(func=_pilot)

    smoke = sub.add_parser("smoke", help="one-run smoke for named assets (paid)")
    smoke.add_argument("--assets", nargs="+", required=True)
    smoke.add_argument("--jobs", type=_positive, default=8)
    smoke.add_argument("--cap-usd", type=_usd, required=True, help=CAP_HELP)
    smoke.set_defaults(func=_smoke)

    baseline = sub.add_parser("baseline", help="full baseline for one model (paid)")
    baseline.add_argument("--model", required=True)
    baseline.add_argument("--vanilla-runs", type=_positive, default=3)
    baseline.add_argument("--vanilla-models", nargs="*", default=list(orchestrate.MODELS))
    baseline.add_argument("--exclude-tag", action="append", default=[])
    baseline.add_argument("--jobs", type=_positive, default=8)
    baseline.add_argument(
        "--cap-usd",
        type=_usd,
        required=True,
        help=CAP_HELP,
    )
    baseline.set_defaults(func=_baseline)

    summarize = sub.add_parser("summarize", help="write evals/baselines/<model>/<suite>.json")
    summarize.add_argument("--check", action="store_true", help="accepted; summarize always checks")
    summarize.add_argument("--model", action="append")
    summarize.add_argument("--vanilla-runs", type=_positive, default=3)
    summarize.add_argument("--vanilla-models", nargs="*", default=list(orchestrate.MODELS))
    summarize.add_argument("--exclude-tag", action="append", default=[])
    summarize.set_defaults(func=_summarize)

    compare = sub.add_parser("compare", help="regressions between two baseline summaries")
    compare.add_argument("old")
    compare.add_argument("new")
    compare.set_defaults(func=_compare)

    headroom = sub.add_parser("headroom", help="list cases that cannot show a change")
    headroom.add_argument("--baselines", default="evals/baselines")
    headroom.set_defaults(func=_headroom)

    affected = sub.add_parser("affected", help="assets a diff touches and the projected smoke cost")
    affected.add_argument("--base", default="origin/main")
    affected.set_defaults(func=_affected)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

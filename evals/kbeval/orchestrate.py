"""The paid run plans behind the make targets: pilot, smoke, and baseline.

Each plan takes the owner's cap for the run (USD), stages fresh plugins under the machine-local
state directory, then calls `runner.run` per suite and staging with one shared `runner.RunCap`,
stopping at the first non-zero status or once the cap is spent.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Iterable, List, Optional

from evals.kbeval import runner
from evals.kbeval.cases import assets as repo_assets
from evals.kbeval.stage import stage

REPO = runner.REPO
MODELS = ("claude-opus-5-5", "claude-sonnet-5-5")
SMOKE_MODEL = "claude-sonnet-5-5"
PILOT_ASSETS = ("design-first", "j-tdd", "j-system-design", "j-plan", "test-driven-development")
KB_RUNS = 3
VANILLA_SAMPLE = 5


def state_root() -> Path:
    """Return the machine-local state directory."""
    return runner.state_root()


def _stage(staging: str, exclude_tags: frozenset = frozenset()) -> Path:
    suffix = "-x-" + "-".join(sorted(exclude_tags)) if exclude_tags else ""
    return stage(REPO, state_root() / "stage" / f"{staging}{suffix}", staging, exclude_tags)


def announce_cap(purpose: str, cap: runner.RunCap) -> None:
    """Print the run cap before the first step."""
    print(f"{purpose}: run cap ${cap.usd:.2f}", file=sys.stderr)


def cap_spent(purpose: str, cap: runner.RunCap) -> bool:
    """Return True (after saying so on stderr) when too little of the cap is left to start a step."""
    if cap.left >= runner.MIN_CAP_USD - runner.CAP_TOLERANCE_USD:
        return False
    print(
        f"{purpose}: run cap reached (cap ${cap.usd:.2f}, spent ${cap.spent:.2f}); no step started. "
        "Rerun with a larger CAP to continue; finished batches are reused.",
        file=sys.stderr,
    )
    return True


def report_cap(purpose: str, cap: runner.RunCap) -> None:
    """Print what the run spent against its cap."""
    line = f"{purpose}: spent ${cap.spent:.2f} of run cap ${cap.usd:.2f}"
    if cap.spent > cap.usd:
        line += f" (over by ${cap.spent - cap.usd:.2f}: runs in flight finished past it)"
    print(line, file=sys.stderr)


def _sequence(steps: List[tuple], cli: Optional[runner.Cli], cap_usd: float) -> int:
    """Run `steps` in order under one run cap of `cap_usd`; return the first non-zero status."""
    cap = runner.RunCap(cap_usd)
    purpose = steps[0][4] if steps else "run"
    announce_cap(purpose, cap)
    try:
        for suite, staging, model, runs, step_purpose, assets, jobs, options in steps:
            if cap_spent(step_purpose, cap):
                return 2
            options = {**options, "cap": cap}
            status = runner.run(
                suite, staging, model, runs, step_purpose, assets, jobs, cli, **options
            )
            if status != 0:
                return status
        return 0
    finally:
        report_cap(purpose, cap)


def _effect_cases(plugin: Path, assets: List[str]) -> List[str]:
    root = plugin / "evals-effects"
    if not root.is_dir():
        return []
    return sorted(
        d.name
        for d in root.iterdir()
        if d.is_dir() and any(d.name.startswith(f"{a}--") for a in assets)
    )


def pilot(cap_usd: float, jobs: int = 8, cli: Optional[runner.Cli] = None) -> int:
    """Run the pilot cases once on both models: triggers on kb, effects on kb and vanilla."""
    cli = cli or runner.ClaudeCli()
    kb, vanilla = _stage("kb"), _stage("vanilla")
    assets = list(PILOT_ASSETS)
    options = {"state": state_root() / "results"}
    steps = [
        (suite, staging, model, 1, "pilot", assets, jobs, {**options, "plugin": plugin})
        for model in MODELS
        for suite, staging, plugin in (
            ("triggers", "kb", kb),
            ("effects", "kb", kb),
            ("effects", "vanilla", vanilla),
        )
    ]
    return _sequence(steps, cli, cap_usd)


def _branch() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"],
        cwd=REPO,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        check=False,
    )
    return result.stdout.strip() or "unknown"


def smoke(
    assets: List[str], cap_usd: float, jobs: int = 8, cli: Optional[runner.Cli] = None
) -> int:
    """Run kb once per case on Sonnet for `assets`, then vanilla on their first effect cases."""
    cli = cli or runner.ClaudeCli()
    purpose = f"smoke-{_branch().replace('/', '-')}"
    kb, vanilla = _stage("kb"), _stage("vanilla")
    workflow_cases = [a for a in assets if a.startswith("wf--")]
    plain = [a for a in assets if not a.startswith("wf--")]
    options = {"state": state_root() / "results", "keep_temp": True}
    steps = [
        (suite, "kb", SMOKE_MODEL, 1, purpose, chosen, jobs, {**options, "plugin": kb})
        for suite, chosen in (
            ("triggers", plain),
            ("effects", plain),
            ("workflows", workflow_cases),
        )
        if chosen
    ]
    steps += [
        (
            "effects",
            "vanilla",
            SMOKE_MODEL,
            1,
            purpose,
            [name],
            jobs,
            {**options, "plugin": vanilla},
        )
        for name in _effect_cases(vanilla, plain)[:VANILLA_SAMPLE]
    ]
    return _sequence(steps, cli, cap_usd)


def baseline(
    model: str,
    cap_usd: float,
    vanilla_runs: int = 3,
    vanilla_models: Iterable[str] = MODELS,
    exclude_tags: frozenset = frozenset(),
    jobs: int = 8,
    cli: Optional[runner.Cli] = None,
) -> int:
    """Run the full baseline for one model: kb at three runs per case, vanilla as configured."""
    cli = cli or runner.ClaudeCli()
    kb = _stage("kb", exclude_tags)
    assets = sorted(repo_assets(REPO))
    state = state_root() / "results"
    steps = [
        (
            "triggers",
            "kb",
            model,
            KB_RUNS,
            "baseline",
            assets,
            jobs,
            {"plugin": kb, "state": state},
        ),
        ("effects", "kb", model, KB_RUNS, "baseline", assets, jobs, {"plugin": kb, "state": state}),
        ("workflows", "kb", model, KB_RUNS, "baseline", [], jobs, {"plugin": kb, "state": state}),
    ]
    if model in set(vanilla_models):
        vanilla = _stage("vanilla", exclude_tags)
        steps += [
            ("effects", "vanilla", model, vanilla_runs, "baseline", assets, jobs, {"plugin": vanilla, "state": state}),
            ("workflows", "vanilla", model, vanilla_runs, "baseline", [], jobs, {"plugin": vanilla, "state": state}),
        ]  # fmt: skip
    return _sequence(steps, cli, cap_usd)

---
status: accepted
topic: workflow
created: 2026-11-14
updated: 2026-12-07
---
# Plan PRs are sized for review and closed by a diff review

## Context

Plan execution ended when `finishing-branch` opened the PR. No execution surface ran j-diff-review, and
subagent mode ran its own single-reviewer whole-branch pass. j-diff-review's disposition ladder fixed
only findings inside the diff's boundary, appended others to the active plan as future phases, or used
a tracker it detected ("Detect it; do not invent one"). `writing-plans` defaulted to one PR per plan,
while `code-review-patterns` asked to split any PR over 400 lines.

The user asked for plan runs that end with j-diff-review, fix everything except large, unrelated items
(filed in the repository's own bug and task tracker), and report the PR link and whether another plan
PR remains; and for plans broken
into reviewable PRs of about 3-5k lines, not as a hard requirement. On 2026-12-07 the user asked plan
runs to merge each PR and keep going until the plan is complete, then summarize all changes with their
PR links.

## Decision Drivers

* **Must end every plan PR boundary with j-diff-review** (user request).
* **Must fix everything except findings that are both large and unrelated, and file every one of those, security findings included** (user request).
* **Must file through each repository's own tracking mechanism**, not a design the KB imposes: repositories use GitHub issues, Linear, or a `tasks/` folder (user request).
* **Should keep one PR opener and one actor on its report per boundary**, so the merge and the final summary have one owner.
* **Must merge each plan PR and continue until the plan is complete, then summarize every change with its PR link** (user request).
* **Should target about 3-5k changed lines per PR, not as a gate** (user request).

## Decision

We will close each plan PR boundary with **j-diff-review before the PR opens**. `executing-plans` Step 5
and `subagent-driven-development` Step 2 call it; its Step 7 opens the PR or pushes to the open one and
writes the boundary's report, ending with the PR URL and whether another plan PR remains. The plan run
then acts on that report (`executing-plans`, Merge and Continue): unless the review is BLOCKED, or left
a finding open with a FAIL verdict, or left an open item that is Critical or High or a fix that failed
twice, it waits for the PR's checks, **merges the PR through the forge, never bypassing branch
protection**, starts the next boundary with j-next on the same plan path, and once the plan is complete
writes one summary of every change with its PR link. A diff review or `finishing-branch` run outside a
plan still ends at the open PR. The review's ladder
fixes every finding except one that is both large and unrelated (defined in Step 6), which is filed in
the repository's own bug and task tracking mechanism, following its format (an in-repo entry is
committed on the branch); security findings follow the same rule, and
`writing-plans` no longer keeps them off public trackers. Reviews diff against `origin/main`. Each
reviewer runs in a fresh context on an artifact-only packet (base ref, branch, HEAD SHA, changed files,
languages), loads the diff itself, and decides what else to read; the orchestrating session, often the one that wrote the
code, lists the changed files, checks only the lines findings cite, and never passes the plan, the spec,
or its intent to a reviewer. Plans target about 3-5k changed lines per PR; `code-review-patterns` asks to
split only a PR well over that with no stated reason.

## Rationale

Reviewing before the PR opens leaves one opener (j-diff-review Step 7) and puts the merge after the
review's report, so `executing-plans` is the only place that merges and `finishing-branch`'s "Then stop"
only has to say it does not merge itself. j-next carries each later boundary because it finds its place
in the plan file, so a long chain survives context compaction. The PR shows its
fixes from the first push. One review per boundary avoids paying for two whole-branch reviews in subagent
mode. Fixing a small unrelated defect does not conflict with "lazy about new scope" in
`code-ladder-vs-completeness.md`: a defect fix is not new scope. The 400-line prompt would fire on every
PR sized to the new target and stop an automated run.

## Consequences

**Gained**: every plan PR gets the multi-perspective review and lands with its fixes; deferred work has one destination; the final report says what comes next; plan runs now merge each PR and continue to a single final summary that links every PR.
**Accepted**: one review agent per perspective at every boundary, including a `conventions-reviewer` that reads the repository's rules from the base ref; PRs larger than the 400-line heuristic for human reviewers; filed entries accumulate until cleaned up; a repository with no tracking mechanism gets its findings listed as unfiled in the report rather than filed; a security finding filed in a public tracker is public; plan PRs merge with no human review; forge branch protection is the only human-set gate; a run on a repository that requires review stops at its first merge.

## Ruled Out

| Idea | Why ruled out | When |
|------|---------------|------|
| Review after the PR opens | The PR gets a second push of fixes, and the merge would follow a review the first push did not carry | 2026-11-14 (reason updated 2026-12-07) |
| Append deferred findings to the active plan | Adds a phase after the validation gate and makes /j-next pick up a phantom part | 2026-11-14 |
| Mandate a `tasks/` folder in every repository | Repositories track work differently (GitHub issues, Linear, a `tasks/` folder); a KB-imposed design would compete with each repo's own | 2026-11-14 |
| Keep subagent mode's own whole-branch review | Doubles review cost per boundary; j-diff-review's lenses cover it | 2026-11-14 |
| Reviewers forked from the orchestrating session, or briefed with the plan and intent | They inherit a context that is often the one that wrote the code, and a reviewer handed the author's intent tends to confirm it | 2026-11-14 |
| Keep security findings out of public trackers | The user chose to file every large, unrelated item, security included | 2026-11-14 |
| Keep one PR per plan as the default | Replaced by the 3-5k changed-line target | 2026-11-14 |
| Keep the 400-line split prompt | Fires on every PR sized to the target and stops automated runs | 2026-11-14 |
| Stop after each plan PR and wait for review | The user asked plan runs to merge and keep going; a stop per boundary left each merge and restart to the user | 2026-12-07 |
| Loop back into j-execute-plan's own boundary procedure | Duplicates j-next's landing check, reset, and phase collapse from conversation memory instead of the plan file | 2026-12-07 |
| Merge inside j-diff-review or `finishing-branch` | Both run outside plans; a merge there lands a standalone review nobody asked to merge | 2026-12-07 |
| `gh pr merge --auto` or `--admin` | The first returns before anything merges; the second turns a required review or check into a no-op | 2026-12-07 |

## Enforcement

- Owner: `.claude/commands/j-diff-review.md` (Steps 6-7), `.claude/skills/executing-plans/SKILL.md` (Step 5), `.claude/skills/writing-plans/SKILL.md` (PR Boundaries), and their mirrors. Merge-and-continue adds `.claude/skills/executing-plans/SKILL.md` (Merge and Continue), `.claude/skills/subagent-driven-development/SKILL.md` (Step 2 pointer), `.claude/skills/finishing-branch/SKILL.md` (Step 3), and the j-execute-plan and j-next entry points.
- Pinned by: `tests/test_agent_config.py::test_diff_review_fixes_all_but_large_unrelated_findings`, `::test_diff_review_diffs_against_origin_main`, `::test_diff_review_reviewers_start_from_a_clean_context`, `::test_plan_boundaries_close_with_the_diff_review`, `::test_plans_size_prs_for_review`, `::test_plan_runs_do_not_stop_after_a_pr`, `::test_plan_execution_merges_each_pr_and_continues`, `::test_only_executing_plans_merges`, `::test_merge_gate_stops_on_serious_findings`, `::test_chained_j_next_does_not_reconfirm_a_resolved_plan`, `::test_diff_review_dispatches_the_conventions_reviewer`.

## Reversal Conditions

Review cost per boundary becomes the dominant cost of plan runs, filed entries stay unresolved across
several later PRs, or reviewers report target-sized PRs as too large to review. An auto-merged plan PR breaks the trunk or has to be reverted, or forges refuse plan merges (required reviews, merge queues) often enough that runs stop at most boundaries anyway.

## Related

- [Thorough about quality dimensions, lazy about new scope](code-ladder-vs-completeness.md)
- [ADRs are living documents, and dead ones are deleted](adrs-are-living-documents.md)
- [Plans record decisions, not code](plans-record-decisions-not-code.md)

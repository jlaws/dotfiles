---
name: j-execute-plan
description: "Execute a written implementation plan task-by-task with verification gates: inline batches or a fresh subagent per task, picked from the plan; each PR boundary closes with /j-diff-review, which opens the PR; the run then merges it and continues with /j-next until the plan is complete, ending with a summary that links every PR. Use when you have a saved plan ready to implement. Do NOT use for creating the plan (use /j-plan) or ad-hoc changes without a plan."
---

# Execute Plan

Read the plan file below and review it critically for gaps or contradictions before starting.
Then pick the execution mode without asking: apply `subagent-driven-development`, Execution Mode,
which states the choice and logs it. Load `executing-plans` for inline batches or
`subagent-driven-development` for a fresh subagent per task, then follow that skill exactly
(maintain the plan's living-document ledger, verify each step, stop and ask on blockers).

Do the bare minimum the plan requires, no more: build no feature, capability, or option it did not ask for (`~/.agents/references/workflow/completeness-principle.md`, Where Thoroughness Stops).

Run without pausing between batches, tasks, phases, or PRs. Stop only for a blocking question (`executing-plans`, When to Stop and Ask), to confirm a discovered plan path, or where `executing-plans` Merge and Continue says to.

Each PR boundary ends with /j-diff-review (`executing-plans`, Step 5). It fixes everything it finds except large and unrelated items, which it files in the repository's own tracker; then it opens the PR or pushes to the open one, and reports the PR URL and whether another PR remains in the plan. `executing-plans` Merge and Continue then merges the PR and starts the next boundary with /j-next. Do not stop until the entire plan is complete; then summarize all changes and link every PR.

Plan file: $ARGUMENTS

If no path is provided, discover regular, non-symlink plan files in `scratchpad/plans/`, then
`${TMPDIR:-/tmp}/j-plan/<repo-id>/` (under `/tmp/j-plan/` when `TMPDIR` is unset). Skip the temp
location unless `j-plan/` and `<repo-id>/` are each a non-symlink directory owned by the current user;
on a shared `/tmp` another user can plant plans there. Show the full paths and modification times, then
ask the user to confirm the chosen path even when there is only one candidate.
**MUST NOT execute a discovered plan without confirmation.** If there are none, ask for a path.
Conversation context is not a plan-file substitute.

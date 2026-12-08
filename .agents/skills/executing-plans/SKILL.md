---
name: executing-plans
description: "Use when executing a written plan in one working context."
---

# Executing Plans

**Core principle:** Batch execution with evidence per batch. Each boundary closes with a diff review; people review the PR.

## The Process

### Step 1: Load and Review Plan

1. Read the plan file
2. Review critically - identify questions, gaps, or concerns
3. If concerns: raise them with the user before starting
4. If clear: proceed to execution

### Step 2: Execute Batch

**Default batch size: 3 tasks**

For each task in the batch:
1. Announce which task you're starting
2. Follow each step exactly as written in the plan
3. Run all verification commands specified
4. Run the task's stated verification command and read the result before moving on: a step whose check
   never ran is not done
5. Commit once per phase, when the phase's last task passes (or as the plan specifies); tasks in a phase share its commit

#### Living Document Maintenance

**NOT optional.** Maintain these sections in the plan file as you execute:

**Progress** - checklist updated after each task:
```markdown
## Progress
- [x] Phase 2: Schema and migration - `a1b2c3d`
  - [x] Task 1: Setup schema
  - [x] Task 2: Create migration
- [ ] Phase 3: Model and API
  - [ ] Task 3: Add model layer ← current
  - [ ] Task 4: Write API endpoints
```

**Decision Log** - judgment calls when the plan is ambiguous or reality diverges:
```markdown
## Decision Log
| Task | Decision | Rationale |
|------|----------|-----------|
| 3 | Used `jsonb` instead of `json` column type | Plan said "JSON column" - `jsonb` supports indexing, matches existing schema pattern in `users` table |
| 5 | Skipped Redis cache, used in-memory LRU | Redis not in docker-compose; plan's behavioral check (< 5ms response) passes with LRU |
```

**Surprises & Discoveries** - unexpected behaviors with evidence:
```markdown
## Surprises & Discoveries
- Task 2: Migration fails silently when `pgcrypto` extension missing. Fixed by adding `CREATE EXTENSION IF NOT EXISTS pgcrypto;`. Error was: `PG::UndefinedFunction: ERROR: function gen_random_uuid() does not exist`
```

### Step 3: Report

After each batch, present evidence artifacts - not summaries:

- **Paste terminal output** as code blocks. Don't paraphrase test results or build output.
- **Run behavioral acceptance checks** from the plan (phase acceptance checks, task behavioral checks) and paste results.
- **Include Decision Log entries** made during this batch.
- **Include Surprises & Discoveries** from this batch.
- Post the report inline and start the next batch without waiting. The PR is the review point; never
  stop mid-PR to ask for review of completed batches

### Step 4: Continue

- Execute the next batch
- Repeat until all tasks complete
- Apply any feedback the user interjects before the next batch

### Step 5: Complete

After all tasks are done and verified:
- Run full test suite one final time
- Validate documentation with the `documentation-validation` skill - product docs and KB self-docs current, or N/A with reason
- Run `$cmd-j-diff-review` on the branch and follow it through Step 7: it fixes what it finds, files large and unrelated items in the repository's tracker, opens the PR or pushes to the open one, and reports the PR URL and whether another PR remains
- Record the PR in the plan's `## Progress` beside the boundary's phases as `PR #<n> <url>`. If the plan file is tracked in this repository, commit and push that edit.
- Then act on the report without waiting, as Merge and Continue says.

### Merge and Continue

A completed unit of plan work ends in a merged pull request, opened and merged without being asked. That
holds for every PR of the plan, a single-PR plan and the last PR included. Do not stop until the entire
plan is complete.

1. **Gate.** Stop before merging, with the PR left open, when the review is BLOCKED, when it left a
   finding open and its verdict is FAIL, or when an item it leaves for the user is Critical or High or is
   a fix that failed twice. Any other item left for the user does not stop the run: add it to the PR's
   Progress line and carry it into the final summary.
2. **Preflight.** `git status --porcelain` must be empty. `gh pr view --json number,url,state,isDraft,headRefOid`
   must show `OPEN`, not a draft, and a head equal to `git rev-parse HEAD`. A PR already `MERGED` skips to
   step 5.
3. **Checks.** `gh pr checks <n> --watch --fail-fast`. Exit 0 passes. "no checks reported" passes only
   when the repository has no CI configured; when it has, the checks have not registered yet: wait and
   watch again. A watch cut off by a tool timeout is still pending: watch again. A failing check is an
   ordinary obstacle: read it, fix it, push, and watch again; two failed fixes stop the run.
4. **Merge.** `gh pr merge <n> --squash --delete-branch --match-head-commit <sha>`. Never pass `--admin`,
   even when the forge's own hint suggests it. If the forge refuses (branch protection, a required
   review, a conflict, a merge queue, missing auth, no network after one retry), stop and quote the
   refusal with the PR URL.
5. **Confirm.** `gh pr view <n> --json state` must show `MERGED`. Read it even when the merge command
   exited non-zero: the branch cleanup can fail after the merge succeeded. A PR still open is queued or
   refused, not merged: stop and report. Then `git fetch origin main`.
6. **Continue.** Follow `$cmd-j-next` with this plan's path. It starts the next boundary from the trunk, and
   when no part remains it ends the plan with the final summary. The path this session already resolved is provided, not discovered: pass that same path on.

**Final summary.** Once no part remains, summarize all changes: one row per PR with its link and the
changes it carried, then every item carried for the user. Build it from the plan file, not from memory
of the conversation.

## When to Stop and Ask

These conditions, and the stops Merge and Continue names, are the only reasons to stop before the plan is complete.

**Stop and ask when:**
- An instruction in the plan is unclear or ambiguous
- The plan's assumptions don't match reality (file doesn't exist, API changed, etc.)
- You've hit 3+ consecutive unexpected issues
- A decision-gate result matches no branch the plan defined
- A non-idempotent step partially executed (e.g., half a migration ran). Stop immediately: re-running may corrupt state. Report exactly what happened and what state you're in.
- A test failure or missing dependency is still unresolved after you diagnosed it and two fixes failed, or the fix would change something the plan decided, add a dependency, or loosen a test
- The work needs credentials, access, or a decision only the user has

A failing test, a missing dependency, a timeout, or a tool error is an ordinary obstacle: diagnose it and work through it before stopping. Ask rather than guess at what the plan means.

## Batch Size Adjustment

- User can request different batch sizes ("do 5 at a time", "one at a time")
- For risky or complex tasks, drop to batch size 1
- For straightforward tasks, batch size can increase to 5

## Progress Tracking

Use the **Progress** section in the plan file (see Living Document Maintenance above) as the single source of truth. When reporting progress inline, narrate with evidence:

```
Completed Task 3 (Add model layer):
- Created `app/models/user.rb` with validations
- Behavioral check passed:
  $ ./bin/rails runner 'puts User.create!(name: "test").id'
  42
- Phase 3 not yet committed (Task 4 remains)

Starting Task 4 (Write API endpoints)...
```

## Red Flags

- Skipping verification steps to move faster
- Pausing mid-PR for review or approval of completed batches
- Stopping at an open PR when Merge and Continue's gate passed
- Continuing past a failing test
- Modifying the plan without user approval
- Executing tasks out of order without justification
- Committing a phase whose acceptance check has not passed
- Guessing when the plan is unclear
- Summarizing verification output instead of pasting it (paste the actual terminal output)
- Making decisions without logging them (every judgment call goes in the Decision Log)
- Building a feature, option, or abstraction the plan did not ask for: do the bare minimum (`~/.agents/references/workflow/completeness-principle.md`, Where Thoroughness Stops); review fixes are not new scope

## Integration

**Receives plans from:** `writing-plans`
**Hands off to:** the diff-review command when all tasks complete; its Step 7 opens the PR without asking, and Merge and Continue takes it from there
**Uses:** `verification-before-completion` for verdict grammar when reporting step outcomes
**Alternative mode:** `subagent-driven-development` - dispatches a fresh subagent per task instead of executing inline. Its Execution Mode section decides between the two. Both share the same living-document ledger.

---
name: j-next
description: "Advance a multi-PR plan to its next part: confirm the last part landed in origin/main, branch fresh off main, execute the next phases, open the PR, then merge it and continue until the plan is complete. Use after an earlier PR from the plan was merged. Do NOT use for a plan's first PR (use /j-execute-plan) or to refresh an already-open PR (use /j-rebase)."
---

# Next

Advance a multi-PR plan to its next part: confirm the previous part landed on `origin/main`, start a clean branch off the updated trunk, execute the next PR boundary's phases, open the PR, then merge it and continue until the plan is complete.

Plan file: $ARGUMENTS

If no path is provided, discover regular, non-symlink plan files in `scratchpad/plans/`, then
`${TMPDIR:-/tmp}/j-plan/<repo-id>/` (under `/tmp/j-plan/` when `TMPDIR` is unset). Skip the temp
location unless `j-plan/` and `<repo-id>/` are each a non-symlink directory owned by the current user;
on a shared `/tmp` another user can plant plans there. Show the full paths and modification times, then
ask the user to confirm the chosen path even when there is only one candidate.
**MUST NOT execute a discovered plan without confirmation.** If there are none, ask for a path.
Conversation context is not a plan-file substitute.

A path this session already resolved (given by the user, or confirmed by them) is provided, not discovered: use it, and do not rediscover or confirm it again.

## Phase 1: Read the plan, find the next part

The plan file is the record of what is done: not this conversation, which predates the merge and may describe a tree that no longer exists.

1. Read the plan file end to end.
2. From its **PR Boundaries** section and its `## Progress` ledger, identify the last completed part and the phases belonging to the next one. If the plan declares no PR boundaries, treat every remaining unchecked phase as this part's scope and say so.
3. If nothing is unchecked, the plan is complete: write the final summary (`executing-plans`, Merge and Continue) and stop.

## Phase 2: Confirm the previous part landed

Do not ask GitHub; the API is slow, and a squash merge severs ancestry, so `git merge-base --is-ancestor` reports a false negative on a part that did merge. Verify by content.

1. `git status --porcelain`: require a clean tree. If anything is uncommitted or staged, STOP and tell the user to commit or discard first. Do NOT auto-stash.
2. `git fetch origin main`.
3. Get the file set the previous part touched:
   ```bash
   git diff --name-only $(git merge-base HEAD origin/main)..HEAD
   ```
   If HEAD is already a reset `main`, that set is empty: fall back to the files named by the plan's completed phases.
4. Confirm that content is in the trunk:
   ```bash
   git diff origin/main HEAD -- <those files>
   ```
   An empty diff means the previous part is merged.
5. A non-empty diff is not automatically a failure; `origin/main` may carry later edits to the same files. Read it and judge whether the previous part's behavior is present. STOP and show the diff if you cannot tell, or if the part is plainly absent. Building the next part on top of unmerged work produces a PR that silently re-lands or reverts it.

## Phase 3: Clean slate off main

The `writing-plans` between-PRs sequence; run each as a separate command so a failure points at one thing:

```bash
git checkout main
```
```bash
git fetch origin main
```
```bash
git reset --hard origin/main
```

`git branch -d` cannot see a squash merge, so the loop compares each branch's whole diff with `origin/main` by patch id and force-deletes only on a match and prints each branch it keeps.

```bash
git for-each-ref --format='%(refname:short)' refs/heads/ | while read -r b; do
  case "$b" in main|master) continue ;; esac
  if git merge-base --is-ancestor "$b" origin/main; then git branch -d "$b"
  elif [ "$(git cherry origin/main "$(git commit-tree --no-gpg-sign "$b^{tree}" -p "$(git merge-base origin/main "$b")" -m squash)" | cut -c1)" = "-" ]; then git branch -D "$b"
  else echo "kept: $b (no merge or squash match on origin/main)"
  fi
done
```
```bash
git checkout -b <type>/<short-description> origin/main
```

Name the branch from the next part's phases, `type/short-description`.

## Phase 4: Execute the next part

First, on the new branch: once the previous part is confirmed merged, collapse its phases in the plan file to one line each with the PR number (`Phase 3: retrieval rewrite, merged in #123`). Anything those phases left unfinished is folded into the next part's phases as tasks before execution starts; the plan keeps no follow-ups section (`writing-plans`, No follow-up tail). Keep the previous part's `PR #<n> <url>` line and mark it `merged`.

Load the skills these phases actually need, then execute:

- `executing-plans` (inline batches) or `subagent-driven-development` (fresh subagent per task): same choice as /j-execute-plan, made without asking by `subagent-driven-development`, Execution Mode, which states the choice and logs it.
- `test-driven-development` for each TDD phase.
- `documentation-validation` for the per-phase doc deltas.
- Whatever domain skill the phases name.

Scope is this part's PR boundary. Later phases belong to the next /j-next run, which `executing-plans` Merge and Continue starts once this part's PR merges.

Maintain the plan file's living-document sections as you go: `## Progress` with commit SHAs, `## Decision Log`, `## Surprises & Discoveries`. They are how the next run of this command finds its place.

Honor the plan's validation gate before moving on, and stop on failure per `executing-plans`.

Run without pausing between batches, tasks, phases, or PRs. Stop only for a blocking question (`executing-plans`, When to Stop and Ask), to confirm a discovered plan path, or where `executing-plans` Merge and Continue says to.

Phase 4 ends with /j-diff-review, which opens this part's PR. Give that PR a title and body that cover this part's phases only, and say in the body which part of the plan it is.

## Phase 5: Report

Write this part's report yourself: the /j-diff-review report, plus the branch, the phases completed, and which tests ran with their result. Keep its PR URL on the last line. Post it, then act on it as `executing-plans` Merge and Continue says; this run ends there.

### Cross-References

- **command:/j-execute-plan**: executes a plan from its first part; /j-next carries each later PR boundary
- **command:/j-rebase**: refreshes an already-open PR; /j-next opens the next one
- **skill:writing-plans**: PR Boundaries, and the between-PRs reset sequence Phase 3 runs
- **skill:executing-plans**: the living-document ledger Phase 4 maintains
- **command:/j-diff-review**: closes the part and opens its PR

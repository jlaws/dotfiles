---
name: writing-plans
description: "Use when planning a multi-step implementation before coding."
---

# Writing Plans

## Overview

A plan is the set of decisions the implementer cannot make alone: which files to touch, the interfaces each task consumes and produces, test names with their assertions, the spec's values, and exact commands with expected output. A plan whose code blocks are most of its length has written the code instead. Give a function body only when the signature, the tests, and the spec leave the algorithm open. Bite-sized tasks. DRY. YAGNI. TDD. One commit per phase.

Target audience: a capable implementer with no context on this codebase.

**Where the plan lives:** every plan is a disk-backed working artifact, never conversation-only state.

- Prefer `scratchpad/plans/<feature-slug>.md` after confirming `scratchpad/` is ignored with
  `git check-ignore -q scratchpad/`.
- If the ignore check fails or there is no repository, use
  `${TMPDIR:-/tmp}/j-plan/<repo-id>/<feature-slug>.md`, where `<repo-id>` is a stable SHA-256 digest
  of the absolute repository root or working directory. The `j-plan` and `<repo-id>` directories MUST
  be owned by the current user, not symlinks, and mode `0700`; the file MUST be mode `0600`.
- Create the file as soon as planning starts with an exclusive, no-clobber operation, choose a
  non-colliding name, and update it after each research or decision step. The file is the source of
  truth.
- **MUST NOT keep the only copy in context.** Never use a tracked path such as `planning/`, and never
  commit the plan unless the user asks.

## Plan Document Header

Every plan MUST start with:

```markdown
# [Feature Name] Implementation Plan

**Purpose:** [Behavioral statement - what changes for the user/system]

BAD: "Implement caching layer"
GOOD: "After this change, repeated API calls for the same resource return cached results within 5ms instead of hitting the database"

**Architecture:** [2-3 sentences about approach]

**Tech Stack:** [Key technologies/libraries]

**Codebase Orientation:**
- Entry point: `path/to/main.ext`
- Key modules: `path/to/relevant/` - [what it does]
- Test runner: `command` (run from `directory/`)
- Config: `path/to/config` - [relevant settings]

**Global Constraints:** [rules from the spec that bind every task, copied verbatim]

## Risks
| Risk | Closed by |
|------|-----------|
| [what could be wrong] | [file:line, measurement, or inspection that closes it, or the test that will catch it] |

---
```

## Mandatory Phase Skeleton

Phases are the single unit of grouping - a plan is phases, a phase is tasks. Every plan uses this order. The ends are fixed; the middle expands to as many implementation phases as the work needs.

Each phase carries a goal, an acceptance check, and its own doc delta:

```markdown
## Phase 3: Retrieval rewrite

**Goal:** top-k recall above 0.9 on the eval set
**Acceptance:** `make gate` -> PASS
**Docs:** README retrieval section, `docs/api/search.md`

### Task 1: Write the failing recall test ...
### Task 2: Implement ...
### Task 3: Commit
```

A phase may also be a **decision gate** - prototype, measure, then choose - but only when the measurement needs something planning cannot reach: the real workload, production data, or code that does not exist yet. A measurement you can run now (a profiler, a prototype, a benchmark on the current tree) runs during planning, and its number goes in the plan. State the measurement and the branch it decides:

```markdown
## Phase 2: Evaluate cache strategy (prototype)

**Goal:** determine whether Redis or an in-memory LRU meets the 5 ms requirement
**Decision gate:** measure p99 after Task 5. If LRU exceeds 5 ms, Phase 3 uses Redis.
```

After a decision-gate phase the executor records the measurement and the branch it chose in the Decision Log and continues. It stops only when the result matches no branch the plan defined.

Phases are numbered from 1. There is no Phase 0.

### Phase 1 - Branch, then documentation

No plan starts on `main`. Phase 1 opens with branch hygiene:

```bash
git fetch origin main
git status --porcelain              # must be empty; stop and report if not
git checkout -b <type>/<short-description> origin/main
```

Branch naming follows `type/short-description`. If the plan spans multiple PRs, every later PR repeats this from a clean slate - see PR Boundaries below.

Then write the docs and READMEs describing the behavior the plan will create, before the code exists. The docs are the contract the implementation then satisfies. Name exact files; never write "update the docs". A deliverable that is docs-only touches no source files.

### Phases 2..N-1 - TDD implementation

Each follows `test-driven-development`: write the failing test, run it and confirm it fails for the right reason, write the minimal implementation, confirm green. The phase ends in one commit.

**Each of these phases leads with the doc delta for its own work, then the code.** Phase 1 sets the contract; later phases correct it wherever reality diverged. A phase that changes documented behavior without touching the doc in the same phase is incomplete.

Order them **risk-first**: the hardest or least-certain work goes first, so a wrong assumption surfaces while the plan is still cheap to change. Make each phase a **vertical slice** that produces something testable end to end, rather than a horizontal layer that proves nothing until the layer above it lands.

### Phase N - Validation gate

Prove the capability end to end, not just that the unit tests pass. State one of:

```
Benchmark: bench/retrieval_recall.py::test_top_k
Gate command: make gate  ->  expect PASS
```

```
Benchmark: N/A -- repo has no benchmark harness; the capability is validated by
`make verify` plus the Phase 3 acceptance check.
```

Extend an existing benchmark where one covers the surface; add a new one where none does. An unstated benchmark decision is a failed plan - silence is not N/A.

### PR Boundaries

One commit per phase. Every unit of plan work ends in a pull request, opened automatically once its phases pass their gates and the diff review closes the boundary - the executor does not stop to ask whether to open one. The executor then merges it and starts the next boundary (`executing-plans`, Merge and Continue).

**Size each PR for review.** Target about 3-5k changed lines per PR (insertions plus deletions, tests and docs included, generated files and lockfiles excluded); that is the ideal, not a hard requirement. A plan that fits one such PR ships as one PR. A larger plan splits at phase boundaries into PRs that are each independently shippable, and the plan states each PR's estimated changed lines. Each PR must land the tree in a valid state: its doc updates and its code updates ship together, so `post-ship-doc-sync` and a diff review find nothing stale. Each PR merges before the next boundary starts.

Between PRs, reset to a clean slate:

`git branch -d` cannot see a squash merge, so the loop compares each branch's whole diff with `origin/main` by patch id and force-deletes only on a match and prints each branch it keeps.

```bash
git checkout main
git fetch origin main
git reset --hard origin/main
git for-each-ref --format='%(refname:short)' refs/heads/ | while read -r b; do
  case "$b" in main|master) continue ;; esac
  if git merge-base --is-ancestor "$b" origin/main; then git branch -d "$b"
  elif [ "$(git cherry origin/main "$(git commit-tree --no-gpg-sign "$b^{tree}" -p "$(git merge-base origin/main "$b")" -m squash)" | cut -c1)" = "-" ]; then git branch -D "$b"
  else echo "kept: $b (no merge or squash match on origin/main)"
  fi
done
git checkout -b <type>/<next-description> origin/main
```

A plan that spans PRs states its boundaries explicitly: which phases belong to which PR, and what each PR is reviewable for.

### Pre-production

Assume the system is pre-production unless the plan says otherwise. Breaking changes are acceptable - prefer the clean design over a compatibility shim, and say so in the plan rather than leaving the reader to guess.

## Bite-Sized Task Granularity

Each step is one action with a checkable result:

- "Write the failing test" - step
- "Run it to make sure it fails" - step
- "Implement the minimal code to make the test pass" - step
- "Run the tests and make sure they pass" - step

A task is the smallest unit that carries its own test cycle and is worth a fresh reviewer's gate. Split a task whose title needs "and". Fold setup and docs into the task that needs them. The commit is the phase's final task, not a step inside every task.

## Task Structure

````markdown
### Task N: [Component Name]

**Behavioral check:** [Observable outcome when this task is done]

BAD: "Database layer is implemented"
GOOD: "`./bin/rails runner 'puts User.create!(name: \"test\").id'` prints an integer"

**Files:**
- Create: `exact/path/to/file.ext`
- Modify: `exact/path/to/existing.ext:123-145`
- Test: `tests/exact/path/to/test.ext`

**Interfaces:** Consumes: [signatures this task uses from earlier tasks]. Produces: [signatures later tasks rely on].

**Step 1: Write the failing test**

```language
def test_specific_behavior():
    result = function(input)
    assert result == expected
```

**Step 2: Run test to verify it fails**

Run: `test-command path/to/test::test_name`
Expected: FAIL with "function not defined"

**Step 3: Implement to the signature**

```language
def function(input: InputType) -> OutputType: ...
# Body only if the signature and the Step 1 assertions leave the algorithm open.
```

**Step 4: Run test to verify it passes**

Run: `test-command path/to/test::test_name`
Expected: PASS
````

A phase's final task commits the phase's work:

```bash
git add tests/path/test.ext src/path/file.ext
git commit -m "feat: add specific feature"
```

## Requirements

- **Exact file paths** - always, no "add to the appropriate file"
- **Decisions, not transcripts** - signatures, test names with assertions, and the spec's values; never "add validation here". The bar is unambiguous, not complete: every step lets the implementer write exactly one reasonable thing.
- **Exact commands** - with expected output, not "run the tests"
- **TDD integration** - each task = failing test → verify fail → implement → verify pass
- **Named mutations** - a task whose tests guard logic lists 2-4 specific wrong implementations its tests must reject (the change applied on create but not update; an unknown value accepted instead of refused). The implementer applies each as `test-driven-development` Proving a guard describes and reports the test that failed. An implementer left to choose its own mutations picks ones its tests already catch.
- **Self-contained tasks** - each task can be understood and executed independently
- **One commit per phase** - the phase's final task commits its work
- **Idempotent steps** - every step safely re-runnable. `CREATE TABLE IF NOT EXISTS`, not `CREATE TABLE`. `mkdir -p`, not `mkdir`. If a step fails midway, re-running it from the top must not corrupt state.
- **Resolve all ambiguities** - no "choose appropriate X" or "use a suitable library". Every decision is made in the plan. Research what the code or primary docs can answer; run what can be measured now. A decision-gate phase is only for a measurement planning cannot reach.
- **Risks closed with evidence** - every named risk gets a row in the Risks table naming the evidence that closes it (a file:line, a measurement, an inspection) or the test that will catch it. A risk whose mitigation is "measure first" is unfinished research.
- **Findings filed, not listed** - an unrelated defect found while planning goes to the repository's bug and task tracking mechanism, found and followed as the diff-review command's Step 6 describes; the plan names the entry. The plan holds no "recorded, not fixed" list.
- **Requirements, not history** - the plan states what to build and why. Decision history and review back-and-forth go in ADRs or nowhere.
- **No follow-up tail** - in-scope work is planned in full. No HANDOFF phase and no "known follow-ups" section for accepted scope.
- **Documentation task** - if the change alters public surface or documented behavior, include an explicit doc-update task; don't leave docs implicit. See `documentation-validation`.
- **Phase skeleton** - Phase 1 branch hygiene then docs, Phases 2..N-1 TDD, Phase N validation gate.
- **Stated validation gate** - the benchmark and gate command, or an explicit N/A with a reason.
- **Stated PR boundaries** - one PR, or which phases map to which PR, with each PR merged before the next starts, each with its estimated changed lines.
- **Bare minimum scope** - do the bare minimum the spec requires, no more. Plan no feature, capability,
  option, or abstraction it did not ask for; solve the original problem as concisely as possible. This
  limits scope, never quality: docs, tests, and the validation gate stay
  (`~/.agents/references/workflow/completeness-principle.md`, Where Thoroughness Stops). Fixing defects a
  review finds is not new scope.
- **Risk-first vertical slices** - hardest or least-certain phase first; each phase testable end to end rather than a horizontal layer.
- **Wide mechanical changes** - a change whose blast radius spans the codebase is the exception to vertical slicing. Sequence it expand-contract: add the new form beside the old, migrate in batches that each keep the suite green, then delete the old form. The old form lives only until the last batch; it is never a compatibility shim.
- **Decisions persisted** - every significant, not-easily-reversible decision has an ADR task (`docs/adr/<topic>/<slug>.md`), updating an existing record in place rather than adding a second file; minor ones are noted inline. See `~/.agents/references/architecture/architecture-decision-records.md`.
- **Assumptions stated** - the plan names its assumptions, numbered and falsifiable, across
  whichever rows apply. See `~/.agents/references/workflow/existing-code-discipline.md`.

## Self-Review (before handoff)

Before handing off, review the finished plan against this checklist and fix any gap:

- **Spec coverage** - every requirement maps to at least one task; nothing dropped.
- **Placeholder scan** - no "TBD", "add validation", "handle edge cases", or "choose appropriate X" remains; every decision is made in the plan. A step phrased "check whether", "if it turns out", "decide during", or "re-check after" is an unresolved question in disguise: resolve it now.
- **Risk evidence** - every risk row names its closing evidence or catching test.
- **No follow-up tail** - nothing in accepted scope is deferred to a HANDOFF or follow-ups section.
- **Type/signature consistency** - function and type signatures match across every task that references them.
- **Decision scan** - every step lets the implementer write exactly one reasonable thing. A line that decides nothing is a gap; a function body the signature and tests already determine is a transcript. Fix both. Name YAGNI and DRY as constraints where a task invites over-building.
- **Proportion** - compare the plan to the change it describes. If code blocks are most of the plan, it is a transcript: replace bodies with signatures, test names, and assertions, then check each step is still unambiguous.
- **Documentation coverage** - a change that ships a public-surface or behavior change has a doc-update task, or the plan states docs are N/A with a reason.
- **Skeleton conformance** - Phase 1 fetches and branches off `origin/main`, then writes docs; the last phase is the validation gate; every middle phase leads with its own doc delta.
- **Validation gate stated** - a named benchmark and gate command, or an explicit N/A with a reason.
- **PR size** - each PR boundary sits near the 3-5k changed-line target, or the plan says why not.
- **Conventions** - the plan shows conformance to the conventions digest when one exists; a deviation carries an ADR-backed exception.
- **Risk order and slicing** - the riskiest work is first, and no phase is a horizontal layer that proves nothing on its own.

## Execution Handoff

After the self-review, report the saved path. Once the user approves the plan, execute it in this
session by following `$cmd-j-execute-plan` for that path; it picks inline or subagent mode from the plan, so
there is no mode to ask about. Before approval, stop at:

```
Plan saved to `<plan-file-path>`. Execute it with $cmd-j-execute-plan.
```

Each PR boundary's phases run to green, then `$cmd-j-diff-review` fixes what it finds and opens the PR. The executor merges each PR and continues with `$cmd-j-next` until the plan is complete,
then summarizes all changes with every PR link.

## Common Mistakes

| Bad | Good |
|-----|------|
| "Add validation" | The specific checks, as test assertions |
| "Update the tests" | Exact test names with expected assertions |
| "Run the test suite" | `npm test -- --grep "feature"` → Expected: 5 pass |
| "Modify the config" | Exact config changes with file path and line numbers |
| A task whose title needs "and" | Split it into two tasks |
| Assuming reader knows the codebase | Explain where things are and why |
| "Choose an appropriate cache strategy" | "Use `lru-cache` with TTL=300s, max=1000 entries" |
| "Task complete when module works" | Behavioral check with exact command + expected output |
| `CREATE TABLE users (...)` | `CREATE TABLE IF NOT EXISTS users (...)` |
| "Implement the `Widget` abstraction" | Specify exact methods, signatures, return types |
| "Set up the ORM" | Name the library, version, and config file path |
| Code blocks that are most of the plan | Signatures, test names, assertions |

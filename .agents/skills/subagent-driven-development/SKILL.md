---
name: subagent-driven-development
description: "Use when executing a plan with isolated tasks delegated."
---

# Subagent-Driven Development

**Core principle:** Fresh subagent per task + per-task review (spec + quality) + a diff review at the boundary = high quality, fast iteration.

Each task runs in an isolated subagent context instead of inheriting session history. The orchestrator (you) stays thin: dispatch, review, integrate. This keeps the main context small enough to run for hours without compaction.

## Execution Mode

Read the plan's current PR boundary and pick the mode yourself, without asking. Weigh the signals
together; there is no task-count threshold.

| Signal | Subagents (this skill) | Inline (`executing-plans`) |
|--------|------------------------|----------------------------|
| Task specs | Complete and self-contained: files, steps, acceptance | Need live back-and-forth |
| Coupling | Mostly disjoint files, little hand-off between tasks | Shared files, later tasks consume earlier output |
| Context pressure | Inline would exhaust context: many tasks, or large files to read | Fits comfortably in one context |

Inline on a tie. State the mode and what decided it (the signals, or "tie") in one line, record the
same line as a Decision Log entry, then start.

Both modes share the same living-document ledger (below). This skill is the *dispatch* mode; `executing-plans` is the *inline batch* mode.

## The Process

### Step 0: Plan Pre-Scan

Read the whole plan once before Task 1. Flag internal contradictions, inconsistent signatures across tasks, or ordering problems. Raise them with the user before dispatching anything.

### Step 1: Per-Task Cycle

For each task in order:

1. **Extract the task brief.** Write the single task's requirements (behavioral check, files, steps, acceptance) to a scratch file, e.g. `scratchpad/briefs/task-NN.md`. Do NOT paste the whole plan into the dispatch prompt.
2. **Dispatch the implementer subagent** with: the brief file path, the model for this task (see Model Selection), explicit constraints (what NOT to touch), and the deliverable (code + passing tests, left uncommitted in the working tree). Answer clarifying questions if the implementer asks. Tell the implementer how to handle gaps: on a reversible ambiguity, take the reading most consistent with the brief's goal and the existing code, record it in its report under a `Decisions` heading, and continue; return early only for a choice that is hard to reverse. Where the brief's reference to an existing thing (a path, a symbol) contradicts the code, follow the code and the goal, and report the mismatch; never apply this to the change the brief asks for.
3. **Implementer self-reviews.** It follows TDD (failing test -> implement -> pass) and reports the files it touched. It does not commit: the phase commits once, when its last task passes (`writing-plans`, PR Boundaries).
4. **Generate the review package.** `git diff <phase-base>` scoped to the task's files: capture to a scratch file rather than pasting a large diff into the reviewer prompt.
5. **Dispatch the task reviewer.** It MUST return **both** verdicts, **spec compliance first, then code quality**:
   - **Spec compliance**: does the diff satisfy the task brief's behavioral check and acceptance? Flag any acceptance item that **cannot be confirmed from the diff alone** for the orchestrator to resolve: never assume it holds. Treat any **unrequested addition** (extra code, deps, files beyond the brief) as a finding: scope creep is a failure, not a bonus. Give the reviewer the implementer's `Decisions`; it judges each against the brief's goal, not as a deviation.
   - **Code quality**: smells, edge cases, error handling, naming, test quality.
   - An implementer's report is a claim, and its design rationale ("kept simple per YAGNI") is self-grading: a stated rationale never downgrades a finding's severity.
   Reviewer output is a severity-labeled findings list (Critical / Important / Nit).
6. **Fix loop.** If Critical/Important findings exist, dispatch one fix subagent with the whole findings file, then re-review only the fix diff: the re-reviewer marks each prior finding ADDRESSED or NOT ADDRESSED and flags new breakage in that diff, without re-raising settled findings. Never dismiss findings pre-emptively in the reviewer prompt. Stop after two fix rounds that leave a Critical/Important finding open: report the task as blocked with the findings file and `git status`, leave the working tree as it is, and stop the run: do not mark the task done, start the next task, or commit the phase until the user decides.
7. **Otherwise, mark the task done** in the ledger. When it is the phase's last task, run the phase's acceptance check, commit the phase, and record the SHA against the phase.

### Step 2: Close the Boundary

After all tasks, close the boundary as `executing-plans` Step 5 does: `$cmd-j-diff-review` reviews the whole
branch, then opens the PR. Dispatch one fix subagent with all rung-1 findings, not one per finding; it commits each fix on its own, the
orchestrator verifies each commit, and the two-attempt rule counts per finding. The ladder's two-attempt rule governs these fixes, not Step 1.6's
two-round stop. Then load `executing-plans` and follow its Merge and Continue from that report onward.

## File-Based Handoffs

Everything you paste into a dispatch prompt stays resident in your context. Hand artifacts over **as files**:

- **Task brief** -> `scratchpad/briefs/task-NN.md` (extracted from the plan).
- **Review package** -> `git diff <base>..<head>` captured to a scratch file; pass the path.
- **Findings** -> reviewer returns its concise report (`subagent-report-contract`); when a fix or later handoff needs a file, the orchestrator saves that report and passes its path. Ask the reviewer for missing evidence before saving an incomplete report.

No helper scripts required; `git diff` + a scratch file is the whole mechanism.

`scratchpad/` is gitignored working space and must never be committed. If the repo does not ignore it yet, add it to `.gitignore` before writing the first brief.

## Model Selection

Follow the active environment's delegation policy first (for example, task-based routing where routine work and final reviews do not automatically escalate to the top tier). When the environment defines no tool-specific policy, fall back to this table:

Always specify the model explicitly when dispatching, and judge the tier by cost per completed task: a cheaper tier that fails also pays for the retry.

| Task complexity | Model tier |
|-----------------|-----------|
| Mechanical, 1-2 files, complete spec, tests check the result | cheap/fast |
| Multi-file integration, routine review | standard |
| Architecture, ambiguous, complex diagnosis | most capable |

## Progress Ledger

Maintain the same living-document sections as `executing-plans`, in the plan file, so work survives compaction:

```markdown
## Progress
- [ ] Phase 2: Schema and model
  - [x] Task 1: Setup schema
  - [ ] Task 2: Model layer ← current

## Decision Log
| Task | Decision | Rationale |
|------|----------|-----------|

## Surprises & Discoveries
- Task 1: ...
```

## Red Flags

- Pasting the full plan or a large diff into a dispatch prompt (use files)
- Dispatching without specifying the model
- Skipping the reviewer, or only getting one of the two verdicts
- Softening the reviewer prompt to avoid findings
- Marking a task done with Critical/Important findings unresolved
- Letting the orchestrator start editing task code itself (it dispatches, it does not implement)

## Integration

**Receives plans from:** `writing-plans`
**Alternative to:** `executing-plans` (inline mode); same ledger, different dispatch
**Uses:** `verification-before-completion` for every verdict; `dispatching-parallel-agents` when independent tasks can run concurrently
**Hands off to:** the diff-review command after the last task; its Step 7 opens the PR; `executing-plans` Merge and Continue takes it from there

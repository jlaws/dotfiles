---
name: dispatching-parallel-agents
description: "Use when independent tasks can run concurrently."
---

# Dispatching Parallel Agents

**Core principle:** One agent per independent problem domain, dispatched concurrently; parallel investigation beats sequential when the problems don't share state.

## When It Works

- Multiple failures with **unrelated** root causes
- Each investigation needs no shared context
- Problems live in **different subsystems**
- Agents won't edit overlapping code

## When to Avoid

- Failures are interconnected (one cause, many symptoms)
- Understanding requires seeing the whole system at once
- Agents would edit the same files (write conflicts)
- The result of one investigation changes how you'd scope the next (sequence instead)

## The Dispatch Mechanism

**Multiple subagent (Agent tool) calls in a single message run in parallel.** Sequential messages do not.

Each brief must be:

- **Focused**: one test file, one subsystem, one problem
- **Self-contained**: all background the agent needs; it can't see your context
- **Explicit about constraints**: what it must NOT change
- **Specific about the deliverable**: exact output format (findings file, patch, summary)
- **Outcome over procedure**: give the goal and exit criteria, not steps, for research, review, and exploration briefs; the constraints bullet above is the guardrail. A numbered procedure caps the result at your plan. A plan task's steps are the plan's decisions and stay.

Hand large inputs over as files (see `subagent-driven-development` handoffs), not inline text.

## Model Tiers

The session orchestrates; subagents run on `opus` or lower. Work beyond opus returns to the session
instead of going to a `fable` subagent.

| Tier | Use for |
|------|---------|
| `opus` | The default: implementation, review, research, fixes |
| `sonnet` | Mechanical work on one or two files with a complete spec that a test or check verifies |
| `haiku` | Lookups, inventories, bulk mechanical sweeps |

How each agent type gets its tier:

- **Named agents** carry a tier in their definition. Pass `model` only to step down for a narrow task.
- **`general-purpose`** runs on `CLAUDE_CODE_SUBAGENT_MODEL` (`opus` in `settings.json`) when the call passes no `model`. From a `sonnet` or `haiku` subagent that is a step up, so pass the lower tier there.
- **`Explore` and `Plan`** do not take that variable. Pass `model` on each call.
- **A fork** always runs on its parent conversation's model and takes no override. Use one only when the task needs this conversation's history.

## Workspace Selection

Say where each agent works, in its brief. The caller's working tree is almost always right: it is the
only tree holding your uncommitted changes, so anything that reads your work (review, audit, search,
analysis) belongs there. A separate worktree earns its cost only when agents write to the same files
at once.

A worktree is a fresh checkout, not a copy of your workspace. It carries no uncommitted changes, and
its base commit comes from the `worktree.baseRef` setting, whose default (`fresh`) branches from
`origin/<default-branch>`. That setting governs the Agent tool's `isolation: "worktree"` the same way
it governs `--worktree` and `EnterWorktree`. An agent handed one reads a different commit and reports
on code you did not write, with no error to warn you.

Symptom: findings that describe the pre-change code, or a clean verdict on a diff you know is risky.
`git worktree list` settles it; a listed commit that is not your HEAD means those runs are worthless.

## Report Contract

What an agent returns, and how short it may be without losing substance, is owned by
`subagent-report-contract`. Restate its digest requirement in any frozen packet you build: an agent's
own definition is not guaranteed to supply it.

## Post-Run Integration

Parallel agents finishing is not the end. After they return:

1. **Check for conflicting edits**: did two agents touch the same file? Reconcile.
2. **Review each report against the diff**: treat a subagent's report as peer input, not proof. Its report describes what it meant to find; the diff shows what is there. The report is the only artifact, so anything it omits is gone: if a finding looks thin or two agents disagree, re-dispatch that lens with a narrower question rather than guessing at what it left out.
3. **Run the full suite**: parallel fixes that each pass in isolation can still break in combination.

## Red Flags

- Dispatching interconnected problems in parallel (findings contradict, fixes fight)
- Briefs that assume the agent shares your context
- No stated constraint, so agents wander outside scope
- Trusting parallel summaries without checking the combined diff + full suite
- Parallelizing work that edits overlapping files

## Orchestration Limits & Patterns

For large or automated fan-outs (e.g. the harness Workflow tool), apply these:

- **Concurrency cap**: run about 16 agents at once (or fewer); excess should queue, not all launch together.
- **Total-spawn ceiling**: bound the total agents a run may create; a runaway loop is a bug.
- **Gauge cost on a slice first**: run one representative unit before fanning out the whole set; extrapolate cost and fix the brief before committing to N.
- **Isolated copy per parallel edit**: agents mutating the same files concurrently each need their own worktree (see Workspace Selection above and `using-git-worktrees`).
- **Forks and resume**: a fork inherits the conversation, reads the parent's prompt cache, and cannot fork again. Explore and Plan agents are one-shot. `SendMessage` resumes `general-purpose` and custom agents. Reviewers never fork: a review needs a fresh context with no author intent.
- **Adversarial cross-check**: route each finding to an independent verifier and report only survivors (see `code-review-patterns` debate mode). A finding one agent produced and the same agent confirmed is not verified.
- **Scoped checks per writer**: a parallel writer runs only the tests for the files it changed, plus lint and typecheck. Anything that binds a fixed port, starts its own server, or writes shared build output runs once in the orchestrator after integration: several writers each running the full suite saturate the machine and collide on ports, and the collisions read as test failures. A test that times out is a finding to report with its duration, not to rerun.

### Choosing an execution mode

| Question | Inline (this context) | Subagents (dispatch) | Deterministic workflow |
|----------|----------------------|----------------------|------------------------|
| Who holds the plan? | You | You (thin orchestrator) | The script |
| Where do results live? | Conversation | Files (briefs, findings) | Structured returns |
| Repeatable / resumable? | No | Partly | Yes (same script + args) |
| Scale | A few steps | Tens of tasks | Hundreds, pipelined |

Reach for a workflow when control flow should be deterministic (loops, fan-out, verify gates); dispatch when judgment-heavy tasks are independent; stay inline when the work is small or tightly coupled.

## Integration

**Pairs with:** `subagent-driven-development` (run independent plan tasks concurrently)
**Uses:** `verification-before-completion` for the evidence hierarchy when weighing what an agent reports
**See also:** `~/.claude/CLAUDE.md`, Delegation

---
status: accepted
topic: workflow
created: 2026-12-31
updated: 2026-12-31
---
# Subagents run below the orchestrator

## Context

Sessions here run on Fable. A subagent resolves its model in this order: the per-call `model`, the
`model` in its definition, `CLAUDE_CODE_SUBAGENT_MODEL`, then the parent conversation's model
(code.claude.com/docs/en/sub-agents, fetched 2026-12-31). The same page states the exceptions:

- `general-purpose` sets no model, so it runs on the parent's.
- `Plan` inherits the parent's model, and the variable alone does not change it.
- `Explore` under a Fable parent runs on Opus with a subscription, a Console account, or a gateway
  reached through `ANTHROPIC_BASE_URL`. On Bedrock, Google Cloud's Agent Platform, Foundry, Claude
  Platform on AWS, and a Claude apps gateway it stays on Fable. The variable alone does not change
  it either.
- A fork runs on its parent conversation's model and takes no override.
- A nested subagent with no model of its own takes the variable when it is set, and otherwise its
  spawner's model.
- `CLAUDE_CODE_SUBAGENT_MODEL_FORCE=1` ignores every definition's `model` and blocks a per-call one.

So under a Fable session every unpinned implementer, reviewer, and fix subagent ran on Fable. The
knowledge base said nothing against it: its tier table read "cheap/fast, standard, most capable",
and seven agents sat on `sonnet` by an older judgment.

## Decision Drivers
* **The top tier orchestrates.** Fable holds the plan, the context, and the judgment calls; the
  dispatched work is narrower than the session.
* **One rule, enforced where it can be.** A default that depends on each dispatch remembering a
  parameter fails silently.
* **Lower tiers stay reachable.** A lookup or a mechanical edit should not pay for opus.

## Decision

Subagents run on `opus` or lower. No subagent runs on `fable`.

- `opus` is the default: implementers, reviewers, research lenses, fix subagents.
- `sonnet` is for mechanical work on one or two files with a complete spec that tests verify.
- `haiku` is for lookups, inventories, and bulk mechanical sweeps.
- Work beyond opus returns to the session. The orchestrator settles the design, then dispatches.

Every agent in `.claude/agents/` pins `opus`, except `create-pr`, which stays on `sonnet`: it stages,
commits, pushes, and opens a pull request. `.claude/settings.json` sets
`CLAUDE_CODE_SUBAGENT_MODEL=opus`, which catches `general-purpose` and any agent that declares no
model. The orchestrator passes `model` to `Explore` and `Plan`, and prefers a named agent to a fork.
The ladder is owned by `.claude/skills/dispatching-parallel-agents/SKILL.md`, Model Tiers;
`.claude/CLAUDE.md` holds one line and the pointer.

Commands are unchanged: they inherit the session model
([Commands inherit the session model](commands-inherit-the-session-model.md)).

## Rationale

The variable sits third in the model order, so it fills only the gap: a definition's tier and a
per-call tier both still win. That makes opus the default for the unpinned case without flattening the
ladder. Pinning the agents rather than leaving them on `inherit` keeps their tier the same whatever
model the session runs.

## Consequences
**Gained**: a Fable session no longer spawns Fable by omission. The tier ladder names real aliases,
so a dispatch has one answer.
**Accepted**: six agents (`business-analyst`, `devops-engineer`, `documentation-writer`,
`frontend-engineer`, `language-specialist`, `test-writer`) cost more per run than they did on
`sonnet`; the cost was not measured. The workflow smoke estimate in `evals/kbeval/affected.py`
(`SMOKE_USD`) was measured at the old tiers and is not re-measured here. A session on `sonnet` now
dispatches subagents a tier above itself, and so does a `sonnet` or `haiku` subagent that spawns
`general-purpose` without a `model`. `Explore`, `Plan`, and forks are covered by prose only. Nothing
reports which model a subagent ran on, so a dispatch that lands on Fable is not detected at runtime.

## Ruled Out

| Idea | Why ruled out | When |
|------|---------------|------|
| Pin `j-plan` and `j-execute-plan` to `fable` | A command's pin re-reads the history uncached and holds for one turn; the session already picks the orchestrator | 2026-12-31 |
| Set `CLAUDE_CODE_SUBAGENT_MODEL_FORCE` | It ignores each definition's `model` and blocks a per-call one, so `create-pr` and every `sonnet` or `haiku` dispatch would run on opus | 2026-12-31 |
| Allow `fable` subagents for the hardest tasks | The session is already Fable and holds the context the hard task needs; a second Fable starts without it | 2026-12-31 |
| Enforce the agent tier in `audit.py` | The script is synced to `~/.claude/scripts/` and audits other repositories, where a `fable` agent can be legitimate | 2026-12-31 |
| Prose only, no variable | A dispatch that omits `model` runs on Fable with no error | 2026-12-31 |

## Enforcement
- Owner: `.claude/skills/dispatching-parallel-agents/SKILL.md` (Model Tiers), `.claude/settings.json` (`env`), `.claude/agents/*.md` frontmatter
- Pinned by: `tests/test_agent_config.py::AgentConfigArchitectureTests::test_unpinned_claude_subagents_default_to_opus`, `::test_no_claude_agent_runs_at_the_orchestrator_tier`, and `::test_tier_ladder_keeps_its_owner_and_its_order`. The per-call `model` for `Explore` and `Plan`, and the preference for a named agent over a fork: nothing, convention only (`.claude/skills/dispatching-parallel-agents/SKILL.md`, Model Tiers)
- Not pinned: which of `opus`, `sonnet`, or `haiku` each agent uses; a move between them passes. A
  `CLAUDE_CODE_SUBAGENT_MODEL_FORCE` set in a machine's own `~/.claude/settings.json` survives sync,
  because the merge keeps keys the repo does not ship

## Reversal Conditions

- Claude Code applies `CLAUDE_CODE_SUBAGENT_MODEL` to `Explore`, `Plan`, and forks without the force
  flag. The prose rules for them then have nothing left to do.
- Measured retries show opus subagents costing more per completed task than Fable ones on the work
  this knowledge base dispatches. No such measurement exists today; it would have to be built.
- Opus stops being the tier below the session model.

## Related
- [Commands inherit the session model](commands-inherit-the-session-model.md)

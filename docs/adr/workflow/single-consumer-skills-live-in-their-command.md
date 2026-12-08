---
status: accepted
topic: workflow
created: 2026-12-08
updated: 2026-12-08
---
# Single-consumer skills live in their command

## Context

Every skill adds its name and description to the listing that loads on each request. A skill whose
only consumer is one command spends that budget for no gain: the command already loads on demand and
can carry the body itself. The headroom policy in `evals/README.md` defaulted to trimming rules, not
cases, and cutting an asset whole needed no owner rule. That default kept low-value assets
alive and left the listing over its budget.

## Decision Drivers
* **Must keep the always-loaded listing small**: each skill description is paid on every request
* **Should keep one home per body of guidance**: a skill and a command that duplicate each other drift
* **Should let the owner prune**: a measured headroom gap is evidence, not a veto

## Decision

We will let **the owner delete or fold any KB asset**, and fold single-consumer skills into their command:
- A skill whose only consumer is one command is folded into that command, in all three trees in one commit.
- A deleted non-`j-` skill gets `AGENT_REMOVALS` entries for its directory in `.claude/skills`, `.agents/skills`, and `.gemini/antigravity-cli/skills`. Deleted or renamed `j-*` commands need none; the orphan globs prune them.
- Guidance that outlives its skill moves to a reference, present in both reference trees with the same headings.
- Helper scripts the folding command still runs move to `.claude/scripts/` (synced to `~/.claude/scripts/`); other non-markdown helper files (graph sources, render scripts) are dropped with the skill.

## Rationale

The command is the only reader, so the skill listing entry is pure cost. Folding keeps the body
reachable and removes the entry. A reference keeps guidance that other assets still cite. Removal
entries stop a stale install from holding listing budget after the repo drops the skill.

## Consequences

**Gained**: a smaller listing; one home per body of guidance; owner decisions are not blocked by headroom output.
**Accepted**: a deleted asset's eval cases go with it; a folded skill can no longer be invoked on its own.

## Ruled Out
| Idea | Why ruled out | When |
|------|---------------|------|
| No discriminating case means trim rules, not cases, by default | owner, 2026-12-08: delete and merge first, then trim | 2026-12-08 |

## Enforcement
- Owner: `evals/README.md`
- Pinned by: `tests/test_dotfiles.py` pins removal entries for the skills listed in `RETIRED_SKILLS`

## Reversal Conditions
A folded skill gains a second consumer, so its body is no longer read by one command alone.
A deleted asset's behavior is missed in practice (an eval case or a session shows plain Claude failing what the asset fixed); restore it from git history with a discriminating case.

## Related
- [Skills do not pre-approve tools](skills-do-not-pre-approve-tools.md)
- [Reference tree section parity](reference-tree-section-parity.md)

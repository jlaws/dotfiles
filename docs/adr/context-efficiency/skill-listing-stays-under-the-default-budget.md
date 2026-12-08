---
status: accepted
topic: context-efficiency
created: 2026-12-08
updated: 2026-12-08
---
# The skill listing stays under the default budget

## Context
Claude Code lists every model-invocable skill and command (name plus description) in one block the
model reads to choose a skill. Past its budget, descriptions are cut short. On 2026-12-08 the
`.claude` listing measured 8,222 chars, led by `j-paper`, `j-execute-plan`, `j-animate`, `j-review`,
and `j-explain` (each over 380 chars before the trim).

What the ceiling rests on:
1. The default listing budget is 1% of the context window (Claude Code skills docs, "Skill
   descriptions are cut short"). For a 200,000-token model that is 2,000 tokens, taken as 8,000
   chars at 4 chars per token. The character figure is unverified in the docs.
2. `disable-model-invocation: true` removes a description from the listing (same page, "Control who
   invokes a skill"). Whether the name stays is unverified; the count includes neither.
3. Names of listed entries are always present, so the count is `len(name) + len(description)`.
4. The eval sandbox prefixes names with `kb:` (3 chars per entry). The 1,000-char gap between the
   ceiling and 8,000 covers that, per-entry separators, and slack for error in the assumed budget.
5. Unverified: whether Claude Code's bundled skills share the sandbox listing.
6. Fitting the budget may not raise trigger recall. On 2026-12-08 a 60,000-char budget changed
   nothing on two probe cases (2 of 6 fired with and without it; `evals/README.md`). Nothing in the
   sandbox exposes the listing, so "every description loads" is inferred from the ceiling.

The trim gate's baseline trigger run (purpose `trim-base`, all 20 candidate commands, 3 runs per
model) ran on 2026-12-08 before any description changed and cost $8.43 on Sonnet and $17.34 on
Opus; the after run cost $7.79 and $16.04. Eighteen shortened descriptions passed. `j-data`
(should-fires 4/6 to 3/6) and `j-review` (6/6 to 5/6) regressed, kept their prior descriptions, and
passed a rerun. The listing then measured 5,791 chars. Per-command results are in the PR
description.

## Decision Drivers
* **Must keep every description whole** in the listing the model chooses from
* **Must not lower trigger recall** for a command whose description is shortened
* **Should make growth a decision** rather than drift, as the always-loaded byte ceilings do

## Decision
We will hold the listing at **at most 7,000 chars**, counted as the name plus the description of
every `.claude/skills/*/SKILL.md` and every `.claude/commands/*.md` whose frontmatter does not set
`disable-model-invocation: true`. `SKILL_LISTING_CEILING_CHARS` and `listing_entries` in
`tests/test_agent_config.py` pin it; the failure message names the total and the five largest
entries.

By convention, command descriptions are written to at most 200 chars, one quoted line. `j-review`
keeps its longer description: its shortened one regressed in the trim gate.

A changed command description passes the trim gate before it ships: trigger evals before
(`trim-base`) and after (`trim-final`) on both models at 3 runs, read through
`python3 -m evals.kbeval.hillclimb adopt`. A command regressed when its `existing-should` criterion
fails, or its near fires after exceed its near fires before. A regressed command gets its earlier
description back.

## Rationale
The listing is a recurring cost on every request and the one place a description does its job, so
a cut description is a silent trigger failure. A test fails on the diff that crosses the line,
which is when the trade-off is cheapest to make. Trimming commands rather than skills meets the
ceiling: commands carried the longest descriptions, and the gate measures what a trim costs.

## Consequences
**Gained**: Every listed description fits the assumed default budget with 1,000 chars of margin.
Growth past the ceiling is a deliberate, reviewed bump.

**Accepted**: The budget in chars is inferred (assumptions 1 and 5), so the real budget may be
smaller. Shorter command descriptions carry less routing text; the trim gate bounds that risk on
the existing trigger cases only. The next baseline's trigger recall is not comparable with 2026-12.

## Ruled Out
| Idea | Why ruled out | When |
|------|---------------|------|
| Raise `skillListingBudgetFraction` | The eval sandbox loads no settings, so evals would not see it | 2026-12-08 |
| Pass `SLASH_COMMAND_TOOL_CHAR_BUDGET` | No measured effect on the 2026-12-08 probe | 2026-12-08 |
| An `audit.py` check | That tool runs on other repos, whose listings are not this one | 2026-12-08 |
| A second per-command length test | The total is what the budget limits; the 200-char rule is authoring guidance | 2026-12-08 |
| Smoke at one run as the trim gate | One run cannot show a regression | 2026-12-08 |

## Enforcement
- Owner: `.claude/skills/*/SKILL.md` and `.claude/commands/*.md` descriptions
- Pinned by: `tests/test_agent_config.py::AgentConfigArchitectureTests::test_claude_skill_listing_fits_the_default_budget`
  and `test_listing_entries_skip_user_only_commands`

## Reversal Conditions
- Claude Code changes how the listing is built, so names and descriptions no longer share one
  budget.
- Claude Code documents the budget in chars, and the documented figure differs from 8,000.

## Related
- [Skill descriptions are tuned against held-out triggers](../workflow/skill-descriptions-are-tuned-against-held-out-triggers.md)
- [Side-effect commands are user-invoked](../workflow/side-effect-commands-are-user-invoked.md)
- [evals/README.md](../../../evals/README.md)

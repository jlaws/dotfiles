---
status: accepted
topic: workflow
created: 2026-11-14
updated: 2026-12-08
---
# Commands nothing invokes are user-invoked

## Context

A command nothing invokes, and that only makes sense when the owner types it, should be user-invoked,
so the model does not start it on its own. Side effects were the first reason given, but they are not required.
In observed sessions Claude invokes j-plan, j-next, j-rebase, j-create-pr, and j-brainstorm through
the Skill tool, and skills chain to j-diff-review and j-execute-plan. Nothing invokes j-pr-fix,
j-tdd, j-defrag, j-kb-audit, j-email-analysis, j-email-consolidate, or j-paper-analysis. Codex ignores `disable-model-invocation` and reads
`agents/openai.yaml` instead. Antigravity documents no invocation control.

Codex collects explicit skill mentions from user input only (`codex-rs/skills/src/selection.rs`,
openai/codex `c9870d0157`), so a `$skill` the model writes is not an explicit invocation.
`allow_implicit_invocation: false` hides the skill from the model's catalog and skill list, and
Codex has no skill-to-skill call. Measured on codex-cli 0.172.0: UNMEASURED. All three control runs
failed before the first turn with "The 'gpt-6.1-sol' model is not supported when using Codex with a
ChatGPT account", so no run reached a skill; the hidden-target condition was not run. The source
evidence above stands alone.

## Decision Drivers
* **Must not break observed flows**: commands the model or a skill invokes stay invocable
* **Should match across harnesses** where a harness offers a control

## Decision

We will make **exactly j-pr-fix, j-tdd, j-defrag, j-kb-audit, j-email-analysis, j-email-consolidate, and j-paper-analysis** user-invoked. The criterion: nothing
invokes the command and it only makes sense when the owner types it. A side effect is not required:
j-kb-audit audits, and edits only what the owner approves; it audits the owner's own knowledge base on request.

- Their `.claude/commands/` files set `disable-model-invocation: true`.
- Their `.agents/skills/cmd-j-*` twins carry `agents/openai.yaml` with implicit invocation off.
- No chain target carries `agents/openai.yaml`.
- No `.agents` skill keeps the inert `disable-model-invocation` key.

## Rationale

Only commands nothing invokes are flagged, so no chain breaks. Requiring a side effect as well would
leave an audit that edits only what the owner approves, which only the owner has reason to start, in the model's listing. Codex gets the same set through its
own control.

## Consequences
**Gained**: the model cannot start these commands unprompted.
**Accepted**: the model has no path to the comment-resolution method; the review command inlines
its commit rule. Claude reaches the other logic through `test-driven-development` and
`code-quality`. The path to the j-defrag logic was not there when
this was decided: at the 2026-11-16 baseline `refactoring-and-debt` fired in none of its 18 kb
runs (6 trigger-should, 12 effect, both models). Its description was rewritten on 2026-11-23, and
it then fired in 6 of 6 runs of its existing should case and 10 of 12 held-out runs
(`evals/README.md`, Trigger tuning). In the 2026-12 baseline its should cases fired in 15 of 18
runs, but in its effect cases, where the request is a refactoring task, not a question about
refactoring, it loaded in 1 of 18 kb runs: the path exists for a direct ask and is still mostly
unused during the work itself. j-kb-audit runs
only when typed. No KB asset invokes j-email-analysis, j-email-consolidate, or j-paper-analysis, so
the model can no longer reach their logic on its own. Other Codex command skills stay implicitly invocable, as they already were in practice.

## Ruled Out
| Idea | Why ruled out | When |
|------|---------------|------|
| Flag every command except the chain targets | Breaks the observed Skill-tool flows | 2026-11-14 |
| Flag none | Leaves unused side-effect commands model-invocable | 2026-11-14 |
| Flag side-effect commands only | A command such as j-kb-audit, which audits and edits only what the owner approves and only makes sense when the owner types it, would stay model-invocable | 2026-12-08 |
| Keep the `pr-comment-resolution` skill as Claude's path to the j-pr-fix method | The owner chose to fold it into `j-pr-fix` under the owner-may-fold clause of `single-consumer-skills-live-in-their-command.md`; folded 2026-12-08 | 2026-12-08 |
| Keep the inert `.agents` key | No harness reads it | 2026-11-14 |
| Turn off implicit invocation for `cmd-j-diff-review` | The executing-plans, subagent-driven-development, cmd-j-execute-plan, and cmd-j-next chains reach it by a model-written `$cmd-j-diff-review` | 2026-11-25 |

## Enforcement
- Owner: `.claude/commands/*.md` frontmatter and `.agents/skills/cmd-j-*/agents/openai.yaml`
- Pinned by: `tests/test_agent_config.py::AgentConfigArchitectureTests::test_side_effect_commands_nothing_invokes_are_user_only` and `::test_codex_user_only_commands_disable_implicit_invocation`

## Reversal Conditions
- A skill or coordinator starts invoking one of them.
- A harness changes its invocation semantics.
- Codex treats a model-written `$skill` mention as an explicit invocation (reopens the `cmd-j-diff-review` Ruled Out row).

## Related
- [Skills do not pre-approve tools](skills-do-not-pre-approve-tools.md)

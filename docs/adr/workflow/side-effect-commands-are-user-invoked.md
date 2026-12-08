---
status: accepted
topic: workflow
created: 2026-11-14
updated: 2026-12-07
---
# Side-effect commands are user-invoked

## Context

Task skills with side effects should be user-invoked, so the model does not start them on its own.
In observed sessions Claude invokes j-plan, j-next, j-rebase, j-create-pr, and j-brainstorm through
the Skill tool, and skills chain to j-diff-review and j-execute-plan. Nothing invokes j-pr-fix,
j-tdd, j-defrag, or j-review-claudemd. Codex ignores `disable-model-invocation` and reads
`agents/openai.yaml` instead. Antigravity documents no invocation control.

Codex collects explicit skill mentions from user input only (`codex-rs/skills/src/selection.rs`,
openai/codex `c9870d0157`), so a `$skill` the model writes is not an explicit invocation.
`allow_implicit_invocation: false` hides the skill from the model's catalog and skill list, and
Codex has no skill-to-skill call. Measured on codex-cli 0.172.0: UNMEASURED. All three control runs
failed before the first turn with "The 'gpt-6.1-sol' model is not supported when using Codex with a
ChatGPT account", so no run reached a skill; the hidden-target condition was not run. The source
evidence above stands alone.

A command that downloads from the network, and that nothing chains into, is user-invoked too; j-security is one.

## Decision Drivers
* **Must not break observed flows**: commands the model or a skill invokes stay invocable
* **Should match across harnesses** where a harness offers a control

## Decision

We will make **exactly j-pr-fix, j-tdd, j-defrag, j-review-claudemd, and j-security** user-invoked:
- Their `.claude/commands/` files set `disable-model-invocation: true`.
- Their `.agents/skills/cmd-j-*` twins carry `agents/openai.yaml` with implicit invocation off.
- No chain target carries `agents/openai.yaml`.
- No `.agents` skill keeps the inert `disable-model-invocation` key.

## Rationale

Only commands nothing invokes are flagged, so no chain breaks. Codex gets the same set through its
own control.

## Consequences
**Gained**: the model cannot start these side-effect commands unprompted.
**Accepted**: Claude reaches the same logic through `pr-comment-resolution`,
`test-driven-development`, and `code-quality`. The path to the j-defrag logic was not there when
this was decided: at the 2026-11-16 baseline `refactoring-and-debt` fired in none of its 18 kb
runs (6 trigger-should, 12 effect, both models). Its description was rewritten on 2026-11-23, and
it then fired in 6 of 6 runs of its existing should case and 10 of 12 held-out runs
(`evals/README.md`, Trigger tuning). In the 2026-12 baseline its should cases fired in 15 of 18
runs, but in its effect cases, where the request is a refactoring task, not a question about
refactoring, it loaded in 1 of 18 kb runs: the path exists for a direct ask and is still mostly
unused during the work itself. j-review-claudemd runs
only when typed. j-security has no model-invocable path; `/j-audit` remains the model-invocable review. Other Codex command skills stay implicitly invocable, as they already were in practice.

## Ruled Out
| Idea | Why ruled out | When |
|------|---------------|------|
| Flag every command except the chain targets | Breaks the observed Skill-tool flows | 2026-11-14 |
| Flag none | Leaves unused side-effect commands model-invocable | 2026-11-14 |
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

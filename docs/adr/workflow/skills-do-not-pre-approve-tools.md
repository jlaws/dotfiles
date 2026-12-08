---
status: accepted
topic: workflow
created: 2026-11-14
updated: 2026-12-08
---
# Skills do not pre-approve tools

## Context

`allowed-tools` in a skill or command pre-approves the listed tools for the invoking turn. It
restricts nothing: every other tool stays available under the normal permission rules. Skills in
this KB set it believing it scoped their tools. Most granted bare `Bash`, some granted `Write` or
`Edit`, and one granted `WebFetch` and `WebSearch` beside `Bash`. Each grant silently widened what
ran without a prompt while the skill was active.

## Decision Drivers
* **Must not widen permissions by accident**: a skill load should never auto-approve arbitrary shell commands or writes
* **Should keep one owner for pre-approval**: `.claude/settings.json` already holds the allowlist

## Decision

We will keep **pre-approval out of skills and commands**:
- No Claude skill or command grants an unscoped `Bash`, `Write`, `Edit`, `NotebookEdit`, `WebFetch`, or `WebSearch`.
- Skills drop `allowed-tools`. The only KB asset that pre-approves tools is the user-only `j-kb-audit` command, with one `Bash(python3 ~/.claude/scripts/<script>.py ...)` grant per audit script. The scripts live in `.claude/scripts/`, synced to `~/.claude/scripts/`. Naming each script, rather than `scripts/*`, keeps a `../` path out of the grant.
- A wildcard-only scope (`Bash(*)`, `Bash()`, `Bash(:*)`) counts as unscoped.
- `.claude/settings.json` owns all other pre-approval. Restriction uses `disallowed-tools`.
- No agent config pre-approves a command that runs an arbitrary program or repo-controlled code,
  launches an app, or sends data to a remote. An entry stays only if it can do none of the three.
  A family that mixes safe and unsafe subcommands is narrowed to the subcommands the KB runs.
  Antigravity permissions equal the Claude allow list, translated.

| Entry (Claude form) | Finding | Disposition |
|---|---|---|
| `npx *`, `xargs *`, `awk *`, `env` | run any program (`awk 'BEGIN{system()}'`, `xargs sh -c`, `env sh -c` in the prefix-matching harnesses) | removed |
| `chmod *`, `open *` | make a cloned file executable, then launch it | removed |
| `tee *` | writes any file; used only as a pipe sink | removed |
| `npm test *`, `eslint *`, `prettier *` | run package scripts or load repo JS config | removed |
| `git clone *`, `git clean *` | `--upload-pack` runs a command; `-fdx` deletes untracked work; no KB workflow runs either | removed |
| `gh *` | `gh api` POSTs, `gh gist create`, `gh extension install`, `gh alias set --shell` | narrowed to `gh pr view/list/diff/checks/create/edit/merge *`, `gh issue view/list/comment/close *`, `gh api *`, `gh run list/view *`, `gh repo view *` |
| `python3`, `python`, `uv`, `cargo`, `make`, `ruff`, `rg`, `find` (Antigravity only) | `-c`, `run`, `build.rs`, the repo Makefile (which un-prompts the paid eval targets), `--pre`, `-exec` | removed |
| `.codex/rules/default.rules` trailing one-line rules (`just ...`, `cargo ...`, benchmarks, a private `cd` path, `ps`, `ulimit`, `ci ...`) | another project's approvals, one naming a private path | deleted |
| `tsc *`, `swiftlint *`, `swiftformat *`, `npm list/outdated/audit/info *`, `agent-browser *`, read utilities, `git push/reset/branch *`, `cp/mv/mkdir/touch/sed *` | no code execution; or workflow-critical with the limit recorded below | kept |

## Rationale

The field does the opposite of what the skills meant. Dropping it removes the widening; the one
command that runs the audit scripts keeps a grant scoped to those scripts. That command is
user-only, so the grant applies only on a turn the owner started.

## Consequences
**Gained**: skill turns stop auto-approving Bash and file writes. One file owns pre-approval.
**Accepted**: commands outside the settings allowlist prompt in default mode. That is rare in `auto`
and `plan` mode, where most sessions run.
**Now prompts**: on Claude and Codex, `npx`, `npm test`, `eslint`, `prettier`, `chmod`, `open`, `tee`,
`awk`, `xargs`, `env`, `git clone`, and `git clean`. On Antigravity also `make`, `python3`, `python`,
`uv`, `cargo`, `ruff`, `rg`, and `find`.
**Accepted limits** (recorded, not filed): the rule above is a bound on what the KB pre-approves,
not a proof that nothing kept can run code. These kept entries can still run a program or reach a
remote. Each is workflow-critical, and a prefix rule cannot bound a flag in a later position:
- `git commit`, `checkout`, `switch`, `merge`: repo hooks and filters run.
- `git rebase`: `-x` and `--exec` run a command.
- `git fetch`, `git pull`: `--upload-pack` runs a command.
- `git push`: `--receive-pack`, a later `--force`, and any remote added with `git remote add`.
- `git worktree`: checkout runs hooks.
- `sed`: GNU `e` runs a command (macOS BSD `sed` lacks it); `sed -i` rewrites any file.
- `sort`: `--compress-program` runs a program, `-o` writes any file.
- `cp`, `mv`, `mkdir`, `touch`: can overwrite hook scripts, settings, and shell rc files.
- `agent-browser`: launches a browser and sends to any URL.
- `gh pr create`, `gh pr edit`: `--body-file` reads any file into a remote; `--repo` picks the target.
- `gh pr merge`, `gh issue comment`, `gh issue close`, `gh api`: added later at the owner's request.
  `gh pr merge --admin` bypasses branch protection; `gh api` sends any method to any endpoint the
  token can reach, including deletes; `--repo` picks the target.
- `cat`, `head`, `tail`, `grep`: reading `~/.ssh/...` through them is not a `Read`, so the `Read`
  deny does not apply.

`npm audit *` also matches `npm audit fix`, which runs an install; every tree denies or prompts
for that one. Every tree denies `gh pr merge --admin`; Codex and Antigravity match literal
prefixes, so they catch only a leading `--admin`. The sandbox setting is the control for the rest of this class and stays off.
`RETIRED_PERMISSIONS` only grows: deleting an entry would bring the old allow back on any machine
that still holds it.

## Ruled Out
| Idea | Why ruled out | When |
|------|---------------|------|
| Narrow every grant to scoped commands | Only skill-audit runs a bundled script; the rest have nothing to scope | 2026-11-14 |
| Keep the per-script grant on the `skill-audit` skill (`${CLAUDE_SKILL_DIR}/scripts/`) | The skill's only consumer was one command; folded into the user-only `j-kb-audit`, it leaves the skill listing and the scripts move to `.claude/scripts/` | 2026-12-08 |
| Host the scripts in a user-only skill directory | A skill directory exists to be listed; a plain synced `scripts/` directory needs no frontmatter or listing entry | 2026-12-08 |
| A docs-only fix | The broad pre-approval would remain in every skill | 2026-11-14 |
| Narrow `npx`, `make`, or `python` to named targets | In an untrusted clone the package, Makefile, and script are the attacker's | 2026-11-25 |
| Deny-prefix rules for dangerous flags | A prefix cannot match a flag in a later position | 2026-11-25 |

## Enforcement
- Owner: `.claude/skills/*/SKILL.md` and `.claude/commands/*.md` frontmatter
- Pinned by: audit `SK-F11` and `CM-F8`; `tests/test_reference_tree.py::SkillPreApprovalTests`;
  `tests/test_agent_config.py::test_no_agent_config_allows_a_retired_entry`

## Reversal Conditions
- `allowed-tools` starts restricting the tool set instead of only pre-approving.
- Another skill or command needs a prompt-free bundled script (a scoped grant already passes the audit).

## Related
- [Commands inherit the session model](commands-inherit-the-session-model.md)

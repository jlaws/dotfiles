---
name: j-kb-audit
description: "Audit the agent knowledge base: skills, commands, agents, references, config, agent-config security, and CLAUDE.md against recent conversations. Use when validating KB changes or tuning CLAUDE.md."
argument-hint: "<kb [skills|commands|agents|references|config|path] | security [secrets|permissions|injection|path] | claudemd [global|local|N] | adoption | memory>"
disable-model-invocation: true
allowed-tools: Bash(python3 ~/.claude/scripts/audit.py *), Bash(python3 ~/.claude/scripts/adoption.py *), Bash(python3 ~/.claude/scripts/memory.py), Bash(python3 ~/.claude/scripts/memory.py *)
---

Mode and scope: $ARGUMENTS

The first word picks the mode; the rest scopes it. No argument runs `kb`, then `security`.
`claudemd`, `adoption`, and `memory` read transcripts or memory and run only when named.

- `kb`: Knowledge base audit. `skills`, `commands`, `agents`, `references`, or `config` narrows the
  mechanical checks and the judgment pass; a path audits that asset.
- `security`: Configuration security, scoped by `secrets`, `permissions`, `injection`, or a path.
- `claudemd`: CLAUDE.md review of `global`, `local`, or the last N conversations; default both
  files against the last 20.
- `adoption`, `memory`: Measure adoption or Check memory below, alone.

## Knowledge base audit

### Run the mechanical checks

```bash
python3 ~/.claude/scripts/audit.py .
```

Scope with `--type skills|agents|commands|references|config` (repeatable). It exits non-zero on
any FAIL and covers naming, frontmatter validity, tool names, model aliases, declared-skill
and agent resolution, reference reachability, relative-path and anchor resolution, skill size (SK-C6:
a SKILL.md over 20,000 bytes warns, because only about its first 5,000 tokens survive compaction, a
byte estimate), and settings-file syntax.

Read its output; do not re-derive it. If a check is wrong or missing, fix the script rather
than working around it in prose.

### Measure adoption

Runs only in `adoption` mode, on the harness's own transcripts.

```bash
python3 ~/.claude/scripts/adoption.py . --exclude dotfiles
```

`--exclude` takes a substring of the transcript project directory name, not a path. Those
are the project path with slashes turned to dashes, so `dotfiles` matches this repo.
Use `=` when the value starts with a dash: `--exclude=-Users-me-Workspace-repo`.

| Flag | Default | Effect |
|---|---|---|
| `--transcripts DIR` | `~/.claude/projects` | where to read |
| `--since DAYS` | 30 | window, minimum 1 |
| `--all` | off | ignore the window; 1.63 GB and 1 min 52 s on this machine (2026-09-12) |
| `--active-days DAYS` | 7 | a mention newer than this counts as `active` |
| `--exclude SUBSTRING` | fixture dirs only | skip a project, repeatable |
| `--json` | off | machine-readable, including on the degraded paths |

Exit 0 on a report, 1 on a missing transcript root or a repo argument with no `.claude` tree,
2 on a bad flag. It prints no progress; a full run is a silent two-minute wait.

Read the limits it prints before the table; they decide what the numbers mean:

- Only prose counts. Tool calls, tool output, hook output, the harness's per-session catalogue, and
  the record envelope are all excluded. Counting any of them marks everything `active`.
- The cost: an asset invoked only through a tool call, never named in prose, leaves no mention.
- A session that edited the knowledge base names every asset in it, which is what `--exclude` is
  for. Without it, this repo's own sessions drown the signal.
- Transcripts are pruned, so `last seen` is bounded by retention, not by real last use.

`no evidence` means the name was never found. `cold` means it was found, but not inside
`--active-days`. Neither means unused, and neither is on its own a reason to delete anything. Use
them as evidence for the **Orphans** judgment below: an asset that is both unreferenced and
unmentioned is a strong removal candidate, while one that is unmentioned but well-referenced is more
likely a discoverability problem. A `cold` asset has positive evidence: treat it as used.

Two Claude Code commands add to this report. `/skill-doctor` (v2.1.252 or later) reports what each
skill costs in the listing and how often it is invoked. `/claude-api prompt-audit` (v2.1.221 or
later) flags instructions written for older models in skills and proposes a diff; run it when the
model generation changes.

### Check memory

Auto-memory is the harness's runtime state, not a synced asset:
it lives under `~/.claude/projects/*/memory` and `~/.claude/agent-memory/*`, has no source in this
repo, and must never be committed here, because it holds private notes about other projects. An
`~/.claude/agent-memory/*` store loads only into an agent whose frontmatter sets `memory:`.

```bash
python3 ~/.claude/scripts/memory.py
```

With no `--memory-dir` it checks every store; pass `--memory-dir DIR` (repeatable) to scope it, and
`--json` for machine output. Symlinked stores are checked once. Exit 1 on any FAIL, 2 on a bad
argument. It checks the index (present, no dangling entries, every file indexed, at most 200 lines
and 25KB because the harness loads only the first 200 lines or 25KB, whichever comes first;
lines at most 150 characters as a WARN), frontmatter (`name`,
`description`, `type`), `[[wikilinks]]`, which resolve to a memory's `name` or file stem with
underscores and hyphens treated alike, and that every `*.md` entry is a readable UTF-8 file inside
the store. An unreadable entry is a FAIL, not a crash, so one bad file never hides another store's
report. Link targets that do not look like slugs are reported by length, so memory prose stays out
of the report.

The script cannot judge whether a memory is still true. Do that pass by hand, per store. Two rules
bound it: this session edits only this repo, never another project's tree, and nothing is deleted
without the user. List deletion candidates with the reason for each and stop; the stores are not
under version control, so a wrong `rm` is unrecoverable.

- **Stale.** A memory describing finished work (a merged PR, a completed epic, a resume procedure
  for a finished run) or contradicting current code. Verify against the repo before deleting.
- **Owned.** A rule an always-loaded file, a skill, or the project's own docs already state. Delete
  it; the owner is the one that loads.
- **Recurring.** The same rule re-learned in several stores means no asset states it, or one
  contradicts it. Fix the asset (a skill or command here; for another project, name the lint or
  test it needs and leave the edit to a session in that repo) instead of keeping more copies of the
  memory. Generalize before promoting: this repo is public, so strip project names, paths, people,
  and incident details, and keep only the rule.

### Judge what the script cannot

The script proves structure. These five questions decide whether the knowledge base is worth loading.
Rate each and name the weakest - that is where to invest next.

| Axis | Question |
|------|----------|
| Groundedness | Do skills and references use real repo paths and repo-specific examples, or generic advice that would fit any codebase? |
| Coverage | Is each common task type served by some asset, with no large gap? |
| Freshness | Does anything describe behavior that changed, or point at a deleted file? |
| Structure | Do the assets read as goals and interfaces, or as rulebooks? |
| Evidence | Does every quantitative claim carry how it was measured, or say it is unmeasured? Is a third party's number left out of the asset, with its source credited in `REFERENCES.md`? Is a counterfactual saving labelled an estimate? Is behavior shipped on a hunch labelled speculative? |

#### What to look for

**Generic content.** A section a strong model would already produce unprompted costs tokens and crowds
out the task. The keep test: would the model answer differently or less specifically without this?
Version-gated behavior, numbers with provenance, and opinionated choices that close a decision earn
their place. Taxonomies, framework tours, and restated best practice do not.

**Rules where goals belong.** Rigid prohibitions ("never", "always", "no exceptions"), tables of
pre-refuted excuses, and red-flag lists are the pre-Claude-5 style. They are usually wrong for some
real situation, and they stop the model from noticing. Flag them for rewriting as a goal plus the
reason (`~/.claude/references/workflow/skill-authoring`, The four shifts).

**Repetition across surfaces.** The same instruction in CLAUDE.md, a skill, and a command means three
places to update and three chances to drift. Name every location and pick the one that owns it.

**Inlined skill bodies.** A command that pastes a skill's content instead of declaring the skill is the
most expensive form of this. Check commands against the skills they overlap.

**Stale model facts.** Pinned model IDs, capability claims about specific tiers, and effort defaults
carried over from an older generation. Tier aliases (`opus`, `sonnet`, `haiku`, `fable`) float safely,
as does `inherit`, which defers to the parent rather than naming a tier; full IDs like
`claude-sonnet-4-5-20250929` do not. `AG-F8` enforces this for agents. `CM-F7` warns on any
command that sets `model:`; commands inherit the session model. Tier policy is a separate question
from staleness: where the audited repo keeps subagents below the session model, also flag an agent
on `fable` or `inherit`, which runs at the orchestrator's tier.

**Unsourced numbers.** A percentage or multiplier reads as measured fact and the reader acts on it.
Distinguish a claim ("tables are ~40% more efficient") from a threshold ("min 80% coverage") or a
rollout stage - only the claim needs provenance. Where a practice has fixed overhead, say at what size
it exceeds the benefit. This is deliberately an axis and not a script check: a regex over `\d+%|\d+x`
cannot tell a claim from a threshold or a rollout stage, so it flags far more legitimate targets than
real ones and the only way to green is to reword them.

**Evidence rule:** the axis covers four failure shapes, not one. A number with no provenance. A
*counterfactual* saving: "this saved N tokens" about work never done the other way, stated as
measured rather than estimated. Behavior shipped on a hunch with no label saying so, and its mirror
image, a rule the repo advertises that nothing enforces. And a best-case figure printed without the
general one beside it. Full rules in `~/.claude/references/workflow/skill-authoring`, Claims and evidence; this axis is where they
get checked.

**Orphans.** The script lists references that no agent, command, or skill indexes. Each is a removal,
merge, or index-fix candidate - decide which, rather than leaving it unreachable. The adoption report
is the evidence where the asset is a skill, agent, or command.

**No measured effect.** Where the repository keeps evals, an asset that `make eval-headroom` lists
as having no discriminating case once its cases are hardened is a trim candidate: remove one rule at
a time, keep any rule whose removal makes a case fail, and restore a removed rule only when the
failure it prevented recurs. Commands are exempt: a command encodes a process the owner chose, which
a score against a bare model cannot measure (the tool lists them too; skip them by hand). The owner may also delete or fold the asset instead of trimming it.

### Tree layout

`.agents/` holds Codex workflow and `cmd-j-*` command skills plus the shared Codex and Antigravity
reference tree, and `.gemini/antigravity-cli/skills/` holds Antigravity workflow and `j-*` command
skills. Claude commands, skills, agents, and references live under `.claude/`, with the audit's own
scripts in `.claude/scripts/` (`audit.py`, `adoption.py`, `memory.py`), and each tool owns its
native agent definitions. Deprecated Codex prompt copies are not part of the command set.

**Skill and reference bodies intentionally diverge per harness.** `.claude/`, `.agents/skills/`, and
`.gemini/antigravity-cli/skills/` adapt prose, tool names, and descriptions to Claude 5, Codex (GPT-6.2),
and Antigravity (Gemini 4). Body and description differences across trees are expected and are not
findings. Parity tests, named in the repo's own CLAUDE.md where one exists, pin which assets (and
supporting files) exist in each tree, with single-tree assets declared explicitly. Reference twins also
expose the same ordered headings.

Still worth checking by hand, because no test covers it:

- a renamed or removed asset leaves no dangling mention, and the MEMORY.md index
  reflects the current asset set
- a `description` still matches what its body does after edits

### Report

Lead with the script's counts, then the judgment findings grouped by axis, worst first. For each give
the file, the quoted text, and which criterion it fails. Close with the weakest axis and the single
highest-value next change.

## Configuration security

Static security scan of the checked-in Claude, Codex, Gemini, and shared knowledge-base configuration. A leaked secret or over-broad permission has a large blast radius.

### Scope

Scan every configuration surface across all trees. The repo root is the base.

| Tree | Files |
|------|-------|
| Claude | `.claude/CLAUDE.md`, `.claude/settings.json`, `.claude/settings.local.json`, `.claude/agents/`, `.claude/commands/`; local `.claude/hooks/` if present |
| Codex | `.codex/AGENTS.md`, `.codex/config.toml`, `.codex/rules/`, `.codex/agents/`; local `.codex/hooks/`, `.codex/hooks.json`, `.codex/prompts/` if present |
| Gemini | `.gemini/GEMINI.md`, `.gemini/antigravity-cli/settings.json`, `.gemini/antigravity-cli/skills/`, `.gemini/config/agents/`, `.gemini/config/mcp_config.json`; legacy `.gemini/settings.json`, `.gemini/hooks/`, `.gemini/agents/`, `.gemini/commands/` if present |
| Shared | `.agents/skills/`, `.agents/references/`, `.agents/mcp_config.json`, `.mcp.json`, or any other MCP server config |

### Checks

Track each as PASS / WARN / FAIL. Report actual values (redacted) on failure. Exit non-zero if any FAIL is CRITICAL (a leaked secret or a destructive auto-approve) so CI can gate.

#### A. Leaked secrets (CRITICAL)

| # | Check |
|---|-------|
| SEC-1 | No API keys or tokens (`sk-`, `ghp_`, `AKIA`, `xox[baprs]-`, `AIza`, bearer tokens) in any config file |
| SEC-2 | No private keys (`BEGIN (RSA\|EC\|OPENSSH\|PGP) PRIVATE KEY`) |
| SEC-3 | No hardcoded passwords or connection strings with embedded credentials |
| SEC-4 | Env values are referenced by name (`${VAR}`), never inlined |
| SEC-5 | `settings.local.json` (machine-local) is gitignored |

#### B. Over-broad tool permissions (WARN/FAIL)

| # | Check |
|---|-------|
| PERM-1 | `settings.json` permission allow-lists are least-privilege: flag wildcard `Bash(*)` or blanket allow-all |
| PERM-2 | Agent `tools:` fields grant only what the role needs: flag write/exec tools on read-only reviewer/audit agents |
| PERM-3 | Hook allow-lists and `.codex/rules/default.rules` do not auto-approve destructive ops (`rm -rf`, force-push, curl-to-shell) |
| PERM-4 | No hook or command runs `eval` or pipes remote content straight to a shell |
| PERM-5 | A deny or ask rule written as `Write(path)`, `Grep(path)`, or `Glob(path)` matches nothing: rewrite it as an `Edit(path)` or `Read(path)` rule |

#### C. Prompt-injection vectors (WARN/FAIL)

| # | Check |
|---|-------|
| INJ-1 | Commands/skills that ingest external content (WebFetch, reads of untrusted docs) treat it as data, not instructions |
| INJ-2 | No config file contains hidden or zero-width characters or off-screen instruction text |
| INJ-3 | Agent/command prose does not blindly execute instructions embedded in fetched or piped content |
| INJ-4 | MCP server configs pin trusted sources; no arbitrary remote instruction sources |
| INJ-5 | A skill or command that uses dynamic shell context (an exclamation mark placed directly before a backticked command) runs that command when it loads, before the model reads the body: check each such command and the permissions it runs under |

### Process

1. Enumerate the scope files (Glob per tree), and record any you could not read.
2. Run the checks (Grep patterns for A and B; read prose for C).
3. Report grouped by severity; redact any secret you surface: show only the match location and type, never the value.

### Security report

```
Config Security Audit
=====================
Scanned:      {n} files across {trees}; unreadable: {paths or none}
Secrets:      {n} checks | {pass} pass | {fail} fail
Permissions:  {n} checks | {pass} pass | {warn} warn | {fail} fail
Injection:    {n} checks | {pass} pass | {warn} warn | {fail} fail
---------------------------------------------------------------
Result: PASS | CONCERNS | FAIL | BLOCKED   (FAIL exits non-zero; BLOCKED when a scope path was unreadable)
```

List each finding as `[SEVERITY] CHECK-ID: file:line - what (redacted)`.

Related: `~/.claude/references/security/security-analysis.md` (STRIDE + SAST for application code),
`~/.claude/references/security/secrets-management.md` (secret-handling patterns), and
`verification-before-completion` (verdict grammar PASS/CONCERNS/FAIL/BLOCKED, read-only contract).

## CLAUDE.md review

**You may delegate independent analysis passes (per CLAUDE.md file or per perspective) to subagents via the Agent tool and run them in parallel. Synthesize and verify their output before presenting.**

Load these before analyzing:
- Load skill `analysis-output-patterns` for output structure rules
- Load skill `code-agent-meta-patterns`: what belongs in CLAUDE.md, context budget rules, layering, and progressive disclosure
- Read `~/.claude/references/workflow/skill-authoring`: skill creation and testing methodology
- Read `~/.claude/references/workflow/claude-md-testing`: testing CLAUDE.md variants
- Read `~/.claude/references/workflow/context-efficiency`: context management patterns
- Read `~/.claude/references/workflow/task-execution-checklists`: implementation and review checklists

### Step 1: Gather Conversation History
1. Read the recent conversation logs in scope
2. Identify conversations where Claude Code behavior was suboptimal, instructions were violated, or the user had to correct course

### Step 2: Analyze Current CLAUDE.md
1. Read the current CLAUDE.md file(s) in scope
2. For each conversation issue found:
   - Was there an existing instruction that was violated? → Flag as enforcement gap
   - Was the behavior correct but not documented? → Flag as missing pattern
   - Is there an outdated rule that caused bad behavior? → Flag as stale rule

### Step 3: Multi-Perspective Review
Analyze from each perspective:

**3.1 Instruction Compliance**
- Which CLAUDE.md rules were violated in recent conversations?
- Are instructions clear enough to follow, or ambiguous?
- Are there conflicting instructions?

**3.2 Missing Patterns**
- What corrections did the user make that aren't captured in CLAUDE.md?
- What successful behaviors should be codified?
- What edge cases caused confusion?
- Propose a new rule only for a failure seen in two or more conversations; one correction is a conversation, not a rule

**3.3 Staleness Audit**
- Which rules reference tools, files, or patterns that no longer exist?
- Which rules are redundant with default behavior?
- Which rules are too specific (one-time fix) vs durable?
- Which rules did no recent conversation need? Propose deleting them, to be restored only if the failure returns; keep any rule that guards an irreversible or security outcome or that a hook or test enforces

### Step 4: Produce Recommendations
```markdown
## CLAUDE.md Review - {scope}

### Violations Found
- {rule} - violated in {N} conversations - {root cause}

### Missing Patterns
- {pattern} - observed in {context} - suggested rule

### Stale Rules
- {rule} - reason it's stale - suggested action (remove/update)

### Proposed Changes
1. {specific edit with file:line reference}
```

### Step 5: Implementation
- Present findings to user
- Ask which changes to implement
- Make approved edits to CLAUDE.md file(s)

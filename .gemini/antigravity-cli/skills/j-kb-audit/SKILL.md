---
name: j-kb-audit
description: "Audit the agent knowledge base: skills, commands, agents, references, config, agent-config security, and CLAUDE.md against recent conversations. Use when validating KB changes or tuning CLAUDE.md."
---

# Knowledge Base Audit

Mode and scope: $ARGUMENTS

The first word picks the mode; the rest scopes it. No argument runs `kb`, then `security`.
`claudemd`, `adoption`, and `memory` read transcripts or memory and run only when named.

- `kb`: Knowledge base audit across shared workflows (`.agents/`) and tool-native agent trees
  (`.claude/`, `.codex/`, `.gemini/`). An asset type (`skills`, `commands`, `agents`, `references`,
  `config`) audits only that type; a name or path (e.g., `skills/writing-plans`,
  `agents/code-reviewer`, `commands/j-system-design`) audits only matching assets.
- `security`: Configuration security, scoped by `secrets`, `permissions`, `injection`, or a path.
- `claudemd`: CLAUDE.md review of `global`, `local`, or the last N conversations; default both
  files against the last 20.
- `adoption`: the transcript adoption pass (Phase 2) alone.
- `memory`: Claude Code auto-memory stores under `~/.claude` only (Codex and Antigravity have no
  such store).

## Knowledge base audit

### Phase 1: Discovery & Automated Checks

Enumerate assets across the repository's trees:

| Type | Location |
|------|----------|
| Skills | `.agents/skills/{name}/SKILL.md`, `.claude/skills/{name}/SKILL.md`, `.gemini/antigravity-cli/skills/{name}/SKILL.md` |
| Commands | `.agents/skills/cmd-j-*/SKILL.md` (Codex), `.claude/commands/{name}.md`, `.gemini/antigravity-cli/skills/j-*/SKILL.md` |
| Agents | `.codex/agents/{name}.toml`, `.claude/agents/{name}.md`, `.gemini/config/agents/{name}.md` |
| References | `.agents/references/{category}/{name}.md`, `.claude/references/{category}/{name}.md` |
| Config | `.codex/AGENTS.md`, `.codex/config.toml`, `.claude/CLAUDE.md`, `.claude/settings.json`, `.gemini/GEMINI.md`, `.gemini/antigravity-cli/settings.json` |

When the repository ships `.claude/scripts/audit.py` and `tests/test_agent_config.py`, run them first instead of re-deriving mechanical checks by hand:
- `audit.py` checks naming (kebab-case, `j-` command prefix, no `README.md` in skill folders), YAML frontmatter (`name` == stem/folder, quoted `description`, no `<`/`>`, valid tool names, no unscoped tool pre-approvals, floating model aliases on Claude agents, no `model` on commands), `SKILL.md` size (`<= 20,000` bytes so compaction keeps the body), reference/skill/agent link resolution, anchor resolution, orphan references, and JSON config validity.
- `tests/test_agent_config.py` enforces multi-tree parity and safety invariants:
  - Workflow skills in `.agents/skills/` and `.gemini/antigravity-cli/skills/` match by name and supporting files while adapting bodies per harness, carry only `name` and `description` in frontmatter, and keep `.agents/` descriptions `<= 64` chars starting with `"Use when"`.
  - `.gemini/config/agents/*.md` declare `subagent: true`, `mainAgent: true`, `model: inherit`, explicit Antigravity `tools:`, and match body skill lists to frontmatter `skills:`.
  - `.codex/agents/*.toml` declare `name`, `description`, and non-empty `developer_instructions`, omitting `model` and `model_reasoning_effort`.
  - `.claude/references/` and `.agents/references/` hold the same files and expose the exact same ordered Markdown headings (`docs/adr/workflow/reference-tree-section-parity.md`).
  - Reference citations use `~/.agents/references/<category>/` in `.agents`, `.codex`, and `.gemini`, never project-relative paths or `.claude/references/` in shared assets.
  - Always-loaded configs stay under `ALWAYS_LOADED_CEILINGS` while keeping safety lines, and KB prose contains no em dashes, no ` -- ` prose dashes, and no inline source credits.

In a repository without those scripts (this shared command ships no scripts), walk the rules above directly across every discovered asset and classify each check as `PASS`, `WARN`, or `FAIL` with actual values cited.

### Phase 2: Adoption (On Request Only)

Only in `adoption` mode, inspect readable session transcripts by hand (or via `.claude/scripts/adoption.py . --exclude dotfiles` when auditing a Claude tree that ships it). Five limits govern what counts:
- Count conversation prose only: exclude tool calls, tool output, hook output, per-session skill catalogs, and record envelopes (`cwd`, `gitBranch`).
- Scan nested subagent session directories as well as top-level project transcripts.
- Exclude sessions from the repository that edits the knowledge base itself, which name every asset.
- Transcripts are pruned, so `last_seen` is bounded by retention.
- An asset invoked solely via tool calls leaves zero prose mentions: `no evidence` means not found in prose, not unused. Weigh it alongside reference reachability when judging orphans; treat `cold` (found outside the active window) as positive evidence of use.

### Phase 3: Judge What Scripts Cannot

Rate the knowledge base across five qualitative axes and name the weakest (where to invest next):

| Axis | Question |
|------|----------|
| Groundedness | Do skills and references use real repo paths and repo-specific examples, or generic advice that would fit any codebase? |
| Coverage | Is each common task type served by some asset, with no large gap? |
| Freshness | Does anything describe retired models, renamed tools, or deleted files, or have a `description` that drifted from its body? |
| Structure | Do assets read as goals, reasons, and interfaces rather than pre-frontier rulebooks? |
| Evidence | Does every quantitative claim carry how it was measured, or say it is unmeasured? Are third-party numbers left out with sources in `REFERENCES.md`? Are counterfactual savings labeled estimates and hunches labeled speculative? |

#### High-Signal Defects to Flag

- **Generic content**: sections a strong model already knows unprompted (textbook taxonomies, framework tours, restated SOLID/DRY definitions). Keep only version-gated facts, numbers with provenance, opinionated tie-breakers, and repo-specific gotchas.
- **Rules where goals belong**: all-caps "Iron Laws", pre-refuted excuse tables, and "Red Flags: STOP" banners that prevent judgment on valid edge cases (`~/.agents/references/workflow/skill-authoring`, The four shifts).
- **Repetition across surfaces**: the same rule restated across `CLAUDE.md`/`AGENTS.md`/`GEMINI.md`, a command, and a skill instead of one owner plus pointers.
- **Inlined skill bodies**: commands pasting methodology instead of loading the skill.
- **Stale model or tool facts**: retiring model IDs, outdated effort flags, or tool names belonging to another harness (`WebFetch`/`Explore` in Gemini/Codex skills, legacy `@google/gemini-cli` tools in Antigravity).
- **Unsourced numbers**: guessed percentages, multipliers, or week estimates stated without measurement provenance (`~/.agents/references/workflow/skill-authoring`, Claims and evidence).
- **Orphans & registration**: references unreachable from any agent, command, or skill, or renamed/new assets missing from harness structure docs or `MEMORY.md` (when present).
- **No measured effect**: Where the repository keeps evals, an asset that `make eval-headroom` lists as having no discriminating case once its cases are hardened is a trim candidate: remove one rule at a time, keep any rule whose removal makes a case fail, and restore a removed rule only when the failure it prevented recurs. Commands are exempt: a command encodes a process the owner chose, which a score against a bare model cannot measure (the tool lists them too; skip them by hand). The owner may also delete or fold the asset instead of trimming it.

### Phase 4: Report

Lead with automated check counts (`PASS` / `WARN` / `FAIL`), then judgment findings grouped by axis (worst first), citing `file:line`, quoted text, and failed criterion. Close with the weakest axis and the single highest-value next change.

## Configuration security

Static security scan of the checked-in Claude, Codex, Gemini, and shared knowledge-base configuration. A leaked secret or over-broad permission has a large blast radius.

### Scope

Scan every configuration surface across all trees. The repo root is the base.

| Tree | Files |
|------|-------|
| Claude | `.claude/CLAUDE.md`, `.claude/settings.json`, `.claude/settings.local.json`, `.claude/hooks/`, `.claude/agents/`, `.claude/commands/` |
| Codex | `.codex/AGENTS.md`, `.codex/config.toml`, `.codex/rules/`, `.codex/agents/`; local `.codex/hooks/`, `.codex/hooks.json`, and legacy `.codex/prompts/` if present. Codex commands are `.agents/skills/cmd-j-*/SKILL.md` |
| Gemini | `.gemini/GEMINI.md`, `.gemini/antigravity-cli/settings.json`, `.gemini/antigravity-cli/skills/`, `.gemini/config/agents/`, `.gemini/config/mcp_config.json`; legacy `.gemini/settings.json`, `.gemini/hooks/`, `.gemini/agents/`, `.gemini/commands/` if present |
| Shared | `.agents/skills/`, `.agents/references/`, `.agents/mcp_config.json`, `.mcp.json`, or any other MCP server config |

### Checks

Track each as PASS / WARN / FAIL. Report actual values (redacted) on failure. Exit non-zero if any FAIL is CRITICAL so CI can gate.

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
| PERM-5 | A deny or ask path rule on any tool but `Read(path)` or `Edit(path)` (for example `Write(path)`) matches nothing: rewrite it as a `Read(path)` or `Edit(path)` rule |

#### C. Prompt-injection vectors (WARN/FAIL)

| # | Check |
|---|-------|
| INJ-1 | Commands/skills that ingest external content (fetched web pages, reads of untrusted docs) treat it as data, not instructions |
| INJ-2 | No config file contains hidden or zero-width characters or off-screen instruction text |
| INJ-3 | Agent/command prose does not blindly execute instructions embedded in fetched or piped content |
| INJ-4 | MCP server configs pin trusted sources; no arbitrary remote instruction sources |
| INJ-5 | A skill or command that uses dynamic shell context (an exclamation mark placed directly before a backticked command) runs that command when it loads, before the model reads the body: check each such command and the permissions it runs under |

### Process

1. Enumerate the scope files (`rg --files` per tree), and record any you could not read. Optional or legacy paths that are absent are not unreadable. Inspect hook registrations in each harness's configuration as well as the referenced hook scripts; a script on disk alone does not establish that it runs.
2. Run the checks (`rg` patterns for A and B; read prose for C).
3. Report grouped by severity; redact any secret you surface: show only the match location and type, never the value.
4. Exit non-zero if any CRITICAL finding exists (a leaked secret or a destructive auto-approve).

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

Related: `~/.agents/references/security/security-analysis.md` (STRIDE + SAST for application code),
`~/.agents/references/security/secrets-management.md` (secret-handling patterns), and
`verification-before-completion` (verdict grammar PASS/CONCERNS/FAIL/BLOCKED, read-only contract).

## CLAUDE.md review

**You may delegate independent analysis passes (per CLAUDE.md file or per perspective) to subagents and run them in parallel. Synthesize and verify their output before presenting.**

Load these before analyzing:
- Load skill `analysis-output-patterns` for output structure rules
- Load skill `code-agent-meta-patterns`: what belongs in CLAUDE.md, context budget rules, layering, and progressive disclosure
- Read `~/.agents/references/workflow/skill-authoring`: skill creation and testing methodology
- Read `~/.agents/references/workflow/claude-md-testing`: testing CLAUDE.md variants
- Read `~/.agents/references/workflow/context-efficiency`: context management patterns
- Read `~/.agents/references/workflow/task-execution-checklists`: implementation and review checklists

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
## CLAUDE.md Review -- {scope}

### Violations Found
- {rule} -- violated in {N} conversations -- {root cause}

### Missing Patterns
- {pattern} -- observed in {context} -- suggested rule

### Stale Rules
- {rule} -- reason it's stale -- suggested action (remove/update)

### Proposed Changes
1. {specific edit with file:line reference}
```

### Step 5: Implementation
- Present findings to user
- Ask which changes to implement
- Make approved edits to CLAUDE.md file(s)

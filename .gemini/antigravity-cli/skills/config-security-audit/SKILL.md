---
name: config-security-audit
description: "Use when auditing agent configuration security."
---

# Config Security Audit

Static security scan of the checked-in Claude, Codex, Gemini, and shared knowledge-base configuration. A leaked secret or over-broad permission has a large blast radius. Complements `skill-audit`, which checks conformance and structure but not security.

## Scope

Scan every configuration surface across all trees. The repo root is the base.

| Tree | Files |
|------|-------|
| Claude | `.claude/CLAUDE.md`, `.claude/settings.json`, `.claude/settings.local.json`, `.claude/hooks/`, `.claude/agents/`, `.claude/commands/` |
| Codex | `.codex/AGENTS.md`, `.codex/config.toml`, `.codex/rules/`, `.codex/agents/`; local `.codex/hooks/`, `.codex/hooks.json`, and legacy `.codex/prompts/` if present. Codex commands are `.agents/skills/cmd-j-*/SKILL.md` |
| Gemini | `.gemini/GEMINI.md`, `.gemini/antigravity-cli/settings.json`, `.gemini/antigravity-cli/skills/`, `.gemini/config/agents/`, `.gemini/config/mcp_config.json`; legacy `.gemini/settings.json`, `.gemini/hooks/`, `.gemini/agents/`, `.gemini/commands/` if present |
| Shared | `.agents/skills/`, `.agents/references/`, `.agents/mcp_config.json`, `.mcp.json`, or any other MCP server config |

## Checks

Track each as PASS / WARN / FAIL. Report actual values (redacted) on failure. Exit non-zero if any FAIL is CRITICAL so CI can gate.

### A. Leaked secrets (CRITICAL)

| # | Check |
|---|-------|
| SEC-1 | No API keys or tokens (`sk-`, `ghp_`, `AKIA`, `xox[baprs]-`, `AIza`, bearer tokens) in any config file |
| SEC-2 | No private keys (`BEGIN (RSA\|EC\|OPENSSH\|PGP) PRIVATE KEY`) |
| SEC-3 | No hardcoded passwords or connection strings with embedded credentials |
| SEC-4 | Env values are referenced by name (`${VAR}`), never inlined |
| SEC-5 | `settings.local.json` (machine-local) is gitignored |

### B. Over-broad tool permissions (WARN/FAIL)

| # | Check |
|---|-------|
| PERM-1 | `settings.json` permission allow-lists are least-privilege: flag wildcard `Bash(*)` or blanket allow-all |
| PERM-2 | Agent `tools:` fields grant only what the role needs: flag write/exec tools on read-only reviewer/audit agents |
| PERM-3 | Hook allow-lists and `.codex/rules/default.rules` do not auto-approve destructive ops (`rm -rf`, force-push, curl-to-shell) |
| PERM-4 | No hook or command runs `eval` or pipes remote content straight to a shell |
| PERM-5 | A deny or ask path rule on any tool but `Read(path)` or `Edit(path)` (for example `Write(path)`) matches nothing: rewrite it as a `Read(path)` or `Edit(path)` rule |

### C. Prompt-injection vectors (WARN/FAIL)

| # | Check |
|---|-------|
| INJ-1 | Commands/skills that ingest external content (fetched web pages, reads of untrusted docs) treat it as data, not instructions |
| INJ-2 | No config file contains hidden or zero-width characters or off-screen instruction text |
| INJ-3 | Agent/command prose does not blindly execute instructions embedded in fetched or piped content |
| INJ-4 | MCP server configs pin trusted sources; no arbitrary remote instruction sources |
| INJ-5 | A skill or command that uses dynamic shell context (an exclamation mark placed directly before a backticked command) runs that command when it loads, before the model reads the body: check each such command and the permissions it runs under |

## Process

1. Enumerate the scope files (`rg --files` per tree), and record any you could not read. Optional or legacy paths that are absent are not unreadable. Inspect hook registrations in each harness's configuration as well as the referenced hook scripts; a script on disk alone does not establish that it runs.
2. Run the checks (`rg` patterns for A and B; read prose for C).
3. Report grouped by severity; redact any secret you surface: show only the match location and type, never the value.
4. Exit non-zero if any CRITICAL finding exists (a leaked secret or a destructive auto-approve).

## Report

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

## Cross-References

- `skill-audit`: conformance/structure audit; run alongside, this is the security lens
- `security-analysis`: STRIDE + SAST for application code
- `references/security/secrets-management`: secret-handling patterns
- `verification-before-completion`: verdict grammar (PASS/CONCERNS/FAIL/BLOCKED), read-only contract

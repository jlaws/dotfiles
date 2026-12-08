---
name: j-security
description: "Run the local security scanners over a repository (trivy for dependency CVEs and misconfiguration, semgrep for static analysis, trufflehog for secrets in the tree and git history), then triage what they report with an in-session security review. Use when you want tool-backed findings for a repo before a release or after a dependency change. Do NOT use for a threat model or design review (use /j-audit) or for agent configuration (use /j-config-audit)."
argument-hint: "[path to scan; default: the repository root]"
disable-model-invocation: true
---

Read `~/.claude/references/security/scanner-run-playbook.md` before running anything.

## Phase 1: Scope

Target: $ARGUMENTS, or the repository root. Scan only code on this machine that the user owns. Never
point a scanner at a deployed or shared system.

## Phase 2: Check the tools

Check for `trivy`, `semgrep`, and `trufflehog`. For a missing tool, say so, name `./setup.sh -b` or
`brew install <formula>` from homebrew-core (never a tap, a pipe-to-shell script, or pip), and ask
before installing anything. A scanner that did not run is reported as not run, never clean.

## Phase 3: Run the scanners

Run each command from the playbook, with its flags unchanged and its scratch directory as the working
directory, with a ten-minute tool timeout or in the background. Only database and rule downloads may
reach the network: keep telemetry and metrics off, and keep `--no-verification` on trufflehog so no
found credential is sent anywhere. Read exit codes as the playbook gives them; an error exit or a
killed call is a scan that did not run.

## Phase 4: Triage in this session

Triage trivy's dependency hits yourself with the reachability triage in
`~/.claude/references/security/dependency-auditing.md`. Dispatch the `security-reviewer` agent via the
Agent tool with the target path and the semgrep and trufflehog output paths. Dispatch it even when no
scanner ran: it then reviews the code without leads. It treats every scanner hit as a lead, reviews the
code around it, and returns each lead as confirmed (only with a reproduced exploit and an independent
grader), `UNVERIFIED`, or rejected with the reason, per
`~/.claude/references/security/vulnerability-review-pipeline.md`. Check its findings against the code
before reporting them.

## Phase 5: Report

Lead with a PASS / CONCERNS / FAIL / BLOCKED verdict: FAIL when a confirmed or `UNVERIFIED` high or
critical finding exists; otherwise BLOCKED when a scanner did not run. Then one line per scanner (ran,
with its version, or not run, with the reason), any suppression files found in the target, and the
findings: `file:line`, class, state, severity, and the fix. Never print a secret's value. Delete the
scratch directory once the report is written. Report only: change nothing and file nothing unless
asked, and never put a security finding in a public tracker.

### Cross-References

- **/j-audit**: threat model and design-level review, with no scanners.
- **/j-config-audit**: agent configuration.

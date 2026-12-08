---
name: cmd-j-security
description: "Use when invoking the j-security workflow."
---

# Security

Read `~/.agents/references/security/scanner-run-playbook.md` before running anything.

## Phase 1: Scope

Target: the user's provided path, or the repository root. Scan only code on this machine that the user owns. Never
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
`~/.agents/references/security/dependency-auditing.md`. Dispatch the `security-reviewer` agent with the
target path and the semgrep and trufflehog output paths. Dispatch it even when no
scanner ran: it then reviews the code without leads. It treats every scanner hit as a lead, reviews the
code around it, and returns each lead as confirmed (only with a reproduced exploit and an independent
grader), `UNVERIFIED`, or rejected with the reason, per
`~/.agents/references/security/vulnerability-review-pipeline.md`. Check its findings against the code
before reporting them.

## Phase 5: Report

Lead with a PASS / CONCERNS / FAIL / BLOCKED verdict: FAIL when a confirmed or `UNVERIFIED` high or
critical finding exists; otherwise BLOCKED when a scanner did not run. Then one line per scanner (ran,
with its version, or not run, with the reason), any suppression files found in the target, and the
findings: `file:line`, class, state, severity, and the fix. Never print a secret's value. Delete the
scratch directory once the report is written. Report only: change nothing and file nothing unless
asked, and never put a security finding in a public tracker.

### Cross-References

- **$cmd-j-audit**: threat model and design-level review, with no scanners.
- **$cmd-j-config-audit**: agent configuration.

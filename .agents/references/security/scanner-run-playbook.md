# Scanner Run Playbook

Checked against trivy 0.77, semgrep 1.188, and trufflehog 3.100.

## What Each Scanner Covers

- **trivy**: known CVEs in dependencies (from lockfiles) and infrastructure misconfiguration, at high and critical severity.
- **semgrep**: static analysis of source.
- **trufflehog**: secrets in committed history; uncommitted and untracked files need the `filesystem` form below.

## Install

Run `./setup.sh -b`, or `brew install <formula>` from homebrew-core. Never a tap, a pipe-to-shell script, or pip.

## Commands

Create a scratch directory `<out>` outside the repository and run every scanner with `<out>` as the working directory, so the target's own scanner config cannot change the flags. Give each call a ten-minute tool timeout or run it in the background: a first run downloads databases.

- `trivy fs --scanners vuln,misconfig --format json --output <out>/trivy.json --list-all-pkgs=false --quiet --offline-scan --skip-version-check --disable-telemetry --severity HIGH,CRITICAL --skip-dirs '**/node_modules' --skip-dirs '**/vendor' --timeout 10m --exit-code 10 <dir>`
- `semgrep scan --config p/security-audit --config p/owasp-top-ten --json --output <out>/semgrep.json --quiet --metrics off --disable-version-check --error <dir>` (the rulesets `references/security/security-analysis.md` names)
- `trufflehog git file://<repo top level> --no-verification --no-update --json --no-color --fail > <out>/trufflehog.jsonl`, where the top level is `git -C <dir> rev-parse --show-toplevel`. When the target is not a repository, or has uncommitted or untracked files, also run `trufflehog filesystem <dir>` with the same flags.

## Exit Codes

| Scanner | Clean | Findings | Error |
|---|---|---|---|
| trivy | 0 | 10 (as set above) | anything else |
| semgrep | 0 | 1 | 2 and above |
| trufflehog | 0 | 183 | 1 |

An error exit, or a call the timeout killed, is a scan that did not run.

## What Leaves the Machine

Downloads only: trivy's vulnerability database and misconfiguration checks, and semgrep's named rulesets. The flags above turn off trivy's telemetry, version check, and dependency lookups, and semgrep's metrics.

Never pass `--config auto`: it sends the project URL and refuses to run with metrics off.

trufflehog, unless told otherwise, sends each found credential to its provider to test it and checks for a new binary to replace itself: always pass `--no-verification --no-update`. `--only-verified` still verifies.

## Reading the Output

Never print raw scanner JSON into the conversation. Read it filtered (by severity, by file) from the output files. Scanner output holds live secrets (trufflehog's raw match, semgrep's matched lines): report the file, line, and detector, never the value, and never paste a secret into a report, a commit, a pull request, or an issue. Delete `<out>` once the report is written.

## Never Run

- `trivy plugin`
- a trivy tap
- `semgrep --autofix`, `semgrep ci`, `semgrep login`
- trufflehog without the two flags above
- any scanner against a deployed or shared system

## From Scanner Output to Findings

A scanner hit is a lead, not a finding. Triage code leads through the Finding States in `references/security/vulnerability-review-pipeline.md`. A dependency CVE gets the reachability triage in `references/security/dependency-auditing.md`. A secret found in history is live until rotated; deleting the line does not fix it. Report any `.trivyignore`, `trivy.yaml`, `.semgrepignore`, or `nosemgrep` in the target as a suppression. A scanner that did not run is reported as not run, never clean.

# Scanner Run Playbook

Checked against trivy 0.77, semgrep 1.188, and trufflehog 3.100.

A repository runs these scanners through its own make or just target; use the commands below to write that target.

## What Each Scanner Covers

- **trivy**: known CVEs in dependencies (from lockfiles) and infrastructure misconfiguration, at high and critical severity.
- **semgrep**: static analysis of source.
- **trufflehog**: secrets in committed history; uncommitted and untracked files need the `filesystem` form below.

## Install

Run `setup.sh -b` from the dotfiles repository, or `brew install trivy semgrep trufflehog` from homebrew-core. Never a tap, a pipe-to-shell script, or pip.

## Commands

Resolve the target `<dir>` to an absolute path. Create the scratch directory `<out>` with `mktemp -d` and run every scanner with `<out>` as the working directory, so the target's own scanner config cannot change the flags. Give each call a ten-minute tool timeout or run it in the background: a first run downloads databases. Each call saves its stderr to `<out>/<tool>.err` and its exit code to `<out>/<tool>.exit`.

- `trivy fs --scanners vuln,misconfig --format json --output <out>/trivy.json --list-all-pkgs=false --offline-scan --skip-version-check --disable-telemetry --severity HIGH,CRITICAL --skip-dirs '**/node_modules' --skip-dirs '**/vendor' --timeout 9m --exit-code 10 <dir> 2> <out>/trivy.err; echo $? > <out>/trivy.exit`
- `semgrep scan --config p/security-audit --config p/owasp-top-ten --json --output <out>/semgrep.json --metrics off --disable-version-check --error <dir> 2> <out>/semgrep.err; echo $? > <out>/semgrep.exit` (the rulesets `references/security/security-analysis.md` names)
- `trufflehog git file://<repo top level> --no-verification --no-update --fail-on-scan-errors --no-ignore-tag --json --no-color --fail > <out>/trufflehog.jsonl 2> <out>/trufflehog.err; echo $? > <out>/trufflehog.exit`, where the top level is `git -C <dir> rev-parse --show-toplevel`. It scans the whole repository's history, even when `<dir>` is a subdirectory.
- `trufflehog filesystem <dir> --no-verification --no-update --fail-on-scan-errors --no-ignore-tag --json --no-color --fail > <out>/trufflehog-fs.jsonl 2> <out>/trufflehog-fs.err; echo $? > <out>/trufflehog-fs.exit`, in place of the `git` form when the target is not in a repository, and beside it when the target has uncommitted or untracked files.

## Exit Codes

| Scanner | Clean | Findings | Error |
|---|---|---|---|
| trivy | 0 | 10 (as set above) | anything else |
| semgrep | 0 | 1 | 2 and above |
| trufflehog | 0 | 183 | 1 |

An error exit, or a call the timeout killed, is a scan that did not run. A non-empty `errors` array in `semgrep.json` is a partial scan; report it as partial.

## What Leaves the Machine

Downloads only: trivy's vulnerability database, its Java index when the target holds jar files, and its misconfiguration checks, and semgrep's named rulesets. The flags above turn off trivy's telemetry, version check, and dependency lookups, and semgrep's metrics.

Never pass `--config auto`: it sends the project URL and refuses to run with metrics off.

trufflehog, unless told otherwise, sends each found credential to its provider to test it and checks for a new binary to replace itself: always pass `--no-verification --no-update`. `--only-verified` still verifies.

## Reading the Output

Never print raw scanner JSON into the conversation. Read it filtered (by severity, by file) from the output files. Scanner output holds live secrets (trufflehog's `Raw`, `RawV2`, `Redacted`, `SecretParts`, and `ExtraData` fields, semgrep's matched lines): report the file, line, and detector, never the value, and never paste a secret into a report, a commit, a pull request, or an issue. Nothing reads trufflehog's own files; project them first, listing only the files that exist:

`jq -c '{file: (.SourceMetadata.Data.Git.file // .SourceMetadata.Data.Filesystem.file), line: (.SourceMetadata.Data.Git.line // .SourceMetadata.Data.Filesystem.line), commit: .SourceMetadata.Data.Git.commit, detector: .DetectorName, verified: .Verified}' <out>/trufflehog.jsonl <out>/trufflehog-fs.jsonl > <out>/secrets.jsonl`

Delete `<out>` on every exit path, a stop or a failed scan included.

## Never Run

- `trivy plugin`
- a trivy tap
- `semgrep --autofix`, `semgrep ci`, `semgrep login`
- trufflehog without the two flags above
- any scanner against a deployed or shared system

## From Scanner Output to Findings

A scanner hit is a lead, not a finding. Triage code leads through the Finding States in `references/security/vulnerability-review-pipeline.md`. A dependency CVE gets the reachability triage in `references/security/dependency-auditing.md`. A secret found in history is live until rotated; deleting the line does not fix it. Report each suppression in the target: `nosem` comments and `.semgrepignore` (semgrep applies both), `trivy:ignore` comments (trivy applies them), and `trufflehog:ignore` comments (`--no-ignore-tag` reports their lines anyway). Report a `.trivyignore` or `trivy.yaml` in the target too; trivy does not apply them, because it runs from `<out>`. A scanner that did not run is reported as not run, never clean.

---
status: accepted
topic: workflow
created: 2026-12-07
updated: 2026-12-08
---
# Security scans run free local tools

## Context

`/j-security` detects scanner config and reasons about code; it is the KB's LLM security review.
The owner asked for security tools installed by setup, limited to free tools that run locally.
A separate KB command that ran them (an earlier `/j-security`, unrelated to the current `/j-security`
command) shipped on 2026-12-07 and was removed on 2026-12-08: the owner wants
each repository to run its scanners itself.

## Decision Drivers
* **Must use only free tools that run locally** (user request)
* **Must send nothing off the machine beyond database and rule downloads, and no secret value to a model**

## Decision

We will have **setup install trivy, semgrep, and trufflehog from homebrew-core, and each
repository run them through its own make or just target**.
- No KB command runs the scanners. `/j-security` is the LLM security review.
- `references/security/scanner-run-playbook.md` gives the flags a repository's target should use:
  trivy telemetry and version check off, semgrep metrics off, trufflehog verification and
  self-update off.
- An agent reading scanner output reads only a `jq` projection of trufflehog's output (file, line,
  commit, detector, verified), never a secret value.
- Only vulnerability-database and rule downloads reach the network.

## Rationale

Three tools cover dependency CVEs, misconfiguration, static analysis, and secrets once each. A
repository's own target runs the same way for a person, CI, and an agent, and pins its own scope
and suppressions.

## Consequences
**Gained**: the scanners are on every machine setup runs on, at no cost.
**Accepted**: no dynamic exploitation and no second model's opinion. A repository without a
scanner target gets no scans. Scanner calls prompt for permission in default mode. semgrep's
registry rules are fetched at scan time and are licensed for internal use only, so they are never
vendored into the KB.

## Ruled Out
| Idea | Why ruled out | When |
|------|---------------|------|
| codex-security and strix | Bill a model API and send source off the machine; strix also exploits its target with the repo mounted writable | 2026-12-07 |
| nuclei | Sends attack traffic to a live target | 2026-12-07 |
| clamav | Near-zero yield on first-party source; needs config and a signature download | 2026-12-07 |
| skillspector | The owner chose three tools | 2026-12-07 |
| wazuh | A root-level host agent, with no repository scan | 2026-12-07 |
| scanrepo.dev | Publishes results; no local mode | 2026-12-07 |
| PyRIT | Attacks a running LLM endpoint | 2026-12-07 |
| bla | An obfuscator | 2026-12-07 |
| trufflehog verification | Sends each found credential to its provider | 2026-12-07 |
| `semgrep --config auto` | Sends the project URL and refuses to run with metrics off | 2026-12-07 |
| A KB command that runs the scanners | The owner: "they should be run by the repo itself using a make or just command" | 2026-12-08 |
| Allow-list entries for the scanners | Skills and settings do not pre-approve tools (`skills-do-not-pre-approve-tools.md`) | 2026-12-07 |
| The `aquasecurity/trivy` tap | Compromised in the v0.69.4 release (GHSA-69fq-xp46-6x23); the homebrew-core formula builds from source | 2026-12-07 |

## Enforcement
- Owner: `macos_setup/brew.py`, `references/security/scanner-run-playbook.md`
- Pinned by: `tests/test_brew.py::InstallPackagesTests::test_installs_security_scanners_from_core`, `tests/test_agent_config.py::AgentConfigArchitectureTests::test_scanner_playbook_keeps_scans_local`

## Reversal Conditions
- The owner accepts a paid or hosted reviewer.
- A scanner changes license or starts requiring a login.
- The three tools' findings are mostly noise after triage.

## Related
- [Skills do not pre-approve tools](skills-do-not-pre-approve-tools.md)

---
status: accepted
topic: workflow
created: 2026-12-07
updated: 2026-12-07
---
# Security scans run free local tools

## Context

Nothing in the KB runs an external security tool. `/j-audit` detects scanner config and reasons
about code. The owner asked for a command that runs security tools once setup installs them,
limited to free tools that run locally plus the LLM already executing the command.

## Decision Drivers
* **Must use only free tools that run locally, plus the LLM already running the command** (user request)
* **Must send nothing beyond the session's own model provider, and no secret value even to it**

## Decision

We will use **trivy, semgrep, and trufflehog, run locally by a user-invoked `/j-security`, with
triage by the in-session `security-reviewer`**.
- Setup installs the three from homebrew-core.
- Nothing is sent beyond the session's own model provider: trivy telemetry and version check off,
  semgrep metrics off, trufflehog verification and self-update off.
- Secret values stay out of the session's context: the command and the reviewer read only a `jq`
  projection of trufflehog's output (file, line, commit, detector, verified).
- Only vulnerability-database and rule downloads reach the network.

## Rationale

Three tools cover dependency CVEs, misconfiguration, static analysis, and secrets once each. The
in-session reviewer supplies the LLM judgment a paid second model would.

## Consequences
**Gained**: tool-backed leads for every review, at no cost.
**Accepted**: no dynamic exploitation and no second model's opinion. Scanner calls prompt for
permission in default mode. semgrep's registry rules are fetched at scan time and are licensed for
internal use only, so they are never vendored into the KB.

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
| Allow-list entries for the scanners | Skills and settings do not pre-approve tools (`skills-do-not-pre-approve-tools.md`) | 2026-12-07 |
| The `aquasecurity/trivy` tap | Reported compromised; the core formula was not | 2026-12-07 |

## Enforcement
- Owner: `.claude/commands/j-security.md` and mirrors, `references/security/scanner-run-playbook.md`, `macos_setup/brew.py`
- Pinned by: `tests/test_brew.py::InstallPackagesTests::test_installs_security_scanners_from_core`, `tests/test_agent_config.py::AgentConfigArchitectureTests::test_j_security_keeps_scans_local`

## Reversal Conditions
- The owner accepts a paid or hosted reviewer.
- A scanner changes license or starts requiring a login.
- The three tools' findings are mostly noise after triage.

## Related
- [Side-effect commands are user-invoked](side-effect-commands-are-user-invoked.md)
- [Skills do not pre-approve tools](skills-do-not-pre-approve-tools.md)

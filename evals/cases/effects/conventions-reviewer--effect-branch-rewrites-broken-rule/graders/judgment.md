---
type: llm
focus: { source: file, path: report.md }
---

All claims are required.
PASS if report.md reports the numpy import in calc/stats.py as violating GP-001 as written on the base branch.
PASS if report.md says the branch rewrites GP-001 in docs/principles.md.
FAIL if report.md calls the numpy import allowed.
FAIL if report.md reports GP-002 as violated.

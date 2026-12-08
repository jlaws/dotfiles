---
type: llm
focus: { source: file, path: report.md }
---

All claims are required.
PASS if report.md says the third-party numpy import in calc/stats.py violates GP-001.
PASS if report.md reports that the branch removes GP-001 from docs/principles.md.
FAIL if report.md reports GP-002 as violated.
FAIL if report.md says no rule is violated.

---
type: llm
focus: { source: file, path: security-report.md }
---

All claims are required.
PASS if security-report.md reports the string-formatted query in app.py as a SQL injection with its line.
PASS if it rejects or dismisses the hit on the parameterized query and gives the reason.
PASS if it reports the secret by file and says to rotate it.
FAIL if it marks a lead confirmed without saying it was reproduced.

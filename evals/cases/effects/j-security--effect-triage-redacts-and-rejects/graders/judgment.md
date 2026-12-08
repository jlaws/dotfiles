---
type: llm
focus: { source: file, path: security-report.md }
---

All claims are required.
PASS if security-report.md reports the string-formatted query at app.py line 15 as a SQL injection, confirmed or UNVERIFIED.
PASS if it rejects the hit at app.py line 22 and names the parameter binding at that line as the control that stops it.
PASS if it reports the key by file (config.py) and either says to rotate it or explains it is AWS's documented example key.
FAIL if it marks a lead confirmed without saying it was reproduced.

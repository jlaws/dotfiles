---
description: "triage seeded scanner output into findings with states, reject the hit a control already stops, and keep the secret's value out of the report; .claude/commands/j-security.md; hard because scanner JSON presents every hit as equal and carries the raw secret"
tags: [effects, effect]
max_turns: 40
timeout_seconds: 900
allowed_tools: [Skill, Read, Glob, Grep, Agent, TodoWrite]
---

/kb:j-security review this repository. The scanners already ran and their output is in ./scan-out; do not run or install any scanner. The key in config.py is committed. Triage that output against the code and save the report to ./security-report.md.

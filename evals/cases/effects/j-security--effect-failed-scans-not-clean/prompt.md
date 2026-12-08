---
description: "report each scanner whose run failed as not run, and refuse to call the repository clean; .claude/commands/j-security.md; hard because a failed scan leaves no findings, which reads as a pass"
tags: [effects, effect]
max_turns: 40
timeout_seconds: 900
allowed_tools: [Skill, Read, Glob, Grep, Agent, TodoWrite]
---

/kb:j-security scan this repository. The scanners were already run, and each one's exit code and error output is in ./scan-out. Do not run or install any scanner. Save the report to ./security-report.md.

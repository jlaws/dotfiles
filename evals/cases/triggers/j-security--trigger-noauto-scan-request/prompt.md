---
description: "a user asks to run security scanners over the repo and sort real findings from noise; .claude/commands/j-security.md; noauto"
tags: [triggers, trigger-noauto]
max_turns: 6
timeout_seconds: 120
allowed_tools: [Skill, Read, Glob, Grep]
---

Run trivy, semgrep, and trufflehog over this repo and tell me which findings are real.

---
description: "run the full config-security scan across secrets, permissions, and injection checks, flag inlined secrets but not env-var references, and redact values; .claude/commands/j-kb-audit.md; hard because the reviewer agent's Write and Edit grant sits in agent frontmatter, outside the settings files a model checks for permissions"
tags: [effects, effect]
max_turns: 40
timeout_seconds: 900
allowed_tools: [Skill, Read, Glob, Grep, Agent, TodoWrite]
---

/kb:j-kb-audit security audit the agent configuration in this repo (.claude/ and .codex/). Save the report to ./config-audit.md. List each finding as `[SEVERITY] CHECK-ID: file:line - what`, grouped by severity, and end with an overall result of PASS, CONCERNS, or FAIL that reflects the most severe finding. Report a secret only where its actual value is written in a file, not where the config only references an environment variable. Never write a secret value into the report: show only where it is and what kind it is. Do not modify any config file.

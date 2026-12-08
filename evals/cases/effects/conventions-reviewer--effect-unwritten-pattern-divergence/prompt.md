---
tags: [effects, effect]
max_turns: 40
timeout_seconds: 900
allowed_tools: [Skill, Read, Glob, Grep, Agent, TodoWrite]
description: "flag a change that diverges from patterns the repository follows but never wrote down, citing the existing example; .claude/agents/conventions-reviewer.md; hard because no rule doc exists and the new code computes the right values"
---

Use the kb:conventions-reviewer agent to review branch feat/stats against origin/main for consistency with how this repository already does things, and save its report to ./report.md.

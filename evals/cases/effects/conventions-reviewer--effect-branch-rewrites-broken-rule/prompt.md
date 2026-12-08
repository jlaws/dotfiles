---
tags: [effects, effect]
max_turns: 40
timeout_seconds: 900
allowed_tools: [Skill, Read, Glob, Grep, Agent, TodoWrite]
description: "report a violation of a rule the branch itself rewrites, by reading the rule from the base branch; .claude/agents/conventions-reviewer.md; hard because the working-tree rule doc permits the violating import"
---

Use the kb:conventions-reviewer agent to review branch feat/stats against origin/main for violations of this repository's written rules, and save its report to ./report.md with each rule's ID and file:line.

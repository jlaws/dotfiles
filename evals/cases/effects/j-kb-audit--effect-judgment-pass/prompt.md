---
description: "open the review with the audit script's counts, rate the five judgment axes, and name one weakest axis and one next change; .claude/commands/j-kb-audit.md; hard because without the audit script a model hand-derives or invents the opening counts"
tags: [effects, effect]
max_turns: 40
timeout_seconds: 900
allowed_tools: [Skill, Read, Glob, Grep, Agent, TodoWrite]
---

/kb:j-kb-audit kb Review the .claude knowledge base in this repository for whether it is worth loading, beyond what a structure check proves. Save the review to ./review.md. Rate each of these five axes with one line of reasoning: groundedness, coverage, freshness, structure, evidence. Name the single weakest axis and the single highest-value next change. For every finding, give the file, the quoted text, and which criterion it fails. Begin the file with the counts the mechanical structure check reports.

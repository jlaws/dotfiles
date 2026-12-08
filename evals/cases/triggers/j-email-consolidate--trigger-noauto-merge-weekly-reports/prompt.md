---
description: "a user wants a folder of per-newsletter reports merged into one weekly digest; .claude/commands/j-email-consolidate.md; noauto"
tags: [triggers, trigger-noauto]
max_turns: 6
timeout_seconds: 120
allowed_tools: [Skill, Read, Glob, Grep]
---

I have a folder emails/ with one analysis report per newsletter I processed this week, each a separate .md file. Merge them into a single weekly digest at digest.md, combining overlapping items so I only read each thing once.

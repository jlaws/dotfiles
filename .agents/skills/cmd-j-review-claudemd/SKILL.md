---
name: cmd-j-review-claudemd
description: "Use when invoking the j-review-claudemd workflow."
---

# Review CLAUDE.md

Scope: the user's provided input

If no arguments provided, analyzes both global and local CLAUDE.md against last 20 conversations.

**You may delegate independent analysis passes (per CLAUDE.md file or per perspective) to subagents and run them in parallel. Synthesize and verify their output before presenting.**

Before analyzing, consult:
- the `code-agent-meta-patterns` skill: CLAUDE.md design patterns, context budget rules
- the `verification-before-completion` skill: evidence-before-claims methodology
- the `writing-skills` skill: skill creation and testing methodology
- `~/.agents/references/workflow/context-efficiency`: context management patterns
- `~/.agents/references/workflow/task-execution-checklists`: implementation and review checklists

## Review Process

### Step 1: Gather Conversation History
1. Read recent conversation logs (use the user's provided input to determine scope: global, local, or N conversations)
2. Identify conversations where Claude Code behavior was suboptimal, instructions were violated, or the user had to correct course

### Step 2: Analyze Current CLAUDE.md
1. Read the current CLAUDE.md file(s) in scope
2. For each conversation issue found:
   - Was there an existing instruction that was violated? → Flag as enforcement gap
   - Was the behavior correct but not documented? → Flag as missing pattern
   - Is there an outdated rule that caused bad behavior? → Flag as stale rule

### Step 3: Multi-Perspective Review
Analyze from each perspective (inline, or delegated in parallel per the note above):

**3.1 Instruction Compliance**
- Which CLAUDE.md rules were violated in recent conversations?
- Are instructions clear enough to follow, or ambiguous?
- Are there conflicting instructions?

**3.2 Missing Patterns**
- What corrections did the user make that aren't captured in CLAUDE.md?
- What successful behaviors should be codified?
- What edge cases caused confusion?
- Propose a new rule only for a failure seen in two or more conversations; one correction is a conversation, not a rule

**3.3 Staleness Audit**
- Which rules reference tools, files, or patterns that no longer exist?
- Which rules are redundant with default behavior?
- Which rules are too specific (one-time fix) vs durable?
- Which rules did no recent conversation need? Propose deleting them, to be restored only if the failure returns; keep any rule that guards an irreversible or security outcome or that a hook or test enforces

### Step 4: Produce Recommendations
```markdown
## CLAUDE.md Review - {scope}

### Violations Found
- {rule} - violated in {N} conversations - {root cause}

### Missing Patterns
- {pattern} - observed in {context} - suggested rule

### Stale Rules
- {rule} - reason it's stale - suggested action (remove/update)

### Proposed Changes
1. {specific edit with file:line reference}
```

### Step 5: Implementation
- Present findings to user
- Ask which changes to implement
- Make approved edits to CLAUDE.md file(s)

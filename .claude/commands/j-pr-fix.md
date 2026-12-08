---
name: j-pr-fix
description: "Resolve all PR reviewer comments: categorize, fix, reply inline, verify, and push. Use when you have open PR review comments to address. Do NOT use if there are no comments yet (wait for review)."
argument-hint: "<pr-number-or-url>"
disable-model-invocation: true
---

Fetch all reviewer comments on a PR, categorize them, implement fixes, reply inline, verify, and push.

For complex or contested threads, you may delegate a focused re-review to the `code-reviewer` agent via the Agent tool before replying. Verify its findings against the code.

PR: $ARGUMENTS

If no argument provided, use `gh pr view` to identify the open PR for the current branch.

## Step 1: Identify PR

```
IF $ARGUMENTS contains PR number or URL:
  Use provided PR identifier
ELSE:
  gh pr view --json number,url,baseRefName,headRefName

FAIL FAST if no open PR found for current branch.
```

Extract: PR number, base branch, head branch, repo owner/name.

```bash
gh repo view --json owner,name --jq '.owner.login + "/" + .name'
```

## Step 2: Gather Full Context

Collect all PR data. GitHub stores comments in 3 separate APIs: fetch ALL of them.

```bash
# PR metadata + diff
gh pr view $PR --json title,body,author,reviewRequests,reviews,labels,files
gh pr diff $PR

# Changed files list (for scope guard)
gh pr view $PR --json files --jq '.files[].path'

# Conversation comments (top-level PR discussion)
gh api repos/{owner}/{repo}/issues/$PR/comments

# Inline review comments (line-level feedback)
gh api repos/{owner}/{repo}/pulls/$PR/comments

# Review verdicts and summaries
gh api repos/{owner}/{repo}/pulls/$PR/reviews
```

Read every changed file in full to understand the surrounding context, not just the diff hunks.

## Step 3: Categorize Comments

Use the `code-review-patterns` skill's severity labels when classifying.

```
For each comment/review:
  - blocking   - Must fix before merge
  - question   - Needs a response (may or may not need code change)
  - suggestion - Alternative approach worth considering
  - nit        - Minor style/preference, non-blocking
  - resolved   - Already addressed or outdated
  - unclear    - Cannot determine intent; needs clarification
```

### Detect Language Context

Inspect file extensions of changed files and read the matching reference under `~/.claude/references/languages/` for implementation guidance:

| Extension | Reference |
|-----------|-----------|
| `.py` | `python-patterns.md` |
| `.js`, `.ts`, `.tsx` | `js-ts-patterns.md` |
| `.go` | `go-concurrency-patterns.md` |
| `.sh` | `bash-defensive-patterns.md` |
| `.swift` | `swift-patterns.md` |
| `.rs` | `rust-project-patterns.md` |

### Produce Fix Plan

```
ORDERED FIX PLAN:
1. [blocking]   - Description (file:line) - from: @reviewer
2. [blocking]   - ...
3. [suggestion] - ...
4. [nit]        - ...

UNCLEAR (need clarification before implementing):
- Comment #id: "..." - What is unclear
```

**If ANY comment is classified as `unclear`: present the fix plan and ask for clarification BEFORE implementing anything.**

## Step 4: Implement Fixes

### Execution order
1. Blocking issues first
2. Simple fixes (typos, imports, naming)
3. Complex fixes (refactoring, logic changes)
4. Nits last

### Rules
- **Scope guard**: Only touch files changed in the PR. If a fix requires changes outside PR scope, note it in the summary as deferred.
- **Atomic commits**: One commit per logical fix group. Use imperative mood, reference the comment.
- **Reply to threads inline**: Use the GitHub API to reply in the reviewer's thread, not as top-level comments.

```bash
# Reply to an inline review comment thread
gh api repos/{owner}/{repo}/pulls/$PR/comments/{comment_id}/replies \
  -f body="Fixed - [brief description of change]. See [commit_sha_short]."

# Reply to a top-level issue comment
gh api repos/{owner}/{repo}/issues/$PR/comments \
  -f body="Addressed - [brief description]."
```

### For questions (no code change needed)
Reply with a clear, concise answer in the thread. Don't make unnecessary code changes.

## Step 5: Verify & Push

When replying to a reviewer, say what you actually observed rather than that you addressed it: see
`verification-before-completion` for the evidence hierarchy.

```
1. Run project tests (identify test command from package.json, Makefile, etc.)
2. Run linter if configured
3. Review full diff: git diff $(git merge-base HEAD origin/{base_branch})..HEAD
4. Confirm no unintended changes leaked in
5. Validate documentation (`documentation-validation`) - docs match any behavior/surface changes from the fixes, or N/A
6. Push
7. Watch CI: gh pr checks $PR --watch
8. Re-request review from original reviewers:
   gh pr edit $PR --add-reviewer {reviewer1},{reviewer2}
```

If tests or CI fail: diagnose, fix, add another commit, re-verify. Do not push failing code.

## Step 6: Summary

Present to the user:

```markdown
## PR Comment Resolution Summary

### Comments Addressed
- [blocking] {description} - {commit_sha_short} (replied to @reviewer)
- [suggestion] {description} - {commit_sha_short}
- ...

### Questions Answered
- @reviewer: "{question}" - replied with explanation

### Deferred Items
- {description} - Reason: {out of scope / needs design discussion / ...}

### Verification
- Tests: {PASS/FAIL - evidence}
- Lint: {PASS/FAIL - evidence}
- Docs: {updated / N/A - reason}
- PR URL: {url}
- CI: {PASS/FAIL/PENDING - link}
- Review re-requested: {reviewers}
```

Do not auto-file issues for deferred items. List them for the user to decide.

## Examples

**Trigger:** "Address the PR review feedback"
**Action:** Fetch all unresolved review comments, categorize by type, implement fixes, reply inline
**Result:** All comments resolved with code changes committed and reviewer notified

---

## Cross-References

- `code-review-patterns`: Severity labels, comment response patterns
- `verification-before-completion`: verdict grammar and evidence hierarchy for reply wording
- `~/.claude/references/languages/`: language-specific implementation guidance for the detected language

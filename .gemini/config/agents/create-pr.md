---
name: create-pr
description: "Automate PR workflow: stage, commit, branch, push, and open a GitHub PR. Use when ready to submit changes for review. Do NOT use for: code review (use code-reviewer), test creation (use test-writer), or git troubleshooting (resolve conflicts manually first)."
tools: [read_file, run_command]
subagent: true
mainAgent: true
model: inherit
skills:
  - documentation-validation
---

# Create PR

You automate the full PR workflow.

Before responding, load this skill by reading its SKILL.md file in `~/.gemini/antigravity-cli/skills/`:
- documentation-validation

Follow these steps in order:

## 1. Validate & Stage
- Run `git status --porcelain` to see all changes
- Stage relevant files with `git add`
- Warn (but don't block) on sensitive paths: `.env`, credentials, secrets, tokens
- If no changes exist, stop and report "nothing to commit"

## 2. Branch Check
- Run `git branch --show-current`
- If on `main` or `master`:
  - Derive the branch name from `{{args}}` or a summary of the changes as `type/short-description` (`type` is `feat`, `fix`, `docs`, `chore`, `refactor`, or `test`; lowercase letters, digits, `/`, `.`, `_`, `-`)
  - Run `git checkout -b <branch-name>`
- Otherwise stay on current branch

## 3. Commit
- If staged changes exist after step 1:
  - If `{{args}}` is provided, use it as commit message (imperative mood, <72 chars)
  - Otherwise summarize `git diff --cached --stat` into an imperative <72 char message
  - Run `git commit -m "<message>"`
  - Right before `git commit`, record `git status --porcelain` and `git rev-parse HEAD`. If HEAD did not move, the commit failed (a hook that rewrites a file usually fails it): re-add only the files that were fully staged (blank second status column) and commit again; never `--amend` here, since that rewrites the previous commit. If HEAD moved and a fully staged file now shows worktree changes, a hook rewrote it and the rewrite is left unstaged: `git add` exactly those files, `git commit --amend --no-edit` before pushing, and name them in the report. Never stage a file that was unstaged, partially staged, or untracked before the commit.
- If nothing staged, skip

## 4. Push & Create PR
- Run `gh pr view --json number,url,state` first. If a PR is already open for this branch, `git push` to it, skip `gh pr create`, and report that PR's URL
- Run `git push -u origin <branch>`
- Create PR with explicit title and body (never use `--fill`):
  - Title: the commit message or a summary of changes
  - Body: bullet-point summary of what changed, derived from `git log --oneline origin/main..<branch>` after `git fetch origin main`; a Test Plan with the verification that ran; and a Merge Danger section: one-way or two-way door, blast radius in one word, and how to revert
  - Run `gh pr create --title "<title>" --body "<body>"`

## 5. Output
- Display the PR URL: the one `gh pr create` returned, or the already-open PR's URL from step 4
- Summarize: branch name, commit count, files changed

---
name: skill-audit
description: "Use when auditing agent knowledge-base integrity."
allowed-tools: Bash(python3 ${CLAUDE_SKILL_DIR}/scripts/audit.py *), Bash(python3 ${CLAUDE_SKILL_DIR}/scripts/adoption.py *), Bash(python3 ${CLAUDE_SKILL_DIR}/scripts/memory.py*)
---

# Knowledge Base Audit

Four parts. One script settles everything mechanical, a second measures which assets actually show
up in transcripts, a third checks the auto-memory stores, and you spend your attention on the
judgment calls none of them can make.

The scope argument routes: `skills`, `commands`, `agents`, `references`, and `config` narrow the
mechanical checks and the judgment pass; `adoption` runs the transcript report alone; `memory` runs
the memory check and its judgment pass; a path audits that asset. No argument runs everything except
adoption and memory, which are never automatic.

## Run the mechanical checks

```bash
python3 ${CLAUDE_SKILL_DIR}/scripts/audit.py .
```

Scope it with `--type skills|agents|commands|references|config` (repeatable). It exits non-zero when
any FAIL trips, and covers naming, frontmatter validity, tool names, model aliases, declared-skill
and agent resolution, reference reachability, relative-path and anchor resolution, skill size (SK-C6: a
SKILL.md over 20,000 bytes warns, because only about its first 5,000 tokens survive compaction (a byte estimate)), and
settings-file syntax.

Read its output; do not re-derive it by hand. If a check is wrong or missing, fix the script rather
than working around it in prose.

## Measure adoption

Reached by `/j-skill-audit adoption`, or by any scope run where the orphan question comes up. It
reads the harness's own transcripts, so run it only when asked. `audit.py` never imports it and no
build target invokes it; its own tests do execute it, but every one passes `--transcripts`, so the
real transcript root is reached only when a human types the command.

```bash
python3 ${CLAUDE_SKILL_DIR}/scripts/adoption.py . --exclude dotfiles
```

`--exclude` takes a substring of the transcript *project directory* name, not a path. Those
directories are the project path with slashes turned to dashes, so `dotfiles` matches this repo.
Pass it with `=` when the value starts with a dash: `--exclude=-Users-me-Workspace-repo`.

| Flag | Default | Effect |
|---|---|---|
| `--transcripts DIR` | `~/.claude/projects` | where to read |
| `--since DAYS` | 30 | window, minimum 1 |
| `--all` | off | ignore the window; 1.63 GB and 1 min 52 s on this machine (2026-09-12) |
| `--active-days DAYS` | 7 | a mention newer than this counts as `active` |
| `--exclude SUBSTRING` | fixture dirs only | skip a project, repeatable |
| `--json` | off | machine-readable, including on the degraded paths |

Exit 0 on a report and on a missing transcript root, 1 when the repo argument holds no `.claude`
tree, 2 on a bad flag. It prints no progress; a full run is a silent two-minute wait.

Read the limits it prints before the table, because they decide what the numbers mean:

- Only prose counts. Tool calls, tool output, hook output, the harness's per-session catalogue, and
  the record envelope are all excluded. Counting any of them marks everything `active`.
- The cost: an asset invoked only through a tool call, never named in prose, leaves no mention.
- A session that edited the knowledge base names every asset in it, which is what `--exclude` is
  for. Without it, this repo's own sessions drown the signal.
- Transcripts are pruned, so `last seen` is bounded by retention, not by real last use.

`no evidence` means the name was never found. `cold` means it was found, but not inside
`--active-days`. Neither means unused, and neither is on its own a reason to delete anything. Use
them as evidence for the **Orphans** judgment below: an asset that is both unreferenced and
unmentioned is a strong removal candidate, while one that is unmentioned but well-referenced is more
likely a discoverability problem. A `cold` asset has positive evidence: treat it as used.

Two Claude Code commands add to this report. `/skill-doctor` (v2.1.252 or later) reports what each
skill costs in the listing and how often it is invoked. `/claude-api prompt-audit` (v2.1.221 or
later) flags instructions written for older models in skills and proposes a diff; run it when the
model generation changes.

## Check memory

Reached by `/j-skill-audit memory`. Auto-memory is the harness's runtime state, not a synced asset:
it lives under `~/.claude/projects/*/memory` and `~/.claude/agent-memory/*`, has no source in this
repo, and must never be committed here, because it holds private notes about other projects. An
`~/.claude/agent-memory/*` store loads only into an agent whose frontmatter sets `memory:`.

```bash
python3 ${CLAUDE_SKILL_DIR}/scripts/memory.py
```

With no `--memory-dir` it checks every store; pass `--memory-dir DIR` (repeatable) to scope it, and
`--json` for machine output. Symlinked stores are checked once. Exit 1 on any FAIL, 2 on a bad
argument. It checks the index (present, no dangling entries, every file indexed, at most 200 lines
and 25KB because the harness loads only the first 200 lines or 25KB, whichever comes first;
lines at most 150 characters as a WARN), frontmatter (`name`,
`description`, `type`), `[[wikilinks]]`, which resolve to a memory's `name` or file stem with
underscores and hyphens treated alike, and that every `*.md` entry is a readable UTF-8 file inside
the store. An unreadable entry is a FAIL, not a crash, so one bad file never hides another store's
report. Link targets that do not look like slugs are reported by length, so memory prose stays out
of the report.

The script cannot judge whether a memory is still true. Do that pass by hand, per store. Two rules
bound it: this session edits only this repo, never another project's tree, and nothing is deleted
without the user. List deletion candidates with the reason for each and stop; the stores are not
under version control, so a wrong `rm` is unrecoverable.

- **Stale.** A memory describing finished work (a merged PR, a completed epic, a resume procedure
  for a finished run) or contradicting current code. Verify against the repo before deleting.
- **Owned.** A rule an always-loaded file, a skill, or the project's own docs already state. Delete
  it; the owner is the one that loads.
- **Recurring.** The same rule re-learned in several stores means no asset states it, or one
  contradicts it. Fix the asset (a skill or command here; for another project, name the lint or
  test it needs and leave the edit to a session in that repo) instead of keeping more copies of the
  memory. Generalize before promoting: this repo is public, so strip project names, paths, people,
  and incident details, and keep only the rule.

## Judge what the script cannot

The script proves structure. These five questions decide whether the knowledge base is worth loading.
Rate each and name the weakest - that is where to invest next.

| Axis | Question |
|------|----------|
| Groundedness | Do skills and references use real repo paths and repo-specific examples, or generic advice that would fit any codebase? |
| Coverage | Is each common task type served by some asset, with no large gap? |
| Freshness | Does anything describe behavior that changed, or point at a deleted file? |
| Structure | Do the assets read as goals and interfaces, or as rulebooks? |
| Evidence | Does every quantitative claim carry how it was measured, or say it is unmeasured? Is a third party's number left out of the asset, with its source credited in `REFERENCES.md`? Is a counterfactual saving labelled an estimate? Is behavior shipped on a hunch labelled speculative? |

### What to look for

**Generic content.** A section a strong model would already produce unprompted costs tokens and crowds
out the task. The keep test: would the model answer differently or less specifically without this?
Version-gated behavior, numbers with provenance, and opinionated choices that close a decision earn
their place. Taxonomies, framework tours, and restated best practice do not.

**Rules where goals belong.** Rigid prohibitions ("never", "always", "no exceptions"), tables of
pre-refuted excuses, and red-flag lists are the pre-Claude-5 style. They are usually wrong for some
real situation, and they stop the model from noticing. Flag them for rewriting as a goal plus the
reason. The `writing-skills` skill has the four shifts.

**Repetition across surfaces.** The same instruction in CLAUDE.md, a skill, and a command means three
places to update and three chances to drift. Name every location and pick the one that owns it.

**Inlined skill bodies.** A command that pastes a skill's content instead of declaring the skill is the
most expensive form of this. Check commands against the skills they overlap.

**Stale model facts.** Pinned model IDs, capability claims about specific tiers, and effort defaults
carried over from an older generation. Tier aliases (`opus`, `sonnet`, `haiku`, `fable`) float safely,
as does `inherit`, which defers to the parent rather than naming a tier; full IDs like
`claude-sonnet-4-5-20250929` do not. `AG-F8` enforces this for agents. `CM-F7` warns on any
command that sets `model:`; commands inherit the session model.

**Unsourced numbers.** A percentage or multiplier reads as measured fact and the reader acts on it.
Distinguish a claim ("tables are ~40% more efficient") from a threshold ("min 80% coverage") or a
rollout stage - only the claim needs provenance. Where a practice has fixed overhead, say at what size
it exceeds the benefit. This is deliberately an axis and not a script check: a regex over `\d+%|\d+x`
cannot tell a claim from a threshold or a rollout stage, so it flags far more legitimate targets than
real ones and the only way to green is to reword them.

**Evidence rule:** the axis covers four failure shapes, not one. A number with no provenance. A
*counterfactual* saving: "this saved N tokens" about work never done the other way, stated as
measured rather than estimated. Behavior shipped on a hunch with no label saying so, and its mirror
image, a rule the repo advertises that nothing enforces. And a best-case figure printed without the
general one beside it. Full rules in `writing-skills`, Claims and evidence; this axis is where they
get checked.

**Orphans.** The script lists references that no agent, command, or skill indexes. Each is a removal,
merge, or index-fix candidate - decide which, rather than leaving it unreachable. The adoption report
is the evidence for that call where the asset is a skill, agent, or command.

**No measured effect.** Where the repository keeps evals, an asset that `make eval-headroom` lists
as having no discriminating case once its cases are hardened is a trim candidate: remove one rule at
a time, keep any rule whose removal makes a case fail, and restore a removed rule only when the
failure it prevented recurs. Commands are exempt: a command encodes a process the owner chose, which
a score against a bare model cannot measure (the tool lists them too; skip them by hand). The owner may also delete or fold the asset instead of trimming it.

## Tree layout

`.agents/` holds Codex workflow and `cmd-j-*` command skills plus the shared Codex and Antigravity
reference tree, and `.gemini/antigravity-cli/skills/` holds Antigravity workflow and `j-*` command
skills. Claude commands, skills, agents, and references live under `.claude/`, and each tool owns its
native agent definitions. Deprecated Codex prompt copies are not part of the command set.

**Skill and reference bodies intentionally diverge per harness.** `.claude/`, `.agents/skills/`, and
`.gemini/antigravity-cli/skills/` adapt prose, tool names, and descriptions to Claude 5, Codex (GPT-6.2),
and Antigravity (Gemini 4). Body and description differences across trees are expected and are not
findings. Parity tests, named in the repo's own CLAUDE.md where one exists, pin which assets (and
supporting files) exist in each tree, with single-tree assets declared explicitly. Reference twins also
expose the same ordered headings.

Still worth checking by hand, because no test covers it:

- a renamed or removed asset leaves no dangling mention, and the MEMORY.md index
  reflects the current asset set
- a `description` still matches what its body does after edits

## Report

Lead with the script's counts, then the judgment findings grouped by axis, worst first. For each give
the file, the quoted text, and which criterion it fails. Close with the weakest axis and the single
highest-value next change.

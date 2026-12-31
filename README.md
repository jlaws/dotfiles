# Dotfiles

Dotfiles and macOS setup for a streamlined development environment.

## What's Included

- **Shell Configuration** (`.zshrc`, `.extra`) - Zsh configuration with aliases, functions, and environment setup
- **Git Configuration** (`.gitconfig`, `.gitignore`) - Global git settings and ignore patterns
- **Editor Configuration** (`.editorconfig`, `.vimrc`) - Consistent coding styles across editors
- **macOS Preferences** - Sensible defaults for Finder, Dock, Safari, and more
- **Homebrew Packages** - Essential command-line tools

## Installation

### 1. Install Oh My Zsh

```zsh
sh -c "$(curl -fsSL https://raw.githubusercontent.com/ohmyzsh/ohmyzsh/master/tools/install.sh)"
```

### 2. Install Homebrew

```zsh
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
```

Follow the post-install instructions to add Homebrew to your PATH.

### 3. Install Ghostty Terminal

Download and install [Ghostty](https://ghostty.org/).

### 4. Install Powerline Fonts (Optional)

For the best terminal experience with special characters:

```zsh
# Clone and install
git clone https://github.com/powerline/fonts.git --depth=1
cd fonts
./install.sh
cd ..
rm -rf fonts
```

Then set your terminal font to a Powerline font (e.g., "Meslo LG M for Powerline").

### 5. Clone This Repository

```zsh
git clone https://github.com/jlaws/dotfiles.git ~/Workspace/dotfiles
cd ~/Workspace/dotfiles
```

### 6. Update Personal Configuration

Before running the setup script, update `.gitconfig` with your own name and email:

```gitconfig
[user]
	name = Your Name
	email = your-email@example.com
```

### 7. Run the Setup Script

```zsh
./setup.sh
```

Or skip confirmation prompts:

```zsh
./setup.sh --force
```

## What the Setup Script Does

`setup.sh` is a thin shim that runs the `macos_setup` Python package (system `python3`, 3.9 or later; standard
library only — no virtualenv or pip installs at runtime). It performs three main tasks and
**archives every file and setting it changes** so a run can be undone later (see
[Uninstall / Reset](#uninstall--reset)).

### Privilege order
Steps run in privilege order, so a standard (non-admin) user can apply everything that is theirs:
1. **Per-user** (no admin rights): dotfiles, agent configuration, per-user macOS preferences,
   revealing `~/Library`. The archive is saved before moving on.
2. **Tooling**: first per-user `rustup` with the `rust-analyzer` component (no admin rights; runs
   even when Homebrew is skipped), then **Homebrew** (admin group): Homebrew must be writable by
   the current user. If it is missing or not writable, the Homebrew part is skipped with a warning.
3. **System-wide** (`sudo`): the admin password is requested once, at the end. Cancel or fail the
   prompt to skip these settings and keep only the per-user changes. The run still exits 0.

### 1. Sync Dotfiles
Copies dotfiles and agent workflows to your home directory:
- **Executable knowledge assets** (skills, commands, and agent roles under `.claude/`, `.agents/`, `.codex/`, and `.gemini/`) are fully replaced with the latest versions from the repository. Commands the repository no longer ships are removed from `~`. Retired Codex prompt copies and repo-owned Claude/Codex logging hooks are removed while unrelated local prompts and hooks are preserved. Setup does not purge historical logs.
- **Machine configuration files** (`.claude/settings.json`, `.codex/config.toml`, `.gemini/antigravity-cli/settings.json`) are merged. Repo values take precedence for managed settings such as the default model. Setup preserves machine-only settings.
- **Root dotfiles** (`.zshrc`, `.gitconfig`, `.vimrc`, etc.) are installed to `~`.

Before modifying or overwriting any existing file, the original is saved into the run's archive; newly created files are tracked so they can be removed on uninstall. The Vim runtime tree includes the Solarized colorscheme and creates `~/.vim/backup`, `~/.vim/undo`, and `~/.vim/swap`.

### 2. Install Packages and Language Tooling
- **GNU utilities**: `coreutils`, `findutils`, `grep`, `moreutils`
- **Updated tools**: `vim`, `openssh`, `wget`
- **Git tools**: `git`, `gh`
- **Search and shell utilities**: `fd`, `rg`, `jq`, `just`, `autojump`
- **Documents and diagrams**: `mermaid-cli`, `poppler`
- **Mac maintenance**: `mole` (app uninstall, disk analysis, build-artifact purge; run `mo clean --dry-run` first, since `clean` deletes permanently)
- **Browser automation**: `agent-browser` (plus the Chrome binary it drives)
- **Security scanners**: `trivy`, `semgrep`, `trufflehog` (each repository runs them through its own make or just target)
- **Language tools**: `uv`, `node`, `go`
- **Language servers**: `pyright`, `gopls`, `lua-language-server` from Homebrew, `typescript-language-server` and `typescript` from npm, `rust-analyzer` as a rustup component
- **Rust**: `rustup` from its own installer (`sh.rustup.rs`), run only when rustup is missing (neither on PATH nor in `~/.cargo/bin`), with the `rust-analyzer` component. An existing rustup just gets the component.
- **Lean**: not installed. Install elan yourself, or let the project that needs it install its pinned version.
- **AI agent CLIs**: not installed. Install Claude Code, Codex, or Antigravity yourself; setup only syncs their config.

`rustup` installs per user and runs before Homebrew, so a standard user still gets it. Homebrew
formulae, `agent-browser install`, and the npm language servers need a writable Homebrew prefix.
Uninstall removes **neither** Homebrew packages **nor** rustup: `~/.rustup` and `~/.cargo` stay
in place.

### 3. Configure macOS
Sets hundreds of macOS preferences including:
- **UI/UX**: Faster animations, expanded save/print dialogs, disabled auto-correct
- **Input**: Tap to click, fast key repeat, natural scrolling disabled
- **Finder**: Show hidden files, path bar, status bar, list view default
- **Dock**: Auto-hide, no recent apps, fast animations
- **Safari**: Developer tools enabled, privacy settings, no auto-fill
- **Security**: Password required immediately after sleep

Before each setting is changed, its prior value (and a full snapshot of the affected preference
domain) is recorded in the archive so it can be restored. Per-user preferences are applied first;
system-wide ones (`sudo`-scope defaults, `pmset`, `nvram`, `systemsetup`, firewall, `/Volumes`)
run only after the admin password prompt. A setting macOS refuses to write (for example TextEdit's
sandboxed preferences when the terminal lacks Full Disk Access) is skipped with a warning and not
recorded; grant Full Disk Access and re-run `./setup.sh -m` to apply it.

## Uninstall / Reset

Every run writes a timestamped archive under `~/.dotfile-archive/<YYYY-MM-DD-HHMMSS>/`
containing the files it replaced, a snapshot of each macOS preference domain it touched, and a
`manifest.json` recording what changed. A `latest` symlink points at the newest archive.

```zsh
./setup.sh --list-archives        # show archives with timestamps
./setup.sh --uninstall            # revert the most recent run (latest)
./setup.sh --uninstall 2026-07-03-141530   # revert a specific run
./setup.sh --dry-run -m           # preview what a step would change, write nothing
```

Reset is **guarded**: a file or macOS setting is only reverted if its current value still
matches what setup applied. If you changed it afterward, it is left untouched and logged as
`user-modified, left as-is`. Files that setup replaced are restored from the archive; files it
newly added are removed. System-level settings (`pmset`, `nvram`, `systemsetup`, firewall) are
reverted on a best-effort basis — readable values are restored, and anything that can't be read
back precisely is returned to a known macOS default and logged. Empty parent directories created
while installing managed files are retained. Uninstall follows the same privilege order: per-user
reverts run first, and the admin password is requested only if the run changed system-wide
settings.

## Manual Configuration

Some settings can't be automated and require manual setup:

### System Preferences
- **Security & Privacy** → FileVault (enable disk encryption)
- **Security & Privacy** → Firewall (enable)
- **Keyboard** → Modifier Keys (Caps Lock → Escape, if desired)

### Developer Tools

macOS assesses every binary a terminal spawns. Granting the terminal the Developer Tools
entitlement exempts its child processes, which removes the stall on unsigned build output.

```zsh
spctl developer-mode enable-terminal
```

It prints `Terminal added as a developer tool.` Turn it on in System Settings → Privacy &
Security → Developer Tools.

`spctl` only recognizes `Terminal.app`, `iTerm.app`, `Alacritty.app`, `Xcode.app`,
`Xcode-beta.app`, and `CommandLineTools`. **Ghostty is not on that list**, so the command does
nothing for it, and on macOS 15+ `spctl` may answer `This operation is no longer supported.`
Either way the fallback is the same: open System Settings → Privacy & Security → Developer
Tools and drag in `/Applications/Ghostty.app`.

### Applications
- **Ghostty**: Primary terminal — config reference at `ghosty_config.txt` in repo root
- **Xcode**: Sign in with Apple ID, install additional components

## File Overview

| File | Purpose |
|------|---------|
| `.zshrc` | Zsh configuration: resolves the Homebrew prefix, loads Oh My Zsh if installed, sources `.extra` |
| `.extra` | Aliases, functions, PATH, open file descriptor limits (65,536), and environment variables |
| `.gitconfig` | Git configuration (aliases, colors, defaults) |
| `.gitignore` | Global gitignore patterns |
| `.editorconfig` | Editor settings (indent style, charset, etc.) |
| `.vimrc` | Vim configuration |
| `.vim/` | Vim Solarized colorscheme, syntax files, and state directories |
| `.hushlogin` | Suppress "Last login" message in terminal |
| `.gitattributes` | Git file handling attributes |
| `.wgetrc` | Wget configuration |
| `ghosty_config.txt` | Ghostty terminal configuration reference |
| `setup.sh` | Entry-point shim that runs the `macos_setup` package |
| `macos_setup/` | Python package: install, archive, and uninstall/reset logic |
| `evals/` | KB eval harness, cases, and baselines (repo-only, not synced) |

## Customization

### Adding Local Overrides

The `.extra` file is sourced by `.zshrc`. You can create a `~/.extra.local` file for machine-specific settings that won't be committed:

```zsh
# Example ~/.extra.local
export WORK_API_KEY="secret"
alias myproject="cd ~/work/myproject"
```

Then add to your `.zshrc`:
```zsh
[ -f ~/.extra.local ] && source ~/.extra.local
```

### Updating

To pull the latest changes and re-sync:

```zsh
cd ~/Workspace/dotfiles
./setup.sh
```

Re-running setup updates skills, commands, and agents. It merges repo-owned settings into each harness configuration and removes retired assets. Each run archives the files it changes. Use `./setup.sh --uninstall` to roll back the most recent run.

### Claude

#### Commands & Skills

The `.claude/` directory is self-contained with `/j-*` commands, specialist agents, skills, and references.

Commands run on the session model. Subagents are meant to run on `opus` or lower: each agent
definition pins a tier, and `CLAUDE_CODE_SUBAGENT_MODEL` in `.claude/settings.json` sets `opus` for
`general-purpose` and any agent with no `model`. The variable does not reach `Explore` or `Plan`,
which need `model` on the call, and a fork always runs on its parent's model. Use `sonnet` for
mechanical work that tests verify and `haiku` for lookups.

#### Evals

`evals/` holds behavioral evals for the Claude tree, run through `claude plugin eval` on a staged copy of the tree. Every skill, command, and agent has trigger or effect cases, and baselines are under `evals/baselines/`. The runs bill an API key. See [`evals/README.md`](evals/README.md).

#### Recommended Plugins

**LSP Plugins** (code intelligence: go to definition, find references, hover, diagnostics). `setup.sh`
installs the language servers. Install the plugins by pasting these into a Claude Code session, one at
a time; each opens the plugin's details so you can pick a scope:

```
/plugin install pyright-lsp@claude-plugins-official
/plugin install typescript-lsp@claude-plugins-official
/plugin install rust-analyzer-lsp@claude-plugins-official
/plugin install gopls-lsp@claude-plugins-official
/plugin install lua-lsp@claude-plugins-official
/plugin install swift-lsp@claude-plugins-official
```

From a terminal, `claude plugin install <name>@claude-plugins-official` installs without a session.

| Plugin | Language | Server it runs | Where the server comes from |
|--------|----------|----------------|-----------------------------|
| `pyright-lsp` | Python | `pyright-langserver` | `setup.sh` (`brew install pyright`) |
| `typescript-lsp` | TS/JS | `typescript-language-server` | `setup.sh` (npm) |
| `rust-analyzer-lsp` | Rust | `rust-analyzer` | `setup.sh` (`rustup component add rust-analyzer`) |
| `gopls-lsp` | Go | `gopls` | `setup.sh` (`brew install go gopls`) |
| `lua-lsp` | Lua | `lua-language-server` | `setup.sh` (`brew install lua-language-server`) |
| `swift-lsp` | Swift | `sourcekit-lsp` | Xcode |

A plugin whose server is missing reports that its program "wasn't found": install the server or
disable the plugin. Codex 0.172 and Antigravity 1.5 have no language-server support, so they need
nothing here.

**Workflow Plugins:**

| Plugin | Adds |
|--------|------|
| `commit-commands` | `/commit`, `/commit-push-pr`, `/clean_gone` |
| `claude-md-management` | `/revise-claude-md` for CLAUDE.md maintenance |

### Codex

The `.codex/` directory contains Codex-native agents and command rules, configured for Codex CLI
0.172.0. Reusable workflows and the canonical `$cmd-j-*` command skills live under `.agents/`,
which Codex discovers directly. For example, invoke `$cmd-j-plan` in Codex. Deprecated
`/prompts:j-*` copies are no longer shipped and are removed by sync.

The parent uses `gpt-6.3-astra` at `medium` effort, with `xhigh` in plan mode. Subagents default to
`gpt-6.2-sol` at `medium` effort for routine work. Use `gpt-6.3-astra` at `high` for demanding
planning, architecture, or diagnosis, `gpt-6.1-terra` at `medium` for visual work, and `gpt-6-luna`
at `low` for repeatable tasks with clear checks. Selection follows the assigned task rather than
the role. Native role files omit both model and effort so these defaults and task overrides apply.
V2 permits six concurrent spawned threads. The Task Delegation instructions in `.codex/AGENTS.md`
limit nesting to three levels below the parent.

In Codex and Gemini, `j-plan` saves its working plan under the gitignored `scratchpad/plans/`
directory. It falls back to a private
`${TMPDIR:-/tmp}/j-plan/<repo-id>/` directory when the repository does not ignore `scratchpad/`; the
plan is never kept only in conversation context.

### Gemini & Antigravity

The `.gemini/` directory contains a configuration optimized for Google Antigravity CLI (`agy`) and the Gemini 4 model series:

- **`GEMINI.md`** - persistent instructions and Gemini 4 routing guidance (auto-loaded by Antigravity)
- **`config/agents/*.md`** - specialist subagents with `subagent: true`, `mainAgent: true`, `model: inherit`, and explicit Antigravity `tools:` YAML frontmatter
- **`antigravity-cli/settings.json`** - default model (`Gemini 4 Carbon (Medium)`), feedback-survey opt-out, and Antigravity permissions translated from the Claude allow/deny baseline
- **`antigravity-cli/skills/`** - Antigravity-tailored workflow and command skills (`j-*/SKILL.md`) auto-discovered at `~/.gemini/antigravity-cli/skills/`

Sessions default to `Gemini 4 Carbon (Medium)` in `antigravity-cli/settings.json` (merged by `./setup.sh` while preserving machine-local settings). Switch models or reasoning effort via `--model <slug>`, `--effort <low|medium|high|xhigh|max>`, `/model`, or `/effort`: use **Carbon** (`low` to `high`) for architectural planning, complex diagnosis, and security/architecture audits; **Neon** (`low` to `xhigh`) for balanced multi-file engineering; **Hydrogen** (`low` to `xhigh`) for speed-optimized execution; or **Orchestrator** (`Orchestrator (Carbon)` / `Orchestrator (Neon)`) to pair a Carbon or Neon planner with a Hydrogen executor automatically. Specialist subagents inherit the active session model via `model: inherit`, and domain references remain shared at `~/.agents/references/`. Legacy Gemini CLI artifacts (`.gemini/commands/`, `.gemini/agents/`, `.gemini/policies/`, `.gemini/hooks/`, and root `.gemini/settings.json`) are omitted and pruned during `./setup.sh -c`.

## Credits

Built on the shoulders of others. See [REFERENCES.md](REFERENCES.md) for sources of inspiration and borrowed patterns — dotfiles lineage, the agent knowledge base, and vendored files.

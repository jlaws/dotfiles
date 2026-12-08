"""Sync dotfiles and agent configs, tracking every change for a guarded uninstall.

Applying a file archives the version it replaces (or notes that it was newly added) and records
the sha256 of what setup wrote. Revert restores or deletes a file only when it still matches that
sha, leaving anything edited after setup untouched.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from macos_setup.config_merge import ConfigMergeError, merge_json, merge_toml, permission_key

if TYPE_CHECKING:
    from macos_setup.archive import Archive

_LOG = logging.getLogger(__name__)

# Root dotfile paths synced into the home directory. Files and directories are both allowed.
ROOT_DOTFILES = [
    ".editorconfig",
    ".extra",
    ".gitattributes",
    ".gitconfig",
    ".gitignore",
    ".hushlogin",
    ".python-version",
    ".vim",
    ".vimrc",
    ".wgetrc",
    ".zshrc",
]

# Agent-config sync pairs, relative to (repo, target). Files and directories both allowed;
# directories are copied recursively. Codex and Gemini reuse the shared .agents/ knowledge base.
AGENT_SYNC = [
    (".agents/skills", ".agents/skills"),
    (".agents/references", ".agents/references"),
    (".claude/CLAUDE.md", ".claude/CLAUDE.md"),
    (".claude/settings.json", ".claude/settings.json"),
    (".claude/agents", ".claude/agents"),
    (".claude/commands", ".claude/commands"),
    (".claude/skills", ".claude/skills"),
    (".claude/references", ".claude/references"),
    (".claude/scripts", ".claude/scripts"),
    (".codex/AGENTS.md", ".codex/AGENTS.md"),
    (".codex/config.toml", ".codex/config.toml"),
    (".codex/agents", ".codex/agents"),
    (".codex/rules", ".codex/rules"),
    (".gemini/GEMINI.md", ".gemini/GEMINI.md"),
    (".gemini/antigravity-cli/settings.json", ".gemini/antigravity-cli/settings.json"),
    (".gemini/antigravity-cli/skills", ".gemini/antigravity-cli/skills"),
    (".gemini/config/agents", ".gemini/config/agents"),
]

# Agent configuration files that are merged with machine-specific settings rather than replaced.
CONFIG_MERGE_POLICIES: dict[str, str] = {
    ".claude/settings.json": "json",
    ".codex/config.toml": "toml",
    ".gemini/antigravity-cli/settings.json": "json",
}

# Allow entries that run arbitrary code, launch apps, or reach a remote. The merge unions the
# target's allow list with the repo's, so a removed repo entry would otherwise live on in `~`.
# Keep a retired entry here for good; a user who wants one back adds it to settings.local.json.
RETIRED_PERMISSIONS: dict[str, tuple[str, ...]] = {
    ".claude/settings.json": (
        "Bash(git clone *)",
        "Bash(git clean *)",
        "Bash(gh *)",
        "Bash(awk *)",
        "Bash(npm test *)",
        "Bash(npx *)",
        "Bash(eslint *)",
        "Bash(prettier *)",
        "Bash(chmod *)",
        "Bash(open *)",
        "Bash(xargs *)",
        "Bash(tee *)",
        "Bash(env)",
    ),
    ".gemini/antigravity-cli/settings.json": (
        "command(git clone)",
        "command(git clean)",
        "command(gh)",
        "command(awk)",
        "command(npm test)",
        "command(npx)",
        "command(eslint)",
        "command(prettier)",
        "command(chmod)",
        "command(open)",
        "command(xargs)",
        "command(tee)",
        "command(env)",
        "command(python3)",
        "command(python)",
        "command(uv)",
        "command(cargo)",
        "command(make)",
        "command(ruff)",
        "command(rg)",
        "command(find)",
    ),
}

# Stale files removed from the target after syncing (archived first so uninstall can restore).
AGENT_REMOVALS = [
    ".cursor",
    ".claude/hooks/lessons-learned.sh",
    ".codex/hooks/lessons-learned.sh",
    ".gemini/hooks/lessons-learned.sh",
    ".claude/hooks/guard-bash-output.sh",
    ".codex/hooks/guard-bash-output.sh",
    ".claude/hooks/log-prompt.sh",
    ".codex/hooks/log-prompt.sh",
    ".gemini/hooks",
    ".gemini/policies",
    ".gemini/settings.json",
    ".gemini/commands",
    ".gemini/agents",
    # Skills deleted from the repo; skill directories sync without pruning.
    ".claude/skills/project-scaffolding",
    ".agents/skills/project-scaffolding",
    ".gemini/antigravity-cli/skills/project-scaffolding",
    ".claude/skills/github-issue-resolution",
    ".agents/skills/github-issue-resolution",
    ".gemini/antigravity-cli/skills/github-issue-resolution",
    ".claude/skills/dependency-upgrade",
    ".agents/skills/dependency-upgrade",
    ".gemini/antigravity-cli/skills/dependency-upgrade",
    ".claude/skills/code-migration",
    ".agents/skills/code-migration",
    ".gemini/antigravity-cli/skills/code-migration",
    ".claude/skills/skill-audit",
    ".agents/skills/skill-audit",
    ".gemini/antigravity-cli/skills/skill-audit",
    ".claude/skills/config-security-audit",
    ".agents/skills/config-security-audit",
    ".gemini/antigravity-cli/skills/config-security-audit",
    ".claude/skills/writing-skills",
    ".agents/skills/writing-skills",
    ".gemini/antigravity-cli/skills/writing-skills",
    ".claude/skills/pr-comment-resolution",
    ".agents/skills/pr-comment-resolution",
    ".gemini/antigravity-cli/skills/pr-comment-resolution",
    ".claude/skills/html-report-authoring",
    ".agents/skills/html-report-authoring",
    ".gemini/antigravity-cli/skills/html-report-authoring",
    # Left by the scanner command removed in #171; the renamed review command ships no openai.yaml.
    ".agents/skills/cmd-j-security/agents/openai.yaml",
    # Codex slash prompts retired in favor of the shared command skills.
    ".codex/prompts/j-arch.md",
    ".codex/prompts/j-audit.md",
    ".codex/prompts/j-brainstorm.md",
    ".codex/prompts/j-cloud.md",
    ".codex/prompts/j-config-audit.md",
    ".codex/prompts/j-create-pr.md",
    ".codex/prompts/j-data.md",
    ".codex/prompts/j-debug.md",
    ".codex/prompts/j-defrag.md",
    ".codex/prompts/j-devops.md",
    ".codex/prompts/j-diff-review.md",
    ".codex/prompts/j-doc-sync.md",
    ".codex/prompts/j-docs.md",
    ".codex/prompts/j-email-analysis.md",
    ".codex/prompts/j-email-consolidate.md",
    ".codex/prompts/j-execute-plan.md",
    ".codex/prompts/j-explain.md",
    ".codex/prompts/j-frontend.md",
    ".codex/prompts/j-init.md",
    ".codex/prompts/j-lang.md",
    ".codex/prompts/j-new.md",
    ".codex/prompts/j-next.md",
    ".codex/prompts/j-observe.md",
    ".codex/prompts/j-paper-analysis.md",
    ".codex/prompts/j-paper.md",
    ".codex/prompts/j-plan.md",
    ".codex/prompts/j-pr-fix.md",
    ".codex/prompts/j-rebase.md",
    ".codex/prompts/j-retro.md",
    ".codex/prompts/j-review-claudemd.md",
    ".codex/prompts/j-skill-audit.md",
    ".codex/prompts/j-system-design.md",
    ".codex/prompts/j-tdd.md",
    # Category-named Codex prompts deleted from the repo in #51.
    ".codex/prompts/ai-ml-experiment.md",
    ".codex/prompts/ai-ml-ml.md",
    ".codex/prompts/architecture-arch.md",
    ".codex/prompts/architecture-team-design.md",
    ".codex/prompts/architecture-workflow-spec.md",
    ".codex/prompts/business-biz.md",
    ".codex/prompts/cloud-cloud.md",
    ".codex/prompts/data-data.md",
    ".codex/prompts/devops-devops.md",
    ".codex/prompts/documentation-doc-sync.md",
    ".codex/prompts/documentation-docs.md",
    ".codex/prompts/frontend-frontend.md",
    ".codex/prompts/frontend-redesign.md",
    ".codex/prompts/languages-lang.md",
    ".codex/prompts/product-pm.md",
    ".codex/prompts/product-scope-review.md",
    ".codex/prompts/research-email-analysis.md",
    ".codex/prompts/research-paper-analysis.md",
    ".codex/prompts/research-research.md",
    ".codex/prompts/security-audit.md",
    ".codex/prompts/testing-debug.md",
    ".codex/prompts/testing-tdd.md",
    ".codex/prompts/workflow-batch-refactor.md",
    ".codex/prompts/workflow-brainstorm.md",
    ".codex/prompts/workflow-create-pr.md",
    ".codex/prompts/workflow-diff-review.md",
    ".codex/prompts/workflow-execute-plan.md",
    ".codex/prompts/workflow-pr-fix.md",
    ".codex/prompts/workflow-retro.md",
    ".codex/prompts/workflow-review-claudemd.md",
    ".codex/prompts/workflow-skill-audit.md",
    ".codex/prompts/workflow-team-investigate.md",
    ".codex/prompts/workflow-team-review.md",
    ".codex/prompts/workflow-write-plan.md",
]

# This generic filename can belong to the user. Retire only the README the repo shipped.
RETIRED_CODEX_PROMPTS_README_SHA256 = (
    "f4bc3a8324982c882acc8c7547b9cfa696008843e6d5debcb43d847f6b98887f"
)

AGENT_REMOVAL_GLOBS = [
    ".agents/skills/agent-*",
]

# Command entries per synced tree: one the repo no longer ships under the same glob is pruned.
AGENT_ORPHAN_GLOBS: list[tuple[str, str]] = [
    (".agents/skills", "cmd-j-*"),
    (".claude/commands", "j-*.md"),
    (".gemini/antigravity-cli/skills", "j-*"),
]


@dataclass
class FileSummary:
    """Destinations restored, deleted, or skipped during a file revert."""

    restored: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)


def sha256_file(path: Path) -> str:
    """Return the hex sha256 of a file's contents."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_revert_decision(action: str, recorded_sha: str, current_sha: str | None) -> str:
    """Decide how to revert one tracked file: ``restore``, ``delete``, or ``skip``.

    The guard: only act when the file still matches what setup produced. ``replaced`` restores the
    archived original, ``added`` deletes the file, ``removed`` restores a file setup deleted.
    """
    if action == "replaced":
        return "restore" if current_sha == recorded_sha else "skip"
    if action == "added":
        return "delete" if current_sha == recorded_sha else "skip"
    if action == "removed":
        return "restore" if current_sha is None else "skip"
    return "skip"


def _archive_dest(archive: Archive, dest: Path) -> Path:
    """Return the archive path mirroring an absolute destination path."""
    return archive.files_dir / str(dest).lstrip("/")


# Home-anchored reference and Antigravity skill prefixes the repo text uses. Sync writes the
# absolute home path into installed copies so no tool resolves a reference against the project and
# Antigravity's read_file receives absolute paths (ADR kb-reference-paths-never-resolve-against-the-project).
HOME_ANCHORS = (
    "~/.agents/references/",
    "~/.claude/references/",
    "~/.gemini/antigravity-cli/skills/",
)
EXPANDED_SUFFIXES = (".md", ".toml")


def _unsafe_home(home: Path) -> bool:
    """True when ``home`` holds a character that would break a TOML string or inject text."""
    return any(ch in str(home) for ch in ('"', "\\", "\n", "\r"))


def _refuse_unsafe_home(home: Path) -> bool:
    if _unsafe_home(home):
        _LOG.warning("not expanding reference anchors: unsafe home path %r", str(home))
        return True
    return False


def expand_home_anchors(text: str, home: Path) -> str:
    """Rewrite ``HOME_ANCHORS`` prefixes (references and Antigravity skills) under ``home``.

    A ``home`` containing a quote, backslash, or newline is not expanded into the text.
    """
    if _refuse_unsafe_home(home):
        return text
    for anchor in HOME_ANCHORS:
        text = text.replace(anchor, f"{home}/{anchor[2:]}")
    return text


def apply_file(src: Path, dest: Path, archive: Archive, *, home: Path | None = None) -> bool:
    """Copy ``src`` to ``dest``, archiving any replaced original and recording the change.

    With ``home`` set, ``.md`` and ``.toml`` files get their home-anchored reference prefixes
    expanded in one write of the bytes, and the recorded sha is that of the file written, so a
    guarded revert still matches. Returns whether any anchor was expanded.
    """
    if dest.exists():
        backup = _archive_dest(archive, dest)
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(dest, backup)
        action = "replaced"
    else:
        action = "added"
    dest.parent.mkdir(parents=True, exist_ok=True)
    data = src.read_bytes()
    expanded = False
    if home is not None and dest.suffix in EXPANDED_SUFFIXES and not _refuse_unsafe_home(home):
        original = data
        for anchor in HOME_ANCHORS:
            data = data.replace(anchor.encode(), f"{home}/{anchor[2:]}".encode())
        expanded = data != original
    dest.write_bytes(data)
    shutil.copystat(src, dest)
    archive.record_file(str(dest), action, sha256_file(dest))
    return expanded


def _retired_for(dest: Path) -> tuple[str, ...]:
    posix = dest.as_posix()
    for key, entries in RETIRED_PERMISSIONS.items():
        if posix.endswith("/" + key):
            return entries
    return ()


def _held_retired(dest: Path, retired: tuple[str, ...]) -> list[str]:
    """The retired allow entries ``dest`` holds now, as written there."""
    if not retired or not dest.is_file():
        return []
    try:
        held = json.loads(dest.read_text(encoding="utf-8"))["permissions"]["allow"]
    except (ValueError, KeyError, TypeError, OSError):
        return []
    if not isinstance(held, list):
        return []
    gone = {permission_key(entry) for entry in retired}
    return [entry for entry in held if permission_key(entry) in gone]


def apply_merged_file(src: Path, dest: Path, archive: Archive, format_type: str) -> str:
    """Merge ``src`` into ``dest``, archiving any replaced original and recording dest SHA-256.

    Args:
        src: Source configuration template path from the repository.
        dest: Target configuration path in the home directory.
        archive: Active run archive tracking modified files.
        format_type: Configuration format ('json' or 'toml').

    Returns:
        The action taken: 'replaced', 'added', or 'reset'.

    Raises:
        ValueError: If format_type is not 'json' or 'toml'.
    """
    if format_type not in ("json", "toml"):
        raise ValueError(f"Unsupported configuration format: {format_type}")

    repo_text = src.read_text(encoding="utf-8")
    dest.parent.mkdir(parents=True, exist_ok=True)
    retired = _retired_for(dest) if format_type == "json" else ()
    # Read before the write replaces the file; logged only once the write has landed.
    dropped = _held_retired(dest, retired)

    if dest.exists():
        try:
            target_text = dest.read_text(encoding="utf-8")
            if format_type == "json":
                merged_text = merge_json(
                    repo_text,
                    target_text,
                    retired,
                    retire_claude_prompt_hook=dest.parts[-2:] == (".claude", "settings.json"),
                )
            else:
                merged_text = merge_toml(
                    repo_text,
                    target_text,
                    migrate_codex=dest.parts[-2:] == (".codex", "config.toml"),
                )
            action = "replaced"
        except (ConfigMergeError, UnicodeDecodeError) as exc:
            if "Malformed source" in str(exc):
                raise
            _LOG.warning(
                "Failed to parse %s (%s); archiving corrupt file and resetting to repo defaults",
                dest,
                exc,
            )
            merged_text = repo_text
            action = "reset"

        backup = _archive_dest(archive, dest)
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(dest, backup)
    else:
        merged_text = repo_text
        action = "added"

    # Atomic write to temporary file with strict 0600 permissions
    tmp_dest = dest.parent / f".{dest.name}.tmp"
    if tmp_dest.exists() or tmp_dest.is_symlink():
        tmp_dest.unlink()
    try:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        mode = 0o600
        fd = os.open(tmp_dest, flags, mode)
        with open(fd, "w", encoding="utf-8") as handle:
            handle.write(merged_text)
        os.chmod(tmp_dest, 0o600)
        tmp_dest.replace(dest)
    except Exception:
        if tmp_dest.exists() or tmp_dest.is_symlink():
            tmp_dest.unlink()
        raise

    for entry in dropped:
        _LOG.info("retired %s from %s (add it to settings.local.json to keep it)", entry, dest)
    archive_action = "added" if action == "added" else "replaced"
    archive.record_file(str(dest), archive_action, sha256_file(dest))
    return action


def remove_file(dest: Path, archive: Archive) -> None:
    """Archive and delete ``dest`` if present; record it so uninstall can restore it."""
    if not dest.exists() and not dest.is_symlink():
        return
    backup = _archive_dest(archive, dest)
    backup.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(dest, backup)
    archive.record_file(str(dest), "removed", sha256_file(dest))
    dest.unlink()
    _LOG.debug("removed stale file %s", dest)


def remove_path(dest: Path, archive: Archive) -> None:
    """Archive and remove one file or directory tree without following directory symlinks."""
    if not dest.exists() and not dest.is_symlink():
        return
    if not dest.is_dir() or dest.is_symlink():
        remove_file(dest, archive)
        return

    children = sorted(dest.rglob("*"), key=lambda path: len(path.parts), reverse=True)
    for child in children:
        if child.is_file() or child.is_symlink():
            remove_file(child, archive)
        elif child.is_dir():
            child.rmdir()
    dest.rmdir()
    _LOG.debug("removed stale directory %s", dest)


def revert_files(archive: Archive, *, dry_run: bool = False) -> FileSummary:
    """Restore or delete tracked files whose contents setup still owns; skip user-edited ones."""
    summary = FileSummary()
    for record in archive.manifest.get("files", []):
        dest = Path(record["dest"])
        current = sha256_file(dest) if dest.exists() else None
        decision = file_revert_decision(record["action"], record["sha256"], current)
        if decision == "restore":
            if not dry_run:
                backup = _archive_dest(archive, dest)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(backup, dest)
            summary.restored.append(str(dest))
            _LOG.info("restore %s", dest)
        elif decision == "delete":
            if not dry_run:
                dest.unlink()
            summary.deleted.append(str(dest))
            _LOG.info("delete %s", dest)
        else:
            summary.skipped.append(str(dest))
            _LOG.warning("skip (user-modified) %s", dest)
    return summary


def _iter_pairs(src: Path, dest: Path) -> Iterator[tuple[Path, Path]]:
    """Yield (src_file, dest_file) pairs for a file or, recursively, a directory."""
    if src.is_dir():
        for child in sorted(src.rglob("*")):
            if child.is_file():
                yield child, dest / child.relative_to(src)
    elif src.exists():
        yield src, dest


def sync_dotfiles(repo: Path, home: Path, archive: Archive, *, dry_run: bool = False) -> None:
    """Sync the root dotfile allowlist from ``repo`` into ``home``."""
    _LOG.info("Syncing dotfiles to %s", home)
    for name in ROOT_DOTFILES:
        for src, dest in _iter_pairs(repo / name, home / name):
            if dry_run:
                _LOG.info("would sync %s", dest)
                continue
            apply_file(src, dest, archive)
            _LOG.debug("sync %s", dest)


def _behind_symlink(path: Path, target: Path) -> bool:
    """True when a parent directory of ``path`` under ``target`` is a symlink that leaves it."""
    parent = path.parent
    return parent.resolve() != target.resolve() / parent.relative_to(target)


def _agent_removal_paths(repo: Path, target: Path) -> Iterator[tuple[Path, str]]:
    """Yield ``(path, reason)`` for stale managed paths, including commands the repo dropped."""
    candidates: list[tuple[Path, str]] = [(target / r, "retired") for r in AGENT_REMOVALS]
    readme = target / ".codex/prompts/README.md"
    if not readme.is_symlink() and not _behind_symlink(readme, target) and readme.is_file():
        try:
            if sha256_file(readme) == RETIRED_CODEX_PROMPTS_README_SHA256:
                candidates.append((readme, "retired repository README"))
        except OSError as exc:
            _LOG.warning("could not inspect retired README %s: %s", readme, exc)
    for pattern in AGENT_REMOVAL_GLOBS:
        candidates.extend((match, "retired glob") for match in sorted(target.glob(pattern)))

    for root, pattern in AGENT_ORPHAN_GLOBS:
        shipped = {path.name for path in (repo / root).glob(pattern)}
        present = sorted((target / root).glob(pattern))
        if not shipped:
            if present:
                _LOG.warning("not pruning %s: the repo ships no %s there", root, pattern)
            continue
        for entry in present:
            if entry.name in shipped:
                continue
            if entry.is_symlink():
                _LOG.warning(
                    "keeping symlinked command %s: not shipped by the repo; "
                    "remove it by hand to stop this warning",
                    entry,
                )
                continue
            candidates.append((entry, "not shipped"))

    for path, reason in candidates:
        if path.is_symlink():
            _LOG.warning("not removing %s: keeping symlinked entry", path)
            continue
        if _behind_symlink(path, target):
            _LOG.warning("not removing %s: a parent directory is a symlink out of %s", path, target)
            continue
        yield path, reason


def sync_agents(repo: Path, target: Path, archive: Archive, *, dry_run: bool = False) -> None:
    """Sync agent configs (Claude, Codex, Gemini, shared .agents) into ``target``."""
    _LOG.info("Syncing agent configuration to %s", target)
    synced = 0
    merged = 0
    would_sync = 0
    would_merge = 0
    retired_count = 0

    for src_rel, dest_rel in AGENT_SYNC:
        for src_file, dest_file in _iter_pairs(repo / src_rel, target / dest_rel):
            rel_str = str(dest_file.relative_to(target))
            if rel_str in CONFIG_MERGE_POLICIES:
                fmt = CONFIG_MERGE_POLICIES[rel_str]
                if dry_run:
                    if dest_file.exists():
                        _LOG.info("would merge %s", dest_file)
                        would_merge += 1
                        if fmt == "json":
                            for entry in _held_retired(dest_file, _retired_for(dest_file)):
                                _LOG.info("would retire %s from %s", entry, dest_file)
                                retired_count += 1
                    else:
                        _LOG.info("would sync %s", dest_file)
                        would_sync += 1
                    continue
                if fmt == "json":
                    retired_count += len(_held_retired(dest_file, _retired_for(dest_file)))
                action = apply_merged_file(src_file, dest_file, archive, format_type=fmt)
                if action == "added":
                    _LOG.info("added %s", dest_file)
                    synced += 1
                elif action == "reset":
                    _LOG.warning("reset %s to repository defaults", dest_file)
                    merged += 1
                else:
                    _LOG.info("merged %s", dest_file)
                    merged += 1
            else:
                if dry_run:
                    _LOG.info("would sync %s", dest_file)
                    would_sync += 1
                    continue
                if apply_file(src_file, dest_file, archive, home=target):
                    _LOG.debug("sync %s (home anchors expanded)", dest_file)
                else:
                    _LOG.debug("sync %s", dest_file)
                synced += 1

    # A removal deletes a file out of the user's home directory, so it is reported at INFO like
    # the dry-run branch rather than at DEBUG inside `remove_path`. Without this the preview was
    # louder than the real run: `--dry-run` listed every path while the live run said nothing, and
    # the only record that anything went was the archive manifest.
    removed = 0
    for removal, reason in _agent_removal_paths(repo, target):
        if not removal.exists() and not removal.is_symlink():
            continue
        if dry_run:
            removed += 1
            _LOG.info("would remove %s (%s)", removal, reason)
            continue
        try:
            remove_path(removal, archive)
        except OSError as exc:
            _LOG.warning("could not remove %s: %s", removal, exc)
            continue
        removed += 1
        _LOG.info("removed stale %s (%s)", removal, reason)

    if dry_run:
        _LOG.info(
            "Would sync %d agent config files to %s (%d would merge, %d would sync, %d would remove, %d would retire)",
            would_sync + would_merge,
            target,
            would_merge,
            would_sync,
            removed,
            retired_count,
        )
        return

    _LOG.info(
        "Synced %d agent config files to %s (%d merged, %d synced, %d removed, %d retired)",
        synced + merged,
        target,
        merged,
        synced,
        removed,
        retired_count,
    )

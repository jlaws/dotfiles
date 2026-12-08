"""Tests for macos_setup.brew."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from macos_setup.brew import brew_writable, install_packages, install_user_tooling
from macos_setup.shell import CompletedResult
from tests.fakes import FakeRunner


def _brew_ok(argv):
    if argv == ["brew", "--version"]:
        return CompletedResult(0, "Homebrew 4.0.0", "")
    if argv == ["brew", "--prefix"]:
        return CompletedResult(0, "/opt/homebrew\n", "")
    if argv == ["brew", "--repository"]:
        return CompletedResult(0, "/opt/homebrew\n", "")
    return CompletedResult(0, "", "")


def _brew_readonly(argv):
    """Homebrew installed by an admin; the current (standard) user cannot write to it."""
    if argv == ["test", "-w", "/opt/homebrew"]:
        return CompletedResult(1, "", "")
    return _brew_ok(argv)


class InstallPackagesTests(unittest.TestCase):
    def test_missing_brew_skips_with_warning(self):
        runner = FakeRunner(lambda argv: CompletedResult(1, "", "not found"))
        with self.assertLogs("macos_setup.brew", level="WARNING"):
            self.assertFalse(install_packages(runner))
        self.assertFalse(any(argv[:2] == ["brew", "install"] for argv in runner.argv_list()))

    def test_unwritable_brew_skips_with_warning(self):
        """A standard (non-admin) user can run `brew --version` but not `brew install`."""
        runner = FakeRunner(_brew_readonly)
        with self.assertLogs("macos_setup.brew", level="WARNING") as cm:
            self.assertFalse(install_packages(runner))
        self.assertTrue(any("admin" in line for line in cm.output))
        argvs = runner.argv_list()
        self.assertFalse(
            any(argv[:2] in (["brew", "install"], ["brew", "update"]) for argv in argvs)
        )
        self.assertNotIn(
            ["npm", "install", "-g", "typescript-language-server", "typescript"], argvs
        )

    def test_brew_writable_true_for_admin(self):
        self.assertTrue(brew_writable(FakeRunner(_brew_ok)))

    def test_install_packages_never_uses_sudo(self):
        runner = FakeRunner(_brew_ok)
        install_packages(runner)
        self.assertFalse(any(call["sudo"] for call in runner.calls))

    def test_runs_update_install_and_cleanup_in_order(self):
        runner = FakeRunner(_brew_ok)
        install_packages(runner)

        argvs = runner.argv_list()
        self.assertIn(["brew", "update"], argvs)
        self.assertIn(["brew", "install", "coreutils"], argvs)
        self.assertIn(["brew", "cleanup"], argvs)
        self.assertLess(
            argvs.index(["brew", "update"]), argvs.index(["brew", "install", "coreutils"])
        )
        self.assertLess(
            argvs.index(["brew", "install", "coreutils"]), argvs.index(["brew", "cleanup"])
        )

    def test_installs_fetch_tool_clis(self):
        """The always-loaded configs name a fetch-tool ladder -- WebFetch, then the agent-browser
        CLI for JS-rendered or auth-walled pages, then `pdftotext` for PDFs. Setup has to install
        the two that are not built in, or the guidance points at missing binaries.

        `agent-browser` needs a second step: the brew formula ships the CLI, and
        `agent-browser install` downloads the Chrome binary it drives ("Download Chrome (first
        time)" in its own help). Commit f15fcf5 dropped both, leaving the guidance dangling on a
        fresh Mac; this pins them back.
        """
        runner = FakeRunner(_brew_ok)
        install_packages(runner)

        argvs = runner.argv_list()
        self.assertIn(["brew", "install", "poppler"], argvs)
        self.assertIn(["brew", "install", "agent-browser"], argvs)
        self.assertIn(["agent-browser", "install"], argvs)
        self.assertLess(
            argvs.index(["brew", "install", "agent-browser"]),
            argvs.index(["agent-browser", "install"]),
        )

    def test_installs_jq_for_json_tooling(self):
        runner = FakeRunner(_brew_ok)
        install_packages(runner)

        self.assertIn(["brew", "install", "jq"], runner.argv_list())

    def test_installs_mole_for_mac_maintenance(self):
        """`mole` covers app uninstall and disk analysis, which the .extra aliases do not."""
        runner = FakeRunner(_brew_ok)
        install_packages(runner)

        self.assertIn(["brew", "install", "mole"], runner.argv_list())

    def test_installs_search_tools(self):
        runner = FakeRunner(_brew_ok)
        install_packages(runner)

        argvs = runner.argv_list()
        self.assertIn(["brew", "install", "fd"], argvs)

    def test_installs_uv(self):
        runner = FakeRunner(_brew_ok)
        install_packages(runner)

        self.assertIn(["brew", "install", "uv"], runner.argv_list())

    def test_installs_security_scanners_from_core(self):
        """The scanners /j-security runs. Installed by core formula name; a tap is never added."""
        runner = FakeRunner(_brew_ok)
        install_packages(runner)

        argvs = runner.argv_list()
        self.assertIn(["brew", "install", "trivy"], argvs)
        self.assertIn(["brew", "install", "semgrep"], argvs)
        self.assertIn(["brew", "install", "trufflehog"], argvs)
        self.assertFalse(any(argv[:2] == ["brew", "tap"] for argv in argvs))

    def test_installs_go_and_language_servers(self):
        """The servers the Claude LSP plugins launch, and the Go toolchain gopls needs."""
        runner = FakeRunner(_brew_ok)
        install_packages(runner)

        argvs = runner.argv_list()
        for name in ("pyright", "go", "gopls", "lua-language-server"):
            self.assertIn(["brew", "install", name], argvs)

    def test_a_failed_chrome_download_does_not_abort_the_rest_of_the_install(self):
        """`agent-browser install` is the one bootstrap step that pulls a large binary over the
        network, and it runs ahead of npm and `brew cleanup`. A flaky download must
        not take the npm language servers or `brew cleanup` with it, so it passes check=False.
        """

        def handler(argv):
            if argv == ["agent-browser", "install"]:
                return CompletedResult(1, "", "network unreachable")
            return None

        runner = FakeRunner(lambda argv: handler(argv) or _brew_ok(argv))
        install_packages(runner, dry_run=False)

        argvs = runner.argv_list()
        self.assertIn(["agent-browser", "install"], argvs)
        # Everything sequenced after it still ran.
        self.assertIn(["npm", "install", "-g", "typescript-language-server", "typescript"], argvs)
        self.assertIn(["brew", "cleanup"], argvs)

    def test_rust_never_comes_from_homebrew_and_lean_is_not_installed(self):
        """All Rust tooling comes through rustup. Lean stays the user's."""
        runner = FakeRunner(_brew_ok)
        home = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, home, True)
        install_user_tooling(runner, home=home)
        install_packages(runner)

        argvs = runner.argv_list()
        for name in ("rustup", "rust", "rust-analyzer"):
            self.assertNotIn(["brew", "install", name], argvs)
        words = {word for argv in argvs for arg in argv for word in arg.split()}
        self.assertNotIn("elan", words)
        self.assertNotIn("elan-init", words)
        self.assertFalse([arg for argv in argvs for arg in argv if "elan-init.sh" in arg])

    def test_does_not_install_ai_agent_clis(self) -> None:
        """Claude Code, Codex, and Antigravity CLIs are installed by the user, not by setup."""
        runner = FakeRunner(_brew_ok)
        install_packages(runner)

        commands = [" ".join(argv) for argv in runner.argv_list()]
        for name in ("claude.ai/install", "codex", "antigravity"):
            self.assertFalse(any(name in command for command in commands), name)

    def test_install_logs_info_per_package(self):
        runner = FakeRunner(_brew_ok)
        with self.assertLogs("macos_setup.brew", level="INFO") as cm:
            install_packages(runner)
        self.assertTrue(any("coreutils" in line for line in cm.output))

    def test_dry_run_installs_nothing(self):
        runner = FakeRunner(_brew_ok)
        install_packages(runner, dry_run=True)

        self.assertNotIn(["brew", "install", "coreutils"], runner.argv_list())


def _no_rustup(argv):
    if argv == ["rustup", "--version"]:
        return CompletedResult(127, "", "[Errno 2] No such file or directory: 'rustup'")
    return None


class InstallUserToolingTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.home, True)

    def _cargo_rustup(self) -> str:
        path = self.home / ".cargo" / "bin" / "rustup"
        path.parent.mkdir(parents=True)
        path.write_text("")
        return str(path)

    def test_uses_cargo_bin_rustup_when_it_is_not_on_path(self):
        rustup = self._cargo_rustup()
        runner = FakeRunner(_no_rustup)
        install_user_tooling(runner, home=self.home)

        argvs = runner.argv_list()
        self.assertIn([rustup, "--version"], argvs)
        self.assertIn([rustup, "component", "add", "rust-analyzer"], argvs)
        self.assertFalse(any(argv[:2] == ["bash", "-c"] for argv in argvs))

    def test_path_rustup_wins_over_cargo_bin(self):
        self._cargo_rustup()
        runner = FakeRunner()
        install_user_tooling(runner, home=self.home)

        self.assertEqual(
            runner.argv_list(),
            [["rustup", "--version"], ["rustup", "component", "add", "rust-analyzer"]],
        )

    def test_installs_rustup_with_its_own_installer_when_missing(self):
        runner = FakeRunner(_no_rustup)
        install_user_tooling(runner, home=self.home)

        argvs = runner.argv_list()
        installers = [argv for argv in argvs if argv[:2] == ["bash", "-c"]]
        self.assertEqual(len(installers), 1)
        self.assertEqual(len(installers[0]), 3)
        script = installers[0][2]
        self.assertTrue(script.startswith("set -o pipefail;"), script)
        self.assertIn("https://sh.rustup.rs", script)
        self.assertIn("| sh -s -- -y --no-modify-path --component rust-analyzer", script)
        self.assertFalse(any(argv[:2] == ["rustup", "component"] for argv in argvs))

    def test_adds_rust_analyzer_when_rustup_is_present(self):
        runner = FakeRunner()
        install_user_tooling(runner, home=self.home)

        argvs = runner.argv_list()
        self.assertIn(["rustup", "component", "add", "rust-analyzer"], argvs)
        self.assertFalse([arg for argv in argvs for arg in argv if "sh.rustup.rs" in arg])

    def test_a_failed_rust_install_warns_and_does_not_raise(self):
        def handler(argv):
            if argv[:2] == ["bash", "-c"]:
                return CompletedResult(1, "", "curl: (6) Could not resolve host")
            return _no_rustup(argv)

        runner = FakeRunner(handler)
        with self.assertLogs("macos_setup.brew", level="WARNING") as cm:
            install_user_tooling(runner, home=self.home)

        self.assertEqual(len(cm.output), 1)
        self.assertIn(
            "rustup installer failed (exit 1); rerun ./setup.sh -b or run the installer "
            "from https://rustup.rs",
            cm.output[0],
        )
        self.assertNotIn("curl", cm.output[0])

    def test_a_failed_component_add_warns_with_the_step(self):
        def handler(argv):
            if argv[1:3] == ["component", "add"]:
                return CompletedResult(1, "", "error: no default toolchain configured")
            return None

        runner = FakeRunner(handler)
        with self.assertLogs("macos_setup.brew", level="WARNING") as cm:
            install_user_tooling(runner, home=self.home)

        self.assertEqual(len(cm.output), 1)
        self.assertIn("rustup component add rust-analyzer failed (exit 1)", cm.output[0])

    def test_logs_which_rustup_branch_it_took(self):
        rustup = self._cargo_rustup()
        cases = (
            (FakeRunner(), "rustup found at rustup"),
            (FakeRunner(_no_rustup), f"rustup found at {rustup}"),
        )
        for runner, message in cases:
            with self.subTest(message=message):
                with self.assertLogs("macos_setup.brew", level="INFO") as cm:
                    install_user_tooling(runner, home=self.home)
                self.assertTrue(any(message in line for line in cm.output), cm.output)

    def test_logs_when_rustup_is_not_found(self):
        with self.assertLogs("macos_setup.brew", level="INFO") as cm:
            install_user_tooling(FakeRunner(_no_rustup), home=self.home, dry_run=True)
        self.assertTrue(any("rustup not found" in line for line in cm.output), cm.output)

    def test_dry_run_installs_no_rust(self):
        runner = FakeRunner(_no_rustup)
        with self.assertLogs("macos_setup.brew", level="INFO") as cm:
            install_user_tooling(runner, home=self.home, dry_run=True)

        self.assertEqual(runner.argv_list(), [["rustup", "--version"]])
        self.assertTrue(
            any("would run: bash -c set -o pipefail;" in line for line in cm.output), cm.output
        )

    def test_dry_run_logs_the_component_add_when_rustup_is_present(self):
        runner = FakeRunner()
        with self.assertLogs("macos_setup.brew", level="INFO") as cm:
            install_user_tooling(runner, home=self.home, dry_run=True)

        self.assertEqual(runner.argv_list(), [["rustup", "--version"]])
        self.assertTrue(
            any("would run: rustup component add rust-analyzer" in line for line in cm.output),
            cm.output,
        )


if __name__ == "__main__":
    unittest.main()

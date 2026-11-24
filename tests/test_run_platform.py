"""Preflight for the platform launcher.

The two failures that actually happen — no completed study, and no npm
install — both surface as a blank page several seconds after start, with
nothing useful on screen. Preflight turns them into a named problem and a
command to run, so these tests check the message is actionable, not just that
a boolean flipped.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from run_platform import Problem, preflight  # noqa: E402


def _tree(root: Path, *, study: bool = True, modules: bool = True, build: bool = False) -> Path:
    if study:
        (root / "out_real").mkdir(parents=True, exist_ok=True)
        (root / "out_real" / "merged.csv").write_text("composite\n", encoding="utf-8")
    if modules:
        (root / "web" / "node_modules").mkdir(parents=True, exist_ok=True)
    if build:
        (root / "web" / ".next").mkdir(parents=True, exist_ok=True)
    (root / "web").mkdir(parents=True, exist_ok=True)
    return root


def _texts(problems: list[Problem]) -> str:
    return " ".join(p.what + " " + p.fix for p in problems)


class TestPreflight:
    def test_a_complete_tree_has_nothing_to_report(self, tmp_path):
        assert preflight(_tree(tmp_path)) == []

    def test_a_missing_study_is_named_with_the_command_that_fixes_it(self, tmp_path):
        problems = preflight(_tree(tmp_path, study=False))
        assert len(problems) == 1
        assert "503" in problems[0].what
        assert "run_transcript_study" in problems[0].fix

    def test_a_missing_install_is_named_with_the_command_that_fixes_it(self, tmp_path):
        problems = preflight(_tree(tmp_path, modules=False))
        assert any("node_modules" in p.what for p in problems)
        assert any("npm install" in p.fix for p in problems)

    def test_both_failures_are_reported_together(self, tmp_path):
        """One run should list everything wrong, not stop at the first thing."""
        problems = preflight(_tree(tmp_path, study=False, modules=False))
        assert len(problems) >= 2
        assert "run_transcript_study" in _texts(problems)
        assert "npm install" in _texts(problems)

    def test_prod_additionally_requires_a_build(self, tmp_path):
        root = _tree(tmp_path, build=False)
        assert preflight(root, prod=False) == []
        problems = preflight(root, prod=True)
        assert any(".next" in p.what for p in problems)
        assert any("npm run build" in p.fix for p in problems)

    def test_prod_is_satisfied_once_a_build_exists(self, tmp_path):
        assert preflight(_tree(tmp_path, build=True), prod=True) == []

    def test_every_problem_offers_a_fix(self, tmp_path):
        """A problem with no remedy is a dead end, not a diagnostic."""
        for problems in (
            preflight(_tree(tmp_path / "a", study=False, modules=False)),
            preflight(_tree(tmp_path / "b", build=False), prod=True),
        ):
            assert problems
            for p in problems:
                assert p.what and p.fix
                assert p.line().strip().startswith("-")


class TestLauncherShape:
    def test_the_real_project_passes_preflight(self):
        """The repo as checked out should be startable without --prod."""
        root = Path(__file__).resolve().parent.parent
        if not (root / "web" / "node_modules").exists():
            pytest.skip("web dependencies not installed in this checkout")
        assert preflight(root) == []


class TestNpmCommand:
    """On Windows npm is npm.cmd, a batch file, and CreateProcess cannot run
    one — a bare ["npm", ...] raises FileNotFoundError. This cost a failed
    launch, so the platform difference gets a test."""

    def test_windows_routes_through_cmd(self):
        from run_platform import npm_command

        argv = npm_command("dev", 3000, windows=True)
        assert argv[:2] == ["cmd", "/c"]
        assert "npm" in argv

    def test_posix_calls_npm_directly(self):
        from run_platform import npm_command

        assert npm_command("dev", 3000, windows=False)[0] == "npm"

    def test_the_port_reaches_npm_after_the_separator(self):
        """Without the bare -- npm swallows --port instead of forwarding it."""
        from run_platform import npm_command

        argv = npm_command("start", 3010, windows=False)
        assert argv[argv.index("--") + 1 :] == ["--port", "3010"]

    def test_the_script_name_is_passed_through(self):
        from run_platform import npm_command

        assert "start" in npm_command("start", 3000, windows=False)
        assert "dev" in npm_command("dev", 3000, windows=False)

    def test_arguments_stay_a_list_so_a_spaced_path_cannot_resplit(self):
        from run_platform import npm_command

        assert all(isinstance(a, str) for a in npm_command("dev", 3000, windows=True))

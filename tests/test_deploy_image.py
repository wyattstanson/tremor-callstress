"""The deploy image installs the `public` extra and nothing else.

The first live deploy ran `pip install ".[public]"`, which reads as "the
public set" and means "the project's base dependencies plus the public set".
torch, transformers, faster-whisper and librosa all went in, /api/health took
22 seconds to import them, and a 512 MB instance was carrying gigabytes it
could never use. Every test in test_lean_runtime.py passed throughout,
because they model the image's site-packages from the `public` list and the
Dockerfile was not installing from that list.

These tests check the Dockerfile itself, and the script it relies on.
"""
from __future__ import annotations

import re
import shlex
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import public_requirements  # noqa: E402

DOCKERFILE = ROOT / "Dockerfile"
SCRIPT = ROOT / "scripts" / "public_requirements.py"

#: Never in the hosted image. See the `public` extra in pyproject.toml.
HEAVY = {"torch", "transformers", "faster-whisper", "librosa", "soundfile"}


def requirement_name(req: str) -> str:
    return re.split(r"[\s<>=!~;\[]", req, maxsplit=1)[0].lower().replace("_", "-")


def run_instructions() -> list[str]:
    """Each RUN instruction, with its line continuations joined."""
    joined = re.sub(r"\\\n", " ", DOCKERFILE.read_text(encoding="utf-8"))
    return [line.strip()[4:] for line in joined.splitlines() if line.strip().startswith("RUN ")]


def pip_installs() -> list[list[str]]:
    """The arguments of every `pip install` the image runs."""
    found = []
    for run in run_instructions():
        for command in re.split(r"&&|;", run):
            words = shlex.split(command)
            if words[:2] == ["pip", "install"]:
                found.append(words[2:])
    return found


class TestTheScript:
    def test_it_prints_exactly_the_public_extra(self):
        expected = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"][
            "optional-dependencies"
        ]["public"]
        out = subprocess.run(
            [sys.executable, str(SCRIPT)], capture_output=True, text=True, check=True
        ).stdout
        assert out.splitlines() == expected

    def test_the_list_is_pip_readable(self):
        """One requirement per line, no comments or blanks pip could misread."""
        for line in public_requirements.public_requirements():
            assert line and not line.startswith("#") and "\n" not in line

    def test_none_of_the_heavy_libraries_is_in_it(self):
        names = {requirement_name(r) for r in public_requirements.public_requirements()}
        assert not names & HEAVY

    def test_a_missing_extra_fails_loudly(self, tmp_path):
        """An empty requirements file would build an image that dies at boot,
        a long way from the cause."""
        pyproject = tmp_path / "pyproject.toml"
        pyproject.write_text('[project]\nname = "x"\n', encoding="utf-8")
        with pytest.raises(SystemExit, match="no `public` extra"):
            public_requirements.public_requirements(pyproject)

    def test_an_empty_extra_fails_loudly(self, tmp_path):
        pyproject = tmp_path / "pyproject.toml"
        pyproject.write_text(
            '[project]\nname = "x"\n[project.optional-dependencies]\npublic = []\n',
            encoding="utf-8",
        )
        with pytest.raises(SystemExit):
            public_requirements.public_requirements(pyproject)


class TestTheDockerfile:
    def test_the_parser_finds_the_installs(self):
        """Otherwise every check below passes against an empty list."""
        assert len(pip_installs()) >= 2

    def test_it_never_installs_the_project(self):
        """`pip install .` or `.[anything]` pulls in the base dependencies."""
        for args in pip_installs():
            for arg in args:
                assert not (arg == "." or arg.startswith(".[") or arg.startswith("./")), (
                    f"pip install {' '.join(args)} installs the project and its base dependencies"
                )
                assert arg not in ("-e", "--editable"), "an editable install is the same mistake"

    def test_it_installs_only_pip_itself_and_the_generated_list(self):
        allowed = {("--no-cache-dir", "--upgrade", "pip")}
        for args in pip_installs():
            if tuple(args) in allowed:
                continue
            assert "-r" in args, f"unexpected install: pip install {' '.join(args)}"
            listed = args[args.index("-r") + 1]
            assert any(
                "public_requirements.py" in run and listed in run for run in run_instructions()
            ), f"{listed} is not the file public_requirements.py writes"

    def test_the_script_is_copied_before_it_runs(self):
        text = DOCKERFILE.read_text(encoding="utf-8")
        copied = text.index("COPY scripts/public_requirements.py")
        ran = text.index("python scripts/public_requirements.py")
        assert copied < ran
        assert text.index("COPY pyproject.toml") < ran

    def test_the_source_is_importable_without_being_installed(self):
        assert re.search(r"^ENV PYTHONPATH=/app$", DOCKERFILE.read_text("utf-8"), re.M)

    def test_the_web_stage_runs_no_install_scripts(self):
        """transformers.js pulls in onnxruntime-node, whose postinstall can
        download binaries; the static export needs no install script at all."""
        installs = [run for run in run_instructions() if run.startswith("npm ci")]
        assert installs, "the web stage should install with npm ci"
        for run in installs:
            assert "--ignore-scripts" in shlex.split(run), f"RUN {run} runs package install scripts"

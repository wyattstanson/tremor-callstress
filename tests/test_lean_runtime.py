"""The deploy image leaves four big dependencies out. This is why it can.

torch, transformers, faster-whisper and librosa are together most of a
three-gigabyte image, and the hosted read-only build reaches none of them:
transcription is refused at the edge, and the study that needed FinBERT
already ran, shipping its results as CSVs. The `public` extra in
pyproject.toml installs the rest.

That only holds while every one of those imports stays inside the function
that uses it. One `import librosa` moved to the top of a module would make
the container fail at boot with ModuleNotFoundError, and the failure would
be a deploy, not a test.

Each check runs in a subprocess. Two earlier attempts in-process were both
wrong, and the way they were wrong is the reason for the cost:

  patching builtins.__import__ blocked nothing, because
  importlib.import_module goes through the import system directly and never
  consults that hook, so every test under it passed by importing the real
  library;

  installing a meta-path finder did block imports, but deleting and
  re-importing callstress.connectors left a second copy of it in the
  interpreter, and three tests in test_market_candles.py that patch
  build_connectors started failing whenever this file ran first.

A subprocess cannot do either. It is also a more faithful model of the
container: a fresh interpreter in which those modules genuinely are not
installed.
"""
from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

#: Not installed in the deploy image. See the `public` extra.
ABSENT_IN_DEPLOY = ("torch", "transformers", "faster_whisper", "librosa", "soundfile")

#: Installed into the child before anything else, so the modules above are
#: unimportable however they are reached.
BLOCKER = f"""
import sys, importlib.abc

ABSENT = {ABSENT_IN_DEPLOY!r}


class Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in ABSENT:
            raise ModuleNotFoundError(f"No module named {{fullname!r}}")
        return None


sys.meta_path.insert(0, Blocker())
"""


def run_without_models(body: str) -> subprocess.CompletedProcess[str]:
    """Run `body` in a child where the deploy image's absent modules are."""
    return subprocess.run(
        [sys.executable, "-c", BLOCKER + textwrap.dedent(body)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=180,
    )


def ok(body: str) -> str:
    result = run_without_models(body)
    assert result.returncode == 0, f"child failed:\n{result.stdout}\n{result.stderr}"
    return result.stdout.strip()


class TestTheGuardIsReal:
    """First, because every test below is worthless if this one is."""

    @pytest.mark.parametrize("name", ABSENT_IN_DEPLOY)
    def test_the_blocked_modules_cannot_be_imported(self, name):
        out = ok(
            f"""
            import importlib
            try:
                importlib.import_module({name!r})
            except ModuleNotFoundError:
                print("blocked")
            else:
                print("LEAKED")
            """
        )
        assert out == "blocked"

    def test_something_unblocked_still_imports(self):
        """Otherwise the finder could be refusing everything and the checks
        below would be measuring a broken interpreter."""
        assert ok("import pandas; print(pandas.__name__)") == "pandas"


class TestTheServiceImportsWithoutTheModels:
    @pytest.mark.parametrize(
        "module",
        [
            "callstress.config",
            "callstress.connectors",
            "platform_api.public",
            "platform_api.live",
            "platform_api.service",
            "platform_api.api",
        ],
    )
    def test_each_module_imports(self, module):
        assert ok(f"import importlib; importlib.import_module({module!r}); print('ok')") == "ok"

    def test_the_connector_bundle_can_still_be_built(self):
        """build_connectors constructs all five. Construction must not load
        a model; only use does."""
        assert (
            ok(
                """
                from callstress.config import Settings
                from callstress.connectors import build_connectors
                b = build_connectors(Settings())
                print("built" if b.market and b.asr and b.acoustic else "incomplete")
                """
            )
            == "built"
        )

    def test_the_market_connector_works(self):
        """It is the one the hosted build actually calls, and it depends on
        none of the four."""
        assert (
            ok(
                """
                from callstress.connectors.market import YFinanceMarketData
                print("ok" if YFinanceMarketData().health_check().ok else "down")
                """
            )
            == "ok"
        )

    def test_the_absent_models_report_themselves_absent(self):
        """The Stack view shows this. A probe that raised instead of
        reporting would take the whole health route down with it."""
        out = ok(
            """
            from callstress.config import Settings
            from callstress.connectors import build_connectors
            b = build_connectors(Settings())
            for c in (b.asr, b.acoustic, b.text):
                s = c.health_check()
                print(f"{s.name}|{s.ok}|{bool(s.detail)}")
            """
        )
        for line in out.splitlines():
            name, is_ok, has_detail = line.split("|")
            assert is_ok == "False", f"{name} claims to work without its library"
            assert has_detail == "True", f"{name} gives no reason"


class TestTheHostedRoutesAnswer:
    def test_the_read_only_api_serves_without_the_models(self):
        out = ok(
            """
            from fastapi.testclient import TestClient
            from platform_api import api

            client = TestClient(api.app)
            for path in ("/api/mode", "/api/health"):
                print(f"{path}|{client.get(path).status_code}")
            """
        )
        for line in out.splitlines():
            path, code = line.split("|")
            # A health probe must report what is missing, never raise.
            assert code == "200", f"{path} returned {code} without the models installed"

    def test_the_public_build_refuses_transcription_without_the_models(self):
        """The refusal must come from the mode, not from an ImportError
        that happens to look like one."""
        out = ok(
            """
            import os
            os.environ["TREMOR_PUBLIC"] = "1"
            from fastapi.testclient import TestClient
            from platform_api import api

            r = TestClient(api.app).post("/api/transcribe")
            print(f'{r.status_code}|{"disabled" in r.json().get("detail", "")}')
            """
        )
        assert out == "403|True"


# --------------------------------------------------------------------------- #
# exact simulation of the image's site-packages
#
# The blocklist above names five libraries and lets everything else through,
# so it could not see the bug it most needed to: the `public` extra left out
# python-multipart, FastAPI refuses to register an upload route without it,
# and the container would have died at boot with RuntimeError. Every test
# above passed, because the development venv has python-multipart installed.
#
# This allowlist is the inverse. It walks the `public` extra's requirements
# through installed package metadata to their full dependency closure, then
# blocks every third-party import outside it. What is left importable is
# what the Dockerfile puts there: it installs exactly that list, via
# scripts/public_requirements.py, and runs the project from source.
# test_deploy_image.py checks that the Dockerfile really does.
# --------------------------------------------------------------------------- #
ALLOWLIST = r'''
import importlib.abc, importlib.metadata as md, re, sys, tomllib
from pathlib import Path

from packaging.requirements import Requirement

def norm(name):
    return re.sub(r"[-_.]+", "-", name).lower()

extra = tomllib.loads(Path("pyproject.toml").read_text("utf-8"))["project"]["optional-dependencies"]["public"]
want, stack = set(), list(extra)
while stack:
    req = Requirement(stack.pop())
    if req.marker is not None and not req.marker.evaluate({"extra": ""}):
        continue
    name = norm(req.name)
    if name in want:
        continue
    try:
        dist = md.distribution(req.name)
    except md.PackageNotFoundError:
        continue
    want.add(name)
    stack.extend(dist.requires or [])

owners = md.packages_distributions()
allowed = {mod for mod, dists in owners.items() if any(norm(d) in want for d in dists)}
allowed |= {"callstress", "platform_api"}          # the project itself, from source
third_party = set(owners)

class OnlyTheImage(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        top = fullname.split(".")[0]
        if top in third_party and top not in allowed:
            raise ModuleNotFoundError(f"No module named {top!r} (not in the public extra)")
        return None

sys.meta_path.insert(0, OnlyTheImage())
'''


def run_as_image(body: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", ALLOWLIST + textwrap.dedent(body)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=180,
    )


class TestOnlyThePublicExtra:
    def test_the_allowlist_blocks_something_it_should(self):
        """A guard that blocks nothing passes every test below by default.
        torch is installed here and is not in the public extra."""
        r = run_as_image(
            """
            try:
                import torch
                print("LEAKED")
            except ModuleNotFoundError:
                print("blocked")
            """
        )
        assert r.returncode == 0, r.stderr
        assert r.stdout.strip() == "blocked"

    def test_the_api_boots_on_exactly_the_image_dependencies(self):
        r = run_as_image("import platform_api.api; print('booted')")
        assert r.returncode == 0, f"the image would not boot:\n{r.stderr[-1500:]}"
        assert r.stdout.strip().endswith("booted")

    def test_the_public_build_serves_and_refuses_on_those_dependencies(self):
        """Served by real uvicorn, probed over real HTTP, as the container does.

        Not TestClient: it needs httpx, which is test tooling and not in the
        image, so allowing it here would weaken the one property this class
        exists to check.
        """
        r = run_as_image(
            """
            import os, socket, threading, time, urllib.error, urllib.request
            os.environ["TREMOR_PUBLIC"] = "1"
            import uvicorn
            from platform_api import api

            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
            server = uvicorn.Server(uvicorn.Config(api.app, host="127.0.0.1", port=port, log_level="error"))
            threading.Thread(target=server.run, daemon=True).start()
            for _ in range(200):
                if server.started:
                    break
                time.sleep(0.05)

            def code(path, method="GET"):
                req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method=method)
                try:
                    with urllib.request.urlopen(req, timeout=20) as resp:
                        return resp.status
                except urllib.error.HTTPError as err:
                    return err.code

            print(code("/api/mode"), code("/api/health"), code("/api/transcribe", "POST"))
            server.should_exit = True
            """
        )
        assert r.returncode == 0, r.stderr[-1500:]
        assert r.stdout.strip().split() == ["200", "200", "403"]

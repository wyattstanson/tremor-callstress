"""Start the Tremor platform: the API and the web app, one command.

    python scripts/run_platform.py            # Next dev server, hot reload
    python scripts/run_platform.py --prod     # built app, no HMR websocket

Why --prod exists: some embedded browsers block the dev server's hot-reload
websocket, and Next then never finishes hydrating, so the page sits on its
loading state forever with nothing in the console but socket retries. Serving
a production build sidesteps it. Use the default for real development.

Preflight runs before anything starts, because the two failures that actually
happen - no completed study, and no npm install - both surface as a blank page
several seconds later rather than as an error.
"""
from __future__ import annotations

import argparse
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
API_PORT_DEFAULT = 8000
WEB_PORT_DEFAULT = 3000


@dataclass(frozen=True, slots=True)
class Problem:
    """One reason the platform will not come up, and how to fix it."""

    what: str
    fix: str

    def line(self) -> str:
        return f"  - {self.what}\n      fix: {self.fix}"


def preflight(root: Path = ROOT, *, prod: bool = False) -> list[Problem]:
    """Everything that would otherwise fail as a blank page.

    Pure and path-driven so it can be tested without starting a server.
    """
    problems: list[Problem] = []
    web = root / "web"

    if not (root / "out_real" / "merged.csv").exists():
        problems.append(
            Problem(
                "no completed study in out_real/, so /api/panel returns 503",
                "python scripts/run_transcript_study.py",
            )
        )
    if not (web / "node_modules").exists():
        problems.append(
            Problem(
                "web/node_modules is missing, so the web app cannot start",
                "cd web && npm install",
            )
        )
    if prod and not (web / ".next").exists():
        problems.append(
            Problem(
                "--prod needs a build and web/.next is missing",
                "cd web && npm run build",
            )
        )
    if shutil.which("npm") is None:
        problems.append(
            Problem("npm is not on PATH", "install Node.js 20 or newer"),
        )
    return problems


def npm_command(script: str, port: int, *, windows: bool | None = None) -> list[str]:
    """The argv for `npm run <script> -- --port <port>`.

    On Windows npm is `npm.cmd`, a batch file, and CreateProcess cannot
    execute one: a bare ["npm", ...] raises FileNotFoundError. Routing through
    `cmd /c` fixes it while keeping the arguments a list, so nothing is passed
    through a shell string where a path with spaces could be re-split.
    """
    if windows is None:
        windows = os.name == "nt"
    base = ["npm", "run", script, "--", "--port", str(port)]
    return ["cmd", "/c", *base] if windows else base


def _spawn(cmd: list[str], cwd: Path, env: dict[str, str]) -> subprocess.Popen[bytes]:
    """Start a child in its own process group so it can be stopped cleanly.

    npm and npx wrap the real server in a shell, and terminating the wrapper
    leaves the server holding its port. A new process group lets the whole
    tree be signalled at once.
    """
    kwargs: dict[str, object] = {"cwd": str(cwd), "env": env}
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    return subprocess.Popen(cmd, **kwargs)  # type: ignore[arg-type]


def _stop(proc: subprocess.Popen[bytes], name: str) -> None:
    if proc.poll() is not None:
        return
    print(f"  stopping {name}")
    try:
        if os.name == "nt":
            proc.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            proc.terminate()
        proc.wait(timeout=8)
    except (subprocess.TimeoutExpired, OSError):
        proc.kill()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prod", action="store_true", help="serve the built app, no HMR")
    ap.add_argument("--api-port", type=int, default=API_PORT_DEFAULT)
    ap.add_argument("--web-port", type=int, default=WEB_PORT_DEFAULT)
    args = ap.parse_args(argv)

    problems = preflight(prod=args.prod)
    if problems:
        print("Cannot start the platform:\n")
        print("\n".join(p.line() for p in problems))
        return 1

    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    env["TREMOR_API"] = f"http://127.0.0.1:{args.api_port}"

    api_cmd = [
        sys.executable, "-m", "uvicorn", "platform_api.api:app",
        "--host", "127.0.0.1", "--port", str(args.api_port),
    ]
    web_cmd = npm_command("start" if args.prod else "dev", args.web_port)

    print(f"API  http://127.0.0.1:{args.api_port}/api/panel")
    print(f"web  http://127.0.0.1:{args.web_port}   ({'built' if args.prod else 'dev'})")
    print("Ctrl+C to stop both.\n")

    api = _spawn(api_cmd, ROOT, env)
    try:
        # A moment's head start so the first page load does not race the API
        # and render "could not reach the API" before it is even listening.
        time.sleep(1.5)
        web = _spawn(web_cmd, WEB, env)
    except BaseException:
        # Starting the web app can fail outright (a missing npm, a bad argv).
        # Without this the API survives as an orphan holding its port, and the
        # next run fails with EADDRINUSE for no visible reason.
        _stop(api, "API")
        raise

    try:
        while True:
            if (code := api.poll()) is not None:
                print(f"\nAPI exited ({code}); stopping the web app.")
                return code or 1
            if (code := web.poll()) is not None:
                print(f"\nweb exited ({code}); stopping the API.")
                return code or 1
            time.sleep(0.4)
    except KeyboardInterrupt:
        print("\nshutting down")
        return 0
    finally:
        _stop(web, "web")
        _stop(api, "API")


if __name__ == "__main__":
    raise SystemExit(main())

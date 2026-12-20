from __future__ import annotations

import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from .config import Settings


def _runtime_paths() -> tuple[Path, Path, Path]:
    run_dir = Path(os.environ.get("XDG_RUNTIME_DIR", f"/tmp/ai-hub-{os.getuid()}"))
    socket_path = Path(os.environ.get("AI_HUB_SOCKET", run_dir / "shared.sock")).expanduser()
    port = int(os.environ.get("AI_HUB_PORT", "7870"))
    key = hashlib.sha256(os.fsencode(socket_path)).hexdigest()[:24]
    return run_dir, socket_path, run_dir / f"ai-hub-{key}.pid"


def _health(settings: Settings) -> bool:
    try:
        with urllib.request.urlopen(
            f"http://{settings.host}:{settings.port}/health", timeout=0.5
        ) as response:
            body = json.load(response)
            return response.status == 200 and body == {"status": "ok"}
    except (OSError, ValueError, urllib.error.URLError):
        return False


def _worker_command(socket_path: Path, port: int) -> list[str]:
    return [sys.executable, "-m", "ai_hub.worker", str(socket_path), str(port)]


def ensure_daemon() -> None:
    settings = Settings.from_env()
    run_dir, socket_path, pid_file = _runtime_paths()
    run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock_path = pid_file.with_suffix(".lock")
    with lock_path.open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if _health(settings):
            return
        log_path = pid_file.with_suffix(".log")
        with log_path.open("ab") as log:
            process = subprocess.Popen(
                _worker_command(socket_path, settings.port),
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                start_new_session=True,
                env=os.environ.copy(),
            )
        pid_file.write_text(f"{process.pid}\n", encoding="ascii")
        for _ in range(300):
            if _health(settings):
                return
            if process.poll() is not None:
                raise RuntimeError(f"ai-hub exited with status {process.returncode}; see {log_path}")
            time.sleep(0.1)
        process.terminate()
        raise TimeoutError(f"ai-hub failed to start; see {log_path}")


def stop_daemon() -> None:
    settings = Settings.from_env()
    _, _, pid_file = _runtime_paths()
    if not pid_file.is_file():
        return
    try:
        pid = int(pid_file.read_text(encoding="ascii").strip())
    except ValueError as exc:
        raise RuntimeError(f"Invalid PID file: {pid_file}") from exc
    command_line = Path(f"/proc/{pid}/cmdline")
    if not command_line.is_file():
        pid_file.unlink(missing_ok=True)
        return
    arguments = command_line.read_bytes().split(b"\0")
    if b"ai_hub.worker" not in arguments or str(_runtime_paths()[1]).encode() not in arguments:
        raise RuntimeError(f"PID file does not identify an ai-hub worker: {pid_file}")
    if _health(settings):
        unload_request = urllib.request.Request(
            f"http://{settings.host}:{settings.port}/unload", method="POST"
        )
        with urllib.request.urlopen(unload_request, timeout=300) as response:
            if response.status != 200:
                raise RuntimeError(f"ai-hub unload failed with HTTP {response.status}")
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        pid_file.unlink(missing_ok=True)
        return
    for _ in range(100):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            pid_file.unlink(missing_ok=True)
            return
        if not _health(settings):
            pid_file.unlink(missing_ok=True)
            return
        time.sleep(0.1)
    raise TimeoutError(f"ai-hub process {pid} did not stop")


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1] not in {
        "--ensure-daemon", "--stop-daemon", "--status", "--help"
    }:
        print("Usage: ai-hub --ensure-daemon | --stop-daemon | --status", file=sys.stderr)
        raise SystemExit(2)
    action = sys.argv[1]
    if action == "--help":
        print("Usage: ai-hub --ensure-daemon | --stop-daemon | --status")
    elif action == "--ensure-daemon":
        ensure_daemon()
    elif action == "--stop-daemon":
        stop_daemon()
    else:
        raise SystemExit(0 if _health(Settings.from_env()) else 1)


if __name__ == "__main__":
    main()

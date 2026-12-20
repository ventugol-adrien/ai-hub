from __future__ import annotations

import os
import socket
import sys
from pathlib import Path

import uvicorn

from .config import Settings
from .proxy import create_app


def serve(socket_path: Path, port: int) -> None:
    os.umask(0o077)
    settings = Settings.from_env()
    settings = Settings(
        host=settings.host,
        port=port,
        llm_socket=settings.llm_socket,
        sd_socket=settings.sd_socket,
        sd_port=settings.sd_port,
        llm_presets=settings.llm_presets,
        sd_presets=settings.sd_presets,
        routing_file=settings.routing_file,
        llm_command=settings.llm_command,
        sd_command=settings.sd_command,
        request_timeout=settings.request_timeout,
    )
    socket_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with socket.socket(socket.AF_UNIX) as unix, socket.create_server(
        (settings.host, settings.port)
    ) as tcp:
        if socket_path.exists():
            if not socket_path.is_socket():
                raise SystemExit(f"Refusing to overwrite non-socket path: {socket_path}")
            with socket.socket(socket.AF_UNIX) as probe:
                try:
                    probe.connect(str(socket_path))
                except ConnectionRefusedError:
                    socket_path.unlink()
                else:
                    raise SystemExit(f"Socket already in use: {socket_path}")
        unix.bind(str(socket_path))
        identity = socket_path.stat()

        def remove_socket() -> None:
            if socket_path.is_socket() and os.path.samestat(socket_path.lstat(), identity):
                socket_path.unlink()

        try:
            unix.listen()
            uvicorn.Server(uvicorn.Config(create_app(settings), proxy_headers=False)).run(
                sockets=[unix, tcp]
            )
        finally:
            remove_socket()


if __name__ == "__main__":
    serve(Path(sys.argv[1]), int(sys.argv[2]))

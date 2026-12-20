from __future__ import annotations

import asyncio
import os
from pathlib import Path

import httpx

from .config import Settings


class Backend:
    def __init__(
        self, name: str, socket_path: Path, command: tuple[str, ...], timeout: float
    ) -> None:
        self.name = name
        self.socket_path = socket_path
        self.command = command
        self.timeout = timeout
        self._client: httpx.AsyncClient | None = None
        self._start_lock = asyncio.Lock()

    def client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            transport = httpx.AsyncHTTPTransport(uds=str(self.socket_path), trust_env=False)
            self._client = httpx.AsyncClient(
                base_url="http://localhost",
                transport=transport,
                timeout=httpx.Timeout(self.timeout) if self.timeout > 0 else None,
                trust_env=False,
            )
        return self._client

    async def ensure_started(self) -> None:
        async with self._start_lock:
            try:
                response = await self.client().get("/health", timeout=2.0)
                if response.is_success:
                    return
            except httpx.TransportError:
                pass
            if not self.command:
                raise RuntimeError(
                    f"{self.name} is unavailable at {self.socket_path} and has no start command"
                )
            environment = os.environ.copy()
            if self.name == "llm":
                environment.setdefault("LLM_MODELS_MAX", "0")
            process = await asyncio.create_subprocess_exec(*self.command, env=environment)
            status = await process.wait()
            if status:
                raise RuntimeError(f"Could not start {self.name} backend (exit status {status})")
            response = await self.client().get("/health", timeout=15.0)
            response.raise_for_status()

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None


class BackendSet:
    def __init__(self, settings: Settings) -> None:
        self.llm = Backend(
            "llm", settings.llm_socket, settings.llm_command, settings.request_timeout
        )
        self.sd = Backend("sd", settings.sd_socket, settings.sd_command, settings.request_timeout)

    def get(self, name: str) -> Backend:
        return self.llm if name == "llm" else self.sd

    async def close(self) -> None:
        await asyncio.gather(self.llm.close(), self.sd.close())

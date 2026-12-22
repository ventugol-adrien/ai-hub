from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from json import JSONDecodeError

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from starlette.datastructures import FormData, UploadFile
from starlette.formparsers import MultiPartException

from .backends import Backend, BackendSet
from .config import PresetRegistry, Settings

SD_ROUTES = {
    "flux_fp8_t2i": "flux_fp8",
    "flux_fp8_i2i": "flux_fp8",
    "krea2_fp8_t2i": "krea2_fp8",
    "krea2_fp8_i2i": "krea2_fp8",
    "moss_int8_t2i": "moss_int8",
    "moss_int8_i2i": "moss_int8",
    "qwen21_int8_t2i": "qwen21_int8",
    "qwen21_int8_i2i": "qwen21_int8",
    "sdxl_t2i": "sdxl_juggernaut",
    "sdxl_i2i": "sdxl_juggernaut",
    "minimax_fp8_t2v": "minimax_fp8",
    "minimax_fp8_i2v": "minimax_fp8",
}
LLM_MODELLESS_ROUTES = {"/v1/models", "/models", "/health"}
HOP_BY_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}


class HubState:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.backends = BackendSet(settings)
        self.registry = PresetRegistry.load(settings)
        self.resident: dict[str, set[str]] = {"llm": set(), "sd": set()}
        self.lock = asyncio.Lock()
        self.cpu_lock = asyncio.Lock()

    async def unload(
        self, backend_name: str, preset: str | None = None, *, force: bool = False
    ) -> None:
        loaded = self.resident[backend_name]
        targets = set(loaded) if preset is None else ({preset} & loaded)
        backend = self.backends.get(backend_name)
        if not targets and not force:
            return
        if not backend.socket_path.exists():
            loaded.clear() if force else loaded.difference_update(targets)
            return
        if backend_name == "llm":
            if force and preset is None:
                response = await backend.client().get("/models")
                response.raise_for_status()
                data = response.json()
                if isinstance(data, dict) and isinstance(data.get("data"), list):
                    for item in data["data"]:
                        if not isinstance(item, dict):
                            continue
                        status = item.get("status")
                        name = item.get("id")
                        state = status.get("value") if isinstance(status, dict) else None
                        if isinstance(name, str) and state in {"loaded", "loading", "sleeping"}:
                            targets.add(name)
            for name in sorted(targets):
                response = await backend.client().post(
                    "/models/unload", params={"wait": "1"}, json={"model": name}
                )
                response.raise_for_status()
                result = response.json()
                if not isinstance(result, dict) or result.get("success") is not True:
                    raise RuntimeError(f"llama-server failed to unload model {name}")
        else:
            response = await backend.client().post("/cleanup")
            response.raise_for_status()
            targets = set(loaded)
        loaded.difference_update(targets)

def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    state = HubState(settings)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        try:
            await state.unload("llm", force=True)
            await state.unload("sd", force=True)
            yield
        finally:
            await state.backends.close()

    app = FastAPI(title="ai-hub", lifespan=lifespan)
    app.state.hub = state

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/status")
    async def status() -> dict[str, list[str]]:
        return {backend: sorted(presets) for backend, presets in state.resident.items()}

    @app.post("/unload")
    async def unload_all() -> dict[str, list[str]]:
        async with state.lock:
            await state.unload("llm", force=True)
            await state.unload("sd", force=True)
        return {"unloaded": ["llm", "sd"]}

    @app.post("/unload/{backend_name}")
    async def unload_backend(backend_name: str) -> dict[str, str]:
        if backend_name not in state.resident:
            raise HTTPException(status_code=404, detail="Unknown backend")
        async with state.lock:
            await state.unload(backend_name, force=True)
        return {"unloaded": backend_name}

    @app.api_route(
        "/{path:path}",
        methods=["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    )
    async def forward(path: str, request: Request) -> Response:
        llm_only = path.startswith("llm/")
        normalized = "/" + path.removeprefix("llm/")
        ui_read = llm_only and request.method in {"GET", "HEAD"} and (
            normalized.startswith("/_app/") or normalized in {
                "/", "/props", "/favicon.ico", "/favicon.svg", "/models/sse",
                "/service-worker.js", "/build.json",
                "/apple-touch-icon-180x180.png", "/manifest.webmanifest",
            }
        )
        ui_lookup = llm_only and request.method == "POST" and normalized == "/v1/streams/lookup"
        model_control = llm_only and request.method == "POST" and normalized in {
            "/models/load", "/models/unload",
        }
        unloading = model_control and normalized == "/models/unload"
        depth = path == "depth_map" and request.method == "POST"
        if depth and path not in state.registry.rules.cpu_allow:
            raise HTTPException(status_code=403, detail="CPU depth_map is not enabled in routing.yaml")
        if ui_read or model_control or normalized.startswith("/v1/") or normalized in {
            "/completion", "/infill", "/rerank", "/props", "/models",
        }:
            backend_name = "llm"
        elif depth or (not llm_only and normalized.removeprefix("/").split("/", 1)[0] in SD_ROUTES):
            backend_name = "sd"
        else:
            raise HTTPException(status_code=404, detail="No backend route")

        preset: str | None = None
        form: FormData | None = None
        files: list[tuple[str, tuple[str | None, object, str | None]]] | None = None
        backend = state.backends.get(backend_name)
        if backend_name == "llm" and not (ui_read or ui_lookup) and normalized not in LLM_MODELLESS_ROUTES:
            try:
                payload = await request.json()
            except (JSONDecodeError, UnicodeDecodeError) as exc:
                raise HTTPException(status_code=400, detail="Expected a JSON request body") from exc
            preset = payload.get("model") if isinstance(payload, dict) else None
            if not isinstance(preset, str) or not preset:
                raise HTTPException(status_code=422, detail="Request must specify a model preset")
            if not state.registry.contains("llm", preset):
                raise HTTPException(status_code=422, detail=f"Unknown LLM preset: {preset}")
        elif backend_name == "sd":
            command = normalized.removeprefix("/").split("/", 1)[0]
            try:
                form = await request.form()
            except (MultiPartException, ValueError) as exc:
                raise HTTPException(status_code=400, detail="Expected multipart form data") from exc
            config_override = form.get("config")
            if config_override:
                await form.close()
                raise HTTPException(status_code=422, detail="Per-request config overrides are disabled")
            if depth:
                if form.getlist("device") != ["cpu"] or "preset" in form or "config" in form:
                    await form.close()
                    raise HTTPException(status_code=422, detail="Depth requires device=cpu and no preset or config")
                # Older workers ignore device fields. Never send them an unarbitrated GPU job.
                normalized = "/depth_map/cpu"
            else:
                preset_value = form.get("preset") or SD_ROUTES[command]
                if not isinstance(preset_value, str) or not state.registry.contains("sd", preset_value):
                    await form.close()
                    raise HTTPException(status_code=422, detail=f"Unknown SD preset: {preset_value}")
                preset = preset_value
            files = _multipart_files(form, preset)

        lock = state.cpu_lock if depth else state.lock
        acquired = False
        try:
            if depth or preset is not None:
                await lock.acquire()
                acquired = True
            if preset is not None and not unloading:
                for current_backend, loaded in state.resident.items():
                    for current in tuple(loaded):
                        if not state.registry.compatible(current, preset):
                            await state.unload(current_backend, current)
            await backend.ensure_started()

            headers = {
                key: value
                for key, value in request.headers.items()
                if key.lower() not in HOP_BY_HOP_HEADERS | {"host", "content-length"}
                and not (files is not None and key.lower() == "content-type")
            }
            target = f"{normalized}"
            if unloading:
                target += "?wait=1"
            elif request.url.query:
                target += f"?{request.url.query}"
            if files is not None:
                outgoing = backend.client().build_request(
                    request.method, target, headers=headers, files=files
                )
            else:
                content = await request.body()
                outgoing = backend.client().build_request(
                    request.method, target, headers=headers, content=content
                )
            upstream = await backend.client().send(outgoing, stream=True)
            if preset is not None and upstream.is_success:
                if unloading:
                    state.resident[backend_name].discard(preset)
                else:
                    state.resident[backend_name].add(preset)
        except httpx.HTTPError as exc:
            if acquired:
                lock.release()
                acquired = False
            raise HTTPException(status_code=502, detail=f"{backend_name} backend request failed: {exc}") from exc
        except BaseException:
            if acquired:
                lock.release()
                acquired = False
            raise
        finally:
            if form is not None:
                await form.close()

        response_headers = {
            key: value
            for key, value in upstream.headers.items()
            if key.lower() not in HOP_BY_HOP_HEADERS | {"content-length"}
        }

        async def stream_upstream():
            try:
                async for chunk in upstream.aiter_raw():
                    yield chunk
            finally:
                try:
                    await upstream.aclose()
                finally:
                    if acquired:
                        lock.release()

        return StreamingResponse(
            stream_upstream(),
            status_code=upstream.status_code,
            headers=response_headers,
        )

    return app


def _multipart_files(
    form: FormData, preset: str | None
) -> list[tuple[str, tuple[str | None, object, str | None]]]:
    result: list[tuple[str, tuple[str | None, object, str | None]]] = []
    includes_preset = False
    for name, value in form.multi_items():
        if name == "preset":
            includes_preset = True
            result.append((name, (None, preset, None)))
        elif isinstance(value, UploadFile):
            value.file.seek(0)
            result.append((name, (value.filename, value.file, value.content_type)))
        else:
            result.append((name, (None, str(value), None)))
    if preset is not None and not includes_preset:
        result.append(("preset", (None, preset, None)))
    return result

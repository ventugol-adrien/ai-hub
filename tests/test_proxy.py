import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from ai_hub.backends import BackendSet
from ai_hub.config import PresetRegistry, Settings
from ai_hub.proxy import create_app


class FakeBackend:
    def __init__(self, app: FastAPI, socket_path: Path) -> None:
        self.app = app
        self.socket_path = socket_path
        self.socket_path.touch()
        self._client = httpx.AsyncClient(
            base_url="http://backend",
            transport=httpx.ASGITransport(app=app),
            timeout=None,
        )
        self.ensure_started = AsyncMock()

    def client(self) -> httpx.AsyncClient:
        return self._client

    async def close(self) -> None:
        await self._client.aclose()


def backend_app() -> FastAPI:
    app = FastAPI()
    app.state.unloaded = []

    @app.post("/models/unload")
    async def unload_model(request: Request):
        body = await request.json()
        app.state.unloaded.append(body["model"])
        return {"success": True, "model": body["model"]}

    @app.get("/models")
    async def models():
        return {"data": []}

    @app.post("/cleanup")
    async def cleanup():
        return {"status": "cleaned"}

    @app.post("/v1/chat/completions")
    async def completion(request: Request):
        body = await request.json()
        return {"model": body["model"], "choices": []}

    @app.post("/sdxl_t2i")
    @app.post("/moss_int8_t2i")
    @app.post("/moss_int8_i2i")
    @app.post("/qwen21_int8_t2i")
    @app.post("/qwen21_int8_i2i")
    async def generate(request: Request):
        form = await request.form()
        uploaded = await form["init-image"].read() if "init-image" in form else b""
        result = {"preset": form["preset"], "upload_size": len(uploaded)}
        await form.close()
        return result

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    return app


class ProxyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        llm_presets = root / "models.ini"
        llm_presets.write_text(
            "[*]\nctx-size=32768\n\n[qwen-small]\nmodel=qwen.gguf\n\n[qwen-caption]\nmodel=caption.gguf\n",
            encoding="utf-8",
        )
        sd_presets = root / "presets.ini"
        sd_presets.write_text(
            "[sdxl_juggernaut]\nfamily=sdxl\n\n[flux_fp8]\nfamily=flux\n"
            "[custom_moss]\nfamily=moss\n[qwen21_int8]\nfamily=qwen21\n",
            encoding="utf-8",
        )
        self.llm_presets = llm_presets
        self.sd_presets = sd_presets

    def tearDown(self):
        self.temp.cleanup()

    def settings(self, routing: str = "") -> Settings:
        root = Path(self.temp.name)
        rules = root / "routing.yaml"
        rules.write_text(routing, encoding="utf-8")
        return Settings(
            host="127.0.0.1",
            port=7870,
            llm_socket=root / "llm.sock",
            sd_socket=root / "sd.sock",
            sd_port=7860,
            llm_presets=self.llm_presets,
            sd_presets=self.sd_presets,
            routing_file=rules,
            llm_command=(),
            sd_command=(),
            request_timeout=0,
        )

    def app_with_fake_backends(self, routing: str = ""):
        app = create_app(self.settings(routing))
        fake = FakeBackend(backend_app(), Path(self.temp.name) / "backend.sock")
        app.state.hub.backends = BackendSet.__new__(BackendSet)
        app.state.hub.backends.llm = fake
        app.state.hub.backends.sd = fake
        return app, fake

    def test_cpu_depth_requires_explicit_permission(self):
        app, fake = self.app_with_fake_backends()
        with TestClient(app) as client:
            response = client.post("/depth_map", data={"device": "cpu"}, files={"image": b"test"})
            self.assertEqual(response.status_code, 403)
            fake.ensure_started.assert_not_awaited()

    def test_cpu_depth_uses_separate_admission(self):
        app, fake = self.app_with_fake_backends("cpu_allow: [depth_map]")

        @fake.app.post("/depth_map/cpu")
        async def depth(request: Request):
            self.assertTrue(app.state.hub.cpu_lock.locked())
            async with request.form() as form:
                self.assertNotIn("preset", form)
                return {"size": len(await form["image"].read()), "device": form["device"]}

        with TestClient(app) as client:
            state = app.state.hub
            state.resident["sd"].add("custom_moss")
            state.resident["llm"].add("qwen-small")
            state.lock.acquire = AsyncMock(side_effect=AssertionError("GPU arbitration"))
            before = client.get("/status").json()
            response = client.post("/depth_map", data={"device": "cpu"}, files={"image": b"test"})
            self.assertEqual(response.json(), {"size": 4, "device": "cpu"})
            self.assertFalse(state.cpu_lock.locked())
            self.assertEqual(client.get("/status").json(), before)
            fake.ensure_started.side_effect = httpx.ConnectError("offline")
            self.assertEqual(client.post("/depth_map", data={"device": "cpu"}).status_code, 502)
            self.assertFalse(state.cpu_lock.locked())
            for data in ({}, {"device": "gpu"}, {"device": "auto"}, {"device": ["cpu", "gpu"]},
                         {"device": "cpu", "preset": "custom_moss"}):
                with self.subTest(data=data):
                    self.assertEqual(client.post("/depth_map", data=data).status_code, 422)

    def test_ui_switch_and_unload(self):
        app, fake = self.app_with_fake_backends()

        @fake.app.post("/models/load")
        async def load():
            return {"success": True}

        with TestClient(app) as client:
            load_path = "/llm/models/load"
            self.assertEqual(client.post(load_path, json={"model": "unknown"}).status_code, 422)
            for model in ("qwen-small", "qwen-caption"):
                self.assertTrue(client.post(load_path, json={"model": model}).json()["success"])
                self.assertEqual(client.get("/status").json()["llm"], [model])
            self.assertEqual(fake.app.state.unloaded, ["qwen-small"])
            result = client.post("/llm/models/unload", json={"model": "qwen-caption"})
            self.assertTrue(result.json()["success"])
            self.assertEqual(client.get("/status").json()["llm"], [])
            self.assertEqual(client.post("/models/load", json={"model": "qwen-small"}).status_code, 404)

    def test_ui_status_and_lookup_without_model(self):
        app, fake = self.app_with_fake_backends()

        @fake.app.get("/models/sse")
        @fake.app.post("/v1/streams/lookup")
        async def metadata():
            return {"ok": True}

        with TestClient(app) as client:
            self.assertTrue(client.get("/llm/models/sse").json()["ok"])
            self.assertTrue(client.post("/llm/v1/streams/lookup", json={}).json()["ok"])
            self.assertEqual(client.post("/llm/v1/chat/completions", json={}).status_code, 422)

    def test_matrix_requires_membership_in_same_allow_and_deny_wins(self):
        app = create_app(self.settings(
            "allow:\n  - [qwen-small, qwen-caption]\n  - [qwen-small, sdxl_juggernaut]\n"
            "deny:\n  - [qwen-small, sdxl_juggernaut]\n"
        ))
        registry: PresetRegistry = app.state.hub.registry

        self.assertTrue(registry.compatible("qwen-small", "qwen-caption"))
        self.assertFalse(registry.compatible("qwen-caption", "sdxl_juggernaut"))
        self.assertFalse(registry.compatible("qwen-small", "sdxl_juggernaut"))
        self.assertTrue(registry.compatible("qwen-small", "qwen-small"))

    def test_matrix_globs_match_preset_names(self):
        app = create_app(self.settings(
            "allow:\n  - [qwen*, sdxl*]\n"
            "deny:\n  - [qwen-caption, sdxl*]\n"
        ))
        registry: PresetRegistry = app.state.hub.registry

        self.assertTrue(registry.compatible("qwen-small", "sdxl_juggernaut"))
        self.assertFalse(registry.compatible("qwen-caption", "sdxl_juggernaut"))

    def test_llm_ui_assets_and_model_validation(self):
        app, fake = self.app_with_fake_backends()

        @fake.app.get("/")
        @fake.app.get("/props")
        @fake.app.get("/_app/entry.js")
        async def asset(request: Request):
            return {"path": request.url.path}

        with TestClient(app) as client:
            for path in ("/", "/props", "/_app/entry.js"):
                self.assertEqual(client.get("/llm" + path).json(), {"path": path})
            self.assertEqual(client.post("/llm/sdxl_t2i").status_code, 404)
            self.assertEqual(client.post("/llm/unload").status_code, 404)
            chat = "/llm/v1/chat/completions"
            self.assertEqual(client.post(chat, json={"model": "unknown"}).status_code, 422)
            self.assertEqual(client.post(chat, json={"model": "qwen-small"}).status_code, 200)

    def test_unknown_llm_preset_is_rejected(self):
        app, fake = self.app_with_fake_backends()
        with TestClient(app) as client:
            response = client.post(
                "/v1/chat/completions",
                json={"model": "not-registered", "messages": []},
            )

        self.assertEqual(response.status_code, 422)
        fake.ensure_started.assert_not_awaited()

    def test_int8_generation_and_edit_routes(self):
        app, _ = self.app_with_fake_backends()
        with TestClient(app) as client:
            for family, preset in (("moss", "custom_moss"), ("qwen21", "qwen21_int8")):
                for mode in ("t2i", "i2i"):
                    with self.subTest(family=family, mode=mode):
                        files = {"prompt": (None, "city street")}
                        if family == "moss":
                            files["preset"] = (None, preset)
                        if mode == "i2i":
                            files["init-image"] = ("input.png", b"image", "image/png")
                        response = client.post(f"/{family}_int8_{mode}", files=files)
                        self.assertEqual(response.status_code, 200)
                        self.assertEqual(response.json(), {
                            "preset": preset, "upload_size": 5 if mode == "i2i" else 0,
                        })

    def test_sd_request_forwards_streamed_file_and_default_preset(self):
        app, _ = self.app_with_fake_backends()
        with TestClient(app) as client:
            response = client.post(
                "/sdxl_t2i",
                files={"init-image": ("input.png", b"image bytes", "image/png")},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {"preset": "sdxl_juggernaut", "upload_size": len(b"image bytes")},
        )

    def test_incompatible_preset_unloads_prior_backend_before_forwarding(self):
        app, fake = self.app_with_fake_backends(
            "allow:\n  - [qwen-small, sdxl_juggernaut]\n"
            "deny:\n  - [qwen-small, sdxl_juggernaut]\n"
        )
        with TestClient(app) as client:
            first = client.post(
                "/v1/chat/completions",
                json={"model": "qwen-small", "messages": []},
            )
            second = client.post(
                "/sdxl_t2i",
                files={"init-image": ("input.png", b"image bytes", "image/png")},
            )

        self.assertEqual(first.status_code, 200)
        self.assertEqual(second.status_code, 200)
        self.assertEqual(fake.app.state.unloaded, ["qwen-small"])
        self.assertEqual(app.state.hub.resident["llm"], set())
        self.assertEqual(app.state.hub.resident["sd"], {"sdxl_juggernaut"})

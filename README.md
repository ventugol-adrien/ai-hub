# ai-hub

`ai-hub` is a small local HTTP proxy for the existing `llm` and `sd-router`
daemons. It routes generation requests by the named presets in their existing
INI files, serializes GPU requests, and unloads incompatible resident presets
before forwarding. It does not load model files itself or estimate VRAM use.

## Run

Install the package in the Python 3.12 or 3.13 environment used by the
backends, then configure the routing matrix and start the daemon:

```bash
uv sync
ai-hub --ensure-daemon
curl http://127.0.0.1:7870/status
```

By default, the daemon reads `~/.config/llm/models.ini` and
`~/.config/sd/presets.ini`, and listens on a private Unix socket plus
`127.0.0.1:7870`. It starts the existing backend daemons on demand using the
source checkouts adjacent to this package. Override backend commands, sockets,
and preset files with `AI_HUB_LLM_COMMAND`, `AI_HUB_SD_COMMAND`,
`AI_HUB_LLM_SOCKET`, `AI_HUB_SD_SOCKET`, `AI_HUB_LLM_PRESETS`, and
`AI_HUB_SD_PRESETS`.

The LLM backend is started with `LLM_MODELS_MAX=0` unless that variable is
already set, allowing the matrix to control residency. An already-running
llama-server keeps its existing settings.

Opt the existing LLM and SD command-line/Python clients into the proxy with:

```bash
export AI_HUB_URL=http://127.0.0.1:7870
```

With this set, the clients start/reuse `ai-hub` and send supported inference
requests through it. Without it, they continue to call their backend daemons
directly.

## Routing matrix

The matrix is `~/.config/ai-hub/routing.yaml` by default. A checked-in example
is at [.config/routing.yaml](.config/routing.yaml).

```yaml
allow:
  - [qwen3.5-4b-unc, sdxl_juggernaut, flux_fp8]
  - [qwen4-caption, sdxl_juggernaut]
deny:
  - [qwen3.5-4b-unc, flux_fp8]
cpu_allow: [depth_map]
```

When a preset is requested, each tracked resident preset is evaluated against
the requested preset:

- The same preset stays loaded.
- If both presets occur in a deny list, the resident preset is unloaded.
- Otherwise, if both occur in an allow list, it stays loaded.
- Unlisted pairs are exclusive.
- Deny takes precedence over allow.

Lists can contain any number of presets; membership in the same list is all
that matters. Rule entries support case-sensitive shell-style glob patterns,
such as `qwen*` or `sdxl*`; request preset names must still exactly match a
registered preset. Rules are trusted as written; `ai-hub` does not test whether
a combination fits on the GPU. Requests are serialized even when residency is
allowed.

## API

For a dedicated llama-server hostname, proxy `/` to `/llm/` and `/health`
to `/health`. The `/llm/` prefix serves the UI and forwards LLM requests
through the same preset checks without exposing SD or hub administration.
UI model loads use the GPU routing matrix. Explicit unloads wait for the
selected model to stop without evicting other presets. The model event stream
and stream lookup do not require a model or hold the GPU lock.

The hub proxies LLM `/v1/*` requests and the SD generation routes
`/flux_fp8_t2i`, `/flux_fp8_i2i`, `/krea2_fp8_t2i`, `/krea2_fp8_i2i`,
`/moss_int8_t2i`, `/moss_int8_i2i`, `/qwen21_int8_t2i`, `/qwen21_int8_i2i`,
`/sdxl_t2i`, `/sdxl_i2i`, `/minimax_fp8_t2v`, and `/minimax_fp8_i2v`.
LLM generation requests must provide a registered `model` name. SD requests
may provide a registered `preset` multipart field; otherwise the route's
existing default preset is used. Per-request alternate `config` files are
rejected so routing remains tied to the configured preset registry.

`POST /depth_map` accepts an `image` upload with explicit `device=cpu` and
no preset or config. CPU operations are denied (403) unless explicitly listed
in `cpu_allow`. The hub admits one CPU request at a time independently of GPU
work. The worker releases the estimator after each request, including on error,
without changing GPU residency.
It requires the worker's CPU-only `/depth_map/cpu` route; older workers return
404 rather than silently running on GPU. Use SD Router directly for auto/GPU.

`/upscale`, other spatial-map routes, and arbitrary backend management routes are not
proxied. Use the backend daemons directly for those operations.

On startup, any backend already running has its resident models unloaded so
the hub starts with an empty, known matrix state. A backend that is not already
running is not started just for this cleanup.

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Hub health |
| `GET` | `/status` | Presets currently tracked as resident by the hub |
| `POST` | `/unload` | Unload tracked presets from both backends |
| `POST` | `/unload/llm` | Unload tracked LLM presets |
| `POST` | `/unload/sd` | Clear the SD model cache |

Use `AI_HUB_CONFIG`, `AI_HUB_ROUTING`, `AI_HUB_HOST`, `AI_HUB_PORT`,
`AI_HUB_SOCKET`, and `AI_HUB_REQUEST_TIMEOUT` to override defaults.
`ai-hub --stop-daemon` unloads models and stops only the hub; it leaves both
backend daemons running.

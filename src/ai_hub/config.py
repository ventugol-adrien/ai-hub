from __future__ import annotations

import configparser
import fnmatch
import os
import shlex
from dataclasses import dataclass
from pathlib import Path

import yaml

PACKAGE_ROOT = Path(__file__).resolve().parents[3]
CONFIG_ROOT = Path(
    os.environ.get("AI_HUB_CONFIG", Path.home() / ".config" / "ai-hub")
).expanduser()


def _socket_root(service: str) -> Path:
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    if runtime:
        root = Path(runtime)
        return root if service == "llm" else root / f"sd-router-{os.getuid()}"
    if service == "llm":
        return Path(f"/tmp/llm-{os.getuid()}")
    return Path("/tmp") / f"sd-router-{os.getuid()}"


def _command(environment: str, default: Path, arguments: str) -> tuple[str, ...]:
    configured = os.environ.get(environment)
    if configured:
        return (*shlex.split(configured), *shlex.split(arguments))
    if default.is_file():
        return (str(default), *shlex.split(arguments))
    return ()


@dataclass(frozen=True)
class Settings:
    host: str
    port: int
    llm_socket: Path
    sd_socket: Path
    sd_port: int
    llm_presets: Path
    sd_presets: Path
    routing_file: Path
    llm_command: tuple[str, ...]
    sd_command: tuple[str, ...]
    request_timeout: float

    @classmethod
    def from_env(cls) -> Settings:
        llm_socket = Path(
            os.environ.get("AI_HUB_LLM_SOCKET", _socket_root("llm") / "llama-shared.sock")
        ).expanduser()
        sd_socket = Path(
            os.environ.get("AI_HUB_SD_SOCKET", _socket_root("sd") / "shared.sock")
        ).expanduser()
        llm_presets = Path(
            os.environ.get(
                "AI_HUB_LLM_PRESETS",
                os.environ.get("LLM_MODELS_PRESET", Path.home() / ".config/llm/models.ini"),
            )
        ).expanduser()
        sd_presets = Path(
            os.environ.get(
                "AI_HUB_SD_PRESETS",
                os.environ.get("SD_PRESETS", Path.home() / ".config/sd/presets.ini"),
            )
        ).expanduser()
        llm_script = PACKAGE_ROOT / "llm" / "bin" / "llm"
        sd_script = PACKAGE_ROOT / "sd" / "sd-router" / "bin" / "sd-router"
        return cls(
            host=os.environ.get("AI_HUB_HOST", "127.0.0.1"),
            port=int(os.environ.get("AI_HUB_PORT", "7870")),
            llm_socket=llm_socket,
            sd_socket=sd_socket,
            llm_presets=llm_presets,
            sd_presets=sd_presets,
            routing_file=Path(
                os.environ.get("AI_HUB_ROUTING", CONFIG_ROOT / "routing.yaml")
            ).expanduser(),
            sd_port=int(os.environ.get("SD_PORT", "7860")),
            llm_command=_command(
                "AI_HUB_LLM_COMMAND", llm_script,
                f"--socket {llm_socket} --ensure-daemon",
            ),
            sd_command=_command(
                "AI_HUB_SD_COMMAND", sd_script,
                f"--socket {sd_socket} --port {os.environ.get('SD_PORT', '7860')} --ensure-daemon",
            ),
            request_timeout=float(os.environ.get("AI_HUB_REQUEST_TIMEOUT", "0")),
        )


@dataclass(frozen=True)
class RoutingRules:
    allow: tuple[frozenset[str], ...]
    deny: tuple[frozenset[str], ...]
    cpu_allow: frozenset[str] = frozenset()


def _read_presets(path: Path) -> frozenset[str]:
    parser = configparser.ConfigParser(interpolation=None)
    if not path.is_file():
        raise FileNotFoundError(f"Preset file does not exist: {path}")
    parser.read_string(f"[_global_]\n{path.read_text(encoding='utf-8')}")
    return frozenset(
        section for section in parser.sections() if section not in {"*", "_global_"}
    )


def _read_rules(path: Path) -> RoutingRules:
    if not path.is_file():
        return RoutingRules(allow=(), deny=())
    with path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}
    if not isinstance(config, dict):
        raise ValueError(f"Routing file must contain a mapping: {path}")
    cpu_allow = config.get("cpu_allow", [])
    if not isinstance(cpu_allow, list) or any(name != "depth_map" for name in cpu_allow):
        raise ValueError(f"cpu_allow must be a list of supported CPU operations (depth_map) in {path}")
    return RoutingRules(
        cpu_allow=frozenset(cpu_allow),
        allow=_read_rule_lists(config.get("allow", []), "allow", path),
        deny=_read_rule_lists(config.get("deny", []), "deny", path),
    )


def _read_rule_lists(value: object, key: str, path: Path) -> tuple[frozenset[str], ...]:
    if not isinstance(value, list):
        raise ValueError(f"{key} must be a list in {path}")
    rules: list[frozenset[str]] = []
    for index, rule in enumerate(value):
        if (
            not isinstance(rule, list)
            or not rule
            or any(not isinstance(preset, str) or not preset for preset in rule)
        ):
            raise ValueError(f"{key}[{index}] must be a nonempty list of preset names")
        if len(set(rule)) != len(rule):
            raise ValueError(f"{key}[{index}] contains duplicate presets")
        rules.append(frozenset(rule))
    return tuple(rules)


@dataclass(frozen=True)
class PresetRegistry:
    llm: frozenset[str]
    sd: frozenset[str]
    rules: RoutingRules

    @classmethod
    def load(cls, settings: Settings) -> PresetRegistry:
        llm = _read_presets(settings.llm_presets)
        sd = _read_presets(settings.sd_presets)
        rules = _read_rules(settings.routing_file)
        return cls(llm=llm, sd=sd, rules=rules)

    def contains(self, backend: str, preset: str) -> bool:
        return preset in (self.llm if backend == "llm" else self.sd)

    def compatible(self, current: str, requested: str) -> bool:
        if current == requested:
            return True
        if any(_rule_matches(rule, current, requested) for rule in self.rules.deny):
            return False
        return any(_rule_matches(rule, current, requested) for rule in self.rules.allow)


def _rule_matches(rule: frozenset[str], current: str, requested: str) -> bool:
    return any(fnmatch.fnmatchcase(current, pattern) for pattern in rule) and any(
        fnmatch.fnmatchcase(requested, pattern) for pattern in rule
    )

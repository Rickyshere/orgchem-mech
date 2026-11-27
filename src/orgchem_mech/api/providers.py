"""Secure .env-backed LLM provider configuration & connectivity testing."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal, Protocol

import httpx
from pydantic import BaseModel, Field


def _resolve_project_root() -> Path:
    """Locate repository root containing pyproject.toml (fallback to cwd)."""
    cand = Path(__file__).resolve().parents[3]
    if (cand / "pyproject.toml").exists():
        return cand
    return Path.cwd()


ENV_FILE_PATH = _resolve_project_root() / ".env"

_MANAGED_KEYS = (
    "ORGCHEM_LLM_MODE",
    "ORGCHEM_LLM_PROVIDER",
    "ORGCHEM_LLM_BASE_URL",
    "ORGCHEM_LLM_MODEL",
    "ORGCHEM_LLM_API_KEY",
)


def _parse_dotenv(path: Path) -> dict[str, str]:
    """Parse a standard .env file without external dependencies."""
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
            v = v[1:-1]
        values[k] = v
    return values


def _write_dotenv_updates(path: Path, updates: dict[str, str]) -> None:
    """Persist managed ORGCHEM_LLM_* variables safely to .env, preserving other user lines."""
    existing_lines: list[str] = []
    if path.exists():
        existing_lines = path.read_text(encoding="utf-8").splitlines()

    seen: set[str] = set()
    new_lines: list[str] = []
    for raw_line in existing_lines:
        stripped = raw_line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            key = stripped.split("=", 1)[0].strip()
            if key in updates:
                new_lines.append(f"{key}={_format_env_val(updates[key])}")
                seen.add(key)
                continue
        new_lines.append(raw_line)

    missing = [k for k in _MANAGED_KEYS if k in updates and k not in seen]
    if missing:
        if new_lines and new_lines[-1].strip() != "":
            new_lines.append("")
        if not seen:
            new_lines.append("# orgchem-mech LLM Configuration (kept local in .env, never commit)")
        for k in missing:
            new_lines.append(f"{k}={_format_env_val(updates[k])}")

    path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")


def _format_env_val(val: str) -> str:
    clean = val.replace("\r", "").replace("\n", "").strip()
    if any(ch in clean for ch in (" ", "#", "'", '"')):
        escaped = clean.replace('"', '\\"')
        return f'"{escaped}"'
    return clean


class ProviderConfig(BaseModel):
    """Public provider configuration (NEVER includes raw API key)."""

    mode: Literal["local", "llm_hybrid"] = "local"
    provider_name: str = "本地确定性引擎（陆涛第9版规则库）"
    base_url: str = ""
    model: str = ""
    api_key_set: bool = False
    api_key_hint: str = ""
    env_file: str = ".env"


class ProviderConfigUpdate(BaseModel):
    """Payload to update provider configuration (written strictly to local .env)."""

    mode: Literal["local", "llm_hybrid"] = "local"
    provider_name: str = ""
    base_url: str = ""
    model: str = ""
    api_key: str | None = Field(default=None, repr=False)
    clear_api_key: bool = False


class ConnectivityTestResult(BaseModel):
    ok: bool
    message_zh: str
    latency_ms: int | None = None
    available_models: list[str] = Field(default_factory=list)


class MechanismProvider(Protocol):
    def resolve_mechanism(self, query: str) -> dict[str, Any] | None: ...


class SynthesisProvider(Protocol):
    def plan_synthesis(
        self,
        starting_smiles: str,
        target_smiles: str,
        constraints: dict[str, Any],
    ) -> list[dict[str, Any]]: ...


def normalize_openai_v1_base(base_url: str) -> str:
    """Normalize base URL so Magpie (http://127.0.0.1:3425 or .../v1) and OpenAI-compatible paths resolve cleanly."""
    u = base_url.strip().rstrip("/")
    if not u:
        return ""
    for suffix in ("/chat/completions", "/responses", "/models"):
        if u.endswith(suffix):
            u = u[: -len(suffix)].rstrip("/")
    # Keep versioned paths like /v1, /v4, /openai; append /v1 for bare host:port (e.g. Magpie http://127.0.0.1:3425)
    from urllib.parse import urlparse

    parsed = urlparse(u)
    if not parsed.path or parsed.path == "/":
        return f"{u}/v1"
    return u


def is_local_endpoint(base_url: str) -> bool:
    """Return True for loopback/local gateways (Magpie / Ollama / vLLM) that must bypass HTTP_PROXY."""
    u = base_url.lower()
    return "127.0.0.1" in u or "localhost" in u or "[::1]" in u


def make_llm_http_client(base_url: str, timeout: float = 60.0) -> httpx.Client:
    """Build httpx.Client bypassing system HTTP_PROXY for local gateways such as Magpie."""
    return httpx.Client(timeout=timeout, trust_env=not is_local_endpoint(base_url))


def _mask_key(key: str) -> str:
    k = key.strip()
    if not k:
        return ""
    if len(k) <= 8:
        return "****"
    return f"{k[:4]}····{k[-4:]}"


class ProviderRegistry:
    """Loads & persists LLM settings strictly through project .env + process environment."""

    def __init__(self, env_path: Path = ENV_FILE_PATH) -> None:
        self._env_path = env_path
        self._api_key: str = ""
        self._config = ProviderConfig()
        self._external_mechanism_provider: MechanismProvider | None = None
        self._external_synthesis_provider: SynthesisProvider | None = None
        self.reload_from_env()

    def reload_from_env(self) -> ProviderConfig:
        file_vals = _parse_dotenv(self._env_path)

        def _get(name: str, default: str = "") -> str:
            # .env file takes precedence over empty env vars; process env overrides if explicitly set
            if name in file_vals and file_vals[name] != "":
                return file_vals[name]
            return os.environ.get(name, default).strip()

        raw_mode = _get("ORGCHEM_LLM_MODE", "local").lower()
        mode: Literal["local", "llm_hybrid"] = (
            "llm_hybrid" if raw_mode == "llm_hybrid" else "local"
        )
        base_url = _get("ORGCHEM_LLM_BASE_URL", "")
        model = _get("ORGCHEM_LLM_MODEL", "")
        api_key = _get("ORGCHEM_LLM_API_KEY", "")
        provider_name = _get("ORGCHEM_LLM_PROVIDER", "") or (
            "OpenAI 兼容大模型（混合闭环）"
            if mode == "llm_hybrid"
            else "本地确定性引擎（陆涛第9版规则库）"
        )

        self._api_key = api_key
        self._config = ProviderConfig(
            mode=mode,
            provider_name=provider_name,
            base_url=base_url,
            model=model,
            api_key_set=bool(api_key),
            api_key_hint=_mask_key(api_key),
            env_file=".env",
        )
        return self._config

    def get_config(self) -> ProviderConfig:
        return self._config

    def get_secret_api_key(self) -> str:
        """Internal backend-only accessor; never expose in API responses."""
        return self._api_key

    def is_llm_ready(self) -> bool:
        """Return True when llm_hybrid mode is enabled with valid base_url and model."""
        if self._config.mode != "llm_hybrid":
            return False
        if not self._config.base_url or not self._config.model:
            return False
        # Local Ollama/vLLM endpoints may not require a non-empty API key
        is_localhost = (
            "127.0.0.1" in self._config.base_url or "localhost" in self._config.base_url
        )
        return bool(self._api_key) or is_localhost

    def update_config(self, payload: ProviderConfigUpdate) -> ProviderConfig:
        next_key = self._api_key
        if payload.clear_api_key:
            next_key = ""
        elif payload.api_key is not None and payload.api_key.strip():
            next_key = payload.api_key.strip()

        provider_name = payload.provider_name.strip() or (
            "OpenAI 兼容大模型（混合闭环）"
            if payload.mode == "llm_hybrid"
            else "本地确定性引擎（陆涛第9版规则库）"
        )

        updates = {
            "ORGCHEM_LLM_MODE": payload.mode,
            "ORGCHEM_LLM_PROVIDER": provider_name,
            "ORGCHEM_LLM_BASE_URL": payload.base_url.strip().rstrip("/"),
            "ORGCHEM_LLM_MODEL": payload.model.strip(),
            "ORGCHEM_LLM_API_KEY": next_key,
        }
        _write_dotenv_updates(self._env_path, updates)
        return self.reload_from_env()

    def fetch_available_models(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
    ) -> list[str]:
        """Fetch model IDs from GET {base_url}/models (ideal for Magpie router model discovery)."""
        url = normalize_openai_v1_base(base_url or self._config.base_url)
        key = (api_key if (api_key is not None and api_key.strip()) else self._api_key).strip()
        if not url:
            return []
        headers = {"Accept": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        try:
            with make_llm_http_client(url, timeout=10.0) as client:
                resp = client.get(f"{url}/models", headers=headers)
            if resp.status_code != 200:
                return []
            payload = resp.json()
            data = payload.get("data", []) if isinstance(payload, dict) else []
            models = [str(m["id"]) for m in data if isinstance(m, dict) and m.get("id")]
            return sorted(dict.fromkeys(models))
        except Exception:
            return []

    def test_connectivity(
        self,
        *,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
    ) -> ConnectivityTestResult:
        """Test Magpie / OpenAI-compatible endpoint connectivity cleanly without exposing keys."""
        import time

        url = normalize_openai_v1_base(base_url or self._config.base_url)
        mdl = (model or self._config.model).strip()
        key = (api_key if (api_key is not None and api_key.strip()) else self._api_key).strip()

        if not url:
            return ConnectivityTestResult(ok=False, message_zh="请先填写 API Base URL（例如 Magpie 默认 http://127.0.0.1:3425/v1）。")

        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"

        available = self.fetch_available_models(base_url=url, api_key=key)

        if not mdl:
            if available:
                return ConnectivityTestResult(
                    ok=True,
                    message_zh=f"网关连通成功，共发现 {len(available)} 个可用路由模型，请在下方选择模型并保存。",
                    available_models=available,
                )
            return ConnectivityTestResult(ok=False, message_zh="请先填写模型名称（例如 Magpie 的 provider/model 或 deepseek-chat）。")

        t0 = time.perf_counter()
        try:
            with make_llm_http_client(url, timeout=22.0) as client:
                resp = client.post(
                    f"{url}/chat/completions",
                    headers=headers,
                    json={
                        "model": mdl,
                        "messages": [{"role": "user", "content": "Reply with OK"}],
                        "max_tokens": 8,
                        "temperature": 0,
                        "stream": False,
                    },
                )
                # Fallback for Magpie routes exposing /v1/responses
                if resp.status_code == 404:
                    resp = client.post(
                        f"{url}/responses",
                        headers=headers,
                        json={
                            "model": mdl,
                            "input": "Reply with OK",
                        },
                    )
            latency_ms = int((time.perf_counter() - t0) * 1000)
            if resp.status_code == 200:
                return ConnectivityTestResult(
                    ok=True,
                    message_zh=f"连接成功！模型 {mdl} 响应正常（耗时 {latency_ms} ms）。",
                    latency_ms=latency_ms,
                    available_models=available,
                )
            if resp.status_code in (401, 403):
                return ConnectivityTestResult(
                    ok=False,
                    message_zh="鉴权失败（401/403），请检查 .env 中的 API Key / Magpie 网关 Token 是否正确。",
                    latency_ms=latency_ms,
                    available_models=available,
                )
            if resp.status_code == 404:
                return ConnectivityTestResult(
                    ok=False,
                    message_zh=f"路由或模型不存在（404），请确认 Base URL 与模型名“{mdl}”是否已在网关中配置。",
                    latency_ms=latency_ms,
                    available_models=available,
                )
            snippet = resp.text[:160].replace("\n", " ")
            return ConnectivityTestResult(
                ok=False,
                message_zh=f"服务端返回 HTTP {resp.status_code}：{snippet}",
                latency_ms=latency_ms,
                available_models=available,
            )
        except httpx.TimeoutException:
            return ConnectivityTestResult(
                ok=False,
                message_zh="连接超时（>22s），请检查网关服务是否已启动及网络是否可达。",
                available_models=available,
            )
        except Exception as exc:
            return ConnectivityTestResult(
                ok=False,
                message_zh=f"无法连接到接口：{exc}",
                available_models=available,
            )

    def register_mechanism_provider(self, provider: MechanismProvider) -> None:
        self._external_mechanism_provider = provider

    def register_synthesis_provider(self, provider: SynthesisProvider) -> None:
        self._external_synthesis_provider = provider

    @property
    def mechanism_provider(self) -> MechanismProvider | None:
        if self._config.mode == "llm_hybrid":
            return self._external_mechanism_provider
        return None

    @property
    def synthesis_provider(self) -> SynthesisProvider | None:
        if self._config.mode == "llm_hybrid":
            return self._external_synthesis_provider
        return None


PROVIDER_REGISTRY = ProviderRegistry()

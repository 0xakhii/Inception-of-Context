"""Local-only Ollama HTTP client with strict URL safety validation."""

from __future__ import annotations

import ipaddress
import threading
from typing import Any
from urllib.parse import urlparse

import httpx

_ALLOWED_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "ollama", "host.docker.internal"})


def validate_local_ollama_url(url: str) -> str:
    """Ensure Ollama URL points strictly to localhost or an internal Docker/private host."""
    cleaned = url.strip().rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"Invalid Ollama URL: {url}")

    host = parsed.hostname.lower()
    if host in _ALLOWED_LOCAL_HOSTS:
        return cleaned

    try:
        ip = ipaddress.ip_address(host)
        if ip.is_loopback or ip.is_private or ip.is_link_local:
            return cleaned
        raise ValueError(f"Refusing non-local Ollama IP address: {host}")
    except ValueError as exc:
        # Not an IP literal: allow single-label internal Docker Compose service hostnames only.
        if "." not in host and "Refusing non-local" not in str(exc):
            return cleaned
        raise ValueError(
            f"Remote LLM hosts are forbidden (local-only constraint): {url}"
        ) from exc


class OllamaClient:
    """Synchronous httpx client for local Ollama inference and model checks."""

    def __init__(
        self,
        base_url: str = "http://ollama:11434",
        timeout_seconds: float = 180.0,
    ) -> None:
        self.base_url = validate_local_ollama_url(base_url)
        self.timeout_seconds = timeout_seconds
        self._lock = threading.Lock()
        self._known_models: set[str] = set()

    def _client(self) -> httpx.Client:
        return httpx.Client(
            base_url=self.base_url,
            timeout=httpx.Timeout(connect=5.0, read=self.timeout_seconds, write=15.0, pool=5.0),
        )

    def list_models(self) -> list[str]:
        """Return model names currently stored in the local Ollama daemon."""
        with self._client() as client:
            resp = client.get("/api/tags")
            resp.raise_for_status()
            payload = resp.json()
        models = [
            str(item.get("name", ""))
            for item in payload.get("models", [])
            if item.get("name")
        ]
        with self._lock:
            self._known_models = set(models)
        return models

    def health(self) -> dict[str, Any]:
        """Check whether Ollama is reachable and return cached/current local models."""
        try:
            models = self.list_models()
            return {"reachable": True, "url": self.base_url, "models": models}
        except Exception as exc:
            return {"reachable": False, "url": self.base_url, "models": [], "error": str(exc)}

    def ensure_model(self, model: str) -> None:
        """Pull model into the local Ollama daemon only if not already present."""
        normalized = model if ":" in model else f"{model}:latest"
        with self._lock:
            if model in self._known_models or normalized in self._known_models:
                return

        models = self.list_models()
        if model in models or normalized in models:
            return

        with self._client() as client:
            resp = client.post(
                "/api/pull",
                json={"model": model, "stream": False},
                timeout=httpx.Timeout(connect=10.0, read=600.0, write=30.0, pool=10.0),
            )
            resp.raise_for_status()

        with self._lock:
            self._known_models.add(model)

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        num_ctx: int = 4096,
        format_json: bool = False,
        ensure_pulled: bool = True,
    ) -> str:
        """Send a non-streaming local /api/chat request and return assistant text."""
        if ensure_pulled:
            self.ensure_model(model)

        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_ctx": num_ctx,
            },
        }
        if format_json:
            body["format"] = "json"

        with self._client() as client:
            resp = client.post("/api/chat", json=body)
            resp.raise_for_status()
            data = resp.json()

        message = data.get("message") or {}
        return str(message.get("content", "")).strip()

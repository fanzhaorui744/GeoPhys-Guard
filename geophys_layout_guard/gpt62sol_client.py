"""Unified streaming async/sync client for OpenAI-Compatible API (`gpt-6.2-sol`) with .env loading & retries."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import httpx

DEFAULT_ENV_PATH = Path.home() / ".env"


def load_vulcan_credentials(env_path: Path = DEFAULT_ENV_PATH) -> Dict[str, str]:
    """Load OPENAI_API_KEY, OPENAI_BASE_URL, OPENAI_MODEL from .env with os.environ override."""
    vals: Dict[str, str] = {}
    if env_path.exists():
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k:
                vals[k] = v

    api_key = os.environ.get("OPENAI_API_KEY") or vals.get("OPENAI_API_KEY", "")
    base_url = (os.environ.get("OPENAI_BASE_URL") or vals.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
    model = os.environ.get("OPENAI_MODEL") or vals.get("OPENAI_MODEL") or "gpt-6.2-sol"
    if not api_key:
        raise RuntimeError(f"OPENAI_API_KEY not found in environment or {env_path}")
    return {
        "api_key": api_key,
        "base_url": base_url,
        "model": model,
    }


def mask_key(key: str) -> str:
    """Return safe masked representation of an API key."""
    if not key or len(key) < 10:
        return "sk-****"
    return f"{key[:3]}****...{key[-4:]}"


def encode_image_data_url(image_path: str | Path) -> str:
    """Encode local PNG/JPEG file to a base64 data URI."""
    p = Path(image_path)
    ext = p.suffix.lower().lstrip(".")
    mime = "image/jpeg" if ext in ("jpg", "jpeg") else "image/png"
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def build_messages(
    prompt: Union[str, List[Dict[str, Any]]],
    *,
    system_prompt: Optional[str] = None,
    image_paths: Optional[Sequence[str | Path]] = None,
) -> List[Dict[str, Any]]:
    """Build OpenAI Chat Completions message list from text, multimodal images, or prebuilt messages."""
    if isinstance(prompt, list):
        if system_prompt and (not prompt or prompt[0].get("role") != "system"):
            return [{"role": "system", "content": system_prompt}, *prompt]
        return list(prompt)

    msgs: List[Dict[str, Any]] = []
    if system_prompt:
        msgs.append({"role": "system", "content": system_prompt})

    if image_paths:
        content: List[Dict[str, Any]] = [{"type": "text", "text": str(prompt)}]
        for ip in image_paths:
            content.append({"type": "image_url", "image_url": {"url": encode_image_data_url(ip)}})
        msgs.append({"role": "user", "content": content})
    else:
        msgs.append({"role": "user", "content": str(prompt)})
    return msgs


@dataclass
class ChatCompletionResult:
    """Structured result and token/latency telemetry from a streaming OpenAI-Compatible API request."""

    text: str
    latency_s: float
    model: str
    reasoning_effort: Optional[str]
    usage: Dict[str, Any] = field(default_factory=dict)
    attempts: int = 1

    @property
    def prompt_tokens(self) -> int:
        return int(self.usage.get("prompt_tokens") or 0)

    @property
    def completion_tokens(self) -> int:
        return int(self.usage.get("completion_tokens") or 0)

    @property
    def reasoning_tokens(self) -> int:
        det = self.usage.get("completion_tokens_details") or {}
        return int(det.get("reasoning_tokens") or 0)

    @property
    def cached_tokens(self) -> int:
        det = self.usage.get("prompt_tokens_details") or {}
        return int(det.get("cached_tokens") or 0)


def _parse_sse_line(raw_line: str, chunks: List[str]) -> Tuple[bool, Optional[Dict[str, Any]]]:
    """Parse one SSE line; returns `(done_flag, usage_or_none)`."""
    line = raw_line.strip()
    if not line or not line.startswith("data:"):
        return False, None
    payload = line[5:].strip()
    if payload == "[DONE]":
        return True, None
    obj = json.loads(payload)
    usage = obj.get("usage")
    for ch in obj.get("choices", []):
        delta = ch.get("delta") or {}
        txt = delta.get("content")
        if txt:
            chunks.append(txt)
    return False, usage


class AsyncVulcanClient:
    """Async streaming client for OpenAI-Compatible API (`gpt-6.2-sol`) with semaphore concurrency & backoff."""

    def __init__(
        self,
        *,
        env_path: Path = DEFAULT_ENV_PATH,
        model: Optional[str] = None,
        timeout_s: float = 120.0,
        max_retries: int = 6,
        concurrency: int = 10,
    ) -> None:
        creds = load_vulcan_credentials(env_path)
        self._api_key = creds["api_key"]
        self.base_url = creds["base_url"]
        self.endpoint = f"{self.base_url}/chat/completions"
        self.default_model = model or creds["model"]
        self.timeout_s = max(float(timeout_s), 240.0)
        self.max_retries = max(int(max_retries), 10)
        self._sem = asyncio.Semaphore(max(1, int(concurrency)))
        self._client: Optional[httpx.AsyncClient] = None

    async def __aenter__(self) -> "AsyncVulcanClient":
        limits = httpx.Limits(max_connections=32, max_keepalive_connections=8, keepalive_expiry=15.0)
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(self.timeout_s, connect=30.0), limits=limits)
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "User-Agent": "Mozilla/5.0",
        }

    async def chat(
        self,
        prompt: Union[str, List[Dict[str, Any]]],
        *,
        system_prompt: Optional[str] = None,
        image_paths: Optional[Sequence[str | Path]] = None,
        model: Optional[str] = None,
        reasoning_effort: Optional[str] = "high",
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> ChatCompletionResult:
        if self._client is None:
            raise RuntimeError("Use `async with AsyncVulcanClient() as client:`")

        mdl = model or self.default_model
        messages = build_messages(prompt, system_prompt=system_prompt, image_paths=image_paths)
        body: Dict[str, Any] = {
            "model": mdl,
            "stream": True,
            "messages": messages,
        }
        if reasoning_effort:
            body["reasoning_effort"] = reasoning_effort
        if temperature is not None:
            body["temperature"] = float(temperature)
        if top_p is not None:
            body["top_p"] = float(top_p)
        if max_tokens is not None:
            body["max_tokens"] = int(max_tokens)

        last_err: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                async with self._sem:
                    t0 = time.perf_counter()
                    chunks: List[str] = []
                    usage: Dict[str, Any] = {}
                    if attempt >= 3:
                        async with httpx.AsyncClient(timeout=httpx.Timeout(self.timeout_s, connect=30.0)) as tmp_client:
                            async with tmp_client.stream("POST", self.endpoint, headers=self._headers(), json=body) as resp:
                                if resp.status_code != 200:
                                    err_bytes = await resp.aread()
                                    err_txt = err_bytes.decode("utf-8", errors="ignore")[:400]
                                    if resp.status_code in (429, 500, 502, 503, 504):
                                        raise RuntimeError(f"HTTP {resp.status_code}: {err_txt}")
                                    raise ValueError(f"HTTP {resp.status_code}: {err_txt}")
                                async for raw_line in resp.aiter_lines():
                                    done, u = _parse_sse_line(raw_line, chunks)
                                    if u:
                                        usage = u
                                    if done:
                                        break
                    else:
                        async with self._client.stream("POST", self.endpoint, headers=self._headers(), json=body) as resp:
                            if resp.status_code != 200:
                                err_bytes = await resp.aread()
                                err_txt = err_bytes.decode("utf-8", errors="ignore")[:400]
                                if resp.status_code in (429, 500, 502, 503, 504):
                                    raise RuntimeError(f"HTTP {resp.status_code}: {err_txt}")
                                raise ValueError(f"HTTP {resp.status_code}: {err_txt}")
                            async for raw_line in resp.aiter_lines():
                                done, u = _parse_sse_line(raw_line, chunks)
                                if u:
                                    usage = u
                                if done:
                                    break
                    dt = time.perf_counter() - t0
                    text = "".join(chunks)
                    if not text.strip():
                        raise RuntimeError("Empty streaming response text")
                    return ChatCompletionResult(
                        text=text,
                        latency_s=dt,
                        model=mdl,
                        reasoning_effort=reasoning_effort,
                        usage=usage,
                        attempts=attempt,
                    )
            except ValueError:
                raise
            except Exception as exc:
                last_err = exc
                if attempt >= self.max_retries:
                    break
                delay = min(40.0, float(2 ** min(attempt - 1, 6))) + random.uniform(0.2, 1.2)
                await asyncio.sleep(delay)

        raise RuntimeError(f"AsyncVulcanClient failed after {self.max_retries} attempts: {type(last_err).__name__}: {last_err}")


class VulcanClient:
    """Synchronous streaming client for OpenAI-Compatible API (`gpt-6.2-sol`) and GeoPhysPlugin compatibility."""

    def __init__(
        self,
        *,
        env_path: Path = DEFAULT_ENV_PATH,
        model: Optional[str] = None,
        timeout_s: float = 120.0,
        max_retries: int = 6,
    ) -> None:
        creds = load_vulcan_credentials(env_path)
        self._api_key = creds["api_key"]
        self.base_url = creds["base_url"]
        self.endpoint = f"{self.base_url}/chat/completions"
        self.default_model = model or creds["model"]
        self.timeout_s = float(timeout_s)
        self.max_retries = int(max_retries)
        self._client = httpx.Client(timeout=httpx.Timeout(self.timeout_s, connect=20.0))

    def close(self) -> None:
        self._client.close()

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "User-Agent": "Mozilla/5.0",
        }

    def chat(
        self,
        prompt: Union[str, List[Dict[str, Any]]],
        *,
        system_prompt: Optional[str] = None,
        image_paths: Optional[Sequence[str | Path]] = None,
        model: Optional[str] = None,
        reasoning_effort: Optional[str] = "high",
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> ChatCompletionResult:
        mdl = model or self.default_model
        messages = build_messages(prompt, system_prompt=system_prompt, image_paths=image_paths)
        body: Dict[str, Any] = {
            "model": mdl,
            "stream": True,
            "messages": messages,
        }
        if reasoning_effort:
            body["reasoning_effort"] = reasoning_effort
        if temperature is not None:
            body["temperature"] = float(temperature)
        if top_p is not None:
            body["top_p"] = float(top_p)
        if max_tokens is not None:
            body["max_tokens"] = int(max_tokens)

        last_err: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                t0 = time.perf_counter()
                chunks: List[str] = []
                usage: Dict[str, Any] = {}
                with self._client.stream("POST", self.endpoint, headers=self._headers(), json=body) as resp:
                    if resp.status_code != 200:
                        err_txt = resp.read().decode("utf-8", errors="ignore")[:400]
                        if resp.status_code in (429, 500, 502, 503, 504):
                            raise RuntimeError(f"HTTP {resp.status_code}: {err_txt}")
                        raise ValueError(f"HTTP {resp.status_code}: {err_txt}")
                    for raw_line in resp.iter_lines():
                        done, u = _parse_sse_line(raw_line, chunks)
                        if u:
                            usage = u
                        if done:
                            break
                dt = time.perf_counter() - t0
                text = "".join(chunks)
                if not text.strip():
                    raise RuntimeError("Empty streaming response text")
                return ChatCompletionResult(
                    text=text,
                    latency_s=dt,
                    model=mdl,
                    reasoning_effort=reasoning_effort,
                    usage=usage,
                    attempts=attempt,
                )
            except ValueError:
                raise
            except Exception as exc:
                last_err = exc
                if attempt >= self.max_retries:
                    break
                delay = min(40.0, float(2 ** min(attempt - 1, 6))) + random.uniform(0.2, 1.2)
                time.sleep(delay)

        raise RuntimeError(f"VulcanClient failed after {self.max_retries} attempts: {type(last_err).__name__}: {last_err}")


def make_plugin_generator(
    client: VulcanClient,
    *,
    system_prompt: Optional[str] = None,
    reasoning_effort: str = "high",
    model: Optional[str] = None,
    telemetry_sink: Optional[List[Dict[str, Any]]] = None,
) -> Callable[..., Tuple[str, float]]:
    """Wrap `VulcanClient` as a `GeoPhysPlugin`-compatible generator `(prompt, *, do_sample, temperature, top_p, top_k)`."""

    def _gen(
        prompt: Any,
        *,
        do_sample: bool = False,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
    ) -> Tuple[str, float]:
        _ = top_k
        temp_arg = temperature if do_sample else None
        top_p_arg = top_p if (do_sample and top_p is not None) else None
        res = client.chat(
            prompt,
            system_prompt=system_prompt,
            model=model,
            reasoning_effort=reasoning_effort,
            temperature=temp_arg,
            top_p=top_p_arg,
        )
        if telemetry_sink is not None:
            telemetry_sink.append(
                {
                    "latency_s": round(res.latency_s, 4),
                    "prompt_tokens": res.prompt_tokens,
                    "completion_tokens": res.completion_tokens,
                    "reasoning_tokens": res.reasoning_tokens,
                    "cached_tokens": res.cached_tokens,
                    "attempts": res.attempts,
                }
            )
        return res.text, res.latency_s

    return _gen

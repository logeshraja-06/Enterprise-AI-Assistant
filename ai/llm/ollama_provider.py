"""Local HTTP Ollama runtime provider (no LangChain, zero external API calls)."""

import codecs
import json
import threading
import time
from typing import Any, Dict, Iterator, List, Optional

import httpx

from ai.llm.config import (
    DEFAULT_OLLAMA_BASE_URL,
    GenerationParameters,
    validate_localhost_url,
)
from ai.llm.models import LLMModelMetadata
from ai.llm.provider import BaseLLMProvider, LLMProviderError


def ns_to_ms(ns: Optional[int]) -> Optional[float]:
    if ns is None:
        return None
    return round(float(ns) / 1_000_000.0, 3)


def compute_tok_per_sec(tokens: Optional[int], duration_ns: Optional[int]) -> Optional[float]:
    if not tokens or not duration_ns or duration_ns <= 0:
        return None
    return round(float(tokens) / (float(duration_ns) / 1_000_000_000.0), 2)


def _split_name_tag(model_name: str) -> tuple[str, str]:
    if ":" in model_name:
        base, tag = model_name.split(":", 1)
        return base, tag
    return model_name, "latest"


def _parse_params_billions(param_str: Optional[str]) -> Optional[float]:
    if not param_str:
        return None
    cleaned = param_str.strip().upper()
    try:
        if cleaned.endswith("B"):
            return round(float(cleaned[:-1]), 2)
        if cleaned.endswith("M"):
            return round(float(cleaned[:-1]) / 1000.0, 3)
    except ValueError:
        return None
    return None


def _extract_license_summary(license_text: Optional[str]) -> Optional[str]:
    if not license_text or not isinstance(license_text, str):
        return None
    first_lines = [line.strip() for line in license_text.splitlines() if line.strip()][:2]
    joined = " ".join(first_lines)
    if "Apache" in license_text:
        return "Apache License 2.0 (see model modelfile)"
    if "MIT" in license_text:
        return "MIT License"
    if "Llama" in license_text and "Community" in license_text:
        return "Llama Community License"
    return joined[:120] if joined else None


def classify_placement(size_bytes: Optional[int], vram_bytes: Optional[int]) -> str:
    if not size_bytes or size_bytes <= 0:
        return "unloaded"
    vram = int(vram_bytes or 0)
    if vram >= size_bytes:
        return "gpu"
    if vram == 0:
        return "cpu"
    return "hybrid"


class OllamaProvider(BaseLLMProvider):
    """Concrete local-only Ollama REST provider via httpx."""

    provider_name = "ollama"

    def __init__(
        self,
        base_url: str = DEFAULT_OLLAMA_BASE_URL,
        request_timeout_seconds: float = 120.0,
    ) -> None:
        self.base_url = validate_localhost_url(base_url)
        self.request_timeout_seconds = float(request_timeout_seconds)

    def _client(self, read_timeout: Optional[float] = None) -> httpx.Client:
        timeout = httpx.Timeout(
            connect=5.0,
            read=read_timeout if read_timeout is not None else self.request_timeout_seconds,
            write=15.0,
            pool=5.0,
        )
        return httpx.Client(base_url=self.base_url, timeout=timeout)

    def _handle_http_error(self, exc: Exception, context: str) -> LLMProviderError:
        if isinstance(exc, LLMProviderError):
            return exc
        if isinstance(exc, httpx.ConnectError):
            return LLMProviderError(
                "OLLAMA_UNAVAILABLE",
                f"Local Ollama runtime at {self.base_url} is not reachable ({context}). "
                "Verify Ollama is installed and running (`ollama serve`).",
                status_code=503,
            )
        if isinstance(exc, httpx.TimeoutException):
            return LLMProviderError(
                "LLM_REQUEST_TIMEOUT",
                f"Ollama request timed out after {self.request_timeout_seconds}s during {context}.",
                status_code=504,
            )
        if isinstance(exc, httpx.HTTPStatusError):
            status = exc.response.status_code
            body = ""
            try:
                err_json = exc.response.json()
                body = err_json.get("error") or str(err_json)
            except Exception:
                body = exc.response.text[:300]
            if status == 404 or "not found" in body.lower():
                return LLMProviderError(
                    "LLM_MODEL_NOT_FOUND",
                    f"Requested model is not installed locally in Ollama: {body}",
                    status_code=404,
                )
            return LLMProviderError(
                "OLLAMA_HTTP_ERROR",
                f"Ollama returned HTTP {status} during {context}: {body}",
                status_code=502 if status >= 500 else status,
            )
        return LLMProviderError("OLLAMA_CLIENT_ERROR", f"Ollama {context} failed: {exc}", status_code=502)

    def health_check(self) -> Dict[str, Any]:
        started = time.perf_counter()
        try:
            with self._client(read_timeout=5.0) as client:
                ver_resp = client.get("/api/version")
                ver_resp.raise_for_status()
                ver_data = ver_resp.json()
                tags_resp = client.get("/api/tags")
                tags_resp.raise_for_status()
                models_count = len(tags_resp.json().get("models", []))
                ps_resp = client.get("/api/ps")
                ps_resp.raise_for_status()
                running_models = ps_resp.json().get("models", [])
            return {
                "available": True,
                "provider": self.provider_name,
                "base_url": self.base_url,
                "version": ver_data.get("version"),
                "installed_models_count": models_count,
                "loaded_models_count": len(running_models),
                "latency_ms": round((time.perf_counter() - started) * 1000, 2),
                "error": None,
            }
        except Exception as exc:
            err = self._handle_http_error(exc, "health_check")
            return {
                "available": False,
                "provider": self.provider_name,
                "base_url": self.base_url,
                "version": None,
                "installed_models_count": 0,
                "loaded_models_count": 0,
                "latency_ms": round((time.perf_counter() - started) * 1000, 2),
                "error": err.message,
            }

    def list_running_models(self) -> List[Dict[str, Any]]:
        try:
            with self._client(read_timeout=10.0) as client:
                resp = client.get("/api/ps")
                resp.raise_for_status()
                raw_models = resp.json().get("models", [])
            out: List[Dict[str, Any]] = []
            for m in raw_models:
                total_sz = m.get("size")
                vram_sz = m.get("size_vram")
                ram_sz = max(0, int(total_sz or 0) - int(vram_sz or 0)) if total_sz is not None else None
                out.append(
                    {
                        "name": m.get("name"),
                        "model": m.get("model") or m.get("name"),
                        "digest": m.get("digest"),
                        "size_bytes": total_sz,
                        "size_vram_bytes": vram_sz,
                        "size_ram_bytes": ram_sz,
                        "placement": classify_placement(total_sz, vram_sz),
                        "context_length": m.get("context_length"),
                        "expires_at": m.get("expires_at"),
                        "details": m.get("details") or {},
                    }
                )
            return out
        except Exception as exc:
            raise self._handle_http_error(exc, "list_running_models") from exc

    def list_models(self) -> List[LLMModelMetadata]:
        try:
            with self._client(read_timeout=10.0) as client:
                resp = client.get("/api/tags")
                resp.raise_for_status()
                raw_models = resp.json().get("models", [])
            running = {r["name"]: r for r in self.list_running_models()}
            results: List[LLMModelMetadata] = []
            for m in raw_models:
                model_id = m.get("name", "")
                base, tag = _split_name_tag(model_id)
                details = m.get("details") or {}
                size_bytes = m.get("size")
                run_info = running.get(model_id)
                param_str = details.get("parameter_size")
                results.append(
                    LLMModelMetadata(
                        model_id=model_id,
                        name=base,
                        tag=tag,
                        digest=m.get("digest"),
                        size_bytes=size_bytes,
                        size_gb=round(size_bytes / (1024**3), 3) if size_bytes else None,
                        family=details.get("family"),
                        architecture=details.get("family"),
                        parameter_count=param_str,
                        parameter_count_billions=_parse_params_billions(param_str),
                        quantization_format=details.get("quantization_level"),
                        loaded=run_info is not None,
                        placement=run_info["placement"] if run_info else "unloaded",
                        vram_bytes=run_info["size_vram_bytes"] if run_info else None,
                        ram_bytes=run_info["size_ram_bytes"] if run_info else None,
                        expires_at=run_info["expires_at"] if run_info else None,
                        details=details,
                    )
                )
            return results
        except Exception as exc:
            raise self._handle_http_error(exc, "list_models") from exc

    def show_model(self, model_id: str) -> LLMModelMetadata:
        try:
            tags_models = {m.model_id: m for m in self.list_models()}
            base_meta = tags_models.get(model_id)
            with self._client(read_timeout=15.0) as client:
                resp = client.post("/api/show", json={"model": model_id, "verbose": False})
                resp.raise_for_status()
                info = resp.json()

            details = info.get("details") or (base_meta.details if base_meta else {})
            model_info = info.get("model_info") or {}
            arch = model_info.get("general.architecture") or details.get("family")
            ctx_len = None
            for k, v in model_info.items():
                if k.endswith(".context_length") and isinstance(v, int):
                    ctx_len = v
                    break

            param_count_exact = model_info.get("general.parameter_count")
            param_b = (
                round(param_count_exact / 1e9, 2)
                if isinstance(param_count_exact, int)
                else _parse_params_billions(details.get("parameter_size"))
            )
            base, tag = _split_name_tag(model_id)
            template_str = info.get("template")
            return LLMModelMetadata(
                model_id=model_id,
                name=base,
                tag=tag,
                digest=base_meta.digest if base_meta else None,
                size_bytes=base_meta.size_bytes if base_meta else None,
                size_gb=base_meta.size_gb if base_meta else None,
                family=details.get("family"),
                architecture=arch,
                parameter_count=details.get("parameter_size") or (f"{param_b}B" if param_b else None),
                parameter_count_billions=param_b,
                quantization_format=details.get("quantization_level"),
                model_context_length=ctx_len,
                effective_runtime_context=min(ctx_len, 4096) if ctx_len else 4096,
                capabilities=list(info.get("capabilities") or ["completion"]),
                license_name=_extract_license_summary(info.get("license")),
                template_preview=(template_str[:400] if isinstance(template_str, str) else None),
                loaded=base_meta.loaded if base_meta else False,
                placement=base_meta.placement if base_meta else "unloaded",
                vram_bytes=base_meta.vram_bytes if base_meta else None,
                ram_bytes=base_meta.ram_bytes if base_meta else None,
                expires_at=base_meta.expires_at if base_meta else None,
                details={
                    **details,
                    "general_parameter_count": param_count_exact,
                    "attention_head_count": model_info.get(f"{arch}.attention.head_count") if arch else None,
                    "attention_head_count_kv": model_info.get(f"{arch}.attention.head_count_kv") if arch else None,
                    "block_count": model_info.get(f"{arch}.block_count") if arch else None,
                    "embedding_length": model_info.get(f"{arch}.embedding_length") if arch else None,
                    "feed_forward_length": model_info.get(f"{arch}.feed_forward_length") if arch else None,
                    "rope_freq_base": model_info.get(f"{arch}.rope.freq_base") if arch else None,
                },
            )
        except Exception as exc:
            raise self._handle_http_error(exc, f"show_model({model_id})") from exc

    def load_model(
        self,
        model_id: str,
        keep_alive: str = "5m",
        num_ctx: int = 4096,
    ) -> Dict[str, Any]:
        started = time.perf_counter()
        try:
            with self._client(read_timeout=180.0) as client:
                resp = client.post(
                    "/api/generate",
                    json={
                        "model": model_id,
                        "prompt": "",
                        "stream": False,
                        "keep_alive": keep_alive,
                        "options": {"num_ctx": int(num_ctx)},
                    },
                )
                resp.raise_for_status()
                data = resp.json()
            running = {r["name"]: r for r in self.list_running_models()}
            run_info = running.get(model_id)
            return {
                "model_id": model_id,
                "loaded": True,
                "load_duration_ms": ns_to_ms(data.get("load_duration")),
                "wall_time_ms": round((time.perf_counter() - started) * 1000, 2),
                "placement": run_info["placement"] if run_info else "unknown",
                "vram_bytes": run_info["size_vram_bytes"] if run_info else None,
                "ram_bytes": run_info["size_ram_bytes"] if run_info else None,
                "keep_alive": keep_alive,
            }
        except Exception as exc:
            raise self._handle_http_error(exc, f"load_model({model_id})") from exc

    def unload_model(self, model_id: str) -> Dict[str, Any]:
        started = time.perf_counter()
        try:
            with self._client(read_timeout=30.0) as client:
                resp = client.post(
                    "/api/generate",
                    json={"model": model_id, "prompt": "", "stream": False, "keep_alive": 0},
                )
                resp.raise_for_status()
            running = [r["name"] for r in self.list_running_models()]
            return {
                "model_id": model_id,
                "unloaded": model_id not in running,
                "wall_time_ms": round((time.perf_counter() - started) * 1000, 2),
            }
        except Exception as exc:
            raise self._handle_http_error(exc, f"unload_model({model_id})") from exc

    def chat(
        self,
        model_id: str,
        messages: List[Dict[str, str]],
        params: GenerationParameters,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        if cancel_event and cancel_event.is_set():
            raise LLMProviderError("GENERATION_CANCELLED", "Generation cancelled before start.", 499)
        try:
            payload = {
                "model": model_id,
                "messages": messages,
                "stream": False,
                "keep_alive": params.keep_alive,
                "options": params.to_ollama_options(),
            }
            with self._client() as client:
                resp = client.post("/api/chat", json=payload)
                resp.raise_for_status()
                data = resp.json()
            msg = data.get("message") or {}
            return {
                "content": msg.get("content", ""),
                "done_reason": data.get("done_reason"),
                "prompt_eval_count": data.get("prompt_eval_count"),
                "eval_count": data.get("eval_count"),
                "total_duration_ms": ns_to_ms(data.get("total_duration")),
                "load_duration_ms": ns_to_ms(data.get("load_duration")),
                "prompt_eval_duration_ms": ns_to_ms(data.get("prompt_eval_duration")),
                "eval_duration_ms": ns_to_ms(data.get("eval_duration")),
                "prompt_tokens_per_sec": compute_tok_per_sec(
                    data.get("prompt_eval_count"), data.get("prompt_eval_duration")
                ),
                "generation_tokens_per_sec": compute_tok_per_sec(
                    data.get("eval_count"), data.get("eval_duration")
                ),
            }
        except Exception as exc:
            raise self._handle_http_error(exc, f"chat({model_id})") from exc

    def stream_chat(
        self,
        model_id: str,
        messages: List[Dict[str, str]],
        params: GenerationParameters,
        cancel_event: Optional[threading.Event] = None,
    ) -> Iterator[Dict[str, Any]]:
        """
        Stream NDJSON objects from Ollama /api/chat safely:
        - Uses incremental UTF-8 decoder so multi-byte characters split across TCP frames decode cleanly
        - Buffers partial lines until `\n` before JSON parsing
        - Checks `cancel_event` continuously to terminate upstream TCP stream immediately
        """
        payload = {
            "model": model_id,
            "messages": messages,
            "stream": True,
            "keep_alive": params.keep_alive,
            "options": params.to_ollama_options(),
        }
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        text_buf = ""

        try:
            with self._client() as client:
                with client.stream("POST", "/api/chat", json=payload) as resp:
                    resp.raise_for_status()
                    for raw_bytes in resp.iter_bytes():
                        if cancel_event and cancel_event.is_set():
                            return
                        if not raw_bytes:
                            continue
                        text_buf += decoder.decode(raw_bytes, final=False)
                        while "\n" in text_buf:
                            line, text_buf = text_buf.split("\n", 1)
                            clean_line = line.strip()
                            if not clean_line:
                                continue
                            obj = json.loads(clean_line)
                            if obj.get("error"):
                                raise LLMProviderError("OLLAMA_STREAM_ERROR", str(obj["error"]), 502)
                            yield obj
                    # Flush any remaining buffered UTF-8 / NDJSON line at EOF
                    text_buf += decoder.decode(b"", final=True)
                    if text_buf.strip():
                        obj = json.loads(text_buf.strip())
                        if obj.get("error"):
                            raise LLMProviderError("OLLAMA_STREAM_ERROR", str(obj["error"]), 502)
                        yield obj
        except Exception as exc:
            if cancel_event and cancel_event.is_set():
                return
            raise self._handle_http_error(exc, f"stream_chat({model_id})") from exc

    def generate(
        self,
        model_id: str,
        prompt: str,
        system: Optional[str],
        params: GenerationParameters,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        messages: List[Dict[str, str]] = []
        if system and system.strip():
            messages.append({"role": "system", "content": system.strip()})
        messages.append({"role": "user", "content": prompt})
        return self.chat(model_id=model_id, messages=messages, params=params, cancel_event=cancel_event)


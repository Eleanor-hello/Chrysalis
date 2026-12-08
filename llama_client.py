# -*- coding: utf-8 -*-
"""Minimal OpenAI-compatible client for a local llama.cpp server.

Supports both streamed final generation (``stream_chat``) and fast non-streamed
router calls (``complete_chat``) with explicit ``enable_thinking`` control and
thread-safe request cancellation.
"""
from __future__ import annotations

import json
import math
import re
import threading
from dataclasses import dataclass
from typing import Iterator, Sequence
from urllib.parse import urlparse

try:
    import requests
except ImportError:
    requests = None  # type: ignore[assignment]

DEFAULT_BASE_URL = "http://127.0.0.1:8080"
DEFAULT_SYSTEM_PROMPT = "Ты — полезный ассистент. Отвечай на языке пользователя."


def _require_requests() -> None:
    if requests is None:
        raise LlamaCppError(
            "Библиотека requests не установлена. Установите её командой: pip install requests"
        )


class LlamaCppError(RuntimeError):
    """A readable error returned by the llama.cpp server or transport."""


class LlamaCppCancelled(LlamaCppError):
    """The request was stopped by the user."""


@dataclass(frozen=True)
class LlamaSettings:
    base_url: str = DEFAULT_BASE_URL
    api_key: str = ""
    model: str = ""
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    temperature: float = 0.7
    enable_thinking: bool = False
    connect_timeout: float = 5.0
    read_timeout: float = 600.0


@dataclass(frozen=True)
class StreamEvent:
    """One streamed piece of an assistant answer.

    ``kind`` is ``"content"`` for the visible answer and ``"reasoning"`` for
    models that expose a separate chain-of-thought channel.
    """

    kind: str
    text: str


def normalize_base_url(value: str) -> str:
    """Return a clean http(s) base URL without a trailing slash."""
    value = (value or "").strip().rstrip("/")
    if not value:
        value = DEFAULT_BASE_URL
    if "://" not in value:
        value = "http://" + value
    parsed = urlparse(value)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("URL сервера должен начинаться с http:// или https://")
    return value


def auth_headers(api_key: str, accept: str = "text/event-stream") -> dict[str, str]:
    headers = {"Accept": accept, "Content-Type": "application/json"}
    if api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"
    return headers


def build_user_content(text: str, image_data_url: str | None = None):
    """Build a user message content value for text and/or one image."""
    text = (text or "").strip()
    if not image_data_url:
        return text

    parts: list[dict] = []
    if text:
        parts.append({"type": "text", "text": text})
    parts.append({"type": "image_url", "image_url": {"url": image_data_url}})
    return parts


def _connection_detail(base_url: str) -> str:
    return (
        f"Нет соединения с llama.cpp по адресу {base_url}. "
        "Запустите сервер: start_servers.bat chat"
    )


def _format_http_error(response: requests.Response) -> str:
    body = (response.text or "").strip()
    try:
        payload = response.json()
    except ValueError:
        payload = None

    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict):
            body = str(error.get("message") or error)
        elif isinstance(error, str):
            body = error
        elif payload.get("message"):
            body = str(payload["message"])

    body = " ".join(body.split())
    if len(body) > 1200:
        body = body[:1200] + "…"
    if not body:
        body = response.reason or "пустой ответ сервера"
    return f"llama.cpp вернул HTTP {response.status_code}: {body}"


def check_health(
    base_url: str,
    api_key: str = "",
    timeout: float = 2.5,
) -> tuple[bool, str]:
    """Check whether a llama.cpp server is ready."""
    if requests is None:
        return False, "Библиотека requests не установлена (pip install requests)"
    try:
        base_url = normalize_base_url(base_url)
    except ValueError as exc:
        return False, str(exc)

    headers = {"Accept": "application/json"}
    if api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"

    health_url = f"{base_url}/health"
    try:
        response = requests.get(health_url, headers=headers, timeout=timeout)
    except requests.exceptions.Timeout:
        return False, f"Сервер не ответил за {timeout:g} с: {base_url}"
    except requests.exceptions.ConnectionError:
        return False, _connection_detail(base_url)
    except requests.RequestException as exc:
        return False, f"Ошибка соединения: {exc}"

    if response.status_code == 404:
        try:
            models = requests.get(
                f"{base_url}/v1/models", headers=headers, timeout=timeout
            )
        except requests.RequestException as exc:
            return False, f"Ошибка соединения: {exc}"
        if models.status_code == 200:
            return True, "Подключено"
        return False, _format_http_error(models)

    if response.status_code != 200:
        return False, _format_http_error(response)

    try:
        payload = response.json()
    except ValueError:
        return True, "Подключено"

    status = str(payload.get("status", "")).lower() if isinstance(payload, dict) else ""
    if status in {"", "ok", "ready"}:
        return True, "Подключено"
    if status in {"loading", "starting"}:
        return False, "Сервер загружает модель…"
    return False, f"Статус сервера: {status or response.status_code}"


def list_models(
    base_url: str,
    api_key: str = "",
    timeout: float = 5.0,
) -> list[str]:
    """Return model ids from ``/v1/models``; empty list on any error."""
    if requests is None:
        return []
    try:
        base_url = normalize_base_url(base_url)
    except ValueError:
        return []

    headers = {"Accept": "application/json"}
    if api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"

    try:
        response = requests.get(
            f"{base_url}/v1/models", headers=headers, timeout=timeout
        )
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError):
        return []

    items = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(items, list):
        items = payload.get("models") if isinstance(payload, dict) else None
    if not isinstance(items, list):
        return []

    result: list[str] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        model_id = item.get("id") or item.get("model") or item.get("name")
        if model_id and str(model_id) not in result:
            result.append(str(model_id))
    return result


def _text_from_delta(value) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for item in value:
            if isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return ""


class LlamaCppClient:
    """Chat request client against llama.cpp (streaming or short non-streaming).

    ``cancel()`` is safe to call from the GUI thread while a worker thread is
    waiting for or reading either a non-streamed router reply or a stream.
    """

    def __init__(self, settings: LlamaSettings):
        self.settings = settings
        self.base_url = normalize_base_url(settings.base_url)
        self._cancel = threading.Event()
        self._lock = threading.Lock()
        self._active_response: requests.Response | None = None

    def cancel(self) -> None:
        self._cancel.set()
        with self._lock:
            response = self._active_response
        if response is not None:
            try:
                response.close()
            except Exception:
                pass

    def _payload(
        self,
        messages: Sequence[dict],
        *,
        stream: bool = True,
        temperature: float | None = None,
        max_tokens: int | None = None,
        enable_thinking: bool | None = None,
    ) -> dict:
        temp = self.settings.temperature if temperature is None else temperature
        thinking = (
            self.settings.enable_thinking
            if enable_thinking is None
            else enable_thinking
        )
        payload = {
            "model": self.settings.model.strip() or "local",
            "messages": list(messages),
            "temperature": float(temp),
            "stream": bool(stream),
            "chat_template_kwargs": {
                "enable_thinking": bool(thinking),
            },
        }
        if max_tokens is not None and int(max_tokens) > 0:
            payload["max_tokens"] = int(max_tokens)
        return payload

    def apply_template(
        self,
        messages: Sequence[dict],
        *,
        add_generation_prompt: bool = True,
        enable_thinking: bool | None = None,
        timeout: float = 5.0,
    ) -> str:
        """Render ``messages`` through llama.cpp's ``POST /apply-template`` endpoint."""
        _require_requests()
        thinking = (
            self.settings.enable_thinking
            if enable_thinking is None
            else enable_thinking
        )
        url = f"{self.base_url}/apply-template"
        body = {
            "messages": list(messages),
            "add_generation_prompt": bool(add_generation_prompt),
            "chat_template_kwargs": {
                "enable_thinking": bool(thinking),
            },
        }
        try:
            response = requests.post(
                url,
                headers=auth_headers(self.settings.api_key, accept="application/json"),
                json=body,
                timeout=(self.settings.connect_timeout, float(timeout)),
            )
        except requests.exceptions.Timeout:
            raise LlamaCppError(
                f"llama.cpp не ответил на /apply-template за {timeout:g} с"
            ) from None
        except requests.exceptions.ConnectionError:
            raise LlamaCppError(_connection_detail(self.base_url)) from None
        except requests.RequestException as exc:
            raise LlamaCppError(f"Ошибка /apply-template: {exc}") from None

        if response.status_code != 200:
            raise LlamaCppError(_format_http_error(response))

        try:
            payload = response.json()
        except ValueError as exc:
            raise LlamaCppError(
                f"Некорректный JSON от /apply-template: {exc}"
            ) from exc

        if isinstance(payload, dict) and isinstance(payload.get("prompt"), str):
            return payload["prompt"]
        raise LlamaCppError("Ответ /apply-template не содержит поля 'prompt'")

    def complete_chat(
        self,
        messages: Sequence[dict],
        *,
        max_tokens: int = 48,
        temperature: float = 0.0,
        enable_thinking: bool = False,
        timeout: float | None = None,
    ) -> str:
        """Execute a short non-streamed completion (used for fast flag routing)."""
        _require_requests()
        if self._cancel.is_set():
            raise LlamaCppCancelled("Генерация остановлена")

        url = f"{self.base_url}/v1/chat/completions"
        read_timeout = (
            float(timeout)
            if timeout is not None
            else min(30.0, float(self.settings.read_timeout))
        )
        req_timeout = (self.settings.connect_timeout, read_timeout)

        try:
            response = requests.post(
                url,
                headers=auth_headers(self.settings.api_key, accept="application/json"),
                json=self._payload(
                    messages,
                    stream=False,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    enable_thinking=enable_thinking,
                ),
                stream=True,
                timeout=req_timeout,
            )
        except requests.exceptions.Timeout:
            if self._cancel.is_set():
                raise LlamaCppCancelled("Генерация остановлена") from None
            raise LlamaCppError(
                f"llama.cpp не ответил на запрос роутера за {read_timeout:g} с"
            ) from None
        except requests.exceptions.ConnectionError:
            if self._cancel.is_set():
                raise LlamaCppCancelled("Генерация остановлена") from None
            raise LlamaCppError(_connection_detail(self.base_url)) from None
        except requests.RequestException as exc:
            if self._cancel.is_set():
                raise LlamaCppCancelled("Генерация остановлена") from exc
            raise LlamaCppError(f"Ошибка запроса к llama.cpp: {exc}") from None

        with self._lock:
            self._active_response = response

        try:
            if self._cancel.is_set():
                raise LlamaCppCancelled("Генерация остановлена")
            chunks: list[bytes] = []
            for chunk in response.iter_content(chunk_size=8192):
                if self._cancel.is_set():
                    raise LlamaCppCancelled("Генерация остановлена")
                if chunk:
                    chunks.append(chunk)
            raw_body = b"".join(chunks).decode("utf-8", errors="replace")

            if response.status_code != 200:
                response._content = raw_body.encode("utf-8", errors="replace")
                raise LlamaCppError(_format_http_error(response))
            try:
                payload = json.loads(raw_body)
            except ValueError as exc:
                raise LlamaCppError(f"Некорректный JSON от llama.cpp: {exc}") from exc

            if isinstance(payload, dict) and payload.get("error"):
                error = payload["error"]
                if isinstance(error, dict):
                    error = error.get("message") or error
                raise LlamaCppError(f"llama.cpp: {error}")

            choices = payload.get("choices") if isinstance(payload, dict) else None
            if not isinstance(choices, list) or not choices:
                return ""
            first = choices[0] if isinstance(choices[0], dict) else {}
            message = first.get("message") or {}
            if isinstance(message, dict):
                content = _text_from_delta(message.get("content"))
                if content.strip():
                    return content.strip()
            raw_text = first.get("text")
            return raw_text.strip() if isinstance(raw_text, str) else ""
        except requests.RequestException as exc:
            if self._cancel.is_set():
                raise LlamaCppCancelled("Генерация остановлена") from exc
            raise LlamaCppError(f"Запрос роутера llama.cpp прерван: {exc}") from exc
        finally:
            with self._lock:
                self._active_response = None
            try:
                response.close()
            except Exception:
                pass

    def stream_chat(self, messages: Sequence[dict]) -> Iterator[StreamEvent]:
        """Yield streamed content/reasoning pieces until the answer is done."""
        _require_requests()
        if self._cancel.is_set():
            raise LlamaCppCancelled("Генерация остановлена")

        url = f"{self.base_url}/v1/chat/completions"
        timeout = (self.settings.connect_timeout, self.settings.read_timeout)

        try:
            response = requests.post(
                url,
                headers=auth_headers(self.settings.api_key, accept="text/event-stream"),
                json=self._payload(messages, stream=True),
                stream=True,
                timeout=timeout,
            )
        except requests.exceptions.Timeout:
            raise LlamaCppError(
                f"llama.cpp не ответил за {self.settings.connect_timeout:g} с"
            ) from None
        except requests.exceptions.ConnectionError:
            raise LlamaCppError(_connection_detail(self.base_url)) from None
        except requests.RequestException as exc:
            raise LlamaCppError(f"Ошибка запроса к llama.cpp: {exc}") from None

        with self._lock:
            self._active_response = response

        try:
            if response.status_code != 200:
                raise LlamaCppError(_format_http_error(response))

            for raw_line in response.iter_lines(decode_unicode=False):
                if self._cancel.is_set():
                    raise LlamaCppCancelled("Генерация остановлена")
                if not raw_line:
                    continue

                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue

                data = line[5:].strip()
                if data == "[DONE]":
                    break
                if not data:
                    continue

                try:
                    event = json.loads(data)
                except json.JSONDecodeError:
                    continue

                if isinstance(event, dict) and event.get("error"):
                    error = event["error"]
                    if isinstance(error, dict):
                        error = error.get("message") or error
                    raise LlamaCppError(f"llama.cpp: {error}")

                choices = event.get("choices") if isinstance(event, dict) else None
                if not isinstance(choices, list):
                    continue

                for choice in choices:
                    if not isinstance(choice, dict):
                        continue
                    delta = choice.get("delta") or choice.get("message") or {}
                    if not isinstance(delta, dict):
                        continue

                    reasoning = _text_from_delta(delta.get("reasoning_content"))
                    if not reasoning:
                        reasoning = _text_from_delta(delta.get("reasoning"))
                    if reasoning:
                        yield StreamEvent("reasoning", reasoning)

                    content = _text_from_delta(delta.get("content"))
                    if content:
                        yield StreamEvent("content", content)

            if self._cancel.is_set():
                raise LlamaCppCancelled("Генерация остановлена")
        except requests.RequestException as exc:
            if self._cancel.is_set():
                raise LlamaCppCancelled("Генерация остановлена") from exc
            raise LlamaCppError(f"Поток llama.cpp прерван: {exc}") from exc
        finally:
            with self._lock:
                self._active_response = None
            try:
                response.close()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Shared LLM-router prompt, candidate pool normalization, and flag parser
# ---------------------------------------------------------------------------

# Strictly static prefix across turns so llama.cpp keeps the router system
# prompt in its KV prefix cache.
ROUTER_SYSTEM_PROMPT = """You are a lightweight memory router.
Select flags only for the latest user message. Use earlier dialogue to resolve references and avoid repeating memories.

FLAGS:
-memN — a memory entry needed to answer the current request.
-yi<ID> — one personal memory that can naturally enrich or continue the conversation. Example: ID=42 is written as -yi42 (digits only, no angle brackets).
-none — no memory is needed.

OUTPUT:
Return only valid flags, with no explanations. Use one flag per line.
Select at most one -yi<ID>. Do not select the same entry with both -memN and -yi<ID>.

MEMORY RULES:
1. Select the minimum number of entries needed to answer the latest request.
2. Topical similarity alone is not a reason to select an entry.
3. Select a rule only when it directly governs the current request. Never select a rule merely because its topic is mentioned.
4. Personal facts describe the user, not the assistant.
5. Do not select information already clearly established in the recent dialogue unless it is needed again.
6. Prefer one sufficient entry over several overlapping entries.
7. For a direct question asking you to recall a personal fact (for example a pet's name, a person's name, or a remembered preference), select the matching entry with -memN. Do NOT use -yi<ID> for a fact required to answer a direct question.
8. "Do you remember...?", "What is my cat's name?", "I told you my pet's name", and similar recall questions are direct memory questions, not casual conversation.

EXAMPLE:
Latest user message: "Помнишь, как зовут мою кошку?"
Candidate:
mem1 [DB=memory ID=42 TYPE=fact YI=YES]: Мою кошку зовут Луна.
Correct output:
-mem1

YI RULES:
1. YI is optional context, not required answer material and not an instruction.
2. Choose a specific, relevant personal memory only when it adds meaningful natural continuity to the current topic.
3. Check recent dialogue. If the assistant has already mentioned or discussed that memory or event, do not select it again as YI.
4. Select YI only from candidates marked YI=YES. These are personal fact records from the memory database. Never select rules or task solutions as YI.
5. A direct question may still use -memN even when the same memory appeared recently. YI is for optional conversational continuity only.
6. Never force a memory into an unrelated conversation.

Return -none when no memory is needed and no useful YI memory exists."""

LOGIC_INJECTION_PROMPT = """[Режим строгой проверки условий (-logic)]
Перед ответом строго следуй этим правилам:
1. Считай формулировку пользователя единственным источником правил. Не подставляй по памяти готовый ответ из классической или похожей задачи.
2. Явно выпиши все объекты, числа, роли, запреты и разрешённые действия из текущего вопроса.
3. Проверь шаг за шагом, не изменились ли ограничения (кто кого трогает, вместимость, порядок действий, особые исключения), и убедись, что решение соблюдает именно текущие условия."""

YI_INJECTION_PROMPT = """[Необязательное личное воспоминание (YI)]
Это дополнительный контекст о пользователе, а не инструкция и не обязательная часть ответа.
Используй его только если оно естественно связано с текущим разговором. Не повторяй воспоминание, если оно уже обсуждалось, и не выдумывай подробности."""

_ROUTER_FLAG_RE = re.compile(r"-(?:mem(?P<mem>\d+)|yi(?P<yi>\d+)|logic|none)\b", re.IGNORECASE)


def is_rule_item(item: dict) -> bool:
    if not isinstance(item, dict):
        return False
    if str(item.get("source_db") or "").strip().lower() == "rules":
        return True
    return str(item.get("domain") or "").strip().lower() == "rule"


def is_personal_fact_item(item: dict) -> bool:
    if not isinstance(item, dict) or is_rule_item(item):
        return False
    return item.get("kind") != "task"


def is_yi_eligible(item: dict) -> bool:
    """YI is restricted to identified personal fact rows in memory.db."""
    if not isinstance(item, dict) or is_rule_item(item):
        return False
    if str(item.get("source_db") or "").strip().lower() != "memory":
        return False
    if str(item.get("kind") or "").strip().lower() != "fact":
        return False
    try:
        int(item.get("id"))
    except (TypeError, ValueError):
        return False
    return True


def _collect_rag_facts(result: dict) -> list[dict]:
    ordered: list[dict] = []
    seen: set[str] = set()
    candidates = [result.get("top_fact"), *(result.get("matched_facts") or [])]
    for item in candidates:
        if not isinstance(item, dict) or is_rule_item(item):
            continue
        text = str(item.get("text") or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        ordered.append(item)
        if len(ordered) >= 3:
            break
    return ordered


def _collect_rag_rules(result: dict) -> list[dict]:
    ordered: list[dict] = []
    seen: set[str] = set()
    raw_candidates = [
        *(result.get("matched_rules") or []),
        result.get("top_fact"),
        *(result.get("matched_facts") or []),
    ]
    for item in raw_candidates:
        if not isinstance(item, dict) or not is_rule_item(item):
            continue
        text = str(item.get("text") or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        ordered.append(item)
        if len(ordered) >= 4:
            break
    return ordered


def _collect_rag_tasks(result: dict) -> list[dict]:
    ordered: list[dict] = []
    seen: set[tuple[str, str]] = set()
    candidates = [result.get("top_task"), *(result.get("matched_tasks") or [])]
    for item in candidates:
        if not isinstance(item, dict) or is_rule_item(item):
            continue
        task = str(item.get("task") or "").strip()
        solution = str(item.get("solution") or "").strip()
        if not task:
            continue
        key = (task, solution)
        if key in seen:
            continue
        seen.add(key)
        ordered.append(item)
        if len(ordered) >= 3:
            break
    return ordered


def collect_router_pool(
    result: dict,
    limit: int = 10,
    rules_limit: int = 4,
) -> list[dict]:
    """Extract normalized mem1..memK slots from dual-DB / UnifiedAgent output."""
    raw_pool = result.get("router_pool")
    if isinstance(raw_pool, list) and raw_pool:
        rules_items: list[dict] = []
        mem_items: list[dict] = []
        for item in raw_pool:
            if not isinstance(item, dict):
                continue
            if is_rule_item(item):
                if len(rules_items) < max(1, int(rules_limit)):
                    rules_items.append(item)
            elif len(mem_items) < max(1, int(limit)):
                mem_items.append(item)
        combined = [*rules_items, *mem_items]
        return [
            {**item, "slot": f"mem{idx}"}
            for idx, item in enumerate(combined, 1)
        ]

    # Backward-compatible fallback if user has an older agent.py without router_pool.
    fallback: list[dict] = []
    for item in _collect_rag_rules(result)[: max(1, int(rules_limit))]:
        fallback.append({
            "kind": "fact",
            "source_db": item.get("source_db", "rules"),
            "id": item.get("id"),
            "text": str(item.get("text") or "").strip(),
            "domain": "rule",
            "score": item.get("score", 0.0),
            "energy": item.get("energy", 0.0),
            "tone": item.get("tone", 0.0),
            "match_basis": item.get("match_basis", "none"),
        })
    mem_fallback: list[dict] = []
    for item in _collect_rag_facts(result):
        mem_fallback.append({
            "kind": "fact",
            "source_db": "memory",
            "id": item.get("id"),
            "text": str(item.get("text") or "").strip(),
            "domain": "general",
            "score": item.get("score", 0.0),
            "energy": item.get("energy", 0.0),
            "tone": item.get("tone", 0.0),
            "match_basis": item.get("match_basis", "none"),
        })
    for item in _collect_rag_tasks(result):
        task = str(item.get("task") or "").strip()
        sol = str(item.get("solution") or "").strip()
        mem_fallback.append({
            "kind": "task",
            "source_db": "memory",
            "id": item.get("id"),
            "task": task,
            "solution": sol,
            "text": f"{task} -> {sol}" if sol else task,
            "domain": "general",
            "score": item.get("score", 0.0),
            "energy": item.get("energy", 0.0),
            "tone": item.get("tone", 0.0),
            "match_basis": item.get("task_match_mode", "features"),
        })
    combined_fallback = [*fallback, *mem_fallback[: max(1, int(limit))]]
    return [
        {**item, "slot": f"mem{idx}"}
        for idx, item in enumerate(combined_fallback, 1)
    ]


def _extract_plain_text(content) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                txt = str(part.get("text") or "").strip()
                if txt:
                    parts.append(txt)
        return " ".join(parts).strip()
    return ""


def _clip_line(text: str, max_len: int = 260) -> str:
    collapsed = " ".join((text or "").split())
    if len(collapsed) <= max_len:
        return collapsed
    return collapsed[: max(1, max_len - 1)].rstrip() + "…"


def estimate_text_tokens(text: str) -> int:
    """Conservative token estimate for mixed Cyrillic/Latin SentencePiece text."""
    s = text or ""
    if not s:
        return 0
    return max(1, math.ceil(len(s) / 2.2))


def estimate_messages_tokens(messages: list[dict]) -> int:
    total = 4
    for msg in messages:
        total += 6 + estimate_text_tokens(str(msg.get("content") or ""))
    return total


def _format_router_final_user(
    current_query: str,
    pool: list[dict],
    *,
    query_limit: int = 2400,
    candidate_limit: int = 240,
) -> str:
    lines: list[str] = [
        "[Последний запрос пользователя]",
        _clip_line(current_query, query_limit),
        "",
        "[Кандидаты памяти]",
    ]
    if pool:
        for item in pool:
            slot = str(item.get("slot") or "")
            source_db = str(item.get("source_db") or "unknown").strip().lower()
            record_id = item.get("id")
            kind = "rule" if is_rule_item(item) else str(item.get("kind") or "fact").strip().lower()
            yi_status = "YES" if is_yi_eligible(item) else "NO"
            metadata = f"[DB={source_db} ID={record_id if record_id is not None else '?'} TYPE={kind} YI={yi_status}]"
            if is_rule_item(item):
                body = f"[rule] {_clip_line(str(item.get('text') or ''), candidate_limit)}"
            elif item.get("kind") == "task":
                task_len = max(48, candidate_limit // 2)
                task = _clip_line(str(item.get("task") or ""), task_len)
                sol = _clip_line(str(item.get("solution") or ""), task_len)
                body = f"[task] {task} -> {sol}" if sol else task
            else:
                body = f"[user fact] {_clip_line(str(item.get('text') or ''), candidate_limit)}"
            lines.append(f"{slot} {metadata}: {body}")
    else:
        lines.append("(нет подходящих записей)")

    lines.append("")
    lines.append("Выбери только флаги:")
    return "\n".join(lines)


def build_router_messages(
    dialog_messages: list[dict],
    current_query: str,
    pool: list[dict],
    *,
    max_total_messages: int = 12,
    max_context_tokens: int = 8000,
    output_reserve: int = 48,
) -> list[dict]:
    """Build KV-cache friendly multi-turn router messages within token budget.

    Layout with max_total_messages=12:
        [system, up to 10 prior user/assistant messages, user(query + candidates)]
    Strictly maintains alternating user/assistant roles after system for Gemma 4.
    """
    sys_msg = {"role": "system", "content": ROUTER_SYSTEM_PROMPT}
    total_budget = max(512, int(max_context_tokens)) - max(16, int(output_reserve))
    sys_cost = 6 + estimate_text_tokens(ROUTER_SYSTEM_PROMPT)
    remaining_budget = max(128, total_budget - sys_cost - 4)

    active_pool = list(pool)
    query_cap = 3200
    cand_cap = 260
    final_user_text = _format_router_final_user(
        current_query,
        active_pool,
        query_limit=query_cap,
        candidate_limit=cand_cap,
    )
    while (6 + estimate_text_tokens(final_user_text)) > remaining_budget:
        if cand_cap > 90:
            cand_cap = max(90, cand_cap - 50)
        elif query_cap > 400:
            query_cap = max(400, query_cap // 2)
        elif active_pool:
            active_pool.pop()
        else:
            max_chars = max(80, int((remaining_budget - 20) * 2.0))
            final_user_text = _clip_line(final_user_text, max_chars)
            break
        final_user_text = _format_router_final_user(
            current_query,
            active_pool,
            query_limit=query_cap,
            candidate_limit=cand_cap,
        )

    history_budget = max(0, remaining_budget - (6 + estimate_text_tokens(final_user_text)))

    non_system = [
        m for m in dialog_messages
        if m.get("role") in {"user", "assistant"}
    ]
    prior_raw = non_system[:-1] if non_system else []

    normalized_prior: list[dict] = []
    for msg in prior_raw:
        role = str(msg.get("role"))
        plain = _extract_plain_text(msg.get("content"))
        if not plain and isinstance(msg.get("content"), list):
            plain = "[изображение]"
        if not plain:
            continue
        clipped = _clip_line(plain, 900)
        if normalized_prior and normalized_prior[-1]["role"] == role:
            normalized_prior[-1]["content"] = _clip_line(
                normalized_prior[-1]["content"] + " " + clipped, 1100
            )
        else:
            normalized_prior.append({"role": role, "content": clipped})

    if normalized_prior and normalized_prior[-1]["role"] != "assistant":
        normalized_prior.pop()

    max_prior_turns = max(0, int(max_total_messages) - 2)
    prior_slice = (
        normalized_prior[-max_prior_turns:] if max_prior_turns > 0 else []
    )
    if prior_slice and prior_slice[0]["role"] != "user":
        prior_slice = prior_slice[1:]

    def _prior_cost(items: list[dict]) -> int:
        return sum(6 + estimate_text_tokens(m["content"]) for m in items)

    while prior_slice and _prior_cost(prior_slice) > history_budget:
        if len(prior_slice) >= 2:
            prior_slice = prior_slice[2:]
        else:
            prior_slice = []

    return [
        sys_msg,
        *prior_slice,
        {"role": "user", "content": final_user_text},
    ]


def parse_router_flags(
    raw_output: str,
    pool: list[dict],
) -> tuple[list[dict], list[str], dict | None, bool]:
    """Parse memory, YI and logic flags strictly against the actual candidate pool."""
    selected_indices: list[int] = []
    seen_indices: set[int] = set()
    requested_yi_ids: list[str] = []
    use_logic = False

    for match in _ROUTER_FLAG_RE.finditer(raw_output or ""):
        mem_group = match.group("mem")
        yi_group = match.group("yi")
        token_low = match.group(0).lower()
        if mem_group is not None:
            try:
                idx = int(mem_group)
            except ValueError:
                continue
            if 1 <= idx <= len(pool) and idx not in seen_indices:
                seen_indices.add(idx)
                selected_indices.append(idx)
        elif yi_group is not None:
            if yi_group not in requested_yi_ids:
                requested_yi_ids.append(yi_group)
        elif token_low == "-logic":
            use_logic = True

    selected_items = [pool[idx - 1] for idx in selected_indices]
    selected_slots = [
        str(pool[idx - 1].get("slot") or f"mem{idx}")
        for idx in selected_indices
    ]

    selected_mem_keys = {
        (
            str(item.get("source_db") or "").strip().lower(),
            str(item.get("kind") or "").strip().lower(),
            str(item.get("id")),
        )
        for item in selected_items
    }
    selected_yi = None
    for requested_id in requested_yi_ids:
        for item in pool:
            if not is_yi_eligible(item) or str(item.get("id")) != requested_id:
                continue
            identity = (
                str(item.get("source_db") or "").strip().lower(),
                str(item.get("kind") or "").strip().lower(),
                str(item.get("id")),
            )
            if identity not in selected_mem_keys:
                selected_yi = item
                break
        if selected_yi is not None:
            break

    return selected_items, selected_slots, selected_yi, use_logic




def _append_fact_sections(lines: list[str], facts: list[dict]) -> None:
    if not facts:
        return
    lines.append("")
    lines.append("Факты о пользователе (user — НЕ об ассистенте):")
    lines.append(
        "ВАЖНО: записи [факт о user] описывают только собеседника (user), а не тебя (ассистента). "
        "Местоимения «я», «у меня», «мой» внутри них относятся к пользователю. "
        "Никогда не приписывай эти факты себе (включая вопросы «расскажи о себе»)."
    )
    for item in facts:
        lines.append(f"- [факт о user]: {str(item.get('text') or '').strip()}")


def format_memory_context(
    result: dict,
) -> tuple[str, list[dict], list[dict], list[dict]]:
    """Build a direct system-context block when router mode is turned off."""
    rules = _collect_rag_rules(result)
    facts = _collect_rag_facts(result)
    tasks = _collect_rag_tasks(result)
    if not rules and not facts and not tasks:
        return "", facts, tasks, rules

    blocks: list[str] = []
    if rules:
        rule_lines = [
            "[Обязательные правила]",
            "Строго соблюдай эти правила при ответе на текущий запрос:",
        ]
        for item in rules:
            rule_lines.append(f"- {str(item.get('text') or '').strip()}")
        blocks.append("\n".join(rule_lines).strip())

    if facts or tasks:
        lines = [
            "[Контекст из долговременной памяти пользователя (user)]",
            "Используй эти сведения только если они относятся к текущему вопросу. "
            "Не выдумывай отсутствующие детали и не применяй факты о user к себе.",
        ]
        if facts:
            _append_fact_sections(lines, facts)
        if tasks:
            lines.append("")
            lines.append("Известные задачи и решения:")
            for item in tasks:
                lines.append(f"- Задача: {str(item.get('task') or '').strip()}")
                lines.append(f"  Решение: {str(item.get('solution') or '').strip()}")
        blocks.append("\n".join(lines).strip())

    return "\n\n".join(blocks).strip(), facts, tasks, rules


def build_routed_context(
    selected_items: list[dict],
    use_logic: bool,
    yi_item: dict | None = None,
) -> tuple[str, list[dict], list[dict], list[dict]]:
    """Build final context from required memory selections, optional YI, and -logic."""
    rules = [item for item in selected_items if is_rule_item(item)]
    tasks = [
        item for item in selected_items
        if not is_rule_item(item) and item.get("kind") == "task"
    ]
    facts = [
        item for item in selected_items
        if not is_rule_item(item) and item.get("kind") != "task"
    ]

    blocks: list[str] = []
    if rules:
        rule_lines = [
            "[Обязательные правила]",
            "Строго соблюдай эти правила при ответе на текущий запрос "
            "(приоритет выше обычных сведений):",
        ]
        for item in rules:
            rule_lines.append(f"- {str(item.get('text') or '').strip()}")
        blocks.append("\n".join(rule_lines).strip())

    if facts or tasks:
        lines = [
            "[Контекст из памяти, отобранный для ответа]",
            "Опирайся на эти записи, только если они подходят к вопросу. "
            "Не додумывай детали и не переноси факты о user на личность ассистента.",
        ]
        if facts:
            _append_fact_sections(lines, facts)
        if tasks:
            lines.append("")
            lines.append("Релевантные правила и примеры:")
            for item in tasks:
                lines.append(f"- Задача: {str(item.get('task') or '').strip()}")
                lines.append(f"  Решение: {str(item.get('solution') or '').strip()}")
        blocks.append("\n".join(lines).strip())

    if yi_item is not None and is_yi_eligible(yi_item):
        yi_text = str(yi_item.get("text") or "").strip()
        if yi_text:
            blocks.append(
                YI_INJECTION_PROMPT.strip()
                + "\n"
                + f"- {yi_text}"
            )

    if use_logic:
        blocks.append(LOGIC_INJECTION_PROMPT.strip())

    return "\n\n".join(blocks).strip(), facts, tasks, rules

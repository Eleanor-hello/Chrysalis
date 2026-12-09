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
MEMORY_ROUTER_SYSTEM_PROMPT = """You are a lightweight personal-memory selection router.
Select records only for the latest user request. Use recent dialogue to resolve references.

AVAILABLE FLAGS:
-memN — select memory candidate N because it is needed to answer the request.
-logic — request strict step-by-step checking when the task has important constraints, changed conditions, spatial relations, or possible contradictions.
-none — no memory record is relevant or needed.

OUTPUT:
Return only flags, one per line. Do not explain your choice.
Use -none only when no candidate can answer or materially support the latest request.
Never select a rule: this router receives personal facts and saved tasks only.

SELECTION RULES:
1. For a direct question asking to recall a personal fact, select the candidate that states that fact.
2. Questions such as "Помнишь, как зовут мою кошку?", "Как меня зовут?" and "Что я тебе рассказывал о ...?" are explicit recall requests.
3. If one candidate directly answers a recall question, you MUST select it. Do not return -none.
4. Match the requested detail, not merely the topic. A question about a pet's name needs the name record, not an unrelated event involving the pet.
5. Select multiple candidates only when multiple records are genuinely needed to answer the request.
6. Do not select a record based on topical similarity alone.
7. For saved tasks, select a task only when its problem and important conditions match the current request.
8. Personal facts describe the user, not the assistant.
9. Use the recent dialogue to resolve references, but do not suppress a record that is needed to answer a direct recall question.

EXAMPLE:
Latest request: "Помнишь, как зовут мою кошку?"
Candidates:
mem1 [DB=memory ID=42 TYPE=fact]: Мою кошку зовут Луна.
mem2 [DB=memory ID=43 TYPE=fact]: Кошка пролила кофе.
Correct output:
-mem1

EXAMPLE 2:
Latest request: "Как меня зовут?"
Candidates:
mem1 [DB=memory ID=42 TYPE=fact]: Мою кошку зовут Луна.
mem2 [DB=memory ID=43 TYPE=fact]: Меня зовут Алекс.
Correct output:
-mem2

Return -none only when the candidate list contains no relevant answer or useful record.
"""

RULE_ROUTER_SYSTEM_PROMPT = """You are a rule-selection router.
You receive only candidate rules. Decide which rules actually govern the latest user request.

AVAILABLE FLAGS:
-ruleN — select rule candidate N because its instructions apply to the current request.
-none — no candidate rule applies.

OUTPUT:
Return only flags, one per line. Do not explain your choice.
Select the minimum set of rules needed. Never select a rule merely because its topic resembles words in the request.

RULE SELECTION:
1. A rule is relevant only when following it changes, constrains, or directly governs how the assistant should handle the current request.
2. A description of the assistant's memory system is not relevant to every question that happens to ask the assistant to remember something.
3. Do not select rules about memory architecture when the user asks for a personal fact such as a pet's name or the user's name.
4. Select a rule about memory architecture when the user asks how the assistant's memory works or asks about that system.
5. If no rule's instruction applies, return -none.

EXAMPLE:
Latest request: "Помнишь, как зовут мою кошку?"
Candidate:
rule1 [DB=rules ID=1 TYPE=rule]: Это правило объясняет устройство системы памяти.
Correct output:
-none

Latest request: "Расскажи, как работает твоя система памяти."
Same candidate:
rule1 [DB=rules ID=1 TYPE=rule]: Это правило объясняет устройство системы памяти.
Correct output:
-rule1
"""

# Backward-compatible name for callers that use the default memory router prompt.
ROUTER_SYSTEM_PROMPT = MEMORY_ROUTER_SYSTEM_PROMPT

LOGIC_INJECTION_PROMPT = """[Режим строгой проверки условий (-logic)]
Перед ответом строго следуй этим правилам:
1. Считай формулировку пользователя единственным источником правил. Не подставляй по памяти готовый ответ из классической или похожей задачи.
2. Явно выпиши все объекты, числа, роли, запреты и разрешённые действия из текущего вопроса.
3. Проверь шаг за шагом, не изменились ли ограничения (кто кого трогает, вместимость, порядок действий, особые исключения), и убедись, что решение соблюдает именно текущие условия."""

_MEMORY_ROUTER_FLAG_RE = re.compile(r"-(?:mem(?P<mem>\d+)|logic|none)\b", re.IGNORECASE)
_RULE_ROUTER_FLAG_RE = re.compile(r"-(?:rule(?P<rule>\d+)|none)\b", re.IGNORECASE)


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


def _assign_router_slots(items: list[dict], prefix: str) -> list[dict]:
    return [
        {**item, "slot": f"{prefix}{idx}"}
        for idx, item in enumerate(items, 1)
    ]


def collect_router_pools(
    result: dict,
    limit: int = 10,
    rules_limit: int = 4,
) -> tuple[list[dict], list[dict]]:
    """Return completely separate rule and personal-memory candidate pools."""
    raw_pool = result.get("router_pool")
    rules_items: list[dict] = []
    memory_items: list[dict] = []

    if isinstance(raw_pool, list) and raw_pool:
        for item in raw_pool:
            if not isinstance(item, dict):
                continue
            if is_rule_item(item):
                if len(rules_items) < max(1, int(rules_limit)):
                    rules_items.append(item)
            elif len(memory_items) < max(1, int(limit)):
                memory_items.append(item)
    else:
        rules_items = _collect_rag_rules(result)[:max(1, int(rules_limit))]
        seen_memory: set[tuple[str, str]] = set()
        for item in _collect_rag_facts(result):
            key = ("fact", str(item.get("id")))
            if key not in seen_memory:
                seen_memory.add(key)
                memory_items.append({**item, "kind": "fact", "source_db": "memory"})
        for item in _collect_rag_tasks(result):
            key = ("task", str(item.get("id")))
            if key not in seen_memory:
                seen_memory.add(key)
                memory_items.append({**item, "kind": "task", "source_db": "memory"})
        memory_items = memory_items[:max(1, int(limit))]

    return (
        _assign_router_slots(rules_items, "rule"),
        _assign_router_slots(memory_items, "mem"),
    )


def collect_router_pool(
    result: dict,
    limit: int = 10,
    rules_limit: int = 4,
) -> list[dict]:
    """Compatibility wrapper returning only the personal-memory pool."""
    _, memory_pool = collect_router_pools(
        result, limit=limit, rules_limit=rules_limit
    )
    return memory_pool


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
    candidate_title: str = "Кандидаты памяти",
) -> str:
    lines: list[str] = [
        "[Последний запрос пользователя]",
        _clip_line(current_query, query_limit),
        "",
        candidate_title,
    ]
    if pool:
        for item in pool:
            slot = str(item.get("slot") or "")
            source_db = str(item.get("source_db") or "unknown").strip().lower()
            record_id = item.get("id")
            kind = "rule" if is_rule_item(item) else str(item.get("kind") or "fact").strip().lower()
            metadata = f"[DB={source_db} ID={record_id if record_id is not None else '?'} TYPE={kind}]"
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
    system_prompt: str = MEMORY_ROUTER_SYSTEM_PROMPT,
    candidate_title: str = "Кандидаты памяти",
) -> list[dict]:
    """Build KV-cache friendly multi-turn router messages within token budget.

    Layout with max_total_messages=12:
        [system, up to 10 prior user/assistant messages, user(query + candidates)]
    Strictly maintains alternating user/assistant roles after system for Gemma 4.
    """
    sys_msg = {"role": "system", "content": system_prompt}
    total_budget = max(512, int(max_context_tokens)) - max(16, int(output_reserve))
    sys_cost = 6 + estimate_text_tokens(system_prompt)
    remaining_budget = max(128, total_budget - sys_cost - 4)

    active_pool = list(pool)
    query_cap = 3200
    cand_cap = 260
    final_user_text = _format_router_final_user(
        current_query,
        active_pool,
        query_limit=query_cap,
        candidate_limit=cand_cap,
        candidate_title=candidate_title,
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
            candidate_title=candidate_title,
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


def parse_memory_router_flags(
    raw_output: str,
    pool: list[dict],
) -> tuple[list[dict], list[str], bool]:
    """Parse memory selection and logic flags against the memory-only candidate pool."""
    selected_indices: list[int] = []
    seen_indices: set[int] = set()
    use_logic = False

    for match in _MEMORY_ROUTER_FLAG_RE.finditer(raw_output or ""):
        mem_group = match.group("mem")
        token_low = match.group(0).lower()
        if mem_group is not None:
            idx = int(mem_group)
            if 1 <= idx <= len(pool) and idx not in seen_indices:
                seen_indices.add(idx)
                selected_indices.append(idx)
        elif token_low == "-logic":
            use_logic = True

    selected_items = [pool[idx - 1] for idx in selected_indices]
    selected_slots = [
        str(pool[idx - 1].get("slot") or f"mem{idx}")
        for idx in selected_indices
    ]
    return selected_items, selected_slots, use_logic


def parse_rule_router_flags(
    raw_output: str,
    pool: list[dict],
) -> tuple[list[dict], list[str]]:
    """Parse rule selection flags against the rule-only candidate pool."""
    selected_indices: list[int] = []
    seen_indices: set[int] = set()

    for match in _RULE_ROUTER_FLAG_RE.finditer(raw_output or ""):
        rule_group = match.group("rule")
        if rule_group is None:
            continue
        idx = int(rule_group)
        if 1 <= idx <= len(pool) and idx not in seen_indices:
            seen_indices.add(idx)
            selected_indices.append(idx)

    selected_items = [pool[idx - 1] for idx in selected_indices]
    selected_slots = [
        str(pool[idx - 1].get("slot") or f"rule{idx}")
        for idx in selected_indices
    ]
    return selected_items, selected_slots


def parse_router_flags(
    raw_output: str,
    pool: list[dict],
) -> tuple[list[dict], list[str], bool]:
    """Backward-compatible alias for the memory-router parser."""
    return parse_memory_router_flags(raw_output, pool)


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
    rule_items: list[dict] | None = None,
) -> tuple[str, list[dict], list[dict], list[dict]]:
    """Build the final context from independently selected rules and memory records."""
    rules = [
        item for item in (rule_items or [])
        if is_rule_item(item)
    ]
    # Retain compatibility with older callers that supplied one mixed selection.
    if rule_items is None:
        rules = [item for item in selected_items if is_rule_item(item)]

    memory_items = [item for item in selected_items if not is_rule_item(item)]
    tasks = [item for item in memory_items if item.get("kind") == "task"]
    facts = [item for item in memory_items if item.get("kind") != "task"]

    blocks: list[str] = []
    if rules:
        rule_lines = [
            "[Обязательные правила]",
            "Строго соблюдай эти правила при ответе на текущий запрос (приоритет выше обычных сведений):",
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
            lines.append("Релевантные задачи и решения:")
            for item in tasks:
                lines.append(f"- Задача: {str(item.get('task') or '').strip()}")
                lines.append(f"  Решение: {str(item.get('solution') or '').strip()}")
        blocks.append("\n".join(lines).strip())

    if use_logic:
        blocks.append(LOGIC_INJECTION_PROMPT.strip())

    return "\n\n".join(blocks).strip(), facts, tasks, rules

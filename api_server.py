#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Лёгкий HTTP-адаптер поверх UnifiedAgent для веб-консоли трассировки.

Запуск в каталоге вашего Python-проекта:
    python api_server.py
По умолчанию слушает http://127.0.0.1:8000 (порт можно задать через PORT=8000).
Если веб-консоль открыта по HTTPS (например, в облачной песочнице) и браузер
блокирует запросы к http://127.0.0.1, пробросьте порт 8000 через HTTPS-туннель:
    cloudflared tunnel --url http://127.0.0.1:8000
"""
from __future__ import annotations

import inspect
import json
import os
import queue
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from agent import UnifiedAgent, check_embedding_server

PORT = int(os.environ.get("PORT", "8000"))
HOST = os.environ.get("HOST", "127.0.0.1")


class _AgentWorker:
    """Выполняет все вызовы UnifiedAgent в том же потоке, где созданы SQLite/RuWordNet."""

    def __init__(self):
        self._queue: queue.Queue = queue.Queue()
        self._ready = threading.Event()
        self._init_error: BaseException | None = None
        self.supports_include_trace = False
        self._thread = threading.Thread(target=self._loop, name="agent-worker", daemon=True)
        self._thread.start()
        self._ready.wait()
        if self._init_error is not None:
            raise self._init_error

    def _loop(self):
        agent = None
        try:
            agent = UnifiedAgent()
            self.supports_include_trace = (
                "include_trace" in inspect.signature(agent.query).parameters
            )
        except BaseException as exc:
            self._init_error = exc
            return
        finally:
            self._ready.set()

        while True:
            fn, done, box = self._queue.get()
            try:
                box["value"] = fn(agent, self.supports_include_trace)
            except BaseException as exc:
                box["error"] = exc
            finally:
                done.set()

    def run(self, fn):
        done = threading.Event()
        box: dict = {}
        self._queue.put((fn, done, box))
        done.wait()
        if "error" in box:
            raise box["error"]
        return box["value"]


_worker = _AgentWorker()


def _run_query_with_trace(agent: UnifiedAgent, supports_include_trace: bool, text: str) -> dict:
    if supports_include_trace:
        result = agent.query(text, include_trace=True)
        trace_mode = "full"
    else:
        result = agent.query(text)
        trace_mode = "preview_only"
        for item in result.get("segment_results", []):
            seg = item.get("segment", "")
            part = item.get("result", {})
            intent = agent.intents.classify(seg)
            part.setdefault("trace", {
                "intent": {
                    "direct": intent.direct,
                    "memory": intent.memory,
                    "task": intent.task,
                    "problem": intent.problem,
                },
                "query_lemmas": agent.extract_rich_lemmas(seg),
                "query_noun_lemmas": part.get("query_noun_lemmas", []),
                "task_feature_lemmas": sorted(agent.extract_task_feature_lemmas(seg)),
                "scored_task_candidates": (
                    [part["task_candidate_preview"]]
                    if part.get("task_candidate_preview") else []
                ),
                "evaluated_fact_candidates": (
                    [part["fact_candidate_preview"]]
                    if part.get("fact_candidate_preview") else []
                ),
            })
    result["trace_mode"] = trace_mode
    return result


class AgentApiHandler(BaseHTTPRequestHandler):
    def _send_cors_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header(
            "Access-Control-Allow-Headers",
            "Content-Type, Authorization, ngrok-skip-browser-warning",
        )
        self.send_header("Access-Control-Allow-Private-Network", "true")
        self.send_header("Access-Control-Max-Age", "86400")

    def _send_json(self, status: int, payload: dict):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self._send_cors_headers()
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self._send_cors_headers()
        self.end_headers()

    def do_GET(self):
        path = urlparse(self.path).path.rstrip("/") or "/"
        try:
            if path in ("/api/health", "/health"):
                emb_ok, emb_msg = check_embedding_server()
                counts = _worker.run(
                    lambda agent, _: (
                        agent.db.execute("SELECT count(*) FROM user_facts").fetchone()[0],
                        agent.db.execute("SELECT count(*) FROM knowledge_tasks").fetchone()[0],
                    )
                )
                self._send_json(200, {
                    "ok": True,
                    "trace_mode": "full" if _worker.supports_include_trace else "preview_only",
                    "embedding_ok": emb_ok,
                    "embedding_status": emb_msg,
                    "facts_count": counts[0],
                    "tasks_count": counts[1],
                })
                return

            if path in ("/api/memory", "/memory"):
                rows = _worker.run(
                    lambda agent, _: agent.db.execute(
                        "SELECT id, raw_text, domain, created FROM user_facts ORDER BY id DESC"
                    ).fetchall()
                )
                self._send_json(200, {
                    "facts": [
                        {"id": r[0], "raw_text": r[1], "domain": r[2], "created": r[3]}
                        for r in rows
                    ]
                })
                return

            if path in ("/api/knowledge", "/knowledge"):
                rows = _worker.run(
                    lambda agent, _: agent.db.execute(
                        "SELECT id, task, solution, domain, created FROM knowledge_tasks ORDER BY id DESC"
                    ).fetchall()
                )
                self._send_json(200, {
                    "tasks": [
                        {"id": r[0], "task": r[1], "solution": r[2], "domain": r[3], "created": r[4]}
                        for r in rows
                    ]
                })
                return

            self._send_json(404, {"error": f"Unknown endpoint: {path}"})
        except Exception as exc:
            self._send_json(500, {"error": f"{type(exc).__name__}: {exc}"})

    def do_POST(self):
        path = urlparse(self.path).path.rstrip("/") or "/"
        length = int(self.headers.get("Content-Length", "0") or 0)
        try:
            raw = self.rfile.read(length) if length > 0 else b"{}"
            body = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            self._send_json(400, {"error": f"Invalid JSON: {exc}"})
            return

        try:
            if path in ("/api/query", "/query"):
                text = str(body.get("query", "")).strip()
                if not text:
                    self._send_json(400, {"error": "Field 'query' is required"})
                    return
                payload = _worker.run(
                    lambda agent, full: _run_query_with_trace(agent, full, text)
                )
                self._send_json(200, payload)
                return

            if path in ("/api/facts", "/facts"):
                text = str(body.get("text", "")).strip()
                if not text:
                    self._send_json(400, {"error": "Field 'text' is required"})
                    return
                fid = _worker.run(lambda agent, _: agent.add_fact(text, domain="general"))
                self._send_json(201, {"id": fid, "text": text, "domain": "general"})
                return

            if path in ("/api/tasks", "/tasks"):
                task = str(body.get("task", "")).strip()
                solution = str(body.get("solution", "")).strip()
                if not task or not solution:
                    self._send_json(400, {"error": "Fields 'task' and 'solution' are required"})
                    return
                tid = _worker.run(lambda agent, _: agent.add_task(task, solution, domain="general"))
                self._send_json(201, {"id": tid, "task": task, "solution": solution, "domain": "general"})
                return

            self._send_json(404, {"error": f"Unknown endpoint: {path}"})
        except Exception as exc:
            self._send_json(500, {"error": f"{type(exc).__name__}: {exc}"})


if __name__ == "__main__":
    server = ThreadingHTTPServer((HOST, PORT), AgentApiHandler)
    print(f"UnifiedAgent API server listening on http://{HOST}:{PORT}")
    print(f"Trace mode: {'full' if _worker.supports_include_trace else 'preview_only'}")
    server.serve_forever()

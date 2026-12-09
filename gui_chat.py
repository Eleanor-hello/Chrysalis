# -*- coding: utf-8 -*-
"""Lightweight ChatGPT-style desktop client for local llama.cpp + UnifiedAgent.

Pure PySide6 (no browser, no PySide6-Fluent-Widgets) designed to launch quickly
from a .bat file while giving full visibility into:
  1. agent.py memory retrieval logs & traces (unified_agent.db + rules.db)
  2. Stage-1 LLM router inputs (exact JSON messages) & raw flag outputs
  3. Memory management (Rules in rules.db, User Facts & Knowledge Tasks)
  4. All LLM, RAG, KV-cache injection, and router settings
"""
from __future__ import annotations

import argparse
import base64
import inspect
import json
import queue
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import (
    QBuffer,
    QIODevice,
    QSettings,
    QSize,
    Qt,
    QThread,
    QTimer,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QFont,
    QImage,
    QImageReader,
    QPainter,
    QPainterPath,
    QPixmap,
)
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from llama_client import (
    DEFAULT_SYSTEM_PROMPT,
    LlamaCppCancelled,
    LlamaCppClient,
    LlamaCppError,
    LlamaSettings,
    RULE_ROUTER_SYSTEM_PROMPT,
    StreamEvent,
    build_routed_context,
    build_router_messages,
    build_user_content,
    check_health,
    collect_router_pools,
    estimate_messages_tokens,
    estimate_text_tokens,
    format_memory_context,
    is_rule_item,
    list_models,
    normalize_base_url,
    parse_memory_router_flags,
    parse_rule_router_flags,
)

APP_NAME = "Llama.cpp Chat"
ORG_NAME = "UnifiedMemory"
MAX_IMAGE_SIDE = 1280
MAX_IMAGE_BYTES = 4_000_000
IMAGE_FILTER = (
    "Изображения (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff *.gif);;"
    "Все файлы (*.*)"
)
RAG_LOG_PATH = Path(__file__).resolve().parent / "logs" / "gui_rag.log"
RAG_LOG_LIMIT = 200
_INJECTION_MODES = ("after_user", "last_user", "mid_system", "top_system")

APP_QSS = """
QMainWindow, QWidget {
    background-color: #212121;
    color: #ececec;
    font-family: "Segoe UI", "Inter", system-ui, sans-serif;
    font-size: 13px;
}
QFrame#sidebar {
    background-color: #171717;
    border-right: 1px solid #262626;
}
QFrame#topbar {
    background-color: #212121;
    border-bottom: 1px solid #2a2a2a;
}
QPushButton#navButton {
    text-align: left;
    padding: 9px 12px;
    border-radius: 8px;
    border: none;
    background: transparent;
    color: #d4d4d8;
    font-size: 13px;
}
QPushButton#navButton:hover {
    background-color: #242424;
    color: #ffffff;
}
QPushButton#navButton:checked {
    background-color: #2a2a2a;
    color: #ffffff;
    font-weight: 600;
}
QPushButton#newChatButton {
    text-align: left;
    padding: 9px 12px;
    border-radius: 8px;
    border: 1px solid #2e2e2e;
    background-color: #212121;
    color: #f4f4f5;
    font-weight: 500;
}
QPushButton#newChatButton:hover {
    background-color: #2b2b2b;
    border-color: #3a3a3a;
}
QPushButton#subtleButton {
    padding: 6px 12px;
    border-radius: 8px;
    border: 1px solid #353535;
    background-color: #262626;
    color: #e4e4e7;
    font-size: 12px;
}
QPushButton#subtleButton:hover {
    background-color: #303030;
    border-color: #464646;
}
QPushButton#subtleButton:disabled {
    color: #71717a;
    border-color: #2a2a2a;
}
QPushButton#iconButton {
    border-radius: 8px;
    border: 1px solid transparent;
    background: transparent;
    color: #b4b4bc;
    font-size: 15px;
}
QPushButton#iconButton:hover {
    background-color: #2a2a2a;
    color: #ffffff;
}
QPushButton#primaryButton {
    padding: 8px 16px;
    border-radius: 8px;
    border: none;
    background-color: #2563eb;
    color: #ffffff;
    font-weight: 600;
}
QPushButton#primaryButton:hover {
    background-color: #1d4ed8;
}
QPushButton#primaryButton:disabled {
    background-color: #323b52;
    color: #8a94a6;
}
QPushButton#dangerButton {
    padding: 7px 14px;
    border-radius: 8px;
    border: 1px solid #5b252a;
    background-color: #351a1d;
    color: #fca5a5;
}
QPushButton#dangerButton:hover {
    background-color: #472125;
}
QFrame#composerShell {
    background-color: #303030;
    border: 1px solid #404040;
    border-radius: 24px;
}
QFrame#composerShell[focused="true"] {
    border-color: #565656;
}
QPushButton#attachPill {
    border-radius: 16px;
    border: none;
    background-color: transparent;
    color: #d4d4d8;
    font-size: 18px;
    font-weight: 500;
}
QPushButton#attachPill:hover {
    background-color: #3e3e3e;
    color: #ffffff;
}
QPushButton#attachPill:disabled {
    color: #6b7280;
}
QPushButton#chipToggle {
    padding: 5px 11px;
    border-radius: 15px;
    border: 1px solid #444444;
    background-color: #272727;
    color: #c4c4cc;
    font-size: 12px;
}
QPushButton#chipToggle:hover {
    background-color: #383838;
    color: #ffffff;
}
QPushButton#chipToggle:checked {
    background-color: rgba(37, 99, 235, 0.22);
    border-color: #3b82f6;
    color: #93c5fd;
}
QPushButton#roleSystemChip {
    padding: 5px 11px;
    border-radius: 15px;
    border: 1px solid #444444;
    background-color: #272727;
    color: #c4c4cc;
    font-size: 12px;
}
QPushButton#roleSystemChip:hover {
    background-color: #383838;
    color: #ffffff;
}
QPushButton#roleSystemChip:checked {
    background-color: rgba(234, 179, 8, 0.18);
    border-color: rgba(234, 179, 8, 0.72);
    color: #facc15;
}
QPushButton#sendCircle {
    border-radius: 17px;
    border: none;
    background-color: #2563eb;
    color: #ffffff;
    font-size: 16px;
    font-weight: 700;
}
QPushButton#sendCircle:hover {
    background-color: #1d4ed8;
}
QPushButton#sendCircle:disabled {
    background-color: #464646;
    color: #7c7c85;
}
QPushButton#stopCircle {
    border-radius: 17px;
    border: 1px solid #52525b;
    background-color: #e4e4e7;
    color: #18181b;
    font-size: 12px;
    font-weight: 700;
}
QPushButton#stopCircle:hover {
    background-color: #ffffff;
}
QLineEdit, QTextEdit, QPlainTextEdit, QSpinBox, QDoubleSpinBox, QComboBox {
    background-color: #18181b;
    color: #ececec;
    border: 1px solid #333338;
    border-radius: 8px;
    padding: 6px 10px;
    selection-background-color: #2563eb;
}
QLineEdit:focus, QTextEdit:focus, QPlainTextEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {
    border-color: #3b82f6;
}
QListWidget {
    background-color: #18181b;
    border: 1px solid #2e2e32;
    border-radius: 10px;
    padding: 4px;
    outline: none;
}
QListWidget::item {
    padding: 8px 10px;
    border-radius: 6px;
    color: #e4e4e7;
}
QListWidget::item:hover {
    background-color: #242429;
}
QListWidget::item:selected {
    background-color: #2d2d34;
    color: #ffffff;
}
QTabWidget::pane {
    border: 1px solid #2e2e32;
    border-radius: 10px;
    background-color: #1d1d20;
    padding: 10px;
}
QTabBar::tab {
    background-color: #18181b;
    color: #a1a1aa;
    border: 1px solid #2e2e32;
    border-bottom: none;
    padding: 8px 16px;
    margin-right: 4px;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
}
QTabBar::tab:selected {
    background-color: #1d1d20;
    color: #ffffff;
    font-weight: 600;
}
QScrollArea {
    border: none;
    background: transparent;
}
QScrollBar:vertical {
    background: transparent;
    width: 8px;
    margin: 2px;
}
QScrollBar::handle:vertical {
    background: #3a3a40;
    border-radius: 4px;
    min-height: 28px;
}
QScrollBar::handle:vertical:hover {
    background: #4e4e56;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
    background: transparent;
    height: 0px;
}
QSplitter::handle {
    background-color: #2a2a2e;
}
"""


# ---------------------------------------------------------------------------
# Images & Prompt Injection
# ---------------------------------------------------------------------------

@dataclass
class ImageAttachment:
    path: Path
    data_url: str
    mime: str
    width: int
    height: int
    byte_size: int
    preview: QPixmap


def load_image_attachment(
    path_str: str, max_side: int = MAX_IMAGE_SIDE
) -> ImageAttachment:
    path = Path(path_str)
    if not path.is_file():
        raise FileNotFoundError(f"Файл не найден: {path}")

    reader = QImageReader(str(path))
    reader.setAutoTransform(True)
    image = reader.read()
    if image.isNull():
        raise ValueError(f"Не удалось прочитать изображение: {reader.errorString()}")

    if max(image.width(), image.height()) > max_side:
        image = image.scaled(
            max_side,
            max_side,
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )

    has_alpha = image.hasAlphaChannel()
    mime = "image/png" if has_alpha else "image/jpeg"
    fmt = "PNG" if has_alpha else "JPEG"

    buf = QBuffer()
    buf.open(QIODevice.WriteOnly)
    if has_alpha:
        ok = image.save(buf, fmt)
    else:
        ok = image.save(buf, fmt, 88)
        if ok and buf.size() > MAX_IMAGE_BYTES:
            buf.close()
            buf = QBuffer()
            buf.open(QIODevice.WriteOnly)
            ok = image.save(buf, "JPEG", 72)

    raw = bytes(buf.data())
    buf.close()
    if not ok or not raw:
        raise ValueError("Не удалось закодировать изображение.")
    if len(raw) > MAX_IMAGE_BYTES * 2:
        raise ValueError("Изображение слишком большое для передачи в запрос.")

    b64 = base64.b64encode(raw).decode("ascii")
    data_url = f"data:{mime};base64,{b64}"
    preview = QPixmap.fromImage(image)
    return ImageAttachment(
        path=path,
        data_url=data_url,
        mime=mime,
        width=image.width(),
        height=image.height(),
        byte_size=len(raw),
        preview=preview,
    )


def _rounded_pixmap(source: QPixmap, target: QSize, radius: int) -> QPixmap:
    scaled = source.scaled(
        target, Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation
    )
    out = QPixmap(target)
    out.fill(Qt.transparent)
    painter = QPainter(out)
    painter.setRenderHint(QPainter.Antialiasing)
    path = QPainterPath()
    path.addRoundedRect(0, 0, target.width(), target.height(), radius, radius)
    painter.setClipPath(path)
    x = (target.width() - scaled.width()) // 2
    y = (target.height() - scaled.height()) // 2
    painter.drawPixmap(x, y, scaled)
    painter.end()
    return out


def _prepend_text_to_content(content, prefix_text: str):
    if isinstance(content, str):
        body = content.strip()
        return f"{prefix_text}\n\n{body}" if body else prefix_text
    if isinstance(content, list):
        parts = [dict(part) if isinstance(part, dict) else part for part in content]
        for idx, part in enumerate(parts):
            if isinstance(part, dict) and part.get("type") == "text":
                existing = str(part.get("text") or "").strip()
                part["text"] = f"{prefix_text}\n\n{existing}" if existing else prefix_text
                parts[idx] = part
                return parts
        parts.insert(0, {"type": "text", "text": prefix_text})
        return parts
    return prefix_text


def _inject_turn_system_context(
    messages: list[dict],
    injection: str,
    *,
    mode: str = "after_user",
) -> list[dict]:
    """Return a per-turn copy of messages with temporary context injection."""
    copy_msgs = [dict(m) for m in messages]
    text = (injection or "").strip()
    if not text:
        return copy_msgs

    selected_mode = mode if mode in _INJECTION_MODES else "after_user"
    if selected_mode in {"after_user", "last_user", "mid_system"}:
        last_user_idx = None
        for idx in range(len(copy_msgs) - 1, -1, -1):
            if copy_msgs[idx].get("role") == "user":
                last_user_idx = idx
                break
        if last_user_idx is not None:
            if selected_mode == "after_user":
                copy_msgs.insert(last_user_idx + 1, {"role": "system", "content": text})
            elif selected_mode == "last_user":
                copy_msgs[last_user_idx]["content"] = _prepend_text_to_content(
                    copy_msgs[last_user_idx].get("content"),
                    text,
                )
            else:
                copy_msgs.insert(last_user_idx, {"role": "system", "content": text})
            return copy_msgs

    if copy_msgs and copy_msgs[0].get("role") == "system":
        base_prompt = str(copy_msgs[0].get("content") or "").rstrip()
        copy_msgs[0] = {
            "role": "system",
            "content": (base_prompt + "\n\n" + text).strip(),
        }
    else:
        copy_msgs.insert(0, {"role": "system", "content": text})
    return copy_msgs


# ---------------------------------------------------------------------------
# Logging entries (Panel 1: agent.py log, Panel 2: Stage-1 LLM Router log)
# ---------------------------------------------------------------------------

@dataclass
class RagEntry:
    created: datetime
    query: str
    latency_ms: float
    rules_ms: float = 0.0
    facts: list[dict] = field(default_factory=list)
    tasks: list[dict] = field(default_factory=list)
    rules: list[dict] = field(default_factory=list)
    pool: list[dict] = field(default_factory=list)
    rule_pool: list[dict] = field(default_factory=list)
    router_used: bool = False
    router_messages_count: int = 0
    router_tokens_est: int = 0
    router_context_limit: int = 8000
    rule_router_messages_count: int = 0
    memory_router_messages_count: int = 0
    rule_router_tokens_est: int = 0
    memory_router_tokens_est: int = 0
    selected_slots: list[str] = field(default_factory=list)
    selected_rule_slots: list[str] = field(default_factory=list)
    use_logic: bool = False
    raw_flags: str = ""
    raw_rule_flags: str = ""
    router_ms: float = 0.0
    rule_router_ms: float = 0.0
    injection_mode: str = "after_user"
    context: str = ""
    embeddings: str = ""
    error: str = ""
    agent_result: dict = field(default_factory=dict)
    router_messages: list[dict] = field(default_factory=list)
    rule_router_messages: list[dict] = field(default_factory=list)
    final_messages: list[dict] = field(default_factory=list)


def _plural_ru(value: int, one: str, few: str, many: str) -> str:
    value = abs(value)
    if value % 10 == 1 and value % 100 != 11:
        return one
    if 2 <= value % 10 <= 4 and not 12 <= value % 100 <= 14:
        return few
    return many


def format_memory_note(
    facts: list[dict],
    tasks: list[dict],
    *,
    rules: list[dict] | None = None,
    pool_size: int = 0,
    rule_pool_size: int = 0,
    selected_slots: list[str] | None = None,
    selected_rule_slots: list[str] | None = None,
    use_logic: bool = False,
    router_used: bool = False,
) -> str:
    rules_list = rules or []
    if router_used:
        parts: list[str] = []
        memory_slots = selected_slots or []
        rule_slots = selected_rule_slots or []
        if rule_slots:
            parts.append(f"Правила: {len(rule_slots)}/{rule_pool_size} ({', '.join(rule_slots)})")
        elif rules_list:
            parts.append(f"Правила: {len(rules_list)}")
        if memory_slots:
            slot_list = ", ".join(memory_slots)
            if pool_size > 0:
                parts.append(f"Память: {len(memory_slots)}/{pool_size} ({slot_list})")
            else:
                parts.append(f"Память: {slot_list}")
        if use_logic:
            parts.append("-logic")
        return " · ".join(parts)

    parts = []
    if rules_list:
        parts.append(
            f"{len(rules_list)} {_plural_ru(len(rules_list), 'правило', 'правила', 'правил')}"
        )
    if facts:
        parts.append(
            f"{len(facts)} {_plural_ru(len(facts), 'факт', 'факта', 'фактов')}"
        )
    if tasks:
        parts.append(
            f"{len(tasks)} {_plural_ru(len(tasks), 'задача', 'задачи', 'задач')}"
        )
    return ("Память: " + ", ".join(parts)) if parts else ""


def _score_suffix(item: dict) -> str:
    score = item.get("score")
    energy = item.get("energy")
    basis = item.get("match_basis") or item.get("task_match_mode")
    bits: list[str] = []
    if isinstance(score, (int, float)):
        bits.append(f"score={float(score):.3f}")
    if isinstance(energy, (int, float)):
        bits.append(f"E={float(energy):.2f}")
    if basis:
        bits.append(str(basis))
    return f" ({', '.join(bits)})" if bits else ""


def format_agent_entry(entry: RagEntry) -> str:
    timestamp = entry.created.strftime("%Y-%m-%d %H:%M:%S")
    query = " ".join(entry.query.split())
    res = entry.agent_result or {}
    lines = [
        f"[{timestamp}] Запрос: {query}",
        f"Задержка agent.py: memory={entry.latency_ms:.1f} мс · rules.db={entry.rules_ms:.1f} мс",
        f"Состояние БД: {entry.embeddings or 'неизвестно'}",
    ]
    if res.get("memory_count") is not None or res.get("rules_count") is not None:
        lines.append(
            f"Записей в кэше: memory={res.get('memory_count', '?')} · rules={res.get('rules_count', '?')}"
        )
    if res.get("intent"):
        lines.append(f"Интент: {res.get('intent')}")
    segments = res.get("segments") or []
    if segments:
        lines.append(f"Сегменты: {', '.join(str(s) for s in segments)}")

    if entry.error:
        lines.append(f"Ошибка RAG: {entry.error}")
        return "\n".join(lines)

    matched_rules = res.get("matched_rules") or entry.rules
    matched_facts = res.get("matched_facts") or entry.facts
    matched_tasks = res.get("matched_tasks") or entry.tasks

    lines.append("")
    lines.append(f"Отобранные правила (matched_rules: {len(matched_rules)}):")
    if matched_rules:
        for item in matched_rules:
            trig = str(item.get("triggers") or "").strip()
            lines.append(
                f"  - [id={item.get('id')} | rule] "
                f"{item.get('text', '').strip()}{_score_suffix(item)}"
            )
            if trig:
                lines.append(f"      триггеры (скрыты от модели): {trig}")
    else:
        lines.append("  (нет)")

    lines.append("")
    lines.append(f"Отобранные факты (matched_facts: {len(matched_facts)}):")
    if matched_facts:
        for item in matched_facts:
            lines.append(
                f"  - [id={item.get('id')} | general] "
                f"{item.get('text', '').strip()}{_score_suffix(item)}"
            )
    else:
        lines.append("  (нет)")

    lines.append("")
    lines.append(f"Отобранные задачи (matched_tasks: {len(matched_tasks)}):")
    if matched_tasks:
        for item in matched_tasks:
            lines.append(
                f"  - [id={item.get('id')} | general] "
                f"{item.get('task', '').strip()} -> {item.get('solution', '').strip()}{_score_suffix(item)}"
            )
    else:
        lines.append("  (нет)")

    lines.append("")
    for pool_title, candidate_pool in (
        ("Кандидаты Rule Router", entry.rule_pool),
        ("Кандидаты Memory Router", entry.pool),
    ):
        lines.append(f"{pool_title} ({len(candidate_pool)}):")
        if candidate_pool:
            for item in candidate_pool:
                slot = item.get("slot") or "?"
                if is_rule_item(item):
                    tag = "rule"
                    body = str(item.get("text") or "").strip()
                    trig = str(item.get("triggers") or "").strip()
                else:
                    tag = f"general | {item.get('kind', 'fact')}"
                    if item.get("kind") == "task":
                        body = (
                            f"{item.get('task', '').strip()} -> "
                            f"{item.get('solution', '').strip()}"
                        )
                    else:
                        body = str(item.get("text") or "").strip()
                    trig = ""
                lines.append(f"  {slot} [{tag}]: {body}{_score_suffix(item)}")
                if trig:
                    lines.append(f"      триггеры (скрыты от модели): {trig}")
        else:
            lines.append("  (пусто)")

    # Include trace candidates if agent.py returned include_trace=True
    seg_results = res.get("segment_results") or []
    trace = (
        seg_results[0].get("result", {}).get("trace")
        if seg_results and isinstance(seg_results[0], dict)
        else res.get("trace")
    ) or {}
    eval_facts = trace.get("evaluated_fact_candidates") or []
    eval_tasks = trace.get("scored_task_candidates") or []
    if eval_facts:
        lines.append("")
        lines.append(f"Трассировка кандидатов-фактов ({len(eval_facts)}):")
        for cand in eval_facts[:25]:
            accepted = bool(cand.get("recalled", cand.get("accepted", False)))
            status = "ACCEPT" if accepted else f"REJECT({cand.get('rejection_reason') or 'filtered'})"
            lines.append(
                f"  - [id={cand.get('id')} | {cand.get('domain', 'general')}] "
                f"{status} · {cand.get('text', '').strip()}{_score_suffix(cand)}"
            )
    if eval_tasks:
        lines.append("")
        lines.append(f"Трассировка кандидатов-задач ({len(eval_tasks)}):")
        for cand in eval_tasks[:15]:
            accepted = cand.get("task_rejection_reason") is None
            status = "ACCEPT" if accepted else f"REJECT({cand.get('task_rejection_reason') or 'filtered'})"
            lines.append(
                f"  - [id={cand.get('id')}] {status} · {cand.get('task', '').strip()}{_score_suffix(cand)}"
            )
    return "\n".join(lines)


def format_router_entry(entry: RagEntry) -> str:
    timestamp = entry.created.strftime("%Y-%m-%d %H:%M:%S")
    query = " ".join(entry.query.split())
    lines = [f"[{timestamp}] Запрос: {query}"]
    if entry.router_used:
        lines.append(
            f"Rule Router: {entry.rule_router_ms:.1f} мс · "
            f"{entry.rule_router_messages_count} сообщ. · "
            f"~{entry.rule_router_tokens_est} ток."
        )
        lines.append(f"Сырой ответ Rule Router: {entry.raw_rule_flags!r}")
        rule_slots = ", ".join(entry.selected_rule_slots) if entry.selected_rule_slots else "нет"
        lines.append(f"Выбранные правила: [{rule_slots}]")
        lines.append(
            f"Memory Router: {entry.router_ms:.1f} мс · "
            f"{entry.memory_router_messages_count} сообщ. · "
            f"~{entry.memory_router_tokens_est} ток."
        )
        lines.append(f"Сырой ответ Memory Router: {entry.raw_flags!r}")
        memory_slots = ", ".join(entry.selected_slots) if entry.selected_slots else "нет"
        lines.append(f"Выбранные воспоминания: [{memory_slots}] · -logic={entry.use_logic}")
        lines.append(f"Суммарное время двух роутеров: {entry.rule_router_ms + entry.router_ms:.1f} мс")
        lines.append(f"Режим инъекции в основную модель: {entry.injection_mode}")
    else:
        lines.append(f"Оба роутера отключены (прямая подстановка, режим {entry.injection_mode}).")

    if entry.error:
        lines.append(f"Ошибка: {entry.error}")

    lines.append("")
    lines.append("=== Что видел Rule Router ===")
    if entry.rule_router_messages:
        lines.append(
            json.dumps(_sanitize_messages_for_display(entry.rule_router_messages), ensure_ascii=False, indent=2)
        )
    else:
        lines.append("(Rule Router не вызывался)")

    lines.append("")
    lines.append("=== Что видел Memory Router ===")
    if entry.router_messages:
        lines.append(
            json.dumps(_sanitize_messages_for_display(entry.router_messages), ensure_ascii=False, indent=2)
        )
    else:
        lines.append("(Memory Router не вызывался)")

    lines.append("")
    lines.append("=== Итоговый системный блок, переданный основной модели (3-й вызов) ===")
    lines.append(entry.context or "(ничего не добавлено — обычный диалог)")
    return "\n".join(lines)


def append_rag_log_file(entry: RagEntry) -> None:
    record = {
        "ts": entry.created.isoformat(timespec="seconds"),
        "query": entry.query,
        "latency_ms": entry.latency_ms,
        "rules_ms": entry.rules_ms,
        "router_used": entry.router_used,
        "router_ms": entry.router_ms,
        "rule_router_ms": entry.rule_router_ms,
        "router_messages_count": entry.router_messages_count,
        "router_tokens_est": entry.router_tokens_est,
        "rule_router_messages_count": entry.rule_router_messages_count,
        "memory_router_messages_count": entry.memory_router_messages_count,
        "rule_router_tokens_est": entry.rule_router_tokens_est,
        "memory_router_tokens_est": entry.memory_router_tokens_est,
        "router_context_limit": entry.router_context_limit,
        "injection_mode": entry.injection_mode,
        "raw_flags": entry.raw_flags,
        "raw_rule_flags": entry.raw_rule_flags,
        "selected_slots": entry.selected_slots,
        "selected_rule_slots": entry.selected_rule_slots,
        "use_logic": entry.use_logic,
        "error": entry.error,
        "pool": entry.pool,
        "rule_pool": entry.rule_pool,
        "rules": entry.rules,
        "facts": entry.facts,
        "tasks": entry.tasks,
        "context": entry.context,
    }
    try:
        RAG_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with RAG_LOG_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        pass


def _sanitize_messages_for_display(messages: list[dict]) -> list[dict]:
    cleaned: list[dict] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        item = dict(msg)
        content = item.get("content")
        if isinstance(content, list):
            new_parts = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    img = part.get("image_url")
                    url = img.get("url") if isinstance(img, dict) else ""
                    new_parts.append({
                        "type": "image_url",
                        "image_url": {"url": f"<image len={len(str(url))}>"},
                    })
                else:
                    new_parts.append(part)
            item["content"] = new_parts
        cleaned.append(item)
    return cleaned


# ---------------------------------------------------------------------------
# Settings persistence (100% compatible with previous QSettings keys)
# ---------------------------------------------------------------------------

def _parse_bool(raw, default: bool) -> bool:
    if raw is None:
        return default
    if isinstance(raw, str):
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    return bool(raw)


@dataclass
class AppSettings:
    base_url: str = "http://127.0.0.1:8080"
    api_key: str = ""
    model: str = ""
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    temperature: float = 0.7
    enable_thinking: bool = False
    enable_router: bool = True
    router_pool_limit: int = 8
    rules_pool_limit: int = 4
    router_temperature: float = 0.0
    router_enable_thinking: bool = False
    router_context_tokens: int = 8000
    router_max_messages: int = 12
    memory_injection_mode: str = "after_user"
    image_max_side: int = MAX_IMAGE_SIDE

    def to_llama(self, model: str | None = None) -> LlamaSettings:
        return LlamaSettings(
            base_url=self.base_url,
            api_key=self.api_key,
            model=self.model if model is None else model,
            system_prompt=self.system_prompt,
            temperature=self.temperature,
            enable_thinking=self.enable_thinking,
        )

    @classmethod
    def load(cls) -> "AppSettings":
        qs = QSettings()
        base_url = str(qs.value("server/base_url", cls.base_url) or cls.base_url)
        try:
            base_url = normalize_base_url(base_url)
        except ValueError:
            base_url = cls.base_url

        raw_prompt = qs.value("chat/system_prompt", None)
        prompt = cls.system_prompt if raw_prompt is None else str(raw_prompt)

        try:
            temperature = float(qs.value("chat/temperature", cls.temperature))
        except (TypeError, ValueError):
            temperature = cls.temperature

        thinking = _parse_bool(qs.value("chat/enable_thinking", None), cls.enable_thinking)
        enable_router = _parse_bool(qs.value("rag/enable_router", None), cls.enable_router)

        try:
            pool_limit = int(qs.value("rag/router_pool_limit", cls.router_pool_limit))
        except (TypeError, ValueError):
            pool_limit = cls.router_pool_limit

        try:
            rules_limit = int(qs.value("rag/rules_pool_limit", cls.rules_pool_limit))
        except (TypeError, ValueError):
            rules_limit = cls.rules_pool_limit

        try:
            router_temp = float(qs.value("rag/router_temperature", cls.router_temperature))
        except (TypeError, ValueError):
            router_temp = cls.router_temperature

        router_thinking = _parse_bool(
            qs.value("rag/router_enable_thinking", None),
            cls.router_enable_thinking,
        )

        try:
            router_ctx = int(qs.value("rag/router_context_tokens", cls.router_context_tokens))
        except (TypeError, ValueError):
            router_ctx = cls.router_context_tokens

        try:
            router_msgs = int(qs.value("rag/router_max_messages", cls.router_max_messages))
        except (TypeError, ValueError):
            router_msgs = cls.router_max_messages

        inject_mode = str(
            qs.value("rag/memory_injection_mode", cls.memory_injection_mode) or cls.memory_injection_mode
        ).strip()
        if inject_mode not in _INJECTION_MODES:
            inject_mode = cls.memory_injection_mode

        return cls(
            base_url=base_url,
            api_key=str(qs.value("server/api_key", cls.api_key) or ""),
            model=str(qs.value("server/model", cls.model) or ""),
            system_prompt=prompt,
            temperature=max(0.0, min(2.0, temperature)),
            enable_thinking=thinking,
            enable_router=enable_router,
            router_pool_limit=max(5, min(10, pool_limit)),
            rules_pool_limit=max(1, min(8, rules_limit)),
            router_temperature=max(0.0, min(2.0, router_temp)),
            router_enable_thinking=router_thinking,
            router_context_tokens=max(512, min(32768, router_ctx)),
            router_max_messages=max(2, min(20, router_msgs)),
            memory_injection_mode=inject_mode,
        )

    def save(self) -> None:
        qs = QSettings()
        qs.setValue("server/base_url", self.base_url)
        qs.setValue("server/api_key", self.api_key)
        qs.setValue("server/model", self.model)
        qs.setValue("chat/system_prompt", self.system_prompt)
        qs.setValue("chat/temperature", self.temperature)
        qs.setValue("chat/enable_thinking", self.enable_thinking)
        qs.setValue("rag/enable_router", self.enable_router)
        qs.setValue("rag/router_pool_limit", self.router_pool_limit)
        qs.setValue("rag/rules_pool_limit", self.rules_pool_limit)
        qs.setValue("rag/router_temperature", self.router_temperature)
        qs.setValue("rag/router_enable_thinking", self.router_enable_thinking)
        qs.setValue("rag/router_context_tokens", self.router_context_tokens)
        qs.setValue("rag/router_max_messages", self.router_max_messages)
        qs.setValue("rag/memory_injection_mode", self.memory_injection_mode)
        qs.remove("chat/max_tokens")
        qs.sync()


# ---------------------------------------------------------------------------
# Background workers
# ---------------------------------------------------------------------------

class HealthWorker(QThread):
    checked = Signal(bool, str, str)

    def __init__(self, base_url: str, api_key: str, parent=None):
        super().__init__(parent)
        self.base_url = base_url
        self.api_key = api_key
        self._stop = False

    def stop(self) -> None:
        self._stop = True
        self.wait(3000)

    def run(self) -> None:
        while not self._stop:
            ok, detail = check_health(self.base_url, self.api_key)
            model = ""
            if ok:
                models = list_models(self.base_url, self.api_key)
                if models:
                    model = models[0]
            self.checked.emit(ok, detail, model)
            for _ in range(12):
                if self._stop:
                    return
                self.msleep(1000)


class TemplatePreviewWorker(QThread):
    finished_preview = Signal(str, str)

    def __init__(self, settings: LlamaSettings, messages: list[dict], parent=None):
        super().__init__(parent)
        self.settings = settings
        self.messages = list(messages)

    def run(self) -> None:
        try:
            client = LlamaCppClient(self.settings)
            prompt = client.apply_template(self.messages, add_generation_prompt=True)
            self.finished_preview.emit(prompt, "")
        except LlamaCppError as exc:
            self.finished_preview.emit("", str(exc))
        except Exception as exc:
            self.finished_preview.emit("", f"{type(exc).__name__}: {exc}")


class RagWorker(QThread):
    """Single SQLite-bound thread for UnifiedAgent retrieval & Memory/Rules CRUD."""

    ready = Signal(bool, bool, str)
    retrieved = Signal(int, object)
    memory_updated = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._requests: queue.Queue = queue.Queue()
        self._stopping = False

    def submit(
        self,
        request_id: int,
        text: str,
        *,
        use_router: bool = True,
        pool_limit: int = 8,
        rules_limit: int = 4,
    ) -> None:
        if not self._stopping:
            self._requests.put(
                ("query", request_id, text, bool(use_router), int(pool_limit), int(rules_limit))
            )

    def request_memory(self) -> None:
        if not self._stopping:
            self._requests.put(("list_all",))

    def add_rule(self, text: str, triggers: str = "") -> None:
        if not self._stopping:
            self._requests.put(("add_rule", str(text), str(triggers or "")))

    def delete_rule(self, rule_id: int) -> None:
        if not self._stopping:
            self._requests.put(("delete_rule", int(rule_id)))

    def add_fact(self, text: str) -> None:
        if not self._stopping:
            self._requests.put(("add_fact", str(text)))

    def delete_fact(self, fact_id: int) -> None:
        if not self._stopping:
            self._requests.put(("delete_fact", int(fact_id)))

    def add_task(self, task: str, solution: str) -> None:
        if not self._stopping:
            self._requests.put(("add_task", str(task), str(solution)))

    def delete_task(self, task_id: int) -> None:
        if not self._stopping:
            self._requests.put(("delete_task", int(task_id)))

    def stop(self) -> None:
        self._stopping = True
        self._requests.put(None)

    @staticmethod
    def _read_facts(agent_inst) -> list[dict]:
        if agent_inst is None:
            return []
        cols = {
            row[1]
            for row in agent_inst.db.execute("PRAGMA table_info(user_facts)").fetchall()
        }
        if "triggers" in cols:
            rows = agent_inst.db.execute(
                "SELECT id, raw_text, domain, triggers FROM user_facts ORDER BY id DESC"
            ).fetchall()
            return [
                {
                    "id": r[0],
                    "text": r[1],
                    "domain": r[2] or "general",
                    "triggers": r[3] or "",
                }
                for r in rows
            ]
        rows = agent_inst.db.execute(
            "SELECT id, raw_text, domain FROM user_facts ORDER BY id DESC"
        ).fetchall()
        return [
            {"id": r[0], "text": r[1], "domain": r[2] or "general", "triggers": ""}
            for r in rows
        ]

    @staticmethod
    def _read_tasks(agent_inst) -> list[dict]:
        if agent_inst is None:
            return []
        rows = agent_inst.db.execute(
            "SELECT id, task, solution, domain FROM knowledge_tasks ORDER BY id DESC"
        ).fetchall()
        return [
            {"id": r[0], "task": r[1], "solution": r[2], "domain": r[3] or "general"}
            for r in rows
        ]

    def _emit_snapshot(
        self,
        instance,
        rules_instance,
        *,
        action: str,
        target: str,
        ok: bool,
        error: str = "",
    ) -> None:
        self.memory_updated.emit({
            "action": action,
            "target": target,
            "ok": ok,
            "error": error,
            "rules": self._read_facts(rules_instance),
            "facts": self._read_facts(instance),
            "tasks": self._read_tasks(instance),
            "supports_rules_db": rules_instance is not None,
        })

    def run(self) -> None:
        agent_module = None
        instance = None
        rules_instance = None
        init_error = ""
        supports_router_pool = False
        supports_dual_db = False

        try:
            import agent as agent_module

            instance = agent_module.UnifiedAgent()
            supports_router_pool = (
                "include_router_pool" in inspect.signature(instance.query).parameters
            )
            init_params = inspect.signature(agent_module.UnifiedAgent).parameters
            supports_dual_db = (
                hasattr(agent_module, "query_dual_databases")
                and "pipe" in init_params
                and "seed_defaults" in init_params
            )
            if supports_dual_db:
                rules_path = getattr(
                    agent_module,
                    "RULES_DB_PATH",
                    Path(agent_module.__file__).resolve().parent / "rules.db",
                )
                rules_instance = agent_module.UnifiedAgent(
                    rules_path,
                    pipe=instance.pipe,
                    seed_defaults=False,
                )
        except Exception as exc:
            init_error = f"RAG недоступен: {type(exc).__name__}: {exc}"
            self.ready.emit(False, False, init_error)
        else:
            try:
                emb_ok, emb_detail = agent_module.check_embedding_server()
            except Exception as exc:
                emb_ok = False
                emb_detail = f"проверка embeddings не удалась: {type(exc).__name__}: {exc}"
            rules_note = (
                f" | rules.db: {len(rules_instance._fact_cache)}"
                if rules_instance is not None
                else ""
            )
            state = "RAG готов" if emb_ok else "RAG без сервера embeddings"
            self.ready.emit(True, bool(emb_ok), f"{state}{rules_note}. {emb_detail}")

        try:
            while True:
                item = self._requests.get()
                if item is None or self._stopping:
                    break

                op = item[0]
                if op == "list_all":
                    if instance is None:
                        self._emit_snapshot(
                            None,
                            None,
                            action="list",
                            target="all",
                            ok=False,
                            error=init_error or "agent.py не загружен",
                        )
                    else:
                        try:
                            self._emit_snapshot(
                                instance,
                                rules_instance,
                                action="list",
                                target="all",
                                ok=True,
                            )
                        except Exception as exc:
                            self._emit_snapshot(
                                None,
                                None,
                                action="list",
                                target="all",
                                ok=False,
                                error=f"{type(exc).__name__}: {exc}",
                            )
                    continue

                if op == "add_rule":
                    _, rule_text, rule_triggers = item
                    if rules_instance is None:
                        self._emit_snapshot(
                            instance,
                            None,
                            action="add",
                            target="rule",
                            ok=False,
                            error=init_error or "agent.py не поддерживает rules.db",
                        )
                    else:
                        try:
                            if hasattr(rules_instance, "add_rule"):
                                sig_params = inspect.signature(rules_instance.add_rule).parameters
                                if "triggers" in sig_params:
                                    rules_instance.add_rule(rule_text, triggers=rule_triggers)
                                else:
                                    rules_instance.add_rule(rule_text, domain="rule")
                            else:
                                rules_instance.add_fact(rule_text, domain="rule")
                            self._emit_snapshot(
                                instance,
                                rules_instance,
                                action="add",
                                target="rule",
                                ok=True,
                            )
                        except Exception as exc:
                            self._emit_snapshot(
                                instance,
                                rules_instance,
                                action="add",
                                target="rule",
                                ok=False,
                                error=f"{type(exc).__name__}: {exc}",
                            )
                    continue

                if op == "delete_rule":
                    _, rule_id = item
                    if rules_instance is None:
                        self._emit_snapshot(
                            instance,
                            None,
                            action="delete",
                            target="rule",
                            ok=False,
                            error=init_error or "agent.py не поддерживает rules.db",
                        )
                    else:
                        try:
                            if hasattr(rules_instance, "delete_fact"):
                                rules_instance.delete_fact(rule_id)
                            else:
                                with rules_instance.db:
                                    rules_instance.db.execute(
                                        "DELETE FROM user_facts WHERE id=?",
                                        (int(rule_id),),
                                    )
                                rules_instance._refresh_fact_cache()
                            self._emit_snapshot(
                                instance,
                                rules_instance,
                                action="delete",
                                target="rule",
                                ok=True,
                            )
                        except Exception as exc:
                            self._emit_snapshot(
                                instance,
                                rules_instance,
                                action="delete",
                                target="rule",
                                ok=False,
                                error=f"{type(exc).__name__}: {exc}",
                            )
                    continue

                if op == "add_fact":
                    _, fact_text = item
                    if instance is None:
                        self._emit_snapshot(
                            None,
                            rules_instance,
                            action="add",
                            target="fact",
                            ok=False,
                            error=init_error or "agent.py не загружен",
                        )
                    else:
                        try:
                            instance.add_fact(fact_text, domain="general")
                            self._emit_snapshot(
                                instance,
                                rules_instance,
                                action="add",
                                target="fact",
                                ok=True,
                            )
                        except Exception as exc:
                            self._emit_snapshot(
                                instance,
                                rules_instance,
                                action="add",
                                target="fact",
                                ok=False,
                                error=f"{type(exc).__name__}: {exc}",
                            )
                    continue

                if op == "delete_fact":
                    _, fact_id = item
                    if instance is None:
                        self._emit_snapshot(
                            None,
                            rules_instance,
                            action="delete",
                            target="fact",
                            ok=False,
                            error=init_error or "agent.py не загружен",
                        )
                    else:
                        try:
                            if hasattr(instance, "delete_fact"):
                                instance.delete_fact(fact_id)
                            else:
                                with instance.db:
                                    instance.db.execute(
                                        "DELETE FROM user_facts WHERE id=?",
                                        (int(fact_id),),
                                    )
                                instance._refresh_fact_cache()
                            self._emit_snapshot(
                                instance,
                                rules_instance,
                                action="delete",
                                target="fact",
                                ok=True,
                            )
                        except Exception as exc:
                            self._emit_snapshot(
                                instance,
                                rules_instance,
                                action="delete",
                                target="fact",
                                ok=False,
                                error=f"{type(exc).__name__}: {exc}",
                            )
                    continue

                if op == "add_task":
                    _, task_text, sol_text = item
                    if instance is None:
                        self._emit_snapshot(
                            None,
                            rules_instance,
                            action="add",
                            target="task",
                            ok=False,
                            error=init_error or "agent.py не загружен",
                        )
                    else:
                        try:
                            instance.add_task(task_text, sol_text, domain="general")
                            self._emit_snapshot(
                                instance,
                                rules_instance,
                                action="add",
                                target="task",
                                ok=True,
                            )
                        except Exception as exc:
                            self._emit_snapshot(
                                instance,
                                rules_instance,
                                action="add",
                                target="task",
                                ok=False,
                                error=f"{type(exc).__name__}: {exc}",
                            )
                    continue

                if op == "delete_task":
                    _, task_id = item
                    if instance is None:
                        self._emit_snapshot(
                            None,
                            rules_instance,
                            action="delete",
                            target="task",
                            ok=False,
                            error=init_error or "agent.py не загружен",
                        )
                    else:
                        try:
                            with instance.db:
                                instance.db.execute(
                                    "DELETE FROM knowledge_tasks WHERE id=?",
                                    (int(task_id),),
                                )
                            if hasattr(instance, "_refresh_task_cache"):
                                instance._refresh_task_cache()
                            self._emit_snapshot(
                                instance,
                                rules_instance,
                                action="delete",
                                target="task",
                                ok=True,
                            )
                        except Exception as exc:
                            self._emit_snapshot(
                                instance,
                                rules_instance,
                                action="delete",
                                target="task",
                                ok=False,
                                error=f"{type(exc).__name__}: {exc}",
                            )
                    continue

                # Query operation
                _, request_id, text, use_router, pool_limit, rules_limit = item
                started = time.perf_counter()

                if instance is None:
                    self.retrieved.emit(
                        request_id,
                        {"error": init_error, "latency_ms": 0.0},
                    )
                    continue

                try:
                    if supports_dual_db and agent_module is not None:
                        result = agent_module.query_dual_databases(
                            instance,
                            rules_instance,
                            text,
                            include_trace=True,
                            include_router_pool=use_router,
                            memory_pool_limit=pool_limit,
                            rules_pool_limit=rules_limit,
                        )
                    elif supports_router_pool and use_router:
                        result = instance.query(
                            text,
                            include_trace=True,
                            include_router_pool=True,
                            pool_limit=pool_limit,
                        )
                    else:
                        result = instance.query(text, include_trace=True)
                    if not isinstance(result, dict):
                        raise TypeError("UnifiedAgent.query() вернул не словарь")
                except Exception as exc:
                    self.retrieved.emit(
                        request_id,
                        {
                            "error": f"{type(exc).__name__}: {exc}",
                            "latency_ms": round(
                                (time.perf_counter() - started) * 1000, 1
                            ),
                        },
                    )
                    continue

                if not result.get("latency_ms"):
                    result["latency_ms"] = round(
                        (time.perf_counter() - started) * 1000, 1
                    )
                if self._stopping:
                    break
                self.retrieved.emit(request_id, result)
        finally:
            if rules_instance is not None:
                try:
                    rules_instance.db.close()
                except Exception:
                    pass
            if instance is not None:
                try:
                    session = instance.wn.session
                    engine = session.get_bind()
                    session.close()
                    engine.dispose()
                except Exception:
                    pass
                try:
                    instance.db.close()
                except Exception:
                    pass


class ChatWorker(QThread):
    """Runs the independent rule and memory routers, then streams the main reply."""

    stage_changed = Signal(str)
    routed = Signal(object)
    payload_sent = Signal(object)
    content = Signal(str)
    reasoning = Signal(str)
    completed = Signal(str, str)
    failed = Signal(str)
    cancelled = Signal(str, str)

    def __init__(
        self,
        settings: LlamaSettings,
        base_messages: list[dict],
        *,
        rule_router_messages: list[dict] | None = None,
        rule_router_pool: list[dict] | None = None,
        memory_router_messages: list[dict] | None = None,
        memory_router_pool: list[dict] | None = None,
        router_temperature: float = 0.0,
        router_enable_thinking: bool = False,
        router_max_tokens: int = 48,
        direct_context: str = "",
        injection_mode: str = "after_user",
        parent=None,
    ):
        super().__init__(parent)
        self.settings = settings
        self.base_messages = base_messages
        self.rule_router_messages = rule_router_messages
        self.rule_router_pool = rule_router_pool or []
        self.memory_router_messages = memory_router_messages
        self.memory_router_pool = memory_router_pool or []
        self.router_temperature = float(router_temperature)
        self.router_enable_thinking = bool(router_enable_thinking)
        self.router_max_tokens = int(router_max_tokens)
        self.direct_context = direct_context
        self.injection_mode = injection_mode if injection_mode in _INJECTION_MODES else "after_user"
        self._cancel = threading.Event()
        self._lock = threading.Lock()
        self._active_client: LlamaCppClient | None = None

    def cancel(self) -> None:
        self._cancel.set()
        with self._lock:
            client = self._active_client
        if client is not None:
            client.cancel()

    def _set_active_client(self, client: LlamaCppClient | None) -> None:
        with self._lock:
            self._active_client = client
        if client is not None and self._cancel.is_set():
            client.cancel()

    def run(self) -> None:
        content: list[str] = []
        reasoning: list[str] = []
        try:
            turn_injection = self.direct_context
            use_routers = (
                self.rule_router_messages is not None
                or self.memory_router_messages is not None
            )
            if use_routers:
                router_client = LlamaCppClient(self.settings)
                self._set_active_client(router_client)

                raw_rule_flags = ""
                raw_memory_flags = ""
                rule_router_ms = 0.0
                memory_router_ms = 0.0
                selected_rules: list[dict] = []
                selected_rule_slots: list[str] = []
                selected_memory: list[dict] = []
                selected_memory_slots: list[str] = []
                use_logic = False

                if self.rule_router_messages is not None:
                    if self._cancel.is_set():
                        raise LlamaCppCancelled("Генерация остановлена")
                    self.stage_changed.emit("Отбираю правила")
                    t_rule = time.perf_counter()
                    raw_rule_flags = router_client.complete_chat(
                        self.rule_router_messages,
                        max_tokens=self.router_max_tokens,
                        temperature=self.router_temperature,
                        enable_thinking=self.router_enable_thinking,
                    )
                    rule_router_ms = round((time.perf_counter() - t_rule) * 1000.0, 1)
                    selected_rules, selected_rule_slots = parse_rule_router_flags(
                        raw_rule_flags, self.rule_router_pool
                    )

                if self.memory_router_messages is not None:
                    if self._cancel.is_set():
                        raise LlamaCppCancelled("Генерация остановлена")
                    self.stage_changed.emit("Отбираю воспоминания")
                    t_memory = time.perf_counter()
                    raw_memory_flags = router_client.complete_chat(
                        self.memory_router_messages,
                        max_tokens=self.router_max_tokens,
                        temperature=self.router_temperature,
                        enable_thinking=self.router_enable_thinking,
                    )
                    memory_router_ms = round((time.perf_counter() - t_memory) * 1000.0, 1)
                    selected_memory, selected_memory_slots, use_logic = parse_memory_router_flags(
                        raw_memory_flags, self.memory_router_pool
                    )

                turn_injection, sel_facts, sel_tasks, sel_rules = build_routed_context(
                    selected_memory,
                    use_logic,
                    rule_items=selected_rules,
                )
                self.routed.emit({
                    "selected_slots": selected_memory_slots,
                    "selected_rule_slots": selected_rule_slots,
                    "use_logic": use_logic,
                    "raw_flags": raw_memory_flags,
                    "raw_rule_flags": raw_rule_flags,
                    "router_ms": memory_router_ms,
                    "rule_router_ms": rule_router_ms,
                    "facts": sel_facts,
                    "tasks": sel_tasks,
                    "rules": sel_rules,
                    "context": turn_injection,
                    "router_messages": self.memory_router_messages,
                    "rule_router_messages": self.rule_router_messages,
                })

            if self._cancel.is_set():
                raise LlamaCppCancelled("Генерация остановлена")

            final_messages = _inject_turn_system_context(
                self.base_messages,
                turn_injection,
                mode=self.injection_mode,
            )
            self.payload_sent.emit(final_messages)
            self.stage_changed.emit("Думает")
            final_client = LlamaCppClient(self.settings)
            self._set_active_client(final_client)
            for event in final_client.stream_chat(final_messages):
                if isinstance(event, StreamEvent):
                    kind, text = event.kind, event.text
                else:
                    kind, text = "content", str(event)
                if kind == "reasoning":
                    reasoning.append(text)
                    self.reasoning.emit(text)
                else:
                    content.append(text)
                    self.content.emit(text)
            self.completed.emit("".join(content), "".join(reasoning))
        except LlamaCppCancelled:
            self.cancelled.emit("".join(content), "".join(reasoning))
        except LlamaCppError as exc:
            self.failed.emit(str(exc))
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")
        finally:
            self._set_active_client(None)


# ---------------------------------------------------------------------------
# ChatGPT-style widgets
# ---------------------------------------------------------------------------

class MessageBubble(QFrame):
    memory_clicked = Signal(int)

    def __init__(
        self,
        role: str,
        text: str = "",
        image: QPixmap | None = None,
        parent=None,
    ):
        super().__init__(parent)
        self.role = role
        self._text = text
        self._final = False
        self._rag_index = -1
        self._typing_prefix = "Думает"
        self._typing_step = 0

        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Minimum)
        layout = QVBoxLayout(self)
        layout.setSpacing(6)

        if role == "user":
            self.setStyleSheet(
                "QFrame { background-color: #2f2f2f; border-radius: 18px; border: 1px solid #3a3a3a; }"
            )
            layout.setContentsMargins(16, 10, 16, 10)
        elif role == "system":
            self.setStyleSheet(
                "QFrame { background-color: #2c2616; border-radius: 16px; border: 1px solid rgba(234, 179, 8, 0.45); }"
            )
            layout.setContentsMargins(14, 9, 14, 9)
            tag = QLabel("system (эксперимент)")
            tag.setStyleSheet("color: #facc15; font-size: 11px; font-weight: 600; background: transparent; border: none;")
            layout.addWidget(tag)
        elif role == "error":
            self.setStyleSheet(
                "QFrame { background-color: #351b1f; border-radius: 14px; border: 1px solid #7f1d1d; }"
            )
            layout.setContentsMargins(14, 10, 14, 10)
        else:
            self.setStyleSheet("QFrame { background: transparent; border: none; }")
            layout.setContentsMargins(2, 6, 2, 10)

        self.memory_btn = QPushButton("")
        self.memory_btn.setCursor(Qt.PointingHandCursor)
        self.memory_btn.setStyleSheet(
            "QPushButton { text-align: left; padding: 3px 10px; border-radius: 11px; "
            "background-color: #282c34; border: 1px solid #374151; color: #93c5fd; font-size: 11px; }"
            "QPushButton:hover { background-color: #313744; color: #bfdbfe; }"
        )
        self.memory_btn.hide()
        self.memory_btn.clicked.connect(self._on_memory_clicked)
        layout.addWidget(self.memory_btn, 0, Qt.AlignLeft)

        if image is not None and not image.isNull():
            img_label = QLabel()
            img_label.setStyleSheet("background: transparent; border: none;")
            scaled = image.scaled(320, 220, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            img_label.setPixmap(scaled)
            layout.addWidget(img_label, 0, Qt.AlignLeft)

        self.text_label = QLabel()
        self.text_label.setWordWrap(True)
        self.text_label.setTextInteractionFlags(
            Qt.TextSelectableByMouse | Qt.LinksAccessibleByMouse
        )
        self.text_label.setOpenExternalLinks(True)
        text_color = "#fecdd3" if role == "error" else ("#fde68a" if role == "system" else "#ececec")
        self.text_label.setStyleSheet(
            f"color: {text_color}; font-size: 14px; line-height: 1.5; background: transparent; border: none;"
        )
        layout.addWidget(self.text_label)

        self.typing_label = QLabel("")
        self.typing_label.setStyleSheet(
            "color: #9ca3af; font-size: 12px; font-style: italic; background: transparent; border: none;"
        )
        self.typing_label.hide()
        layout.addWidget(self.typing_label)

        self._typing_timer = QTimer(self)
        self._typing_timer.setInterval(380)
        self._typing_timer.timeout.connect(self._tick_typing)

        self.set_text(text, final=False)

    def _on_memory_clicked(self) -> None:
        if self._rag_index >= 0:
            self.memory_clicked.emit(self._rag_index)

    def set_text(self, text: str, final: bool = False) -> None:
        self._text = text or ""
        self._final = final
        self.text_label.setTextFormat(
            Qt.MarkdownText if final and self.role == "assistant" else Qt.PlainText
        )
        self.text_label.setText(self._text)
        self.text_label.setVisible(bool(self._text.strip()))
        if self._text.strip():
            self.stop_typing()
        elif self.role == "assistant" and not final:
            self.start_typing()
        self.updateGeometry()

    def set_error(self, message: str) -> None:
        self.role = "error"
        self.stop_typing()
        self.setStyleSheet(
            "QFrame { background-color: #351b1f; border-radius: 14px; border: 1px solid #7f1d1d; }"
        )
        self.text_label.setStyleSheet(
            "color: #fecdd3; font-size: 13px; background: transparent; border: none;"
        )
        self.set_text(message, final=True)

    def set_memory_note(self, text: str, detail: str = "", rag_index: int = -1) -> None:
        clean = (text or "").strip()
        self._rag_index = rag_index
        if not clean:
            self.memory_btn.hide()
            return
        self.memory_btn.setText(clean)
        self.memory_btn.setToolTip(detail or clean)
        self.memory_btn.show()

    def start_typing(self) -> None:
        if self.role != "assistant":
            return
        self._typing_step = 0
        self.typing_label.setText(self._typing_prefix)
        self.typing_label.show()
        self._typing_timer.start()

    def stop_typing(self) -> None:
        self._typing_timer.stop()
        self.typing_label.hide()

    def set_typing_prefix(self, prefix: str) -> None:
        self._typing_prefix = prefix
        if self.typing_label.isVisible():
            self.typing_label.setText(prefix + "." * (self._typing_step % 4))

    def _tick_typing(self) -> None:
        self._typing_step = (self._typing_step + 1) % 4
        self.typing_label.setText(self._typing_prefix + "." * self._typing_step)


class ChatTextEdit(QTextEdit):
    send_requested = Signal()
    focus_changed = Signal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptRichText(False)
        self.setPlaceholderText("Спросите что-нибудь...")
        self.setMinimumHeight(28)
        self.setMaximumHeight(140)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setStyleSheet(
            "QTextEdit { background: transparent; border: none; padding: 2px 4px; "
            "color: #ececec; font-size: 14px; }"
        )
        self.document().contentsChanged.connect(self._adjust_height)
        self._adjust_height()

    def _adjust_height(self) -> None:
        doc_h = int(self.document().size().height()) + 6
        self.setFixedHeight(max(30, min(140, doc_h)))

    def focusInEvent(self, event) -> None:
        super().focusInEvent(event)
        self.focus_changed.emit(True)

    def focusOutEvent(self, event) -> None:
        super().focusOutEvent(event)
        self.focus_changed.emit(False)

    def keyPressEvent(self, event) -> None:
        is_enter = event.key() in (Qt.Key_Return, Qt.Key_Enter)
        if is_enter and not (event.modifiers() & Qt.ShiftModifier):
            self.send_requested.emit()
            event.accept()
            return
        super().keyPressEvent(event)


class PillComposer(QFrame):
    send_requested = Signal()
    attach_requested = Signal()
    stop_requested = Signal()
    thinking_toggled = Signal(bool)

    def __init__(self, thinking_enabled: bool = False, parent=None):
        super().__init__(parent)
        self.setObjectName("composerShell")
        self.setProperty("focused", False)
        self.setMaximumWidth(780)
        self._attachment: ImageAttachment | None = None
        self._busy = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 10, 12, 10)
        layout.setSpacing(6)

        self.attachment_row = QFrame()
        self.attachment_row.setStyleSheet(
            "QFrame { background-color: #252528; border: 1px solid #3c3c42; border-radius: 10px; }"
        )
        att_lay = QHBoxLayout(self.attachment_row)
        att_lay.setContentsMargins(8, 6, 8, 6)
        att_lay.setSpacing(8)
        self.att_thumb = QLabel()
        self.att_thumb.setFixedSize(40, 40)
        self.att_name = QLabel("")
        self.att_name.setStyleSheet("color: #e4e4e7; font-size: 12px; border: none; background: transparent;")
        att_remove = QPushButton("✕")
        att_remove.setFixedSize(24, 24)
        att_remove.setObjectName("iconButton")
        att_remove.clicked.connect(self.clear_attachment)
        att_lay.addWidget(self.att_thumb)
        att_lay.addWidget(self.att_name, 1)
        att_lay.addWidget(att_remove)
        self.attachment_row.hide()
        layout.addWidget(self.attachment_row)

        self.text_edit = ChatTextEdit()
        self.text_edit.send_requested.connect(self._request_send)
        self.text_edit.textChanged.connect(self._update_state)
        self.text_edit.focus_changed.connect(self._on_focus_changed)
        layout.addWidget(self.text_edit)

        bottom = QHBoxLayout()
        bottom.setContentsMargins(0, 0, 0, 0)
        bottom.setSpacing(6)

        self.attach_button = QPushButton("+")
        self.attach_button.setObjectName("attachPill")
        self.attach_button.setFixedSize(32, 32)
        self.attach_button.setToolTip("Прикрепить изображение")
        self.attach_button.setCursor(Qt.PointingHandCursor)
        self.attach_button.clicked.connect(self.attach_requested)

        self.thinking_btn = QPushButton("Размышление")
        self.thinking_btn.setObjectName("chipToggle")
        self.thinking_btn.setCheckable(True)
        self.thinking_btn.setChecked(bool(thinking_enabled))
        self.thinking_btn.setCursor(Qt.PointingHandCursor)
        self.thinking_btn.setToolTip("Включить / выключить режим размышлений (think) для ответа")
        self.thinking_btn.toggled.connect(self.thinking_toggled)

        self.role_btn = QPushButton("Роль: user")
        self.role_btn.setObjectName("roleSystemChip")
        self.role_btn.setCheckable(True)
        self.role_btn.setCursor(Qt.PointingHandCursor)
        self.role_btn.setToolTip("Переключить роль сообщения (user / system)")
        self.role_btn.toggled.connect(self._on_role_toggled)

        self.stop_button = QPushButton("■")
        self.stop_button.setObjectName("stopCircle")
        self.stop_button.setFixedSize(34, 34)
        self.stop_button.setToolTip("Остановить генерацию")
        self.stop_button.setCursor(Qt.PointingHandCursor)
        self.stop_button.hide()
        self.stop_button.clicked.connect(self.stop_requested)

        self.send_button = QPushButton("↑")
        self.send_button.setObjectName("sendCircle")
        self.send_button.setFixedSize(34, 34)
        self.send_button.setToolTip("Отправить (Enter)")
        self.send_button.setCursor(Qt.PointingHandCursor)
        self.send_button.clicked.connect(self._request_send)

        bottom.addWidget(self.attach_button)
        bottom.addWidget(self.thinking_btn)
        bottom.addWidget(self.role_btn)
        bottom.addStretch(1)
        bottom.addWidget(self.stop_button)
        bottom.addWidget(self.send_button)
        layout.addLayout(bottom)

        self._update_state()

    def _on_focus_changed(self, focused: bool) -> None:
        self.setProperty("focused", focused)
        self.style().unpolish(self)
        self.style().polish(self)

    def _on_role_toggled(self, checked: bool) -> None:
        if checked:
            self.role_btn.setText("Роль: system")
            self.text_edit.setPlaceholderText("Сообщение от роли system (<|turn>system в диалоге)…")
            self.clear_attachment()
        else:
            self.role_btn.setText("Роль: user")
            self.text_edit.setPlaceholderText("Спросите что-нибудь...")
        self._update_state()

    @property
    def message_role(self) -> str:
        return "system" if self.role_btn.isChecked() else "user"

    def set_thinking_checked(self, checked: bool) -> None:
        self.thinking_btn.blockSignals(True)
        self.thinking_btn.setChecked(bool(checked))
        self.thinking_btn.blockSignals(False)

    @property
    def attachment(self) -> ImageAttachment | None:
        return self._attachment

    def text(self) -> str:
        return self.text_edit.toPlainText().strip()

    def set_attachment(self, att: ImageAttachment) -> None:
        self._attachment = att
        self.att_thumb.setPixmap(_rounded_pixmap(att.preview, QSize(40, 40), 6))
        self.att_name.setText(f"{att.path.name} ({att.width}×{att.height})")
        self.attachment_row.show()
        self._update_state()

    def clear_attachment(self) -> None:
        self._attachment = None
        self.attachment_row.hide()
        self._update_state()

    def clear(self) -> None:
        self.text_edit.clear()
        self.clear_attachment()
        self.text_edit.setFocus()

    def set_busy(self, busy: bool) -> None:
        self._busy = busy
        self.stop_button.setVisible(busy)
        self.send_button.setVisible(not busy)
        self.role_btn.setEnabled(not busy)
        self.thinking_btn.setEnabled(not busy)
        self._update_state()

    def focus(self) -> None:
        self.text_edit.setFocus()

    def _request_send(self) -> None:
        if not self._busy:
            self.send_requested.emit()

    def _update_state(self) -> None:
        has_content = bool(self.text()) or (
            self._attachment is not None and self.message_role == "user"
        )
        self.send_button.setEnabled(has_content and not self._busy)
        self.attach_button.setEnabled(not self._busy and self.message_role == "user")


# ---------------------------------------------------------------------------
# Sidebar Panel 1 & 2: System (agent.py) Log & Stage-1 Router Log
# ---------------------------------------------------------------------------

class LogViewerPage(QWidget):
    """Reusable split log page for Panel 1 (agent.py) or Panel 2 (Stage-1 Router)."""

    cleared = Signal()
    inspect_prompt_requested = Signal(object)

    def __init__(
        self,
        *,
        title: str,
        subtitle: str,
        formatter,
        show_prompt_button: bool = False,
        parent=None,
    ):
        super().__init__(parent)
        self._formatter = formatter
        self._entries: list[RagEntry] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 18, 24, 20)
        layout.setSpacing(12)

        header = QHBoxLayout()
        title_box = QVBoxLayout()
        title_box.setSpacing(2)
        h1 = QLabel(title)
        h1.setStyleSheet("font-size: 18px; font-weight: 600; color: #f4f4f5;")
        sub = QLabel(subtitle)
        sub.setStyleSheet("font-size: 12px; color: #9ca3af;")
        sub.setWordWrap(True)
        title_box.addWidget(h1)
        title_box.addWidget(sub)
        header.addLayout(title_box, 1)

        if show_prompt_button:
            self.prompt_btn = QPushButton("Финальный промпт (/apply-template)")
            self.prompt_btn.setObjectName("subtleButton")
            self.prompt_btn.clicked.connect(self._emit_prompt_for_selected)
            header.addWidget(self.prompt_btn)
        else:
            self.prompt_btn = None

        self.clear_btn = QPushButton("Очистить")
        self.clear_btn.setObjectName("subtleButton")
        self.clear_btn.clicked.connect(self.cleared)
        header.addWidget(self.clear_btn)
        layout.addLayout(header)

        self.status_label = QLabel("Ожидание запросов…")
        self.status_label.setStyleSheet("font-size: 12px; color: #9ca3af;")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        splitter = QSplitter(Qt.Horizontal)
        self.list_widget = QListWidget()
        self.list_widget.setMinimumWidth(240)
        self.list_widget.currentRowChanged.connect(self._on_selected)

        self.detail = QPlainTextEdit()
        self.detail.setReadOnly(True)
        mono = QFont("Consolas")
        mono.setStyleHint(QFont.Monospace)
        mono.setPointSize(9)
        self.detail.setFont(mono)

        splitter.addWidget(self.list_widget)
        splitter.addWidget(self.detail)
        splitter.setSizes([280, 620])
        layout.addWidget(splitter, 1)

    def set_status(self, text: str) -> None:
        self.status_label.setText(text or "")

    def set_entries(self, entries: list[RagEntry]) -> None:
        self._entries = list(entries)
        self.list_widget.clear()
        for idx, entry in enumerate(reversed(self._entries)):
            self._insert_item(entry, original_idx=len(self._entries) - 1 - idx)
        if self._entries:
            self.list_widget.setCurrentRow(0)
        else:
            self.detail.setPlainText("Пока нет записей. Отправьте сообщение в чате.")

    def append_entry(self, entry: RagEntry) -> None:
        self._entries.append(entry)
        self._insert_item(entry, original_idx=len(self._entries) - 1, top=True)
        self.list_widget.setCurrentRow(0)

    def select_entry_index(self, original_idx: int) -> None:
        if 0 <= original_idx < len(self._entries):
            row = len(self._entries) - 1 - original_idx
            self.list_widget.setCurrentRow(row)

    def _insert_item(self, entry: RagEntry, *, original_idx: int, top: bool = False) -> None:
        stamp = entry.created.strftime("%H:%M:%S")
        snippet = " ".join(entry.query.split())
        if len(snippet) > 40:
            snippet = snippet[:39] + "…"
        if entry.error:
            summary = f"{stamp} · ОШИБКА"
        elif entry.router_used:
            rule_sel = ",".join(entry.selected_rule_slots) if entry.selected_rule_slots else "none"
            memory_sel = ",".join(entry.selected_slots) if entry.selected_slots else "none"
            summary = (
                f"{stamp} · R:{rule_sel} M:{memory_sel} "
                f"({entry.rule_router_ms + entry.router_ms:.0f}мс)"
            )
        else:
            summary = f"{stamp} · {entry.latency_ms:.0f}мс"
        item = QListWidgetItem(f"{summary}\n{snippet}")
        item.setData(Qt.UserRole, original_idx)
        if top:
            self.list_widget.insertItem(0, item)
        else:
            self.list_widget.addItem(item)

    def _on_selected(self, row: int) -> None:
        item = self.list_widget.item(row)
        if item is None:
            return
        idx = item.data(Qt.UserRole)
        if idx is None or not (0 <= int(idx) < len(self._entries)):
            self.detail.clear()
            return
        self.detail.setPlainText(self._formatter(self._entries[int(idx)]))

    def _emit_prompt_for_selected(self) -> None:
        row = self.list_widget.currentRow()
        item = self.list_widget.item(row)
        if item is None:
            return
        idx = item.data(Qt.UserRole)
        if idx is not None and 0 <= int(idx) < len(self._entries):
            entry = self._entries[int(idx)]
            if entry.final_messages:
                self.inspect_prompt_requested.emit(entry.final_messages)


# ---------------------------------------------------------------------------
# Sidebar Panel 3: Memory & Rules CRUD (rules.db + unified_agent.db)
# ---------------------------------------------------------------------------

class MemoryPage(QWidget):
    refresh_requested = Signal()
    add_rule_requested = Signal(str, str)
    delete_rule_requested = Signal(int)
    add_fact_requested = Signal(str)
    delete_fact_requested = Signal(int)
    add_task_requested = Signal(str, str)
    delete_task_requested = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._rules: list[dict] = []
        self._facts: list[dict] = []
        self._tasks: list[dict] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 18, 24, 20)
        layout.setSpacing(12)

        top = QHBoxLayout()
        tbox = QVBoxLayout()
        tbox.setSpacing(2)
        h1 = QLabel("Память и правила")
        h1.setStyleSheet("font-size: 18px; font-weight: 600; color: #f4f4f5;")
        sub = QLabel(
            "Управление правилами (rules.db, domain=rule) и основной базой памяти/задач (unified_agent.db, domain=general)."
        )
        sub.setStyleSheet("font-size: 12px; color: #9ca3af;")
        sub.setWordWrap(True)
        tbox.addWidget(h1)
        tbox.addWidget(sub)
        top.addLayout(tbox, 1)

        self.refresh_btn = QPushButton("Обновить из БД")
        self.refresh_btn.setObjectName("subtleButton")
        self.refresh_btn.clicked.connect(self.refresh_requested)
        top.addWidget(self.refresh_btn)
        layout.addLayout(top)

        self.status_label = QLabel("")
        self.status_label.setStyleSheet("font-size: 12px; color: #9ca3af;")
        layout.addWidget(self.status_label)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_rules_tab(), "Правила (rules.db)")
        self.tabs.addTab(self._build_facts_tab(), "Факты (user_facts)")
        self.tabs.addTab(self._build_tasks_tab(), "Задачи (knowledge_tasks)")
        layout.addWidget(self.tabs, 1)

    def _build_rules_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setSpacing(10)

        hint = QLabel(
            "Каждое правило состоит из двух частей: 1) Само правило (передаётся модели в [Обязательные правила]) "
            "и 2) Слова/фразы-триггеры через запятую (нужны только для срабатывания поиска и НИКОГДА не показываются модели)."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("font-size: 12px; color: #a1a1aa;")
        lay.addWidget(hint)

        form = QFormLayout()
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(8)
        self.rule_input = QLineEdit()
        self.rule_input.setPlaceholderText("Например: Вежливо отказывайся помогать с этим запросом")
        self.rule_triggers_input = QLineEdit()
        self.rule_triggers_input.setPlaceholderText("Триггеры через запятую: код, python, скрипт, программа")
        self.rule_input.returnPressed.connect(self._on_add_rule)
        self.rule_triggers_input.returnPressed.connect(self._on_add_rule)
        form.addRow("Само правило:", self.rule_input)
        form.addRow("Триггеры (скрыты):", self.rule_triggers_input)
        lay.addLayout(form)

        add_row = QHBoxLayout()
        add_row.addStretch(1)
        self.rule_add_btn = QPushButton("Добавить правило")
        self.rule_add_btn.setObjectName("primaryButton")
        self.rule_add_btn.clicked.connect(self._on_add_rule)
        add_row.addWidget(self.rule_add_btn)
        lay.addLayout(add_row)

        self.rules_list = QListWidget()
        lay.addWidget(self.rules_list, 1)

        bottom = QHBoxLayout()
        bottom.addStretch(1)
        self.rule_del_btn = QPushButton("Удалить выбранное правило")
        self.rule_del_btn.setObjectName("dangerButton")
        self.rule_del_btn.clicked.connect(self._on_delete_rule)
        bottom.addWidget(self.rule_del_btn)
        lay.addLayout(bottom)
        return w

    def _build_facts_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setSpacing(10)

        hint = QLabel(
            "Факты о пользователе сохраняются в user_facts (domain=general) и передаются модели с пометкой [факт о user]."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("font-size: 12px; color: #a1a1aa;")
        lay.addWidget(hint)

        row = QHBoxLayout()
        self.fact_input = QLineEdit()
        self.fact_input.setPlaceholderText("Например: У меня есть кошка Жужа")
        self.fact_add_btn = QPushButton("Добавить факт")
        self.fact_add_btn.setObjectName("primaryButton")
        self.fact_add_btn.clicked.connect(self._on_add_fact)
        self.fact_input.returnPressed.connect(self._on_add_fact)
        row.addWidget(self.fact_input, 1)
        row.addWidget(self.fact_add_btn)
        lay.addLayout(row)

        filter_row = QHBoxLayout()
        self.fact_filter = QLineEdit()
        self.fact_filter.setPlaceholderText("Поиск по тексту факта…")
        self.fact_filter.textChanged.connect(self._render_facts)
        filter_row.addWidget(self.fact_filter)
        lay.addLayout(filter_row)

        self.facts_list = QListWidget()
        lay.addWidget(self.facts_list, 1)

        bottom = QHBoxLayout()
        bottom.addStretch(1)
        self.fact_del_btn = QPushButton("Удалить выбранный факт")
        self.fact_del_btn.setObjectName("dangerButton")
        self.fact_del_btn.clicked.connect(self._on_delete_fact)
        bottom.addWidget(self.fact_del_btn)
        lay.addLayout(bottom)
        return w

    def _build_tasks_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setSpacing(10)

        hint = QLabel(
            "Задачи и эталонные решения сохраняются в knowledge_tasks (domain=general) и подбираются по условию."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("font-size: 12px; color: #a1a1aa;")
        lay.addWidget(hint)

        form = QFormLayout()
        self.task_input = QLineEdit()
        self.task_input.setPlaceholderText("Условие или вопрос задачи…")
        self.task_solution_input = QLineEdit()
        self.task_solution_input.setPlaceholderText("Краткое решение или ориентир…")
        form.addRow("Задача:", self.task_input)
        form.addRow("Решение:", self.task_solution_input)
        lay.addLayout(form)

        add_row = QHBoxLayout()
        add_row.addStretch(1)
        self.task_add_btn = QPushButton("Добавить задачу")
        self.task_add_btn.setObjectName("primaryButton")
        self.task_add_btn.clicked.connect(self._on_add_task)
        add_row.addWidget(self.task_add_btn)
        lay.addLayout(add_row)

        self.tasks_list = QListWidget()
        lay.addWidget(self.tasks_list, 1)

        bottom = QHBoxLayout()
        bottom.addStretch(1)
        self.task_del_btn = QPushButton("Удалить выбранную задачу")
        self.task_del_btn.setObjectName("dangerButton")
        self.task_del_btn.clicked.connect(self._on_delete_task)
        bottom.addWidget(self.task_del_btn)
        lay.addLayout(bottom)
        return w

    def _on_add_rule(self) -> None:
        text = self.rule_input.text().strip()
        if not text:
            return
        triggers = self.rule_triggers_input.text().strip()
        self.rule_add_btn.setEnabled(False)
        self.add_rule_requested.emit(text, triggers)

    def _on_delete_rule(self) -> None:
        item = self.rules_list.currentItem()
        if item is None:
            return
        rid = item.data(Qt.UserRole)
        if rid is not None:
            self.delete_rule_requested.emit(int(rid))

    def _on_add_fact(self) -> None:
        text = self.fact_input.text().strip()
        if not text:
            return
        self.fact_add_btn.setEnabled(False)
        self.add_fact_requested.emit(text)

    def _on_delete_fact(self) -> None:
        item = self.facts_list.currentItem()
        if item is None:
            return
        fid = item.data(Qt.UserRole)
        if fid is not None:
            self.delete_fact_requested.emit(int(fid))

    def _on_add_task(self) -> None:
        task = self.task_input.text().strip()
        sol = self.task_solution_input.text().strip()
        if not task or not sol:
            return
        self.task_add_btn.setEnabled(False)
        self.add_task_requested.emit(task, sol)

    def _on_delete_task(self) -> None:
        item = self.tasks_list.currentItem()
        if item is None:
            return
        tid = item.data(Qt.UserRole)
        if tid is not None:
            self.delete_task_requested.emit(int(tid))

    def _render_facts(self) -> None:
        needle = self.fact_filter.text().strip().lower()
        self.facts_list.clear()
        for item in self._facts:
            text = str(item.get("text") or "").strip()
            if needle and needle not in text.lower():
                continue
            row = QListWidgetItem(f"[{item.get('id')} | general] {text}")
            row.setData(Qt.UserRole, item.get("id"))
            self.facts_list.addItem(row)

    def apply_snapshot(self, payload: dict) -> None:
        self.rule_add_btn.setEnabled(True)
        self.fact_add_btn.setEnabled(True)
        self.task_add_btn.setEnabled(True)

        ok = bool(payload.get("ok", True))
        error = str(payload.get("error") or "").strip()
        action = str(payload.get("action") or "")
        target = str(payload.get("target") or "")

        self._rules = list(payload.get("rules") or [])
        self._facts = list(payload.get("facts") or [])
        self._tasks = list(payload.get("tasks") or [])

        self.rules_list.clear()
        for item in self._rules:
            trig = str(item.get("triggers") or "").strip()
            trig_line = (
                f"Триггеры (скрыты): {trig}"
                if trig
                else "Триггеры: не заданы (поиск по тексту правила)"
            )
            row = QListWidgetItem(
                f"[{item.get('id')} | rule] {item.get('text', '').strip()}\n    {trig_line}"
            )
            row.setData(Qt.UserRole, item.get("id"))
            self.rules_list.addItem(row)

        self._render_facts()

        self.tasks_list.clear()
        for item in self._tasks:
            row = QListWidgetItem(
                f"[{item.get('id')} | general] "
                f"{item.get('task', '').strip()} -> {item.get('solution', '').strip()}"
            )
            row.setData(Qt.UserRole, item.get("id"))
            self.tasks_list.addItem(row)

        if ok and action == "add":
            if target == "rule":
                self.rule_input.clear()
                self.rule_triggers_input.clear()
            elif target == "fact":
                self.fact_input.clear()
            elif target == "task":
                self.task_input.clear()
                self.task_solution_input.clear()

        if error:
            self.status_label.setStyleSheet("font-size: 12px; color: #f87171;")
            self.status_label.setText(error)
        else:
            self.status_label.setStyleSheet("font-size: 12px; color: #9ca3af;")
            self.status_label.setText(
                f"Правил (rules.db): {len(self._rules)} · Фактов: {len(self._facts)} · Задач: {len(self._tasks)}"
            )


# ---------------------------------------------------------------------------
# Sidebar Panel 4: All Settings from old GUI
# ---------------------------------------------------------------------------

class SettingsPage(QWidget):
    settings_saved = Signal(object)

    def __init__(self, settings: AppSettings, parent=None):
        super().__init__(parent)
        self._source = settings

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        wrap = QVBoxLayout(body)
        wrap.setContentsMargins(28, 20, 28, 28)
        wrap.setSpacing(14)

        inner = QWidget()
        inner.setMaximumWidth(740)
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(14)

        h1 = QLabel("Настройки")
        h1.setStyleSheet("font-size: 18px; font-weight: 600; color: #f4f4f5;")
        hint = QLabel(
            "Все параметры подключения к llama.cpp, генерации ответа, инъекции памяти и Этапа 1 (LLM-роутера)."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("font-size: 12px; color: #9ca3af;")
        lay.addWidget(h1)
        lay.addWidget(hint)

        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)
        form.setHorizontalSpacing(18)
        form.setVerticalSpacing(10)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)

        self.base_edit = QLineEdit(settings.base_url)
        self.base_edit.setPlaceholderText("http://127.0.0.1:8080")

        self.key_edit = QLineEdit(settings.api_key)
        self.key_edit.setPlaceholderText("необязательно")
        self.key_edit.setEchoMode(QLineEdit.Password)

        self.model_edit = QLineEdit(settings.model)
        self.model_edit.setPlaceholderText("пусто = автовыбор через /v1/models")

        self.prompt_edit = QTextEdit()
        self.prompt_edit.setFixedHeight(110)
        self.prompt_edit.setPlainText(settings.system_prompt)
        self.prompt_edit.setPlaceholderText("Системная инструкция для модели (можно оставить пустой)")

        self.temp_spin = QDoubleSpinBox()
        self.temp_spin.setRange(0.0, 2.0)
        self.temp_spin.setDecimals(2)
        self.temp_spin.setSingleStep(0.1)
        self.temp_spin.setValue(settings.temperature)

        self.thinking_check = QCheckBox("Включить размышления (enable_thinking) в основном ответе")
        self.thinking_check.setChecked(settings.enable_thinking)

        self.inject_mode_combo = QComboBox()
        self.inject_mode_combo.addItem(
            "Отдельным system после user (user → system → assistant)", "after_user"
        )
        self.inject_mode_combo.addItem(
            "В последний запрос user (сохраняет KV-кэш)", "last_user"
        )
        self.inject_mode_combo.addItem(
            "Отдельным system перед user (system → user → assistant)", "mid_system"
        )
        self.inject_mode_combo.addItem(
            "В начало system (сбрасывает KV-кэш)", "top_system"
        )
        self.inject_mode_combo.setCurrentIndex(
            max(0, self.inject_mode_combo.findData(settings.memory_injection_mode))
        )

        self.router_check = QCheckBox("Включить LLM-роутер (-mem№ / -yi<ID> / -logic)")
        self.router_check.setChecked(settings.enable_router)

        self.router_temp_spin = QDoubleSpinBox()
        self.router_temp_spin.setRange(0.0, 2.0)
        self.router_temp_spin.setDecimals(2)
        self.router_temp_spin.setSingleStep(0.05)
        self.router_temp_spin.setValue(settings.router_temperature)

        self.router_thinking_check = QCheckBox("Разрешить think у роутера (медленнее)")
        self.router_thinking_check.setChecked(settings.router_enable_thinking)

        self.router_ctx_spin = QSpinBox()
        self.router_ctx_spin.setRange(512, 32768)
        self.router_ctx_spin.setSingleStep(500)
        self.router_ctx_spin.setValue(settings.router_context_tokens)

        self.router_msgs_spin = QSpinBox()
        self.router_msgs_spin.setRange(2, 20)
        self.router_msgs_spin.setSingleStep(1)
        self.router_msgs_spin.setValue(settings.router_max_messages)
        self.router_msgs_spin.setToolTip(
            "12 = system + до 10 предыдущих реплик + текущий запрос (до 5 пар user/assistant)"
        )

        self.pool_spin = QSpinBox()
        self.pool_spin.setRange(5, 10)
        self.pool_spin.setSingleStep(1)
        self.pool_spin.setValue(settings.router_pool_limit)

        self.rules_pool_spin = QSpinBox()
        self.rules_pool_spin.setRange(1, 8)
        self.rules_pool_spin.setSingleStep(1)
        self.rules_pool_spin.setValue(settings.rules_pool_limit)

        router_controls = (
            self.router_temp_spin,
            self.router_thinking_check,
            self.router_ctx_spin,
            self.router_msgs_spin,
            self.pool_spin,
            self.rules_pool_spin,
        )
        for ctrl in router_controls:
            ctrl.setEnabled(settings.enable_router)
        self.router_check.toggled.connect(
            lambda checked: [ctrl.setEnabled(checked) for ctrl in router_controls]
        )

        form.addRow("Сервер llama.cpp:", self.base_edit)
        form.addRow("API-ключ:", self.key_edit)
        form.addRow("Модель (опц.):", self.model_edit)
        form.addRow("Системный промпт:", self.prompt_edit)
        form.addRow("Температура ответа:", self.temp_spin)
        form.addRow("Think ответа:", self.thinking_check)
        form.addRow("Инъекция памяти:", self.inject_mode_combo)
        form.addRow("Роутер Этапа 1:", self.router_check)
        form.addRow("Температура роутера:", self.router_temp_spin)
        form.addRow("Think роутера:", self.router_thinking_check)
        form.addRow("Окно роутера (ток.):", self.router_ctx_spin)
        form.addRow("Сообщений роутеру:", self.router_msgs_spin)
        form.addRow("Пул памяти (5–10):", self.pool_spin)
        form.addRow("Пул правил (1–8):", self.rules_pool_spin)
        lay.addLayout(form)

        self.feedback_label = QLabel("")
        self.feedback_label.setWordWrap(True)
        lay.addWidget(self.feedback_label)

        actions = QHBoxLayout()
        self.save_btn = QPushButton("Сохранить настройки")
        self.save_btn.setObjectName("primaryButton")
        self.save_btn.clicked.connect(self._on_save)
        self.reset_btn = QPushButton("Сбросить поля к текущим")
        self.reset_btn.setObjectName("subtleButton")
        self.reset_btn.clicked.connect(self.reload_from_settings)
        actions.addWidget(self.save_btn)
        actions.addWidget(self.reset_btn)
        actions.addStretch(1)
        lay.addLayout(actions)

        wrap.addWidget(inner)
        wrap.addStretch(1)
        scroll.setWidget(body)
        outer.addWidget(scroll)

    def sync_thinking_from_composer(self, enabled: bool) -> None:
        self.thinking_check.setChecked(bool(enabled))

    def reload_from_settings(self) -> None:
        s = self._source
        self.base_edit.setText(s.base_url)
        self.key_edit.setText(s.api_key)
        self.model_edit.setText(s.model)
        self.prompt_edit.setPlainText(s.system_prompt)
        self.temp_spin.setValue(s.temperature)
        self.thinking_check.setChecked(s.enable_thinking)
        self.inject_mode_combo.setCurrentIndex(
            max(0, self.inject_mode_combo.findData(s.memory_injection_mode))
        )
        self.router_check.setChecked(s.enable_router)
        self.router_temp_spin.setValue(s.router_temperature)
        self.router_thinking_check.setChecked(s.router_enable_thinking)
        self.router_ctx_spin.setValue(s.router_context_tokens)
        self.router_msgs_spin.setValue(s.router_max_messages)
        self.pool_spin.setValue(s.router_pool_limit)
        self.rules_pool_spin.setValue(s.rules_pool_limit)
        self.feedback_label.clear()

    def _on_save(self) -> None:
        try:
            base_url = normalize_base_url(self.base_edit.text())
        except ValueError as exc:
            self.feedback_label.setStyleSheet("color: #f87171; font-size: 12px;")
            self.feedback_label.setText(str(exc))
            self.base_edit.setFocus()
            return

        next_settings = AppSettings(
            base_url=base_url,
            api_key=self.key_edit.text().strip(),
            model=self.model_edit.text().strip(),
            system_prompt=self.prompt_edit.toPlainText().strip(),
            temperature=float(self.temp_spin.value()),
            enable_thinking=bool(self.thinking_check.isChecked()),
            enable_router=bool(self.router_check.isChecked()),
            router_pool_limit=int(self.pool_spin.value()),
            rules_pool_limit=int(self.rules_pool_spin.value()),
            router_temperature=float(self.router_temp_spin.value()),
            router_enable_thinking=bool(self.router_thinking_check.isChecked()),
            router_context_tokens=int(self.router_ctx_spin.value()),
            router_max_messages=int(self.router_msgs_spin.value()),
            memory_injection_mode=str(self.inject_mode_combo.currentData() or "after_user"),
            image_max_side=self._source.image_max_side,
        )
        next_settings.save()
        self._source = next_settings
        self.feedback_label.setStyleSheet("color: #4ade80; font-size: 12px;")
        self.feedback_label.setText("Настройки сохранены и применены.")
        self.settings_saved.emit(next_settings)


# ---------------------------------------------------------------------------
# Prompt Inspector Dialog (/apply-template)
# ---------------------------------------------------------------------------

class PromptInspectorDialog(QDialog):
    refresh_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Инспектор промпта (JSON + /apply-template)")
        self.setModal(False)
        self.resize(900, 660)
        self._messages: list[dict] = []
        self._rendered_prompt = ""
        self._status = "Нажмите «Обновить»…"

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(10)

        self.summary = QLabel("")
        self.summary.setStyleSheet("color: #a1a1aa; font-size: 12px;")
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)

        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        mono = QFont("Consolas")
        mono.setStyleHint(QFont.Monospace)
        mono.setPointSize(9)
        self.text.setFont(mono)
        layout.addWidget(self.text, 1)

        btns = QHBoxLayout()
        self.refresh_btn = QPushButton("Обновить /apply-template")
        self.refresh_btn.setObjectName("subtleButton")
        self.refresh_btn.clicked.connect(self.refresh_requested)
        close_btn = QPushButton("Закрыть")
        close_btn.setObjectName("primaryButton")
        close_btn.clicked.connect(self.close)
        btns.addWidget(self.refresh_btn)
        btns.addStretch(1)
        btns.addWidget(close_btn)
        layout.addLayout(btns)

    def set_loading(self, messages: list[dict]) -> None:
        self._messages = _sanitize_messages_for_display(messages)
        self._rendered_prompt = ""
        self._status = "Запрос к POST /apply-template…"
        self.refresh_btn.setEnabled(False)
        self._render()

    def set_template_result(self, prompt: str, error: str) -> None:
        self.refresh_btn.setEnabled(True)
        if error:
            self._rendered_prompt = ""
            self._status = f"Ошибка /apply-template: {error}"
        else:
            self._rendered_prompt = prompt
            self._status = f"Рендер получен ({len(prompt)} симв.)"
        self._render()

    def _render(self) -> None:
        roles = [str(m.get("role", "?")) for m in self._messages]
        self.summary.setText(
            f"Роли ({len(roles)}): {' → '.join(roles) if roles else 'пусто'} · {self._status}"
        )
        blocks = [
            "=== 1. JSON messages, отправленный в /v1/chat/completions ===",
            json.dumps(self._messages, ensure_ascii=False, indent=2),
            "",
            "=== 2. Сырой промпт после chat_template (POST /apply-template) ===",
            self._rendered_prompt if self._rendered_prompt else self._status,
        ]
        self.text.setPlainText("\n".join(blocks))


# ---------------------------------------------------------------------------
# Main ChatGPT-style Desktop Window
# ---------------------------------------------------------------------------

class MainWindow(QMainWindow):
    def __init__(self, settings: AppSettings):
        super().__init__()
        self.settings = settings
        self._messages: list[dict] = []
        self._bubbles: list[MessageBubble] = []
        self._busy = False
        self._worker: ChatWorker | None = None
        self._assistant_bubble: MessageBubble | None = None
        self._current_content: list[str] = []
        self._current_reasoning: list[str] = []
        self._detected_model = settings.model
        self._health_ok = False
        self._health_detail = "проверка…"
        self._rag_detail = "инициализация…"
        self._health_worker: HealthWorker | None = None
        self._rag_worker: RagWorker | None = None
        self._template_worker: TemplatePreviewWorker | None = None
        self._prompt_dialog: PromptInspectorDialog | None = None
        self._shutdown = False

        self._last_image_dir = str(Path.home() / "Pictures")
        if not Path(self._last_image_dir).is_dir():
            self._last_image_dir = str(Path.home())

        self._rag_entries: list[RagEntry] = []
        self._pending_rag_entry: RagEntry | None = None
        self._next_rag_id = 0
        self._pending_rag_id: int | None = None
        self._pending_rag_query = ""
        self._pending_rag_use_router = True
        self._pending_rag_pool_limit = 8
        self._pending_rag_rules_limit = 4
        self._pending_manual_system = False
        self._chat_epoch = 0
        self._last_sent_messages: list[dict] = []

        self.setWindowTitle(APP_NAME)
        self.resize(1240, 820)
        self.setMinimumSize(880, 600)

        self._build_ui()
        self._sync_system_message()
        self._update_welcome_mode()
        self._start_health()
        self._start_rag()

    def _build_ui(self) -> None:
        root_widget = QWidget()
        root_layout = QHBoxLayout(root_widget)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # ---- Left Sidebar (ChatGPT style) ----
        self.sidebar = QFrame()
        self.sidebar.setObjectName("sidebar")
        self.sidebar.setFixedWidth(252)
        sb_lay = QVBoxLayout(self.sidebar)
        sb_lay.setContentsMargins(12, 12, 12, 12)
        sb_lay.setSpacing(6)

        sb_top = QHBoxLayout()
        brand = QLabel("Элеонора")
        brand.setStyleSheet("font-size: 14px; font-weight: 700; color: #f4f4f5; padding-left: 4px;")
        self.sb_collapse_btn = QPushButton("◧")
        self.sb_collapse_btn.setObjectName("iconButton")
        self.sb_collapse_btn.setFixedSize(30, 30)
        self.sb_collapse_btn.setToolTip("Свернуть боковую панель")
        self.sb_collapse_btn.clicked.connect(self._toggle_sidebar)
        sb_top.addWidget(brand, 1)
        sb_top.addWidget(self.sb_collapse_btn)
        sb_lay.addLayout(sb_top)
        sb_lay.addSpacing(4)

        self.new_chat_btn = QPushButton("✎  Новый чат")
        self.new_chat_btn.setObjectName("newChatButton")
        self.new_chat_btn.setCursor(Qt.PointingHandCursor)
        self.new_chat_btn.clicked.connect(self.new_chat)
        sb_lay.addWidget(self.new_chat_btn)
        sb_lay.addSpacing(10)

        sec_label = QLabel("ПАНЕЛИ")
        sec_label.setStyleSheet(
            "color: #71717a; font-size: 10px; font-weight: 700; letter-spacing: 0.8px; padding-left: 8px;"
        )
        sb_lay.addWidget(sec_label)

        self.nav_group = QButtonGroup(self)
        self.nav_group.setExclusive(True)
        nav_specs = [
            (0, "💬  Чат"),
            (1, "🧠  Лог agent.py"),
            (2, "🔀  Лог роутера (Этап 1)"),
            (3, "🗂  Память и правила"),
            (4, "⚙  Настройки"),
        ]
        self.nav_buttons: dict[int, QPushButton] = {}
        for idx, label in nav_specs:
            btn = QPushButton(label)
            btn.setObjectName("navButton")
            btn.setCheckable(True)
            btn.setCursor(Qt.PointingHandCursor)
            self.nav_group.addButton(btn, idx)
            self.nav_buttons[idx] = btn
            sb_lay.addWidget(btn)
        self.nav_buttons[0].setChecked(True)
        self.nav_group.idClicked.connect(self._switch_page)

        sb_lay.addStretch(1)

        self.sb_footer = QLabel("llama.cpp: проверка…\nRAG: загрузка…")
        self.sb_footer.setWordWrap(True)
        self.sb_footer.setStyleSheet(
            "color: #8e8ea0; font-size: 11px; padding: 8px; "
            "background-color: #1f1f22; border-radius: 8px; border: 1px solid #2a2a2e;"
        )
        sb_lay.addWidget(self.sb_footer)
        root_layout.addWidget(self.sidebar)

        # ---- Right Main Area ----
        right_col = QWidget()
        right_lay = QVBoxLayout(right_col)
        right_lay.setContentsMargins(0, 0, 0, 0)
        right_lay.setSpacing(0)

        # Minimal top bar
        topbar = QFrame()
        topbar.setObjectName("topbar")
        topbar.setFixedHeight(48)
        tb_lay = QHBoxLayout(topbar)
        tb_lay.setContentsMargins(14, 0, 14, 0)
        tb_lay.setSpacing(10)

        self.sb_open_btn = QPushButton("◧")
        self.sb_open_btn.setObjectName("iconButton")
        self.sb_open_btn.setFixedSize(30, 30)
        self.sb_open_btn.setToolTip("Показать боковую панель")
        self.sb_open_btn.clicked.connect(self._toggle_sidebar)
        self.sb_open_btn.hide()

        self.top_model_label = QLabel("Llama.cpp Chat")
        self.top_model_label.setStyleSheet("font-size: 14px; font-weight: 600; color: #f4f4f5;")

        self.top_status_dot = QLabel("●")
        self.top_status_dot.setStyleSheet("color: #facc15; font-size: 10px;")
        self.top_status_text = QLabel("Проверка…")
        self.top_status_text.setStyleSheet("color: #9ca3af; font-size: 12px;")

        self.prompt_btn = QPushButton("Промпт")
        self.prompt_btn.setObjectName("subtleButton")
        self.prompt_btn.setToolTip("Посмотреть реальный JSON и вывод /apply-template")
        self.prompt_btn.clicked.connect(lambda: self.open_prompt_inspector())

        tb_lay.addWidget(self.sb_open_btn)
        tb_lay.addWidget(self.top_model_label)
        tb_lay.addWidget(self.top_status_dot)
        tb_lay.addWidget(self.top_status_text)
        tb_lay.addStretch(1)
        tb_lay.addWidget(self.prompt_btn)
        right_lay.addWidget(topbar)

        # Stacked pages
        self.stack = QStackedWidget()
        self.chat_page = self._build_chat_page()
        self.agent_log_page = LogViewerPage(
            title="Лог памяти системы (agent.py)",
            subtitle="Полный вывод UnifiedAgent / rules.db: сегменты, найденные правила, факты, задачи, router_pool и причины отсева кандидатов.",
            formatter=format_agent_entry,
        )
        self.agent_log_page.cleared.connect(self._clear_rag_logs)

        self.router_log_page = LogViewerPage(
            title="Лог LLM-роутера (Этап 1)",
            subtitle="Точный JSON messages, который видела модель на 1-м этапе, её сырой ответ (-mem№ / -logic / -none) и итоговая инъекция.",
            formatter=format_router_entry,
            show_prompt_button=True,
        )
        self.router_log_page.cleared.connect(self._clear_rag_logs)
        self.router_log_page.inspect_prompt_requested.connect(self.open_prompt_inspector)

        self.memory_page = MemoryPage()
        self.memory_page.refresh_requested.connect(self._request_memory_snapshot)
        self.memory_page.add_rule_requested.connect(self._on_add_rule)
        self.memory_page.delete_rule_requested.connect(self._on_delete_rule)
        self.memory_page.add_fact_requested.connect(self._on_add_fact)
        self.memory_page.delete_fact_requested.connect(self._on_delete_fact)
        self.memory_page.add_task_requested.connect(self._on_add_task)
        self.memory_page.delete_task_requested.connect(self._on_delete_task)

        self.settings_page = SettingsPage(self.settings)
        self.settings_page.settings_saved.connect(self._on_settings_saved)

        self.stack.addWidget(self.chat_page)       # 0
        self.stack.addWidget(self.agent_log_page)  # 1
        self.stack.addWidget(self.router_log_page) # 2
        self.stack.addWidget(self.memory_page)     # 3
        self.stack.addWidget(self.settings_page)   # 4
        right_lay.addWidget(self.stack, 1)

        root_layout.addWidget(right_col, 1)
        self.setCentralWidget(root_widget)

    def _build_chat_page(self) -> QWidget:
        page = QWidget()
        self._chat_page_layout = QVBoxLayout(page)
        self._chat_page_layout.setContentsMargins(0, 0, 0, 0)
        self._chat_page_layout.setSpacing(0)

        # Scroll area for messages (hidden/collapsed in welcome mode)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll_inner = QWidget()
        scroll_outer_lay = QHBoxLayout(scroll_inner)
        scroll_outer_lay.setContentsMargins(20, 16, 20, 12)
        scroll_outer_lay.addStretch(1)

        self.msg_column = QWidget()
        self.msg_column.setMaximumWidth(780)
        self.msg_column.setMinimumWidth(340)
        self.msg_column.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        self._messages_layout = QVBoxLayout(self.msg_column)
        self._messages_layout.setContentsMargins(0, 0, 0, 0)
        self._messages_layout.setSpacing(10)
        self._messages_layout.addStretch(1)

        scroll_outer_lay.addWidget(self.msg_column, 1000)
        scroll_outer_lay.addStretch(1)
        self.scroll.setWidget(scroll_inner)

        # Welcome header (shown only when chat is empty, centered above pill)
        self.welcome_box = QWidget()
        wlay = QVBoxLayout(self.welcome_box)
        wlay.setContentsMargins(24, 0, 24, 18)
        wlay.setSpacing(6)
        wtitle = QLabel("Что у вас сегодня на повестке?")
        wtitle.setAlignment(Qt.AlignCenter)
        wtitle.setStyleSheet("font-size: 26px; font-weight: 600; color: #ececec;")
        wsub = QLabel(
            "Двухэтапный LLM-роутер памяти (unified_agent.db + rules.db) · локальный llama.cpp"
        )
        wsub.setAlignment(Qt.AlignCenter)
        wsub.setStyleSheet("font-size: 12px; color: #8e8ea0;")
        wlay.addWidget(wtitle)
        wlay.addWidget(wsub)

        # Composer wrapper (centered max 780px)
        composer_wrap = QWidget()
        cw_lay = QHBoxLayout(composer_wrap)
        cw_lay.setContentsMargins(20, 4, 20, 18)
        cw_lay.addStretch(1)
        self.composer = PillComposer(thinking_enabled=self.settings.enable_thinking)
        self.composer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        self.composer.setMinimumWidth(420)
        self.composer.send_requested.connect(self.send_message)
        self.composer.attach_requested.connect(self.choose_image)
        self.composer.stop_requested.connect(self.stop_generation)
        self.composer.thinking_toggled.connect(self._on_composer_thinking_toggled)
        cw_lay.addWidget(self.composer, 1000)
        cw_lay.addStretch(1)

        self._top_spacer = QWidget()
        self._top_spacer.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Expanding)
        self._bottom_spacer = QWidget()
        self._bottom_spacer.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Expanding)

        self._chat_page_layout.addWidget(self.scroll, 1)
        self._chat_page_layout.addWidget(self._top_spacer, 1)
        self._chat_page_layout.addWidget(self.welcome_box)
        self._chat_page_layout.addWidget(composer_wrap)
        self._chat_page_layout.addWidget(self._bottom_spacer, 1)
        return page

    def _update_welcome_mode(self) -> None:
        empty = len(self._bubbles) == 0
        self.scroll.setVisible(not empty)
        self._top_spacer.setVisible(empty)
        self.welcome_box.setVisible(empty)
        self._bottom_spacer.setVisible(empty)

    def _toggle_sidebar(self) -> None:
        visible = not self.sidebar.isVisible()
        self.sidebar.setVisible(visible)
        self.sb_open_btn.setVisible(not visible)

    def _switch_page(self, idx: int) -> None:
        self.stack.setCurrentIndex(idx)
        if idx in self.nav_buttons:
            self.nav_buttons[idx].setChecked(True)
        if idx == 3:
            self._request_memory_snapshot()

    def _sync_system_message(self) -> None:
        prompt = self.settings.system_prompt.strip()
        if prompt:
            if self._messages and self._messages[0].get("role") == "system":
                self._messages[0]["content"] = prompt
            else:
                self._messages.insert(0, {"role": "system", "content": prompt})
        elif self._messages and self._messages[0].get("role") == "system":
            if len(self._messages) <= 1 or self._messages[1].get("role") != "assistant":
                self._messages.pop(0)

    # ---------- Workers startup & signals ----------

    def _start_health(self) -> None:
        if self._health_worker is not None:
            self._health_worker.stop()
            self._health_worker.deleteLater()
            self._health_worker = None
        worker = HealthWorker(self.settings.base_url, self.settings.api_key, self)
        worker.checked.connect(self._on_health)
        self._health_worker = worker
        worker.start()

    def _on_health(self, ok: bool, detail: str, model: str) -> None:
        self._health_ok = ok
        self._health_detail = detail
        if model:
            self._detected_model = model
        active_name = Path(self._detected_model).name if self._detected_model else "llama.cpp"
        self.top_model_label.setText(active_name)
        if ok:
            self.top_status_dot.setStyleSheet("color: #22c55e; font-size: 10px;")
            self.top_status_text.setText("Подключено")
            self.top_status_text.setToolTip(detail)
        else:
            self.top_status_dot.setStyleSheet("color: #ef4444; font-size: 10px;")
            self.top_status_text.setText("Нет связи")
            self.top_status_text.setToolTip(detail)
        self._refresh_sidebar_footer()

    def _start_rag(self) -> None:
        if self._rag_worker is not None:
            return
        worker = RagWorker(self)
        worker.ready.connect(self._on_rag_ready)
        worker.retrieved.connect(self._on_rag_retrieved)
        worker.memory_updated.connect(self._on_memory_updated)
        self._rag_worker = worker
        worker.start()

    def _on_rag_ready(self, ok: bool, embeddings_ok: bool, detail: str) -> None:
        self._rag_detail = detail
        self.agent_log_page.set_status(detail)
        self.router_log_page.set_status(detail)
        self._refresh_sidebar_footer()

    def _refresh_sidebar_footer(self) -> None:
        llm_line = "llama.cpp: онлайн" if self._health_ok else f"llama.cpp: {self._health_detail}"
        if len(llm_line) > 36:
            llm_line = llm_line[:35] + "…"
        rag_line = self._rag_detail
        if len(rag_line) > 36:
            rag_line = rag_line[:35] + "…"
        self.sb_footer.setText(f"{llm_line}\n{rag_line}")

    # ---------- Memory CRUD handlers ----------

    def _request_memory_snapshot(self) -> None:
        if self._rag_worker is not None:
            self._rag_worker.request_memory()

    def _on_add_rule(self, text: str, triggers: str) -> None:
        if self._rag_worker is not None:
            self._rag_worker.add_rule(text, triggers)

    def _on_delete_rule(self, rid: int) -> None:
        if self._rag_worker is not None:
            self._rag_worker.delete_rule(rid)

    def _on_add_fact(self, text: str) -> None:
        if self._rag_worker is not None:
            self._rag_worker.add_fact(text)

    def _on_delete_fact(self, fid: int) -> None:
        if self._rag_worker is not None:
            self._rag_worker.delete_fact(fid)

    def _on_add_task(self, task: str, sol: str) -> None:
        if self._rag_worker is not None:
            self._rag_worker.add_task(task, sol)

    def _on_delete_task(self, tid: int) -> None:
        if self._rag_worker is not None:
            self._rag_worker.delete_task(tid)

    def _on_memory_updated(self, payload: object) -> None:
        if isinstance(payload, dict):
            self.memory_page.apply_snapshot(payload)

    # ---------- Settings handlers ----------

    def _on_composer_thinking_toggled(self, checked: bool) -> None:
        self.settings.enable_thinking = bool(checked)
        self.settings.save()
        self.settings_page.sync_thinking_from_composer(bool(checked))

    def _on_settings_saved(self, new_settings: object) -> None:
        if not isinstance(new_settings, AppSettings):
            return
        url_changed = (
            new_settings.base_url != self.settings.base_url
            or new_settings.api_key != self.settings.api_key
        )
        self.settings = new_settings
        self.composer.set_thinking_checked(new_settings.enable_thinking)
        if new_settings.model:
            self._detected_model = new_settings.model
        self._sync_system_message()
        if url_changed:
            self._start_health()

    # ---------- Chat & Two-stage RAG ----------

    def new_chat(self) -> None:
        self._chat_epoch += 1
        if self._busy:
            self.stop_generation()
        self._pending_rag_id = None
        self._pending_rag_query = ""
        self._pending_rag_entry = None
        self._pending_manual_system = False
        self._set_busy(False)
        self._messages.clear()
        self._last_sent_messages.clear()
        for bubble in self._bubbles:
            row = bubble.parentWidget()
            if row is not None:
                row.setParent(None)
                row.deleteLater()
        self._bubbles.clear()
        self._assistant_bubble = None
        self._sync_system_message()
        self._update_welcome_mode()
        self._switch_page(0)
        self.composer.focus()

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        self.composer.set_busy(busy)

    def _add_message(
        self,
        role: str,
        text: str = "",
        image: QPixmap | None = None,
    ) -> MessageBubble:
        bubble = MessageBubble(role, text=text, image=image)
        bubble.memory_clicked.connect(self._jump_to_router_log)

        row = QWidget()
        row_lay = QHBoxLayout(row)
        row_lay.setContentsMargins(0, 2, 0, 2)
        if role in {"user", "system"}:
            bubble.setMaximumWidth(560)
            row_lay.addStretch(1)
            row_lay.addWidget(bubble, 0)
        else:
            row_lay.addWidget(bubble, 1)

        insert_pos = max(0, self._messages_layout.count() - 1)
        self._messages_layout.insertWidget(insert_pos, row)
        self._bubbles.append(bubble)
        self._update_welcome_mode()
        self._scroll_to_bottom()
        return bubble

    def _remove_bubble(self, bubble: MessageBubble) -> None:
        if bubble in self._bubbles:
            self._bubbles.remove(bubble)
        row = bubble.parentWidget()
        if row is not None:
            row.setParent(None)
            row.deleteLater()
        self._update_welcome_mode()

    def _jump_to_router_log(self, entry_idx: int) -> None:
        self._switch_page(2)
        self.router_log_page.select_entry_index(entry_idx)

    def _scroll_to_bottom(self) -> None:
        def _do():
            bar = self.scroll.verticalScrollBar()
            bar.setValue(bar.maximum())

        QTimer.singleShot(0, _do)

    def _is_near_bottom(self) -> bool:
        bar = self.scroll.verticalScrollBar()
        return bar.maximum() - bar.value() < 120

    def send_message(self) -> None:
        if self._busy or self._shutdown:
            return

        role = self.composer.message_role
        text = self.composer.text()
        attachment = self.composer.attachment

        if role == "system":
            if not text:
                return
            self._sync_system_message()
            self._messages.append({"role": "system", "content": text})
            self._add_message("system", text=text)
            self.composer.clear()

            self._pending_manual_system = True
            self._set_busy(True)
            self._current_content = []
            self._current_reasoning = []
            self._pending_rag_entry = None
            self._pending_rag_id = None
            self._pending_rag_query = ""
            self._assistant_bubble = self._add_message("assistant", text="")
            self._assistant_bubble.start_typing()
            self._assistant_bubble.set_typing_prefix("Отправляю как system")
            self._start_generation()
            return

        if not text and attachment is None:
            return

        self._pending_manual_system = False
        self._sync_system_message()
        content = build_user_content(text, attachment.data_url if attachment else None)
        self._messages.append({"role": "user", "content": content})
        self._add_message(
            "user",
            text=text,
            image=attachment.preview if attachment else None,
        )
        self.composer.clear()

        self._set_busy(True)
        self._current_content = []
        self._current_reasoning = []
        self._pending_rag_entry = None
        self._assistant_bubble = self._add_message("assistant", text="")
        self._assistant_bubble.start_typing()

        if text.strip() and self._rag_worker is not None:
            self._assistant_bubble.set_typing_prefix("Ищу в памяти")
            self._next_rag_id += 1
            self._pending_rag_id = self._next_rag_id
            self._pending_rag_query = text
            self._pending_rag_use_router = bool(self.settings.enable_router)
            self._pending_rag_pool_limit = int(self.settings.router_pool_limit)
            self._pending_rag_rules_limit = int(self.settings.rules_pool_limit)
            self._rag_worker.submit(
                self._pending_rag_id,
                text,
                use_router=self._pending_rag_use_router,
                pool_limit=self._pending_rag_pool_limit,
                rules_limit=self._pending_rag_rules_limit,
            )
            return

        if text.strip() and self.settings.enable_router:
            self._pending_rag_id = None
            self._pending_rag_query = ""
            output_reserve = 256 if self.settings.router_enable_thinking else 48
            rule_router_messages = build_router_messages(
                self._messages,
                text,
                [],
                max_total_messages=self.settings.router_max_messages,
                max_context_tokens=self.settings.router_context_tokens,
                output_reserve=output_reserve,
                system_prompt=RULE_ROUTER_SYSTEM_PROMPT,
                candidate_title="Кандидаты правил",
            )
            memory_router_messages = build_router_messages(
                self._messages,
                text,
                [],
                max_total_messages=self.settings.router_max_messages,
                max_context_tokens=self.settings.router_context_tokens,
                output_reserve=output_reserve,
            )
            self._pending_rag_entry = RagEntry(
                created=datetime.now(),
                query=text,
                latency_ms=0.0,
                pool=[],
                rule_pool=[],
                router_used=True,
                router_messages_count=len(rule_router_messages) + len(memory_router_messages),
                router_tokens_est=(
                    estimate_messages_tokens(rule_router_messages)
                    + estimate_messages_tokens(memory_router_messages)
                ),
                rule_router_messages_count=len(rule_router_messages),
                memory_router_messages_count=len(memory_router_messages),
                rule_router_tokens_est=estimate_messages_tokens(rule_router_messages),
                memory_router_tokens_est=estimate_messages_tokens(memory_router_messages),
                router_context_limit=int(self.settings.router_context_tokens),
                injection_mode=self.settings.memory_injection_mode,
                embeddings=self._rag_detail,
                router_messages=memory_router_messages,
                rule_router_messages=rule_router_messages,
            )
            self._assistant_bubble.set_typing_prefix("Отбираю контекст")
            self._start_generation(
                rule_router_messages=rule_router_messages,
                rule_router_pool=[],
                memory_router_messages=memory_router_messages,
                memory_router_pool=[],
            )
            return

        self._pending_rag_id = None
        self._pending_rag_query = ""
        self._assistant_bubble.set_typing_prefix("Думает")
        self._start_generation()

    def _on_rag_retrieved(self, request_id: int, payload: object) -> None:
        if request_id != self._pending_rag_id:
            return
        self._pending_rag_id = None
        query = self._pending_rag_query
        use_router = self._pending_rag_use_router
        pool_limit = self._pending_rag_pool_limit
        rules_limit = self._pending_rag_rules_limit
        self._pending_rag_query = ""

        result = payload if isinstance(payload, dict) else {}
        error = str(result.get("error") or "").strip()
        try:
            latency_ms = float(result.get("latency_ms") or 0.0)
        except (TypeError, ValueError):
            latency_ms = 0.0
        try:
            rules_ms = float(result.get("rules_latency_ms") or 0.0)
        except (TypeError, ValueError):
            rules_ms = 0.0

        rule_pool, memory_pool = ([], []) if error else collect_router_pools(
            result, limit=pool_limit, rules_limit=rules_limit
        )

        if use_router:
            output_reserve = 256 if self.settings.router_enable_thinking else 48
            rule_router_messages = build_router_messages(
                self._messages,
                query,
                rule_pool,
                max_total_messages=self.settings.router_max_messages,
                max_context_tokens=self.settings.router_context_tokens,
                output_reserve=output_reserve,
                system_prompt=RULE_ROUTER_SYSTEM_PROMPT,
                candidate_title="Кандидаты правил",
            )
            memory_router_messages = build_router_messages(
                self._messages,
                query,
                memory_pool,
                max_total_messages=self.settings.router_max_messages,
                max_context_tokens=self.settings.router_context_tokens,
                output_reserve=output_reserve,
            )
            rule_router_tokens = estimate_messages_tokens(rule_router_messages)
            memory_router_tokens = estimate_messages_tokens(memory_router_messages)
            self._pending_rag_entry = RagEntry(
                created=datetime.now(),
                query=query,
                latency_ms=latency_ms,
                rules_ms=rules_ms,
                pool=memory_pool,
                rule_pool=rule_pool,
                router_used=True,
                router_messages_count=len(rule_router_messages) + len(memory_router_messages),
                router_tokens_est=rule_router_tokens + memory_router_tokens,
                rule_router_messages_count=len(rule_router_messages),
                memory_router_messages_count=len(memory_router_messages),
                rule_router_tokens_est=rule_router_tokens,
                memory_router_tokens_est=memory_router_tokens,
                router_context_limit=int(self.settings.router_context_tokens),
                injection_mode=self.settings.memory_injection_mode,
                embeddings=self._rag_detail,
                error=error,
                agent_result=result,
                router_messages=memory_router_messages,
                rule_router_messages=rule_router_messages,
            )
            if self._assistant_bubble is not None:
                if error:
                    self._assistant_bubble.set_typing_prefix("Память недоступна — проверяю логику")
                else:
                    self._assistant_bubble.set_typing_prefix("Отбираю правила")
            self._start_generation(
                rule_router_messages=rule_router_messages,
                rule_router_pool=rule_pool,
                memory_router_messages=memory_router_messages,
                memory_router_pool=memory_pool,
            )
            return

        context = ""
        facts: list[dict] = []
        tasks: list[dict] = []
        rules: list[dict] = []
        if not error:
            context, facts, tasks, rules = format_memory_context(result)

        entry = RagEntry(
            created=datetime.now(),
            query=query,
            latency_ms=latency_ms,
            rules_ms=rules_ms,
            facts=facts,
            tasks=tasks,
            rules=rules,
            pool=memory_pool,
            rule_pool=rule_pool,
            router_used=False,
            injection_mode=self.settings.memory_injection_mode,
            context=context,
            embeddings=self._rag_detail,
            error=error,
            agent_result=result,
        )
        self._pending_rag_entry = entry

        if self._assistant_bubble is not None:
            note = format_memory_note(facts, tasks, rules=rules)
            if note:
                self._assistant_bubble.set_memory_note(
                    note, context, rag_index=len(self._rag_entries)
                )
            self._assistant_bubble.set_typing_prefix(
                "Память недоступна — отвечаю без неё" if error else "Думает"
            )

        self._start_generation(direct_context=context)

    def _start_generation(
        self,
        *,
        direct_context: str = "",
        rule_router_messages: list[dict] | None = None,
        rule_router_pool: list[dict] | None = None,
        memory_router_messages: list[dict] | None = None,
        memory_router_pool: list[dict] | None = None,
    ) -> None:
        if self._shutdown:
            return
        if self._assistant_bubble is None:
            self._set_busy(False)
            return

        llama_settings = self.settings.to_llama(
            model=self._detected_model or self.settings.model
        )
        try:
            normalize_base_url(llama_settings.base_url)
        except ValueError as exc:
            self._flush_pending_rag_entry(str(exc))
            self._assistant_bubble.set_error(str(exc))
            self._set_busy(False)
            return

        router_max_tokens = 256 if self.settings.router_enable_thinking else 48
        worker = ChatWorker(
            llama_settings,
            list(self._messages),
            rule_router_messages=rule_router_messages,
            rule_router_pool=rule_router_pool,
            memory_router_messages=memory_router_messages,
            memory_router_pool=memory_router_pool,
            router_temperature=self.settings.router_temperature,
            router_enable_thinking=self.settings.router_enable_thinking,
            router_max_tokens=router_max_tokens,
            direct_context=direct_context,
            injection_mode=self.settings.memory_injection_mode,
            parent=self,
        )
        worker.stage_changed.connect(self._on_stage_changed)
        worker.routed.connect(self._on_chat_routed)
        worker.payload_sent.connect(self._on_payload_sent)
        worker.content.connect(self._on_content)
        worker.reasoning.connect(self._on_reasoning)
        worker.completed.connect(self._on_completed)
        worker.failed.connect(self._on_failed)
        worker.cancelled.connect(self._on_cancelled)
        worker.finished.connect(self._on_worker_finished)
        worker.finished.connect(worker.deleteLater)
        worker.setProperty("chat_epoch", self._chat_epoch)
        self._worker = worker
        worker.start()

    def _on_worker_finished(self) -> None:
        if self.sender() is self._worker:
            self._worker = None

    def _is_active_worker(self) -> bool:
        sender = self.sender()
        if sender is None:
            return True
        return sender is self._worker and sender.property("chat_epoch") == self._chat_epoch

    def _on_stage_changed(self, prefix: str) -> None:
        if not self._is_active_worker():
            return
        if self._assistant_bubble is not None:
            self._assistant_bubble.set_typing_prefix(prefix)

    def _on_chat_routed(self, info: object) -> None:
        if not self._is_active_worker():
            return
        data = info if isinstance(info, dict) else {}
        selected_slots = list(data.get("selected_slots") or [])
        selected_rule_slots = list(data.get("selected_rule_slots") or [])
        use_logic = bool(data.get("use_logic", False))
        raw_flags = str(data.get("raw_flags") or "")
        raw_rule_flags = str(data.get("raw_rule_flags") or "")
        router_ms = float(data.get("router_ms") or 0.0)
        rule_router_ms = float(data.get("rule_router_ms") or 0.0)
        facts = list(data.get("facts") or [])
        tasks = list(data.get("tasks") or [])
        rules = list(data.get("rules") or [])
        context = str(data.get("context") or "")

        entry = self._pending_rag_entry
        pool_size = 0
        rule_pool_size = 0
        if entry is not None:
            pool_size = len(entry.pool)
            rule_pool_size = len(entry.rule_pool)
            entry.selected_slots = selected_slots
            entry.selected_rule_slots = selected_rule_slots
            entry.use_logic = use_logic
            entry.raw_flags = raw_flags
            entry.raw_rule_flags = raw_rule_flags
            entry.router_ms = router_ms
            entry.rule_router_ms = rule_router_ms
            entry.facts = facts
            entry.tasks = tasks
            entry.rules = rules
            entry.context = context

        if self._assistant_bubble is not None:
            note = format_memory_note(
                facts,
                tasks,
                rules=rules,
                pool_size=pool_size,
                rule_pool_size=rule_pool_size,
                selected_slots=selected_slots,
                selected_rule_slots=selected_rule_slots,
                use_logic=use_logic,
                router_used=True,
            )
            if note:
                self._assistant_bubble.set_memory_note(
                    note, context, rag_index=len(self._rag_entries)
                )

    def _on_payload_sent(self, messages: object) -> None:
        if not self._is_active_worker():
            return
        if isinstance(messages, list):
            cleaned = [dict(m) for m in messages if isinstance(m, dict)]
            self._last_sent_messages = cleaned
            if self._pending_rag_entry is not None:
                self._pending_rag_entry.final_messages = cleaned
                self._flush_pending_rag_entry()

    def _flush_pending_rag_entry(self, error_note: str = "") -> None:
        entry = self._pending_rag_entry
        if entry is None:
            return
        self._pending_rag_entry = None
        if error_note and not entry.error:
            entry.error = error_note
        self._rag_entries.append(entry)
        if len(self._rag_entries) > RAG_LOG_LIMIT:
            del self._rag_entries[: len(self._rag_entries) - RAG_LOG_LIMIT]
        append_rag_log_file(entry)
        self.agent_log_page.append_entry(entry)
        self.router_log_page.append_entry(entry)

    def _clear_rag_logs(self) -> None:
        self._rag_entries.clear()
        try:
            RAG_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            RAG_LOG_PATH.write_text("", encoding="utf-8")
        except OSError:
            pass
        self.agent_log_page.set_entries([])
        self.router_log_page.set_entries([])

    def _on_content(self, chunk: str) -> None:
        if not self._is_active_worker() or self._assistant_bubble is None:
            return
        near_bottom = self._is_near_bottom()
        self._current_content.append(chunk)
        self._assistant_bubble.set_text("".join(self._current_content), final=False)
        if near_bottom:
            self._scroll_to_bottom()

    def _on_reasoning(self, chunk: str) -> None:
        if not self._is_active_worker():
            return
        self._current_reasoning.append(chunk)
        if self._assistant_bubble is not None:
            self._assistant_bubble.set_typing_prefix("Размышляет")
            if self._is_near_bottom():
                self._scroll_to_bottom()

    def _on_completed(self, content: str, reasoning: str) -> None:
        if not self._is_active_worker():
            return
        self._worker = None
        self._pending_manual_system = False
        self._flush_pending_rag_entry()
        answer = (content or "").strip()
        fallback = (reasoning or "").strip()
        if answer:
            display_text = answer
        elif fallback:
            display_text = "Размышления модели:\n\n" + fallback
        else:
            display_text = "Модель вернула пустой ответ."

        if self._assistant_bubble is not None:
            self._assistant_bubble.set_text(display_text, final=True)

        if answer:
            self._messages.append({"role": "assistant", "content": answer})
        self._set_busy(False)
        self._scroll_to_bottom()

    def _on_failed(self, message: str) -> None:
        if not self._is_active_worker():
            return
        self._worker = None
        if self._pending_manual_system:
            self._pending_manual_system = False
            if len(self._messages) > 1 and self._messages[-1].get("role") == "system":
                self._messages.pop()
            elif (
                len(self._messages) == 1
                and not self.settings.system_prompt.strip()
                and self._messages[0].get("role") == "system"
            ):
                self._messages.pop()
        self._flush_pending_rag_entry(message)
        if self._assistant_bubble is not None:
            self._assistant_bubble.set_error(message)
        self._set_busy(False)
        QMessageBox.warning(self, "Ошибка llama.cpp", message)
        self._scroll_to_bottom()

    def _on_cancelled(self, content: str, reasoning: str) -> None:
        if not self._is_active_worker():
            return
        self._worker = None
        self._pending_manual_system = False
        self._flush_pending_rag_entry("Остановлено пользователем")
        text = (content or "").strip()
        if text:
            if self._assistant_bubble is not None:
                self._assistant_bubble.set_text(text + "\n\n*Остановлено.*", final=True)
            self._messages.append({"role": "assistant", "content": text})
        elif self._assistant_bubble is not None:
            self._remove_bubble(self._assistant_bubble)
            self._assistant_bubble = None
        self._set_busy(False)

    def stop_generation(self) -> None:
        if self._pending_rag_id is not None:
            self._pending_rag_id = None
            self._pending_rag_query = ""
            self._pending_rag_entry = None
            if self._assistant_bubble is not None:
                self._remove_bubble(self._assistant_bubble)
                self._assistant_bubble = None
            self._set_busy(False)
            return
        if self._worker is not None and self._worker.isRunning():
            if self._assistant_bubble is not None:
                self._assistant_bubble.set_typing_prefix("Остановка")
            self._worker.cancel()

    # ---------- Prompt inspector & Images ----------

    def open_prompt_inspector(self, custom_messages: list[dict] | None = None) -> None:
        if self._prompt_dialog is None:
            dialog = PromptInspectorDialog(self)
            dialog.refresh_requested.connect(lambda: self._refresh_prompt_inspector())
            self._prompt_dialog = dialog
        self._refresh_prompt_inspector(custom_messages=custom_messages)
        self._prompt_dialog.show()
        self._prompt_dialog.raise_()
        self._prompt_dialog.activateWindow()

    def _refresh_prompt_inspector(self, custom_messages: list[dict] | None = None) -> None:
        if self._prompt_dialog is None or self._shutdown:
            return
        if isinstance(custom_messages, list) and custom_messages:
            msgs = list(custom_messages)
        elif self._last_sent_messages:
            msgs = list(self._last_sent_messages)
        else:
            self._sync_system_message()
            msgs = list(self._messages)

        self._prompt_dialog.set_loading(msgs)
        if self._template_worker is not None and self._template_worker.isRunning():
            return

        llama_settings = self.settings.to_llama(
            model=self._detected_model or self.settings.model
        )
        worker = TemplatePreviewWorker(llama_settings, msgs, self)
        worker.finished_preview.connect(self._on_template_preview)
        worker.finished.connect(worker.deleteLater)
        self._template_worker = worker
        worker.start()

    def _on_template_preview(self, prompt: str, error: str) -> None:
        self._template_worker = None
        if self._prompt_dialog is not None:
            self._prompt_dialog.set_template_result(prompt, error)

    def choose_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Выберите изображение",
            self._last_image_dir,
            IMAGE_FILTER,
        )
        if not path:
            return
        self._last_image_dir = str(Path(path).parent)
        try:
            att = load_image_attachment(path)
        except Exception as exc:
            QMessageBox.warning(self, "Не удалось открыть изображение", str(exc))
            return
        self.composer.set_attachment(att)
        self.composer.focus()

    # ---------- Shutdown ----------

    def shutdown(self) -> None:
        if self._shutdown:
            return
        self._shutdown = True
        if self._health_worker is not None:
            self._health_worker.stop()
            self._health_worker = None
        if self._worker is not None:
            self._worker.cancel()
            self._worker.wait(5000)
            self._worker = None
        if self._rag_worker is not None:
            self._rag_worker.stop()
            self._rag_worker.wait(20000)
            self._rag_worker = None
        if self._prompt_dialog is not None:
            self._prompt_dialog.close()
            self._prompt_dialog = None
        if self._template_worker is not None:
            self._template_worker.wait(2000)
            self._template_worker = None

    def closeEvent(self, event) -> None:
        self.shutdown()
        super().closeEvent(event)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Лёгкий десктопный чат для локального llama.cpp (PySide6)"
    )
    parser.add_argument("--base-url", help="URL llama.cpp, например http://127.0.0.1:8080")
    parser.add_argument("--api-key", help="API-ключ llama.cpp")
    parser.add_argument("--model", help="Имя модели")
    args = parser.parse_args()

    app = QApplication(sys.argv)
    app.setApplicationName("LlamaCppChat")
    app.setApplicationDisplayName(APP_NAME)
    app.setOrganizationName(ORG_NAME)
    app.setStyleSheet(APP_QSS)

    settings = AppSettings.load()
    if args.base_url:
        settings.base_url = normalize_base_url(args.base_url)
    if args.api_key:
        settings.api_key = args.api_key
    if args.model:
        settings.model = args.model

    window = MainWindow(settings)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())

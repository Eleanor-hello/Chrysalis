# -*- coding: utf-8 -*-
"""Lightweight segmentation of one message into independent retrieval units.

The segmenter deliberately uses conservative boundaries. It splits sentence and
question boundaries, semicolons, and a small set of clear discourse markers, then
reattaches clearly elliptical follow-up questions to the preceding context.
It does NOT split on a bare conjunction like «а» or «и», because that would
break conditions such as «верх закрыт, а дно полое».

Razdel is optional: if installed, it handles Russian sentence boundaries; the
standard-library fallback keeps the project runnable without a new dependency.
"""
from __future__ import annotations

import re
from typing import List

from lexicon_loader import compile_ignore_case, load_lexicon

try:  # Optional dependency; fallback below is intentionally dependency-free.
    from razdel import sentenize as _razdel_sentenize  # type: ignore
except Exception:  # pragma: no cover - environment-dependent
    _razdel_sentenize = None

_LEXICON = load_lexicon("query_segmentation")

_FALLBACK_SENTENCE_RE = re.compile(r'(?<=[.!?…])(?:["»”\')\]]*)\s+|\r?\n+|;\s*')
_SEMICOLON_RE = re.compile(r';\s*')

_DISCOURSE_SPLIT_RE = compile_ignore_case(_LEXICON["discourse_split_pattern"])
_SECOND_QUESTION_RE = compile_ignore_case(_LEXICON["second_question_pattern"])
_DEPENDENT_PRONOUN_RE = compile_ignore_case(_LEXICON["dependent_pronoun_pattern"])
_ELLIPTICAL_FOLLOWUP_RE = compile_ignore_case(
    _LEXICON["elliptical_followup_pattern"]
)
_DEPENDENT_QUESTION_PREFIX_RE = compile_ignore_case(
    _LEXICON["dependent_question_prefix_pattern"]
)


def _is_dependent_followup(segment: str) -> bool:
    """Whether a short follow-up depends on an entity from the prior sentence."""
    clean = re.sub(r"\s+", " ", (segment or "").strip())
    if _ELLIPTICAL_FOLLOWUP_RE.fullmatch(clean):
        return True
    if _DEPENDENT_PRONOUN_RE.search(clean) and _DEPENDENT_QUESTION_PREFIX_RE.match(clean):
        return True
    return False


def _sentence_chunks(text: str) -> List[str]:
    if _razdel_sentenize is not None:
        try:
            chunks = [item.text.strip() for item in _razdel_sentenize(text) if item.text.strip()]
        except Exception:
            chunks = []
        if chunks:
            out: List[str] = []
            for chunk in chunks:
                out.extend(part.strip() for part in _SEMICOLON_RE.split(chunk) if part.strip())
            return out
    return [part.strip() for part in _FALLBACK_SENTENCE_RE.split(text) if part.strip()]


def split_query_segments(text: str) -> List[str]:
    """Return conservative independent retrieval segments in original order."""
    if not text or not text.strip():
        return []

    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    initial = _sentence_chunks(normalized)
    result: List[str] = []
    for chunk in initial:
        parts = [chunk]
        for pattern in (_DISCOURSE_SPLIT_RE, _SECOND_QUESTION_RE):
            next_parts: List[str] = []
            for part in parts:
                next_parts.extend(piece.strip() for piece in pattern.split(part) if piece.strip())
            parts = next_parts
        for part in parts:
            cleaned = part.strip().lstrip(",; ").strip()
            if cleaned:
                result.append(cleaned)

    merged: List[str] = []
    for segment in result:
        if merged and _is_dependent_followup(segment):
            merged[-1] = f"{merged[-1]} {segment}"
        else:
            merged.append(segment)

    return merged

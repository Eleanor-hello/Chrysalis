# agent.py — Оптимизированная и очищенная пакетная версия

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Единый агент с двухконтурной памятью:
1. Эпизодическая память (факты о пользователе, Spreading Activation, контекст окружения).
2. Семантическая память (база знаний, инженерные задачи и инструкции).
"""
import json
import math
import os
import re
import sqlite3
import struct
import sys
import time
import urllib.request
from pathlib import Path

from intents import IntentClassifier
from lexicon_loader import load_config, load_lexicon, normalize_ru
from pipeline import CONTENT_POS, Pipeline, STOP_WORDS, WORD_RE
from query_segmentation import split_query_segments
from retrieval_policy import (
    fact_context_filter_reason,
    is_hard_fact_safety_block,
    semantic_category_match_energy,
    should_accept_task,
    should_recall_fact,
    task_feature_compatibility,
    task_specific_features,
    taxonomic_match_energy,
)

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE = Path(__file__).resolve().parent
DB_PATH = BASE / "unified_agent.db"
RULES_DB_PATH = BASE / "rules.db"

EMB_URL = os.environ.get("EMB_URL", "http://127.0.0.1:8081/v1/embeddings")
EMB_MODEL = os.environ.get("EMB_MODEL", "emb")

_ALNUM_WORD_RE = re.compile(r"[a-zа-яё0-9]+")
_TRIGGER_SPLIT_RE = re.compile(r"[,;\n]+")
_TRIGGER_BOUNDARY_RE = re.compile(r"[a-zа-яё0-9_+#-]+", re.IGNORECASE)
_TASK_FEATURE_TOKEN_RE = re.compile(r"[A-Za-zА-Яа-яЁё]+|[0-9]+|[,.;:!?()\[\]—–-]+")
_TASK_NEGATION_MARKERS = frozenset({"не", "без"})
_TASK_CLAUSE_CONJUNCTIONS = frozenset({"и", "но", "а", "или", "либо", "что", "чтобы", "если"})
_TASK_PRIMARY_FUNCTION_POS = frozenset({"PREP", "CONJ", "PRCL", "INTJ", "NPRO"})
_TASK_AMBIGUITY_MARGIN = 0.03


def _normalize_domain(domain: str | None, *, default: str = "general") -> str:
    clean = str(domain or "").strip().lower()
    if clean == "rule":
        return "rule"
    return "general" if default != "rule" else "rule"


def _parse_triggers(triggers_str: str | None) -> tuple[str, ...]:
    items: list[str] = []
    seen: set[str] = set()
    for part in _TRIGGER_SPLIT_RE.split(str(triggers_str or "")):
        cleaned = re.sub(r"\s+", " ", part).strip()
        if not cleaned:
            continue
        key = normalize_ru(cleaned)
        if key and key not in seen:
            seen.add(key)
            items.append(cleaned)
    return tuple(items)


def http_post(url, payload, timeout=10):
    try:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        return json.load(urllib.request.urlopen(req, timeout=timeout))
    except Exception:
        return None


def check_embedding_server():
    """Проверка доступности локального сервера эмбеддингов."""
    res = http_post(EMB_URL, {
        "model": EMB_MODEL,
        "input": "task: search result | query: тест",
    }, timeout=2)
    if res and "data" in res and res["data"]:
        dim = len(res["data"][0]["embedding"])
        return True, f"Активен ({EMB_URL}, модель: '{EMB_MODEL}', размерность: {dim})"
    return False, f"Сервер не запущен на {EMB_URL} (работает встроенный автономный вектор)"


def generate_deterministic_vector(text, dim=128):
    """Детерминированный символьный n-грамм вектор для автономного режима."""
    vec = [0.0] * dim
    words = _ALNUM_WORD_RE.findall(text.lower().strip())
    for w in words:
        h = 0
        for ch in w:
            h = (h * 31 + ord(ch)) & 0xFFFFFFFF
        vec[h % dim] += 2.0
        if len(w) >= 3:
            for i in range(len(w) - 2):
                tri = w[i:i + 3]
                th = 0
                for ch in tri:
                    th = (th * 37 + ord(ch)) & 0xFFFFFFFF
                vec[th % dim] += 0.5
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


def get_embedding(text, role="query"):
    """Получение эмбеддинга через локальный сервер (если запущен) или fallback."""
    res = http_post(EMB_URL, {
        "model": EMB_MODEL,
        "input": f"task: search result | {role}: {text}",
    }, timeout=5)

    if res and "data" in res and res["data"]:
        vec = res["data"][0]["embedding"]
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    return generate_deterministic_vector(text)


def pack_vec(vec):
    return struct.pack(f"<{len(vec)}f", *vec)


def unpack_vec(blob):
    if not blob:
        return None
    return struct.unpack(f"<{len(blob) // 4}f", blob)


def cosine(a, b):
    """Косинусная близость. Векторы разной размерности несравнимы."""
    if not a or not b or len(a) != len(b):
        return 0.0
    return sum(x * y for x, y in zip(a, b))


_LEXICON = load_lexicon("agent")
_PET_ROLE_NOUNS = frozenset(_LEXICON["pet_role_nouns"])
_NAME_ROLE_WORDS = frozenset(_LEXICON["name_role_words"])

_RETRIEVAL = load_config("retrieval")
_GRAPH = _RETRIEVAL["graph"]
_TASK_SCORING = _RETRIEVAL["task_scoring"]
_TASK_STRONG = _TASK_SCORING["strong_semantic"]
_FACT_SCORING = _RETRIEVAL["fact_scoring"]
_FACT_WEIGHTS = _FACT_SCORING["weights"]
_FACT_DIRECT_WEIGHTS = _FACT_SCORING["direct_weights"]
_FACT_DIRECT_WEAK_WEIGHTS = _FACT_SCORING["direct_weak_weights"]

_EXACT_MATCH_ENERGY = float(_GRAPH["exact_match_energy"])
_DIRECT_SYNSET_ENERGY = float(_GRAPH["direct_synset_energy"])
_PARENT_SYNSET_ENERGY = float(_GRAPH["parent_synset_energy"])

_TASK_WUP_FALLBACK_BELOW = float(_TASK_SCORING["wup_fallback_energy_below"])
_TASK_WUP_MIN = float(_TASK_SCORING["wup_min"])
_TASK_WUP_ENERGY_FACTOR = float(_TASK_SCORING["wup_energy_factor"])
_TASK_PATH_MAX_DISTANCE = int(_TASK_SCORING["path_max_distance"])
_TASK_PATH_DECAY = float(_TASK_SCORING["path_decay"])
_TASK_ENERGY_WEIGHT = float(_TASK_SCORING["weights"]["energy"])
_TASK_TONE_WEIGHT = float(_TASK_SCORING["weights"]["tone"])
_TASK_STRONG_MIN_ENERGY = float(_TASK_STRONG["min_energy"])
_TASK_STRONG_MIN_SCORE = float(_TASK_STRONG["min_score"])
_TASK_STRONG_MIN_SHARED = int(_TASK_STRONG["min_shared_features"])
_TASK_STRONG_ALT_MIN_ENERGY = float(_TASK_STRONG["alternative_min_energy"])
_TASK_STRONG_ALT_MIN_TONE = float(_TASK_STRONG["alternative_min_tone"])

_FACT_ENERGY_WEIGHT = float(_FACT_WEIGHTS["energy"])
_FACT_TONE_WEIGHT = float(_FACT_WEIGHTS["tone"])
_FACT_DIRECT_ENERGY_WEIGHT = float(_FACT_DIRECT_WEIGHTS["energy"])
_FACT_DIRECT_TONE_WEIGHT = float(_FACT_DIRECT_WEIGHTS["tone"])
_FACT_DIRECT_WEAK_ENERGY_WEIGHT = float(_FACT_DIRECT_WEAK_WEIGHTS["energy"])
_FACT_DIRECT_WEAK_TONE_WEIGHT = float(_FACT_DIRECT_WEAK_WEIGHTS["tone"])
_FACT_DIRECT_STRONG_ENERGY = float(_FACT_SCORING["direct_strong_energy"])
_FACT_DIRECT_TONE_FLOOR = float(_FACT_SCORING["direct_tone_floor"])
_FACT_TAXONOMY_TRIGGER_ENERGY = float(_FACT_SCORING["taxonomy_trigger_energy"])


class UnifiedAgent:
    def __init__(
        self,
        db_path: str | Path | None = None,
        *,
        pipe: Pipeline | None = None,
        seed_defaults: bool = False,
    ):
        self.db_path = Path(db_path) if db_path is not None else DB_PATH
        self.pipe = pipe if pipe is not None else Pipeline()
        self.intents = IntentClassifier(self.pipe)
        self.tax = self.pipe.tax
        self.wn = self.pipe.wn

        self._task_cache = {}
        self._task_feature_idf = {}
        self._unseen_task_feature_idf = 1.0
        self._task_compare_cache = {}
        self._fact_cache = {}
        self._fact_lemmas_cache = {}
        self.db = sqlite3.connect(str(self.db_path))
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS user_facts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                raw_text TEXT NOT NULL,
                clean_text TEXT NOT NULL,
                domain TEXT DEFAULT 'general',
                triggers TEXT DEFAULT '',
                vec BLOB,
                created TEXT DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS fact_anchors (
                fact_id INTEGER NOT NULL REFERENCES user_facts(id) ON DELETE CASCADE,
                lemma TEXT NOT NULL,
                cid TEXT NOT NULL,
                title TEXT NOT NULL,
                PRIMARY KEY (fact_id, cid)
            );
            CREATE TABLE IF NOT EXISTS fact_entities (
                fact_id INTEGER NOT NULL REFERENCES user_facts(id) ON DELETE CASCADE,
                word TEXT NOT NULL,
                category TEXT NOT NULL,
                role TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS knowledge_tasks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task TEXT NOT NULL,
                solution TEXT NOT NULL,
                domain TEXT DEFAULT 'general',
                vec BLOB,
                created TEXT DEFAULT (datetime('now'))
            );
            CREATE TABLE IF NOT EXISTS task_anchors (
                task_id INTEGER NOT NULL REFERENCES knowledge_tasks(id) ON DELETE CASCADE,
                lemma TEXT NOT NULL,
                cid TEXT NOT NULL,
                title TEXT NOT NULL,
                PRIMARY KEY (task_id, cid)
            );

            CREATE INDEX IF NOT EXISTS idx_fa_cid ON fact_anchors(cid);
            CREATE INDEX IF NOT EXISTS idx_ta_cid ON task_anchors(cid);
            CREATE TABLE IF NOT EXISTS agent_metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
        """)

        cols = {
            row[1] for row in self.db.execute("PRAGMA table_info(user_facts)").fetchall()
        }
        if "triggers" not in cols:
            self.db.execute("ALTER TABLE user_facts ADD COLUMN triggers TEXT DEFAULT ''")

        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.commit()

        self.db_vec_dim = self._detect_db_vector_dim()

        del seed_defaults
        self._ensure_task_anchors_problem_only()
        self._refresh_task_cache()
        self._refresh_fact_cache()
        self._data_version = self._read_data_version()

    def _read_data_version(self):
        """Версия данных SQLite для обнаружения изменений из другого процесса."""
        row = self.db.execute("PRAGMA data_version").fetchone()
        return row[0] if row else 0

    def _sync_caches(self):
        """Обновляет кэши, если база изменилась через другое соединение."""
        version = self._read_data_version()
        if version == self._data_version:
            return
        self._data_version = version
        self._refresh_task_cache()
        self._refresh_fact_cache()

    def get_synsets_for_lemma(self, lemma: str):
        """Возвращает [(cid, title)] через RuWordNet и Taxonomy."""
        key = normalize_ru(lemma)
        indexes = self.tax.synset_indexes(self.wn, key)
        results = []
        seen = set()
        for idx in indexes:
            cid = self.tax.by_index[idx]
            if cid not in seen:
                seen.add(cid)
                title = self.tax.titles[idx] if idx < len(self.tax.titles) else cid
                results.append((cid, title))
        if not results:
            for s in self.wn.get_senses(key):
                syn = s.synset
                if syn and syn.id not in seen:
                    seen.add(syn.id)
                    results.append((syn.id, syn.title.lower()))
        return results

    def get_hypernym_cids(self, cid: str):
        """Возвращает родительские синсеты (1 шаг вверх по дереву)."""
        idx = self.tax.index.get(cid)
        if idx is not None:
            return [self.tax.by_index[p] for p in self.tax.parents[idx]]
        syn = self.wn.get_synset_by_id(cid)
        if syn:
            return [h.id for h in syn.hypernyms]
        return []

    def _collect_anchor_rows(self, owner_id: int, lemmas):
        """Собирает уникальные строки якорей (owner_id, lemma, cid, title)."""
        anchor_data = []
        saved_cids = set()
        for lemma in lemmas:
            for cid, title in self.get_synsets_for_lemma(lemma):
                if cid not in saved_cids:
                    saved_cids.add(cid)
                    anchor_data.append((owner_id, lemma, cid, title))
        return anchor_data

    def _ensure_task_anchors_problem_only(self):
        """Перестраивает старые task_anchors из условия, а не из решения."""
        version = self.db.execute(
            "SELECT value FROM agent_metadata WHERE key=?", ("task_anchor_source",)
        ).fetchone()
        if version and version[0] == "problem_text_only_v1":
            return

        tasks = self.db.execute("SELECT id, task FROM knowledge_tasks ORDER BY id").fetchall()
        with self.db:
            self.db.execute("DELETE FROM task_anchors")
            for task_id, task_text in tasks:
                anchor_rows = self._collect_anchor_rows(
                    task_id, self.extract_rich_lemmas(task_text)
                )
                if anchor_rows:
                    self.db.executemany(
                        "INSERT OR IGNORE INTO task_anchors (task_id, lemma, cid, title) VALUES (?, ?, ?, ?)",
                        anchor_rows,
                    )
            self.db.execute(
                "INSERT OR REPLACE INTO agent_metadata (key, value) VALUES (?, ?)",
                ("task_anchor_source", "problem_text_only_v1"),
            )

    def extract_task_feature_lemmas(self, text: str):
        """Извлекает леммы условия с универсальной склейкой отрицаний (не_/без_)."""
        result = set()
        leading_interjections = self.pipe.leading_interjection_tokens(text or "")
        pending_neg = None
        pending_gap = 0
        task_pos = CONTENT_POS | {"PRED"}

        for token in _TASK_FEATURE_TOKEN_RE.findall(text or ""):
            if token.isdigit():
                if pending_neg is not None:
                    result.add(f"{pending_neg}_{token}")
                    pending_neg = None
                    pending_gap = 0
                else:
                    result.add(token)
                continue

            if not token[0].isalpha():
                pending_neg = None
                pending_gap = 0
                continue

            low = normalize_ru(token)
            if low in _TASK_NEGATION_MARKERS:
                pending_neg = low
                pending_gap = 0
                continue

            if pending_neg is not None and low in _TASK_CLAUSE_CONJUNCTIONS:
                pending_neg = None
                pending_gap = 0
                continue

            if len(token) < 2 or low in leading_interjections:
                if pending_neg is not None:
                    pending_gap += 1
                    if pending_gap > 2:
                        pending_neg = None
                        pending_gap = 0
                continue

            if low in STOP_WORDS and pending_neg is None:
                continue

            parses = self.pipe.morph.parse(token)
            if parses and parses[0].tag.POS in _TASK_PRIMARY_FUNCTION_POS:
                if pending_neg is not None:
                    pending_gap += 1
                    if pending_gap > 2:
                        pending_neg = None
                        pending_gap = 0
                continue

            matched_lemma = None
            for parse in parses:
                if parse.tag.POS in task_pos:
                    lemma = normalize_ru(parse.normal_form)
                    if lemma:
                        matched_lemma = lemma
                    break

            if pending_neg is not None:
                if matched_lemma == "быть" or matched_lemma is None:
                    pending_gap += 1
                    if pending_gap > 2:
                        pending_neg = None
                        pending_gap = 0
                    continue
                result.add(f"{pending_neg}_{matched_lemma}")
                pending_neg = None
                pending_gap = 0
                continue

            if matched_lemma and matched_lemma not in STOP_WORDS:
                result.add(matched_lemma)

        return result

    def _recompute_task_feature_idf(self):
        """Динамически вычисляет веса редких признаков условия по всем задачам БД."""
        total_tasks = len(self._task_cache)
        if total_tasks == 0:
            self._task_feature_idf = {}
            self._unseen_task_feature_idf = 1.0
            return

        doc_freq = {}
        for cached in self._task_cache.values():
            for feat in task_specific_features(cached["features"]):
                doc_freq[feat] = doc_freq.get(feat, 0) + 1

        self._task_feature_idf = {
            feat: round(math.log((total_tasks + 1.0) / (df + 0.5)) ** 1.5, 4)
            for feat, df in doc_freq.items()
        }
        self._unseen_task_feature_idf = round(
            math.log((total_tasks + 1.0) / 0.5) ** 1.5, 4
        )

    def _build_task_cache_entry(self, task_id: int, task_text: str, solution: str, domain: str, vec_blob, anchors):
        return {
            "id": task_id,
            "task": task_text,
            "solution": solution,
            "domain": domain,
            "vec": unpack_vec(vec_blob),
            "cids": tuple({row[0] for row in anchors}),
            "lemmas": tuple({row[1] for row in anchors}),
            "features": frozenset(self.extract_task_feature_lemmas(task_text)),
        }

    def _cache_task_row(self, task_id: int, task_text: str, solution: str, domain: str, vec_blob):
        anchors = self.db.execute(
            "SELECT cid, lemma FROM task_anchors WHERE task_id=?", (task_id,)
        ).fetchall()
        self._task_cache[task_id] = self._build_task_cache_entry(
            task_id, task_text, solution, domain, vec_blob, anchors
        )
        self._recompute_task_feature_idf()

    def _refresh_task_cache(self):
        """Загружает задачи и якоря в кэш для предотвращения запросов N+1 при поиске."""
        self._task_cache = {}
        anchors_by_task = {}
        for task_id, cid, lemma in self.db.execute(
            "SELECT task_id, cid, lemma FROM task_anchors ORDER BY task_id"
        ).fetchall():
            anchors_by_task.setdefault(task_id, []).append((cid, lemma))
        tasks = self.db.execute(
            "SELECT id, task, solution, domain, vec FROM knowledge_tasks ORDER BY id"
        ).fetchall()
        for task_id, task_text, solution, domain, vec_blob in tasks:
            self._task_cache[task_id] = self._build_task_cache_entry(
                task_id,
                task_text,
                solution,
                domain,
                vec_blob,
                anchors_by_task.get(task_id, []),
            )
        self._recompute_task_feature_idf()

    def _extract_trigger_terms(self, text: str) -> tuple[frozenset[str], frozenset[str]]:
        """Возвращает (нормализованные слова, леммы/токены) для сопоставления триггеров."""
        norm_text = normalize_ru(text)
        raw_words = {
            m.group(0).lower()
            for m in _TRIGGER_BOUNDARY_RE.finditer(norm_text)
        }
        lemmas = set()
        for tok in _ALNUM_WORD_RE.findall(norm_text):
            if tok in STOP_WORDS:
                continue
            parses = self.pipe.morph.parse(tok)
            added = False
            for p in parses:
                if p.tag.POS in CONTENT_POS:
                    norm_form = normalize_ru(p.normal_form)
                    if norm_form and norm_form not in STOP_WORDS:
                        lemmas.add(norm_form)
                        added = True
                        break
            if not added and tok:
                lemmas.add(tok)
        return frozenset(raw_words), frozenset(lemmas)

    def _compile_trigger_specs(self, triggers_str: str) -> tuple[dict, ...]:
        specs = []
        for phrase in _parse_triggers(triggers_str):
            norm = normalize_ru(phrase)
            raw_words, lemmas = self._extract_trigger_terms(phrase)
            neg_markers = frozenset(raw_words & _TASK_NEGATION_MARKERS)
            specs.append({
                "raw": phrase,
                "norm": norm,
                "pattern": re.compile(rf"(?<!\w){re.escape(norm)}(?!\w)"),
                "lemmas": lemmas,
                "negations": neg_markers,
            })
        return tuple(specs)

    @staticmethod
    def _match_trigger_specs(
        norm_query: str,
        query_words: frozenset[str],
        query_lemmas: frozenset[str],
        trigger_specs: tuple[dict, ...],
    ) -> str | None:
        for spec in trigger_specs:
            if spec["pattern"].search(norm_query):
                return spec["raw"]
            t_lemmas = spec["lemmas"]
            if not t_lemmas:
                continue
            if spec["negations"] and not spec["negations"].issubset(query_words):
                continue
            if t_lemmas.issubset(query_lemmas):
                return spec["raw"]
        return None

    def _cache_fact_row(
        self,
        fact_id,
        raw_text,
        domain,
        vec,
        anchors,
        entities,
        triggers: str = "",
    ):
        """Складывает запись и её производные в рантайм-кэш."""
        clean_domain = _normalize_domain(domain)
        clean_triggers = str(triggers or "").strip()
        match_source = clean_triggers if clean_triggers else raw_text
        cache_key = (raw_text, clean_triggers)
        lemma_data = self._fact_lemmas_cache.get(cache_key)
        if lemma_data is None:
            lemma_data = (
                tuple(self.extract_noun_lemmas(match_source)),
                frozenset(self.pipe._content_lemmas(match_source)),
                self._compile_trigger_specs(clean_triggers) if clean_triggers else (),
            )
            self._fact_lemmas_cache[cache_key] = lemma_data
        self._fact_cache[fact_id] = {
            "id": fact_id,
            "text": raw_text,
            "domain": clean_domain,
            "triggers": clean_triggers,
            "vec": vec,
            "cids": tuple(cid for _, cid in anchors),
            "lemmas": tuple(lemma for lemma, _ in anchors),
            "entities": tuple(entities),
            "noun_lemmas": lemma_data[0],
            "content_lemmas": lemma_data[1],
            "trigger_specs": lemma_data[2],
        }

    def _refresh_fact_cache(self):
        """Загружает факты, якоря, сущности и леммы в кэш без запросов N+1."""
        self._fact_cache = {}
        anchors_by_fact = {}
        for fact_id, cid, lemma in self.db.execute(
            "SELECT fact_id, cid, lemma FROM fact_anchors ORDER BY fact_id"
        ).fetchall():
            anchors_by_fact.setdefault(fact_id, []).append((lemma, cid))
        entities_by_fact = {}
        for fact_id, word, category, role in self.db.execute(
            "SELECT fact_id, word, category, role FROM fact_entities ORDER BY fact_id"
        ).fetchall():
            entities_by_fact.setdefault(fact_id, []).append((word, category, role))
        facts = self.db.execute(
            "SELECT id, raw_text, domain, vec, triggers FROM user_facts ORDER BY id"
        ).fetchall()
        for fact_id, raw_text, domain, vec_blob, triggers in facts:
            self._cache_fact_row(
                fact_id,
                raw_text,
                domain,
                unpack_vec(vec_blob),
                anchors_by_fact.get(fact_id, []),
                entities_by_fact.get(fact_id, []),
                triggers=triggers or "",
            )

    def _compare_task_lemmas(self, query_lemma: str, task_lemma: str):
        """Кэширует сравнения RuWordNet для пар лемм."""
        key = tuple(sorted((query_lemma, task_lemma)))
        if key not in self._task_compare_cache:
            self._task_compare_cache[key] = self.pipe.compare(query_lemma, task_lemma)
        return self._task_compare_cache[key]

    def _detect_db_vector_dim(self):
        for table in ("user_facts", "knowledge_tasks"):
            row = self.db.execute(
                f"SELECT vec FROM {table} WHERE vec IS NOT NULL LIMIT 1"
            ).fetchone()
            if row and row[0]:
                return len(row[0]) // 4
        return None

    def _prepare_vector(self, text: str, role: str = "document"):
        """Эмбеддинг для записи с защитой от смешивания разных размерностей векторов."""
        vec = get_embedding(text, role=role)
        dim = len(vec)
        if self.db_vec_dim is None:
            self.db_vec_dim = dim
        elif self.db_vec_dim != dim:
            raise ValueError(
                f"Эмбеддинг размерности {dim} несовместим с векторами БД ({self.db_vec_dim})."
            )
        return vec

    def _query_vector(self, text: str):
        return get_embedding(text, role="query")

    def compute_query_vector(self, text: str):
        """Публичный расчёт эмбеддинга запроса для переиспользования между БД."""
        return self._query_vector(text)

    def extract_rich_lemmas(self, text: str):
        """Извлекает значимые леммы с валидацией через RuWordNet."""
        result = set()
        for w in WORD_RE.findall(text):
            low = w.lower()
            if len(low) < 2 or low in STOP_WORDS:
                continue
            for p in self.pipe.morph.parse(w):
                if p.tag.POS in CONTENT_POS:
                    norm = p.normal_form
                    if norm not in STOP_WORDS and self.pipe._senses(norm):
                        result.add(norm)
        if not result:
            for _, l, _ in self.pipe.lemmatize(text):
                result.add(l)
        return list(result)

    def extract_noun_lemmas(self, text: str):
        """Извлекает существительные через единый разбор Pipeline."""
        source = text or ""
        return sorted(
            self.pipe.noun_lemmas(
                source,
                exclude_lemmas=self.pipe.leading_interjection_tokens(source),
                skip_function_pos=True,
                allow_hyphen=False,
            )
        )

    def _entity_candidates(self, words_low):
        entities = []
        for i, word in enumerate(words_low):
            prev = words_low[i - 1] if i > 0 else ""
            if prev and (prev in _PET_ROLE_NOUNS or self.pipe.is_animal(prev)):
                entities.append((word.capitalize(), "Питомец", f"Кличка ({prev})"))
            elif prev in _NAME_ROLE_WORDS:
                entities.append((word.capitalize(), "Имя", "Собственное имя"))
        return entities

    def add_fact(
        self,
        raw_text: str,
        domain: str = "general",
        triggers: str = "",
    ) -> int:
        """Добавление записи (личного факта domain='general' или правила domain='rule')."""
        clean_domain = _normalize_domain(domain)
        clean_triggers = str(triggers or "").strip()
        match_source = clean_triggers if clean_triggers else raw_text

        lemmas = self.extract_rich_lemmas(match_source)
        words_low = [w.lower() for w in WORD_RE.findall(raw_text)]
        vec = self._prepare_vector(match_source, role="document")

        with self.db:
            cur = self.db.cursor()
            cur.execute(
                "INSERT INTO user_facts (raw_text, clean_text, domain, triggers, vec) VALUES (?, ?, ?, ?, ?)",
                (raw_text, " ".join(lemmas), clean_domain, clean_triggers, pack_vec(vec)),
            )
            fact_id = cur.lastrowid

            anchor_data = self._collect_anchor_rows(fact_id, lemmas)
            if anchor_data:
                cur.executemany(
                    "INSERT OR IGNORE INTO fact_anchors (fact_id, lemma, cid, title) VALUES (?, ?, ?, ?)",
                    anchor_data,
                )

            entity_data = (
                []
                if clean_domain == "rule"
                else [
                    (fact_id, word, category, role)
                    for word, category, role in self._entity_candidates(words_low)
                ]
            )
            if entity_data:
                cur.executemany(
                    "INSERT INTO fact_entities (fact_id, word, category, role) VALUES (?, ?, ?, ?)",
                    entity_data,
                )

        self._cache_fact_row(
            fact_id,
            raw_text,
            clean_domain,
            vec,
            [(lemma, cid) for _, lemma, cid, _ in anchor_data],
            [(word, category, role) for _, word, category, role in entity_data],
            triggers=clean_triggers,
        )
        return fact_id

    def add_rule(
        self,
        raw_text: str,
        triggers: str = "",
        domain: str = "rule",
    ) -> int:
        """Добавляет правило (raw_text) и опциональные слова/фразы-триггеры в rules.db (domain='rule')."""
        del domain
        return self.add_fact(raw_text, domain="rule", triggers=triggers)

    def delete_fact(self, fact_id: int) -> bool:
        """Удаляет запись по id и синхронизирует кэш."""
        with self.db:
            cur = self.db.execute("DELETE FROM user_facts WHERE id=?", (int(fact_id),))
            deleted = cur.rowcount > 0
        if deleted:
            self._fact_cache.pop(int(fact_id), None)
            self._fact_lemmas_cache.pop(int(fact_id), None)
            self._data_version = self._read_data_version()
        return deleted

    def add_task(self, task: str, solution: str, domain: str = "general") -> int:
        """Добавление инженерной задачи в базу знаний с пакетной оптимизацией."""
        clean_domain = "general"
        lemmas = self.extract_rich_lemmas(task)
        vec_blob = pack_vec(self._prepare_vector(task, role="document"))

        with self.db:
            cur = self.db.cursor()
            cur.execute(
                "INSERT INTO knowledge_tasks (task, solution, domain, vec) VALUES (?, ?, ?, ?)",
                (task, solution, clean_domain, vec_blob),
            )
            task_id = cur.lastrowid

            anchor_data = self._collect_anchor_rows(task_id, lemmas)
            if anchor_data:
                cur.executemany(
                    "INSERT OR IGNORE INTO task_anchors (task_id, lemma, cid, title) VALUES (?, ?, ?, ?)",
                    anchor_data,
                )

        self._cache_task_row(task_id, task, solution, clean_domain, vec_blob)
        return task_id

    def _finalize_router_pool(self, candidates: list[dict], pool_limit: int) -> list[dict]:
        """Сортирует кандидатов пула и присваивает слоты mem1..memK."""
        limit = max(1, min(20, int(pool_limit)))
        ordered = sorted(
            candidates,
            key=lambda x: (
                bool(x.get("exact_match", False)),
                bool(x.get("recalled", False)),
                float(x.get("score", 0.0)),
                float(x.get("tone", 0.0)),
            ),
            reverse=True,
        )[:limit]
        pool = []
        for idx, item in enumerate(ordered, 1):
            pool.append({**item, "slot": f"mem{idx}"})
        return pool

    def query(
        self,
        text: str,
        *,
        include_trace: bool = False,
        max_facts: int = 3,
        include_router_pool: bool = False,
        pool_limit: int = 10,
        query_vec=None,
    ):
        """Ищет задачи и личные факты независимо в смысловых фрагментах."""
        total_start = time.perf_counter()
        self._sync_caches()
        segments = split_query_segments(text)
        full_intent = None
        if len(segments) > 1:
            full_intent = self.intents.classify(text)
            if full_intent.problem:
                segments = [text.strip()]
        if not segments:
            result = self._query_single(
                text,
                include_trace=include_trace,
                max_facts=max_facts,
                include_router_pool=include_router_pool,
                pool_limit=pool_limit,
                query_vec=query_vec,
            )
            result["segments"] = []
            result["segment_results"] = []
            result["matched_tasks"] = []
            result["matched_facts"] = []
            return result

        if len(segments) == 1:
            base_result = self._query_single(
                text,
                intent=full_intent,
                include_trace=include_trace,
                max_facts=max_facts,
                include_router_pool=include_router_pool,
                pool_limit=pool_limit,
                query_vec=query_vec,
            )
            result = dict(base_result)
            segment = segments[0]
            result["segments"] = segments
            result["segment_results"] = [{"segment": segment, "result": base_result}]
            result["matched_tasks"] = (
                [{**base_result["top_task"], "matched_segments": [segment]}]
                if base_result.get("top_task") else []
            )
            recalled_list = base_result.get("recalled_facts") or (
                [base_result["top_fact"]] if base_result.get("top_fact") else []
            )
            result["matched_facts"] = [
                {**fact, "matched_segments": [segment]}
                for fact in recalled_list
            ]
            if include_router_pool:
                result["router_pool"] = [
                    {**item, "matched_segments": [segment]}
                    for item in base_result.get("router_pool") or []
                ]
            return result

        segment_results = []
        for segment in segments:
            single = self._query_single(
                segment,
                include_trace=include_trace,
                max_facts=max_facts,
                include_router_pool=include_router_pool,
                pool_limit=pool_limit,
            )
            segment_results.append({"segment": segment, "result": single})

        def merge_hits(key: str, *, list_key: str | None = None):
            merged = {}
            for item in segment_results:
                segment = item["segment"]
                raw_items = item["result"].get(list_key) if list_key else None
                if raw_items is None:
                    single_match = item["result"].get(key)
                    matches = [single_match] if single_match else []
                else:
                    matches = list(raw_items)
                for match in matches:
                    if not match:
                        continue
                    ident = match.get("id")
                    if ident not in merged:
                        merged[ident] = {**match, "matched_segments": [segment]}
                    else:
                        current = merged[ident]
                        if segment not in current["matched_segments"]:
                            current["matched_segments"].append(segment)
                        try:
                            new_score = float(match.get("score", 0.0))
                            old_score = float(current.get("score", 0.0))
                        except (TypeError, ValueError):
                            new_score, old_score = 0.0, 0.0
                        if new_score > old_score:
                            matched_segments = current["matched_segments"]
                            current.update(match)
                            current["matched_segments"] = matched_segments
            return sorted(
                merged.values(),
                key=lambda x: float(x.get("score", 0.0)),
                reverse=True,
            )

        matched_tasks = merge_hits("top_task")
        matched_facts = merge_hits("top_fact", list_key="recalled_facts")
        top_task = matched_tasks[0] if matched_tasks else None
        top_fact = matched_facts[0] if matched_facts else None

        router_pool = []
        if include_router_pool:
            merged_pool = {}
            for item in segment_results:
                segment = item["segment"]
                for cand in item["result"].get("router_pool") or []:
                    key = (cand.get("kind"), cand.get("id"))
                    if key not in merged_pool:
                        merged_pool[key] = {**cand, "matched_segments": [segment]}
                    else:
                        current = merged_pool[key]
                        if segment not in current["matched_segments"]:
                            current["matched_segments"].append(segment)
                        if float(cand.get("score", 0.0)) > float(current.get("score", 0.0)):
                            segs = current["matched_segments"]
                            current.update(cand)
                            current["matched_segments"] = segs
            router_pool = self._finalize_router_pool(list(merged_pool.values()), pool_limit)

        best_previews = [
            item["result"].get("task_candidate_preview")
            for item in segment_results
            if item["result"].get("task_candidate_preview")
        ]
        best_task_candidate = max(
            best_previews, key=lambda candidate: float(candidate.get("score", 0.0)),
            default=None,
        )
        margins = [
            item["result"].get("task_score_margin")
            for item in segment_results
            if item["result"].get("task_score_margin") is not None
        ]

        reply_parts = []
        seen_reply_signatures = set()
        for item in segment_results:
            segment = item["segment"]
            single = item["result"]
            if not single.get("top_task") and not single.get("top_fact"):
                continue
            signature = (
                (single.get("top_task") or {}).get("id"),
                (single.get("top_fact") or {}).get("id"),
                single.get("reply", ""),
            )
            if signature in seen_reply_signatures:
                continue
            seen_reply_signatures.add(signature)
            reply_parts.append(f"По фрагменту «{segment}»:\n{single['reply']}")

        if not reply_parts:
            asks_about_memory = any(item["result"].get("asks_about_memory") for item in segment_results)
            if asks_about_memory:
                reply = "В моей базе знаний и личной памяти пока нет достаточно точной записи об этом."
            else:
                reply = "Принято! Продолжай, я слушаю."
        else:
            reply = "\n\n".join(reply_parts)

        all_nouns = sorted({
            noun
            for item in segment_results
            for noun in item["result"].get("query_noun_lemmas", [])
        })
        total_ms = (time.perf_counter() - total_start) * 1000
        payload = {
            "query": text,
            "segments": segments,
            "segment_results": segment_results,
            "matched_tasks": matched_tasks,
            "matched_facts": matched_facts,
            "top_task": top_task,
            "top_fact": top_fact,
            "task_search_enabled": any(item["result"].get("task_search_enabled") for item in segment_results),
            "task_candidate_preview": best_task_candidate,
            "task_score_margin": max(margins) if margins else None,
            "task_candidates_considered": sum(item["result"].get("task_candidates_considered", 0) for item in segment_results),
            "task_candidates_accepted": sum(item["result"].get("task_candidates_accepted", 0) for item in segment_results),
            "asks_about_memory": any(item["result"].get("asks_about_memory") for item in segment_results),
            "query_noun_lemmas": all_nouns,
            "reply": reply,
            "latency_ms": round(total_ms, 2),
        }
        if include_router_pool:
            payload["router_pool"] = router_pool
        return payload

    def _query_single(
        self,
        text: str,
        intent=None,
        *,
        include_trace: bool = False,
        max_facts: int = 3,
        include_router_pool: bool = False,
        pool_limit: int = 10,
        query_vec=None,
    ):
        """Поиск обоих контуров памяти для одного смыслового фрагмента."""
        t0 = time.perf_counter()
        self._sync_caches()
        intent = intent or self.intents.classify(text)
        is_direct = intent.direct
        asks_about_memory = intent.memory
        task_requested = intent.task

        query_lemmas = self.extract_rich_lemmas(text)
        query_noun_lemmas = self.extract_noun_lemmas(text)
        if not self._fact_cache and not self._task_cache:
            query_vec = None
        elif query_vec is None:
            query_vec = self._query_vector(text)

        active_cids = {}
        direct_cids = set()
        parent_cids = set()
        for lemma in query_noun_lemmas:
            for cid, _ in self.get_synsets_for_lemma(lemma):
                direct_cids.add(cid)
                for pid in self.get_hypernym_cids(cid):
                    parent_cids.add(pid)
        for cid in direct_cids:
            active_cids[cid] = _DIRECT_SYNSET_ENERGY
        for cid in parent_cids:
            active_cids[cid] = max(
                active_cids.get(cid, 0.0),
                _PARENT_SYNSET_ENERGY,
            )

        task_candidates = []
        scored_task_candidates = []
        task_feature_lemmas = self.extract_task_feature_lemmas(text)
        normalized_query_text = " ".join(_ALNUM_WORD_RE.findall(normalize_ru(text)))

        if task_requested or include_router_pool:
            for cached in self._task_cache.values():
                t_id = cached["id"]
                task_text = cached["task"]
                solution = cached["solution"]
                task_domain = cached.get("domain", "general")
                task_vec = cached["vec"]
                task_lemmas = cached["lemmas"]
                task_cids = cached["cids"]

                normalized_task_text = " ".join(
                    _ALNUM_WORD_RE.findall(normalize_ru(task_text))
                )
                exact_text_match = normalized_query_text == normalized_task_text
                feature_check = task_feature_compatibility(
                    task_feature_lemmas,
                    cached["features"],
                    exact_text_match=exact_text_match,
                    problem=intent.problem,
                    feature_weights=self._task_feature_idf,
                    default_feature_weight=self._unseen_task_feature_idf,
                )
                compatible = bool(feature_check["compatible"])

                max_energy = _EXACT_MATCH_ENERGY if exact_text_match else 0.0
                if not exact_text_match:
                    for tc in task_cids:
                        if tc in active_cids:
                            max_energy = max(max_energy, active_cids[tc])

                if compatible and max_energy < _TASK_WUP_FALLBACK_BELOW:
                    for ql in query_lemmas:
                        for tl in task_lemmas:
                            res = self._compare_task_lemmas(ql, tl)
                            if res:
                                wup = res.get("wup", 0.0)
                                dist = res.get("dist")
                                if wup >= _TASK_WUP_MIN:
                                    max_energy = max(
                                        max_energy,
                                        wup * _TASK_WUP_ENERGY_FACTOR,
                                    )
                                elif (
                                    dist is not None
                                    and dist <= _TASK_PATH_MAX_DISTANCE
                                ):
                                    decayed = 1.0 / (1.0 + _TASK_PATH_DECAY * dist)
                                    max_energy = max(max_energy, decayed)

                tone_fit = cosine(query_vec, task_vec) if task_vec else 0.0
                raw_score = (
                    _TASK_ENERGY_WEIGHT * max_energy
                    + _TASK_TONE_WEIGHT * tone_fit
                )
                if exact_text_match:
                    final_score = round(raw_score, 3)
                else:
                    condition_scale = 0.89 + 0.11 * feature_check["weighted_jaccard"]
                    final_score = round(
                        min(0.995, max(0.0, raw_score * condition_scale)),
                        3,
                    )

                strong_semantic_match = (
                    not intent.problem
                    and not compatible
                    and not feature_check["polarity_conflicts"]
                    and max_energy >= _TASK_STRONG_MIN_ENERGY
                    and final_score >= _TASK_STRONG_MIN_SCORE
                    and (
                        feature_check["shared_count"] >= _TASK_STRONG_MIN_SHARED
                        or (
                            max_energy >= _TASK_STRONG_ALT_MIN_ENERGY
                            and tone_fit >= _TASK_STRONG_ALT_MIN_TONE
                        )
                    )
                )
                accepted = compatible or strong_semantic_match
                score_accepted = accepted and should_accept_task(final_score)
                rejection_reason = None
                if not accepted:
                    rejection_reason = feature_check["reason"]
                elif not score_accepted:
                    rejection_reason = "below_min_task_score"

                candidate = {
                    "id": t_id,
                    "task": task_text,
                    "solution": solution,
                    "domain": task_domain,
                    "score": final_score,
                    "energy": round(max_energy, 3),
                    "tone": round(tone_fit, 3),
                    "task_compatible": accepted,
                    "exact_text_match": exact_text_match,
                    "task_match_mode": (
                        "exact" if exact_text_match
                        else "features" if compatible
                        else "strong_semantic_fallback" if strong_semantic_match
                        else "rejected"
                    ),
                    "feature_overlap_count": feature_check["shared_count"],
                    "feature_overlap_jaccard": feature_check["jaccard"],
                    "weighted_jaccard": feature_check["weighted_jaccard"],
                    "shared_features": feature_check["shared_features"],
                    "polarity_conflicts": feature_check["polarity_conflicts"],
                    "missing_distinctive_query": feature_check["missing_distinctive_query"],
                    "missing_distinctive_candidate": feature_check["missing_distinctive_candidate"],
                    "task_rejection_reason": rejection_reason,
                }
                scored_task_candidates.append(candidate)
                if task_requested and score_accepted:
                    task_candidates.append(candidate)

        scored_task_candidates.sort(
            key=lambda x: (x.get("exact_text_match", False), x["score"]),
            reverse=True,
        )
        task_candidates.sort(
            key=lambda x: (x.get("exact_text_match", False), x["score"]),
            reverse=True,
        )
        top_task = task_candidates[0] if (task_requested and task_candidates) else None
        best_task_candidate = (
            scored_task_candidates[0] if (task_requested and scored_task_candidates) else None
        )

        compatible_scored = [
            x for x in scored_task_candidates if task_requested and x["task_compatible"]
        ]
        compatible_scored.sort(
            key=lambda x: (x.get("exact_text_match", False), x["score"]),
            reverse=True,
        )

        task_score_margin = None
        if len(compatible_scored) >= 2:
            task_score_margin = round(
                compatible_scored[0]["score"] - compatible_scored[1]["score"], 3
            )

        fact_candidates = []
        evaluated_fact_candidates = []
        query_nouns_set = set(query_noun_lemmas)
        query_content_lemmas = self.pipe._content_lemmas(text)
        norm_query = normalize_ru(text)
        query_trigger_words, query_trigger_lemmas = self._extract_trigger_terms(text)

        for cached_fact in self._fact_cache.values():
            f_id = cached_fact["id"]
            raw_text = cached_fact["text"]
            domain = cached_fact["domain"]
            triggers = cached_fact.get("triggers", "")
            trigger_specs = cached_fact.get("trigger_specs", ())
            fact_vec = cached_fact["vec"]
            fact_cids = cached_fact["cids"]
            fact_lemmas = cached_fact["lemmas"]
            entities = cached_fact["entities"]
            fact_noun_lemmas = cached_fact["noun_lemmas"]

            matched_trigger = (
                self._match_trigger_specs(
                    norm_query, query_trigger_words, query_trigger_lemmas, trigger_specs
                )
                if trigger_specs
                else None
            )
            fact_nouns_set = set(fact_noun_lemmas)
            exact_lemma_match = bool(matched_trigger) or bool(query_nouns_set & fact_nouns_set)

            if matched_trigger:
                max_energy = _EXACT_MATCH_ENERGY
                match_basis = f"trigger:{matched_trigger}"
            else:
                max_energy = _EXACT_MATCH_ENERGY if exact_lemma_match else 0.0
                match_basis = "exact_noun" if exact_lemma_match else "none"
                for fc in fact_cids:
                    if fc in direct_cids and max_energy < _DIRECT_SYNSET_ENERGY:
                        max_energy = _DIRECT_SYNSET_ENERGY
                        match_basis = "direct_synset"

                category_energy, category_basis = semantic_category_match_energy(
                    query_noun_lemmas,
                    [*fact_noun_lemmas, *fact_lemmas],
                    is_plant=self.pipe.is_plant,
                )
                if category_energy > max_energy:
                    max_energy = category_energy
                    match_basis = category_basis

                if max_energy < _FACT_TAXONOMY_TRIGGER_ENERGY:
                    best_tax_energy = 0.0
                    for ql in query_noun_lemmas:
                        for fl in fact_noun_lemmas:
                            res = self.pipe.compare(ql, fl)
                            related_energy = taxonomic_match_energy(res)
                            if related_energy > best_tax_energy:
                                best_tax_energy = related_energy
                    if best_tax_energy > max_energy:
                        max_energy = best_tax_energy
                        if best_tax_energy > 0:
                            match_basis = "taxonomy_wup_or_path"

            tone_fit = cosine(query_vec, fact_vec) if fact_vec else 0.0

            if is_direct or matched_trigger:
                if max_energy >= _FACT_DIRECT_STRONG_ENERGY:
                    final_score = round(
                        _FACT_DIRECT_ENERGY_WEIGHT * max_energy
                        + _FACT_DIRECT_TONE_WEIGHT
                        * max(tone_fit, _FACT_DIRECT_TONE_FLOOR),
                        3,
                    )
                else:
                    final_score = round(
                        _FACT_DIRECT_WEAK_ENERGY_WEIGHT * max_energy
                        + _FACT_DIRECT_WEAK_TONE_WEIGHT * tone_fit,
                        3,
                    )
            else:
                final_score = round(
                    _FACT_ENERGY_WEIGHT * max_energy
                    + _FACT_TONE_WEIGHT * tone_fit,
                    3,
                )

            score_allows_recall = bool(matched_trigger) or should_recall_fact(
                max_energy, final_score, direct_question=asks_about_memory
            )
            context_reason = fact_context_filter_reason(
                text,
                raw_text,
                match_basis,
                domain=domain,
                asks_about_memory=asks_about_memory,
                location_conflict=self.pipe.locations_conflict,
                nonliving_plant_conflict=self.pipe.nonliving_plant_conflict,
                other_person_mentions=self.pipe.other_person_mentions,
                negative_preference=self.pipe.negative_preference,
                query_content_lemmas=query_content_lemmas,
                fact_content_lemmas=cached_fact["content_lemmas"],
            )
            rejection_reason = context_reason
            if not score_allows_recall and rejection_reason is None:
                rejection_reason = "insufficient_evidence_or_score"
            recalled = score_allows_recall and context_reason is None

            candidate = {
                "id": f_id,
                "text": raw_text,
                "domain": domain,
                "triggers": triggers,
                "entities": entities,
                "score": final_score,
                "energy": round(max_energy, 3),
                "tone": round(tone_fit, 3),
                "match_basis": match_basis,
                "exact_noun_match": exact_lemma_match,
                "recalled": recalled,
                "rejection_reason": None if recalled else rejection_reason,
            }
            evaluated_fact_candidates.append(candidate)
            if recalled:
                fact_candidates.append(candidate)

        fact_candidates.sort(key=lambda x: x["score"], reverse=True)
        evaluated_fact_candidates.sort(key=lambda x: x["score"], reverse=True)
        fact_candidate_preview = evaluated_fact_candidates[0] if evaluated_fact_candidates else None

        eligible_facts = (
            [f for f in fact_candidates if f.get("exact_noun_match", False)]
            if top_task else list(fact_candidates)
        )
        fact_limit = max(1, int(max_facts))
        recalled_facts = []
        if eligible_facts:
            lead = eligible_facts[0]
            recalled_facts.append(lead)
            for item in eligible_facts[1:]:
                if len(recalled_facts) >= fact_limit:
                    break
                if lead.get("exact_noun_match", False):
                    if item.get("exact_noun_match", False) or (
                        item.get("match_basis") == "direct_synset"
                        and item["score"] >= lead["score"] - 0.12
                    ):
                        recalled_facts.append(item)
                elif item["score"] >= lead["score"] - 0.18:
                    recalled_facts.append(item)

        top_fact = recalled_facts[0] if recalled_facts else None

        ans_parts = []
        if top_task:
            if intent.problem and top_task.get("task_match_mode") != "exact":
                ans_parts.append(
                    f"💡 Похожий пример решения («{top_task['task']}»):\n"
                    f"   {top_task['solution']}"
                )
            else:
                ans_parts.append(
                    f"💡 Решение по задаче («{top_task['task']}»):\n"
                    f"   {top_task['solution']}"
                )

            if not top_task.get("exact_text_match"):
                missing_q = top_task.get("missing_distinctive_query") or []
                if missing_q:
                    ans_parts.append(
                        "⚠️ В выбранной задаче не учтены отличительные условия запроса: "
                        + ", ".join(missing_q[:5])
                    )
                if (
                    len(task_candidates) >= 2
                    and task_score_margin is not None
                    and task_score_margin < _TASK_AMBIGUITY_MARGIN
                ):
                    runner_up = task_candidates[1]
                    ans_parts.append(
                        f"⚠️ В базе есть близкий альтернативный вариант #{runner_up['id']} "
                        f"(score {runner_up['score']}): «{runner_up['task']}»"
                    )

        if len(recalled_facts) == 1:
            f_text = recalled_facts[0]["text"]
            if asks_about_memory and not top_task:
                ans_parts.append(f"Ты рассказывал: «{f_text}».")
            else:
                ans_parts.append(f"Это может быть связано с тем, что ты рассказывал: «{f_text}».")
        elif len(recalled_facts) > 1:
            lines = "\n".join(f"• «{item['text']}»" for item in recalled_facts)
            if asks_about_memory and not top_task:
                ans_parts.append(f"Ты рассказывал:\n{lines}")
            else:
                ans_parts.append(f"Это может быть связано с тем, что ты рассказывал:\n{lines}")

        if not ans_parts:
            if asks_about_memory:
                reply = "В моей базе знаний и личной памяти пока нет достаточно точной записи об этом. Напомни или обучи меня командой '+ факт' или '+ задача'!"
            else:
                reply = "Принято! Продолжай, я слушаю."
        else:
            reply = "\n\n".join(ans_parts)

        dt = (time.perf_counter() - t0) * 1000
        payload = {
            "query": text,
            "top_task": top_task,
            "task_search_enabled": task_requested,
            "task_candidate_preview": best_task_candidate,
            "task_score_margin": task_score_margin,
            "task_candidates_considered": len(scored_task_candidates) if task_requested else 0,
            "task_candidates_accepted": len(task_candidates) if task_requested else 0,
            "asks_about_memory": asks_about_memory,
            "query_noun_lemmas": query_noun_lemmas,
            "top_fact": top_fact,
            "recalled_facts": recalled_facts,
            "fact_candidate_preview": fact_candidate_preview,
            "reply": reply,
            "latency_ms": round(dt, 2),
        }
        if include_router_pool:
            raw_pool = []
            for cand in evaluated_fact_candidates:
                if is_hard_fact_safety_block(cand.get("rejection_reason")):
                    continue
                if not (
                    cand["recalled"]
                    or cand["energy"] > 0.0
                    or cand["tone"] >= 0.25
                    or cand["score"] >= 0.14
                ):
                    continue
                raw_pool.append({
                    "kind": "fact",
                    "id": cand["id"],
                    "text": cand["text"],
                    "domain": cand.get("domain", "general"),
                    "triggers": cand.get("triggers", ""),
                    "score": cand["score"],
                    "energy": cand["energy"],
                    "tone": cand["tone"],
                    "match_basis": cand.get("match_basis", "none"),
                    "exact_match": bool(cand.get("exact_noun_match", False)),
                    "recalled": bool(cand.get("recalled", False)),
                    "rejection_reason": cand.get("rejection_reason"),
                })
            for cand in scored_task_candidates:
                if cand.get("task_rejection_reason") == "condition_polarity_conflict":
                    continue
                if not (
                    cand.get("task_rejection_reason") is None
                    or cand["energy"] > 0.0
                    or cand["tone"] >= 0.30
                    or cand["score"] >= 0.20
                ):
                    continue
                raw_pool.append({
                    "kind": "task",
                    "id": cand["id"],
                    "task": cand["task"],
                    "solution": cand["solution"],
                    "text": f"{cand['task']} -> {cand['solution']}",
                    "domain": cand.get("domain", "general"),
                    "score": cand["score"],
                    "energy": cand["energy"],
                    "tone": cand["tone"],
                    "match_basis": cand.get("task_match_mode", "rejected"),
                    "exact_match": bool(cand.get("exact_text_match", False)),
                    "recalled": cand.get("task_rejection_reason") is None,
                    "rejection_reason": cand.get("task_rejection_reason"),
                })
            payload["router_pool"] = self._finalize_router_pool(raw_pool, pool_limit)

        if include_trace:
            payload["trace"] = {
                "intent": {
                    "direct": intent.direct,
                    "memory": intent.memory,
                    "task": intent.task,
                    "problem": intent.problem,
                },
                "query_lemmas": query_lemmas,
                "query_noun_lemmas": query_noun_lemmas,
                "task_feature_lemmas": sorted(task_feature_lemmas),
                "scored_task_candidates": scored_task_candidates if task_requested else [],
                "evaluated_fact_candidates": evaluated_fact_candidates,
            }
        return payload


def _tag_db_item(item: dict, *, source_db: str, default_domain: str = "general") -> dict:
    tagged = dict(item)
    tagged["source_db"] = source_db
    tagged["domain"] = "rule" if source_db == "rules" else "general"
    return tagged


def query_dual_databases(
    memory_agent: UnifiedAgent,
    rules_agent: UnifiedAgent | None,
    text: str,
    *,
    include_trace: bool = False,
    max_facts: int = 3,
    include_router_pool: bool = True,
    memory_pool_limit: int = 8,
    rules_pool_limit: int = 4,
) -> dict:
    """Параллельно (с общим эмбеддингом и Pipeline) ищет в основной БД памяти и в отдельной БД правил."""
    t_start = time.perf_counter()
    memory_agent._sync_caches()
    if rules_agent is not None:
        rules_agent._sync_caches()

    memory_has_data = bool(memory_agent._fact_cache or memory_agent._task_cache)
    rules_has_data = bool(
        rules_agent is not None and (rules_agent._fact_cache or rules_agent._task_cache)
    )

    shared_vec = None
    if (memory_has_data or rules_has_data) and len(split_query_segments(text)) <= 1:
        shared_vec = memory_agent.compute_query_vector(text)

    mem_res = memory_agent.query(
        text,
        include_trace=include_trace,
        max_facts=max_facts,
        include_router_pool=include_router_pool,
        pool_limit=memory_pool_limit,
        query_vec=shared_vec,
    )

    if rules_has_data and rules_agent is not None:
        rules_res = rules_agent.query(
            text,
            include_trace=include_trace,
            max_facts=max_facts,
            include_router_pool=include_router_pool,
            pool_limit=rules_pool_limit,
            query_vec=shared_vec,
        )
    else:
        rules_res = {
            "matched_facts": [],
            "recalled_facts": [],
            "matched_tasks": [],
            "router_pool": [],
            "latency_ms": 0.0,
        }

    matched_rules = [
        _tag_db_item(item, source_db="rules", default_domain="rule")
        for item in (rules_res.get("matched_facts") or rules_res.get("recalled_facts") or [])
        if isinstance(item, dict)
    ]

    result = dict(mem_res)
    result["matched_facts"] = [
        _tag_db_item(item, source_db="memory")
        for item in (mem_res.get("matched_facts") or [])
        if isinstance(item, dict)
    ]
    result["matched_tasks"] = [
        _tag_db_item(item, source_db="memory")
        for item in (mem_res.get("matched_tasks") or [])
        if isinstance(item, dict)
    ]
    if isinstance(result.get("top_fact"), dict):
        result["top_fact"] = _tag_db_item(result["top_fact"], source_db="memory")
    if isinstance(result.get("top_task"), dict):
        result["top_task"] = _tag_db_item(result["top_task"], source_db="memory")

    result["matched_rules"] = matched_rules
    result["rules_latency_ms"] = round(float(rules_res.get("latency_ms") or 0.0), 2)
    result["memory_count"] = len(memory_agent._fact_cache) + len(memory_agent._task_cache)
    result["rules_count"] = (
        len(rules_agent._fact_cache) + len(rules_agent._task_cache)
        if rules_agent is not None
        else 0
    )

    if include_router_pool:
        rules_pool = [
            _tag_db_item(item, source_db="rules", default_domain="rule")
            for item in (rules_res.get("router_pool") or [])[: max(1, int(rules_pool_limit))]
            if isinstance(item, dict)
        ]
        mem_pool = [
            _tag_db_item(item, source_db="memory")
            for item in (mem_res.get("router_pool") or [])[: max(1, int(memory_pool_limit))]
            if isinstance(item, dict)
        ]
        combined = []
        for idx, item in enumerate([*rules_pool, *mem_pool], 1):
            combined.append({**item, "slot": f"mem{idx}"})
        result["rules_pool"] = rules_pool
        result["router_pool"] = combined

    result["latency_ms"] = round((time.perf_counter() - t_start) * 1000, 2)
    return result


def _print_segment_diagnostics(part: dict, *, multi_segment: bool) -> None:
    """Единый вывод диагностики срабатываний и причин отказа."""
    if part.get("top_task"):
        t = part["top_task"]
        label = "[База знаний]" if multi_segment else "[Сработала база знаний]"
        print(f"🔎 {label} Задача #{t['id']} (Score: {t['score']})")
    elif multi_segment and part.get("task_search_enabled"):
        candidate = part.get("task_candidate_preview") or {}
        print(
            "🔎 [База знаний] Задача не найдена "
            f"(лучший кандидат: Score {candidate.get('score', '—')})"
        )

    recalled = part.get("recalled_facts") or (
        [part["top_fact"]] if part.get("top_fact") else []
    )
    if len(recalled) == 1:
        f = recalled[0]
        label = "[Личная память] Fact" if multi_segment else "[Сработала личная память] Факт"
        print(f"⚡ {label} #{f['id']} «{f['text']}» (Score: {f['score']})")
    elif len(recalled) > 1:
        label = "[Личная память] Факты" if multi_segment else "[Сработала личная память] Факты"
        print(f"⚡ {label} ({len(recalled)}):")
        for f in recalled:
            print(f"   • #{f['id']} «{f['text']}» (Score: {f['score']}, {f['match_basis']})")
    else:
        preview = part.get("fact_candidate_preview") or {}
        if preview:
            reason = preview.get("rejection_reason") or "не прошёл фильтр"
            print(
                f"   ↳ лучший отклонённый кандидат: «{preview.get('text', '')}» "
                f"(Score: {preview.get('score', '—')}, reason: {reason})"
            )


def main():
    agent = UnifiedAgent()
    rules_agent = UnifiedAgent(RULES_DB_PATH, pipe=agent.pipe, seed_defaults=False)
    max_facts = 3
    print("=" * 80)
    print("🤖 ЕДИНЫЙ АГЕНТ: ПАМЯТЬ + БАЗА ЗНАНИЙ + ПРАВИЛА (RuWordNet Graph-RAG)")
    print("=" * 80)
    _, emb_msg = check_embedding_server()
    print(f"📡 Модель эмбеддингов: {emb_msg}")
    print(f"📜 Отдельная БД правил: {RULES_DB_PATH.name} ({len(rules_agent._fact_cache)} записей)")

    print("\nКоманды обучения:")
    print("  + факт: <текст>                    -> сохранить факт в память (domain=general)")
    print("  + правило: <правило> | <триггеры>  -> сохранить правило и скрытые триггеры в rules.db (domain=rule)")
    print("  + задача: <вопрос> -> <ответ>      -> обучить новой задаче")
    print("  /memory                            -> просмотреть личные воспоминания")
    print("  /rules                             -> просмотреть правила из rules.db")
    print("  /knowledge                         -> просмотреть базу задач")
    print(f"  /facts <N>                         -> макс. фактов в ответе (сейчас: {max_facts})")
    print("  exit / quit                        -> выход")
    print("=" * 80)

    while True:
        try:
            line = input("\nВы: ").strip()
            if not line:
                continue
            if line.lower() in ("exit", "quit", "выход"):
                break

            if line.lower().startswith("/facts"):
                parts = line.split(maxsplit=1)
                if len(parts) == 2 and parts[1].isdigit() and int(parts[1]) >= 1:
                    max_facts = int(parts[1])
                    print(f"✅ Лимит выводимых фактов: {max_facts}")
                else:
                    print(f"ℹ️ Текущий лимит фактов: {max_facts} (пример: /facts 5)")
                continue

            if line.lower() == "/memory":
                print("\n🧠 ЛИЧНЫЕ ФАКТЫ О ВАС В ПАМЯТИ:")
                rows = agent.db.execute("SELECT id, raw_text FROM user_facts").fetchall()
                if not rows:
                    print("  (пока пусто)")
                for r in rows:
                    print(f"  [{r[0]}] (general): «{r[1]}»")
                continue

            if line.lower() == "/rules":
                print("\n📜 ПРАВИЛА В ОТДЕЛЬНОЙ БД (rules.db):")
                rows = rules_agent.db.execute("SELECT id, raw_text, triggers FROM user_facts").fetchall()
                if not rows:
                    print("  (пока пусто)")
                for r in rows:
                    trig = f" | триггеры: {r[2]}" if r[2] else ""
                    print(f"  [{r[0]}] (rule): «{r[1]}»{trig}")
                continue

            if line.lower() == "/knowledge":
                print("\n📚 БАЗА ЗНАНИЙ И ИЗУЧЕННЫХ ЗАДАЧ:")
                rows = agent.db.execute("SELECT id, task, solution FROM knowledge_tasks").fetchall()
                if not rows:
                    print("  (пока пусто)")
                for r in rows:
                    print(f"  [{r[0]}] Задача: «{r[1]}»")
                    print(f"       Решение: {r[2]}")
                continue

            if line.lower().startswith("+ факт:") or line.lower().startswith("+факт:"):
                fact_text = line.split(":", 1)[1].strip()
                fid = agent.add_fact(fact_text, domain="general")
                print(f"✅ Факт #{fid} сохранен в эпизодическую память (general)!")
                continue

            if line.lower().startswith("+ правило:") or line.lower().startswith("+правило:"):
                payload = line.split(":", 1)[1].strip()
                if "|" in payload:
                    rule_text, rule_triggers = (part.strip() for part in payload.split("|", 1))
                else:
                    rule_text, rule_triggers = payload, ""
                rid = rules_agent.add_rule(rule_text, triggers=rule_triggers)
                print(f"✅ Правило #{rid} сохранено в rules.db (domain=rule)!")
                continue

            if line.lower().startswith("+ задача:") or line.lower().startswith("+задача:"):
                payload = line.split(":", 1)[1].strip()
                if "->" in payload:
                    task, sol = payload.split("->", 1)
                elif "—" in payload:
                    task, sol = payload.split("—", 1)
                else:
                    task, sol = payload, "Решение добавлено пользователем."
                tid = agent.add_task(task.strip(), sol.strip())
                print(f"✅ Задача #{tid} добавлена в базу знаний!")
                continue

            res = query_dual_databases(
                agent,
                rules_agent,
                line,
                max_facts=max_facts,
                include_router_pool=False,
            )
            print(f"⏱️ [{res['latency_ms']} мс | rules.db: {res['rules_latency_ms']} мс]")
            if res.get("matched_rules"):
                print(f"📜 [rules.db] Сработали правила ({len(res['matched_rules'])}):")
                for rule_item in res["matched_rules"]:
                    print(
                        f"   • #{rule_item['id']} ({rule_item.get('domain', 'rule')}) "
                        f"«{rule_item['text']}» (Score: {rule_item['score']})"
                    )
            segments = res.get("segments") or [line]
            if len(segments) > 1:
                for idx, item in enumerate(res.get("segment_results", []), 1):
                    print(f"\n🧩 [Фрагмент {idx}/{len(segments)}] {item['segment']}")
                    _print_segment_diagnostics(item["result"], multi_segment=True)
            else:
                _print_segment_diagnostics(res, multi_segment=False)

            print(f"\n🤖 Ассистент:\n{res['reply']}")

        except (KeyboardInterrupt, EOFError):
            break


if __name__ == "__main__":
    main()

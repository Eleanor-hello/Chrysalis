"""Независимые правила отбора кандидатов поиска."""

from typing import Any, Callable, Iterable, Mapping, Optional, Tuple

from lexicon_loader import (
    compile_ignore_case,
    load_config,
    load_lexicon,
    normalize_ru,
)

_RETRIEVAL = load_config("retrieval")
_GRAPH = _RETRIEVAL["graph"]
_TASK_SCORING = _RETRIEVAL["task_scoring"]
_TASK_FEATURES = _RETRIEVAL["task_features"]
_FACT_RECALL = _RETRIEVAL["fact_recall"]
_TAXONOMY = _RETRIEVAL["taxonomy"]

MIN_TASK_SCORE = float(_TASK_SCORING["min_score"])

_LEXICON = load_lexicon("retrieval_policy")

_PROBLEM_TASK_MIN_SHARED = int(_TASK_FEATURES["problem_min_shared"])
_PROBLEM_TASK_MIN_JACCARD = float(_TASK_FEATURES["problem_min_jaccard"])

_TASK_FEATURE_MIN_SHARED = int(_TASK_FEATURES["min_shared"])
_TASK_FEATURE_MIN_JACCARD = float(_TASK_FEATURES["min_jaccard"])
_CROSS_ACTION_MIN_SHARED = int(_TASK_FEATURES["cross_action_min_shared"])
_CROSS_ACTION_MIN_JACCARD = float(_TASK_FEATURES["cross_action_min_jaccard"])

_CATEGORY_PLANT_ENERGY = float(_GRAPH["category_plant_energy"])

_TAXONOMY_DISTANCE_DECAY = float(_TAXONOMY["distance_decay"])
_TAXONOMY_MIN_RELATED_WUP = float(_TAXONOMY["min_related_wup"])
_TAXONOMY_RELATED_CAP = float(_TAXONOMY["related_cap"])
_TAXONOMY_SHORT_PATH_MAX_DISTANCE = int(_TAXONOMY["short_path_max_distance"])
_TAXONOMY_SHORT_PATH_BASE = float(_TAXONOMY["short_path_base"])
_TAXONOMY_SHORT_PATH_WUP_FACTOR = float(_TAXONOMY["short_path_wup_factor"])
_TAXONOMY_LONG_PATH_MAX_DISTANCE = int(_TAXONOMY["long_path_max_distance"])
_TAXONOMY_LONG_PATH_MIN_WUP = float(_TAXONOMY["long_path_min_wup"])
_TAXONOMY_LONG_PATH_CAP = float(_TAXONOMY["long_path_cap"])
_TAXONOMY_LONG_PATH_BASE = float(_TAXONOMY["long_path_base"])
_TAXONOMY_LONG_PATH_WUP_FACTOR = float(_TAXONOMY["long_path_wup_factor"])

_FACT_MIN_ENERGY = float(_FACT_RECALL["min_energy"])
_FACT_MIN_SCORE = float(_FACT_RECALL["min_score"])
_FACT_MIN_SCORE_DIRECT = float(_FACT_RECALL["min_score_direct"])

_OTHER_PERSON_PATTERNS = tuple(
    compile_ignore_case(pattern) for pattern in _LEXICON["other_person_patterns"]
)

_TASK_GENERIC_ACTIONS = frozenset(_LEXICON["task_generic_actions"])
_TASK_GENERIC_FEATURES = frozenset(_LEXICON["task_generic_features"])

_TASK_ACTION_GROUPS = {
    group: frozenset(words)
    for group, words in _LEXICON["task_action_groups"].items()
}


def should_accept_task(score: Any, *, min_score: float = MIN_TASK_SCORE) -> bool:
    """Строгий порог выдачи известного решения; неверное значение отклоняется."""
    try:
        value = float(score)
    except (TypeError, ValueError):
        return False
    return value >= min_score


_HARD_FACT_SAFETY_BLOCKS = frozenset({
    "other_person_or_non_owned_context",
    "negative_preference_context",
    "nonliving_plant_context",
    "location_mismatch",
})


def is_personal_fact_domain(domain: str = "general") -> bool:
    """Возвращает True для записей памяти (general) и False для правил (rule)."""
    return normalize_ru(domain or "general") != "rule"


def is_hard_fact_safety_block(rejection_reason: Optional[str]) -> bool:
    """Фильтры, которые нельзя обходить даже при расширении пула для LLM-роутера."""
    return rejection_reason in _HARD_FACT_SAFETY_BLOCKS


def fact_context_filter_reason(
    query_text: str,
    fact_text: str,
    match_basis: str,
    *,
    domain: str = "general",
    asks_about_memory: bool = False,
    location_conflict: Callable[[str, str], bool],
    nonliving_plant_conflict: Callable[..., bool],
    other_person_mentions: Callable[[str], frozenset[str]],
    negative_preference: Callable[[str], bool],
    query_content_lemmas: frozenset[str] | None = None,
    fact_content_lemmas: frozenset[str] | None = None,
) -> str | None:
    """Возвращает причину отказа от контекстно неподходящего личного факта."""
    if not is_personal_fact_domain(domain):
        return None

    query = normalize_ru(query_text)
    fact = normalize_ru(fact_text)

    if match_basis in {"exact_noun", "direct_synset", "semantic_category:plant"} and (
        any(pattern.search(query) for pattern in _OTHER_PERSON_PATTERNS)
        or other_person_mentions(query)
    ):
        return "other_person_or_non_owned_context"

    if not asks_about_memory and negative_preference(query):
        return "negative_preference_context"

    if query_content_lemmas is not None and fact_content_lemmas is not None:
        plant_conflict = nonliving_plant_conflict(
            query,
            fact,
            query_lemmas=query_content_lemmas,
            fact_lemmas=fact_content_lemmas,
        )
    else:
        plant_conflict = nonliving_plant_conflict(query, fact)
    if plant_conflict:
        return "nonliving_plant_context"

    if match_basis in {"exact_noun", "semantic_category:plant"} and location_conflict(query, fact):
        return "location_mismatch"

    if match_basis == "taxonomy_wup_or_path" and not asks_about_memory:
        return "taxonomy_only_without_memory_intent"

    return None


def _task_action_groups(lemmas: Iterable[str]) -> frozenset[str]:
    values = {normalize_ru(x) for x in lemmas}
    return frozenset(group for group, words in _TASK_ACTION_GROUPS.items() if values & words)


def task_specific_features(lemmas: Iterable[str]) -> frozenset[str]:
    """Убирает общие команды и служебные слова из признаков условия."""
    values = set()
    for item in lemmas:
        value = normalize_ru(item)
        if not value or (len(value) < 2 and not value.isdigit()):
            continue
        if value in _TASK_GENERIC_ACTIONS or value in _TASK_GENERIC_FEATURES:
            continue
        values.add(value)
    return frozenset(values)


def _strip_negation_prefix(feature: str) -> Optional[str]:
    for prefix in ("не_", "без_"):
        if feature.startswith(prefix) and len(feature) > len(prefix) + 1:
            return feature[len(prefix):]
    return None


def task_feature_compatibility(
    query_features: Iterable[str],
    candidate_features: Iterable[str],
    *,
    exact_text_match: bool = False,
    min_shared: int = _TASK_FEATURE_MIN_SHARED,
    min_jaccard: float = _TASK_FEATURE_MIN_JACCARD,
    problem: bool = False,
    feature_weights: Optional[Mapping[str, float]] = None,
    default_feature_weight: float = 1.0,
) -> dict[str, Any]:
    """Проверяет совместимость условий задачи с учётом веса редких признаков и отрицаний."""
    if problem:
        min_shared = max(min_shared, _PROBLEM_TASK_MIN_SHARED)
        min_jaccard = max(min_jaccard, _PROBLEM_TASK_MIN_JACCARD)

    query_raw = {normalize_ru(x) for x in query_features if normalize_ru(x)}
    candidate_raw = {normalize_ru(x) for x in candidate_features if normalize_ru(x)}
    query_actions = _task_action_groups(query_raw)
    candidate_actions = _task_action_groups(candidate_raw)
    action_mismatch = bool(query_actions and candidate_actions and query_actions.isdisjoint(candidate_actions))

    query = task_specific_features(query_raw)
    candidate = task_specific_features(candidate_raw)
    shared = query & candidate
    union = query | candidate
    jaccard = len(shared) / len(union) if union else 0.0

    def weight_of(feature: str) -> float:
        if feature_weights is None:
            return 1.0
        try:
            return max(0.01, float(feature_weights.get(feature, default_feature_weight)))
        except (TypeError, ValueError):
            return max(0.01, float(default_feature_weight))

    shared_weight = sum(weight_of(f) for f in shared)
    union_weight = sum(weight_of(f) for f in union)
    query_weight = sum(weight_of(f) for f in query)
    candidate_weight = sum(weight_of(f) for f in candidate)
    weighted_jaccard = shared_weight / union_weight if union_weight else 0.0
    query_coverage = shared_weight / query_weight if query_weight else 0.0
    candidate_coverage = shared_weight / candidate_weight if candidate_weight else 0.0

    polarity_conflicts = set()
    for feat in query:
        base = _strip_negation_prefix(feat)
        if base and base in candidate:
            polarity_conflicts.add(f"{feat} / {base}")
    for feat in candidate:
        base = _strip_negation_prefix(feat)
        if base and base in query:
            polarity_conflicts.add(f"{base} / {feat}")
    polarity_conflict = bool(polarity_conflicts) and not exact_text_match

    missing_query_features = sorted(
        query - candidate,
        key=lambda f: (-weight_of(f), f),
    )
    missing_candidate_features = sorted(
        candidate - query,
        key=lambda f: (-weight_of(f), f),
    )

    if feature_weights is not None and shared:
        avg_shared_weight = shared_weight / len(shared)
        distinctive_floor = avg_shared_weight * 1.1
        missing_distinctive_query = [
            f for f in missing_query_features
            if weight_of(f) > distinctive_floor or _strip_negation_prefix(f) is not None
        ]
        missing_distinctive_candidate = [
            f for f in missing_candidate_features
            if weight_of(f) > distinctive_floor or _strip_negation_prefix(f) is not None
        ]
    else:
        missing_distinctive_query = [
            f for f in missing_query_features if _strip_negation_prefix(f) is not None
        ]
        missing_distinctive_candidate = [
            f for f in missing_candidate_features if _strip_negation_prefix(f) is not None
        ]

    base_overlap = len(shared) >= min_shared and jaccard >= min_jaccard
    strong_cross_action_overlap = (
        len(shared) >= _CROSS_ACTION_MIN_SHARED
        and jaccard >= _CROSS_ACTION_MIN_JACCARD
    )
    underspecified_same_action = bool(
        query
        and query < candidate
        and query_actions
        and candidate_actions
        and not action_mismatch
        and bool(query_actions & candidate_actions)
    )
    compatible = bool(exact_text_match) or (
        not polarity_conflict
        and (
            underspecified_same_action
            or (base_overlap and (not action_mismatch or strong_cross_action_overlap))
        )
    )
    if exact_text_match:
        reason = "exact_text_match"
    elif polarity_conflict:
        reason = "condition_polarity_conflict"
    elif underspecified_same_action:
        reason = "underspecified_query_same_action"
    elif compatible:
        reason = "sufficient_condition_overlap"
    elif action_mismatch and base_overlap:
        reason = "action_mismatch_without_strong_condition_match"
    else:
        reason = "only_object_or_action_overlap"
    return {
        "compatible": compatible,
        "shared_count": len(shared),
        "shared_features": sorted(shared),
        "query_feature_count": len(query),
        "candidate_feature_count": len(candidate),
        "jaccard": round(jaccard, 3),
        "weighted_jaccard": round(weighted_jaccard, 3),
        "query_coverage": round(query_coverage, 3),
        "candidate_coverage": round(candidate_coverage, 3),
        "polarity_conflicts": sorted(polarity_conflicts),
        "missing_query_features": missing_query_features,
        "missing_candidate_features": missing_candidate_features,
        "missing_distinctive_query": missing_distinctive_query,
        "missing_distinctive_candidate": missing_distinctive_candidate,
        "query_actions": sorted(query_actions),
        "candidate_actions": sorted(candidate_actions),
        "action_mismatch": action_mismatch,
        "reason": reason,
    }


def semantic_category_match_energy(
    query_lemmas: Iterable[str],
    fact_lemmas: Iterable[str],
    *,
    is_plant: Optional[Callable[[str], bool]] = None,
) -> Tuple[float, str]:
    """Возвращает сильную тематическую связь для категории «растения»."""
    if is_plant is None:
        return 0.0, "none"
    query = {normalize_ru(x) for x in query_lemmas if normalize_ru(x)}
    fact = {normalize_ru(x) for x in fact_lemmas if normalize_ru(x)}
    if any(is_plant(x) for x in query) and any(is_plant(x) for x in fact):
        return _CATEGORY_PLANT_ENERGY, "semantic_category:plant"
    return 0.0, "none"


def taxonomic_match_energy(
    result: Optional[Mapping[str, Any]],
    *,
    distance_decay: float = _TAXONOMY_DISTANCE_DECAY,
    min_related_wup: float = _TAXONOMY_MIN_RELATED_WUP,
    related_cap: float = _TAXONOMY_RELATED_CAP,
) -> float:
    """Консервативная оценка связи слов по графу RuWordNet."""
    if not result:
        return 0.0

    distance = result.get("dist")
    try:
        wup = float(result.get("wup") or 0.0)
    except (TypeError, ValueError):
        return 0.0

    try:
        distance = int(distance) if distance is not None else None
    except (TypeError, ValueError):
        distance = None

    if distance is None or distance < 0 or wup < min_related_wup:
        return 0.0
    if distance == 0:
        return 1.0

    if distance <= _TAXONOMY_SHORT_PATH_MAX_DISTANCE:
        score = max(
            1.0 / (1.0 + distance_decay * distance),
            _TAXONOMY_SHORT_PATH_BASE
            + _TAXONOMY_SHORT_PATH_WUP_FACTOR * wup,
        )
        return min(related_cap, score)

    if (
        distance <= _TAXONOMY_LONG_PATH_MAX_DISTANCE
        and wup >= _TAXONOMY_LONG_PATH_MIN_WUP
    ):
        return min(
            _TAXONOMY_LONG_PATH_CAP,
            _TAXONOMY_LONG_PATH_BASE
            + _TAXONOMY_LONG_PATH_WUP_FACTOR * wup,
        )
    return 0.0


def should_recall_fact(energy: float, score: float, *, direct_question: bool = False) -> bool:
    """Score не может протащить факт без достаточно сильного смыслового основания."""
    min_score = (
        _FACT_MIN_SCORE_DIRECT if direct_question else _FACT_MIN_SCORE
    )
    return energy >= _FACT_MIN_ENERGY and score >= min_score

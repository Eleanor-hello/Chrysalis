import vendor_path  # noqa: F401

import re

from lexicon_loader import load_config, load_lexicon, normalize_ru
from taxonomy import Taxonomy

CONTENT_POS = {
    "NOUN", "VERB", "ADJ", "ADJF", "ADV", "ADVB", "COMP",
    "INFN", "PRTF", "PRTS", "GRND",
}

TOKEN_RE = re.compile(r"[A-Za-zА-Яа-яЁё]+(?:-[A-Za-zА-Яа-яЁё]+)*")
WORD_RE = re.compile(r"[A-Za-zА-Яа-яЁё]+")
LEADING_WORD_RE = re.compile(r"^\s*([A-Za-zА-Яа-яЁё-]+)\s*[,!…]+\s*")

STOP_WORDS = frozenset(load_lexicon("pipeline")["stop_words"])
_PLANT_MAX_HOPS = int(load_config("retrieval")["ontology"]["plant_max_hops"])

_LOCATION_LEXICON = load_lexicon("locations")
_LOCATION_ROOT_TITLES = tuple(
    normalize_ru(title) for title in _LOCATION_LEXICON["root_titles"]
)
_BROAD_LOCATION_WORDS = frozenset(
    normalize_ru(word) for word in _LOCATION_LEXICON["broad_words"]
)
_LOCATION_FALLBACK = {
    normalize_ru(word): spec
    for word, spec in _LOCATION_LEXICON["fallback"].items()
}

_NONLIVING_LEXICON = load_lexicon("nonliving_plants")
_ARTIFICIAL_ANCESTOR_TITLES = frozenset(
    normalize_ru(title)
    for title in _NONLIVING_LEXICON["artificial_ancestors"]
)

_INTERJECTION_FALLBACK = frozenset(
    normalize_ru(word)
    for word in load_lexicon("interjections")["fallback"]
)

_NEGATION_LEXICON = load_lexicon("negation")
_ATTITUDE_ANCESTOR = normalize_ru(_NEGATION_LEXICON["attitude_ancestor"])
_MODAL_VERBS = frozenset(
    normalize_ru(word) for word in _NEGATION_LEXICON["modal_verbs"]
)
_INHERENT_NEGATIVE_VERBS = frozenset(
    normalize_ru(word) for word in _NEGATION_LEXICON["inherent_negative_verbs"]
)
_NEGATION_SKIP_WORDS = frozenset(
    normalize_ru(word) for word in _NEGATION_LEXICON["skip_words"]
)

_FUNCTION_POS = frozenset({"PREP", "CONJ", "PRCL", "INTJ", "NPRO", "NUMR"})

_LOCATIVE_RE = re.compile(
    r"(?<![\w-])(?:в|во|на)\s+"
    r"((?:[A-Za-zА-Яа-яЁё-]+\s+){0,2}[A-Za-zА-Яа-яЁё-]+)",
    re.IGNORECASE,
)


class Pipeline:
    def __init__(self):
        import pymorphy3
        from ruwordnet import RuWordNet

        self.morph = pymorphy3.MorphAnalyzer()
        self.wn = RuWordNet()
        self.tax = Taxonomy(self.wn)
        self._plant_cache = {}
        self._category_cache = {}
        self._artificial_cache = {}
        self._location_cache = {}
        self._location_ancestor_cache = {}
        self._location_mentions_cache = {}
        self._noun_lemma_cache = {}
        self._other_person_cache = {}
        self._negative_preference_cache = {}
        self._lemmatize_cache = {}
        self._senses_cache = {}
        self._init_locations()

    def lemmatize(self, text):
        """[(token, lemma, pos)] с валидацией по RuWordNet и фильтрацией стоп-слов."""
        key = str(text or "")
        cached = self._lemmatize_cache.get(key)
        if cached is not None:
            return list(cached)

        out, seen = [], set()
        for token in TOKEN_RE.findall(text):
            low = token.lower()
            if low in STOP_WORDS or len(low) < 2:
                continue

            parses = self.morph.parse(token)
            best_parse = None

            for p in parses:
                if p.tag.POS in CONTENT_POS:
                    norm = p.normal_form
                    if norm not in STOP_WORDS and self._senses(norm):
                        best_parse = p
                        break

            if best_parse is None:
                for p in parses:
                    if p.tag.POS in CONTENT_POS:
                        best_parse = p
                        break

            if best_parse is None:
                continue

            pos = best_parse.tag.POS
            lemma = best_parse.normal_form
            if lemma in seen or lemma in STOP_WORDS:
                continue
            seen.add(lemma)
            out.append((token, lemma, pos))
        self._lemmatize_cache[key] = tuple(out)
        return out

    def _senses(self, lemma):
        key = normalize_ru(lemma)
        cached = self._senses_cache.get(key)
        if cached is not None:
            return cached
        senses = self.wn.get_senses(key)
        if not senses and " " in key:
            senses = self.wn.get_senses(key.replace(" ", "_"))
        senses = tuple(senses)
        self._senses_cache[key] = senses
        return senses

    def compare(self, side1, side2):
        """Сравнение двух слов/фраз: лучший результат по всем парам лемм."""
        best = None

        def key(r):
            return (r["wup"], -(r["dist"] if r["dist"] is not None else 10 ** 9))

        for a in self._side_lemmas(side1):
            for b in self._side_lemmas(side2):
                r = self.tax.compare(self.wn, a, b)
                if r is not None and (best is None or key(r) > key(best)):
                    best = r
        return best

    def _side_lemmas(self, side):
        lemmas = [normalize_ru(lemma) for _, lemma, _ in self.lemmatize(side)]
        if lemmas:
            return lemmas
        phrase = normalize_ru(side)
        return [phrase] if phrase else []

    def _has_ancestor_category(self, lemma, category):
        """True, если у слова есть значение с указанным предком."""
        target = normalize_ru(category)
        key = (target, normalize_ru(lemma))
        if key not in self._category_cache:
            indexes = self.tax.synset_indexes(self.wn, lemma)
            self._category_cache[key] = any(
                target in (normalize_ru(self.tax.titles[a]) for a in self.tax.anc[idx])
                for idx in indexes
            )
        return self._category_cache[key]

    def is_animal(self, lemma):
        return self._has_ancestor_category(lemma, "животное")

    def is_person(self, lemma):
        return self._has_ancestor_category(lemma, "человек")

    def is_attitude_verb(self, lemma):
        return self._has_ancestor_category(lemma, _ATTITUDE_ANCESTOR)

    def _verb_parses(self, token):
        result = []
        for parse in self.morph.parse(token):
            if parse.tag.POS not in {"VERB", "INFN"}:
                continue
            item = (normalize_ru(parse.normal_form), parse.tag.POS)
            if item not in result:
                result.append(item)
        return result

    def negative_preference(self, text):
        """True, если реплика выражает отрицательное отношение к предмету."""
        key = normalize_ru(text)
        cached = self._negative_preference_cache.get(key)
        if cached is not None:
            return cached

        tokens = TOKEN_RE.findall(text or "")
        result = any(
            lemma in _INHERENT_NEGATIVE_VERBS
            for token in tokens
            for lemma, _ in self._verb_parses(token)
        )

        ignored = set()
        if not result:
            for index, token in enumerate(tokens):
                if normalize_ru(token) != "не" or index in ignored:
                    continue

                position = index + 1
                while (
                    position < len(tokens)
                    and normalize_ru(tokens[position]) in _NEGATION_SKIP_WORDS
                ):
                    position += 1
                if position >= len(tokens):
                    continue

                parses = self._verb_parses(tokens[position])
                if any(self.is_attitude_verb(lemma) for lemma, _ in parses):
                    result = True
                    break
                if not any(lemma in _MODAL_VERBS for lemma, _ in parses):
                    continue

                next_position = position + 1
                while (
                    next_position < len(tokens)
                    and normalize_ru(tokens[next_position]) in _NEGATION_SKIP_WORDS
                ):
                    next_position += 1
                if next_position < len(tokens):
                    if normalize_ru(tokens[next_position]) == "не":
                        ignored.add(next_position)
                        continue
                    next_parses = self._verb_parses(tokens[next_position])
                    if any(
                        self.is_attitude_verb(lemma)
                        for lemma, _ in next_parses
                    ):
                        result = True
                        break

                if index > 0:
                    previous_parses = self._verb_parses(tokens[index - 1])
                    if any(
                        pos == "INFN" and self.is_attitude_verb(lemma)
                        for lemma, pos in previous_parses
                    ):
                        result = True
                        break

        self._negative_preference_cache[key] = result
        return result

    def is_plant(self, lemma, max_hops: int = _PLANT_MAX_HOPS) -> bool:
        """True, если у слова есть значение-растение не дальше max_hops шагов."""
        key = (normalize_ru(lemma), max_hops)
        if key not in self._plant_cache:
            result = self.compare(lemma, "растение")
            self._plant_cache[key] = bool(
                result
                and normalize_ru(result.get("lcs")) == "растение"
                and result.get("dist") is not None
                and result["dist"] <= max_hops
            )
        return self._plant_cache[key]

    def leading_interjection_tokens(self, text):
        """Междометия в начале реплики, которые нельзя считать якорями."""
        value = text or ""
        result = set()
        while True:
            match = LEADING_WORD_RE.match(value)
            if not match:
                break
            token = match.group(1)
            key = normalize_ru(token)
            is_interjection = key in _INTERJECTION_FALLBACK or any(
                parse.tag.POS == "INTJ" for parse in self.morph.parse(token)
            )
            if not is_interjection:
                break
            result.add(key)
            value = value[match.end():]
        return frozenset(result)

    def is_artificial(self, lemma):
        """True, если у слова есть значение искусственного предмета."""
        key = normalize_ru(lemma)
        cached = self._artificial_cache.get(key)
        if cached is not None:
            return cached

        indexes = self.tax.synset_indexes(self.wn, key)
        result = any(
            _ARTIFICIAL_ANCESTOR_TITLES
            & {
                normalize_ru(self.tax.titles[ancestor])
                for ancestor in self.tax.anc[idx]
            }
            for idx in indexes
        )
        self._artificial_cache[key] = result
        return result

    def noun_lemmas(
        self,
        text,
        *,
        exclude_lemmas=(),
        skip_function_pos=False,
        allow_hyphen=True,
    ):
        """Единый разбор существительных с фильтрацией редких омонимов."""
        pattern = TOKEN_RE if allow_hyphen else WORD_RE
        lemmas = set()
        excluded = set(exclude_lemmas)
        for token in pattern.findall(text or ""):
            low = token.lower()
            if (
                len(low) < 2
                or low in STOP_WORDS
                or normalize_ru(low) in excluded
            ):
                continue
            parses = self.morph.parse(token)
            if not parses:
                continue
            best_score = parses[0].score
            if skip_function_pos and parses[0].tag.POS in _FUNCTION_POS and best_score >= 0.5:
                continue
            for parse in parses:
                if parse.tag.POS != "NOUN":
                    continue
                if parse.score < 0.10 or parse.score < 0.20 * best_score:
                    continue
                lemma = normalize_ru(parse.normal_form)
                if lemma and lemma not in STOP_WORDS:
                    lemmas.add(lemma)
                if skip_function_pos:
                    break
        return lemmas

    def _content_lemmas(self, text):
        """Леммы ``lemmatize`` плюс все существительные-разборы."""
        return {
            lemma for _, lemma, _ in self.lemmatize(text)
        } | self.noun_lemmas(text)

    def nonliving_plant_conflict(self, query_text, fact_text, *, query_lemmas=None, fact_lemmas=None):
        """True, если запрос про искусственное растение, а факт — про живое."""
        if query_lemmas is None:
            query_lemmas = self._content_lemmas(query_text)
        query_plants = {
            lemma for lemma in query_lemmas if self.is_plant(lemma)
        }
        query_markers = {
            lemma for lemma in query_lemmas if self.is_artificial(lemma)
        }
        if not query_plants or not (query_markers - query_plants):
            return False

        if fact_lemmas is None:
            fact_lemmas = self._content_lemmas(fact_text)
        fact_plants = {
            lemma for lemma in fact_lemmas if self.is_plant(lemma)
        }
        if not fact_plants:
            return False
        fact_markers = {
            lemma for lemma in fact_lemmas if self.is_artificial(lemma)
        }
        return not (fact_markers - fact_plants)

    def _person_after_u(self, token):
        parses = self.morph.parse(token)
        if not parses:
            return None, False
        if any(
            parse.tag.POS == "NPRO" and "1per" in parse.tag
            for parse in parses
        ):
            return None, False
        for parse in parses:
            if "Name" in parse.tag:
                return normalize_ru(parse.normal_form), False
        for parse in parses:
            if parse.tag.POS == "NOUN" and self.is_person(parse.normal_form):
                return normalize_ru(parse.normal_form), False
        for parse in parses:
            if self.is_person(parse.normal_form):
                return normalize_ru(parse.normal_form), False
        if "-" in token:
            for part in token.split("-"):
                lemma, _ = self._person_after_u(part)
                if lemma:
                    return lemma, False
        if any(parse.tag.POS in {"ADJF", "PRTF", "NUMR"} for parse in parses):
            return None, True
        return None, False

    def other_person_mentions(self, text):
        """Люди в роли «у + человек/имя»: другой владелец, а не пользователь."""
        key = normalize_ru(text)
        cached = self._other_person_cache.get(key)
        if cached is not None:
            return cached

        tokens = TOKEN_RE.findall(text or "")
        mentions = set()
        for index, token in enumerate(tokens):
            if normalize_ru(token) != "у":
                continue
            for word in tokens[index + 1:]:
                lemma, keep_looking = self._person_after_u(word)
                if lemma:
                    mentions.add(lemma)
                    break
                if not keep_looking:
                    break

        result = frozenset(mentions)
        self._other_person_cache[key] = result
        return result

    def _init_locations(self):
        self._title_to_index = {}
        for idx, title in enumerate(self.tax.titles):
            key = normalize_ru(title)
            current = self._title_to_index.get(key)
            if current is None or self.tax.depth[idx] > self.tax.depth[current]:
                self._title_to_index[key] = idx

        self._location_roots = frozenset(
            self._required_title_index(title)
            for title in _LOCATION_ROOT_TITLES
        )
        self._fallback_nodes = {}
        self._fallback_parents = {}
        for word, spec in _LOCATION_FALLBACK.items():
            self._init_fallback_location(word, spec)

    def _required_title_index(self, title):
        key = normalize_ru(title)
        idx = self._title_to_index.get(key)
        if idx is None:
            raise RuntimeError(
                f"В locations.json указан неизвестный синсет: {title!r}"
            )
        return idx

    def _init_fallback_location(self, word, spec):
        if not isinstance(spec, dict) or ("synset" in spec) == ("node" in spec):
            raise RuntimeError(
                f"Некорректное описание локации {word!r} в locations.json"
            )
        if "synset" in spec:
            self._fallback_nodes[word] = frozenset(
                {self._required_title_index(spec["synset"])}
            )
            return

        node = f"fallback:{normalize_ru(spec['node'])}"
        parents = tuple(
            self._required_title_index(parent)
            for parent in spec.get("parents", ())
        )
        existing = self._fallback_parents.get(node)
        if existing is not None and existing != parents:
            raise RuntimeError(
                f"У fallback-локации {node!r} конфликтуют родители"
            )
        self._fallback_parents[node] = parents
        self._fallback_nodes[word] = frozenset({node})

    def location_senses(self, lemma):
        """Смыслы-локации слова: только предки «помещение, внутренность здания»."""
        key = normalize_ru(lemma)
        cached = self._location_cache.get(key)
        if cached is not None:
            return cached

        indexes = self.tax.synset_indexes(self.wn, key)
        nodes = {
            idx for idx in indexes
            if self.tax.anc[idx] & self._location_roots
        }
        if not nodes:
            nodes = set(self._fallback_nodes.get(key, ()))

        result = frozenset(nodes)
        self._location_cache[key] = result
        return result

    def _location_ancestors(self, key):
        cached = self._location_ancestor_cache.get(key)
        if cached is not None:
            return cached
        if isinstance(key, int):
            result = set(self.tax.anc[key])
        else:
            result = {key}
            for parent in self._fallback_parents.get(key, ()):
                result.update(self._location_ancestors(parent))
        result = frozenset(result)
        self._location_ancestor_cache[key] = result
        return result

    def _noun_lemma(self, token):
        key = normalize_ru(token)
        if key in self._noun_lemma_cache:
            return self._noun_lemma_cache[key]

        nouns = [
            parse for parse in self.morph.parse(token)
            if parse.tag.POS == "NOUN"
        ]
        result = None
        for parse in nouns:
            normal = normalize_ru(parse.normal_form)
            if self.location_senses(normal):
                result = normal
                break
        if result is None and nouns:
            result = normalize_ru(nouns[0].normal_form)

        self._noun_lemma_cache[key] = result
        return result

    def location_mentions(self, text):
        """Локации в роли «в/на + существительное»."""
        key = normalize_ru(text)
        cached = self._location_mentions_cache.get(key)
        if cached is not None:
            return cached

        mentions = set()
        for match in _LOCATIVE_RE.finditer(text or ""):
            for word in match.group(1).split():
                lemma = self._noun_lemma(word)
                if lemma and self.location_senses(lemma):
                    mentions.add(lemma)

        result = self._most_specific_mentions(mentions)
        self._location_mentions_cache[key] = result
        return result

    def _most_specific_mentions(self, mentions):
        nodes_by_word = {
            word: self.location_senses(word) for word in mentions
        }
        specific = set()
        for word, nodes in nodes_by_word.items():
            if any(
                other != word
                and any(
                    node in self._location_ancestors(other_node)
                    and node != other_node
                    for node in nodes
                    for other_node in other_nodes
                )
                for other, other_nodes in nodes_by_word.items()
            ):
                continue
            specific.add(word)
        return frozenset(specific)

    def locations_conflict(self, text_a, text_b):
        """True, если в текстах названы несовместимые локации."""
        words_a = self.location_mentions(text_a)
        words_b = self.location_mentions(text_b)
        if not words_a or not words_b:
            return False
        if words_a & _BROAD_LOCATION_WORDS or words_b & _BROAD_LOCATION_WORDS:
            return False

        nodes_a = set()
        nodes_b = set()
        for word in words_a:
            nodes_a.update(self.location_senses(word))
        for word in words_b:
            nodes_b.update(self.location_senses(word))

        for a in nodes_a:
            for b in nodes_b:
                if a == b:
                    return False
                if a in self._location_ancestors(b):
                    return False
                if b in self._location_ancestors(a):
                    return False
        return True

"""Прагматические интенты запроса: прямой вопрос, память, задача."""
from __future__ import annotations

import re
from dataclasses import dataclass

from lexicon_loader import compile_ignore_case, load_lexicon, normalize_ru
from pipeline import TOKEN_RE

_LEXICON = load_lexicon("intents")

_INTERROGATIVE_LEMMAS = frozenset(_LEXICON["interrogative_lemmas"])
_WHAT_LEMMAS = frozenset(_LEXICON["what_lemmas"])
_WHO_LEMMAS = frozenset(_LEXICON["who_lemmas"])
_WHICH_LEMMAS = frozenset(_LEXICON["which_lemmas"])
_HOW_LEMMAS = frozenset(_LEXICON["how_lemmas"])
_FIRST_PERSON_POSSESSIVES = frozenset(_LEXICON["first_person_possessives"])
_RECALL_VERBS = frozenset(_LEXICON["recall_verbs"])
_REMEMBER_VERBS = frozenset(_LEXICON["remember_verbs"])
_REQUEST_VERBS = frozenset(_LEXICON["request_verbs"])
_NAME_VERBS = frozenset(_LEXICON["name_verbs"])
_STRONG_NAME_NOUNS = frozenset(_LEXICON["strong_name_nouns"])
_NAME_NOUNS = frozenset(_LEXICON["name_nouns"])
_PET_NOUNS = frozenset(_LEXICON["pet_nouns"])
_SITUATION_VERBS = frozenset(_LEXICON["situation_verbs"])
_HOME_VERBS = frozenset(_LEXICON["home_verbs"])
_HOME_WORDS = frozenset(_LEXICON["home_words"])
_DO_VERBS = frozenset(_LEXICON["do_verbs"])
_HELP_VERBS = frozenset(_LEXICON["help_verbs"])
_SOLVE_VERBS = frozenset(_LEXICON["solve_verbs"])
_SOLUTION_NOUNS = frozenset(_LEXICON["solution_nouns"])
_TARGET_NOUNS = frozenset(_LEXICON["target_nouns"])
_PROBLEM_SYMPTOM_RE = compile_ignore_case(_LEXICON["problem_symptom_pattern"])

_PROBLEM_QUESTION_LEMMAS = frozenset(_LEXICON["problem_question_lemmas"])
_PROBLEM_QUESTION_FORMS = frozenset(_LEXICON["problem_question_forms"])
_NUMBER_NOUN_LEMMAS = frozenset(_LEXICON["number_noun_lemmas"])
_MATH_REQUEST_VERBS = frozenset(_LEXICON["math_request_verbs"])
_LOGIC_QUESTION_LEMMAS = frozenset(_LEXICON["logic_question_lemmas"])
_LOGIC_STRONG_MARKERS = frozenset(_LEXICON["logic_strong_markers"])
_LOGIC_WEAK_MARKERS = frozenset(_LEXICON["logic_weak_markers"])

_MATH_EXPRESSION_RE = re.compile(r"\d\s*[+\-*/=×÷−]\s*\d")
_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?…])\s+|\r?\n+")
_FUNCTION_POS = frozenset({"CONJ", "PRCL", "INTJ"})


@dataclass(frozen=True)
class Intent:
    direct: bool
    memory: bool
    task: bool
    problem: bool = False


class IntentClassifier:
    def __init__(self, pipe):
        self.pipe = pipe
        self.morph = pipe.morph

    @staticmethod
    def _has_lemma(parses, vocabulary):
        return any(normalize_ru(parse.normal_form) in vocabulary for parse in parses)

    @staticmethod
    def _imperative(parses):
        return any("impr" in str(parse.tag) for parse in parses)

    @staticmethod
    def _comparative(parses):
        return any(parse.tag.POS == "COMP" for parse in parses)

    @staticmethod
    def _infinitive(parses):
        return any(parse.tag.POS == "INFN" for parse in parses)

    @staticmethod
    def _transitive_infinitive(parses):
        return any(
            parse.tag.POS == "INFN" and "tran" in str(parse.tag)
            for parse in parses
        )

    @staticmethod
    def _noun(parses):
        return any(parse.tag.POS == "NOUN" for parse in parses)

    @staticmethod
    def _question_clause(text):
        parts = [
            part.strip()
            for part in _SENTENCE_BOUNDARY_RE.split(text or "")
            if part.strip()
        ]
        if not parts:
            return ""
        questions = [part for part in parts if "?" in part]
        return questions[-1] if questions else parts[-1]

    @staticmethod
    def _numeric_evidence(text, tokens, parses_by_token):
        if re.search(r"\d", text or ""):
            return True
        for token, parses in zip(tokens, parses_by_token):
            normalized = normalize_ru(token)
            if normalized in _NUMBER_NOUN_LEMMAS:
                return True
            if normalized in _PROBLEM_QUESTION_FORMS:
                continue
            if any(
                normalize_ru(parse.normal_form) in _PROBLEM_QUESTION_LEMMAS
                for parse in parses
            ):
                continue
            if any(
                parse.tag.POS == "NUMR"
                or (
                    parse.tag.POS in {"ADJF", "ADJ"}
                    and "Anum" in str(parse.tag)
                )
                for parse in parses
            ):
                return True
        return False

    def _problem_kind(self, value, tokens, parses_by_token):
        question_clause = self._question_clause(value)
        question_tokens = TOKEN_RE.findall(question_clause)
        question_parses = [self.morph.parse(token) for token in question_tokens]

        quantity_question = (
            any(
                self._has_lemma(item, _PROBLEM_QUESTION_LEMMAS)
                for item in question_parses
            )
            or any(
                normalize_ru(token) in _PROBLEM_QUESTION_FORMS
                for token in question_tokens
            )
        )
        logic_question = any(
            self._has_lemma(item, _LOGIC_QUESTION_LEMMAS)
            for item in question_parses
        )
        comparison = any(
            self._comparative(item) for item in question_parses
        )
        what_question = any(
            self._has_lemma(item, _WHAT_LEMMAS) for item in question_parses
        )
        numeric = self._numeric_evidence(value, tokens, parses_by_token)
        strong_logic = any(
            self._has_lemma(item, _LOGIC_STRONG_MARKERS)
            for item in parses_by_token
        )
        weak_logic = any(
            self._has_lemma(item, _LOGIC_WEAK_MARKERS)
            for item in parses_by_token
        )
        first_person = any(
            self._first_person(item) for item in parses_by_token
        )
        math_request = any(
            self._has_lemma(item, _MATH_REQUEST_VERBS) and self._imperative(item)
            for item in parses_by_token
        )

        math_problem = bool(
            _MATH_EXPRESSION_RE.search(value)
            or (quantity_question and numeric)
        )
        logic_problem = bool(
            (logic_question or (what_question and comparison))
            and not (
                first_person and not quantity_question and not comparison
            )
            and (
                strong_logic
                or (
                    numeric
                    and (weak_logic or comparison or logic_question)
                )
            )
        )
        return math_problem or logic_problem, math_request

    @staticmethod
    def _first_person(parses):
        for parse in parses:
            tag = str(parse.tag)
            if parse.tag.POS == "NPRO" and "1per" in tag:
                return True
            if (
                parse.tag.POS == "ADJF"
                and "Apro" in tag
                and normalize_ru(parse.normal_form) in _FIRST_PERSON_POSSESSIVES
            ):
                return True
        return False

    def _named_entity(self, parses):
        for parse in parses:
            if parse.tag.POS != "NOUN":
                continue
            if "Name" in str(parse.tag):
                return True
            lemma = normalize_ru(parse.normal_form)
            if self.pipe.is_animal(lemma) or self.pipe.is_person(lemma):
                return True
        return False

    def _animal_noun(self, parses):
        return any(
            parse.tag.POS == "NOUN"
            and self.pipe.is_animal(normalize_ru(parse.normal_form))
            for parse in parses
        )

    @staticmethod
    def _second_person_remember(parses):
        for parse in parses:
            tag = str(parse.tag)
            if (
                parse.tag.POS == "VERB"
                and "2per" in tag
                and "pres" in tag
                and normalize_ru(parse.normal_form) in _REMEMBER_VERBS
            ):
                return True
        return False

    def _name_cue(self, parses_by_token):
        for index, parses in enumerate(parses_by_token):
            following = parses_by_token[index + 1:]
            if self._has_lemma(parses, _NAME_VERBS):
                if any(self._named_entity(item) for item in following):
                    return True
                if not any(self._noun(item) for item in following):
                    return True
            if self._has_lemma(parses, _STRONG_NAME_NOUNS):
                return True
            if self._has_lemma(parses, _NAME_NOUNS):
                if any(self._named_entity(item) for item in following):
                    return True
        return False

    def _situation(self, parses_by_token):
        has_what = any(self._has_lemma(item, _WHAT_LEMMAS) for item in parses_by_token)
        has_who = any(self._has_lemma(item, _WHO_LEMMAS) for item in parses_by_token)
        has_which = any(self._has_lemma(item, _WHICH_LEMMAS) for item in parses_by_token)

        if has_what and any(
            self._has_lemma(item, _SITUATION_VERBS) for item in parses_by_token
        ):
            return True
        if has_who and (
            any(self._has_lemma(item, _HOME_VERBS) for item in parses_by_token)
            or any(self._has_lemma(item, _HOME_WORDS) for item in parses_by_token)
        ):
            return True
        if has_which and any(
            self._animal_noun(item) or self._has_lemma(item, _PET_NOUNS)
            for item in parses_by_token
        ):
            return True
        return False

    def _starts_with_question(self, text, tokens, parses_by_token):
        leading = self.pipe.leading_interjection_tokens(text)
        start = 0
        while start < len(parses_by_token):
            if self._has_lemma(parses_by_token[start], _INTERROGATIVE_LEMMAS):
                return True
            if (
                normalize_ru(tokens[start]) in leading
                or any(
                    parse.tag.POS in _FUNCTION_POS
                    for parse in parses_by_token[start]
                )
            ):
                start += 1
                continue
            return False
        return False

    @staticmethod
    def _do_question(lemmas):
        for index, lemma_set in enumerate(lemmas):
            if not (lemma_set & _WHAT_LEMMAS):
                continue
            stop = min(index + 5, len(lemmas))
            if any(lemmas[position] & _DO_VERBS for position in range(index + 1, stop)):
                return True
        return False

    def classify(self, text: str) -> Intent:
        value = text or ""
        tokens = TOKEN_RE.findall(value)
        parses_by_token = [self.morph.parse(token) for token in tokens]
        lemmas = [
            frozenset(normalize_ru(parse.normal_form) for parse in parses)
            for parses in parses_by_token
        ]

        do_question = self._do_question(lemmas)
        request = any(
            self._has_lemma(item, _REQUEST_VERBS) and self._imperative(item)
            for item in parses_by_token
        )
        recall = any(
            self._has_lemma(item, _RECALL_VERBS) and self._imperative(item)
            for item in parses_by_token
        ) or any(
            self._second_person_remember(item) for item in parses_by_token
        )
        name = self._name_cue(parses_by_token)
        situation = self._situation(parses_by_token) and not do_question
        problem, math_request = self._problem_kind(
            value, tokens, parses_by_token
        )

        direct = (
            "?" in value
            or self._starts_with_question(value, tokens, parses_by_token)
            or request
            or recall
            or name
            or math_request
        )

        task = False
        if do_question:
            task = True
        if not task and any(
            self._has_lemma(item, _HOW_LEMMAS) for item in parses_by_token
        ):
            task = any(
                self._transitive_infinitive(item) for item in parses_by_token
            )
        if not task and any(
            self._has_lemma(item, _HELP_VERBS) for item in parses_by_token
        ):
            task = any(self._infinitive(item) for item in parses_by_token)
        if not task:
            task = any(
                self._has_lemma(item, _SOLVE_VERBS)
                and (self._imperative(item) or self._infinitive(item))
                for item in parses_by_token
            )
        if not task:
            task = any(
                self._has_lemma(item, _SOLUTION_NOUNS)
                for item in parses_by_token
            ) and any(
                self._has_lemma(item, _TARGET_NOUNS)
                for item in parses_by_token
            )
        if not task and "?" in value:
            task = bool(_PROBLEM_SYMPTOM_RE.search(value))
        if problem:
            task = True

        memory = bool(
            direct
            and (
                name
                or recall
                or situation
                or (
                    (not task or problem)
                    and any(
                        self._first_person(item) for item in parses_by_token
                    )
                )
            )
        )
        return Intent(
            direct=direct, memory=memory, task=task, problem=problem
        )

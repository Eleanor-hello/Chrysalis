from collections import defaultdict, deque
from math import log

from lexicon_loader import normalize_ru


class Taxonomy:
    """Граф синсетов RuWordNet: глубина, предки и метрики
    Wu-Palmer (WUP) и Leacock-Chodorow (LCH)."""

    def __init__(self, wn):
        from sqlalchemy import select
        from ruwordnet.models import Sense, Synset, hypernymy_table

        session = wn.session

        words = defaultdict(set)
        titles = {}
        for synset_id, lemma in session.query(Sense.synset_id, Sense.lemma):
            if lemma:
                words[synset_id].add(lemma.lower())
        for sid, title in session.query(Synset.id, Synset.title):
            titles[sid] = title

        edges = session.execute(
            select(hypernymy_table.c.hyponym_id, hypernymy_table.c.hypernym_id)
        ).fetchall()

        ids = sorted(set(words) | {x for edge in edges for x in edge})
        self.index = {sid: i for i, sid in enumerate(ids)}
        self.by_index = ids
        self.words_by_index = [sorted(words.get(sid, ())) for sid in ids]
        self.titles = [titles.get(sid, "").lower() for sid in ids]

        n = len(ids)
        parents = [set() for _ in range(n)]
        children = [[] for _ in range(n)]
        for child, parent in edges:
            c = self.index.get(child)
            p = self.index.get(parent)
            if c is None or p is None or c == p or p in parents[c]:
                continue
            parents[c].add(p)
            children[p].append(c)
        self.parents = parents

        self.depth = self._compute_depth(parents, children, n)
        self.max_depth = max(self.depth) or 1
        self.lch_norm = log(2 * self.max_depth) or 1.0
        self.anc = self._compute_ancestors(parents, n)

    @staticmethod
    def _compute_depth(parents, children, n):
        indeg = [len(ps) for ps in parents]
        order = []
        queue = deque(i for i in range(n) if indeg[i] == 0)
        while queue:
            i = queue.popleft()
            order.append(i)
            for ch in children[i]:
                indeg[ch] -= 1
                if indeg[ch] == 0:
                    queue.append(ch)
        if len(order) < n:  # страховка от циклов
            seen = set(order)
            order.extend(i for i in range(n) if i not in seen)

        depth = [0] * n
        for i in order:
            if parents[i]:
                depth[i] = 1 + max(depth[p] for p in parents[i])
        return depth

    @staticmethod
    def _compute_ancestors(parents, n):
        """anc[i] = множество индексов {сам узел + все предки}"""
        anc = [None] * n
        state = [0] * n  # 0 — новый, 1 — в стеке, 2 — готово
        for start in range(n):
            if state[start]:
                continue
            stack = [(start, 0)]
            while stack:
                node, stage = stack.pop()
                if stage == 1:
                    s = {node}
                    for p in parents[node]:
                        if anc[p] is not None:
                            s |= anc[p]
                    anc[node] = s
                    state[node] = 2
                    continue
                if state[node] == 0:
                    state[node] = 1
                    stack.append((node, 1))
                    for p in parents[node]:
                        if state[p] == 0:
                            stack.append((p, 0))
        for i in range(n):
            if anc[i] is None:
                anc[i] = {i}
        return anc

    def _deepest_common(self, sorted_anc, other_anc):
        """самый глубокий общий предок (LCS), предки отсортированы по убыванию глубины"""
        for a in sorted_anc:
            if a in other_anc:
                return a
        return None

    def _lch_score(self, dist):
        """Leacock-Chodorow, нормированная к [0, 1]"""
        denom = 2 * self.max_depth
        if not denom:
            return 0.0
        score = -log((dist + 1) / denom) / self.lch_norm
        return max(0.0, min(1.0, score))

    def _query_view(self, qs):
        return [
            (i, self.depth[i],
             sorted(self.anc[i], key=self.depth.__getitem__, reverse=True))
            for i in qs
        ]

    def synset_indexes(self, wn, lemma):
        key = normalize_ru(lemma)
        senses = wn.get_senses(key)
        if not senses and " " in key:
            senses = wn.get_senses(key.replace(" ", "_"))
        return [
            self.index[s.synset_id]
            for s in senses
            if s.synset_id in self.index
        ]

    def compare(self, wn, l1, l2):
        """Насколько далеко два слова друг от друга.
        Возвращает {'left','right','wup','lch','dist','lcs','lcs_words'}
        или None, если хотя бы одного слова нет в тезаурусе.
        dist — длина пути в ребрах графа (0 = одно и то же слово)."""
        q1 = self._query_view(self.synset_indexes(wn, l1))
        q2 = self.synset_indexes(wn, l2)
        if not q1 or not q2:
            return None

        best = None
        for _, di, sa in q1:
            for j in q2:
                lcs = self._deepest_common(sa, self.anc[j])
                if lcs is None:
                    wup = lch = 0.0
                    dist = None
                else:
                    dl = self.depth[lcs]
                    dist = di + self.depth[j] - 2 * dl
                    wup = 2 * dl / (di + self.depth[j]) if di + self.depth[j] else 0.0
                    lch = self._lch_score(dist)
                key = (wup, -(dist if dist is not None else 10 ** 9))
                if best is None or key > best[0]:
                    best = (key, {
                        "left": l1,
                        "right": l2,
                        "wup": wup,
                        "lch": lch,
                        "dist": dist,
                        "lcs": self.titles[lcs] if lcs is not None else None,
                        "lcs_words": sorted(self.words_by_index[lcs]) if lcs is not None else [],
                    })
        return best[1]

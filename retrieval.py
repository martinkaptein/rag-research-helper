"""Passages with reproducible locations, BM25 keyword search and rank fusion."""

import math
import re
from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class Passage:
    text: str
    start: int  # zero-based character offset in the newline-normalized book
    line: int

    def location(self) -> str:
        last = self.line + self.text.count("\n")
        return f"lines {self.line}–{last}, characters {self.start + 1}–{self.start + len(self.text)}"


def split_book(text: str, size: int = 720, overlap: int = 120) -> list[Passage]:
    """Prefer paragraph and sentence boundaries. Preserve the source verbatim."""
    if not 0 <= overlap < size // 2:
        raise ValueError("Overlap must be smaller than half a passage.")
    result = []
    start, line = 0, 1
    while start < len(text):
        end = min(len(text), start + size)
        paragraph = False
        if end < len(text):
            for boundary in ("\n\n", ". ", "\n", " "):
                minimum = size // 3 if boundary == "\n\n" else size // 2
                cut = text.rfind(boundary, start + minimum, end)
                if cut >= 0:
                    paragraph = boundary == "\n\n"
                    end = cut + len(boundary)
                    break
        fragment = text[start:end].rstrip()
        if fragment:
            result.append(Passage(fragment, start, line))
        if end == len(text):
            break
        following = end if paragraph else end - overlap
        # Avoid starting midway through a word when possible.
        match = re.search(r"\s+", text[following:end])
        if match and following > 0 and not text[following - 1].isspace():
            following += match.end()
        line += text.count("\n", start, following)
        start = following
    return result


STOP = set("a an and are as at be by did do does for from had has have he her his how i "
           "in is it of on or she that the their they this to was were what when where "
           "which who why with would".split())


def words(text):
    return re.findall(r"\w+", text.casefold())


class Index:
    def __init__(self, passages, vectors=None):
        self.passages = passages
        self.vectors = vectors
        self.counts = [Counter(words(p.text)) for p in passages]
        self.lengths = [sum(c.values()) for c in self.counts]
        self.average = sum(self.lengths) / len(passages) or 1
        self.frequency = Counter(w for c in self.counts for w in c)

    def keywords(self, query):
        tokens = set(words(query))
        terms = tokens - STOP or tokens
        scores = []
        n = len(self.passages)
        for i, counts in enumerate(self.counts):
            score = 0
            for term in terms.intersection(counts):
                df = self.frequency[term]
                weight = math.log(1 + (n - df + 0.5) / (df + 0.5))
                tf = counts[term]
                score += weight * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * self.lengths[i] / self.average))
            if score:
                scores.append((score, i))
        return [i for _, i in sorted(scores, key=lambda pair: -pair[0])]

    def search(self, query, vector=None, limit=3):
        rankings = [self.keywords(query)]
        if vector is not None:
            if len(vector) != len(self.vectors[0]):
                raise ValueError("Embedding size changed. Retry without --cache.")
            # llama-embedding returns unit vectors, so dot product = cosine similarity.
            scores = [sum(x * y for x, y in zip(v, vector)) for v in self.vectors]
            rankings.append(sorted(range(len(scores)), key=scores.__getitem__, reverse=True))
        # Reciprocal rank fusion avoids comparing incompatible score scales.
        combined = Counter()
        for ranking in rankings:
            for rank, i in enumerate(ranking[:20], 1):
                combined[i] += 1 / (5 + rank)
        return [self.passages[i] for i, _ in combined.most_common(limit)]

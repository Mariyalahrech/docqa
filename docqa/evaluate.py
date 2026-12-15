"""Évaluation chiffrée de la recherche : trouve-t-on le bon passage pour chaque question ?

Chaque question du jeu d'évaluation indique le fichier attendu et un extrait de la réponse.
Un passage est jugé pertinent s'il vient de ce fichier et contient cet extrait.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .chunker import Chunk
from .retriever import Retriever


@dataclass(frozen=True)
class Question:
    question: str
    source: str
    answer_contains: str
    type: str = "autre"
    history: tuple[str, ...] = ()  # questions précédentes, pour les questions de suivi

    def is_relevant(self, chunk: Chunk) -> bool:
        return chunk.source == self.source and self.answer_contains.lower() in chunk.text.lower()


@dataclass
class Scores:
    count: int
    hit_at_1: float  # part des questions dont le 1er passage est pertinent
    hit_at_k: float  # part des questions avec un passage pertinent parmi les k premiers
    mrr: float  # moyenne de 1 / rang du premier passage pertinent (0 si absent)


def load_questions(path: Path) -> list[Question]:
    with open(path, encoding="utf-8") as file:
        items = [json.loads(line) for line in file if line.strip()]
    return [Question(**{**item, "history": tuple(item.get("history", ()))}) for item in items]


def first_relevant_rank(question: Question, results: list[Chunk]) -> int | None:
    for rank, chunk in enumerate(results, start=1):
        if question.is_relevant(chunk):
            return rank
    return None


def evaluate(retriever: Retriever, questions: list[Question], k: int = 5, mode: str = "hybrid",
             query_for: Callable[[Question], str] | None = None) -> dict[str, Scores]:
    """Calcule les scores pour toutes les questions et pour chaque type de question.

    `query_for` choisit le texte réellement cherché (par défaut la question telle quelle) :
    il sert à comparer les stratégies pour les questions de suivi.
    """
    query_for = query_for or (lambda q: q.question)
    ranks = {}
    for q in questions:
        results = [chunk for chunk, _ in retriever.search(query_for(q), k, mode)]
        ranks[q] = first_relevant_rank(q, results)

    def summarize(subset: list[Question]) -> Scores:
        found = [ranks[q] for q in subset]
        n = len(subset)
        return Scores(
            count=n,
            hit_at_1=sum(r == 1 for r in found) / n,
            hit_at_k=sum(r is not None for r in found) / n,
            mrr=sum(1 / r for r in found if r) / n,
        )

    report = {"toutes": summarize(questions)}
    for kind in sorted({q.type for q in questions}):
        report[kind] = summarize([q for q in questions if q.type == kind])
    return report

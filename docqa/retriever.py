"""Recherche des passages les plus pertinents avec TF-IDF (aucun GPU ni service externe)."""

from __future__ import annotations

import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .chunker import Chunk


class Retriever:
    def __init__(self, chunks: list[Chunk]):
        if not chunks:
            raise ValueError("Aucun passage à indexer : le dossier est-il vide ?")
        self.chunks = chunks
        # strip_accents : « écrire » et « ecrire » correspondent ; bigrammes pour les expressions
        self.vectorizer = TfidfVectorizer(
            strip_accents="unicode", lowercase=True, ngram_range=(1, 2), sublinear_tf=True
        )
        self.matrix = self.vectorizer.fit_transform(c.text for c in chunks)

    def search(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        """Retourne les `k` passages les plus proches de la question, avec leur score."""
        scores = cosine_similarity(self.vectorizer.transform([query]), self.matrix)[0]
        best = scores.argsort()[::-1][:k]
        return [(self.chunks[i], float(scores[i])) for i in best if scores[i] > 0]

    # --- persistance : on sauvegarde les passages, l'index se reconstruit en < 1 s ---
    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = [c.to_dict() for c in self.chunks]
        path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Retriever":
        if not path.exists():
            raise FileNotFoundError(f"Index introuvable ({path}). Lance d'abord : docqa index <dossier>")
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls([Chunk(**item) for item in data])

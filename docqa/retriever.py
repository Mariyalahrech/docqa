"""Recherche des passages les plus pertinents.

Trois modes :
- « tfidf » : compare les mots (rapide, sans modèle) ;
- « embeddings » : compare le sens, grâce à des vecteurs calculés par un modèle local (Ollama) ;
- « hybrid » : combine les deux classements avec la fusion des rangs réciproques (RRF).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .chunker import Chunk

MODES = ("hybrid", "tfidf", "embeddings")
DEFAULT_EMBED_MODEL = "embeddinggemma"
RRF_K = 60  # constante habituelle de la fusion RRF : atténue l'écart entre les premiers rangs

Embedder = Callable[[list[str]], np.ndarray]


def ollama_embedder(model: str = DEFAULT_EMBED_MODEL, batch_size: int = 32) -> Embedder:
    """Retourne une fonction qui transforme des textes en vecteurs avec Ollama."""
    import ollama

    def embed(texts: list[str]) -> np.ndarray:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            vectors.extend(ollama.embed(model=model, input=texts[start:start + batch_size]).embeddings)
        return np.asarray(vectors, dtype=np.float32)

    return embed


def normalize(vectors: np.ndarray) -> np.ndarray:
    """Met chaque vecteur à la longueur 1 : le produit scalaire devient la similarité cosinus."""
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = RRF_K) -> list[int]:
    """Fusionne plusieurs classements : chaque passage reçoit la somme de 1 / (k + rang)."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, index in enumerate(ranking, start=1):
            scores[index] = scores.get(index, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)


class Retriever:
    def __init__(self, chunks: list[Chunk], embeddings: np.ndarray | None = None,
                 embed_model: str | None = None, embedder: Embedder | None = None):
        if not chunks:
            raise ValueError("Aucun passage à indexer : le dossier est-il vide ?")
        self.chunks = chunks
        # strip_accents : « écrire » et « ecrire » correspondent ; bigrammes pour les expressions
        self.vectorizer = TfidfVectorizer(
            strip_accents="unicode", lowercase=True, ngram_range=(1, 2), sublinear_tf=True
        )
        self.matrix = self.vectorizer.fit_transform(c.search_text for c in chunks)
        self.embeddings = normalize(embeddings) if embeddings is not None else None
        self.embed_model = embed_model
        self._embedder = embedder

    @classmethod
    def build(cls, chunks: list[Chunk], embed_model: str | None = DEFAULT_EMBED_MODEL,
              embedder: Embedder | None = None) -> "Retriever":
        """Crée l'index. Sans `embed_model`, seule la recherche TF-IDF sera possible."""
        if embed_model is None:
            return cls(chunks)
        embedder = embedder or ollama_embedder(embed_model)
        return cls(chunks, embedder([c.search_text for c in chunks]), embed_model, embedder)

    @property
    def has_embeddings(self) -> bool:
        return self.embeddings is not None

    # --- les deux mesures de similarité ---

    def _scores_tfidf(self, query: str) -> np.ndarray:
        return cosine_similarity(self.vectorizer.transform([query]), self.matrix)[0]

    def _scores_embeddings(self, query: str) -> np.ndarray:
        if self._embedder is None:
            self._embedder = ollama_embedder(self.embed_model)
        return self.embeddings @ normalize(self._embedder([query]))[0]

    def search(self, query: str, k: int = 5, mode: str = "hybrid") -> list[tuple[Chunk, float]]:
        """Retourne les `k` passages les plus proches de la question, avec leur score.

        Le score dépend du mode : similarité cosinus, ou score RRF en mode hybride.
        Sans embeddings dans l'index, les modes « hybrid » et « embeddings » utilisent TF-IDF.
        """
        if mode not in MODES:
            raise ValueError(f"Mode inconnu : {mode} (choix : {', '.join(MODES)})")
        if mode == "tfidf" or not self.has_embeddings:
            scores = self._scores_tfidf(query)
            best = [int(i) for i in scores.argsort()[::-1][:k] if scores[i] > 0]  # aucun mot commun : exclu
            return [(self.chunks[i], float(scores[i])) for i in best]
        if mode == "embeddings":
            scores = self._scores_embeddings(query)
            return [(self.chunks[int(i)], float(scores[i])) for i in scores.argsort()[::-1][:k]]
        tfidf = self._scores_tfidf(query)
        rankings = [
            [int(i) for i in tfidf.argsort()[::-1] if tfidf[i] > 0],
            [int(i) for i in self._scores_embeddings(query).argsort()[::-1]],
        ]
        fused = reciprocal_rank_fusion(rankings)[:k]
        rrf = {i: sum(1.0 / (RRF_K + r.index(i) + 1) for r in rankings if i in r) for i in fused}
        return [(self.chunks[i], rrf[i]) for i in fused]

    # --- persistance : passages en JSON, vecteurs en .npy ; TF-IDF se recalcule en < 1 s ---

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {"embed_model": self.embed_model, "chunks": [c.to_dict() for c in self.chunks]}
        path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        if self.has_embeddings:
            np.save(path.with_suffix(".npy"), self.embeddings)

    @classmethod
    def load(cls, path: Path, embedder: Embedder | None = None) -> "Retriever":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Index introuvable ({path}). Lance d'abord : docqa index <dossier>")
        data = json.loads(path.read_text(encoding="utf-8"))
        chunks = [Chunk(**item) for item in data["chunks"]]
        vectors_path = path.with_suffix(".npy")
        if data.get("embed_model") and vectors_path.exists():
            return cls(chunks, np.load(vectors_path), data["embed_model"], embedder)
        return cls(chunks)

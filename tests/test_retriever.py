from pathlib import Path

import numpy as np
import pytest

from docqa.chunker import Chunk, chunk_pages
from docqa.loader import load_folder
from docqa.retriever import Retriever, reciprocal_rank_fusion

EXAMPLES = Path(__file__).parent.parent / "examples" / "docs"


def build():
    return Retriever(chunk_pages(load_folder(EXAMPLES), size=300, overlap=50))


def test_loads_all_example_files():
    sources = {p.source for p in load_folder(EXAMPLES)}
    assert {"structures-de-donnees.md", "git-aide-memoire.txt", "graphes.md"} <= sources


def test_finds_the_relevant_passage():
    chunk, _ = build().search("Comment gérer les collisions dans une table de hachage ?")[0]
    assert "collision" in chunk.text.lower()


def test_matches_without_accents():
    chunk, _ = build().search("conflit de fusion git merge")[0]
    assert chunk.source == "git-aide-memoire.txt"


def test_unrelated_query_returns_nothing():
    assert build().search("xyzzyqwerty") == []


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        build().search("tas", mode="magie")


def test_save_and_load_roundtrip(tmp_path):
    retriever = build()
    path = tmp_path / "index.json"
    retriever.save(path)
    loaded = Retriever.load(path)
    assert loaded.chunks == retriever.chunks
    assert not loaded.has_embeddings


# --- embeddings et recherche hybride, avec un faux modèle d'embeddings ---

CHUNKS = [
    Chunk(0, "a.md", None, "la voiture roule vite"),
    Chunk(1, "b.md", None, "le chat dort sur le canapé"),
    Chunk(2, "c.md", None, "recette de la tarte aux pommes"),
]
# chaque passage a un « sens » : un axe du vecteur
VECTORS = {"voiture": [1, 0, 0], "chat": [0, 1, 0], "tarte": [0, 0, 1], "automobile": [1, 0, 0]}


def fake_embedder(texts):
    def vector(text):
        return next((v for word, v in VECTORS.items() if word in text), [1, 1, 1])
    return np.array([vector(t) for t in texts], dtype=np.float32)


def test_embeddings_find_synonyms_that_tfidf_misses():
    retriever = Retriever.build(CHUNKS, embed_model="faux", embedder=fake_embedder)
    assert retriever.search("automobile", mode="tfidf") == []  # aucun mot commun
    chunk, _ = retriever.search("automobile", k=1, mode="embeddings")[0]
    assert chunk.source == "a.md"


def test_hybrid_returns_k_results():
    retriever = Retriever.build(CHUNKS, embed_model="faux", embedder=fake_embedder)
    results = retriever.search("chat", k=2, mode="hybrid")
    assert [c.source for c, _ in results][0] == "b.md"
    assert len(results) == 2


def test_reciprocal_rank_fusion_rewards_agreement():
    # le passage 1 est 2e dans les deux classements : il dépasse ceux qui ne sont 1ers que dans un seul
    assert reciprocal_rank_fusion([[0, 1], [2, 1]]) == [1, 0, 2]


def test_embeddings_are_saved_and_reloaded(tmp_path):
    retriever = Retriever.build(CHUNKS, embed_model="faux", embedder=fake_embedder)
    path = tmp_path / "index.json"
    retriever.save(path)
    loaded = Retriever.load(path, embedder=fake_embedder)
    assert loaded.has_embeddings and loaded.embed_model == "faux"
    assert np.allclose(loaded.embeddings, retriever.embeddings)

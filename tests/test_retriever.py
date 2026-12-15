from pathlib import Path

from docqa.chunker import chunk_pages
from docqa.loader import load_folder
from docqa.retriever import Retriever

EXAMPLES = Path(__file__).parent.parent / "examples" / "docs"


def build():
    return Retriever(chunk_pages(load_folder(EXAMPLES), size=300, overlap=50))


def test_loads_markdown_and_text_files():
    sources = {p.source for p in load_folder(EXAMPLES)}
    assert sources == {"structures-de-donnees.md", "git-aide-memoire.txt"}


def test_finds_the_relevant_passage():
    chunk, _ = build().search("Comment gérer les collisions dans une table de hachage ?")[0]
    assert "collision" in chunk.text.lower()


def test_matches_without_accents():
    chunk, _ = build().search("conflit de fusion git merge")[0]
    assert chunk.source == "git-aide-memoire.txt"


def test_unrelated_query_returns_nothing():
    assert build().search("xyzzyqwerty") == []


def test_save_and_load_roundtrip(tmp_path):
    retriever = build()
    path = tmp_path / "index.json"
    retriever.save(path)
    loaded = Retriever.load(path)
    assert loaded.chunks == retriever.chunks

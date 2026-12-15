import pytest

from docqa.chunker import chunk_pages, split_text
from docqa.loader import Page


def test_short_text_gives_one_chunk():
    assert split_text("bonjour le monde", size=100, overlap=10) == ["bonjour le monde"]


def test_chunks_respect_size_and_keep_every_word():
    text = " ".join(f"mot{i}" for i in range(500))
    pieces = split_text(text, size=200, overlap=40)
    assert len(pieces) > 1
    assert all(len(p) <= 200 for p in pieces)
    words = set(" ".join(pieces).split())
    assert words == set(text.split())


def test_consecutive_chunks_overlap():
    text = " ".join(f"mot{i}" for i in range(300))
    first, second = split_text(text, size=200, overlap=40)[:2]
    assert first.split()[-1] in second.split()


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        split_text("abc", size=10, overlap=10)


def test_chunk_label_includes_page_for_pdf():
    chunks = chunk_pages([Page("cours.pdf", 3, "texte"), Page("notes.md", None, "texte")])
    assert chunks[0].label == "cours.pdf, p. 3"
    assert chunks[1].label == "notes.md"
    assert [c.id for c in chunks] == [0, 1]


def test_markdown_is_split_by_headings():
    page = Page("notes.md", None, "# Cours\n\n## Tas\nUn tas est un arbre.\n\n## Piles\nUne pile est LIFO.")
    chunks = chunk_pages([page])
    assert [(c.section, c.text) for c in chunks] == [("Tas", "Un tas est un arbre."), ("Piles", "Une pile est LIFO.")]
    assert chunks[0].label == "notes.md › Tas"
    assert chunks[0].search_text == "Tas. Un tas est un arbre."


def test_text_files_are_not_split_by_headings():
    chunks = chunk_pages([Page("notes.txt", None, "# pas un titre\ntexte")])
    assert chunks[0].section is None

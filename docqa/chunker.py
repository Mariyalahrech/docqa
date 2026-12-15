"""Découpage des pages en passages courts qui se chevauchent.

Pour le Markdown, on découpe d'abord selon les titres (#, ##...) : chaque passage reste dans
une seule section et retient son titre, ce qui permet de citer « fichier.md › Section ».
"""

from __future__ import annotations

import re

from dataclasses import asdict, dataclass

from .loader import Page


@dataclass(frozen=True)
class Chunk:
    id: int
    source: str
    page: int | None
    text: str
    section: str | None = None

    @property
    def label(self) -> str:
        """Référence lisible : « cours3.pdf, p. 12 » ou « notes.md › Tables de hachage »."""
        label = f"{self.source}, p. {self.page}" if self.page else self.source
        return f"{label} › {self.section}" if self.section else label

    @property
    def search_text(self) -> str:
        """Texte indexé pour la recherche : le titre de section ajoute du contexte au passage."""
        return f"{self.section}. {self.text}" if self.section else self.text

    def to_dict(self) -> dict:
        return asdict(self)


def split_text(text: str, size: int = 800, overlap: int = 150) -> list[str]:
    """Coupe un texte en morceaux d'environ `size` caractères, sans couper les mots.

    Deux morceaux consécutifs partagent environ `overlap` caractères, pour ne pas
    perdre une idée qui tombe à la frontière.
    """
    if overlap >= size:
        raise ValueError("overlap doit être plus petit que size")
    words = text.split()
    pieces: list[str] = []
    start = 0
    while start < len(words):
        length, end = 0, start
        while end < len(words) and (length == 0 or length + len(words[end]) + 1 <= size):
            length += len(words[end]) + 1
            end += 1
        pieces.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        # recule d'environ `overlap` caractères pour le prochain morceau
        back, kept = end, 0
        while back > start + 1 and kept < overlap:
            back -= 1
            kept += len(words[back]) + 1
        start = back
    return pieces


HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*#*\s*$", re.MULTILINE)


def split_sections(text: str) -> list[tuple[str | None, str]]:
    """Coupe un texte Markdown en (titre, contenu). Le texte avant le premier titre n'a pas de titre."""
    sections: list[tuple[str | None, str]] = []
    title, start = None, 0
    for match in HEADING.finditer(text):
        sections.append((title, text[start:match.start()]))
        title, start = match.group(1), match.end()
    sections.append((title, text[start:]))
    return [(t, body.strip()) for t, body in sections if body.strip()]


def chunk_pages(pages: list[Page], size: int = 800, overlap: int = 150) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page in pages:
        is_markdown = page.source.lower().endswith((".md", ".markdown"))
        sections = split_sections(page.text) if is_markdown else [(None, page.text)]
        for section, body in sections:
            for piece in split_text(body, size, overlap):
                chunks.append(Chunk(len(chunks), page.source, page.page, piece, section))
    return chunks

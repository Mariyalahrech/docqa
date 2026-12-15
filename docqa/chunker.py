"""Découpage des pages en passages courts qui se chevauchent."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from .loader import Page


@dataclass(frozen=True)
class Chunk:
    id: int
    source: str
    page: int | None
    text: str

    @property
    def label(self) -> str:
        """Référence lisible, par exemple « cours3.pdf, p. 12 »."""
        return f"{self.source}, p. {self.page}" if self.page else self.source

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


def chunk_pages(pages: list[Page], size: int = 800, overlap: int = 150) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page in pages:
        for piece in split_text(page.text, size, overlap):
            chunks.append(Chunk(len(chunks), page.source, page.page, piece))
    return chunks

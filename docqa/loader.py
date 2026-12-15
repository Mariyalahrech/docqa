"""Lecture des documents (PDF, Markdown, texte) en pages de texte brut."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".pdf", ".md", ".markdown", ".txt"}


@dataclass(frozen=True)
class Page:
    """Une page de texte et son emplacement dans le document d'origine."""

    source: str  # chemin relatif du fichier
    page: int | None  # numéro de page (PDF seulement), à partir de 1
    text: str


def load_file(path: Path, root: Path | None = None) -> list[Page]:
    """Lit un fichier et retourne ses pages. Un fichier texte compte pour une page."""
    source = str(path.relative_to(root)) if root else path.name
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(path)
        return [
            Page(source, number, text)
            for number, pdf_page in enumerate(reader.pages, start=1)
            if (text := (pdf_page.extract_text() or "").strip())
        ]
    if suffix in SUPPORTED_EXTENSIONS:
        text = path.read_text(encoding="utf-8", errors="replace").strip()
        return [Page(source, None, text)] if text else []
    raise ValueError(f"Format non supporté : {path.suffix}")


def load_folder(folder: Path) -> list[Page]:
    """Lit récursivement tous les fichiers supportés d'un dossier (ou un seul fichier)."""
    folder = Path(folder)
    if folder.is_file():
        return load_file(folder)
    pages: list[Page] = []
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            pages.extend(load_file(path, root=folder))
    return pages

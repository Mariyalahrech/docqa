"""Génération de la réponse avec Claude, en citant les passages utilisés."""

from __future__ import annotations

from dataclasses import dataclass, field

import anthropic

from .chunker import Chunk

MODEL = "claude-opus-5-5"

SYSTEM_PROMPT = """Tu es un assistant qui répond aux questions à partir des documents fournis.
Réponds uniquement avec l'information contenue dans les résultats de recherche.
Si les documents ne contiennent pas la réponse, dis-le clairement au lieu d'inventer.
Réponds dans la langue de la question, de façon claire et concise."""


@dataclass
class Answer:
    text: str  # réponse avec des marqueurs [1], [2]...
    sources: list[str] = field(default_factory=list)  # sources[i] correspond à [i+1]
    refused: bool = False


def build_search_results(chunks: list[Chunk]) -> list[dict]:
    """Transforme les passages en blocs `search_result`, que Claude sait citer."""
    return [
        {
            "type": "search_result",
            "source": chunk.label,
            "title": chunk.label,
            "content": [{"type": "text", "text": chunk.text}],
            "citations": {"enabled": True},
        }
        for chunk in chunks
    ]


def format_answer(content_blocks) -> Answer:
    """Assemble le texte de Claude et numérote les sources citées."""
    sources: list[str] = []
    parts: list[str] = []
    for block in content_blocks:
        if block.type != "text":
            continue
        parts.append(block.text)
        markers = []
        for citation in getattr(block, "citations", None) or []:
            label = getattr(citation, "source", None) or getattr(citation, "title", "?")
            if label not in sources:
                sources.append(label)
            marker = f"[{sources.index(label) + 1}]"
            if marker not in markers:
                markers.append(marker)
        parts.append("".join(markers))
    return Answer("".join(parts).strip(), sources)


def ask(question: str, chunks: list[Chunk], client: anthropic.Anthropic | None = None) -> Answer:
    if not chunks:
        return Answer("Je n'ai trouvé aucun passage pertinent dans tes documents.")
    client = client or anthropic.Anthropic()
    response = client.beta.messages.create(
        model=MODEL,
        max_tokens=16000,
        system=SYSTEM_PROMPT,
        output_config={"effort": "low"},  # questions-réponses : rapide et économique
        # si un filtre de sécurité refuse la requête, l'API réessaie sur un autre modèle
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        messages=[
            {
                "role": "user",
                "content": [*build_search_results(chunks), {"type": "text", "text": question}],
            }
        ],
    )
    if response.stop_reason == "refusal":
        return Answer("La requête a été refusée par le modèle.", refused=True)
    return format_answer(response.content)

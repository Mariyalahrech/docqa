"""Génération de la réponse, en citant les passages utilisés.

Deux moteurs au choix :
- « ollama » : un modèle local, gratuit, qui tourne sur ton ordinateur ;
- « claude » : l'API Anthropic (payante), avec citations natives.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import re

import anthropic
import ollama

from .chunker import Chunk

CLAUDE_MODEL = "claude-opus-5-5"
OLLAMA_MODEL = "llama3.2"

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


NO_PASSAGE = "Je n'ai trouvé aucun passage pertinent dans tes documents."


def ask(question: str, chunks: list[Chunk], llm: str = "ollama", model: str | None = None,
        client=None) -> Answer:
    """Répond à la question avec le moteur choisi (« ollama » ou « claude »)."""
    if not chunks:
        return Answer(NO_PASSAGE)
    if llm == "ollama":
        return ask_ollama(question, chunks, model or OLLAMA_MODEL, client)
    if llm == "claude":
        return ask_claude(question, chunks, model or CLAUDE_MODEL, client)
    raise ValueError(f"Moteur inconnu : {llm} (choix : ollama, claude)")


# --- Moteur local : Ollama --------------------------------------------------

OLLAMA_INSTRUCTIONS = """Règle obligatoire : termine chaque phrase par le numéro du passage qui la justifie,
entre crochets, par exemple [1] ou [2][3]. Utilise seulement les numéros des passages fournis.
Exemple de réponse : « Le tri fusion coûte O(n log n) [2]. Il demande de la mémoire en plus [2]. »"""


def build_numbered_context(chunks: list[Chunk]) -> str:
    """Présente les passages numérotés : [1] (source) texte..."""
    return "\n\n".join(f"[{i}] ({c.label})\n{c.text}" for i, c in enumerate(chunks, start=1))


def renumber_citations(text: str, chunks: list[Chunk]) -> Answer:
    """Garde seulement les sources vraiment citées et les renumérote dans l'ordre d'apparition.

    Un même fichier cité par deux passages ne reçoit qu'un numéro. Les numéros
    inventés par le modèle (hors de la liste) sont retirés.
    """
    sources: list[str] = []

    def replace(match: re.Match) -> str:
        index = int(match.group(1))
        if not 1 <= index <= len(chunks):
            return ""
        label = chunks[index - 1].label
        if label not in sources:
            sources.append(label)
        return f"[{sources.index(label) + 1}]"

    new_text = re.sub(r"\[(\d+)\]", replace, text)
    new_text = re.sub(r"(\[\d+\])(\1)+", r"\1", new_text)  # [1][1] -> [1]
    return Answer(new_text.strip(), sources)


def ask_ollama(question: str, chunks: list[Chunk], model: str, client=None) -> Answer:
    client = client or ollama.Client()
    response = client.chat(
        model=model,
        messages=[
            {"role": "system", "content": f"{SYSTEM_PROMPT}\n{OLLAMA_INSTRUCTIONS}"},
            {"role": "user", "content": f"Passages :\n\n{build_numbered_context(chunks)}\n\n"
                                        f"Question : {question}\n\n"
                                        "Réponds en citant les numéros des passages entre crochets."},
        ],
        options={"temperature": 0},  # réponses stables et collées aux passages
    )
    return renumber_citations(response.message.content, chunks)


# --- Moteur API : Claude ----------------------------------------------------

def ask_claude(question: str, chunks: list[Chunk], model: str, client=None) -> Answer:
    client = client or anthropic.Anthropic()
    try:
        response = _create_claude_message(client, question, chunks, model)
    except TypeError as error:  # le SDK n'a trouvé aucune clé ni connexion
        if "authentication" not in str(error):
            raise
        raise ValueError("clé d'API absente : définis la variable ANTHROPIC_API_KEY") from None
    if response.stop_reason == "refusal":
        return Answer("La requête a été refusée par le modèle.", refused=True)
    return format_answer(response.content)


def _create_claude_message(client, question: str, chunks: list[Chunk], model: str):
    return client.beta.messages.create(
        model=model,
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

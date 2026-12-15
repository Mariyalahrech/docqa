"""Génération de la réponse, en citant les passages utilisés.

Deux moteurs au choix :
- « ollama » : un modèle local, gratuit, qui tourne sur ton ordinateur ;
- « claude » : l'API Anthropic (payante), avec citations natives.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import re
import unicodedata
from collections.abc import Iterator

import anthropic
import ollama

from .chunker import Chunk

CLAUDE_MODEL = "claude-opus-5-5"
OLLAMA_MODEL = "llama3.2"

SYSTEM_PROMPT = """Tu es un assistant qui répond aux questions à partir des documents fournis.
Réponds uniquement avec l'information contenue dans les résultats de recherche.
Si les documents ne contiennent pas la réponse, dis-le clairement au lieu d'inventer.
Réponds dans la langue de la question, de façon claire et concise."""


STOPWORDS = set("""
les des une dans est pour par sur que qui avec son ses aux pas plus elle cette comme mais être
peut sont ont fait faut quel quelle entre leur leurs tout tous très aussi donc alors ainsi cela ceci
ils elles nous vous chaque même autre autres sans sous vers lors dont où the and for with that this
""".split())


def stems(text: str) -> set[str]:
    """Mots porteurs de sens, sans accents et réduits à leurs 5 premières lettres
    (« insertion » et « insérer » donnent tous deux « inser »)."""
    plain = unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()
    return {w[:5] for w in re.findall(r"[a-z0-9]+", plain) if len(w) > 2 and w not in STOPWORDS}


LOW_SUPPORT = 0.4  # sous ce seuil, on avertit (calibré à la main sur des questions avec et sans réponse)


def support_score(answer_text: str, passages: list[Chunk]) -> float:
    """Part des mots de la réponse qu'on retrouve dans les passages (0 à 1).

    Un score bas signale une réponse qui s'appuie peu sur les documents : le modèle a
    probablement complété avec ses propres connaissances, ou inventé.
    """
    answer_stems = stems(re.sub(r"\[\d+\]", " ", answer_text))
    if not answer_stems:
        return 1.0
    passage_stems = set().union(*(stems(c.text) for c in passages)) if passages else set()
    return len(answer_stems & passage_stems) / len(answer_stems)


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


def stream_answer(question: str, chunks: list[Chunk], llm: str = "ollama",
                  model: str | None = None, client=None) -> Iterator[str | Answer]:
    """Produit la réponse morceau par morceau (str), puis l'Answer finale avec ses sources.

    L'interface web affiche les morceaux au fur et à mesure ; les citations ne sont
    numérotées qu'à la fin, quand le texte complet est connu.
    """
    if not chunks:
        yield Answer(NO_PASSAGE)
    elif llm == "ollama":
        yield from stream_ollama(question, chunks, model or OLLAMA_MODEL, client)
    elif llm == "claude":
        yield from stream_claude(question, chunks, model or CLAUDE_MODEL, client)
    else:
        raise ValueError(f"Moteur inconnu : {llm} (choix : ollama, claude)")


def ask(question: str, chunks: list[Chunk], llm: str = "ollama", model: str | None = None,
        client=None) -> Answer:
    """Répond à la question avec le moteur choisi (« ollama » ou « claude »)."""
    *_, answer = stream_answer(question, chunks, llm, model, client)
    return answer


# --- Reformulation des questions de suivi -----------------------------------

# Consigne courte et sans exemples, choisie en la mesurant avec eval/suivis.jsonl :
# - avec des exemples (« few-shot »), llama3.2 mélangeait les sujets quand on en change;
# - présentée comme une « conversation », il recopiait souvent la question sans la réécrire.
REWRITE_PROMPT = """Question précédente : {previous}
Question de suivi : {question}
Réécris la question de suivi pour qu'elle se comprenne sans la question précédente, \
en remplaçant les pronoms (son, sa, il, ça) par le sujet dont on parle. \
Si elle change de sujet, recopie-la. Réponds uniquement par la question réécrite."""


def rewrite_question(question: str, history: list[str], llm: str = "ollama",
                     model: str | None = None, client=None) -> str:
    """Rend une question de suivi autonome grâce aux questions précédentes.

    Exemple : après « c'est quoi le tri rapide ? », « et sa complexité ? » devient
    « Quelle est la complexité du tri rapide ? ». Sans historique, rien n'est envoyé au modèle.
    On ne donne que les questions, pas les réponses : avec les réponses, le petit modèle
    recopiait des morceaux de réponse dans la question réécrite.
    """
    if not history:
        return question
    previous = " / ".join(history[-3:])  # les 3 dernières questions suffisent
    prompt = REWRITE_PROMPT.format(previous=previous, question=question)
    if llm == "ollama":
        client = client or ollama.Client()
        response = client.chat(model=model or OLLAMA_MODEL, messages=[{"role": "user", "content": prompt}],
                               options={"temperature": 0})
        text = response.message.content
    elif llm == "claude":
        client = client or anthropic.Anthropic()
        response = client.beta.messages.create(
            model=model or CLAUDE_MODEL, max_tokens=1000, output_config={"effort": "low"},
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            messages=[{"role": "user", "content": prompt}],
        )
        text = "".join(b.text for b in response.content if b.type == "text")
    else:
        raise ValueError(f"Moteur inconnu : {llm} (choix : ollama, claude)")
    text = re.sub(r"^\s*Réécriture\s*:", "", text.strip())
    candidates = [line.strip().strip('"«» ').strip() for line in text.splitlines() if line.strip()]
    return candidates[0] if candidates else question  # par prudence : la question d'origine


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


def stream_ollama(question: str, chunks: list[Chunk], model: str, client=None) -> Iterator[str | Answer]:
    client = client or ollama.Client()
    stream = client.chat(
        model=model,
        messages=[
            {"role": "system", "content": f"{SYSTEM_PROMPT}\n{OLLAMA_INSTRUCTIONS}"},
            {"role": "user", "content": f"Passages :\n\n{build_numbered_context(chunks)}\n\n"
                                        f"Question : {question}\n\n"
                                        "Réponds en citant les numéros des passages entre crochets."},
        ],
        options={"temperature": 0},  # réponses stables et collées aux passages
        stream=True,
    )
    pieces = []
    for part in stream:
        pieces.append(part.message.content)
        yield part.message.content
    yield renumber_citations("".join(pieces), chunks)


# --- Moteur API : Claude ----------------------------------------------------

def stream_claude(question: str, chunks: list[Chunk], model: str, client=None) -> Iterator[str | Answer]:
    client = client or anthropic.Anthropic()
    try:
        stream = client.beta.messages.stream(**_claude_request(question, chunks, model))
    except TypeError as error:  # le SDK n'a trouvé aucune clé ni connexion
        if "authentication" not in str(error):
            raise
        raise ValueError("clé d'API absente : définis la variable ANTHROPIC_API_KEY") from None
    with stream as events:
        yield from events.text_stream
        response = events.get_final_message()
    if response.stop_reason == "refusal":
        yield Answer("La requête a été refusée par le modèle.", refused=True)
    else:
        yield format_answer(response.content)


def _claude_request(question: str, chunks: list[Chunk], model: str) -> dict:
    return dict(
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

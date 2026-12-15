"""Interface web de docqa (Streamlit). Lancer avec : docqa-web"""

from __future__ import annotations

import re
import tempfile
from pathlib import Path

import ollama
import streamlit as st

from docqa.answer import LOW_SUPPORT, Answer, rewrite_question, stream_answer, support_score
from docqa.chunker import Chunk, chunk_pages
from docqa.loader import SUPPORTED_EXTENSIONS, load_folder
from docqa.retriever import DEFAULT_EMBED_MODEL, MODES, Retriever

EXAMPLES = Path(__file__).resolve().parent.parent / "examples" / "docs"
MODE_LABELS = {"hybrid": "Hybride (mots + sens)", "tfidf": "TF-IDF (mots)", "embeddings": "Embeddings (sens)"}
ENGINE_LABELS = {"ollama": "Ollama (local)", "claude": "Claude (API)"}


@st.cache_resource(show_spinner="Indexation des documents...")
def build_index(files: tuple[tuple[str, bytes], ...], use_embeddings: bool) -> Retriever:
    """Indexe les fichiers. Le cache évite de tout recalculer à chaque question."""
    with tempfile.TemporaryDirectory() as folder:
        for name, data in files:
            (Path(folder) / Path(name).name).write_bytes(data)
        chunks = chunk_pages(load_folder(Path(folder)))
    return Retriever.build(chunks, DEFAULT_EMBED_MODEL if use_embeddings else None)


def example_files() -> tuple[tuple[str, bytes], ...]:
    return tuple((p.name, p.read_bytes()) for p in sorted(EXAMPLES.iterdir()) if p.is_file())


STOPWORDS = {"les", "des", "une", "dans", "est", "pour", "par", "sur", "que", "qui", "avec", "son", "ses",
             "aux", "pas", "plus", "elle", "cette", "comme", "mais", "être", "faut", "quelle", "quel"}


def words(text: str) -> set[str]:
    return {w for w in re.findall(r"\w+", text.lower()) if len(w) > 2 and w not in STOPWORDS}


HEADING = re.compile(
    r"^[A-ZÉÈ][^.]{0,60}? (?=(?:Un|Une|Le|La|Les|L'|Dans|Il|Elle|On|Chaque|Ce|Cette|SELECT)\b)"
)


def strip_heading(sentence: str) -> str:
    """Retire un titre de section collé au début (« Tas binaires Un tas... » -> « Un tas... »)."""
    return HEADING.sub("", sentence, count=1)


def best_sentence(passages: list[Chunk], answer_text: str) -> str:
    """La phrase des passages qui partage le plus de mots avec la question et la réponse."""
    sentences = [
        strip_heading(sentence.strip())
        for chunk in passages
        for sentence in re.split(r"(?<=[.!?])\s+|#+ ", chunk.text)
        if len(sentence.strip()) > 20
    ]
    target = words(answer_text)
    return max(sentences, key=lambda sentence: len(words(sentence) & target), default="")


def show_sources(answer: Answer, passages: list[Chunk], question: str) -> None:
    """Une carte par source citée : numéro, fichier et section (ou page), et la phrase la plus utile.

    Avant les cartes, un avertissement si la réponse s'appuie peu sur les documents.
    """
    if not answer.sources:
        st.caption(":material/info: Aucune source citée : cette réponse ne vient pas de tes documents.")
        return
    score = support_score(answer.text, passages)
    if score < LOW_SUPPORT:
        st.warning(f"Cette réponse s'appuie peu sur tes documents ({score:.0%} de ses mots s'y "
                   "retrouvent). Le modèle a peut-être complété ou inventé : vérifie les sources.",
                   icon=":material/warning:")
    columns = st.columns(min(len(answer.sources), 3))
    for number, label in enumerate(answer.sources, start=1):
        excerpt = best_sentence([c for c in passages if c.label == label], f"{question} {answer.text}")
        with columns[(number - 1) % len(columns)].container(border=True):
            source, _, section = label.partition(" › ")
            st.markdown(f"**[{number}]** {source}")
            if section:
                st.caption(f":material/bookmark: {section}")
            st.caption(f"« {excerpt} »")


def show_message(message: dict) -> None:
    with st.chat_message(message["role"]):
        st.markdown(message["text"])
        if message["role"] == "assistant":
            if message["standalone"] != message["question"]:
                st.caption(f":material/manage_search: Question comprise comme : « {message['standalone']} »")
            show_sources(message["answer"], message["passages"], message["standalone"])


st.set_page_config(page_title="docqa", page_icon=":material/menu_book:", layout="centered")

# --- barre latérale : documents et réglages ---
with st.sidebar:
    st.title(":material/menu_book: docqa")
    st.caption("Pose des questions à tes documents. Chaque réponse cite ses sources.")
    uploads = st.file_uploader(
        "Tes documents (PDF, Markdown, texte)",
        type=[e.lstrip(".") for e in SUPPORTED_EXTENSIONS], accept_multiple_files=True,
    )
    llm = st.segmented_control("Moteur de réponse", list(ENGINE_LABELS),
                               format_func=ENGINE_LABELS.get, default="ollama") or "ollama"
    with st.expander("Réglages avancés"):
        use_embeddings = st.toggle("Recherche par le sens (embeddings)", value=True,
                                   help=f"Nécessite le modèle Ollama « {DEFAULT_EMBED_MODEL} ».")
        mode = st.selectbox("Méthode de recherche", MODES, format_func=MODE_LABELS.get,
                            disabled=not use_embeddings)
        k = st.slider("Passages envoyés au modèle", 1, 10, 5)
    if st.button("Nouvelle conversation", icon=":material/refresh:", width="stretch"):
        st.session_state.messages = []

files = tuple((f.name, f.getvalue()) for f in uploads) if uploads else example_files()
try:
    retriever = build_index(files, use_embeddings)
except ConnectionError:
    st.error("Ollama ne répond pas. Lance Ollama, ou désactive la recherche par le sens "
             "dans les réglages avancés.", icon=":material/error:")
    st.stop()
except ollama.ResponseError as error:
    st.error(f"Ollama : {error.error}. Télécharge le modèle avec `ollama pull {DEFAULT_EMBED_MODEL}`, "
             "ou désactive la recherche par le sens.", icon=":material/error:")
    st.stop()

with st.sidebar:
    origin = "" if uploads else " d'exemple"
    st.caption(f":material/check_circle: {len(files)} fichier(s){origin}, "
               f"{len(retriever.chunks)} passages indexés.")

# --- conversation ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# emplacement fixe (toujours le 1er élément) : évite que Streamlit affiche brièvement
# d'anciens éléments décalés pendant qu'une réponse s'écrit
intro = st.empty()
if not st.session_state.messages:
    with intro.container():
        st.markdown("### Que veux-tu savoir ?")
        st.caption("Les réponses viennent uniquement de tes documents. Ajoute tes fichiers dans la barre "
                   "latérale, sinon les notes de cours d'exemple sont utilisées.")

for message in st.session_state.messages:
    show_message(message)

if question := st.chat_input("Pose ta question..."):
    intro.empty()
    user_message = {"role": "user", "text": question}
    st.session_state.messages.append(user_message)
    show_message(user_message)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        placeholder.caption(":material/search: Recherche dans tes documents...")
        text, answer = "", None
        try:
            # question de suivi (« et sa complexité ? ») -> question autonome, grâce à l'historique
            history = [m["text"] for m in st.session_state.messages[:-1] if m["role"] == "user"]
            standalone = rewrite_question(question, history, llm=llm)
            passages = [c for c, _ in retriever.search(standalone, k, mode if use_embeddings else "tfidf")]
            for part in stream_answer(standalone, passages, llm=llm):
                if isinstance(part, Answer):
                    answer = part
                else:  # un morceau de texte : on l'affiche tout de suite
                    text += part
                    placeholder.markdown(text + " ▌")
        except ConnectionError:
            placeholder.error("Ollama ne répond pas. Est-il lancé ?", icon=":material/error:")
            st.stop()
        except ollama.ResponseError as error:
            placeholder.error(f"Ollama : {error.error}. Télécharge le modèle avec `ollama pull llama3.2`.",
                              icon=":material/error:")
            st.stop()
        except Exception as error:  # message lisible plutôt qu'une trace dans la page
            placeholder.error(f"Le moteur de réponse a échoué : {error}", icon=":material/error:")
            st.stop()
        # texte final : citations vérifiées et renumérotées
        placeholder.markdown(answer.text)
        if standalone != question:
            st.caption(f":material/manage_search: Question comprise comme : « {standalone} »")
        show_sources(answer, passages, standalone)
    st.session_state.messages.append(
        {"role": "assistant", "text": answer.text, "answer": answer, "passages": passages,
         "question": question, "standalone": standalone}
    )

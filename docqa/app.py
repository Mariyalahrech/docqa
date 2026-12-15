"""Interface web de docqa (Streamlit). Lancer avec : docqa-web"""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

import ollama
import streamlit as st

from docqa.answer import ask
from docqa.chunker import chunk_pages
from docqa.loader import SUPPORTED_EXTENSIONS, load_folder
from docqa.retriever import DEFAULT_EMBED_MODEL, MODES, Retriever

EXAMPLES = Path(__file__).resolve().parent.parent / "examples" / "docs"
MODE_LABELS = {"hybrid": "Hybride (mots + sens)", "tfidf": "TF-IDF (mots)", "embeddings": "Embeddings (sens)"}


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


st.set_page_config(page_title="docqa", page_icon="📚", layout="wide")
st.title("📚 docqa")
st.caption("Pose des questions à tes documents. Chaque réponse cite ses sources.")

with st.sidebar:
    st.header("Documents")
    uploads = st.file_uploader(
        "PDF, Markdown ou texte", type=[e.lstrip(".") for e in SUPPORTED_EXTENSIONS],
        accept_multiple_files=True,
    )
    st.header("Réglages")
    llm = st.radio("Moteur de réponse", ["ollama", "claude"],
                   format_func=lambda x: {"ollama": "Ollama (local, gratuit)", "claude": "Claude (API)"}[x])
    use_embeddings = st.toggle("Recherche par le sens (embeddings Ollama)", value=True)
    mode = st.selectbox("Recherche", MODES, format_func=MODE_LABELS.get,
                        disabled=not use_embeddings)
    k = st.slider("Passages envoyés au modèle", 1, 10, 5)

files = tuple((f.name, f.getvalue()) for f in uploads) if uploads else example_files()
if not uploads:
    st.info("Aucun fichier ajouté : les notes de cours d'exemple sont utilisées.")

try:
    retriever = build_index(files, use_embeddings)
except ConnectionError:
    st.error("Ollama ne répond pas. Lance Ollama, ou désactive la recherche par le sens.")
    st.stop()
except ollama.ResponseError as error:
    st.error(f"Ollama : {error.error}. Télécharge le modèle avec : `ollama pull {DEFAULT_EMBED_MODEL}`, "
             "ou désactive la recherche par le sens.")
    st.stop()

st.write(f"**{len(files)} fichier(s)**, {len(retriever.chunks)} passages indexés.")
question = st.text_input("Ta question", placeholder="Ex. : Quelle est la complexité du tri fusion ?")

if question:
    results = retriever.search(question, k, mode if use_embeddings else "tfidf")
    with st.spinner("Rédaction de la réponse..."):
        try:
            answer = ask(question, [c for c, _ in results], llm=llm)
        except ollama.ResponseError as error:
            st.error(f"Ollama : {error.error}. Télécharge le modèle avec : `ollama pull llama3.2`")
            st.stop()
        except Exception as error:  # message lisible plutôt qu'une trace dans la page
            st.error(f"Le moteur de réponse a échoué : {error}")
            st.stop()
    st.subheader("Réponse")
    st.markdown(answer.text)
    if answer.sources:
        st.markdown("**Sources :** " + " · ".join(f"[{i}] {s}" for i, s in enumerate(answer.sources, 1)))
    with st.expander("Passages retrouvés"):
        for chunk, score in results:
            st.markdown(f"**{chunk.label}** (score {score:.3f})")
            st.caption(chunk.text.replace("#", "\\#"))  # pas de titres Markdown


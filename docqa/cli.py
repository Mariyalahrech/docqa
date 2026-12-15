"""Interface en ligne de commande : docqa index | search | ask | chat | eval."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import anthropic
import ollama

from .answer import LOW_SUPPORT, ask, rewrite_question, support_score
from .chunker import chunk_pages
from .evaluate import evaluate, load_questions
from .loader import load_folder
from .retriever import DEFAULT_EMBED_MODEL, MODES, Retriever

DEFAULT_INDEX = Path(".docqa/index.json")


def cmd_index(args) -> None:
    pages = load_folder(Path(args.folder))
    chunks = chunk_pages(pages, size=args.chunk_size, overlap=args.overlap)
    embed_model = None if args.no_embed else args.embed_model
    if embed_model:
        print(f"Calcul des embeddings avec {embed_model}...")
    Retriever.build(chunks, embed_model).save(args.index)
    files = len({p.source for p in pages})
    print(f"{files} fichier(s), {len(pages)} page(s), {len(chunks)} passages indexés -> {args.index}")


def cmd_search(args) -> None:
    for chunk, score in Retriever.load(args.index).search(args.question, args.k, args.mode):
        print(f"\n[{score:.3f}] {chunk.label}\n  {chunk.text[:300]}...")


def answer_once(retriever: Retriever, question: str, args) -> None:
    chunks = [c for c, _ in retriever.search(question, args.k, args.mode)]
    result = ask(question, chunks, llm=args.llm, model=args.model)
    print(f"\n{result.text}\n")
    score = support_score(result.text, chunks)
    if result.sources and score < LOW_SUPPORT:
        print(f"Attention : seulement {score:.0%} des mots de la réponse se retrouvent dans tes documents. "
              "Vérifie les sources.\n")
    if result.sources:
        print("Sources :")
        for i, source in enumerate(result.sources, start=1):
            print(f"  [{i}] {source}")


def cmd_ask(args) -> None:
    answer_once(Retriever.load(args.index), args.question, args)


def cmd_chat(args) -> None:
    retriever = Retriever.load(args.index)
    history: list[str] = []
    print("Pose ta question (ligne vide ou Ctrl+C pour quitter).")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            break
        standalone = rewrite_question(question, history, args.llm, args.model)
        if standalone != question:
            print(f"(recherche : « {standalone} »)")
        answer_once(retriever, standalone, args)
        history.append(question)


def cmd_eval(args) -> None:
    retriever = Retriever.load(args.index)
    questions = load_questions(Path(args.questions))
    modes = MODES if retriever.has_embeddings else ("tfidf",)
    print(f"{len(questions)} questions, {len(retriever.chunks)} passages, k = {args.k}\n")

    # Questions de suivi : on compare trois façons de construire le texte cherché.
    strategies = {"": None}
    if any(q.history for q in questions):
        print("Reformulation des questions de suivi avec le modèle...")
        rewritten = {q: rewrite_question(q.question, list(q.history), args.llm, args.model)
                     for q in questions}
        strategies = {
            "seule": lambda q: q.question,
            "concaténée": lambda q: " ".join([*q.history, q.question]),
            "reformulée": lambda q: rewritten[q],
        }

    print(f"{'mode':<11} {'stratégie':<11} {'questions':<19} {'hit@1':>6} {'hit@' + str(args.k):>6} {'MRR':>6}")
    for mode in modes:
        for name, query_for in strategies.items():
            for group, s in evaluate(retriever, questions, args.k, mode, query_for).items():
                print(f"{mode:<11} {name:<11} {group + f' ({s.count})':<19} "
                      f"{s.hit_at_1:>6.0%} {s.hit_at_k:>6.0%} {s.mrr:>6.2f}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="docqa", description="Pose des questions à tes documents.")
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX, help="fichier d'index")
    parser.add_argument("--llm", choices=["ollama", "claude"], default="ollama",
                        help="moteur de réponse : ollama (local, gratuit) ou claude (API payante)")
    parser.add_argument("--model", help="modèle de réponse (par défaut : llama3.2 ou claude-opus-5-5)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("index", help="indexer un dossier de PDF / Markdown / texte")
    p.add_argument("folder")
    p.add_argument("--chunk-size", type=int, default=800)
    p.add_argument("--overlap", type=int, default=150)
    p.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL, help="modèle d'embeddings Ollama")
    p.add_argument("--no-embed", action="store_true", help="TF-IDF seulement (sans Ollama)")
    p.set_defaults(func=cmd_index)

    def add_search_options(p):
        p.add_argument("-k", type=int, default=5, help="nombre de passages à utiliser")
        p.add_argument("--mode", choices=MODES, default="hybrid", help="méthode de recherche")

    for name, func, help_text in [
        ("search", cmd_search, "voir les passages trouvés (sans modèle de réponse)"),
        ("ask", cmd_ask, "poser une question"),
    ]:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("question")
        add_search_options(p)
        p.set_defaults(func=func)

    p = sub.add_parser("chat", help="mode conversation")
    add_search_options(p)
    p.set_defaults(func=cmd_chat)

    p = sub.add_parser("eval", help="mesurer la qualité de la recherche sur un jeu de questions")
    p.add_argument("questions", nargs="?", default="eval/questions.jsonl")
    p.add_argument("-k", type=int, default=5)
    p.set_defaults(func=cmd_eval)

    args = parser.parse_args(argv)
    try:
        args.func(args)
    except (FileNotFoundError, ValueError) as error:
        sys.exit(f"Erreur : {error}")
    except ConnectionError:
        sys.exit("Erreur : Ollama ne répond pas. Est-il installé et lancé ? "
                 "(Sans Ollama : docqa index <dossier> --no-embed)")
    except ollama.ResponseError as error:
        if error.status_code == 404:
            sys.exit(f"Erreur : modèle absent d'Ollama. {error.error}\n"
                     "Télécharge-le avec : ollama pull <nom-du-modèle>")
        sys.exit(f"Erreur d'Ollama : {error.error}")
    except anthropic.AuthenticationError:
        sys.exit("Erreur : clé d'API absente ou invalide. Voir la section Installation du README.")
    except anthropic.APIConnectionError:
        sys.exit("Erreur : impossible de joindre l'API Claude (connexion réseau ?).")
    except anthropic.APIStatusError as error:
        sys.exit(f"Erreur de l'API ({error.status_code}) : {error.message}")


if __name__ == "__main__":
    main()

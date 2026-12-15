"""Interface en ligne de commande : docqa index | search | ask | chat."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import anthropic
import ollama

from .answer import ask
from .chunker import chunk_pages
from .loader import load_folder
from .retriever import Retriever

DEFAULT_INDEX = Path(".docqa/index.json")


def cmd_index(args) -> None:
    pages = load_folder(Path(args.folder))
    chunks = chunk_pages(pages, size=args.chunk_size, overlap=args.overlap)
    Retriever(chunks).save(args.index)
    files = len({p.source for p in pages})
    print(f"{files} fichier(s), {len(pages)} page(s), {len(chunks)} passages indexés -> {args.index}")


def cmd_search(args) -> None:
    for chunk, score in Retriever.load(args.index).search(args.question, args.k):
        print(f"\n[{score:.2f}] {chunk.label}\n  {chunk.text[:300]}...")


def answer_once(retriever: Retriever, question: str, args) -> None:
    chunks = [c for c, _ in retriever.search(question, args.k)]
    result = ask(question, chunks, llm=args.llm, model=args.model)
    print(f"\n{result.text}\n")
    if result.sources:
        print("Sources :")
        for i, source in enumerate(result.sources, start=1):
            print(f"  [{i}] {source}")


def cmd_ask(args) -> None:
    answer_once(Retriever.load(args.index), args.question, args)


def cmd_chat(args) -> None:
    retriever = Retriever.load(args.index)
    print("Pose ta question (ligne vide ou Ctrl+C pour quitter).")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            break
        answer_once(retriever, question, args)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="docqa", description="Pose des questions à tes documents.")
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX, help="fichier d'index")
    parser.add_argument("--llm", choices=["ollama", "claude"], default="ollama",
                        help="moteur de réponse : ollama (local, gratuit) ou claude (API payante)")
    parser.add_argument("--model", help="nom du modèle (par défaut : llama3.2 ou claude-opus-5-5)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("index", help="indexer un dossier de PDF / Markdown / texte")
    p.add_argument("folder")
    p.add_argument("--chunk-size", type=int, default=800)
    p.add_argument("--overlap", type=int, default=150)
    p.set_defaults(func=cmd_index)

    for name, func, help_text in [
        ("search", cmd_search, "voir les passages trouvés (sans appel à Claude)"),
        ("ask", cmd_ask, "poser une question"),
    ]:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("question")
        p.add_argument("-k", type=int, default=5, help="nombre de passages à utiliser")
        p.set_defaults(func=func)

    p = sub.add_parser("chat", help="mode conversation")
    p.add_argument("-k", type=int, default=5)
    p.set_defaults(func=cmd_chat)

    args = parser.parse_args(argv)
    try:
        args.func(args)
    except (FileNotFoundError, ValueError) as error:
        sys.exit(f"Erreur : {error}")
    except ConnectionError:
        sys.exit("Erreur : Ollama ne répond pas. Est-il installé et lancé ? Voir le README.")
    except ollama.ResponseError as error:
        if error.status_code == 404:
            sys.exit(f"Erreur : modèle absent. Télécharge-le avec : ollama pull {args.model or 'llama3.2'}")
        sys.exit(f"Erreur d'Ollama : {error.error}")
    except anthropic.AuthenticationError:
        sys.exit("Erreur : clé d'API absente ou invalide. Voir la section Installation du README.")
    except anthropic.APIConnectionError:
        sys.exit("Erreur : impossible de joindre l'API Claude (connexion réseau ?).")
    except anthropic.APIStatusError as error:
        sys.exit(f"Erreur de l'API ({error.status_code}) : {error.message}")


if __name__ == "__main__":
    main()

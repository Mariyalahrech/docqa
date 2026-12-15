from docqa.chunker import Chunk
from docqa.evaluate import Question, evaluate, first_relevant_rank
from docqa.retriever import Retriever

CHUNKS = [
    Chunk(0, "tri.md", None, "Le tri fusion coûte O(n log n) et demande de la mémoire."),
    Chunk(1, "graphes.md", None, "Dijkstra calcule les plus courts chemins avec un tas."),
    Chunk(2, "bd.md", None, "Une transaction respecte les propriétés ACID."),
]


def test_relevance_needs_right_source_and_snippet():
    q = Question("?", "tri.md", "n log n")
    assert q.is_relevant(CHUNKS[0])
    assert not q.is_relevant(CHUNKS[1])


def test_first_relevant_rank():
    q = Question("?", "graphes.md", "dijkstra")
    assert first_relevant_rank(q, CHUNKS) == 2
    assert first_relevant_rank(q, [CHUNKS[0]]) is None


def test_evaluate_computes_scores_by_type():
    questions = [
        Question("complexité du tri fusion", "tri.md", "n log n", "lexicale"),
        Question("plus courts chemins Dijkstra", "graphes.md", "Dijkstra", "lexicale"),
        Question("question sans réponse xyz", "bd.md", "ACID", "paraphrase"),
    ]
    report = evaluate(Retriever(CHUNKS), questions, k=2, mode="tfidf")
    assert report["toutes"].count == 3
    assert report["toutes"].hit_at_1 == 2 / 3
    assert report["lexicale"].mrr == 1.0
    assert report["paraphrase"].hit_at_k == 0.0


def test_evaluate_uses_rewritten_query():
    follow_up = Question("et avec un tas ?", "tri.md", "n log n", "suivi",
                         history=("Le tri fusion demande-t-il de la mémoire ?",))
    alone = evaluate(Retriever(CHUNKS), [follow_up], k=1, mode="tfidf")
    with_history = evaluate(Retriever(CHUNKS), [follow_up], k=1, mode="tfidf",
                            query_for=lambda q: " ".join([*q.history, q.question]))
    assert alone["suivi"].hit_at_1 == 0.0
    assert with_history["suivi"].hit_at_1 == 1.0

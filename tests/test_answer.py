from types import SimpleNamespace as NS

from contextlib import contextmanager

from docqa.answer import Answer, ask, build_search_results, format_answer, renumber_citations, stream_answer
from docqa.chunker import Chunk


def citation(source):
    return NS(type="search_result_location", source=source, title=source)


def test_search_results_enable_citations():
    blocks = build_search_results([Chunk(0, "cours.pdf", 2, "du texte")])
    assert blocks[0]["source"] == "cours.pdf, p. 2"
    assert blocks[0]["citations"] == {"enabled": True}


def test_format_answer_numbers_sources_once():
    content = [
        NS(type="text", text="Le hachage est O(1) en moyenne", citations=[citation("a.pdf, p. 1")]),
        NS(type="text", text=" et O(n) au pire", citations=[citation("a.pdf, p. 1"), citation("b.md")]),
        NS(type="text", text=".", citations=None),
    ]
    answer = format_answer(content)
    assert answer.text == "Le hachage est O(1) en moyenne[1] et O(n) au pire[1][2]."
    assert answer.sources == ["a.pdf, p. 1", "b.md"]


def test_ask_without_passages_does_not_call_api():
    answer = ask("question ?", [], client=object())
    assert "aucun passage" in answer.text


def fake_claude(response, calls=None, deltas=("Répo", "nse")):
    @contextmanager
    def stream(**kwargs):
        if calls is not None:
            calls.update(kwargs)
        yield NS(text_stream=iter(deltas), get_final_message=lambda: response)

    return NS(beta=NS(messages=NS(stream=stream)))


def test_ask_sends_passages_and_question():
    calls = {}
    response = NS(stop_reason="end_turn", content=[NS(type="text", text="Réponse", citations=[])])
    answer = ask("Quelle complexité ?", [Chunk(0, "a.md", None, "O(1)")], llm="claude",
                 client=fake_claude(response, calls))
    content = calls["messages"][0]["content"]
    assert content[0]["type"] == "search_result"
    assert content[-1] == {"type": "text", "text": "Quelle complexité ?"}
    assert answer.text == "Réponse"


def test_claude_streams_text_then_final_answer():
    response = NS(stop_reason="end_turn", content=[NS(type="text", text="Réponse", citations=[])])
    parts = list(stream_answer("q", [Chunk(0, "a.md", None, "t")], llm="claude",
                               client=fake_claude(response)))
    assert parts[:2] == ["Répo", "nse"]
    assert isinstance(parts[-1], Answer)


def test_refusal_is_reported():
    client = fake_claude(NS(stop_reason="refusal", content=[]), deltas=())
    assert ask("q", [Chunk(0, "a.md", None, "t")], llm="claude", client=client).refused


# --- moteur local Ollama ---

CHUNKS = [Chunk(0, "a.pdf", 1, "x"), Chunk(1, "b.md", None, "y"), Chunk(2, "a.pdf", 1, "z")]


def test_renumber_keeps_only_cited_sources_in_order():
    answer = renumber_citations("Premier fait [2]. Second fait [1][3].", CHUNKS)
    # [2] -> b.md devient [1] ; [1] et [3] sont la même page -> [2] une seule fois
    assert answer.text == "Premier fait [1]. Second fait [2]."
    assert answer.sources == ["b.md", "a.pdf, p. 1"]


def test_renumber_drops_invented_numbers():
    answer = renumber_citations("Fait inventé [7].", CHUNKS)
    assert answer.text == "Fait inventé ."
    assert answer.sources == []


def test_ask_ollama_sends_numbered_passages():
    calls = {}

    def chat(**kwargs):
        calls.update(kwargs)
        return iter([NS(message=NS(content="Réponse ")), NS(message=NS(content="[1]."))])

    parts = list(stream_answer("Question ?", CHUNKS[:1], llm="ollama", client=NS(chat=chat)))
    assert parts[:2] == ["Réponse ", "[1]."]
    answer = parts[-1]
    prompt = calls["messages"][-1]["content"]
    assert "[1] (a.pdf, p. 1)" in prompt and "Question : Question ?" in prompt
    assert answer.text == "Réponse [1]." and answer.sources == ["a.pdf, p. 1"]


# --- score d'appui sur les documents ---

from docqa.answer import support_score  # noqa: E402


def test_support_is_high_when_answer_comes_from_passages():
    passages = [Chunk(0, "a.md", None, "Insérer dans un tas binaire coûte O(log n).")]
    assert support_score("L'insertion dans un tas binaire coûte O(log n) [1].", passages) > 0.8


def test_support_is_low_for_invented_answer():
    passages = [Chunk(0, "os.md", None, "Créer un thread coûte moins cher que créer un processus.")]
    invented = "Un fork est une opération système qui duplique le processus parent en un enfant [1]."
    assert support_score(invented, passages) < 0.4


# --- reformulation des questions de suivi ---

from docqa.answer import rewrite_question  # noqa: E402


def test_rewrite_without_history_does_not_call_model():
    def chat(**kwargs):
        raise AssertionError("le modèle ne doit pas être appelé")

    assert rewrite_question("Qu'est-ce qu'un tas ?", [], client=NS(chat=chat)) == "Qu'est-ce qu'un tas ?"


def test_rewrite_sends_previous_questions_and_keeps_first_line():
    calls = {}

    def chat(**kwargs):
        calls.update(kwargs)
        return NS(message=NS(content='Réécriture : « Comment éviter le pire cas du tri rapide ? »\nExplication...'))

    result = rewrite_question("Et son pire cas ?", ["Comment fonctionne le tri rapide ?"],
                              client=NS(chat=chat))
    assert result == "Comment éviter le pire cas du tri rapide ?"
    prompt = calls["messages"][0]["content"]
    assert "Question précédente : Comment fonctionne le tri rapide ?" in prompt
    assert "Question de suivi : Et son pire cas ?" in prompt


def test_rewrite_with_claude():
    def create(**kwargs):
        return NS(content=[NS(type="text", text="Pire cas du tri rapide ?")])

    client = NS(beta=NS(messages=NS(create=create)))
    assert rewrite_question("Et son pire cas ?", ["Tri rapide ?"], llm="claude",
                            client=client) == "Pire cas du tri rapide ?"

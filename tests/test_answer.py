from types import SimpleNamespace as NS

from docqa.answer import ask, build_search_results, format_answer, renumber_citations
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


def test_ask_sends_passages_and_question():
    calls = {}

    def create(**kwargs):
        calls.update(kwargs)
        return NS(stop_reason="end_turn", content=[NS(type="text", text="Réponse", citations=[])])

    client = NS(beta=NS(messages=NS(create=create)))
    answer = ask("Quelle complexité ?", [Chunk(0, "a.md", None, "O(1)")], llm="claude", client=client)
    content = calls["messages"][0]["content"]
    assert content[0]["type"] == "search_result"
    assert content[-1] == {"type": "text", "text": "Quelle complexité ?"}
    assert answer.text == "Réponse"


def test_refusal_is_reported():
    client = NS(beta=NS(messages=NS(create=lambda **_: NS(stop_reason="refusal", content=[]))))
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
        return NS(message=NS(content="Réponse [1]."))

    answer = ask("Question ?", CHUNKS[:1], llm="ollama", client=NS(chat=chat))
    prompt = calls["messages"][-1]["content"]
    assert "[1] (a.pdf, p. 1)" in prompt and prompt.endswith("Question : Question ?")
    assert answer.text == "Réponse [1]." and answer.sources == ["a.pdf, p. 1"]

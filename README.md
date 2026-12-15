# docqa — ask questions about your documents

🇫🇷 [Version française](README.fr.md)

[![tests](https://github.com/Mariyalahrech/docqa/actions/workflows/tests.yml/badge.svg)](https://github.com/Mariyalahrech/docqa/actions/workflows/tests.yml)

`docqa` is a RAG (*Retrieval-Augmented Generation*) assistant. Give it PDFs, Markdown notes or text
files, then ask questions in natural language. It answers **only from your documents** and
**cites the source** (file and page) of every statement. It runs **for free and offline** with a
local model (Ollama), or with the Claude API.

![docqa web interface](docs/demo.png)

*The example documents and the interface are in French; questions and answers work in any language
the models support.*

## Features

- **Chat web interface** (Streamlit): drop your files and chat; answers stream in live, with a source card (file, page, key sentence) for every citation.
- **Command line**: `index`, `search`, `ask`, `chat`, `eval`.
- Reads **PDF** (with page numbers), **Markdown** (split by headings, so citations name the section) and **text** files.
- **Hybrid retrieval**: TF-IDF (keywords) + embeddings (meaning), merged with Reciprocal Rank Fusion (RRF).
- **Follow-up questions**: in a conversation, a question like "and its worst case?" is rewritten into a standalone question before searching.
- **Hallucination warning**: flags answers whose words are mostly absent from the cited passages.
- **Two answer engines**: Ollama (local, free, private) by default, or Claude (API, native citations).
- **Measured retrieval quality** on a 35-question evaluation set.
- **35 unit tests** run automatically by GitHub Actions (Linux and Windows, Python 3.10 and 3.13).

## Evaluation results

For each question in the [evaluation set](eval/questions.jsonl), we check whether retrieval finds
the passage containing the answer (34 passages, 8 example course-note files, k = 5):

| Retrieval | Right passage ranked 1st | Right passage in top 5 | MRR |
|---|---|---|---|
| TF-IDF (keywords) | 83% | 94% | 0.87 |
| Embeddings only (meaning) | 91% | 100% | 0.94 |
| Hybrid (RRF, default) | 86% | 100% | 0.93 |

Embedding model: `embeddinggemma` through Ollama. MRR (*mean reciprocal rank*) is 1 if the right
passage is always first, 0.5 if always second. The question set is small and hand-written: these
numbers compare the methods with each other, they do not predict quality on other documents.
Both semantic methods always find the right passage in the top 5; embeddings alone rank it first
slightly more often here (2 questions out of 35). Hybrid stays the default because exact terms
(`LEFT JOIN`, `O(n)`) are where keyword search is more reliable.
To reproduce: `docqa index examples/docs`, then `docqa eval`.

### Follow-up questions

In a conversation, "and its worst case?" alone does not say *whose* worst case. A
[second set](eval/suivis.jsonl) of 30 questions (20 follow-ups, 10 topic changes) compares three
strategies, hybrid retrieval, k = 5:

| Strategy | Follow-ups: 1st / top 5 | Topic changes: 1st / top 5 |
|---|---|---|
| Question alone | 85% / 90% | 100% / 100% |
| Previous questions + question, concatenated | 100% / 100% | 80% / 100% |
| Question rewritten by the model (default) | 90% / 90% | 100% / 100% |

Concatenation is best on follow-ups but drags the old topic into new ones. Rewriting
(llama3.2, temperature 0) helps follow-ups without hurting topic changes; with embeddings alone the
gain is larger (follow-ups ranked 1st: 60% → 90%). Run `docqa eval eval/suivis.jsonl` to reproduce.

## Architecture

```text
 files ──► loader ──► chunker ──► retriever ──────────────────► answer ──────────► answer + sources
         PDF/MD/TXT   overlapping  TF-IDF   ┐                   Ollama (local)
         → pages      ~800-char             ├─ RRF fusion ─► top k  or Claude (API)
                      passages     embeddings┘
```

| File | Role |
|---|---|
| `docqa/loader.py` | Reads files and turns them into pages of text |
| `docqa/chunker.py` | Splits pages into sections (Markdown headings) and overlapping passages |
| `docqa/retriever.py` | TF-IDF, embedding and hybrid retrieval; index persistence |
| `docqa/answer.py` | Sends passages to the model (Ollama or Claude), checks citations and support |
| `docqa/evaluate.py` | Measures retrieval quality (hit@1, hit@k, MRR) |
| `docqa/cli.py` | Command line |
| `docqa/app.py` | Streamlit web interface |

Design choices are explained step by step (in French) in [EXPLICATIONS.md](EXPLICATIONS.md).

## Installation

Requires Python 3.10 or newer.

**Windows (PowerShell)**

```powershell
git clone https://github.com/Mariyalahrech/docqa.git
cd docqa
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
```

If PowerShell refuses to activate the environment, first run
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned`.

**macOS / Linux**

```bash
git clone https://github.com/Mariyalahrech/docqa.git
cd docqa
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### Local models (free, default)

1. Install Ollama from [ollama.com/download](https://ollama.com/download) and start it.
2. Download both models (once, about 2.6 GB in total):

```bash
ollama pull llama3.2          # writes the answers
ollama pull embeddinggemma    # computes embeddings for semantic search
```

About 8 GB of RAM is needed. Without Ollama, `docqa index <folder> --no-embed` builds a TF-IDF-only
index, and `docqa search` still works.

### Option: Claude (paid API)

Create a key at [platform.claude.com](https://platform.claude.com), then:

```powershell
$env:ANTHROPIC_API_KEY="your-key"        # Windows PowerShell
export ANTHROPIC_API_KEY="your-key"      # macOS / Linux
```

and add `--llm claude` to the commands. Never put your key in a file of the repository.

## Usage

**Web interface:**

```bash
docqa-web
```

The page opens in your browser. With no uploaded file, it uses the example notes.

**Command line:**

```bash
docqa index examples/docs                 # 1. index a folder
docqa search "complexité d'un tas"        # 2. inspect the retrieved passages
docqa ask "Comment éviter le pire cas du tri rapide ?"   # 3. ask a question
docqa chat                                # 4. conversation mode
docqa eval                                # 5. measure retrieval quality
docqa --llm claude ask "..."              # use Claude instead of Ollama
```

Useful options: `--mode tfidf|embeddings|hybrid` to choose the retrieval method, `-k 8` to send more
passages to the model, `--model qwen2.5:7b` for another Ollama model, `--index path.json` to keep
several indexes.

## Tests

```bash
pytest
```

Tests replace Ollama and the API with fake clients: they run offline and cost nothing.
GitHub Actions runs them on every `git push`.

## Limitations and next steps

- A small local model (llama3.2, 3B parameters) answers less well than Claude and sometimes forgets
  to cite; the program removes invented citations but cannot add missing ones.
- Scanned PDFs (images) contain no text: OCR would be needed.
- The support score compares words, not meaning: a correct paraphrase can score low, and an answer
  that reuses the documents' words wrongly can score high. It is a warning, not a proof.
- The 3B model sometimes fails to rewrite a follow-up question; a larger model would do better.
- Next steps: evaluate answer quality (not only retrieval), rerank passages with a cross-encoder.

## License

MIT

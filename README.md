# pdf-rag

A REST API that answers questions across many PDFs and cites the document and page.
By default it runs fully on local models. You can switch answering to Gemini with your own key.

**Stack:** Python, FastAPI, ChromaDB, Ollama (`nomic-embed-text`, `qwen3.5:2b`), pypdf, pytest

## How it works

1. Upload: validate the PDF, extract text page by page, split it into overlapping chunks, embed and store them.
2. Ask: embed the question, retrieve the 5 closest chunks, and have the model answer from them only.
3. Cite: the model picks source numbers, and the code writes the name and page from stored metadata.

## Run it

```bash
git clone https://github.com/George-20m/pdf-rag.git
cd pdf-rag
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ollama pull nomic-embed-text
ollama pull qwen3.5:2b
cp .env.example .env    # then set API_KEY to a long random value
uvicorn app.main:app
```

## API

Every request needs the header `X-API-Key`.

| Method | Path | Purpose |
|---|---|---|
| POST | `/documents` | Upload a PDF (form fields `name`, `file`) |
| GET | `/documents` | List document names |
| DELETE | `/documents/{name}` | Remove a PDF and its chunks |
| POST | `/ask` | Ask a question: `{"question": "..."}` |
| POST | `/provider` | Use Gemini: `{"provider": "gemini", "api_key": "..."}` |
| GET | `/provider` | Show the active provider and the last 4 characters of its key |
| DELETE | `/provider` | Go back to the local model |

```bash
curl -H "X-API-Key: $KEY" -F name=attention -F file=@attention.pdf http://127.0.0.1:8000/documents
curl -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
  -d '{"question": "How many attention heads does the model use?"}' http://127.0.0.1:8000/ask
```

## Safety and limits

- With a provider set, retrieved PDF text is sent to Google, so use public PDFs only.
- The provider key is kept in memory, never saved or returned. A restart forgets it.
- If the provider fails, the local model answers, and the reply says which model was used.
- Text PDFs only, up to 10 MB and 200 pages. Scanned, encrypted and damaged files are rejected.
- PDF text is sent to the model as data, separate from the instructions. This lowers prompt injection risk but does not remove it.
- Single server process only: the upload lock does not work across several workers.

## Evaluation

20 questions on three papers (Attention Is All You Need, BERT, RAG): 15 answerable, 5 not.

| Measure | Top 5 chunks (used) | Top 10 chunks |
|---|---|---|
| Right page retrieved | 12/15 | 14/15 |
| Correct answer | 9/15 | 11/15 |
| Expected page cited | 8/15 | 8/15 |
| Correct refusals | 4/5 | 4/5 |
| **Overall** | **12/20** | **12/20** |

Sending more chunks improved retrieval and answers but not the overall score, so the simpler setting stayed.

Known weaknesses:

- The small answer model sometimes misses retrieved facts, or cites a page that does not support its answer.
- Meaning-based search never ranked the Adam optimizer passage in the top 20.
- The scorer expects pages containing one exact phrase, so it may reject other valid pages.

Possible next steps: keyword plus vector search, a larger answer model, and checking that the cited page supports the answer.

## Tests

```bash
pytest
```

Tests replace the models with fakes, so they run without Ollama.

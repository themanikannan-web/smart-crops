# Task 03 — Retrieval-Augmented Answers

A small Python RAG (retrieval-augmented generation) project. It answers questions from your own Markdown and plain-text documents, displays the passages it retrieved, and says when the documents do not contain a relevant answer.

## What it includes

1. **Chunking:** Markdown and text files are split into overlapping text chunks. Each chunk keeps its relative filename and chunk number.
2. **Embeddings:** OpenAI embeddings are created for each chunk and saved in a local JSON vector index.
3. **Retrieval:** A question is embedded, compared with document vectors using cosine similarity, and the top relevant passages are selected.
4. **Grounded answer + citations:** The model receives only the retrieved passages and is instructed to cite supporting claims using [source: FILE, chunk: N]. The CLI also prints the full retrieved passages and similarity scores.
5. **Honest abstention:** If no passage meets the relevance threshold, the app returns: "I could not find that information in the provided documents." It does not ask the model to guess.

The local index is generated on your machine and is not committed to GitHub. Add your own private documents locally; do not upload confidential documents to a public repository.

## Requirements

- Python 3.10+
- An OpenAI API key with API access and available credits
- Markdown (.md) or UTF-8 plain-text (.txt) source documents

## Setup

From this folder:

~~~bash
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows PowerShell
.venv/Scripts/Activate.ps1

pip install -r requirements.txt
~~~

Set your API key in the terminal. Do not put the key in source code or commit it:

~~~bash
# macOS / Linux
export OPENAI_API_KEY="your_api_key_here"

# Windows PowerShell
$env:OPENAI_API_KEY="your_api_key_here"
~~~

You can change the models with environment variables:

- RAG_EMBEDDING_MODEL (default: text-embedding-3-small)
- RAG_CHAT_MODEL (default: gpt-6-luna)

## Run it

1. Put your own Markdown and/or text files inside documents/. A small example document is included.
2. Build or refresh the vector index:

~~~bash
python rag.py ingest --documents documents --index .rag_index.json
~~~

3. Ask a question:

~~~bash
python rag.py ask "How many annual leave days are provided?" --index .rag_index.json
~~~

The output is JSON with an answer and a retrieved_passages array. Each passage includes its source filename, chunk number, similarity score, and text.

Try an unrelated question too:

~~~bash
python rag.py ask "What is the capital of Japan?" --index .rag_index.json
~~~

When the indexed documents do not support the question, the answer should be the explicit not-found message and the retrieved passage list will be empty.

## Retrieval tuning

The default relevance threshold is 0.20. Increase it to be stricter or lower it to retrieve more broadly:

~~~bash
python rag.py ask "What is the leave policy?" --min-similarity 0.30
~~~

The score is cosine similarity between embeddings. A threshold is a practical filter, not proof that a passage entails an answer. Review the displayed evidence and adjust the threshold for your documents.

## Tests

Tests use fake embedding and answer clients, so they do not call the API and do not need an API key:

~~~bash
pytest -q
~~~

## Design decisions and limitations

- A small JSON index keeps the project easy to inspect and run without a vector database. For a larger corpus, use a dedicated vector store.
- The first version supports Markdown and text files; PDFs and Word files are not included.
- Chunk size and overlap are character-based for simplicity.
- Embeddings and answer generation require API access. The unit tests cover chunking, indexing, retrieval, retrieved passages, and abstention without live API calls.
- No RAG system can guarantee a correct answer just because it retrieved a similar passage. This project exposes the source text so a reviewer can inspect the evidence.

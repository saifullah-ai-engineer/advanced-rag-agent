# Advanced RAG Agent

One retrieval-augmented generation system with two lanes, document QA
and code search, behind a single LangGraph agent, for developers who
want to ask questions over their own docs and Python code without
paying for an API.

It ingests Markdown, text, PDF, and Python files, retrieves with hybrid
search, reranks, grades its own results, retries with a rewritten query
when the first pass fails, and answers with citations.

Local-first and free only. No paid APIs anywhere. The LLM is optional:
without an `OPENROUTER_API_KEY` the agent answers with an extractive
fallback that quotes the retrieved chunks.

![Demo](assets/demo.png)

*Terminal output from `rag-agent demo`, which ingests the sample corpus
offline and answers two document questions and one code question with
citations.*

## Demo

The demo runs locally. There is no hosted demo. It needs no key and no
model download, because it uses the offline hash embedder and a
temporary database:

```bash
git clone https://github.com/saifullah-ai-engineer/advanced-rag-agent
cd advanced-rag-agent
python -m venv .venv
source .venv/bin/activate
pip install -e .
rag-agent demo
```

Real output from a demo run, trimmed with ... where the quoted chunks
run long:

```text
demo: ingesting the sample corpus with the offline hash embedder
demo: ingested 16 chunks from examples

Q1: How do I install advanced-rag-agent?
lane: docs (attempts: 1, relevant: 3)
From examples/docs/getting-started.md (lines 32-39, Quickstart): ...
citations:
  - examples/docs/getting-started.md:32-39
  - examples/docs/getting-started.md:3-17
  - examples/docs/getting-started.md:19-30

Q2: What is reciprocal rank fusion and why does it help retrieval?
lane: docs (attempts: 1, relevant: 1)
From examples/docs/advanced-rag-overview.md (lines 18-26, Reciprocal rank fusion): ...
citations:
  - examples/docs/advanced-rag-overview.md:18-26
  - examples/docs/advanced-rag-overview.md:28-35
  - examples/docs/advanced-rag-overview.md:3-8

Q3: What does the split_text function do in sample_module.py?
lane: code (attempts: 1, relevant: 3)
From examples/code/sample_module.py (lines 8-35, split_text): ...
citations:
  - examples/code/sample_module.py:1-5
  - examples/code/sample_module.py:8-35
  - examples/code/sample_module.py:43-56
```

The two docs questions and the one code question show both retrieval
lanes working over the sample corpus in `examples/`.

## Quickstart

After installing as above, index your own files and ask questions:

```bash
rag-agent ingest ./docs
rag-agent ask "How do I install advanced-rag-agent?"
rag-agent eval
```

## How it works

```mermaid
flowchart TD
    Q[Question] --> Router[Router: docs, code, or general]
    Router --> Retrieve[Retrieve: hybrid dense + BM25, RRF fusion]
    Retrieve --> Rerank[Rerank: cross-encoder or lexical]
    Rerank --> Grade[Grade: are the chunks relevant?]
    Grade -->|yes| Generate[Generate: LLM or extractive fallback]
    Grade -->|no, retries left| Rewrite[Rewrite query]
    Rewrite --> Retrieve
    Generate --> A[Answer with citations]
```

1. **Ingest.** Markdown and text files are chunked recursively with
   overlap, keeping markdown headings attached to each chunk. Python
   files are chunked with the AST, one chunk per function or class, with
   a line-window fallback for anything the parser cannot handle. PDFs
   are read page by page with `pypdf`.
2. **Embed.** The default embedder is `all-MiniLM-L6-v2` from
   sentence-transformers when the ml extra is installed. Without it, the
   system falls back to a deterministic hash embedder and prints a clear
   warning. The hash embedder is what the tests and the demo use.
3. **Store.** Chunks and embeddings live in a single SQLite file. Dense
   search is cosine similarity with numpy. A BM25 index is built over the
   same chunks.
4. **Retrieve.** Dense and BM25 results are fused with reciprocal rank
   fusion, then reranked. A cross-encoder reranks when the ml extra is
   installed; otherwise a lexical overlap reranker is used.
5. **Correct.** Retrieved chunks are graded. If none is relevant, the
   query is rewritten and the search runs again, up to 2 retries.
6. **Generate.** With an OpenRouter free model configured, the answer is
   generated from the retrieved chunks with citations. Without a key, an
   extractive fallback composes the answer from the best matching
   sentences in the top chunks.

## The two lanes

The router classifies every question before retrieval:

| Lane | Trigger | What is searched |
| --- | --- | --- |
| docs | install, guide, what is, how to, config | Markdown, text, and PDF chunks |
| code | function, class, method, error, implement | Python chunks, split by definition |
| general | anything else | Both lanes together |

A docs question never wastes retrieval budget on code chunks, and a code
question searches definitions, not prose. The demo asks two docs
questions and one code question to show both lanes working.

## Configuration

| Setting | Default | Environment variable |
| --- | --- | --- |
| Chunk size | 800 chars | `RagConfig(chunk_size=...)` |
| Chunk overlap | 150 chars | `RagConfig(chunk_overlap=...)` |
| Top-k retrieved | 5 | `RagConfig(top_k=...)` |
| Reranked to | 3 | `RagConfig(rerank_top_k=...)` |
| Max retries | 2 | `RagConfig(max_retries=...)` |
| Embedding model | all-MiniLM-L6-v2 | `RagConfig(embedding_model=...)` |
| Store path | rag.db | `RAG_DB_PATH` |
| LLM model | google/gemma-4-26b-a4b-it:free | `OPENROUTER_MODEL` |
| LLM key | unset | `OPENROUTER_API_KEY` |
| Force hash embedder | off | `RAG_EMBEDDER=hash` |

Only free OpenRouter models are accepted. A model name without `:free`
is refused at startup.

## Evaluation

`rag-agent eval` runs the shipped eval set through the agent and reports
four metrics in the RAGAS spirit, all computed locally: faithfulness,
answer relevancy, context precision, and context recall, plus keyword
coverage against the expected terms in `examples/eval_set.json`.

## Honest limits

- The local SQLite store is fine to roughly 10,000 chunks. Past that,
  dense search slows down because it scans the whole embedding matrix,
  and a real vector database would be the right move.
- The extractive fallback is not a real LLM answer. It quotes the most
  relevant sentences from the retrieved chunks. It is grounded and
  honest, but it does not synthesise, compare, or reason across chunks
  the way a model does.
- The cross-encoder reranker needs sentence-transformers installed. The
  lexical reranker that replaces it is fast and deterministic, but it
  only sees shared words, not meaning.
- The hash embedder is a bag of hashed words. It works offline and keeps
  the tests fast, but it has no real semantics: two chunks that use
  different words for the same idea look unrelated to it.
- Query rewriting without an LLM is keyword expansion, not
  understanding. It helps with phrasing mismatches and does nothing for
  genuinely ambiguous questions.
- Eval scores on the shipped 5-item set are a smoke signal, not a
  benchmark. They show the pipeline works end to end; they say nothing
  about quality on a real corpus.

## Tests

40 tests, all passing, cover the router and agent, document and code chunking, the
CLI including the zero-config demo, the evaluation harness, file
loading including PDF, embedder and reranker fallbacks, hybrid
retrieval with reciprocal rank fusion, query rewriting, grading and
correction, and the SQLite vector store with its BM25 index.

```bash
pip install -e '.[dev]'
python -m pytest
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). If you used AI assistance, say
so in one line in the pull request description.

## License

MIT. See [LICENSE](LICENSE).

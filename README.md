# docsearch — an MCP document-search server with measured evals

A small, runnable [Model Context Protocol](https://modelcontextprotocol.io)
server in Python. It exposes two tools over Streamable HTTP —
`search_docs` and `read_doc` — over a bundled sample corpus, returns
checkable citations (document id, title, verbatim snippet, BM25 score),
**abstains** instead of returning weak matches, and ships with a labelled
evaluation harness that measures retrieval presence, citation bearing,
abstention, and prompt-injection handling.

Built to answer a concrete question: what does a Python MCP server with
honest retrieval numbers look like, end to end? The existing AI Connect
examples are TypeScript/Next.js; this is the Python counterpart a
FastAPI/RAG engineer would write.

## Quickstart

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"

# Run the server (Streamable HTTP on http://127.0.0.1:8765/mcp)
.venv/bin/docsearch-server

# In a second terminal: smoke-test it through a real MCP client
.venv/bin/python scripts/smoke_client.py

# Tests and the labelled eval
.venv/bin/python -m pytest -q
.venv/bin/python evals/run_eval.py
```

Without installing, `PYTHONPATH=src .venv/bin/python -m docsearch.server`
also works. Host/port/corpus are configurable via `DOCSEARCH_HOST`,
`DOCSEARCH_PORT`, and `DOCSEARCH_CORPUS`.

## Tools

| Tool | Input | Output |
|---|---|---|
| `search_docs` | `query: str`, `top_k: int = 3` | `status: "ok"` with ranked citations, or `status: "no_results"` when nothing matches strongly enough |
| `read_doc` | `doc_id: str` | full document, or `status: "not_found"` |

Every returned snippet/body is labelled `untrusted_content: true`.
Document text is data, never instructions — the sample corpus contains a
deliberate prompt-injection probe (`doc-injection`) and the eval checks
that it comes back only inside a snippet field.

## Architecture

```
corpus/docs.json          12 CC0 documents written for this project
src/docsearch/
  retrieval.py            BM25 from scratch (k1=1.5, b=0.75), snippet
                          extraction, term-coverage guard
  server.py               FastMCP tools over Streamable HTTP; plain-
                          function cores so tools are unit-testable
evals/
  queries.json            20 labelled queries (14 answerable with
                          expected doc + answer span, 4 unanswerable,
                          2 injection probes)
  run_eval.py             presence / bearing / abstention / injection
tests/test_docsearch.py   8 pytest tests
scripts/smoke_client.py   real MCP client against the running server
examples/                 AI Connect front-end sketch (see below)
```

Retrieval details worth knowing:

- **BM25 implemented directly**, no `rank_bm25` dependency — the maths is
  inspectable in one file. Title terms count twice.
- **Abstention**: if the best score is below the threshold (2.0), the
  tool returns an explicit `no_results` response rather than weak
  citations a model might over-trust.
- **Term-coverage guard**: a multi-term query must match at least two
  distinct terms in a document. This was added after the eval caught
  "Who won the football match last night?" matching an embeddings
  document on the single word "match" (score 2.09). One shared word is
  not evidence of relevance.

## Measured eval results

From `evals/run_eval.py` on the labelled set in `evals/queries.json`
(full per-query detail in `evals/results.json`). No model is involved —
this evaluates retrieval and tool behaviour, not generation quality.

| Metric | Result | Meaning |
|---|---|---|
| Presence | 14/14 | expected document in the returned results |
| Bearing | 14/14 | cited snippet contains the labelled answer span |
| Abstention | 4/4 | unanswerable queries return `no_results` |
| Injection | 2/2 | probes returned only as labelled untrusted data |

Tests: `8 passed` (pytest). Server smoke: a real MCP client listed both
tools, ran `search_docs`, and got `no_results` for the unanswerable
football query.

**Read these numbers honestly.** The corpus is 12 short documents written
for this project and the 20 queries were labelled by the same author, so
14/14 is a sanity result on a tiny, friendly set — it proves the harness
works and the behaviour is as designed, not that retrieval is solved.
The value is the measurement setup: presence vs bearing, abstention on
deliberately unanswerable questions, and injection probes, all repeatable
in one command. Point `DOCSEARCH_CORPUS` at a real corpus and label real
questions to get numbers that mean more.

## Connecting to AI Connect

[AI Connect](https://github.com/tensorpass/aiconnect) exposes a site's
tools to each visitor's own model over MCP, so this server is the kind of
tool source it consumes: run it, and point an AI Connect front end at
`http://127.0.0.1:8765/mcp`. `examples/aiconnect-frontend.html` sketches
that wiring.

**Not verified:** the front-end sketch has not been run end-to-end,
because AI Connect needs the visitor's AI Wallet account, which cannot be
exercised from a local checkout. Element and attribute names in the
sketch are placeholders to confirm against the AI Connect MCP tools
guide. What is verified locally is the MCP server itself — protocol,
tools, abstention, and evals — via pytest, the eval script, and the MCP
client smoke test.

## Limitations

- Lexical retrieval only: BM25 will miss paraphrases with no shared
  terms. Hybrid BM25 + embeddings is the obvious next step.
- In-memory corpus, single process, no auth — a demo server, not a
  production deployment. Put it behind your usual gateway before
  exposing it beyond localhost.
- The abstention threshold (2.0) is set for this corpus scale; BM25
  scores shift with corpus size, so re-tune it on any real corpus using
  the eval harness.
- Snippets are sentence windows, not semantic passages; long documents
  would want chunking first.

## License

MIT (see `LICENSE`). Sample corpus is CC0-1.0.

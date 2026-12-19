# Customer feedback search and triage

[Open Streamlit](https://eternity-feedback.streamlit.app/) · [MCP health](https://feedback-rag-mcp.onrender.com/healthz) · [Saved evaluation](evals/results.json) · [Routing rules](agent/route.py)

A support team can search Amazon food reviews, inspect the sources behind an answer and route new feedback to a queue. The same Python functions power the Streamlit app and a Model Context Protocol (MCP) server.

## Try it in a minute

1. Open **Ask Reviews → Explore saved answers and evaluation results**. Compare the packaging answer with the expected themes. This is a recorded run and consumes no API quota.
2. For a live answer, choose three or five reviews and ask “What complaints mention damaged packaging?” Expand the sources to check the claims. Reviews cover different products.
3. Open **Triage Agent** to filter 30 saved examples by urgency and team. For a live classification, try “Checkout crashes after I enter my address.” Use synthetic text only. Live inputs go to Google.
4. In the MCP tab, run `get_triage_batch_metrics` for a local tool result without a model call. To test the remote transport, use the CLI below. A sleeping demo can take time to start.

### Search without an API key

Select **Keyword search only** for BM25 ranking over the bundled review texts. Try **packaging**, **coffee** or **chips**. The app shows review excerpts with ratings and source numbers. Complaint queries use the topic words for matching, prefer low ratings and exclude the phrase “no complaints”. This heuristic can miss more nuanced opinions. The triage tab also has an interactive routing preview.

If the provider fails, the app and MCP Q&A tool switch to labelled excerpts. If vector retrieval succeeded they use those sources, otherwise they use keyword search. The evaluation runner keeps fallback disabled so excerpts cannot inflate model scores. Keyword search reads the bundled Chroma SQLite metadata schema directly. Retest that adapter after any index migration.

## How it works

| Stage | Implementation | Behavior |
| --- | --- | --- |
| Retrieval | Gemini Embedding 2, ChromaDB | Separate search and Q&A task prefixes. Q&A filters for scored product reviews and accepts 1–10 sources. |
| Answering | Gemma 4 31B | Requests numbered citations. Empty retrieval skips the model. Check source text manually for support. |
| Triage | Pydantic, Python | Validate five fields, retry malformed output once and stop for manual review if it is still invalid. A critical bug goes to engineering/P0. |
| MCP | Python SDK, stdio and Streamable HTTP | Four tools, two resources, one prompt. Search and Q&A use a bounded five-minute LRU cache. Triage responses are uncached. |

The three model-backed MCP tools share one sliding-window budget per process (default 15 calls per minute, including cache hits). The legacy environment variable is `MCP_PER_IP_REQUEST_LIMIT`. The direct Streamlit tabs have independent calls. This demo has no authenticated users or distributed quota store.

## What the evaluation measures

The [saved run](evals/results.json) predates these changes. It contains **17 answers and 3 abstentions across 20 questions**. Mean literal keyword and theme coverage was **38.54%**. Each question receives the mean of its two match fractions. Abstentions and failed requests contribute zero. An answer can mention the expected terms and still make a factual error.

The [runner](evals/run_eval.py) now separates failed requests from abstentions and records source IDs for review. It does not grade factual accuracy or establish whether each citation supports the claim. A new comparison requires a consistent index, a held-out set with relevant review IDs and manual citation checks.

## Local setup

Use Python 3.12 from the repository root.

```bash
python -m venv .venv
# macOS or Linux
source .venv/bin/activate
# Windows PowerShell users can instead run .venv\\Scripts\\Activate.ps1
python -m pip install -r requirements-mcp.txt
python -m unittest discover -s tests -v
python -m mcp_server.client_test --stdio
streamlit run app.py
```

Saved examples, tests and batch metrics work without a key. For live queries set `GOOGLE_API_KEY` locally in an ignored .env file or use the host's secret settings. Keep credentials out of Git.

The repo contains a prebuilt Chroma index. The raw Amazon CSV is absent. To create a new index, work in a separate directory with a fresh chroma_db and supply data/reviews.csv with Score, Summary and Text columns. Run `python -m src.ingest` with a key. Match the embedding model and document format when comparing retrieval. The [Embedding 2 documentation](https://ai.google.dev/gemini-api/docs/embeddings) describes the query and document prefixes.

Run `python -m evals.run_eval` only when ready to make model calls and replace the local results file. Preserve a copy for comparison. The unit tests mock model responses and check the saved scores. They do not measure hosted model availability.

## MCP clients

- **Local stdio** runs `python -m mcp_server.server` from the repository root.
- **Local HTTP** runs `python -m mcp_server.http_server` and serves `http://localhost:8000/mcp`.
- **Remote HTTP** uses `https://feedback-rag-mcp.onrender.com/mcp`. Run `python -m mcp_server.client_test --remote` to discover capabilities and request saved metrics. The [health endpoint](https://feedback-rag-mcp.onrender.com/healthz) checks the service process only.

| Tool | Input |
| --- | --- |
| query_reviews_rag | question, top_k (default 5) |
| semantic_search_reviews | query, k (default 3) |
| triage_customer_feedback | feedback_text |
| get_triage_batch_metrics | No arguments |

Resources are `reviews://dataset-summary` and `triage://queues`. The prompt is `feedback_triage_prompt`.

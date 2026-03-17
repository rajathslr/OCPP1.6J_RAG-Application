# ⚡ OCPP 1.6 J RAG Assistant

A fully local Retrieval-Augmented Generation (RAG) system for querying the **OCPP 1.6 J** specification PDF. Runs on your machine — embeddings are computed locally, only the final LLM call goes to DeepSeek's API.

---

## Features

- 🔍 **Four chunking strategies** — fixed, recursive, semantic, and OCPP-aware structural
- 🧠 **Local embeddings** — `all-MiniLM-L6-v2` via `sentence-transformers`, fully offline
- 💾 **Persistent ChromaDB** — chunks survive restarts, no re-ingesting needed every time
- 🤖 **DeepSeek LLM** — OpenAI-compatible API, streaming token-by-token in the UI
- 💬 **GPT-style chat** — dark-theme Streamlit UI with conversation memory (last 6 turns)
- 📚 **Source citations** — every answer shows which spec sections were retrieved
- 🧪 **Test harness** — 15 standard OCPP queries with CSV output + terminal summary

---

## Project Structure

```
ocpp-rag/
├── data/                        # ← DROP YOUR PDF HERE
├── vectordb/                    # ChromaDB auto-created here
├── ingest/
│   ├── parse_pdf.py             # pdfplumber + fitz parser
│   ├── chunkers/
│   │   ├── fixed_size.py        # Strategy 1
│   │   ├── recursive.py         # Strategy 2
│   │   ├── semantic.py          # Strategy 3
│   │   └── structural.py        # Strategy 4 (OCPP-aware) ← default
│   └── embed_and_store.py       # Ingestion pipeline
├── rag/
│   ├── retriever.py             # ChromaDB similarity search
│   ├── prompt_builder.py        # System prompt + context + history
│   └── llm_client.py            # DeepSeek API wrapper
├── app/
│   └── chat_ui.py               # Streamlit UI
├── tests/
│   ├── test_queries.py          # 15-query evaluation harness
│   └── eval_results/            # Scored CSVs saved here
├── config.yaml                  # ← Single control panel
└── requirements.txt
```

---

## Quick Start

### 1. Install dependencies

```bash
cd ocpp-rag
pip install -r requirements.txt
```

> Python 3.11+ recommended.

### 2. Add your PDF

Copy `ocpp_1.6j.pdf` into the `data/` folder:

```
ocpp-rag/data/ocpp_1.6j.pdf
```

### 3. Set your DeepSeek API key

```bash
# Windows (PowerShell)
$env:DEEPSEEK_API_KEY = "sk-..."

# Mac / Linux
export DEEPSEEK_API_KEY="sk-..."
```

Get your key at [platform.deepseek.com](https://platform.deepseek.com).

### 4. Run the app

```bash
streamlit run app/chat_ui.py
```

On first launch, the app will **automatically ingest** the PDF. This takes 1–5 minutes depending on your machine.

---

## Ingesting Manually

```bash
# From the ocpp-rag/ directory:
python ingest/embed_and_store.py

# Force re-ingest without prompt:
python ingest/embed_and_store.py --force
```

---

## Running the Test Harness

```bash
python tests/test_queries.py
```

Results are saved to `tests/eval_results/{strategy}_{timestamp}.csv`.

---

## Configuration (`config.yaml`)

| Key | Default | Description |
|-----|---------|-------------|
| `pdf.path` | `data/ocpp_1.6j.pdf` | Path to the spec PDF |
| `chunking.strategy` | `structural` | `fixed` \| `recursive` \| `semantic` \| `structural` |
| `chunking.chunk_size` | `600` | Target chunk size in characters |
| `chunking.chunk_overlap` | `60` | Overlap between chunks |
| `retrieval.top_k` | `5` | Number of chunks to retrieve |
| `retrieval.score_threshold` | `0.3` | Minimum similarity score to include |
| `retrieval.collection_name` | `ocpp_spec` | ChromaDB collection name |
| `embeddings.model` | `all-MiniLM-L6-v2` | Sentence-transformers model |
| `llm.temperature` | `0.2` | LLM temperature (lower = more precise) |
| `llm.max_tokens` | `1024` | Max response tokens |
| `memory.max_history_turns` | `6` | Chat turns kept in memory |
| `app.show_sources` | `true` | Show source chunks under each answer |

---

## Chunking Strategies

| Strategy | Best for |
|----------|----------|
| `structural` *(default)* | OCPP spec — respects section boundaries |
| `recursive` | General technical documents |
| `fixed` | Simple, predictable chunk sizes |
| `semantic` | Thematic grouping by meaning |

After changing the strategy in `config.yaml`, click **Re-ingest PDF** in the sidebar.

---

## Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `DEEPSEEK_API_KEY` | ✅ Yes | Your DeepSeek API key |

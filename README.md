# RAG Document Search

An agentic Retrieval-Augmented Generation (RAG) system built with LangGraph, LangChain, and Streamlit. It ingests documents from URLs, indexes them in a FAISS vector store, and answers questions using a ReAct agent equipped with a retriever tool and Wikipedia fallback.

## Demo

<video src="rag_search_engine.webm" controls width="100%"></video>

## Features

- **Document ingestion** — loads and chunks web pages from configurable URLs
- **Vector search** — FAISS-backed semantic retrieval using OpenAI embeddings
- **ReAct agent** — LangGraph `create_react_agent` with retriever + Wikipedia tools
- **Streamlit UI** — chat interface with session history

## Architecture

```
User question
     │
     ▼
┌─────────────┐     ┌──────────────┐
│  retriever  │────▶│   responder  │──▶ Answer
│    node     │     │  (ReAct agent│
└─────────────┘     │  + tools)    │
                    └──────────────┘
```

| Component     | Technology                              |
| ------------- | --------------------------------------- |
| LLM           | OpenAI GPT-4o                           |
| Embeddings    | OpenAI `text-embedding-ada-002`         |
| Vector store  | FAISS (in-memory)                       |
| Orchestration | LangGraph `StateGraph`                  |
| Agent         | `langgraph.prebuilt.create_react_agent` |
| UI            | Streamlit                               |

## Project Structure

```
rag_document_search/
├── main.py                          # CLI entry point
├── streamlit_app.py                 # Streamlit UI
├── requirements.txt
├── data/
│   └── url.txt                      # Optional URL list
└── src/
    ├── config/config.py             # API keys, model config, default URLs
    ├── document_ingestion/
    │   └── document_processor.py   # URL loading & text chunking
    ├── vectorstore/vectorstore.py   # FAISS vector store & retriever
    ├── state/rag_state.py           # LangGraph state schema
    ├── nodes/reactnode.py           # RAG nodes + ReAct agent
    └── graph_builder/graph_builder.py  # LangGraph workflow
```

## Setup

### 1. Clone and install dependencies

```bash
# Using uv (recommended)
uv venv
uv add -r requirements.txt

# Or using pip
pip install -r requirements.txt
```

### 2. Configure environment

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=sk-...
```

### 3. (Optional) Customize source URLs

Edit `src/config/config.py` to change `DEFAULT_URLS`, or populate `data/url.txt` with one URL per line.

## Running

### Streamlit app

```bash
streamlit run streamlit_app.py
```

### CLI

```bash
python main.py
```

## Configuration

All settings are in `src/config/config.py`:

| Setting         | Default                | Description                  |
| --------------- | ---------------------- | ---------------------------- |
| `LLM_MODEL`     | `openai:gpt-4o`        | LangChain model string       |
| `CHUNK_SIZE`    | `500`                  | Document chunk size (tokens) |
| `CHUNK_OVERLAP` | `50`                   | Overlap between chunks       |
| `DEFAULT_URLS`  | Lilian Weng blog posts | URLs to ingest at startup    |

## Requirements

- Python 3.10+
- OpenAI API key

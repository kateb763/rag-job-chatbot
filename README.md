# Job Posting RAG Chatbot

A local Retrieval-Augmented Generation (RAG) chatbot built with LangChain, Chroma, and Ollama. Ask natural language questions across 50 real job postings and get grounded, context-aware answers — all running locally with no API keys required.

## What It Does

- Loads job postings directly from a CSV dataset using LangChain's `CSVLoader`
- Chunks descriptions into a persistent vector database with metadata (title, company, location, salary)
- Embeds chunks using `nomic-embed-text` via Ollama
- Retrieves the most relevant chunks at query time using semantic similarity search
- Passes retrieved context to a local LLM (`llama3.2`) with a strict prompt to prevent hallucination
- Maintains chat history so follow-up questions are context-aware
- Displays retrieved chunks with source metadata (job title, company, location) so answers are fully traceable
- Handles errors gracefully — if Ollama is down or the DB is empty, the UI shows a clean error instead of crashing

## Architecture

```
gsearch_jobs.csv (2.3M row Kaggle dataset, capped at 50 for local dev)
    ↓ CSVLoader (description as content, title/company/location/salary as metadata)
Chunked Documents (800 chars, 150 overlap)
    ↓ OllamaEmbeddings (nomic-embed-text)
ChromaDB (persisted locally)
    ↓ similarity search (k=5)
Retrieved Chunks + Chat History
    ↓ Strict Prompt → Ollama (llama3.2)
Answer
```

## Tech Stack

| Component | Tool |
|---|---|
| Framework | LangChain |
| Vector Store | Chroma (local) |
| Embeddings | nomic-embed-text via Ollama |
| LLM | llama3.2 via Ollama |
| UI | Streamlit |
| Dataset | [Data Analyst Job Postings - Luke Barousse (Kaggle)](https://www.kaggle.com/datasets/lukebarousse/data-analyst-job-postings-google-search) |

## Why These Choices

**Local-first with Ollama** — no API keys, no cost, no data leaving your machine. Good default for any sensitive document use case.

**Chroma** — lightweight, file-based vector store that persists to disk. No server setup required, ideal for small-to-medium document sets.

**`nomic-embed-text`** — strong open-source embedding model that runs efficiently on CPU.

**CSVLoader over txt files** — loading directly from CSV is cleaner and more realistic than converting rows to individual txt files. Metadata columns (title, company, location, salary) are preserved automatically and surfaced in the UI alongside each retrieved chunk.

**Chunking strategy** — `RecursiveCharacterTextSplitter` with `chunk_size=800` and `chunk_overlap=150`, splitting on paragraph breaks first (`\n\n`) before falling back to sentences and words. This preserves semantic coherence within job description sections (responsibilities, requirements, etc.).

**Strict prompt design** — the LLM is explicitly instructed to only use information from retrieved context and respond with "Not mentioned in any of the job postings" if the answer isn't present. This reduces hallucination for factual Q&A use cases.

**50 row cap** — the Kaggle dataset has 2.3M rows. Capping at 50 for local development keeps ingestion fast while still demonstrating a realistic, diverse dataset. The pipeline itself is not limited to this size.

## Project Structure

```
RAG/
├── chroma_db/             # Persisted vector store (auto-generated)
├── ingest.py              # Load, chunk, embed, and store documents
├── rag_chain.py           # Retriever and LLM chain logic
├── app.py                 # Streamlit UI
└── README.md
```

## Setup

**Prerequisites:** [Ollama](https://ollama.com) installed and running.

```bash
# Pull required models
ollama pull nomic-embed-text
ollama pull llama3.2

# Install dependencies
pip install langchain langchain-community langchain-ollama langchain-text-splitters chromadb streamlit

# Download the dataset from Kaggle and place it in ~/Downloads/gsearch_jobs.csv
# https://www.kaggle.com/datasets/lukebarousse/data-analyst-job-postings-google-search

# Ingest documents into Chroma
python ingest.py

# Run the app
streamlit run app.py
```

## Re-ingesting Documents

If you change the dataset or ingestion settings, delete the existing vector store first to avoid duplicate chunks:

```bash
rm -rf ./chroma_db
python ingest.py
```

## Example Queries

**Factual retrieval:**
- "What companies are hiring data analysts?"
- "Which jobs are remote?"
- "Which jobs mention Python?"

**Cross-document reasoning:**
- "What skills are most commonly required?"
- "Which jobs include salary information?"
- "What is the salary range for data analyst roles?"

**Boundary testing (should return "Not mentioned in any of the job postings"):**
- "Which jobs offer free lunch?"
- "Do any companies offer unlimited PTO?"
- "What is the interview process like?"
# HR Policy Assistant

An agentic Retrieval-Augmented Generation (RAG) chatbot for answering company HR policy questions—covering leave, work-from-home (WFH), probation, notice periods, reimbursements, holidays, conduct, and exit processes.

Built with **LangChain**, **Pinecone**, **Jina Embeddings**, **Groq**, **Portkey AI** (optional gateway), **LangSmith** + **OpenEvals**, and **Streamlit**.

---

## Features

- **Agentic RAG**: A LangChain agent (`openai/gpt-oss-20b`) equipped with a `search_hr_policy` tool that retrieves the top-k relevant policy chunks from Pinecone.
- **Dual-Stage Safety Guardrails**: Input and output moderation powered by `openai/gpt-oss-safeguard-20b` on Groq to block prompt injections, requests for other employees' private data, PII leaks, unauthorized promises, and suspicious links/credentials.
- **Flexible LLM Routing**: Connects directly to Groq (`GROQ_API_KEY`) or routes requests through the Portkey AI gateway when `PORTKEY_API_KEY` is provided.
- **Observability & Evaluation**:
  - Automatic **LangSmith** tracing for every LLM call, tool call, and agent step.
  - Automated **LLM-as-a-Judge** evaluation (`evaluate.py`) using `openevals` to score **correctness** and **RAG groundedness** against a 10-question benchmark dataset (`hr-policy-qna`).
- **Interactive UI & CLI**:
  - **Streamlit** web app (`app.py`) with suggested questions and chat history.
  - **CLI** demo (`main.py`) for quick terminal testing.
- **Docker Support**: Containerized with `python:3.14-slim` and `uv`, with separate `app` and `eval` services in `docker-compose.yml`.

---

## How It Works

```text
User Question
   │
   ▼
Input Guardrail (openai/gpt-oss-safeguard-20b)
   │  ├─ Blocked ──► Safe refusal message
   │  └─ Safe
   ▼
LangChain Agent (openai/gpt-oss-20b via Groq / Portkey)
   │  └─ Calls search_hr_policy ──► Pinecone (jina-embeddings-v2-base-en, top_k=3)
   ▼
Output Guardrail (openai/gpt-oss-safeguard-20b)
   │  ├─ Blocked ──► Safe refusal message
   │  └─ Safe
   ▼
Final Answer
```

---

## Project Structure

```text
.
├── app.py                  # Streamlit chatbot web UI
├── main.py                 # CLI demo script
├── create_index.py         # One-time script to create the Pinecone serverless index
├── evaluate.py             # Runs LangSmith + OpenEvals correctness & groundedness eval
├── rag.ipynb               # Exploratory notebook
├── requirements.txt        # Python dependencies
├── Dockerfile              # Container image definition (Python 3.14 + uv)
├── docker-compose.yml      # App service (port 8501) and eval job (tools profile)
├── data/
│   └── hr_policy.txt       # Source HR policy knowledge base
└── hr_assistant/
    ├── config.py           # Centralized configuration, model names, and env vars
    ├── document_loader.py  # Loads raw policy text files
    ├── splitter.py         # Splits documents into overlapping chunks (500 / 60)
    ├── embeddings.py       # Jina embeddings client (jina-embeddings-v2-base-en)
    ├── vector_store.py     # Pinecone index management, upsert, and retriever
    ├── tools.py            # Wraps the retriever as the search_hr_policy tool
    ├── gateway.py          # Optional Portkey AI gateway LLM client
    ├── llm.py              # LLM factory (Portkey if configured, else Groq)
    ├── agent.py            # LangChain agent creation
    ├── guardrails.py       # Input/output safety classification
    ├── pipeline.py         # End-to-end RAG & guardrail orchestration
    ├── tracing.py          # LangSmith tracing status check
    ├── evaluation.py       # Dataset upload and OpenEvals evaluation runner
    └── logger.py           # Shared per-run logging to logs/
```

---

## Environment Variables

Create a `.env` file in the project root:

```env
# Required
GROQ_API_KEY=your_groq_api_key
JINA_API_KEY=your_jina_api_key
PINECONE_API_KEY=your_pinecone_api_key

# Pinecone (optional defaults shown)
PINECONE_INDEX_NAME=hr-policy-index
PINECONE_NAMESPACE=hr-policies

# Optional: Route LLM calls through Portkey AI Gateway
PORTKEY_API_KEY=your_portkey_api_key

# Optional: LangSmith Tracing & Evaluation
LANGSMITH_TRACING=true
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
LANGSMITH_API_KEY=your_langsmith_api_key
LANGSMITH_PROJECT=hr-policy-assistant
```

---

## Getting Started (Local)

### 1. Install Dependencies

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Create the Pinecone Index

Create the serverless index (`dimension=768`, `metric="cosine"`, `aws/us-east-1`):

```bash
python create_index.py
```

### 3. Run the Assistant

**Streamlit Web App:**

```bash
streamlit run app.py
```

Then open [http://localhost:8501](http://localhost:8501) in your browser. On the first run, `data/hr_policy.txt` is automatically chunked, embedded with Jina, and uploaded to your Pinecone namespace; subsequent runs reuse the existing vectors.

**CLI Demo:**

```bash
python main.py
```

### 4. Run Evaluation

Requires `LANGSMITH_API_KEY` to be set in `.env`:

```bash
python evaluate.py
```

This uploads the `hr-policy-qna` dataset (if not already present) to LangSmith and evaluates the agent on **correctness** and **groundedness**.

---

## Running with Docker

Build and start the Streamlit app on port `8501`:

```bash
docker compose up --build
```

Run the one-off evaluation job (configured under the `tools` profile):

```bash
docker compose run --rm eval
```

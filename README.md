# on-device-ai-assistant

# On-Device AI Campus Assistant

A fully local, offline Question-Answering assistant built for the **AICTE Model Curriculum for B.Tech in AI & Data Science** (157 pages). Zero paid APIs, zero cloud models—all document processing, embeddings, and generation stay 100% on the user's laptop.

## Tech Stack
- **Local LLM:** `llama3.2:3b` via [Ollama](https://ollama.com/)
- **Embeddings:** `nomic-embed-text` via Ollama
- **Vector Store:** `chromadb` (local persistent index)
- **PDF Parsing & Monitoring:** `pypdf`, `psutil`
- **Language:** Python 3.11+

## Prerequisites
1. **Python 3.11+** (on Windows, check **"Add Python to PATH"** during installation).
2. **Ollama** installed from [ollama.com/download](https://ollama.com/download).

## Run in Under 10 Minutes
1. **Clone the repository:**
   ```bash
   git clone [https://github.com/](https://github.com/)<SumitKumar-990>/on-device-ai-assistant.git
   cd on-device-ai-assistant

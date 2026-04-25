## garak-rag (local MVP)

Local MVP that generates a **security report for an AI tool** by combining:

- **Retrieved risk knowledge (RAG)** from a tiny built-in dataset
- **Observed vulnerabilities** from (simulated or loaded) **garak** results (JSON)
- **Local LLM generation** via **Ollama**

### Requirements

- macOS (CPU)
- Python 3.11+
- Ollama (optional but recommended for full report narrative)

### Setup

Create a virtualenv and install deps:

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install -U pip
./.venv/bin/python -m pip install -U -r requirements.txt
```

### Run

```bash
./.venv/bin/python rag_security_assessment.py
```

### Run with Ollama (small model)

In one terminal:

```bash
ollama serve
```

In another terminal:

```bash
ollama pull llama3.2:1b
OLLAMA_MODEL="llama3.2:1b" ./\.venv/bin/python rag_security_assessment.py
```

### Notes

- The script prints debugging info (retrieval results + similarity, garak JSON, computed scores).
- If Ollama isn’t reachable, the script returns a deterministic fallback report template.


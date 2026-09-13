# Summarizer Agent (self-hosted)

An API + simple web UI that summarizes text or uploaded files (PDF, DOCX, TXT, MD)
using a locally hosted LLM via [Ollama](https://ollama.com). No external API calls,
no API keys — the model runs on your machine.

## How it works

```
Browser (static/index.html)
    │  paste text / drop file
    ▼
FastAPI (app/main.py)
    │  extract text if file (app/parser.py)
    │  chunk if long, map-reduce summarize (app/summarizer.py)
    ▼
Ollama (localhost:11434)  ← the actual model, running locally
```

## 1. Install Ollama and pull a model

Windows / Mac / Linux installers: https://ollama.com/download

Once installed, pull a model (pick one that fits your RAM/GPU):

```bash
ollama pull llama3.1:8b      # good default, needs ~8GB RAM
# or a lighter option:
ollama pull qwen2.5:3b       # faster, lower quality, ~4GB RAM
```

Ollama runs as a background service after install. Check it's up:

```bash
curl http://localhost:11434/api/tags
```

## 2. Install Python dependencies

```bash
cd summarizer-agent
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux

python -m pip install -r requirements.txt
```

## 3. Run the server

```bash
python -m uvicorn app.main:app --reload --port 8000
```

Open **http://localhost:8000** — paste text or drop a file, pick a summary length, hit Summarize.

## Configuration

Environment variables (optional):

| Variable        | Default            | Purpose                              |
|-----------------|---------------------|---------------------------------------|
| `OLLAMA_HOST`   | `http://localhost:11434` | Where Ollama is running          |
| `OLLAMA_MODEL`  | `llama3.1:8b`       | Which pulled model to use             |

Example:
```bash
set OLLAMA_MODEL=qwen2.5:3b   # Windows
python -m uvicorn app.main:app --reload --port 8000
```

## API reference

**POST `/api/summarize/text`**
```json
{ "text": "...", "length": "short" | "medium" | "long" }
```

**POST `/api/summarize/file`** (multipart/form-data)
- `file`: the file (.pdf, .docx, .txt, .md)
- `length`: "short" | "medium" | "long"

Both return:
```json
{ "summary": "...", "chunks_used": 1, "input_chars": 1234 }
```

## Notes on long documents

Text longer than ~8000 characters is split into chunks, each summarized
independently ("map"), then those summaries are combined into one final
summary ("reduce"). This keeps things within the model's context window
regardless of document length.

## Scaling up later

- Swap Ollama for **vLLM** if you get access to a real GPU and want higher throughput.
- Add a job queue (e.g. Redis + RQ) if you need to handle concurrent large-document
  requests without blocking.
- Add auth (API key header) before exposing this beyond localhost.

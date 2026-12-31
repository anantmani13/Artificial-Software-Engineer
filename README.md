---
title: Artificial Software Engineer
emoji: 🤖
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# Artificial Software Engineer

An agentic AI app builder (mini Lovable) built with Python, LangGraph, LangChain, Gemini, Playwright, Chainlit, FastMCP, and Pinecone.

## Architecture

```text
User Request
     │
     ▼
  Planner ──► Human Approval (interrupt)
     ▲               │
     └── feedback ───┼── approve
                     ▼
          Retrieval (Phase 7: none / basic / CRAG + Self-RAG via Pinecone)
                     ▼
                   Coder ──► outputs/<project-name>/index.html
                     ▼
             Tester (Playwright headless browser + screenshot)
               │          ▲
      fail ────▼          │ (max 3 attempts)
            Debugger ─────┘
               │
      pass ────▼
      Self-RAG Output Alignment Check (when rag_mode=crag_self_rag)
               ▼
         Critic Agent (Phase 8: visual screenshot review, optional)
               ▼
     Save Passing App to Skill Memory (Pinecone)
               ▼
              END
```

## Setup

1. Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   playwright install chromium
   ```
3. Configure `.env`:
   ```powershell
   Copy-Item .env.example .env
   ```
   Fill in `GOOGLE_API_KEY` (required), and optionally `PINECONE_API_KEY`, `MODEL_NAME` (default: `gemini-4-hydrogen`), and `THINKING_LEVEL` (default: `MEDIUM`).

## Usage

### CLI
```powershell
python main.py                                # Full build + Playwright test + chat edits
python main.py --resume                       # Resume the most recent interrupted build
python main.py --resume <thread_id>           # Resume a specific checkpoint thread
python main.py --no-test                      # Planner + Coder only
python main.py --rag-mode crag_self_rag       # Enable Pinecone CRAG + Self-RAG memory
python main.py --critic                       # Enable visual Critic agent
```

### Eval Suite & Comparison Table
```powershell
python -m evals.run_eval --name no_rag --rag-mode none
python -m evals.run_eval --name basic_rag --rag-mode basic
python -m evals.run_eval --name crag_self_rag --rag-mode crag_self_rag
python -m evals.run_eval --name crag_critic --rag-mode crag_self_rag --critic
python -m evals.compare
```
Runs save incrementally to `evals/results/<name>.jsonl` and resume automatically if interrupted.

### Current Measured Eval Results

| Run | Prompts | Build Success | Functional Pass | Fix Rate | Avg Time (s) | Total Tokens |
|---|---:|---:|---:|---:|---:|---:|
| `smoke_no_rag` | 1 | 100.0% | 100.0% | 0.0% | 110.97 | 18033 |

### Chainlit UI
```powershell
.\ui.bat            # Activates .venv and launches Chainlit
```
*(Or manually: `chainlit run app.py -w`)*
Includes live per-agent steps, a settings panel (`RAG Mode`, `Critic`), inline screenshot/file preview, `/versions`, `/restore <n>`, and `/diff <v1> <v2>`.

### FastMCP Server for Claude Desktop
```powershell
python mcp_server.py
```
Copy `claude_desktop_config.example.json` into your Claude Desktop config file (`%APPDATA%\Claude\claude_desktop_config.json`) to expose:
- **Tools:** `build_app` (async `job_id`), `check_status`, `edit_app` (async `job_id`), `get_preview`, `list_apps`, `restore_version`
- **Resource:** `app://{job_id}/html` (full untruncated `index.html`)

### Seed Pinecone Skill Memory
```powershell
python seed_skills.py
```

## Deploy (Share With Anyone)

The repo includes a ready-to-use `Dockerfile` (Chainlit + Playwright Chromium on port `7860`).

### Hugging Face Spaces (Free Docker Hosting)
1. Create a new Space on Hugging Face → SDK: **Docker**.
2. Connect/push this GitHub repo.
3. Add **Secrets** in Space Settings: `GOOGLE_API_KEY` (required), plus optional `PINECONE_API_KEY`, `MODEL_NAME`, `FALLBACK_MODELS`, `THINKING_LEVEL`.
4. Anyone can open your public Space URL and build apps right in the browser.

*(The same `Dockerfile` works directly on **Render**, **Railway**, or locally via `docker build -t ase . && docker run -p 7860:7860 --env-file .env ase`.)*

## Run Tests

```powershell
python -m pytest -v
```

## Roadmap

- [x] **Phase 1:** Planner and Coder (`outputs/<project-name>/index.html`)
- [x] **Phase 2:** Tester (Playwright), Debugger, and fix loop (max 3 attempts)
- [x] **Phase 3:** Eval suite (30 prompts, metrics, resumable JSONL runs)
- [x] **Phase 4:** Chainlit UI (`app.py`)
- [x] **Phase 5:** FastMCP server (`mcp_server.py`) for Claude Desktop
- [x] **Phase 6:** Chat editing and version history with LangGraph SQLite checkpoints
- [x] **Phase 7:** Retrieval subgraph (`src/vector_store.py` + `src/agents/retrieval.py`: no RAG, basic RAG, CRAG + Self-RAG)
- [x] **Phase 8:** Critic agent (`src/agents/critic.py`) toggled by `ENABLE_CRITIC` / `--critic`

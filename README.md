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

### CLI (Phases 1, 2, 6, 7, 8)
```powershell
python main.py                                # Full build + Playwright test + chat edits
python main.py --no-test                      # Phase 1 only (Planner + Coder)
python main.py --rag-mode crag_self_rag       # Enable Pinecone CRAG + Self-RAG memory
python main.py --critic                       # Enable visual Critic agent
```

### Eval Suite (Phase 3)
```powershell
python -m evals.run_eval --name no_rag --rag-mode none
python -m evals.run_eval --name basic_rag --rag-mode basic
python -m evals.run_eval --name crag_self_rag --rag-mode crag_self_rag
python -m evals.run_eval --name crag_critic --rag-mode crag_self_rag --critic
```
Runs save incrementally to `evals/results/<name>.jsonl` and resume automatically if interrupted.

### Chainlit UI (Phase 4)
```powershell
chainlit run app.py -w
```

### FastMCP Server for Claude Desktop (Phase 5)
```powershell
python mcp_server.py
```
Copy `claude_desktop_config.example.json` into your Claude Desktop config file (`%APPDATA%\Claude\claude_desktop_config.json`) to expose `build_app`, `check_status`, `edit_app`, and `get_preview`.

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

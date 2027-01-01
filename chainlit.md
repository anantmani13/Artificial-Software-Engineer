
# Artificial Software Engineer

Build complete, self-contained websites and web apps with a hybrid **Groq + Gemini 4** agent team.

### How It Works
- **Planner (Groq `openai/gpt-oss-120b`, ~2s)** — designs features, acceptance tests, palette, and inline SVG/Canvas visuals (waits for your approval)
- **Skill Memory (Pinecone + DuckDuckGo)** — `basic` by default (0 extra LLM calls); switch to `crag`, `self_rag`, or `crag_self_rag` anytime in **Settings**
- **Coder (Gemini 4)** — generates a polished, responsive `index.html` with zero external CDNs
- **Tester & Debugger (Playwright Chromium)** — runs real browser checks and auto-fixes failures (up to 3 attempts)
- **Visual Critic (optional)** — reviews the screenshot with Gemini Vision and refines spacing/contrast/layout

### Tips
- **Settings icon:** toggle **Mode** (`Build App` vs `Ask / Retrieve Only`), **RAG Mode**, and **Visual Critic**
- **Paperclip icon:** attach a `.txt`/`.md`/`.pdf` spec, an existing `.html` file to edit/fix, or a UI mockup screenshot (`.png`/`.jpg`)
- **Commands:** `/resume` · `/search <question>` · `/apps` · `/versions` · `/restore <n>` · `/diff <v1> <v2>`
- **Persistence:** sign in with **GitHub** to save chat history in Supabase Postgres and generated apps (100 MB+) in Supabase Storage

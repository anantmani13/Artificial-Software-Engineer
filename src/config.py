"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

DEFAULT_MODEL = "gemini-4-hydrogen"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
DATA_DIR = PROJECT_ROOT / "data"
CHECKPOINT_DB = DATA_DIR / "checkpoints.sqlite"
EVAL_RESULTS_DIR = PROJECT_ROOT / "evals" / "results"


def get_model_name() -> str:
    """Return the configured Gemini model name."""
    return os.getenv("MODEL_NAME", DEFAULT_MODEL).strip() or DEFAULT_MODEL


def get_fallback_models() -> list[str]:
    """Return ordered fallback Gemini models used when primary hits daily quota."""
    raw = os.getenv(
        "FALLBACK_MODELS",
        "gemini-4-helium,gemini-4-neon,gemini-4-carbon,gemini-3.8-flash",
    )
    return [m.strip() for m in raw.split(",") if m.strip()]


def get_groq_api_key() -> str:
    """Return GROQ_API_KEY if configured, else empty string."""
    return os.getenv("GROQ_API_KEY", "").strip()


def get_groq_model() -> str:
    """Return configured Groq model name."""
    return os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip() or "openai/gpt-oss-120b"


def get_google_api_key() -> str:
    """Return GOOGLE_API_KEY or raise a clear error if missing."""
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        raise RuntimeError(
            "GOOGLE_API_KEY is not set. Copy .env.example to .env and add your Gemini API key."
        )
    return api_key


def get_pinecone_api_key() -> str:
    """Return PINECONE_API_KEY (or empty string if not configured)."""
    key = os.getenv("PINECONE_API_KEY", "").strip()
    if key == "your_pinecone_api_key_here":
        return ""
    return key


def get_pinecone_index_name() -> str:
    """Return the Pinecone index name."""
    return os.getenv("PINECONE_INDEX_NAME", "ase-skill-memory").strip() or "ase-skill-memory"


def get_pinecone_cloud() -> str:
    return os.getenv("PINECONE_CLOUD", "aws").strip() or "aws"


def get_pinecone_region() -> str:
    return os.getenv("PINECONE_REGION", "us-east-1").strip() or "us-east-1"


def get_rag_mode() -> str:
    """Return RAG mode: 'none', 'basic', 'crag', 'self_rag', or 'crag_self_rag'."""
    mode = os.getenv("RAG_MODE", "crag").strip().lower()
    return mode if mode in {"none", "basic", "crag", "self_rag", "crag_self_rag"} else "crag"


def is_fast_mode() -> bool:
    """Return True to prefer Groq for Coder/Debugger (much faster when no image is attached)."""
    return os.getenv("FAST_MODE", "false").strip().lower() in {"1", "true", "yes", "on"}


def is_critic_enabled() -> bool:
    """Return True if the visual Critic agent is enabled."""
    return os.getenv("ENABLE_CRITIC", "false").strip().lower() in {"1", "true", "yes", "on"}


def get_thinking_level() -> str:
    """Return configured Gemini thinking level: LOW, MEDIUM, HIGH, or XHIGH."""
    level = os.getenv("THINKING_LEVEL", "MEDIUM").strip().upper()
    return level if level in {"LOW", "MEDIUM", "HIGH", "XHIGH"} else "MEDIUM"


def get_max_debug_attempts() -> int:
    """Return maximum Debugger retry attempts."""
    raw = os.getenv("MAX_DEBUG_ATTEMPTS", "1").strip()
    try:
        return max(1, int(raw))
    except ValueError:
        return 1


def get_database_url() -> str:
    """Return Postgres DATABASE_URL for persistent Chainlit chat history (optional)."""
    return os.getenv("DATABASE_URL", "").strip()


def get_supabase_url() -> str:
    return os.getenv("SUPABASE_URL", "").strip()


def get_supabase_service_key() -> str:
    return os.getenv("SUPABASE_SERVICE_KEY", "").strip()


def get_supabase_bucket() -> str:
    return os.getenv("SUPABASE_BUCKET", "ase-apps").strip() or "ase-apps"


def is_oauth_configured() -> bool:
    """Return True if GitHub or Google OAuth credentials + auth secret are set."""
    has_secret = bool(os.getenv("CHAINLIT_AUTH_SECRET", "").strip())
    has_github = bool(
        os.getenv("OAUTH_GITHUB_CLIENT_ID", "").strip()
        and os.getenv("OAUTH_GITHUB_CLIENT_SECRET", "").strip()
    )
    has_google = bool(
        os.getenv("OAUTH_GOOGLE_CLIENT_ID", "").strip()
        and os.getenv("OAUTH_GOOGLE_CLIENT_SECRET", "").strip()
    )
    return has_secret and (has_github or has_google)

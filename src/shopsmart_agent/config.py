"""All runtime settings in one place, read from environment variables (and `.env`).

Settings are read when `get_settings()` is called, not at import time, so tests can
change environment variables and get fresh values.
"""
import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    agent_model: str            # model the agent runs on
    eval_model: str             # model DeepEval uses as the judge
    app_env: str                # "test" = in-memory data, "sqlite" = database
    db_path: str                # SQLite file used when app_env == "sqlite"
    reasoning_effort: str | None
    temperature: float | None
    retriever: str              # "keyword" | "semantic" | "hybrid" (RAG search method)
    embedding_model: str        # OpenAI embeddings model for semantic/hybrid search
    rag_min_score: float        # semantic matches below this similarity are dropped
    rag_similarity_margin: float | None  # extra policies kept only if this close to the best


def get_settings() -> Settings:
    temp = os.getenv("AGENT_TEMPERATURE")
    return Settings(
        agent_model=os.getenv("AGENT_MODEL", "gpt-5.6-luna"),
        eval_model=os.getenv("EVAL_MODEL", "gpt-5.6-terra"),
        app_env=os.getenv("APP_ENV", "test"),
        db_path=os.getenv("DB_PATH", "shopsmart.db"),
        reasoning_effort=os.getenv("AGENT_REASONING_EFFORT") or None,
        temperature=float(temp) if temp not in (None, "") else None,
        retriever=os.getenv("RETRIEVER", "hybrid"),
        embedding_model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
        rag_min_score=float(os.getenv("RAG_MIN_SCORE", "0.25")),
        rag_similarity_margin=_margin(os.getenv("RAG_SIMILARITY_MARGIN", "0.10")),
    )


def _margin(raw: str) -> float | None:
    """RAG_SIMILARITY_MARGIN: a number, or 'off' to always return the top 3 policies."""
    return None if raw.strip().lower() in {"", "off", "none"} else float(raw)

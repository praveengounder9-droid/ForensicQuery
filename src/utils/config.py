"""Central configuration and secure API key resolution for ForensicQuery."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
DATASET_DIR = DATA_DIR / "ForensicQuery_Dataset"
DOCUMENTS_DIR = DATASET_DIR / "documents"
STRUCTURED_DATA_DIR = DATASET_DIR / "structured_data"
EVALUATION_DIR = DATASET_DIR / "evaluation"
ML_SPLITS_DIR = DATASET_DIR / "ml_splits"
UPLOADS_DIR = DATA_DIR / "uploads"
VECTOR_STORE_DIR = PROJECT_ROOT / "vector_store"

DEFAULT_CASE_ID = "FQ-2026-001"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
AVAILABLE_GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.1-flash-lite",
    "gemini-2.5-pro",
]

# Chunking defaults (word-based approximation of ~400-700 tokens)
DEFAULT_CHUNK_SIZE_WORDS = 220
DEFAULT_CHUNK_OVERLAP_WORDS = 45

# Retrieval defaults
DEFAULT_TOP_K = 6
DEFAULT_MIN_SIMILARITY = 0.22
DEFAULT_TIME_WINDOW_MINUTES = 30

# Quota protection for public demo
DEFAULT_SESSION_MAX_LLM_CALLS = 30


@dataclass(frozen=True)
class SecretStatus:
    """Represents API key availability without ever storing or exposing the key value."""

    configured: bool
    source: str
    message: str


def _read_key_from_toml(path: Path, key_name: str = "GEMINI_API_KEY") -> Optional[str]:
    """Safely inspect a TOML secrets file for key_name without logging its value."""
    try:
        if not path.is_file():
            return None
        data = tomllib.loads(path.read_text(encoding="utf-8-sig"))
        val = data.get(key_name)
        if isinstance(val, str) and val.strip():
            return val.strip()
    except Exception:
        return None
    return None


def _candidate_secret_files() -> list[tuple[Path, str]]:
    """Return local fallback secret file paths (including Windows .toml.txt if saved via Notepad)."""
    roots = [
        (PROJECT_ROOT / ".streamlit", "workspace .streamlit"),
        (Path.home() / ".streamlit", "user home .streamlit"),
        (PROJECT_ROOT.parent / ".streamlit", "parent .streamlit"),
    ]
    candidates: list[tuple[Path, str]] = []
    for folder, label in roots:
        candidates.append((folder / "secrets.toml", f"{label}/secrets.toml"))
        candidates.append((folder / "secrets.toml.txt", f"{label}/secrets.toml.txt"))
    return candidates


def get_gemini_api_key() -> Optional[str]:
    """Resolve GEMINI_API_KEY securely from Streamlit secrets or local fallback files.

    Resolution order:
    1. Streamlit ``st.secrets["GEMINI_API_KEY"]`` (works on Streamlit Community Cloud,
       ``<project>/.streamlit/secrets.toml``, and ``%USERPROFILE%\\.streamlit\\secrets.toml``).
    2. Local Streamlit secrets TOML files (``<project>/.streamlit/secrets.toml``,
       ``%USERPROFILE%\\.streamlit\\secrets.toml``, and ``<project_parent>/.streamlit/secrets.toml``
       to support ``D:\\Users\\kerat\\Downloads\\.streamlit\\secrets.toml``).
    3. ``GEMINI_API_KEY`` environment variable (useful for CI/headless pytest if explicitly set).

    Never logs, prints, or returns the secret inside error messages.
    """
    # 1. Primary: Streamlit secrets
    try:
        import streamlit as st

        if "GEMINI_API_KEY" in st.secrets:
            val = st.secrets["GEMINI_API_KEY"]
            if isinstance(val, str) and val.strip():
                return val.strip()
    except Exception:
        pass

    # 2. Fallback: standard & parent .streamlit/secrets.toml locations (useful in CLI/tests
    # or when secrets.toml sits one directory above the workspace folder)
    for path, _ in _candidate_secret_files():
        val = _read_key_from_toml(path, "GEMINI_API_KEY")
        if val:
            return val

    # 3. Environment variable fallback
    env_val = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_val:
        return env_val

    return None


def get_secret_status() -> SecretStatus:
    """Return a non-sensitive diagnostic status describing whether GEMINI_API_KEY is configured."""
    try:
        import streamlit as st

        if "GEMINI_API_KEY" in st.secrets and str(st.secrets["GEMINI_API_KEY"]).strip():
            return SecretStatus(
                configured=True,
                source="Streamlit secrets (st.secrets)",
                message="GEMINI_API_KEY is configured via Streamlit secrets.",
            )
    except Exception:
        pass

    for path, label in _candidate_secret_files():
        if _read_key_from_toml(path, "GEMINI_API_KEY"):
            return SecretStatus(
                configured=True,
                source=label,
                message=f"GEMINI_API_KEY is configured via {label}.",
            )

    if os.environ.get("GEMINI_API_KEY", "").strip():
        return SecretStatus(
            configured=True,
            source="environment variable",
            message="GEMINI_API_KEY is configured via environment variable.",
        )

    return SecretStatus(
        configured=False,
        source="missing",
        message=(
            "GEMINI_API_KEY is not configured. Add `GEMINI_API_KEY = \"...\"` to "
            "`%USERPROFILE%\\.streamlit\\secrets.toml` (local) or Streamlit Community Cloud "
            "App Secrets (deployed). Retrieval, timeline, and entity analysis remain available."
        ),
    )


def ensure_runtime_dirs() -> None:
    """Create writable runtime directories if they do not exist."""
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)

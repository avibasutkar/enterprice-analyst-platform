"""
session_store.py
----------------
Lightweight serverless-friendly session persistence using an in-memory LRU
cache backed by pickle files in `/tmp` (or local `sessions/`) so multi-step
workflows survive across requests on warm Vercel Fluid Compute instances.
"""

import os
import re
import uuid
import pickle
from collections import OrderedDict

from src.utils import ensure_dir, get_writable_path

_UUID_PATTERN = re.compile(r"^[a-f0-9]{32}$")
_MAX_MEM_SESSIONS = 4
_MEMORY_CACHE: "OrderedDict[str, dict]" = OrderedDict()


class SessionNotFoundError(KeyError):
    """Raised when a session ID does not exist or has expired."""


def _validate_session_id(session_id: str) -> str:
    if not isinstance(session_id, str) or not _UUID_PATTERN.match(session_id):
        raise SessionNotFoundError("Invalid or expired session ID.")
    return session_id


def _session_file_path(session_id: str) -> str:
    safe_id = _validate_session_id(session_id)
    sessions_dir = get_writable_path("sessions")
    ensure_dir(sessions_dir)
    return os.path.join(sessions_dir, f"{safe_id}.pkl")


def _cache_in_memory(session_id: str, data: dict) -> None:
    if session_id in _MEMORY_CACHE:
        _MEMORY_CACHE.move_to_end(session_id)
    _MEMORY_CACHE[session_id] = data
    while len(_MEMORY_CACHE) > _MAX_MEM_SESSIONS:
        _MEMORY_CACHE.popitem(last=False)


def create_session(initial_data: dict) -> str:
    """Create a new session, persist it to disk + LRU cache, and return its ID."""
    session_id = uuid.uuid4().hex
    save_session(session_id, initial_data)
    return session_id


def save_session(session_id: str, data: dict) -> None:
    """Persist session state in memory and in the writable temp directory."""
    path = _session_file_path(session_id)
    _cache_in_memory(session_id, data)
    with open(path, "wb") as f:
        pickle.dump(data, f)


def load_session(session_id: str) -> dict:
    """Load session state from memory or disk, raising SessionNotFoundError if absent."""
    safe_id = _validate_session_id(session_id)
    if safe_id in _MEMORY_CACHE:
        _MEMORY_CACHE.move_to_end(safe_id)
        return _MEMORY_CACHE[safe_id]

    path = _session_file_path(safe_id)
    if not os.path.exists(path):
        raise SessionNotFoundError(
            "Analysis session expired or not found on this serverless instance."
        )

    with open(path, "rb") as f:
        data = pickle.load(f)
    _cache_in_memory(safe_id, data)
    return data

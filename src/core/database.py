"""Centralized database connection management for the AI Cognitive Partner V2.

Eliminates duplicated ``sqlite3.connect()`` logic across modules by providing
a single connection factory. All modules that need a SQLite connection should
use :func:`connect` instead of creating their own ``_conn()`` helper.

Connections are configured consistently:
  - ``row_factory = sqlite3.Row`` for dict-like row access
  - ``timeout = 30`` seconds for lock contention
  - ``PRAGMA foreign_keys = ON`` for referential integrity
  - ``PRAGMA journal_mode = WAL`` for concurrent read/write safety

This module does NOT own any database file path. The caller supplies the
path, preserving the existing demo/production dual-database architecture.
"""

import logging
import sqlite3
from pathlib import Path
from typing import Optional

from src.core.config import data_dir
from src.core.exceptions import DatabaseError

logger = logging.getLogger(__name__)


# Default connection timeout in seconds
DEFAULT_TIMEOUT = 30


def connect(db_path: str, timeout: int = DEFAULT_TIMEOUT) -> sqlite3.Connection:
    """Open a consistently configured SQLite connection.

    Args:
        db_path: Path to the SQLite database file.
        timeout: Connection timeout in seconds for lock contention.

    Returns:
        A configured ``sqlite3.Connection``.

    Raises:
        DatabaseError: If the connection cannot be opened.
    """
    try:
        resolved = Path(db_path)
        # Ensure the parent directory exists
        resolved.parent.mkdir(parents=True, exist_ok=True)

        conn = sqlite3.connect(str(resolved), timeout=timeout)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        return conn
    except sqlite3.Error as exc:
        logger.error("Failed to open database connection to %s: %s", db_path, exc)
        raise DatabaseError(
            f"Could not open database connection: {exc}",
            code="db_connection_failed",
            details={"db_path": str(db_path)},
        ) from exc


def production_db_path() -> str:
    """Return the production SQLite database path from configuration."""
    return str(data_dir() / "local_memory.db")


def demo_db_path() -> str:
    """Return the demo SQLite database path.

    Reads the ``ACP_DEMO_DATA_DIR`` environment variable if set, falling
    back to ``<project_root>/data/demo/local_memory_demo.db``.
    """
    import os
    from pathlib import Path

    _project_root = Path(__file__).resolve().parents[2]
    demo_data_dir = Path(
        os.getenv("ACP_DEMO_DATA_DIR", str(_project_root / "data" / "demo"))
    ).resolve()
    demo_data_dir.mkdir(parents=True, exist_ok=True)
    return str(demo_data_dir / "local_memory_demo.db")


def demo_faiss_path() -> str:
    """Return the demo FAISS index path."""
    import os
    from pathlib import Path

    _project_root = Path(__file__).resolve().parents[2]
    demo_data_dir = Path(
        os.getenv("ACP_DEMO_DATA_DIR", str(_project_root / "data" / "demo"))
    ).resolve()
    demo_data_dir.mkdir(parents=True, exist_ok=True)
    return str(demo_data_dir / "faiss_index_demo.bin")


class DatabaseConnection:
    """Context-managed database connection.

    Usage::

        with DatabaseConnection(db_path) as conn:
            conn.execute("SELECT ...")

    The connection is committed on success and rolled back on exception.
    """

    def __init__(self, db_path: str, timeout: int = DEFAULT_TIMEOUT):
        self.db_path = db_path
        self.timeout = timeout
        self.conn: Optional[sqlite3.Connection] = None

    def __enter__(self) -> sqlite3.Connection:
        self.conn = connect(self.db_path, timeout=self.timeout)
        return self.conn

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self.conn is None:
            return
        try:
            if exc_type is not None:
                self.conn.rollback()
            else:
                self.conn.commit()
        finally:
            self.conn.close()
            self.conn = None

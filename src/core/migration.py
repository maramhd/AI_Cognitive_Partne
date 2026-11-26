"""Database migration mechanism for the AI Cognitive Partner V2.

Provides a versioned, transactional migration system with:
  - Migration history tracking (schema_migrations table)
  - Explicit migration ordering
  - Transactional execution where SQLite supports it
  - Backup and rollback strategy
  - Idempotency checks
  - Schema version validation

Migrations are NOT applied automatically on application startup. They must
be executed explicitly, and never against the production database without
explicit approval.

Usage::

    from src.core.migration import MigrationManager, Migration

    migrations = [
        Migration(
            version="001",
            description="Add UNIQUE constraint on users.username",
            up_sql="CREATE UNIQUE INDEX IF NOT EXISTS idx_users_username_unique ON users(username)",
            down_sql="DROP INDEX IF EXISTS idx_users_username_unique",
        ),
    ]

    manager = MigrationManager(db_path, migrations)
    manager.migrate()  # applies pending migrations
"""

import logging
import os
import shutil
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from src.core.database import connect
from src.core.exceptions import DatabaseError

logger = logging.getLogger(__name__)

MIGRATIONS_TABLE = "schema_migrations"


@dataclass(frozen=True)
class Migration:
    """A single database migration.

    Attributes:
        version: Unique version identifier (e.g. "001", "002"). Must sort
            lexicographically in the desired application order.
        description: Human-readable description of the migration.
        up_sql: SQL to apply the migration. May contain multiple statements
            separated by semicolons.
        down_sql: SQL to roll back the migration, or None if not reversible.
        backup_before: If True, a backup of the database is made before
            applying this migration.
    """
    version: str
    description: str
    up_sql: str
    down_sql: Optional[str] = None
    backup_before: bool = False


class MigrationManager:
    """Manages versioned database migrations.

    Args:
        db_path: Path to the SQLite database.
        migrations: List of Migration objects, ordered by version.
    """

    def __init__(self, db_path: str, migrations: List[Migration]):
        self.db_path = db_path
        self.migrations = sorted(migrations, key=lambda m: m.version)
        self._version_map = {m.version: m for m in self.migrations}

    # ------------------------------------------------------------------
    # Migration history table
    # ------------------------------------------------------------------

    def _ensure_history_table(self, conn: sqlite3.Connection) -> None:
        conn.execute(
            f"""CREATE TABLE IF NOT EXISTS {MIGRATIONS_TABLE} (
                version TEXT PRIMARY KEY,
                description TEXT NOT NULL,
                applied_at TEXT NOT NULL
            )"""
        )

    def _applied_versions(self, conn: sqlite3.Connection) -> set:
        self._ensure_history_table(conn)
        rows = conn.execute(
            f"SELECT version FROM {MIGRATIONS_TABLE}"
        ).fetchall()
        return {row["version"] for row in rows}

    # ------------------------------------------------------------------
    # Backup
    # ------------------------------------------------------------------

    def _backup(self) -> str:
        """Create a timestamped backup of the database.

        Returns the backup file path.
        """
        backup_dir = Path(self.db_path).parent / "backups"
        backup_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = backup_dir / f"{Path(self.db_path).stem}_{ts}.db.bak"
        shutil.copy2(self.db_path, str(backup_path))
        logger.info("Database backup created: %s", backup_path)
        return str(backup_path)

    # ------------------------------------------------------------------
    # Migration execution
    # ------------------------------------------------------------------

    def get_current_version(self) -> Optional[str]:
        """Return the highest applied migration version, or None."""
        if not Path(self.db_path).exists():
            return None
        with connect(self.db_path) as conn:
            applied = self._applied_versions(conn)
            if not applied:
                return None
            return max(applied)

    def get_pending_migrations(self) -> List[Migration]:
        """Return migrations that have not yet been applied."""
        if not Path(self.db_path).exists():
            return list(self.migrations)
        with connect(self.db_path) as conn:
            applied = self._applied_versions(conn)
            return [m for m in self.migrations if m.version not in applied]

    def migrate(self, target_version: Optional[str] = None) -> List[str]:
        """Apply pending migrations up to target_version (or all).

        Args:
            target_version: Optional version to migrate to. If None,
                applies all pending migrations.

        Returns:
            List of version strings that were applied.

        Raises:
            DatabaseError: If a migration fails or target version is invalid.
        """
        if target_version is not None and target_version not in self._version_map:
            raise DatabaseError(
                f"Unknown migration version: {target_version}",
                code="unknown_migration_version",
            )

        pending = self.get_pending_migrations()
        if target_version is not None:
            pending = [m for m in pending if m.version <= target_version]

        if not pending:
            logger.info("No pending migrations to apply.")
            return []

        applied_versions: List[str] = []

        with connect(self.db_path) as conn:
            for migration in pending:
                logger.info(
                    "Applying migration %s: %s",
                    migration.version, migration.description,
                )
                if migration.backup_before and Path(self.db_path).exists():
                    self._backup()

                try:
                    # Execute the migration SQL within a transaction
                    conn.executescript(migration.up_sql)

                    # Record the migration
                    conn.execute(
                        f"""INSERT INTO {MIGRATIONS_TABLE}
                           (version, description, applied_at)
                           VALUES (?, ?, ?)""",
                        (
                            migration.version,
                            migration.description,
                            datetime.now().isoformat(),
                        ),
                    )
                    conn.commit()
                    applied_versions.append(migration.version)
                    logger.info(
                        "Migration %s applied successfully.",
                        migration.version,
                    )
                except Exception as exc:
                    conn.rollback()
                    logger.error("Migration %s failed: %s", migration.version, exc)
                    raise DatabaseError(
                        f"Migration {migration.version} failed: {exc}",
                        code="migration_failed",
                        details={"version": migration.version},
                    ) from exc

        return applied_versions

    def rollback(self, target_version: Optional[str] = None) -> List[str]:
        """Roll back migrations down to target_version.

        Rolls back all migrations with version > target_version. If
        target_version is None, rolls back the most recent migration only.

        Only migrations with a down_sql can be rolled back.

        Returns:
            List of version strings that were rolled back.

        Raises:
            DatabaseError: If a migration cannot be rolled back.
        """
        if not Path(self.db_path).exists():
            return []

        with connect(self.db_path) as conn:
            applied = self._applied_versions(conn)

        # Determine which to roll back
        to_rollback = sorted(
            [v for v in applied if v in self._version_map],
            reverse=True,
        )
        if target_version is not None:
            to_rollback = [v for v in to_rollback if v > target_version]

        rolled_back: List[str] = []

        for version in to_rollback:
            migration = self._version_map[version]
            if migration.down_sql is None:
                raise DatabaseError(
                    f"Migration {version} is not reversible (no down_sql).",
                    code="migration_not_reversible",
                )

            logger.info(
                "Rolling back migration %s: %s",
                migration.version, migration.description,
            )

            with connect(self.db_path) as conn:
                try:
                    conn.executescript(migration.down_sql)
                    conn.execute(
                        f"DELETE FROM {MIGRATIONS_TABLE} WHERE version = ?",
                        (version,),
                    )
                    conn.commit()
                    rolled_back.append(version)
                    logger.info(
                        "Migration %s rolled back successfully.",
                        migration.version,
                    )
                except Exception as exc:
                    conn.rollback()
                    logger.error(
                        "Rollback of migration %s failed: %s",
                        migration.version, exc,
                    )
                    raise DatabaseError(
                        f"Rollback of migration {version} failed: {exc}",
                        code="migration_rollback_failed",
                        details={"version": version},
                    ) from exc

        return rolled_back

    def validate_schema(self) -> List[str]:
        """Validate that the schema is consistent with applied migrations.

        Returns a list of warning messages (empty if no issues).
        """
        warnings: List[str] = []
        if not Path(self.db_path).exists():
            warnings.append("Database file does not exist.")
            return warnings

        with connect(self.db_path) as conn:
            applied = self._applied_versions(conn)
            for version in sorted(applied):
                if version not in self._version_map:
                    warnings.append(
                        f"Applied migration {version} is not defined in code."
                    )
            for migration in self.migrations:
                if migration.version not in applied:
                    warnings.append(
                        f"Migration {migration.version} is defined but not applied."
                    )
        return warnings

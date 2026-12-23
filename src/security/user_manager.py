import logging
import os
import sqlite3
import uuid
import hashlib
import secrets
from datetime import datetime

logger = logging.getLogger(__name__)

ALLOWED_USER_ROLES = {"student", "teacher", "administrator"}
VALID_USER_FIELDS = {"username", "display_name", "role", "status"}


def _conn(db_path):
    c=sqlite3.connect(db_path, timeout=10)
    c.row_factory=sqlite3.Row
    return c

def _hash(password):
    salt=secrets.token_bytes(16)
    dk=hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 200000)
    return salt.hex()+":"+dk.hex()

def _verify(password, stored):
    salt_hex, dk_hex=stored.split(":")
    dk=hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt_hex), 200000)
    return secrets.compare_digest(dk.hex(), dk_hex)

def create_user(db_path, username, password, role="student", display_name=None):
    """Create a new user. Ordinary registration can never create an Administrator.

    Use bootstrap_administrator() to create the first Administrator.
    """
    if not username or not str(username).strip():
        raise ValueError("Username is required.")
    if not password:
        raise ValueError("Password is required.")
    if role not in ALLOWED_USER_ROLES:
        raise ValueError(f"Unsupported role: {role}")
    if role == "administrator":
        raise ValueError(
            "Cannot create Administrator via create_user(). "
            "Use bootstrap_administrator() for initial Administrator setup."
        )
    normalized_username = str(username).strip()
    uid = str(uuid.uuid4())
    conn = _conn(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE")
        existing = conn.execute(
            "SELECT 1 FROM users WHERE username = ? COLLATE NOCASE",
            (normalized_username,),
        ).fetchone()
        if existing:
            raise sqlite3.IntegrityError("Username already exists.")
        conn.execute(
            "INSERT INTO users (id,username,password_hash,display_name,role,status,created_at) VALUES (?,?,?,?,?,?,?)",
            (uid, normalized_username, _hash(password), display_name or normalized_username, role, "active", datetime.now().isoformat()),
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
    return uid

def authenticate_user(db_path, username, password):
    conn=_conn(db_path)
    row=conn.execute("SELECT * FROM users WHERE username=? AND status='active'",(username,)).fetchone()
    conn.close()
    if row and _verify(password,row["password_hash"]):
        return dict(row)
    return None

def get_user_by_id(db_path, uid):
    conn=_conn(db_path); row=conn.execute("SELECT * FROM users WHERE id=?",(uid,)).fetchone(); conn.close()
    return dict(row) if row else None

def get_user_by_username(db_path, username):
    conn=_conn(db_path); row=conn.execute("SELECT * FROM users WHERE username=?",(username,)).fetchone(); conn.close()
    return dict(row) if row else None

def list_users(db_path, include_inactive=True, role=None):
    """Return a list of users, optionally filtered by role and status."""
    conn = _conn(db_path)
    try:
        query = (
            "SELECT id, username, display_name, role, status, created_at "
            "FROM users"
        )
        clauses = []
        params = []
        if not include_inactive:
            clauses.append("status = ?")
            params.append("active")
        if role:
            clauses.append("role = ?")
            params.append(role)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY username"
        rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def update_user(db_path, uid, **fields):
    if not fields:
        return True
    conn=_conn(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE")
        updates = []
        params = []
        for k, v in fields.items():
            if k not in VALID_USER_FIELDS:
                raise ValueError(f"Unsupported user field: {k}")
            if k == "role" and v not in {"student", "teacher"}:
                raise ValueError(f"Unsupported role: {v}")
            if k == "status" and v not in {"active", "inactive"}:
                raise ValueError(f"Unsupported status: {v}")
            if k == "username" and (v is None or not str(v).strip()):
                raise ValueError("Username is required.")
            if k == "username":
                normalized_username = str(v).strip()
                duplicate = conn.execute(
                    """SELECT 1 FROM users
                       WHERE username = ? COLLATE NOCASE AND id != ?""",
                    (normalized_username, uid),
                ).fetchone()
                if duplicate:
                    raise sqlite3.IntegrityError("Username already exists.")
                v = normalized_username
            if k == "display_name" and v is not None:
                v = str(v).strip() or None
            updates.append(f"{k}=?")
            params.append(v)
        if not updates:
            return True
        params.append(uid)
        cursor = conn.execute(
            f"UPDATE users SET {', '.join(updates)} WHERE id=?", tuple(params)
        )
        if cursor.rowcount != 1:
            raise ValueError(f"Unknown user: {uid}")
        conn.commit()
        return True
    finally:
        conn.close()


def set_user_status(db_path, uid, status):
    if status not in {"active", "inactive"}:
        raise ValueError(f"Unsupported status: {status}")
    return update_user(db_path, uid, status=status)


def activate_user(db_path, uid):
    return set_user_status(db_path, uid, "active")


def deactivate_user(db_path, uid):
    return set_user_status(db_path, uid, "inactive")


def reset_password(db_path, uid, new_password):
    if not new_password or len(new_password) < 8:
        raise ValueError("Password must be at least 8 characters long.")
    conn = _conn(db_path)
    try:
        conn.execute(
            "UPDATE users SET password_hash=? WHERE id=?",
            (_hash(new_password), uid),
        )
        conn.commit()
        return True
    finally:
        conn.close()


def update_own_profile(db_path, uid, display_name):
    """Update only the authenticated user's display name."""
    name = str(display_name or "").strip()
    if not name or len(name) > 120:
        raise ValueError("Display name must contain 1–120 characters.")
    return update_user(db_path, uid, display_name=name)


def change_own_password(db_path, uid, current_password, new_password):
    """Change a user's password after verifying the current hash."""
    if not current_password or not new_password:
        raise ValueError("Enter the current and new passwords.")
    if (
        len(new_password) < 8
        or not any(c.isupper() for c in new_password)
        or not any(c.islower() for c in new_password)
        or not any(c.isdigit() for c in new_password)
    ):
        raise ValueError(
            "New password must be at least 8 characters and include uppercase, lowercase, and a digit."
        )
    conn = _conn(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT password_hash FROM users WHERE id = ? AND status = 'active'",
            (uid,),
        ).fetchone()
        if not row:
            raise ValueError("Active user account not found.")
        try:
            valid = _verify(current_password, row["password_hash"])
        except (ValueError, TypeError):
            valid = False
        if not valid:
            raise ValueError("Current password is incorrect.")
        conn.execute(
            "UPDATE users SET password_hash = ? WHERE id = ?",
            (_hash(new_password), uid),
        )
        conn.commit()
        return True
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

def enroll_student(db_path, user_id, course_id):
    conn = _conn(db_path)
    try:
        user = conn.execute(
            "SELECT role, status FROM users WHERE id = ?", (user_id,)
        ).fetchone()
        if not user or user["role"] != "student" or user["status"] != "active":
            raise ValueError("Only active student accounts can be enrolled.")
        cursor = conn.execute(
            """INSERT OR IGNORE INTO course_enrollments
               (user_id, course_id, enrolled_at) VALUES (?, ?, ?)""",
            (user_id, course_id, datetime.now().isoformat()),
        )
        conn.commit()
        return cursor.rowcount == 1
    finally:
        conn.close()

def get_student_courses(db_path, user_id):
    conn=_conn(db_path)
    rows=conn.execute("SELECT course_id FROM course_enrollments WHERE user_id=?",(user_id,)).fetchall()
    conn.close()
    return [r["course_id"] for r in rows]

def get_course_students(db_path, course_id):
    conn=_conn(db_path)
    rows=conn.execute("SELECT user_id FROM course_enrollments WHERE course_id=?",(course_id,)).fetchall()
    conn.close()
    return [r["user_id"] for r in rows]

def remove_enrollment(db_path, user_id, course_id):
    conn = _conn(db_path)
    try:
        cursor = conn.execute(
            "DELETE FROM course_enrollments WHERE user_id = ? AND course_id = ?",
            (user_id, course_id),
        )
        conn.commit()
        return cursor.rowcount == 1
    finally:
        conn.close()


def has_course_access(db_path, user_id, course_id):
    """Check that an active student account is enrolled in an available course."""
    conn = _conn(db_path)
    try:
        user = conn.execute(
            "SELECT role, status FROM users WHERE id = ?", (user_id,)
        ).fetchone()
        if not user or user["role"] != "student" or user["status"] != "active":
            return False

        course_table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'courses'"
        ).fetchone()
        if not course_table:
            return False
        columns = {
            row["name"] for row in conn.execute("PRAGMA table_info(courses)")
        }
        if "status" in columns:
            course = conn.execute(
                "SELECT status FROM courses WHERE course_id = ?", (course_id,)
            ).fetchone()
            if not course or course["status"] not in {"active", "published"}:
                return False
        elif not conn.execute(
            "SELECT 1 FROM courses WHERE course_id = ?", (course_id,)
        ).fetchone():
            return False

        enrollment_table = conn.execute(
            "SELECT 1 FROM sqlite_master "
            "WHERE type = 'table' AND name = 'course_enrollments'"
        ).fetchone()
        if not enrollment_table:
            return False
        return conn.execute(
            """SELECT 1 FROM course_enrollments
               WHERE user_id = ? AND course_id = ? LIMIT 1""",
            (user_id, course_id),
        ).fetchone() is not None
    finally:
        conn.close()

def check_access(db_path, user_id, course_id):
    user = get_user_by_id(db_path, user_id)
    if not user or user["status"] != "active":
        return False
    if user["role"] == "teacher":
        return True
    return course_id in get_student_courses(db_path, user_id)


def get_administrators(db_path, conn=None):
    """Return a list of all active Administrator users."""
    own_conn = conn is None
    if own_conn:
        conn = _conn(db_path)
    try:
        rows = conn.execute(
            "SELECT id, username, display_name, role, status, created_at FROM users WHERE role = 'administrator' AND status = 'active'"
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        if own_conn:
            conn.close()


def bootstrap_administrator(db_path, username, password, display_name=None):
    """Securely bootstrap the initial Administrator.

    Preconditions:
      - No active Administrator may already exist.
      - Uses a database transaction with BEGIN IMMEDIATE to prevent
        concurrent/duplicate bootstrap operations.
      - Never hardcodes credentials; caller supplies username/password.
      - Uses the existing password-hashing implementation (_hash).
      - Logs the bootstrap event without logging the password.

    Returns the new administrator's user id on success.
    Raises RuntimeError if an Administrator already exists or bootstrap fails.
    """
    conn = _conn(db_path)
    try:
        # BEGIN IMMEDIATE acquires a RESERVED lock immediately, preventing
        # other writers from starting a transaction until this one commits
        # or rolls back. This blocks concurrent bootstrap attempts.
        conn.execute("BEGIN IMMEDIATE")
        try:
            # Re-check inside the transaction (TOCTOU safe)
            admins = get_administrators(db_path, conn=conn)
            if admins:
                raise RuntimeError(
                    f"Administrator bootstrap blocked: "
                    f"{len(admins)} active Administrator(s) already exist."
                )
            duplicate = conn.execute(
                "SELECT 1 FROM users WHERE username = ? COLLATE NOCASE",
                (str(username).strip(),),
            ).fetchone()
            if duplicate:
                raise sqlite3.IntegrityError("Username already exists.")

            uid = str(uuid.uuid4())
            now = datetime.now().isoformat()
            conn.execute(
                "INSERT INTO users (id, username, password_hash, display_name, role, status, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    uid,
                    username,
                    _hash(password),
                    display_name or username,
                    "administrator",
                    "active",
                    now,
                ),
            )
            conn.commit()

            # Log the bootstrap event WITHOUT the password
            logger.info(
                "Administrator bootstrap completed: username=%s, user_id=%s, created_at=%s",
                username,
                uid,
                now,
            )
            return uid

        except Exception:
            conn.rollback()
            raise
    finally:
        conn.close()

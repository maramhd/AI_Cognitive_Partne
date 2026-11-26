"""Custom exception hierarchy for the AI Cognitive Partner V2.

All application-specific exceptions inherit from ACPError. UI layers
should catch ACPError and display user-safe messages without exposing
internal implementation details, database schema, file paths, or secrets.
"""

from typing import Optional, Any, Dict


class ACPError(Exception):
    """Base exception for all AI Cognitive Partner errors.

    Attributes:
        message: Human-readable error message safe to display to users.
        code: Optional machine-readable error code.
        details: Optional additional context (never secrets or file paths).
    """

    def __init__(
        self,
        message: str,
        code: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(message)
        self.message = message
        self.code = code
        self.details = details or {}

    def __str__(self) -> str:
        if self.code:
            return f"[{self.code}] {self.message}"
        return self.message


class ConfigurationError(ACPError):
    """Raised when configuration is invalid or missing."""


class DatabaseError(ACPError):
    """Raised when a database operation fails."""


class AuthenticationError(ACPError):
    """Raised when authentication fails."""


class AuthorizationError(ACPError):
    """Raised when a user is not authorized for an operation."""


class NotFoundError(ACPError):
    """Raised when a requested resource does not exist."""


class ValidationError(ACPError):
    """Raised when input validation fails."""


class AIServiceError(ACPError):
    """Raised when an AI/LLM service operation fails."""


class VectorStoreError(ACPError):
    """Raised when a vector store operation fails."""


class DocumentProcessingError(ACPError):
    """Raised when document processing fails."""


class ConfigurationError(ACPError):
    """Raised when configuration is invalid or missing."""

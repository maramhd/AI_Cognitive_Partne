"""Student learning tools (Studio) backend.

Grounded generation helpers for the right-side educational tools:
Study Guide, Key Concepts, Flashcards, Practice Quiz, Cohort FAQs.

These helpers only format prompts and parse model output; retrieval stays
in the existing RAG pipeline and all data is read from the active SQLite
database.
"""

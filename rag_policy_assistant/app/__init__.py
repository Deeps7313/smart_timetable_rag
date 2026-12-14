"""RAG-based College Policy Assistant.

Sub-module of the Smart College Timetable Generator and Faculty Substitution
Management System.

Boundary of responsibility
--------------------------
This package owns only the policy knowledge path:

    PDF -> extraction -> chunking -> local embeddings -> ChromaDB
        -> retrieval -> Gemini (grounded generation) -> cited answer

It deliberately does NOT own, and must never be used as the authority for:
timetable generation, faculty substitution decisions, leave approval,
availability checks or official workload calculation. Those belong to the
main project's PostgreSQL data model plus its Python rule engine.
"""

__all__ = ["__version__"]

__version__ = "0.1.0"

from __future__ import annotations

from consistency.evidence_consistency import (
    RAGEvidenceConsistency,
    build_rag_evidence_messages,
)


class RAGStandardConsistency(RAGEvidenceConsistency):
    """Backward-compatible alias for the old RAG standard consistency module."""


def build_messages(data_description, retrieved_chunks):
    """Backward-compatible alias for the old prompt builder."""

    return build_rag_evidence_messages(data_description, retrieved_chunks)

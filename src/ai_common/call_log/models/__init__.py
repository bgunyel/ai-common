"""
SQLAlchemy models for the LLM call log.

Importing this package is what puts the three tables on ``Base.metadata``, so
Alembic's ``env.py`` imports it for its ``target_metadata`` and an autogenerate
run that skipped it would cheerfully produce a migration dropping every table.
"""
from ai_common.call_log.models.base import SCHEMA, Base
from ai_common.call_log.models.llm_log import (
    CallStatus,
    EnrichmentOutcome,
    LlmAttempt,
    LlmCall,
    LlmRun,
    MetadataHeader,
    ServedProviderSource,
)

__all__ = [
    "SCHEMA",
    "Base",
    "CallStatus",
    "EnrichmentOutcome",
    "LlmAttempt",
    "LlmCall",
    "LlmRun",
    "MetadataHeader",
    "ServedProviderSource",
]

"""
The LLM call log: where every model call, and every upstream attempt it made,
is recorded.

**An optional install**, ``ai-common[call-log]``: its database packages are not
for a project that does not log. Applying the migrations takes
``ai-common[call-log-migrations]``, which adds Alembic.

It was built in ``bgunyel/clause-and-effect`` up to that repository's 0.3.0, and
its reasons are written beside its code with that repository's issue numbers. So
**in this package a bare ``#491`` is an issue of clause-and-effect**, and one of
this repository is written ``ai-common#80``.

The design is that repository's ``docs/design/llm-call-log.md``.

This file exports nothing. Import by module path.
"""

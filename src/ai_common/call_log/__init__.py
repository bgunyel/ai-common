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

The design is that repository's ``docs/design/llm-call-log.md``, and every other
``docs/`` path named here is in it too.

=================  =========================================================
module             holds
=================  =========================================================
``settings``       what the application registers
``git``            its commit, for one that is a git checkout
``run``            ``call_log_run`` / ``call_log_run_sync``, once per process
``call``           ``llm_call`` / ``llm_call_sync`` — invoke, time, log, unwrap
``capture/``       the write side: contexts, recorder, response readers, the
                   patch on ``httpx``
``engine``         the two engines, the gate, the redactor
``models/``        the three tables
``repos/``         the only place rows enter, and the public ``read``
``sweep``          completes attempt rows from OpenRouter's records
``migrate``        the command that creates the tables
=================  =========================================================

This file exports nothing. Import by module path.
"""

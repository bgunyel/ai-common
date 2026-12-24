"""Keeping ``httpx``'s line per request out of a sweep's output (#466)."""
import logging
from contextlib import contextmanager
from typing import Iterator


@contextmanager
def quiet_httpx() -> Iterator[None]:
    """
    Hold the ``httpx`` logger at WARNING or above for the block, then put back
    the level it had, whether the block returns or raises (#466).

    For the enrichment sweep's fetches. ``httpx`` logs one ``HTTP Request:``
    line at INFO per request, and the sweep makes one per fetch — how many a
    pass may make is :mod:`ai_common.call_log.sweep`'s to say, and its module docstring
    says it. Under :func:`src.logging_setup.setup_logging` a pass
    over 100 pending rows printed **101 lines**, measured at triage with a fake
    log and a ``MockTransport``: 100 request lines and the sweep's own report.
    At an entry point's exit those land between the entry point's output and
    the seam's exit report, for entry points that make no OpenRouter call too,
    since the working set is global. The sweep's own records — its report line
    and its warnings — come from ``ai_common.call_log.sweep``'s logger and are untouched,
    and so is an ``httpx`` WARNING.

    **By logger name, not per client.** ``httpx`` logs through the one
    module-global ``logging.getLogger("httpx")``, not a logger per client, so
    there is no option on the client the sweep builds that quiets it. Naming
    the logger also keeps ``httpx`` out of this module's imports. The cost of a
    global: any other ``httpx`` request made in the block is quieted too,
    whoever makes it. At the seam's exit sweep the entry point's body has
    returned, so the requests it made and waited for keep their line; one a
    task or thread it left running makes during the block does not. In the
    standalone command the sweep is the body, so the body's requests are the
    ones quieted, which is the point.

    **Raised, never lowered.** A level already above WARNING stays where it
    is; NOTSET — what ``httpx`` has when nothing configured it — becomes
    WARNING and comes back as NOTSET, so it inherits the root's level again.

    **The one level the log sets, and it puts it back.** Configuring logging is
    the application's (#588), so this lived beside ``setup_logging`` until the
    log stopped importing it. It came along because the exit sweep's requests
    are the log's own, made after the application's work is done, and because it
    names one library's logger for the length of a block.
    """
    logger = logging.getLogger("httpx")
    previous = logger.level
    logger.setLevel(max(previous, logging.WARNING))
    try:
        yield
    finally:
        logger.setLevel(previous)

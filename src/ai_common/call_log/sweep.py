"""
The enrichment sweep: phase 2 of every OpenRouter attempt row (#436).

The socket writes an attempt row while the request is in flight, with
everything the wire carried. What it cannot carry — the routing chain, the
endpoint's latency, the whole generation record — is at
``GET /api/v1/generation?id=…``, and **not immediately**: five observations
put the first 200 between 6.84 s and 13.84 s after the response (design §*The
generation record is not readable immediately*). So the sweep
completes rows afterwards, and **never finds new ones**: it reads the working
set the socket left (:func:`~ai_common.call_log.repos.statements.pending_enrichment`) and
asks for each id. A generation whose id was not captured at call time is
unreachable by any API.

**Run at every entry point's exit**, by the seam (:mod:`ai_common.call_log.run`),
and by an application's own command where it has one, which mops up rows that
were inside the lag when their process exited (decision 18). The working set is
the **project's**, not the run's (#23), so any exit sweeps the pending rows of any
of the project's processes. It is not another project's: that one's generations
are not this one's key to ask for (``statements._awaiting_enrichment``).

**Two sweeps can fetch the same rows** (#463). A pass writes its looks only
after all of its fetches, so the 60 s floor stops a sweep that starts after
another pass has committed, and not one that selects while that pass is still
fetching. That needs two separate processes: two entry points exiting
together, or the standalone command beside an exit. A panel run is one
process and has one exit sweep. What overlap costs is a duplicate fetch.
Bertan accepted that, and it is unmeasured. A look is counted in
``enrich_attempts`` only when its write matches the row. A deferral of a row
still pending counts, so overlap counts it twice. A write that matches nothing
adds no look, so ``enrich_attempts`` can fall short of the fetches made. That
happens to an ``UNREACHABLE`` after an answer, to a second answer, and to a
deferral after any stamp. What it could
lose is guarded by the statements. A deferral or an ``UNREACHABLE`` never
replaces another sweep's stamp. An answer, ``FOUND`` or ``ABSENT``, replaces an
``UNREACHABLE``. So a transient failure one sweep stamped past the bound
cannot beat the record another sweep fetched (``statements._answerable``).

What each answer is written as (#23), per row, as an
:class:`~ai_common.call_log.repos.statements.EnrichmentWrite`:

| answer | inside the give-up bound | past it | the pass |
|---|---|---|---|
| 200, the record of the generation asked for | ``FOUND`` | ``FOUND`` | goes on |
| 404, the endpoint's *Generation <id> not found* for the id asked | deferred | ``ABSENT`` | goes on |
| refused: 401, 402, 429 | deferred | deferred | **ends** |
| failed: any other status — a 5xx, a 400, a 403 —, any other 404, a 200 that is not a record or is another generation's, no answer (any ``httpx.RequestError``), or an empty id, never asked | deferred | ``UNREACHABLE`` if the endpoint answered a fetch after it, else deferred | goes on; **ends** when the endpoint fails the control too |

**A 404 is an answer only when the generation endpoint gave it** (#436's
review rounds 4 and 5, C2): exactly ``{"error": {"message": "Generation <id>
not found", "code": 404}}`` for the id asked, as every 404 of the endpoint
observed has been, four of them on two dates. Not the id somewhere in the
message: that stamped a 404 echoing the URL ``ABSENT``, and any 404 for a row
whose id was empty, both measured in round 5. Any 404 stamped
``ABSENT`` past the bound until then, so a moved route, a proxy or a CDN
answering 404 to everything — the path form ``/generation/{id}`` already does,
with ``"Not Found"`` — would have stamped a backlog *permanently gone*: F1's
outage shape through the one door round 2 left open. Now such a 404 is a
failure, which the control judges. **A 200 is a record only when its ``data.id``
is the id asked** (round 5), by the same reasoning: a record that is not this
generation's would be stamped ``FOUND`` for good. That rests on one archived
record, whose ``data.id`` was the id asked. **The trade, for both:** if
OpenRouter rewords the 404 or names records otherwise, every such answer
becomes a failure — rows inside the bound are deferred as before, but a
past-bound row is stamped ``UNREACHABLE`` and not ``ABSENT`` or ``FOUND``, and
passes stop on failed controls. Loudly: each such row and pass says why, at
every exit, and rows are swept within minutes, so the bound gives a day to
notice before anything is stamped. Where an answer can be misread in either
direction, it is misread toward the loud one.

A **deferral** writes no stamp: it counts the look and sets the time the 60 s
floor reads, and the row stays pending (``defer_enrichment``). The give-up
bound is the attempt's **age** and is **unmeasured**
(``statements.GIVE_UP_AGE`` says why); the database judges it, as
``past_bound`` beside each row, so this module reads no clock for it. The one
clock it reads is a monotonic one, for the exit's budget (#468, below), which
says when to stop fetching and never what a row is. A row the pass did not
fetch is written nothing — never ``ABSENT``, which would assert the endpoint
answered.

**A refusal is about the key, never the row.** 401, 402 and 429 say so by
definition — no key, no credit, too fast — so no outcome may be stamped from
one, even past the bound, where ``UNREACHABLE`` would make a fixable key into a
permanent verdict; and every later fetch would be refused alike, so the pass
ends. Only these three: until #436's review round 2 (F2) *every* status but
200, 404 and 5xx ended the pass, so a 400 or a 403 that was about one
generation — a key since rotated is one plausible source — ended every pass on
the row that drew it.

**A failure may be the row's or the endpoint's, and one fetch cannot tell
which** (review round 2, F1). So a fetch after it is the control. If the
endpoint answers the next row — a record or a 404 — the failure was the row's,
and a row past the bound is stamped ``UNREACHABLE``. If the next row fails too,
the pass asks again for **the id it last saw answered**: answered, both
failures were their rows' own, are judged so, and the pass goes on; failed, it
is the endpoint's, both rows are deferred, and the pass ends, since every later
fetch would most likely fail alike and an exit should not wait out a timeout
per row. Until review round 3 (F8) the second failure ended the pass without
that control, so two rows that failed for good side by side — and a block of
them, rows written under a since-rotated key — were deferred together, kept
the same look and stayed side by side, and were never stamped: pending for
ever, two of them fetched each sweep. With no answered id yet in the pass, the
control is **the newest pending row**, read once a sweep, and failing that the
pass's last row (review round 4, C1): until then two such failures ended the
sweep, so a block of never-looked failing rows at the head of the order held
the rows behind it for a sweep per pair. The newest row was written after any
block old enough to come first, so it reaches past a block of any length. A
failure with no row after it gets one control fetch too, but only when a stamp
hangs on it: past the bound, with an answered id to ask. Before round 2 a 5xx past the bound was stamped on
sight and the pass went on, so an outage stamped every past-bound row of the
pass ``UNREACHABLE`` — a backlog of transients written as permanent verdicts,
which the standalone mop-up, run *because* of an outage, would have done a
hundred rows at a time; and *no answer* ended the pass but stamped its one row,
so every exit during an outage stamped one more.

**What the control costs, and what it does not see — the trade, taken
knowingly.** An outage costs three fetches before the sweep stops — two rows
and a control — where it once cost one; at an exit whose fetches time out,
that is three timeouts, each of them :data:`FETCH_TIMEOUT` per phase and not a
deadline on the fetch. The exit's budget below bounds them on the async path,
and on the sync path caps each phase, which leaves a trickle unbounded. On
neither path does it bound a name lookup (the second trade, below).
A failure that nothing in reach can judge — a lone failure at the end of a
pass with no answered id, or a pair that is the pass's tail and holds the
newest pending row — is never stamped in that pass, and is fetched again at
each sweep, behind every other row; it reaches a verdict in the first pass
that has something to compare it with. **The newest row can wedge it:** if
that row fails on its own account, every control of last resort fails and
every sweep that meets a head pair stops, until a newer row is written — which
any run does. And a
**transient** failure of one row while the endpoint answers the next — a 502
on one fetch, a dropped connection — reads as the row's, and past the bound it
is stamped ``UNREACHABLE`` from that one observation. The control separates
the row from the endpoint, not a blip from a lasting fault; that would take
looking at the row again later, which is a try count, and #23 rejected a try
count for the give-up bound. It is bounded to rows already past the 24 h bound
and failing at the very fetch that looks at them. The *200 that is not a
record* used to be its own row of the table, deferred for ever: now it is a
failure like the rest, and reaches ``UNREACHABLE`` when the control says it is
the row's.

**A row's own condition does not hold up the rows behind it**, outside the
wedge above and an outage. The working set is ordered least recently looked at
first, so every row a pass writes goes behind every row looked at before it;
until round 2 it was oldest first, and a row with a lasting condition of its
own came first in every pass and could end every pass. A failing row, or a
block of them, is judged where it stands by the control, and the pass goes on
past it. And a row whose write the database refuses is set aside as a deferral, not allowed to roll back the
pass (``enrich_attempts``). A promoted column is still written only when it
has the column's type — ``latency`` when it is a number, ``routing_chain`` when
it is a list — because a string bound to a ``Float`` would have its row's write
set aside and lose the finding, while the whole record is archived either way
and wins any dispute with a promoted column (#18).

**One transaction per pass, all or nothing** (``enrich_attempts``). A pass
the repository reports as landing nothing ends the sweep, and ``stopped`` says
which of two it was (#511). One that failed on both its tries: with every
refusal of one row's write set aside, what is left is the database itself, and
the next pass would fail alike. And one whose first commit was not confirmed
(#465): its acknowledgement was lost, which need not recur, so the next pass
may well land; it stops the sweep all the same, and its line says the pass may
have landed. The first line does not say *rolled back*, because it covers the
retry's own failed commit too, which may have landed (``_commit_failed``).
Interrupted before its commit — a Ctrl-C at exit — the open transaction is
never committed, and the sweep degrades to *run it again*, never to a biased
sample: the sweep is exhaustive, and a row it did not finish is one it did not
touch. Interrupted at the commit, it is the unconfirmed case above, except
that the interrupt goes on. Either is counted once, in the repository (#526),
whose docstring says which interrupts around a pass are not (#550). The
report's counts are of what was committed, so a pass that rolled back counts
no outcome. Nor does one whose commit failed (#465), though a commit whose
acknowledgement was lost may have landed: the repository does not retry it,
counts it as a failure, and reports it lost, so for such a pass the report
falls short of what the database holds. That is no bound the other way: the
counts are of statements committed, not of rows they changed, and a stamp that
an overlapping sweep's stamp made a no-op still counts (#463).

**The phase-2 provider reading** — the successful entry's ``provider_name``
inside the chain — is archived in ``routing_chain`` and ``generation_record``
and nowhere else: never used as a cross-check, never written over
``served_provider_alt`` (#436). The statement builder's SET list is the test.

**What the record holds, checked live on 2026-12-01** (#436's build-time
check, recorded on the ticket): no prompt or completion text — the prompt is
deliberately not stored (design §*What is deliberately not stored*), and the
archive keeps that true at n=1, short prompt; and **no** ``user_id``. The
record carries ``workspace_id``, which identifies the account: harmless in the
database, a leak if a record is pasted into a public document.

**The sync and async loops are written out twice**, for the repositories'
reason (:mod:`ai_common.call_log.repos.call_log`): they differ only by ``await``, and a
shared body would hide which path a reader is on. Everything that decides is
shared — :func:`_read`, :class:`_Pass`, :func:`_after_pass` — so what is
duplicated is the iteration and the fetch, and nothing else.

**What it costs, and the exit's budget** (#468). Fetches are sequential, one
round trip each, ``PASS_LIMIT`` rows to a pass and a control fetch per pair of
failures or for a lone last failure, so at most half as many again. Timed on
2026-12-07 (``docs/eval-reports/2026-12-07-generation-fetch-timing``): a record
asked for the first time took 0.21 s to 2.13 s, mean 0.45 s (n=49); the
endpoint's 404, 0.20 s to 0.55 s, mean 0.26 s (n=150); a record asked again is
cached, about 0.04 s. A pass's 100 row fetches, each asked once, come to about
41 s (:data:`EXIT_BUDGET` says how, and what it leaves untimed). Until #468
nothing bounded a pass's wall clock, and :data:`FETCH_TIMEOUT` bounds each
phase of a fetch, not the fetch, so an endpoint answering each phase just
inside it could hold an entry point's exit for 100 fetches of nearly that each.
So the exit sweep runs under :data:`EXIT_BUDGET` seconds from its start, on a
monotonic clock, and the standalone command under none. The budget is checked
before each fetch, row or control, and before the read of the newest pending
row that a control may need, and it bounds the fetch in flight: async under
``asyncio.timeout`` with what is left, sync with each phase's timeout
``min(FETCH_TIMEOUT, remaining)``. **A fetch the budget cut is not an answer
and not a failure** (:data:`CUT`): its row is written nothing, it judges
nothing, and failures waiting for the control it was stay deferred. Read as a
failure, a shrunk sync timeout past the bound would have gone to a control and
been stamped ``UNREACHABLE`` for the budget's sake, not the endpoint's. The
pass then closes as one that ends early does, commits what it had, and no pass
follows; ``stopped`` names the budget, and the rows left are the standalone
command's. Only the budget's own expiry is a cut: an outer cancellation — a
Ctrl-C at exit — propagates as before, and so does a ``TimeoutError`` that
``asyncio.timeout`` did not raise; a sync timeout the budget did not shrink is
the row's failure, as before. The database's reads and the commit are not
bounded, though they run on the budget's clock and count against it.

**The trade, taken knowingly: a sync fetch that trickles is still
unbounded.** ``httpx``'s sync client has no total deadline, and the sync path
no clean way to cancel a request, so the budget caps each phase of a fetch and
not how many reads it takes. A server that sends a byte inside each read's
timeout holds the fetch past the budget for as long as it keeps sending. A
fetch that runs past the budget and then answers is taken, and the pass stops
after it (``test_the_sync_trade_a_fetch_that_outruns_the_budget_and_answers_is_taken``).
The async path has no such gap, and the judge, whose runs leave the most rows,
exits through it.

**The second trade, taken knowingly: a name lookup is bounded on neither
path** (#518). ``httpx`` resolves the endpoint's host while connecting, and no
timeout reaches the ``getaddrinfo`` that does it. What bounds it is the
resolver, not the budget. **Sync:** ``socket.create_connection`` calls it with
no timeout, so the sweep is held for as long as it takes. **Async:** it runs on
the loop's default executor. The await is abandoned, by the connect timeout or
by the budget, and the sweep returns, but a lookup still running then runs on.
``asyncio.run`` joins it for up to 300 s, and when that gives up
``concurrent.futures`` joins it again as the interpreter shuts down (registered
with ``threading._register_atexit``), with **no timeout**: the process exits
when the lookup ends, so 300 s is no cap. Each path is pinned
(``test_the_sync_trade_a_name_lookup_that_outruns_the_budget_holds_the_sweep``,
``test_the_async_trade_a_stalled_lookups_thread_outlives_the_sweep_and_holds_asyncio_run``).
**A Ctrl-C does not free either path at once.** On the sync path it does not
interrupt ``getaddrinfo``: however many are sent, the interrupt is acted on
when the lookup ends, and the sweep stops there. On the async path one cancels
the sweep and the thread is still joined: it takes three to leave during the
sweep, and two once the sweep has returned.

**Measured** on 2026-12-23
(``docs/eval-reports/2026-12-23-sweep-name-resolution``), against glibc's
resolver asking one nameserver that never answered. All of ``resolv.conf`` sets
how long a lookup takes, the search list too: at glibc's default
``timeout:5 attempts:2``, 10 s with no search domain and 20 s with one; at
``timeout:30 attempts:2`` with none, 60 s. Against a patched ``getaddrinfo``, a
330 s lookup held an async exit 330 s. **A lookup that fails is not paid
once:** it leaves no connection to keep, so every fetch looks up again, three
in an outage before the control ends the pass. A sync sweep pays 30 s for three
10 s lookups, inside the budget, and 60 s for three 20 s ones, past it with no
single lookup near it.

**Why it is narrow:** a client is one per sweep with keep-alive, so a healthy
sweep looks up once, and once more per reconnect; and the development machine
resolves through ``systemd-resolved``, which caches by default, so an exit just
after the run's own calls to the host should be answered from the cache —
expected, not measured, and not so for an exit that made no such call. No stall
at a real exit has been observed.

The fetches go through ``httpx``, so the socket patch sees them and
passes them through; the exit report states them apart from the run's own, and
``llm_run.seam_unmatched``, stamped before the sweep, does not count them.
``fetched`` counts every request, the controls included, where the request
is made, and no row with an empty id, which is never asked, nor a fetch the
budget refused before making it.

Import cost: ``httpx`` and the statements' module (SQLAlchemy);
``ai_common.call_log.capture.response``, for ``_askable``'s blank, imports only
``typing``. The seam imports this inside its exit hook only.
"""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any, Callable, Protocol

import httpx

from ai_common.call_log.capture.response import as_generation_id
from ai_common.call_log.models import EnrichmentOutcome
from ai_common.call_log.repos.statements import EnrichmentLanded, EnrichmentWrite
from ai_common.call_log.settings import registered

logger = logging.getLogger(__name__)

GENERATION_URL = "https://openrouter.ai/api/v1/generation"
# The `llm_server` the socket captures OpenRouter completions as
# (`socket_patch.CAPTURE`); the working set filters on it.
LLM_SERVER = "openrouter"
# Rows per pass, and so per transaction. A bound on work, a property of the
# operator: it says nothing about any row.
PASS_LIMIT = 100
# Passes at an entry point's exit. One: an exit is not where a backlog is
# cleared, and the standalone command is.
EXIT_PASSES = 1
# Per phase of one fetch, in seconds — connect, write, pool, and each read —
# which is what httpx's single-number timeout means: it is **not** a deadline
# on the whole fetch, so a server that trickles bytes inside it holds a fetch
# longer (#436's review round 4). Not derived from a timing: the slowest of the
# 342 fetches timed on 2026-12-07 took 2.13 s, about a fifth of it. At an
# exit the budget left caps it too (`EXIT_BUDGET`, #468). Neither reaches the
# name lookup inside the connect (#518, module docstring).
FETCH_TIMEOUT = 10.0
# The exit sweep's wall-clock budget, in seconds, from the sweep's start on a
# monotonic clock (#468). It bounds neither a sync fetch that trickles nor a
# name lookup on either path (#518; both trades are in the module docstring).
# Derived from the timing in
# docs/eval-reports/2026-12-07-generation-fetch-timing, 2026-12-07: an exit
# pass fetches up to 100 rows on one client, each once, and they are costed as
# first lookups; a record asked again is cached (about 0.04 s). An id asked a
# second time in the pass — by a control, or by a row a control asked first —
# costs less if it is a record. (A row an earlier sweep asked minutes before
# may be cached, which makes it cheaper, not dearer.) A client's first cold
# fetch was slower than the rest: 0.52 s to 2.13 s, median 0.61 s (n=7) against
# 0.32 s after it, and the slowest of its seven in five of the seven runs and
# rounds. Not for the connect: runs 2 and 3 each opened a new client and their
# first fetches, of cached records, took 0.08 s and 0.14 s, connect included;
# why the first cold fetch is slower was not found. The 42 cold record fetches
# after the first averaged 0.3915 s, the slower of the two answers (the 404
# averaged 0.26 s, n=150). So a pass of 100 cold records is one first fetch at
# the slowest seen and 99 at the mean after it,
# 2.13 s + 99 × 0.3915 s = 40.89 s, rounded up to 45 s. (100 at the mean of all
# 49 cold fetches is 45.3 s, but that counts seven first fetches in 49 where a
# pass has one in 100.) **Controls are knowingly left out.** A control is asked
# only while a failure waits for one: mid-pass after two failures in a row, one
# per such pair, and at the end of a pass for a lone last failure that is past
# the bound, when an id has been answered. So a healthy pass asks none, and a
# pass asks at most 50. A control is either a row not yet asked in the pass,
# the newest pending row or a later one, which is a first ask like any row's;
# or the last id the pass answered, asked again, which the cache serves if it
# was a record and not if it was a 404, since the 404s show no cache. So a pass
# with failures is cut sooner, which leaves rows pending and stamps none
# (review rounds 1 and 2 of #516, G2 and G5). A healthy pass's fetches at the
# mean rate leave about 4.1 s. The clock starts at the sweep's start, so
# resolving the key, building the client, the read of the pending rows and,
# when a control needs it, the read of the newest pending row run on it too;
# none of them was timed (review round 3 of #516, G6). So that such a pass is
# not cut is expected, not measured. One at the slowest round's rate (0.74 s a
# fetch) is cut at about 60 rows, and its rest is left to the standalone
# command. One machine, one afternoon, seven archived ids asked in rounds: a
# record seconds old and an endpoint under load were not timed.
EXIT_BUDGET = 45.0
# The statuses that are about the requester by definition — no key, no
# credit, too fast — and never about the generation asked for. Every other
# status but 200 and 404 is a failure the next fetch judges (module docstring).
REFUSED = frozenset({401, 402, 429})
# What `_Pass.control` asks for when only the newest pending row can judge the
# failures waiting; the loop reads it, once a sweep, and `_Pass.choose` decides.
NEWEST = "<the newest pending row>"


@dataclass
class SweepReport:
    """
    What one sweep did, for its log line and for a caller that asks. The
    outcome counts are of writes committed; ``fetched`` counts every request
    made. ``lost_passes`` counts the passes reported as landing nothing, each
    of them **one** failure the repository put in the ledger and ``stopped``
    names, so that the standalone command does not report it again as one
    nobody accounts for (#511).
    """

    passes: int = 0
    fetched: int = 0
    found: int = 0
    absent: int = 0
    unreachable: int = 0
    deferred: int = 0
    set_aside: int = 0
    written: int = 0
    lost_passes: int = 0
    stopped: str | None = None

    def line(self) -> str:
        plural = "" if self.passes == 1 else "es"
        line = (
            f"Enrichment sweep: {self.fetched} fetched in {self.passes} pass{plural} — "
            f"{self.found} found, {self.absent} absent, {self.unreachable} unreachable, "
            f"{self.deferred} deferred; {self.written} writes committed."
        )
        if self.set_aside:
            line += (
                f" {self.set_aside} set aside: the database refused the write, "
                f"and the row was deferred instead."
            )
        if self.stopped is not None:
            line += f" Stopped: {self.stopped}."
        return line


@dataclass(frozen=True)
class _Answer:
    """One fetch, read: the kind of answer, and the record when there is one."""

    kind: str  # "record" | "absent" | "refused" | "failed" | "cut"
    record: dict | None = None
    detail: str = ""

    @property
    def answered(self) -> bool:
        """The endpoint answered about the generation: a record, or that there is none."""
        return self.kind in ("record", "absent")


class _SyncLog(Protocol):
    def pending_enrichment(self, llm_server: str, *, limit: int) -> list: ...
    def newest_pending(self, llm_server: str) -> str | None: ...
    def enrich_attempts(self, writes: list[EnrichmentWrite]) -> EnrichmentLanded: ...


def _read(
    generation_id: str, response: httpx.Response | None, error: Exception | None
) -> _Answer:
    """What the endpoint said about ``generation_id``, or that it said nothing."""
    if error is not None:
        return _Answer("failed", detail=type(error).__name__)
    assert response is not None
    status = response.status_code
    if status == 404:
        if _names_the_generation(response, generation_id):
            return _Answer("absent")
        return _Answer("failed", detail="a 404 that is not the generation endpoint's")
    if status in REFUSED:
        return _Answer("refused", detail=str(status))
    if status != 200:
        return _Answer("failed", detail=str(status))
    try:
        body = response.json()
    except ValueError:
        body = None
    if not isinstance(body, dict) or not isinstance(body.get("data"), dict):
        return _Answer("failed", detail="a 200 that is not a record")
    if body["data"].get("id") != generation_id:
        return _Answer("failed", detail="a 200 for another generation")
    return _Answer("record", record=body)


def _names_the_generation(response: httpx.Response, generation_id: str) -> bool:
    """
    Whether a 404 is the generation endpoint saying *no such generation*, and
    not a route, a proxy or a CDN saying *no such page* (#436's review round 4,
    C2). Observed four times on two dates: the three 404s inside the lag on
    2026-09-05 (``generation_window.json`` in the observations) and an unknown
    id on 2026-12-01 all answered exactly
    ``{"error": {"message": "Generation <id> not found", "code": 404}}``,
    while the path form and an unknown route answered the same envelope with
    ``"Not Found"``.

    **The whole sentence and the code, not the id somewhere in the message**
    (review round 5). A substring test stamped ``ABSENT`` for good, silently,
    on a 404 that merely echoed the URL — ``"Cannot GET /api/v1/generation?id=
    <id>"`` — and on any 404 at all for a row whose id was empty, since ``""``
    is in every string; both measured. An exact match fails the other way: a
    rewording turns every 404 into a failure, which is loud and stamps nothing
    ``ABSENT``, the trade the module docstring records. Where a 404 can be
    wrong in either direction, it is wrong toward the loud one.
    """
    try:
        body = response.json()
    except ValueError:
        return False
    error = body.get("error") if isinstance(body, dict) else None
    return (
        isinstance(error, dict)
        and error.get("message") == f"Generation {generation_id} not found"
        and error.get("code") == 404
    )


def _askable(generation_id: str | None) -> bool:
    """
    Whether an id can be asked at all. An empty or blank one cannot: asking
    ``?id=`` is a request about no generation (#436's review round 5, C2).
    Blank is :func:`~ai_common.call_log.capture.response.as_generation_id`'s, the one
    capture reads with, called rather than restated so the two cannot drift.
    Since #469 capture reads such an id as absent, so no new row carries one;
    this guard stays for the rows the socket wrote before that, which stored
    any string a body or an ``x-generation-id`` header carried, ``""``
    included.
    """
    return as_generation_id(generation_id) is not None


NO_ID = _Answer("failed", detail="an empty generation id, not asked")
# A fetch the budget cut (#468): not an answer, and not a failure either, so it
# never reaches `_Pass.take` or `_Pass.judge_control` — its row is left as if
# it had not been fetched.
CUT = _Answer("cut", detail="cut by the budget")


class _Budget:
    """
    The sweep's wall-clock budget (#468): ``seconds`` from construction on
    ``clock``, or none at all. With none, the clock is never read, and every
    fetch is made exactly as before the budget existed.
    """

    def __init__(self, seconds: float | None, clock: Callable[[], float]) -> None:
        self.seconds = seconds
        self._clock = clock
        self._start = None if seconds is None else clock()

    def remaining(self) -> float | None:
        """Seconds left, ``None`` when there is no budget; at or below 0 when spent."""
        if self.seconds is None:
            return None
        return self.seconds - (self._clock() - self._start)

    def spent(self) -> bool:
        remaining = self.remaining()
        return remaining is not None and remaining <= 0

    @property
    def reason(self) -> str:
        return (
            f"the sweep's budget of {self.seconds:g} s was spent; the rows it did not "
            f"reach are left for a later sweep"
        )


def _number(value: Any) -> int | float | None:
    """A value for a ``Float`` column, or ``None``. ``bool`` is an ``int`` to Python."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value
    return None


def _answered_write(attempt_id: Any, past_bound: bool, answer: _Answer) -> EnrichmentWrite:
    """The write for a row the endpoint answered: ``FOUND``, ``ABSENT``, or a deferral."""
    if answer.kind == "record":
        data = answer.record["data"]
        chain = data.get("provider_responses")
        return EnrichmentWrite(
            attempt_id,
            EnrichmentOutcome.FOUND,
            routing_chain=chain if isinstance(chain, list) else None,
            latency=_number(data.get("latency")),
            generation_record=answer.record,
        )
    return EnrichmentWrite(attempt_id, EnrichmentOutcome.ABSENT if past_bound else None)


class _Pass:
    """
    One pass's decisions: the module docstring's table, as the state the two
    loops drive — :meth:`take` each row's answer, fetch what :meth:`control`
    asks for and hand it to :meth:`judge_control`, and :meth:`close` at the
    end. Holds the failures still waiting for a verdict: one, or two before
    the control that judges them. Built over the pass's rows, so that a
    control can be a row further down when nothing has been answered yet.
    """

    def __init__(self, rows: list) -> None:
        self.writes: list[EnrichmentWrite] = []
        self.stop: str | None = None
        self._rows = rows
        self._taken = 0
        self._last_answered: str | None = None
        self._control_asked = "an id it had answered"
        self._waiting: list[tuple[Any, str, bool, str]] = []

    def take(self, attempt_id: Any, generation_id: str, past_bound: bool, answer: _Answer) -> bool:
        """One row's answer; ``False`` when the pass ends here."""
        self._taken += 1
        if answer.answered:
            self._judge(rows_own=True)
            self._last_answered = generation_id
            self.writes.append(_answered_write(attempt_id, past_bound, answer))
            return True
        if answer.kind == "refused":
            self._judge(rows_own=False)
            self.writes.append(EnrichmentWrite(attempt_id, None))
            self.stop = _refused(answer)
            return False
        self._waiting.append((attempt_id, generation_id, past_bound, answer.detail))
        return True

    def control(self, *, last: bool = False) -> str | None:
        """
        The id to fetch again now, to judge the failures waiting, or ``None``.
        Mid-pass, after two failures in a row, so that the pass neither ends on
        two rows' own failures nor goes on into an outage (#436's review round
        3, F8). At the end of the rows, for a failure no row followed, and only
        when a stamp hangs on the verdict: the row is past the bound, and the
        pass has an answered id to ask.

        **Two failures with nothing answered yet ask the newest pending row**
        (#436's review round 4, C1) — :data:`NEWEST`, which the loop resolves
        through :meth:`choose`. Until then they ended the sweep, so a block of
        never-looked failing rows at the head of the order — rows written under
        a since-rotated key — cost a whole sweep per pair, and the rows behind
        it waited: three sweeps behind a block of six, measured by the review.
        The newest pending row was written after any block old enough to come
        first, however long the block. Answered, the failures were the rows'
        own and the pass goes on; failed, it is most likely an outage, and the
        sweep stops as on any failed control.
        """
        if not self._waiting:
            return None
        if len(self._waiting) >= 2:
            if last:
                # The control after the second failure was asked for then, and
                # found nothing in reach: the pair is the pass's tail.
                return None
            if self._last_answered is not None:
                self._control_asked = "an id it had answered"
                return self._last_answered
            return NEWEST
        if last and self._waiting[0][2] and self._last_answered is not None:
            self._control_asked = "an id it had answered"
            return self._last_answered
        return None

    def choose(self, newest: str | None) -> str | None:
        """
        :data:`NEWEST` resolved: the newest pending row's id, unless it is one
        of the failures waiting, or empty, or the read failed — and then the
        last row still to come in the pass that has an id to ask. ``None`` when
        neither is there: nothing in reach can judge the failures, and there
        is no row left to fetch either, so the pass ends with them deferred.
        """
        if _askable(newest) and newest not in {w[1] for w in self._waiting}:
            self._control_asked = "the newest pending row"
            return newest
        for _, generation_id, _ in reversed(self._rows[self._taken:]):
            if _askable(generation_id):
                self._control_asked = "a later row"
                return generation_id
        return None

    def judge_control(self, generation_id: str, answer: _Answer) -> bool:
        """The control's answer judges every failure waiting; ``False`` when the pass ends."""
        if answer.answered:
            self._judge(rows_own=True)
            self._last_answered = generation_id
            return True
        details = self._details()
        self._judge(rows_own=False)
        if answer.kind == "refused":
            self.stop = _refused(answer)
        else:
            self.stop = (
                f"the generation endpoint failed a control fetch of {self._control_asked} "
                f"({details}; then {answer.detail})"
            )
        return False

    def close(self) -> None:
        """A failure still waiting at the end is unproven: deferred."""
        self._judge(rows_own=False)

    def _details(self) -> str:
        return "; ".join(detail for *_, detail in self._waiting)

    def _judge(self, *, rows_own: bool) -> None:
        """
        The waiting failures' writes: ``UNREACHABLE`` for each past the bound
        when the failures were the rows' own, else a deferral.
        """
        for attempt_id, generation_id, past_bound, detail in self._waiting:
            if rows_own:
                logger.warning(
                    "Enrichment sweep: %s failed (%s) while the endpoint answered a "
                    "fetch after it; %s.", generation_id, detail,
                    "to be stamped UNREACHABLE when the pass commits" if past_bound
                    else "the row stays pending",
                )
            outcome = EnrichmentOutcome.UNREACHABLE if rows_own and past_bound else None
            self.writes.append(EnrichmentWrite(attempt_id, outcome))
        self._waiting = []


def _refused(answer: _Answer) -> str:
    return f"the generation endpoint refused the sweep ({answer.detail})"


def _api_key() -> str:
    settings = registered()
    return "" if settings is None else settings.openrouter_api_key()


def _headers(api_key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {api_key}"}


def _finish(report: SweepReport) -> SweepReport:
    logger.info(report.line())
    return report


def _tally(writes: list[EnrichmentWrite], set_aside: frozenset, report: SweepReport) -> None:
    """Count a committed pass's writes, a set-aside one as the deferral it became."""
    for write in writes:
        if write.attempt_id in set_aside:
            report.set_aside += 1
            report.deferred += 1
            logger.warning(
                "Enrichment sweep: the database refused the %s write for attempt %s; "
                "it was deferred instead.",
                write.outcome.value, write.attempt_id,
            )
        elif write.outcome is None:
            report.deferred += 1
        elif write.outcome is EnrichmentOutcome.FOUND:
            report.found += 1
        elif write.outcome is EnrichmentOutcome.ABSENT:
            report.absent += 1
        else:
            report.unreachable += 1


def _after_pass(rows: list, done: _Pass, landed: EnrichmentLanded, report: SweepReport) -> bool:
    """Count the pass and say whether another may follow."""
    report.passes += 1
    report.written += landed.written
    if done.writes and landed.written == 0:
        report.lost_passes += 1
        report.stopped = (
            "a pass's commit was not confirmed, so the pass may have landed"
            if landed.unconfirmed
            else "a pass failed on both its tries and is counted as not written"
        )
        return False
    _tally(done.writes, landed.set_aside, report)
    if done.stop is not None:
        report.stopped = done.stop
        return False
    return len(rows) >= PASS_LIMIT


def _resolve_key(api_key: str | None) -> str | None:
    """The key to use, or ``None`` when there is none — then the sweep is skipped."""
    key = _api_key() if api_key is None else api_key
    return key or None


def _fetch_sync(
    client: httpx.Client, key: str, generation_id: str, allowance: _Budget,
    report: SweepReport,
) -> _Answer:
    """
    One fetch, counted in ``report.fetched`` when, and only when, its request
    is made. Under a budget, each phase's timeout is ``min(FETCH_TIMEOUT,
    remaining)`` — which replaces the client's own timeout, the same
    ``FETCH_TIMEOUT`` for the client the sweep builds — and a timeout the
    budget shrank is :data:`CUT`, not the row's failure; one at the full
    ``FETCH_TIMEOUT`` is the row's, as before. A budget already spent is
    :data:`CUT` with no request made and none counted. This is the only check
    in front of a control's request; in front of a row's, the loop checks
    first, and this one catches a budget spent between the two reads (review
    round 1 of #516, G3).
    """
    remaining = allowance.remaining()
    if remaining is None:
        kwargs: dict[str, Any] = {}
        shrunk = False
    elif remaining <= 0:
        # No request: httpx would be handed a negative timeout (review of #468).
        return CUT
    else:
        kwargs = {"timeout": min(FETCH_TIMEOUT, remaining)}
        shrunk = remaining < FETCH_TIMEOUT
    report.fetched += 1
    try:
        response = client.get(
            GENERATION_URL, params={"id": generation_id}, headers=_headers(key), **kwargs
        )
    except httpx.TimeoutException as exc:
        return CUT if shrunk else _read(generation_id, None, exc)
    except httpx.RequestError as exc:
        return _read(generation_id, None, exc)
    return _read(generation_id, response, None)


async def _fetch_async(
    client: httpx.AsyncClient, key: str, generation_id: str, allowance: _Budget,
    report: SweepReport,
) -> _Answer:
    """
    One fetch, counted in ``report.fetched`` when its request is begun. Under a
    budget, under ``asyncio.timeout(remaining)``, whose own expiry is
    :data:`CUT`; any other cancellation — a Ctrl-C at exit — propagates, since
    ``asyncio.timeout`` converts only its own. A budget already spent is
    :data:`CUT` with no request begun and none counted, as on the sync path:
    ``asyncio.timeout`` of a spent deadline cancels only at the fetch's first
    suspension, so the request is begun, and against a transport that does
    not suspend before answering it is made and answered (measured against
    ``httpx.MockTransport`` with a deadline of 0 s and of −1 s, review round 2
    of #516).
    """
    remaining = allowance.remaining()
    if remaining is not None and remaining <= 0:
        return CUT
    report.fetched += 1
    # With no budget, ``asyncio.timeout(None)``: a deadline that never expires.
    cutoff = asyncio.timeout(remaining)
    try:
        async with cutoff:
            response = await client.get(
                GENERATION_URL, params={"id": generation_id}, headers=_headers(key)
            )
    except httpx.RequestError as exc:
        return _read(generation_id, None, exc)
    except TimeoutError:
        if cutoff.expired():
            return CUT
        raise
    return _read(generation_id, response, None)


def sweep_sync(
    log: _SyncLog,
    *,
    passes: int,
    client: httpx.Client | None = None,
    api_key: str | None = None,
    budget: float | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> SweepReport:
    """
    Up to ``passes`` passes through ``log``'s working set, on a sync client.
    ``client`` and ``api_key`` default to a fresh client and the configured
    key; tests pass both. ``budget`` is seconds of ``clock`` from the sweep's
    start, or none (#468): the seam's exit sweep passes :data:`EXIT_BUDGET`,
    the standalone command nothing. Raises nothing the repository or
    ``httpx`` does not.
    """
    allowance = _Budget(budget, clock)
    report = SweepReport()
    key = _resolve_key(api_key)
    if key is None:
        report.stopped = "no OPENROUTER_API_KEY"
        logger.info("Enrichment sweep skipped: no OPENROUTER_API_KEY.")
        return report
    owned = client is None
    client = client or httpx.Client(timeout=FETCH_TIMEOUT)
    # Read only when needed, and then kept for the sweep — but not a failed
    # read (None: the pair asking is pending, so the set is not empty), which is
    # read again at the next need (#436's review round 6).
    newest: str | None = NEWEST
    try:
        for _ in range(passes):
            if allowance.spent():
                report.stopped = allowance.reason
                break
            rows = log.pending_enrichment(LLM_SERVER, limit=PASS_LIMIT)
            if not rows:
                break
            this = _Pass(rows)
            for attempt_id, generation_id, past_bound in rows:
                if allowance.spent():
                    this.stop = allowance.reason
                    break
                answer = NO_ID
                if _askable(generation_id):
                    answer = _fetch_sync(client, key, generation_id, allowance, report)
                    if answer is CUT:
                        this.stop = allowance.reason
                        break
                if not this.take(attempt_id, generation_id, past_bound, answer):
                    break
                control = this.control()
                if control is NEWEST:
                    if newest is NEWEST or newest is None:
                        # A read for a control a spent budget would cut
                        # (review round 3 of #516, R3-4).
                        if allowance.spent():
                            this.stop = allowance.reason
                            break
                        newest = log.newest_pending(LLM_SERVER)
                    control = this.choose(newest)
                if control is not None:
                    answer = _fetch_sync(client, key, control, allowance, report)
                    if answer is CUT:
                        this.stop = allowance.reason
                        break
                    if not this.judge_control(control, answer):
                        break
            else:
                control = this.control(last=True)
                if control is not None:
                    answer = _fetch_sync(client, key, control, allowance, report)
                    if answer is CUT:
                        this.stop = allowance.reason
                    else:
                        this.judge_control(control, answer)
            this.close()
            landed = log.enrich_attempts(this.writes)
            if not _after_pass(rows, this, landed, report):
                break
    finally:
        if owned:
            client.close()
    return _finish(report)


async def sweep_async(
    log: Any,
    *,
    passes: int,
    client: httpx.AsyncClient | None = None,
    api_key: str | None = None,
    budget: float | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> SweepReport:
    """:func:`sweep_sync`, on an async client and an async repository."""
    allowance = _Budget(budget, clock)
    report = SweepReport()
    key = _resolve_key(api_key)
    if key is None:
        report.stopped = "no OPENROUTER_API_KEY"
        logger.info("Enrichment sweep skipped: no OPENROUTER_API_KEY.")
        return report
    owned = client is None
    client = client or httpx.AsyncClient(timeout=FETCH_TIMEOUT)
    # Read only when needed, and then kept for the sweep — but not a failed
    # read (None: the pair asking is pending, so the set is not empty), which is
    # read again at the next need (#436's review round 6).
    newest: str | None = NEWEST
    try:
        for _ in range(passes):
            if allowance.spent():
                report.stopped = allowance.reason
                break
            rows = await log.pending_enrichment(LLM_SERVER, limit=PASS_LIMIT)
            if not rows:
                break
            this = _Pass(rows)
            for attempt_id, generation_id, past_bound in rows:
                if allowance.spent():
                    this.stop = allowance.reason
                    break
                answer = NO_ID
                if _askable(generation_id):
                    answer = await _fetch_async(client, key, generation_id, allowance, report)
                    if answer is CUT:
                        this.stop = allowance.reason
                        break
                if not this.take(attempt_id, generation_id, past_bound, answer):
                    break
                control = this.control()
                if control is NEWEST:
                    if newest is NEWEST or newest is None:
                        # A read for a control a spent budget would cut
                        # (review round 3 of #516, R3-4).
                        if allowance.spent():
                            this.stop = allowance.reason
                            break
                        newest = await log.newest_pending(LLM_SERVER)
                    control = this.choose(newest)
                if control is not None:
                    answer = await _fetch_async(client, key, control, allowance, report)
                    if answer is CUT:
                        this.stop = allowance.reason
                        break
                    if not this.judge_control(control, answer):
                        break
            else:
                control = this.control(last=True)
                if control is not None:
                    answer = await _fetch_async(client, key, control, allowance, report)
                    if answer is CUT:
                        this.stop = allowance.reason
                    else:
                        this.judge_control(control, answer)
            this.close()
            landed = await log.enrich_attempts(this.writes)
            if not _after_pass(rows, this, landed, report):
                break
    finally:
        if owned:
            await client.aclose()
    return _finish(report)

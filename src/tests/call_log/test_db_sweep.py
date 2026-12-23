"""
The enrichment sweep (#436), over ``httpx.MockTransport`` serving the
generation endpoint and a repository that records. Nothing here connects to
anything.

The sweep's decisions are asserted as the :class:`EnrichmentWrite` values it
hands the repository — literals, never built the way the sweep builds them. The
statements those become are compiled-SQL literals in ``test_db_repos.py``, and
the one transaction a pass runs in is tested there too, against a fake engine.

The record served as ``FOUND`` is the shape of the live record the build-time
check read on 2026-12-01 (#436's ticket), trimmed to the keys the sweep reads
plus two it must carry through untouched.
"""
import asyncio
import logging
import socket
import threading
import time
import uuid

import httpx
import pytest
from sqlalchemy.sql import elements, operators

from ai_common.call_log import sweep
from ai_common.call_log.repos import statements
from ai_common.call_log.models import EnrichmentOutcome
from ai_common.call_log.repos.statements import EnrichmentLanded, EnrichmentWrite

KEY = "sk-or-test-key"
OLD_FOUND = uuid.UUID("aaaaaaaa-0000-4000-8000-000000000001")
YOUNG_404 = uuid.UUID("aaaaaaaa-0000-4000-8000-000000000002")
OLD_404 = uuid.UUID("aaaaaaaa-0000-4000-8000-000000000003")
ROW_4 = uuid.UUID("aaaaaaaa-0000-4000-8000-000000000004")
ROW_5 = uuid.UUID("aaaaaaaa-0000-4000-8000-000000000005")
OLD_OVERLAPPED = uuid.UUID("aaaaaaaa-0000-4000-8000-000000000006")

CHAIN = [
    {"provider_name": "Parasail", "status": 429, "latency": 120},
    {"provider_name": "Wafer", "status": 200, "latency": 656},
]
RECORD = {
    "data": {
        "id": "gen-found",
        "latency": 656,
        "provider_name": "Wafer",
        "provider_responses": CHAIN,
        "total_cost": 1.0405e-05,
        "workspace_id": "<redacted>",
    }
}


# The generation endpoint's own 404, rendered for whichever id was asked: the
# shape observed four times on two dates (#436's review round 4, C2).
NOT_FOUND = "<the endpoint's 404 for the id asked>"
# A route's 404: the path form and an unknown route answered this, live.
ROUTE_404 = (404, {"error": {"message": "Not Found", "code": 404}})


class Endpoint:
    """
    The generation endpoint: a status and body per id, or an exception to raise
    — or a list of those, served in turn, one per request. Records every
    request, so a test can say which ids were never asked.
    """

    def __init__(self, answers: dict):
        self.answers = answers
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        gid = request.url.params["id"]
        answer = self.answers[gid]
        if isinstance(answer, list):
            answer = answer.pop(0)
        if answer == NOT_FOUND:
            return httpx.Response(
                404, json={"error": {"message": f"Generation {gid} not found", "code": 404}}
            )
        if isinstance(answer, Exception):
            raise answer
        status, body = answer
        if body is RECORD:
            # The record the endpoint keeps for the id asked: `data.id` is it.
            body = {"data": {**RECORD["data"], "id": gid}}
        if isinstance(body, (dict, list)):
            return httpx.Response(status, json=body)
        return httpx.Response(status, content=body)

    @property
    def asked(self) -> list[str]:
        return [r.url.params["id"] for r in self.requests]


class RecordingLog:
    """
    The repository, as the sweep sees it: a working set served pass by pass,
    and every pass's writes recorded. ``lands`` false makes every pass roll
    back, as :meth:`enrich_attempts` reports a lost transaction: 0 written;
    ``unconfirmed`` marks that 0 as a commit nobody confirmed (#511).
    ``set_aside`` names rows whose write the database refused and the
    repository committed as a deferral instead.
    """

    def __init__(
        self, *passes: list, lands: bool = True, unconfirmed: bool = False,
        set_aside=frozenset(), newest=None,
    ):
        self.passes = list(passes)
        self.lands = lands
        self.unconfirmed = unconfirmed
        self.set_aside = frozenset(set_aside)
        self.newest = newest
        self.newest_asked = 0
        self.written: list[list[EnrichmentWrite]] = []
        self.asked: list[tuple[str, int]] = []

    def pending_enrichment(self, llm_server, *, limit):
        self.asked.append((llm_server, limit))
        return self.passes.pop(0) if self.passes else []

    def newest_pending(self, llm_server):
        self.newest_asked += 1
        return self.newest

    def enrich_attempts(self, writes):
        self.written.append(list(writes))
        if not self.lands:
            return EnrichmentLanded(0, unconfirmed=self.unconfirmed)
        return EnrichmentLanded(len(writes), self.set_aside & {w.attempt_id for w in writes})


class AsyncRecordingLog(RecordingLog):
    async def pending_enrichment(self, llm_server, *, limit):
        return RecordingLog.pending_enrichment(self, llm_server, limit=limit)

    async def newest_pending(self, llm_server):
        return RecordingLog.newest_pending(self, llm_server)

    async def enrich_attempts(self, writes):
        return RecordingLog.enrich_attempts(self, writes)


def run_sweep(
    flavour: str, log_rows, endpoint: Endpoint, *, passes=1, lands=True, set_aside=(),
    newest=None, unconfirmed=False, **budgeted,
):
    """
    One sweep through the flavour under test, over the endpoint given.
    ``budgeted`` is ``budget`` and ``clock``, passed through when given (#468).

    With ``lands``, every call here is held to **no lost pass** (#511). The
    command subtracts ``lost_passes`` from the failures that set its exit code,
    so one counted too many hides a real failure. Held here rather than test by
    test, so that it reaches every way a sweep in this file ends through this
    helper.
    """
    transport = httpx.MockTransport(endpoint)
    if flavour == "sync":
        log = RecordingLog(
            *log_rows, lands=lands, unconfirmed=unconfirmed, set_aside=set_aside, newest=newest
        )
        with httpx.Client(transport=transport) as client:
            report = sweep.sweep_sync(
                log, passes=passes, client=client, api_key=KEY, **budgeted
            )
    else:
        log = AsyncRecordingLog(
            *log_rows, lands=lands, unconfirmed=unconfirmed, set_aside=set_aside,
            newest=newest,
        )

        async def go():
            async with httpx.AsyncClient(transport=transport) as client:
                return await sweep.sweep_async(
                    log, passes=passes, client=client, api_key=KEY, **budgeted
                )

        report = asyncio.run(go())

    if lands:
        assert report.lost_passes == 0
    return log, report


@pytest.fixture(params=["sync", "async"])
def flavour(request):
    """
    Both, every time. The loops are written out twice, for the repositories'
    reason, and the judge path is the async one.
    """
    return request.param


# --------------------------------------------------------------------------
# The fetch
# --------------------------------------------------------------------------


def test_the_fetch_asks_the_generation_endpoint_by_query_id_with_the_key(flavour):
    """
    ``GET /api/v1/generation?id=…`` — the query form. The path form,
    ``/generation/{id}``, answered 404 for an id the query form found, live,
    2026-12-01 (#436's build-time check).
    """
    endpoint = Endpoint({"gen-found": (200, RECORD)})

    run_sweep(flavour, [[(OLD_FOUND, "gen-found", False)]], endpoint)

    (request,) = endpoint.requests
    assert request.method == "GET"
    assert str(request.url) == "https://openrouter.ai/api/v1/generation?id=gen-found"
    assert request.headers["authorization"] == "Bearer sk-or-test-key"


def test_the_working_set_is_asked_for_openrouter_rows_a_pass_at_a_time(flavour):
    log, _ = run_sweep(flavour, [], Endpoint({}))

    assert log.asked == [("openrouter", 100)]


def test_the_server_name_is_the_one_the_socket_captures_as():
    """The working set filters on ``llm_server``, which the socket wrote."""
    from ai_common.call_log.capture import socket_patch

    assert sweep.LLM_SERVER == "openrouter"
    assert socket_patch.CAPTURE[("openrouter.ai", "/api/v1/chat/completions")] == "openrouter"


# --------------------------------------------------------------------------
# What each answer is written as
# --------------------------------------------------------------------------


def test_a_found_record_is_stamped_found_with_its_chain_latency_and_whole_body(flavour):
    """
    ``routing_chain`` is ``provider_responses[]`` verbatim, ``latency`` the
    record's, and ``generation_record`` the whole body. The successful entry's
    ``provider_name`` stays inside the chain: archived, and never a write of
    its own (#436). Found at any age — this row is young.
    """
    endpoint = Endpoint({"gen-found": (200, RECORD)})

    log, report = run_sweep(flavour, [[(OLD_FOUND, "gen-found", False)]], endpoint)

    assert log.written == [[
        EnrichmentWrite(
            OLD_FOUND,
            EnrichmentOutcome.FOUND,
            routing_chain=[
                {"provider_name": "Parasail", "status": 429, "latency": 120},
                {"provider_name": "Wafer", "status": 200, "latency": 656},
            ],
            latency=656,
            generation_record={
                "data": {
                    "id": "gen-found",
                    "latency": 656,
                    "provider_name": "Wafer",
                    "provider_responses": [
                        {"provider_name": "Parasail", "status": 429, "latency": 120},
                        {"provider_name": "Wafer", "status": 200, "latency": 656},
                    ],
                    "total_cost": 1.0405e-05,
                    "workspace_id": "<redacted>",
                }
            },
        )
    ]]
    assert (report.found, report.written) == (1, 1)


def test_a_young_404_writes_no_stamp_only_the_look(flavour):
    """
    The record is not readable immediately — five observations, 6.84 s to
    13.84 s — so a 404 inside the give-up bound is a deferral, never a stamp
    (#23).
    """
    endpoint = Endpoint({"gen-young": NOT_FOUND})

    log, report = run_sweep(flavour, [[(YOUNG_404, "gen-young", False)]], endpoint)

    assert log.written == [[EnrichmentWrite(YOUNG_404, None)]]
    assert report.deferred == 1


@pytest.mark.parametrize(
    "answer",
    [ROUTE_404, (404, b"<html><body>404 Not Found</body></html>"),
     (404, {"error": {"message": "Generation gen-other not found", "code": 404}}),
     (404, {"error": "Generation gen-old not found"})],
    ids=["a-route", "a-cdn-page", "another-generation", "error-not-an-object"],
)
def test_a_404_that_names_no_generation_asked_is_a_failure_not_absent(flavour, answer):
    """
    Round 4, C2: any 404 was *absent*, so a route, a proxy or a CDN answering
    404 to everything stamped a backlog ``ABSENT`` — permanently gone. Only a
    404 whose JSON error names the id asked for is the endpoint's; any other
    is a failure, and the record behind it tells the control the row's own.
    """
    endpoint = Endpoint({"gen-old": answer, "gen-ok": (200, RECORD)})
    rows = [(OLD_404, "gen-old", True), (OLD_FOUND, "gen-ok", True)]

    log, _ = run_sweep(flavour, [rows], endpoint)

    assert log.written[0][0] == EnrichmentWrite(OLD_404, EnrichmentOutcome.UNREACHABLE)


def test_a_route_answering_404_to_everything_stamps_nothing_absent(flavour):
    """The review's measurement: five past-bound rows, every 404 a route's. Was five ABSENT."""
    ids = [OLD_404, OLD_FOUND, YOUNG_404, ROW_4, ROW_5]
    endpoint = Endpoint({f"gen-{i}": ROUTE_404 for i in range(5)})
    rows = [(attempt_id, f"gen-{i}", True) for i, attempt_id in enumerate(ids)]

    log, report = run_sweep(flavour, [rows], endpoint)

    assert all(w.outcome is None for w in log.written[0])
    assert report.absent == 0
    assert report.stopped == (
        "the generation endpoint failed a control fetch of a later row "
        "(a 404 that is not the generation endpoint's; a 404 that is not the "
        "generation endpoint's; then a 404 that is not the generation endpoint's)"
    )


@pytest.mark.parametrize(
    "answer",
    [
        (404, {"error": {"message": "Cannot GET /api/v1/generation?id=gen-old", "code": 404}}),
        (404, {"message": "Route GET:/api/v1/generation?id=gen-old not found",
               "error": "Not Found", "statusCode": 404}),
        (404, {"error": {"message": "Generation gen-old not found", "code": 400}}),
        (404, {"error": {"message": "Generation gen-old not found."}}),
        (404, {"message": "Generation gen-old not found", "code": 404}),
    ],
    ids=["echoes-the-url", "a-top-level-message", "another-code", "reworded",
         "the-sentence-outside-the-envelope"],
)
def test_only_the_endpoints_exact_404_is_absent(flavour, answer):
    """
    Round 5, C2: the id somewhere in the message was accepted, so a 404
    echoing the URL stamped ``ABSENT`` for good — measured. Only the observed
    sentence and code count; a rewording is a failure, loud, never ``ABSENT``.
    """
    endpoint = Endpoint({"gen-old": answer, "gen-ok": (200, RECORD)})
    rows = [(OLD_404, "gen-old", True), (OLD_FOUND, "gen-ok", True)]

    log, report = run_sweep(flavour, [rows], endpoint)

    assert log.written[0][0] == EnrichmentWrite(OLD_404, EnrichmentOutcome.UNREACHABLE)
    assert report.absent == 0


@pytest.mark.parametrize("empty", ["", "  "])
def test_an_empty_generation_id_is_never_asked_and_never_absent(flavour, empty):
    """
    Round 5, C2: ``"" in "Not Found"`` is true, so a row with an empty id and
    any 404 was stamped ``ABSENT`` — measured. The socket stores any string,
    ``""`` included. Such a row is a failure that sends no request, judged by
    the control like any other.
    """
    endpoint = Endpoint({"gen-ok": (200, RECORD)})
    rows = [(OLD_404, empty, True), (OLD_FOUND, "gen-ok", True)]

    log, report = run_sweep(flavour, [rows], endpoint)

    assert endpoint.asked == ["gen-ok"]
    assert report.fetched == 1
    assert log.written[0][0] == EnrichmentWrite(OLD_404, EnrichmentOutcome.UNREACHABLE)


@pytest.mark.parametrize("newest", ["", None])
def test_an_empty_id_is_never_a_control(flavour, newest):
    """The newest row's id, or the last row's, may be empty too: never asked."""
    endpoint = Endpoint({"gen-1": (502, b""), "gen-2": (502, b"")})
    rows = [(OLD_404, "gen-1", True), (OLD_FOUND, "gen-2", True), (YOUNG_404, "", False)]

    log, report = run_sweep(flavour, [rows], endpoint, newest=newest)

    assert endpoint.asked == ["gen-1", "gen-2"]
    assert [w.outcome for w in log.written[0]] == [None, None, None]
    assert report.stopped is None


def test_the_later_row_control_is_the_last_one_with_an_id(flavour):
    """
    The pass's very last row has an empty id: the control is the last row
    before it that has one, so an outage still stops the pass at its third
    fetch rather than running through every row.
    """
    endpoint = Endpoint({f"gen-{i}": (502, b"") for i in range(5)})
    rows = [(uuid.UUID(int=i + 1), f"gen-{i}", True) for i in range(5)]
    rows.append((uuid.UUID(int=99), "", True))

    _, report = run_sweep(flavour, [rows], endpoint)

    assert endpoint.asked == ["gen-0", "gen-1", "gen-4"]
    assert report.stopped == (
        "the generation endpoint failed a control fetch of a later row (502; 502; then 502)"
    )


def test_a_200_for_another_generation_is_a_failure_not_found(flavour):
    """
    Round 5, the same class on the 200 path: a record is ``FOUND`` for good,
    so it must be the record of the id asked — its ``data.id``, as the one
    archived record's was.
    """
    other = {"data": {**RECORD["data"], "id": "gen-someone-else"}}
    endpoint = Endpoint({"gen-1": (200, other), "gen-ok": (200, RECORD)})
    rows = [(OLD_404, "gen-1", True), (OLD_FOUND, "gen-ok", True)]

    log, report = run_sweep(flavour, [rows], endpoint)

    assert log.written[0][0] == EnrichmentWrite(OLD_404, EnrichmentOutcome.UNREACHABLE)
    assert report.found == 1


def test_an_old_404_is_stamped_absent(flavour):
    endpoint = Endpoint({"gen-old": NOT_FOUND})

    log, report = run_sweep(flavour, [[(OLD_404, "gen-old", True)]], endpoint)

    assert log.written == [[EnrichmentWrite(OLD_404, EnrichmentOutcome.ABSENT)]]
    assert report.absent == 1


# Every answer that is neither a record, a 404 nor a refusal, with the detail
# the sweep names it by.
FAILURES = {
    "502": ((502, b"bad gateway"), "502"),
    "500": ((500, {"error": {}}), "500"),
    "400": ((400, {"error": {}}), "400"),
    "403": ((403, {"error": {}}), "403"),
    "410": ((410, {"error": {}}), "410"),
    "timeout": (httpx.ReadTimeout("timed out"), "ReadTimeout"),
    "connect": (httpx.ConnectError("connection refused"), "ConnectError"),
    "decoding": (httpx.DecodingError("bad gzip"), "DecodingError"),
    "redirects": (httpx.TooManyRedirects("loop"), "TooManyRedirects"),
    "not-json": ((200, b"<html>not json</html>"), "a 200 that is not a record"),
    "no-data": ((200, {"error": "no data key"}), "a 200 that is not a record"),
    "data-not-object": ((200, {"data": "not an object"}), "a 200 that is not a record"),
    "a-list": ((200, [1, 2]), "a 200 that is not a record"),
}


@pytest.mark.parametrize("failure", FAILURES)
@pytest.mark.parametrize(
    "past_bound, expected",
    [(True, EnrichmentOutcome.UNREACHABLE), (False, None)],
    ids=["old-stamped-unreachable", "young-deferred"],
)
def test_a_failure_the_endpoint_answered_after_is_the_rows_and_the_pass_goes_on(
    flavour, failure, past_bound, expected
):
    """
    One fetch cannot say whether a failure is the row's or the endpoint's, so
    the next fetch is the control (#436's review round 2). Answered — a record
    here — the failure was the row's: past the bound it is stamped
    ``UNREACHABLE``, inside it deferred, and the pass goes on. Every
    ``httpx.RequestError`` is a failure and none escapes the pass; a status the
    sweep has no row for — a 400, a 403, a 410 — is a failure and not a
    refusal (F2); a 200 that is not a record is a failure too.
    """
    answer, _ = FAILURES[failure]
    endpoint = Endpoint({"gen-1": answer, "gen-2": (200, RECORD)})
    rows = [(OLD_404, "gen-1", past_bound), (OLD_FOUND, "gen-2", True)]

    log, report = run_sweep(flavour, [rows], endpoint)

    assert endpoint.asked == ["gen-1", "gen-2"]
    assert [(w.attempt_id, w.outcome) for w in log.written[0]] == [
        (OLD_404, expected), (OLD_FOUND, EnrichmentOutcome.FOUND),
    ]
    assert report.unreachable == (1 if past_bound else 0)
    assert report.stopped is None


@pytest.mark.parametrize("failure", FAILURES)
def test_an_outage_stamps_nothing_and_ends_the_pass_at_the_second_failure(flavour, failure):
    """
    F1: five past-bound rows, the endpoint failing all of them alike. Before
    round 2 a 5xx was stamped on sight and the pass went on — five permanent
    ``UNREACHABLE`` stamps from one outage. Now the second failure in a row
    says it is the endpoint's: both rows are deferred, nothing is stamped, and
    the sweep stops, so an exit waits out three fetches and not a hundred. The
    control with nothing answered is the newest pending row, which this
    repository cannot name, so the pass's last row stands in (round 4).
    """
    answer, detail = FAILURES[failure]
    ids = [OLD_404, OLD_FOUND, YOUNG_404, ROW_4, ROW_5]
    endpoint = Endpoint({f"gen-{i}": answer for i in range(5)})
    rows = [(attempt_id, f"gen-{i}", True) for i, attempt_id in enumerate(ids)]

    log, report = run_sweep(flavour, [rows], endpoint, passes=3)

    assert endpoint.asked == ["gen-0", "gen-1", "gen-4"]
    assert log.written == [[EnrichmentWrite(OLD_404, None), EnrichmentWrite(OLD_FOUND, None)]]
    assert (report.unreachable, report.deferred) == (0, 2)
    assert report.stopped == (
        "the generation endpoint failed a control fetch of a later row "
        f"({detail}; {detail}; then {detail})"
    )


def test_an_outage_after_answered_rows_is_told_by_the_control_and_stamps_nothing(flavour):
    """
    The endpoint answered the first row and then failed everything: the two
    failures in a row get a control fetch of the answered id, which fails too,
    so the fault is the endpoint's — both rows deferred, the pass over.
    """
    endpoint = Endpoint({
        "gen-ok": [(200, RECORD), (503, b"")], "gen-1": (502, b""), "gen-2": (502, b""),
        "gen-3": (200, RECORD),
    })
    rows = [(OLD_FOUND, "gen-ok", True), (OLD_404, "gen-1", True), (YOUNG_404, "gen-2", True),
            (ROW_4, "gen-3", True)]

    log, report = run_sweep(flavour, [rows], endpoint)

    assert endpoint.asked == ["gen-ok", "gen-1", "gen-2", "gen-ok"]
    assert [(w.attempt_id, w.outcome) for w in log.written[0]] == [
        (OLD_FOUND, EnrichmentOutcome.FOUND), (OLD_404, None), (YOUNG_404, None),
    ]
    assert report.stopped == (
        "the generation endpoint failed a control fetch of an id it had answered "
        "(502; 502; then 503)"
    )


def test_two_failures_in_a_row_the_control_answers_are_both_the_rows_own(flavour):
    """
    F8 (#436's review round 3): before, the second failure ended the pass
    unjudged, so two rows failing for good side by side were deferred together
    for ever. Now the answered id is asked again; it answers, so both failures
    were their rows' own, the past-bound one is stamped, and the pass goes on.
    """
    endpoint = Endpoint({
        "gen-ok": NOT_FOUND, "gen-1": (400, {}), "gen-2": (502, b""), "gen-3": (200, RECORD),
    })
    rows = [(OLD_FOUND, "gen-ok", False), (OLD_404, "gen-1", True), (YOUNG_404, "gen-2", False),
            (ROW_4, "gen-3", True)]

    log, report = run_sweep(flavour, [rows], endpoint)

    assert endpoint.asked == ["gen-ok", "gen-1", "gen-2", "gen-ok", "gen-3"]
    assert [(w.attempt_id, w.outcome) for w in log.written[0]] == [
        (OLD_FOUND, None), (OLD_404, EnrichmentOutcome.UNREACHABLE), (YOUNG_404, None),
        (ROW_4, EnrichmentOutcome.FOUND),
    ]
    assert report.stopped is None


@pytest.mark.parametrize(
    "rows, asked",
    [
        ([(OLD_FOUND, "gen-ok", False), (OLD_404, "gen-1", True), (YOUNG_404, "gen-2", True)],
         ["gen-ok", "gen-1", "gen-2", "gen-ok"]),
        ([(OLD_FOUND, "gen-ok", False), (OLD_404, "gen-1", True)],
         ["gen-ok", "gen-1", "gen-ok"]),
    ],
    ids=["after-two-failures", "at-the-end-of-the-pass"],
)
def test_a_refused_control_is_named_a_refusal_not_an_outage(flavour, rows, asked):
    """
    Round 3, R2-2: a control the endpoint refused was reported as *failed twice
    in a row*, a rate limit named as an outage. It is the refusal's wording,
    as when a row is refused, and the failures it would have judged are
    deferred.
    """
    endpoint = Endpoint({
        "gen-ok": [(200, RECORD), (429, {})], "gen-1": (502, b""), "gen-2": (502, b""),
    })

    log, report = run_sweep(flavour, [rows], endpoint)

    assert endpoint.asked == asked
    assert all(w.outcome is None for w in log.written[0][1:])
    assert report.stopped == "the generation endpoint refused the sweep (429)"


def test_a_failure_no_row_followed_is_judged_by_one_control_fetch(flavour):
    """
    The pass's last row failed and it is past the bound, so a stamp hangs on
    the verdict: the id the pass last saw answered is asked again. Answered,
    the failure was the row's.
    """
    endpoint = Endpoint({"gen-ok": (200, RECORD), "gen-bad": (502, b"bad gateway")})
    rows = [(OLD_FOUND, "gen-ok", False), (OLD_404, "gen-bad", True)]

    log, report = run_sweep(flavour, [rows], endpoint)

    assert endpoint.asked == ["gen-ok", "gen-bad", "gen-ok"]
    assert [(w.attempt_id, w.outcome) for w in log.written[0]] == [
        (OLD_FOUND, EnrichmentOutcome.FOUND), (OLD_404, EnrichmentOutcome.UNREACHABLE),
    ]
    assert report.fetched == 3
    assert report.stopped is None


def test_a_control_fetch_that_fails_is_the_endpoint_and_ends_the_sweep(flavour):
    """The endpoint failed the control too: the row is deferred and the sweep stops."""
    endpoint = Endpoint({
        "gen-ok": [(200, RECORD), (503, b"unavailable")], "gen-bad": (502, b"bad gateway"),
    })
    rows = [(OLD_FOUND, "gen-ok", False), (OLD_404, "gen-bad", True)]

    log, report = run_sweep(flavour, [rows], endpoint)

    assert endpoint.asked == ["gen-ok", "gen-bad", "gen-ok"]
    assert [(w.attempt_id, w.outcome) for w in log.written[0]] == [
        (OLD_FOUND, EnrichmentOutcome.FOUND), (OLD_404, None),
    ]
    assert report.stopped == (
        "the generation endpoint failed a control fetch of an id it had answered "
        "(502; then 503)"
    )


@pytest.mark.parametrize(
    "rows",
    [
        [(OLD_FOUND, "gen-ok", False), (OLD_404, "gen-bad", False)],
        [(OLD_404, "gen-bad", True)],
        [(YOUNG_404, "gen-young", False), (OLD_404, "gen-bad", True)],
    ],
    ids=["inside-the-bound", "alone-in-the-pass", "nothing-answered-but-a-young-404"],
)
def test_no_control_fetch_when_no_stamp_hangs_on_it_or_nothing_was_answered(flavour, rows):
    """
    Inside the bound the row is deferred whatever the verdict, so nothing is
    asked twice. Alone in the pass there is no answered id to ask, and the
    failure is unproven: deferred, never stamped — the trade the module
    docstring records. A young 404 *is* an answer, so the third case asks it.
    """
    endpoint = Endpoint({
        "gen-ok": (200, RECORD), "gen-bad": (502, b"bad gateway"), "gen-young": NOT_FOUND,
    })

    log, report = run_sweep(flavour, [rows], endpoint)

    if rows[0][1] == "gen-young":
        assert endpoint.asked == ["gen-young", "gen-bad", "gen-young"]
        assert log.written[0][-1] == EnrichmentWrite(OLD_404, EnrichmentOutcome.UNREACHABLE)
        return
    assert endpoint.asked == [gid for _, gid, _ in rows]
    assert log.written[0][-1] == EnrichmentWrite(OLD_404, None)
    assert report.stopped is None


def test_a_failure_judged_the_rows_is_said(flavour, caplog):
    endpoint = Endpoint({"gen-bad": (403, {}), "gen-ok": NOT_FOUND})
    rows = [(OLD_404, "gen-bad", True), (YOUNG_404, "gen-ok", False)]

    with caplog.at_level(logging.WARNING, logger="ai_common.call_log.sweep"):
        run_sweep(flavour, [rows], endpoint)

    assert caplog.messages == [
        "Enrichment sweep: gen-bad failed (403) while the endpoint answered a fetch "
        "after it; to be stamped UNREACHABLE when the pass commits."
    ]


@pytest.mark.parametrize("status", [401, 402, 429])
def test_a_refusal_is_a_look_and_ends_the_pass_never_a_terminal_stamp(flavour, status):
    """
    No key, no credit, too fast: about the requester by definition, never the
    generation, so no outcome may be stamped from one — not even past the bound,
    where ``UNREACHABLE`` would make a key we can fix into a permanent verdict.
    Every later fetch would be refused the same way, so the pass ends. Only
    these three (F2): a 403 is a failure, above.
    """
    endpoint = Endpoint({"gen-1": (status, {"error": {}}), "gen-2": (200, RECORD)})
    rows = [(OLD_404, "gen-1", True), (OLD_FOUND, "gen-2", True)]

    log, report = run_sweep(flavour, [rows], endpoint)

    assert endpoint.asked == ["gen-1"]
    assert log.written == [[EnrichmentWrite(OLD_404, None)]]
    assert report.stopped == f"the generation endpoint refused the sweep ({status})"


def test_a_refusal_after_a_failure_leaves_the_failure_unproven(flavour):
    """The refusal is no answer about any generation, so the failure before it is deferred."""
    endpoint = Endpoint({"gen-1": (502, b""), "gen-2": (429, {}), "gen-3": (200, RECORD)})
    rows = [(OLD_404, "gen-1", True), (OLD_FOUND, "gen-2", True), (YOUNG_404, "gen-3", True)]

    log, report = run_sweep(flavour, [rows], endpoint)

    assert endpoint.asked == ["gen-1", "gen-2"]
    assert log.written == [[EnrichmentWrite(OLD_404, None), EnrichmentWrite(OLD_FOUND, None)]]
    assert report.stopped == "the generation endpoint refused the sweep (429)"


@pytest.mark.parametrize(
    "data, chain, latency",
    [
        ({"id": "gen-1", "latency": "656", "provider_responses": "Wafer"}, None, None),
        ({"id": "gen-1", "latency": True, "provider_responses": None}, None, None),
        ({"id": "gen-1", "latency": 656.5}, None, 656.5),
    ],
    ids=["strings", "a-bool-and-a-null", "no-chain"],
)
def test_a_promoted_column_takes_only_a_value_of_its_type_the_record_keeps_all(
    flavour, data, chain, latency
):
    """
    A string bound to the ``latency`` column would have the row's write
    refused and set aside, and the finding lost with it. So a promoted column
    is written only when it has the column's type; the whole record is
    archived either way, and the record wins any dispute with a promoted
    column (#18).
    """
    endpoint = Endpoint({"gen-1": (200, {"data": data})})

    log, _ = run_sweep(flavour, [[(OLD_FOUND, "gen-1", False)]], endpoint)

    assert log.written == [[EnrichmentWrite(
        OLD_FOUND, EnrichmentOutcome.FOUND,
        routing_chain=chain, latency=latency, generation_record={"data": data},
    )]]


# --------------------------------------------------------------------------
# Passes
# --------------------------------------------------------------------------


def full_pass(prefix: str, n: int = 100) -> list:
    return [(uuid.uuid4(), f"{prefix}-{i}", False) for i in range(n)]


def test_a_full_pass_is_followed_by_another_up_to_the_cap(flavour):
    first, second, third = full_pass("a"), full_pass("b"), full_pass("c")
    endpoint = Endpoint({gid: NOT_FOUND for _, gid, _ in first + second + third})

    log, report = run_sweep(flavour, [first, second, third], endpoint, passes=2)

    assert len(log.written) == 2
    assert report.fetched == 200


def test_an_empty_working_set_is_no_pass_at_all(flavour):
    """Nothing to fetch is not a pass: no write is attempted and none counted."""
    log, report = run_sweep(flavour, [], Endpoint({}), passes=3)

    assert log.written == []
    assert report.passes == 0
    assert report.line() == (
        "Enrichment sweep: 0 fetched in 0 passes — 0 found, 0 absent, "
        "0 unreachable, 0 deferred; 0 writes committed."
    )


def test_a_short_pass_is_the_last(flavour):
    """Fewer rows than the limit means the working set is exhausted."""
    rows = [(OLD_404, "gen-1", False)]
    endpoint = Endpoint({"gen-1": NOT_FOUND})

    log, _ = run_sweep(flavour, [rows, full_pass("never")], endpoint, passes=5)

    assert len(log.written) == 1


@pytest.mark.parametrize(
    ("unconfirmed", "reason"),
    [
        (False, "a pass failed on both its tries and is counted as not written"),
        (True, "a pass's commit was not confirmed, so the pass may have landed"),
    ],
    ids=["lost-on-both-tries", "commit-unconfirmed"],
)
def test_a_pass_reported_lost_ends_the_sweep_and_says_which_way(
    flavour, caplog, unconfirmed, reason
):
    """
    With every refusal of one row's write set aside by the repository, a pass
    that still did not land is the database's, and the next pass would fail
    the same way; the sweep stops and says so. A pass whose commit was not
    confirmed (#465) stops it too, though its next pass may well land. Both
    report 0 written, and until #511 both got one reason; the line now names
    which. The first does not say *rolled back*: a retry whose commit lost its
    acknowledgement gets it too, and may have landed. The counts are of what
    was committed, so neither counts an outcome.
    """
    first = full_pass("a")
    endpoint = Endpoint({gid: NOT_FOUND for _, gid, _ in first})

    with caplog.at_level(logging.INFO):
        log, report = run_sweep(
            flavour, [first, full_pass("b")], endpoint, passes=5, lands=False,
            unconfirmed=unconfirmed,
        )

    assert len(log.written) == 1
    assert (report.written, report.lost_passes) == (0, 1)
    assert (report.found, report.absent, report.unreachable, report.deferred) == (0, 0, 0, 0)
    assert report.stopped == reason
    assert f"Stopped: {reason}." in caplog.text


def test_no_key_skips_the_sweep_and_says_so(flavour, caplog, monkeypatch):
    """No fetch can succeed without the key; the sweep reads no rows."""
    monkeypatch.setattr(sweep, "_api_key", lambda: "")
    rows = [(OLD_404, "gen-1", True)]
    log = RecordingLog(rows) if flavour == "sync" else AsyncRecordingLog(rows)

    with caplog.at_level(logging.INFO):
        if flavour == "sync":
            report = sweep.sweep_sync(log, passes=1, client=None)
        else:
            report = asyncio.run(sweep.sweep_async(log, passes=1, client=None))

    assert log.asked == []
    assert report.stopped == "no OPENROUTER_API_KEY"
    assert report.lost_passes == 0
    assert "Enrichment sweep skipped: no OPENROUTER_API_KEY" in caplog.text


def test_the_sweep_reports_one_line(flavour, caplog):
    endpoint = Endpoint({
        "gen-found": (200, RECORD), "gen-young": NOT_FOUND, "gen-old": NOT_FOUND,
    })
    rows = [
        (OLD_FOUND, "gen-found", True), (YOUNG_404, "gen-young", False),
        (OLD_404, "gen-old", True),
    ]

    with caplog.at_level(logging.INFO, logger="ai_common.call_log.sweep"):
        run_sweep(flavour, [rows], endpoint)

    assert caplog.messages == [
        "Enrichment sweep: 3 fetched in 1 pass — 1 found, 1 absent, 0 unreachable, "
        "1 deferred; 3 writes committed."
    ]


def test_a_set_aside_row_is_counted_as_the_deferral_it_became(flavour, caplog):
    """
    The repository committed the row's deferral in place of its refused stamp
    (F4), so the report counts a deferral and says so, and the sweep goes on.
    """
    endpoint = Endpoint({"gen-found": (200, RECORD), "gen-old": NOT_FOUND})
    rows = [(OLD_FOUND, "gen-found", True), (OLD_404, "gen-old", True)]

    with caplog.at_level(logging.INFO, logger="ai_common.call_log.sweep"):
        _, report = run_sweep(flavour, [rows], endpoint, set_aside={OLD_FOUND})

    assert (report.found, report.absent, report.deferred, report.set_aside) == (0, 1, 1, 1)
    assert report.stopped is None
    assert caplog.messages == [
        "Enrichment sweep: the database refused the FOUND write for attempt "
        "aaaaaaaa-0000-4000-8000-000000000001; it was deferred instead.",
        "Enrichment sweep: 2 fetched in 1 pass — 0 found, 1 absent, 0 unreachable, "
        "1 deferred; 2 writes committed. 1 set aside: the database refused the "
        "write, and the row was deferred instead.",
    ]


@pytest.mark.parametrize("flavour", ["sync", "async"])
def test_the_client_the_sweep_builds_itself_times_out_and_follows_no_redirect(
    flavour, monkeypatch
):
    """
    C7: every other test hands the sweep a client, so the one it builds was
    held by nothing — a mutant adding ``follow_redirects=True`` survived. Its
    arguments are a literal here, and a redirect is read as the failure it is
    rather than followed, then closed with the sweep.
    """
    endpoint = Endpoint({"gen-1": (302, b""), "gen-2": NOT_FOUND})
    built, clients = [], []
    real = httpx.Client if flavour == "sync" else httpx.AsyncClient

    def build(**kwargs):
        built.append(kwargs)
        clients.append(real(transport=httpx.MockTransport(endpoint), **kwargs))
        return clients[-1]

    monkeypatch.setattr(httpx, "Client" if flavour == "sync" else "AsyncClient", build)
    log = (RecordingLog if flavour == "sync" else AsyncRecordingLog)(
        [(OLD_404, "gen-1", True), (YOUNG_404, "gen-2", False)]
    )

    if flavour == "sync":
        sweep.sweep_sync(log, passes=1, api_key=KEY)
    else:
        asyncio.run(sweep.sweep_async(log, passes=1, api_key=KEY))

    assert built == [{"timeout": 10.0}]
    assert endpoint.asked == ["gen-1", "gen-2"]
    assert log.written[0][0] == EnrichmentWrite(OLD_404, EnrichmentOutcome.UNREACHABLE)
    assert clients[0].is_closed


# --------------------------------------------------------------------------
# No one row holds up the rest (#436's review round 2, C1)
# --------------------------------------------------------------------------


class ClockedStore:
    """
    Pending rows served the way the working-set query serves them: unstamped,
    outside the 60 s floor on the store's clock, least recently looked at
    first, then oldest. Every write of one pass is stamped with one time, as
    ``now()`` is the transaction's start in Postgres. ``refuse`` names rows
    whose stamp the database refuses, set aside as a deferral as
    ``enrich_attempts`` does. The order is the statement's, pinned as compiled
    SQL in ``test_db_repos.py``; this applies it, so the scenarios below say
    what that order and the sweep do together, and nothing about the SQL.
    Sweeps here run one after another, so none writes a stamped row, and a
    write to one fails the test rather than restating a guard (see
    :class:`Store`).
    """

    def __init__(self, rows, refuse=()):
        self.now = 0.0
        self.refuse = set(refuse)
        self.rows = {
            attempt_id: {"generation_id": gid, "past_bound": old, "started": i,
                         "looked_at": None, "looks": 0, "outcome": None}
            for i, (attempt_id, gid, old) in enumerate(rows)
        }

    def pending_enrichment(self, llm_server, *, limit):
        eligible = [
            (attempt_id, row) for attempt_id, row in self.rows.items()
            if row["outcome"] is None
            and (row["looked_at"] is None or self.now - row["looked_at"] >= 60)
        ]
        eligible.sort(key=lambda item: (
            item[1]["looked_at"] is not None, item[1]["looked_at"] or 0, item[1]["started"],
        ))
        return [(a, row["generation_id"], row["past_bound"]) for a, row in eligible][:limit]

    def newest_pending(self, llm_server):
        pending = [row for row in self.rows.values() if row["outcome"] is None]
        return max(pending, key=lambda row: row["started"])["generation_id"] if pending else None

    def enrich_attempts(self, writes):
        set_aside = set()
        for write in writes:
            row = self.rows[write.attempt_id]
            assert row["outcome"] is None, "one sweep at a time wrote a stamped row"
            outcome = write.outcome
            if outcome is not None and write.attempt_id in self.refuse:
                set_aside.add(write.attempt_id)
                outcome = None
            row.update(looks=row["looks"] + 1, looked_at=self.now, outcome=outcome)
        return EnrichmentLanded(len(writes), frozenset(set_aside))

    def sweep(self, endpoint, *, passes=20):
        with httpx.Client(transport=httpx.MockTransport(endpoint)) as client:
            report = sweep.sweep_sync(self, passes=passes, client=client, api_key=KEY)
        self.now += 61
        return report

    def outcomes(self):
        return {a: row["outcome"] for a, row in self.rows.items()}


FOUR = [(OLD_404, "gen-bad", False), (OLD_FOUND, "gen-a", False),
        (YOUNG_404, "gen-b", False), (ROW_4, "gen-c", False)]


@pytest.mark.parametrize("failure", ["400", "403", "410", "502", "timeout", "a-list"])
@pytest.mark.parametrize("past_bound", [False, True], ids=["young", "old"])
def test_a_row_failing_for_good_holds_up_no_other_row(failure, past_bound):
    """
    The review's measurement, F2 and its siblings: the oldest of four rows
    gets the same failure at every look, the other three are records. Before
    round 2 a 400, 403 or 410 ended every pass on that row and 0 of 3 were
    ever found. Now all three are found in the first sweep; the failing row is
    stamped ``UNREACHABLE`` there if it is past the bound, and otherwise is
    asked once a sweep.
    """
    answer, _ = FAILURES[failure]
    rows = [(OLD_404, "gen-bad", past_bound)] + FOUR[1:]
    endpoint = Endpoint({"gen-bad": answer, **{g: (200, RECORD) for _, g, _ in FOUR[1:]}})
    store = ClockedStore(rows)

    store.sweep(endpoint)
    assert store.outcomes() == {
        OLD_404: EnrichmentOutcome.UNREACHABLE if past_bound else None,
        OLD_FOUND: EnrichmentOutcome.FOUND,
        YOUNG_404: EnrichmentOutcome.FOUND,
        ROW_4: EnrichmentOutcome.FOUND,
    }
    for _ in range(4):
        store.sweep(endpoint)
    assert endpoint.asked.count("gen-bad") == (1 if past_bound else 5)


def test_a_row_the_database_refuses_holds_up_no_other_row():
    """
    F4, the review's measurement: the oldest row's write is refused whenever
    it is in a pass. Before round 2 the pass rolled back, the sweep stopped,
    and 0 of 3 were ever found. Now its write is set aside as a deferral, the
    other three are found in the first sweep, and the refused row is asked
    once a sweep and never stops one.
    """
    endpoint = Endpoint({g: (200, RECORD) for _, g, _ in FOUR})
    store = ClockedStore(FOUR, refuse={OLD_404})

    reports = [store.sweep(endpoint) for _ in range(5)]

    assert store.outcomes() == {
        OLD_404: None,
        OLD_FOUND: EnrichmentOutcome.FOUND,
        YOUNG_404: EnrichmentOutcome.FOUND,
        ROW_4: EnrichmentOutcome.FOUND,
    }
    assert endpoint.asked.count("gen-bad") == 5
    assert [r.stopped for r in reports] == [None] * 5
    assert [r.set_aside for r in reports] == [1] * 5


def test_two_rows_failing_with_nothing_answered_ask_the_newest_pending_row():
    """
    Round 4, C1: two failures with no answered id ended the sweep, so the
    rows behind them waited a sweep. Now the newest pending row is the
    control; it answers, both failures were their rows' own, and the pass
    goes on to the rows behind them, in the same sweep.
    """
    rows = [(OLD_404, "gen-bad-1", False), (OLD_FOUND, "gen-bad-2", False),
            (YOUNG_404, "gen-a", False), (ROW_4, "gen-b", False)]
    endpoint = Endpoint({
        "gen-bad-1": (400, {}), "gen-bad-2": (400, {}),
        "gen-a": (200, RECORD), "gen-b": (200, RECORD),
    })
    store = ClockedStore(rows)

    report = store.sweep(endpoint)

    assert endpoint.asked == ["gen-bad-1", "gen-bad-2", "gen-b", "gen-a", "gen-b"]
    assert (store.outcomes()[YOUNG_404], store.outcomes()[ROW_4]) == (
        EnrichmentOutcome.FOUND, EnrichmentOutcome.FOUND,
    )
    assert report.stopped is None


@pytest.mark.parametrize("block_size", [6, 150])
def test_a_never_looked_block_at_the_head_holds_up_no_healthy_row(block_size):
    """
    The review's round-4 measurement: a block of never-looked rows answering
    403 — the rotated-key block — ahead of three healthy rows, the standalone
    shape. Before, the healthy rows were found in sweep 4 behind a block of
    six, and every sweep stopped. Now they are found in the first sweep and
    nothing stops — for a block longer than a pass too, which the pass's own
    last row could not have reached past: the newest pending row does.
    """
    block = [(uuid.UUID(int=i + 1), f"gen-bad-{i}", False) for i in range(block_size)]
    healthy = [(uuid.UUID(int=10_000 + i), f"gen-ok-{i}", False) for i in range(3)]
    endpoint = Endpoint({
        **{g: (403, {}) for _, g, _ in block}, **{g: (200, RECORD) for _, g, _ in healthy},
    })
    store = ClockedStore(block + healthy)

    report = store.sweep(endpoint)

    assert [store.outcomes()[a] for a, _, _ in healthy] == [EnrichmentOutcome.FOUND] * 3
    assert all(store.outcomes()[a] is None for a, _, _ in block)
    assert report.stopped is None


def test_a_failed_control_of_the_newest_row_stops_the_sweep_and_says_which():
    """
    The trade the docstring records: the newest row failing on its own account
    reads as an outage, and the sweep stops — until a newer row is written.
    """
    rows = [(OLD_404, "gen-bad-1", False), (OLD_FOUND, "gen-bad-2", False),
            (YOUNG_404, "gen-a", False), (ROW_4, "gen-newest", False)]
    endpoint = Endpoint({
        "gen-bad-1": (400, {}), "gen-bad-2": (400, {}), "gen-a": (200, RECORD),
        "gen-newest": (500, {}),
    })
    store = ClockedStore(rows)

    report = store.sweep(endpoint)

    assert endpoint.asked == ["gen-bad-1", "gen-bad-2", "gen-newest"]
    assert report.stopped == (
        "the generation endpoint failed a control fetch of the newest pending row "
        "(400; 400; then 500)"
    )


@pytest.mark.parametrize(
    "newest, rows, asked, stopped",
    [
        (None,
         [(OLD_404, "gen-1", True), (OLD_FOUND, "gen-2", True), (YOUNG_404, "gen-3", False)],
         ["gen-1", "gen-2", "gen-3", "gen-3"], None),
        ("gen-2",
         [(OLD_404, "gen-1", True), (OLD_FOUND, "gen-2", True), (YOUNG_404, "gen-3", False)],
         ["gen-1", "gen-2", "gen-3", "gen-3"], None),
        ("gen-2",
         [(OLD_404, "gen-1", True), (OLD_FOUND, "gen-2", True)],
         ["gen-1", "gen-2"], None),
    ],
    ids=["newest-unread-falls-back-to-the-last-row", "newest-is-a-waiting-failure",
         "the-pair-is-the-tail-and-holds-the-newest"],
)
def test_the_control_falls_back_to_the_last_row_and_then_to_nothing(
    flavour, newest, rows, asked, stopped
):
    """
    The newest row unread — the read failed — or one of the failures itself,
    the pass's last row stands in. With no row left either, nothing in reach
    can judge the pair: both deferred, and nothing stops.
    """
    endpoint = Endpoint({"gen-1": (502, b""), "gen-2": (502, b""), "gen-3": NOT_FOUND})

    log, report = run_sweep(flavour, [rows], endpoint, newest=newest)

    assert endpoint.asked == asked
    assert [w.outcome for w in log.written[0][:2]] == (
        [EnrichmentOutcome.UNREACHABLE] * 2 if len(rows) == 3 else [None, None]
    )
    assert report.stopped is stopped


def test_the_newest_row_is_read_once_a_sweep_and_only_when_needed(flavour):
    rows = [(OLD_404, "gen-1", False), (OLD_FOUND, "gen-2", False), (YOUNG_404, "gen-3", False),
            (ROW_4, "gen-4", False), (ROW_5, "gen-5", False), (uuid.UUID(int=9), "gen-6", False)]
    endpoint = Endpoint({
        "gen-1": (502, b""), "gen-2": (502, b""), "gen-3": (502, b""), "gen-4": (502, b""),
        "gen-5": (502, b""), "gen-6": (502, b""), "gen-ok": NOT_FOUND,
    })

    log, _ = run_sweep(flavour, [rows], endpoint, newest="gen-ok")
    quiet, _ = run_sweep(flavour, [[(OLD_404, "gen-ok", False)]], Endpoint({"gen-ok": NOT_FOUND}))

    assert endpoint.asked == [
        "gen-1", "gen-2", "gen-ok", "gen-3", "gen-4", "gen-ok", "gen-5", "gen-6", "gen-ok",
    ]
    assert (log.newest_asked, quiet.newest_asked) == (1, 0)


@pytest.mark.parametrize("failure", ["400", "502", "timeout", "a-list"])
def test_two_past_bound_rows_failing_for_good_side_by_side_are_stamped(failure):
    """
    F8 as the review measured it: two past-bound rows failing at every look,
    two records behind them, one pass a sweep. Before round 3: six sweeps, six
    looks each, never stamped, every pass ended on them. Now the first sweep
    asks the newest pending row, which answers, and stamps both; the next
    sweeps have nothing left to ask.
    """
    answer, _ = FAILURES[failure]
    rows = [(OLD_404, "gen-bad-1", True), (OLD_FOUND, "gen-bad-2", True),
            (YOUNG_404, "gen-a", False), (ROW_4, "gen-b", False)]
    endpoint = Endpoint({
        "gen-bad-1": answer, "gen-bad-2": answer, "gen-a": (200, RECORD), "gen-b": (200, RECORD),
    })
    store = ClockedStore(rows)

    reports = [store.sweep(endpoint, passes=1) for _ in range(3)]

    assert store.outcomes() == {
        OLD_404: EnrichmentOutcome.UNREACHABLE,
        OLD_FOUND: EnrichmentOutcome.UNREACHABLE,
        YOUNG_404: EnrichmentOutcome.FOUND,
        ROW_4: EnrichmentOutcome.FOUND,
    }
    assert [r.fetched for r in reports] == [5, 0, 0]
    assert reports[0].stopped is None


def test_a_block_of_failing_rows_is_judged_in_one_pass():
    """
    The realistic shape of F8: a block of past-bound rows failing for good —
    every row written under a since-rotated key — behind one row the endpoint
    answers. Each pair costs a control fetch, and the whole block is stamped
    in the one pass an exit runs.
    """
    block = [(uuid.UUID(int=i), f"gen-bad-{i}", True) for i in range(6)]
    rows = [(OLD_FOUND, "gen-ok", False)] + block
    endpoint = Endpoint({"gen-ok": NOT_FOUND, **{g: (403, {}) for _, g, _ in block}})
    store = ClockedStore(rows)

    report = store.sweep(endpoint, passes=1)

    assert [store.outcomes()[a] for a, _, _ in block] == [EnrichmentOutcome.UNREACHABLE] * 6
    assert endpoint.asked.count("gen-ok") == 4
    assert (report.fetched, report.unreachable, report.stopped) == (10, 6, None)


# --------------------------------------------------------------------------
# Idempotence
# --------------------------------------------------------------------------


class Store:
    """
    The pending rows, kept the way the database keeps them for the sweep: a
    stamp takes a row out of the working set, and a look puts it behind the
    60 s floor, which this whole test runs inside. Applies what the statements
    say to an unstamped row; that the statements say it is
    ``test_db_repos.py``'s. One sweep at a time never writes a stamped row,
    since a stamp takes it out of the working set, so a write to one fails the
    test instead of being decided by a copy of a guard. Since #463 the guard
    depends on the outcome, and overlap is :class:`SharedStore`'s.
    """

    def __init__(self, rows):
        self.rows = {
            attempt_id: {"generation_id": gid, "past_bound": old, "outcome": None,
                         "stamped": False, "looks": 0, "record": None}
            for attempt_id, gid, old in rows
        }

    def pending_enrichment(self, llm_server, *, limit):
        return [
            (attempt_id, row["generation_id"], row["past_bound"])
            for attempt_id, row in self.rows.items()
            if not row["stamped"] and row["looks"] == 0
        ][:limit]

    def newest_pending(self, llm_server):
        pending = [row["generation_id"] for row in self.rows.values() if not row["stamped"]]
        return pending[-1] if pending else None

    def enrich_attempts(self, writes):
        for write in writes:
            row = self.rows[write.attempt_id]
            assert not row["stamped"], "one sweep at a time wrote a stamped row"
            row["looks"] += 1
            if write.outcome is not None:
                row.update(stamped=True, outcome=write.outcome, record=write.generation_record)
        return EnrichmentLanded(len(writes))


def test_a_second_sweep_over_the_same_fixtures_changes_nothing():
    """
    The acceptance criterion as stated: run twice, and the second run fetches
    nothing and writes nothing. Stamped rows have left the working set and the
    deferred one is behind the floor.
    """
    rows = [(OLD_FOUND, "gen-found", False), (YOUNG_404, "gen-young", False),
            (OLD_404, "gen-old", True)]
    endpoint = Endpoint({
        "gen-found": (200, RECORD), "gen-young": NOT_FOUND, "gen-old": NOT_FOUND,
    })
    store = Store(rows)

    with httpx.Client(transport=httpx.MockTransport(endpoint)) as client:
        sweep.sweep_sync(store, passes=5, client=client, api_key=KEY)
        after_first = {k: dict(v) for k, v in store.rows.items()}
        second = sweep.sweep_sync(store, passes=5, client=client, api_key=KEY)

    assert len(endpoint.requests) == 3
    assert store.rows == after_first
    assert (second.fetched, second.written) == (0, 0)
    assert {k: (v["outcome"], v["looks"]) for k, v in store.rows.items()} == {
        OLD_FOUND: (EnrichmentOutcome.FOUND, 1),
        YOUNG_404: (None, 1),
        OLD_404: (EnrichmentOutcome.ABSENT, 1),
    }


# --------------------------------------------------------------------------
# Overlapping sweeps (#463)
# --------------------------------------------------------------------------


def where_holds(clause, row: dict) -> bool:
    """
    Whether a statement's WHERE matches ``row``: the clause SQLAlchemy built,
    evaluated, so the guard under test is the one ``statements`` writes and
    not a copy of it here. Only the shapes the enrichment guards use. Anything
    else raises, so a guard rewritten into another shape fails loudly and
    never passes by being misread.
    """
    if isinstance(clause, elements.Grouping):
        return where_holds(clause.element, row)
    if isinstance(clause, elements.BooleanClauseList):
        parts = [where_holds(part, row) for part in clause.clauses]
        if clause.operator is operators.and_:
            return all(parts)
        if clause.operator is operators.or_:
            return any(parts)
    if isinstance(clause, elements.BinaryExpression):
        left = row[clause.left.name]
        if clause.operator is operators.is_ and isinstance(clause.right, elements.Null):
            return left is None
        if clause.operator is operators.is_not and isinstance(clause.right, elements.Null):
            return left is not None
        if clause.operator is operators.eq and isinstance(clause.right, elements.BindParameter):
            return left == clause.right.value
        if clause.operator is operators.eq and isinstance(clause.right, elements.TextClause):
            # The header arm's inline status (#520). A null ``left`` is SQL's
            # unknown, read as false; text that is not an integer raises.
            return left == int(clause.right.text)
        if clause.operator is operators.in_op and clause.left.name == "run_id":
            # The project term: the runs a subquery finds. The fake's row holds
            # its run's project, so the subquery's own WHERE is evaluated on it.
            return where_holds(clause.right.element.whereclause, {"project": row["project"]})
        if (
            clause.operator is operators.lt
            and clause.left.name == "last_enrich_attempt_at"
            and isinstance(clause.right, elements.BinaryExpression)
            and clause.right.operator is operators.sub
            and left is None
        ):
            # Here so the floor's `<` arm (#467) does not raise, and never
            # decisive: `OR` is evaluated eagerly above, so that an unread
            # shape in any arm still raises, and the only rows that reach
            # this are ones never looked at, whose `IS NULL` arm already
            # holds. Either return value passes every test (review round 1
            # of #514, M9). A row with a stamp time would reach `<` with a
            # non-null left and raise: a time against `now()` is what this
            # fake cannot evaluate. False is SQL's unknown, read as false.
            # Matched to the floor's own shape, `last_enrich_attempt_at <
            # now() - interval`, so any other `<` still raises (review round
            # 4 of #514).
            return False
    raise AssertionError(f"a WHERE shape this fake does not read: {clause!r}")


class SharedStore:
    """
    One table that several sweeps read and write, each through a
    :meth:`view` that holds its pass's writes until :meth:`commit` applies
    them. So two sweeps can both select before either commits, as two
    processes can when one selects while the other is still fetching (#463).
    A write is applied only where the real statement's WHERE holds of the row
    (:func:`where_holds`). The SET is read off the write, because the guard
    is what decides here; that the SET writes ``enriched_at=now()`` is
    ``test_db_repos.py``'s. ``enriched_at`` is held as that ``now()``, not as
    a time: in Postgres it is the transaction's start, not its commit, and
    only whether it is set is read here. ``refuse`` names rows whose record
    the database refuses (a ``\\u0000`` in it is the known shape), so only a
    ``FOUND`` write is refused. Like ``enrich_attempts``, the fake sets it
    aside as :func:`~ai_common.call_log.repos.statements.defer_enrichment`, whose WHERE
    then decides. That the repository writes exactly that statement is
    ``test_db_repos.py``'s too.

    **Unlike** :class:`Store` **and** :class:`ClockedStore`, **it evaluates the
    real statement rather than restating it.** Those fakes run one sweep at a
    time, so no write of theirs reaches a stamped row, and they assert that
    instead of restating a guard. Here, which write lands depends on which
    guard the statement chose for its outcome, and that choice is the fix. A
    fake restating it would pass with the fix removed, so the triage's
    mutation would leave this test green.
    """

    def __init__(self, rows, refuse=()):
        self.rows = {
            attempt_id: {"attempt_id": attempt_id, "generation_id": gid, "past_bound": old,
                         "enriched_at": None, "enrichment_outcome": None, "record": None,
                         "enrich_attempts": 0}
            for attempt_id, gid, old in rows
        }
        self.refuse = set(refuse)

    def view(self):
        store, held = self, []

        class View:
            def pending_enrichment(self, llm_server, *, limit):
                return [(a, r["generation_id"], r["past_bound"])
                        for a, r in store.rows.items() if r["enriched_at"] is None][:limit]

            def newest_pending(self, llm_server):
                return None

            def enrich_attempts(self, writes):
                held.extend(writes)
                return EnrichmentLanded(len(writes))

        return View(), held

    def commit(self, writes):
        for write in writes:
            row = self.rows[write.attempt_id]
            if write.generation_record is not None and write.attempt_id in self.refuse:
                write = EnrichmentWrite(write.attempt_id, None)
                statement = statements.defer_enrichment(write.attempt_id)
            else:
                statement = statements.enrichment_write(write)
            if not where_holds(statement.whereclause, row):
                continue
            row["enrich_attempts"] += 1
            if write.outcome is not None:
                row.update(enriched_at="now()", enrichment_outcome=write.outcome.value,
                           record=write.generation_record)

    def state(self):
        return {a: (r["enrichment_outcome"], r["enrich_attempts"], r["record"])
                for a, r in self.rows.items()}


def overlapping_sweeps(store, *endpoints):
    """Every sweep selects and fetches before any commits; their writes, held, in order."""
    held = []
    for endpoint in endpoints:
        log, writes = store.view()
        with httpx.Client(transport=httpx.MockTransport(endpoint)) as client:
            sweep.sweep_sync(log, passes=1, client=client, api_key=KEY)
        held.append(writes)
    return held


# A past-bound row that one sweep sees fail once, while the endpoint answers
# that sweep's next fetch, and a young row behind it that both see inside the
# lag. The record served for gen-old is RECORD with its id: the literal below.
OVERLAP = [(OLD_OVERLAPPED, "gen-old", True), (YOUNG_404, "gen-young", False)]
OLD_RECORD = {"data": {**RECORD["data"], "id": "gen-old"}}


@pytest.mark.parametrize("unreachable_commits", ["first", "second"])
@pytest.mark.parametrize(
    "answer, expected",
    [
        ((200, RECORD), ("FOUND", OLD_RECORD)),
        (NOT_FOUND, ("ABSENT", None)),
    ],
    ids=["found", "absent"],
)
def test_overlapping_sweeps_never_leave_unreachable_over_an_answer(
    answer, expected, unreachable_commits,
):
    """
    #463, from rev-agent-436 on PR #461. Sweep A gets a 502 on the past-bound
    row, then an answer for the next row, so it stamps that row
    ``UNREACHABLE``. Sweep B fetched the same row and got the answer. Whichever
    commits first, the row ends with the answer. Before the fix, an
    ``UNREACHABLE`` that committed first won, and the record was lost for good.
    The count follows what matched: the answer written over an
    ``UNREACHABLE`` adds its look (2), while an ``UNREACHABLE`` after the
    answer matches no row and adds nothing (1). The young row's deferral is
    counted twice in either order. That is the duplicate fetch, accepted and
    recorded.
    """
    store = SharedStore(OVERLAP)
    blip = Endpoint({"gen-old": (502, "Bad Gateway"), "gen-young": NOT_FOUND})
    answered = Endpoint({"gen-old": answer, "gen-young": NOT_FOUND})

    a_writes, b_writes = overlapping_sweeps(store, blip, answered)
    assert a_writes[0] == EnrichmentWrite(OLD_OVERLAPPED, EnrichmentOutcome.UNREACHABLE)
    for writes in ([a_writes, b_writes] if unreachable_commits == "first"
                   else [b_writes, a_writes]):
        store.commit(writes)

    outcome, record = expected
    looks = 2 if unreachable_commits == "first" else 1
    assert store.state() == {
        OLD_OVERLAPPED: (outcome, looks, record),
        YOUNG_404: (None, 2, None),
    }


@pytest.mark.parametrize("first", ["found", "absent"])
def test_of_two_overlapping_answers_the_first_committed_stands(first):
    """
    An answer replaces only a non-answer (#463): a record and the endpoint's
    404 for one row never replace each other, so the first answer committed
    stands. The second matches no row, so it does not even add its look to
    the count. This is #436's rule, unchanged.
    """
    store = SharedStore(OVERLAP)
    found = Endpoint({"gen-old": (200, RECORD), "gen-young": NOT_FOUND})
    absent = Endpoint({"gen-old": NOT_FOUND, "gen-young": NOT_FOUND})

    held = overlapping_sweeps(store, found, absent)
    for writes in (held if first == "found" else held[::-1]):
        store.commit(writes)

    assert store.state()[OLD_OVERLAPPED] == (
        ("FOUND", 1, OLD_RECORD) if first == "found" else ("ABSENT", 1, None)
    )


@pytest.mark.parametrize("unreachable_commits", ["first", "second"])
def test_a_refused_answer_under_overlap_leaves_the_row_unreachable(unreachable_commits):
    """
    The case #463 leaves open, pinned so that closing it, or widening it,
    turns this red. The database refuses the answer's write (a record holding
    ``\\u0000`` is the known shape), so ``enrich_attempts`` sets it aside as a
    deferral, which only an unstamped row matches. If the ``UNREACHABLE``
    commits first, the deferral matches nothing (1 look). If the deferral
    commits first, the row is still unstamped, so the ``UNREACHABLE`` stamps
    it after (2 looks). Either way the row ends ``UNREACHABLE`` with no
    record, though the endpoint answered.
    """
    store = SharedStore(OVERLAP, refuse={OLD_OVERLAPPED})
    blip = Endpoint({"gen-old": (502, "Bad Gateway"), "gen-young": NOT_FOUND})
    answered = Endpoint({"gen-old": (200, RECORD), "gen-young": NOT_FOUND})

    a_writes, b_writes = overlapping_sweeps(store, blip, answered)
    assert b_writes[0].outcome is EnrichmentOutcome.FOUND
    for writes in ([a_writes, b_writes] if unreachable_commits == "first"
                   else [b_writes, a_writes]):
        store.commit(writes)

    looks = 1 if unreachable_commits == "first" else 2
    assert store.state() == {
        OLD_OVERLAPPED: ("UNREACHABLE", looks, None),
        YOUNG_404: (None, 2, None),
    }


# --------------------------------------------------------------------------
# The header id (#467)
# --------------------------------------------------------------------------

HEADER_ONLY = uuid.UUID("aaaaaaaa-0000-4000-8000-000000000467")
BOTH_IDS = uuid.UUID("aaaaaaaa-0000-4000-8000-000000000468")
HEADER_400 = uuid.UUID("aaaaaaaa-0000-4000-8000-000000000469")
HEADER_200 = uuid.UUID("aaaaaaaa-0000-4000-8000-000000000470")
HEADER_429 = uuid.UUID("aaaaaaaa-0000-4000-8000-000000000471")
HEADER_502 = uuid.UUID("aaaaaaaa-0000-4000-8000-000000000472")
HEADER_201 = uuid.UUID("aaaaaaaa-0000-4000-8000-000000000476")
NO_ID_NO_RESPONSE = uuid.UUID("aaaaaaaa-0000-4000-8000-000000000473")
OTHER_SERVER = uuid.UUID("aaaaaaaa-0000-4000-8000-000000000474")
ALREADY_STAMPED = uuid.UUID("aaaaaaaa-0000-4000-8000-000000000475")
OTHER_PROJECT = uuid.UUID("aaaaaaaa-0000-4000-8000-000000000477")


def selected(column, row: dict):
    """
    One selected column of a working-set statement, evaluated against ``row``:
    a plain column, a ``coalesce`` of columns, or the ``past_bound`` verdict,
    which is the database's clock against ``started_at`` and so is held on the
    row as given. Anything else raises, for :func:`where_holds`'s reason.
    """
    if isinstance(column, elements.Label):
        if column.name == "past_bound":
            return row["past_bound"]
        column = column.element
    if getattr(column, "name", None) == "coalesce":
        values = [row[argument.name] for argument in column.clauses]
        return next((value for value in values if value is not None), None)
    if isinstance(column, elements.ColumnClause):
        return row[column.name]
    raise AssertionError(f"a selected column this fake does not read: {column!r}")


class AttemptTable:
    """
    ``llm_attempt`` as the working set reads it: rows with both id columns and
    ``http_status``, selected by evaluating the **real** statements' ``WHERE``
    and selected columns (:func:`where_holds`, :func:`selected`). So which
    rows are pending, and which id each is asked by, is what
    ``statements.pending_enrichment`` and ``statements.newest_pending`` say,
    and not a restatement of #467's rule here: drop a term from the rule and
    this table's working set changes with it — every term but the header
    arm's ``generation_id IS NULL``, which the first arm failing implies, so
    dropping it changes no row's verdict. A row is ``(attempt_id, body id,
    header id, http_status, past_bound)``, with an optional sixth element of
    column overrides — ``llm_server``, ``enriched_at``, and ``project``, which
    is its run's — for the rows that reach the terms the five do not. The order is not evaluated —
    rows are served as given, oldest first — and neither is the floor's time,
    because every row is one no pass has looked at; that the order and the
    floor are what they are is ``test_db_repos.py``'s.
    """

    def __init__(self, rows):
        self.rows = {
            attempt_id: {
                "attempt_id": attempt_id, "generation_id": body,
                "generation_id_header": header, "http_status": status,
                "llm_server": "openrouter", "enriched_at": None,
                "run_id": None, "project": "a-project",
                "last_enrich_attempt_at": None, "past_bound": old,
                "enrichment_outcome": None,
                **(overrides[0] if overrides else {}),
            }
            for attempt_id, body, header, status, old, *overrides in rows
        }

    def _select(self, statement):
        return [
            tuple(selected(column, row) for column in statement.selected_columns)
            for row in self.rows.values()
            if where_holds(statement.whereclause, row)
        ]

    def pending_enrichment(self, llm_server, *, limit):
        return self._select(statements.pending_enrichment(
            llm_server, project="a-project", limit=limit
        ))[:limit]

    def newest_pending(self, llm_server):
        pending = self._select(statements.newest_pending(llm_server, project="a-project"))
        return pending[-1][0] if pending else None

    def enrich_attempts(self, writes):
        for write in writes:
            if write.outcome is not None:
                self.rows[write.attempt_id].update(
                    enriched_at="now()", enrichment_outcome=write.outcome,
                )
        return EnrichmentLanded(len(writes))


def test_a_header_only_row_with_no_response_is_fetched_by_its_header_id():
    """
    #467: the status line and headers arrived, the body read raised, and the
    socket wrote ``generation_id`` null, ``generation_id_header`` set and
    ``http_status`` null. The row is pending, the endpoint is asked for the
    header id, and the record stamps the row by its ``attempt_id``.

    The row is the same whatever status line preceded the raise, since the
    socket nulls it either way (``test_db_socket.py``, a 400 raised mid-body):
    so a 400 whose body read raised is this row, and is taken in. A fixture
    labelled 400 here would be this tuple under another name.
    """
    table = AttemptTable([(HEADER_ONLY, None, "gen-header", None, False)])
    endpoint = Endpoint({"gen-header": (200, RECORD)})

    with httpx.Client(transport=httpx.MockTransport(endpoint)) as client:
        sweep.sweep_sync(table, passes=1, client=client, api_key=KEY)

    assert endpoint.asked == ["gen-header"]
    assert table.rows[HEADER_ONLY]["enrichment_outcome"] is EnrichmentOutcome.FOUND


def test_a_header_only_id_the_endpoint_does_not_know_is_stamped_absent_past_the_bound():
    """
    Whether a header-only id resolves at ``/api/v1/generation`` is
    unobserved, and #467 claims nothing about it. If it does not, the
    endpoint's own 404 past the give-up bound stamps the row ``ABSENT``: a
    true record, where before #467 there was none.
    """
    table = AttemptTable([(HEADER_ONLY, None, "gen-header", None, True)])
    endpoint = Endpoint({"gen-header": NOT_FOUND})

    with httpx.Client(transport=httpx.MockTransport(endpoint)) as client:
        sweep.sweep_sync(table, passes=1, client=client, api_key=KEY)

    assert endpoint.asked == ["gen-header"]
    assert table.rows[HEADER_ONLY]["enrichment_outcome"] is EnrichmentOutcome.ABSENT


def test_a_row_carrying_both_ids_is_fetched_by_its_body_id():
    """*Body first, header as fallback*: the header id is never asked."""
    table = AttemptTable([(BOTH_IDS, "gen-body", "gen-header", 200, False)])
    endpoint = Endpoint({"gen-body": (200, RECORD)})

    with httpx.Client(transport=httpx.MockTransport(endpoint)) as client:
        sweep.sweep_sync(table, passes=1, client=client, api_key=KEY)

    assert endpoint.asked == ["gen-body"]
    assert table.rows[BOTH_IDS]["enrichment_outcome"] is EnrichmentOutcome.FOUND


def test_a_header_only_200_is_fetched_by_its_header_id():
    """
    #520: a 200 whose body carried no usable ``id`` keeps its status and has
    the header's id alone. A 200 did produce a generation, and the header id
    is the only id that can look it up, so the row is pending, the endpoint is
    asked for it and the record stamps the row. A streamed 200 is this same
    tuple — nothing on the row marks it as streamed (#449) — so it is taken
    too, which is the trade ``statements._awaiting_enrichment`` records.
    """
    table = AttemptTable([(HEADER_200, None, "gen-header", 200, False)])
    endpoint = Endpoint({"gen-header": (200, RECORD)})

    with httpx.Client(transport=httpx.MockTransport(endpoint)) as client:
        sweep.sweep_sync(table, passes=1, client=client, api_key=KEY)

    assert endpoint.asked == ["gen-header"]
    assert table.rows[HEADER_200]["enrichment_outcome"] is EnrichmentOutcome.FOUND


def test_a_header_only_200_can_be_the_control_of_last_resort():
    """
    ``newest_pending`` shares the working set's rule, so the newest pending
    row being a header-only 200 (#520) makes its header id the control. The
    no-response row first is what a rule without the 200 would return instead.
    """
    table = AttemptTable([
        (HEADER_ONLY, None, "gen-raised", None, False),
        (HEADER_200, None, "gen-header", 200, False),
    ])

    assert table.pending_enrichment("openrouter", limit=100) == [
        (HEADER_ONLY, "gen-raised", False),
        (HEADER_200, "gen-header", False),
    ]
    assert table.newest_pending("openrouter") == "gen-header"


def test_a_header_only_row_with_any_other_status_stays_out_of_the_working_set():
    """
    A header-only row that kept a status other than 200 stays out. **A 400**
    has a recorded reason: #23's paired control measured that the endpoint
    holds nothing for a 400'd generation, so fetching it would re-fetch a
    measured negative every sweep for 24 h. A 429, a 502 and every other
    status stay out by the same term. The 201 is here because the rule is 200
    exactly and not the 2xx range. The two controls come **first**, one by
    each status the arm admits: ``newest_pending`` reads the last pending row,
    so a rule that admitted any row after them would change the newest row and
    fail the second assertion (review round 4 of #514, M19).
    """
    table = AttemptTable([
        (HEADER_ONLY, None, "gen-raised", None, False),
        (HEADER_200, None, "gen-header", 200, False),
        (HEADER_201, None, "gen-201", 201, False),
        (HEADER_400, None, "gen-400", 400, False),
        (HEADER_429, None, "gen-429", 429, False),
        (HEADER_502, None, "gen-502", 502, False),
    ])

    assert table.pending_enrichment("openrouter", limit=100) == [
        (HEADER_ONLY, "gen-raised", False),
        (HEADER_200, "gen-header", False),
    ]
    assert table.newest_pending("openrouter") == "gen-header"


def test_a_row_with_no_id_on_another_server_or_already_stamped_stays_out():
    """
    The rule's other terms, each with a row only it keeps out (review round 3
    of #514, N2): **a connection error** — no id of either kind and no status
    — which only ``generation_id_header IS NOT NULL`` keeps out of the header
    arm; **a header-only no-response row on another server**, which only
    ``llm_server = …`` keeps out; and **a body-id row already stamped**, which
    only ``enriched_at IS NULL`` keeps out. Before this, dropping the first
    two left every ``AttemptTable`` test green and only the compiled-SQL
    literals red. The no-response row is the control, first, as above.
    """
    table = AttemptTable([
        (HEADER_ONLY, None, "gen-header", None, False),
        (NO_ID_NO_RESPONSE, None, None, None, False),
        (OTHER_SERVER, None, "gen-elsewhere", None, False, {"llm_server": "groq"}),
        (ALREADY_STAMPED, "gen-stamped", None, 200, False, {"enriched_at": "earlier"}),
    ])

    assert table.pending_enrichment("openrouter", limit=100) == [
        (HEADER_ONLY, "gen-header", False),
    ]
    assert table.newest_pending("openrouter") == "gen-header"


def test_another_projects_row_is_neither_asked_for_nor_written_off():
    """
    Several projects write to one log, each with its own OpenRouter key. A key
    that does not know a generation gets the same *not found* as for one that
    does not exist, so an old row of another project would have been stamped
    ``ABSENT`` by this one's sweep, for good. It is not in the working set, nor
    can it be the control.
    """
    table = AttemptTable([
        (OTHER_PROJECT, "gen-theirs", None, 200, True, {"project": "another"}),
    ])

    assert table.pending_enrichment("openrouter", limit=100) == []
    assert table.newest_pending("openrouter") is None
    assert table.rows[OTHER_PROJECT]["enriched_at"] is None


# --------------------------------------------------------------------------
# The exit budget (#468)
# --------------------------------------------------------------------------

# What `stopped` says when the budget ends a sweep, for a budget of 30 s.
BUDGET_SPENT = (
    "the sweep's budget of 30 s was spent; the rows it did not reach are left "
    "for a later sweep"
)
# An async fetch that never answers: only the budget's timeout ends it.
STALL = "<stalls until cancelled>"


class Clock:
    """The monotonic clock, moved by hand: the sweep reads it, and nothing sleeps."""

    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class NoClock:
    """A clock that must not be read: a sweep with no budget reads none."""

    def __call__(self):
        raise AssertionError("the clock was read")


class Ticking(Endpoint):
    """
    The endpoint, moving ``clock`` forward by ``costs[id]`` seconds while it
    answers — a list is spent one per request — so a fetch takes as long as a
    test says. :data:`STALL` answers nothing, for the async client only.
    """

    def __init__(self, answers: dict, clock: Clock, costs: dict | None = None):
        super().__init__(answers)
        self.clock = clock
        self.costs = costs or {}

    def __call__(self, request: httpx.Request):
        gid = request.url.params["id"]
        cost = self.costs.get(gid, 0.0)
        if isinstance(cost, list):
            cost = cost.pop(0)
        self.clock.now += cost
        answer = self.answers[gid]
        if (answer[0] if isinstance(answer, list) else answer) == STALL:
            self.requests.append(request)
            if isinstance(answer, list):
                answer.pop(0)
            return self._stall()
        return super().__call__(request)

    async def _stall(self):
        await asyncio.sleep(3600)


def outcomes(log: RecordingLog) -> list[list[tuple]]:
    """Each committed pass, as (attempt, outcome) pairs."""
    return [[(w.attempt_id, w.outcome) for w in writes] for writes in log.written]


def timeouts(endpoint: Endpoint) -> list[dict]:
    return [r.extensions["timeout"] for r in endpoint.requests]


def test_the_exit_budget_is_forty_five_seconds():
    """
    The value, from the timing recorded in
    ``docs/eval-reports/2026-12-07-generation-fetch-timing`` (step 1 of #468):
    a pass of 100 cold records, the slowest first fetch, 2.13 s, and 99 at
    their mean of 0.3915 s, 40.89 s, rounded up.
    """
    assert sweep.EXIT_BUDGET == 45.0


def test_with_no_budget_no_clock_is_read_and_the_clients_timeout_stands(flavour):
    """
    The standalone command's sweep is unchanged: no deadline, and each request
    carries the client's own timeout — ``httpx``'s default of 5 s here, since
    the test's client sets none.
    """
    endpoint = Endpoint({"gen-a": (200, RECORD)})

    log, report = run_sweep(
        flavour, [[(OLD_FOUND, "gen-a", False)]], endpoint, clock=NoClock()
    )

    assert timeouts(endpoint) == [{"connect": 5.0, "read": 5.0, "write": 5.0, "pool": 5.0}]
    assert outcomes(log) == [[(OLD_FOUND, EnrichmentOutcome.FOUND)]]
    assert report.stopped is None


def test_each_sync_fetch_carries_the_budget_left_up_to_fetch_timeout():
    """
    ``min(FETCH_TIMEOUT, remaining)`` per phase: 10 s while 30 s are left, and
    5 s once a fetch has taken 25 of them. Measured from the sweep's start,
    not from the clock's zero, which is 1000 here.
    """
    clock = Clock()
    endpoint = Ticking({"gen-a": (200, RECORD), "gen-b": (200, RECORD)}, clock, {"gen-a": 25.0})
    rows = [(OLD_FOUND, "gen-a", False), (ROW_4, "gen-b", False)]

    log, report = run_sweep("sync", [rows], endpoint, budget=30.0, clock=clock)

    assert timeouts(endpoint) == [
        {"connect": 10.0, "read": 10.0, "write": 10.0, "pool": 10.0},
        {"connect": 5.0, "read": 5.0, "write": 5.0, "pool": 5.0},
    ]
    assert outcomes(log) == [[
        (OLD_FOUND, EnrichmentOutcome.FOUND), (ROW_4, EnrichmentOutcome.FOUND),
    ]]
    assert report.stopped is None


def test_a_fetch_the_budget_cuts_is_no_answer_and_no_failure(flavour):
    """
    The correctness edge. The row is past the bound, and a fetch has been
    answered, so a failure here would be judged by a control and stamped
    ``UNREACHABLE``. Cut by the budget — the async fetch's ``asyncio.timeout``,
    the sync fetch's shrunk per-phase timeout — it is neither: no write, no
    control, no stamp, and the row after it is not asked. What the pass had is
    committed, and the line says why it stopped.
    """
    clock = Clock()
    cut = STALL if flavour == "async" else httpx.ReadTimeout("read timed out")
    endpoint = Ticking(
        {"gen-ok": (200, RECORD), "gen-slow": cut, "gen-later": (200, RECORD)},
        clock, {"gen-ok": 29.999},
    )
    rows = [(OLD_FOUND, "gen-ok", True), (OLD_404, "gen-slow", True), (ROW_4, "gen-later", True)]

    log, report = run_sweep(flavour, [rows], endpoint, budget=30.0, clock=clock)

    assert endpoint.asked == ["gen-ok", "gen-slow"]
    assert outcomes(log) == [[(OLD_FOUND, EnrichmentOutcome.FOUND)]]
    assert report.stopped == BUDGET_SPENT
    assert (report.fetched, report.unreachable, report.deferred) == (2, 0, 0)


def test_a_sync_timeout_at_the_full_fetch_timeout_is_still_the_rows_failure():
    """
    The budget did not shrink it — 30 s left, so the fetch had all of
    ``FETCH_TIMEOUT`` — so the timeout is the row's, as before #468: the
    next row answers, and the past-bound row is stamped ``UNREACHABLE``.
    """
    clock = Clock()
    endpoint = Ticking(
        {"gen-slow": httpx.ReadTimeout("read timed out"), "gen-ok": (200, RECORD)}, clock
    )
    rows = [(OLD_404, "gen-slow", True), (OLD_FOUND, "gen-ok", True)]

    log, report = run_sweep("sync", [rows], endpoint, budget=30.0, clock=clock)

    assert timeouts(endpoint)[0] == {"connect": 10.0, "read": 10.0, "write": 10.0, "pool": 10.0}
    assert outcomes(log) == [[
        (OLD_404, EnrichmentOutcome.UNREACHABLE), (OLD_FOUND, EnrichmentOutcome.FOUND),
    ]]
    assert report.stopped is None


def test_a_budget_spent_between_rows_ends_the_sweep_and_commits_what_it_had(flavour):
    """
    A full pass, so that a second would follow: the first fetch spends the
    budget, so no other row is asked, no second pass reads the working set,
    and the one answer is committed in one ``enrich_attempts`` call. The rows
    not reached get no write — above all no ``ABSENT``.
    """
    clock = Clock()
    rows = [(uuid.UUID(int=i), f"gen-{i}", True) for i in range(100)]
    endpoint = Ticking({f"gen-{i}": (200, RECORD) for i in range(100)}, clock, {"gen-0": 31.0})

    log, report = run_sweep(
        flavour, [rows, rows], endpoint, passes=2, budget=30.0, clock=clock
    )

    assert endpoint.asked == ["gen-0"]
    assert log.asked == [("openrouter", 100)]
    assert outcomes(log) == [[(uuid.UUID(int=0), EnrichmentOutcome.FOUND)]]
    assert report.line() == (
        "Enrichment sweep: 1 fetched in 1 pass — 1 found, 0 absent, 0 unreachable, "
        "0 deferred; 1 writes committed. Stopped: the sweep's budget of 30 s was "
        "spent; the rows it did not reach are left for a later sweep."
    )


def test_a_budget_spent_by_a_full_passs_last_row_runs_no_second_pass(flavour):
    """
    The pass ran to its end, every row answered, and its last fetch spent the
    budget: the pass commits whole, and the next is not begun — its working
    set is never read.
    """
    clock = Clock()
    rows = [(uuid.UUID(int=i), f"gen-{i}", True) for i in range(100)]
    endpoint = Ticking({f"gen-{i}": (200, RECORD) for i in range(100)}, clock, {"gen-99": 31.0})

    log, report = run_sweep(
        flavour, [rows, rows], endpoint, passes=2, budget=30.0, clock=clock
    )

    assert len(endpoint.asked) == 100
    assert log.asked == [("openrouter", 100)]
    assert [len(writes) for writes in log.written] == [100]
    assert (report.passes, report.found, report.stopped) == (1, 100, BUDGET_SPENT)


def test_a_timeout_error_that_is_not_the_budgets_still_propagates():
    """
    ``asyncio.timeout`` raises ``TimeoutError`` on its own expiry, and so may
    something else under it. Only the budget's expiry is a cut: this one, with
    the whole 30 s still left, raises out of the sweep as it would with no
    budget at all.
    """
    clock = Clock()

    def raises(request):
        raise TimeoutError("not the budget's")

    log = AsyncRecordingLog([(OLD_FOUND, "gen-a", True)])

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(raises)) as client:
            await sweep.sweep_async(
                log, passes=1, client=client, api_key=KEY, budget=30.0, clock=clock
            )

    with pytest.raises(TimeoutError, match="not the budget's"):
        asyncio.run(go())
    assert log.written == []


@pytest.mark.parametrize("where", ["mid-pass", "end-of-pass"])
def test_a_budget_spent_while_failures_wait_for_their_control_defers_them(flavour, where):
    """
    The control is not fetched, so nothing judges the failures waiting: they
    are deferred, never stamped, though each is past the bound and an id has
    been answered. Mid-pass, the pair's control; at the end, the lone
    failure's.
    """
    clock = Clock()
    answers = {"gen-ok": (200, RECORD), "gen-bad": (500, "boom"), "gen-bad2": (500, "boom"),
               "gen-later": (200, RECORD)}
    if where == "mid-pass":
        endpoint = Ticking(answers, clock, {"gen-bad2": 31.0})
        rows = [(OLD_FOUND, "gen-ok", True), (OLD_404, "gen-bad", True),
                (ROW_4, "gen-bad2", True), (ROW_5, "gen-later", True)]
        waiting = [(OLD_404, None), (ROW_4, None)]
    else:
        endpoint = Ticking(answers, clock, {"gen-bad": 31.0})
        rows = [(OLD_FOUND, "gen-ok", True), (OLD_404, "gen-bad", True)]
        waiting = [(OLD_404, None)]

    log, report = run_sweep(flavour, [rows], endpoint, budget=30.0, clock=clock)

    assert endpoint.asked == [row[1] for row in rows if row[1] != "gen-later"]
    assert outcomes(log) == [[(OLD_FOUND, EnrichmentOutcome.FOUND), *waiting]]
    assert report.stopped == BUDGET_SPENT
    # The control not made is not counted: the requests made, and no more
    # (review round 1 of #516, G3).
    assert report.fetched == (3 if where == "mid-pass" else 2)


@pytest.mark.parametrize("where", ["mid-pass", "end-of-pass"])
def test_a_control_fetch_the_budget_cuts_leaves_its_failures_deferred(flavour, where):
    """
    The control itself cut: what it was judging stays unproven. Without the
    budget's own reason, a cut control would read as a failed one — the
    endpoint's outage — which defers too, so ``stopped`` is what tells them
    apart. Mid-pass, the pair's control, and the row after it is not asked;
    at the end, the lone failure's.
    """
    clock = Clock()
    cut = STALL if flavour == "async" else httpx.ReadTimeout("read timed out")
    answers = {"gen-ok": [(200, RECORD), cut], "gen-bad": (500, "boom"),
               "gen-bad2": (500, "boom"), "gen-later": (200, RECORD)}
    if where == "mid-pass":
        endpoint = Ticking(answers, clock, {"gen-ok": [25.0, 0.0], "gen-bad2": 4.999})
        rows = [(OLD_FOUND, "gen-ok", True), (OLD_404, "gen-bad", True),
                (ROW_4, "gen-bad2", True), (ROW_5, "gen-later", True)]
        asked = ["gen-ok", "gen-bad", "gen-bad2", "gen-ok"]
        waiting = [(OLD_404, None), (ROW_4, None)]
    else:
        endpoint = Ticking(answers, clock, {"gen-ok": [25.0, 0.0], "gen-bad": 4.999})
        rows = [(OLD_FOUND, "gen-ok", True), (OLD_404, "gen-bad", True)]
        asked = ["gen-ok", "gen-bad", "gen-ok"]
        waiting = [(OLD_404, None)]

    log, report = run_sweep(flavour, [rows], endpoint, budget=30.0, clock=clock)

    assert endpoint.asked == asked
    assert outcomes(log) == [[(OLD_FOUND, EnrichmentOutcome.FOUND), *waiting]]
    assert report.stopped == BUDGET_SPENT
    # A cut control was made, so it is counted.
    assert report.fetched == (4 if where == "mid-pass" else 3)


def test_the_sync_trade_a_fetch_that_outruns_the_budget_and_answers_is_taken():
    """
    **The trade, taken knowingly** (#468, decision 1). The sync path caps each
    phase of a fetch at the budget left, not the fetch: a server that trickles
    bytes, each read inside the cap, holds it past the budget, and ``httpx``'s
    sync client has no total deadline to stop it. Here the second fetch was
    given 5 s a phase and took 20; it answered, so its answer is taken, and the
    pass stops after it. A trickle that never ends is unbounded on this path.
    """
    clock = Clock()
    endpoint = Ticking(
        {"gen-a": (200, RECORD), "gen-b": (200, RECORD), "gen-c": (200, RECORD)},
        clock, {"gen-a": 25.0, "gen-b": 20.0},
    )
    rows = [(OLD_FOUND, "gen-a", False), (ROW_4, "gen-b", False), (ROW_5, "gen-c", False)]

    log, report = run_sweep("sync", [rows], endpoint, budget=30.0, clock=clock)

    assert timeouts(endpoint)[1] == {"connect": 5.0, "read": 5.0, "write": 5.0, "pool": 5.0}
    assert endpoint.asked == ["gen-a", "gen-b"]
    assert outcomes(log) == [[
        (OLD_FOUND, EnrichmentOutcome.FOUND), (ROW_4, EnrichmentOutcome.FOUND),
    ]]
    assert report.stopped == BUDGET_SPENT


# What `stopped` says for a budget of 0.5 s: the tests below run in real time.
SHORT_BUDGET_SPENT = (
    "the sweep's budget of 0.5 s was spent; the rows it did not reach are left "
    "for a later sweep"
)


def test_the_sync_trade_a_name_lookup_that_outruns_the_budget_holds_the_sweep(monkeypatch):
    """
    **The second trade** (#518). ``socket.create_connection`` calls
    ``getaddrinfo`` with no timeout, so no phase timeout the budget shrinks
    reaches a stalled lookup. Real time and the real connect path: only
    ``getaddrinfo`` is replaced, by one that blocks for 1 s on a budget of
    0.5 s and then fails, so nothing is sent. The sweep returns when the
    lookup does. The row after it is not asked: the budget still bounds what
    has not started.
    """
    lookups = []

    def stalled(host, *args, **kwargs):
        lookups.append(host)
        time.sleep(1.0)
        raise socket.gaierror(socket.EAI_AGAIN, "the resolver gave up")

    monkeypatch.setattr(socket, "getaddrinfo", stalled)
    log = RecordingLog([(OLD_FOUND, "gen-a", False), (ROW_4, "gen-b", False)])

    with httpx.Client(trust_env=False) as client:
        began = time.monotonic()
        report = sweep.sweep_sync(log, passes=1, client=client, api_key=KEY, budget=0.5)
        took = time.monotonic() - began

    assert took >= 1.0
    assert lookups == ["openrouter.ai"]
    assert outcomes(log) == [[(OLD_FOUND, None)]]
    assert report.stopped == SHORT_BUDGET_SPENT


def test_the_async_trade_a_stalled_lookups_thread_outlives_the_sweep_and_holds_asyncio_run(
    monkeypatch,
):
    """
    **The second trade, async** (#518). The lookup runs on the loop's default
    executor: the budget cancels the await and the sweep returns, but the
    thread runs on, and ``asyncio.run`` joins it before returning. No duration
    is measured: the lookup blocks until it is released, one second *after*
    the sweep has returned, so ``asyncio.run`` returning with the lookup ended
    is ``asyncio.run`` having waited for it.
    """
    release = threading.Event()
    ended = threading.Event()

    def stalled(host, *args, **kwargs):
        try:
            release.wait(10.0)
            raise socket.gaierror(socket.EAI_AGAIN, "the resolver gave up")
        finally:
            ended.set()

    monkeypatch.setattr(socket, "getaddrinfo", stalled)
    log = AsyncRecordingLog([(OLD_FOUND, "gen-a", False)])
    at_return = []

    async def go():
        async with httpx.AsyncClient(trust_env=False) as client:
            report = await sweep.sweep_async(
                log, passes=1, client=client, api_key=KEY, budget=0.5
            )
        at_return.append((report.stopped, ended.is_set()))
        threading.Timer(1.0, release.set).start()

    asyncio.run(go())

    assert at_return == [(SHORT_BUDGET_SPENT, False)]
    assert ended.is_set()


def test_an_outer_cancellation_of_a_budgeted_async_sweep_still_propagates():
    """
    Only the budget's own expiry is absorbed. A Ctrl-C at exit cancels the
    sweep's task, and that still raises out of it with nothing committed, as
    it did before #468.
    """
    clock = Clock()
    entered = asyncio.Event()

    async def stall(request):
        entered.set()
        await asyncio.sleep(3600)

    log = AsyncRecordingLog([(OLD_FOUND, "gen-a", True)])

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(stall)) as client:
            task = asyncio.create_task(sweep.sweep_async(
                log, passes=1, client=client, api_key=KEY, budget=30.0, clock=clock
            ))
            await entered.wait()
            task.cancel()
            await task

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(go())
    assert log.written == []


def test_a_budget_spent_after_the_loops_check_makes_no_request_and_counts_none(flavour):
    """
    The loop checks the budget, then the fetch reads it again; if it ran out
    in between, the sync path's ``httpx`` would be handed a negative timeout
    (review of #468), and the async path's ``asyncio.timeout`` would begin the
    request, and against this mock transport make it and take its answer. Here
    the clock moves on its second read of the
    row: the fetch is a cut, with no request made and none counted (review
    round 1 of #516, G3), and the row gets no write.
    """
    class Jumps(Clock):
        """
        Reads 1000 until its fourth read, the fetch's own, then 1030: the
        budget spent to the exact second, the boundary of the fetch's check.
        """

        def __init__(self):
            super().__init__()
            self.reads = 0

        def __call__(self):
            self.reads += 1
            return 1030.0 if self.reads >= 4 else self.now

    endpoint = Endpoint({"gen-a": (200, RECORD)})
    log, report = run_sweep(
        flavour, [[(OLD_FOUND, "gen-a", True)]], endpoint, budget=30.0, clock=Jumps()
    )

    assert endpoint.requests == []
    assert log.written == [[]]
    assert report.stopped == BUDGET_SPENT
    assert report.fetched == 0


def test_a_budget_spent_before_the_newest_pending_read_skips_the_read(flavour):
    """
    Two failures with nothing answered ask for the newest pending row, which
    costs a database read. With the budget spent, the control would be cut
    anyway, so the read is not made: the failures are deferred, and
    ``newest_pending`` is never called (review round 3 of #516, R3-4).
    """
    clock = Clock()
    endpoint = Ticking(
        {"gen-bad": (500, "boom"), "gen-bad2": (500, "boom"), "gen-new": (200, RECORD)},
        clock, {"gen-bad2": 31.0},
    )
    rows = [(OLD_404, "gen-bad", True), (ROW_4, "gen-bad2", True)]

    log, report = run_sweep(
        flavour, [rows], endpoint, newest="gen-new", budget=30.0, clock=clock
    )

    assert log.newest_asked == 0
    assert endpoint.asked == ["gen-bad", "gen-bad2"]
    assert outcomes(log) == [[(OLD_404, None), (ROW_4, None)]]
    assert (report.fetched, report.stopped) == (2, BUDGET_SPENT)


def test_a_sync_timeout_with_exactly_fetch_timeout_left_is_the_rows_failure():
    """
    The boundary of *shrunk*: with exactly ``FETCH_TIMEOUT`` left, the phase
    timeout is ``FETCH_TIMEOUT`` itself, which the budget did not shrink, so a
    timeout is the row's failure, judged by the control and stamped
    ``UNREACHABLE`` — not a cut (review round 1 of #516, M3).
    """
    clock = Clock()
    endpoint = Ticking(
        {"gen-a": (200, RECORD), "gen-slow": httpx.ReadTimeout("read timed out")},
        clock, {"gen-a": [20.0, 0.0]},
    )
    rows = [(OLD_FOUND, "gen-a", True), (OLD_404, "gen-slow", True)]

    log, report = run_sweep("sync", [rows], endpoint, budget=30.0, clock=clock)

    assert timeouts(endpoint)[1] == {"connect": 10.0, "read": 10.0, "write": 10.0, "pool": 10.0}
    assert endpoint.asked == ["gen-a", "gen-slow", "gen-a"]
    assert outcomes(log) == [[
        (OLD_FOUND, EnrichmentOutcome.FOUND), (OLD_404, EnrichmentOutcome.UNREACHABLE),
    ]]
    assert report.stopped is None


def test_a_budget_spent_to_the_exact_second_is_spent(flavour):
    """
    No time left is spent, not some: a full pass whose last fetch lands the
    clock exactly on the budget runs no second pass, whose working set is never
    read (review round 1 of #516, M7).
    """
    clock = Clock()
    rows = [(uuid.UUID(int=i), f"gen-{i}", True) for i in range(100)]
    endpoint = Ticking({f"gen-{i}": (200, RECORD) for i in range(100)}, clock, {"gen-99": 30.0})

    log, report = run_sweep(
        flavour, [rows, rows], endpoint, passes=2, budget=30.0, clock=clock
    )

    assert log.asked == [("openrouter", 100)]
    assert (report.passes, report.fetched, report.stopped) == (1, 100, BUDGET_SPENT)


def test_a_row_with_no_id_after_the_budget_is_spent_is_written_nothing(flavour):
    """
    The row loop's own check, which the fetch's check stands behind for
    every row that is asked: a row with an empty id is never asked, so only
    the loop's check keeps it from being taken as a failure once the budget
    is spent — and deferred, a look the pass did not take.
    """
    clock = Clock()
    endpoint = Ticking({"gen-a": (200, RECORD)}, clock, {"gen-a": 31.0})
    rows = [(OLD_FOUND, "gen-a", True), (ROW_4, "", True)]

    log, report = run_sweep(flavour, [rows], endpoint, budget=30.0, clock=clock)

    assert outcomes(log) == [[(OLD_FOUND, EnrichmentOutcome.FOUND)]]
    assert (report.fetched, report.deferred, report.stopped) == (1, 0, BUDGET_SPENT)

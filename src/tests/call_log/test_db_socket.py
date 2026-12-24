"""
Wire tests for the socket patch (#432): a real ``httpx`` client, the patch
installed over it, and an ``httpx.MockTransport`` replaying committed OpenRouter
bodies.

**The seam is the wire, and only the wire.** Every test sends a request through
``httpx.Client`` / ``httpx.AsyncClient`` exactly as the ``openrouter`` SDK does,
and reads what came out at the two far ends: the request the transport received,
and the rows that reached the repository boundary. The repository's
``record_attempt`` is replaced by a list, which is the only thing the patch is
allowed to reach. Nothing here touches a database or OpenRouter.

**Expected values are literals taken from the captured bodies**, under
``data/openrouter-body-observations/``, from clause-and-effect's
``docs/eval-reports/2026-09-05-openrouter-body-observations/``. The files are
*replayed* by the transport; the expectations are transcribed from them by hand,
never computed from them, so a reader that moved would disagree with a literal
rather than with itself.

**Install is undone by ``monkeypatch``, not by the patch.** The installer never
uninstalls (the seam's lifecycle owns that asymmetry), so each test pins the two
``send`` attributes with ``monkeypatch.setattr`` before installing and the
fixture's teardown restores the originals.
"""
import asyncio
import json
import uuid
from contextlib import nullcontext as _nothing
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pytest

from types import SimpleNamespace

from ai_common.call_log import engine as engine_module
from ai_common.call_log.capture import context as context_module
from ai_common.call_log.capture import socket_patch
from ai_common.call_log.capture.context import CallContext, call_context, reset_run, RUN
from ai_common.call_log.models import LlmRun
from ai_common.call_log.repos import call_log, reset_ledger, LEDGER

OBSERVATIONS = Path(__file__).resolve().parent / "data" / "openrouter-body-observations"
COMPLETIONS = "https://openrouter.ai/api/v1/chat/completions"
RUN_ID = uuid.UUID("44444444-4444-4444-8444-444444444444")
CALL_ID = uuid.UUID("55555555-5555-4555-8555-555555555555")
WHEN = datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc)

# `hdr-1`'s pool, transcribed: 23 entries, every `model` the same permaslug,
# `Baidu` the one `selected`, `BaseTen` twice. Order as on the wire.
HDR_1_POOL = [
    "Baidu", "Relace", "AkashML", "DeepInfra", "StreamLake", "Makora", "Wafer",
    "Morph", "Together", "Parasail", "Venice", "NextBit", "AtlasCloud",
    "Cloudflare", "OpenInference", "Sail Research", "DigitalOcean", "Reka",
    "BaseTen", "BaseTen", "Inceptron", "Fireworks", "Phala",
]


def observed(name: str) -> dict:
    """One committed run's single wire exchange."""
    return json.loads((OBSERVATIONS / f"{name}.json").read_text())["wire"][0]


def replay(wire: dict, *, status: int | None = None, body: object = None) -> httpx.Response:
    """
    A response as the transport returns it.

    The captured ``content-encoding: gzip`` and ``transfer-encoding`` are dropped:
    the body is replayed decoded, and leaving the header would make httpx try to
    gunzip plain JSON.
    """
    headers = {
        k: v for k, v in wire["response_headers"].items()
        if k not in ("content-encoding", "transfer-encoding", "content-length")
    }
    payload = wire["response_body"] if body is None else body
    return httpx.Response(
        wire["status"] if status is None else status,
        headers=headers,
        content=json.dumps(payload).encode(),
    )


def request_body(wire: dict) -> bytes:
    return json.dumps(wire["request_body"]).encode()


class Transport:
    """A MockTransport that records what it was sent and answers from a function."""

    def __init__(self, answer):
        self.seen: list[httpx.Request] = []
        self._answer = answer

    def handler(self, request: httpx.Request):
        self.seen.append(request)
        return self._answer(request)

    def sync(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handler)

    def async_(self) -> httpx.MockTransport:
        async def handler(request):
            self.seen.append(request)
            answer = self._answer(request)
            if asyncio.iscoroutine(answer):
                answer = await answer
            return answer
        return httpx.MockTransport(handler)


@pytest.fixture(autouse=True)
def _clean():
    reset_run()
    reset_ledger()
    yield
    reset_run()
    reset_ledger()


@pytest.fixture
def rows(monkeypatch):
    """
    Enable the log, install the patch, fix the run, and collect attempts at the
    repository.

    Both repository flavours are replaced, because the async client writes
    through ``AsyncCallLog`` and the sync client through ``SyncCallLog``, and a
    test of one would leave the other covered by nothing. ``record_run`` is
    replaced too, because the writers open the run; :func:`opened` records it.

    **The log is enabled by the gate's own inputs**, not by replacing
    ``is_enabled``: ``_under_pytest`` is made false and ``DB_URL`` an
    unroutable literal, so the real gate is what the socket asks, and a write
    that escaped the fakes would fail rather than reach the ``.env`` database.
    """
    collected = []

    async def record_async(self, attempt):
        collected.append(attempt)
        return True

    def record_sync(self, attempt):
        collected.append(attempt)
        return True

    async def open_async(self, run):
        return True

    def open_sync(self, run):
        return True

    monkeypatch.setattr(engine_module, "_under_pytest", lambda: False)
    monkeypatch.setattr(
        engine_module, "registered",
        lambda: SimpleNamespace(project="a-project", db_url=lambda: "postgresql://h/d"),
    )
    monkeypatch.setattr(call_log.AsyncCallLog, "record_attempt", record_async)
    monkeypatch.setattr(call_log.SyncCallLog, "record_attempt", record_sync)
    monkeypatch.setattr(call_log.AsyncCallLog, "record_run", open_async)
    monkeypatch.setattr(call_log.SyncCallLog, "record_run", open_sync)
    monkeypatch.setattr(
        context_module, "_build_run_row",
        lambda: LlmRun(
            run_id=RUN_ID, entry_point="probe.py", commit_sha="c6cf492",
            git_dirty_paths=[], started_at=WHEN, hostname="workstation",
        ),
    )
    monkeypatch.setattr(httpx.AsyncClient, "send", httpx.AsyncClient.send)
    monkeypatch.setattr(httpx.Client, "send", httpx.Client.send)
    socket_patch.install()
    return collected


@pytest.fixture
def opened(rows, monkeypatch):
    """
    Every write the socket makes, in order: ``("run", run_id)`` for an open and
    ``("attempt", seq)`` for a row. Layered over :func:`rows`.
    """
    events = []

    async def open_async(self, run):
        events.append(("run", run.run_id))
        return True

    def open_sync(self, run):
        events.append(("run", run.run_id))
        return True

    async def record_async(self, attempt):
        events.append(("attempt", attempt.seq))
        rows.append(attempt)
        return True

    def record_sync(self, attempt):
        events.append(("attempt", attempt.seq))
        rows.append(attempt)
        return True

    monkeypatch.setattr(call_log.AsyncCallLog, "record_run", open_async)
    monkeypatch.setattr(call_log.SyncCallLog, "record_run", open_sync)
    monkeypatch.setattr(call_log.AsyncCallLog, "record_attempt", record_async)
    monkeypatch.setattr(call_log.SyncCallLog, "record_attempt", record_sync)
    return events


def a_call() -> CallContext:
    return CallContext(run_id=RUN_ID, call_id=CALL_ID, stage="A2", case_id="art7_case4")


async def post_async(transport, *, url=COMPLETIONS, headers=None, content=b"{}", **kwargs):
    async with httpx.AsyncClient(transport=transport.async_()) as client:
        return await client.post(url, headers=headers or {}, content=content, **kwargs)


def post_sync(transport, *, url=COMPLETIONS, headers=None, content=b"{}"):
    with httpx.Client(transport=transport.sync()) as client:
        return client.post(url, headers=headers or {}, content=content)


# --------------------------------------------------------------------------
# One matched 200
# --------------------------------------------------------------------------


def test_one_matched_200_writes_one_row_of_literals(rows):
    wire = observed("hdr-1")
    transport = Transport(lambda r: replay(wire))

    with call_context(a_call()):
        asyncio.run(post_async(
            transport, headers={"X-OpenRouter-Metadata": "enabled"}, content=request_body(wire)
        ))

    assert len(rows) == 1
    row = rows[0]
    assert row.call_id == CALL_ID
    assert row.run_id == RUN_ID
    assert row.seq == 1
    assert row.llm_server == "openrouter"
    assert row.http_status == 200
    assert row.error_type is None
    assert row.generation_id == "gen-1788604000-UHBz8tVU4s9wAEjB90W3"
    assert row.generation_id_header == "gen-1788604000-UHBz8tVU4s9wAEjB90W3"
    assert row.served_provider == "Baidu"
    assert row.served_provider_source == "both_agree"
    assert row.served_provider_alt is None
    assert row.model_alias == "deepseek/deepseek-v4-flash-0731"
    assert row.requested_slug == "deepseek/deepseek-v4-flash-0731"
    assert row.system_fingerprint is None
    assert row.openrouter_attempt == 1
    assert row.generation_time == 787
    assert row.finish_reason == "tool_calls"
    assert row.native_finish_reason == "tool_calls"
    assert row.cost == 1.0705716e-05
    assert row.prompt_tokens == 375
    assert row.completion_tokens == 22
    assert row.reasoning_tokens == 0
    assert row.metadata_header == "caller_enabled"
    assert row.endpoints == {
        "total": 30,
        "model": "deepseek/deepseek-v4-flash-20260731",
        "available": [{"provider": p, "selected": i == 0} for i, p in enumerate(HDR_1_POOL)],
    }
    assert row.request_seconds >= 0
    assert row.started_at.tzinfo is not None


def test_an_odd_spelling_of_the_provider_round_trips_unchanged(rows):
    """Resolved is not tidied: no strip, no case-fold, no mapping (#14, trap 9)."""
    wire = observed("hdr-1")
    body = json.loads(json.dumps(wire["response_body"]))
    odd = "  bAIDU (fp8) "
    body["provider"] = odd
    body["openrouter_metadata"]["endpoints"]["available"][0]["provider"] = odd
    transport = Transport(lambda r: replay(wire, body=body))

    asyncio.run(post_async(transport, content=request_body(wire)))

    assert rows[0].served_provider == "  bAIDU (fp8) "
    assert rows[0].served_provider_source == "both_agree"


def test_a_pool_and_a_body_that_disagree_keep_the_losing_reading(rows):
    wire = observed("hdr-1")
    body = json.loads(json.dumps(wire["response_body"]))
    body["provider"] = "baidu"
    transport = Transport(lambda r: replay(wire, body=body))

    asyncio.run(post_async(transport, content=request_body(wire)))

    assert rows[0].served_provider == "Baidu"
    assert rows[0].served_provider_source == "both_differ"
    assert rows[0].served_provider_alt == "baidu"


def test_a_headerless_body_is_read_from_the_body_alone(rows):
    """`base-1` sent no metadata header: no pool, so `body_only` and no endpoints."""
    wire = observed("base-1")
    transport = Transport(lambda r: replay(wire))

    asyncio.run(post_async(transport, content=request_body(wire)))

    row = rows[0]
    assert row.served_provider == "Baidu"
    assert row.served_provider_source == "body_only"
    assert row.endpoints is None
    assert row.openrouter_attempt is None
    assert row.generation_time is None
    assert row.native_finish_reason == "tool_calls"


def test_a_pool_whose_permaslug_varies_is_stored_per_entry(rows, caplog):
    wire = observed("hdr-1")
    body = json.loads(json.dumps(wire["response_body"]))
    body["openrouter_metadata"]["endpoints"]["available"][1]["model"] = "deepseek/other"
    transport = Transport(lambda r: replay(wire, body=body))

    asyncio.run(post_async(transport, content=request_body(wire)))

    endpoints = rows[0].endpoints
    assert "model" not in endpoints
    assert endpoints["available"][0] == {
        "provider": "Baidu", "model": "deepseek/deepseek-v4-flash-20260731", "selected": True,
    }
    assert endpoints["available"][1]["model"] == "deepseek/other"
    assert "disagree on the permaslug" in caplog.text


# --------------------------------------------------------------------------
# Error statuses: which id survives (#23)
# --------------------------------------------------------------------------


def errors(label: str) -> dict:
    found = [e for e in json.loads((OBSERVATIONS / "errors.json").read_text()) if e["label"] == label]
    assert len(found) == 1
    return found[0]


def an_error_response(label: str) -> httpx.Response:
    """
    `errors.json` records which headers came back but not their values, apart
    from `x-generation-id`. The id is replayed; the rest are not needed.
    """
    error = errors(label)
    headers = {"content-type": "application/json"}
    if error["x-generation-id"] is not None:
        headers["x-generation-id"] = error["x-generation-id"]
    return httpx.Response(error["status"], headers=headers, content=json.dumps(error["body"]).encode())


def test_a_400_carries_the_header_id_and_no_body_id(rows):
    transport = Transport(lambda r: an_error_response("bad-model+hdr"))

    asyncio.run(post_async(transport))

    row = rows[0]
    assert row.http_status == 400
    assert row.generation_id is None
    assert row.generation_id_header == "gen-1788604093-2ua4hr06dQ9bYlLj1r8Z"
    assert row.error_type is None


def test_a_401_carries_neither_id(rows):
    transport = Transport(lambda r: an_error_response("auth-fail+hdr"))

    asyncio.run(post_async(transport))

    row = rows[0]
    assert row.http_status == 401
    assert row.generation_id is None
    assert row.generation_id_header is None


def test_an_empty_body_id_is_stored_as_absent(rows):
    """
    `hdr-1`'s 200 with its body `id` emptied (#469). Stored as `''`, the row
    would enter the sweep's working set as `generation_id IS NOT NULL` for an
    id that names no generation. The header id is untouched and still written.

    The row is then a header-only 200, the shape `test_db_sweep.py`'s
    `HEADER_200` pins **into** the working set (#520): the sweep asks for it by
    its header id.
    """
    wire = observed("hdr-1")
    body = {**wire["response_body"], "id": ""}
    transport = Transport(lambda r: replay(wire, body=body))

    asyncio.run(post_async(transport, content=request_body(wire)))

    row = rows[0]
    assert row.http_status == 200
    assert row.generation_id is None
    assert row.generation_id_header == "gen-1788604000-UHBz8tVU4s9wAEjB90W3"


# --------------------------------------------------------------------------
# The header condition (#34)
# --------------------------------------------------------------------------


def ok(request):
    return replay(observed("hdr-1"))


@pytest.mark.parametrize(
    "sent, on_the_wire, state",
    [
        ({}, {"x-openrouter-metadata": "enabled"}, "injected"),
        ({"X-OpenRouter-Metadata": "enabled"}, {"x-openrouter-metadata": "enabled"}, "caller_enabled"),
        ({"X-OpenRouter-Metadata": "disabled"}, {"x-openrouter-metadata": "disabled"}, "caller_other"),
        (
            {"X-OpenRouter-Experimental-Metadata": "enabled"},
            {"x-openrouter-experimental-metadata": "enabled"},
            "caller_enabled",
        ),
        (
            {"X-OpenRouter-Experimental-Metadata": "disabled"},
            {"x-openrouter-experimental-metadata": "disabled"},
            "caller_other",
        ),
        (
            {"X-OpenRouter-Metadata": "enabled", "X-OpenRouter-Experimental-Metadata": "disabled"},
            {"x-openrouter-metadata": "enabled", "x-openrouter-experimental-metadata": "disabled"},
            "caller_other",
        ),
        (
            {"X-OpenRouter-Metadata": "enabled", "X-OpenRouter-Experimental-Metadata": "enabled"},
            {"x-openrouter-metadata": "enabled", "x-openrouter-experimental-metadata": "enabled"},
            "caller_enabled",
        ),
    ],
)
def test_the_header_is_added_only_when_absent_and_recorded_as_sent(rows, sent, on_the_wire, state):
    transport = Transport(ok)

    asyncio.run(post_async(transport, headers=sent))

    sent_metadata = {
        k: v for k, v in transport.seen[0].headers.items() if "openrouter" in k
    }
    assert sent_metadata == on_the_wire
    assert rows[0].metadata_header == state


def test_a_retry_of_the_same_request_object_is_still_injected(rows):
    """
    The `openrouter` SDK retries by sending the *same* `Request` again, so the
    second attempt finds the header the first one added. It is still ours.
    """
    transport = Transport(ok)

    async def twice():
        async with httpx.AsyncClient(transport=transport.async_()) as client:
            request = client.build_request("POST", COMPLETIONS, content=b"{}")
            await client.send(request)
            await client.send(request)

    asyncio.run(twice())

    assert [r.metadata_header for r in rows] == ["injected", "injected"]
    assert [r.headers.get_list("x-openrouter-metadata") for r in transport.seen] == [
        ["enabled"], ["enabled"],
    ]


def test_the_sync_client_records_a_retry_as_injected_too(rows):
    transport = Transport(ok)

    with httpx.Client(transport=transport.sync()) as client:
        request = client.build_request("POST", COMPLETIONS, content=b"{}")
        client.send(request)
        client.send(request)

    assert [r.metadata_header for r in rows] == ["injected", "injected"]


def test_a_caller_header_on_a_retried_request_stays_the_callers(rows):
    """The mark is set only when the patch adds the header; a caller's never acquires it."""
    transport = Transport(ok)

    with httpx.Client(transport=transport.sync()) as client:
        request = client.build_request(
            "POST", COMPLETIONS, content=b"{}", headers={"X-OpenRouter-Metadata": "enabled"},
        )
        client.send(request)
        client.send(request)

    assert [r.metadata_header for r in rows] == ["caller_enabled", "caller_enabled"]


def test_a_captured_request_the_mutation_predicate_refuses_is_absent(rows, monkeypatch):
    """The one way to reach `absent`: capture and mutation diverged."""
    monkeypatch.setattr(socket_patch, "mutate", lambda llm_server: False)
    transport = Transport(ok)

    asyncio.run(post_async(transport))

    assert "x-openrouter-metadata" not in transport.seen[0].headers
    assert rows[0].metadata_header == "absent"


# --------------------------------------------------------------------------
# What is not captured
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "https://openrouter.ai.evil.com/api/v1/chat/completions",
        # The other direction (#449, M20): a suffix match would take this one.
        "https://evil-openrouter.ai/api/v1/chat/completions",
        "https://openrouter.ai/api/v1/generation?id=gen-1",
        "https://api.groq.com/openai/v1/chat/completions",
    ],
)
def test_an_unmatched_request_passes_through_byte_identical(rows, url):
    """
    Every raw header, in order and in its own case, plus the URL and the body:
    what the transport received is what the caller built, byte for byte.
    """
    transport = Transport(lambda r: httpx.Response(200, content=b'{"provider": "Baidu"}'))

    async def run():
        async with httpx.AsyncClient(transport=transport.async_()) as client:
            request = client.build_request(
                "POST", url, headers={"Authorization": "Bearer k", "X-Title": "t"},
                content=b'{"a": 1}',
            )
            built = (list(request.headers.raw), bytes(request.url.raw_path), request.content)
            return built, await client.send(request)

    built, response = asyncio.run(run())

    seen = transport.seen[0]
    assert (list(seen.headers.raw), bytes(seen.url.raw_path), seen.content) == built
    assert (b"X-Title", b"t") in built[0]
    assert str(seen.url) == url
    assert response.content == b'{"provider": "Baidu"}'
    assert rows == []
    assert RUN.seam_unmatched == 1
    assert RUN.seam_matched == 0


class _Streamed(httpx.AsyncByteStream, httpx.SyncByteStream):
    """
    A body both clients receive as a stream. `httpx.Response(content=...)` is
    read on construction, so it cannot tell a caller's `stream=False` from a
    forwarded `stream=True`; this can.
    """

    def __init__(self, content: bytes):
        self.content = content

    async def __aiter__(self):
        yield self.content

    def __iter__(self):
        yield self.content


GROQ = "https://api.groq.com/openai/v1/chat/completions"


def test_an_unmatched_request_reaches_the_caller_read_as_it_asked(rows):
    transport = Transport(lambda r: httpx.Response(200, stream=_Streamed(b"hello")))

    response = asyncio.run(post_async(transport, url=GROQ))

    assert response.content == b"hello"
    assert RUN.seam_unmatched == 1


def test_the_sync_client_reads_an_unmatched_body_as_the_caller_asked(rows):
    transport = Transport(lambda r: httpx.Response(200, stream=_Streamed(b"hello")))

    response = post_sync(transport, url=GROQ)

    assert response.content == b"hello"
    assert RUN.seam_unmatched == 1


# --------------------------------------------------------------------------
# The log's gate (step 0)
# --------------------------------------------------------------------------


@pytest.mark.parametrize("client", ["async", "sync"])
def test_a_disabled_log_leaves_every_request_as_the_caller_made_it(rows, monkeypatch, client):
    """
    No count, no header, no row, no run built — and the caller's `stream`
    still honoured. `_under_pytest` back to true is the gate's own default here.
    """
    built = []
    real_build = context_module._build_run_row
    monkeypatch.setattr(
        context_module, "_build_run_row", lambda: built.append(1) or real_build(),
    )
    monkeypatch.setattr(engine_module, "_under_pytest", lambda: True)
    transport = Transport(lambda r: httpx.Response(200, stream=_Streamed(b"hello")))

    if client == "async":
        response = asyncio.run(post_async(transport))
    else:
        response = post_sync(transport)

    assert response.content == b"hello"
    assert "x-openrouter-metadata" not in transport.seen[0].headers
    assert rows == []
    assert built == []
    assert (RUN.seam_matched, RUN.seam_unmatched) == (0, 0)
    assert LEDGER.attempted == 0


# --------------------------------------------------------------------------
# A send that raises (#385)
# --------------------------------------------------------------------------


class _TimesOutMidBody(httpx.AsyncByteStream, httpx.SyncByteStream):
    """A body that yields one chunk and then times out, as a stalled read does."""

    def __init__(self):
        self.error = httpx.ReadTimeout("stalled mid-body")
        self.closed = False

    async def __aiter__(self):
        yield b'{"id": '
        raise self.error

    def __iter__(self):
        yield b'{"id": '
        raise self.error

    async def aclose(self):
        self.closed = True

    def close(self):
        self.closed = True


def headers_then_timeout(stream, status, generation_id="gen-1788604000-UHBz8tVU4s9wAEjB90W3"):
    def answer(request):
        return httpx.Response(status, headers={"x-generation-id": generation_id}, stream=stream)
    return answer


@pytest.mark.parametrize("blank", ["", "   "])
def test_an_empty_header_id_on_a_raised_body_read_is_stored_as_absent(rows, blank):
    """
    The row #467 takes into the working set by its header id alone — headers
    arrived, the body read raised, `http_status` null — with that header blank
    (#469; rev-agent-467's second path). Stored as `''`, it would be pending
    under `generation_id_header IS NOT NULL` and never asked.
    """
    stream = _TimesOutMidBody()
    transport = Transport(headers_then_timeout(stream, status=200, generation_id=blank))

    with call_context(a_call()):
        with pytest.raises(httpx.ReadTimeout):
            asyncio.run(post_async(transport))

    row = rows[0]
    assert row.http_status is None
    assert row.error_type == "httpx.ReadTimeout"
    assert row.generation_id is None
    assert row.generation_id_header is None


def test_a_read_timeout_mid_body_writes_the_header_id_and_re_raises_the_same_object(rows):
    stream = _TimesOutMidBody()
    transport = Transport(headers_then_timeout(stream, status=200))

    with call_context(a_call()):
        with pytest.raises(httpx.ReadTimeout) as raised:
            asyncio.run(post_async(transport))

    assert raised.value is stream.error
    assert stream.closed is True
    row = rows[0]
    assert row.error_type == "httpx.ReadTimeout"
    assert row.generation_id_header == "gen-1788604000-UHBz8tVU4s9wAEjB90W3"
    assert row.http_status is None
    assert row.generation_id is None
    assert row.served_provider is None
    assert row.cost is None
    assert row.call_id == CALL_ID
    assert row.metadata_header == "injected"


def test_a_400_whose_body_read_raised_writes_the_row_the_sweep_takes(rows):
    """
    #467, review round 1 of #514 (R2). The status line said 400, the headers
    carried the generation id, and the body read raised: ``http_status`` is
    null all the same, so the row is the no-response shape the enrichment
    sweep's working set takes in, unlike a 400 that got its body.
    """
    stream = _TimesOutMidBody()
    transport = Transport(headers_then_timeout(stream, status=400))

    with pytest.raises(httpx.ReadTimeout):
        asyncio.run(post_async(transport))

    row = rows[0]
    assert row.http_status is None
    assert row.generation_id is None
    assert row.generation_id_header == "gen-1788604000-UHBz8tVU4s9wAEjB90W3"
    assert row.error_type == "httpx.ReadTimeout"


def test_the_sync_client_writes_the_same_row_for_the_same_timeout(rows):
    stream = _TimesOutMidBody()
    transport = Transport(headers_then_timeout(stream, status=200))

    with pytest.raises(httpx.ReadTimeout) as raised:
        post_sync(transport)

    assert raised.value is stream.error
    assert stream.closed is True
    assert rows[0].error_type == "httpx.ReadTimeout"
    assert rows[0].generation_id_header == "gen-1788604000-UHBz8tVU4s9wAEjB90W3"


def test_a_cancellation_under_asyncio_timeout_still_surfaces_as_timeout_error(rows):
    async def never(request):
        await asyncio.sleep(10)

    transport = Transport(never)

    async def run():
        async with asyncio.timeout(0.05):
            await post_async(transport)

    with pytest.raises(TimeoutError):
        asyncio.run(run())

    assert len(rows) == 1
    assert rows[0].error_type == "asyncio.exceptions.CancelledError"
    assert rows[0].generation_id_header is None
    assert rows[0].http_status is None


def test_a_deadline_during_the_request_waits_for_the_whole_write(rows, monkeypatch):
    """
    The trade's second case: the deadline fires while the request hangs, and
    the socket writes the row — unbounded — before the `TimeoutError` reaches
    the caller. A real clock, and only a lower bound on it, which load cannot
    make fail.
    """
    import time

    async def slow_write(self, attempt):
        await asyncio.sleep(0.2)
        rows.append(attempt)
        return True

    async def never(request):
        await asyncio.sleep(10)

    monkeypatch.setattr(call_log.AsyncCallLog, "record_attempt", slow_write)
    transport = Transport(never)

    async def run():
        async with asyncio.timeout(0.05):
            await post_async(transport)

    began = time.monotonic()
    with pytest.raises(TimeoutError):
        asyncio.run(run())
    waited = time.monotonic() - began

    assert len(rows) == 1
    assert rows[0].error_type == "asyncio.exceptions.CancelledError"
    assert waited >= 0.25


def test_a_deadline_during_the_write_loses_the_row_and_the_answer(rows, monkeypatch):
    """
    The trade's first case: the request was answered, the deadline fires while
    the row is being written, and the caller gets `TimeoutError` with the row
    counted as lost.
    """
    async def stalled_write(self, attempt):
        await asyncio.sleep(10)

    monkeypatch.setattr(call_log.AsyncCallLog, "record_attempt", stalled_write)
    transport = Transport(ok)

    async def run():
        async with asyncio.timeout(0.05):
            await post_async(transport)

    with pytest.raises(TimeoutError):
        asyncio.run(run())

    assert len(transport.seen) == 1
    assert rows == []
    assert LEDGER.failures == {"CancelledError": 1}


def test_a_second_interrupt_during_the_write_is_counted_and_propagates(rows, monkeypatch):
    class Interrupt(BaseException):
        pass

    async def interrupted(self, attempt):
        raise Interrupt()

    monkeypatch.setattr(call_log.AsyncCallLog, "record_attempt", interrupted)
    transport = Transport(ok)

    with pytest.raises(Interrupt):
        asyncio.run(post_async(transport))

    assert LEDGER.failed == 1
    assert LEDGER.failures == {"Interrupt": 1}


def test_an_interrupt_during_the_write_of_a_raised_send_carries_the_original(rows, monkeypatch):
    class Interrupt(BaseException):
        pass

    async def interrupted(self, attempt):
        raise Interrupt()

    monkeypatch.setattr(call_log.AsyncCallLog, "record_attempt", interrupted)
    stream = _TimesOutMidBody()
    transport = Transport(headers_then_timeout(stream, status=200))

    with pytest.raises(Interrupt) as raised:
        asyncio.run(post_async(transport))

    assert raised.value.__context__ is stream.error
    assert LEDGER.failures == {"Interrupt": 1}


def test_a_write_that_fails_with_an_exception_is_counted_and_the_call_goes_on(rows, monkeypatch):
    async def broken(self, attempt):
        raise RuntimeError("repository defect")

    monkeypatch.setattr(call_log.AsyncCallLog, "record_attempt", broken)
    transport = Transport(ok)

    response = asyncio.run(post_async(transport))

    assert response.status_code == 200
    assert LEDGER.failures == {"RuntimeError": 1}


def test_the_sync_client_counts_a_second_interrupt_and_lets_it_propagate(rows, monkeypatch):
    class Interrupt(BaseException):
        pass

    def interrupted(self, attempt):
        raise Interrupt()

    monkeypatch.setattr(call_log.SyncCallLog, "record_attempt", interrupted)

    with pytest.raises(Interrupt):
        post_sync(Transport(ok))

    assert LEDGER.failed == 1
    assert LEDGER.failures == {"Interrupt": 1}


def test_the_sync_client_counts_a_failed_write_and_the_call_goes_on(rows, monkeypatch):
    def broken(self, attempt):
        raise RuntimeError("repository defect")

    monkeypatch.setattr(call_log.SyncCallLog, "record_attempt", broken)

    response = post_sync(Transport(ok))

    assert response.status_code == 200
    assert LEDGER.failures == {"RuntimeError": 1}


@pytest.mark.parametrize("client", ["async", "sync"])
def test_only_a_row_the_repository_wrote_counts_as_written(rows, monkeypatch, client):
    """
    ``RUN.attempts_written`` is the exit report's *attempt rows written* (#433),
    read against ``RUN.seam_matched``. Three matched requests: the repository
    lands the first, refuses the second (``False``, as ``_write`` returns on a
    counted failure), and raises on the third. One was written, and the
    report's gap is two.
    """
    outcomes = iter([True, False, RuntimeError("repository defect")])

    def answer():
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    async def record_async(self, attempt):
        return answer()

    def record_sync(self, attempt):
        return answer()

    monkeypatch.setattr(call_log.AsyncCallLog, "record_attempt", record_async)
    monkeypatch.setattr(call_log.SyncCallLog, "record_attempt", record_sync)
    transport = Transport(ok)

    for _ in range(3):
        if client == "async":
            asyncio.run(post_async(transport))
        else:
            post_sync(transport)

    assert RUN.seam_matched == 3
    assert RUN.attempts_written == 1


def test_the_written_count_is_forgotten_with_the_run(rows):
    asyncio.run(post_async(Transport(ok)))
    assert RUN.attempts_written == 1

    reset_run()

    assert RUN.attempts_written == 0


def _raise_reader_defect(body):
    raise RuntimeError("reader defect")


@pytest.mark.parametrize("client", ["async", "sync"])
@pytest.mark.parametrize(
    "reader",
    # `requested_slug_of_body` is read in `_begin`, `cost_of_body` in `_finish`.
    ["requested_slug_of_body", "cost_of_body"],
)
def test_a_bookkeeping_defect_costs_the_row_is_counted_and_never_the_request(
    rows, monkeypatch, caplog, client, reader,
):
    """Both bookkeeping nets count under `attempt`, the repository's own label."""
    monkeypatch.setattr(socket_patch.wire, reader, _raise_reader_defect)
    transport = Transport(ok)

    with caplog.at_level("WARNING", logger="ai_common.call_log.repos.ledger"):
        if client == "async":
            response = asyncio.run(post_async(transport))
        else:
            response = post_sync(transport)

    assert response.status_code == 200
    assert len(transport.seen) == 1
    assert rows == []
    assert LEDGER.failures == {"RuntimeError": 1}
    assert "Call log write failed (attempt)" in caplog.text


# --------------------------------------------------------------------------
# What the caller receives
# --------------------------------------------------------------------------


def test_a_stream_false_caller_receives_a_fully_read_response(rows):
    transport = Transport(ok)

    response = asyncio.run(post_async(transport))

    assert response.is_stream_consumed is True
    assert response.json()["id"] == "gen-1788604000-UHBz8tVU4s9wAEjB90W3"


class _Body(httpx.AsyncByteStream):
    """A body that arrives as a stream, so nothing reads it eagerly."""

    def __init__(self, content: bytes):
        self.content = content

    async def __aiter__(self):
        yield self.content


def test_a_stream_true_caller_receives_an_unread_response_and_a_header_only_row(rows):
    """
    Streamed: the caller reads the body, so the socket cannot. Its row carries
    what the headers say and nothing a body would have.
    `httpx.Response(content=...)` reads itself on construction, which is why
    the answer here is built on a stream.
    """
    wire = observed("hdr-1")
    plain = replay(wire)
    transport = Transport(
        lambda r: httpx.Response(200, headers=plain.headers, stream=_Body(plain.content))
    )

    async def run():
        async with httpx.AsyncClient(transport=transport.async_()) as client:
            request = client.build_request("POST", COMPLETIONS, content=b"{}")
            response = await client.send(request, stream=True)
            consumed = response.is_stream_consumed
            await response.aread()
            return consumed, response

    consumed, response = asyncio.run(run())

    assert consumed is False
    assert response.json()["provider"] == "Baidu"
    assert rows[0].http_status == 200
    assert rows[0].generation_id_header == "gen-1788604000-UHBz8tVU4s9wAEjB90W3"
    assert rows[0].generation_id is None


def test_the_sync_client_hands_a_stream_true_caller_an_unread_response(rows):
    wire = observed("hdr-1")
    plain = replay(wire)
    transport = Transport(
        lambda r: httpx.Response(200, headers=plain.headers, stream=_Streamed(plain.content))
    )

    with httpx.Client(transport=transport.sync()) as client:
        request = client.build_request("POST", COMPLETIONS, content=b"{}")
        response = client.send(request, stream=True)
        consumed = response.is_stream_consumed
        response.read()

    assert consumed is False
    assert response.json()["provider"] == "Baidu"
    assert rows[0].http_status == 200
    assert rows[0].generation_id is None


def test_the_sync_client_writes_the_same_row_and_returns_a_read_response(rows):
    wire = observed("hdr-1")
    transport = Transport(lambda r: replay(wire))

    response = post_sync(transport, content=request_body(wire))

    assert response.is_stream_consumed is True
    assert len(rows) == 1
    assert rows[0].served_provider == "Baidu"
    assert rows[0].generation_id == "gen-1788604000-UHBz8tVU4s9wAEjB90W3"
    assert rows[0].metadata_header == "injected"
    assert transport.seen[0].headers["x-openrouter-metadata"] == "enabled"


# --------------------------------------------------------------------------
# Install, attribution, counters
# --------------------------------------------------------------------------


def test_two_installs_leave_one_wrapping(rows):
    socket_patch.install()
    transport = Transport(ok)

    asyncio.run(post_async(transport))
    post_sync(transport)

    assert len(rows) == 2
    assert RUN.seam_matched == 2


def test_a_bare_request_outside_any_wrapper_is_attributed_to_the_run_only(rows):
    """The planted-bypass control in unit form (#427, story 37)."""
    transport = Transport(ok)

    asyncio.run(post_async(transport))
    asyncio.run(post_async(transport))

    assert [r.call_id for r in rows] == [None, None]
    assert [r.run_id for r in rows] == [RUN_ID, RUN_ID]
    assert [r.seq for r in rows] == [1, 2]


@pytest.mark.parametrize("client", ["async", "sync"])
def test_a_bare_request_opens_the_run_before_its_row_and_only_once(opened, client):
    """Story 37's bypass count joins attempts to `llm_run`, so the run must land."""
    transport = Transport(ok)

    for _ in range(2):
        if client == "async":
            asyncio.run(post_async(transport))
        else:
            post_sync(transport)

    assert opened == [("run", RUN_ID), ("attempt", 1), ("attempt", 2)]
    assert RUN.written is True


def test_two_threads_racing_for_the_first_run_share_one_run(rows, opened, monkeypatch):
    """
    rev-agent-432's round-4 fixture: two sync clients on two threads, released
    together, each sending a bare request while the run row takes 50 ms to
    build — the git subprocess's stand-in. One run is built, both attempts name
    it, and it is the run that was opened. Both threads may open it: `written`
    is checked without a lock by design, and the second insert is
    `ON CONFLICT DO NOTHING` (`RunRegistry`), so what is asserted is the set.
    """
    import threading
    import time

    built = []

    def slow_build():
        time.sleep(0.05)
        run = LlmRun(
            run_id=uuid.uuid4(), entry_point="probe.py", commit_sha="c6cf492",
            git_dirty_paths=[], started_at=WHEN, hostname="workstation",
        )
        built.append(run.run_id)
        return run

    monkeypatch.setattr(context_module, "_build_run_row", slow_build)
    transport = Transport(ok)
    start = threading.Barrier(2)

    def send():
        start.wait()
        post_sync(transport)

    threads = [threading.Thread(target=send) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(built) == 1
    assert [r.run_id for r in rows] == built * 2
    assert {e[1] for e in opened if e[0] == "run"} == {built[0]}


@pytest.mark.parametrize("client", ["async", "sync"])
def test_each_client_writes_through_its_own_repository(rows, monkeypatch, client):
    """
    The writer follows the client (module docstring): an `AsyncClient` writes
    through `AsyncCallLog`, a `Client` through `SyncCallLog`. Which is why a
    process sending through both builds both engines (`engine.py`, CLAUDE.md).
    """
    flavours = []

    async def record_async(self, attempt):
        flavours.append("async")
        return True

    def record_sync(self, attempt):
        flavours.append("sync")
        return True

    monkeypatch.setattr(call_log.AsyncCallLog, "record_attempt", record_async)
    monkeypatch.setattr(call_log.SyncCallLog, "record_attempt", record_sync)
    transport = Transport(ok)

    if client == "async":
        asyncio.run(post_async(transport))
    else:
        post_sync(transport)

    assert flavours == [client]


def test_an_attempt_inside_a_call_opens_the_run_too(opened):
    """The recorder opens the run only after the call ends; its attempts come first."""
    with call_context(a_call()):
        post_sync(Transport(ok))

    assert opened == [("run", RUN_ID), ("attempt", 1)]


@pytest.mark.parametrize("client", ["async", "sync"])
def test_a_failed_run_open_is_retried_by_the_next_attempt(opened, monkeypatch, client):
    tries = []

    async def refuse_then_open_async(self, run):
        tries.append(run.run_id)
        return len(tries) > 1

    def refuse_then_open_sync(self, run):
        tries.append(run.run_id)
        return len(tries) > 1

    monkeypatch.setattr(call_log.AsyncCallLog, "record_run", refuse_then_open_async)
    monkeypatch.setattr(call_log.SyncCallLog, "record_run", refuse_then_open_sync)
    transport = Transport(ok)

    for _ in range(3):
        if client == "async":
            asyncio.run(post_async(transport))
        else:
            post_sync(transport)

    assert tries == [RUN_ID, RUN_ID]
    assert [e for e in opened if e[0] == "attempt"] == [("attempt", 1), ("attempt", 2), ("attempt", 3)]


class Clock:
    """
    A ``time.perf_counter`` that moves only when told to, by binary-exact
    steps, so every duration below is a literal and nothing depends on load.
    """

    def __init__(self):
        self.now = 1.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


@pytest.fixture
def clock(monkeypatch):
    import time

    fake = Clock()
    monkeypatch.setattr(time, "perf_counter", fake)
    return fake


@pytest.fixture
def slow_writes(rows, clock, monkeypatch):
    """
    On the fake clock: opening the run takes 0.125 s, reading the body's cost
    while the row is built 0.0625 s, and each attempt write 0.5 s. Three
    distinct binary-exact steps, so a total says which of them were charged.
    """
    real_cost = socket_patch.wire.cost_of_body

    def slow_cost(body):
        clock.advance(0.0625)
        return real_cost(body)

    async def open_async(self, run):
        clock.advance(0.125)
        return True

    def open_sync(self, run):
        clock.advance(0.125)
        return True

    monkeypatch.setattr(socket_patch.wire, "cost_of_body", slow_cost)
    monkeypatch.setattr(call_log.AsyncCallLog, "record_run", open_async)
    monkeypatch.setattr(call_log.SyncCallLog, "record_run", open_sync)

    async def record_async(self, attempt):
        clock.advance(0.5)
        rows.append(attempt)
        return True

    def record_sync(self, attempt):
        clock.advance(0.5)
        rows.append(attempt)
        return True

    monkeypatch.setattr(call_log.AsyncCallLog, "record_attempt", record_async)
    monkeypatch.setattr(call_log.SyncCallLog, "record_attempt", record_sync)
    return rows


@pytest.mark.parametrize("client", ["async", "sync"])
@pytest.mark.parametrize("outcome", ["answered", "raised"])
def test_the_socket_charges_its_write_to_the_call_and_not_to_the_request(
    slow_writes, clock, client, outcome,
):
    """
    0.25 s on the wire, then the socket's own work: the row built (0.0625 s,
    an answered send only — a raised one reads no body), the run opened
    (0.125 s) and the row written (0.5 s). The attempt's `request_seconds` is
    the wire alone, and the call's tally holds all of the rest, for the
    recorder to take back out of `call_seconds` (design §The timed region
    excludes the write).
    """
    def answer(request):
        clock.advance(0.25)
        if outcome == "raised":
            raise httpx.ConnectError("reset", request=request)
        return replay(observed("hdr-1"))

    context = a_call()
    transport = Transport(answer)
    with call_context(context), pytest.raises(httpx.ConnectError) if outcome == "raised" else _nothing():
        if client == "async":
            asyncio.run(post_async(transport))
        else:
            post_sync(transport)

    assert slow_writes[0].request_seconds == 0.25
    assert context.tally.write_seconds == (0.6875 if outcome == "answered" else 0.625)


def test_a_bare_attempt_beside_a_live_call_is_charged_to_no_call(slow_writes, clock):
    """
    A call is live in one task while another task sends outside any call. The
    contextvar keeps them apart: the bare attempt's row names no call, and the
    live call's tally is neither counted nor charged for it.
    """
    live = a_call()
    transport = Transport(ok)

    async def main():
        sent = asyncio.Event()

        async def holding_a_call():
            with call_context(live):
                await sent.wait()

        async def bare():
            await asyncio.sleep(0)
            await post_async(transport)
            sent.set()

        await asyncio.gather(holding_a_call(), bare())

    asyncio.run(main())

    assert len(slow_writes) == 1
    assert slow_writes[0].call_id is None
    assert live.tally.matched == 0
    assert live.tally.write_seconds == 0.0


def test_the_call_counts_its_matches_and_their_distinct_timeouts(rows):
    """`seq` follows the call's tally; the timeouts reach the call's context."""
    context = a_call()
    transport = Transport(ok)

    async def three():
        async with httpx.AsyncClient(transport=transport.async_()) as client:
            await client.post(COMPLETIONS, content=b"{}")
            await client.post(COMPLETIONS, content=b"{}")
            await client.post(COMPLETIONS, content=b"{}", timeout=30.0)

    with call_context(context):
        asyncio.run(three())

    assert [r.seq for r in rows] == [1, 2, 3]
    assert context.tally.matched == 3
    assert context.tally.request_timeouts == [
        {"connect": 5.0, "read": 5.0, "write": 5.0, "pool": 5.0},
        {"connect": 30.0, "read": 30.0, "write": 30.0, "pool": 30.0},
    ]
    assert RUN.seam_matched == 3
    assert RUN.seam_unmatched == 0


def test_importing_the_patch_installs_nothing():
    """
    Never on import (#427). A fresh interpreter, because this one has had the
    patch installed by the fixtures above; the two `send` methods must come
    back unmarked from a bare import.
    """
    import subprocess
    import sys

    probe = (
        "import httpx\n"
        "import ai_common.call_log.capture.socket_patch as p\n"
        "print(p.installed(), hasattr(httpx.AsyncClient.send, '__call_log_socket_patch__'))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, check=True,
    )

    assert result.stdout.strip() == "False False"


# --------------------------------------------------------------------------
# Beside the seam: the module the client resolves (#15)
# --------------------------------------------------------------------------


def test_the_openrouter_client_resolves_the_httpx_the_patch_wraps():
    """
    A lock that moves `openrouter` onto `httpx2` leaves this patch wrapping a
    module nothing calls, and every attempt row stops appearing with no error
    anywhere. `make upgrade-safe` runs no tests; this does, on the first
    `make test` against the moved lock — no workflow runs pytest, so not in CI.
    """
    import openrouter.sdk

    assert openrouter.sdk.httpx is socket_patch.httpx
    assert openrouter.sdk.httpx.__name__ == "httpx"
    assert openrouter.sdk.httpx.AsyncClient is httpx.AsyncClient
    assert openrouter.sdk.httpx.Client is httpx.Client


def test_importing_the_patch_does_not_load_the_storage_layer():
    """
    The module docstring's claim: SQLAlchemy is imported by the functions that
    write, so a process that imports the patch and never installs it does not
    pay for storage. Fresh interpreter, because this one has SQLAlchemy already.
    """
    import subprocess
    import sys

    probe = (
        "import sys\n"
        "import ai_common.call_log.capture.socket_patch\n"
        "print(','.join(m for m in ('sqlalchemy', 'torch', 'langchain_core') if m in sys.modules))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, check=True,
    )

    assert result.stdout.strip() == ""


def test_the_native_finish_reason_is_read_apart_from_the_normalised_one(rows):
    """
    `pool.json` records the tool arms returning `finish_reason: tool_calls`
    with `native_finish_reason: length` — a truncated tool call, the case
    phase 1 exists to see (#24). No committed *body* carries the split, so the
    `hdr-1` body is edited to it.
    """
    wire = observed("hdr-1")
    body = json.loads(json.dumps(wire["response_body"]))
    body["choices"][0]["native_finish_reason"] = "length"
    transport = Transport(lambda r: replay(wire, body=body))

    asyncio.run(post_async(transport))

    assert rows[0].finish_reason == "tool_calls"
    assert rows[0].native_finish_reason == "length"


def test_the_sync_client_catches_a_base_exception_too(rows):
    """A Ctrl-C mid-request is still an attempt, and still reaches the caller as itself."""
    class Interrupt(BaseException):
        pass

    interrupt = Interrupt()

    def answer(request):
        raise interrupt

    with pytest.raises(Interrupt) as raised:
        post_sync(Transport(answer))

    assert raised.value is interrupt
    assert rows[0].error_type == (
        f"{__name__}.test_the_sync_client_catches_a_base_exception_too.<locals>.Interrupt"
    )
    assert rows[0].http_status is None


def test_a_wrapped_calls_seconds_exclude_its_attempts_writes(slow_writes, clock, monkeypatch):
    """
    rev-agent-432's round-2 probe, on a fake clock: one request of 0.25 s whose
    row costs the socket 0.6875 s to build, open the run for and write, inside
    `llm_call()`. The call row says 0.25, not 0.9375 — the socket writes inside
    the timer, and its seconds come back out.
    """
    from types import SimpleNamespace

    from ai_common.call_log.capture import recorder
    from ai_common.call_log.call import llm_call

    calls = []

    async def record_call(row):
        calls.append(row)
        return True

    monkeypatch.setattr(recorder, "record_call", record_call)

    def answer(request):
        clock.advance(0.25)
        return replay(observed("hdr-1"))

    transport = Transport(answer)

    class Runnable:
        async def ainvoke(self, prompt):
            async with httpx.AsyncClient(transport=transport.async_()) as client:
                await client.post(COMPLETIONS, content=b"{}")
            message = SimpleNamespace(content="{}", response_metadata={}, usage_metadata={})
            return {"raw": message, "parsed": object(), "parsing_error": None}

    asyncio.run(llm_call(
        Runnable(), "the prompt", stage="A2",
        model_params={"model": "deepseek-v4-flash-0731", "model_provider": "openrouter"},
    ))

    assert calls[0].call_seconds == 0.25
    assert slow_writes[0].request_seconds == 0.25


def test_a_wrapped_call_and_its_attempts_meet_through_the_tally(rows, monkeypatch):
    """
    #427's seam 1 end to end: `llm_call()` around a runnable that makes two
    real `httpx` requests, as a retry would. The wrapper, the contextvar, the
    socket and the recorder are all real; only the two writers are lists.
    """
    from types import SimpleNamespace

    from ai_common.call_log import engine as engine_module
    from ai_common.call_log.capture import recorder
    from ai_common.call_log.call import llm_call

    calls = []

    async def record_call(row):
        calls.append(row)
        return True

    monkeypatch.setattr(engine_module, "_under_pytest", lambda: False)
    monkeypatch.setattr(
        engine_module, "registered",
        lambda: SimpleNamespace(project="a-project", db_url=lambda: "postgresql://h/d"),
    )
    monkeypatch.setattr(recorder, "record_call", record_call)
    transport = Transport(ok)

    class Runnable:
        async def ainvoke(self, prompt):
            async with httpx.AsyncClient(transport=transport.async_()) as client:
                await client.post(COMPLETIONS, content=b"{}")
                await client.post(COMPLETIONS, content=b"{}", timeout=30.0)
            message = SimpleNamespace(content="{}", response_metadata={}, usage_metadata={})
            return {"raw": message, "parsed": object(), "parsing_error": None}

    asyncio.run(llm_call(
        Runnable(), "the prompt", stage="A2",
        model_params={"model": "deepseek-v4-flash-0731", "model_provider": "openrouter"},
    ))

    assert len(calls) == 1
    call = calls[0]
    assert call.run_id == RUN_ID
    assert [r.call_id for r in rows] == [call.call_id, call.call_id]
    assert [r.seq for r in rows] == [1, 2]
    assert call.seam_matched == 2
    assert call.request_timeouts == [
        {"connect": 5.0, "read": 5.0, "write": 5.0, "pool": 5.0},
        {"connect": 30.0, "read": 30.0, "write": 30.0, "pool": 30.0},
    ]


def test_a_sync_wrapped_call_and_its_attempt_meet_through_the_tally(rows, monkeypatch):
    """
    #434's wire test: `llm_call_sync()` around a runnable that makes one real
    request through an `httpx.Client`, as the product path's `.invoke` does.
    The wrapper, the contextvar, the socket's sync branch and the recorder's
    row are real; only the two writers are lists. One call row, one attempt
    row whose `call_id` is the call's, and a tally of 1 on the call.
    """
    from ai_common.call_log.capture import recorder
    from ai_common.call_log.call import llm_call_sync

    calls = []

    def record_call_sync(row):
        calls.append(row)
        return True

    monkeypatch.setattr(recorder, "record_call_sync", record_call_sync)
    transport = Transport(ok)

    class Runnable:
        def invoke(self, prompt):
            with httpx.Client(transport=transport.sync()) as client:
                client.post(COMPLETIONS, content=b"{}")
            message = SimpleNamespace(content="{}", response_metadata={}, usage_metadata={})
            return {"raw": message, "parsed": object(), "parsing_error": None}

    llm_call_sync(
        Runnable(), "the prompt", stage="generate",
        model_params={"model": "deepseek-v4-flash-0731", "model_provider": "openrouter"},
    )

    assert len(calls) == 1
    assert len(rows) == 1
    call = calls[0]
    assert call.run_id == RUN_ID
    assert call.stage == "generate"
    assert call.case_id is None
    assert call.status == "OK"
    assert rows[0].call_id == call.call_id
    assert rows[0].seq == 1
    assert call.seam_matched == 1
    assert call.outer_deadline_declared is False
    assert call.request_timeouts == [
        {"connect": 5.0, "read": 5.0, "write": 5.0, "pool": 5.0},
    ]


def test_eight_gathered_calls_under_with_case_each_carry_their_own_identity(rows, monkeypatch):
    """
    #435's concurrency wire test: eight ``llm_call()`` gathered at once, each
    wrapped in ``with_case``, each making two real requests through the
    installed socket — interleaved, because the transport yields between them.
    Every call row has its own ``call_id`` and its own ``case_id``; every
    attempt row names its call, and each call's attempts are ``seq`` 1 and 2,
    not a shared count across the gather. ``timeout`` differs per call, so a
    tally shared between calls would show up as a foreign timeout too.
    """
    from ai_common.call_log.capture import recorder
    from ai_common.call_log.capture.context import with_case
    from ai_common.call_log.call import llm_call

    calls = []

    async def record_call(row):
        calls.append(row)
        return True

    monkeypatch.setattr(recorder, "record_call", record_call)

    async def yielding(request):
        await asyncio.sleep(0)
        return ok(request)

    transport = Transport(yielding)

    class Runnable:
        def __init__(self, seconds):
            self.seconds = seconds

        async def ainvoke(self, prompt):
            async with httpx.AsyncClient(transport=transport.async_()) as client:
                await client.post(COMPLETIONS, content=b"{}", timeout=self.seconds)
                await client.post(COMPLETIONS, content=b"{}", timeout=self.seconds)
            message = SimpleNamespace(content="{}", response_metadata={}, usage_metadata={})
            return {"raw": message, "parsed": object(), "parsing_error": None}

    cases = [f"gdpr_art{n}_case1" for n in range(5, 13)]

    async def main():
        await asyncio.gather(*[
            with_case(case_id, llm_call(
                Runnable(float(i + 1)), "the prompt", stage="A2",
                model_params={"model": "deepseek-v4-flash-0731", "model_provider": "openrouter"},
            ))
            for i, case_id in enumerate(cases)
        ])

    asyncio.run(main())

    assert sorted(c.case_id for c in calls) == sorted([
        "gdpr_art5_case1", "gdpr_art6_case1", "gdpr_art7_case1", "gdpr_art8_case1",
        "gdpr_art9_case1", "gdpr_art10_case1", "gdpr_art11_case1", "gdpr_art12_case1",
    ])
    assert len({c.call_id for c in calls}) == 8
    by_call = {c.call_id: c for c in calls}
    seqs = {}
    for attempt in rows:
        seqs.setdefault(attempt.call_id, []).append(attempt.seq)
    assert set(seqs) == set(by_call)
    assert all(sorted(s) == [1, 2] for s in seqs.values())
    # Each call's own timeout, and only its own: art5 was the first gathered.
    timeouts = {c.case_id: c.request_timeouts for c in calls}
    assert timeouts["gdpr_art5_case1"] == [{"connect": 1.0, "read": 1.0, "write": 1.0, "pool": 1.0}]
    assert timeouts["gdpr_art12_case1"] == [{"connect": 8.0, "read": 8.0, "write": 8.0, "pool": 8.0}]
    assert all(c.seam_matched == 2 for c in calls)
    assert RUN.seam_matched == 16


# --------------------------------------------------------------------------
# Residuals of #448's review (#449): behaviour the module states and no
# fixture drove. Each test below was mutation-checked against a mutant of the
# behaviour it pins: the one its docstring names, where it names one, and
# otherwise one of #488's review rounds' tables.
# --------------------------------------------------------------------------


class _Closing(httpx.AsyncByteStream, httpx.SyncByteStream):
    """A body that records whether it was closed, so an unread response can be checked."""

    def __init__(self, content: bytes):
        self.content = content
        self.closed = False

    async def __aiter__(self):
        yield self.content

    def __iter__(self):
        yield self.content

    async def aclose(self):
        self.closed = True

    def close(self):
        self.closed = True


@pytest.mark.parametrize("client", ["async", "sync"])
def test_an_interrupted_write_closes_the_response_the_caller_never_receives(
    rows, monkeypatch, client,
):
    """
    M01 / M02: a second interrupt during the success path's write propagates,
    and the response it was carrying is closed on the way out — the caller
    never gets it, so nothing else would release the connection. A
    ``stream=True`` caller, because a ``stream=False`` body is already read
    and so already closed.
    """
    class Interrupt(BaseException):
        pass

    async def interrupted_async(self, attempt):
        raise Interrupt()

    def interrupted_sync(self, attempt):
        raise Interrupt()

    monkeypatch.setattr(call_log.AsyncCallLog, "record_attempt", interrupted_async)
    monkeypatch.setattr(call_log.SyncCallLog, "record_attempt", interrupted_sync)
    body = _Closing(b"{}")
    transport = Transport(lambda r: httpx.Response(200, stream=body))

    async def run_async():
        async with httpx.AsyncClient(transport=transport.async_()) as c:
            await c.send(c.build_request("POST", COMPLETIONS, content=b"{}"), stream=True)

    def run_sync():
        with httpx.Client(transport=transport.sync()) as c:
            c.send(c.build_request("POST", COMPLETIONS, content=b"{}"), stream=True)

    with pytest.raises(Interrupt):
        asyncio.run(run_async()) if client == "async" else run_sync()

    assert body.closed is True


@pytest.mark.parametrize("client", ["async", "sync"])
def test_a_write_cut_short_by_a_second_interrupt_is_still_charged_to_the_call(
    rows, clock, monkeypatch, client,
):
    """
    D2 / D3: ``_record_async`` and ``_record_sync`` charge the write in a
    ``finally``, so the 0.5 s a write took before an interrupt cut it short
    still leaves ``call_seconds``.
    """
    class Interrupt(BaseException):
        pass

    async def interrupted_async(self, attempt):
        clock.advance(0.5)
        raise Interrupt()

    def interrupted_sync(self, attempt):
        clock.advance(0.5)
        raise Interrupt()

    monkeypatch.setattr(call_log.AsyncCallLog, "record_attempt", interrupted_async)
    monkeypatch.setattr(call_log.SyncCallLog, "record_attempt", interrupted_sync)
    context = a_call()

    with call_context(context), pytest.raises(Interrupt):
        asyncio.run(post_async(Transport(ok))) if client == "async" else post_sync(Transport(ok))

    assert context.tally.write_seconds == 0.5


def test_unattributed_seqs_have_no_gaps_where_attributed_requests_interleave(rows):
    """
    M07: an attempt inside a call takes its ``seq`` from the call's tally and
    not from the run's unattributed count, so the bare requests on either side
    of it are 1 and 2.
    """
    transport = Transport(ok)

    post_sync(transport)
    with call_context(a_call()):
        post_sync(transport)
    post_sync(transport)

    assert [(r.call_id, r.seq) for r in rows] == [(None, 1), (CALL_ID, 1), (None, 2)]
    assert RUN.seam_matched == 3


def test_a_pool_that_marks_two_providers_selected_is_read_from_the_body_alone(rows, caplog):
    """
    M15: the decision ``resolve_served_provider`` flags. Two distinct
    ``selected`` providers are no reading at all, so the body's ``Baidu`` is
    written as ``body_only`` — not the pool's first, which would agree with
    the body and read ``both_agree``.
    """
    wire = observed("hdr-1")
    body = json.loads(json.dumps(wire["response_body"]))
    body["openrouter_metadata"]["endpoints"]["available"][1]["selected"] = True
    transport = Transport(lambda r: replay(wire, body=body))

    asyncio.run(post_async(transport))

    assert rows[0].served_provider == "Baidu"
    assert rows[0].served_provider_source == "body_only"
    assert rows[0].served_provider_alt is None
    assert "marks 2 providers selected (Baidu, Relace)" in caplog.text


def test_a_pool_where_no_entry_names_a_permaslug_hoists_nothing(rows):
    """
    M06: every entry lacks ``model``. Nothing is hoisted — not the sentinel
    that stands for *missing* — and the entries are stored as sent.
    """
    wire = observed("hdr-1")
    body = json.loads(json.dumps(wire["response_body"]))
    for entry in body["openrouter_metadata"]["endpoints"]["available"]:
        del entry["model"]
    transport = Transport(lambda r: replay(wire, body=body))

    asyncio.run(post_async(transport))

    endpoints = rows[0].endpoints
    assert "model" not in endpoints
    assert endpoints["available"][0] == {"provider": "Baidu", "selected": True}


@pytest.mark.parametrize(
    "between, state",
    [
        # R1-G1b: the caller added the legacy name beside ours.
        ({"X-OpenRouter-Experimental-Metadata": "enabled"}, "caller_enabled"),
        # R1-G1c: the caller changed the value the patch wrote.
        ({"X-OpenRouter-Metadata": "disabled"}, "caller_other"),
    ],
)
def test_a_retried_request_the_caller_touched_between_sends_is_the_callers(rows, between, state):
    """
    The resend branch of ``_inject``: the mark alone does not make the header
    ours. Once the caller changed it, or set the legacy name beside it, the
    header as sent is the caller's.
    """
    transport = Transport(ok)

    with httpx.Client(transport=transport.sync()) as client:
        request = client.build_request("POST", COMPLETIONS, content=b"{}")
        client.send(request)
        for name, value in between.items():
            request.headers[name] = value
        client.send(request)

    assert [r.metadata_header for r in rows] == ["injected", state]


@pytest.mark.parametrize("client", ["async", "sync"])
def test_a_disabled_log_does_not_count_an_unmatched_request(rows, monkeypatch, client):
    """R1-G3b: the gate covers the unmatched count too, not only the matched path."""
    monkeypatch.setattr(engine_module, "_under_pytest", lambda: True)
    transport = Transport(lambda r: httpx.Response(200, content=b"{}"))

    if client == "async":
        asyncio.run(post_async(transport, url=GROQ))
    else:
        post_sync(transport, url=GROQ)

    assert (RUN.seam_matched, RUN.seam_unmatched) == (0, 0)


# --------------------------------------------------------------------------
# The pool's permaslug (#449): what is hoisted, and what is said when nothing is
# --------------------------------------------------------------------------


HDR_1_PERMASLUG = "deepseek/deepseek-v4-flash-20260731"


def a_pool_edited(edit) -> httpx.Response:
    """``hdr-1``'s response with its pool passed through ``edit`` first."""
    wire = observed("hdr-1")
    body = json.loads(json.dumps(wire["response_body"]))
    edit(body["openrouter_metadata"]["endpoints"])
    return replay(wire, body=body)


def test_an_unhashable_permaslug_keeps_the_row_and_its_cost(rows, caplog):
    """
    A dict-valued ``model`` used to raise ``TypeError: unhashable type`` inside
    the row build, and the whole attempt — cost included — was lost and
    counted. Now the anomaly is carried in the data, as the docstring said.
    """
    def edit(pool):
        pool["available"][1]["model"] = {"id": "x"}

    asyncio.run(post_async(Transport(lambda r: a_pool_edited(edit))))

    assert len(rows) == 1
    assert rows[0].cost == 1.0705716e-05
    assert "model" not in rows[0].endpoints
    assert rows[0].endpoints["available"][1]["model"] == {"id": "x"}
    assert rows[0].endpoints["available"][0]["model"] == HDR_1_PERMASLUG
    assert LEDGER.failed == 0
    assert "1 of 23 entries carry no string permaslug" in caplog.text


def test_a_pool_whose_every_permaslug_is_null_hoists_nothing(rows, caplog):
    """
    Round 2's item 1: hoisting the ``null`` wrote ``{"model": null}`` beside the
    pool and lost null-versus-missing on every entry. Only a string is hoisted.
    """
    def edit(pool):
        for entry in pool["available"]:
            entry["model"] = None

    asyncio.run(post_async(Transport(lambda r: a_pool_edited(edit))))

    endpoints = rows[0].endpoints
    assert "model" not in endpoints
    assert endpoints["available"][0] == {"provider": "Baidu", "model": None, "selected": True}
    assert "23 of 23 entries carry no string permaslug" in caplog.text


def test_entries_that_agree_beside_one_without_a_permaslug_are_not_called_a_disagreement(
    rows, caplog,
):
    """
    Round 3's item 4: one entry lacking ``model`` beside 22 that agree used to
    warn *entries disagree on the permaslug* and then name a single slug.
    """
    def edit(pool):
        del pool["available"][3]["model"]

    asyncio.run(post_async(Transport(lambda r: a_pool_edited(edit))))

    assert "model" not in rows[0].endpoints
    assert "disagree" not in caplog.text
    assert "1 of 23 entries carry no string permaslug" in caplog.text


HDR_1_GENERATION = "gen-1788604000-UHBz8tVU4s9wAEjB90W3"
OWN_KEY = (
    "the pool carries its own 'model' key, which a reader cannot tell from a "
    "hoisted permaslug"
)
NOT_ENTRIES = "its available is not a list of entries"


def _set_available(value):
    def edit(pool):
        pool["available"] = value
    return edit


def _drop_available(pool):
    del pool["available"]


def _a_string_entry(pool):
    pool["available"].append("str-entry")


def _one_disagrees(pool):
    pool["available"][2]["model"] = "other/slug"


def _pool_warnings(caplog):
    return [
        r.getMessage() for r in caplog.records
        if r.levelname == "WARNING" and r.getMessage().startswith("OpenRouter pool for ")
    ]


def _pool_warning(row, *said):
    return (
        f"OpenRouter pool for deepseek/deepseek-v4-flash-0731, llm_attempt "
        f"{row.attempt_id} (generation {HDR_1_GENERATION}): {'; '.join(said)}; "
        "endpoints is stored as sent, nothing hoisted."
    )


@pytest.mark.parametrize(
    "edit, said",
    [
        (lambda pool: None, [OWN_KEY]),
        (_set_available([]), [OWN_KEY]),
        (_drop_available, [OWN_KEY]),
        (_set_available("nope"), [OWN_KEY, NOT_ENTRIES]),
        (_a_string_entry, [OWN_KEY, NOT_ENTRIES]),
        (
            _one_disagrees,
            [OWN_KEY, f"entries disagree on the permaslug ({HDR_1_PERMASLUG}, other/slug)"],
        ),
    ],
    ids=["entries-agree", "empty", "absent", "not-a-list", "non-dict-entry", "entries-disagree"],
)
def test_a_pool_that_carries_its_own_model_key_is_kept_and_named(rows, caplog, edit, said):
    """
    M05, and round 3's item 3. The pool's own ``model`` is kept as sent and
    nothing is hoisted over it — and since the hoisted sibling has that same
    name, a reader cannot tell the two apart, so the write says so, and names
    the row. Review round 1 (G2): the warning sat behind the early returns, so
    four of these shapes wrote the key silently; and what the entries say is
    appended (F5), which the own-key path used to drop.
    """
    def own_key(pool):
        pool["model"] = "the pool's own"
        edit(pool)

    asyncio.run(post_async(Transport(lambda r: a_pool_edited(own_key))))

    assert rows[0].endpoints["model"] == "the pool's own"
    assert _pool_warnings(caplog) == [_pool_warning(rows[0], *said)]


@pytest.mark.parametrize(
    "edit", [_set_available("nope"), _a_string_entry], ids=["not-a-list", "non-dict-entry"],
)
def test_an_available_that_is_not_a_list_of_entries_is_stored_as_sent_and_named(
    rows, caplog, edit,
):
    """
    Review round 1's sibling sweep of G2: ``pool_of``'s docstring said every
    shape it does not hoist is named by a warning, and these two returned
    before it.
    """
    asyncio.run(post_async(Transport(lambda r: a_pool_edited(edit))))

    assert "model" not in rows[0].endpoints
    assert _pool_warnings(caplog) == [_pool_warning(rows[0], NOT_ENTRIES)]


@pytest.mark.parametrize(
    "edit, kept",
    [(_set_available([]), {"available": []}), (_drop_available, {})],
    ids=["empty", "absent"],
)
def test_a_pool_with_no_entries_is_stored_as_sent_without_a_warning(rows, caplog, edit, kept):
    """No permaslug to hoist or to disagree about, so nothing is anomalous."""
    asyncio.run(post_async(Transport(lambda r: a_pool_edited(edit))))

    assert rows[0].endpoints == {"total": 30, **kept}
    assert _pool_warnings(caplog) == []


# --------------------------------------------------------------------------
# A gate that raises, and a request the client refuses (#449)
# --------------------------------------------------------------------------


def _raise_from_the_settings(monkeypatch):
    """
    Make the gate raise the way it really can: reading the registered ``DB_URL`` fails.

    Not ``is_enabled`` replaced (review round 1, G1). Every failure path that
    counts or describes the loss reads the same settings, so a fault injected
    one level up left those paths working and the test green while the count
    was lost for every real input.
    """
    def unreadable():
        raise RuntimeError("settings defect")

    monkeypatch.setattr(engine_module, "registered", lambda: SimpleNamespace(project="a-project", db_url=unreadable))


@pytest.mark.parametrize("client", ["async", "sync"])
def test_a_raising_gate_costs_an_unmatched_request_nothing(rows, monkeypatch, client):
    """
    Round 2's item 3: the gate was asked before ``capture()``, so a raising
    gate counted every request — Qdrant's included — as a lost attempt.
    Capture is asked first now, and an unmatched request has no row to lose.
    """
    monkeypatch.setattr(socket_patch, "_unmatched_gate_warned", False)
    _raise_from_the_settings(monkeypatch)
    transport = Transport(lambda r: httpx.Response(200, content=b"{}"))

    if client == "async":
        response = asyncio.run(post_async(transport, url=GROQ))
    else:
        response = post_sync(transport, url=GROQ)

    assert response.status_code == 200
    assert LEDGER.failed == 0
    assert (RUN.seam_matched, RUN.seam_unmatched) == (0, 0)


@pytest.mark.parametrize("client", ["async", "sync"])
def test_a_raising_gate_on_a_matched_request_is_counted_under_its_own_label(
    rows, monkeypatch, caplog, client,
):
    """
    The row is lost and counted, under ``gate`` rather than ``attempt``; the
    request is not. The warning names a placeholder target and withholds the
    message, since both are read from the settings that failed.
    """
    _raise_from_the_settings(monkeypatch)
    transport = Transport(ok)

    with caplog.at_level("WARNING", logger="ai_common.call_log.repos.ledger"):
        if client == "async":
            response = asyncio.run(post_async(transport))
        else:
            response = post_sync(transport)

    assert response.status_code == 200
    assert "x-openrouter-metadata" not in transport.seen[0].headers
    assert rows == []
    assert LEDGER.failures == {"RuntimeError": 1}
    assert [r.getMessage() for r in caplog.records if r.levelname == "WARNING"] == [
        "Call log write failed (gate) at <DB_URL unreadable> — RuntimeError: "
        "<message withheld: DB_URL unreadable, so it cannot be redacted>. "
        "Further failures of this kind are counted, not logged.",
    ]
    assert not [r for r in caplog.records if r.levelname == "ERROR"]


@pytest.mark.parametrize("client", ["async", "sync"])
def test_a_request_a_closed_client_refuses_is_no_attempt(rows, client):
    """
    Round 5's item 3: ``Cannot send a request, as the client has been closed``
    is raised before any transport. It was recorded as a matched no-response
    attempt, which inflates R-g's *no response* for a request OpenRouter never
    received. It passes through now, uncounted, and still raises.
    """
    transport = Transport(ok)

    async def run_async():
        client = httpx.AsyncClient(transport=transport.async_())
        await client.aclose()
        await client.post(COMPLETIONS, content=b"{}")

    def run_sync():
        client = httpx.Client(transport=transport.sync())
        client.close()
        client.post(COMPLETIONS, content=b"{}")

    with pytest.raises(RuntimeError, match="client has been closed"):
        asyncio.run(run_async()) if client == "async" else run_sync()

    assert rows == []
    assert transport.seen == []
    assert (RUN.seam_matched, RUN.seam_unmatched) == (0, 0)


def test_an_install_under_a_foreign_wrapper_still_wraps_once(rows):
    """
    Round 5's item 2: ``install()`` read the mark off the outermost function
    only, so a wrapper laid over ours — one that names what it wraps through
    ``__wrapped__`` without copying our attributes — made a second install
    wrap again, and every request wrote two rows. The install now follows the
    ``__wrapped__`` chain.
    """
    import functools

    def foreign_sync(original):
        @functools.wraps(original, updated=())
        def send(self, request, **kwargs):
            return original(self, request, **kwargs)
        return send

    def foreign_async(original):
        @functools.wraps(original, updated=())
        async def send(self, request, **kwargs):
            return await original(self, request, **kwargs)
        return send

    # The mark's spelling as a literal (review round 1, G3): `install()` relies
    # on it to hold against a second copy of the module. Asserted present
    # here, because the absence below holds for any spelling once `_MARK` is
    # renamed, and the rename survived the literal alone.
    assert hasattr(httpx.Client.send, "__call_log_socket_patch__")
    assert hasattr(httpx.AsyncClient.send, "__call_log_socket_patch__")

    # Both restored by `rows`' monkeypatch.
    httpx.Client.send = foreign_sync(httpx.Client.send)
    httpx.AsyncClient.send = foreign_async(httpx.AsyncClient.send)
    assert not hasattr(httpx.Client.send, "__call_log_socket_patch__")
    assert not hasattr(httpx.AsyncClient.send, "__call_log_socket_patch__")
    assert socket_patch.installed() is True

    socket_patch.install()
    post_sync(Transport(ok))
    asyncio.run(post_async(Transport(ok)))

    assert len(rows) == 2
    assert RUN.seam_matched == 2


@pytest.mark.parametrize("attempt", [32768, -32769])
def test_an_openrouter_attempt_past_smallint_costs_that_column_and_not_the_row(
    rows, caplog, attempt,
):
    """
    Round 4's item 2: ``openrouter_attempt`` is a ``SMALLINT``, and a value
    past it made the database refuse the whole row, cost included. The value
    is left out now — null, and warned about, because the provider did
    report it — and the row lands.
    """
    wire = observed("hdr-1")
    body = json.loads(json.dumps(wire["response_body"]))
    body["openrouter_metadata"]["attempt"] = attempt

    asyncio.run(post_async(Transport(lambda r: replay(wire, body=body))))

    assert rows[0].openrouter_attempt is None
    assert rows[0].cost == 1.0705716e-05
    # Review round 1 (F3): the warning is where the value survives, so it
    # names the row it was left off.
    assert (
        f"openrouter_metadata.attempt {attempt} is outside SMALLINT; the column is "
        f"left null on llm_attempt {rows[0].attempt_id} (generation {HDR_1_GENERATION})."
    ) in caplog.text


@pytest.mark.parametrize("attempt", [32767, -32768])
def test_an_openrouter_attempt_at_the_smallint_bounds_is_kept(rows, attempt):
    wire = observed("hdr-1")
    body = json.loads(json.dumps(wire["response_body"]))
    body["openrouter_metadata"]["attempt"] = attempt

    asyncio.run(post_async(Transport(lambda r: replay(wire, body=body))))

    assert rows[0].openrouter_attempt == attempt


def test_an_install_under_a_wrapper_that_hides_ours_wraps_again(rows):
    """
    One residual ``_carries_mark`` states, pinned so that it is a decision and
    not a gap: a wrapper with neither our mark nor ``__wrapped__`` hides the
    patch, a second install wraps again, and a request writes two rows. If
    this goes green-to-red, the install learned to see through such a wrapper,
    and the docstring's rejection should be revisited with it.
    """
    original = httpx.Client.send

    def opaque(self, request, **kwargs):
        return original(self, request, **kwargs)

    httpx.Client.send = opaque  # restored by `rows`' monkeypatch

    socket_patch.install()
    post_sync(Transport(ok))

    assert len(rows) == 2
    assert RUN.seam_matched == 2


def test_a_replacement_that_names_ours_and_never_calls_it_reads_as_installed(rows):
    """
    The other residual ``_carries_mark`` states, under *The walk reads presence
    in the chain, not presence on the call path* (#489), pinned so that it is a
    decision and not a gap: a replacement that names our wrapper through
    ``__wrapped__`` and never calls it reads as installed, the next install is
    skipped, and a matched request writes no row, with nothing counted to say
    so. If this goes green-to-red, the walk learned to tell the two apart, and
    the docstring's acceptance should be revisited with it.
    """
    import functools

    ours = httpx.Client.send
    post_sync(Transport(ok))
    assert len(rows) == 1  # the control: ours is on the call path until replaced
    rows.clear()

    @functools.wraps(ours, updated=())
    def replacement(self, request, **kwargs):
        return httpx.Response(202, request=request)

    httpx.Client.send = replacement  # restored by `rows`' monkeypatch
    assert socket_patch.installed() is True

    socket_patch.install()
    assert httpx.Client.send is replacement

    response = post_sync(Transport(ok))
    assert rows == []
    assert response.status_code == 202  # the replacement's own answer
    assert RUN.seam_matched == 1  # the control's; the lost request is not counted
    assert LEDGER.failed == 0


def test_a_raising_gate_on_unmatched_requests_is_warned_about_once(rows, monkeypatch, caplog):
    """No row lost, so no ``LEDGER`` count — but not silent: one warning per process."""
    monkeypatch.setattr(socket_patch, "_unmatched_gate_warned", False)
    _raise_from_the_settings(monkeypatch)
    transport = Transport(lambda r: httpx.Response(200, content=b"{}"))

    with caplog.at_level("WARNING", logger="ai_common.call_log.capture.socket_patch"):
        post_sync(transport, url=GROQ)
        post_sync(transport, url=GROQ)

    warned = [r for r in caplog.records if r.levelname == "WARNING"]
    assert [r.getMessage() for r in warned] == [
        "Call log gate raised on a request the socket does not capture "
        "(RuntimeError; its message is not logged, since a settings error can "
        "quote a secret); it passes through uncounted, and further ones are "
        "logged at debug.",
    ]
    assert LEDGER.failed == 0


def test_two_threads_racing_for_the_first_gate_failure_warn_once(rows, monkeypatch, caplog):
    """
    #489: the flag was read and then set with no lock, so two sync clients on
    two threads could both read it unset and both warn. The race is forced,
    not hoped for: the first thread is held inside its read of the flag until
    the second has *arrived*, which means one of two things. Either the second
    found the lock held, or, where no lock excludes it, it has read the flag
    unset too. On its way out of the lock the first then waits for the second
    to finish, so a lock that covered the read and not the set would leave the
    second an unset flag every time, and not only when the scheduler allowed
    it. No sleep decides anything; the timeouts only end a hung run.
    """
    import threading

    reading = threading.Event()
    arrived = threading.Event()
    real_lock = socket_patch._unmatched_gate_lock

    class HeldUnset:
        """The flag, unset, whose first reader waits for the second thread."""

        def __bool__(self):
            if reading.is_set():
                arrived.set()
            else:
                reading.set()
                arrived.wait(10)
            return False

    class ReportsContention:
        """The module's own lock, saying when a thread finds it held, and
        letting the second thread finish before the first goes on."""

        def __enter__(self):
            if not real_lock.acquire(blocking=False):
                arrived.set()
                real_lock.acquire()

        def __exit__(self, *exc_info):
            real_lock.release()
            if threading.current_thread() is first:
                second.join(10)

    monkeypatch.setattr(socket_patch, "_unmatched_gate_warned", HeldUnset())
    monkeypatch.setattr(socket_patch, "_unmatched_gate_lock", ReportsContention())
    _raise_from_the_settings(monkeypatch)
    transport = Transport(lambda r: httpx.Response(200, content=b"{}"))

    first, second = (
        threading.Thread(target=post_sync, args=(transport,), kwargs={"url": GROQ},
                         name=name, daemon=True)
        for name in ("first", "second")
    )
    with caplog.at_level("DEBUG", logger="ai_common.call_log.capture.socket_patch"):
        first.start()
        assert reading.wait(10)
        second.start()
        first.join(20)
        second.join(20)

    assert arrived.is_set()
    said = [r for r in caplog.records if r.name == "ai_common.call_log.capture.socket_patch"]
    assert sorted((r.threadName, r.levelname) for r in said) == [
        ("first", "WARNING"), ("second", "DEBUG"),
    ]
    assert len(transport.seen) == 2
    assert LEDGER.failed == 0


def test_neither_gate_failure_line_is_logged_under_the_lock(rows, monkeypatch, caplog):
    """
    #489: the lock is not reentrant, so a logging handler that itself sent
    through ``httpx`` while it was held would wait on its own thread for good.
    """
    import logging

    under_lock = []

    class AsksTheLock(logging.Handler):
        def emit(self, record):
            under_lock.append((record.levelname, socket_patch._unmatched_gate_lock.locked()))

    monkeypatch.setattr(socket_patch, "_unmatched_gate_warned", False)
    monkeypatch.setattr(
        logging.getLogger("ai_common.call_log.capture.socket_patch"), "handlers", [AsksTheLock()],
    )
    _raise_from_the_settings(monkeypatch)
    transport = Transport(lambda r: httpx.Response(200, content=b"{}"))

    with caplog.at_level("DEBUG", logger="ai_common.call_log.capture.socket_patch"):
        post_sync(transport, url=GROQ)
        post_sync(transport, url=GROQ)

    assert under_lock == [("WARNING", False), ("DEBUG", False)]


# A value a settings error quotes back. Never a real secret: the point is that
# it must appear in the fault and in no log record.
QUOTED_SECRET = "sk-secret-probe-449"


@pytest.fixture
def settings_quoting_a_secret(rows, monkeypatch):
    """
    The real settings fault, not a stand-in (#488's review round 2, G4): an
    application's settings that refuse an undeclared key, as pydantic does, with
    the key's value in the message.
    """
    from pydantic import BaseModel, ConfigDict

    class Settings(BaseModel):
        model_config = ConfigDict(extra="forbid")

    def settings():
        return Settings(UNDECLARED_PROBE_KEY=QUOTED_SECRET)

    # The fault must really quote the value, or the absence asserted below
    # would hold for any logging at all.
    with pytest.raises(Exception, match=QUOTED_SECRET):
        settings()
    monkeypatch.setattr(engine_module, "registered", lambda: SimpleNamespace(project="a-project", db_url=settings))


@pytest.mark.parametrize("client", ["async", "sync"])
@pytest.mark.parametrize("url", [GROQ, COMPLETIONS], ids=["unmatched", "matched"])
def test_a_secret_a_settings_fault_quotes_reaches_no_log_record(
    settings_quoting_a_secret, monkeypatch, caplog, client, url,
):
    """
    #488's review round 2, G4: the unmatched gate's warning logged the
    exception's text, so an undeclared ``.env`` key's value reached a WARNING.
    Two requests each, so the once-per-process warning and the debug lines
    after it are both read, at every level.
    """
    monkeypatch.setattr(socket_patch, "_unmatched_gate_warned", False)
    transport = Transport(ok if url == COMPLETIONS else lambda r: httpx.Response(200, content=b"{}"))

    with caplog.at_level("DEBUG"):
        for _ in range(2):
            if client == "async":
                asyncio.run(post_async(transport, url=url))
            else:
                post_sync(transport, url=url)

    assert [r for r in caplog.records if r.levelname == "WARNING"]
    assert QUOTED_SECRET not in caplog.text
    assert not [r for r in caplog.records if QUOTED_SECRET in r.getMessage()]


# The counting failure's own message. Raised through a name, never written in
# the `raise` line: `format_tb` prints source lines, and the frames are logged.
LEDGER_FAULT_MESSAGE = "ledger-fault-probe-449"


def test_a_count_that_fails_logs_types_and_frames_and_no_message(
    settings_quoting_a_secret, monkeypatch, caplog,
):
    """
    #488's review round 2, sweep of C6: the counting fallback was a
    ``logger.exception``, and it runs inside the gate's handler, so the
    traceback carried the settings error as chained context, quoted value
    included. It logs both exceptions' types and the failing frames now.
    """
    from ai_common.call_log.repos import ledger as ledger_module

    def a_broken_count(self, exc, **kwargs):
        raise OSError(LEDGER_FAULT_MESSAGE)

    monkeypatch.setattr(ledger_module.WriteLedger, "record_failed", a_broken_count)

    with caplog.at_level("DEBUG"):
        response = post_sync(Transport(ok))

    assert response.status_code == 200
    errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert len(errors) == 1
    first, _, frames = errors[0].partition("\n")
    assert first == (
        "Call log: an attempt was lost (ValidationError) and could not be counted "
        "(OSError), at:"
    )
    assert "in a_broken_count" in frames
    assert QUOTED_SECRET not in caplog.text
    assert LEDGER_FAULT_MESSAGE not in caplog.text
    assert not [r for r in caplog.records if r.exc_info]


@pytest.mark.parametrize("client", ["async", "sync"])
def test_a_client_whose_is_closed_raises_is_served_and_recorded(rows, caplog, client):
    """
    #488's review round 3, A2: ``is_closed`` was read before ``_begin``'s
    net, so a client whose property raises got the exception from this patch,
    where the unpatched ``send`` (which reads its own state, not the property)
    served it. Measured before the fix: ``AttributeError`` into the caller, 0
    rows. The request takes the normal path now and is written.
    """
    class Opaque:
        @property
        def is_closed(self):
            raise AttributeError("is_closed")

    class OpaqueAsync(Opaque, httpx.AsyncClient):
        pass

    class OpaqueSync(Opaque, httpx.Client):
        pass

    transport = Transport(ok)

    async def run_async():
        async with OpaqueAsync(transport=transport.async_()) as opaque:
            return await opaque.post(COMPLETIONS, content=b"{}")

    def run_sync():
        with OpaqueSync(transport=transport.sync()) as opaque:
            return opaque.post(COMPLETIONS, content=b"{}")

    with caplog.at_level("DEBUG", logger="ai_common.call_log.capture.socket_patch"):
        response = asyncio.run(run_async()) if client == "async" else run_sync()

    assert response.status_code == 200
    assert len(rows) == 1
    assert rows[0].http_status == 200
    assert "Call log: is_closed raised (AttributeError); the request takes the normal path." in [
        r.getMessage() for r in caplog.records
    ]

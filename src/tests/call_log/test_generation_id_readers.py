"""
The three generation-id readers read an id with no content as absent (#469).

``generation_id_of_body`` writes ``llm_attempt.generation_id``,
``generation_id_from_headers`` writes ``llm_attempt.generation_id_header``, and
``generation_id_of`` writes ``llm_call.generation_id`` and ``CallRecord``. Each
returns a ``str`` with content or ``None``: an id that is missing, not a
string, empty or whitespace-only reports nothing, and *null means the provider
did not report it*. An id with content is returned byte-for-byte, surrounding
whitespace included — ``strip`` decides *whether* an id is blank, never *what*
is stored.

**The three readers are one table of cases**, each reader reached through a
shim that puts the id where that reader looks for it: a body's ``id``, an
``x-generation-id`` header, a message's ``response_metadata['id']``. Expected
values are literals; nothing here calls a reader, ``as_generation_id`` or the
sweep's ``_askable`` to build one.

**The shared ``_str`` is out of scope** and is pinned unchanged: the body's
``provider``, ``model``, ``system_fingerprint``, ``finish_reason`` and
``native_finish_reason`` still read ``""`` as ``""``.
"""
from types import SimpleNamespace

import pytest

from ai_common.call_log.capture import response

REAL_ID = "gen-1787636121-eAEcEp3BID10rZPfqZgv"
PADDED_ID = " gen-1787636121-eAEcEp3BID10rZPfqZgv "

READERS = {
    "body": lambda value: response.generation_id_of_body({"id": value}),
    "header": lambda value: response.generation_id_from_headers({"x-generation-id": value}),
    "message": lambda value: response.generation_id_of(
        SimpleNamespace(content="{}", response_metadata={"id": value})
    ),
}

ABSENT = [
    pytest.param("", id="empty"),
    pytest.param("   ", id="spaces"),
    pytest.param("\t\n", id="tab-newline"),
    pytest.param(123, id="int"),
    pytest.param(None, id="none"),
    pytest.param(["gen-x"], id="list"),
]


@pytest.mark.parametrize("reader", READERS)
@pytest.mark.parametrize("value", ABSENT)
def test_an_id_with_no_content_reads_as_absent(reader, value):
    assert READERS[reader](value) is None


@pytest.mark.parametrize("reader", READERS)
def test_a_real_id_is_returned_unchanged(reader):
    assert READERS[reader](REAL_ID) == "gen-1787636121-eAEcEp3BID10rZPfqZgv"


@pytest.mark.parametrize("reader", READERS)
def test_an_id_with_surrounding_whitespace_is_not_trimmed(reader):
    assert READERS[reader](PADDED_ID) == " gen-1787636121-eAEcEp3BID10rZPfqZgv "


@pytest.mark.parametrize(
    "field, read",
    [
        ("provider", response.provider_of_body),
        ("model", response.model_of_body),
        ("system_fingerprint", response.system_fingerprint_of_body),
    ],
)
def test_the_other_top_level_body_strings_still_read_empty_as_empty(field, read):
    assert read({field: ""}) == ""


@pytest.mark.parametrize(
    "field, read",
    [
        ("finish_reason", response.finish_reason_of_body),
        ("native_finish_reason", response.native_finish_reason_of_body),
    ],
)
def test_the_choice_strings_still_read_empty_as_empty(field, read):
    assert read({"choices": [{field: ""}]}) == ""

"""
Unit tests for :mod:`ai_common.call_log.error_types`: what a stored ``error_type`` says.

**Every expected value is a literal**, the names included: they are the strings
the column holds, and a name built by :func:`~ai_common.call_log.error_types.qualified_name`
would agree with the reader whatever both of them said.

The last tests are about the installed packages and not about the function.
The reader compares strings, so a client that renames a timeout class, or an
integration that starts wrapping one, would turn every such row into *anything
else* with nothing raised (#383 is that failure, one layer up). CI runs this
suite on every pull request (#530), so a lock that does either is red there.
"""
import ast
import importlib
import importlib.util
import re
from pathlib import Path

import pytest

from ai_common.call_log.error_types import FailureKind, failure_kind

TIMEOUTS = [
    "builtins.TimeoutError",
    "httpx.TimeoutException",
    "httpx.ConnectTimeout",
    "httpx.ReadTimeout",
    "httpx.WriteTimeout",
    "httpx.PoolTimeout",
    "httpx2.TimeoutException",
    "httpx2.ConnectTimeout",
    "httpx2.ReadTimeout",
    "httpx2.WriteTimeout",
    "httpx2.PoolTimeout",
    "openai.APITimeoutError",
    "anthropic.APITimeoutError",
    "groq.APITimeoutError",
    "langchain_openai.chat_models.base.OpenAITimeoutError",
    "langchain_anthropic.chat_models.AnthropicTimeoutError",
    "langchain_google_genai.chat_models.GoogleTimeoutError",
    "langchain_core.exceptions.ModelTimeoutError",
    "langchain_openai.chat_models._client_utils.StreamChunkTimeoutError",
    "langchain_anthropic._stream_timeout.StreamChunkTimeoutError",
    "google.genai._interactions_continuation.ContinuationTimeoutError",
    "google.genai._interactions_errors.APITimeoutError",
    "google.genai._interactions.APITimeoutError",
]

# The one class with two names: `google.genai._interactions` rewrites its
# `__module__` when it is imported, and this is the name from before that.
BEFORE_THE_RENAME = "google.genai._interactions_errors.APITimeoutError"

# Timeouts by name that are not this side giving up: the server answered, with
# a 408, a 504 or an error code, and what it said was that something at its end
# had timed out.
SERVER_REPORTED = [
    "openrouter.errors.requesttimeoutresponse_error.RequestTimeoutResponseError",
    "openrouter.errors.gatewaytimeoutresponse_error.GatewayTimeoutResponseError",
    "openrouter.errors.edgenetworktimeoutresponse_error.EdgeNetworkTimeoutResponseError",
    "anthropic.RequestTimeoutError",
    "anthropic.GatewayTimeoutError",
    "anthropic.types.beta_request_body_timeout_error.BetaRequestBodyTimeoutError",
    "anthropic.types.organization.external_key_validation_timed_out_error"
    ".ExternalKeyValidationTimedOutError",
]

# What `ai_common.get_llm` can build, the client under each, and the two HTTP
# libraries under those.
CLIENTS = [
    "httpx", "httpx2",
    "openai", "anthropic", "groq", "openrouter", "ollama", "google.genai",
    "langchain_core",
    "langchain_openai", "langchain_anthropic", "langchain_groq",
    "langchain_openrouter", "langchain_ollama", "langchain_google_genai",
    "ai_common",
]


@pytest.mark.parametrize("error_type", TIMEOUTS)
def test_a_library_timeout_is_a_timeout(error_type):
    assert failure_kind(error_type) is FailureKind.TIMEOUT


def test_a_cancellation_is_its_own_kind_and_not_a_timeout():
    """
    What an outer deadline arrives as, and also what a Ctrl-C'd task or a
    cancelled sibling arrives as. Which it was is not in the name, so the
    reader is told *cancellation* and decides with the row's deadline columns.
    """
    assert failure_kind("asyncio.exceptions.CancelledError") is FailureKind.CANCELLATION


@pytest.mark.parametrize(
    "error_type",
    [
        "httpx.RemoteProtocolError",
        "httpx.ConnectError",
        "builtins.ConnectionError",
        "ai_common.call_log.call.LlmResponseError",
        *SERVER_REPORTED,
        # A timeout of a library the set does not name. A full name is looked
        # up in full and never by its last word, so this is the trade: unknown
        # until it is added, rather than guessed at.
        "requests.exceptions.ReadTimeout",
    ],
)
def test_any_other_name_is_neither(error_type):
    assert failure_kind(error_type) is FailureKind.OTHER


def test_no_name_is_no_failure_and_not_a_kind_of_one():
    """
    Null is what a call that ended ``OK`` holds, and an attempt that got a
    response. Counted as ``OTHER``, every success would be a failure.
    """
    assert failure_kind(None) is None


@pytest.mark.parametrize(
    ("bare", "kind"),
    [
        ("ReadTimeout", FailureKind.TIMEOUT),
        ("APITimeoutError", FailureKind.TIMEOUT),
        ("TimeoutError", FailureKind.TIMEOUT),
        ("CancelledError", FailureKind.CANCELLATION),
        ("RemoteProtocolError", FailureKind.OTHER),
        ("LlmResponseError", FailureKind.OTHER),
    ],
)
def test_a_bare_name_from_before_383_is_read_by_its_class_name(bare, kind):
    """
    ``llm_call`` rows written before #383 hold ``__name__`` alone. Which httpx a
    ``ReadTimeout`` came from is lost; that it is a timeout is not.
    """
    assert failure_kind(bare) is kind


@pytest.mark.parametrize(
    "error_type",
    [
        *(name for name in TIMEOUTS if name != BEFORE_THE_RENAME),
        *SERVER_REPORTED,
        "asyncio.exceptions.CancelledError",
    ],
)
def test_each_name_is_the_name_of_an_installed_class(error_type):
    """A renamed or moved class leaves a string here that no row will ever hold."""
    module, _, name = error_type.rpartition(".")

    cls = getattr(importlib.import_module(module), name)

    assert issubclass(cls, BaseException)
    assert (cls.__module__, cls.__qualname__) == (module, name)


def test_the_two_names_of_googles_own_timeout_are_one_class():
    """
    Which name it carries depends on what the process has imported, so the test
    above can hold only one of them. This holds the other to where the class
    is defined.
    """
    before = importlib.import_module("google.genai._interactions_errors")
    after = importlib.import_module("google.genai._interactions")

    assert before.APITimeoutError is after.APITimeoutError


# `timeout`, `time_out`, `timedout`, `timed_out`, in any case.
_SAYS_TIMEOUT = re.compile(r"time(d_?|_)?out", re.IGNORECASE)


def _classes_that_say_timeout(package):
    """
    Every exception class in a package's source whose own name, or the name of a
    class it is declared under, says timeout. Read from the source because these
    clients load most of their modules on first use: a walk over the classes
    already loaded answers according to what other tests imported.
    """
    root = Path(importlib.util.find_spec(package).origin).parent
    sources = [
        path for path in root.rglob("*.py") if "tests" not in path.relative_to(root).parts
    ]
    assert sources, f"no source found for {package}"
    for path in sources:
        text = path.read_text(encoding="utf-8")
        if not _SAYS_TIMEOUT.search(text):
            continue
        module = ".".join([package, *path.relative_to(root).with_suffix("").parts])
        for node in ast.walk(ast.parse(text)):
            if not isinstance(node, ast.ClassDef):
                continue
            if not _SAYS_TIMEOUT.search(" ".join([node.name, *map(ast.unparse, node.bases)])):
                continue
            cls = getattr(importlib.import_module(module.removesuffix(".__init__")), node.name)
            if issubclass(cls, BaseException):
                yield cls


def test_every_client_ai_common_builds_from_is_searched():
    """
    A provider added to ``get_llm`` brings an integration ``CLIENTS`` does not
    name, and the search below would then pass without having looked at it.
    """
    source = Path(importlib.util.find_spec("ai_common.llm").origin).read_text(encoding="utf-8")
    imported = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            imported |= {alias.name.partition(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            imported.add(node.module.partition(".")[0])

    assert "langchain_openrouter" in imported
    assert imported - set(CLIENTS) == {"typing", "pydantic"}


def _with_subclasses(cls):
    yield cls
    for subclass in cls.__subclasses__():
        yield from _with_subclasses(subclass)


def test_every_timeout_class_of_a_client_is_listed():
    """
    The other direction, and the one that has already happened: langchain-openai
    re-raises ``openai.APITimeoutError`` as a subclass of its own, so the SDK's
    name is not the one a ``ChatOpenAI`` call stores.

    A new class goes red here until someone puts it in one of the two lists:
    a timeout, or a server's report of one.

    **Two searches, because each misses what the other finds.** The source is
    searched for a class that says timeout in its name or in a base's, which
    finds one under no known base (``google.genai``'s ``APITimeoutError`` is
    one) and one in a module nothing has imported. The loaded classes are then
    walked down from every timeout found, which finds a subclass that says so in
    neither place. What passes both is a class that never says timeout and is
    either under no timeout or not loaded.

    **The packages are** ``CLIENTS`` **and not their own dependencies.** A
    timeout of ``httpcore`` reaches a caller as httpx's, and
    ``google.auth.exceptions.TimeoutError`` is raised only by its asyncio
    transport, which needs ``aiohttp``, which is not installed.
    """
    # First, so that its rename has happened whatever ran before this.
    importlib.import_module("google.genai._interactions")

    declared = {cls for package in CLIENTS for cls in _classes_that_say_timeout(package)}
    prefixes = tuple(f"{package}." for package in CLIENTS)
    # Clients only, so that neither a fake in another test module nor an
    # unrelated library another test imported can change the answer.
    found = {
        f"{cls.__module__}.{cls.__qualname__}"
        for root in declared | {TimeoutError}
        for cls in _with_subclasses(root)
        if f"{cls.__module__}.".startswith(prefixes)
    }

    assert found == {*TIMEOUTS, *SERVER_REPORTED} - {"builtins.TimeoutError", BEFORE_THE_RENAME}

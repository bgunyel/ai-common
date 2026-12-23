"""
``quiet_httpx`` (#466): ``httpx`` at WARNING or above for the block, and back
after it. That the exit sweep uses it is tested in ``test_call_log_run.py``.
"""
import io
import logging

import pytest

from ai_common.call_log.quiet import quiet_httpx


@pytest.fixture
def httpx_logger():
    """The `httpx` logger, its level put back whatever a test left it at."""
    logger = logging.getLogger("httpx")
    level = logger.level
    yield logger
    logger.setLevel(level)


@pytest.fixture
def captured():
    """A console handler on a stream the test reads, at the level applications run at."""
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    stream = io.StringIO()
    root.handlers[:] = [logging.StreamHandler(stream)]
    root.setLevel(logging.INFO)
    yield stream
    root.handlers[:] = handlers
    root.setLevel(level)


@pytest.mark.parametrize("before", [0, 20])
def test_the_httpx_level_is_warning_inside_and_the_earlier_one_after(httpx_logger, before):
    """
    NOTSET (0) is the level `httpx` has when nobody configured it, and the one
    the exit sweep meets; INFO (20) is a level somebody set. Either comes back.
    """
    httpx_logger.setLevel(before)

    with quiet_httpx():
        assert httpx_logger.level == 30

    assert httpx_logger.level == before


def test_the_earlier_level_comes_back_when_the_block_raises(httpx_logger):
    httpx_logger.setLevel(0)

    with pytest.raises(RuntimeError, match="the sweep raised"):
        with quiet_httpx():
            raise RuntimeError("the sweep raised")

    assert httpx_logger.level == 0


def test_a_level_above_warning_is_not_lowered(httpx_logger):
    """Raising is the whole job: an `httpx` someone set to ERROR stays at ERROR."""
    httpx_logger.setLevel(40)

    with quiet_httpx():
        assert httpx_logger.level == 40

    assert httpx_logger.level == 40


def test_inside_a_request_line_is_dropped_and_a_warning_is_not(httpx_logger, captured):
    httpx_logger.setLevel(0)

    with quiet_httpx():
        httpx_logger.info('HTTP Request: GET https://openrouter.ai/x "HTTP/1.1 404 Not Found"')
        httpx_logger.warning("an httpx warning still comes through")

    assert "HTTP Request:" not in captured.getvalue()
    assert "an httpx warning still comes through" in captured.getvalue()


def test_outside_a_request_line_is_emitted_as_before(httpx_logger, captured):
    """The scope: only what runs inside is quieted; the line after is not."""
    httpx_logger.setLevel(0)

    with quiet_httpx():
        pass
    httpx_logger.info('HTTP Request: GET https://example.test/ "HTTP/1.1 200 OK"')

    assert 'HTTP Request: GET https://example.test/ "HTTP/1.1 200 OK"' in captured.getvalue()

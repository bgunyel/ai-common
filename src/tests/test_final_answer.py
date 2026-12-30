"""Which blocks of a message `final_answer_text()` reads, apart from a response."""
import pytest
from langchain_core.messages import AIMessage

from ai_common.components._final_answer import final_answer_text

# What a stream gives first for a commentary message that opens with a refusal:
# the phase marker, then the refusal.
_MARKER = {'type': 'text', 'text': '', 'phase': 'commentary'}
_REFUSAL = {'type': 'refusal', 'refusal': 'no'}


def test_without_a_phase_the_text_is_that_of_the_message():
    message = AIMessage(content=[
        'a plain string, ',
        {'type': 'text', 'text': 'a text block'},
        {'type': 'text', 'annotations': []},
        {'type': 'another_type', 'text': 'the text of another block'},
    ])

    assert final_answer_text(message, 'a-model') == message.text == 'a plain string, a text block'


# A block's `id` is the one its server sent, and a server that is not OpenAI's may
# send none.
def test_blocks_without_an_id_do_not_share_a_phase():
    message = AIMessage(content=[
        {'type': 'text', 'text': 'commentary', 'phase': 'commentary', 'id': None},
        {'type': 'text', 'text': 'answer', 'id': None},
    ])

    assert final_answer_text(message, 'a-model') == 'answer'


def test_a_marker_gives_no_phase_to_a_block_without_an_id():
    message = AIMessage(content=[_MARKER, _REFUSAL, {'type': 'text', 'text': 'answer'}])

    assert final_answer_text(message, 'a-model') == 'answer'


def test_a_plain_string_after_a_marker_is_read():
    message = AIMessage(content=[_MARKER, _REFUSAL, 'answer'])

    assert final_answer_text(message, 'a-model') == 'answer'


# A new marker does not take over the refusals of the one before it.
def test_only_the_refusals_after_the_last_marker_count():
    message = AIMessage(content=[
        _MARKER, _REFUSAL, _MARKER, {'type': 'text', 'text': 'answer', 'id': 'msg_1'},
    ])

    assert final_answer_text(message, 'a-model') == 'answer'


# A server may send the same `id` for two items.
def test_a_marker_gives_no_phase_across_a_block_that_is_not_text():
    message = AIMessage(content=[
        _MARKER,
        _REFUSAL,
        {'type': 'reasoning', 'id': 'msg_1', 'summary': []},
        {'type': 'text', 'text': 'answer', 'id': 'msg_1'},
    ])

    assert final_answer_text(message, 'a-model') == 'answer'


def test_the_phase_of_a_block_comes_before_that_of_a_marker():
    message = AIMessage(content=[
        _MARKER,
        _REFUSAL,
        {'type': 'text', 'text': 'first, ', 'phase': 'final_answer', 'id': 'msg_1'},
        {'type': 'text', 'text': 'second', 'id': 'msg_1'},
    ])

    assert final_answer_text(message, 'a-model') == 'first, second'


# In each of the next three, a block lacks one thing that makes a phase marker.
def test_an_empty_text_with_an_id_is_not_a_marker():
    message = AIMessage(content=[{**_MARKER, 'id': 'msg_1'}])

    with pytest.raises(ValueError, match='a-model has no final answer'):
        final_answer_text(message, 'a-model')


def test_a_text_that_is_not_empty_is_not_a_marker():
    message = AIMessage(content=[
        {'type': 'text', 'text': 'commentary', 'phase': 'commentary'},
        _REFUSAL,
        {'type': 'text', 'text': 'answer', 'id': 'msg_1'},
    ])

    assert final_answer_text(message, 'a-model') == 'answer'


def test_an_empty_text_without_a_phase_is_not_a_marker():
    message = AIMessage(content=[
        {'type': 'text', 'text': 'commentary', 'phase': 'commentary', 'id': 'msg_1'},
        {'type': 'text', 'text': ''},
    ])

    assert final_answer_text(message, 'a-model') == ''


def test_a_block_with_a_phase_keeps_it_when_another_has_the_same_id():
    message = AIMessage(content=[
        {'type': 'text', 'text': 'commentary', 'phase': 'commentary', 'id': 'msg_1'},
        {'type': 'text', 'text': 'answer', 'phase': 'final_answer', 'id': 'msg_1'},
    ])

    assert final_answer_text(message, 'a-model') == 'answer'

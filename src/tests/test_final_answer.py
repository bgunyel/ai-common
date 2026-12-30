"""Which blocks of a message `final_answer_text()` reads, apart from a response."""
from langchain_core.messages import AIMessage

from ai_common.components._final_answer import final_answer_text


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
    message = AIMessage(content=[
        {'type': 'text', 'text': '', 'phase': 'commentary'},
        {'type': 'refusal', 'refusal': 'no'},
        {'type': 'text', 'text': 'answer'},
    ])

    assert final_answer_text(message, 'a-model') == 'answer'


def test_a_block_with_a_phase_keeps_it_when_another_has_the_same_id():
    message = AIMessage(content=[
        {'type': 'text', 'text': 'commentary', 'phase': 'commentary', 'id': 'msg_1'},
        {'type': 'text', 'text': 'answer', 'phase': 'final_answer', 'id': 'msg_1'},
    ])

    assert final_answer_text(message, 'a-model') == 'answer'

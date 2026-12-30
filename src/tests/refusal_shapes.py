"""The responses of https://github.com/bgunyel/ai-common/issues/96, and what each must give.

Each must give the same whether it is streamed or not. The row numbers are the
issue's, as are its `C`, `F` and `N`: a message with the `phase` `commentary`,
with `final_answer`, and without one.
"""
import pytest

_TEXT, _REFUSAL, _REASONING = 'text', 'refusal', 'reasoning'

# What a response must give: the text of its `F` or `N` message, the "no final
# answer" error, or no text at all.
ANSWER, NO_FINAL_ANSWER, EMPTY = 'answer', 'no final answer', 'empty'


def _c(*parts):
    """A commentary message with these parts."""
    return 'commentary', parts


def _f(*parts):
    """A final-answer message."""
    return 'final_answer', parts


def _n(*parts):
    """A message without a `phase`."""
    return None, parts


def _row(number, result, *items):
    return pytest.param(items, result, id=f'row {number}')


ROWS = [
    _row(1, ANSWER, _c(_REFUSAL, _TEXT), _f(_TEXT)),
    _row(2, NO_FINAL_ANSWER, _c(_TEXT), _f(_REFUSAL)),
    _row(3, EMPTY, _c(_REFUSAL)),
    _row(4, ANSWER, _c(_REFUSAL), _f(_TEXT)),
    _row(5, ANSWER, _c(_TEXT, _REFUSAL), _f(_TEXT)),
    _row(6, ANSWER, _c(_TEXT, _REFUSAL, _TEXT), _f(_TEXT)),
    _row(7, EMPTY, _f(_REFUSAL)),
    _row(8, ANSWER, _f(_REFUSAL, _TEXT)),
    _row(9, EMPTY, _n(_REFUSAL)),
    _row(10, NO_FINAL_ANSWER, _c(_REFUSAL, _TEXT)),
    _row(11, ANSWER, _c(), _f(_TEXT)),
    _row(12, EMPTY, _c()),
    _row(13, ANSWER, _c(_TEXT), _n(_TEXT)),
    _row(14, ANSWER, _c(), _n(_TEXT)),
    _row(15, ANSWER, _c(_REFUSAL), _REASONING, _n(_TEXT)),
    _row(16, ANSWER, _c(_REFUSAL, _TEXT), _n(_TEXT)),
    _row(17, ANSWER, _c(_REFUSAL, _REFUSAL, _TEXT), _f(_TEXT)),
    _row(18, ANSWER, _c(_REFUSAL, _TEXT, _TEXT), _f(_TEXT)),
]


def response_output(items, answer, commentary):
    """The `output` of a response that holds `items`, a row's.

    The text of a commentary message is `commentary`, and that of any other is
    `answer`.
    """
    built = []
    for number, item in enumerate(items, start=1):
        if item == _REASONING:
            built.append({
                'type': 'reasoning',
                'id': f'rs_{number}',
                'summary': [{'type': 'summary_text', 'text': 'Thinking.'}],
            })
            continue
        phase, parts = item
        text = commentary if phase == 'commentary' else answer
        message = {
            'type': 'message',
            'id': f'msg_{number}',
            'role': 'assistant',
            'status': 'completed',
            'content': [
                {'type': 'output_text', 'text': text, 'annotations': []} if part == _TEXT
                else {'type': 'refusal', 'refusal': 'I cannot help with that.'}
                for part in parts
            ],
        }
        built.append(message if phase is None else {**message, 'phase': phase})
    return built

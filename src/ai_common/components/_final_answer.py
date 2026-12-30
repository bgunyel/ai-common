from langchain_core.messages import AIMessage


def _is_text(block: str | dict) -> bool:
    """Whether `AIMessage.text` reads the block."""
    return isinstance(block, str) or (
        block.get('type') == 'text' and isinstance(block.get('text'), str)
    )


def _is_phase_marker(block: str | dict) -> bool:
    """Whether it is the empty block that a stream puts first in a message, for the `phase`."""
    return (
        _is_text(block) and not isinstance(block, str)
        and block['text'] == '' and 'phase' in block and not block.get('id')
    )


def _phases_across_refusals(content: list) -> dict[str, str]:
    """
    The `phase` of each marker that only refusals, at least one, separate from a text.

    Keyed by the `id` of that text. A refusal keeps the text after it from merging
    into the marker, so the text has the `id` and the marker the `phase`.
    """
    phases = {}
    marker, refused = None, False
    for block in content:
        if _is_phase_marker(block):
            marker, refused = block, False
        elif marker and not isinstance(block, str) and block.get('type') == 'refusal':
            refused = True
        else:
            # `refused` is only true after a marker.
            if (refused and _is_text(block) and not isinstance(block, str)
                    and block.get('id')):
                phases[block['id']] = marker['phase']
            marker, refused = None, False
    return phases


def final_answer_text(message: AIMessage, model_name: str) -> str:
    """
    The text of the model's final answer, without what it said before it.

    An OpenAI response can hold several messages, each with an optional `phase`,
    which LangChain keeps on the message's text blocks and `AIMessage.text`
    ignores. The text blocks whose `phase` is missing or `final_answer` are
    joined, and every other `phase` is skipped, one added later among them: the
    rule that the `openai` SDK uses for structured output. `langchain-openai`
    keeps the `phase` from 1.1.12 on; with an older release every block is read.

    A streamed response gives a message's `phase` on the first of its blocks
    only, so a block without one takes the `phase` of a block with the same `id`.
    That first block is a phase marker, with an empty text and no `id`, which text
    merges into and a refusal does not. A marker is not text. It gives its
    `phase` to the next text block only when that block has an `id` and no
    `phase`, and only refusals, at least one, stand between the two.

    Known limit: in a streamed response, take a message with a skipped `phase`,
    such as `commentary`, and without text, then a later message with text and
    without a `phase`. When only refusals, at least one, stand between the
    first's marker and that text, the two look like one message, and the second's
    text is skipped too. The refusals can be from the first message, the second,
    or messages between them that have no text and no `phase`.

    A message without text gives an empty string.

    Raises:
        ValueError: The message has text, and none of it is a final answer.
    """
    if isinstance(message.content, str):
        return message.content

    # The blocks that `AIMessage.text` reads, the phase markers aside.
    text_blocks = [
        block for block in message.content
        if _is_text(block) and not _is_phase_marker(block)
    ]
    # By the `id` of the message that a block is part of. A block's own `phase`
    # comes before a marker's.
    phases = _phases_across_refusals(message.content) | {
        block['id']: block['phase']
        for block in text_blocks
        if not isinstance(block, str) and block.get('id') and 'phase' in block
    }
    answer_blocks = [
        block for block in text_blocks
        if isinstance(block, str)
        or block.get('phase', phases.get(block.get('id'))) in (None, 'final_answer')
    ]
    if text_blocks and not answer_blocks:
        raise ValueError(f'The response from {model_name} has no final answer.')

    return ''.join(block if isinstance(block, str) else block['text'] for block in answer_blocks)

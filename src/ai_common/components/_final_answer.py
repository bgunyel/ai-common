from langchain_core.messages import AIMessage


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

    A message without text gives an empty string.

    Raises:
        ValueError: The message has text, and none of it is a final answer.
    """
    if isinstance(message.content, str):
        return message.content

    # The blocks that `AIMessage.text` reads.
    text_blocks = [
        block for block in message.content
        if isinstance(block, str)
        or (block.get('type') == 'text' and isinstance(block.get('text'), str))
    ]
    # By the `id` of the message that a block is part of.
    phases = {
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

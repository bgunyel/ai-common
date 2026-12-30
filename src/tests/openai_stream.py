"""An OpenAI response as the server sends it when the request asks for a stream."""
import json


def _part_events(item, output_index):
    for content_index, part in enumerate(item['content']):
        at = {'item_id': item['id'], 'output_index': output_index, 'content_index': content_index}
        if part['type'] == 'output_text':
            empty = {**part, 'text': ''}
            yield {'type': 'response.content_part.added', **at, 'part': empty}
            yield {'type': 'response.output_text.delta', **at, 'delta': part['text'], 'logprobs': []}
            yield {'type': 'response.output_text.done', **at, 'text': part['text'], 'logprobs': []}
        else:
            yield {'type': 'response.content_part.added', **at, 'part': {**part, 'refusal': ''}}
            yield {'type': 'response.refusal.delta', **at, 'delta': part['refusal']}
            yield {'type': 'response.refusal.done', **at, 'refusal': part['refusal']}
        yield {'type': 'response.content_part.done', **at, 'part': part}


def _events(response):
    started = {**response, 'status': 'in_progress', 'output': [], 'usage': None}
    yield {'type': 'response.created', 'response': started}
    for output_index, item in enumerate(response['output']):
        added = {**item, 'content': []} if item['type'] == 'message' else item
        yield {'type': 'response.output_item.added', 'output_index': output_index, 'item': added}
        if item['type'] == 'message':
            yield from _part_events(item, output_index)
        yield {'type': 'response.output_item.done', 'output_index': output_index, 'item': item}
    yield {'type': 'response.completed', 'response': response}


def event_stream(response):
    """The body of a streamed answer that gives `response`: its server-sent events.

    A message's `phase` is on its item, so no event of the item's parts has it.
    """
    return ''.join(
        f'event: {event["type"]}\ndata: {json.dumps({**event, "sequence_number": number})}\n\n'
        for number, event in enumerate(_events(response))
    ).encode()

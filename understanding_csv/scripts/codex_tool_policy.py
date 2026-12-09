"""Accept verified empty resource discovery, while auditing every actual call."""
from collections import Counter
import json

POLICY = 'codex-no-external-evidence-v2'
EXPECTED = {'list_mcp_resources': {'resources': []},
            'list_mcp_resource_templates': {'resourceTemplates': []}}


def is_tool(item):
    kind = item.get('type', '')
    return 'tool_call' in kind or kind in {
        'command_execution', 'file_change', 'web_search', 'image_generation', 'function_call'}


def empty_result(value, expected):
    if not isinstance(value, dict) or set(value) != {'content', 'structured_content'}:
        return False
    if value['structured_content'] not in (None, expected):
        return False
    content = value['content']
    if not isinstance(content, list) or len(content) != 1:
        return False
    item = content[0]
    if not isinstance(item, dict) or set(item) != {'type', 'text'} or item['type'] != 'text':
        return False
    text = item['text']
    if not isinstance(text, str):
        return False
    # The native CLI logs these two empty objects with escaped quotes. Match
    # that exact representation, never unescape or discard arbitrary content.
    canonical = json.dumps(expected, separators=(',', ':'))
    if text.strip() == canonical.replace('"', '\\"'):
        return True
    def unique(pairs):
        result = {}
        for key, item in pairs:
            if key in result:
                raise ValueError('Duplicate result key')
            result[key] = item
        return result
    try:
        return json.loads(text, object_pairs_hook=unique) == expected
    except ValueError:
        return False


def audit_tool_events(events):
    if not events:
        return {'policy': POLICY, 'accepted': True, 'category': 'no_tools',
                'strict_zero_tool': True, 'completed_call_counts': {}}
    grouped = {}
    accepted = True
    calls = Counter()
    for item in events:
        if not isinstance(item, dict) or not item.get('id'):
            accepted = False
            continue
        grouped.setdefault(item['id'], []).append(item)
    for items in grouped.values():
        completed = [i for i in items if i.get('status') == 'completed']
        if len(completed) != 1:
            accepted = False
            continue
        final = completed[0]
        tool = final.get('tool')
        calls[tool or final.get('type', 'unknown')] += 1
        if not (tool in EXPECTED and final.get('type') == 'mcp_tool_call'
                and final.get('server') == 'codex' and final.get('arguments') == {}
                and final.get('error') is None
                and empty_result(final.get('result'), EXPECTED[tool])):
            accepted = False
        for item in items:
            if any(item.get(k) != final.get(k) for k in ('id', 'type', 'server', 'tool', 'arguments')):
                accepted = False
            if item.get('error') is not None or item.get('status') not in ('in_progress', 'completed'):
                accepted = False
            if item.get('status') == 'in_progress' and item.get('result') is not None:
                accepted = False
    return {'policy': POLICY, 'accepted': accepted,
            'category': 'empty_resource_queries_only' if accepted else 'external_or_unverified_tools',
            'strict_zero_tool': False, 'completed_call_counts': dict(calls)}

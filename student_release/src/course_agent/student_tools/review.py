"""Bounded read-first completion review, independent of task IDs and answers."""
from __future__ import annotations

import re

REPAIR_NAME = 'request_task_repair'
REPAIR_TOOL = {'type': 'function', 'function': {
    'name': REPAIR_NAME,
    'description': ('Leave read-only verification to repair one observed unmet requirement. '
                    'First obtain a successful verification read in this review. Reference its step. '
                    'Preserve unrelated existing data; formatting conventions alone do not authorize '
                    'rewriting fields outside the requested changes. Do not repeat a completed '
                    'increment, discount, transfer or insert.'),
    'parameters': {'type': 'object', 'properties': {
        'requirement': {'type': 'string'},
        'evidence_step': {'type': 'integer'},
        'observed_problem': {'type': 'string'}},
        'required': ['requirement', 'evidence_step', 'observed_problem']}}}

# Conservative SQL token masking: strings, quoted names, comments and dollar
# bodies cannot make a write look like a read. Unknown constructs are denied.
_SQL_PARTS = re.compile(r"(?P<comment>--[^\n]*|/\*.*?\*/)|(?P<string>'(?:''|[^'])*')|"
                        r'(?P<quoted>"(?:""|[^"])*")|(?P<dollar>\$(?:[A-Za-z_]\w*)?\$)', re.S)
_SQL_WRITES = re.compile(r'\b(insert|update|delete|merge|create|alter|drop|truncate|copy|call|do|'
                         r'grant|revoke|refresh|vacuum|analyze|set|reset|commit|rollback|begin|into|'
                         r'nextval|setval|pg_advisory_lock|pg_terminate_backend)\b', re.I)


def read_only_sql(sql):
    if not isinstance(sql, str) or '\\' in sql or sql.count('/*') != sql.count('*/'):
        return False
    # PostgreSQL permits nested comments; decline ambiguous/nested syntax.
    if any('/*' in m.group()[2:] for m in re.finditer(r'/\*.*?\*/', sql, re.S)):
        return False
    parts = list(_SQL_PARTS.finditer(sql))
    if any(m.lastgroup == 'dollar' for m in parts):
        return False
    masked = _SQL_PARTS.sub(' ', sql)
    statements = [s.strip() for s in masked.split(';') if s.strip()]
    return bool(statements) and all(
        re.match(r'^(select|with|show|explain)\b', s, re.I) and not _SQL_WRITES.search(s)
        for s in statements)


def read_only_call(call, tools):
    """A review guard, NOT a replacement for the runner's mutation accounting.

    SELECT can invoke server-side functions; this is a conservative workflow
    check and not a database security sandbox.
    """
    if call.name == 'execute_sql':
        return read_only_sql(call.arguments.get('sql'))
    raw = next((t for t in tools if t.get('function', t).get('name') == call.name), {})
    annotations = raw.get('annotations', raw.get('function', {}).get('annotations', {}))
    if annotations.get('readOnlyHint') is not None:
        return annotations['readOnlyHint'] is True
    return call.name.lower().startswith(('read', 'list', 'search', 'query', 'select',
                                         'get', 'describe', 'filter', 'sort', 'calculate'))


def begin_review(state, proposed):
    state['review_started'] = True
    state['review_mode'] = True
    state['review_evidence_steps'] = set()
    state['review_proposal'] = proposed
    state['history'].append({'role': 'assistant', 'content': 'Proposed completion: ' + proposed})
    state['history'].append({'role': 'user', 'content':
        'Verify completion with bounded, read-only checks against the original task. '
        'Check all source records where relevant, and distinguish tool success from correct results. '
        'Use independent evidence, not just a reread of your own summary. '
        'Do not normalize unrelated existing data or reapply completed state changes. '
        'If a check reveals an unmet requirement, request_task_repair with the requirement, '
        'observed discrepancy and the verification observation step before proposing a write. '
        'Otherwise finish concisely, distinguishing verified results from remaining uncertainty.'})


def authorize_repair(state, args):
    if not state.get('review_mode') or state.get('repair_authorized'):
        return 'Only one evidence-based repair phase is available.'
    if args.get('evidence_step') not in state.get('review_evidence_steps', set()):
        return 'Reference a successful read-only verification observation from this review.'
    if not all(isinstance(args.get(k), str) and args[k].strip()
               for k in ('requirement', 'observed_problem')):
        return 'Provide the original requirement and the observed discrepancy.'
    state['review_mode'] = False
    state['repair_authorized'] = True
    state['history'].append({'role': 'user', 'content':
        'Repair authorized for the stated requirement only: ' + args['requirement']
        + '\nObserved discrepancy: ' + args['observed_problem']
        + '\nMake the smallest necessary correction and read back its result. '
        'Do not replay an earlier batch wholesale: previous successful changes still exist.'})
    return ''

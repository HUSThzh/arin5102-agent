"""Build bounded SQL inserts from tables supplied in the task, never from files."""
from __future__ import annotations

import re
from course_agent.runtime import LLMToolCall


NAME = 'prepare_task_table_import'
TOOL = {'type': 'function', 'function': {'name': NAME,
    'description': 'Import ALL rows of a Markdown table in the original task without retyping data. Inspect the destination schema first. Use only for an explicitly requested append/import, before manually inserting any source rows. Generates bounded INSERT batches and a verification query, executed through the supplied execute_sql tool. Text cells are preserved literally; constants can be strings, numbers or null.',
    'parameters': {'type': 'object', 'properties': {
        'source_table_index': {'type': 'integer', 'description': 'Zero-based index in the task table inventory.'},
        'schema': {'type': 'string'}, 'table': {'type': 'string'},
        'columns': {'type': 'array', 'items': {'type': 'object', 'properties': {
            'source': {'type': 'string'}, 'target': {'type': 'string'}}, 'required': ['source', 'target']}},
        'constants': {'type': 'array', 'items': {'type': 'object', 'properties': {
            'column': {'type': 'string'}, 'value': {'type': ['string', 'number', 'null']}}, 'required': ['column', 'value']}},
        'incrementing_id_column': {'type': 'string', 'description': 'Column assigned consecutive integers after its current MAX; empty string for a database-generated default.'},
        'verification_column': {'type': 'string', 'description': 'Mapped target column identifying the imported source rows, e.g. a unique email.'}},
        'required': ['source_table_index', 'schema', 'table', 'columns', 'constants', 'incrementing_id_column', 'verification_column']}}}


def markdown_tables(text):
    tables = []
    current = None
    lines = text.splitlines()
    def cells(line):
        return [s.strip().replace('\\|', '|') for s in re.split(r'(?<!\\)\|', line.strip().strip('|'))]
    for i, line in enumerate(lines):
        if line.strip().startswith('|') and i + 1 < len(lines):
            following = cells(lines[i+1])
            if following and all(re.fullmatch(r':?-{3,}:?', s) for s in following):
                header = cells(line)
                if len(set(header)) != len(header):
                    current = None
                    continue
                current = {'headers': header, 'rows': []}
                tables.append(current)
                continue
        if current is not None:
            values = cells(line)
            if all(re.fullmatch(r':?-{3,}:?', s) for s in values):
                continue
            if line.strip().startswith('|') and len(values) == len(current['headers']):
                current['rows'].append(dict(zip(current['headers'], values)))
            else:
                current = None
    return [table for table in tables if table['rows']]


def identifier(name):
    if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_$]*', name):
        raise ValueError('Unsupported SQL identifier')
    return '"' + name + '"'


def literal(value):
    if value is None:
        return 'NULL'
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if str(value).lower() in {'nan', 'inf', '-inf'}:
            raise ValueError('Non-finite constant')
        return str(value)
    return "'" + str(value).replace("'", "''") + "'"


def prepare_import(tables, args, inspected):
    """Compile a declarative mapping to sequential, small native SQL calls."""
    index = args['source_table_index']
    if not isinstance(index, int) or not 0 <= index < len(tables):
        raise ValueError('Unknown task table')
    table = tables[index]
    schema, target = args['schema'], args['table']
    if (schema, target) not in inspected:
        raise ValueError('Inspect the exact destination with get_object_details before importing')
    qualified = identifier(schema) + '.' + identifier(target)
    columns, constants = args['columns'], args['constants']
    if not columns or set(c['source'] for c in columns) != set(table['headers']):
        raise ValueError('Map every input column exactly once')
    if len(columns) != len(table['headers']):
        raise ValueError('Repeated source column')
    targets = [c['target'] for c in columns] + [c['column'] for c in constants]
    id_column = args['incrementing_id_column']
    if id_column and 'row_offset' in targets:
        raise ValueError('Target conflicts with internal row offset alias')
    all_targets = ([id_column] if id_column else []) + targets
    if len(all_targets) != len(set(all_targets)):
        raise ValueError('Duplicate target column')
    column_sql = ','.join(identifier(c) for c in all_targets)
    verify = args['verification_column']
    if verify not in [c['target'] for c in columns]:
        raise ValueError('Verification column must map to the supplied source table')
    verify_source = next(c['source'] for c in columns if c['target'] == verify)
    values_to_verify = [r[verify_source] for r in table['rows']]
    if len(set(values_to_verify)) != len(values_to_verify) or any(v == '' for v in values_to_verify):
        raise ValueError('Verification column must uniquely identify nonempty source values')
    calls = []
    for start in range(0, len(table['rows']), 15):
        rows = table['rows'][start:start+15]
        tuples = []
        for offset, row in enumerate(rows, 1):
            values = ([str(offset)] if id_column else [])
            values += [literal(row[c['source']]) for c in columns]
            values += [literal(c['value']) for c in constants]
            tuples.append('(' + ','.join(values) + ')')
        if id_column:
            aliases = ['row_offset'] + targets
            projected = '(SELECT COALESCE(MAX(' + identifier(id_column) + '),0) FROM ' + qualified + ') + src.row_offset'
            projected += ',' + ','.join('src.' + identifier(c) for c in targets)
            sql = ('INSERT INTO ' + qualified + '(' + column_sql + ') SELECT ' + projected
                   + ' FROM (VALUES ' + ','.join(tuples) + ') AS src('
                   + ','.join(identifier(c) for c in aliases) + ');')
        else:
            sql = 'INSERT INTO ' + qualified + '(' + column_sql + ') VALUES ' + ','.join(tuples) + ';'
        calls.append(LLMToolCall('execute_sql', {'sql': sql}))
    verify_sql = ('SELECT COUNT(*) AS imported_rows FROM ' + qualified + ' WHERE '
                  + identifier(verify) + ' IN (' + ','.join(literal(v) for v in values_to_verify) + ')')
    for c in constants:
        verify_sql += ' AND ' + identifier(c['column']) + ' IS NOT DISTINCT FROM ' + literal(c['value'])
    calls.append(LLMToolCall('execute_sql', {'sql': verify_sql + ';'}))
    return calls


def observe_tables(request, state, new_results):
    if request.step == 0:
        task = str(request.observation.get('instruction') or request.text)
        state['task_tables'] = [] if re.search(r'(?:no[ \t]+python|(?:not allowed|do not|don.t)[^\n]*python|python[^\n]*(?:not allowed|prohibited))', task, re.I) else markdown_tables(task)
        state['inspected_tables'] = set()
    for row in new_results:
        if row.get('ok') is False:
            continue
        if row.get('tool_name') == 'get_object_details':
            args = row.get('tool_arguments', {})
            if args.get('object_type', 'table') == 'table':
                state['inspected_tables'].add((args.get('schema_name'), args.get('object_name')))
        if row.get('tool_name') == 'execute_sql':
            sql = row.get('tool_arguments', {}).get('sql', '')
            if re.search(r'\bINSERT\s+INTO\b', sql, re.I):
                state['manual_insert_seen'] = True
    return state.get('task_tables', [])

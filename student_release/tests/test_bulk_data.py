import pytest
from course_agent.student_tools.bulk_data import markdown_tables, prepare_import, observe_tables, NAME
from course_agent.runtime import LLMResult, LLMToolCall
from course_agent.student_agent import StudentAgent
from test_agent_strategy import request, tool, ScriptedLLM


def source(count=17):
    return '| Name | Email |\n| --- | --- |\n' + '\n'.join(
        f"| O'Neil \\| {i:03} | user{i}@example.test |" for i in range(count))


def args():
    return dict(source_table_index=0, schema='public', table='Customer',
                columns=[{'source': 'Name', 'target': 'Name'}, {'source': 'Email', 'target': 'Email'}],
                constants=[{'column': 'SupportRepId', 'value': 3}],
                incrementing_id_column='CustomerId', verification_column='Email')


def test_import_preserves_source_and_splits_every_row_with_verification():
    tables = markdown_tables(source())
    assert tables[0]['rows'][0]['Name'] == "O'Neil | 000"
    calls = prepare_import(tables, args(), {('public', 'Customer')})
    assert len(calls) == 3
    inserts = '\n'.join(c.arguments['sql'] for c in calls[:-1])
    for i in range(17):
        assert inserts.count(f"'user{i}@example.test'") == 1
    assert "O''Neil | 000" in inserts
    assert 'MAX("CustomerId")' in inserts
    assert 'COUNT(*) AS imported_rows' in calls[-1].arguments['sql']
    assert '"SupportRepId" IS NOT DISTINCT FROM 3' in calls[-1].arguments['sql']


def test_import_requires_observed_schema_complete_mapping_and_unique_verification():
    tables = markdown_tables(source())
    with pytest.raises(ValueError, match='Inspect'):
        prepare_import(tables, args(), set())
    missing = args(); missing['columns'] = missing['columns'][:1]
    with pytest.raises(ValueError, match='every input'):
        prepare_import(tables, missing, {('public', 'Customer')})
    tables[0]['rows'][1]['Email'] = tables[0]['rows'][0]['Email']
    with pytest.raises(ValueError, match='uniquely'):
        prepare_import(tables, args(), {('public', 'Customer')})


def test_no_python_constraint_disables_helper_and_failed_inspection_is_not_trusted():
    state = {}
    assert not observe_tables(request(observation={'instruction': 'Do not use Python.\n' + source()}), state, [])
    observe_tables(request(observation={'instruction': source()}), state, [
        {'tool_name': 'get_object_details', 'ok': False,
         'tool_arguments': {'object_type': 'table', 'schema_name': 'public', 'object_name': 'Customer'}}])
    assert not state['inspected_tables']


def test_import_dispatches_one_native_write_per_turn_and_aborts_on_failure():
    inspection = {'schema_name': 'public', 'object_name': 'Customer', 'object_type': 'table'}
    llm = ScriptedLLM(LLMResult('', [LLMToolCall('get_object_details', inspection)]),
                      LLMResult('', [LLMToolCall(NAME, args())]),
                      LLMResult('', [LLMToolCall('get_object_details', inspection)]))
    agent = StudentAgent(llm)
    tools = [tool('get_object_details'), tool('execute_sql')]
    agent.respond(request(tools=tools, observation={'instruction': source()}))
    results = [{'tool_name': 'get_object_details', 'tool_arguments': inspection, 'ok': True, 'result': {}}]
    first = agent.respond(request(step=1, tools=tools, observation={'tool_results': results}))
    assert first.tool_name == 'execute_sql'
    assert 'user14@example.test' in first.tool_arguments['sql']
    assert 'user15@example.test' not in first.tool_arguments['sql']
    results.append({'tool_name': 'execute_sql', 'tool_arguments': first.tool_arguments, 'ok': True, 'result': {}})
    second = agent.respond(request(step=2, tools=tools, observation={'tool_results': results}))
    assert second.tool_name == 'execute_sql'
    assert 'user15@example.test' in second.tool_arguments['sql']
    assert len(llm.messages) == 2
    results.append({'tool_name': 'execute_sql', 'tool_arguments': second.tool_arguments,
                    'ok': True, 'result': {'isError': True}})
    repaired = agent.respond(request(step=3, tools=tools, observation={'tool_results': results}))
    assert repaired.tool_name == 'get_object_details'
    assert len(llm.messages) == 3

import pytest
from course_agent.runtime import LLMResult, LLMToolCall
from course_agent.student_agent import StudentAgent
from course_agent.student_tools.engine import has_error, compact_mcp_result, fit_messages
from course_agent.student_tools.review import read_only_sql, REPAIR_NAME
from test_agent_strategy import request, tool, ScriptedLLM


def response_call(name, **args):
    return LLMResult('', [LLMToolCall(name, args)])


def feedback(name, value, **args):
    return {'tool_name': name, 'tool_arguments': args, 'ok': True,
            'result': {'isError': False, 'content': [{'type': 'text', 'text': value}]}}


def test_plain_execution_error_stops_queued_writes_despite_successful_transport():
    llm = ScriptedLLM(LLMResult('', [LLMToolCall('execute_sql', {'sql': 'UPDATE a SET n=n+1'}),
                                   LLMToolCall('execute_sql', {'sql': 'UPDATE b SET n=n+1'})]),
                      response_call('execute_sql', sql='SELECT n FROM a'))
    agent = StudentAgent(llm); tools = [tool('execute_sql')]
    agent.respond(request(tools=tools))
    action = agent.respond(request(step=1, tools=tools, observation={'tool_results': [
        feedback('execute_sql', 'Error: connection lost after one statement; outcome unknown')]}))
    assert action.tool_arguments['sql'] == 'SELECT n FROM a'
    assert len(llm.messages) == 2
    assert not agent._case_state(request()).get('pending')
    assert 'may still have committed' in str(llm.messages[-1])


@pytest.mark.parametrize('text', ['Error: sample log entry', '{"error":"documented example"}'])
def test_error_text_inside_read_file_is_data(text):
    assert not has_error(feedback('read_file', text))


def test_sql_error_column_is_not_an_execution_error():
    assert not has_error(feedback('execute_sql', '[{"error":"a stored incident"}]'))
    assert has_error(feedback('execute_sql', 'Error: invalid column'))


def test_compaction_does_not_discard_distinct_structured_evidence_or_cursors():
    row=feedback('query', 'One row')
    row['result'].update(structuredContent={'rows':[{'id':91}], 'has_more':True}, next_cursor='page-2')
    compact=compact_mcp_result(row)
    assert compact['result']['structuredContent']==row['result']['structuredContent']
    assert compact['result']['next_cursor']=='page-2'


@pytest.mark.parametrize('sql,allowed', [
    ('SELECT n FROM ledger', True),
    ("SELECT 'UPDATE; DELETE' AS description -- delete is just text", True),
    ('WITH x AS (SELECT 1) SELECT * FROM x', True),
    ('SELECT 1; UPDATE ledger SET n=n+1', False),
    ('WITH x AS (DELETE FROM ledger RETURNING *) SELECT * FROM x', False),
    ('SELECT * INTO copy FROM ledger', False),
    ("SELECT nextval('sequence')", False),
    ('EXPLAIN ANALYZE UPDATE ledger SET n=0', False),
    ('/* outer /* inner */ UPDATE ledger SET n=0; */ SELECT 1', False),
])
def test_review_read_check_handles_sql_structure(sql, allowed):
    assert read_only_sql(sql) is allowed


def test_completion_review_cannot_reapply_a_mutation_directly():
    update='UPDATE ledger SET amount=amount*0.9'
    llm=ScriptedLLM(response_call('execute_sql',sql=update), LLMResult('Applied once.',[]),
                    response_call('execute_sql',sql=update),
                    response_call('execute_sql',sql='SELECT amount FROM ledger'),
                    LLMResult('Verified amount is 90.',[]))
    agent=StudentAgent(llm);tools=[tool('execute_sql')]
    first=agent.respond(request(tools=tools))
    results=[feedback('execute_sql','UPDATE 1',sql=update)]
    second=agent.respond(request(step=1,tools=tools,observation={'tool_results':results}))
    assert first.tool_arguments['sql']==update
    assert second.tool_arguments['sql'].startswith('SELECT')
    assert 'read-only verification' in str(llm.messages[-1])
    results.append(feedback('execute_sql','[{"amount":90}]',sql=second.tool_arguments['sql']))
    assert agent.respond(request(step=2,tools=tools,observation={'tool_results':results})).kind=='final'


def test_evidence_based_repair_requires_a_read_and_then_a_readback():
    repair={'requirement':'Set the flag for row 8','evidence_step':1,
            'observed_problem':'Verification still shows flag 0 for row 8'}
    llm=ScriptedLLM(LLMResult('Done.',[]),
        response_call(REPAIR_NAME,**repair),  # No observation yet: denied.
        response_call('execute_sql',sql='SELECT flag FROM items WHERE id=8'),
        response_call(REPAIR_NAME,**repair),
        response_call('execute_sql',sql='UPDATE items SET flag=1 WHERE id=8'),
        LLMResult('Finished.',[]),
        response_call('execute_sql',sql='SELECT flag FROM items WHERE id=8'),
        LLMResult('Verified.',[]))
    agent=StudentAgent(llm);tools=[tool('execute_sql')];results=[]
    first=agent.respond(request(tools=tools));assert first.tool_arguments['sql'].startswith('SELECT')
    results.append(feedback('execute_sql','[{"flag":0}]',sql=first.tool_arguments['sql']))
    second=agent.respond(request(step=1,tools=tools,observation={'tool_results':results}))
    assert second.tool_arguments['sql'].startswith('UPDATE')
    results.append(feedback('execute_sql','UPDATE 1',sql=second.tool_arguments['sql']))
    third=agent.respond(request(step=2,tools=tools,observation={'tool_results':results}))
    assert third.tool_arguments['sql'].startswith('SELECT')
    results.append(feedback('execute_sql','[{"flag":1}]',sql=third.tool_arguments['sql']))
    assert agent.respond(request(step=3,tools=tools,observation={'tool_results':results})).kind=='final'


def test_review_loop_has_a_fixed_model_call_budget():
    llm=ScriptedLLM(LLMResult('Done.',[]),*[response_call('read_file',path='out') for _ in range(3)])
    agent=StudentAgent(llm);tools=[tool('read_file')];results=[]
    for step in range(3):
        assert agent.respond(request(step=step,tools=tools,observation={'tool_results':results})).tool_name=='read_file'
        results.append(feedback('read_file','content',path='out'))
    final=agent.respond(request(step=3,tools=tools,observation={'tool_results':results}))
    assert final.kind=='final' and 'unverified' in final.content
    assert len(llm.messages)==4


def test_elapsed_time_is_rechecked_between_model_repair_attempts(monkeypatch):
    from course_agent.student_tools import engine
    clock=[0.0];monkeypatch.setattr(engine.time,'monotonic',lambda:clock[0])
    class SlowEmpty:
        calls=0
        def chat(self,**kwargs):
            self.calls+=1;clock[0]=95.0;return LLMResult('',[])
    llm=SlowEmpty()
    final=StudentAgent(llm).respond(request(tools=[tool('read_file')],limits={'case_timeout_sec':100}))
    assert llm.calls==1 and final.kind=='final' and 'unverified' in final.content


def test_context_eviction_is_visible_and_does_not_change_policy_or_task():
    history=[{'role':'user','content':'Initial task'}]+[{'role':'user','content':'x'*10000} for _ in range(10)]
    history.append({'role':'user','content':'Newest result'})
    messages=fit_messages('Policy',history,[],6000)
    assert messages[0]['content']=='Policy' and messages[1]['content']=='Initial task'
    assert any('earlier messages are not visible' in m['content'] for m in messages)
    assert messages[-1]['content']=='Newest result'

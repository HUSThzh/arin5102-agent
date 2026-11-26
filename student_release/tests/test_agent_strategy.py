from course_agent.protocol import AgentRequest
from course_agent.runtime import LLMResult, LLMToolCall
from course_agent.student_agent import StudentAgent
from course_agent.student_tools.engine import fit_messages, normalize_tools, safe_calls
import time


def tool(name, **kwargs):
    return {"name": name, "parameters": {"type": "object", "properties": {}}, **kwargs}


def request(benchmark="mcpmark", step=0, context="case", tools=None, observation=None, limits=None):
    return AgentRequest("request", context, benchmark, "case", step,
                        "Complete the task", observation or {}, tools or [], limits or {})


class ScriptedLLM:
    def __init__(self, *results):
        self.results = iter(results)
        self.messages = []

    def chat(self, messages, **kwargs):
        self.messages.append(messages)
        assert "limits" in kwargs
        return next(self.results)


def test_schema_normalization_preserves_mcp_argument_contract():
    schema = {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}
    actual = normalize_tools([{"name": "read_file", "inputSchema": schema}])
    assert actual[0]["function"]["parameters"] == schema


def test_write_then_read_is_deferred_without_reordering():
    req = request(tools=[tool("write_file"), tool("read_file")])
    selected, _ = safe_calls(req, [LLMToolCall("write_file", {}), LLMToolCall("read_file", {})])
    assert [c["tool_name"] for c in selected] == ["write_file"]


def test_readonly_annotation_and_mutation_cap_are_honored():
    req = request(tools=[tool("inspect", annotations={"readOnlyHint": True}), tool("write_file")])
    selected, _ = safe_calls(req, [LLMToolCall("inspect", {}), LLMToolCall("write_file", {}), LLMToolCall("write_file", {})])
    assert [c["tool_name"] for c in selected] == ["inspect", "write_file"]


def test_terminal_tool_is_alone_and_multi_call_limit_is_respected():
    req = request("tau2_airline", tools=[tool("get_user_details"), tool("respond_to_user")])
    selected, _ = safe_calls(req, [LLMToolCall("get_user_details", {}), LLMToolCall("respond_to_user", {})])
    assert len(selected) == 1
    req = request(tools=[tool("read_file")], limits={"allow_multi_tool_calls": False})
    selected, _ = safe_calls(req, [LLMToolCall("read_file", {}), LLMToolCall("read_file", {})])
    assert len(selected) == 1


def test_missing_required_argument_is_repaired_before_dispatch():
    schema = {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}
    llm = ScriptedLLM(LLMResult("", [LLMToolCall("read_file", {})]),
                      LLMResult("", [LLMToolCall("read_file", {"path": "/task.txt"})]))
    agent = StudentAgent(llm)
    response = agent.respond(request(tools=[{"name": "read_file", "parameters": schema}]))
    assert response.tool_arguments == {"path": "/task.txt"}
    assert "missing required" in llm.messages[-1][-1]["content"]


def test_context_memory_isolated_and_cumulative_results_not_duplicated():
    llm = ScriptedLLM(*[LLMResult("", [LLMToolCall("read_file", {})]) for _ in range(4)])
    agent = StudentAgent(llm)
    tools = [tool("read_file")]
    result = {"tool_name": "read_file", "result": "UNIQUE_RESULT_MARKER"}
    agent.respond(request(tools=tools, observation={"task": "ORIGINAL_TASK_MARKER"}))
    agent.respond(request(step=1, tools=tools, observation={"tool_results": [result]}))
    agent.respond(request(step=2, tools=tools, observation={"tool_results": [result]}))
    context = str(llm.messages[-1])
    assert context.count("UNIQUE_RESULT_MARKER") == 1
    assert "ORIGINAL_TASK_MARKER" in context
    agent.respond(request(context="another", tools=tools))
    assert "UNIQUE_RESULT_MARKER" not in str(llm.messages[-1])


def test_airline_policy_and_user_consent_persist_and_text_uses_user_tool():
    llm = ScriptedLLM(LLMResult("Please confirm the cancellation.", []), LLMResult("Thank you.", []))
    agent = StudentAgent(llm)
    tools = [tool("respond_to_user")]
    response = agent.respond(request("tau2_airline", tools=tools,
        observation={"domain_policy": "CONSENT_REQUIRED", "message_type": "user", "content": "Cancel my flight"}))
    assert response.tool_name == "respond_to_user"
    agent.respond(request("tau2_airline", step=1, tools=tools,
        observation={"message_type": "user", "content": "Yes, cancel it"}))
    context = str(llm.messages[-1])
    assert "CONSENT_REQUIRED" in context and "Please confirm" in context and "Yes, cancel it" in context


def test_shopping_final_requires_cart_read_after_mutation():
    llm = ScriptedLLM(LLMResult("Done", []), LLMResult("Verified cart total is 10", []))
    agent = StudentAgent(llm)
    tools = [tool("get_cart_info")]
    req = request("deepplanning", tools=tools, observation={"query": "Buy milk", "domain_policy": "MINIMIZE_TOTAL"})
    assert agent.respond(req).tool_name == "get_cart_info"
    final = agent.respond(request("deepplanning", step=1, tools=tools,
        observation={"tool_results": [{"tool_name": "get_cart_info", "ok": True, "result": {"total": 10}}]}))
    assert final.kind == "final"
    assert "MINIMIZE_TOTAL" in str(llm.messages[-1])


def test_context_budget_preserves_policy_initial_task_and_latest_observation():
    history = [{"role": "user", "content": "ORIGINAL"}]
    history += [{"role": "user", "content": "x" * 10000} for _ in range(30)]
    history.append({"role": "user", "content": "LATEST"})
    messages = fit_messages("POLICY", history, [], 6000)
    assert messages[0]["content"] == "POLICY"
    assert messages[1]["content"] == "ORIGINAL"
    assert messages[-1]["content"] == "LATEST"
    assert len(str(messages)) < 6000 * 4


def test_shopping_bootstrap_reads_profile_and_global_price_order_without_llm():
    llm = ScriptedLLM()
    agent = StudentAgent(llm)
    response = agent.respond(request("deepplanning", tools=[tool("get_user_info"), tool("sort_products")]))
    assert [c["tool_name"] for c in response.tool_call_list] == ["get_user_info", "sort_products"]
    assert response.tool_call_list[1]["tool_arguments"] == {"sort_by": "price", "order": "asc"}
    assert not llm.messages


def test_deadline_stops_new_model_requests_and_does_not_claim_success():
    llm = ScriptedLLM()
    agent = StudentAgent(llm)
    req = request(step=3, tools=[tool("read_file")], limits={"case_timeout_sec": 300})
    agent._case_state(req).update(history=[{"role": "user", "content": "Task"}],
        started=time.monotonic() - 280, results_seen=0, policy="")
    response = agent.respond(req)
    assert response.kind == "final" and "unverified" in response.content
    assert not llm.messages


def test_reasoning_option_keeps_course_limits_and_usage_accounting():
    from types import SimpleNamespace
    from course_agent.runtime import ChatConfig
    from course_agent.student_tools.llm_options import EfficientCourseLLMClient
    calls = []
    def create(**kwargs):
        calls.append(kwargs)
        return {"choices": [{"message": {"content": "OK"}}], "usage": {"total_tokens": 12}}
    sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    config = ChatConfig("https://example.invalid", "fake-test-key", "gpt-5-mini", 300, 64000, 4096, 2)
    client = EfficientCourseLLMClient(config, client=sdk)
    result = client.chat([{"role": "user", "content": "Hi"}],
                         limits={"model_output_tokens": 123, "case_timeout_sec": 20, "max_model_calls": 1})
    assert calls[0]["model"] == "gpt-5-mini"
    assert calls[0]["reasoning_effort"] == "low"
    assert calls[0]["max_completion_tokens"] == 123 and calls[0]["timeout"] == 20
    assert client.calls_made == 1 and result.usage == {"total_tokens": 12}
    client.reasoning_effort = "medium"
    client.chat([{"role": "user", "content": "Compare products"}], limits={"max_model_calls": 2})
    assert calls[1]["reasoning_effort"] == "medium" and calls[1]["max_completion_tokens"] == 4096


def test_concrete_write_plan_runs_across_turns_without_exceeding_write_limit():
    llm = ScriptedLLM(LLMResult("", [LLMToolCall("move_file", {"source": "a"}),
                                    LLMToolCall("move_file", {"source": "b"})]))
    agent = StudentAgent(llm)
    tools = [tool("move_file")]
    assert agent.respond(request(tools=tools)).tool_arguments == {"source": "a"}
    next_response = agent.respond(request(step=1, tools=tools,
        observation={"tool_results": [{"tool_name": "move_file", "ok": True, "result": "moved"}]}))
    assert next_response.tool_arguments == {"source": "b"}
    assert len(llm.messages) == 1


def test_tool_failure_cancels_deferred_writes_and_returns_to_model():
    llm = ScriptedLLM(LLMResult("", [LLMToolCall("move_file", {"source": "a"}),
                                    LLMToolCall("move_file", {"source": "b"})]),
                      LLMResult("", [LLMToolCall("read_file", {})]))
    agent = StudentAgent(llm)
    tools = [tool("move_file"), tool("read_file")]
    agent.respond(request(tools=tools))
    response = agent.respond(request(step=1, tools=tools,
        observation={"tool_results": [{"tool_name": "move_file", "ok": False, "error": "missing path"}]}))
    assert response.tool_name == "read_file" and len(llm.messages) == 2


def test_new_customer_message_cancels_pending_plan():
    llm = ScriptedLLM(LLMResult("", [LLMToolCall("get_user_details", {}), LLMToolCall("cancel_reservation", {})]),
                      LLMResult("I will not cancel.", []))
    agent = StudentAgent(llm)
    tools = [tool("get_user_details"), tool("cancel_reservation"), tool("respond_to_user")]
    agent.respond(request("tau2_airline", tools=tools))
    response = agent.respond(request("tau2_airline", step=1, tools=tools,
        observation={"message_type": "user", "content": "Do not cancel"}))
    assert response.tool_name == "respond_to_user"


def test_submit_plan_cannot_skip_cart_verification_or_finish_after_failed_read():
    llm = ScriptedLLM(*[LLMResult("", [LLMToolCall("submit_plan", {})]) for _ in range(3)])
    agent = StudentAgent(llm)
    tools = [tool("get_cart_info"), tool("submit_plan")]
    assert agent.respond(request("deepplanning", tools=tools)).tool_name == "get_cart_info"
    failed = {"tool_name": "get_cart_info", "ok": False, "error": "unavailable"}
    assert agent.respond(request("deepplanning", step=1, tools=tools,
        observation={"tool_results": [failed]})).tool_name == "get_cart_info"
    success = {"tool_name": "get_cart_info", "ok": True, "result": {"total": 10}}
    assert agent.respond(request("deepplanning", step=2, tools=tools,
        observation={"tool_results": [failed, success]})).tool_name == "submit_plan"


def test_empty_model_outputs_recover_with_small_action_instead_of_premature_final():
    llm = ScriptedLLM(LLMResult('', []), LLMResult('', []), LLMResult('', [LLMToolCall('read_file', {})]))
    response = StudentAgent(llm).respond(request(tools=[tool('read_file')]))
    assert response.tool_name == 'read_file'
    assert len(llm.messages) == 3


def test_mcp_completion_audit_can_request_missing_verification():
    llm = ScriptedLLM(LLMResult('All rows migrated.', []), LLMResult('', [LLMToolCall('execute_sql', {'sql': 'SELECT COUNT(*) FROM target'})]))
    response = StudentAgent(llm).respond(request(tools=[tool('execute_sql')]))
    assert response.tool_name == 'execute_sql'
    assert 'all source records' in str(llm.messages[-1])


def test_long_original_task_is_not_cut_at_32000_characters():
    task = 'BEGIN' + 'x' * 40000 + 'MIDDLE_RECORD' + 'y' * 15000 + 'END'
    messages = fit_messages('Policy', [{'role': 'user', 'content': task}], [], 64000)
    assert messages[1]['content'] == task


def test_mcp_payload_compaction_preserves_text_once_and_error_status():
    from course_agent.student_tools.engine import compact_mcp_result
    payload = {'tool_name': 'read_file', 'ok': True, 'result': {
        'isError': True, 'content': [{'type': 'text', 'text': 'Unique payload'}],
        'structuredContent': {'content': 'Unique payload'}}}
    compact = compact_mcp_result(payload)
    assert str(compact).count('Unique payload') == 1
    assert compact['result']['isError'] is True

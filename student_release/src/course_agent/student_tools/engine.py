"""Bounded conversation state and course-compatible tool selection.

Only the supplied CourseLLMClient performs model calls; all external actions are
returned to the runner. This module never opens benchmark files or connections.
"""
from __future__ import annotations

import json
import os
import re
import time
from typing import Any

from course_agent.protocol import AgentRequest, AgentResponse
from course_agent.runtime import LLMToolCall
from course_agent.student_tools.prompts import COMMON, STRATEGIES
from course_agent.student_tools.llm_options import EfficientCourseLLMClient


def dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def normalize_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized = []
    for raw in tools:
        tool = raw.get("function", raw)
        if not tool.get("name"):
            continue
        normalized.append({"type": "function", "function": {
            "name": tool["name"], "description": tool.get("description", ""),
            "parameters": tool.get("parameters", tool.get("inputSchema", {
                "type": "object", "properties": {},
            })),
        }})
    return normalized


def mutating(benchmark: str, name: str, schema: dict[str, Any]) -> bool:
    if benchmark == "tau2_airline":
        return name in {"book_reservation", "cancel_reservation", "respond_to_user",
                       "send_certificate", "update_reservation_baggages",
                       "update_reservation_flights", "update_reservation_passengers"}
    if benchmark == "deepplanning":
        return name in {"add_product_to_cart", "delete_product_from_cart",
                       "add_coupon_to_cart", "delete_coupon_from_cart", "submit_plan"}
    for item in (schema, schema.get("function", {})):
        if item.get("annotations", {}).get("readOnlyHint") is True:
            return False
    return not name.lower().startswith(("read", "list", "search", "query", "select",
                                      "get", "describe", "filter", "sort", "calculate"))


def argument_error(value: Any, schema: dict[str, Any], path: str = "arguments") -> str:
    """Check required keys and basic types without coercing user/domain values."""
    if value is None and (schema.get("nullable") or schema.get("type") == "null"):
        return ""
    types = schema.get("type")
    alternatives = types if isinstance(types, list) else [types]
    checks = {"object": lambda x: isinstance(x, dict), "array": lambda x: isinstance(x, list),
              "string": lambda x: isinstance(x, str), "boolean": lambda x: isinstance(x, bool),
              "integer": lambda x: isinstance(x, int) and not isinstance(x, bool),
              "number": lambda x: isinstance(x, (int, float)) and not isinstance(x, bool),
              "null": lambda x: x is None}
    if types and not any(t not in checks or checks[t](value) for t in alternatives):
        return f"{path} must have type {types}"
    if "enum" in schema and value not in schema["enum"]:
        return f"{path} must be one of {schema['enum']}"
    if isinstance(value, dict):
        missing = [k for k in schema.get("required", []) if k not in value]
        if missing:
            return f"{path} missing required fields {missing}"
        for k, v in value.items():
            if k in schema.get("properties", {}):
                err = argument_error(v, schema["properties"][k], f"{path}.{k}")
                if err:
                    return err
    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        for i, v in enumerate(value):
            err = argument_error(v, schema["items"], f"{path}[{i}]")
            if err:
                return err
    return ""


def safe_calls(request: AgentRequest, calls: list[Any]) -> tuple[list[dict[str, Any]], str]:
    raw = {t.get("function", t).get("name"): t for t in request.tools}
    schemas = {t["function"]["name"]: t["function"] for t in normalize_tools(request.tools)}
    maximum = int(request.limits.get("max_tool_calls_per_turn", {
        "mcpmark": 4, "tau2_airline": 3, "deepplanning": 5,
    }[request.benchmark]))
    if not request.limits.get("allow_multi_tool_calls", True):
        maximum = 1
    if request.benchmark == "tau2_airline":
        maximum = 1  # The domain policy is stricter than the runner's ceiling.
    write_limit = int(request.limits.get("max_mutating_tool_calls_per_turn", {
        "mcpmark": 1, "tau2_airline": 1, "deepplanning": 3,
    }[request.benchmark]))
    selected: list[dict[str, Any]] = []
    writes = 0
    for call in calls:
        if call.name not in schemas:
            return selected, f"Unknown tool {call.name}. Select an available tool."
        err = argument_error(call.arguments, schemas[call.name]["parameters"])
        if err or "_raw_arguments" in call.arguments:
            return selected, err or "Arguments must be valid JSON, not truncated text."
        terminal = (request.benchmark == "tau2_airline" and call.name == "respond_to_user") or (
            request.benchmark == "deepplanning" and call.name == "submit_plan")
        if terminal and selected:
            break
        write = mutating(request.benchmark, call.name, raw[call.name])
        if len(selected) >= maximum or (write and writes >= write_limit) or (not write and writes):
            break
        selected.append({"tool_name": call.name, "tool_arguments": call.arguments})
        writes += int(write)
        if terminal:
            break
    return selected, ""


def clip(text: str, length: int) -> str:
    if len(text) <= length:
        return text
    note = "\n[TRUNCATED: request a smaller section or a targeted query to see omitted data.]\n"
    room = max(0, length - len(note))
    return text[:room * 3 // 4] + note + text[-(room // 4):] if room else note[:length]


def observation_message(request: AgentRequest, state: dict[str, Any]) -> str:
    obs = dict(request.observation)
    obs.pop("domain_policy", None)  # Kept in the system message, never discarded.
    if request.benchmark != "tau2_airline":
        results = obs.get("tool_results", [])
        seen = state.get("results_seen", 0)
        obs["tool_results"] = results[seen:] if len(results) >= seen else results
        if request.benchmark == "mcpmark":
            # MCP repeats the same payload under content and structuredContent.
            # Keep the text and error flag once, without changing its contents.
            obs["tool_results"] = [compact_mcp_result(r) for r in obs["tool_results"]]
        state["results_seen"] = len(results)
        if request.step:
            # Initial task remains in the first message; avoid repeating it.
            for k in ("query", "task", "task_description", "description", "instruction"):
                obs.pop(k, None)
    return dumps({"step": request.step, "observation": obs})


def compact_mcp_result(result: dict[str, Any]) -> dict[str, Any]:
    payload = result.get("result")
    if not isinstance(payload, dict) or not isinstance(payload.get("content"), list):
        return result
    content = payload["content"]
    if not content or not all(isinstance(x, dict) and x.get("type") == "text" for x in content):
        return result
    text = "\n".join(x.get("text", "") for x in content)
    compact = {k: v for k, v in payload.items() if k != "content"}
    compact.update(isError=payload.get("isError", False), text=text)
    structured = payload.get("structuredContent")
    duplicate = structured == text
    if isinstance(structured, dict):
        duplicate = structured == {"content": text}
        blocks = structured.get("result")
        if set(structured) == {"result"} and isinstance(blocks, list) and blocks:
            duplicate = all(isinstance(b, dict) and b.get("type") == "text" for b in blocks) and (
                "\n".join(b.get("text", "") for b in blocks) == text)
    if duplicate:
        compact.pop("structuredContent", None)
    return {**result, "result": compact}



def has_error(value: Any, text_is_status: bool = False) -> bool:
    if isinstance(value, str):
        if not text_is_status:
            return False
        try:
            decoded = json.loads(value)
            # A JSON row array is data, even if a column is named 'error'.
            return has_error(decoded, text_is_status) if isinstance(decoded, dict) else False
        except (ValueError, TypeError):
            return text_is_status and bool(re.match(
                r"^\s*(?:Error\s*:|Traceback \(most recent call last\):|SQLSTATE\b)", value, re.I))
    if isinstance(value, dict):
        # Transport success does not imply execution success. File contents,
        # including error logs, remain data rather than operation status.
        name = value.get("tool_name")
        if name:
            text_is_status = not name.lower().startswith(("read", "get", "list", "search"))
        if value.get("message_type") == "tool_result":
            text_is_status = True
        return (value.get("ok") is False or value.get("isError") is True
                or bool(value.get("error")) or bool(value.get("skipped"))
                or any(has_error(value[k], text_is_status) for k in ("result", "content", "text") if k in value))
    if isinstance(value, list):
        return any(has_error(item, text_is_status) for item in value)
    return False


def deferred_calls(request: AgentRequest, proposed: list[Any]) -> list[dict[str, Any]]:
    """Keep validated concrete calls, but never precompute a terminal response."""
    schemas = {t["function"]["name"]: t["function"]["parameters"] for t in normalize_tools(request.tools)}
    pending = []
    for call in proposed[:24]:
        if call.name in {"respond_to_user", "submit_plan"} or call.name not in schemas:
            break
        if argument_error(call.arguments, schemas[call.name]) or "_raw_arguments" in call.arguments:
            break
        pending.append({"tool_name": call.name, "tool_arguments": call.arguments})
    return pending


def dispatch(request: AgentRequest, state: dict[str, Any], calls: list[dict[str, Any]]) -> AgentResponse:
    state["history"].append({"role": "assistant", "content": "Dispatched actions: " + dumps(calls)})
    state["last_calls"] = calls
    if state.get("repair_authorized"):
        from course_agent.student_tools.review import read_only_call
        if any(not read_only_call(LLMToolCall(c["tool_name"], c["tool_arguments"]), request.tools)
               for c in calls):
            state["repair_needs_readback"] = True
    if len(calls) == 1:
        return AgentResponse.tool_call(request.request_id, calls[0]["tool_name"], calls[0]["tool_arguments"])
    return AgentResponse.tool_calls(request.request_id, calls)


def fit_messages(system: str, history: list[dict[str, str]], tools: list[dict[str, Any]],
                 max_tokens: int) -> list[dict[str, str]]:
    # Match the course client's conservative JSON/4 estimate with extra margin.
    budget = max_tokens * 4 - len(dumps(tools)) - len(dumps(system)) - 4096
    if budget < 4000:
        raise ValueError("Task policy and tool schemas leave insufficient model context")
    first = {**history[0], "content": clip(history[0]["content"], budget // 2)}
    remaining = budget - len(dumps(first))
    recent = []
    for message in reversed(history[1:]):
        size = len(dumps(message))
        if size > remaining and recent:
            break
        item = {**message, "content": clip(message["content"], min(65000, remaining - 100))}
        recent.append(item)
        remaining -= len(dumps(item))
        if remaining < 1000:
            break
    omitted = len(history) - 1 - len(recent)
    notice = []
    if omitted:
        notice = [{"role": "system", "content": (f"[CONTEXT WINDOW: {omitted} earlier messages are not visible. "
                   "Their actions may already have changed the environment. Inspect current state "
                   "before repeating any mutation; absent history is not evidence of non-execution.]")}]
    return [{"role": "system", "content": system}, first, *notice, *reversed(recent)]


def solve(agent: Any, request: AgentRequest) -> AgentResponse:
    # Smoke/packaging requests have no tools or no credentials. Return a truthful
    # protocol response without network access; this is NOT an official solution.
    if not request.tools:
        return AgentResponse.final(request.request_id, "No executable tools supplied.")
    if agent._llm_client is None and not (os.getenv("COURSE_API_KEY") and os.getenv("OPENAI_BASE_URL")):
        return AgentResponse.final(request.request_id, "LLM credentials are not configured; no task actions performed.")

    state = agent._case_state(request)
    if request.step == 0:
        state.clear()
    if "history" not in state:
        state.update(history=[{"role": "user", "content": "Original task: " + request.text}],
                     started=time.monotonic(), results_seen=0, policy="")
    if request.observation.get("domain_policy"):
        state["policy"] = request.observation["domain_policy"]
    history = state["history"]
    if request.benchmark == "tau2_airline":
        new_results = ([request.observation] if request.observation.get("message_type") == "tool_result"
                       else request.observation.get("tool_results", []))
    else:
        results = request.observation.get("tool_results", [])
        seen = state.get("results_seen", 0)
        new_results = results[seen:] if len(results) >= seen else results
    observation = observation_message(request, state)
    # Keep the actual task from the first observation even after context pruning.
    if request.step == 0:
        history[0]["content"] += "\nInitial environment: " + observation
    else:
        history.append({"role": "user", "content": observation})
    feedback_failed = has_error(new_results)
    if request.benchmark == "mcpmark":
        from course_agent.student_tools.review import (
            REPAIR_NAME, REPAIR_TOOL, read_only_call, begin_review, authorize_repair)
        if feedback_failed:
            history.append({"role": "user", "content":
                "A tool operation failed. Transport success is not execution success. "
                "Earlier statements or operations may still have committed. Inspect actual state "
                "before repairing or retrying; do not replay the entire earlier batch blindly."})
        if new_results and not feedback_failed and state.get("last_calls"):
            if all(read_only_call(LLMToolCall(c["tool_name"], c["tool_arguments"]), request.tools)
                   for c in state["last_calls"]):
                state["repair_needs_readback"] = False
                if state.get("review_mode"):
                    state["review_evidence_steps"].add(request.step)
    cart_verified = bool(new_results) and not has_error(new_results) and bool(state.get("last_calls")) and (
        state["last_calls"][-1]["tool_name"] == "get_cart_info")
    tools = normalize_tools(request.tools)
    names = {tool["function"]["name"] for tool in tools}
    import_available = False
    if request.benchmark == "mcpmark" and "execute_sql" in names:
        from course_agent.student_tools.bulk_data import NAME, TOOL, observe_tables, prepare_import
        task_tables = observe_tables(request, state, [r for r in new_results if not has_error(r)])
        import_available = bool(task_tables) and not state.get("manual_insert_seen") and not state.get("bulk_import_started")
        if import_available:
            tools.append(TOOL)
    if "level" in request.observation:
        state["level"] = request.observation["level"]
    if request.benchmark == "deepplanning" and state.get("level") in (1, 2):
        from course_agent.student_tools.shopping import shopping_step
        action = shopping_step(agent, request, state, new_results)
        if action is not None:
            return action
    if request.benchmark == "deepplanning" and request.step == 0 and {"get_user_info", "sort_products"} <= names:
        # Establish the profile and a global price ordering before model planning.
        # This avoids treating a semantic search's top-k results as the full catalog.
        initial = [LLMToolCall("get_user_info", {}),
                   LLMToolCall("sort_products", {"sort_by": "price", "order": "asc"})]
        calls, _ = safe_calls(request, initial)
        return dispatch(request, state, calls)
    elapsed = time.monotonic() - state["started"]
    deadline = float(request.limits.get("case_timeout_sec", 300))
    if elapsed >= deadline - 30:
        return AgentResponse.final(request.request_id,
            "Execution time budget reached. Only operations confirmed by tool results were performed; any remaining requirements are unverified.")
    if state.get("pending"):
        # Continue a concrete plan only after successful feedback. A failed tool,
        # a skipped call or an intervening user message invalidates the queue.
        if new_results and not has_error(new_results):
            pending = [LLMToolCall(c["tool_name"], c["tool_arguments"]) for c in state["pending"]]
            calls, error = safe_calls(request, pending)
            if calls:
                state["pending"] = state["pending"][len(calls):]
                return dispatch(request, state, calls)
        state["pending"] = []
    system = (COMMON + "\n" + STRATEGIES[request.benchmark] + "\nDOMAIN POLICY:\n" + state["policy"]
              + "\nExecution limits: " + dumps(request.limits)
              + f"\nCurrent step: {request.step}; elapsed agent time: {elapsed:.0f}s; remaining time: {max(0, deadline-elapsed):.0f}s."
              + ("\nAim to complete within about 15 model calls. Batch independent reads when policy allows."
                 if request.benchmark == "tau2_airline" else
                 "\nUse the available time to finish every requirement. Batch independent reads when policy allows.")
              + "\nPrefer concise tool calls over long explanations. Reserve time to verify and finish.")

    if import_available:
        system += "\nTask table inventory: " + dumps([
            {"index": i, "headers": t["headers"], "row_count": len(t["rows"])}
            for i, t in enumerate(task_tables)])
        system += ("\nFor an explicitly requested bulk import, inspect the destination schema, then use "
                   "prepare_task_table_import as your only call to map the full supplied table. "
                   "It dispatches native SQL batches through the ordinary tools; do not retype source rows. "
                   "Verify the final imported count against the source row count.")

    invalid_output = False
    for attempt in range(3):
        remaining = max(0, int(deadline - (time.monotonic() - state["started"]) - 20))
        if remaining < 10:
            return AgentResponse.final(request.request_id,
                "Execution budget reached; remaining requirements are unverified.")
        if state.get("review_mode"):
            if state.get("review_calls", 0) >= 3:
                return AgentResponse.final(request.request_id,
                    "Verification budget reached. Proposed result (not independently confirmed in full): "
                    + state.get("review_proposal", "") + " Remaining checks are unverified.")
            state["review_calls"] = state.get("review_calls", 0) + 1
        model_tools = tools + ([REPAIR_TOOL] if request.benchmark == "mcpmark"
                               and state.get("review_mode") else [])
        client = agent.llm_client
        if isinstance(client, EfficientCourseLLMClient):
            # Routine execution uses low effort. Reserve additional reasoning for
            # an observed failure or a verification pass, not every simple read.
            difficult = (request.benchmark == "deepplanning" or
                         (request.benchmark == "mcpmark" and
                          (feedback_failed or state.get("review_mode"))))
            client.reasoning_effort = "medium" if difficult and not invalid_output and remaining >= 80 else "low"
        messages = fit_messages(system, history, model_tools, int(request.limits.get("model_input_tokens", 64000)))
        # Tighten (never expand) the runner's limit as the wall-clock deadline nears.
        remaining = max(1, int(deadline - (time.monotonic() - state["started"]) - 20))
        call_limits = {**request.limits, "case_timeout_sec": min(int(deadline), remaining)}
        if remaining < 45:
            call_limits["llm_max_attempts"] = 1
        try:
            result = client.chat(messages=messages, tools=model_tools, limits=call_limits)
        except Exception:
            if time.monotonic() - state["started"] >= deadline - 30:
                return AgentResponse.final(request.request_id,
                    "Time budget exhausted. Refer to the confirmed tool results for the completed operations; remaining requirements are unverified.")
            raise
        if result.tool_calls:
            if request.benchmark == "mcpmark" and state.get("review_mode"):
                repairs = [c for c in result.tool_calls if c.name == REPAIR_NAME]
                if repairs:
                    error = ("Request repair alone." if len(result.tool_calls) != 1 else
                             argument_error(repairs[0].arguments, REPAIR_TOOL["function"]["parameters"]))
                    if not error:
                        error = authorize_repair(state, repairs[0].arguments)
                    if error:
                        invalid_output = True
                        history.append({"role": "user", "content": "No repair authorized: " + error})
                    continue
                if any(not read_only_call(c, request.tools) for c in result.tool_calls):
                    invalid_output = True
                    history.append({"role": "user", "content":
                        "No action executed. This is read-only verification. Obtain evidence with a "
                        "read, then use request_task_repair for an observed unmet requirement."})
                    continue
            if import_available and any(c.name == NAME for c in result.tool_calls):
                try:
                    if len(result.tool_calls) != 1:
                        raise ValueError("Use the import helper alone, after inspecting the destination")
                    arguments = result.tool_calls[0].arguments
                    error = argument_error(arguments, TOOL["function"]["parameters"])
                    if error:
                        raise ValueError(error)
                    proposed = prepare_import(task_tables, arguments, state["inspected_tables"])
                    # Keep the whole generated sequence; an interrupted or failed batch
                    # invalidates the queue through the same feedback check as any plan.
                    calls, error = safe_calls(request, proposed)
                    if error or not calls:
                        raise ValueError(error or "No native SQL tool call available")
                    state["bulk_import_started"] = True
                    state["pending"] = [{"tool_name": c.name, "tool_arguments": c.arguments}
                                        for c in proposed[len(calls):]]
                    history.append({"role": "user", "content":
                        "Prepared import of " + str(len(task_tables[arguments["source_table_index"]]["rows"]))
                        + " source rows. Check the final verification count after all batches complete."})
                    return dispatch(request, state, calls)
                except (ValueError, KeyError, TypeError) as exc:
                    invalid_output = True
                    history.append({"role": "user", "content": "No import executed: " + str(exc)})
                    continue
            calls, error = safe_calls(request, result.tool_calls)
            if calls:
                if request.benchmark == "deepplanning" and calls[0]["tool_name"] == "submit_plan" and (
                    "get_cart_info" in names and not cart_verified):
                    state["pending"] = []
                    return dispatch(request, state, [{"tool_name": "get_cart_info", "tool_arguments": {}}])
                state["pending"] = deferred_calls(request, result.tool_calls[len(calls):])
                return dispatch(request, state, calls)
            invalid_output = True
            history.append({"role": "user", "content": "No action executed. Correct your call: " + error
                + " Return ONE small tool call. Split long writes into bounded chunks; do not output a large batch."})
            continue
        content = result.content.strip()
        if not content:
            invalid_output = True
            history.append({"role": "user", "content": "Your response was empty, possibly because reasoning exhausted the output limit. Return ONE concise tool call, with no long plan. Do not restart exploration."})
            continue
        if request.benchmark == "mcpmark" and (
                (state.get("review_mode") and not state.get("review_evidence_steps"))
                or state.get("repair_needs_readback")):
            history.append({"role": "user", "content":
                "Completion is not verified. Read the relevant current state before finishing; "
                "a successful mutation alone does not verify the intended result."})
            continue
        review_remaining = deadline - (time.monotonic() - state["started"])
        if request.benchmark == "mcpmark" and not state.get("review_started") and review_remaining > 65:
            begin_review(state, content)
            state["pending"] = []
            continue
        if request.benchmark == "deepplanning" and "get_cart_info" in agent._tool_names(request):
            if not cart_verified:
                return dispatch(request, state, [{"tool_name": "get_cart_info", "tool_arguments": {}}])
        history.append({"role": "assistant", "content": content})
        if request.benchmark == "tau2_airline" and "respond_to_user" in agent._tool_names(request):
            return AgentResponse.tool_call(request.request_id, "respond_to_user", {"content": content})
        return AgentResponse.final(request.request_id, content)
    return AgentResponse.final(request.request_id, "Unable to produce a valid action; task completion is not confirmed.")

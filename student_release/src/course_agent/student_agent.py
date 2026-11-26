from __future__ import annotations

from typing import Any

from course_agent.protocol import AgentRequest, AgentResponse
from course_agent.runtime import CourseLLMClient
from course_agent.student_tools.engine import solve
from course_agent.student_tools.llm_options import EfficientCourseLLMClient


class StudentAgent:
    """Unified agent with per-context memory and benchmark-specific policies."""

    ##### AGENT INTERFACE ###########################################

    def __init__(self, llm_client: CourseLLMClient | None = None) -> None:
        # An injected client supports offline tests; otherwise initialization
        # is deferred until a model call is needed. State is scoped per case.
        self._llm_client = llm_client
        self._state: dict[str, dict[str, Any]] = {}

    @property
    def llm_client(self) -> CourseLLMClient:
        """Course-provided synchronous LLM client.

        The client applies course timeout, retry, token, and model-call limits.
        The runner and test harness use this property to access the client.
        """

        if self._llm_client is None:
            self._llm_client = EfficientCourseLLMClient()
        return self._llm_client

    def respond(self, request: AgentRequest) -> AgentResponse:
        """Dispatch one runner request to the benchmark-specific solver."""

        handlers = {
            "mcpmark": self.solve_mcpmark,
            "tau2_airline": self.solve_tau2_airline,
            "deepplanning": self.solve_deepplanning,
        }
        response = handlers[request.benchmark](request)
        response.validate()
        return response

    # Each solver returns an AgentResponse containing one tool call, a list
    # of tool calls, or a final answer. Tool names and parameter schemas come
    # from request.tools; the runner enforces call limits and execution order.

    ##### CASE STATE AND TOOL HELPERS #######################################

    def _tool_names(self, request: AgentRequest) -> list[str]:
        """Return available tool names from either supported tool schema style."""

        names: list[str] = []
        for tool in request.tools:
            name = tool.get("name")
            if isinstance(name, str):
                names.append(name)
                continue
            function = tool.get("function")
            if isinstance(function, dict) and isinstance(function.get("name"), str):
                names.append(function["name"])
        return names

    def _case_state(self, request: AgentRequest) -> dict[str, Any]:
        """Mutable memory scoped to one benchmark case/context."""

        key = f"{request.benchmark}:{request.context_id}"
        return self._state.setdefault(key, {})

    ##### BENCHMARK SOLVERS #################################

    def solve_mcpmark(self, request: AgentRequest) -> AgentResponse:
        """Solve filesystem and SQL tasks using the shared bounded agent loop.

        Input contract:
        - ``request.text`` contains the task text.
        - ``request.observation`` contains environment observations and previous
          ``tool_results``.
        - ``request.tools`` contains the available MCP tools for this turn.

        Output contract:
        - Returns a validated ``AgentResponse`` for the runner.
        """

        return solve(self, request)

    def solve_tau2_airline(self, request: AgentRequest) -> AgentResponse:
        """Apply airline policy while maintaining the customer conversation.

        Customer-facing messages use the ``respond_to_user`` tool supplied
        by the environment.
        """

        return solve(self, request)

    def solve_deepplanning(self, request: AgentRequest) -> AgentResponse:
        """Optimize and verify a shopping cart against the supplied constraints.

        Official tasks expose shopping tools. The simplified smoke backend may
        expose ``submit_plan`` only to validate the JSONL protocol.
        """

        return solve(self, request)

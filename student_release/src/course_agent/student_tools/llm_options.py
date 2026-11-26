"""Set a modest reasoning budget while retaining every course runtime check.

The course client's chat implementation still owns authentication, model choice,
timeouts, token caps, attempt accounting and usage logging. Only the optional
GPT-5 reasoning effort is added immediately before the SDK request.
"""
from types import SimpleNamespace
from course_agent.runtime import CourseLLMClient


class _Completions:
    def __init__(self, original, reasoning_effort="low"):
        self.original = original
        self.reasoning_effort = reasoning_effort

    def create(self, **kwargs):
        kwargs.setdefault("reasoning_effort", self.reasoning_effort)
        return self.original.create(**kwargs)


class EfficientCourseLLMClient(CourseLLMClient):
    reasoning_effort = "low"

    @property
    def client(self):
        original = super().client
        return SimpleNamespace(chat=SimpleNamespace(completions=_Completions(
            original.chat.completions, self.reasoning_effort)))

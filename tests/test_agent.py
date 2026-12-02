import json

from tcc.agent import run_agent


class FakeLLM:
    """Replays scripted replies: first a tool call, then the final report."""
    def __init__(self):
        self.replies = [
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "1", "type": "function",
                 "function": {"name": "list_clusters", "arguments": "{}"}}]},
            {"role": "assistant", "content": "report text"},
        ]

    def chat(self, messages, tools=None):
        return self.replies.pop(0), {"model": "fake"}


def test_agent_runs_tool_then_reports():
    outcome = run_agent("task", FakeLLM(), run=lambda name, args: json.dumps({"ok": name}))
    assert outcome["report"] == "report text"
    assert outcome["trace"][0]["tool"] == "list_clusters"
    assert outcome["error"] is None


def test_agent_stops_at_max_steps():
    class Looping(FakeLLM):
        def chat(self, messages, tools=None):
            return self.replies[0], {}
    outcome = run_agent("task", Looping(), run=lambda n, a: "{}", max_steps=3)
    assert outcome["error"] == "max_steps reached"
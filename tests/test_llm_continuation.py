from types import SimpleNamespace

import pytest

from src.config import Settings
from src.generation.llm import SUMMARY_SYSTEM_PROMPT, GeminiLLM


class StreamingModel:
    def __init__(self, segments):
        self.segments = segments
        self.calls = []

    def stream(self, messages):
        self.calls.append(messages)
        yield from self.segments.pop(0)


def chunk(content, finish_reason=None):
    metadata = {"finish_reason": finish_reason} if finish_reason else {}
    return SimpleNamespace(content=content, response_metadata=metadata)


def test_capsule_summary_prompt_requires_turkish_output():
    assert "Write the summary in Turkish" in SUMMARY_SYSTEM_PROMPT


def test_stream_continues_max_token_response_with_same_grounded_context():
    llm = GeminiLLM(Settings(_env_file=None, llm_max_continuations=2))
    model = StreamingModel([
        [chunk("First segment. "), chunk("Still incomplete.", "MAX_TOKENS")],
        [chunk(" Continued."), chunk(" Complete.", "STOP")],
    ])
    llm._llm = model

    events = list(llm.stream("Explain the policy", [{"text": "Policy context", "source": "policy.pdf"}]))

    assert "".join(event["content"] for event in events if event["type"] == "token") == (
        "First segment. Still incomplete. Continued. Complete."
    )
    assert [event["type"] for event in events] == ["token", "token", "continuation", "token", "token", "complete"]
    assert events[-1] == {"type": "complete", "finish_reason": "STOP", "continuations": 1}
    assert len(model.calls) == 2
    assert "Policy context" in model.calls[0][-1].content
    assert "Policy context" in model.calls[1][-1].content
    assert "Still incomplete." in model.calls[1][-1].content


def test_stream_stops_when_the_continuation_limit_is_reached():
    llm = GeminiLLM(Settings(_env_file=None, llm_max_continuations=1))
    model = StreamingModel([
        [chunk("First", "MAX_TOKENS")],
        [chunk(" Second", "MAX_TOKENS")],
    ])
    llm._llm = model

    events = list(llm.stream("Explain", [{"text": "Context", "source": "report.pdf"}]))

    assert len(model.calls) == 2
    assert sum(event["type"] == "continuation" for event in events) == 1
    assert events[-1] == {"type": "complete", "finish_reason": "MAX_TOKENS", "continuations": 1}


def test_stream_does_not_continue_without_a_max_tokens_finish_reason():
    llm = GeminiLLM(Settings(_env_file=None, llm_max_continuations=2))
    model = StreamingModel([[chunk("Partial output")]])
    llm._llm = model

    events = list(llm.stream("Explain", [{"text": "Context", "source": "report.pdf"}]))

    assert len(model.calls) == 1
    assert events[-1] == {"type": "complete", "finish_reason": "UNKNOWN", "continuations": 0}


@pytest.mark.parametrize("finish_reason", ["STOP", "SAFETY"])
def test_stream_does_not_continue_after_normal_or_safety_completion(finish_reason):
    llm = GeminiLLM(Settings(_env_file=None, llm_max_continuations=2))
    model = StreamingModel([[chunk("Complete response", finish_reason)]])
    llm._llm = model

    events = list(llm.stream("Explain", [{"text": "Context", "source": "report.pdf"}]))

    assert len(model.calls) == 1
    assert events[-1] == {"type": "complete", "finish_reason": finish_reason, "continuations": 0}

from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from main import generate_task, validate_output
from schema import TaskOutput, OPENAI_TASK_SCHEMA


VALID_JSON = (
    '{"title":"Finish project",'
    '"description":"Create and test the structured JSON project.",'
    '"priority":"high","completed":false}'
)


def fake_response(content: str):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content)
            )
        ]
    )


class FakeCompletions:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        value = self.responses.pop(0)
        return fake_response(value)


class FakeClient:
    def __init__(self, responses):
        self.completions = FakeCompletions(responses)
        self.chat = SimpleNamespace(completions=self.completions)


def test_model_schema_requires_all_fields_and_rejects_extra_keys():
    assert OPENAI_TASK_SCHEMA["required"] == [
        "title", "description", "priority", "completed"
    ]
    assert OPENAI_TASK_SCHEMA["additionalProperties"] is False
    assert set(OPENAI_TASK_SCHEMA["properties"]) == set(
        OPENAI_TASK_SCHEMA["required"]
    )


def test_valid_json_becomes_typed_data():
    task = validate_output(VALID_JSON)

    assert isinstance(task, TaskOutput)
    assert task.title == "Finish project"
    assert task.priority == "high"
    assert task.completed is False


@pytest.mark.parametrize(
    "bad_json",
    [
        '{"title":"x","description":"Too short","priority":"urgent","completed":false}',
        '{"title":"Valid title","description":"Long enough description","priority":"low","completed":"false"}',
        '{"title":"Valid title","description":"Long enough description","priority":"low","completed":false,"extra":"no"}',
        '{"title":"Valid title","description":"Long enough description","priority":"low"}',
        "this is not JSON",
    ],
)
def test_invalid_json_is_rejected(bad_json):
    with pytest.raises(ValidationError):
        validate_output(bad_json)


def test_model_is_retried_after_invalid_output():
    client = FakeClient(
        [
            '{"title":"x","description":"Too short","priority":"urgent","completed":false}',
            VALID_JSON,
        ]
    )

    result = generate_task("Create a project task", client=client)

    assert result.title == "Finish project"
    assert len(client.completions.calls) == 2
    retry_messages = client.completions.calls[1]["messages"]
    assert any("failed validation" in str(message).lower() for message in retry_messages)


def test_exhausted_retries_raise_instead_of_returning_bad_data():
    client = FakeClient(["not json", "still not json"])

    with pytest.raises(RuntimeError, match="after 2 attempts"):
        generate_task("Create a task", client=client, max_attempts=2)


def test_zero_attempts_are_rejected():
    with pytest.raises(ValueError, match="at least 1"):
        generate_task("Create a task", client=FakeClient([]), max_attempts=0)

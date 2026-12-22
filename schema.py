"""Output contract shared by the model request and local validator."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class TaskOutput(BaseModel):
    """The exact structure the application accepts from the model."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        str_strip_whitespace=True,
    )

    title: str = Field(min_length=3, max_length=80)
    description: str = Field(min_length=10, max_length=500)
    priority: Literal["low", "medium", "high"]
    completed: bool


# OpenAI strict structured outputs accept a subset of JSON Schema.
# Keep this provider-facing schema simple; Pydantic enforces text lengths locally.
OPENAI_TASK_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "description": {"type": "string"},
        "priority": {
            "type": "string",
            "enum": ["low", "medium", "high"],
        },
        "completed": {"type": "boolean"},
    },
    "required": ["title", "description", "priority", "completed"],
    "additionalProperties": False,
}

"""Generate reliable, validated task data with an OpenAI model."""

from __future__ import annotations

import json
import sys
from typing import Literal

from openai import OpenAI
from pydantic import BaseModel, ConfigDict, Field, ValidationError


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


def validate_output(raw_json: str) -> TaskOutput:
    """Parse JSON and reject malformed data or values outside the schema."""
    return TaskOutput.model_validate_json(raw_json, strict=True)


def generate_task(
    prompt: str,
    *,
    client: OpenAI | None = None,
    model: str = "gpt-4o-mini",
    max_attempts: int = 3,
) -> TaskOutput:
    """Ask the model for structured data; retry with validation feedback.

    Returns only a validated TaskOutput. If all attempts fail, raises
    RuntimeError instead of passing untrusted data to the rest of the app.
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")

    api_client = client or OpenAI()
    # OpenAI strict mode supports a subset of JSON Schema. Keep the API schema
    # simple; Pydantic applies stricter length limits locally after generation.
    schema = {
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
    previous_error = ""

    for attempt in range(1, max_attempts + 1):
        messages = [
            {
                "role": "system",
                "content": (
                    "Convert the user's request into one task object. "
                    "Follow the JSON schema exactly. Do not add extra fields."
                ),
            },
            {"role": "user", "content": prompt},
        ]

        if previous_error:
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Your previous response failed validation. "
                        "Correct it and return a complete replacement JSON object. "
                        f"Validation error: {previous_error}"
                    ),
                }
            )

        try:
            response = api_client.chat.completions.create(
                model=model,
                messages=messages,
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "task_output",
                        "strict": True,
                        "schema": schema,
                    },
                },
            )
            content = response.choices[0].message.content
            if not content:
                raise ValueError("The model returned an empty response")

            return validate_output(content)

        except (ValidationError, ValueError) as exc:
            previous_error = str(exc)
            print(
                f"Attempt {attempt}/{max_attempts} failed validation: {exc}",
                file=sys.stderr,
            )

    raise RuntimeError(
        f"Could not get valid task data after {max_attempts} attempts. "
        f"Last error: {previous_error}"
    )


def main() -> None:
    prompt = " ".join(sys.argv[1:]).strip()
    if not prompt:
        prompt = input("Describe the task: ").strip()
    if not prompt:
        raise SystemExit("Please provide a task description.")

    task = generate_task(prompt)
    print(json.dumps(task.model_dump(mode="json"), indent=2))


if __name__ == "__main__":
    main()

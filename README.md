# Structured JSON Output Drill

A small Python example that turns a natural-language request into **typed, validated JSON** using an OpenAI model, Pydantic, and a retry/repair path.

## What it demonstrates

- **Schema:** `schema.py` defines `TaskOutput`, and the API-facing strict JSON Schema defines four required fields: `title`, `description`, `priority`, and `completed`.
- **Validation:** Pydantic locally checks field types, allowed priority values, text lengths, missing keys, and unexpected keys. Invalid JSON is rejected.
- **Retry/repair:** When a response fails local validation, the script makes another model request and includes the validation error. It returns only after validation succeeds.
- **Safe failure:** After the configured number of attempts, the program raises an error rather than returning untrusted data.

The model is also given a strict JSON Schema using the API's structured-output mode. Local Pydantic validation remains the final check.

## Requirements

- Python 3.10+
- An OpenAI API key

## Run locally

1. Clone the repository and enter the project directory.
2. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   # macOS/Linux
   source .venv/bin/activate
   # Windows PowerShell
   .venv\Scripts\Activate.ps1
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Set your API key as an environment variable (do not commit it):

   ```bash
   # macOS/Linux
   export OPENAI_API_KEY="your_api_key_here"
   # Windows PowerShell
   $env:OPENAI_API_KEY="your_api_key_here"
   ```

5. Run the program:

   ```bash
   python main.py "Prepare a presentation about renewable energy"
   ```

   Or run `python main.py` and enter a task when prompted.

## Example output

```json
{
  "title": "Prepare renewable energy presentation",
  "description": "Create a clear presentation explaining major renewable energy sources and their benefits.",
  "priority": "medium",
  "completed": false
}
```

The exact content will depend on the prompt and model response.

## Run tests

The tests use a fake model client, so they do not need an API key or make network requests.

```bash
pytest -q
```

## Design decisions

- A task object is a deliberately small example that makes the schema easy to inspect.
- `priority` is restricted to `low`, `medium`, or `high`.
- `extra="forbid"` rejects additional keys, and strict validation prevents values such as the string `"false"` from being accepted as a boolean.
- Three attempts are used by default. If all fail, the script stops with an explicit error; no program can guarantee success when an external model or API continually fails. The guarantee here is that **the function returns typed valid data or raises an error, never invalid data**.

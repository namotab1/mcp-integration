# MCP Profile Matching

A LangGraph agent that matches resumes to a job description. It reaches files and its database only
through Model Context Protocol (MCP) servers, which speak JSON-RPC 2.0 over stdio.

## Setup (Windows PowerShell)

    python -m venv venv
    .\venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    Copy-Item .env.example .env        # then add your GEMINI_API_KEY
    python scripts/generate_resumes.py
    python cli.py                      # starts both MCP servers itself

To see the server on its own: `python scripts/show_mcp.py`

## Agent and MCP interaction

```mermaid
graph TD
    START([START]) --> parse_jd --> extract_requirements --> search_resumes
    search_resumes --> rank_candidates --> generate_report --> human_feedback
    human_feedback -->|question or action| act
    act --> human_feedback
    human_feedback -->|requirements changed| search_resumes
    human_feedback -->|done| FINISH([END])

    parse_jd -.->|read_file| FS[[filesystem MCP server]]
    search_resumes -.->|index loaded at startup: list_files, batch_process| FS
    act -.->|resume resource, search, write, watch| FS
    act -.->|save_screening, candidate_history| DB[[screening database MCP server]]
    FS --> FILES[(workspace folder)]
    DB --> SQL[(SQLite)]
```

## Filesystem server (`filesystem_mcp_server.py`)

| Kind | Name | Purpose |
|---|---|---|
| Tool | `read_file`, `list_files`, `write_file`, `search_in_file` | The Milestone 1 file tools |
| Tool | `watch_directory` | Files added, changed or removed since a cursor |
| Tool | `batch_process` | Read or search many files; one bad file does not fail the batch |
| Resource | `config://server`, `resumes://list`, `resume://{candidate_id}` | Read-only data |

Actions are tools and read-only data is offered as resources. File problems are tool results marked
`isError`. Unknown methods and resources are JSON-RPC errors with a numeric code.

Configuration (`.env`): `FS_ASSISTANT_ROOT`, `MCP_MAX_BATCH`, `MCP_CONCURRENCY`, `MCP_MAX_WAIT_S`,
`SCREENING_DB`. Paths outside the root folder are refused.

## Database server (`screening_db_mcp_server.py`)

`save_screening` writes a run in one transaction and is idempotent. `candidate_history` and the
`screenings://latest` resource read it back.

## Test scenarios

    python -m pytest -q

| Scenario | File |
|---|---|
| Discovery, resources, errors, batch, watch, raw JSON-RPC | `tests/test_mcp_server.py` |
| New resume detected, ranked and report saved over stdio | `tests/test_agent_mcp.py` |
| Agent using both servers; rollback and duplicate saves | `tests/test_database_mcp.py` |
| Six recruiter conversations | `tests/test_scenarios.py` |

Tests use a scripted LLM, so they need no API key.

## Limitations

- Resumes are synthetic and follow one format. Skills match by exact name.
- `watch_directory` is polled on request, and its cursors are lost when the server restarts.
- The model classifies each message and the graph calls the matching MCP tool; it does not use
  native model tool-calling.
- Only stdio transport is used; there is no authentication or remote deployment.

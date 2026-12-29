"""MCP server exposing the Milestone 1 file tools over JSON-RPC 2.0 (stdio).

Tools: read_file, list_files, write_file, search_in_file, watch_directory, batch_process
Resources: config://server, resumes://list, resume://{candidate_id}

Configuration (environment or .env):
  FS_ASSISTANT_ROOT  folder the server may access (default ./workspace)
  MCP_MAX_BATCH      most files in one batch_process call (default 200)
  MCP_CONCURRENCY    files processed at the same time (default 8)
  MCP_MAX_WAIT_S     longest watch_directory wait in seconds (default 30)

Error handling: file problems are tool results with isError=true and a message starting
with an error type such as "FileNotFound:". Protocol problems (unknown method or
resource) are JSON-RPC errors with a numeric code.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ResourceNotFoundError, ToolError

import fs_tools

load_dotenv(Path(__file__).resolve().parent / ".env")


def setting(name: str, default: int) -> int:
    value = os.getenv(name, "").strip() or str(default)
    if not value.isdigit() or int(value) < 1:
        raise SystemExit(f"{name} must be a positive whole number, not '{value}'.")
    return int(value)


MAX_BATCH = setting("MCP_MAX_BATCH", 200)
CONCURRENCY = setting("MCP_CONCURRENCY", 8)
MAX_WAIT_S = setting("MCP_MAX_WAIT_S", 30)
MAX_CURSORS = 20
POLL_S = 0.5

mcp = MCPServer("resume-filesystem", version="1.0.0", log_level="WARNING")
_snapshots: OrderedDict[str, tuple[str, dict]] = OrderedDict()  # cursor -> (directory, files)


def _checked(result: dict) -> dict[str, Any]:
    """Turn an fs_tools failure result into an MCP tool error."""
    if not result["success"]:
        raise ToolError(f"{result.get('error_type') or 'Error'}: {result['error']}")
    return result


def _listing(directory: str, extension: str | None = None) -> list[dict]:
    try:
        return fs_tools.list_files(directory, extension)
    except fs_tools.ToolError as exc:
        raise ToolError(f"{exc.error_type}: {exc}") from exc


@mcp.tool()
def read_file(filepath: str) -> dict[str, Any]:
    """Read a PDF, DOCX, TXT or MD file inside the workspace."""
    return _checked(fs_tools.read_file(filepath))


@mcp.tool()
def list_files(directory: str = ".", extension: str | None = None) -> dict[str, Any]:
    """List the files in a workspace directory."""
    return {"files": _listing(directory, extension)}


@mcp.tool()
def write_file(filepath: str, content: str, overwrite: bool = False) -> dict[str, Any]:
    """Write a TXT, MD, JSON or CSV file inside the workspace."""
    return _checked(fs_tools.write_file(filepath, content, overwrite=overwrite))


@mcp.tool()
def search_in_file(filepath: str, keyword: str) -> dict[str, Any]:
    """Find a keyword in a file and return the surrounding text."""
    return _checked(fs_tools.search_in_file(filepath, keyword))


def _snapshot(directory: str) -> dict[str, Any]:
    return {f["path"]: (f["modified"], f["size_bytes"]) for f in _listing(directory)}


@mcp.tool()
async def watch_directory(directory: str = "resumes", cursor: str | None = None,
                          wait_seconds: float = 0) -> dict[str, Any]:
    """Report files added, changed or removed since `cursor`.

    Call once without a cursor to start watching, then pass the returned cursor back.
    With wait_seconds, the call waits until something changes or the time is up.
    """
    if cursor is not None and _snapshots.get(cursor, ("",))[0] != directory:
        raise ToolError("InvalidCursor: unknown or expired cursor. Call again without one.")
    current = _snapshot(directory)
    before = _snapshots[cursor][1] if cursor else current
    if cursor:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + min(max(wait_seconds, 0), MAX_WAIT_S)
        while current == before and loop.time() < deadline:
            await asyncio.sleep(POLL_S)
            current = _snapshot(directory)
    new_cursor = uuid.uuid4().hex
    _snapshots[new_cursor] = (directory, current)
    while len(_snapshots) > MAX_CURSORS:
        _snapshots.popitem(last=False)
    return {
        "cursor": new_cursor,
        "added": sorted(current.keys() - before.keys()),
        "changed": sorted(p for p in current.keys() & before.keys() if current[p] != before[p]),
        "removed": sorted(before.keys() - current.keys()),
    }


@mcp.tool()
async def batch_process(filepaths: list[str], operation: Literal["read", "search"] = "read",
                        keyword: str = "") -> dict[str, Any]:
    """Read or search many files at once. One bad file does not fail the batch."""
    if not filepaths or len(filepaths) > MAX_BATCH:
        raise ToolError(f"InvalidArgument: give between 1 and {MAX_BATCH} files.")
    if operation == "search" and not keyword.strip():
        raise ToolError("InvalidArgument: search needs a keyword.")
    gate = asyncio.Semaphore(CONCURRENCY)

    async def one(path: str) -> dict[str, Any]:
        async with gate:
            if operation == "read":
                result = await asyncio.to_thread(fs_tools.read_file, path)
            else:
                result = await asyncio.to_thread(fs_tools.search_in_file, path, keyword)
        return {"path": path, **result}

    results = await asyncio.gather(*(one(p) for p in filepaths))
    failed = sum(not r["success"] for r in results)
    return {"succeeded": len(results) - failed, "failed": failed, "results": results}


@mcp.resource("config://server", mime_type="application/json")
def server_config() -> str:
    """The limits this server is running with."""
    return json.dumps({"root": str(fs_tools.get_root()), "max_batch": MAX_BATCH,
                       "concurrency": CONCURRENCY, "max_wait_seconds": MAX_WAIT_S})


@mcp.resource("resumes://list", mime_type="application/json")
def resume_list() -> str:
    """Every resume file in the workspace."""
    return json.dumps(_listing("resumes"))


@mcp.resource("resume://{candidate_id}", mime_type="text/plain")
def resume(candidate_id: str) -> str:
    """The text of one resume, by candidate id such as C001."""
    if re.fullmatch(r"[A-Za-z0-9_-]+", candidate_id):
        for entry in _listing("resumes"):
            if entry["name"].rsplit(".", 1)[0] == candidate_id:
                return _checked(fs_tools.read_file(entry["path"]))["content"]
    raise ResourceNotFoundError(f"No resume with id '{candidate_id}'.")


if __name__ == "__main__":
    mcp.run("stdio")

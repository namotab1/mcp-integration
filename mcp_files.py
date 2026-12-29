"""Synchronous MCP client for the filesystem server, used by the (synchronous) agent.

The async MCP session lives on a background event loop, so one connection is reused.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

from anyio.from_thread import start_blocking_portal
from mcp import Client, StdioServerParameters

SERVER = Path(__file__).resolve().parent / "filesystem_mcp_server.py"
DB_SERVER = SERVER.with_name("screening_db_mcp_server.py")


def stdio_server(script: Path = SERVER) -> StdioServerParameters:
    return StdioServerParameters(command=sys.executable, args=[str(script)], env=dict(os.environ))


class McpFiles:
    def __init__(self, target: Any = None, timeout: float = 60):
        """target: server parameters (default: start the server over stdio) or an MCPServer."""
        self.target = target if target is not None else stdio_server()
        self.timeout = timeout

    def __enter__(self) -> "McpFiles":
        self._portal_context = start_blocking_portal()
        self._portal = self._portal_context.__enter__()
        try:
            self._session = self._portal.wrap_async_context_manager(
                Client(self.target, read_timeout_seconds=self.timeout))
            self._client = self._session.__enter__()
        except BaseException:
            self._portal_context.__exit__(*sys.exc_info())
            raise
        return self

    def __exit__(self, *exc) -> None:
        try:
            self._session.__exit__(*exc)
        finally:
            self._portal_context.__exit__(*exc)

    def _tool(self, name: str, **arguments) -> dict:
        result = self._portal.call(self._client.call_tool, name, arguments)
        if result.is_error:
            raise ValueError(result.content[0].text)
        return result.structured_content

    def resource(self, uri: str) -> str:
        return self._portal.call(self._client.read_resource, uri).contents[0].text

    def list_files(self, directory: str) -> list[dict]:
        return self._tool("list_files", directory=directory)["files"]

    def read_file(self, path: str) -> str:
        return self._tool("read_file", filepath=path)["content"]

    def search_in_file(self, path: str, keyword: str) -> list[dict]:
        return self._tool("search_in_file", filepath=path, keyword=keyword)["matches"]

    def write_file(self, path: str, content: str) -> str:
        return self._tool("write_file", filepath=path, content=content, overwrite=True)["filepath"]

    def read_many(self, paths: list[str]) -> list[dict]:
        size = json.loads(self.resource("config://server"))["max_batch"]
        results = []
        for start in range(0, len(paths), size):
            results += self._tool("batch_process", filepaths=paths[start:start + size])["results"]
        return results

    def watch(self, cursor: str | None = None) -> dict:
        return self._tool("watch_directory", directory="resumes", cursor=cursor)


class McpDb(McpFiles):
    """Client for the second MCP server, the screening database."""

    def __init__(self, target: Any = None, timeout: float = 60):
        super().__init__(target if target is not None else stdio_server(DB_SERVER), timeout)

    def save_screening(self, requirements: dict, results: list[dict]) -> dict:
        return self._tool("save_screening", requirements=requirements, results=results)

    def history(self, candidate_id: str) -> list[dict]:
        return self._tool("candidate_history", candidate_id=candidate_id)["history"]

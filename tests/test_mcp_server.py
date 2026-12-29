"""The server through a real MCP client, and through raw JSON-RPC 2.0 over stdio."""
import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from mcp import Client, MCPError

import filesystem_mcp_server as server
import fs_tools


@pytest.fixture(autouse=True)
def workspace(tmp_path):
    fs_tools.set_root(tmp_path)
    (tmp_path / "resumes").mkdir()
    (tmp_path / "resumes" / "C001.txt").write_text("Name: John\nSkills: React", encoding="utf-8")
    yield tmp_path
    fs_tools.set_root(None)


def session(work):
    async def run():
        async with Client(server.mcp) as client:
            return await work(client)
    return asyncio.run(run())


def call(name, **arguments):
    return session(lambda c: c.call_tool(name, arguments))


def test_discovery_lists_tools_and_resources():
    async def work(c):
        return (await c.list_tools(), await c.list_resources(), await c.list_resource_templates())
    tools, resources, templates = session(work)
    assert {t.name for t in tools.tools} == {"read_file", "list_files", "write_file", "search_in_file",
                                             "watch_directory", "batch_process"}
    assert {str(r.uri) for r in resources.resources} == {"config://server", "resumes://list"}
    assert [t.uri_template for t in templates.resource_templates] == ["resume://{candidate_id}"]


def test_read_resume_resource():
    result = session(lambda c: c.read_resource("resume://C001"))
    assert result.contents[0].text.startswith("Name: John")


def test_missing_resource_is_a_json_rpc_error():
    async def work(c):
        # Caught inside the session: leaving it would wrap the error in an ExceptionGroup.
        with pytest.raises(MCPError) as caught:
            await c.read_resource("resume://C999")
        return caught.value.code
    assert session(work) == -32602


@pytest.mark.parametrize("path, kind", [("resumes/none.txt", "FileNotFound"), ("../secret.txt", "PathOutsideWorkspace")])
def test_file_problems_are_tool_errors(path, kind):
    result = call("read_file", filepath=path)
    assert result.is_error and kind in result.content[0].text


def test_write_refuses_to_overwrite(workspace):
    assert not call("write_file", filepath="reports/a.md", content="one").is_error
    assert call("write_file", filepath="reports/a.md", content="two").is_error
    assert (workspace / "reports" / "a.md").read_text() == "one"


def test_batch_keeps_going_past_a_bad_file():
    data = call("batch_process", filepaths=["resumes/C001.txt", "resumes/none.txt"]).structured_content
    assert (data["succeeded"], data["failed"]) == (1, 1)
    assert data["results"][0]["content"].startswith("Name: John")


def test_batch_limit(monkeypatch):
    monkeypatch.setattr(server, "MAX_BATCH", 1)
    assert call("batch_process", filepaths=["a", "b"]).is_error


def test_watch_reports_new_and_removed_files(workspace):
    first = call("watch_directory").structured_content
    assert first["added"] == []
    (workspace / "resumes" / "C002.txt").write_text("new", encoding="utf-8")
    second = call("watch_directory", cursor=first["cursor"]).structured_content
    assert second["added"] == ["resumes/C002.txt"]
    (workspace / "resumes" / "C001.txt").unlink()
    third = call("watch_directory", cursor=second["cursor"]).structured_content
    assert third["added"] == [] and third["removed"] == ["resumes/C001.txt"]


def test_watch_rejects_unknown_cursor():
    assert call("watch_directory", cursor="nope").is_error


def test_raw_json_rpc_over_stdio(workspace):
    init = {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "raw", "version": "1"}}
    process = subprocess.Popen(
        [sys.executable, str(Path(server.__file__))], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        text=True, encoding="utf-8", env={**os.environ, "FS_ASSISTANT_ROOT": str(workspace)})

    def send(message):
        process.stdin.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
        process.stdin.flush()
        if "id" in message:
            return json.loads(process.stdout.readline())

    try:
        hello = send({"id": 1, "method": "initialize", "params": init})
        assert hello["jsonrpc"] == "2.0" and hello["id"] == 1
        send({"method": "notifications/initialized"})
        assert len(send({"id": 2, "method": "tools/list"})["result"]["tools"]) == 6
        assert send({"id": 3, "method": "no/such/method"})["error"]["code"] == -32601
    finally:
        process.stdin.close()
        process.wait(timeout=10)


def test_cursor_only_works_for_its_own_directory_and_detects_changes(workspace):
    cursor = call("watch_directory").structured_content["cursor"]
    assert call("watch_directory", directory=".", cursor=cursor).is_error
    (workspace / "resumes" / "C001.txt").write_text("Name: John\nSkills: React, Docker", encoding="utf-8")
    assert call("watch_directory", cursor=cursor).structured_content["changed"] == ["resumes/C001.txt"]

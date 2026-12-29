"""Show the MCP server for the demo: discovery, resources, batch, errors and raw JSON-RPC."""
import asyncio
import json
import subprocess
import sys
from pathlib import Path

from mcp import Client, MCPError, StdioServerParameters

SERVER = str(Path(__file__).resolve().parents[1] / "filesystem_mcp_server.py")


async def client_demo():
    async with Client(StdioServerParameters(command=sys.executable, args=[SERVER])) as c:
        print("Protocol:", c.protocol_version)
        print("Tools:", [t.name for t in (await c.list_tools()).tools])
        print("Resources:", [str(r.uri) for r in (await c.list_resources()).resources])
        print("Templates:", [t.uri_template for t in (await c.list_resource_templates()).resource_templates])
        print("Config:", (await c.read_resource("config://server")).contents[0].text)
        files = [f"resumes/C{i:03d}.txt" for i in range(1, 6)] + ["resumes/missing.txt"]
        data = (await c.call_tool("batch_process", {"filepaths": files})).structured_content
        print(f"Batch: {data['succeeded']} succeeded, {data['failed']} failed")
        error = await c.call_tool("read_file", {"filepath": "../secret.txt"})
        print("Tool error:", error.content[0].text[:90])
        try:
            await c.read_resource("resume://C999")
        except MCPError as exc:
            print("Protocol error:", exc.code, exc)


def raw_demo():
    process = subprocess.Popen([sys.executable, SERVER], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               text=True, encoding="utf-8")

    def send(message, reply=True):
        line = json.dumps({"jsonrpc": "2.0", **message})
        print("\n-->", line)
        process.stdin.write(line + "\n")
        process.stdin.flush()
        if reply:
            print("<--", process.stdout.readline().strip()[:300])

    send({"id": 1, "method": "initialize", "params": {
        "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "raw", "version": "1"}}})
    send({"method": "notifications/initialized"}, reply=False)
    send({"id": 2, "method": "no/such/method"})
    process.stdin.close()
    process.wait(timeout=10)


if __name__ == "__main__":
    asyncio.run(client_demo())
    raw_demo()

"""
=================================================
MCP CLIENT
=================================================

This script connects to an MCP server (mcp_server.py),
sends requests, and prints responses.

Use this to:
- Call vector search
- Read memory
- Write memory
- (Optionally) call agent tools

Works with stdio-based MCP servers.
"""

import subprocess
import json
import sys
import threading
import time


# =================================================
# 1. Start MCP Server as Subprocess
# =================================================

SERVER_CMD = ["python", "app.py"]

process = subprocess.Popen(
    SERVER_CMD,
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    text=True,
    bufsize=1,
)


# =================================================
# 2. Utility: Send MCP Request
# =================================================

def send_mcp_request(payload: dict) -> dict:
    """
    Sends a JSON-RPC request to the MCP server
    and returns the parsed response.
    """
    if process.stdin is None or process.stdout is None:
        raise RuntimeError("MCP server process not running")

    # Send request
    process.stdin.write(json.dumps(payload) + "\n")
    process.stdin.flush()

    # Read response
    response_line = process.stdout.readline()
    return json.loads(response_line)


# =================================================
# 3. List Available Tools
# =================================================

print("\n=== MCP TOOLS AVAILABLE ===")
tools = send_mcp_request({
    "method": "tools/list"
})
print(json.dumps(tools, indent=2))


# =================================================
# 4. Ask a Question (Vector RAG)
# =================================================

question = "Explain LangGraph and how it differs from LangChain"

print("\n=== VECTOR SEARCH ===")
vector_result = send_mcp_request({
    "method": "tools/call",
    "params": {
        "name": "vector_search",
        "arguments": question
    }
})
print(vector_result["result"])


# =================================================
# 5. Read Memory (Before Learning)
# =================================================

print("\n=== MEMORY (BEFORE) ===")
memory_before = send_mcp_request({
    "method": "tools/call",
    "params": {
        "name": "memory_read",
        "arguments": ""
    }
})
print(memory_before["result"])


# =================================================
# 6. Write Memory (Simulate Learning)
# =================================================

print("\n=== MEMORY WRITE ===")
memory_write = send_mcp_request({
    "method": "tools/call",
    "params": {
        "name": "memory_write",
        "arguments": (
            "LangGraph is a low-level orchestration framework for "
            "stateful, long-running LLM agents, while LangChain provides "
            "higher-level abstractions built on top of LangGraph."
        )
    }
})
print(memory_write["result"])


# =================================================
# 7. Read Memory (After Learning)
# =================================================

print("\n=== MEMORY (AFTER) ===")
memory_after = send_mcp_request({
    "method": "tools/call",
    "params": {
        "name": "memory_read",
        "arguments": ""
    }
})
print(memory_after["result"])


# =================================================
# 8. Shutdown
# =================================================

print("\nShutting down MCP server...")
process.terminate()
process.wait()
# l23-mcp: local stdio MCP server for L23 Music Studio

Lets Claude Desktop / Claude Code plan, submit and follow music jobs on the local backend.
It talks only to the loopback backend HTTP API. No shell, no file paths, no consent grants, no audio bytes.

## SDK
- Official MCP Python SDK `mcp==2.3.0` (PyPI latest stable on 2026-12-17; licence MIT; Python >=3.10). Pinned exactly in `pyproject.toml`.
- API used (verified by import, 2.x names): `mcp.server.MCPServer` (`@tool/@resource/@prompt`, `.run("stdio")`), `mcp.Client(server)` in-memory for tests. Not the 1.x `FastMCP`.

## Setup
    uv sync            # creates source/mcp/.venv (uv at C:\Users\saif\AppData\Local\Microsoft\WinGet\Packages\astral-sh.uv_Microsoft.Winget.Source_8wekyb3d8bbwe\uv.exe)
    .venv\Scripts\python -m pytest

Env: `L23_API_URL` (default `http://127.0.0.1:9000`, the backend's `run.bat` port; must be loopback), `L23_API_TOKEN` (optional, sent as `X-L23-Token`).

## Register with Claude Code (run it yourself; this repo never does)
    claude mcp add l23-music-studio --scope user --env L23_API_URL=http://127.0.0.1:9000 -- "E:\SUNOMUSIC\source\mcp\.venv\Scripts\python.exe" -m l23_mcp.server

For Claude Desktop copy `claude_config_example.json` into its config and replace the placeholders. Keep the token out of Git.

## Tools
system_capabilities, engines_list, library_search(query,limit,cursor), projects_list, plan_job(task,project_id,parameters),
submit_job(plan_id,idempotency_key,expected_hash?), job_status, job_cancel, job_artifacts, job_list(project_id).
Resources: `l23://capabilities`, `l23://jobs/{id}/status`. Prompts: `jazz_cover`, `ad_cue`, `bengali_lyric_draft`.
Voice use, training and export plans return `needs_desktop_approval` and are never submitted. See `docs/MCP_DESIGN.md`.

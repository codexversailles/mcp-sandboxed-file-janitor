from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from file_janitor.chaos_drive_gen import build_chaos_drive
from file_janitor.mcp_server import create_mcp_server


def _decode_tool_result(result: Any) -> dict[str, Any]:
    if isinstance(result, dict):
        return result
    if hasattr(result, "structuredContent") and result.structuredContent:
        return dict(result.structuredContent)
    if hasattr(result, "content") and result.content:
        first = result.content[0]
        if hasattr(first, "text"):
            return json.loads(first.text)
    raise AssertionError(f"Unexpected MCP call_tool result: {result!r}")


def test_mcp_server_v2_registers_and_executes_3_tiers(tmp_path: Path) -> None:
    sandbox = tmp_path / "chaos"
    build_chaos_drive(sandbox, force=True)
    srv = create_mcp_server(sandbox, prefer_neural_command=False, enable_onnx_router=False)

    async def _run() -> None:
        tools = await srv.list_tools()
        names = {t.name for t in tools}
        expected = {
            "refresh_index",
            "search_files",
            "find_duplicates",
            "inspect_document",
            "propose_command_plan",
            "propose_sort_plan",
            "propose_dedup_plan",
            "apply_manifest",
            "undo_transaction",
            "list_journal",
        }
        assert expected.issubset(names)

        scan = _decode_tool_result(await srv.call_tool("refresh_index", {"subpath": "."}))
        assert scan["ok"] is True
        assert scan["tier"] == "read"
        assert scan["total_files"] >= 18

        bad_inspect = _decode_tool_result(
            await srv.call_tool("inspect_document", {"rel_path": "../../outside.txt"})
        )
        assert bad_inspect["ok"] is False
        assert bad_inspect["error_code"] == "path_escape"

        search = _decode_tool_result(
            await srv.call_tool("search_files", {"query": "delayed freight audit", "top_k": 3})
        )
        assert search["ok"] is True
        assert len(search["hits"]) >= 1

        plan = _decode_tool_result(
            await srv.call_tool(
                "propose_command_plan",
                {"command": "move Acceptance-letter.docx to Archive"},
            )
        )
        assert plan["ok"] is True
        assert plan["tier"] == "plan"
        assert plan["manifest"] is not None
        mid = plan["manifest"]["manifest_id"]
        mhash = plan["manifest"]["manifest_sha256"]

        bad_apply = _decode_tool_result(
            await srv.call_tool(
                "apply_manifest", {"manifest_id": mid, "expected_sha256": "deadbeef" * 8}
            )
        )
        assert bad_apply["ok"] is False
        assert bad_apply["error_code"] == "hash_mismatch"

        good_apply = _decode_tool_result(
            await srv.call_tool(
                "apply_manifest", {"manifest_id": mid, "expected_sha256": mhash}
            )
        )
        assert good_apply["ok"] is True
        tx_id = good_apply["tx_id"]

        undo = _decode_tool_result(await srv.call_tool("undo_transaction", {"tx_id": tx_id}))
        assert undo["ok"] is True
        assert undo["restored_count"] == 1

        journal = _decode_tool_result(await srv.call_tool("list_journal", {"limit": 5}))
        assert journal["ok"] is True
        assert journal["entries"][0]["status"] == "ROLLED_BACK"

    asyncio.run(_run())

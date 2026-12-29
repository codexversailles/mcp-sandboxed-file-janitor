from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

from file_janitor.journal import ManifestError
from file_janitor.ntfs_guard import SandboxSecurityError
from file_janitor.planner import FileJanitorEngine


def create_mcp_server(
    sandbox_root: Path | str,
    *,
    prefer_neural_command: bool = True,
    enable_onnx_router: bool = True,
) -> MCPServer:
    engine = FileJanitorEngine(
        sandbox_root,
        prefer_neural_command=prefer_neural_command,
        enable_onnx_router=enable_onnx_router,
    )
    server = MCPServer(
        name="mcp-sandboxed-file-janitor",
        instructions=(
            "Local zero-weights file janitor enforcing 3-tier safety: "
            "Tier 1 Read tools never modify files; Tier 2 Plan tools emit content-hashed "
            "dry-run manifests; Tier 3 apply_manifest requires the exact manifest_sha256 "
            "and logs every move into an atomic SQLite Undo Journal."
        ),
    )

    @server.tool()
    def refresh_index(subpath: str = ".") -> dict[str, Any]:
        try:
            m = engine.refresh_index(subpath=subpath)
            return {
                "ok": True,
                "tier": "read",
                "total_files": m.total_files,
                "indexed_new_or_changed": m.indexed_new_or_changed,
                "unchanged_skipped": m.unchanged_skipped,
                "removed_files": m.removed_files,
                "skipped_lock_files": m.skipped_lock_files,
                "skipped_reparse_points": m.skipped_reparse_points,
                "elapsed_ms": round(m.elapsed_ms, 3),
                "db_size_kb": round(m.db_size_kb, 2),
            }
        except (SandboxSecurityError, FileNotFoundError) as exc:
            code = exc.code if isinstance(exc, SandboxSecurityError) else "not_found"
            return {"ok": False, "tier": "read", "error_code": code, "error": str(exc)}

    @server.tool()
    def search_files(query: str, top_k: int = 5) -> dict[str, Any]:
        resp = engine.search_files(query, top_k=max(1, min(int(top_k), 20)))
        return {
            "ok": True,
            "tier": "read",
            "query": resp.query,
            "fast_path_used": resp.fast_path_used,
            "embedder_mode": resp.embedder_mode,
            "elapsed_ms": round(resp.elapsed_ms, 3),
            "hits": [
                {
                    "rel_path": h.rel_path,
                    "title": h.title,
                    "heading_path": h.heading_path,
                    "score": h.score,
                    "snippet": h.snippet,
                }
                for h in resp.hits
            ],
        }

    @server.tool()
    def find_duplicates(subpath: str = ".") -> dict[str, Any]:
        try:
            report = engine.find_duplicates(subpath=subpath)
            return {
                "ok": True,
                "tier": "read",
                "exact_pairs": report.exact_pairs,
                "near_pairs": report.near_pairs,
                "partial_pairs": report.partial_pairs,
                "template_siblings_blocked": report.template_siblings_blocked,
                "clusters": [
                    {
                        "primary_path": c.primary_path,
                        "duplicate_paths": list(c.duplicate_paths),
                        "relation": c.relation,
                        "reason": c.reason,
                    }
                    for c in report.clusters
                ],
            }
        except (SandboxSecurityError, FileNotFoundError) as exc:
            code = exc.code if isinstance(exc, SandboxSecurityError) else "not_found"
            return {"ok": False, "tier": "read", "error_code": code, "error": str(exc)}

    @server.tool()
    def inspect_document(rel_path: str, min_confidence: float = 0.70) -> dict[str, Any]:
        try:
            res = engine.inspect_document(rel_path, min_confidence=float(min_confidence))
            d = res.decision
            return {
                "ok": True,
                "tier": "read",
                "rel_path": res.rel_path,
                "size_bytes": res.size_bytes,
                "raw_bytes": res.raw_bytes,
                "clean_bytes": res.clean_bytes,
                "bytes_saved_pct": res.bytes_saved_pct,
                "category": d.category,
                "iso_date": d.iso_date,
                "confidence": d.confidence,
                "needs_review": d.needs_review,
                "proposed_rel_path": d.proposed_rel_path,
                "backend_mode": d.backend_mode,
            }
        except (SandboxSecurityError, FileNotFoundError) as exc:
            code = exc.code if isinstance(exc, SandboxSecurityError) else "not_found"
            return {"ok": False, "tier": "read", "error_code": code, "error": str(exc)}

    @server.tool()
    def propose_command_plan(command: str) -> dict[str, Any]:
        res = engine.propose_command_plan(command)
        return {
            "ok": True,
            "tier": "plan",
            "tool": res.parse.tool,
            "args": res.parse.args,
            "resolved_source_path": res.parse.resolved_source_path,
            "tool_confidence": res.parse.tool_confidence,
            "backend_mode": res.parse.backend_mode,
            "manifest": res.manifest.model_dump() if res.manifest is not None else None,
            "preview": res.preview_payload,
        }

    @server.tool()
    def propose_sort_plan(
        subpath: str = ".",
        min_confidence: float = 0.70,
        include_review_queue: bool = False,
    ) -> dict[str, Any]:
        try:
            res = engine.propose_sort_plan(
                subpath=subpath,
                min_confidence=float(min_confidence),
                include_review_queue=bool(include_review_queue),
            )
            return {
                "ok": True,
                "tier": "plan",
                "total_inspected": len(res.decisions),
                "held_for_review": res.held_for_review,
                "skipped_unchanged": res.skipped_unchanged,
                "manifest": res.manifest.model_dump() if res.manifest is not None else None,
            }
        except (SandboxSecurityError, FileNotFoundError) as exc:
            code = exc.code if isinstance(exc, SandboxSecurityError) else "not_found"
            return {"ok": False, "tier": "plan", "error_code": code, "error": str(exc)}

    @server.tool()
    def propose_dedup_plan(subpath: str = ".") -> dict[str, Any]:
        try:
            res = engine.propose_dedup_quarantine_plan(subpath=subpath)
            return {
                "ok": True,
                "tier": "plan",
                "template_siblings_blocked": res.report.template_siblings_blocked,
                "clusters_found": len(res.report.clusters),
                "manifest": res.manifest.model_dump() if res.manifest is not None else None,
            }
        except (SandboxSecurityError, FileNotFoundError) as exc:
            code = exc.code if isinstance(exc, SandboxSecurityError) else "not_found"
            return {"ok": False, "tier": "plan", "error_code": code, "error": str(exc)}

    @server.tool()
    def apply_manifest(manifest_id: str, expected_sha256: str) -> dict[str, Any]:
        try:
            receipt = engine.apply_manifest(manifest_id, expected_sha256)
            return {
                "ok": True,
                "tier": "execute",
                "tx_id": receipt.tx_id,
                "manifest_id": receipt.manifest_id,
                "moved_count": receipt.moved_count,
                "operations": receipt.operations,
                "elapsed_ms": round(receipt.elapsed_ms, 3),
            }
        except (ManifestError, SandboxSecurityError) as exc:
            return {"ok": False, "tier": "execute", "error_code": exc.code, "error": str(exc)}

    @server.tool()
    def undo_transaction(tx_id: str) -> dict[str, Any]:
        try:
            receipt = engine.undo_transaction(tx_id)
            return {
                "ok": True,
                "tier": "execute",
                "tx_id": receipt.tx_id,
                "restored_count": receipt.restored_count,
                "operations": receipt.operations,
                "elapsed_ms": round(receipt.elapsed_ms, 3),
            }
        except (ManifestError, SandboxSecurityError) as exc:
            return {"ok": False, "tier": "execute", "error_code": exc.code, "error": str(exc)}

    @server.tool()
    def list_journal(limit: int = 20) -> dict[str, Any]:
        return {
            "ok": True,
            "tier": "read",
            "entries": engine.list_journal(limit=max(1, min(int(limit), 100))),
        }

    return server


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MCP v2 Sandboxed File Janitor server")
    parser.add_argument("--root", type=str, required=True, help="Sandbox root directory")
    parser.add_argument("--no-neural", action="store_true", help="Use rule-only command parser")
    parser.add_argument("--no-onnx", action="store_true", help="Use TF-IDF router without ONNX")
    args = parser.parse_args()
    srv = create_mcp_server(
        args.root,
        prefer_neural_command=not args.no_neural,
        enable_onnx_router=not args.no_onnx,
    )
    srv.run(transport="stdio")


if __name__ == "__main__":
    main()

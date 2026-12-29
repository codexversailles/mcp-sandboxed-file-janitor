from __future__ import annotations

import csv
from dataclasses import dataclass
import os
from pathlib import Path
import secrets
from typing import Any

from file_janitor.command_bridge import CommandBrainBridge, CommandParseResult
from file_janitor.dedup_engine import DedupReport, detect_duplicates
from file_janitor.extractor import extract_document
from file_janitor.index_store import SandboxIndexStore, ScanMetrics, SearchResponse
from file_janitor.journal import (
    DryRunManifest,
    ExecutionReceipt,
    PlannedOperation,
    UndoJournalManager,
    UndoReceipt,
)
from file_janitor.ntfs_guard import (
    compute_file_sha256,
    safe_resolve_under_root,
    validate_relative_path,
)
from file_janitor.router_bridge import DocumentRouterBridge, RouteDecision


@dataclass(frozen=True)
class InspectResult:
    rel_path: str
    size_bytes: int
    raw_bytes: int
    clean_bytes: int
    bytes_saved_pct: float
    decision: RouteDecision


@dataclass(frozen=True)
class CommandPlanResult:
    command: str
    parse: CommandParseResult
    manifest: DryRunManifest | None
    preview_payload: dict[str, Any]


@dataclass(frozen=True)
class BatchSortPlanResult:
    decisions: list[RouteDecision]
    manifest: DryRunManifest | None
    skipped_unchanged: int
    held_for_review: int
    csv_path: str | None


@dataclass(frozen=True)
class DedupPlanResult:
    report: DedupReport
    manifest: DryRunManifest | None


def _allocate_unique_dest(
    root: Path,
    desired_rel: str,
    reserved: set[str],
    *,
    allow_quarantine: bool = False,
) -> str:
    norm_rel, abs_path = safe_resolve_under_root(
        root, desired_rel, allow_internal=False, allow_quarantine=allow_quarantine
    )
    key = os.path.normcase(norm_rel)
    if not abs_path.exists() and key not in reserved:
        reserved.add(key)
        return norm_rel

    parent = norm_rel.rsplit("/", 1)[0] if "/" in norm_rel else ""
    name = norm_rel.rsplit("/", 1)[-1]
    stem = Path(name).stem
    suffix = Path(name).suffix
    for idx in range(1, 500):
        cand_name = f"{stem}_dup{idx}{suffix}"
        cand_rel = f"{parent}/{cand_name}" if parent else cand_name
        cand_norm, cand_abs = safe_resolve_under_root(
            root, cand_rel, allow_internal=False, allow_quarantine=allow_quarantine
        )
        cand_key = os.path.normcase(cand_norm)
        if not cand_abs.exists() and cand_key not in reserved:
            reserved.add(cand_key)
            return cand_norm
    raise RuntimeError(f"Could not allocate unique destination path for {desired_rel}")


class FileJanitorEngine:
    def __init__(
        self,
        root: Path | str,
        *,
        svd_dir: Path | str | None = None,
        router_repo_dir: Path | str | None = None,
        action_repo_dir: Path | str | None = None,
        prefer_neural_command: bool = True,
        enable_onnx_router: bool = True,
    ) -> None:
        self.store = SandboxIndexStore(root, svd_dir=svd_dir)
        self.root = self.store.root
        self.router = DocumentRouterBridge(
            router_repo_dir=router_repo_dir,
            enable_onnx_ensemble=enable_onnx_router,
        )
        self.command_brain = CommandBrainBridge(
            action_repo_dir=action_repo_dir,
            prefer_neural=prefer_neural_command,
        )
        self.journal = UndoJournalManager(self.store)

    def refresh_index(self, subpath: str = ".") -> ScanMetrics:
        return self.store.refresh_index(subpath=subpath)

    def search_files(self, query: str, *, top_k: int = 5) -> SearchResponse:
        if not self.store.list_inventory_paths("."):
            self.store.refresh_index(".")
        return self.store.search_files(query, top_k=top_k)

    def find_duplicates(self, subpath: str = ".") -> DedupReport:
        self.store.refresh_index(subpath)
        items = self.store.load_dedup_items(subpath)
        return detect_duplicates(items)

    def inspect_document(
        self,
        rel_path: str,
        *,
        min_confidence: float = 0.70,
    ) -> InspectResult:
        norm_rel, abs_path = safe_resolve_under_root(self.root, rel_path)
        if not abs_path.exists() or not abs_path.is_file():
            raise FileNotFoundError(f"File not found inside sandbox: {norm_rel}")
        doc = extract_document(abs_path, norm_rel)
        decision = self.router.route_document(
            old_rel_path=norm_rel,
            text=doc.cleaned_text,
            paragraphs=doc.paragraphs if doc.paragraphs else None,
            boxes=doc.boxes if doc.boxes else None,
            min_confidence=min_confidence,
        )
        saved_pct = (
            max(0.0, (1.0 - (doc.clean_bytes / max(doc.raw_bytes, 1))) * 100.0)
            if doc.raw_bytes > 0
            else 0.0
        )
        return InspectResult(
            rel_path=norm_rel,
            size_bytes=abs_path.stat().st_size,
            raw_bytes=doc.raw_bytes,
            clean_bytes=doc.clean_bytes,
            bytes_saved_pct=round(saved_pct, 2),
            decision=decision,
        )

    def propose_command_plan(self, command: str) -> CommandPlanResult:
        self.store.refresh_index(".")
        candidates = self.store.retrieve_command_candidates(command)
        parse = self.command_brain.parse_command(command, candidates)

        if parse.tool == "propose_move" and parse.resolved_source_path is not None:
            src_rel, src_abs = safe_resolve_under_root(self.root, parse.resolved_source_path)
            target_folder = validate_relative_path(parse.args["target_folder"])
            desired_dest = f"{target_folder}/{Path(src_rel).name}"
            if os.path.normcase(src_rel) == os.path.normcase(desired_dest):
                return CommandPlanResult(
                    command=command,
                    parse=parse,
                    manifest=None,
                    preview_payload={"note": "File is already inside the requested folder."},
                )
            reserved: set[str] = set()
            final_dest = _allocate_unique_dest(self.root, desired_dest, reserved)
            st = src_abs.stat()
            op = PlannedOperation(
                op="MOVE",
                old_rel_path=src_rel,
                new_rel_path=final_dest,
                sha256_before=compute_file_sha256(src_abs),
                size_bytes=int(st.st_size),
                mtime_ns=int(st.st_mtime_ns),
                reason=f"command_move:{parse.backend_mode}",
                confidence=parse.tool_confidence,
            )
            manifest = self.journal.save_manifest("command_move", [op])
            return CommandPlanResult(
                command=command,
                parse=parse,
                manifest=manifest,
                preview_payload={"proposed_move": op.model_dump()},
            )

        if parse.tool == "search_files":
            query = parse.args.get("query", command)
            resp = self.store.search_files(query, top_k=5)
            return CommandPlanResult(
                command=command,
                parse=parse,
                manifest=None,
                preview_payload={
                    "search_hits": [
                        {
                            "rel_path": h.rel_path,
                            "score": h.score,
                            "heading_path": h.heading_path,
                        }
                        for h in resp.hits
                    ],
                    "fast_path_used": resp.fast_path_used,
                    "elapsed_ms": round(resp.elapsed_ms, 3),
                },
            )

        if parse.tool == "flag_dups":
            folder = parse.args.get("folder", ".")
            try:
                safe_resolve_under_root(self.root, folder, allow_dot=True)
                report = self.find_duplicates(folder)
            except (ValueError, FileNotFoundError):
                report = self.find_duplicates(".")
            return CommandPlanResult(
                command=command,
                parse=parse,
                manifest=None,
                preview_payload={
                    "duplicate_clusters": [
                        {
                            "primary": c.primary_path,
                            "duplicates": list(c.duplicate_paths),
                            "relation": c.relation,
                        }
                        for c in report.clusters
                    ],
                    "template_siblings_blocked": report.template_siblings_blocked,
                },
            )

        return CommandPlanResult(
            command=command,
            parse=parse,
            manifest=None,
            preview_payload={"abstention_reason": parse.args.get("reason", "unknown")},
        )

    def propose_sort_plan(
        self,
        subpath: str = ".",
        *,
        min_confidence: float = 0.70,
        include_review_queue: bool = False,
        csv_out: Path | str | None = None,
    ) -> BatchSortPlanResult:
        self.store.refresh_index(subpath)
        paths = self.store.list_inventory_paths(subpath)
        decisions: list[RouteDecision] = []
        operations: list[PlannedOperation] = []
        reserved: set[str] = set()
        skipped = 0
        held = 0

        for rel in paths:
            _, abs_path = safe_resolve_under_root(self.root, rel)
            doc = extract_document(abs_path, rel)
            dec = self.router.route_document(
                old_rel_path=rel,
                text=doc.cleaned_text,
                paragraphs=doc.paragraphs if doc.paragraphs else None,
                boxes=doc.boxes if doc.boxes else None,
                min_confidence=min_confidence,
            )
            decisions.append(dec)
            if dec.needs_review:
                held += 1
                if not include_review_queue:
                    continue
            if os.path.normcase(rel) == os.path.normcase(dec.proposed_rel_path):
                skipped += 1
                continue
            final_dest = _allocate_unique_dest(self.root, dec.proposed_rel_path, reserved)
            st = abs_path.stat()
            operations.append(
                PlannedOperation(
                    op="MOVE",
                    old_rel_path=rel,
                    new_rel_path=final_dest,
                    sha256_before=compute_file_sha256(abs_path),
                    size_bytes=int(st.st_size),
                    mtime_ns=int(st.st_mtime_ns),
                    reason=f"sort:{dec.category}",
                    confidence=dec.confidence,
                )
            )

        manifest = self.journal.save_manifest("batch_sort", operations) if operations else None
        csv_str: str | None = None
        if csv_out is not None:
            out_p = Path(csv_out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            with out_p.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(
                    ["old_rel_path", "proposed_rel_path", "category", "iso_date", "confidence", "needs_review"]
                )
                for d in decisions:
                    writer.writerow(
                        [
                            d.old_rel_path,
                            d.proposed_rel_path,
                            d.category,
                            d.iso_date or "",
                            f"{d.confidence:.4f}",
                            str(d.needs_review).lower(),
                        ]
                    )
            csv_str = str(out_p)

        return BatchSortPlanResult(
            decisions=decisions,
            manifest=manifest,
            skipped_unchanged=skipped,
            held_for_review=held,
            csv_path=csv_str,
        )

    def propose_dedup_quarantine_plan(self, subpath: str = ".") -> DedupPlanResult:
        report = self.find_duplicates(subpath)
        if not report.clusters:
            return DedupPlanResult(report=report, manifest=None)

        manifest_id = f"man_{secrets.token_hex(8)}"
        operations: list[PlannedOperation] = []
        reserved: set[str] = set()
        for cluster in report.clusters:
            for dup_rel in cluster.duplicate_paths:
                norm_dup, src_abs = safe_resolve_under_root(self.root, dup_rel)
                desired_q = f".janitor_quarantine/{manifest_id}/{norm_dup}"
                final_q = _allocate_unique_dest(
                    self.root, desired_q, reserved, allow_quarantine=True
                )
                st = src_abs.stat()
                operations.append(
                    PlannedOperation(
                        op="QUARANTINE",
                        old_rel_path=norm_dup,
                        new_rel_path=final_q,
                        sha256_before=compute_file_sha256(src_abs),
                        size_bytes=int(st.st_size),
                        mtime_ns=int(st.st_mtime_ns),
                        reason=f"dup_of:{cluster.primary_path}({cluster.relation})",
                        confidence=1.0 if cluster.relation == "exact_duplicate" else 0.95,
                    )
                )

        manifest = (
            self.journal.save_manifest("dedup_quarantine", operations, manifest_id=manifest_id)
            if operations
            else None
        )
        return DedupPlanResult(report=report, manifest=manifest)

    def apply_manifest(self, manifest_id: str, expected_sha256: str) -> ExecutionReceipt:
        return self.journal.apply_manifest(manifest_id, expected_sha256)

    def undo_transaction(self, tx_id: str) -> UndoReceipt:
        return self.journal.undo_transaction(tx_id)

    def list_journal(self, limit: int = 20) -> list[dict[str, object]]:
        return self.journal.list_journal(limit=limit)

    def list_manifests(self, limit: int = 20) -> list[dict[str, object]]:
        return self.journal.list_manifests(limit=limit)

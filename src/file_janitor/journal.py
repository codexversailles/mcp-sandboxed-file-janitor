from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import shutil
import time
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from file_janitor.index_store import SandboxIndexStore
from file_janitor.ntfs_guard import (
    SandboxSecurityError,
    compute_file_sha256,
    is_reparse_or_symlink,
    safe_resolve_under_root,
)


class ManifestError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


class ManifestHashMismatchError(ManifestError):
    def __init__(self, message: str) -> None:
        super().__init__("hash_mismatch", message)


class ManifestStateError(ManifestError):
    def __init__(self, message: str) -> None:
        super().__init__("manifest_not_pending", message)


class TOCTOUConflictError(ManifestError):
    def __init__(self, message: str) -> None:
        super().__init__("toctou_conflict", message)


class DestinationCollisionError(ManifestError):
    def __init__(self, message: str) -> None:
        super().__init__("destination_exists", message)


class PlannedOperation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    op: Literal["MOVE", "QUARANTINE"]
    old_rel_path: str = Field(min_length=1, max_length=260)
    new_rel_path: str = Field(min_length=1, max_length=260)
    sha256_before: str = Field(pattern=r"^[a-f0-9]{64}$")
    size_bytes: int = Field(ge=0)
    mtime_ns: int = Field(ge=0)
    reason: str = Field(min_length=1, max_length=160)
    confidence: float = Field(ge=0.0, le=1.0)


class DryRunManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: Literal["1.0.0"] = "1.0.0"
    manifest_id: str = Field(pattern=r"^man_[a-f0-9]{12,32}$")
    manifest_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    kind: Literal["command_move", "batch_sort", "dedup_quarantine"]
    status: Literal["PENDING", "APPLIED", "CANCELLED", "FAILED", "EXPIRED"]
    created_at: str = Field(min_length=10, max_length=40)
    operations: list[PlannedOperation]


@dataclass(frozen=True)
class ExecutionReceipt:
    tx_id: str
    manifest_id: str
    manifest_sha256: str
    moved_count: int
    operations: list[dict[str, object]]
    elapsed_ms: float


@dataclass(frozen=True)
class UndoReceipt:
    tx_id: str
    restored_count: int
    operations: list[dict[str, object]]
    elapsed_ms: float


def compute_manifest_hash(
    kind: str,
    operations: list[PlannedOperation],
) -> str:
    payload = {
        "kind": kind,
        "operations": [op.model_dump() for op in operations],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _prune_empty_ancestors(start_dir: Path, stop_root: Path) -> None:
    norm_stop = os.path.normcase(os.path.realpath(stop_root))
    cur = start_dir
    for _ in range(16):
        if not cur.exists() or not cur.is_dir():
            break
        if is_reparse_or_symlink(cur):
            break
        norm_cur = os.path.normcase(os.path.realpath(cur))
        if norm_cur == norm_stop or not Path(norm_cur).is_relative_to(Path(norm_stop)):
            break
        try:
            with os.scandir(cur) as it:
                if any(True for _ in it):
                    break
            os.rmdir(cur)
        except OSError:
            break
        cur = cur.parent


class UndoJournalManager:
    def __init__(self, store: SandboxIndexStore) -> None:
        self.store = store
        self.root = store.root

    def save_manifest(
        self,
        kind: Literal["command_move", "batch_sort", "dedup_quarantine"],
        operations: list[PlannedOperation],
        *,
        manifest_id: str | None = None,
    ) -> DryRunManifest:
        mid = manifest_id or f"man_{secrets.token_hex(8)}"
        mhash = compute_manifest_hash(kind, operations)
        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
        manifest = DryRunManifest(
            manifest_id=mid,
            manifest_sha256=mhash,
            kind=kind,
            status="PENDING",
            created_at=now_iso,
            operations=operations,
        )
        ops_json = json.dumps(
            [op.model_dump() for op in operations], sort_keys=True, separators=(",", ":")
        )
        conn = self.store.open_connection()
        try:
            conn.execute(
                "INSERT INTO manifests("
                "manifest_id, manifest_sha256, kind, root_canonical, status, operations_json, op_count, created_at"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    manifest.manifest_id,
                    manifest.manifest_sha256,
                    manifest.kind,
                    str(self.root),
                    manifest.status,
                    ops_json,
                    len(operations),
                    manifest.created_at,
                ),
            )
            conn.commit()
        finally:
            conn.close()
        return manifest

    def get_manifest(self, manifest_id: str) -> DryRunManifest:
        conn = self.store.open_connection()
        try:
            row = conn.execute(
                "SELECT manifest_id, manifest_sha256, kind, status, operations_json, created_at "
                "FROM manifests WHERE manifest_id = ?",
                (manifest_id,),
            ).fetchone()
        finally:
            conn.close()
        if row is None:
            raise ManifestError("manifest_not_found", f"Unknown manifest_id: {manifest_id!r}")
        raw_ops = json.loads(str(row["operations_json"]))
        ops = [PlannedOperation.model_validate(item) for item in raw_ops]
        return DryRunManifest(
            manifest_id=str(row["manifest_id"]),
            manifest_sha256=str(row["manifest_sha256"]),
            kind=str(row["kind"]),
            status=str(row["status"]),
            created_at=str(row["created_at"]),
            operations=ops,
        )

    def apply_manifest(
        self,
        manifest_id: str,
        expected_sha256: str,
    ) -> ExecutionReceipt:
        t0 = time.perf_counter()
        manifest = self.get_manifest(manifest_id)
        if manifest.status != "PENDING":
            raise ManifestStateError(
                f"Manifest {manifest_id} is {manifest.status}, not PENDING"
            )
        provided = str(expected_sha256 or "").strip().lower()
        recomputed = compute_manifest_hash(manifest.kind, manifest.operations)
        if (
            not provided
            or not hmac.compare_digest(manifest.manifest_sha256, recomputed)
            or not hmac.compare_digest(manifest.manifest_sha256, provided)
        ):
            raise ManifestHashMismatchError(
                "Confirmation SHA-256 does not match the dry-run manifest hash"
            )

        resolved_ops: list[tuple[PlannedOperation, Path, Path]] = []
        seen_sources: set[str] = set()
        seen_dests: set[str] = set()

        for op in manifest.operations:
            allow_q = op.op == "QUARANTINE"
            norm_old, src_abs = safe_resolve_under_root(
                self.root, op.old_rel_path, allow_internal=False, allow_quarantine=False
            )
            norm_new, dst_abs = safe_resolve_under_root(
                self.root, op.new_rel_path, allow_internal=False, allow_quarantine=allow_q
            )
            if norm_old == norm_new:
                raise ManifestError("noop_move", f"Source and destination are identical: {norm_old}")
            old_key = os.path.normcase(norm_old)
            new_key = os.path.normcase(norm_new)
            if old_key in seen_sources or new_key in seen_dests:
                raise DestinationCollisionError(f"Duplicate source or destination in manifest: {norm_new}")
            seen_sources.add(old_key)
            seen_dests.add(new_key)

            if not src_abs.exists() or not src_abs.is_file() or is_reparse_or_symlink(src_abs):
                raise TOCTOUConflictError(f"Source missing or unsafe before apply: {norm_old}")
            if dst_abs.exists() or dst_abs.is_symlink():
                raise DestinationCollisionError(f"Destination already exists (refusing overwrite): {norm_new}")

            actual_sha = compute_file_sha256(src_abs)
            if not hmac.compare_digest(actual_sha, op.sha256_before):
                raise TOCTOUConflictError(
                    f"File changed since dry-run plan (TOCTOU abort): {norm_old}"
                )
            resolved_ops.append((op, src_abs, dst_abs))

        tx_id = f"tx_{secrets.token_hex(8)}"
        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
        completed: list[tuple[int, PlannedOperation, Path, Path, str]] = []

        try:
            for seq_no, (op, src_abs, dst_abs) in enumerate(resolved_ops, start=1):
                dst_abs.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src_abs), str(dst_abs))
                sha_after = compute_file_sha256(dst_abs)
                if not hmac.compare_digest(sha_after, op.sha256_before):
                    raise TOCTOUConflictError(
                        f"Post-move checksum verification failed for {op.new_rel_path}"
                    )
                completed.append((seq_no, op, src_abs, dst_abs, sha_after))
        except Exception as exc:
            for _, _, src_abs, dst_abs, _ in reversed(completed):
                if dst_abs.exists() and not src_abs.exists():
                    src_abs.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(dst_abs), str(src_abs))
                    _prune_empty_ancestors(dst_abs.parent, self.root)
            conn = self.store.open_connection()
            try:
                conn.execute(
                    "UPDATE manifests SET status = 'FAILED' WHERE manifest_id = ?",
                    (manifest_id,),
                )
                conn.commit()
            finally:
                conn.close()
            raise exc

        conn = self.store.open_connection()
        try:
            for seq_no, op, _, _, sha_after in completed:
                conn.execute(
                    "INSERT INTO undo_journal("
                    "tx_id, manifest_id, seq_no, op, old_rel_path, new_rel_path, "
                    "sha256_before, sha256_after, size_bytes, status, timestamp"
                    ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'COMMITTED', ?)",
                    (
                        tx_id,
                        manifest_id,
                        seq_no,
                        op.op,
                        op.old_rel_path,
                        op.new_rel_path,
                        op.sha256_before,
                        sha_after,
                        op.size_bytes,
                        now_iso,
                    ),
                )
            conn.execute(
                "UPDATE manifests SET status = 'APPLIED', applied_at = ?, tx_id = ? "
                "WHERE manifest_id = ?",
                (now_iso, tx_id, manifest_id),
            )
            conn.commit()
        finally:
            conn.close()

        self.store.refresh_index(".")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ExecutionReceipt(
            tx_id=tx_id,
            manifest_id=manifest_id,
            manifest_sha256=manifest.manifest_sha256,
            moved_count=len(completed),
            operations=[
                {
                    "seq_no": seq_no,
                    "op": op.op,
                    "old_rel_path": op.old_rel_path,
                    "new_rel_path": op.new_rel_path,
                    "sha256": sha_after,
                }
                for seq_no, op, _, _, sha_after in completed
            ],
            elapsed_ms=elapsed_ms,
        )

    def undo_transaction(self, tx_id: str) -> UndoReceipt:
        t0 = time.perf_counter()
        conn = self.store.open_connection()
        try:
            rows = conn.execute(
                "SELECT id, seq_no, op, old_rel_path, new_rel_path, sha256_before, sha256_after, status "
                "FROM undo_journal WHERE tx_id = ? ORDER BY seq_no DESC",
                (tx_id,),
            ).fetchall()
        finally:
            conn.close()

        if not rows:
            raise ManifestError("tx_not_found", f"Unknown transaction id: {tx_id!r}")
        committed = [r for r in rows if str(r["status"]) == "COMMITTED"]
        if not committed:
            raise ManifestStateError(f"Transaction {tx_id} has already been rolled back")

        plan: list[tuple[int, str, str, str, Path, Path]] = []
        for r in committed:
            allow_q = str(r["op"]) == "QUARANTINE"
            _, cur_abs = safe_resolve_under_root(
                self.root, str(r["new_rel_path"]), allow_internal=False, allow_quarantine=allow_q
            )
            _, old_abs = safe_resolve_under_root(
                self.root, str(r["old_rel_path"]), allow_internal=False, allow_quarantine=False
            )
            if not cur_abs.exists() or not cur_abs.is_file() or is_reparse_or_symlink(cur_abs):
                raise TOCTOUConflictError(
                    f"Cannot undo: moved file missing or unsafe at {r['new_rel_path']}"
                )
            if old_abs.exists() or old_abs.is_symlink():
                raise DestinationCollisionError(
                    f"Cannot undo: original location occupied at {r['old_rel_path']}"
                )
            actual_sha = compute_file_sha256(cur_abs)
            if not hmac.compare_digest(actual_sha, str(r["sha256_after"])):
                raise TOCTOUConflictError(
                    f"Cannot undo: file edited after move at {r['new_rel_path']}"
                )
            plan.append(
                (
                    int(r["id"]),
                    str(r["op"]),
                    str(r["old_rel_path"]),
                    str(r["new_rel_path"]),
                    cur_abs,
                    old_abs,
                )
            )

        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
        restored: list[dict[str, object]] = []
        for row_id, op_kind, old_rel, new_rel, cur_abs, old_abs in plan:
            old_abs.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(cur_abs), str(old_abs))
            _prune_empty_ancestors(cur_abs.parent, self.root)
            restored.append(
                {
                    "row_id": row_id,
                    "op": op_kind,
                    "restored_to": old_rel,
                    "reverted_from": new_rel,
                }
            )

        conn = self.store.open_connection()
        try:
            conn.execute(
                "UPDATE undo_journal SET status = 'ROLLED_BACK', rolled_back_at = ? "
                "WHERE tx_id = ? AND status = 'COMMITTED'",
                (now_iso, tx_id),
            )
            conn.commit()
        finally:
            conn.close()

        self.store.refresh_index(".")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return UndoReceipt(
            tx_id=tx_id,
            restored_count=len(restored),
            operations=restored,
            elapsed_ms=elapsed_ms,
        )

    def list_journal(self, limit: int = 20) -> list[dict[str, object]]:
        conn = self.store.open_connection()
        try:
            rows = conn.execute(
                "SELECT tx_id, manifest_id, seq_no, op, old_rel_path, new_rel_path, "
                "sha256_before, status, timestamp, rolled_back_at "
                "FROM undo_journal ORDER BY id DESC LIMIT ?",
                (max(1, limit),),
            ).fetchall()
        finally:
            conn.close()
        return [dict(r) for r in rows]

    def list_manifests(self, limit: int = 20) -> list[dict[str, object]]:
        conn = self.store.open_connection()
        try:
            rows = conn.execute(
                "SELECT manifest_id, manifest_sha256, kind, status, op_count, created_at, applied_at, tx_id "
                "FROM manifests ORDER BY created_at DESC, rowid DESC LIMIT ?",
                (max(1, limit),),
            ).fetchall()
        finally:
            conn.close()
        return [dict(r) for r in rows]

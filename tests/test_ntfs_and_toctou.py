from __future__ import annotations

import os
from pathlib import Path
import subprocess

import pytest

from file_janitor.chaos_drive_gen import build_chaos_drive
from file_janitor.journal import (
    DestinationCollisionError,
    ManifestHashMismatchError,
    ManifestStateError,
    TOCTOUConflictError,
)
from file_janitor.ntfs_guard import (
    SandboxSecurityError,
    compute_file_sha256,
    safe_resolve_under_root,
    validate_relative_path,
)
from file_janitor.planner import FileJanitorEngine


@pytest.mark.parametrize(
    ("bad_path", "expected_code"),
    [
        ("../../outside_secret.txt", "path_escape"),
        ("Finance\\..\\..\\Windows\\win.ini", "path_escape"),
        ("/etc/passwd", "path_escape"),
        ("Notes/meeting_notes.txt:hidden_payload", "ads_stream"),
        ("C:evil.txt", "ads_stream"),
        ("Inbox_Messy/NUL.txt", "reserved_name"),
        ("Inbox_Messy/CON", "reserved_name"),
        ("Inbox_Messy/COM1.pdf", "reserved_name"),
        ("Inbox_Messy/report.pdf. ", "trailing_dot_space"),
        ("Inbox_Messy/report.pdf.", "trailing_dot_space"),
        ("School_Projects/Alampat Accreditation/~$CampusConnect.docx", "office_lock"),
        (".janitor/janitor_state.db", "internal_dir"),
        (".janitor_quarantine/man_1/file.txt", "internal_dir"),
    ],
)
def test_ntfs_guard_blocks_hostile_paths(bad_path: str, expected_code: str) -> None:
    with pytest.raises(SandboxSecurityError) as exc_info:
        validate_relative_path(bad_path)
    assert exc_info.value.code == expected_code


def test_ntfs_junction_escape_blocked(tmp_path: Path) -> None:
    sandbox = tmp_path / "sandbox"
    outside = tmp_path / "outside_secret"
    sandbox.mkdir()
    outside.mkdir()
    (outside / "secret.txt").write_text("TOP SECRET", encoding="utf-8")

    link_path = sandbox / "Escape_Link"
    if os.name == "nt":
        proc = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link_path), str(outside)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
    else:
        os.symlink(outside, link_path, target_is_directory=True)

    try:
        with pytest.raises(SandboxSecurityError) as exc_info:
            safe_resolve_under_root(sandbox, "Escape_Link/secret.txt")
        assert exc_info.value.code == "reparse_point"

        eng = FileJanitorEngine(sandbox, prefer_neural_command=False, enable_onnx_router=False)
        metrics = eng.refresh_index(".")
        assert metrics.skipped_reparse_points >= 1
        assert "Escape_Link/secret.txt" not in eng.store.list_inventory_paths(".")
    finally:
        if os.name == "nt" and link_path.exists():
            os.rmdir(link_path)


def test_toctou_hash_replay_and_collision_guards(tmp_path: Path) -> None:
    sandbox = tmp_path / "chaos"
    build_chaos_drive(sandbox, force=True)
    eng = FileJanitorEngine(sandbox, prefer_neural_command=False, enable_onnx_router=False)
    eng.refresh_index(".")

    plan_res = eng.propose_command_plan("move invoice_acme_2025.txt to Finance")
    assert plan_res.manifest is not None
    manifest = plan_res.manifest

    with pytest.raises(ManifestHashMismatchError):
        eng.apply_manifest(manifest.manifest_id, "0" * 64)

    with pytest.raises(ManifestHashMismatchError):
        eng.apply_manifest(manifest.manifest_id, "")

    target_src = sandbox / "Inbox_Messy/invoice_acme_2025.txt"
    orig_bytes = target_src.read_bytes()
    target_src.write_bytes(orig_bytes + b"\nTAMPERED MID-FLIGHT\n")

    with pytest.raises(TOCTOUConflictError):
        eng.apply_manifest(manifest.manifest_id, manifest.manifest_sha256)

    assert target_src.exists()
    assert not (sandbox / "Finance/invoice_acme_2025.txt").exists()

    target_src.write_bytes(orig_bytes)
    (sandbox / "Finance/invoice_acme_2025.txt").write_text("COLLISION", encoding="utf-8")
    with pytest.raises(DestinationCollisionError):
        eng.apply_manifest(manifest.manifest_id, manifest.manifest_sha256)
    (sandbox / "Finance/invoice_acme_2025.txt").unlink()

    receipt = eng.apply_manifest(manifest.manifest_id, manifest.manifest_sha256)
    assert receipt.moved_count == 1
    assert compute_file_sha256(sandbox / "Finance/invoice_acme_2025.txt") == manifest.operations[0].sha256_before

    with pytest.raises(ManifestStateError):
        eng.apply_manifest(manifest.manifest_id, manifest.manifest_sha256)

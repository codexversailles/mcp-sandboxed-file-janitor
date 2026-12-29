from __future__ import annotations

from pathlib import Path

from file_janitor.chaos_drive_gen import build_chaos_drive
from file_janitor.ntfs_guard import compute_file_sha256, safe_walk_files
from file_janitor.planner import FileJanitorEngine


def _tree_hashes(root: Path) -> dict[str, str]:
    walk = safe_walk_files(root)
    return {entry.rel_path: compute_file_sha256(entry.abs_path) for entry in walk.entries}


def test_incremental_scan_and_nested_command_plan_apply_undo(tmp_path: Path) -> None:
    sandbox = tmp_path / "chaos"
    build_chaos_drive(sandbox, force=True)
    eng = FileJanitorEngine(sandbox, prefer_neural_command=True, enable_onnx_router=False)

    cold = eng.refresh_index(".")
    assert cold.indexed_new_or_changed == cold.total_files
    assert cold.skipped_lock_files == 1

    warm = eng.refresh_index(".")
    assert warm.indexed_new_or_changed == 0
    assert warm.unchanged_skipped == cold.total_files

    before_tree = _tree_hashes(sandbox)

    nested_plan = eng.propose_command_plan("move Acceptance-letter.docx to Archive")
    assert nested_plan.parse.tool == "propose_move"
    assert (
        nested_plan.parse.resolved_source_path
        == "School_Projects/Alampat Accreditation/OSA PAPERS/Acceptance-letter.docx"
    )
    assert nested_plan.manifest is not None
    assert nested_plan.manifest.operations[0].new_rel_path == "Archive/Acceptance-letter.docx"

    receipt = eng.apply_manifest(
        nested_plan.manifest.manifest_id, nested_plan.manifest.manifest_sha256
    )
    assert receipt.moved_count == 1
    assert (sandbox / "Archive/Acceptance-letter.docx").exists()
    assert not (
        sandbox / "School_Projects/Alampat Accreditation/OSA PAPERS/Acceptance-letter.docx"
    ).exists()

    undo = eng.undo_transaction(receipt.tx_id)
    assert undo.restored_count == 1
    assert _tree_hashes(sandbox) == before_tree


def test_dedup_quarantine_protects_template_siblings_and_rolls_back(tmp_path: Path) -> None:
    sandbox = tmp_path / "chaos"
    build_chaos_drive(sandbox, force=True)
    eng = FileJanitorEngine(sandbox, prefer_neural_command=False, enable_onnx_router=False)
    before_tree = _tree_hashes(sandbox)

    dedup_plan = eng.propose_dedup_quarantine_plan(".")
    assert dedup_plan.report.template_siblings_blocked >= 1
    assert dedup_plan.manifest is not None

    quarantined_sources = {op.old_rel_path for op in dedup_plan.manifest.operations}
    assert "Finance/Invoice_Northstar_1041.txt" not in quarantined_sources
    assert "Finance/Invoice_Helios_2089.txt" not in quarantined_sources
    assert "Inbox_Messy/2025_Audit_Invoice_copy.pdf" in quarantined_sources
    assert "Inbox_Messy/Q4_Budget_2025_dup.txt" in quarantined_sources
    assert "Inbox_Messy/Vendor_Contract_fwd.txt" in quarantined_sources

    receipt = eng.apply_manifest(
        dedup_plan.manifest.manifest_id, dedup_plan.manifest.manifest_sha256
    )
    assert receipt.moved_count == len(dedup_plan.manifest.operations)
    for op in dedup_plan.manifest.operations:
        assert (sandbox / op.new_rel_path).exists()
        assert not (sandbox / op.old_rel_path).exists()

    undo = eng.undo_transaction(receipt.tx_id)
    assert undo.restored_count == receipt.moved_count
    assert _tree_hashes(sandbox) == before_tree


def test_batch_sort_plan_apply_undo_roundtrip(tmp_path: Path) -> None:
    sandbox = tmp_path / "chaos"
    build_chaos_drive(sandbox, force=True)
    eng = FileJanitorEngine(sandbox, prefer_neural_command=False, enable_onnx_router=True)
    before_tree = _tree_hashes(sandbox)

    csv_path = tmp_path / "dry_run_sort.csv"
    sort_res = eng.propose_sort_plan("Inbox_Messy", min_confidence=0.65, csv_out=csv_path)
    assert csv_path.exists()
    assert len(sort_res.decisions) >= 4
    assert sort_res.manifest is not None

    receipt = eng.apply_manifest(
        sort_res.manifest.manifest_id, sort_res.manifest.manifest_sha256
    )
    assert receipt.moved_count == len(sort_res.manifest.operations)

    undo = eng.undo_transaction(receipt.tx_id)
    assert undo.restored_count == receipt.moved_count
    assert _tree_hashes(sandbox) == before_tree


def test_oov_personal_name_search_handles_zero_vector_cleanly(tmp_path: Path) -> None:
    sandbox = tmp_path / "oov_box"
    sandbox.mkdir()
    (sandbox / "roster.txt").write_text(
        "Officer Roster\nPresident: Lance Rivera\nTreasurer: Maya Santos\n",
        encoding="utf-8",
    )
    eng = FileJanitorEngine(sandbox, prefer_neural_command=False, enable_onnx_router=False)
    eng.refresh_index(".")

    hit_resp = eng.search_files("lance", top_k=5)
    assert len(hit_resp.hits) == 1
    assert hit_resp.hits[0].rel_path == "roster.txt"
    assert "Lance" in hit_resp.hits[0].snippet

    miss_resp = eng.search_files("zxqvnonexistentperson", top_k=5)
    assert miss_resp.hits == []

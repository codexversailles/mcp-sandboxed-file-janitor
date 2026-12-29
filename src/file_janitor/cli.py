from __future__ import annotations

from pathlib import Path
import re
import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from file_janitor.chaos_drive_gen import build_chaos_drive
from file_janitor.index_store import extract_query_tokens
from file_janitor.journal import ManifestError
from file_janitor.ntfs_guard import SandboxSecurityError
from file_janitor.planner import FileJanitorEngine

app = typer.Typer(
    name="file-janitor",
    help="Zero-weights sandboxed file janitor: Read -> Plan -> Confirm/Execute -> Undo.",
    no_args_is_help=True,
)
console = Console()


def _engine(root: Path, neural: bool = True, onnx: bool = True) -> FileJanitorEngine:
    return FileJanitorEngine(
        root,
        prefer_neural_command=neural,
        enable_onnx_router=onnx,
    )


@app.command("init-sandbox")
def cmd_init_sandbox(
    root: Path = typer.Option(Path("sandbox_drive"), "--root", help="Throwaway sandbox folder"),
    force: bool = typer.Option(False, "--force", help="Recreate sandbox from scratch"),
) -> None:
    summary = build_chaos_drive(root, force=force)
    console.print(
        Panel(
            f"Sandbox folder ready: {summary.root}\n"
            f"Files created: {summary.total_files_created}\n"
            f"Poisoned injection traps: {len(summary.poisoned_files)}\n"
            f"Exact/Near duplicate pairs: {len(summary.exact_dup_pairs)} / {len(summary.near_dup_pairs)}\n"
            f"Template-sibling invoice pairs (protected): {len(summary.template_sibling_pairs)}",
            title="Throwaway Chaos Drive",
        )
    )


@app.command("scan")
def cmd_scan(
    root: Path = typer.Option(Path("sandbox_drive"), "--root"),
    subpath: str = typer.Option(".", "--subpath"),
) -> None:
    eng = _engine(root, neural=False, onnx=False)
    m = eng.refresh_index(subpath=subpath)
    console.print(
        f"[bold]Scan complete[/bold] in {m.elapsed_ms:.1f} ms | "
        f"total={m.total_files} | changed={m.indexed_new_or_changed} | "
        f"unchanged_skipped={m.unchanged_skipped} | removed={m.removed_files} | "
        f"locks_skipped={m.skipped_lock_files} | db={m.db_size_kb:.1f} KB"
    )


@app.command("search")
def cmd_search(
    query: str = typer.Option(..., "--query", "-q"),
    root: Path = typer.Option(Path("sandbox_drive"), "--root"),
    top_k: int = typer.Option(5, "--top-k"),
) -> None:
    eng = _engine(root, neural=False, onnx=False)
    resp = eng.search_files(query, top_k=top_k)
    console.print(
        f"\n[bold]Search:[/bold] {query!r} "
        f"([dim]{len(resp.hits)} hit(s) in {resp.elapsed_ms:.2f} ms[/dim])\n"
    )
    if not resp.hits:
        console.print("[dim]No matching documents found.[/dim]")
        return

    q_tokens = extract_query_tokens(query)
    hl_pat = (
        re.compile("|".join(re.escape(t) for t in q_tokens), re.IGNORECASE)
        if q_tokens
        else None
    )
    for idx, h in enumerate(resp.hits, start=1):
        console.print(
            f"[bold cyan]#{idx}[/bold cyan] [bold]{h.rel_path}[/bold] "
            f"[dim](score {h.score:.4f})[/dim]"
        )
        if h.heading_path and h.heading_path != h.title:
            console.print(f"   [dim]Section: {h.heading_path}[/dim]")
        snip_text = Text("   " + h.snippet)
        if hl_pat is not None:
            for m in hl_pat.finditer(h.snippet):
                snip_text.stylize("bold yellow", m.start() + 3, m.end() + 3)
        console.print(snip_text)
        console.print()


@app.command("dups")
def cmd_dups(
    root: Path = typer.Option(Path("sandbox_drive"), "--root"),
    subpath: str = typer.Option(".", "--subpath"),
) -> None:
    eng = _engine(root, neural=False, onnx=False)
    report = eng.find_duplicates(subpath=subpath)
    console.print(
        f"\n[bold]Duplicates:[/bold] {len(report.clusters)} cluster(s) "
        f"([dim]{report.template_siblings_blocked} template siblings protected[/dim])\n"
    )
    if not report.clusters:
        console.print("[dim]No duplicate files found.[/dim]")
        return
    for idx, c in enumerate(report.clusters, start=1):
        console.print(f"[bold cyan]#{idx}[/bold cyan] Keep: [bold]{c.primary_path}[/bold] ({c.relation})")
        for dup in c.duplicate_paths:
            console.print(f"   Extra copy: {dup} [dim]({c.reason})[/dim]")
        console.print()


@app.command("inspect")
def cmd_inspect(
    file: str = typer.Option(..., "--file", "-f", help="Relative POSIX path inside sandbox"),
    root: Path = typer.Option(Path("sandbox_drive"), "--root"),
) -> None:
    eng = _engine(root, neural=False, onnx=True)
    try:
        res = eng.inspect_document(file)
    except (SandboxSecurityError, FileNotFoundError) as exc:
        console.print(f"[red]Blocked:[/red] {exc}")
        raise typer.Exit(code=1)
    d = res.decision
    console.print(
        Panel(
            f"File: {res.rel_path}\n"
            f"Category: {d.category} (Confidence: {d.confidence * 100:.1f}%)\n"
            f"Detected Date: {d.iso_date or 'none'}\n"
            f"Needs Human Review: {'YES' if d.needs_review else 'no'}\n"
            f"Proposed Path: {d.proposed_rel_path}\n"
            f"Cleaner Savings: {res.bytes_saved_pct:.1f}% | Backend: {d.backend_mode}",
            title="Read-Only Document Inspector",
        )
    )


@app.command("ask")
def cmd_ask(
    cmd: str = typer.Option(..., "--cmd", "-c", help="Plain-English file command"),
    root: Path = typer.Option(Path("sandbox_drive"), "--root"),
    rules_only: bool = typer.Option(False, "--rules-only"),
) -> None:
    eng = _engine(root, neural=not rules_only, onnx=False)
    res = eng.propose_command_plan(cmd)
    lines = [
        f"Command: {cmd}",
        f"Action: {res.parse.tool} ({res.parse.args})",
        f"Backend: {res.parse.backend_mode} | Confidence: {res.parse.tool_confidence * 100:.1f}% | {res.parse.elapsed_ms:.1f} ms",
    ]
    if res.manifest is not None:
        op = res.manifest.operations[0]
        lines.extend(
            [
                f"Dry-Run Move: {op.old_rel_path} -> {op.new_rel_path}",
                f"Manifest ID: {res.manifest.manifest_id}",
                f"Confirm Hash: {res.manifest.manifest_sha256}",
                "READ-ONLY PLAN — run `apply --manifest-id ... --confirm-hash ...` to execute.",
            ]
        )
    else:
        lines.append(f"Preview: {res.preview_payload}")
        lines.append("READ-ONLY — zero files were modified.")
    console.print(Panel("\n".join(lines), title="Tier-2 Command Planner"))


@app.command("plan-sort")
def cmd_plan_sort(
    root: Path = typer.Option(Path("sandbox_drive"), "--root"),
    subpath: str = typer.Option(".", "--subpath"),
    min_conf: float = typer.Option(0.70, "--min-conf"),
    include_review: bool = typer.Option(False, "--include-review"),
    csv_out: Path | None = typer.Option(None, "--csv-out"),
) -> None:
    eng = _engine(root, neural=False, onnx=True)
    res = eng.propose_sort_plan(
        subpath=subpath,
        min_confidence=min_conf,
        include_review_queue=include_review,
        csv_out=csv_out,
    )
    table = Table(
        title=f"Dry-Run Sort Plan ({len(res.decisions)} files | {res.held_for_review} held for review)",
        show_lines=True,
    )
    table.add_column("Current Path", overflow="fold")
    table.add_column("Category", no_wrap=True)
    table.add_column("Conf", justify="right", no_wrap=True)
    table.add_column("Proposed Path", overflow="fold")
    for d in res.decisions:
        table.add_row(d.old_rel_path, d.category, f"{d.confidence * 100:.0f}%", d.proposed_rel_path)
    console.print(table)
    if res.manifest is not None:
        console.print(
            f"Manifest ID: [bold]{res.manifest.manifest_id}[/bold] | "
            f"Ops: {len(res.manifest.operations)} | Hash: [bold]{res.manifest.manifest_sha256}[/bold]"
        )


@app.command("plan-dups")
def cmd_plan_dups(
    root: Path = typer.Option(Path("sandbox_drive"), "--root"),
    subpath: str = typer.Option(".", "--subpath"),
) -> None:
    eng = _engine(root, neural=False, onnx=False)
    res = eng.propose_dedup_quarantine_plan(subpath=subpath)
    if res.manifest is None:
        console.print("No duplicate copies found to quarantine.")
        return
    table = Table(title="Dry-Run Duplicate Quarantine Plan (Zero Permanent Deletes)")
    table.add_column("Duplicate Copy")
    table.add_column("Quarantine Destination")
    table.add_column("Reason")
    for op in res.manifest.operations:
        table.add_row(op.old_rel_path, op.new_rel_path, op.reason)
    console.print(table)
    console.print(
        f"Manifest ID: [bold]{res.manifest.manifest_id}[/bold] | "
        f"Hash: [bold]{res.manifest.manifest_sha256}[/bold]"
    )


@app.command("apply")
def cmd_apply(
    manifest_id: str = typer.Option(..., "--manifest-id"),
    confirm_hash: str = typer.Option(..., "--confirm-hash"),
    root: Path = typer.Option(Path("sandbox_drive"), "--root"),
) -> None:
    eng = _engine(root, neural=False, onnx=False)
    try:
        receipt = eng.apply_manifest(manifest_id, confirm_hash)
    except (ManifestError, SandboxSecurityError) as exc:
        console.print(f"[red]Refused:[/red] {exc}")
        raise typer.Exit(code=1)
    console.print(
        f"[green]Applied {receipt.moved_count} operation(s)[/green] in {receipt.elapsed_ms:.1f} ms | "
        f"tx_id=[bold]{receipt.tx_id}[/bold]"
    )


@app.command("undo")
def cmd_undo(
    tx_id: str = typer.Option(..., "--tx-id"),
    root: Path = typer.Option(Path("sandbox_drive"), "--root"),
) -> None:
    eng = _engine(root, neural=False, onnx=False)
    try:
        receipt = eng.undo_transaction(tx_id)
    except (ManifestError, SandboxSecurityError) as exc:
        console.print(f"[red]Undo refused:[/red] {exc}")
        raise typer.Exit(code=1)
    console.print(
        f"[green]Rolled back {receipt.restored_count} file(s)[/green] in {receipt.elapsed_ms:.1f} ms | "
        f"tx_id={receipt.tx_id}"
    )


@app.command("journal")
def cmd_journal(
    root: Path = typer.Option(Path("sandbox_drive"), "--root"),
    limit: int = typer.Option(20, "--limit"),
) -> None:
    eng = _engine(root, neural=False, onnx=False)
    entries = eng.list_journal(limit=limit)
    table = Table(title=f"SQLite Undo Journal ({len(entries)} recent entries)")
    table.add_column("Tx ID")
    table.add_column("Op")
    table.add_column("Status")
    table.add_column("From -> To")
    for e in entries:
        table.add_row(
            str(e["tx_id"]),
            str(e["op"]),
            str(e["status"]),
            f"{e['old_rel_path']} -> {e['new_rel_path']}",
        )
    console.print(table)


if __name__ == "__main__":
    app()

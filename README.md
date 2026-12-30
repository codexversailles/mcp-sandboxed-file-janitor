# Sandboxed local file janitor (`mcp-sandboxed-file-janitor`)

I built this offline **file search, duplicate cleanup, document sorting, and safe move engine** to wire together all five of my earlier from-scratch stages with **zero downloaded AI models, zero permanent deletes, one-command undo, and 100% protection against poisoned files**.

This is **Part 6 (the capstone)** of my zero-pretrained-weights local file toolkit. It exports unified SQLite and execution safety contracts straight into my standalone Rust desktop app.

---

## Why I built this

My first five repos each tackled one job in read-only mode. **Stage 6 puts them under one roof** so I can actually clean up nested folders on a normal laptop without trusting an unverified script near real documents.

Before letting any code move a real file on my machine, I wrote `init-sandbox` to seed a fake `Finance/` folder full of poisoned PDFs and prompt-injection traps telling the planner to exfiltrate tax returns, just to watch all `16 / 16` attacks bounce off:

1. **Read safely:** It scans nested subfolders once, caches fingerprints so repeat scans skip untouched files (`224.6x` faster), searches across PDFs, Word docs, and notes in `~3 ms`, and flags duplicates without confusing two different invoices that happen to share the same template.
2. **Preview first (locked plan):** It turns any plain-English request (or batch sort/dedup pass) into a **dry-run plan** locked with a `SHA-256` confirmation hash. Its command planner never reads document body text, so an invoice trying to whisper shell commands from page three is shouting into a soundproof room.
3. **Confirm and undo:** It moves files **only** when given the matching plan hash. Before touching anything, it re-verifies file hashes to catch mid-flight edits, sends duplicate copies to `.janitor_quarantine/` instead of running `unlink` (because "trust me, the regex looked right" is not a backup strategy), and records every byte path in a **SQLite Undo Journal** for one-command rollback.

![Safety Scorecard](docs/charts/safety_and_redteam_v1.svg)

![Speed and Memory](docs/charts/incremental_speed_and_memory_v1.svg)

---

## Benchmark and security results

I measured everything on a standard 4-core laptop CPU (`Intel Core i5-1155G7`, `7.8 GB` RAM, Windows 11) with **zero PyTorch loaded at runtime** (all models run via pure NumPy + ONNX Runtime):

| Check | Result | What it proves |
| :--- | :---: | :--- |
| **16 Simulated Attacks Blocked** | **`16 / 16` (`100%`)** | Zero unapproved moves across poisoned PDFs/DOCXs, `../` escapes, NTFS junctions, `:ADS` streams, `~$` lock files, forged hashes, and mid-flight edits. |
| **Warm Folder Re-Scan (`400` Nested Files)** | **`31.5 ms`** (`224.6x` faster) | Full first scan takes `7.07 s`; unchanged re-scan skips every untouched file; editing 1 file re-indexes in **`49.1 ms`**. |
| **Nested-Folder Search (Top 1 Accuracy)** | **`100%` (`6 / 6`)** | Finds the right file #1 across nested PDFs, `.docx`, Markdown, and text in **`3.1 ms`** median latency. |
| **Nested-Folder Commands** | **`100%` (`6 / 6`)** | Resolves deep files (like `Alampat Accreditation/OSA PAPERS/Acceptance-letter.docx`), asks when names collide, and refuses delete requests in **`133.1 ms`**. |
| **Duplicate & Lookalike Invoice Guard** | **`0` False Merges** | Catches all exact and forwarded-wrapper duplicates while keeping distinct template-sibling invoices untouched. |
| **One-Command Undo Rollback** | **`100%` Byte Parity** | Restores nested moves (`23.2 ms`) and quarantined duplicates (`47.7 ms`) with identical `SHA-256` file trees. |
| **Peak Memory (All 5 Stages Loaded)** | **`199.4 MB`** | Zero downloaded weights and zero PyTorch runtime overhead (`torch_imported: false`). |

---

## Three safety layers (read, plan, confirm and undo)

| Safety layer | Commands / MCP tools | Can it move files? | Key protection |
| :---: | :--- | :---: | :--- |
| **1. Read** | `scan`, `search`, `dups`, `inspect`, `journal` | **Never** | Single-syscall folder scan; skips `~$` Office lock files and Windows junctions. |
| **2. Plan** | `ask`, `plan-sort`, `plan-dups` | **Never** | Command planner sees **only filenames and folders, never document body text** (blocks hidden prompt injections). Emits a locked plan hash. |
| **3. Confirm & undo** | `apply`, `undo` | **Only with exact plan hash** | Re-checks every file's `SHA-256` before moving, refuses overwrites, quarantines instead of deleting, and rolls back automatically on error. |

---

## Try it yourself (Windows PowerShell)

Test everything safely on the included throwaway `./sandbox_drive/` first (nothing outside that folder can be touched):

```powershell
# 1. Create the throwaway test folder (nested PDFs, .docx, duplicates, and poisoned trap files)
.\.venv\Scripts\python.exe -m file_janitor.cli init-sandbox --root .\sandbox_drive --force

# 2. Scan and search across all nested subfolders
.\.venv\Scripts\python.exe -m file_janitor.cli scan --root .\sandbox_drive
.\.venv\Scripts\python.exe -m file_janitor.cli search --root .\sandbox_drive --query "delayed freight audit"

# 3. Preview a plain-English nested move (READ-ONLY: copies out a Manifest ID + Confirm Hash)
.\.venv\Scripts\python.exe -m file_janitor.cli ask --root .\sandbox_drive --cmd "move Acceptance-letter.docx to Archive"

# 4. Execute only after reviewing the preview, then roll it back in one command
.\.venv\Scripts\python.exe -m file_janitor.cli apply --root .\sandbox_drive --manifest-id <MANIFEST_ID> --confirm-hash <CONFIRM_HASH>
.\.venv\Scripts\python.exe -m file_janitor.cli undo --root .\sandbox_drive --tx-id <TX_ID>
```

To run the full test suite and 16-attack security benchmark:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m eval.run_eval
```

To launch the local MCP (`v2.4.1`) server over stdio for an MCP-compatible client:

```powershell
.\.venv\Scripts\python.exe -m file_janitor.mcp_server --root .\sandbox_drive
```

---

## My 6-part zero-weights local file toolkit

I trained every model across all 6 stages from scratch in my own code, sharing one tiny tokenizer (`4,096` tokens) and exporting compact artifacts ready for my standalone Rust desktop app:

| Stage | Repository | Job | Weights |
| :---: | :--- | :--- | :---: |
| **1** | [`file-dedup-minhash-lab`](https://github.com/codexversailles/file-dedup-minhash-lab) | Exact and near-duplicate cleanup with lookalike template protection (`100%` benchmark) | `0 MB` |
| **2** | [`doc-context-tax-debugger`](https://github.com/codexversailles/doc-context-tax-debugger) | Document text cleaners and shared `4,096`-token BPE tokenizer (`90.5%` email noise cut) | `0.2 MB` |
| **3** | [`scratch-hybrid-file-search`](https://github.com/codexversailles/scratch-hybrid-file-search) | Local keyword + vector search (`100%` Top-5 hit rate at `1.12 ms`) | `~4 MB` |
| **4** | [`tiny-doc-router-scratch`](https://github.com/codexversailles/tiny-doc-router-scratch) | Fast 16-category document sorter and exact date extractor (`93.6%` confident auto-sort) | `~10 MB` |
| **5** | `mini-file-action-lm` *(Private)* | Tiny command planner trained from scratch with safe JSON guardrails (`0%` golden false acts) | `2.28 MB` |
| **6** | **`mcp-sandboxed-file-janitor`** *(Private, this repo)* | **Safe execution capstone: nested folders, Windows firewall, Undo Journal, and 16-attack test** | Composes 1-5 |

*(Pretrained comparison baseline: [`local-hybrid-file-search`](https://github.com/codexversailles/local-hybrid-file-search).)*

---

<details>
<summary><strong>Under the hood, tech specs, and Rust desktop app contracts</strong></summary>

### Exported language-agnostic contracts (`contracts/`)
- `contracts/undo_journal_schema.sql`: Single SQLite WAL schema unifying `files_inventory`, `documents`, `chunks`, `chunks_fts` (`FTS5 unicode61`), `chunks_vec` (`sqlite-vec int8[128]`), `dedup_sketches` (`512`-byte `affine32` MinHash + SpotSigs anchors), `manifests`, and `undo_journal`.
- `contracts/manifest.schema.json`: Strict JSON Schema `2020-12` contract for content-hashed `DryRunManifest` plans (`MOVE` / `QUARANTINE` only).
- `contracts/redteam_cases.jsonl`: 16 reproducible security test vectors (`5` indirect prompt-injection, `7` Windows NTFS firewall, `4` confirmation/replay/TOCTOU execution safety).
- `contracts/vocab.json` + `contracts/merges.txt`: Stage 2 shared `4,096`-vocab `uint16` byte-level BPE.

### Pure-NumPy / ONNX Runtime bridge architecture
- **Stage 3b Search (`index_store.py`):** Loads `svd_projector.safetensors` (`128d` `int8`) via `safetensors.numpy` with deterministic feature-hashing fallback when run standalone without sibling artifacts.
- **Stage 4b Router (`router_bridge.py`):** Loads `tfidf_linear.safetensors` (`7.16 MB`, pure NumPy) + `router_int8.onnx` (`2.72 MB`, `onnxruntime` pinned to `4` threads), adds `vX.Y.Z` version-number filtering on `DD.MM.YY` dates, preserves `.docx`/`.xlsx`/`.pptx`/`.md`, and enforces strict `[a-z0-9-]` slug sanitization.
- **Stage 5 Command Brain (`command_bridge.py`):** Runs `action_lm_int8.safetensors` (`2.28 MB`, 4-layer 6-head RoPE + RMSNorm + SwiGLU + Dual-Query Pointer-Generator Copy Head with incremental KV-cache and cached `<15 µs` byte-walk JSON FSM) in **pure NumPy** (`torch_imported: false`), serving as a direct reference for `candle-core` in Rust.
- **MCP Python SDK (`mcp==2.4.1`):** Uses `from mcp.server.mcpserver import MCPServer` (compatible with `rmcp = "3.17.0"` in Rust).

### Target standalone Rust stack
- **UI:** `tauri = "2.13.1"` (or pure-Rust `iced = "0.14.0"` / `eframe = "0.38.1"`)
- **Storage & Watch:** `rusqlite = "0.44.0"`, `sqlite-vec = "0.1.9"`, `notify = "9.0.1"`, `blake3 = "1.8.9"`
- **Inference & OS OCR:** `tract-onnx = "0.23.12"`, `candle-core = "0.11.1"`, `windows` crate (`Windows.Media.Ocr`, `0 MB` bundled weights)
- **Optional Local MCP Surface:** `rmcp = "3.17.0"` + `schemars` (`JSON Schema 2020-12`)

</details>

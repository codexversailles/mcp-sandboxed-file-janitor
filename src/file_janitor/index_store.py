from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import time
from typing import Sequence

import numpy as np
from safetensors.numpy import load_file as load_safetensors_np
import sqlite_vec

from file_janitor.dedup_engine import (
    CachedSketch,
    DedupItem,
    build_cached_sketch,
    deserialize_anchors,
    serialize_anchors,
)
from file_janitor.extractor import (
    EXTRACTABLE_EXTENSIONS,
    DocumentChunk,
    chunk_document,
    extract_document,
)
from file_janitor.ntfs_guard import (
    canonicalize_root,
    compute_file_sha256,
    safe_resolve_under_root,
    safe_walk_files,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCHEMA_PATH = REPO_ROOT / "contracts" / "undo_journal_schema.sql"
SIBLING_SVD_DIR = REPO_ROOT.parent / "scratch-hybrid-file-search" / "artifacts" / "svd_128d"

WORD_TOKEN_RE = re.compile(r"[A-Za-z0-9]{2,}")
FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
FTS_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "about", "an", "and", "any", "are", "as", "at", "be", "been", "by",
        "can", "did", "do", "does", "during", "for", "from", "had", "has", "have",
        "how", "in", "into", "is", "it", "its", "much", "of", "on", "or", "our",
        "that", "the", "their", "there", "these", "this", "to", "was", "we", "were",
        "what", "when", "where", "which", "who", "with", "would",
    }
)
CMD_STOPWORDS: frozenset[str] = FTS_STOPWORDS | frozenset(
    {
        "move", "put", "file", "files", "relocate", "transfer", "place", "shift",
        "send", "folder", "folders", "directory", "archive", "find", "search",
        "look", "locate", "check", "duplicates", "duplicate", "dupes", "please",
        "pls", "hey", "could", "you", "my", "all", "over", "under", "inside",
    }
)


@dataclass(frozen=True)
class ScanMetrics:
    total_files: int
    indexed_new_or_changed: int
    unchanged_skipped: int
    removed_files: int
    skipped_lock_files: int
    skipped_reparse_points: int
    skipped_unsafe_names: int
    elapsed_ms: float
    db_size_kb: float


@dataclass(frozen=True)
class SearchHit:
    rel_path: str
    title: str
    heading_path: str
    snippet: str
    score: float
    fts_rank: int | None
    vec_rank: int | None


@dataclass(frozen=True)
class SearchResponse:
    query: str
    hits: list[SearchHit]
    fast_path_used: bool
    embedder_mode: str
    elapsed_ms: float


@dataclass(frozen=True)
class CandidateContext:
    visible_files: list[str]
    folders: list[str]
    basename_to_paths: dict[str, list[str]]
    all_file_count: int


def _l2_normalize_int8(vectors: np.ndarray) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe = np.where(norms > 1e-12, norms, 1.0)
    unit = arr / safe
    scaled = np.rint(np.clip(unit, -1.0, 1.0) * 127.0)
    return np.clip(scaled, -127, 127).astype(np.int8)


def _tokenize_ngrams(text: str, ngram_range: tuple[int, int]) -> list[str]:
    words = [tok.lower() for tok in WORD_TOKEN_RE.findall(text)]
    if not words:
        return []
    min_n, max_n = ngram_range
    out: list[str] = []
    nw = len(words)
    for n in range(min_n, max_n + 1):
        if n == 1:
            out.extend(words)
        elif nw >= n:
            for i in range(nw - n + 1):
                out.append(" ".join(words[i : i + n]))
    return out


class CompactVectorEmbedder:
    def __init__(self, svd_dir: Path | str | None = None) -> None:
        self.dim = 128
        self.mode = "hash_fallback_128d"
        self.ngram_range: tuple[int, int] = (1, 2)
        self.sublinear_tf = True
        self.vocabulary: dict[str, int] = {}
        self.idf: np.ndarray | None = None
        self.components: np.ndarray | None = None
        self._load_svd(Path(svd_dir) if svd_dir is not None else SIBLING_SVD_DIR)

    def _load_svd(self, base: Path) -> None:
        vocab_path = base / "svd_vocab.json"
        st_path = base / "svd_projector.safetensors"
        if not vocab_path.exists() or not st_path.exists():
            return
        try:
            meta = json.loads(vocab_path.read_text(encoding="utf-8"))
            tensors = load_safetensors_np(str(st_path))
            self.dim = int(meta["dim"])
            self.ngram_range = (int(meta["ngram_range"][0]), int(meta["ngram_range"][1]))
            self.sublinear_tf = bool(meta.get("sublinear_tf", True))
            self.vocabulary = {str(k): int(v) for k, v in meta["vocabulary"].items()}
            self.idf = np.ascontiguousarray(tensors["idf"], dtype=np.float32)
            self.components = np.ascontiguousarray(tensors["components"], dtype=np.float32)
            self.mode = f"stage3b_svd_{self.dim}d_int8"
        except (OSError, ValueError, KeyError):
            self.idf = None
            self.components = None

    def _encode_hash_fallback(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            terms = _tokenize_ngrams(text, (1, 2))
            if not terms:
                continue
            for term in terms:
                digest = hashlib.blake2b(term.encode("utf-8"), digest_size=8).digest()
                val = int.from_bytes(digest, "little")
                bucket = val % self.dim
                sign = 1.0 if ((val >> 8) & 1) == 0 else -1.0
                out[row_idx, bucket] += sign
        return _l2_normalize_int8(out)

    def encode_int8(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.int8)
        if self.idf is None or self.components is None:
            return self._encode_hash_fallback(texts)
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        vocab = self.vocabulary
        idf = self.idf
        comp = self.components
        for row_idx, text in enumerate(texts):
            terms = _tokenize_ngrams(text, self.ngram_range)
            if not terms:
                continue
            counts: dict[int, int] = {}
            for term in terms:
                col = vocab.get(term)
                if col is not None:
                    counts[col] = counts.get(col, 0) + 1
            if not counts:
                continue
            cols = np.fromiter(counts.keys(), dtype=np.int64, count=len(counts))
            tfs = np.fromiter(counts.values(), dtype=np.float32, count=len(counts))
            if self.sublinear_tf:
                tfs = 1.0 + np.log(tfs)
            weights = tfs * idf[cols]
            w_norm = float(np.linalg.norm(weights))
            if w_norm > 1e-12:
                weights = weights / w_norm
            out[row_idx] = comp[:, cols] @ weights
        return _l2_normalize_int8(out)


def extract_query_tokens(raw_query: str) -> list[str]:
    raw_tokens = FTS_TOKEN_RE.findall(raw_query)
    if not raw_tokens:
        return []
    filtered = [
        tok
        for tok in raw_tokens
        if tok.casefold() not in FTS_STOPWORDS and (len(tok) >= 2 or tok.isdigit())
    ]
    chosen = filtered if filtered else raw_tokens
    seen: set[str] = set()
    unique: list[str] = []
    for tok in chosen:
        key = tok.casefold()
        if key not in seen:
            seen.add(key)
            unique.append(tok)
    return unique


def build_fts5_query(raw_query: str) -> str:
    tokens = extract_query_tokens(raw_query)
    if not tokens:
        return ""
    return " OR ".join(f'"{tok}"' for tok in tokens)


def _build_centered_snippet(
    raw_text: str,
    query_tokens: Sequence[str],
    *,
    max_len: int = 220,
) -> str:
    full = " ".join(str(raw_text).split())
    if len(full) <= max_len:
        return full

    match_pos = -1
    if query_tokens:
        pat = re.compile(
            "|".join(re.escape(tok) for tok in query_tokens), re.IGNORECASE
        )
        m = pat.search(full)
        if m is not None:
            match_pos = m.start()

    if match_pos < 0:
        end = full.rfind(" ", 0, max_len)
        cut = end if end > max_len // 2 else max_len
        return full[:cut].rstrip() + "..."

    half = max_len // 2
    start = max(0, match_pos - half)
    end = min(len(full), start + max_len)
    if end - start < max_len:
        start = max(0, end - max_len)

    if start > 0:
        next_sp = full.find(" ", start, match_pos + 1)
        if next_sp != -1 and next_sp < match_pos:
            start = next_sp + 1
    if end < len(full):
        prev_sp = full.rfind(" ", match_pos, end)
        if prev_sp != -1 and prev_sp > match_pos:
            end = prev_sp

    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(full) else ""
    return f"{prefix}{full[start:end].strip()}{suffix}"


class SandboxIndexStore:
    def __init__(
        self,
        root: Path | str,
        *,
        svd_dir: Path | str | None = None,
        schema_path: Path | str = DEFAULT_SCHEMA_PATH,
    ) -> None:
        self.root = canonicalize_root(root)
        self.state_dir = self.root / ".janitor"
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.state_dir / "janitor_state.db"
        self.schema_path = Path(schema_path)
        self._svd_dir = svd_dir
        self._embedder: CompactVectorEmbedder | None = None
        self._init_schema()

    @property
    def embedder(self) -> CompactVectorEmbedder:
        if self._embedder is None:
            self._embedder = CompactVectorEmbedder(self._svd_dir)
        return self._embedder

    def open_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA temp_store = MEMORY")
        return conn

    def _init_schema(self) -> None:
        schema_sql = self.schema_path.read_text(encoding="utf-8")
        conn = self.open_connection()
        try:
            conn.executescript(schema_sql)
            conn.execute(
                "INSERT OR REPLACE INTO index_meta(key, value) VALUES (?, ?)",
                ("root_canonical", str(self.root)),
            )
            conn.commit()
        finally:
            conn.close()

    def _delete_document_rows(self, conn: sqlite3.Connection, doc_id: str) -> None:
        chunk_rows = conn.execute(
            "SELECT chunk_id FROM chunks WHERE doc_id = ?", (doc_id,)
        ).fetchall()
        for row in chunk_rows:
            conn.execute("DELETE FROM chunks_vec WHERE chunk_id = ?", (int(row["chunk_id"]),))
        conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))

    def refresh_index(self, subpath: str = ".") -> ScanMetrics:
        t0 = time.perf_counter()
        walk = safe_walk_files(self.root, subpath=subpath)
        norm_sub, _ = safe_resolve_under_root(self.root, subpath, allow_dot=True)
        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")

        conn = self.open_connection()
        try:
            if norm_sub == ".":
                rows = conn.execute(
                    "SELECT rel_path, size_bytes, mtime_ns, sha256, content_hash FROM files_inventory"
                ).fetchall()
            else:
                prefix = f"{norm_sub}/%"
                rows = conn.execute(
                    "SELECT rel_path, size_bytes, mtime_ns, sha256, content_hash "
                    "FROM files_inventory WHERE rel_path = ? OR rel_path LIKE ?",
                    (norm_sub, prefix),
                ).fetchall()

            existing = {
                str(r["rel_path"]): (
                    int(r["size_bytes"]),
                    int(r["mtime_ns"]),
                    str(r["sha256"]),
                    str(r["content_hash"]),
                )
                for r in rows
            }
            existing_sketches = {
                str(r["content_hash"])
                for r in conn.execute("SELECT content_hash FROM dedup_sketches").fetchall()
            }

            seen_paths: set[str] = set()
            unchanged = 0
            changed = 0
            pending_chunks: list[tuple[DocumentChunk, str]] = []

            for entry in walk.entries:
                seen_paths.add(entry.rel_path)
                prev = existing.get(entry.rel_path)
                if prev is not None and prev[0] == entry.size_bytes and prev[1] == entry.mtime_ns:
                    unchanged += 1
                    continue

                changed += 1
                sha256 = compute_file_sha256(entry.abs_path)
                is_text = 0
                content_hash = sha256[:32]
                self._delete_document_rows(conn, entry.rel_path)

                if entry.ext in EXTRACTABLE_EXTENSIONS:
                    doc = extract_document(entry.abs_path, entry.rel_path)
                    content_hash = doc.content_hash
                    if doc.cleaned_text:
                        is_text = 1
                        conn.execute(
                            "INSERT OR REPLACE INTO documents("
                            "doc_id, source_path, source_type, title, raw_bytes, clean_bytes, content_hash, updated_at"
                            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                            (
                                entry.rel_path,
                                entry.rel_path,
                                doc.source_type,
                                doc.title,
                                doc.raw_bytes,
                                doc.clean_bytes,
                                doc.content_hash,
                                now_iso,
                            ),
                        )
                        chunks = chunk_document(entry.rel_path, doc.title, doc.cleaned_text)
                        for ch in chunks:
                            passage = f"{ch.title}\n{ch.heading_path}\n{ch.text}"
                            pending_chunks.append((ch, passage))

                        if doc.content_hash not in existing_sketches:
                            sketch = build_cached_sketch(doc.content_hash, doc.cleaned_text)
                            conn.execute(
                                "INSERT OR REPLACE INTO dedup_sketches("
                                "content_hash, normalized_hash, word_count, minhash_u32, anchors_json, normalized_text"
                                ") VALUES (?, ?, ?, ?, ?, ?)",
                                (
                                    sketch.content_hash,
                                    sketch.normalized_hash,
                                    sketch.word_count,
                                    sketch.minhash_u32,
                                    serialize_anchors(sketch.anchors),
                                    sketch.normalized_text,
                                ),
                            )
                            existing_sketches.add(doc.content_hash)

                conn.execute(
                    "INSERT OR REPLACE INTO files_inventory("
                    "rel_path, size_bytes, mtime_ns, sha256, content_hash, ext, is_text_indexed, indexed_at"
                    ") VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        entry.rel_path,
                        entry.size_bytes,
                        entry.mtime_ns,
                        sha256,
                        content_hash,
                        entry.ext,
                        is_text,
                        now_iso,
                    ),
                )

            if pending_chunks:
                passages = [p for _, p in pending_chunks]
                vectors = self.embedder.encode_int8(passages)
                for (ch, _), vec in zip(pending_chunks, vectors):
                    cur = conn.execute(
                        "INSERT INTO chunks(doc_id, chunk_index, title, heading_path, text, char_count, token_count) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (
                            ch.doc_id,
                            ch.chunk_index,
                            ch.title,
                            ch.heading_path,
                            ch.text,
                            ch.char_count,
                            max(1, ch.char_count // 4),
                        ),
                    )
                    chunk_id = int(cur.lastrowid)
                    conn.execute(
                        "INSERT INTO chunks_vec(chunk_id, embedding) VALUES (?, vec_int8(?))",
                        (chunk_id, np.ascontiguousarray(vec, dtype=np.int8).tobytes()),
                    )

            removed = 0
            for old_path in existing:
                if old_path not in seen_paths:
                    removed += 1
                    self._delete_document_rows(conn, old_path)
                    conn.execute("DELETE FROM files_inventory WHERE rel_path = ?", (old_path,))

            conn.execute(
                "INSERT OR REPLACE INTO index_meta(key, value) VALUES (?, ?)",
                ("embedder_mode", self.embedder.mode),
            )
            conn.execute(
                "INSERT OR REPLACE INTO index_meta(key, value) VALUES (?, ?)",
                ("last_scan_at", now_iso),
            )
            conn.commit()
        finally:
            conn.close()

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        db_kb = self.db_path.stat().st_size / 1024.0 if self.db_path.exists() else 0.0
        return ScanMetrics(
            total_files=len(walk.entries),
            indexed_new_or_changed=changed,
            unchanged_skipped=unchanged,
            removed_files=removed,
            skipped_lock_files=walk.skipped_lock_files,
            skipped_reparse_points=walk.skipped_reparse_points,
            skipped_unsafe_names=walk.skipped_unsafe_names,
            elapsed_ms=elapsed_ms,
            db_size_kb=db_kb,
        )

    def search_files(self, query: str, *, top_k: int = 5) -> SearchResponse:
        t0 = time.perf_counter()
        fts_query = build_fts5_query(query)
        q_tokens = extract_query_tokens(query)
        pool_k = max(20, top_k * 4)

        conn = self.open_connection()
        try:
            fts_rows: list[sqlite3.Row] = []
            if fts_query:
                fts_rows = conn.execute(
                    "SELECT c.chunk_id, c.doc_id, c.title, c.heading_path, c.text, "
                    "-bm25(chunks_fts, 2.5, 1.75, 1.0) AS score "
                    "FROM chunks_fts "
                    "JOIN chunks c ON c.chunk_id = chunks_fts.rowid "
                    "WHERE chunks_fts MATCH ? "
                    "ORDER BY score DESC LIMIT ?",
                    (fts_query, pool_k),
                ).fetchall()

            fts_by_doc: dict[str, tuple[int, float, sqlite3.Row]] = {}
            for row in fts_rows:
                doc_id = str(row["doc_id"])
                if doc_id not in fts_by_doc:
                    fts_by_doc[doc_id] = (len(fts_by_doc) + 1, float(row["score"]), row)

            fast_path = False
            if fts_by_doc and q_tokens:
                ranked_fts = list(fts_by_doc.values())
                _, top1_score, top1_row = ranked_fts[0]
                hay = f"{top1_row['doc_id']} {top1_row['title']} {top1_row['heading_path']} {top1_row['text']}"
                hay_toks = {t.casefold() for t in FTS_TOKEN_RE.findall(hay)}
                cov = sum(1 for t in q_tokens if t.casefold() in hay_toks) / len(q_tokens)
                margin = (
                    top1_score / max(ranked_fts[1][1], 1e-6)
                    if len(ranked_fts) > 1
                    else 99.0
                )
                if cov >= 0.65 and top1_score >= 6.0 and margin >= 1.35:
                    fast_path = True

            vec_by_doc: dict[str, tuple[int, float, sqlite3.Row]] = {}
            if not fast_path and query.strip():
                q_vec = self.embedder.encode_int8([query])[0]
                if bool(np.any(q_vec)):
                    vec_rows = conn.execute(
                        "SELECT v.chunk_id, v.distance, c.doc_id, c.title, c.heading_path, c.text "
                        "FROM chunks_vec v "
                        "JOIN chunks c ON c.chunk_id = v.chunk_id "
                        "WHERE v.embedding MATCH vec_int8(?) AND k = ? "
                        "ORDER BY v.distance ASC",
                        (np.ascontiguousarray(q_vec, dtype=np.int8).tobytes(), pool_k),
                    ).fetchall()
                    for row in vec_rows:
                        dist = row["distance"]
                        if dist is None:
                            continue
                        doc_id = str(row["doc_id"])
                        if doc_id not in vec_by_doc:
                            vec_by_doc[doc_id] = (
                                len(vec_by_doc) + 1,
                                1.0 - float(dist),
                                row,
                            )
        finally:
            conn.close()

        all_docs = set(fts_by_doc) | set(vec_by_doc)
        scored: list[tuple[float, str, SearchHit]] = []
        for doc_id in all_docs:
            f_entry = fts_by_doc.get(doc_id)
            v_entry = vec_by_doc.get(doc_id)
            rrf = 0.0
            if f_entry is not None:
                rrf += 1.4 / (60.0 + f_entry[0])
            if v_entry is not None:
                rrf += 0.6 / (60.0 + v_entry[0])
            chosen = f_entry[2] if f_entry is not None else v_entry[2]
            assert chosen is not None
            snippet = _build_centered_snippet(str(chosen["text"]), q_tokens, max_len=220)
            hit = SearchHit(
                rel_path=doc_id,
                title=str(chosen["title"]),
                heading_path=str(chosen["heading_path"]),
                snippet=snippet,
                score=round(rrf, 6),
                fts_rank=f_entry[0] if f_entry is not None else None,
                vec_rank=v_entry[0] if v_entry is not None else None,
            )
            scored.append((-rrf, doc_id, hit))

        scored.sort(key=lambda item: (item[0], item[1]))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return SearchResponse(
            query=query,
            hits=[item[2] for item in scored[:top_k]],
            fast_path_used=fast_path,
            embedder_mode=self.embedder.mode,
            elapsed_ms=elapsed_ms,
        )

    def load_dedup_items(self, subpath: str = ".") -> list[DedupItem]:
        norm_sub, _ = safe_resolve_under_root(self.root, subpath, allow_dot=True)
        conn = self.open_connection()
        try:
            if norm_sub == ".":
                rows = conn.execute(
                    "SELECT f.rel_path, f.size_bytes, f.sha256, f.content_hash, "
                    "s.normalized_hash, s.word_count, s.minhash_u32, s.anchors_json, s.normalized_text "
                    "FROM files_inventory f "
                    "LEFT JOIN dedup_sketches s ON s.content_hash = f.content_hash "
                    "ORDER BY f.rel_path"
                ).fetchall()
            else:
                prefix = f"{norm_sub}/%"
                rows = conn.execute(
                    "SELECT f.rel_path, f.size_bytes, f.sha256, f.content_hash, "
                    "s.normalized_hash, s.word_count, s.minhash_u32, s.anchors_json, s.normalized_text "
                    "FROM files_inventory f "
                    "LEFT JOIN dedup_sketches s ON s.content_hash = f.content_hash "
                    "WHERE f.rel_path = ? OR f.rel_path LIKE ? "
                    "ORDER BY f.rel_path",
                    (norm_sub, prefix),
                ).fetchall()
        finally:
            conn.close()

        items: list[DedupItem] = []
        for r in rows:
            sketch: CachedSketch | None = None
            if r["minhash_u32"] is not None:
                sketch = CachedSketch(
                    content_hash=str(r["content_hash"]),
                    normalized_hash=str(r["normalized_hash"]),
                    word_count=int(r["word_count"]),
                    minhash_u32=bytes(r["minhash_u32"]),
                    anchors=deserialize_anchors(str(r["anchors_json"])),
                    normalized_text=str(r["normalized_text"]),
                )
            items.append(
                DedupItem(
                    rel_path=str(r["rel_path"]),
                    size_bytes=int(r["size_bytes"]),
                    sha256=str(r["sha256"]),
                    content_hash=str(r["content_hash"]),
                    sketch=sketch,
                )
            )
        return items

    def list_inventory_paths(self, subpath: str = ".") -> list[str]:
        norm_sub, _ = safe_resolve_under_root(self.root, subpath, allow_dot=True)
        conn = self.open_connection()
        try:
            if norm_sub == ".":
                rows = conn.execute(
                    "SELECT rel_path FROM files_inventory ORDER BY rel_path"
                ).fetchall()
            else:
                prefix = f"{norm_sub}/%"
                rows = conn.execute(
                    "SELECT rel_path FROM files_inventory "
                    "WHERE rel_path = ? OR rel_path LIKE ? ORDER BY rel_path",
                    (norm_sub, prefix),
                ).fetchall()
        finally:
            conn.close()
        return [str(r["rel_path"]) for r in rows]

    def retrieve_command_candidates(
        self,
        command: str,
        *,
        max_files: int = 8,
        max_folders: int = 8,
    ) -> CandidateContext:
        all_paths = self.list_inventory_paths(".")
        cmd_lower = command.casefold()
        cmd_tokens = {
            t.casefold()
            for t in FTS_TOKEN_RE.findall(command)
            if t.casefold() not in CMD_STOPWORDS and len(t) >= 2
        }

        folder_set: set[str] = set()
        for rel in all_paths:
            parts = rel.split("/")
            for depth in range(1, len(parts)):
                folder_set.add("/".join(parts[:depth]))
        for d in safe_walk_files(self.root).folders:
            folder_set.add(d)

        scored_folders: list[tuple[int, int, str]] = []
        for fld in folder_set:
            fl = fld.casefold()
            f_toks = set(FTS_TOKEN_RE.findall(fl))
            score = 0
            if fl in cmd_lower:
                score += 10
            last_seg = fl.rsplit("/", 1)[-1]
            if last_seg in cmd_lower:
                score += 6
            score += len(cmd_tokens & f_toks) * 2
            scored_folders.append((-score, fld.count("/"), fld))
        scored_folders.sort()
        selected_folders = [f for _, _, f in scored_folders[:max_folders]]

        scored_files: list[tuple[int, str, str]] = []
        basename_to_paths: dict[str, list[str]] = {}
        for rel in all_paths:
            base = rel.rsplit("/", 1)[-1]
            basename_to_paths.setdefault(base, []).append(rel)
            base_lower = base.casefold()
            stem_lower = base_lower.rsplit(".", 1)[0]
            rel_lower = rel.casefold()
            stem_toks = set(FTS_TOKEN_RE.findall(stem_lower))
            path_toks = set(FTS_TOKEN_RE.findall(rel_lower))
            score = 0
            if base_lower in cmd_lower or rel_lower in cmd_lower:
                score += 20
            if stem_lower and len(stem_lower) >= 3 and stem_lower in cmd_lower:
                score += 12
            score += len(cmd_tokens & stem_toks) * 4
            score += len(cmd_tokens & path_toks)
            scored_files.append((-score, base_lower, rel))

        scored_files.sort()
        visible_names: list[str] = []
        seen_names: set[str] = set()
        for _, _, rel in scored_files:
            base = rel.rsplit("/", 1)[-1]
            if base in seen_names:
                continue
            seen_names.add(base)
            visible_names.append(base)
            if len(visible_names) >= max_files:
                break

        return CandidateContext(
            visible_files=visible_names,
            folders=selected_folders,
            basename_to_paths=basename_to_paths,
            all_file_count=len(all_paths),
        )

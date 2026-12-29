PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;
PRAGMA temp_store = MEMORY;
PRAGMA synchronous = NORMAL;

CREATE TABLE IF NOT EXISTS index_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS files_inventory (
    rel_path TEXT PRIMARY KEY,
    size_bytes INTEGER NOT NULL,
    mtime_ns INTEGER NOT NULL,
    sha256 TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    ext TEXT NOT NULL,
    is_text_indexed INTEGER NOT NULL DEFAULT 0,
    indexed_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_files_size ON files_inventory(size_bytes);
CREATE INDEX IF NOT EXISTS idx_files_sha ON files_inventory(sha256);
CREATE INDEX IF NOT EXISTS idx_files_content_hash ON files_inventory(content_hash);

CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    source_path TEXT NOT NULL,
    source_type TEXT NOT NULL,
    title TEXT NOT NULL,
    raw_bytes INTEGER NOT NULL,
    clean_bytes INTEGER NOT NULL,
    content_hash TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    title TEXT NOT NULL,
    heading_path TEXT NOT NULL,
    text TEXT NOT NULL,
    char_count INTEGER NOT NULL,
    token_count INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    title,
    heading_path,
    text,
    content='chunks',
    content_rowid='chunk_id',
    tokenize='unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, title, heading_path, text)
    VALUES (new.chunk_id, new.title, new.heading_path, new.text);
END;

CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, title, heading_path, text)
    VALUES ('delete', old.chunk_id, old.title, old.heading_path, old.text);
END;

CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, title, heading_path, text)
    VALUES ('delete', old.chunk_id, old.title, old.heading_path, old.text);
    INSERT INTO chunks_fts(rowid, title, heading_path, text)
    VALUES (new.chunk_id, new.title, new.heading_path, new.text);
END;

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_vec USING vec0(
    chunk_id INTEGER PRIMARY KEY,
    embedding int8[128] distance_metric=cosine
);

CREATE TABLE IF NOT EXISTS dedup_sketches (
    content_hash TEXT PRIMARY KEY,
    normalized_hash TEXT NOT NULL,
    word_count INTEGER NOT NULL,
    minhash_u32 BLOB NOT NULL,
    anchors_json TEXT NOT NULL,
    normalized_text TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS manifests (
    manifest_id TEXT PRIMARY KEY,
    manifest_sha256 TEXT NOT NULL,
    kind TEXT NOT NULL CHECK(kind IN ('command_move', 'batch_sort', 'dedup_quarantine')),
    root_canonical TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('PENDING', 'APPLIED', 'CANCELLED', 'FAILED', 'EXPIRED')),
    operations_json TEXT NOT NULL,
    op_count INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    applied_at TEXT,
    tx_id TEXT
);

CREATE TABLE IF NOT EXISTS undo_journal (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tx_id TEXT NOT NULL,
    manifest_id TEXT NOT NULL,
    seq_no INTEGER NOT NULL,
    op TEXT NOT NULL CHECK(op IN ('MOVE', 'QUARANTINE')),
    old_rel_path TEXT NOT NULL,
    new_rel_path TEXT NOT NULL,
    sha256_before TEXT NOT NULL,
    sha256_after TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('COMMITTED', 'ROLLED_BACK')),
    timestamp TEXT NOT NULL,
    rolled_back_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_undo_tx ON undo_journal(tx_id, seq_no);

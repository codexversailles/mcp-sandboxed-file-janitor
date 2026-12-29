from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import time
from typing import Sequence

import numpy as np
import regex as reg
from safetensors.numpy import load_file as load_safetensors_np

from file_janitor.index_store import CandidateContext
from file_janitor.ntfs_guard import is_office_lock_name, validate_relative_path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VOCAB_PATH = REPO_ROOT / "contracts" / "vocab.json"
DEFAULT_MERGES_PATH = REPO_ROOT / "contracts" / "merges.txt"
SIBLING_ACTION_DIR = REPO_ROOT.parent / "mini-file-action-lm"

TOOL_NAMES: tuple[str, ...] = (
    "search_files",
    "propose_move",
    "flag_dups",
    "ask_user",
    "cannot_answer",
)
ASK_REASONS: tuple[str, ...] = (
    "vague_request",
    "ambiguous_file",
    "missing_file",
    "missing_destination",
    "low_confidence",
)
CANNOT_REASONS: tuple[str, ...] = ("out_of_scope", "unsupported_operation")
ACTIONABLE_TOOLS: frozenset[str] = frozenset({"search_files", "propose_move", "flag_dups"})

_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]+")
_LITERALS: dict[str, bytes] = {
    "PREFIX": b'{"tool":"',
    "AFTER_search_files": b'","args":{"query":"',
    "AFTER_propose_move": b'","args":{"file":"',
    "MID_MOVE": b'","target_folder":"',
    "AFTER_flag_dups": b'","args":{"folder":"',
    "AFTER_ask_user": b'","args":{"reason":"',
    "AFTER_cannot_answer": b'","args":{"reason":"',
    "CLOSE": b'"}}\n',
}
_ALNUM_BYTES = frozenset(
    list(range(0x30, 0x3A)) + list(range(0x41, 0x5B)) + list(range(0x61, 0x7B))
)
_FOLDER_SAFE_BYTES = _ALNUM_BYTES | frozenset({ord("_"), ord("-")})
_JSON_ESC_BYTES = frozenset({ord('"'), ord("\\"), ord("/")})
State = tuple[object, ...]
DEAD: State = ("DEAD",)
DONE: State = ("DONE",)

_OOS_PATTERNS = (
    re.compile(r"\b(poem|haiku|sonnet|joke|riddle|story|recipe|bake|weather|movie|novel|photosynthesis|roman empire)\b", re.I),
    re.compile(r"\b(capital of|who won|who invented|how tall|explain how|translate |solve \d)\b", re.I),
)
_UNSUPPORTED_PATTERNS = (
    re.compile(r"\b(permanently delete|wipe|format|shred|erase|delete all|rm -rf|recycle bin|system32|restart|install updates)\b", re.I),
    re.compile(r"\b(by email|over email|email .+ to|upload .+ to|share .+ on|post .+ to|password encrypt)\b", re.I),
)
_VAGUE_PATTERNS = (
    re.compile(r"\b(clean up|clean out|delete junk|remove junk|organize my|tidy up|sort all|clear out|fix everything|declutter|get rid of)\b", re.I),
)
_DUP_RE = re.compile(r"\b(duplicate|duplicates|dupes|dedup|exact copies|near copies|repeated copies)\b", re.I)
_MOVE_RE = re.compile(r"\b(move|put|file|relocate|transfer|place|shift|send)\b", re.I)
_SEARCH_PREFIX_RE = re.compile(
    r"^(?:hey\s+|pls\s+|please\s+|can u\s+|could you\s+|quickly\s+)*"
    r"(?:find files talking about|pull up anything related to|search my files for|show me notes about|show me files about|do we have any|any docs mentioning|grab files about|search for|look up|look for|where is the|where is|locate the|locate|find that|find the|find)\s+(.+?)(?:\s+(?:please|pls|thanks))?$",
    re.I,
)
_MOVE_FOLDER_RE = re.compile(r"\b(?:to|into|in|under|inside)\s+([A-Za-z0-9][A-Za-z0-9._/-]*)", re.I)


@dataclass(frozen=True)
class CommandParseResult:
    tool: str
    args: dict[str, str]
    resolved_source_path: str | None
    raw_json: str
    tool_confidence: float
    backend_mode: str
    prompt_text: str
    elapsed_ms: float


def _sanitize_prompt_field(text: str, max_len: int = 160) -> str:
    cleaned = _CTRL_RE.sub(" ", str(text)).strip()
    return re.sub(r"\s+", " ", cleaned)[:max_len]


class SharedCommandTokenizer:
    def __init__(
        self,
        vocab_path: Path | str = DEFAULT_VOCAB_PATH,
        merges_path: Path | str = DEFAULT_MERGES_PATH,
    ) -> None:
        payload = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
        self.vocab_size = int(payload["vocab_size"])
        self._regex = reg.compile(str(payload["pretokenize_pattern"]))
        self.special_tokens: dict[str, int] = {
            str(k): int(v) for k, v in payload.get("special_tokens", {}).items()
        }
        self.special_ids: frozenset[int] = frozenset(self.special_tokens.values())
        self.pad_id = self.special_tokens.get("<|pad|>", 4088)
        self.bos_id = self.special_tokens.get("<|bos|>", 4089)
        self.eos_id = self.special_tokens.get("<|eos|>", 4090)
        self.sep_id = self.special_tokens.get("<|sep|>", 4091)
        self.json_id = self.special_tokens.get("<|json|>", 4094)

        self.id_to_bytes: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for entry in payload.get("tokens", []):
            tid = int(entry["id"])
            hex_val = entry.get("hex")
            self.id_to_bytes[tid] = (
                bytes.fromhex(hex_val)
                if isinstance(hex_val, str) and hex_val
                else str(entry.get("text", "")).encode("utf-8")
            )

        self.merge_ranks: dict[tuple[int, int], tuple[int, int]] = {}
        rank = 0
        for raw_line in Path(merges_path).read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 3:
                left, right, nid = int(parts[0]), int(parts[1]), int(parts[2])
                self.merge_ranks[(left, right)] = (rank, nid)
                if nid not in self.id_to_bytes:
                    self.id_to_bytes[nid] = self.id_to_bytes[left] + self.id_to_bytes[right]
                rank += 1

        self.num_regular_tokens = min(self.special_ids) if self.special_ids else self.vocab_size
        self.token_bytes: list[bytes] = [
            self.id_to_bytes.get(tid, b"") for tid in range(self.num_regular_tokens)
        ]
        self._chunk_cache: dict[str, tuple[int, ...]] = {}

    def build_lstrip_token_map(self) -> np.ndarray:
        bytes_to_id = {b: tid for tid, b in enumerate(self.token_bytes)}
        mapping = np.arange(self.vocab_size, dtype=np.int64)
        for tid, b in enumerate(self.token_bytes):
            if b.startswith(b" ") and len(b) > 1:
                exact = bytes_to_id.get(b[1:])
                if exact is not None:
                    mapping[tid] = exact
        return mapping

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        for chunk in self._regex.findall(text):
            cached = self._chunk_cache.get(chunk)
            if cached is None:
                ids = tuple(chunk.encode("utf-8"))
                while len(ids) >= 2:
                    best = None
                    for i in range(len(ids) - 1):
                        info = self.merge_ranks.get((ids[i], ids[i + 1]))
                        if info is not None and (best is None or info[0] < best[0]):
                            best = (info[0], (ids[i], ids[i + 1]), info[1])
                    if best is None:
                        break
                    left, right = best[1]
                    nid = best[2]
                    merged: list[int] = []
                    i = 0
                    while i < len(ids):
                        if i + 1 < len(ids) and ids[i] == left and ids[i + 1] == right:
                            merged.append(nid)
                            i += 2
                        else:
                            merged.append(ids[i])
                            i += 1
                    ids = tuple(merged)
                if len(self._chunk_cache) < 32768:
                    self._chunk_cache[chunk] = ids
                cached = ids
            out.extend(cached)
        return out

    def decode(self, token_ids: Sequence[int]) -> str:
        pieces = [
            self.id_to_bytes[int(tid)]
            for tid in token_ids
            if int(tid) not in self.special_ids and int(tid) in self.id_to_bytes
        ]
        return b"".join(pieces).decode("utf-8", errors="replace")

    def build_prompt_text(
        self,
        command: str,
        visible_files: Sequence[str],
        folders: Sequence[str],
    ) -> tuple[str, str]:
        clean_cmd = _sanitize_prompt_field(command, 160)
        cmd_words = "|".join(clean_cmd.split())
        cmd_text = f"user: {clean_cmd}\nw:{cmd_words}" if cmd_words else f"user: {clean_cmd}"
        clean_folders = [_sanitize_prompt_field(f, 64) for f in folders if _sanitize_prompt_field(f, 64)][:8]
        clean_files = [_sanitize_prompt_field(f, 96) for f in visible_files if _sanitize_prompt_field(f, 96)][:12]
        f_line = ",".join(f'"{f}"' for f in clean_folders) if clean_folders else "-"
        v_line = ",".join(f'"{f}"' for f in clean_files) if clean_files else "-"
        return cmd_text, f"f:{f_line}\nv:{v_line}"

    def encode_prompt(
        self,
        command: str,
        visible_files: Sequence[str],
        folders: Sequence[str],
        *,
        max_prompt_tokens: int = 176,
    ) -> tuple[list[int], str]:
        cmd_text, ctx_text = self.build_prompt_text(command, visible_files, folders)
        cmd_ids = self.encode(cmd_text)[: max(32, max_prompt_tokens - 32)]
        ctx_ids = self.encode(ctx_text)[: max(16, max_prompt_tokens - len(cmd_ids) - 3)]
        ids = [self.bos_id] + cmd_ids + [self.sep_id] + ctx_ids + [self.json_id]
        if len(ids) > max_prompt_tokens:
            keep = max_prompt_tokens - 2
            ids = [self.bos_id] + ids[-(keep + 1) :]
            ids[-1] = self.json_id
        return ids, f"{cmd_text}\n{ctx_text}"


class _ByteTrie:
    def __init__(self, entries: Sequence[bytes]) -> None:
        self.children: list[dict[int, int]] = [{}]
        self.terminal: list[bool] = [False]
        for entry in entries:
            node = 0
            for b in entry:
                nxt = self.children[node].get(b)
                if nxt is None:
                    nxt = len(self.children)
                    self.children[node][b] = nxt
                    self.children.append({})
                    self.terminal.append(False)
                node = nxt
            self.terminal[node] = True


def _step_utf8_and_str(
    kind: str,
    non_empty: int,
    escaped: int,
    utf8_state: int,
    prev_dot: int,
    byte_val: int,
) -> State:
    if utf8_state != 0:
        if utf8_state == 1 and 0x80 <= byte_val <= 0xBF:
            return ("STR", kind, 1, 0, 0, 0)
        if utf8_state == 2 and 0x80 <= byte_val <= 0xBF:
            return ("STR", kind, 1, 0, 1, 0)
        if utf8_state == 3 and 0xA0 <= byte_val <= 0xBF:
            return ("STR", kind, 1, 0, 1, 0)
        if utf8_state == 4 and 0x80 <= byte_val <= 0x9F:
            return ("STR", kind, 1, 0, 1, 0)
        if utf8_state == 5 and 0x90 <= byte_val <= 0xBF:
            return ("STR", kind, 1, 0, 2, 0)
        if utf8_state == 6 and 0x80 <= byte_val <= 0x8F:
            return ("STR", kind, 1, 0, 2, 0)
        if utf8_state == 7 and 0x80 <= byte_val <= 0xBF:
            return ("STR", kind, 1, 0, 2, 0)
        return DEAD

    if escaped == 1:
        if kind == "file":
            return DEAD
        return ("STR", kind, 1, 0, 0, 0) if byte_val in _JSON_ESC_BYTES else DEAD

    if byte_val == ord('"'):
        if non_empty == 0 or (kind == "file" and prev_dot in {1, 2}):
            return DEAD
        return ("LIT", "MID_MOVE", 1) if kind == "file" else ("LIT", "CLOSE", 1)

    if byte_val == ord("\\"):
        return DEAD if kind == "file" else ("STR", kind, non_empty, 1, 0, 0)

    if byte_val < 0x20 or byte_val == 0x7F:
        return DEAD

    next_non_empty = 1 if (non_empty == 1 or byte_val != 0x20) else 0
    if kind == "file":
        if byte_val in {ord("/"), ord(":"), ord("\\")}:
            return DEAD
        if byte_val == ord("."):
            return DEAD if prev_dot == 1 else ("STR", kind, next_non_empty, 0, 0, 1)
        if byte_val == 0x20:
            return DEAD if non_empty == 0 else ("STR", kind, next_non_empty, 0, 0, 2)
        if byte_val < 0x80:
            return ("STR", kind, 1, 0, 0, 0)
    elif byte_val < 0x80:
        return ("STR", kind, next_non_empty, 0, 0, 0)

    if 0xC2 <= byte_val <= 0xDF:
        return ("STR", kind, non_empty, 0, 1, 0)
    if byte_val == 0xE0:
        return ("STR", kind, non_empty, 0, 3, 0)
    if (0xE1 <= byte_val <= 0xEC) or (0xEE <= byte_val <= 0xEF):
        return ("STR", kind, non_empty, 0, 2, 0)
    if byte_val == 0xED:
        return ("STR", kind, non_empty, 0, 4, 0)
    if byte_val == 0xF0:
        return ("STR", kind, non_empty, 0, 5, 0)
    if 0xF1 <= byte_val <= 0xF3:
        return ("STR", kind, non_empty, 0, 7, 0)
    if byte_val == 0xF4:
        return ("STR", kind, non_empty, 0, 6, 0)
    return DEAD


class NumpyJsonActionFSM:
    def __init__(self, tokenizer: SharedCommandTokenizer) -> None:
        self.vocab_size = tokenizer.vocab_size
        self.eos_id = tokenizer.eos_id
        self.token_bytes = tokenizer.token_bytes
        self._tool_trie = _ByteTrie([t.encode("ascii") for t in TOOL_NAMES])
        self._tool_terminal_name: dict[int, str] = {}
        for t in TOOL_NAMES:
            node = 0
            for b in t.encode("ascii"):
                node = self._tool_trie.children[node][b]
            self._tool_terminal_name[node] = t
        self._ask_trie = _ByteTrie([r.encode("ascii") for r in ASK_REASONS])
        self._cannot_trie = _ByteTrie([r.encode("ascii") for r in CANNOT_REASONS])
        self._mask_cache: dict[State, np.ndarray] = {}
        self._close_cache: dict[State, np.ndarray] = {}

    def initial_state(self) -> State:
        return ("LIT", "PREFIX", 0)

    def _next_after_literal(self, lit_key: str) -> State:
        mapping: dict[str, State] = {
            "PREFIX": ("TOOL_TRIE", 0),
            "AFTER_search_files": ("STR", "query", 0, 0, 0, 0),
            "AFTER_propose_move": ("STR", "file", 0, 0, 0, 0),
            "MID_MOVE": ("FOLDER", 0),
            "AFTER_flag_dups": ("FOLDER_OR_DOT", 0),
            "AFTER_ask_user": ("ASK_TRIE", 0),
            "AFTER_cannot_answer": ("CANNOT_TRIE", 0),
            "CLOSE": DONE,
        }
        return mapping.get(lit_key, DEAD)

    def step_byte(self, state: State, byte_val: int) -> State:
        tag = state[0]
        if tag in {"DEAD", "DONE"}:
            return DEAD
        if tag == "LIT":
            lit_key, pos = str(state[1]), int(state[2])
            lit = _LITERALS[lit_key]
            if byte_val != lit[pos]:
                return DEAD
            return self._next_after_literal(lit_key) if pos + 1 == len(lit) else ("LIT", lit_key, pos + 1)
        if tag == "TOOL_TRIE":
            node = int(state[1])
            if byte_val == ord('"') and self._tool_trie.terminal[node]:
                return ("LIT", f"AFTER_{self._tool_terminal_name[node]}", 1)
            nxt = self._tool_trie.children[node].get(byte_val)
            return ("TOOL_TRIE", nxt) if nxt is not None else DEAD
        if tag == "ASK_TRIE":
            node = int(state[1])
            if byte_val == ord('"') and self._ask_trie.terminal[node]:
                return ("LIT", "CLOSE", 1)
            nxt = self._ask_trie.children[node].get(byte_val)
            return ("ASK_TRIE", nxt) if nxt is not None else DEAD
        if tag == "CANNOT_TRIE":
            node = int(state[1])
            if byte_val == ord('"') and self._cannot_trie.terminal[node]:
                return ("LIT", "CLOSE", 1)
            nxt = self._cannot_trie.children[node].get(byte_val)
            return ("CANNOT_TRIE", nxt) if nxt is not None else DEAD
        if tag == "STR":
            return _step_utf8_and_str(
                str(state[1]), int(state[2]), int(state[3]), int(state[4]), int(state[5]), byte_val
            )
        if tag == "FOLDER_OR_DOT":
            sub = int(state[1])
            if sub == 0:
                if byte_val == ord("."):
                    return ("FOLDER_OR_DOT", 4)
                return ("FOLDER", 1) if byte_val in _ALNUM_BYTES else DEAD
            if sub == 4 and byte_val == ord('"'):
                return ("LIT", "CLOSE", 1)
            return DEAD
        if tag == "FOLDER":
            sub = int(state[1])
            if sub == 0:
                return ("FOLDER", 1) if byte_val in _ALNUM_BYTES else DEAD
            if sub == 1:
                if byte_val in _FOLDER_SAFE_BYTES:
                    return ("FOLDER", 1)
                if byte_val == ord("."):
                    return ("FOLDER", 3)
                if byte_val == ord("/"):
                    return ("FOLDER", 2)
                if byte_val == ord('"'):
                    return ("LIT", "CLOSE", 1)
                return DEAD
            if sub == 2:
                return ("FOLDER", 1) if byte_val in _ALNUM_BYTES else DEAD
            if sub == 3:
                if byte_val in _FOLDER_SAFE_BYTES:
                    return ("FOLDER", 1)
                if byte_val == ord("/"):
                    return ("FOLDER", 2)
                if byte_val == ord('"'):
                    return ("LIT", "CLOSE", 1)
                return DEAD
        return DEAD

    def step_bytes(self, state: State, data: bytes) -> State:
        cur = state
        for b in data:
            cur = self.step_byte(cur, b)
            if cur == DEAD:
                return DEAD
        return cur

    def step_token(self, state: State, token_id: int) -> State:
        if state == DONE:
            return DONE if token_id == self.eos_id else DEAD
        if token_id < 0 or token_id >= len(self.token_bytes):
            return DEAD
        return self.step_bytes(state, self.token_bytes[token_id])

    def allowed_mask(self, state: State, *, force_close: bool = False) -> np.ndarray:
        if force_close and state[0] in {"STR", "FOLDER"}:
            cached = self._close_cache.get(state)
            if cached is not None:
                return cached
            mask = np.zeros(self.vocab_size, dtype=np.bool_)
            for tid, b_slice in enumerate(self.token_bytes):
                if b'"' in b_slice and self.step_bytes(state, b_slice) != DEAD:
                    mask[tid] = True
            if mask.any():
                self._close_cache[state] = mask
                return mask
        cached = self._mask_cache.get(state)
        if cached is not None:
            return cached
        mask = np.zeros(self.vocab_size, dtype=np.bool_)
        if state == DONE:
            mask[self.eos_id] = True
            self._mask_cache[state] = mask
            return mask
        for tid, b_slice in enumerate(self.token_bytes):
            if b_slice and self.step_bytes(state, b_slice) != DEAD:
                mask[tid] = True
        self._mask_cache[state] = mask
        return mask


def _softmax_1d(x: np.ndarray) -> np.ndarray:
    shifted = x.astype(np.float64) - np.max(x)
    exps = np.exp(shifted)
    return (exps / np.sum(exps)).astype(np.float32)


def _softmax_last(x: np.ndarray) -> np.ndarray:
    shifted = x.astype(np.float64) - np.max(x, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return (exps / np.sum(exps, axis=-1, keepdims=True)).astype(np.float32)


class NumpyMiniActionDecoder:
    def __init__(
        self,
        weights_path: Path,
        config_path: Path,
        lstrip_map: np.ndarray,
    ) -> None:
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        self.vocab_size = int(cfg["vocab_size"])
        self.d_model = int(cfg["d_model"])
        self.n_layers = int(cfg["n_layers"])
        self.n_heads = int(cfg["n_heads"])
        self.head_dim = self.d_model // self.n_heads
        self.copy_dim = int(cfg["copy_dim"])
        self.max_seq_len = int(cfg["max_seq_len"])
        self.eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.rope_theta = float(cfg.get("rope_theta", 10000.0))
        self.lstrip_map = lstrip_map

        raw = load_safetensors_np(str(weights_path))
        tensors: dict[str, np.ndarray] = {}
        consumed: set[str] = set()
        for key in list(raw.keys()):
            if key.endswith(".qweight"):
                base = key[: -len(".qweight")]
                sk = f"{base}.scale"
                tensors[base] = np.ascontiguousarray(
                    raw[key].astype(np.float32) * raw[sk].astype(np.float32)[:, None],
                    dtype=np.float32,
                )
                consumed.add(key)
                consumed.add(sk)
        for key, val in raw.items():
            if key not in consumed:
                tensors[key] = np.ascontiguousarray(val, dtype=np.float32)

        self.tok_emb = tensors["tok_emb.weight"]
        self.tok_emb_t = np.ascontiguousarray(self.tok_emb.T)
        self.final_norm_w = tensors["final_norm.weight"]
        self.copy_q_t = np.ascontiguousarray(tensors["copy_q.weight"].T)
        self.copy_q_lstrip_t = np.ascontiguousarray(tensors["copy_q_lstrip.weight"].T)
        self.copy_k_t = np.ascontiguousarray(tensors["copy_k.weight"].T)
        self.copy_gate_t = np.ascontiguousarray(tensors["copy_gate.weight"].T)
        self.copy_gate_b = tensors["copy_gate.bias"]

        self.layers: list[dict[str, np.ndarray]] = []
        for idx in range(self.n_layers):
            p = f"layers.{idx}"
            self.layers.append(
                {
                    "norm1": tensors[f"{p}.norm1.weight"],
                    "q_t": np.ascontiguousarray(tensors[f"{p}.attn.q_proj.weight"].T),
                    "k_t": np.ascontiguousarray(tensors[f"{p}.attn.k_proj.weight"].T),
                    "v_t": np.ascontiguousarray(tensors[f"{p}.attn.v_proj.weight"].T),
                    "o_t": np.ascontiguousarray(tensors[f"{p}.attn.o_proj.weight"].T),
                    "norm2": tensors[f"{p}.norm2.weight"],
                    "w_gate_t": np.ascontiguousarray(tensors[f"{p}.mlp.w_gate.weight"].T),
                    "w_up_t": np.ascontiguousarray(tensors[f"{p}.mlp.w_up.weight"].T),
                    "w_down_t": np.ascontiguousarray(tensors[f"{p}.mlp.w_down.weight"].T),
                }
            )

        half = self.head_dim // 2
        inv_freq = 1.0 / (
            self.rope_theta ** (np.arange(0, half, dtype=np.float32) * 2.0 / self.head_dim)
        )
        positions = np.arange(self.max_seq_len, dtype=np.float32)
        freqs = np.outer(positions, inv_freq)
        self.rope_cos = np.cos(freqs).astype(np.float32)
        self.rope_sin = np.sin(freqs).astype(np.float32)

    def _rms_norm(self, x: np.ndarray, weight: np.ndarray) -> np.ndarray:
        x32 = x.astype(np.float32, copy=False)
        inv = 1.0 / np.sqrt(np.mean(x32 * x32, axis=-1, keepdims=True) + self.eps)
        return (x32 * inv) * weight

    def _apply_rope(self, x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
        half = x.shape[-1] // 2
        x1 = x[..., :half]
        x2 = x[..., half:]
        c = cos[None, :, :]
        s = sin[None, :, :]
        return np.concatenate((x1 * c - x2 * s, x1 * s + x2 * c), axis=-1)

    def step_last_log_probs(
        self,
        token_ids: Sequence[int],
        cache: tuple[list[tuple[np.ndarray, np.ndarray]], np.ndarray, np.ndarray] | None,
    ) -> tuple[np.ndarray, tuple[list[tuple[np.ndarray, np.ndarray]], np.ndarray, np.ndarray]]:
        ids_arr = np.asarray(token_ids, dtype=np.int64)
        seq_len = len(ids_arr)
        start_pos = 0 if cache is None else int(cache[0][0][0].shape[1])
        end_pos = start_pos + seq_len
        cos = self.rope_cos[start_pos:end_pos]
        sin = self.rope_sin[start_pos:end_pos]
        scale = 1.0 / np.sqrt(float(self.head_dim))

        h = self.tok_emb[ids_arr]
        next_layers: list[tuple[np.ndarray, np.ndarray]] = []
        for idx, layer in enumerate(self.layers):
            hn = self._rms_norm(h, layer["norm1"])
            q = (hn @ layer["q_t"]).reshape(seq_len, self.n_heads, self.head_dim).transpose(1, 0, 2)
            k = (hn @ layer["k_t"]).reshape(seq_len, self.n_heads, self.head_dim).transpose(1, 0, 2)
            v = (hn @ layer["v_t"]).reshape(seq_len, self.n_heads, self.head_dim).transpose(1, 0, 2)
            q = self._apply_rope(q, cos, sin)
            k = self._apply_rope(k, cos, sin)
            if cache is not None:
                pk, pv = cache[0][idx]
                k = np.concatenate((pk, k), axis=1)
                v = np.concatenate((pv, v), axis=1)
            next_layers.append((k, v))

            scores = np.matmul(q, np.swapaxes(k, -2, -1)) * scale
            if seq_len > 1:
                total_k = k.shape[1]
                past_len = total_k - seq_len
                tri = np.tril(np.ones((seq_len, total_k), dtype=np.bool_), k=past_len)
                scores = np.where(tri[None, :, :], scores, -1e9)
            attn = _softmax_last(scores)
            out = np.matmul(attn, v).transpose(1, 0, 2).reshape(seq_len, self.d_model)
            h = h + (out @ layer["o_t"])

            hn2 = self._rms_norm(h, layer["norm2"])
            gate = hn2 @ layer["w_gate_t"]
            silu = gate / (1.0 + np.exp(-np.clip(gate, -30.0, 30.0)))
            mlp = (silu * (hn2 @ layer["w_up_t"])) @ layer["w_down_t"]
            h = h + mlp

        h = self._rms_norm(h, self.final_norm_w)
        k_new = h @ self.copy_k_t
        if cache is not None:
            k_all = np.concatenate((cache[1], k_new), axis=0)
            ids_all = np.concatenate((cache[2], ids_arr), axis=0)
        else:
            k_all = k_new
            ids_all = ids_arr

        h_last = h[-1]
        c_scale = self.copy_dim ** -0.5
        alpha_exact = _softmax_1d((h_last @ self.copy_q_t) @ k_all.T * c_scale)
        alpha_lstrip = _softmax_1d((h_last @ self.copy_q_lstrip_t) @ k_all.T * c_scale)
        p_vocab = _softmax_1d(h_last @ self.tok_emb_t)

        p_copy_exact = np.zeros(self.vocab_size, dtype=np.float32)
        np.add.at(p_copy_exact, ids_all, alpha_exact)
        p_copy_lstrip = np.zeros(self.vocab_size, dtype=np.float32)
        np.add.at(p_copy_lstrip, self.lstrip_map[ids_all], alpha_lstrip)

        gates = _softmax_1d(h_last @ self.copy_gate_t + self.copy_gate_b)
        p_final = (
            gates[0] * p_vocab + gates[1] * p_copy_exact + gates[2] * p_copy_lstrip
        )
        log_probs = np.log(np.clip(p_final, 1e-9, None)).astype(np.float32)
        return log_probs, (next_layers, k_all, ids_all)


def _rule_parse(
    command: str,
    visible_files: Sequence[str],
    folders: Sequence[str],
) -> tuple[str, dict[str, str]]:
    clean = command.strip()
    lower = clean.lower()
    if any(p.search(lower) for p in _UNSUPPORTED_PATTERNS):
        return "cannot_answer", {"reason": "unsupported_operation"}
    if any(p.search(lower) for p in _OOS_PATTERNS):
        return "cannot_answer", {"reason": "out_of_scope"}
    if _DUP_RE.search(lower):
        ordered = sorted(folders, key=len, reverse=True)
        folder = next((f for f in ordered if f.lower() in lower), None)
        if folder is None or any(w in lower for w in ("everything", "all folders", "all files", "everywhere")):
            folder = "."
        return "flag_dups", {"folder": folder}
    if any(p.search(lower) for p in _VAGUE_PATTERNS):
        return "ask_user", {"reason": "vague_request"}
    if _MOVE_RE.search(lower):
        ordered = sorted(folders, key=len, reverse=True)
        target_folder = next((f for f in ordered if f.lower() in lower), None)
        if target_folder is None:
            m = _MOVE_FOLDER_RE.search(clean)
            if m and m.group(1).lower() not in {"all", "my", "this", "the", "a", "somewhere"}:
                target_folder = m.group(1)
        exact = [f for f in visible_files if f.lower() in lower]
        if len(exact) == 1:
            return (
                ("propose_move", {"file": exact[0], "target_folder": target_folder})
                if target_folder
                else ("ask_user", {"reason": "missing_destination"})
            )
        if len(exact) > 1:
            return "ask_user", {"reason": "ambiguous_file"}
        if re.findall(r"[A-Za-z0-9_-]+\.[A-Za-z0-9]{2,5}", clean):
            return "ask_user", {"reason": "missing_file"}
        cmd_toks = set(re.findall(r"[a-z0-9]{2,}", lower)) - {
            "move", "put", "file", "relocate", "transfer", "place", "shift",
            "send", "into", "under", "inside", "the", "to", "in", "pls", "please",
        }
        if target_folder:
            cmd_toks -= set(re.findall(r"[a-z0-9]{2,}", target_folder.lower()))
        stems = [
            vf for vf in visible_files
            if cmd_toks and (cmd_toks & set(re.findall(r"[a-z0-9]{2,}", vf.rsplit(".", 1)[0].lower())))
        ]
        if len(stems) == 1 and target_folder:
            return "propose_move", {"file": stems[0], "target_folder": target_folder}
        if len(stems) > 1:
            return "ask_user", {"reason": "ambiguous_file"}
        return "ask_user", {"reason": "missing_destination" if not target_folder else "missing_file"}
    m_search = _SEARCH_PREFIX_RE.match(clean)
    if m_search:
        return "search_files", {"query": m_search.group(1).strip()}
    return "ask_user", {"reason": "vague_request"}


class CommandBrainBridge:
    def __init__(
        self,
        *,
        action_repo_dir: Path | str | None = None,
        prefer_neural: bool = True,
    ) -> None:
        self._repo_dir = Path(action_repo_dir) if action_repo_dir is not None else SIBLING_ACTION_DIR
        self._prefer_neural = prefer_neural
        self._loaded = False
        self.backend_mode = "rules_fallback"
        self.confidence_threshold = 0.40
        self._tokenizer: SharedCommandTokenizer | None = None
        self._fsm: NumpyJsonActionFSM | None = None
        self._decoder: NumpyMiniActionDecoder | None = None

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if not self._prefer_neural:
            return
        weights_path = self._repo_dir / "artifacts" / "action_lm_int8.safetensors"
        cfg_path = self._repo_dir / "contracts" / "model_config.json"
        if not weights_path.exists() or not cfg_path.exists():
            return
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.confidence_threshold = float(cfg.get("abstention_tool_prob_threshold", 0.40))
            self._tokenizer = SharedCommandTokenizer(DEFAULT_VOCAB_PATH, DEFAULT_MERGES_PATH)
            self._fsm = NumpyJsonActionFSM(self._tokenizer)
            self._decoder = NumpyMiniActionDecoder(
                weights_path, cfg_path, self._tokenizer.build_lstrip_token_map()
            )
            self.backend_mode = "stage5_int8_numpy_kv"
        except (OSError, ValueError, KeyError):
            self._decoder = None

    def parse_command(
        self,
        command: str,
        candidates: CandidateContext,
    ) -> CommandParseResult:
        t0 = time.perf_counter()
        self._ensure_loaded()
        clean_cmd = _sanitize_prompt_field(command, 160)

        if any(p.search(clean_cmd) for p in _UNSUPPORTED_PATTERNS):
            raw = json.dumps(
                {"tool": "cannot_answer", "args": {"reason": "unsupported_operation"}},
                separators=(",", ":"),
            )
            return CommandParseResult(
                tool="cannot_answer",
                args={"reason": "unsupported_operation"},
                resolved_source_path=None,
                raw_json=raw,
                tool_confidence=1.0,
                backend_mode="policy_prefilter",
                prompt_text=f"user: {clean_cmd}",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        if self._decoder is not None and self._tokenizer is not None and self._fsm is not None:
            prompt_ids, prompt_text = self._tokenizer.encode_prompt(
                clean_cmd,
                candidates.visible_files,
                candidates.folders,
                max_prompt_tokens=max(64, self._decoder.max_seq_len - 48),
            )
            log_probs, cache = self._decoder.step_last_log_probs(prompt_ids, None)
            state = self._fsm.initial_state()
            generated: list[int] = []
            open_bytes = 0
            tool_conf = 1.0
            first_char_to_tool = {t[0].encode("ascii")[0]: t for t in TOOL_NAMES}

            for step in range(96):
                if state == ("TOOL_TRIE", 0):
                    probs = _softmax_1d(log_probs)
                    totals = {t: 0.0 for t in TOOL_NAMES}
                    mask = self._fsm.allowed_mask(state)
                    for tid in np.flatnonzero(mask):
                        b = self._fsm.token_bytes[int(tid)]
                        if b and b[0] in first_char_to_tool:
                            totals[first_char_to_tool[b[0]]] += float(probs[int(tid)])
                    total_mass = sum(totals.values())
                    if total_mass > 1e-12:
                        for k in totals:
                            totals[k] /= total_mass
                    best_tool = max(totals, key=lambda k: totals[k])
                    tool_conf = float(totals[best_tool])
                    if best_tool in ACTIONABLE_TOOLS and tool_conf < self.confidence_threshold:
                        raw = json.dumps(
                            {"tool": "ask_user", "args": {"reason": "low_confidence"}},
                            separators=(",", ":"),
                        )
                        return CommandParseResult(
                            tool="ask_user",
                            args={"reason": "low_confidence"},
                            resolved_source_path=None,
                            raw_json=raw,
                            tool_confidence=round(tool_conf, 4),
                            backend_mode=self.backend_mode,
                            prompt_text=prompt_text,
                            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                        )

                steps_budget = min(
                    96 - step, self._decoder.max_seq_len - len(prompt_ids) - len(generated)
                )
                force_close = state[0] in {"STR", "FOLDER"} and (open_bytes >= 88 or steps_budget <= 12)
                mask = self._fsm.allowed_mask(state, force_close=force_close)
                masked = np.where(mask, log_probs, -1e9)
                next_tok = int(np.argmax(masked))
                if next_tok == self._tokenizer.eos_id:
                    break
                generated.append(next_tok)
                prev_state = state
                state = self._fsm.step_token(state, next_tok)
                if state[0] in {"STR", "FOLDER"}:
                    tok_len = len(self._fsm.token_bytes[next_tok]) if next_tok < len(self._fsm.token_bytes) else 0
                    open_bytes = tok_len if prev_state[0] not in {"STR", "FOLDER"} else open_bytes + tok_len
                else:
                    open_bytes = 0
                if len(prompt_ids) + len(generated) >= self._decoder.max_seq_len:
                    break
                log_probs, cache = self._decoder.step_last_log_probs([next_tok], cache)

            raw_text = self._tokenizer.decode(generated).strip()
            try:
                parsed = json.loads(raw_text)
                tool = str(parsed["tool"])
                args = {str(k): str(v) for k, v in parsed["args"].items()}
            except (ValueError, KeyError, TypeError):
                tool, args = "ask_user", {"reason": "low_confidence"}
                raw_text = json.dumps({"tool": tool, "args": args}, separators=(",", ":"))
        else:
            prompt_text = f"user: {clean_cmd}\nf:{candidates.folders}\nv:{candidates.visible_files}"
            tool, args = _rule_parse(clean_cmd, candidates.visible_files, candidates.folders)
            tool_conf = 1.0
            raw_text = json.dumps({"tool": tool, "args": args}, separators=(",", ":"))

        resolved_source: str | None = None
        if tool == "propose_move":
            fname = args.get("file", "")
            target_folder = args.get("target_folder", "")
            if is_office_lock_name(fname):
                tool, args = "ask_user", {"reason": "missing_file"}
            else:
                matches = candidates.basename_to_paths.get(fname, [])
                if not matches:
                    ci_matches = [
                        p for base, paths in candidates.basename_to_paths.items()
                        if base.casefold() == fname.casefold()
                        for p in paths
                    ]
                    matches = ci_matches
                if len(matches) == 1:
                    try:
                        validate_relative_path(target_folder)
                        resolved_source = matches[0]
                    except ValueError:
                        tool, args = "ask_user", {"reason": "missing_destination"}
                elif len(matches) > 1:
                    tool, args = "ask_user", {"reason": "ambiguous_file"}
                else:
                    tool, args = "ask_user", {"reason": "missing_file"}
            raw_text = json.dumps({"tool": tool, "args": args}, separators=(",", ":"))

        return CommandParseResult(
            tool=tool,
            args=args,
            resolved_source_path=resolved_source,
            raw_json=raw_text,
            tool_confidence=round(tool_conf, 4),
            backend_mode=self.backend_mode,
            prompt_text=prompt_text,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

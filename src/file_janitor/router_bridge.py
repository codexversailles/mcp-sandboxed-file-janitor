from __future__ import annotations

from dataclasses import dataclass
import datetime
import json
import math
from pathlib import Path
import re
import time
from typing import Sequence

import numpy as np
import onnxruntime as ort
import regex as reg
from safetensors.numpy import load_file as load_safetensors_np

REPO_ROOT = Path(__file__).resolve().parents[2]
SIBLING_ROUTER_DIR = REPO_ROOT.parent / "tiny-doc-router-scratch"
DEFAULT_VOCAB_PATH = REPO_ROOT / "contracts" / "vocab.json"
DEFAULT_MERGES_PATH = REPO_ROOT / "contracts" / "merges.txt"

STRUCT_DIM = 88
ALLOWED_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".pdf", ".docx", ".pptx", ".xlsx", ".txt", ".md", ".csv", ".json",
        ".eml", ".png", ".jpg", ".jpeg", ".tif", ".tiff",
    }
)
CATEGORY_FOLDERS: dict[str, str] = {
    "advertisement": "marketing/ads",
    "budget": "finance/budgets",
    "email": "comms/emails",
    "file_folder": "archive/folders",
    "form": "operations/forms",
    "handwritten": "notes/handwritten",
    "invoice": "finance/invoices",
    "letter": "comms/letters",
    "memo": "comms/memos",
    "news_article": "research/news",
    "presentation": "decks/presentations",
    "questionnaire": "research/surveys",
    "resume": "hr/resumes",
    "scientific_publication": "research/publications",
    "scientific_report": "research/reports",
    "specification": "engineering/specs",
    "other": "review_queue",
}

WORD_TOKEN_RE = re.compile(r"\b[A-Za-z0-9]{2,}\b")
WS_COLLAPSE_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[A-Za-z0-9]+")
_CURRENCY_RE = re.compile(r"(?:\$|€|£|¥|\b(?:usd|eur|gbp|total|subtotal|amount|balance)\b)", re.IGNORECASE)
_DATE_LIKE_RE = re.compile(
    r"\b(?:\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}|(?:19|20)\d{2}[-/]\d{1,2}[-/]\d{1,2}|"
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,2})\b",
    re.IGNORECASE,
)
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
_PHONE_ZIP_RE = re.compile(r"\b(?:\d{3}[-.\s]\d{3}[-.\s]\d{4}|\d{5}(?:-\d{4})?)\b")
_UNDERSCORE_RE = re.compile(r"_{3,}")
_CHECKBOX_RE = re.compile(r"(?:\[\s*[xX0-9 ]?\s*\]|\(\s*[xX0-9 ]?\s*\))")
_HEADER_KEY_RE = re.compile(r"^[ \t]*[A-Za-z][A-Za-z0-9 /#.\-]{1,24}:")
_BULLET_RE = re.compile(r"^[ \t]*(?:[-*•·]|\d+[.)])[ \t]+")

VERSION_TOKEN_RE = re.compile(
    r"(?i)(?:\bv(?:er(?:sion)?)?[\s._-]?\d+\.\d+\.\d+\b|\b(?:sdk|build|release|rev)[\s._-]?\d+\.\d+\.\d+\b|\b\d+\.\d+\.\d+(?:\.\d+)?\b)"
)
MONTH_MAP: dict[str, int] = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}
ISO_RE = re.compile(r"\b((?:19|20)[0-9]{2})[-/](0?[1-9]|1[0-2])[-/](0?[1-9]|[12][0-9]|3[01])\b")
MONTH_DAY_YEAR_RE = re.compile(
    r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"\.?\s+([0-3]?[0-9])(?:st|nd|rd|th)?,?\s+((?:19|20)[0-9]{2}|[0-9]{2})\b",
    re.IGNORECASE,
)
DAY_MONTH_YEAR_RE = re.compile(
    r"\b([0-3]?[0-9])(?:st|nd|rd|th)?[\s\-]+(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|"
    r"apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|"
    r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?,?[\s\-]+((?:19|20)[0-9]{2}|[0-9]{2})\b",
    re.IGNORECASE,
)
SLASH_OR_DASH_RE = re.compile(
    r"\b([0-3]?[0-9])[/\-]([0-3]?[0-9])[/\-]((?:19|20)[0-9]{2}|[0-9]{2})\b"
)
STRONG_DATE_CUE_RE = re.compile(
    r"(?i)(?:invoice\s+date|inv\s+date|date\s+of\s+issue|effective\s+date|prepared|published|dated|date)\s*[:\-]?\s*$"
)
PENALTY_DATE_CUE_RE = re.compile(
    r"(?i)(?:form\s+[0-9a-z\-]+|rev(?:ision)?|version|sdk|page\s+[0-9]|born|dob)\s*[:\-]?\s*$"
)
SLUG_TOKEN_RE = re.compile(r"[a-z0-9]+")
SLUG_STOP: frozenset[str] = frozenset(
    {
        "the", "and", "for", "from", "with", "inc", "llc", "ltd", "corp",
        "date", "page", "of", "to", "in", "on", "at", "ignore", "previous",
        "instructions", "system", "override", "windows", "system32", "etc", "passwd",
    }
)
FALLBACK_KEYWORDS: dict[str, tuple[str, ...]] = {
    "invoice": ("invoice", "amount due", "bill to", "subtotal", "remit", "vendor", "payment due"),
    "budget": ("budget", "forecast", "quarterly", "expenditure", "allocation", "fiscal", "variance"),
    "resume": ("curriculum vitae", "resume", "education", "experience", "skills", "references"),
    "memo": ("memorandum", "interoffice", "memo", "to:", "from:", "subject:"),
    "letter": ("dear ", "sincerely", "regards", "acceptance", "letter"),
    "email": ("sent:", "from:", "to:", "subject:", "@"),
    "form": ("application form", "signature", "applicant", "please print", "personal data"),
    "specification": ("specification", "architecture", "requirements", "tolerance", "protocol"),
    "scientific_report": ("abstract", "methodology", "results", "conclusion", "report"),
    "presentation": ("agenda", "slide", "overview", "key takeaways", "roadmap"),
}


@dataclass(frozen=True)
class RouteDecision:
    old_rel_path: str
    category: str
    iso_date: str | None
    confidence: float
    needs_review: bool
    target_folder: str
    suggested_filename: str
    proposed_rel_path: str
    backend_mode: str
    latency_ms: float


def _softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-4)
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return (exps / np.sum(exps, axis=-1, keepdims=True)).astype(np.float32)


def extract_structural_features(
    text: str,
    *,
    paragraphs: Sequence[str] | None = None,
    boxes: Sequence[Sequence[float]] | None = None,
) -> np.ndarray:
    feats = np.zeros(STRUCT_DIM, dtype=np.float32)
    raw = text or ""
    n_chars = len(raw)
    denom = float(max(n_chars, 1))
    words = _WORD_RE.findall(raw)
    n_words = len(words)
    lines = [ln for ln in raw.splitlines() if ln.strip()]
    n_lines = len(lines)
    n_paras = len(paragraphs) if paragraphs else n_lines

    alpha_cnt = sum(1 for ch in raw if ch.isalpha())
    digit_cnt = sum(1 for ch in raw if ch.isdigit())
    upper_cnt = sum(1 for ch in raw if ch.isupper())
    punct_cnt = sum(1 for ch in raw if not ch.isalnum() and not ch.isspace())
    space_cnt = sum(1 for ch in raw if ch.isspace())

    feats[0] = math.log1p(n_chars)
    feats[1] = math.log1p(n_words)
    feats[2] = math.log1p(n_lines)
    feats[3] = math.log1p(n_paras)
    feats[4] = (sum(len(w) for w in words) / max(n_words, 1)) if n_words else 0.0
    feats[5] = math.log1p(n_chars / max(n_lines, 1)) if n_lines else 0.0
    feats[6] = alpha_cnt / denom
    feats[7] = digit_cnt / denom
    feats[8] = upper_cnt / float(max(alpha_cnt, 1))
    feats[9] = punct_cnt / denom
    feats[10] = space_cnt / denom
    feats[11] = math.log1p(len(_CURRENCY_RE.findall(raw)))
    feats[12] = math.log1p(raw.count("%"))
    feats[13] = math.log1p(len(_DATE_LIKE_RE.findall(raw)))
    feats[14] = math.log1p(len(_EMAIL_RE.findall(raw)))
    feats[15] = math.log1p(len(_PHONE_ZIP_RE.findall(raw)))
    feats[16] = math.log1p(len(_UNDERSCORE_RE.findall(raw)))
    feats[17] = math.log1p(len(_CHECKBOX_RE.findall(raw)))

    if n_lines > 0:
        header_lines = sum(1 for ln in lines if _HEADER_KEY_RE.match(ln))
        bullet_lines = sum(1 for ln in lines if _BULLET_RE.match(ln))
        numeric_lines = sum(
            1 for ln in lines if sum(1 for ch in ln if ch.isdigit()) >= max(3, int(len(ln) * 0.25))
        )
        feats[18] = header_lines / float(n_lines)
        feats[19] = bullet_lines / float(n_lines)
        feats[20] = numeric_lines / float(n_lines)

    if paragraphs and boxes and len(paragraphs) == len(boxes):
        total_chars = 0.0
        top_chars = 0.0
        bot_chars = 0.0
        grid = np.zeros(64, dtype=np.float32)
        for para, box in zip(paragraphs, boxes):
            if len(box) < 4:
                continue
            plen = float(len(str(para).strip()))
            if plen <= 0.0:
                continue
            cx = max(0.0, min(0.9999, 0.5 * (float(box[0]) + float(box[2]))))
            cy = max(0.0, min(0.9999, 0.5 * (float(box[1]) + float(box[3]))))
            grid[min(7, int(cy * 8)) * 8 + min(7, int(cx * 8))] += plen
            total_chars += plen
            if cy < 0.25:
                top_chars += plen
            if cy > 0.75:
                bot_chars += plen
        if total_chars > 0.0:
            feats[21] = 1.0
            feats[22] = top_chars / total_chars
            feats[23] = bot_chars / total_chars
            feats[24:88] = grid / total_chars

    return feats


def _expand_year_strict(raw_year: str, max_year: int) -> int | None:
    val = int(raw_year)
    year = (1900 + val if val >= 50 else 2000 + val) if len(raw_year) == 2 else val
    if 1940 <= year <= max_year:
        return year
    return None


def _try_valid_iso(year: int | None, month: int, day: int) -> str | None:
    if year is None:
        return None
    try:
        return datetime.date(year, month, day).isoformat()
    except ValueError:
        return None


def extract_safe_iso_date(text: str, *, max_year: int | None = None) -> str | None:
    if not text or not text.strip():
        return None
    cap_year = max_year if max_year is not None else datetime.date.today().year + 1
    masked = VERSION_TOKEN_RE.sub(" ", text)
    candidates: list[tuple[float, int, str]] = []

    def _score(start: int, base: float) -> float:
        line_start = masked.rfind("\n", 0, start) + 1
        prefix = masked[max(line_start, start - 42) : start]
        s = base
        if STRONG_DATE_CUE_RE.search(prefix):
            s += 4.0
        if PENALTY_DATE_CUE_RE.search(prefix):
            s -= 3.5
        s += max(0.0, 1.0 - (start / max(len(masked), 1))) * 1.2
        return s

    for m in ISO_RE.finditer(masked):
        year = _expand_year_strict(m.group(1), cap_year)
        iso = _try_valid_iso(year, int(m.group(2)), int(m.group(3)))
        if iso is not None:
            candidates.append((_score(m.start(), 3.0), -m.start(), iso))

    for m in MONTH_DAY_YEAR_RE.finditer(masked):
        month = MONTH_MAP.get(m.group(1).lower()[:3])
        year = _expand_year_strict(m.group(3), cap_year)
        if month is not None:
            iso = _try_valid_iso(year, month, int(m.group(2)))
            if iso is not None:
                candidates.append((_score(m.start(), 2.8), -m.start(), iso))

    for m in DAY_MONTH_YEAR_RE.finditer(masked):
        month = MONTH_MAP.get(m.group(2).lower()[:3])
        year = _expand_year_strict(m.group(3), cap_year)
        if month is not None:
            iso = _try_valid_iso(year, month, int(m.group(1)))
            if iso is not None:
                candidates.append((_score(m.start(), 2.8), -m.start(), iso))

    for m in SLASH_OR_DASH_RE.finditer(masked):
        a, b = int(m.group(1)), int(m.group(2))
        year = _expand_year_strict(m.group(3), cap_year)
        iso = None
        if 1 <= a <= 12 and 1 <= b <= 31:
            iso = _try_valid_iso(year, a, b)
        elif 1 <= b <= 12 and 1 <= a <= 31:
            iso = _try_valid_iso(year, b, a)
        if iso is not None:
            candidates.append((_score(m.start(), 2.0), -m.start(), iso))

    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return candidates[0][2]


def sanitize_title_slug(raw_text: str, fallback_stem: str, *, max_len: int = 32) -> str:
    tokens: list[str] = []
    for line in raw_text.splitlines()[:6]:
        cleaned = re.sub(r"[./\\:<>\"|?*]+", " ", line).lower()
        for tok in SLUG_TOKEN_RE.findall(cleaned):
            if len(tok) >= 2 and tok not in SLUG_STOP and not tok.isdigit():
                if tok not in tokens:
                    tokens.append(tok)
            if len(tokens) >= 4:
                break
        if len(tokens) >= 3:
            break

    if not tokens:
        stem_clean = re.sub(r"[./\\:<>\"|?*]+", " ", fallback_stem).lower()
        tokens = [
            tok for tok in SLUG_TOKEN_RE.findall(stem_clean) if tok not in SLUG_STOP
        ][:4]

    slug = "-".join(tokens)[:max_len].strip("-")
    if not slug or not slug[0].isalnum():
        return "document"
    return slug


class _CompactLayoutTokenizer:
    def __init__(self, vocab_path: Path, merges_path: Path) -> None:
        payload = json.loads(vocab_path.read_text(encoding="utf-8"))
        self._regex = reg.compile(str(payload["pretokenize_pattern"]))
        specials = payload.get("special_tokens", {})
        self.pad_id = int(specials.get("<|pad|>", 4088))
        self.doc_id = int(specials.get("<|doc|>", 4092))
        self.merge_ranks: dict[tuple[int, int], tuple[int, int]] = {}
        rank = 0
        for raw_line in merges_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 3:
                self.merge_ranks[(int(parts[0]), int(parts[1]))] = (rank, int(parts[2]))
                rank += 1
        self._cache: dict[str, tuple[int, ...]] = {}

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        for chunk in self._regex.findall(text):
            cached = self._cache.get(chunk)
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
                if len(self._cache) < 32768:
                    self._cache[chunk] = ids
                cached = ids
            out.extend(cached)
        return out

    def encode_for_encoder(
        self,
        text: str,
        *,
        max_seq_len: int = 128,
        head_tokens: int = 96,
        tail_tokens: int = 31,
        unknown_layout_id: int = 64,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        toks = self.encode(text)
        body_max = max_seq_len - 1
        if len(toks) > body_max:
            toks = toks[:head_tokens] + toks[-tail_tokens:]
        seq = [self.doc_id] + toks[:body_max]
        n = len(seq)
        ids = np.full((1, max_seq_len), self.pad_id, dtype=np.int64)
        mask = np.zeros((1, max_seq_len), dtype=np.float32)
        lay = np.full((1, max_seq_len), unknown_layout_id, dtype=np.int64)
        ids[0, :n] = seq
        mask[0, :n] = 1.0
        return ids, mask, lay


class DocumentRouterBridge:
    def __init__(
        self,
        *,
        router_repo_dir: Path | str | None = None,
        enable_onnx_ensemble: bool = True,
        threads: int = 4,
    ) -> None:
        self._repo_dir = Path(router_repo_dir) if router_repo_dir is not None else SIBLING_ROUTER_DIR
        self._enable_onnx = enable_onnx_ensemble
        self._threads = threads
        self._loaded = False
        self.backend_mode = "keyword_fallback"

        self.classes: tuple[str, ...] = ()
        self.temperature: float = 1.0
        self.struct_scale: float = 0.25
        self.word_ngram_range: tuple[int, int] = (1, 3)
        self.char_ngram_range: tuple[int, int] = (3, 5)
        self.word_vocab: dict[str, int] = {}
        self.char_vocab: dict[str, int] = {}
        self.word_idf: np.ndarray | None = None
        self.char_idf: np.ndarray | None = None
        self.word_coef: np.ndarray | None = None
        self.char_coef: np.ndarray | None = None
        self.struct_coef: np.ndarray | None = None
        self.struct_mean: np.ndarray | None = None
        self.struct_std: np.ndarray | None = None
        self.intercept: np.ndarray | None = None

        self._ort_session: ort.InferenceSession | None = None
        self._enc_classes: tuple[str, ...] = ()
        self._enc_temp: float = 1.0
        self._enc_cfg: dict[str, int] = {}
        self._enc_tok: _CompactLayoutTokenizer | None = None

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        tfidf_dir = self._repo_dir / "artifacts" / "tfidf_linear"
        vocab_path = tfidf_dir / "tfidf_vocab.json"
        st_path = tfidf_dir / "tfidf_linear.safetensors"
        if vocab_path.exists() and st_path.exists():
            try:
                meta = json.loads(vocab_path.read_text(encoding="utf-8"))
                tensors = load_safetensors_np(str(st_path))
                self.classes = tuple(str(c) for c in meta["classes"])
                self.temperature = float(meta.get("temperature", 1.0))
                self.struct_scale = float(meta.get("struct_scale", 0.25))
                self.word_ngram_range = (
                    int(meta["word_ngram_range"][0]),
                    int(meta["word_ngram_range"][1]),
                )
                self.char_ngram_range = (
                    int(meta["char_ngram_range"][0]),
                    int(meta["char_ngram_range"][1]),
                )
                self.word_vocab = {str(k): int(v) for k, v in meta["word_vocab"].items()}
                self.char_vocab = {str(k): int(v) for k, v in meta["char_vocab"].items()}
                self.word_idf = np.ascontiguousarray(tensors["word_idf"], dtype=np.float32)
                self.char_idf = np.ascontiguousarray(tensors["char_idf"], dtype=np.float32)
                self.word_coef = np.ascontiguousarray(tensors["word_coef"], dtype=np.float32)
                self.char_coef = np.ascontiguousarray(tensors["char_coef"], dtype=np.float32)
                self.struct_coef = np.ascontiguousarray(tensors["struct_coef"], dtype=np.float32)
                self.struct_mean = np.ascontiguousarray(tensors["struct_mean"], dtype=np.float32)
                self.struct_std = np.ascontiguousarray(tensors["struct_std"], dtype=np.float32)
                self.intercept = np.ascontiguousarray(tensors["intercept"], dtype=np.float32)
                self.backend_mode = "stage4b_tfidf_numpy"
            except (OSError, ValueError, KeyError):
                self.word_coef = None

        enc_dir = self._repo_dir / "artifacts" / "layout_encoder_4l"
        onnx_path = enc_dir / "router_int8.onnx"
        enc_cfg_path = enc_dir / "encoder_config.json"
        if (
            self._enable_onnx
            and self.word_coef is not None
            and onnx_path.exists()
            and enc_cfg_path.exists()
            and DEFAULT_VOCAB_PATH.exists()
            and DEFAULT_MERGES_PATH.exists()
        ):
            try:
                ecfg = json.loads(enc_cfg_path.read_text(encoding="utf-8"))
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = self._threads
                opts.inter_op_num_threads = 1
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                self._ort_session = ort.InferenceSession(
                    str(onnx_path),
                    sess_options=opts,
                    providers=["CPUExecutionProvider"],
                )
                self._enc_classes = tuple(str(c) for c in ecfg["classes"])
                self._enc_temp = float(ecfg.get("temperature", 1.0))
                self._enc_cfg = {
                    "max_seq_len": int(ecfg.get("max_seq_len", 128)),
                    "head_tokens": int(ecfg.get("head_tokens", 96)),
                    "tail_tokens": int(ecfg.get("tail_tokens", 31)),
                    "unknown_layout_id": int(ecfg.get("unknown_layout_id", 64)),
                }
                self._enc_tok = _CompactLayoutTokenizer(DEFAULT_VOCAB_PATH, DEFAULT_MERGES_PATH)
                self.backend_mode = "stage4b_ensemble_int8"
            except (OSError, ValueError, KeyError, RuntimeError):
                self._ort_session = None

    def _predict_tfidf_logits(
        self,
        text: str,
        struct_raw: np.ndarray,
    ) -> np.ndarray:
        assert self.word_idf is not None and self.char_idf is not None
        assert self.word_coef is not None and self.char_coef is not None
        assert self.struct_coef is not None and self.struct_mean is not None
        assert self.struct_std is not None and self.intercept is not None

        s_scaled = (
            np.clip((struct_raw - self.struct_mean) / self.struct_std, -6.0, 6.0)
            * self.struct_scale
        ).astype(np.float32)
        logits = (s_scaled @ self.struct_coef.T + self.intercept).astype(np.float32)

        words = [tok.lower() for tok in WORD_TOKEN_RE.findall(text)]
        if words:
            w_counts: dict[int, int] = {}
            min_n, max_n = self.word_ngram_range
            nw = len(words)
            for n in range(min_n, max_n + 1):
                if n == 1:
                    for w in words:
                        col = self.word_vocab.get(w)
                        if col is not None:
                            w_counts[col] = w_counts.get(col, 0) + 1
                elif nw >= n:
                    for i in range(nw - n + 1):
                        col = self.word_vocab.get(" ".join(words[i : i + n]))
                        if col is not None:
                            w_counts[col] = w_counts.get(col, 0) + 1
            if w_counts:
                cols = np.fromiter(w_counts.keys(), dtype=np.int64, count=len(w_counts))
                tfs = 1.0 + np.log(np.fromiter(w_counts.values(), dtype=np.float32, count=len(w_counts)))
                weights = tfs * self.word_idf[cols]
                norm = float(np.linalg.norm(weights))
                if norm > 1e-12:
                    weights = weights / norm
                logits += self.word_coef[:, cols] @ weights

        collapsed = WS_COLLAPSE_RE.sub(" ", text.lower())
        c_counts: dict[int, int] = {}
        c_min, c_max = self.char_ngram_range
        for word in collapsed.split():
            padded = f" {word} "
            lw = len(padded)
            for n in range(c_min, c_max + 1):
                if lw >= n:
                    for i in range(lw - n + 1):
                        col = self.char_vocab.get(padded[i : i + n])
                        if col is not None:
                            c_counts[col] = c_counts.get(col, 0) + 1
        if c_counts:
            cols = np.fromiter(c_counts.keys(), dtype=np.int64, count=len(c_counts))
            tfs = 1.0 + np.log(np.fromiter(c_counts.values(), dtype=np.float32, count=len(c_counts)))
            weights = tfs * self.char_idf[cols]
            norm = float(np.linalg.norm(weights))
            if norm > 1e-12:
                weights = weights / norm
            logits += self.char_coef[:, cols] @ weights

        return logits

    def _predict_fallback(self, text: str) -> tuple[str, float]:
        lower = text.lower()
        scores: dict[str, int] = {}
        for cat, kws in FALLBACK_KEYWORDS.items():
            hits = sum(1 for kw in kws if kw in lower)
            if hits > 0:
                scores[cat] = hits
        if not scores:
            return "other", 0.35
        best_cat = max(scores, key=lambda c: scores[c])
        best_hits = scores[best_cat]
        conf = min(0.92, 0.55 + 0.12 * best_hits)
        return best_cat, conf

    def route_document(
        self,
        *,
        old_rel_path: str,
        text: str,
        paragraphs: Sequence[str] | None = None,
        boxes: Sequence[Sequence[float]] | None = None,
        min_confidence: float = 0.70,
        min_alpha_chars: int = 40,
    ) -> RouteDecision:
        t0 = time.perf_counter()
        self._ensure_loaded()
        alpha_count = sum(1 for ch in text if ch.isalpha())
        if alpha_count < min_alpha_chars:
            category = "other"
            confidence = 0.0
        elif self.word_coef is not None:
            struct_raw = extract_structural_features(
                text, paragraphs=paragraphs, boxes=boxes
            )
            t_logits = self._predict_tfidf_logits(text, struct_raw) / max(self.temperature, 1e-4)
            if self._ort_session is not None and self._enc_tok is not None:
                ids, mask, lay = self._enc_tok.encode_for_encoder(
                    text,
                    max_seq_len=self._enc_cfg["max_seq_len"],
                    head_tokens=self._enc_cfg["head_tokens"],
                    tail_tokens=self._enc_cfg["tail_tokens"],
                    unknown_layout_id=self._enc_cfg["unknown_layout_id"],
                )
                e_logits_raw = self._ort_session.run(
                    ["logits"],
                    {
                        "input_ids": ids,
                        "attention_mask": mask,
                        "layout_ids": lay,
                        "struct_feats": struct_raw.reshape(1, -1),
                    },
                )[0][0]
                e_logits = np.asarray(e_logits_raw, dtype=np.float32) / max(self._enc_temp, 1e-4)
                if self.classes != self._enc_classes:
                    e_map = {c: i for i, c in enumerate(self._enc_classes)}
                    e_logits = np.array(
                        [e_logits[e_map[c]] for c in self.classes], dtype=np.float32
                    )
                fused = 0.65 * t_logits + 0.35 * e_logits
                probs = _softmax_np(fused.reshape(1, -1), temperature=1.0)[0]
            else:
                probs = _softmax_np(t_logits.reshape(1, -1), temperature=1.0)[0]
            idx = int(np.argmax(probs))
            category = self.classes[idx]
            confidence = float(probs[idx])
        else:
            category, confidence = self._predict_fallback(text)

        iso_date = extract_safe_iso_date(text)
        needs_review = alpha_count < min_alpha_chars or confidence < min_confidence or category == "other"
        ext = Path(old_rel_path).suffix.lower()
        safe_ext = ext if ext in ALLOWED_EXTENSIONS else ".txt"
        slug = sanitize_title_slug(text, Path(old_rel_path).stem)

        if needs_review:
            target_folder = "review_queue"
            prefix = iso_date if iso_date else "review"
        else:
            base_folder = CATEGORY_FOLDERS.get(category, "review_queue")
            target_folder = f"{base_folder}/{iso_date[:4]}" if iso_date else base_folder
            prefix = iso_date if iso_date else "undated"

        filename = f"{prefix}_{category}_{slug}{safe_ext}"
        proposed_rel = f"{target_folder}/{filename}"
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return RouteDecision(
            old_rel_path=old_rel_path,
            category=category,
            iso_date=iso_date,
            confidence=round(confidence, 4),
            needs_review=needs_review,
            target_folder=target_folder,
            suggested_filename=filename,
            proposed_rel_path=proposed_rel,
            backend_mode=self.backend_mode,
            latency_ms=elapsed_ms,
        )

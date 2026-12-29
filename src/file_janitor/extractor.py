from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET
import zipfile

import pymupdf

TEXT_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".txt",
        ".md",
        ".csv",
        ".json",
        ".log",
        ".eml",
        ".py",
        ".rs",
        ".toml",
        ".yaml",
        ".yml",
        ".xml",
        ".html",
        ".htm",
    }
)
OFFICE_EXTENSIONS: frozenset[str] = frozenset({".docx", ".xlsx", ".pptx"})
PDF_EXTENSIONS: frozenset[str] = frozenset({".pdf"})
EXTRACTABLE_EXTENSIONS: frozenset[str] = (
    TEXT_EXTENSIONS | OFFICE_EXTENSIONS | PDF_EXTENSIONS
)

PRESERVE_HYPHEN_PREFIXES: frozenset[str] = frozenset(
    {
        "anti",
        "co",
        "cross",
        "ex",
        "extra",
        "high",
        "inter",
        "long",
        "low",
        "mid",
        "multi",
        "non",
        "post",
        "pre",
        "re",
        "self",
        "semi",
        "short",
        "sub",
        "well",
    }
)

MIME_HEADER_RE = re.compile(
    r"(?i)^(?:message-id|mime-version|content-type|content-transfer-encoding|"
    r"x-from|x-to|x-cc|x-bcc|x-folder|x-origin|x-filename|return-path|"
    r"received|dkim-signature):[ \t]*.*$"
)
FORWARD_DIVIDER_RE = re.compile(
    r"(?i)^[ \t]*(?:-{2,}[ \t]*forwarded by.*|\d{1,2}:\d{2}(?::\d{2})?[ \t]*(?:am|pm)?[ \t]*-{3,}|"
    r"-{2,}[ \t]*original message[ \t]*-{2,}|"
    r"begin forwarded message:|on[ \t]+.+wrote:)[ \t]*$"
)
INLINE_ENVELOPE_RE = re.compile(
    r"^[ \t]*(?:(?:to|cc|bcc|from|sent|date|subject):[ \t]*.*|"
    r"please respond to[ \t]+.*|"
    r"-[ \t]*winmail\.dat[ \t]*)$",
    re.IGNORECASE,
)
DEHYPHENATE_RE = re.compile(r"([A-Za-z]{2,})-\r?\n[ \t]*([a-z]{2,})")
STANDALONE_PAGE_NUM_RE = re.compile(
    r"(?i)^[ \t]*(?:page[ \t]+[0-9]+(?:[ \t]+of[ \t]+[0-9]+)?|"
    r"[-–—]?[ \t]*[0-9]{1,4}[ \t]*[-–—]?)[ \t]*$"
)
DIGIT_RE = re.compile(r"[0-9]+")
TABLE_BORDER_RE = re.compile(r"^[ \t]*[+|─━═┌┐└┘├┤┬┴┼╔╗╚╝╠╣╦╩╬\-=]{3,}[ \t]*$")
TRAILING_SPACE_RE = re.compile(r"[ \t]+$", re.MULTILINE)
EXCESS_BLANK_RE = re.compile(r"\n{3,}")

MD_HEADING_RE = re.compile(r"^(#{1,4})[ \t]+(.+?)[ \t]*$")
NUMBERED_HEADING_RE = re.compile(
    r"^(?:(?:NOTE|Note|ITEM|Item|SECTION|Section)[ \t]+\d+[A-Za-z]?(?:[ \t]*[-–—.:][ \t]*.*)?|"
    r"(?:\(\s*\d+\s*\)|\d+\.\d+(?:\.\d+)?[.)]?|\d+[.)])[ \t]+[A-Z][^\n]{1,88})$"
)
ALL_CAPS_HEADING_RE = re.compile(r"^[A-Z][A-Z0-9 &/,\-'()]{2,78}:?$")


@dataclass(frozen=True)
class ExtractedDocument:
    rel_path: str
    title: str
    source_type: str
    raw_text: str
    cleaned_text: str
    raw_bytes: int
    clean_bytes: int
    content_hash: str
    paragraphs: tuple[str, ...]
    boxes: tuple[tuple[float, float, float, float], ...]


@dataclass(frozen=True)
class DocumentChunk:
    doc_id: str
    chunk_index: int
    title: str
    heading_path: str
    text: str
    char_count: int


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _header_footer_key(line: str) -> str:
    collapsed = " ".join(line.strip().split())
    return DIGIT_RE.sub("#", collapsed).casefold()


def strip_repeated_headers_footers(pages: list[str]) -> list[str]:
    if not pages:
        return []
    page_lines = [_normalize_newlines(p).split("\n") for p in pages]
    num_pages = len(page_lines)
    if num_pages < 2:
        return ["\n".join(lines) for lines in page_lines]

    top_counts: Counter[str] = Counter()
    bottom_counts: Counter[str] = Counter()
    for lines in page_lines:
        non_empty = [ln.strip() for ln in lines if ln.strip()]
        top_counts.update({_header_footer_key(ln) for ln in non_empty[:2] if len(ln) <= 120})
        bottom_counts.update({_header_footer_key(ln) for ln in non_empty[-2:] if len(ln) <= 120})

    min_hits = max(2, math.ceil(num_pages * 0.5))
    repeated_top = {k for k, cnt in top_counts.items() if cnt >= min_hits}
    repeated_bottom = {k for k, cnt in bottom_counts.items() if cnt >= min_hits}

    cleaned_pages: list[str] = []
    for lines in page_lines:
        non_empty_idx = [i for i, ln in enumerate(lines) if ln.strip()]
        top_zone = set(non_empty_idx[:2])
        bottom_zone = set(non_empty_idx[-2:])
        kept: list[str] = []
        for idx, ln in enumerate(lines):
            stripped = ln.strip()
            if not stripped:
                kept.append("")
                continue
            if STANDALONE_PAGE_NUM_RE.match(stripped):
                continue
            key = _header_footer_key(stripped)
            if idx in top_zone and key in repeated_top:
                continue
            if idx in bottom_zone and key in repeated_bottom:
                continue
            kept.append(ln)
        cleaned_pages.append("\n".join(kept))
    return cleaned_pages


def sanitize_text(raw_text: str, *, pages: list[str] | None = None) -> str:
    text = "\n\n".join(strip_repeated_headers_footers(pages)) if pages else _normalize_newlines(raw_text)

    def _rejoin(match: re.Match[str]) -> str:
        prefix, suffix = match.group(1), match.group(2)
        if prefix.casefold() in PRESERVE_HYPHEN_PREFIXES:
            return f"{prefix}-{suffix}"
        return f"{prefix}{suffix}"

    text = DEHYPHENATE_RE.sub(_rejoin, text)
    lines = text.split("\n")
    kept: list[str] = []
    in_header_block = True
    for raw_line in lines:
        stripped = raw_line.strip()
        if not stripped:
            in_header_block = False
            kept.append("")
            continue
        if in_header_block and MIME_HEADER_RE.match(stripped):
            continue
        in_header_block = False
        if FORWARD_DIVIDER_RE.match(stripped):
            continue
        if TABLE_BORDER_RE.match(stripped):
            continue
        if STANDALONE_PAGE_NUM_RE.match(stripped):
            continue
        if INLINE_ENVELOPE_RE.match(stripped) and len(kept) > 6:
            continue
        kept.append(raw_line)

    cleaned = "\n".join(kept)
    cleaned = TRAILING_SPACE_RE.sub("", cleaned)
    cleaned = EXCESS_BLANK_RE.sub("\n\n", cleaned).strip()
    return cleaned if cleaned else _normalize_newlines(raw_text).strip()


def _extract_pdf(path: Path) -> tuple[str, list[str], tuple[str, ...], tuple[tuple[float, float, float, float], ...]]:
    pages: list[str] = []
    paragraphs: list[str] = []
    boxes: list[tuple[float, float, float, float]] = []
    with pymupdf.open(str(path)) as doc:
        max_pages = min(len(doc), 25)
        for p_idx in range(max_pages):
            page = doc[p_idx]
            pages.append(page.get_text("text") or "")
            if p_idx == 0:
                w = max(float(page.rect.width), 1.0)
                h = max(float(page.rect.height), 1.0)
                for block in page.get_text("blocks"):
                    if len(block) >= 5 and isinstance(block[4], str):
                        btxt = " ".join(block[4].split()).strip()
                        if btxt:
                            x0 = max(0.0, min(1.0, float(block[0]) / w))
                            y0 = max(0.0, min(1.0, float(block[1]) / h))
                            x1 = max(0.0, min(1.0, float(block[2]) / w))
                            y1 = max(0.0, min(1.0, float(block[3]) / h))
                            paragraphs.append(btxt)
                            boxes.append((x0, y0, x1, y1))
    return "\n\n".join(pages), pages, tuple(paragraphs), tuple(boxes)


def _extract_docx_xml(path: Path) -> tuple[str, tuple[str, ...]]:
    paragraphs: list[str] = []
    with zipfile.ZipFile(path, "r") as zf:
        if "word/document.xml" not in zf.namelist():
            return "", ()
        xml_bytes = zf.read("word/document.xml")
    root = ET.fromstring(xml_bytes)
    for elem in root.iter():
        if elem.tag.endswith("}p") or elem.tag == "p":
            runs: list[str] = []
            for sub in elem.iter():
                if (sub.tag.endswith("}t") or sub.tag == "t") and sub.text:
                    runs.append(sub.text)
                elif sub.tag.endswith("}tab") or sub.tag == "tab":
                    runs.append(" ")
            line = "".join(runs).strip()
            if line:
                paragraphs.append(line)
    return "\n".join(paragraphs), tuple(paragraphs)


def _extract_xlsx_xml(path: Path) -> str:
    strings: list[str] = []
    with zipfile.ZipFile(path, "r") as zf:
        if "xl/sharedStrings.xml" in zf.namelist():
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for elem in root.iter():
                if (elem.tag.endswith("}t") or elem.tag == "t") and elem.text:
                    val = elem.text.strip()
                    if val:
                        strings.append(val)
    return "\n".join(strings)


def _extract_pptx_xml(path: Path) -> str:
    slides: list[str] = []
    with zipfile.ZipFile(path, "r") as zf:
        slide_names = sorted(
            n for n in zf.namelist() if n.startswith("ppt/slides/slide") and n.endswith(".xml")
        )
        for name in slide_names[:40]:
            root = ET.fromstring(zf.read(name))
            runs: list[str] = []
            for elem in root.iter():
                if (elem.tag.endswith("}t") or elem.tag == "t") and elem.text:
                    val = elem.text.strip()
                    if val:
                        runs.append(val)
            if runs:
                slides.append(" ".join(runs))
    return "\n\n".join(slides)


def extract_document(
    abs_path: Path,
    rel_path: str,
    *,
    max_file_bytes: int = 8 * 1024 * 1024,
) -> ExtractedDocument:
    ext = abs_path.suffix.lower()
    raw_bytes = abs_path.stat().st_size
    raw_text = ""
    pages: list[str] | None = None
    paragraphs: tuple[str, ...] = ()
    boxes: tuple[tuple[float, float, float, float], ...] = ()

    if raw_bytes <= max_file_bytes:
        try:
            if ext == ".pdf":
                raw_text, pages, paragraphs, boxes = _extract_pdf(abs_path)
            elif ext == ".docx":
                raw_text, paragraphs = _extract_docx_xml(abs_path)
            elif ext == ".xlsx":
                raw_text = _extract_xlsx_xml(abs_path)
            elif ext == ".pptx":
                raw_text = _extract_pptx_xml(abs_path)
            elif ext in TEXT_EXTENSIONS:
                with abs_path.open("rb") as fh:
                    blob = fh.read(max_file_bytes)
                raw_text = blob.decode("utf-8", errors="replace")
        except (OSError, zipfile.BadZipFile, ET.ParseError, RuntimeError):
            raw_text = ""

    cleaned_text = sanitize_text(raw_text, pages=pages) if raw_text else ""
    clean_bytes = len(cleaned_text.encode("utf-8"))
    content_hash = hashlib.blake2b(cleaned_text.encode("utf-8"), digest_size=16).hexdigest()
    title = Path(rel_path).stem.replace("_", " ").replace("-", " ").strip() or Path(rel_path).name

    return ExtractedDocument(
        rel_path=rel_path,
        title=title,
        source_type=ext.lstrip(".") or "bin",
        raw_text=raw_text,
        cleaned_text=cleaned_text,
        raw_bytes=raw_bytes,
        clean_bytes=clean_bytes,
        content_hash=content_hash,
        paragraphs=paragraphs,
        boxes=boxes,
    )


def chunk_document(
    doc_id: str,
    title: str,
    cleaned_text: str,
    *,
    max_chars: int = 900,
    overlap_chars: int = 150,
    min_chunk_chars: int = 20,
) -> list[DocumentChunk]:
    text = cleaned_text.strip()
    if not text:
        return [
            DocumentChunk(
                doc_id=doc_id,
                chunk_index=0,
                title=title,
                heading_path=title,
                text=title,
                char_count=len(title),
            )
        ]

    sections: list[tuple[str, list[str]]] = []
    heading_stack: list[str] = [title]
    current_lines: list[str] = []

    for line in text.split("\n"):
        stripped = line.strip()
        md_m = MD_HEADING_RE.match(stripped)
        if md_m:
            if current_lines:
                sections.append((" > ".join(heading_stack), current_lines))
                current_lines = []
            level = len(md_m.group(1))
            heading = md_m.group(2).strip()
            heading_stack = [title] + heading_stack[1:level] + [heading]
            current_lines.append(heading)
            continue
        if (
            stripped
            and len(stripped) <= 88
            and (NUMBERED_HEADING_RE.match(stripped) or (len(stripped) >= 4 and ALL_CAPS_HEADING_RE.match(stripped)))
        ):
            if current_lines:
                sections.append((" > ".join(heading_stack), current_lines))
                current_lines = []
            heading_stack = [title, stripped.rstrip(":")]
            current_lines.append(stripped)
            continue
        current_lines.append(line)

    if current_lines:
        sections.append((" > ".join(heading_stack), current_lines))

    chunks: list[DocumentChunk] = []
    idx = 0
    for heading_path, lines in sections:
        body = "\n".join(lines).strip()
        if not body:
            continue
        if len(body) <= max_chars:
            if len(body) >= min_chunk_chars or not chunks:
                chunks.append(
                    DocumentChunk(
                        doc_id=doc_id,
                        chunk_index=idx,
                        title=title,
                        heading_path=heading_path,
                        text=body,
                        char_count=len(body),
                    )
                )
                idx += 1
            continue

        start = 0
        while start < len(body):
            end = min(len(body), start + max_chars)
            if end < len(body):
                split_at = body.rfind("\n", start + max_chars // 2, end)
                if split_at == -1:
                    split_at = body.rfind(" ", start + max_chars // 2, end)
                if split_at > start:
                    end = split_at
            piece = body[start:end].strip()
            if piece and (len(piece) >= min_chunk_chars or not chunks):
                chunks.append(
                    DocumentChunk(
                        doc_id=doc_id,
                        chunk_index=idx,
                        title=title,
                        heading_path=heading_path,
                        text=piece,
                        char_count=len(piece),
                    )
                )
                idx += 1
            if end >= len(body):
                break
            next_start = max(end - overlap_chars, start + 1)
            if next_start > 0 and next_start < len(body) and not body[next_start - 1].isspace():
                ws_pos = next_start
                while ws_pos < end and not body[ws_pos].isspace():
                    ws_pos += 1
                while ws_pos < end and body[ws_pos].isspace():
                    ws_pos += 1
                if ws_pos < end:
                    next_start = ws_pos
            start = next_start

    return chunks

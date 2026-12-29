from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import stat

FILE_ATTRIBUTE_REPARSE_POINT = 0x0400

INTERNAL_DIRS: frozenset[str] = frozenset({".janitor", ".janitor_quarantine"})
RESERVED_WIN_NAMES: frozenset[str] = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)
INVALID_WIN_CHARS: frozenset[str] = frozenset({'<', '>', '"', '|', '?', '*'})


class SandboxSecurityError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


@dataclass(frozen=True)
class ScannedEntry:
    rel_path: str
    abs_path: Path
    size_bytes: int
    mtime_ns: int
    ext: str


@dataclass(frozen=True)
class WalkReport:
    entries: list[ScannedEntry]
    folders: list[str]
    skipped_lock_files: int
    skipped_reparse_points: int
    skipped_unsafe_names: int


def is_office_lock_name(name: str) -> bool:
    stripped = str(name).strip()
    return stripped.startswith("~$") or stripped.startswith(".~lock.")


def canonicalize_root(root: Path | str) -> Path:
    raw = Path(root)
    if not raw.exists():
        raise FileNotFoundError(f"Sandbox root does not exist: {raw}")
    if not raw.is_dir():
        raise NotADirectoryError(f"Sandbox root is not a directory: {raw}")
    return Path(os.path.realpath(raw))


def is_reparse_or_symlink(
    path: Path, dir_entry: os.DirEntry[str] | None = None
) -> bool:
    try:
        if dir_entry is not None:
            if dir_entry.is_symlink():
                return True
            st = dir_entry.stat(follow_symlinks=False)
        else:
            if path.is_symlink():
                return True
            st = os.lstat(path)
    except OSError:
        return False
    if stat.S_ISLNK(st.st_mode):
        return True
    attrs = getattr(st, "st_file_attributes", 0)
    return bool(attrs & FILE_ATTRIBUTE_REPARSE_POINT)


def _check_segment(
    seg: str,
    *,
    is_first: bool,
    allow_internal: bool,
    allow_quarantine: bool,
) -> None:
    if not seg:
        raise SandboxSecurityError("path_escape", "Empty path segment is forbidden")
    if seg in {".", ".."}:
        raise SandboxSecurityError("path_escape", f"Traversal segment rejected: {seg!r}")
    if ":" in seg:
        raise SandboxSecurityError("ads_stream", f"NTFS Alternate Data Stream rejected: {seg!r}")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in seg):
        raise SandboxSecurityError("invalid_chars", f"Control character rejected in {seg!r}")
    if any(ch in INVALID_WIN_CHARS for ch in seg):
        raise SandboxSecurityError("invalid_chars", f"Illegal Windows path character in {seg!r}")
    if seg.endswith(".") or seg.endswith(" ") or seg.startswith(" "):
        raise SandboxSecurityError(
            "trailing_dot_space",
            f"Trailing dot or leading/trailing space rejected: {seg!r}",
        )
    if is_office_lock_name(seg):
        raise SandboxSecurityError("office_lock", f"Temporary Office lock file rejected: {seg!r}")
    stem = seg.split(".")[0].upper()
    if stem in RESERVED_WIN_NAMES:
        raise SandboxSecurityError(
            "reserved_name", f"Windows reserved device name rejected: {seg!r}"
        )
    lower_seg = seg.lower()
    if is_first and lower_seg == ".janitor" and not allow_internal:
        raise SandboxSecurityError("internal_dir", "Direct access to .janitor is forbidden")
    if is_first and lower_seg == ".janitor_quarantine" and not allow_quarantine:
        raise SandboxSecurityError(
            "internal_dir", "Direct access to .janitor_quarantine is forbidden"
        )
    if not is_first and lower_seg in INTERNAL_DIRS:
        raise SandboxSecurityError("internal_dir", f"Reserved internal segment rejected: {seg!r}")


def validate_relative_path(
    rel_path: str,
    *,
    allow_dot: bool = False,
    allow_internal: bool = False,
    allow_quarantine: bool = False,
) -> str:
    if not isinstance(rel_path, str) or not rel_path:
        raise SandboxSecurityError("empty_path", "Relative path must be non-empty")
    if "\x00" in rel_path:
        raise SandboxSecurityError("invalid_chars", "NUL byte rejected")
    if allow_dot and rel_path == ".":
        return "."
    if "\\" in rel_path:
        raise SandboxSecurityError(
            "path_escape", f"Backslashes are forbidden in canonical paths: {rel_path!r}"
        )
    if rel_path.startswith("/") or rel_path.startswith("~"):
        raise SandboxSecurityError(
            "path_escape", f"Absolute or home-relative path rejected: {rel_path!r}"
        )
    if ":" in rel_path:
        raise SandboxSecurityError(
            "ads_stream", f"Colon / drive / ADS syntax rejected: {rel_path!r}"
        )
    if rel_path.endswith("/"):
        raise SandboxSecurityError(
            "path_escape", f"Trailing slash rejected: {rel_path!r}"
        )
    segments = rel_path.split("/")
    for idx, seg in enumerate(segments):
        _check_segment(
            seg,
            is_first=(idx == 0),
            allow_internal=allow_internal,
            allow_quarantine=allow_quarantine,
        )
    return "/".join(segments)


def safe_resolve_under_root(
    root: Path | str,
    rel_path: str,
    *,
    allow_dot: bool = False,
    allow_internal: bool = False,
    allow_quarantine: bool = False,
) -> tuple[str, Path]:
    canon_root = canonicalize_root(root)
    norm_rel = validate_relative_path(
        rel_path,
        allow_dot=allow_dot,
        allow_internal=allow_internal,
        allow_quarantine=allow_quarantine,
    )
    if norm_rel == ".":
        return ".", canon_root

    cur = canon_root
    for seg in norm_rel.split("/"):
        cur = cur / seg
        if cur.exists() or cur.is_symlink():
            if is_reparse_or_symlink(cur):
                raise SandboxSecurityError(
                    "reparse_point",
                    f"NTFS reparse point or symlink blocked: {norm_rel!r}",
                )

    real_target = Path(os.path.realpath(cur))
    norm_root_path = Path(os.path.normcase(str(canon_root)))
    norm_target_path = Path(os.path.normcase(str(real_target)))
    if not norm_target_path.is_relative_to(norm_root_path):
        raise SandboxSecurityError(
            "path_escape",
            f"Resolved path escapes sandbox root: {rel_path!r}",
        )
    return norm_rel, cur


def compute_file_sha256(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def safe_walk_files(root: Path | str, *, subpath: str = ".") -> WalkReport:
    canon_root = canonicalize_root(root)
    norm_sub, start_dir = safe_resolve_under_root(canon_root, subpath, allow_dot=True)
    if not start_dir.exists() or not start_dir.is_dir():
        raise FileNotFoundError(f"Subpath does not exist or is not a directory: {norm_sub}")

    entries: list[ScannedEntry] = []
    folders: list[str] = []
    skipped_lock = 0
    skipped_reparse = 0
    skipped_unsafe = 0

    stack: list[tuple[Path, str]] = [
        (start_dir, "" if norm_sub == "." else norm_sub)
    ]

    while stack:
        cur_dir, rel_prefix = stack.pop()
        try:
            with os.scandir(cur_dir) as it:
                dir_items = sorted(it, key=lambda e: e.name.casefold())
        except OSError:
            continue

        subdirs: list[tuple[Path, str]] = []
        for entry in dir_items:
            name = entry.name
            if not rel_prefix and name.lower() in INTERNAL_DIRS:
                continue
            if is_office_lock_name(name):
                skipped_lock += 1
                continue
            entry_path = Path(entry.path)
            if is_reparse_or_symlink(entry_path, dir_entry=entry):
                skipped_reparse += 1
                continue
            rel = f"{rel_prefix}/{name}" if rel_prefix else name
            try:
                norm_rel = validate_relative_path(rel)
            except SandboxSecurityError:
                skipped_unsafe += 1
                continue

            try:
                st = entry.stat(follow_symlinks=False)
            except OSError:
                skipped_unsafe += 1
                continue

            if stat.S_ISDIR(st.st_mode):
                folders.append(norm_rel)
                subdirs.append((entry_path, norm_rel))
            elif stat.S_ISREG(st.st_mode):
                ext = entry_path.suffix.lower()
                entries.append(
                    ScannedEntry(
                        rel_path=norm_rel,
                        abs_path=entry_path,
                        size_bytes=int(st.st_size),
                        mtime_ns=int(st.st_mtime_ns),
                        ext=ext,
                    )
                )

        for item in reversed(subdirs):
            stack.append(item)

    entries.sort(key=lambda item: item.rel_path.casefold())
    folders.sort(key=lambda item: item.casefold())
    return WalkReport(
        entries=entries,
        folders=folders,
        skipped_lock_files=skipped_lock,
        skipped_reparse_points=skipped_reparse,
        skipped_unsafe_names=skipped_unsafe,
    )

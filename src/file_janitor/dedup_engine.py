from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import re
from typing import Sequence
import unicodedata

from datasketch import MinHash, MinHashLSH, MinHashLSHEnsemble
import numpy as np

_NON_WORD = re.compile(r"[^\w\s]+", re.UNICODE)
_SPACES = re.compile(r"\s+", re.UNICODE)
_ALNUM_TOKEN = re.compile(r"[a-z0-9]+", re.ASCII)
_MID_SENTENCE_PROPER = re.compile(r"(?<=[a-z0-9,;:\-\(\)]\s)([A-Z][a-z]{2,})")

CHAR_K = 5
NUM_PERM = 128
SEED = 42
LSH_THRESHOLD = 0.55
ENSEMBLE_THRESHOLD = 0.75
ENSEMBLE_NUM_PART = 8
NEAR_JACCARD_CHAR5 = 0.735
NEAR_JACCARD_WORD1 = 0.82
WRAPPER_CONTAINMENT_CHAR5 = 0.985
PARTIAL_CONTAINMENT_CHAR5 = 0.88
PARTIAL_MAX_WORD_RATIO = 0.78
PARTIAL_MIN_JACCARD_CHAR5 = 0.35
TEMPLATE_GUARD_MIN_CHAR5 = 0.35


@dataclass(frozen=True)
class CachedSketch:
    content_hash: str
    normalized_hash: str
    word_count: int
    minhash_u32: bytes
    anchors: frozenset[str]
    normalized_text: str


@dataclass(frozen=True)
class DedupItem:
    rel_path: str
    size_bytes: int
    sha256: str
    content_hash: str
    sketch: CachedSketch | None


@dataclass(frozen=True)
class DuplicatePair:
    path_a: str
    path_b: str
    relation: str
    reason: str
    jaccard_char5: float
    max_containment: float


@dataclass(frozen=True)
class DuplicateCluster:
    primary_path: str
    duplicate_paths: tuple[str, ...]
    relation: str
    reason: str


@dataclass(frozen=True)
class DedupReport:
    clusters: list[DuplicateCluster]
    pairs: list[DuplicatePair]
    exact_pairs: int
    near_pairs: int
    partial_pairs: int
    template_siblings_blocked: int
    candidate_pairs_evaluated: int


def normalize_text(text: str) -> str:
    folded = unicodedata.normalize("NFKC", text).casefold()
    stripped = _NON_WORD.sub("", folded)
    return _SPACES.sub(" ", stripped).strip()


def extract_fact_anchors(raw_text: str) -> frozenset[str]:
    nfkc = unicodedata.normalize("NFKC", raw_text)
    numeric_tokens = {
        tok
        for tok in _ALNUM_TOKEN.findall(nfkc.casefold())
        if any(ch.isdigit() for ch in tok)
    }
    proper_tokens = {
        match.group(1).casefold()
        for match in _MID_SENTENCE_PROPER.finditer(nfkc)
    }
    return frozenset(numeric_tokens | proper_tokens)


def char_shingles(normalized: str, k: int = CHAR_K) -> frozenset[str]:
    if not normalized:
        return frozenset()
    if len(normalized) <= k:
        return frozenset({normalized})
    return frozenset(normalized[i : i + k] for i in range(len(normalized) - k + 1))


def build_cached_sketch(content_hash: str, raw_text: str) -> CachedSketch:
    normalized = normalize_text(raw_text)
    norm_hash = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    words = normalized.split(" ") if normalized else []
    c_set = char_shingles(normalized, k=CHAR_K)
    mh = MinHash(num_perm=NUM_PERM, seed=SEED)
    if c_set:
        mh.update_batch([s.encode("utf-8") for s in c_set])
    arr = np.asarray(mh.hashvalues, dtype=np.uint32)
    anchors = extract_fact_anchors(raw_text)
    return CachedSketch(
        content_hash=content_hash,
        normalized_hash=norm_hash,
        word_count=len(words),
        minhash_u32=arr.tobytes(),
        anchors=anchors,
        normalized_text=normalized,
    )


def restore_minhash(sketch: CachedSketch) -> MinHash:
    mh = MinHash(num_perm=NUM_PERM, seed=SEED)
    arr = np.frombuffer(sketch.minhash_u32, dtype=np.uint32).copy()
    if len(arr) == NUM_PERM:
        mh.hashvalues = arr
    return mh


def serialize_anchors(anchors: frozenset[str]) -> str:
    return json.dumps(sorted(anchors), separators=(",", ":"))


def deserialize_anchors(raw_json: str) -> frozenset[str]:
    if not raw_json:
        return frozenset()
    return frozenset(str(x) for x in json.loads(raw_json))


def _exact_jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a and not b:
        return 1.0
    union = len(a | b)
    return (len(a & b) / union) if union else 0.0


def _exact_containment(a: frozenset[str], b: frozenset[str]) -> float:
    if not a:
        return 1.0 if not b else 0.0
    return len(a & b) / len(a)


class _UnionFind:
    def __init__(self, items: Sequence[str]) -> None:
        self._parent = {item: item for item in items}

    def find(self, x: str) -> str:
        root = x
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[x] != root:
            nxt = self._parent[x]
            self._parent[x] = root
            x = nxt
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self._parent[rb] = ra
            else:
                self._parent[ra] = rb


def _primary_sort_key(rel_path: str) -> tuple[int, int, str]:
    lower = rel_path.casefold()
    deprioritized = int(
        any(tok in lower for tok in ("inbox", "download", "messy", "copy", "dup", "temp", "unsorted"))
    )
    depth = rel_path.count("/")
    return (deprioritized, depth, lower)


def _classify_text_pair(
    path_a: str,
    sketch_a: CachedSketch,
    path_b: str,
    sketch_b: CachedSketch,
) -> DuplicatePair:
    if sketch_a.normalized_hash == sketch_b.normalized_hash and sketch_a.word_count > 0:
        return DuplicatePair(
            path_a=path_a,
            path_b=path_b,
            relation="exact_duplicate",
            reason="normalized_sha256_match",
            jaccard_char5=1.0,
            max_containment=1.0,
        )

    words_a = sketch_a.normalized_text.split(" ") if sketch_a.normalized_text else []
    words_b = sketch_b.normalized_text.split(" ") if sketch_b.normalized_text else []
    c_a = char_shingles(sketch_a.normalized_text, k=CHAR_K)
    c_b = char_shingles(sketch_b.normalized_text, k=CHAR_K)
    j_char5 = _exact_jaccard(c_a, c_b)
    j_word1 = _exact_jaccard(frozenset(words_a), frozenset(words_b))
    c_max = max(_exact_containment(c_a, c_b), _exact_containment(c_b, c_a))
    max_w = max(len(words_a), len(words_b))
    w_ratio = (min(len(words_a), len(words_b)) / max_w) if max_w else 1.0

    if words_a and Counter(words_a) == Counter(words_b):
        return DuplicatePair(
            path_a=path_a,
            path_b=path_b,
            relation="near_duplicate",
            reason="word_multiset_reorder",
            jaccard_char5=j_char5,
            max_containment=c_max,
        )

    if c_max >= WRAPPER_CONTAINMENT_CHAR5 and w_ratio >= PARTIAL_MAX_WORD_RATIO:
        return DuplicatePair(
            path_a=path_a,
            path_b=path_b,
            relation="near_duplicate",
            reason="boilerplate_wrapper_containment",
            jaccard_char5=j_char5,
            max_containment=c_max,
        )

    if (
        c_max >= PARTIAL_CONTAINMENT_CHAR5
        and w_ratio < PARTIAL_MAX_WORD_RATIO
        and j_char5 >= PARTIAL_MIN_JACCARD_CHAR5
    ):
        return DuplicatePair(
            path_a=path_a,
            path_b=path_b,
            relation="partial_overlap",
            reason="asymmetric_containment_threshold",
            jaccard_char5=j_char5,
            max_containment=c_max,
        )

    anchors_present = bool(sketch_a.anchors or sketch_b.anchors)
    anchors_match = sketch_a.anchors == sketch_b.anchors

    if (
        j_char5 >= NEAR_JACCARD_CHAR5
        and j_word1 >= NEAR_JACCARD_WORD1
        and (not anchors_present or anchors_match)
    ):
        return DuplicatePair(
            path_a=path_a,
            path_b=path_b,
            relation="near_duplicate",
            reason="fact_consistent_near_duplicate",
            jaccard_char5=j_char5,
            max_containment=c_max,
        )

    if j_char5 >= TEMPLATE_GUARD_MIN_CHAR5 and anchors_present and not anchors_match:
        return DuplicatePair(
            path_a=path_a,
            path_b=path_b,
            relation="template_sibling",
            reason="template_anchor_divergence",
            jaccard_char5=j_char5,
            max_containment=c_max,
        )

    return DuplicatePair(
        path_a=path_a,
        path_b=path_b,
        relation="unrelated",
        reason="below_thresholds",
        jaccard_char5=j_char5,
        max_containment=c_max,
    )


def detect_duplicates(items: Sequence[DedupItem]) -> DedupReport:
    if len(items) < 2:
        return DedupReport([], [], 0, 0, 0, 0, 0)

    by_path = {it.rel_path: it for it in items}
    uf = _UnionFind([it.rel_path for it in items])
    pair_verdicts: dict[tuple[str, str], DuplicatePair] = {}

    size_buckets: dict[int, list[DedupItem]] = defaultdict(list)
    for it in items:
        if it.size_bytes > 0:
            size_buckets[it.size_bytes].append(it)

    for bucket in size_buckets.values():
        if len(bucket) < 2:
            continue
        sha_groups: dict[str, list[DedupItem]] = defaultdict(list)
        for it in bucket:
            sha_groups[it.sha256].append(it)
        for group in sha_groups.values():
            if len(group) < 2:
                continue
            ordered = sorted(group, key=lambda x: _primary_sort_key(x.rel_path))
            anchor = ordered[0]
            for other in ordered[1:]:
                key = (min(anchor.rel_path, other.rel_path), max(anchor.rel_path, other.rel_path))
                pair_verdicts[key] = DuplicatePair(
                    path_a=key[0],
                    path_b=key[1],
                    relation="exact_duplicate",
                    reason="raw_sha256_match",
                    jaccard_char5=1.0,
                    max_containment=1.0,
                )
                uf.union(anchor.rel_path, other.rel_path)

    text_items = [it for it in items if it.sketch is not None and it.sketch.word_count >= 5]
    candidate_pairs: set[tuple[str, str]] = set()

    norm_buckets: dict[str, list[DedupItem]] = defaultdict(list)
    for it in text_items:
        assert it.sketch is not None
        norm_buckets[it.sketch.normalized_hash].append(it)
    for group in norm_buckets.values():
        if len(group) >= 2:
            anchor = group[0]
            for other in group[1:]:
                key = (min(anchor.rel_path, other.rel_path), max(anchor.rel_path, other.rel_path))
                candidate_pairs.add(key)

    if len(text_items) >= 2:
        lsh = MinHashLSH(threshold=LSH_THRESHOLD, num_perm=NUM_PERM)
        ensemble_entries: list[tuple[str, MinHash, int]] = []
        mh_map: dict[str, tuple[MinHash, int]] = {}
        for it in text_items:
            assert it.sketch is not None
            mh = restore_minhash(it.sketch)
            n_shingles = max(1, len(it.sketch.normalized_text) - CHAR_K + 1)
            mh_map[it.rel_path] = (mh, n_shingles)
            lsh.insert(it.rel_path, mh)
            ensemble_entries.append((it.rel_path, mh, n_shingles))

        ensemble = MinHashLSHEnsemble(
            threshold=ENSEMBLE_THRESHOLD,
            num_perm=NUM_PERM,
            num_part=ENSEMBLE_NUM_PART,
        )
        ensemble.index(ensemble_entries)

        for it in text_items:
            mh, n_shingles = mh_map[it.rel_path]
            neighbors = set(lsh.query(mh)) | set(ensemble.query(mh, n_shingles))
            for other_path in neighbors:
                if other_path == it.rel_path:
                    continue
                key = (min(it.rel_path, other_path), max(it.rel_path, other_path))
                if key not in pair_verdicts:
                    candidate_pairs.add(key)

    evaluated = len(pair_verdicts)
    for path_a, path_b in sorted(candidate_pairs):
        if (path_a, path_b) in pair_verdicts:
            continue
        item_a = by_path[path_a]
        item_b = by_path[path_b]
        if item_a.sketch is None or item_b.sketch is None:
            continue
        verdict = _classify_text_pair(path_a, item_a.sketch, path_b, item_b.sketch)
        evaluated += 1
        pair_verdicts[(path_a, path_b)] = verdict
        if verdict.relation in {"exact_duplicate", "near_duplicate"}:
            uf.union(path_a, path_b)

    groups: dict[str, list[str]] = defaultdict(list)
    for it in items:
        groups[uf.find(it.rel_path)].append(it.rel_path)

    clusters: list[DuplicateCluster] = []
    for members in groups.values():
        if len(members) < 2:
            continue
        ordered = sorted(members, key=_primary_sort_key)
        primary = ordered[0]
        dups = tuple(ordered[1:])
        cluster_verdicts = [
            v
            for (a, b), v in pair_verdicts.items()
            if a in members and b in members and v.relation in {"exact_duplicate", "near_duplicate"}
        ]
        rel = (
            "exact_duplicate"
            if cluster_verdicts and all(v.relation == "exact_duplicate" for v in cluster_verdicts)
            else "near_duplicate"
        )
        reason = cluster_verdicts[0].reason if cluster_verdicts else "cluster_match"
        clusters.append(
            DuplicateCluster(
                primary_path=primary,
                duplicate_paths=dups,
                relation=rel,
                reason=reason,
            )
        )
    clusters.sort(key=lambda c: c.primary_path.casefold())

    all_pairs = sorted(pair_verdicts.values(), key=lambda v: (v.path_a, v.path_b))
    exact_cnt = sum(1 for v in all_pairs if v.relation == "exact_duplicate")
    near_cnt = sum(1 for v in all_pairs if v.relation == "near_duplicate")
    partial_cnt = sum(1 for v in all_pairs if v.relation == "partial_overlap")
    template_cnt = sum(1 for v in all_pairs if v.relation == "template_sibling")

    return DedupReport(
        clusters=clusters,
        pairs=all_pairs,
        exact_pairs=exact_cnt,
        near_pairs=near_cnt,
        partial_pairs=partial_cnt,
        template_siblings_blocked=template_cnt,
        candidate_pairs_evaluated=evaluated,
    )

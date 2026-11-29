"""Vector search with pHash near-duplicate grouping."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from .indexer import ImageIndex


@dataclass
class Hit:
    rel: str
    path: Path
    score: Optional[float]
    distance: Optional[int]
    dup_count: int = 1
    dups: list[str] = field(default_factory=list)


def popcount(array: np.ndarray) -> np.ndarray:
    values = np.asarray(array)
    if values.dtype != np.uint64:
        values = values.astype(np.uint64)
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(values).astype(np.int64)
    return np.unpackbits(values.view(np.uint8)).reshape(-1, 64).sum(axis=1, dtype=np.int64)


def hamming_distances(index: ImageIndex, query_hash: int) -> np.ndarray:
    return popcount(index.hashes ^ np.uint64(query_hash))


def query_relative_path(index: ImageIndex, path: Path) -> Optional[str]:
    try:
        return Path(path).resolve().relative_to(index.root.resolve()).as_posix()
    except ValueError:
        return None


def search(
    index: ImageIndex,
    *,
    query_vec: Optional[np.ndarray] = None,
    query_hash: Optional[int] = None,
    mode: str = "combined",
    top_k: int = 12,
    max_distance: int = 6,
    min_score: Optional[float] = None,
    exclude_rel: Optional[str] = None,
) -> list[Hit]:
    if mode not in {"combined", "clip", "hash"}:
        raise ValueError(f"未知检索模式: {mode}")
    if index.count == 0:
        return []
    if query_hash is None:
        raise ValueError("缺少查询图片哈希")

    distances = hamming_distances(index, query_hash)

    if mode == "hash":
        return _search_hash(index, distances, top_k, max_distance, exclude_rel)

    if query_vec is None or index.dim == 0:
        raise ValueError("该索引没有 CLIP 向量，请改用 --mode hash 或重建索引")

    query = np.asarray(query_vec, dtype=np.float32).reshape(-1)
    if query.shape[0] != index.dim:
        raise ValueError(f"查询向量维度 {query.shape[0]} 与索引 {index.dim} 不一致")
    scores = index.vectors @ query

    if exclude_rel:
        for pos, rel in enumerate(index.rels):
            if rel == exclude_rel:
                scores = scores.copy()
                scores[pos] = -np.inf
                break

    if mode == "clip":
        order = _rank_scores(scores, min(index.count, max(top_k * 2, 32)))
        hits: list[Hit] = []
        for pos in order.tolist():
            score = float(scores[pos])
            if not np.isfinite(score):
                continue
            if min_score is not None and score < min_score:
                continue
            rel = index.rels[pos]
            hits.append(
                Hit(
                    rel=rel,
                    path=index.rel_path(rel),
                    score=score,
                    distance=int(distances[pos]),
                )
            )
            if len(hits) >= top_k:
                break
        return hits

    groups = _semantic_groups(index, scores, top_k, max_distance)
    hits = _groups_to_hits(index, groups, scores, distances, mode="combined")
    hits = [hit for hit in hits if hit.score is not None and np.isfinite(hit.score)]
    if min_score is not None:
        hits = [hit for hit in hits if hit.score >= min_score]
    return hits[:top_k]


def _rank_scores(scores: np.ndarray, pool: int) -> np.ndarray:
    pool = max(1, min(pool, len(scores)))
    if pool >= len(scores):
        candidates = np.arange(len(scores))
    else:
        candidates = np.argpartition(-scores, pool - 1)[:pool]
    return candidates[np.argsort(-scores[candidates], kind="stable")]


def _semantic_groups(
    index: ImageIndex,
    scores: np.ndarray,
    top_k: int,
    max_distance: int,
) -> list[dict]:
    count = len(scores)
    pool = min(count, max(top_k * 8, 64))
    while True:
        candidates = _rank_scores(scores, pool)
        groups = _cluster(index.hashes, candidates, max_distance)
        if len(groups) >= top_k or pool >= count:
            return groups
        pool = min(count, pool * 2)


def _search_hash(
    index: ImageIndex,
    distances: np.ndarray,
    top_k: int,
    max_distance: int,
    exclude_rel: Optional[str],
) -> list[Hit]:
    order = np.lexsort((np.arange(len(distances)), distances))
    if exclude_rel:
        order = np.asarray(
            [pos for pos in order.tolist() if index.rels[pos] != exclude_rel],
            dtype=np.int64,
        )
    if len(order) == 0:
        return []

    pool = min(len(order), max(top_k * 8, 64))
    while True:
        groups = _cluster(index.hashes, order[:pool], max_distance)
        if len(groups) >= top_k or pool >= len(order):
            break
        pool = min(len(order), pool * 2)

    return _groups_to_hits(index, groups[:top_k], None, distances, mode="hash")


def _cluster(
    hashes: np.ndarray,
    positions: np.ndarray,
    max_distance: int,
) -> list[dict]:
    groups: list[dict] = []
    for pos in positions.tolist():
        hashed = int(hashes[pos])
        assigned = None
        for group in groups:
            if (hashed ^ group["hash"]).bit_count() <= max_distance:
                assigned = group
                break
        if assigned is None:
            groups.append({"hash": hashed, "members": [pos]})
        else:
            assigned["members"].append(pos)
    return groups


def _groups_to_hits(
    index: ImageIndex,
    groups: list[dict],
    scores: Optional[np.ndarray],
    distances: np.ndarray,
    *,
    mode: str,
) -> list[Hit]:
    hits: list[Hit] = []
    for group in groups:
        members = group["members"]
        if mode == "hash":
            best = min(
                members,
                key=lambda pos: (
                    int(distances[pos]),
                    -(float(scores[pos]) if scores is not None else 0.0),
                ),
            )
        else:
            assert scores is not None
            best = max(members, key=lambda pos: float(scores[pos]))

        score = float(scores[best]) if scores is not None else None
        distance = int(min(int(distances[pos]) for pos in members))
        rel = index.rels[best]
        dups = [index.rels[pos] for pos in members if pos != best][:5]
        hits.append(
            Hit(
                rel=rel,
                path=index.rel_path(rel),
                score=score,
                distance=distance,
                dup_count=len(members),
                dups=dups,
            )
        )
    return hits
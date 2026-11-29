"""Vector search with dHash near-duplicate grouping."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from .indexer import ImageIndex


@dataclass
class Hit:
    root: Path
    rel: str
    path: Path
    score: Optional[float]
    distance: Optional[int]
    dup_count: int = 1
    paths: list[Path] = field(default_factory=list)
    dups: list[str] = field(default_factory=list)


def popcount(array: np.ndarray) -> np.ndarray:
    values = np.asarray(array)
    if values.dtype != np.uint64:
        values = values.astype(np.uint64)
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(values).astype(np.int64)
    return np.unpackbits(values.view(np.uint8)).reshape(-1, 64).sum(axis=1, dtype=np.int64)


def hamming_distances(index: ImageIndex, query_hash: int) -> np.ndarray:
    return popcount(index.dhashes ^ np.uint64(query_hash))


def search(
    index: ImageIndex,
    *,
    query_vec: Optional[np.ndarray] = None,
    query_hash: Optional[int] = None,
    mode: str = "combined",
    top_k: int = 12,
    max_distance: int = 6,
    min_score: Optional[float] = None,
    exclude_key: Optional[tuple[int, str]] = None,
) -> list[Hit]:
    if mode not in {"combined", "clip", "hash"}:
        raise ValueError(f"未知检索模式: {mode}")
    if index.image_count == 0:
        return []
    if query_hash is None:
        raise ValueError("缺少查询图片哈希")

    paths_by_image = index.filtered_paths_by_image(exclude_key)
    eligible = np.fromiter(
        (bool(paths) for paths in paths_by_image),
        dtype=bool,
        count=index.image_count,
    )
    if not eligible.any():
        return []

    distances = hamming_distances(index, query_hash)

    if mode == "hash":
        return _search_hash(
            index,
            distances,
            eligible,
            paths_by_image,
            top_k,
            max_distance,
        )

    if query_vec is None or index.dim == 0:
        raise ValueError("该索引没有 CLIP 向量，请改用 --mode hash 或运行 index 补算")

    query = np.asarray(query_vec, dtype=np.float32).reshape(-1)
    if query.shape[0] != index.dim:
        raise ValueError(f"查询向量维度 {query.shape[0]} 与索引 {index.dim} 不一致")
    scores = index.vectors @ query

    usable = eligible & index.has_vector
    if not usable.any():
        raise ValueError(
            "索引中没有可用的 CLIP 向量，请运行 index（不加 --no-model）补算，"
            "或使用 --mode hash"
        )

    if mode == "clip":
        usable_positions = np.nonzero(usable)[0]
        pool = len(usable_positions) if min_score is not None else max(top_k * 2, 32)
        order = _rank_scores(scores, usable_positions, pool)
        hits: list[Hit] = []
        for pos in order.tolist():
            score = float(scores[pos])
            if not np.isfinite(score):
                continue
            if min_score is not None and score < min_score:
                continue
            hits.append(
                _image_hit(index, pos, score, int(distances[pos]), paths_by_image)
            )
            if len(hits) >= top_k:
                break
        return hits

    groups = _semantic_groups(
        index, scores, usable, top_k, max_distance
    )
    hits = _groups_to_hits(
        index, groups, scores, distances, paths_by_image, mode="combined"
    )
    hits = [hit for hit in hits if hit.score is not None and np.isfinite(hit.score)]
    if min_score is not None:
        hits = [hit for hit in hits if hit.score >= min_score]
    return hits[:top_k]


def _rank_scores(
    scores: np.ndarray, candidates: np.ndarray, pool: int
) -> np.ndarray:
    candidates = np.asarray(candidates, dtype=np.int64)
    count = len(candidates)
    if count == 0:
        return candidates
    pool = max(1, min(pool, count))
    if pool >= count:
        return candidates[np.argsort(-scores[candidates], kind="stable")]
    selected = np.argpartition(-scores[candidates], pool - 1)[:pool]
    return candidates[selected][
        np.argsort(-scores[candidates[selected]], kind="stable")
    ]


def _semantic_groups(
    index: ImageIndex,
    scores: np.ndarray,
    usable: np.ndarray,
    top_k: int,
    max_distance: int,
) -> list[dict]:
    candidates_all = np.nonzero(usable)[0]
    count = len(candidates_all)
    pool = min(count, max(top_k * 8, 64))
    while True:
        candidates = _rank_scores(scores, candidates_all, pool)
        groups = _cluster(index.dhashes, candidates, max_distance)
        if len(groups) >= top_k or pool >= count:
            return groups
        pool = min(count, pool * 2)


def _search_hash(
    index: ImageIndex,
    distances: np.ndarray,
    eligible: np.ndarray,
    paths_by_image: list[list[int]],
    top_k: int,
    max_distance: int,
) -> list[Hit]:
    candidates = np.nonzero(eligible)[0]
    if len(candidates) == 0:
        return []
    order = candidates[
        np.lexsort((candidates, distances[candidates]))
    ]
    pool = min(len(order), max(top_k * 8, 64))
    while True:
        groups = _cluster(index.dhashes, order[:pool], max_distance)
        if len(groups) >= top_k or pool >= len(order):
            break
        pool = min(len(order), pool * 2)

    return _groups_to_hits(
        index,
        groups[:top_k],
        None,
        distances,
        paths_by_image,
        mode="hash",
    )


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


def _image_hit(
    index: ImageIndex,
    pos: int,
    score: Optional[float],
    distance: int,
    paths_by_image: list[list[int]],
) -> Hit:
    ref_indexes = paths_by_image[pos]
    primary = index.paths[ref_indexes[0]]
    copies = [index.rel_path(index.paths[ref]) for ref in ref_indexes]
    return Hit(
        root=index.root_path(primary),
        rel=primary.rel,
        path=index.rel_path(primary),
        score=score,
        distance=distance,
        dup_count=len(copies),
        paths=copies,
    )


def _groups_to_hits(
    index: ImageIndex,
    groups: list[dict],
    scores: Optional[np.ndarray],
    distances: np.ndarray,
    paths_by_image: list[list[int]],
    *,
    mode: str,
) -> list[Hit]:
    hits: list[Hit] = []
    for group in groups:
        members = group["members"]
        if mode == "hash":
            best = min(members, key=lambda pos: int(distances[pos]))
        else:
            assert scores is not None
            best = max(members, key=lambda pos: float(scores[pos]))

        ref_indexes = paths_by_image[best]
        if not ref_indexes:
            continue
        primary = index.paths[ref_indexes[0]]
        copies = [index.rel_path(index.paths[ref]) for ref in ref_indexes]
        near: list[str] = []
        near_count = 0
        for pos in members:
            if pos == best:
                continue
            for ref in paths_by_image[pos]:
                near_count += 1
                if len(near) < 20:
                    near.append(index.display(index.paths[ref]))

        score = float(scores[best]) if scores is not None else None
        distance = int(min(int(distances[pos]) for pos in members))
        hits.append(
            Hit(
                root=index.root_path(primary),
                rel=primary.rel,
                path=index.rel_path(primary),
                score=score,
                distance=distance,
                dup_count=len(copies) + near_count,
                paths=copies,
                dups=near,
            )
        )
    return hits
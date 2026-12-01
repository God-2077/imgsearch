"""Crop verification, vector search and dHash near-duplicate grouping."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from . import decoder
from .crop import VERIFY_SIDE, CropCandidate, CropMatch, locate_crops, verify_crop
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
    crop_score: Optional[float] = None


# Each verified match also records the copy that was successfully opened.
VerifiedCrops = dict[int, tuple[CropMatch, int]]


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
    query_image: Optional[Image.Image] = None,
    mode: str = "combined",
    top_k: int = 12,
    max_distance: int = 6,
    min_score: Optional[float] = None,
    exclude_key: Optional[tuple[int, str]] = None,
) -> list[Hit]:
    if mode not in {"combined", "clip", "hash"}:
        raise ValueError(f"未知检索模式: {mode}")
    if index.image_count == 0 or top_k <= 0:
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

    usable = eligible & index.has_vector
    scores = None
    if query_vec is not None and index.dim:
        query = np.asarray(query_vec, dtype=np.float32).reshape(-1)
        if query.shape[0] != index.dim:
            raise ValueError(f"查询向量维度 {query.shape[0]} 与索引 {index.dim} 不一致")
        scores = index.vectors @ query

    if mode == "clip":
        if query_vec is None or index.dim == 0:
            raise ValueError("该索引没有 CLIP 向量，请改用 --mode hash 或运行 index 补算")
        if not usable.any():
            raise ValueError(
                "索引中没有可用的 CLIP 向量，请运行 index（不加 --no-model）补算，"
                "或使用 --mode hash"
            )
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

    crop_matches: VerifiedCrops = {}
    if query_image is not None and index.crop_thumbnail_count:
        crop_eligible = eligible
        if scores is not None and min_score is not None:
            crop_eligible = usable & np.isfinite(scores) & (scores >= min_score)
        if crop_eligible.any():
            crop_matches = _verify_crops(index, query_image, crop_eligible, paths_by_image)

    if scores is None or (min_score is None and not usable.any()):
        return _search_hash(
            index, distances, eligible, paths_by_image, top_k, max_distance, crop_matches
        )

    groups = _semantic_groups(
        index, scores, usable & np.isfinite(scores), top_k, max_distance, crop_matches
    )
    hits = _groups_to_hits(
        index, groups, scores, distances, paths_by_image, crop_matches
    )
    if min_score is not None:
        hits = [hit for hit in hits if hit.score is not None and hit.score >= min_score]
    return hits[:top_k]


def _verify_crops(
    index: ImageIndex,
    query: Image.Image,
    eligible: np.ndarray,
    paths_by_image: list[list[int]],
) -> VerifiedCrops:
    candidates = locate_crops(query, index.iter_crop_thumbnails(eligible))
    if not candidates:
        return {}

    def check(candidate: CropCandidate) -> Optional[tuple[int, tuple[CropMatch, int]]]:
        for ref_index in paths_by_image[candidate.position]:
            ref = index.paths[ref_index]
            path = index.rel_path(ref)
            try:
                stat = path.stat()
                if (stat.st_size, stat.st_mtime_ns) != (ref.size, ref.mtime_ns):
                    continue
                image = decoder.load_image(path, max_side=VERIFY_SIDE)
            except (OSError, RuntimeError):
                continue
            match = verify_crop(query, image, candidate)
            if match is not None:
                return candidate.position, (match, ref_index)
            break
        return None

    def rank(item: tuple[int, tuple[CropMatch, int]]) -> tuple[float, float, int]:
        position, (match, _) = item
        return -match.score, match.rgb_error, position

    workers = min(len(candidates), os.cpu_count() or 1, 4)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        matches = [result for result in pool.map(check, candidates) if result is not None]
    return dict(sorted(matches, key=rank))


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
    crop_matches: VerifiedCrops,
) -> list[dict]:
    preferred = np.fromiter(crop_matches, dtype=np.int64)
    candidates_all = np.nonzero(usable)[0]
    if len(preferred):
        candidates_all = candidates_all[~np.isin(candidates_all, preferred)]
    count = len(candidates_all)
    pool = min(count, max(top_k * 8, 64))
    while True:
        candidates = _rank_scores(scores, candidates_all, pool)
        groups = _cluster(index.dhashes, np.concatenate((preferred, candidates)), max_distance)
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
    crop_matches: Optional[VerifiedCrops] = None,
) -> list[Hit]:
    candidates = np.nonzero(eligible)[0]
    if len(candidates) == 0:
        return []
    order = candidates[
        np.lexsort((candidates, distances[candidates]))
    ]
    if crop_matches:
        preferred = np.fromiter(crop_matches, dtype=np.int64)
        order = np.concatenate((preferred, order[~np.isin(order, preferred)]))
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
        crop_matches,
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
    crop_matches: Optional[VerifiedCrops] = None,
) -> list[Hit]:
    hits: list[Hit] = []
    for group in groups:
        members = group["members"]
        # Members are added in ranking order, with verified images first.
        best = members[0]
        ref_indexes = paths_by_image[best]
        if not ref_indexes:
            continue
        crop_match = crop_matches.get(best) if crop_matches else None
        if crop_match is not None:
            _, verified_ref = crop_match
            ref_indexes = [verified_ref, *(ref for ref in ref_indexes if ref != verified_ref)]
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

        score = None
        if scores is not None and index.has_vector[best] and np.isfinite(scores[best]):
            score = float(scores[best])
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
                crop_score=crop_match[0].score if crop_match is not None else None,
            )
        )
    return hits

"""Incremental, content-hash deduplicated index building for local image search."""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import sqlite3
import sys
import time
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Callable, Iterable, Iterator, Optional

import numpy as np
from PIL import Image

from . import decoder
from .crop import THUMBNAIL_SIDE, make_thumbnail
from .embedder import ClipEmbedder, dhash_image

INDEX_VERSION = 2
INDEX_DB = "index.db"
INDEX_FILE = "index.npz"  # legacy v1 file, never read by the new format
DHASH_ONLY = "dhash-only"
UINT64_MASK = (1 << 64) - 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS roots (
    id INTEGER PRIMARY KEY,
    path TEXT NOT NULL UNIQUE
);
CREATE TABLE IF NOT EXISTS images (
    content_hash TEXT PRIMARY KEY,
    dhash INTEGER NOT NULL,
    vector BLOB,
    dim INTEGER NOT NULL DEFAULT 0,
    embedder TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS crop_thumbnails (
    content_hash TEXT PRIMARY KEY REFERENCES images(content_hash) ON DELETE CASCADE,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    pixels BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS paths (
    root_id INTEGER NOT NULL REFERENCES roots(id) ON DELETE CASCADE,
    rel TEXT NOT NULL,
    size INTEGER NOT NULL,
    mtime_ns INTEGER NOT NULL,
    content_hash TEXT NOT NULL REFERENCES images(content_hash),
    PRIMARY KEY (root_id, rel)
);
CREATE INDEX IF NOT EXISTS idx_paths_hash ON paths(content_hash);
CREATE TABLE IF NOT EXISTS failures (
    root_id INTEGER NOT NULL REFERENCES roots(id) ON DELETE CASCADE,
    rel TEXT NOT NULL,
    error TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (root_id, rel)
);
"""


@dataclass
class BuildStats:
    added_images: int = 0
    new_paths: int = 0
    updated_paths: int = 0
    removed_paths: int = 0
    reused_paths: int = 0
    linked_paths: int = 0
    failed_paths: int = 0
    vector_backfilled: int = 0
    vector_failed: int = 0
    total_paths: int = 0
    total_images: int = 0
    skipped_dirs: int = 0
    seconds: float = 0.0
    index_dir: Optional[Path] = None
    embedder: str = DHASH_ONLY
    dim: int = 0
    roots: list[Path] = field(default_factory=list)
    exclude_dirs: list[str] = field(default_factory=list)
    crop_backfilled: int = 0


@dataclass
class PathRef:
    root_id: int
    rel: str
    size: int
    mtime_ns: int
    image: int


@dataclass
class ImageIndex:
    roots: list[Path]
    index_dir: Path
    image_hashes: list[str]
    dhashes: np.ndarray
    vectors: np.ndarray
    has_vector: np.ndarray
    paths: list[PathRef]
    meta: dict[str, str] = field(default_factory=dict)
    root_ids: list[int] = field(default_factory=list)
    paths_by_image: list[list[int]] = field(default_factory=list)
    crop_thumbnail_count: int = 0

    def __post_init__(self) -> None:
        if not self.root_ids:
            self.root_ids = list(range(1, len(self.roots) + 1))
        self._root_by_id = dict(zip(self.root_ids, self.roots))
        if not self.paths_by_image:
            groups: list[list[int]] = [[] for _ in self.image_hashes]
            for index, ref in enumerate(self.paths):
                groups[ref.image].append(index)
            self.paths_by_image = groups

    @property
    def dim(self) -> int:
        return int(self.vectors.shape[1]) if self.vectors.ndim == 2 else 0

    @property
    def image_count(self) -> int:
        return len(self.image_hashes)

    @property
    def count(self) -> int:
        return len(self.paths)

    def root_path(self, ref: PathRef) -> Path:
        root = self._root_by_id.get(ref.root_id)
        if root is None:
            raise RuntimeError(f"索引中缺少根目录 ID {ref.root_id}")
        return root

    def rel_path(self, ref: PathRef) -> Path:
        return self.root_path(ref) / ref.rel.replace("/", os.sep)

    def path_for_key(self, key: tuple[int, str]) -> Path:
        root = self._root_by_id.get(key[0])
        if root is None:
            raise RuntimeError(f"索引中缺少根目录 ID {key[0]}")
        return root / key[1].replace("/", os.sep)

    def display(self, ref: PathRef) -> str:
        if len(self.roots) == 1:
            return ref.rel
        return str(self.rel_path(ref))

    def filtered_paths_by_image(
        self, exclude_key: Optional[tuple[int, str]] = None
    ) -> list[list[int]]:
        if exclude_key is None:
            return self.paths_by_image
        groups: list[list[int]] = [[] for _ in self.image_hashes]
        for index, ref in enumerate(self.paths):
            if (ref.root_id, ref.rel) == exclude_key:
                continue
            groups[ref.image].append(index)
        return groups

    def iter_crop_thumbnails(
        self, eligible: np.ndarray
    ) -> Iterator[tuple[int, np.ndarray]]:
        if not self.crop_thumbnail_count:
            return
        positions = {self.image_hashes[pos]: int(pos) for pos in np.flatnonzero(eligible)}
        uri = (self.index_dir / INDEX_DB).resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as conn:
            for content_hash, width, height, pixels in conn.execute(
                "SELECT content_hash, width, height, pixels FROM crop_thumbnails"
            ):
                pos = positions.get(content_hash)
                if pos is None:
                    continue
                if not (0 < width <= THUMBNAIL_SIDE and 0 < height <= THUMBNAIL_SIDE):
                    continue
                if len(pixels) != width * height:
                    continue
                yield pos, np.frombuffer(pixels, dtype=np.uint8).reshape(height, width)

    def locate(self, path: Path) -> Optional[tuple[int, str]]:
        """Return ``(root_id, rel)`` when *path* belongs to one of the roots."""
        try:
            resolved = Path(path).expanduser().resolve()
        except OSError:
            resolved = Path(path).expanduser().absolute()
        best: Optional[tuple[int, str]] = None
        best_depth = -1
        for root_id, root in self._root_by_id.items():
            try:
                rel = resolved.relative_to(root.resolve()).as_posix()
            except ValueError:
                continue
            if len(root.parts) > best_depth:
                best = (root_id, rel)
                best_depth = len(root.parts)
        return best

    @classmethod
    def load(cls, index_dir: Path) -> "ImageIndex":
        index_dir = Path(index_dir)
        db_path = index_dir / INDEX_DB
        if not db_path.is_file():
            legacy = index_dir / INDEX_FILE
            if legacy.is_file():
                raise FileNotFoundError(
                    f"检测到旧版 v1 索引: {legacy}；新版本使用 index.db，请重新运行 index"
                )
            raise FileNotFoundError(f"索引不存在: {db_path}（请先运行 index）")

        try:
            conn = sqlite3.connect(str(db_path))
            try:
                meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
                version = int(meta.get("version", "0") or 0)
                if version != INDEX_VERSION:
                    raise RuntimeError(
                        f"索引版本不兼容: {version} != {INDEX_VERSION}，请重新运行 index --rebuild"
                    )

                crop_thumbnail_count = 0
                if conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'crop_thumbnails'"
                ).fetchone():
                    crop_thumbnail_count = conn.execute(
                        "SELECT COUNT(*) FROM crop_thumbnails"
                    ).fetchone()[0]

                root_rows = conn.execute(
                    "SELECT id, path FROM roots ORDER BY id"
                ).fetchall()
                root_ids = [int(row[0]) for row in root_rows]
                roots = [Path(row[1]) for row in root_rows]
                dim = int(meta.get("dim", "0") or 0)

                image_rows = conn.execute(
                    "SELECT content_hash, dhash, vector FROM images ORDER BY content_hash"
                ).fetchall()
                image_hashes: list[str] = []
                dhashes = np.zeros(len(image_rows), dtype=np.uint64)
                vectors = np.zeros((len(image_rows), dim), dtype=np.float32)
                has_vector = np.zeros(len(image_rows), dtype=bool)
                image_positions: dict[str, int] = {}
                for pos, (content_hash, dhash, blob) in enumerate(image_rows):
                    content_hash = str(content_hash)
                    image_hashes.append(content_hash)
                    image_positions[content_hash] = pos
                    dhashes[pos] = _dhash_from_db(dhash)
                    if blob is not None:
                        vector = np.frombuffer(blob, dtype="<f4")
                        if vector.size != dim:
                            raise RuntimeError(
                                "索引中的向量维度不一致，请重新运行 index --rebuild"
                            )
                        vectors[pos] = vector
                        has_vector[pos] = True

                path_rows = conn.execute(
                    "SELECT root_id, rel, size, mtime_ns, content_hash "
                    "FROM paths ORDER BY root_id, rel"
                ).fetchall()
                paths: list[PathRef] = []
                for root_id, rel, size, mtime_ns, content_hash in path_rows:
                    image = image_positions.get(str(content_hash))
                    if image is None:
                        raise RuntimeError(
                            "索引中的路径引用了不存在的图片，请重新运行 index --rebuild"
                        )
                    paths.append(
                        PathRef(
                            root_id=int(root_id),
                            rel=str(rel),
                            size=int(size),
                            mtime_ns=int(mtime_ns),
                            image=image,
                        )
                    )
            finally:
                conn.close()
        except sqlite3.Error as exc:
            raise RuntimeError(f"无法读取索引数据库 {db_path}: {exc}") from exc

        return cls(
            roots=roots,
            index_dir=index_dir,
            image_hashes=image_hashes,
            dhashes=dhashes,
            vectors=vectors,
            has_vector=has_vector,
            paths=paths,
            meta=meta,
            root_ids=root_ids,
            crop_thumbnail_count=crop_thumbnail_count,
        )


@dataclass
class _PendingPath:
    root_id: int
    rel: str
    size: int
    mtime_ns: int
    path: Path
    is_update: bool
    content_hash: str = ""


@dataclass
class _DecodedUnit:
    content_hash: str
    dhash: int
    paths: list[_PendingPath]
    image: Image.Image
    is_new: bool


@dataclass
class _ExcludeMatcher:
    exact_absolute: set[str] = field(default_factory=set)
    glob_absolute: list[str] = field(default_factory=list)
    exact_relative: set[str] = field(default_factory=set)
    glob_relative: list[str] = field(default_factory=list)
    exact_names: set[str] = field(default_factory=set)
    glob_names: list[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        return bool(
            self.exact_absolute
            or self.glob_absolute
            or self.exact_relative
            or self.glob_relative
            or self.exact_names
            or self.glob_names
        )

    def covers_root(self, root: Path) -> bool:
        """Return True when *root* itself or one of its ancestors is excluded."""
        if self.matches(root, root):
            return True
        root_key = _normal_path(root)
        for excluded in self.exact_absolute:
            if root_key == excluded or root_key.startswith(excluded + os.sep):
                return True
        if self.glob_absolute:
            for ancestor in root.parents:
                if any(
                    fnmatch.fnmatch(ancestor.as_posix(), pattern)
                    for pattern in self.glob_absolute
                ):
                    return True
        return False

    def matches(self, path: Path, root: Path) -> bool:
        """Return True when *path* (a directory) matches an exclude rule."""
        if not self:
            return False
        path = Path(path)
        name = path.name

        if self.exact_absolute and _normal_path(path) in self.exact_absolute:
            return True
        if self.glob_absolute and any(
            fnmatch.fnmatch(path.as_posix(), pattern)
            for pattern in self.glob_absolute
        ):
            return True

        try:
            relative = path.relative_to(root).as_posix()
        except ValueError:
            relative = ""
        if self.exact_relative and os.path.normcase(relative) in self.exact_relative:
            return True
        if self.glob_relative and any(
            fnmatch.fnmatch(relative, pattern)
            or fnmatch.fnmatch("/" + relative, pattern)
            or fnmatch.fnmatch(name, pattern)
            for pattern in self.glob_relative
        ):
            return True
        if self.exact_names and os.path.normcase(name) in self.exact_names:
            return True
        return bool(
            self.glob_names
            and any(fnmatch.fnmatch(name, pattern) for pattern in self.glob_names)
        )


def _prepare_excludes(entries: Iterable[str | Path]) -> _ExcludeMatcher:
    matcher = _ExcludeMatcher()
    for entry in entries:
        text = os.path.expanduser(str(entry).strip())
        if not text:
            continue
        if os.sep != "/":
            text = text.replace(os.sep, "/")
        has_glob = any(char in text for char in "*?[")

        if os.path.isabs(text):
            if has_glob:
                matcher.glob_absolute.append(_normalize_pattern(text))
            else:
                matcher.exact_absolute.add(_normal_path(Path(text)))
            continue

        relative = PurePosixPath(text).as_posix()
        if relative in {"", "."}:
            continue
        if "/" in relative:
            if has_glob:
                matcher.glob_relative.append(relative)
            else:
                matcher.exact_relative.add(os.path.normcase(relative))
        elif has_glob:
            matcher.glob_names.append(relative)
        else:
            matcher.exact_names.add(os.path.normcase(relative))
    return matcher


def _normalize_pattern(pattern: str) -> str:
    """Resolve symlinks in the fixed prefix while keeping wildcards intact."""
    try:
        resolved = Path(pattern).expanduser().resolve()
    except (OSError, RuntimeError):
        resolved = Path(pattern).expanduser()
    return resolved.as_posix()


def _normal_path(path: Path) -> str:
    try:
        resolved = path.expanduser().resolve()
    except (OSError, RuntimeError):
        resolved = path.expanduser().absolute()
    return os.path.normcase(str(resolved))


def scan_folders(
    root_entries: Iterable[tuple[int, Path]],
    excludes: _ExcludeMatcher,
    prune_dirs: Iterable[Path] = (),
) -> tuple[dict[tuple[int, str], tuple[int, int]], int]:
    found: dict[tuple[int, str], tuple[int, int]] = {}
    pruned = {_normal_path(Path(item)) for item in prune_dirs}
    skipped_dirs = 0

    for root_id, root in root_entries:
        root = Path(root)
        for dirpath, dirnames, filenames in os.walk(root):
            kept: list[str] = []
            for name in dirnames:
                if name.startswith("."):
                    continue
                path = Path(dirpath, name)
                if pruned and _normal_path(path) in pruned:
                    continue
                if excludes.matches(path, root):
                    skipped_dirs += 1
                    continue
                kept.append(name)
            dirnames[:] = kept
            for name in filenames:
                path = Path(dirpath, name)
                if path.suffix.lower() not in decoder.ALL_EXTS:
                    continue
                try:
                    stat = path.stat()
                except OSError:
                    continue
                rel = path.relative_to(root).as_posix()
                found[(root_id, rel)] = (int(stat.st_size), int(stat.st_mtime_ns))
    return found, skipped_dirs


def file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Content hash used as the unique identity of an image."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def build_index(
    folders: Iterable[Path] | Path,
    index_dir: Path,
    *,
    rebuild: bool = False,
    no_model: bool = False,
    batch_size: int = 8,
    checkpoint_every: int = 1000,
    checkpoint_seconds: float = 120.0,
    threads: Optional[int] = None,
    model_dir: Optional[Path] = None,
    exclude_dirs: Iterable[str | Path] = (),
    log: Callable[[str], None] = print,
) -> BuildStats:
    started = time.monotonic()
    progress_enabled = sys.stdout.isatty()
    if isinstance(folders, (str, Path)):
        folder_list = [Path(folders)]
    else:
        folder_list = [Path(item) for item in folders]

    roots, warnings = _normalize_roots(folder_list)
    for warning in warnings:
        log(warning)
    index_dir = Path(index_dir).expanduser().resolve()
    for root in roots:
        if root == index_dir:
            raise ValueError(f"索引目录不能与图片目录相同: {root}")

    if isinstance(exclude_dirs, (str, Path)):
        exclude_entries = [exclude_dirs]
    else:
        exclude_entries = list(exclude_dirs)
    exclude_rules = [
        str(item).strip() for item in exclude_entries if str(item).strip()
    ]
    excludes = _prepare_excludes(exclude_rules)
    active_roots: list[Path] = []
    for root in roots:
        if excludes.covers_root(root):
            log(f"提示: 图片目录 {root} 命中排除规则，已跳过")
        else:
            active_roots.append(root)
    if not active_roots:
        raise ValueError(
            "所有图片目录都被排除规则跳过，请检查 IMGSEARCH_EXCLUDE_DIRS 或 --exclude-dir"
        )
    roots = active_roots
    index_dir.mkdir(parents=True, exist_ok=True)

    if (index_dir / INDEX_FILE).is_file():
        log("提示: 检测到旧版 index.npz，新版本只读取 index.db；旧文件可手动删除")

    db_path = index_dir / INDEX_DB
    if rebuild:
        for suffix in ("", "-wal", "-shm"):
            Path(str(db_path) + suffix).unlink(missing_ok=True)
        (index_dir / "failures.json").unlink(missing_ok=True)
        log("已清空旧索引（--rebuild）")

    conn = _connect(db_path)
    try:
        _init_schema(conn)
        meta = _read_meta(conn)
        version = int(meta.get("version", "0") or 0)
        if version not in (0, INDEX_VERSION):
            raise RuntimeError(
                f"索引版本不兼容: {version} != {INDEX_VERSION}，请使用 --rebuild"
            )
        if version == 0:
            _set_meta(conn, "version", str(INDEX_VERSION))
            _set_meta(conn, "created", _now_iso())
            _set_meta(conn, "dhash_bits", "64")
            conn.commit()
            meta = _read_meta(conn)

        created = meta.get("created") or _now_iso()
        old_embedder_name = meta.get("embedder_name", DHASH_ONLY)
        old_dim = int(meta.get("dim", "0") or 0)
        embedder_name = old_embedder_name if old_dim else DHASH_ONLY
        dim = old_dim

        root_entries = _sync_roots(conn, roots)
        conn.commit()
        configured_ids = [root_id for root_id, _ in root_entries]
        root_paths = {root_id: root for root_id, root in root_entries}
        configured_set = set(configured_ids)

        scan, skipped_dirs = scan_folders(root_entries, excludes, [index_dir])
        log(f"扫描到 {len(scan)} 个候选文件（{len(roots)} 个目录）")
        if exclude_rules:
            log(f"排除规则 {len(exclude_rules)} 条，命中目录 {skipped_dirs} 个")

        old_rows = conn.execute(
            "SELECT root_id, rel, size, mtime_ns FROM paths"
        ).fetchall()
        old_paths = {
            (int(root_id), str(rel)): (int(size), int(mtime_ns))
            for root_id, rel, size, mtime_ns in old_rows
        }

        kept_paths = 0
        pending: list[_PendingPath] = []
        new_paths = 0
        updated_paths = 0
        for (root_id, rel), (size, mtime_ns) in scan.items():
            previous = old_paths.get((root_id, rel))
            path = root_paths[root_id] / rel.replace("/", os.sep)
            if (
                previous is not None
                and previous[0] == size
                and previous[1] == mtime_ns
            ):
                kept_paths += 1
                continue
            pending.append(
                _PendingPath(
                    root_id=root_id,
                    rel=rel,
                    size=size,
                    mtime_ns=mtime_ns,
                    path=path,
                    is_update=previous is not None,
                )
            )
            if previous is None:
                new_paths += 1
            else:
                updated_paths += 1
        removed_paths = sum(
            1 for key in old_paths if key not in scan
        )
        pending.sort(key=lambda item: (str(root_paths[item.root_id]), item.rel))

        conn.execute("DELETE FROM failures")
        conn.commit()

        existing_images = {
            str(content_hash): (_dhash_from_db(dhash), bool(has_vector))
            for content_hash, dhash, has_vector in conn.execute(
                "SELECT content_hash, dhash, (vector IS NOT NULL) FROM images"
            )
        }
        thumb_hashes = {row[0] for row in conn.execute("SELECT content_hash FROM crop_thumbnails")}
        missing_vectors = conn.execute(
            "SELECT COUNT(*) FROM images i WHERE i.vector IS NULL "
            "AND EXISTS (SELECT 1 FROM paths p WHERE p.content_hash = i.content_hash)"
        ).fetchone()[0]

        changes = 0
        processed = 0
        added_images = 0
        linked_paths = 0
        failed_paths = 0
        vector_failed = 0
        vector_backfilled = 0
        crop_backfilled = 0
        batch: list[_DecodedUnit] = []
        last_save = time.monotonic()
        last_progress = 0.0
        embedder: Optional[ClipEmbedder] = None

        def mark_failure(
            item: _PendingPath, error: str, *, remove_path: bool = True
        ) -> None:
            nonlocal changes, failed_paths
            if remove_path:
                conn.execute(
                    "DELETE FROM paths WHERE root_id = ? AND rel = ?",
                    (item.root_id, item.rel),
                )
                changes += 1
            conn.execute(
                "INSERT OR REPLACE INTO failures(root_id, rel, error, updated_at) "
                "VALUES (?, ?, ?, ?)",
                (item.root_id, item.rel, error[:500], _now_iso()),
            )
            changes += 1
            failed_paths += 1

        def maybe_checkpoint() -> None:
            nonlocal changes, last_save
            now = time.monotonic()
            if not changes:
                return
            if changes >= max(1, checkpoint_every) or now - last_save >= checkpoint_seconds:
                _set_meta(conn, "updated", _now_iso())
                conn.commit()
                changes = 0
                last_save = now

        def store_thumbnail(content_hash: str, image: Image.Image) -> None:
            nonlocal changes, crop_backfilled
            if content_hash in thumb_hashes:
                return
            thumb = make_thumbnail(image)
            conn.execute(
                "INSERT INTO crop_thumbnails(content_hash, width, height, pixels) "
                "VALUES (?, ?, ?, ?) ON CONFLICT(content_hash) DO NOTHING",
                (content_hash, thumb.width, thumb.height, thumb.tobytes()),
            )
            thumb_hashes.add(content_hash)
            changes += 1
            crop_backfilled += int(content_hash in existing_images)

        def flush_batch() -> None:
            nonlocal changes, processed, added_images, linked_paths, vector_failed
            if not batch:
                return
            units = batch[:]
            batch.clear()
            images = [unit.image for unit in units]
            if embedder is None:
                vectors: list[Optional[np.ndarray]] = [None] * len(units)
                errors: list[Optional[str]] = [None] * len(units)
            else:
                vectors, errors = _embed_images(embedder, images, log)

            for unit, vector, error in zip(units, vectors, errors):
                if embedder is not None and vector is None:
                    vector_failed += 1
                    log(
                        f"警告: CLIP 推理失败 {unit.paths[0].rel}: "
                        f"{error or '未知错误'}（保留 dHash，可稍后重试）"
                    )
                _upsert_image(
                    conn,
                    unit.content_hash,
                    unit.dhash,
                    vector,
                    embedder_name if vector is not None else None,
                )
                store_thumbnail(unit.content_hash, unit.image)
                for item in unit.paths:
                    _upsert_path(conn, item)
                    processed += 1
                    changes += 1
                if unit.is_new:
                    added_images += 1
                # Every path after the first in a content-hash group reuses the
                # freshly computed image and therefore skips decode/dHash/CLIP.
                linked_paths += max(0, len(unit.paths) - 1)
                changes += 1

        def show_progress(prefix: str, total: int) -> None:
            nonlocal last_progress
            if not progress_enabled:
                return
            now = time.monotonic()
            if now - last_progress < 1.5:
                return
            last_progress = now
            elapsed = max(now - started, 1e-6)
            rate = processed / elapsed
            sys.stdout.write(
                f"\r  {prefix} {processed}/{total}，新增图片 {added_images}"
                f"，命中 hash {linked_paths}，失败 {failed_paths}，{rate:.1f} 张/秒   "
            )
            sys.stdout.flush()

        # Phase 1: content hashes.  No image is decoded here.
        hash_groups: dict[str, list[_PendingPath]] = {}
        hash_progress = 0.0
        for index, item in enumerate(pending, 1):
            try:
                item.content_hash = file_sha256(item.path)
            except Exception as exc:
                mark_failure(item, str(exc))
                processed += 1
            else:
                hash_groups.setdefault(item.content_hash, []).append(item)
            if progress_enabled and (index % 32 == 0 or index == len(pending)):
                now = time.monotonic()
                if now - hash_progress >= 1.5:
                    hash_progress = now
                    sys.stdout.write(f"\r  计算 hash {index}/{len(pending)}   ")
                    sys.stdout.flush()
        if pending and progress_enabled:
            sys.stdout.write("\r" + " " * 82 + "\r")
            sys.stdout.flush()
        maybe_checkpoint()

        # Phase 2: load CLIP only when an actual embedding/backfill is needed.
        has_new_images = any(
            content_hash not in existing_images for content_hash in hash_groups
        )
        has_missing_vector = any(
            content_hash in existing_images and not existing_images[content_hash][1]
            for content_hash in hash_groups
        )
        if not no_model and (
            has_new_images or has_missing_vector or missing_vectors
        ):
            log("初始化 CLIP 模型（onnxruntime CPU）...")
            embedder = ClipEmbedder(
                model_dir=model_dir, threads=threads, log=log
            )
            if old_dim and (
                old_dim != embedder.dim or old_embedder_name != embedder.name
            ):
                log("模型或向量维度变化，清空旧 CLIP 向量并重新补算（路径与 dHash 保留）")
                conn.execute("UPDATE images SET vector = NULL")
                existing_images = {
                    content_hash: (dhash, False)
                    for content_hash, (dhash, _) in existing_images.items()
                }
                changes += 1
            embedder_name = embedder.name
            dim = embedder.dim
            _set_meta(conn, "embedder_name", embedder_name)
            _set_meta(conn, "dim", str(dim))
            _set_meta(conn, "embedder_model", "vision_model_quantized.onnx")
            _set_meta(conn, "preprocess", "clip-224-center-bicubic")
        elif no_model:
            embedder_name = old_embedder_name if old_dim else DHASH_ONLY
            dim = old_dim

        # Phase 3: decode only hashes that have no usable vector yet.
        for content_hash, group in hash_groups.items():
            known = existing_images.get(content_hash)
            needs_decode = known is None or not known[1]
            if embedder is None:
                needs_decode = known is None

            if not needs_decode:
                for item in group:
                    _upsert_path(conn, item)
                    changes += 1
                linked_paths += len(group)
                processed += len(group)
                show_progress("已处理", len(pending))
                maybe_checkpoint()
                continue

            first = group[0]
            try:
                image = decoder.load_image(first.path, max_side=640)
                if known is None:
                    hashed = dhash_image(image)
                else:
                    hashed = known[0]
            except Exception as exc:
                for item in group:
                    mark_failure(item, str(exc))
                processed += len(group)
                show_progress("已处理", len(pending))
                maybe_checkpoint()
                continue

            batch.append(
                _DecodedUnit(
                    content_hash=content_hash,
                    dhash=hashed,
                    paths=group,
                    image=image,
                    is_new=known is None,
                )
            )
            if len(batch) >= max(1, batch_size):
                flush_batch()
                maybe_checkpoint()
                show_progress("已处理", len(pending))

        flush_batch()
        maybe_checkpoint()

        # Phase 4: backfill CLIP vectors for images added in --no-model runs.
        if embedder is not None:
            candidates: list[tuple[str, int, str]] = []
            seen_hashes: set[str] = set()
            rows = conn.execute(
                "SELECT p.content_hash, p.root_id, p.rel "
                "FROM paths p JOIN images i ON i.content_hash = p.content_hash "
                "WHERE i.vector IS NULL "
                "ORDER BY p.content_hash, p.root_id, p.rel"
            ).fetchall()
            for content_hash, root_id, rel in rows:
                content_hash = str(content_hash)
                root_id = int(root_id)
                if root_id not in configured_set or content_hash in seen_hashes:
                    continue
                seen_hashes.add(content_hash)
                candidates.append((content_hash, root_id, str(rel)))

            if candidates:
                log(f"补算 CLIP 向量: {len(candidates)} 张唯一图片")
            for start in range(0, len(candidates), max(1, batch_size)):
                chunk = candidates[start:start + max(1, batch_size)]
                images: list[Image.Image] = []
                metas: list[tuple[str, int, str, Path]] = []
                for content_hash, root_id, rel in chunk:
                    path = root_paths[root_id] / rel.replace("/", os.sep)
                    try:
                        image = decoder.load_image(path, max_side=640)
                    except Exception as exc:
                        mark_failure(
                            _PendingPath(
                                root_id=root_id,
                                rel=rel,
                                size=0,
                                mtime_ns=0,
                                path=path,
                                is_update=True,
                            ),
                            str(exc),
                            remove_path=False,
                        )
                        continue
                    images.append(image)
                    metas.append((content_hash, root_id, rel, path))
                    store_thumbnail(content_hash, image)
                if not images:
                    maybe_checkpoint()
                    continue
                vectors, errors = _embed_images(embedder, images, log)
                for (content_hash, _, _, _), vector, error in zip(
                    metas, vectors, errors
                ):
                    if vector is None:
                        vector_failed += 1
                        log(
                            f"警告: CLIP 补算失败 {content_hash[:12]}: "
                            f"{error or '未知错误'}"
                        )
                        continue
                    conn.execute(
                        "UPDATE images SET vector = ?, dim = ?, embedder = ? "
                        "WHERE content_hash = ?",
                        (
                            _vector_blob(vector),
                            int(vector.shape[0]),
                            embedder_name,
                            content_hash,
                        ),
                    )
                    vector_backfilled += 1
                    changes += 1
                maybe_checkpoint()
                if progress_enabled:
                    sys.stdout.write(
                        f"\r  补算向量 {min(start + len(chunk), len(candidates))}"
                        f"/{len(candidates)}，成功 {vector_backfilled}   "
                    )
                    sys.stdout.flush()
            if candidates and progress_enabled:
                sys.stdout.write("\r" + " " * 82 + "\r")
                sys.stdout.flush()

        # Phase 5: drop stale paths/roots and prune orphan images.
        if configured_ids:
            placeholders = ",".join("?" for _ in configured_ids)
            conn.execute(
                f"DELETE FROM roots WHERE id NOT IN ({placeholders})",
                configured_ids,
            )
        stale = [
            (root_id, rel)
            for root_id, rel in conn.execute("SELECT root_id, rel FROM paths")
            if (int(root_id), str(rel)) not in scan
        ]
        for start in range(0, len(stale), 500):
            conn.executemany(
                "DELETE FROM paths WHERE root_id = ? AND rel = ?",
                stale[start:start + 500],
            )
        conn.execute(
            "DELETE FROM images WHERE NOT EXISTS "
            "(SELECT 1 FROM paths p WHERE p.content_hash = images.content_hash)"
        )

        # Phase 6: backfill thumbnails without touching existing hashes or vectors.
        thumbnail_paths: dict[str, list[tuple[int, str, int, int]]] = {}
        for content_hash, root_id, rel, size, mtime_ns in conn.execute(
            "SELECT p.content_hash, p.root_id, p.rel, p.size, p.mtime_ns "
            "FROM paths p LEFT JOIN crop_thumbnails t ON t.content_hash = p.content_hash "
            "WHERE t.content_hash IS NULL ORDER BY p.root_id, p.rel"
        ):
            thumbnail_paths.setdefault(content_hash, []).append((root_id, rel, size, mtime_ns))
        if thumbnail_paths:
            log(f"补算局部匹配缩略图: {len(thumbnail_paths)} 张唯一图片")
        for content_hash, copies in thumbnail_paths.items():
            for root_id, rel, size, mtime_ns in copies:
                path = root_paths[root_id] / rel.replace("/", os.sep)
                try:
                    stat = path.stat()
                    if (stat.st_size, stat.st_mtime_ns) != (size, mtime_ns):
                        continue
                    image = decoder.load_image(path, max_side=THUMBNAIL_SIDE)
                except (OSError, RuntimeError):
                    continue
                store_thumbnail(content_hash, image)
                maybe_checkpoint()
                break

        _set_meta(conn, "created", created)
        _set_meta(conn, "updated", _now_iso())
        _set_meta(conn, "version", str(INDEX_VERSION))
        _set_meta(conn, "dhash_bits", "64")
        _set_meta(conn, "embedder_name", embedder_name)
        _set_meta(conn, "dim", str(dim))
        _set_meta(conn, "exclude_dirs", json.dumps(exclude_rules, ensure_ascii=False))
        conn.commit()

        try:
            _export_failures(conn, index_dir)
        except OSError as exc:
            log(f"提示: 无法导出 failures.json: {exc}")

        total_paths = conn.execute("SELECT COUNT(*) FROM paths").fetchone()[0]
        total_images = conn.execute("SELECT COUNT(*) FROM images").fetchone()[0]
        if pending and progress_enabled:
            sys.stdout.write("\r" + " " * 82 + "\r")
            sys.stdout.flush()

        stats = BuildStats(
            added_images=added_images,
            new_paths=new_paths,
            updated_paths=updated_paths,
            removed_paths=removed_paths,
            reused_paths=kept_paths,
            linked_paths=linked_paths,
            failed_paths=failed_paths,
            vector_backfilled=vector_backfilled,
            vector_failed=vector_failed,
            total_paths=int(total_paths),
            total_images=int(total_images),
            skipped_dirs=skipped_dirs,
            seconds=time.monotonic() - started,
            index_dir=index_dir,
            embedder=embedder_name if dim else DHASH_ONLY,
            dim=dim,
            roots=roots,
            exclude_dirs=exclude_rules,
            crop_backfilled=crop_backfilled,
        )
        return stats
    finally:
        conn.close()


def count_failures(index_dir: Path) -> int:
    db_path = Path(index_dir) / INDEX_DB
    if not db_path.is_file():
        return 0
    try:
        conn = sqlite3.connect(str(db_path))
        try:
            return int(conn.execute("SELECT COUNT(*) FROM failures").fetchone()[0])
        finally:
            conn.close()
    except sqlite3.Error:
        return 0


def _export_failures(conn: sqlite3.Connection, index_dir: Path) -> None:
    rows = conn.execute(
        "SELECT r.path, f.rel, f.error, f.updated_at "
        "FROM failures f JOIN roots r ON r.id = f.root_id "
        "ORDER BY r.path, f.rel"
    ).fetchall()
    target = Path(index_dir) / "failures.json"
    if not rows:
        target.unlink(missing_ok=True)
        return
    payload = [
        {
            "root": str(root),
            "rel": str(rel),
            "path": str(Path(root) / str(rel).replace("/", os.sep)),
            "error": str(error),
            "updated_at": str(updated_at),
        }
        for root, rel, error, updated_at in rows
    ]
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _normalize_roots(folders: list[Path]) -> tuple[list[Path], list[str]]:
    candidates: list[Path] = []
    missing: list[Path] = []
    seen: set[str] = set()
    for folder in folders:
        path = Path(folder).expanduser()
        if not path.is_absolute():
            path = Path.cwd() / path
        path = path.resolve()
        if not path.is_dir():
            missing.append(path)
            continue
        key = os.path.normcase(str(path))
        if key in seen:
            continue
        seen.add(key)
        candidates.append(path)

    if missing:
        joined = "\n  ".join(str(item) for item in missing)
        raise FileNotFoundError(f"图片文件夹不存在:\n  {joined}")

    warnings: list[str] = []
    roots: list[Path] = []
    for path in candidates:
        parent = next(
            (
                other
                for other in candidates
                if other != path and _is_relative_to(path, other)
            ),
            None,
        )
        if parent is not None:
            warnings.append(f"提示: 目录 {path} 位于 {parent} 内，已跳过（父目录会包含它）")
        else:
            roots.append(path)
    if not roots:
        raise ValueError("没有可用的图片文件夹")
    return roots, warnings


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _embed_images(
    embedder: ClipEmbedder,
    images: list[Image.Image],
    log: Callable[[str], None],
) -> tuple[list[Optional[np.ndarray]], list[Optional[str]]]:
    vectors: list[Optional[np.ndarray]] = [None] * len(images)
    errors: list[Optional[str]] = [None] * len(images)
    try:
        result = embedder.embed_images(images)
        if len(result) != len(images):
            raise RuntimeError("批量推理返回数量不一致")
        for index in range(len(images)):
            vectors[index] = result[index]
        return vectors, errors
    except Exception as exc:
        log(f"警告: 批量 CLIP 推理失败，改为逐张重试: {exc}")
        for index, image in enumerate(images):
            try:
                vectors[index] = embedder.embed_images([image])[0]
            except Exception as single_exc:
                errors[index] = str(single_exc)[:500]
        return vectors, errors


def _connect(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), timeout=30)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA synchronous = NORMAL")
    try:
        conn.execute("PRAGMA journal_mode = WAL")
    except sqlite3.DatabaseError:
        pass
    return conn


def _init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    conn.commit()


def _read_meta(conn: sqlite3.Connection) -> dict[str, str]:
    return dict(conn.execute("SELECT key, value FROM meta").fetchall())


def _set_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute(
        "INSERT INTO meta(key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, value),
    )


def _sync_roots(
    conn: sqlite3.Connection, roots: list[Path]
) -> list[tuple[int, Path]]:
    existing = {
        os.path.normcase(str(path)): (int(root_id), Path(path))
        for root_id, path in conn.execute("SELECT id, path FROM roots")
    }
    entries: list[tuple[int, Path]] = []
    for root in roots:
        key = os.path.normcase(str(root))
        found = existing.get(key)
        if found is None:
            cursor = conn.execute("INSERT INTO roots(path) VALUES (?)", (str(root),))
            root_id = int(cursor.lastrowid)
        else:
            root_id, old_path = found
            if str(old_path) != str(root):
                conn.execute(
                    "UPDATE roots SET path = ? WHERE id = ?", (str(root), root_id)
                )
        entries.append((root_id, root))
    return entries


def _upsert_image(
    conn: sqlite3.Connection,
    content_hash: str,
    dhash: int,
    vector: Optional[np.ndarray],
    embedder_name: Optional[str],
) -> None:
    blob = _vector_blob(vector) if vector is not None else None
    dim = int(vector.shape[0]) if vector is not None else 0
    conn.execute(
        "INSERT INTO images(content_hash, dhash, vector, dim, embedder, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?) "
        "ON CONFLICT(content_hash) DO UPDATE SET "
        "dhash = excluded.dhash, vector = excluded.vector, "
        "dim = excluded.dim, embedder = excluded.embedder",
        (
            content_hash,
            _dhash_to_db(dhash),
            blob,
            dim,
            embedder_name,
            _now_iso(),
        ),
    )


def _upsert_path(conn: sqlite3.Connection, item: _PendingPath) -> None:
    conn.execute(
        "INSERT INTO paths(root_id, rel, size, mtime_ns, content_hash) "
        "VALUES (?, ?, ?, ?, ?) "
        "ON CONFLICT(root_id, rel) DO UPDATE SET "
        "size = excluded.size, mtime_ns = excluded.mtime_ns, "
        "content_hash = excluded.content_hash",
        (
            item.root_id,
            item.rel,
            int(item.size),
            int(item.mtime_ns),
            item.content_hash,
        ),
    )


def _vector_blob(vector: np.ndarray) -> bytes:
    return np.asarray(vector, dtype="<f4").reshape(-1).tobytes()


def _dhash_to_db(value: int) -> int:
    value = int(value) & UINT64_MASK
    return value - (1 << 64) if value >= (1 << 63) else value


def _dhash_from_db(value: int) -> int:
    return int(value) & UINT64_MASK


def _now_iso() -> str:
    from datetime import datetime

    return datetime.now().astimezone().isoformat(timespec="seconds")

"""Incremental index building for local image search."""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from . import decoder
from .embedder import ClipEmbedder, dhash_image

INDEX_VERSION = 1
INDEX_FILE = "index.npz"
MANIFEST_FILE = "manifest.json"
FAILURES_FILE = "failures.json"
DHASH_ONLY = "dhash-only"


@dataclass
class BuildStats:
    added: int = 0
    updated: int = 0
    removed: int = 0
    reused: int = 0
    failed: int = 0
    total: int = 0
    seconds: float = 0.0
    index_dir: Optional[Path] = None
    embedder: str = DHASH_ONLY
    dim: int = 0


@dataclass
class ImageIndex:
    root: Path
    index_dir: Path
    rels: list[str]
    vectors: np.ndarray
    sizes: np.ndarray
    mtimes: np.ndarray
    hashes: np.ndarray
    manifest: dict = field(default_factory=dict)

    @property
    def dim(self) -> int:
        return int(self.vectors.shape[1]) if self.vectors.ndim == 2 else 0

    @property
    def count(self) -> int:
        return len(self.rels)

    def rel_path(self, rel: str) -> Path:
        return self.root / rel.replace("/", os.sep)

    @classmethod
    def load(cls, index_dir: Path) -> "ImageIndex":
        index_dir = Path(index_dir)
        npz_path = index_dir / INDEX_FILE
        manifest_path = index_dir / MANIFEST_FILE
        if not npz_path.is_file() or not manifest_path.is_file():
            raise FileNotFoundError(f"索引不存在: {npz_path}")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("version") != INDEX_VERSION:
            raise RuntimeError(
                f"索引版本不兼容: {manifest.get('version')} != {INDEX_VERSION}，请重建索引"
            )

        with np.load(npz_path, allow_pickle=False) as data:
            vectors = np.asarray(data["vectors"], dtype=np.float32)
            rels = [str(item) for item in data["rels"].tolist()]
            sizes = np.asarray(data["sizes"], dtype=np.int64)
            mtimes = np.asarray(data["mtimes"], dtype=np.int64)
            hashes = np.asarray(data["hashes"], dtype=np.uint64)

        count = len(rels)
        if vectors.ndim != 2 or not (
            vectors.shape[0] == count
            and len(sizes) == count
            and len(mtimes) == count
            and len(hashes) == count
        ):
            raise RuntimeError("索引内部数据不一致，请重建索引")
        if manifest.get("count") is not None and int(manifest["count"]) != count:
            raise RuntimeError("索引与清单数量不一致（可能上次写入中断），请重建索引")

        return cls(
            root=Path(manifest["root"]),
            index_dir=index_dir,
            rels=rels,
            vectors=vectors,
            sizes=sizes,
            mtimes=mtimes,
            hashes=hashes,
            manifest=manifest,
        )


def scan_folder(root: Path, exclude_dirs: list[Path]) -> dict[str, tuple[int, int]]:
    root = Path(root).resolve()
    excluded = {os.path.normcase(str(Path(item).resolve())) for item in exclude_dirs}
    found: dict[str, tuple[int, int]] = {}

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [
            name
            for name in dirnames
            if not name.startswith(".")
            and os.path.normcase(str(Path(dirpath, name).resolve())) not in excluded
        ]
        for name in filenames:
            path = Path(dirpath, name)
            if path.suffix.lower() not in decoder.ALL_EXTS:
                continue
            try:
                stat = path.stat()
            except OSError:
                continue
            rel = path.relative_to(root).as_posix()
            found[rel] = (int(stat.st_size), int(stat.st_mtime_ns))
    return found


def build_index(
    folder: Path,
    index_dir: Path,
    *,
    rebuild: bool = False,
    no_model: bool = False,
    batch_size: int = 8,
    checkpoint_every: int = 1000,
    checkpoint_seconds: float = 120.0,
    threads: Optional[int] = None,
    log: Callable[[str], None] = print,
) -> BuildStats:
    started = time.monotonic()
    root = Path(folder).resolve()
    index_dir = Path(index_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"图片文件夹不存在: {root}")
    index_dir.mkdir(parents=True, exist_ok=True)

    scan = scan_folder(root, [index_dir])
    log(f"扫描到 {len(scan)} 个候选文件: {root}")

    existing: Optional[ImageIndex] = None
    if not rebuild:
        try:
            existing = ImageIndex.load(index_dir)
            if os.path.normcase(str(existing.root)) != os.path.normcase(str(root)):
                log("已存在指向其他文件夹的索引，将全量重建")
                existing = None
            elif no_model and existing.manifest.get("embedder", {}).get("name") != DHASH_ONLY:
                log("旧索引使用 CLIP，本次指定 --no-model，将全量重建")
                existing = None
            elif not no_model and existing.manifest.get("embedder", {}).get("name") == DHASH_ONLY:
                log("旧索引为 dhash-only，本次启用 CLIP，将全量重建")
                existing = None
        except FileNotFoundError:
            existing = None
        except Exception as exc:
            log(f"读取旧索引失败（{exc}），将全量重建")
            existing = None

    delta = _diff(scan, existing)
    pending = delta["pending"]

    embedder: Optional[ClipEmbedder] = None
    if pending and not no_model:
        log("初始化 CLIP 模型（onnxruntime CPU）...")
        embedder = ClipEmbedder(threads=threads, log=log)
        if existing is not None and (
            existing.dim != embedder.dim
            or existing.manifest.get("embedder", {}).get("name") != embedder.name
        ):
            log("模型或向量维度与旧索引不一致，将全量重建")
            existing = None
            delta = _diff(scan, None)
            pending = delta["pending"]

    dim = embedder.dim if embedder is not None else (existing.dim if existing else 0)
    embedder_name = (
        embedder.name if embedder is not None
        else (existing.manifest.get("embedder", {}).get("name", DHASH_ONLY) if existing else DHASH_ONLY)
    )

    base_rels: list[str] = []
    base_vectors = np.zeros((0, dim), dtype=np.float32)
    base_sizes: list[int] = []
    base_mtimes: list[int] = []
    base_hashes: list[int] = []
    kept_set = set(delta["kept"])
    if existing is not None:
        indices = [i for i, rel in enumerate(existing.rels) if rel in kept_set]
        if indices:
            pick = np.asarray(indices, dtype=np.int64)
            base_vectors = existing.vectors[pick]
            base_rels = [existing.rels[i] for i in indices]
            base_sizes = [int(existing.sizes[i]) for i in indices]
            base_mtimes = [int(existing.mtimes[i]) for i in indices]
            base_hashes = [int(existing.hashes[i]) for i in indices]

    created = (
        existing.manifest.get("created")
        if existing is not None
        else _now_iso()
    ) or _now_iso()

    new_rels: list[str] = []
    new_sizes: list[int] = []
    new_mtimes: list[int] = []
    new_hashes: list[int] = []
    new_chunks: list[np.ndarray] = []
    failures: list[dict] = []
    kinds = delta["kinds"]
    added_ok = 0
    updated_ok = 0

    def current_arrays() -> tuple[list[str], np.ndarray, list[int], list[int], list[int]]:
        rels = base_rels + new_rels
        sizes = base_sizes + new_sizes
        mtimes = base_mtimes + new_mtimes
        hashes = base_hashes + new_hashes
        if new_chunks:
            vectors = np.concatenate([base_vectors] + new_chunks, axis=0)
        else:
            vectors = base_vectors
        return rels, vectors, sizes, mtimes, hashes

    def save_now(final: bool) -> None:
        nonlocal base_rels, base_vectors, base_sizes, base_mtimes, base_hashes
        rels, vectors, sizes, mtimes, hashes = current_arrays()
        if final and rels:
            order = np.argsort(np.asarray(rels, dtype=str), kind="stable")
            rels = [rels[i] for i in order.tolist()]
            vectors = vectors[order]
            sizes = [sizes[i] for i in order.tolist()]
            mtimes = [mtimes[i] for i in order.tolist()]
            hashes = [hashes[i] for i in order.tolist()]
        _save_snapshot(
            index_dir=index_dir,
            root=root,
            rels=rels,
            vectors=vectors,
            sizes=sizes,
            mtimes=mtimes,
            hashes=hashes,
            embedder_name=embedder_name,
            dim=dim,
            created=created,
        )
        base_rels, base_vectors, base_sizes, base_mtimes, base_hashes = (
            rels, vectors, sizes, mtimes, hashes,
        )
        new_rels.clear()
        new_sizes.clear()
        new_mtimes.clear()
        new_hashes.clear()
        new_chunks.clear()

    total = len(pending)
    done = 0
    success = 0
    last_save = time.monotonic()
    last_progress = 0.0
    buffer_images: list = []
    buffer_meta: list[tuple[str, int, int, int]] = []

    def flush() -> None:
        nonlocal success, added_ok, updated_ok
        if not buffer_images:
            return
        images = buffer_images
        metas = buffer_meta
        failed_rows: dict[int, str] = {}
        if embedder is None:
            embeds = np.zeros((len(images), dim), dtype=np.float32)
        else:
            try:
                embeds = embedder.embed_images(images)
            except Exception:
                embeds = np.zeros((len(images), dim), dtype=np.float32)
                for idx, image in enumerate(images):
                    try:
                        embeds[idx] = embedder.embed_images([image])[0]
                    except Exception as exc:
                        failed_rows[idx] = str(exc)[:500]
        for idx, (rel, size, mtime, hashed) in enumerate(metas):
            if idx in failed_rows:
                failures.append({"path": rel, "error": failed_rows[idx]})
                continue
            new_rels.append(rel)
            new_sizes.append(size)
            new_mtimes.append(mtime)
            new_hashes.append(hashed)
            success += 1
            if kinds.get(rel) == "updated":
                updated_ok += 1
            else:
                added_ok += 1
        new_chunks.append(np.asarray(embeds, dtype=np.float32)[
            [i for i in range(len(images)) if i not in failed_rows]
        ])
        buffer_images.clear()
        buffer_meta.clear()

    for rel in pending:
        path = root / rel.replace("/", os.sep)
        try:
            image = decoder.load_image(path, max_side=640)
            hashed = dhash_image(image)
        except Exception as exc:
            failures.append({"path": rel, "error": str(exc)[:500]})
            done += 1
            continue
        buffer_images.append(image)
        buffer_meta.append((rel, scan[rel][0], scan[rel][1], hashed))
        done += 1
        if len(buffer_images) >= max(1, batch_size):
            flush()

        if done % 64 == 0:
            now = time.monotonic()
            if now - last_progress >= 2.0:
                last_progress = now
                rate = done / max(now - started, 1e-6)
                sys.stdout.write(
                    f"\r  已处理 {done}/{total}，成功 {success}，失败 {len(failures)}"
                    f"，{rate:.1f} 张/秒   "
                )
                sys.stdout.flush()

        if new_rels and (
            len(new_rels) >= max(1, checkpoint_every)
            or time.monotonic() - last_save >= checkpoint_seconds
        ):
            flush()
            save_now(final=False)
            last_save = time.monotonic()

    flush()
    if total:
        sys.stdout.write("\r" + " " * 72 + "\r")
        sys.stdout.flush()

    if new_rels or existing is None:
        save_now(final=True)

    if failures:
        payload = json.dumps(failures, ensure_ascii=False, indent=2)
        (index_dir / FAILURES_FILE).write_text(payload, encoding="utf-8")
    else:
        (index_dir / FAILURES_FILE).unlink(missing_ok=True)

    rels, vectors, _, _, _ = current_arrays()
    stats = BuildStats(
        added=added_ok,
        updated=updated_ok,
        removed=delta["removed"],
        reused=len(delta["kept"]),
        failed=len(failures),
        total=len(rels),
        seconds=time.monotonic() - started,
        index_dir=index_dir,
        embedder=embedder_name,
        dim=dim,
    )
    return stats


def _diff(scan: dict[str, tuple[int, int]], existing: Optional[ImageIndex]) -> dict:
    if existing is None:
        return {
            "kept": [],
            "pending": sorted(scan),
            "kinds": {rel: "added" for rel in scan},
            "removed": 0,
        }

    old_rows = {rel: i for i, rel in enumerate(existing.rels)}
    kept: list[str] = []
    pending: list[str] = []
    kinds: dict[str, str] = {}

    for rel, row in old_rows.items():
        want = scan.get(rel)
        if (
            want is not None
            and int(existing.sizes[row]) == want[0]
            and int(existing.mtimes[row]) == want[1]
        ):
            kept.append(rel)
        elif want is not None:
            pending.append(rel)
            kinds[rel] = "updated"

    for rel in scan:
        if rel not in old_rows:
            pending.append(rel)
            kinds[rel] = "added"

    removed = sum(1 for rel in existing.rels if rel not in scan)
    pending.sort()
    return {
        "kept": kept,
        "pending": pending,
        "kinds": kinds,
        "removed": removed,
    }


def _save_snapshot(
    *,
    index_dir: Path,
    root: Path,
    rels: list[str],
    vectors: np.ndarray,
    sizes: list[int],
    mtimes: list[int],
    hashes: list[int],
    embedder_name: str,
    dim: int,
    created: str,
) -> None:
    rel_array = (
        np.asarray(rels, dtype=str) if rels else np.zeros((0,), dtype="<U1")
    )
    vectors = np.asarray(vectors, dtype=np.float32).reshape(len(rels), dim)
    tmp = index_dir / "index.tmp.npz"
    np.savez(
        tmp,
        vectors=vectors,
        rels=rel_array,
        sizes=np.asarray(sizes, dtype=np.int64),
        mtimes=np.asarray(mtimes, dtype=np.int64),
        hashes=np.asarray(hashes, dtype=np.uint64),
    )
    os.replace(tmp, index_dir / INDEX_FILE)

    manifest = {
        "version": INDEX_VERSION,
        "root": str(root),
        "created": created,
        "updated": _now_iso(),
        "count": len(rels),
        "embedder": {
            "name": embedder_name,
            "dim": dim,
            "model": "vision_model_quantized.onnx" if dim else None,
            "preprocess": "clip-224-center-bicubic" if dim else "dhash",
        },
        "dhash_bits": 64,
    }
    manifest_tmp = index_dir / "manifest.tmp.json"
    manifest_tmp.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(manifest_tmp, index_dir / MANIFEST_FILE)


def _now_iso() -> str:
    from datetime import datetime

    return datetime.now().astimezone().isoformat(timespec="seconds")
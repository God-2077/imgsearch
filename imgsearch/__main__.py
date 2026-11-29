"""Command line interface: python -m imgsearch <command>."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import webbrowser
from datetime import datetime
from pathlib import Path
from typing import Optional

from . import __version__, decoder
from .embedder import ClipEmbedder, dhash_image, ensure_model
from .indexer import DHASH_ONLY, ImageIndex, build_index
from .report import MODE_LABELS, write_report
from .searcher import query_relative_path, search

CONFIG_PATH = Path.home() / ".imgsearch" / "config.json"


def main(argv: Optional[list[str]] = None) -> int:
    _configure_console()
    parser = _build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        parser.print_help()
        return 1
    try:
        if args.command == "download":
            return _cmd_download(args)
        if args.command == "index":
            return _cmd_index(args)
        if args.command == "search":
            return _cmd_search(args)
        if args.command == "info":
            return _cmd_info(args)
    except KeyboardInterrupt:
        print("\n已中断", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 1
    return 1


def _cmd_download(args: argparse.Namespace) -> int:
    path = ensure_model(args.model_dir, force=args.force, log=print)
    print(f"模型: {path} ({path.stat().st_size / 1048576:.1f} MB)")
    return 0


def _cmd_index(args: argparse.Namespace) -> int:
    folder = Path(args.folder)
    out = Path(args.out) if args.out else Path("indexes") / folder.name
    stats = build_index(
        folder,
        out,
        rebuild=args.rebuild,
        no_model=args.no_model,
        batch_size=args.batch,
        checkpoint_every=args.checkpoint_every,
        checkpoint_seconds=args.checkpoint_seconds,
        threads=args.threads,
        log=print,
    )
    _save_last_index(stats.index_dir)
    processed = stats.added + stats.updated
    rate = processed / stats.seconds if stats.seconds > 0 else 0.0
    print(
        f"索引完成: 总数 {stats.total} "
        f"(新增 {stats.added}, 更新 {stats.updated}, 删除 {stats.removed}, "
        f"复用 {stats.reused}, 失败 {stats.failed})"
    )
    print(f"耗时 {stats.seconds:.1f}s，处理 {rate:.1f} 张/秒，向量维度 {stats.dim}")
    print(f"索引位置: {stats.index_dir}")
    print(f"嵌入模型: {stats.embedder}")
    if stats.failed:
        print(f"失败明细: {Path(stats.index_dir) / 'failures.json'}", file=sys.stderr)
    print(f'搜索示例: python -m imgsearch search "<查询图片>" -i "{stats.index_dir}"')
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    index_dir = _resolve_index_dir(args.index)
    if index_dir is None:
        return 2
    index = ImageIndex.load(index_dir)

    query_path = Path(args.query)
    if not query_path.is_file():
        print(f"错误: 查询图片不存在: {query_path}", file=sys.stderr)
        return 2

    started = time.monotonic()
    query_rel = query_relative_path(index, query_path)
    exclude_rel = query_rel if args.exclude_self else None

    mode = args.mode
    embedder: Optional[ClipEmbedder] = None
    if mode in {"combined", "clip"}:
        if index.dim == 0:
            if mode == "clip":
                print("错误: 索引不含 CLIP 向量，请重建索引或使用 --mode hash", file=sys.stderr)
                return 2
            print("提示: 索引不含 CLIP 向量，自动切换为 hash 模式", file=sys.stderr)
            mode = "hash"
        else:
            try:
                embedder = ClipEmbedder(
                    model_dir=args.model_dir,
                    threads=args.threads,
                    log=lambda message: print(message, file=sys.stderr),
                )
            except Exception as exc:
                if mode == "clip":
                    print(f"错误: CLIP 模型不可用: {exc}", file=sys.stderr)
                    return 2
                print(f"提示: CLIP 模型不可用（{exc}），自动切换为 hash 模式", file=sys.stderr)
                mode = "hash"

    try:
        image = decoder.load_image(query_path, max_side=640)
    except Exception as exc:
        print(f"错误: 无法读取查询图片: {exc}", file=sys.stderr)
        return 2

    query_hash = dhash_image(image)
    query_vec = embedder.embed_images([image])[0] if embedder is not None else None

    try:
        hits = search(
            index,
            query_vec=query_vec,
            query_hash=query_hash,
            mode=mode,
            top_k=args.top,
            max_distance=args.max_distance,
            min_score=args.min_score,
            exclude_rel=exclude_rel,
        )
    except ValueError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 2

    elapsed = time.monotonic() - started
    report_path: Optional[Path] = None
    if not args.no_report:
        report_path = Path(args.report) if args.report else _default_report_path(query_path)
        write_report(
            query_path,
            hits,
            mode=mode,
            index_count=index.count,
            elapsed=elapsed,
            out_path=report_path,
        )

    if args.json:
        payload = {
            "query": str(query_path.resolve()),
            "index": str(index.index_dir),
            "root": str(index.root),
            "mode": mode,
            "count": index.count,
            "elapsed_ms": round(elapsed * 1000, 2),
            "results": [
                {
                    "rank": rank,
                    "path": str(hit.path),
                    "rel": hit.rel,
                    "score": None if hit.score is None else round(hit.score, 6),
                    "distance": hit.distance,
                    "dup_count": hit.dup_count,
                    "dups": hit.dups,
                }
                for rank, hit in enumerate(hits, 1)
            ],
        }
        if report_path is not None:
            payload["report"] = str(report_path.resolve())
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        _print_hits(index, hits, mode, elapsed)
        if report_path is not None:
            print(f"\nHTML 报告: {report_path.resolve()}")
        if (
            query_rel is not None
            and not args.exclude_self
            and hits
            and hits[0].rel == query_rel
        ):
            print("提示: 查询图片本身在索引中，如需排除自身请加 --exclude-self", file=sys.stderr)

    if report_path is not None and not args.no_open and not args.json:
        _open_path(report_path)
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    index_dir = _resolve_index_dir(args.index)
    if index_dir is None:
        return 2
    index = ImageIndex.load(index_dir)
    manifest = index.manifest
    embedder = manifest.get("embedder", {})
    print(f"索引目录: {index.index_dir}")
    print(f"图片根目录: {index.root}")
    print(f"图片数量: {index.count}")
    print(f"嵌入模型: {embedder.get('name', DHASH_ONLY)} (维度 {index.dim})")
    print(f"创建时间: {manifest.get('created', '-')}")
    print(f"更新时间: {manifest.get('updated', '-')}")
    failures = Path(index.index_dir) / "failures.json"
    if failures.is_file():
        try:
            count = len(json.loads(failures.read_text(encoding="utf-8")))
            print(f"失败记录: {count} 条 -> {failures}")
        except Exception:
            print(f"失败记录: {failures}")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="imgsearch",
        description="本地以图搜图：CLIP 语义相似 + pHash 近似重复去重",
    )
    parser.add_argument("--version", action="version", version=f"imgsearch {__version__}")
    subparsers = parser.add_subparsers(dest="command")

    download = subparsers.add_parser("download", help="下载/校验 CLIP ONNX 模型")
    download.add_argument("--force", action="store_true", help="忽略缓存重新下载")
    download.add_argument("--model-dir", type=Path, help="模型存放目录")

    index = subparsers.add_parser("index", help="扫描图片文件夹，建立或增量更新索引")
    index.add_argument("folder", type=Path, help="图片文件夹")
    index.add_argument("-o", "--out", type=Path, help="索引目录（默认 indexes/<文件夹名>）")
    index.add_argument("--rebuild", action="store_true", help="忽略旧索引，全量重建")
    index.add_argument("--no-model", action="store_true", help="仅建 pHash 索引，不使用 CLIP")
    index.add_argument("--batch", type=int, default=8, help="推理批大小（默认 8）")
    index.add_argument("--checkpoint-every", type=int, default=1000, help="每处理 N 张落盘一次")
    index.add_argument("--checkpoint-seconds", type=float, default=120.0, help="落盘最小间隔秒数")
    index.add_argument("--threads", type=int, help="onnxruntime CPU 线程数")
    index.add_argument("--model-dir", type=Path, help="模型存放目录")

    search_parser = subparsers.add_parser("search", help="用一张图片搜索相似图片")
    search_parser.add_argument("query", type=Path, help="查询图片路径")
    search_parser.add_argument("-i", "--index", type=Path, help="索引目录（默认上次索引）")
    search_parser.add_argument("-k", "--top", type=int, default=12, help="返回结果数（默认 12）")
    search_parser.add_argument(
        "--mode",
        choices=["combined", "clip", "hash"],
        default="combined",
        help="combined=CLIP+pHash 去重；clip=纯语义；hash=纯近似重复",
    )
    search_parser.add_argument("--max-distance", type=int, default=6, help="近似重复汉明距离阈值")
    search_parser.add_argument("--min-score", type=float, help="最低余弦相似度")
    search_parser.add_argument("--exclude-self", action="store_true", help="排除查询图片自身")
    search_parser.add_argument("--threads", type=int, help="onnxruntime CPU 线程数")
    search_parser.add_argument("--model-dir", type=Path, help="模型存放目录")
    search_parser.add_argument("--json", action="store_true", help="输出 JSON")
    search_parser.add_argument("--report", type=Path, help="HTML 报告输出路径")
    search_parser.add_argument("--no-report", action="store_true", help="不生成 HTML 报告")
    search_parser.add_argument("--no-open", action="store_true", help="不自动打开报告")

    info = subparsers.add_parser("info", help="查看索引信息")
    info.add_argument("-i", "--index", type=Path, help="索引目录（默认上次索引）")
    return parser


def _print_hits(index: ImageIndex, hits: list, mode: str, elapsed: float) -> None:
    print(f"索引: {index.root} ({index.count} 张)")
    print(f"模式: {MODE_LABELS.get(mode, mode)}  耗时: {elapsed:.2f}s")
    print("-" * 84)
    print(f"{'#':>3}  {'相似度':>7}  {'距离':>4}  {'重复':>4}  路径")
    for rank, hit in enumerate(hits, 1):
        score = f"{hit.score:.4f}" if hit.score is not None else "-"
        distance = str(hit.distance) if hit.distance is not None else "-"
        print(f"{rank:>3}  {score:>7}  {distance:>4}  {hit.dup_count:>4}  {hit.rel}")
    if not hits:
        print("(无匹配结果)")


def _resolve_index_dir(value: Optional[Path]) -> Optional[Path]:
    if value is not None:
        return Path(value)
    config = _read_config()
    last = config.get("last_index")
    if last:
        return Path(last)
    print(
        "错误: 未指定索引。先运行 index 建立索引，或用 -i 指定索引目录。",
        file=sys.stderr,
    )
    return None


def _default_report_path(query: Path) -> Path:
    safe = re.sub(r"[^\w\-.]+", "_", query.stem, flags=re.UNICODE)[:40] or "query"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path("reports") / f"search_{safe}_{stamp}.html"


def _read_config() -> dict:
    try:
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_last_index(index_dir: Optional[Path]) -> None:
    if index_dir is None:
        return
    config = _read_config()
    config["last_index"] = str(Path(index_dir).resolve())
    try:
        CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        CONFIG_PATH.write_text(
            json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except OSError as exc:
        print(f"提示: 无法保存上次索引路径: {exc}", file=sys.stderr)


def _open_path(path: Path) -> None:
    try:
        target = Path(path).resolve()
        if os.name == "nt":
            os.startfile(str(target))
        else:
            webbrowser.open(target.as_uri())
    except Exception as exc:
        print(f"无法自动打开报告: {exc}", file=sys.stderr)


def _configure_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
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

from . import __version__, config, decoder
from .embedder import ClipEmbedder, dhash_image, ensure_model
from .indexer import DHASH_ONLY, ImageIndex, build_index, count_failures
from .report import MODE_LABELS, write_report
from .searcher import Hit, search

CONFIG_PATH = Path.home() / ".imgsearch" / "config.json"


def main(argv: Optional[list[str]] = None) -> int:
    _configure_console()
    config.load_dotenv()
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
    folders = [Path(item) for item in args.folders]
    if not folders:
        folders = config.image_dirs()
    if not folders:
        print(
            "错误: 没有指定图片文件夹。请在 .env 中设置 IMGSEARCH_IMAGE_DIRS，"
            "或直接传入目录。",
            file=sys.stderr,
        )
        return 2

    out = Path(args.out) if args.out else config.index_dir()
    if out is None:
        if len(folders) == 1:
            name = Path(folders[0]).expanduser().resolve().name or "library"
            out = Path("indexes") / name
        else:
            out = Path("indexes") / "library"

    batch_size = args.batch or config.env_int("IMGSEARCH_BATCH", 8)
    exclude_dirs = [*config.exclude_dirs(), *(args.exclude_dir or [])]
    stats = build_index(
        folders,
        out,
        rebuild=args.rebuild,
        no_model=args.no_model,
        batch_size=batch_size,
        checkpoint_every=args.checkpoint_every,
        checkpoint_seconds=args.checkpoint_seconds,
        threads=args.threads,
        model_dir=args.model_dir,
        exclude_dirs=exclude_dirs,
        log=print,
    )
    _save_last_index(stats.index_dir)
    processed = stats.new_paths + stats.updated_paths
    rate = processed / stats.seconds if stats.seconds > 0 else 0.0
    print(
        f"索引完成: 唯一图片 {stats.total_images}（本次新增 {stats.added_images}），"
        f"路径 {stats.total_paths}"
    )
    print(
        f"路径变化: 新增 {stats.new_paths}, 更新 {stats.updated_paths}, "
        f"删除 {stats.removed_paths}, 复用 {stats.reused_paths}"
    )
    print(
        f"其中 {stats.linked_paths} 个新/变更路径复用已有 hash 或同批重复，"
        "跳过图片解码、dHash 与 CLIP 计算"
    )
    if stats.vector_backfilled:
        print(f"补算 CLIP 向量: {stats.vector_backfilled} 张唯一图片")
    if stats.crop_backfilled:
        print(f"已补齐局部匹配缩略图: {stats.crop_backfilled} 张唯一图片")
    if stats.vector_failed:
        print(
            f"警告: {stats.vector_failed} 张图片的 CLIP 推理失败，已保留 dHash，"
            "可重新运行 index 重试",
            file=sys.stderr,
        )
    print(f"耗时 {stats.seconds:.1f}s，处理 {rate:.1f} 张/秒，向量维度 {stats.dim}")
    print("图片目录: " + ", ".join(str(root) for root in stats.roots))
    if stats.exclude_dirs:
        print("排除规则: " + ", ".join(stats.exclude_dirs))
        print(f"命中排除规则目录: {stats.skipped_dirs}")
    print(f"索引位置: {stats.index_dir}")
    print(f"嵌入模型: {stats.embedder}")
    if stats.failed_paths:
        print(
            f"失败记录: {stats.failed_paths} 条 -> "
            f"{Path(stats.index_dir) / 'failures.json'}",
            file=sys.stderr,
        )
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
    query_key = index.locate(query_path)
    exclude_key = query_key if args.exclude_self else None

    try:
        image = decoder.load_image(query_path, max_side=640)
    except Exception as exc:
        print(f"错误: 无法读取查询图片: {exc}", file=sys.stderr)
        return 2

    query_hash = dhash_image(image)
    query_vec = None
    mode = args.mode
    if mode == "combined" and index.crop_thumbnail_count < index.image_count:
        print(
            f"提示: 局部匹配缩略图已覆盖 {index.crop_thumbnail_count}/{index.image_count} 张图片。"
            "运行 index --no-model 可补齐。",
            file=sys.stderr,
        )

    if mode != "hash":
        clip_error = None
        vector_count = int(index.has_vector.sum())
        if index.dim == 0 or vector_count == 0:
            clip_error = "索引不含可用的 CLIP 向量"
        else:
            try:
                embedder = ClipEmbedder(
                    model_dir=args.model_dir,
                    threads=args.threads,
                    log=lambda message: print(message, file=sys.stderr),
                )
                query_vec = embedder.embed_images([image])[0]
                if query_vec.size != index.dim:
                    raise ValueError(f"查询向量维度 {query_vec.size} 与索引 {index.dim} 不一致")
            except Exception as exc:
                clip_error = f"CLIP 模型不可用（{exc}）"
                query_vec = None

        if clip_error:
            if mode == "clip":
                print(f"错误: {clip_error}。运行 index 补算或使用 --mode hash。", file=sys.stderr)
                return 2
            if index.crop_thumbnail_count:
                print(f"提示: {clip_error}。使用局部匹配和 dHash 排序。", file=sys.stderr)
            else:
                mode = "hash"
                print(f"提示: {clip_error}。自动切换为 hash 模式。", file=sys.stderr)
        elif vector_count < index.image_count:
            print(
                f"提示: {index.image_count - vector_count} 张唯一图片缺少 CLIP 向量。"
                "运行 index 可补算。",
                file=sys.stderr,
            )

    try:
        hits = search(
            index,
            query_vec=query_vec,
            query_hash=query_hash,
            query_image=image if mode == "combined" else None,
            mode=mode,
            top_k=args.top,
            max_distance=args.max_distance,
            min_score=args.min_score,
            exclude_key=exclude_key,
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
            image_count=index.image_count,
            elapsed=elapsed,
            out_path=report_path,
        )

    if args.json:
        results = []
        for rank, hit in enumerate(hits, 1):
            result = {
                "rank": rank,
                "path": str(hit.path),
                "rel": hit.rel,
                "score": None if hit.score is None else round(hit.score, 6),
                "distance": hit.distance,
                "dup_count": hit.dup_count,
                "paths": [str(item) for item in hit.paths],
                "dups": hit.dups,
            }
            if hit.crop_score is not None:
                result["crop_score"] = round(hit.crop_score, 6)
            results.append(result)
        payload = {
            "query": str(query_path.resolve()),
            "index": str(index.index_dir),
            "root": str(index.roots[0]) if index.roots else None,
            "roots": [str(root) for root in index.roots],
            "mode": mode,
            "count": index.count,
            "image_count": index.image_count,
            "elapsed_ms": round(elapsed * 1000, 2),
            "results": results,
        }
        if report_path is not None:
            payload["report"] = str(report_path.resolve())
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        _print_hits(index, hits, mode, elapsed)
        if report_path is not None:
            print(f"\nHTML 报告: {report_path.resolve()}")
        if (
            query_key is not None
            and not args.exclude_self
            and any(index.path_for_key(query_key) in hit.paths for hit in hits)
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
    manifest = index.meta
    embedder = manifest.get("embedder_name", DHASH_ONLY)
    print(f"索引目录: {index.index_dir}")
    print("图片根目录:")
    for root in index.roots:
        print(f"  - {root}")
    excluded = _meta_list(manifest.get("exclude_dirs"))
    if excluded:
        print("排除规则:")
        for item in excluded:
            print(f"  - {item}")
    print(f"唯一图片: {index.image_count}")
    print(f"路径数量: {index.count}")
    print(f"嵌入模型: {embedder} (维度 {index.dim})")
    if index.dim:
        missing = int((~index.has_vector).sum())
        if missing:
            print(f"缺少 CLIP 向量: {missing} 张（运行 index 可补算）")
    print(f"创建时间: {manifest.get('created', '-')}")
    print(f"更新时间: {manifest.get('updated', '-')}")
    failures = count_failures(index.index_dir)
    if failures:
        details = index.index_dir / "failures.json"
        suffix = f" -> {details}" if details.is_file() else ""
        print(f"失败记录: {failures} 条{suffix}")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="imgsearch",
        description="本地以图搜图，支持裁剪图找原图、CLIP 语义检索和 dHash 去重",
    )
    parser.add_argument("--version", action="version", version=f"imgsearch {__version__}")
    subparsers = parser.add_subparsers(dest="command")

    download = subparsers.add_parser("download", help="下载/校验 CLIP ONNX 模型")
    download.add_argument("--force", action="store_true", help="忽略缓存重新下载")
    download.add_argument("--model-dir", type=Path, help="模型存放目录")

    index = subparsers.add_parser("index", help="扫描图片文件夹，建立或增量更新索引")
    index.add_argument(
        "folders",
        nargs="*",
        type=Path,
        help="图片文件夹，可传多个；省略时读取 .env 的 IMGSEARCH_IMAGE_DIRS",
    )
    index.add_argument(
        "-o", "--out", type=Path,
        help="索引目录（默认 .env 的 IMGSEARCH_INDEX_DIR，或 indexes/<目录名> / indexes/library）",
    )
    index.add_argument("--rebuild", action="store_true", help="忽略旧索引，全量重建")
    index.add_argument(
        "--no-model", action="store_true",
        help="更新 dHash 和局部匹配缩略图，保留已有 CLIP 向量",
    )
    index.add_argument("--batch", type=int, help="推理批大小（默认 8，可由 IMGSEARCH_BATCH 配置）")
    index.add_argument("--checkpoint-every", type=int, default=1000, help="每处理 N 条变更落盘一次")
    index.add_argument("--checkpoint-seconds", type=float, default=120.0, help="落盘最小间隔秒数")
    index.add_argument("--threads", type=int, help="onnxruntime CPU 线程数")
    index.add_argument("--model-dir", type=Path, help="模型存放目录")
    index.add_argument(
        "--exclude-dir",
        action="append",
        default=[],
        metavar="PATTERN",
        help="跳过匹配的目录，可重复；支持 * ? 通配符（需加引号），"
        "也可在 .env 设置 IMGSEARCH_EXCLUDE_DIRS",
    )

    search_parser = subparsers.add_parser(
        "search", help="用一张图片搜索原图和相似图片",
        epilog="局部匹配耗时随图库增大。旧索引可运行 index --no-model 补算缩略图。",
    )
    search_parser.add_argument("query", type=Path, help="查询图片路径")
    search_parser.add_argument("-i", "--index", type=Path, help="索引目录（默认 .env 或上次索引）")
    search_parser.add_argument("-k", "--top", type=int, default=12, help="返回结果数（默认 12）")
    search_parser.add_argument(
        "--mode",
        choices=["combined", "clip", "hash"],
        default="combined",
        help="combined=优先找回裁剪原图（默认），clip=纯 CLIP 语义，hash=整图近似重复",
    )
    search_parser.add_argument("--max-distance", type=int, default=6, help="近似重复汉明距离阈值")
    search_parser.add_argument("--min-score", type=float, help="最低 CLIP 余弦相似度")
    search_parser.add_argument("--exclude-self", action="store_true", help="排除查询图片自身")
    search_parser.add_argument("--threads", type=int, help="onnxruntime CPU 线程数")
    search_parser.add_argument("--model-dir", type=Path, help="模型存放目录")
    search_parser.add_argument("--json", action="store_true", help="输出 JSON")
    search_parser.add_argument("--report", type=Path, help="HTML 报告输出路径")
    search_parser.add_argument("--no-report", action="store_true", help="不生成 HTML 报告")
    search_parser.add_argument("--no-open", action="store_true", help="不自动打开报告")

    info = subparsers.add_parser("info", help="查看索引信息")
    info.add_argument("-i", "--index", type=Path, help="索引目录（默认 .env 或上次索引）")
    return parser


def _print_hits(index: ImageIndex, hits: list[Hit], mode: str, elapsed: float) -> None:
    roots = ", ".join(str(root) for root in index.roots)
    print(f"索引: {roots} ({index.image_count} 张唯一图片 / {index.count} 个路径)")
    print(f"模式: {MODE_LABELS.get(mode, mode)}  耗时: {elapsed:.2f}s")
    print("-" * 84)
    print(f"{'#':>3}  {'相似度':>7}  {'距离':>4}  {'重复':>4}  路径")
    for rank, hit in enumerate(hits, 1):
        score = f"{hit.score:.4f}" if hit.score is not None else "-"
        distance = str(hit.distance) if hit.distance is not None else "-"
        path = hit.rel if len(index.roots) == 1 else str(hit.path)
        crop_label = f"  [局部匹配 {hit.crop_score:.4f}]" if hit.crop_score is not None else ""
        print(f"{rank:>3}  {score:>7}  {distance:>4}  {hit.dup_count:>4}  {path}{crop_label}")
    if not hits:
        print("(无匹配结果)")


def _resolve_index_dir(value: Optional[Path]) -> Optional[Path]:
    if value is not None:
        return Path(value)
    configured = config.index_dir()
    if configured is not None:
        return configured
    config_data = _read_config()
    last = config_data.get("last_index")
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


def _meta_list(value: Optional[str]) -> list[str]:
    if not value:
        return []
    try:
        parsed = json.loads(value)
    except (TypeError, ValueError):
        return []
    if not isinstance(parsed, list):
        return []
    return [str(item) for item in parsed]


def _read_config() -> dict:
    try:
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_last_index(index_dir: Optional[Path]) -> None:
    if index_dir is None:
        return
    config_data = _read_config()
    config_data["last_index"] = str(Path(index_dir).resolve())
    try:
        CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        CONFIG_PATH.write_text(
            json.dumps(config_data, ensure_ascii=False, indent=2), encoding="utf-8"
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

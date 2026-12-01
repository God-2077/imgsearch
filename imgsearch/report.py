"""Self-contained HTML result report."""

from __future__ import annotations

import base64
import html
import io
from pathlib import Path
from typing import Optional

from . import decoder
from .searcher import Hit

MODE_LABELS = {
    "combined": "局部匹配 + CLIP 语义 + dHash 去重",
    "clip": "CLIP 语义",
    "hash": "dHash 近似重复",
}

CSS = """
:root { color-scheme: dark; }
* { box-sizing: border-box; }
body {
  margin: 0; padding: 28px;
  font-family: "Segoe UI", "Microsoft YaHei", system-ui, sans-serif;
  background: #0f1115; color: #e6e8ee;
}
header { display: flex; gap: 24px; align-items: center; margin-bottom: 26px; flex-wrap: wrap; }
header img { width: 132px; height: 132px; object-fit: cover; border-radius: 14px; border: 1px solid #2a2f3a; }
h1 { font-size: 21px; margin: 0 0 8px; font-weight: 600; }
.sub { color: #9aa3b2; font-size: 13px; line-height: 1.8; }
.sub b { color: #cdd3df; font-weight: 600; }
.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(218px, 1fr)); gap: 16px; }
.card {
  display: flex; flex-direction: column; overflow: hidden;
  background: #171a21; border: 1px solid #242936; border-radius: 14px;
  color: inherit; text-decoration: none; transition: transform .12s ease, border-color .12s ease;
}
.card:hover { transform: translateY(-2px); border-color: #3f78ff; }
.thumb { position: relative; aspect-ratio: 1 / 1; background: #0b0d11; }
.thumb img { width: 100%; height: 100%; object-fit: cover; display: block; }
.rank {
  position: absolute; top: 10px; left: 10px;
  background: rgba(10, 12, 16, .82); border: 1px solid #333a4a;
  color: #fff; font-size: 12px; font-weight: 700;
  padding: 2px 8px; border-radius: 999px;
}
.meta { padding: 12px 13px 14px; }
.name { font-size: 13px; font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.rel { font-size: 11px; color: #7f8899; margin-top: 3px; word-break: break-all; }
.stats { display: flex; gap: 12px; flex-wrap: wrap; margin-top: 9px; font-size: 11px; color: #9aa3b2; }
.stats b { color: #e6e8ee; font-size: 13px; font-weight: 600; }
.badge { color: #ffb454; }
.badge.copy { color: #63d19e; }
.bar { height: 4px; background: #242936; border-radius: 2px; margin-top: 9px; overflow: hidden; }
.bar i { display: block; height: 100%; background: linear-gradient(90deg, #3f78ff, #7c5cff); }
.dups { margin-top: 8px; font-size: 11px; color: #7f8899; line-height: 1.5; }
.empty { color: #9aa3b2; padding: 24px 0; }
footer { margin-top: 28px; color: #5d6575; font-size: 11px; }
"""


def write_report(
    query_path: Path,
    hits: list[Hit],
    *,
    mode: str,
    index_count: int,
    image_count: int,
    elapsed: float,
    out_path: Path,
) -> Path:
    query_path = Path(query_path)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    query_thumb = _thumb_uri(query_path, 300)
    query_image = (
        f'<img src="{query_thumb}" alt="{html.escape(query_path.name)}">'
        if query_thumb
        else '<div style="width:132px;height:132px;border-radius:14px;background:#171a21"></div>'
    )
    cards = "".join(_card_html(rank, hit) for rank, hit in enumerate(hits, 1))
    if not cards:
        cards = '<div class="empty">没有找到匹配结果。</div>'

    body = (
        "<!doctype html><html lang=\"zh-CN\"><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
        f"<title>以图搜图结果 - {html.escape(query_path.name)}</title>"
        f"<style>{CSS}</style></head><body>"
        "<header>"
        f"{query_image}"
        "<div>"
        "<h1>以图搜图结果</h1>"
        f'<div class="sub">查询图片：<b>{html.escape(query_path.name)}</b><br>'
        f"模式：<b>{html.escape(MODE_LABELS.get(mode, mode))}</b> · "
        f"唯一图片：<b>{image_count}</b> · "
        f"路径：<b>{index_count}</b> · "
        f"耗时：<b>{elapsed:.2f}s</b> · 命中：<b>{len(hits)}</b></div>"
        "</div></header>"
        f'<div class="grid">{cards}</div>'
        "<footer>点击卡片用系统默认程序打开原图；同图副本按内容 hash 合并，"
        "近似重复按 dHash 汉明距离聚类。</footer>"
        "</body></html>"
    )
    out_path.write_text(body, encoding="utf-8")
    return out_path


def _card_html(rank: int, hit: Hit) -> str:
    thumb = _thumb_uri_any(hit.paths or [hit.path], 260)
    image = (
        f'<img src="{thumb}" alt="" loading="lazy">'
        if thumb
        else '<div style="width:100%;height:100%;display:flex;align-items:center;'
             'justify-content:center;color:#5d6575;font-size:12px">缩略图生成失败</div>'
    )
    try:
        link_path = next((item for item in hit.paths if item.is_file()), hit.path)
    except OSError:
        link_path = hit.path
    try:
        uri = link_path.resolve().as_uri()
    except ValueError:
        uri = ""

    if hit.score is None and hit.distance is not None:
        bar = max(0.0, min(1.0, 1.0 - hit.distance / 64.0))
        metric = f"距离 <b>{hit.distance}</b>/64"
    else:
        score = hit.score if hit.score is not None else 0.0
        bar = max(0.0, min(1.0, score))
        metric = f"相似度 <b>{score:.4f}</b>"
        if hit.distance is not None:
            metric += f" · 距离 <b>{hit.distance}</b>"

    exact_copies = max(1, len(hit.paths))
    near_dups = max(0, hit.dup_count - exact_copies)
    badges: list[str] = []
    if hit.crop_score is not None:
        bar = hit.crop_score
        badges.append(f'<span class="badge copy">局部匹配 {hit.crop_score:.4f}</span>')
    if exact_copies > 1:
        badges.append(f'<span class="badge copy">同图副本 ×{exact_copies}</span>')
    if near_dups:
        badges.append(f'<span class="badge">近似重复 ×{near_dups}</span>')
    dup_badge = " ".join(badges)

    dup_lines: list[str] = []
    if exact_copies > 1:
        names = ", ".join(html.escape(Path(item).name) for item in hit.paths[1:4])
        suffix = " ..." if exact_copies > 4 else ""
        dup_lines.append(f"同图副本：{names}{suffix}")
    if hit.dups:
        names = ", ".join(html.escape(Path(item).name) for item in hit.dups[:3])
        suffix = " ..." if len(hit.dups) > 3 else ""
        dup_lines.append(f"近似重复：{names}{suffix}")
    dups = (
        '<div class="dups">' + "<br>".join(dup_lines) + "</div>"
        if dup_lines
        else ""
    )
    directory = Path(hit.rel).parent.as_posix()
    directory = "" if directory == "." else directory + "/"

    return (
        f'<a class="card" href="{html.escape(uri)}" title="{html.escape(str(link_path))}">'
        f'<div class="thumb"><span class="rank">#{rank}</span>{image}</div>'
        '<div class="meta">'
        f'<div class="name">{html.escape(hit.path.name)}</div>'
        f'<div class="rel">{html.escape(directory)}</div>'
        f'<div class="stats"><span>{metric}</span>{dup_badge}</div>'
        f'<div class="bar"><i style="width:{bar * 100:.1f}%"></i></div>'
        f"{dups}"
        "</div></a>"
    )


def _thumb_uri_any(paths: list[Path], max_side: int) -> Optional[str]:
    for path in paths:
        thumb = _thumb_uri(path, max_side)
        if thumb:
            return thumb
    return None


def _thumb_uri(path: Path, max_side: int) -> Optional[str]:
    try:
        image = decoder.load_image(path, max_side=max_side * 2)
        image = decoder.to_thumbnail(image, max_side)
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=82, optimize=True)
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{encoded}"
    except Exception:
        return None

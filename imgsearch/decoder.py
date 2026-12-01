"""Image decoding with Pillow, falling back to ffmpeg for exotic formats."""

from __future__ import annotations

import io
import shutil
import subprocess
from pathlib import Path
from typing import Optional

from PIL import Image, ImageOps

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".gif"}
EXTERNAL_EXTS = {
    ".heic", ".heif", ".avif", ".jxl", ".psd",
    ".dng", ".cr2", ".nef", ".arw", ".orf", ".rw2", ".raw",
}
ALL_EXTS = SUPPORTED_EXTS | EXTERNAL_EXTS

Image.MAX_IMAGE_PIXELS = 300_000_000


def find_ffmpeg() -> Optional[str]:
    return shutil.which("ffmpeg")


def is_supported(path: Path) -> bool:
    return Path(path).suffix.lower() in ALL_EXTS


def load_image(path: Path, max_side: Optional[int] = 1024) -> Image.Image:
    """Decode an image into RGB. Raises RuntimeError when every decoder fails."""
    path = Path(path)
    try:
        img = _load_with_pillow(path)
    except Exception as pillow_exc:
        exe = find_ffmpeg()
        if exe is None:
            raise RuntimeError(f"无法解码 {path.name}: {pillow_exc}") from pillow_exc
        try:
            img = _load_with_ffmpeg(path, exe)
        except Exception as ffmpeg_exc:
            raise RuntimeError(
                f"无法解码 {path.name}: Pillow={pillow_exc}; ffmpeg={ffmpeg_exc}"
            ) from ffmpeg_exc

    if max_side is not None:
        width, height = img.size
        if max(width, height) > max_side:
            img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return img


def to_thumbnail(img: Image.Image, max_side: int) -> Image.Image:
    thumb = img.copy()
    thumb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return thumb


def _load_with_pillow(path: Path) -> Image.Image:
    with Image.open(path) as im:
        try:
            im.draft("RGB", (512, 512))
        except Exception:
            pass
        # exif_transpose returns a loaded image detached from the open file.
        oriented = ImageOps.exif_transpose(im)
        return oriented if oriented.mode == "RGB" else oriented.convert("RGB")


def _load_with_ffmpeg(path: Path, exe: str) -> Image.Image:
    cmd = [
        exe, "-v", "error", "-nostdin",
        "-i", str(path),
        "-frames:v", "1",
        "-f", "image2pipe", "-vcodec", "png", "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, timeout=45)
    if proc.returncode != 0 or not proc.stdout:
        message = proc.stderr.decode("utf-8", "replace").strip()[:300]
        raise RuntimeError(message or f"ffmpeg 退出码 {proc.returncode}")
    with Image.open(io.BytesIO(proc.stdout)) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode != "RGB":
            im = im.convert("RGB")
        im.load()
        return im.copy()

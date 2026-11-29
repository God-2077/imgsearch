"""CLIP ViT-B/32 (int8 ONNX, CPU) image embedder + dHash, with hf-mirror download."""

from __future__ import annotations

import os
import ssl
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from PIL import Image, ImageOps

MODEL_REPO = "Xenova/clip-vit-base-patch32"
MODEL_SUBDIR = "clip-vit-base-patch32"
MODEL_FILENAME = "vision_model_quantized.onnx"
MODEL_SIZE = 89_117_001
MODEL_BASES = ("https://hf-mirror.com", "https://huggingface.co")
USER_AGENT = "imgsearch/1.0 (local image search)"
EMBEDDER_NAME = "clip-vit-b32-int8"

IMAGE_SIZE = 224
CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def default_model_dir() -> Path:
    env = os.environ.get("IMGSEARCH_MODEL_DIR")
    if env:
        return Path(env)
    return Path(__file__).resolve().parent.parent / "models" / MODEL_SUBDIR


def model_path(model_dir: Optional[Path] = None) -> Path:
    return Path(model_dir or default_model_dir()) / MODEL_FILENAME


def ensure_model(
    model_dir: Optional[Path] = None,
    force: bool = False,
    log: Callable[[str], None] = print,
) -> Path:
    """Return the ONNX model path, downloading from a mirror if needed."""
    path = model_path(model_dir)
    if not force and path.is_file() and path.stat().st_size == MODEL_SIZE:
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    if force:
        path.unlink(missing_ok=True)
        part.unlink(missing_ok=True)

    errors: list[str] = []
    for base in MODEL_BASES:
        url = f"{base}/{MODEL_REPO}/resolve/main/onnx/{MODEL_FILENAME}"
        for attempt in range(1, 4):
            log(f"模型来源: {url} (尝试 {attempt}/3)")
            try:
                _http_download(url, part, log)
                size = part.stat().st_size
                if size != MODEL_SIZE:
                    raise RuntimeError(f"文件大小不符: 期望 {MODEL_SIZE}，实际 {size}")
                os.replace(part, path)
                log(f"模型已就绪: {path}")
                return path
            except Exception as exc:
                errors.append(f"{base}: {exc}")
                log(f"下载失败({base}): {exc}")
                if attempt < 3:
                    time.sleep(1.5)

    hint = "可设置代理，或预先下载后放入: " + str(path)
    raise RuntimeError("模型下载失败。\n" + "\n".join(errors) + "\n" + hint)


def _http_download(url: str, part: Path, log: Callable[[str], None]) -> None:
    start = part.stat().st_size if part.is_file() else 0
    if start > MODEL_SIZE:
        part.unlink()
        start = 0
    if start == MODEL_SIZE:
        return

    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    if start:
        request.add_header("Range", f"bytes={start}-")

    try:
        response = urllib.request.urlopen(
            request, timeout=60, context=_ssl_context()
        )
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and start == MODEL_SIZE:
            return
        raise

    with response:
        if response.status == 206:
            mode = "ab"
            total = start + int(response.headers.get("Content-Length") or 0)
            done = start
        else:
            mode = "wb"
            done = 0
            total = int(response.headers.get("Content-Length") or MODEL_SIZE)

        last_report = 0.0
        with open(part, mode) as fh:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
                done += len(chunk)
                now = time.monotonic()
                if now - last_report >= 1.5:
                    last_report = now
                    pct = done / total * 100 if total else 0
                    log(f"  下载中 {done / 1048576:.1f}/{total / 1048576:.1f} MB ({pct:.0f}%)")
        if total and done < total:
            raise RuntimeError(f"下载中断: {done}/{total} 字节")


def _ssl_context() -> ssl.SSLContext:
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def preprocess_image(img: Image.Image) -> np.ndarray:
    """CLIP preprocessing: shortest-side resize + center crop 224 + normalize -> CHW."""
    im = ImageOps.fit(
        img.convert("RGB"),
        (IMAGE_SIZE, IMAGE_SIZE),
        method=Image.Resampling.BICUBIC,
        centering=(0.5, 0.5),
    )
    arr = np.asarray(im, dtype=np.float32) * np.float32(1.0 / 255.0)
    arr = (arr - CLIP_MEAN) / CLIP_STD
    return np.ascontiguousarray(arr.transpose(2, 0, 1))


def dhash_image(img: Image.Image) -> int:
    """64-bit dHash of an image."""
    gray = img.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    arr = np.asarray(gray, dtype=np.int16)
    bits = (arr[:, 1:] > arr[:, :-1]).astype(np.uint8).reshape(-1)
    packed = np.packbits(bits)
    return int.from_bytes(packed.tobytes(), "big")


def hamming_distance(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


class ClipEmbedder:
    """Image embeddings from the quantized CLIP ViT-B/32 ONNX vision encoder."""

    def __init__(
        self,
        model_dir: Optional[Path] = None,
        threads: Optional[int] = None,
        log: Callable[[str], None] = print,
    ) -> None:
        import onnxruntime as ort

        self.model_path = ensure_model(model_dir, log=log)
        self.name = EMBEDDER_NAME

        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        env_threads = int(os.environ.get("IMGSEARCH_THREADS", "0") or 0)
        n_threads = threads or env_threads or min(8, os.cpu_count() or 4)
        options.intra_op_num_threads = max(1, n_threads)
        options.inter_op_num_threads = 1

        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [output.name for output in self.session.get_outputs()]

        dummy = np.zeros((1, 3, IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
        outputs = self.session.run(None, {self.input_name: dummy})
        self.output_index, self.kind, self.dim = self._choose_output(outputs)
        if self.kind == "meanpool":
            self.name = f"{EMBEDDER_NAME}-meanpool"

    def _choose_output(self, outputs: list[np.ndarray]) -> tuple[int, str, int]:
        for index, (name, array) in enumerate(zip(self.output_names, outputs)):
            if "image_embeds" in name.lower() and array.ndim == 2:
                return index, "image_embeds", int(array.shape[1])
        for index, array in enumerate(outputs):
            if array.ndim == 2:
                return index, "2d", int(array.shape[1])
        for index, array in enumerate(outputs):
            if array.ndim == 3:
                return index, "meanpool", int(array.shape[2])
        raise RuntimeError("CLIP 模型输出中找不到可用的嵌入向量")

    def embed_images(self, images: list[Image.Image]) -> np.ndarray:
        if not images:
            return np.zeros((0, self.dim), dtype=np.float32)
        batch = np.stack([preprocess_image(img) for img in images]).astype(np.float32)
        result = self.session.run(
            [self.output_names[self.output_index]], {self.input_name: batch}
        )[0]
        embeds = np.asarray(result, dtype=np.float32)
        if self.kind == "meanpool":
            embeds = embeds.mean(axis=1)
        norms = np.linalg.norm(embeds, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (embeds / norms).astype(np.float32)
"""Locate a query inside indexed thumbnails, then verify against RGB pixels."""

from __future__ import annotations

from dataclasses import dataclass
from heapq import nsmallest
from itertools import islice
from math import ceil, floor
from typing import Iterable, Iterator, Optional

import numpy as np
from PIL import Image

from .decoder import to_thumbnail

THUMBNAIL_SIDE = 64
VERIFY_SIDE = 256
_BATCH_SIZE = 64
_CANDIDATE_LIMIT = 24
_MIN_STDDEV = 3.0  # Luminance units on a 0–255 scale.
_MIN_CORRELATION = 0.92
_MAX_RGB_ERROR = 0.06
_COARSE_SIDES = tuple(round(THUMBNAIL_SIDE / 1.17**i) for i in range(13))

Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class CropCandidate:
    position: int
    thumbnail_size: tuple[int, int]
    box: Box
    score: float


@dataclass(frozen=True)
class CropMatch:
    score: float
    rgb_error: float


@dataclass(frozen=True)
class _Template:
    width: int
    height: int
    spectrum: np.ndarray
    energy: float


def make_thumbnail(image: Image.Image) -> Image.Image:
    return to_thumbnail(image, THUMBNAIL_SIDE).convert("L")


def locate_crops(
    query: Image.Image, thumbnails: Iterable[tuple[int, np.ndarray]]
) -> list[CropCandidate]:
    """Find the best window per image and keep only the verification shortlist."""
    frame_shape = (THUMBNAIL_SIDE, THUMBNAIL_SIDE)
    templates = list(_templates(query.convert("L"), _COARSE_SIDES, frame_shape, 8))
    if not templates:
        return []

    def candidates() -> Iterator[CropCandidate]:
        source = iter(thumbnails)
        while batch := list(islice(source, _BATCH_SIZE)):
            frames = np.zeros((len(batch), *frame_shape), dtype=np.float32)
            sizes = np.array([(pixels.shape[1], pixels.shape[0]) for _, pixels in batch])
            for row, (_, pixels) in enumerate(batch):
                height, width = pixels.shape
                frames[row, :height, :width] = pixels
            scores, boxes = _best_windows(frames, sizes, templates)
            for (pos, pixels), score, box in zip(batch, scores, boxes):
                if score > -1:
                    height, width = pixels.shape
                    yield CropCandidate(pos, (width, height), box, float(score))

    return nsmallest(
        _CANDIDATE_LIMIT, candidates(), key=lambda item: (-item.score, item.position)
    )


def verify_crop(
    query: Image.Image, target: Image.Image, candidate: CropCandidate
) -> Optional[CropMatch]:
    """Refine the predicted region at higher resolution and compare its color."""
    thumb_width, thumb_height = candidate.thumbnail_size
    scale_x = target.width / thumb_width
    scale_y = target.height / thumb_height
    left, top, right, bottom = candidate.box
    # Margin in thumbnail pixels, converted to the verification image's scale.
    margin = 3
    region = (
        max(0, floor((left - margin) * scale_x)),
        max(0, floor((top - margin) * scale_y)),
        min(target.width, ceil((right + margin) * scale_x)),
        min(target.height, ceil((bottom + margin) * scale_y)),
    )
    gray = np.asarray(target.crop(region).convert("L"), dtype=np.float32)
    height, width = gray.shape
    estimate = max((right - left) * scale_x, (bottom - top) * scale_y)
    sides = range(max(16, round(estimate * 0.82)), round(estimate * 1.18) + 1)
    templates = _templates(query.convert("L"), sides, gray.shape, 12)
    scores, boxes = _best_windows(gray[None, :, :], np.array([[width, height]]), templates)
    score = float(scores[0])
    if score < _MIN_CORRELATION:
        return None

    x0, y0, x1, y1 = boxes[0]
    patch = target.crop((x0 + region[0], y0 + region[1], x1 + region[0], y1 + region[1]))
    query_rgb = query.resize(patch.size, Image.Resampling.LANCZOS)
    if query_rgb.mode != "RGB":
        query_rgb = query_rgb.convert("RGB")
    if patch.mode != "RGB":
        patch = patch.convert("RGB")
    error = np.abs(np.asarray(patch, dtype=np.float32) - np.asarray(query_rgb)).mean() / 255.0
    if error > _MAX_RGB_ERROR:
        return None
    return CropMatch(score, float(error))


def _templates(
    gray: Image.Image,
    sides: Iterable[int],
    frame_shape: tuple[int, int],
    min_side: int,
) -> Iterator[_Template]:
    long_side = max(gray.size)
    for side in sides:
        width = round(gray.width * side / long_side)
        height = round(gray.height * side / long_side)
        if min(width, height) < min_side or width > frame_shape[1] or height > frame_shape[0]:
            continue
        resized = gray.resize((width, height), Image.Resampling.LANCZOS)
        pixels = np.asarray(resized, dtype=np.float32)
        pixels -= pixels.mean()
        energy = float(np.sum(pixels * pixels))
        if energy >= width * height * _MIN_STDDEV**2:
            spectrum = np.fft.rfft2(pixels, s=frame_shape, axes=(-2, -1)).conj()
            yield _Template(width, height, spectrum, energy)


def _best_windows(
    frames: np.ndarray, sizes: np.ndarray, templates: Iterable[_Template]
) -> tuple[np.ndarray, list[Box]]:
    count, frame_height, frame_width = frames.shape
    # The FFT gives the dot product at every shift. Integral images give the
    # mean and variance for each window without extracting its pixels.
    spectrum = np.fft.rfft2(frames, axes=(-2, -1))
    padded = np.pad(frames, ((0, 0), (1, 0), (1, 0)))
    # Pixel and squared-pixel sums are integers. Use a smaller accumulator
    # for thumbnails and retain exact sums even for low-contrast windows.
    max_square_sum = frame_height * frame_width * 255**2
    sum_dtype = np.int32 if max_square_sum <= np.iinfo(np.int32).max else np.int64
    sums = padded.cumsum(axis=1, dtype=sum_dtype).cumsum(axis=2, dtype=sum_dtype)
    squares = (padded * padded).cumsum(axis=1, dtype=sum_dtype).cumsum(axis=2, dtype=sum_dtype)
    widths, heights = sizes.T
    scores = np.full(count, -1.0, dtype=np.float32)
    boxes: list[Box] = [(0, 0, 0, 0)] * count
    rows = np.arange(count)
    for template in templates:
        width, height = template.width, template.height
        area = width * height
        cols = frame_width - width + 1
        lines = frame_height - height + 1
        cross = np.fft.irfft2(
            spectrum * template.spectrum, s=(frame_height, frame_width), axes=(-2, -1)
        )[:, :lines, :cols]
        total = _window_sum(sums, width, height).astype(np.float32)
        variance = _window_sum(squares, width, height).astype(np.float32)
        variance -= total * (total / area)
        cross /= np.sqrt(np.maximum(variance, 1.0) * template.energy)
        # Only score windows entirely inside the image, including for padded
        # thumbnails whose short side is smaller than the FFT frame.
        valid = (
            (variance >= area * _MIN_STDDEV**2)
            & (np.arange(cols)[None, None, :] + width <= widths[:, None, None])
            & (np.arange(lines)[None, :, None] + height <= heights[:, None, None])
        )
        cross[~valid] = -1.0
        flat = cross.reshape(count, -1)
        locations = flat.argmax(axis=1)
        values = flat[rows, locations].clip(-1.0, 1.0)
        for row in np.flatnonzero(values > scores):
            top, left = divmod(int(locations[row]), cols)
            scores[row] = values[row]
            boxes[row] = (left, top, left + width, top + height)
    return scores, boxes


def _window_sum(integral: np.ndarray, width: int, height: int) -> np.ndarray:
    return (
        integral[:, height:, width:]
        - integral[:, height:, :-width]
        - integral[:, :-height, width:]
        + integral[:, :-height, :-width]
    )

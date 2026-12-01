"""Regression tests for verified crop search without requiring the CLIP model."""

from contextlib import closing, redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import shutil
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from imgsearch import decoder
from imgsearch.__main__ import _build_parser, _cmd_search, _print_hits
from imgsearch.crop import locate_crops, make_thumbnail, verify_crop
from imgsearch.embedder import dhash_image
from imgsearch.indexer import ImageIndex, build_index
from imgsearch.report import write_report
from imgsearch.searcher import search


def _textured_image() -> Image.Image:
    image = Image.new("L", (384, 512), 160)
    draw = ImageDraw.Draw(image)
    rng = np.random.default_rng(17)
    for _ in range(100):
        x, y = (int(value) for value in rng.integers([0, 0], [384, 512]))
        w, h = (int(value) for value in rng.integers(12, 95, size=2))
        draw.ellipse((x, y, x + w, y + h), fill=int(rng.integers(45, 180)))
    return image.convert("RGB")


class CropSearchTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "pictures"
        self.root.mkdir()
        self.index_dir = Path(temp.name) / "index"
        self.original = self.root / "original.png"
        self.source = _textured_image()
        self.source.save(self.original)
        self.query_path = Path(temp.name) / "query.jpg"
        crop = self.source.crop((208, 48, 368, 205))
        crop.resize((114, 112), Image.Resampling.LANCZOS).save(self.query_path, quality=45)
        self.query = decoder.load_image(self.query_path)
        self.query_vector = np.array([1.0, 0.0], dtype=np.float32)

    def _build(self):
        return build_index(self.root, self.index_dir, no_model=True, log=lambda _: None)

    def _search(self, *, image=None, **kwargs):
        index = ImageIndex.load(self.index_dir)
        query = self.query if image is None else image
        return search(index, query_hash=dhash_image(query), query_image=query, **kwargs)

    def _set_vectors(self):
        # An unrelated semantic ranking deliberately puts the original last.
        original = np.array([0.28, 0.96], dtype="<f4").tobytes()
        with closing(sqlite3.connect(self.index_dir / "index.db")) as db:
            db.execute("UPDATE images SET vector = ?, dim = 2", (self.query_vector.tobytes(),))
            db.execute(
                "UPDATE images SET vector = ? WHERE content_hash IN "
                "(SELECT content_hash FROM paths WHERE rel = ?)",
                (original, self.original.name),
            )
            db.execute("UPDATE meta SET value = '2' WHERE key = 'dim'")
            db.commit()

    def _lookalike(self):
        # Near-identical luminance and geometry, with different RGB pixels.
        shifted = np.asarray(self.source, dtype=np.int16) + [70, -35, -3]
        return Image.fromarray(shifted.astype(np.uint8))

    def test_recompressed_off_center_crop_becomes_group_representative(self):
        self._lookalike().save(self.root / "lookalike.png")
        self._build()
        self._set_vectors()
        clip_hits = self._search(query_vec=self.query_vector, mode="clip")
        self.assertEqual(clip_hits[0].rel, "lookalike.png")
        self.assertIsNone(clip_hits[0].crop_score)
        hits = self._search(query_vec=self.query_vector)
        self.assertEqual(hits[0].path, self.original)
        self.assertAlmostEqual(hits[0].score, 0.28)
        self.assertGreaterEqual(hits[0].crop_score, 0.92)
        self.assertEqual(hits[0].dups, ["lookalike.png"])

        filtered = self._search(query_vec=self.query_vector, min_score=0.8)
        self.assertEqual([hit.rel for hit in filtered], ["lookalike.png"])
        self.assertIsNone(filtered[0].crop_score)

    def test_similar_structure_and_solid_images_are_not_verified(self):
        lookalike = self._lookalike()
        candidate, = locate_crops(self.query, [(0, np.asarray(make_thumbnail(lookalike)))])
        self.assertGreater(candidate.score, 0.75)
        self.assertIsNone(verify_crop(self.query, decoder.to_thumbnail(lookalike, 256), candidate))
        solid = Image.new("RGB", (160, 160), (230, 240, 230))
        self.assertEqual(locate_crops(solid, [(0, np.asarray(make_thumbnail(self.source)))]), [])

    def test_legacy_index_backfills_once_and_preserves_vectors(self):
        self._build()
        self._set_vectors()
        with closing(sqlite3.connect(self.index_dir / "index.db")) as db:
            db.execute("DROP TABLE crop_thumbnails")
            db.commit()
        legacy = ImageIndex.load(self.index_dir)
        self.assertEqual(legacy.crop_thumbnail_count, 0)
        legacy_hit, = self._search(query_vec=self.query_vector)
        self.assertIsNone(legacy_hit.crop_score)

        self.assertEqual(self._build().crop_backfilled, 1)
        migrated = ImageIndex.load(self.index_dir)
        self.assertEqual(migrated.crop_thumbnail_count, 1)
        np.testing.assert_array_equal(migrated.vectors, legacy.vectors)
        np.testing.assert_array_equal(migrated.dhashes, legacy.dhashes)
        self.assertIsNotNone(self._search(query_vec=self.query_vector)[0].crop_score)
        with patch("imgsearch.indexer.decoder.load_image", side_effect=AssertionError("repeat decode")):
            self.assertEqual(self._build().crop_backfilled, 0)

        self.original.unlink()
        self._build()
        self.assertEqual(ImageIndex.load(self.index_dir).crop_thumbnail_count, 0)

    def test_copies_share_a_thumbnail_and_exclusion_is_by_path(self):
        copy = Path(shutil.copyfile(self.original, self.root / "a-copy.png"))
        self._build()
        index = ImageIndex.load(self.index_dir)
        self.assertEqual(index.crop_thumbnail_count, 1)
        self.assertEqual(index.count, 2)
        hit, = self._search(exclude_key=index.locate(copy))
        self.assertEqual(hit.paths, [self.original])
        self.assertIsNotNone(hit.crop_score)

        copy.unlink()
        hit, = self._search()
        self.assertEqual(hit.path, self.original)
        self.assertIsNotNone(hit.crop_score)
        excluded, = self._search(exclude_key=index.locate(self.original))
        self.assertIsNone(excluded.crop_score)

    def test_cli_combined_works_when_clip_cannot_load(self):
        self._build()
        self._set_vectors()
        args = _build_parser().parse_args([
            "search", str(self.query_path), "-i", str(self.index_dir), "--json", "--no-report",
        ])
        stdout, stderr = StringIO(), StringIO()
        with (
            patch("imgsearch.__main__.ClipEmbedder", side_effect=RuntimeError("missing model")),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            self.assertEqual(_cmd_search(args), 0)
        payload = json.loads(stdout.getvalue())
        self.assertEqual(payload["mode"], "combined")
        result, = payload["results"]
        self.assertEqual(result["path"], str(self.original))
        self.assertIsNone(result["score"])
        self.assertGreaterEqual(result["crop_score"], 0.92)
        self.assertIn("missing model", stderr.getvalue())

    def test_reports_label_only_verified_matches(self):
        self._build()
        hits = self._search()
        index = ImageIndex.load(self.index_dir)
        text = StringIO()
        with redirect_stdout(text):
            _print_hits(index, hits, "combined", elapsed=0)
        self.assertIn("[局部匹配 ", text.getvalue())
        output = write_report(
            self.query_path, hits, mode="combined", index_count=1, image_count=1,
            elapsed=0, out_path=self.root.parent / "report.html",
        )
        self.assertIn('class="badge copy">局部匹配 ', output.read_text(encoding="utf-8"))
        hash_hits = self._search(mode="hash")
        self.assertIsNone(hash_hits[0].crop_score)


if __name__ == "__main__":
    unittest.main()

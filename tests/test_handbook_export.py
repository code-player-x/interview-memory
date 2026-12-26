"""Test handbook embedding without requiring a private checkout or a database."""

import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.handbook import export


class TestIllustrations(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve()
        self.page = export.SECTION / "topic" / "lesson.md"
        self.pages = dict.fromkeys(["q001", "q002", "q003", "q004"], self.page)
        self.folder = self.home / export.VISUALS
        self.diagram = "```mermaid\ngraph LR\n    A --> B\n```"
        self.records = {
            "q001": {"status": "done", "class": "A", "file": "./mermaid/q001.md"},
            "q002": {"status": "done", "class": "B", "file": "./images/q002.md", "image": "./images/q002.png"},
            "q003": {"status": "done", "class": "C"},
        }

    def write_fixture(self):
        for name in ("mermaid", "images"):
            (self.folder / name).mkdir(parents=True, exist_ok=True)
        self.manifest = self.folder / "progress.json"
        self.manifest.write_text(json.dumps({"questions": self.records}), encoding="utf-8")
        self.note = self.folder / "mermaid/q001.md"
        self.note.write_text("# q001 · example\n\n" + self.diagram + "\n\nsummary\n", encoding="utf-8")
        (self.folder / "images/q002.md").write_text("# q002 · example\n\n![demo](./q002.png)\n", encoding="utf-8")
        self.png = self.folder / "images/q002.png"
        self.png.write_bytes(base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
        ))

    def load(self):
        return export.load_visuals(self.home, self.pages)

    def test_independent_batch_does_not_mask_retired_topics(self):
        self.write_fixture()
        for name in ("topic", "other-batch"):
            folder = self.home / export.SECTION / name
            folder.mkdir()
            (folder / "progress.json").write_text("{}", encoding="utf-8")
            (folder / "old.md").write_text("old", encoding="utf-8")
        extras = export.unexpected_files(self.home, {self.page})
        self.assertEqual(extras, [self.page.parent / "old.md", self.page.parent / "progress.json"])

    def test_without_visual_notes(self):
        self.assertEqual(self.load(), {})

    def test_keep_exact_fence_and_relative_image_skip_text_and_new_ids(self):
        self.write_fixture()
        self.assertEqual(self.load(), {
            "q001": self.diagram,
            "q002": "![demo](../visual-notes/images/q002.png)",
        })

    def test_prevent_silent_removal_if_manifest_is_incomplete(self):
        page = self.home / self.page
        page.parent.mkdir(parents=True)
        for qid, visual in (("q001", self.diagram), ("q002", "![demo](../visual-notes/images/q002.png)")):
            with self.subTest(qid=qid):
                self.write_fixture()
                page.write_text(f"## {qid}\n\n### 参考答案\n\n{visual}\n\ntext", encoding="utf-8")
                self.manifest.write_text('{"questions":{}}', encoding="utf-8")
                with self.assertRaisesRegex(ValueError, qid):
                    self.load()

    def test_wrong_question_or_duplicate_fence(self):
        self.write_fixture()
        for note in ("# q004 · wrong\n" + self.diagram, "# q001 · demo\n" + (self.diagram + "\n") * 2):
            self.note.write_text(note, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "q001"):
                self.load()

    def test_incomplete_image(self):
        self.write_fixture()
        self.png.write_bytes(self.png.read_bytes()[:-12])
        with self.assertRaisesRegex(ValueError, "q002"):
            self.load()

    def test_unexpected_note_path(self):
        self.records["q001"]["file"] = "../elsewhere.md"
        self.write_fixture()
        with self.assertRaisesRegex(ValueError, "q001"):
            self.load()

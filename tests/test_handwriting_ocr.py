from pathlib import Path
import json
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import digitize
import exporter
import glossary
from preprocess import dispute_crop, enhance, split_pages, strips
from router import AGY, CODEX, RouterError, SubscriptionRouter, extract_json


def page_data(text="Визиум и записи", confidence="high"):
    return {
        "lines": [
            {
                "id": 1,
                "text": text,
                "status": "open",
                "notes": "",
                "box": [0.18, 0.25, 0.9, 0.31],
                "confidence": confidence,
                "area": "Работа",
                "task": True,
            }
        ],
        "uncertain_words": [],
        "arrows": [],
        "frames": [],
    }


class PreprocessTest(unittest.TestCase):
    def test_portrait_and_spread(self):
        self.assertEqual(len(split_pages(Image.new("RGB", (500, 700), "white"))), 1)
        spread = Image.new("RGB", (840, 630), "white")
        ImageDraw.Draw(spread).rectangle((418, 0, 422, 629), fill="#aaa")
        left, right = split_pages(spread)
        self.assertGreater(left.width + right.width, spread.width)
        self.assertTrue(370 < left.width < 480)

    def test_strips_overlap_and_keep_color(self):
        image = Image.new("RGB", (200, 300), "#ddd")
        ImageDraw.Draw(image).rectangle((10, 100, 90, 125), fill="#273baf")
        parts = strips(enhance(image))
        self.assertEqual([part.size for part in parts], [(300, 198)] * 3)
        for part, point in zip(parts[:2], [(50, 164), (50, 38)]):
            red, _, blue = part.getpixel(point)
            self.assertGreater(blue, red + 40)

    def test_dispute_crop_contains_both_versions(self):
        image = Image.new("RGB", (300, 600), "white")
        result = dispute_crop(image, image, [0.2, 0.4, 0.8, 0.45])
        self.assertLess(result.height, image.height)
        self.assertGreater(result.width, image.width)


class GlossaryTest(unittest.TestCase):
    def test_learn_applies_to_whole_terms_only(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "corrections.json"
            path.write_text('{"дбс":"ДБЗ"}', encoding="utf-8")
            glossary.learn("Визиум", "Vizium", "Название проекта", path=path)
            pairs = glossary.correction_pairs(path)
            self.assertEqual(glossary.apply_pairs("ВИЗИУМ, дбс и Визиумы", pairs), "Vizium, ДБЗ и Визиумы")
            with self.assertRaises(ValueError):
                glossary.learn("Визиум", "пароль", path=path)


class RouterTest(unittest.TestCase):
    def test_extract_json_handles_plain_and_fenced(self):
        self.assertEqual(extract_json('{"ok": true}'), {"ok": True})
        self.assertEqual(extract_json('Вот ответ:\n```json\n{"a": 1}\n```'), {"a": 1})
        self.assertEqual(extract_json('Преамбула {"a": 2} конец'), {"a": 2})
        for bad in ("", "   ", "not json", "[]"):
            with self.subTest(bad=bad), self.assertRaises(RouterError):
                extract_json(bad)

    def test_resolve_pair_auto_and_single_backend(self):
        with patch("router.detect_backends", return_value={CODEX: "/bin/codex", AGY: "/bin/agy"}):
            router = SubscriptionRouter(engine="auto")
            self.assertEqual(router.resolve_pair(CODEX, AGY), (CODEX, AGY))
            self.assertEqual(router.resolve_pair(AGY, CODEX), (AGY, CODEX))

        with patch("router.detect_backends", return_value={CODEX: "/bin/codex", AGY: None}):
            router = SubscriptionRouter(engine="auto")
            self.assertEqual(router.resolve_pair(AGY, CODEX), (CODEX, None))

        with patch("router.detect_backends", return_value={CODEX: None, AGY: None}):
            with self.assertRaises(RouterError):
                SubscriptionRouter(engine="auto")


class PipelineTest(unittest.TestCase):
    def test_fast_reads_with_codex_and_falls_back_to_agy(self):
        router = Mock(spec=SubscriptionRouter)
        router.resolve_pair.return_value = (CODEX, AGY)
        router.complete.side_effect = [{"lines": []}, page_data()]
        image = Image.new("RGB", (120, 150), "white")
        result = digitize.read_page(router, image, image, {}, "fast")
        self.assertEqual(result["lines"][0]["id"], 1)
        self.assertEqual(router.complete.call_args_list[0].args[0], CODEX)
        self.assertEqual(router.complete.call_args_list[1].args[0], AGY)

    def test_cross_subscription_judge_resolves_uncertain_line(self):
        router = Mock(spec=SubscriptionRouter)
        router.resolve_pair.return_value = (AGY, CODEX)
        router.complete.return_value = {
            "reviews": [{"id": 1, "resolved": True, "text": "Vizium и записи"}]
        }
        page = page_data("Визиум и записи", confidence="low")
        image = Image.new("RGB", (200, 300), "white")
        digitize.review_page(router, page, image, image, "fast")
        self.assertEqual(page["lines"][0]["text"], "Vizium и записи")
        self.assertEqual(page["lines"][0]["label"], "Открыто")
        self.assertEqual(page["uncertain_words"], [])

    def test_compose_and_export_markdown_and_html(self):
        router = Mock(spec=SubscriptionRouter)
        router.resolve_pair.return_value = (AGY, CODEX)
        router.complete.return_value = {
            "blocks": [
                {"type": "heading", "level": 3, "text": "Итоги дня"},
                {"type": "paragraph", "text": "Позвонить в Визиум."},
                {"type": "list", "ordered": False, "items": [{"text": "Купить бумагу", "crossed_out": True}]},
            ]
        }
        page = page_data()
        page["lines"][0]["label"] = "Открыто"
        blocks = digitize.compose_document(router, [page], {"Визиум": "Vizium"})
        self.assertEqual(blocks[1]["text"], "Позвонить в Vizium.")
        md = exporter.render_markdown("Тест", [page], {}, [], blocks)
        html = exporter.render_html("Тест", [page], {}, [], blocks)
        self.assertIn("## Цифровая версия документа", md)
        self.assertIn("~~Купить бумагу~~", md)
        self.assertIn("<h2>Цифровая версия документа</h2>", html)
        self.assertIn("<s>Купить бумагу</s>", html)

    def test_telegram_text_and_splitting(self):
        blocks = [
            {"type": "heading", "level": 3, "text": "Итоги дня — «главное»"},
            {"type": "paragraph", "text": "Позвонить в Vizium."},
            {"type": "list", "ordered": False, "items": [{"text": "Купить бумагу", "crossed_out": True}, {"text": "Проверить склад", "crossed_out": False}]},
        ]
        uncertain = [{"page": 1, "line_id": 2, "reading": "слово", "alternatives": ["слово2"]}]
        url = "https://docs.google.com/document/d/abc123/edit"
        tg = exporter.render_telegram_text("Тест", [], {}, uncertain, blocks, google_doc_url=url)
        self.assertIn('Итоги дня - "главное"', tg)
        self.assertIn("- ✓ Купить бумагу", tg)
        self.assertIn("- Проверить склад", tg)
        self.assertIn("Уточнить:\n- стр. 1, строка 2: слово / слово2", tg)
        self.assertTrue(tg.endswith(f"Документ: {url}"))

        long_text = "\n\n".join(f"Абзац {i}: " + ("текст " * 30) for i in range(25))
        parts = exporter.split_telegram_messages(long_text, limit=600)
        self.assertGreater(len(parts), 1)
        self.assertTrue(all(len(p) <= 600 for p in parts))
        self.assertEqual("\n\n".join(parts).replace("\n\n", " ").split(), long_text.replace("\n\n", " ").split())

    def test_telegram_marker_resolution(self):
        from telegram_input import photos_for

        with TemporaryDirectory() as folder:
            root = Path(folder)
            media_dir = root / "media" / "42"
            media_dir.mkdir(parents=True)
            img1 = media_dir / "p1.jpg"
            img2 = media_dir / "p2.jpg"
            img1.write_bytes(b"1")
            img2.write_bytes(b"2")
            marker = "DVORREQ" + "a" * 32
            (root / "inbox.json").write_text(
                json.dumps(
                    {
                        "messages": {
                            "42": {
                                "marker": marker,
                                "album": ["a", "b"],
                                "media": {"фото-1": str(img1), "фото-2": str(img2)},
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(photos_for(marker, root=root), [img1.resolve(), img2.resolve()])
            with self.assertRaises(ValueError):
                photos_for("BADMARKER", root=root)


if __name__ == "__main__":
    unittest.main()

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import live_ocr


SAMPLE_ADB = """List of devices attached
100.115.53.90:5555     device product:CPH2747 model:CPH2747 device:OP611FL1 transport_id:932
adb-QOWWIJVWIVBUQGBM-YF0J5I._adb-tls-connect._tcp device product:aristotle_ru model:2306EPN60G device:aristotle transport_id:323
100.73.247.25:5555     device product:aristotle_ru model:2306EPN60G device:aristotle transport_id:324
offline-dev            offline model:2306EPN60G
"""


class LiveOcrDeviceTests(unittest.TestCase):
    def test_pick_xiaomi_prefers_tailscale_ip(self):
        devices = live_ocr.parse_adb_devices(SAMPLE_ADB)
        self.assertEqual(live_ocr.pick_device_serial("xiaomi", devices), "100.73.247.25:5555")
        self.assertEqual(live_ocr.pick_device_serial("oneplus15", devices), "100.115.53.90:5555")

    def test_pick_xiaomi_falls_back_to_mdns(self):
        devices = live_ocr.parse_adb_devices(
            "List of devices attached\n"
            "adb-QOWWI._adb-tls-connect._tcp device model:2306EPN60G\n"
        )
        self.assertEqual(live_ocr.pick_device_serial("xiaomi", devices), "adb-QOWWI._adb-tls-connect._tcp")

    def test_pick_ignores_offline(self):
        devices = live_ocr.parse_adb_devices("List of devices attached\n100.73.247.25:5555 offline model:2306EPN60G\n")
        self.assertIsNone(live_ocr.pick_device_serial("xiaomi", devices))


class LiveOcrConfigAndImageTests(unittest.TestCase):
    def test_config_roundtrip(self):
        with TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "cfg.json"
            cfg = live_ocr.load_config(cfg_path)
            self.assertEqual(cfg["device"], "xiaomi")
            cfg["rotate"] = 90
            cfg["zoom"] = 1.5
            live_ocr.save_config(cfg, cfg_path)
            reloaded = live_ocr.load_config(cfg_path)
            self.assertEqual(reloaded["rotate"], 90)
            self.assertEqual(reloaded["zoom"], 1.5)

    def test_rotate_cw_dimensions(self):
        img = Image.new("RGB", (400, 200), "white")
        rot = live_ocr.rotate_image_cw(img, 90)
        self.assertEqual(rot.size, (200, 400))
        self.assertEqual(live_ocr.rotate_image_cw(img, 180).size, (400, 200))

    def test_capture_retries_after_camera_access_exception(self):
        with TemporaryDirectory() as tmp:
            out_jpg = Path(tmp) / "out.jpg"
            calls = []

            def fake_run(cmd, **kwargs):
                calls.append(cmd)
                if cmd[0] == "/bin/scrcpy":
                    rec = [a.split("=", 1)[1] for a in cmd if a.startswith("--record=")][0]
                    if sum(1 for c in calls if c[0] == "/bin/scrcpy") == 1:
                        return MagicMock(
                            returncode=1,
                            stdout="",
                            stderr="java.io.IOException: android.hardware.camera2.CameraAccessException: The system-wide limit for number of open cameras has been reached",
                        )
                    Path(rec).write_bytes(b"fake-mkv")
                    return MagicMock(returncode=0, stdout="ok", stderr="")
                if cmd[0] == "/bin/ffmpeg":
                    Image.new("RGB", (100, 80), "white").save(cmd[-1], "JPEG")
                    return MagicMock(returncode=0, stdout="", stderr="")
                return MagicMock(returncode=0, stdout="", stderr="")

            def fake_which(name):
                return f"/bin/{name}"

            with (
                patch("shutil.which", side_effect=fake_which),
                patch("live_ocr.resolve_adb_serial", return_value="100.73.247.25:5555"),
                patch("subprocess.run", side_effect=fake_run),
                patch("time.sleep"),
            ):
                info = live_ocr.capture_camera_frame(out_jpg, rotate=180)
            self.assertTrue(out_jpg.exists())
            self.assertEqual((info["width"], info["height"]), (100, 80))
            self.assertTrue(any("KEYCODE_HOME" in c for c in calls))


class LiveOcrNormalizationAndRenderTests(unittest.TestCase):
    def test_normalize_applies_glossary_and_renders_diagram(self):
        raw = {
            "title": "Схема ДБС",
            "summary": "Поток заказов для Визиум",
            "has_diagram": True,
            "text": "1. Приёмка на склад ДБС\n2. Отгрузка в Визиум",
            "diagram": {
                "description": "Два этапа",
                "nodes": [
                    {"id": "A", "label": "Склад ДБС"},
                    {"id": "B", "label": "Визиум"},
                ],
                "edges": [{"from": "A", "to": "B", "label": "доставка"}],
                "groups": ["Контур РФ"],
                "mermaid": 'flowchart LR\n  A["Склад ДБС"] -->|доставка| B["Визиум"]',
            },
            "tasks": ["Проверить остаток ДБС"],
            "uncertain": [{"reading": "скл[?]", "alternatives": ["склад", "склон"]}],
            "blank": False,
        }
        pairs = {"ДБС": "ДБЗ", "Визиум": "Vizium"}
        norm = live_ocr.normalize_ocr_payload(raw, pairs)
        self.assertEqual(norm["title"], "Схема ДБЗ")
        self.assertEqual(norm["diagram"]["nodes"][0]["label"], "Склад ДБЗ")
        self.assertEqual(norm["diagram"]["nodes"][1]["label"], "Vizium")
        self.assertIn("Vizium", norm["diagram"]["mermaid"])
        self.assertEqual(norm["tasks"], ["Проверить остаток ДБЗ"])

        md = live_ocr.render_markdown(norm, timings={"capture_s": 3.5, "ocr_s": 7.2, "total_s": 11.0}, photo_path="/tmp/raw.jpg")
        self.assertIn("## Схема ДБЗ", md)
        self.assertIn("**Склад ДБЗ** -> **Vizium** — *доставка*", md)
        self.assertIn("```mermaid", md)
        self.assertIn("- [ ] Проверить остаток ДБЗ", md)
        self.assertIn("`скл[?]`", md)
        self.assertIn("итого 11.0с", md)


class LiveOcrAstraAndBbTests(unittest.TestCase):
    def test_recognize_with_astra_invokes_fast_codex(self):
        with TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "page.jpg"
            Image.new("RGB", (300, 200), "white").save(img_path, "JPEG")

            def fake_run(cmd, **kwargs):
                out_idx = cmd.index("-o") + 1
                Path(cmd[out_idx]).write_text(
                    json.dumps({
                        "title": "Тест",
                        "summary": "Короткая заметка",
                        "has_diagram": False,
                        "text": "Привет мир",
                        "diagram": {"description": "", "nodes": [], "edges": [], "groups": [], "mermaid": ""},
                        "tasks": [],
                        "uncertain": [],
                        "blank": False,
                    }, ensure_ascii=False),
                    encoding="utf-8",
                )
                return MagicMock(returncode=0, stdout="", stderr="")

            with patch("shutil.which", return_value="/usr/local/bin/codex"), patch("subprocess.run", side_effect=fake_run) as m_run:
                data, elapsed = live_ocr.recognize_with_astra(
                    [img_path],
                    glossary_pairs={},
                    model="gpt-6.3-astra",
                    service_tier="fast",
                    effort="low",
                )
            cmd = m_run.call_args.args[0]
            self.assertIn("--ignore-user-config", cmd)
            self.assertIn("--service-tier", cmd)
            self.assertEqual(cmd[cmd.index("--service-tier") + 1], "fast")
            self.assertEqual(cmd[cmd.index("-m") + 1], "gpt-6.3-astra")
            self.assertEqual(cmd[cmd.index("--effort") + 1], "low")
            self.assertEqual(data["text"], "Привет мир")
            self.assertGreaterEqual(elapsed, 0.0)

    def test_find_latest_bb_thread_and_send(self):
        threads_json = json.dumps([
            {"id": "thr_old", "updatedAt": "2026-12-25T10:00:00Z", "archivedAt": None},
            {"id": "thr_self", "updatedAt": "2026-12-26T12:00:00Z", "archivedAt": None},
            {"id": "thr_arch", "updatedAt": "2026-12-26T13:00:00Z", "archivedAt": "2026-12-26T13:01:00Z"},
            {"id": "thr_target", "updatedAt": "2026-12-26T11:55:00Z", "archivedAt": None},
        ])
        with patch("shutil.which", return_value="/usr/local/bin/bb"), patch(
            "subprocess.run",
            return_value=MagicMock(returncode=0, stdout=threads_json, stderr=""),
        ):
            tid = live_ocr.find_latest_bb_thread(exclude_thread_id="thr_self")
            self.assertEqual(tid, "thr_target")

        with patch("shutil.which", return_value="/usr/local/bin/bb"), patch(
            "subprocess.run",
            return_value=MagicMock(returncode=0, stdout='{"ok": true}', stderr=""),
        ) as m_send:
            res = live_ocr.send_to_bb_thread("thr_target", Path("/tmp/raw.jpg"), "## Заголовок")
            self.assertTrue(res["sent"])
            cmd = m_send.call_args.args[0]
            self.assertIn("--image", cmd)
            self.assertIn("/tmp/raw.jpg", cmd)
            self.assertIn("--message-file", cmd)


if __name__ == "__main__":
    unittest.main()

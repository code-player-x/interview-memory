"""Unit tests for config-driven Xiaohongshu crawler helpers."""
from datetime import date, datetime, timezone, timedelta
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import xiaohongshu_harvest as xhs


class XiaohongshuConfigTests(unittest.TestCase):
    def test_load_ai_infra_config(self):
        cfg = xhs.load_config("crawler/config/xiaohongshu-ai-infra-inference.json")
        self.assertEqual(cfg["name"], "xiaohongshu-ai-infra-inference")
        self.assertIn("vLLM 面经", cfg["queries"])
        self.assertIn("SGLang 面经", cfg["queries"])
        self.assertEqual(cfg["days"], 90)
        self.assertEqual(len(cfg["include_title_patterns"]), 2)

    def test_title_matching_with_ai_infra_patterns(self):
        cfg = xhs.load_config("crawler/config/xiaohongshu-ai-infra-inference.json")
        inc = xhs.compile_patterns(cfg["include_title_patterns"])
        exc = xhs.compile_patterns(cfg["exclude_title_patterns"])
        self.assertTrue(xhs.title_matches("字节 AI Infra 实习一面面经（问了 vLLM）", inc, exc))
        self.assertTrue(xhs.title_matches("SGLang 推理引擎二面复盘", inc, exc))
        self.assertFalse(xhs.title_matches("vLLM 安装踩坑教程", inc, exc))
        self.assertFalse(xhs.title_matches("大厂前端一面面经分享", inc, exc))

    def test_coarse_and_exact_date_windows(self):
        cst = timezone(timedelta(hours=8))
        recent_ts = int(datetime(2026, 11, 15, 12, 0, tzinfo=cst).timestamp())
        old_ts = int(datetime(2025, 10, 1, 12, 0, tzinfo=cst).timestamp())
        recent_id = f"{recent_ts:08x}" + "0" * 16
        old_id = f"{old_ts:08x}" + "0" * 16

        d_from, d_to = xhs.compute_date_window(days=90, today=date(2026, 12, 21))
        self.assertEqual(d_from, date(2026, 9, 22))
        self.assertEqual(d_to, date(2026, 12, 21))
        self.assertTrue(xhs.coarse_in_window(recent_id, d_from, d_to))
        self.assertFalse(xhs.coarse_in_window(old_id, d_from, d_to))
        self.assertTrue(xhs.exact_date_in_window("2026-11-15", d_from, d_to))
        self.assertFalse(xhs.exact_date_in_window("2026-08-01", d_from, d_to))

    def test_load_custom_config_file(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "custom.json"
            p.write_text(json.dumps({"queries": ["TensorRT-LLM 面经"], "days": 30}), encoding="utf-8")
            cfg = xhs.load_config(str(p))
            self.assertEqual(cfg["queries"], ["TensorRT-LLM 面经"])
            self.assertEqual(cfg["days"], 30)


if __name__ == "__main__":
    unittest.main()

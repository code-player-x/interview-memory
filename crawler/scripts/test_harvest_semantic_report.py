"""Verify report dispatch never starts collection or rewrites candidate files."""
import os
import unittest
from unittest.mock import patch

import harvest


class SemanticReportDispatchTests(unittest.TestCase):
    def test_report_stage_only_dispatches_report_and_passes_limits(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}), \
                patch.object(harvest, "collect") as collect, \
                patch.object(harvest, "process") as process, \
                patch.object(harvest, "semantic_report") as report:
            harvest.main(["--source", "github", "--stage", "report",
                          "--dedup-max-questions", "20", "--dedup-top-k", "5"])
        collect.assert_not_called()
        process.assert_not_called()
        report.assert_called_once_with("github", 20, 5)

    def test_processing_then_reporting_is_opt_in(self):
        actions = []
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}), \
                patch.object(harvest, "collect") as collect, \
                patch.object(harvest, "process", side_effect=lambda s: actions.append(("process", s))), \
                patch.object(harvest, "semantic_report", side_effect=lambda *a: actions.append(("report", a[0]))):
            harvest.main(["--source", "github", "--stage", "process"])
            self.assertEqual(actions, [("process", "github")])
            harvest.main(["--source", "github", "--stage", "process", "--openai-report"])
        collect.assert_not_called()
        self.assertEqual(actions[-2:], [("process", "github"), ("report", "github")])

    def test_invalid_configuration_fails_before_any_work(self):
        for extra, key in [([], ""), (["--dedup-top-k", "0"], "test-key")]:
            with self.subTest(extra=extra), patch.dict(os.environ, {"OPENAI_API_KEY": key}), \
                    patch.object(harvest, "collect") as collect, \
                    patch.object(harvest, "process") as process, \
                    patch.object(harvest, "semantic_report") as report, \
                    self.assertRaises(SystemExit) as error:
                harvest.main(["--source", "github", "--openai-report", *extra])
            self.assertEqual(error.exception.code, 2)
            collect.assert_not_called()
            process.assert_not_called()
            report.assert_not_called()

    def test_report_command_has_no_secret_and_forum_is_skipped(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}), \
                patch.object(harvest.subprocess, "run") as run:
            harvest.semantic_report("github", 20, 5)
            command = run.call_args.args[0]
            self.assertNotIn("test-key", " ".join(command))
            self.assertEqual(command[-4:], ["--max-questions", "20", "--top-k", "5"])
            harvest.semantic_report("onepoint3acres")
            run.assert_called_once()


if __name__ == "__main__":
    unittest.main()

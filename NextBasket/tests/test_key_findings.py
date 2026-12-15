"""Regression tests for the review sheet, using only archived summaries."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from check_key_findings import SHEET, check


class KeyFindingsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = SHEET.read_text(encoding="utf8")

    def test_supplied_sheet(self):
        self.assertIn("Verified", check(self.text))

    def test_mismatch_reports_source_and_position(self):
        for original, wrong in (("0.1416", "0.1417"), ("cost 0.0062", "cost -0.0062"),
                                ("10 of the 11", "11 of the 11"), ("all 6,198", "all 6,199"),
                                ("21:54:51", "21:54:52"), ("97.4 for", "97.3 for")):
            with self.subTest(original=original), self.assertRaisesRegex(ValueError, "Line .*source gives"):
                check(self.text.replace(original, wrong, 1))

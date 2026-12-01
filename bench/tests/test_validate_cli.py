"""`python3 bench/validate.py` as a command: exit status, stdout and stderr."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "bench/validate.py"
VALID = ROOT / "crates/coffee-ten-bench/tests/fixtures/report.jsonl"


def run(*paths):
    return subprocess.run([sys.executable, str(SCRIPT), *map(str, paths)],
                          capture_output=True, text=True, check=False)


class ValidateCliTests(unittest.TestCase):
    def test_no_arguments_print_the_usage_and_exit_2(self):
        out = run()
        self.assertEqual(out.returncode, 2)
        self.assertEqual(out.stdout, "")
        self.assertEqual(out.stderr, "usage: python3 bench/validate.py <current-log.jsonl> [...]\n")

    def test_a_valid_log_prints_its_record_count(self):
        count = len(VALID.read_text().splitlines())
        out = run(VALID)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout, f"{VALID}: {count} valid current-schema records\n")
        self.assertEqual(out.stderr, "")

    def test_unreadable_and_invalid_files_fail_with_the_path_and_no_traceback(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing.jsonl"
            broken = Path(directory) / "broken.jsonl"
            broken.write_text("{broken}\n")
            for path in (missing, broken, Path(directory)):
                with self.subTest(path=path.name):
                    out = run(path)
                    self.assertEqual(out.returncode, 1)
                    self.assertIn(str(path), out.stderr)
                    self.assertNotIn("Traceback", out.stderr)

    def test_files_are_checked_in_order_and_the_first_bad_one_stops(self):
        with tempfile.TemporaryDirectory() as directory:
            broken = Path(directory) / "broken.jsonl"
            broken.write_text("[]\n")
            out = run(VALID, broken, VALID)
            self.assertEqual(out.returncode, 1)
            self.assertEqual(out.stdout.count("valid current-schema records"), 1)
            self.assertTrue(out.stderr.startswith(f"{broken}:1: "), out.stderr)


if __name__ == "__main__":
    unittest.main()

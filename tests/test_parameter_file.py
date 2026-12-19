"""Explicit parameter files must never fall back to the repository example."""
import contextlib
import importlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from runtime import load_parameters


class SerialComm:
    def Get_rank(self):
        return 0

    def allgather(self, value):
        return [value]


class ParameterFileTests(unittest.TestCase):
    def test_explicit_file_and_remaining_arguments(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "case parameters.py"
            path.write_text(
                "Ti = 391\n"
                "def configure(argv):\n"
                "    global received\n"
                "    received = argv\n"
                "def initialize(comm):\n"
                "    pass\n",
                encoding="utf-8",
            )
            with patch.dict(sys.modules), contextlib.redirect_stdout(io.StringIO()):
                module = load_parameters(SerialComm(), [str(path), "--gpu-mode", "cpu"])
                self.assertIs(importlib.import_module("parameters"), module)
                self.assertEqual(Path(module.__file__), path.resolve())
                self.assertEqual(module.Ti, 391)
                self.assertEqual(module.received, ["--gpu-mode", "cpu"])

    def test_missing_argument_and_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "missing.py"
            for args in ([], ["--gpu-mode", "cpu"], [str(path)]):
                with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as result:
                        load_parameters(SerialComm(), args)
                    self.assertEqual(result.exception.code, 2)


if __name__ == "__main__":
    unittest.main()

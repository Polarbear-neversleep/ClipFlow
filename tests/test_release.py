"""Release checks that require only the Python standard library."""
import ast
import re
import subprocess
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ReleaseTests(unittest.TestCase):
    def test_entry(self):
        output = subprocess.check_output(
            [sys.executable, "-I", ROOT / "scripts/run.py", "report"], text=True)
        self.assertIn("26,469 users", output)
        self.assertRegex(output, r"final\s+2\.83964%\s+0\.75849%\s+0\.023522")

    def test_links(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        for path in re.findall(r'\]\(([^)]+)\)|(?:href|src)="([^"]+)"', readme):
            target = path[0] or path[1]
            if target.startswith("#"):
                self.assertIn('id="' + target[1:] + '"', readme)
            elif not target.startswith("https://"):
                self.assertTrue((ROOT / target).exists(), target)
        for file in (ROOT / "assets").glob("*.svg"):
            self.assertTrue(ET.parse(file).getroot().tag.endswith("svg"))

    def test_import_paths(self):
        for root in ("clipflow", "experiments", "tests"):
            for file in (ROOT / root).rglob("*.py"):
                for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
                    modules = []
                    if isinstance(node, ast.ImportFrom):
                        modules = [node.module or ""]
                    if isinstance(node, ast.Import):
                        modules = [item.name for item in node.names]
                    for name in modules:
                        if name.startswith(("clipflow.", "experiments.")):
                            path = ROOT.joinpath(*name.split("."))
                            self.assertTrue(path.with_suffix(".py").exists() or
                                            (path / "__init__.py").exists(), name)

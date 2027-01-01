"""The README, chart and notebook must show what the code really produces."""

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from simulator.chart import CHART, readme_chart

ROOT = Path(__file__).parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
EXAMPLES = re.findall(r"```python\n(.*?)```\n\n```text\n(.*?)```", README, re.DOTALL)


def output(code: str) -> str:
    """What the code prints in a fresh Python."""
    return subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def test_every_readme_example_is_checked() -> None:
    assert len(EXAMPLES) == README.count("```python") == 2


@pytest.mark.parametrize("code, shown", EXAMPLES)
def test_readme_example(code: str, shown: str) -> None:
    assert output(code) == shown


def test_chart_is_current() -> None:
    assert CHART.read_text(encoding="utf-8") == readme_chart()


def test_notebook_output_is_current() -> None:
    notebook = json.loads((ROOT / "examples" / "quickstart.ipynb").read_text(encoding="utf-8"))
    cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    shown = "".join("".join(out["text"]) for cell in cells for out in cell["outputs"])
    assert output("\n".join("".join(cell["source"]) for cell in cells)) == shown


def test_readme_links_to_files_that_exist() -> None:
    """The links are full addresses, because PyPI also shows the README and cannot follow relative ones."""
    site = r"https://(?:github|raw\.githubusercontent)\.com/pathik1511/ghost-ads/(?:blob/)?main/"
    assert all(link.startswith("https://") for link in re.findall(r"\]\(([^)]+)\)", README))
    files = re.findall(rf"\]\({site}([^)]+)\)", README)
    assert len(files) == 4 and all((ROOT / file).is_file() for file in files)

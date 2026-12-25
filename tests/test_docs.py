import re
import runpy
from importlib.metadata import version
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]


@pytest.mark.parametrize("page", ["README.md", "docs/quickstart.md"])
def test_the_code_on_the_page_runs(page, tmp_path, monkeypatch):
    text = (ROOT / page).read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", text, flags=re.DOTALL)
    assert blocks
    script = tmp_path / "page.py"
    script.write_text("\n".join(blocks), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    runpy.run_path(str(script))


@pytest.mark.parametrize("page", ["README.md", "docs/index.md", "CITATION.cff"])
def test_the_citation_names_this_version(page):
    text = (ROOT / page).read_text(encoding="utf-8")
    stated = re.findall(r"^\s*version\s*[=:]\s*\{?([\d.]+)", text, flags=re.MULTILINE)
    assert stated == [version("radiantarray")]

"""What the package indexes read must say the same thing everywhere."""

import json
from pathlib import Path

import num2sql

ROOT = Path(__file__).parents[1]


def test_one_version_everywhere():
    s = json.loads((ROOT / "server.json").read_text(encoding="utf-8"))
    assert {s["version"], *(p["version"] for p in s["packages"])} == {num2sql.__version__}
    assert f"## {num2sql.__version__}" in (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")


def test_the_registry_can_check_the_owner():
    s = json.loads((ROOT / "server.json").read_text(encoding="utf-8"))
    assert f"<!-- mcp-name: {s['name']} -->" in (ROOT / "README.md").read_text(encoding="utf-8")
    assert len(s["description"]) <= 100

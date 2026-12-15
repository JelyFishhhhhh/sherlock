import importlib.util
import sys
from pathlib import Path

import pytest

pytest.importorskip("defusedxml")  # Only the CI workflow installs it.

SCRIPT = Path(__file__).parent.parent / "devel" / "compare_site_validation.py"


def _load(monkeypatch):
    spec = importlib.util.spec_from_file_location("compare_site_validation", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def _xml(path: Path, cases: str) -> Path:
    path.write_text(f"<testsuites><testsuite>{cases}</testsuite></testsuites>")
    return path


def test_skipped_checks_count_toward_coverage(tmp_path, monkeypatch, capsys):
    compare = _load(monkeypatch)
    sites = [f"S{i}" for i in range(10)]
    base = _xml(tmp_path / "base.xml", "".join(f'<testcase name="test_false_pos[{s}]"/>' for s in sites))
    # Head skips most checks as inconclusive; that is not a crashed run.
    head = _xml(tmp_path / "head.xml", "".join(
        f'<testcase name="test_false_pos[{s}]"><skipped/></testcase>' for s in sites[:8]
    ) + "".join(f'<testcase name="test_false_pos[{s}]"/>' for s in sites[8:]))
    monkeypatch.setattr(sys, "argv", ["compare", str(base), str(head)])
    assert compare.main() == 0
    assert "regression" not in capsys.readouterr().out

    truncated = _xml(tmp_path / "crashed.xml", '<testcase name="test_false_pos[S0]"/>')
    monkeypatch.setattr(sys, "argv", ["compare", str(base), str(truncated)])
    assert compare.main() == 2

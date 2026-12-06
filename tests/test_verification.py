"""The verification benchmarks (fea.verification, ``python -m fea verify``)."""

import json

import pytest

from fea.cli import main
from fea.verification import Check, format_table, markdown_table, run_all


@pytest.fixture(scope="module")
def checks():
    return run_all()


def test_every_benchmark_passes(checks):
    assert len(checks) >= 10
    failed = [f"{c.case}: {c.quantity} {c.computed:.6g} vs {c.expected:.6g}" for c in checks if not c.passed]
    assert not failed, failed
    exact = [c for c in checks if c.tolerance < 1e-3]
    assert len(exact) >= 6 and all(c.error_percent < 1e-6 for c in exact)


def test_tables(checks):
    text = format_table(checks)
    assert f"{len(checks)} of {len(checks)} checks passed" in text and "FAIL" not in text
    md = markdown_table(checks)
    assert md.count("\n") == len(checks) + 1 and "Heywood" in md


def test_check_errors():
    c = Check("c", "q", "mm", 2.0, 2.1, 1.0, "ref")
    assert c.error_percent == pytest.approx(5.0) and not c.passed
    assert Check("c", "q", "N", 0.0, 0.0, 1.0, "").passed
    d = c.as_dict()
    assert d["passed"] is False and d["error_percent"] == pytest.approx(5.0)


def test_cli_verify_json(capsys):
    assert main(["verify", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data and all(c["passed"] for c in data)

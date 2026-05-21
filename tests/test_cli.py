import json

from click.testing import CliRunner

from segment_finder.cli import cli

FIX = "tests/fixtures/sample_users.csv"


def test_backends_command():
    res = CliRunner().invoke(cli, ["backends"])
    assert res.exit_code == 0
    assert "claude" in res.output and "gemini" in res.output and "gpt" in res.output


def test_find_rule_based_only():
    res = CliRunner().invoke(cli, ["find", FIX, "-k", "2", "--no-llm"])
    assert res.exit_code == 0
    assert "Segment 1" in res.output


def test_find_json_output():
    res = CliRunner().invoke(cli, ["find", FIX, "-k", "2", "--no-llm", "--json-output"])
    assert res.exit_code == 0
    payload = json.loads(res.output)
    assert payload["n_segments"] == 2
    assert payload["total_records"] == 24
    assert "segments" in payload


def test_find_writes_output_file(tmp_path):
    out = tmp_path / "segments.json"
    res = CliRunner().invoke(cli, ["find", FIX, "-k", "2", "--no-llm", "-o", str(out)])
    assert res.exit_code == 0
    data = json.loads(out.read_text())
    assert data["n_segments"] == 2


def test_find_missing_file_errors():
    res = CliRunner().invoke(cli, ["find", "nope.csv", "--no-llm"])
    assert res.exit_code != 0

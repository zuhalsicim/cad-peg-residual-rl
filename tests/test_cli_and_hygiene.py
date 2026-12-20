"""End-to-end CLI benchmark smoke tests and repository prose hygiene checks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cad_peg_residual_rl.cli import main

REPO_ROOT = Path(__file__).resolve().parents[1]

BANNED_BUZZWORDS = (
    "cutting-edge",
    "revolutionary",
    "leverage",
    "utilize",
    "delve",
    "unlock",
    "world-class",
    "thrilled",
    "passionate",
)


def test_cli_json_smoke_four_controllers(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["--trials", "60", "--iterations", "14", "--seed", "42", "--json"])
    assert rc == 0
    captured = capsys.readouterr().out
    payload = json.loads(captured)
    assert payload["eval_trials"] == 60
    assert payload["elapsed_seconds"] < 25.0

    by_name = {c["controller"]: c for c in payload["controllers"]}
    assert set(by_name) == {
        "scripted_code_as_policy",
        "pure_rl_unshielded",
        "residual_rl_unshielded",
        "residual_rl_shielded",
    }
    assert by_name["residual_rl_shielded"]["force_violation_episodes"] == 0
    assert (
        by_name["residual_rl_shielded"]["insertion_success_count"]
        > by_name["scripted_code_as_policy"]["insertion_success_count"]
    )


def test_cli_markdown_output_contains_no_em_dash_or_exclamation(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = main(["--trials", "40", "--iterations", "8", "--seed", "42"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "residual_rl_shielded" in out
    assert "\u2014" not in out
    assert "!" not in out


def test_readme_and_sources_contain_zero_em_dashes() -> None:
    paths = [
        REPO_ROOT / "README.md",
        *sorted((REPO_ROOT / "src").rglob("*.py")),
        *sorted((REPO_ROOT / "tests").rglob("*.py")),
        *sorted((REPO_ROOT / "lean").rglob("*.lean")),
    ]
    for path in paths:
        if path.name == "test_cli_and_hygiene.py":
            continue
        text = path.read_text(encoding="utf-8")
        assert "\u2014" not in text, f"Found em-dash in {path.relative_to(REPO_ROOT)}"


def test_readme_contains_zero_exclamation_marks_and_zero_buzzwords() -> None:
    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "!" not in readme_text
    lower = readme_text.lower()
    for word in BANNED_BUZZWORDS:
        assert word not in lower, f"Found banned buzzword {word!r} in README.md"


def test_all_tracked_files_use_lf_line_endings() -> None:
    paths = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "pyproject.toml",
        REPO_ROOT / ".gitattributes",
        REPO_ROOT / ".editorconfig",
        *sorted((REPO_ROOT / "src").rglob("*.py")),
        *sorted((REPO_ROOT / "tests").rglob("*.py")),
        *sorted((REPO_ROOT / "lean" / "CadPegSafety").glob("*.lean")),
    ]
    for path in paths:
        raw = path.read_bytes()
        assert b"\r\n" not in raw, f"Found CRLF line ending in {path.relative_to(REPO_ROOT)}"

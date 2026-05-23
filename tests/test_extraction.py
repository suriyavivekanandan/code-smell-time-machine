"""
test_extraction.py
==================
Basic tests for the mining and feature pipeline.
Run with: pytest tests/
"""

import pytest
from src.extraction.mine_repo import is_bug_fix_commit
from src.features.file_features import build_file_features


# ── Tests for bug-fix detection ────────────────────────────────────────

def test_bug_fix_keywords_detected():
    keywords = ["fix", "bug", "error"]
    assert is_bug_fix_commit("fix: null pointer in auth", keywords) is True
    assert is_bug_fix_commit("bug: crash on login", keywords) is True
    assert is_bug_fix_commit("feat: add dark mode", keywords) is False
    assert is_bug_fix_commit("docs: update README", keywords) is False


def test_bug_fix_case_insensitive():
    keywords = ["fix"]
    assert is_bug_fix_commit("FIX: critical issue", keywords) is True
    assert is_bug_fix_commit("Fixed the login bug", keywords) is True


# ── Tests for feature building ─────────────────────────────────────────

SAMPLE_COMMITS = [
    {
        "hash": "abc123",
        "message": "fix: null pointer in login.py",
        "author": "Alice",
        "date": "2023-01-01T10:00:00",
        "is_bug_fix": True,
        "files": [
            {"path": "src/login.py", "added_lines": 5, "deleted_lines": 2,
             "complexity": 10, "nloc": 80},
        ]
    },
    {
        "hash": "def456",
        "message": "feat: add user profile",
        "author": "Bob",
        "date": "2023-01-02T10:00:00",
        "is_bug_fix": False,
        "files": [
            {"path": "src/login.py", "added_lines": 3, "deleted_lines": 0,
             "complexity": 12, "nloc": 85},
            {"path": "src/profile.py", "added_lines": 40, "deleted_lines": 0,
             "complexity": 5, "nloc": 40},
        ]
    },
]


def test_feature_building_basic():
    df = build_file_features(SAMPLE_COMMITS)
    assert len(df) == 2  # Two unique files
    assert "file_path" in df.columns
    assert "is_buggy" in df.columns
    assert "commit_count" in df.columns


def test_login_py_is_buggy():
    df = build_file_features(SAMPLE_COMMITS)
    login_row = df[df["file_path"] == "src/login.py"].iloc[0]
    assert login_row["is_buggy"] == 1
    assert login_row["commit_count"] == 2
    assert login_row["unique_authors"] == 2


def test_profile_py_is_clean():
    df = build_file_features(SAMPLE_COMMITS)
    profile_row = df[df["file_path"] == "src/profile.py"].iloc[0]
    assert profile_row["is_buggy"] == 0
    assert profile_row["commit_count"] == 1

"""Git-boundary mode (#74): git vs filesystem-walk fallback is recorded
in index metadata, returned in the index result, and shown by stats
and doctor.  Legacy DBs report "unknown"; fallback is a legitimate
index, never incomplete."""

import json
import shutil
import sqlite3
import subprocess
from contextlib import closing

import pytest

from litecodegraph import cli, core


def _project(tmp_path):
    root = tmp_path / "demo"
    root.mkdir()
    (root / "demo.py").write_text("def a(): pass\ndef b(): a()\n")
    return root, tmp_path / "demo.db"


def _init_git(root):
    if shutil.which("git") is None:
        pytest.skip("Git is not installed")
    subprocess.run(["git", "init", "-q", str(root)], check=True,
                   stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def _meta(db, key):
    with closing(sqlite3.connect(db)) as conn:
        row = conn.execute(
            "SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return row[0] if row else None


def _stats(db):
    conn = core.connect_readonly(str(db))
    try:
        return (json.loads(core.query_stats(conn, as_json=True)),
                core.query_stats(conn))
    finally:
        conn.close()


def test_git_repo_records_git_boundary(tmp_path):
    root, db = _project(tmp_path)
    _init_git(root)
    result = core.index_project(str(root), str(db), force=True)
    assert result["git_boundary"] == "git"
    assert _meta(db, "git_boundary") == "git"
    stats, text = _stats(db)
    assert stats["git_boundary"] == "git"
    assert "Git boundary: git" in text
    report = core.diagnose_index(str(db))
    assert report["git_boundary"] == "git"
    assert report["status"] == "ok"


def test_fallback_records_fallback_and_stays_healthy(tmp_path, monkeypatch):
    root, db = _project(tmp_path)

    def git_missing(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(core.subprocess, "run", git_missing)
    result = core.index_project(str(root), str(db), force=True)
    assert result["git_boundary"] == "fallback"
    assert _meta(db, "git_boundary") == "fallback"
    stats, text = _stats(db)
    assert stats["git_boundary"] == "fallback"
    assert "Git boundary: fallback" in text
    # A legitimate non-git index is complete and healthy.
    assert stats["complete"] is True
    report = core.diagnose_index(str(db))
    assert report["git_boundary"] == "fallback"
    assert report["status"] == "ok" and report["error"] is None


def test_doctor_text_notes_fallback(tmp_path, monkeypatch, capsys):
    root, db = _project(tmp_path)
    def git_missing(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(core.subprocess, "run", git_missing)
    core.index_project(str(root), str(db), force=True)
    monkeypatch.setattr("sys.argv",
                        ["codegraph", "doctor", "--db", str(db)])
    cli.main()  # exit 0: fallback must not fail doctor
    assert "Git boundary: fallback" in capsys.readouterr().out


@pytest.mark.parametrize("mode", ["git", "fallback"])
def test_incremental_equals_force(tmp_path, monkeypatch, mode):
    root, db = _project(tmp_path)
    if mode == "git":
        _init_git(root)
    else:
        def git_missing(*args, **kwargs):
            raise FileNotFoundError("git")

        monkeypatch.setattr(core.subprocess, "run", git_missing)
    forced = core.index_project(str(root), str(db), force=True)
    incremental = core.index_project(str(root), str(db))
    assert forced["git_boundary"] == mode
    assert incremental["git_boundary"] == mode
    assert _meta(db, "git_boundary") == mode
    # No no-op shortcut: a deleted key is rewritten incrementally.
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("DELETE FROM meta WHERE key = 'git_boundary'")
        conn.commit()
    again = core.index_project(str(root), str(db))
    assert again["git_boundary"] == mode
    assert _meta(db, "git_boundary") == mode


@pytest.mark.parametrize("stored", [None, "banana", ""])
def test_legacy_or_invalid_boundary_reports_unknown(tmp_path, stored):
    root, db = _project(tmp_path)
    _init_git(root)
    core.index_project(str(root), str(db), force=True)
    with closing(sqlite3.connect(db)) as conn:
        if stored is None:
            conn.execute("DELETE FROM meta WHERE key = 'git_boundary'")
        else:
            conn.execute(
                "UPDATE meta SET value = ? WHERE key = 'git_boundary'",
                (stored,))
        conn.commit()
    stats, text = _stats(db)
    assert stats["git_boundary"] == "unknown"
    assert "Git boundary: unknown" in text
    report = core.diagnose_index(str(db))
    assert report["git_boundary"] == "unknown"
    # Unknown provenance alone never makes a healthy index unreadable.
    assert report["status"] == "ok"


def test_empty_git_repo_is_git_mode(tmp_path):
    root = tmp_path / "empty"
    root.mkdir()
    _init_git(root)
    db = tmp_path / "empty.db"
    result = core.index_project(str(root), str(db), force=True)
    assert result["git_boundary"] == "git"
    assert _meta(db, "git_boundary") == "git"


def test_mode_flip_updates_flag_incrementally(tmp_path, monkeypatch):
    root, db = _project(tmp_path)
    (root / ".gitignore").write_text("ignored.py\n")
    (root / "ignored.py").write_text("def ignored(): pass\n")

    def git_missing(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(core.subprocess, "run", git_missing)
    assert core.index_project(
        str(root), str(db), force=True)["git_boundary"] == "fallback"
    monkeypatch.undo()
    _init_git(root)
    flipped = core.index_project(str(root), str(db))
    assert flipped["git_boundary"] == "git"
    assert _meta(db, "git_boundary") == "git"
    conn = core.connect_readonly(str(db))
    try:
        names = {r[0] for r in conn.execute(
            "SELECT name FROM symbols WHERE kind = 'function'")}
    finally:
        conn.close()
    assert "ignored" not in names

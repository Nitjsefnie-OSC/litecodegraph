"""No-op index short-circuit: a reindex where every file
hash-verifies unchanged and the stored markers are exactly
current publishes metadata only — no staging, resolution, edge
revalidation, FTS rebuild, or generation recomputation — and
returns the stored generation so cursors stay valid.  Anything
less exact falls through to the full path, which repairs and
re-stamps the DB.  mtime/size are never trusted without the
content hash, in either direction.  "Exactly current" covers
the markers and gate checks, not forgery-proofing: the stored
generation/meta are trusted as stored (the generation is
shape-checked only, never recomputed on this path), and
--force is the repair for a crafted/corrupt DB.
"""

import json
import os
import shutil
import sqlite3
import subprocess
from contextlib import closing

import pytest

from litecodegraph import core
from litecodegraph.core import connect_readonly, index_project, query_show


def _project(tmp_path, files=None):
    root = tmp_path / "proj"
    root.mkdir()
    for name, text in (files or {
            "a.py": "def a():\n    return 1\n",
            "b.py": "from a import a\nfrom missing import gone\n\n"
                    "def b():\n    return a() + gone()\n",
    }).items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root, tmp_path / "index.db"


def _meta(db, key):
    with closing(sqlite3.connect(db)) as conn:
        row = conn.execute(
            "SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return row[0] if row else None


def _sql(db, statement, params=()):
    with closing(sqlite3.connect(db)) as conn:
        conn.execute(statement, params)
        conn.commit()


def _query(db, statement, params=()):
    with closing(sqlite3.connect(db)) as conn:
        return conn.execute(statement, params).fetchall()


def _forbid_recompute(monkeypatch):
    """A no-op run must not recompute the generation or revalidate
    stored edges; make either one fail loudly."""
    def forbidden(*args, **kwargs):
        raise AssertionError("no-op index recomputed the graph")

    monkeypatch.setattr(core, "_graph_generation", forbidden)
    monkeypatch.setattr(core, "_revalidate_stored_edges", forbidden)


def _spy_generation(monkeypatch):
    """Record _graph_generation calls: proof a run took the full
    path even when its result counters look like a no-op."""
    calls = []
    original = core._graph_generation

    def spy(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(core, "_graph_generation", spy)
    return calls


def test_second_index_is_noop_with_same_result_shape(
        tmp_path, monkeypatch):
    lines = ["def hub():", "    return 1", ""]
    for i in range(12):
        lines += [f"def caller_{i:02d}():", "    return hub()", ""]
    root, db = _project(tmp_path, {
        "mod.py": "\n".join(lines),
        "app.py": "from missing import gone\n\n"
                  "def main():\n    return gone()\n",
    })
    first = index_project(str(root), str(db))
    assert first["indexed"] == 2 and first["unresolved"] >= 1
    # A cursor minted against this generation...
    conn = connect_readonly(str(db))
    try:
        env = json.loads(query_show(conn, "hub", as_json=True, limit=5))
    finally:
        conn.close()
    cursor = env["next_cursor"]
    assert cursor and env["index"]["generation"] == first["generation"]
    # ...and a stale indexed_at the no-op publish must refresh.
    _sql(db, "UPDATE meta SET value = '2000-01-01T00:00:00Z' "
             "WHERE key = 'indexed_at'")

    traced = []
    real_connect = core.connect

    def tracing_connect(db_path):
        conn = real_connect(db_path)
        conn.set_trace_callback(traced.append)
        return conn

    monkeypatch.setattr(core, "connect", tracing_connect)
    _forbid_recompute(monkeypatch)
    second = index_project(str(root), str(db))

    assert list(second) == list(first)  # exact same keys, same order
    assert second["indexed"] == second["symbols"] == second["edges"] == 0
    assert second["skipped"] == 2
    assert second["skipped_outside_root"] == []
    assert second["unresolved"] == first["unresolved"]
    for counter in ("edges_demoted", "unresolved_promoted",
                    "reexports_followed", "wildcard_edges_resolved",
                    "go_edges_resolved", "rust_edges_dropped",
                    "js_imports_resolved", "js_members_demoted",
                    "invalidated"):
        assert second[counter] == 0, counter
    assert second["failed"] == [] and second["complete"] is True
    assert second["git_boundary"] == first["git_boundary"]
    assert second["db"] == first["db"]
    assert second["project_root"] == first["project_root"]
    assert second["generation"] == first["generation"]
    assert second["indexed_at"] != "2000-01-01T00:00:00Z"
    assert _meta(db, "indexed_at") == second["indexed_at"]
    assert _meta(db, "index_generation") == first["generation"]
    # No FTS rebuild (or any graph-table write) was traced.
    writes = [s for s in traced
              if s.lstrip().upper().startswith(("DELETE", "INSERT",
                                                 "UPDATE"))]
    assert not [s for s in writes if "symbols_fts" in s], writes
    assert not [s for s in writes
                if any(t in s for t in ("INTO symbols ", "FROM symbols ",
                                        "INTO edges", "FROM edges",
                                        "unresolved_edges"))], writes
    # The pre-noop cursor still pages against the same generation.
    conn = connect_readonly(str(db))
    try:
        page2 = json.loads(query_show(
            conn, "hub", as_json=True, limit=5, cursor=cursor))
    finally:
        conn.close()
    assert page2["ok"], page2


def test_touch_is_noop_and_refreshes_stored_mtime(
        tmp_path, monkeypatch):
    root, db = _project(tmp_path)
    first = index_project(str(root), str(db))
    target = root / "a.py"
    st = target.stat()
    os.utime(target, (st.st_atime + 3600, st.st_mtime + 3600))
    _forbid_recompute(monkeypatch)
    second = index_project(str(root), str(db))
    assert second["indexed"] == 0
    assert second["generation"] == first["generation"]
    (mtime, size), = _query(
        db, "SELECT mtime, size FROM files WHERE path = 'a.py'")
    assert mtime == pytest.approx(st.st_mtime + 3600)
    assert size == st.st_size


def test_legacy_null_mtime_and_wrong_size_repaired_by_noop(
        tmp_path, monkeypatch):
    root, db = _project(tmp_path)
    first = index_project(str(root), str(db))
    # A legacy row with no mtime used to crash classification
    # (abs(mtime - None)); hash verification must carry it.
    _sql(db, "UPDATE files SET mtime = NULL, size = 999999 "
             "WHERE path = 'a.py'")
    _forbid_recompute(monkeypatch)
    second = index_project(str(root), str(db))
    assert second["indexed"] == 0
    assert second["generation"] == first["generation"]
    (mtime, size), = _query(
        db, "SELECT mtime, size FROM files WHERE path = 'a.py'")
    st = (root / "a.py").stat()
    assert mtime == pytest.approx(st.st_mtime)
    assert size == st.st_size


def test_same_mtime_same_size_edit_is_not_noop(tmp_path, monkeypatch):
    root, db = _project(tmp_path, {
        "a.py": "def a():\n    return 1\n"})
    first = index_project(str(root), str(db))
    target = root / "a.py"
    st = target.stat()
    target.write_text("def a():\n    return 2\n")  # same size
    os.utime(target, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert target.stat().st_size == st.st_size
    calls = _spy_generation(monkeypatch)
    second = index_project(str(root), str(db))
    # mtime + size match the stored row; only the hash catches it.
    assert second["indexed"] == 1
    assert second["generation"] != first["generation"]
    assert calls


def test_deleted_and_new_files_take_full_path(tmp_path, monkeypatch):
    root, db = _project(tmp_path)
    first = index_project(str(root), str(db))
    (root / "b.py").unlink()
    calls = _spy_generation(monkeypatch)
    deleted = index_project(str(root), str(db))
    assert deleted["indexed"] == 0  # nothing to reindex...
    assert calls  # ...but not a no-op: the graph was republished
    assert deleted["generation"] != first["generation"]
    assert _query(db, "SELECT path FROM files") == [("a.py",)]
    assert not _query(
        db, "SELECT id FROM symbols WHERE file = 'b.py'")

    (root / "c.py").write_text("def c():\n    return 3\n")
    added = index_project(str(root), str(db))
    assert added["indexed"] == 1
    assert added["generation"] != deleted["generation"]


def test_config_change_rebuilds(tmp_path):
    root, db = _project(tmp_path)
    first = index_project(str(root), str(db), import_map={})
    fingerprint = _meta(db, "config_fingerprint")
    second = index_project(
        str(root), str(db), import_map={"pkg": "src/pkg"})
    assert second["indexed"] == 2  # full rebuild, not a no-op
    assert _meta(db, "config_fingerprint") != fingerprint
    # Same graph content, so the generation itself is unchanged.
    assert second["generation"] == first["generation"]


def test_force_is_never_noop(tmp_path, monkeypatch):
    root, db = _project(tmp_path)
    index_project(str(root), str(db))
    calls = _spy_generation(monkeypatch)
    forced = index_project(str(root), str(db), force=True)
    assert forced["indexed"] == 2
    assert calls


def test_git_boundary_flip_is_noop_but_meta_flips(
        tmp_path, monkeypatch):
    if shutil.which("git") is None:
        pytest.skip("Git is not installed")
    root, db = _project(tmp_path)
    subprocess.run(["git", "init", "-q", str(root)], check=True,
                   stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    first = index_project(str(root), str(db))
    assert first["git_boundary"] == "git"
    # Removing .git flips the boundary without touching any file:
    # provenance, not graph content, so still a no-op.
    shutil.rmtree(root / ".git")
    _forbid_recompute(monkeypatch)
    second = index_project(str(root), str(db))
    assert second["indexed"] == 0
    assert second["git_boundary"] == "fallback"
    assert _meta(db, "git_boundary") == "fallback"
    assert second["generation"] == first["generation"]
    # A deleted git_boundary key is rewritten by the no-op publish.
    _sql(db, "DELETE FROM meta WHERE key = 'git_boundary'")
    third = index_project(str(root), str(db))
    assert third["git_boundary"] == "fallback"
    assert _meta(db, "git_boundary") == "fallback"
    assert third["generation"] == first["generation"]


@pytest.mark.parametrize("key", [
    "index_generation", "index_complete", "index_failed",
    "config_fingerprint", "project_root",
])
def test_legacy_missing_marker_repaired_by_full_path(
        tmp_path, monkeypatch, key):
    root, db = _project(tmp_path)
    first = index_project(str(root), str(db))
    _sql(db, "DELETE FROM meta WHERE key = ?", (key,))
    calls = _spy_generation(monkeypatch)
    second = index_project(str(root), str(db))
    assert calls, f"missing {key} must not short-circuit"
    assert second["complete"] is True and second["failed"] == []
    assert second["generation"] == first["generation"]
    assert _meta(db, "index_generation") == first["generation"]
    assert _meta(db, "index_complete") == "1"
    assert _meta(db, "index_failed") == "[]"
    assert _meta(db, "config_fingerprint")
    assert _meta(db, "project_root") == str(root.resolve())


def test_legacy_deps_backfilled_by_noop(tmp_path, monkeypatch):
    root, db = _project(tmp_path)
    first = index_project(str(root), str(db))
    assert _meta(db, "deps:b.py") is not None
    _sql(db, "DELETE FROM meta WHERE key = 'deps:b.py'")
    _forbid_recompute(monkeypatch)
    second = index_project(str(root), str(db))
    assert second["indexed"] == 0
    assert second["generation"] == first["generation"]
    deps = json.loads(_meta(db, "deps:b.py"))
    assert "a.py" in deps


def test_fts_desync_repaired_by_full_path(tmp_path, monkeypatch):
    root, db = _project(tmp_path)
    first = index_project(str(root), str(db))
    _sql(db, "DELETE FROM symbols_fts WHERE rowid = "
             "(SELECT MIN(rowid) FROM symbols_fts)")
    calls = _spy_generation(monkeypatch)
    second = index_project(str(root), str(db))
    assert calls
    assert second["generation"] == first["generation"]
    (fts,), = _query(db, "SELECT COUNT(*) FROM symbols_fts")
    (symbols,), = _query(db, "SELECT COUNT(*) FROM symbols")
    assert fts == symbols > 0


@pytest.mark.parametrize("column", ["name", "file", "kind"])
def test_fts_same_count_corruption_repaired_by_full_path(
        tmp_path, monkeypatch, column):
    # Same FTS row count, wrong content: a count-only gate would
    # no-op and leave search serving the corrupt row.  The gate
    # must compare rowid + name/file/kind against symbols.
    root, db = _project(tmp_path)
    first = index_project(str(root), str(db))
    row = ("SELECT name, file, kind FROM symbols_fts WHERE rowid = "
           "(SELECT rowid FROM symbols WHERE id = 'a.py::a')")
    original = _query(db, row)
    assert original and original[0][0] == "a"
    _sql(db, f"UPDATE symbols_fts SET {column} = 'corrupt' "
             "WHERE rowid = (SELECT rowid FROM symbols "
             "WHERE id = 'a.py::a')")
    (fts,), = _query(db, "SELECT COUNT(*) FROM symbols_fts")
    (symbols,), = _query(db, "SELECT COUNT(*) FROM symbols")
    assert fts == symbols > 0  # corruption kept the count equal
    calls = _spy_generation(monkeypatch)
    second = index_project(str(root), str(db))
    assert calls
    assert second["generation"] == first["generation"]
    assert _query(db, row) == original


def test_incomplete_index_becoming_complete_takes_full_path(
        tmp_path, monkeypatch):
    root, db = _project(tmp_path)
    first = index_project(str(root), str(db))
    target = root / "a.py"
    target.chmod(0)
    try:
        readable_anyway = os.access(target, os.R_OK)
        if not readable_anyway:
            incomplete = index_project(str(root), str(db))
            assert incomplete["complete"] is False
            assert incomplete["failed"] == ["a.py"]
    finally:
        target.chmod(0o644)
    if readable_anyway:
        # Running as root: chmod cannot make the file unreadable,
        # so persist the same incomplete state a failed read would.
        _sql(db, "UPDATE meta SET value = '0' "
                 "WHERE key = 'index_complete'")
        _sql(db, "UPDATE meta SET value = '[\"a.py\"]' "
                 "WHERE key = 'index_failed'")
    assert _meta(db, "index_complete") == "0"
    # Readable again and hash-equal, but the stored index is
    # incomplete: the gate must fall through and re-stamp it.
    calls = _spy_generation(monkeypatch)
    healed = index_project(str(root), str(db))
    assert calls
    assert healed["complete"] is True and healed["failed"] == []
    assert healed["generation"] == first["generation"]
    assert _meta(db, "index_complete") == "1"
    assert _meta(db, "index_failed") == "[]"


def test_outside_symlink_skipped_then_indexed_file_replaced(
        tmp_path, monkeypatch):
    root, db = _project(tmp_path, {
        "a.py": "def a():\n    return 1\n"})
    outside = tmp_path / "outside.py"
    outside.write_text("def secret():\n    return 0\n")
    try:
        (root / "link.py").symlink_to(outside)
    except OSError:
        pytest.skip("symlinks not supported here")
    first = index_project(str(root), str(db))
    assert first["skipped_outside_root"] == ["link.py"]
    _forbid_recompute(monkeypatch)
    second = index_project(str(root), str(db))
    assert second["indexed"] == 0
    assert second["skipped"] == 2  # a.py + the outside link
    assert second["skipped_outside_root"] == ["link.py"]
    assert second["generation"] == first["generation"]
    monkeypatch.undo()
    # Replacing an indexed file with an outside symlink deletes
    # it from the graph: full path, symbol pruned.
    (root / "a.py").unlink()
    (root / "a.py").symlink_to(outside)
    calls = _spy_generation(monkeypatch)
    third = index_project(str(root), str(db))
    assert calls
    assert sorted(third["skipped_outside_root"]) == ["a.py", "link.py"]
    assert third["generation"] != first["generation"]
    assert not _query(db, "SELECT id FROM symbols")


def test_stored_rows_needing_revalidation_take_full_path(
        tmp_path, monkeypatch):
    # A crafted/legacy DB can hold a promotable unresolved row
    # whose target exists (or a dangling edge) even when every
    # file is unchanged: revalidation would not be identity, so
    # the gate must fall through and let it run.
    root, db = _project(tmp_path)
    index_project(str(root), str(db))
    _sql(db, "INSERT INTO unresolved_edges (from_id, raw_target, "
             "kind, reason, owner_file, promotable) VALUES "
             "('b.py::b', 'a.py::a', 'extends', 'missing_symbol', "
             "'b.py', 1)")
    calls = _spy_generation(monkeypatch)
    promoted = index_project(str(root), str(db))
    assert calls
    assert promoted["unresolved_promoted"] == 1
    assert ("b.py::b", "a.py::a", "extends", "b.py") in _query(
        db, "SELECT from_id, to_id, kind, owner_file FROM edges")

    _sql(db, "INSERT INTO edges (from_id, to_id, kind, owner_file) "
             "VALUES ('b.py::b', 'a.py::nope', 'calls', 'b.py')")
    demoted = index_project(str(root), str(db))
    assert demoted["edges_demoted"] == 1
    assert not _query(
        db, "SELECT 1 FROM edges WHERE to_id = 'a.py::nope'")


def test_promotable_two_revalidation_identity(
        tmp_path, monkeypatch):
    # Revalidation promotes on Python truthiness (`not
    # promotable`), so promotable=2 promotes there; a gate
    # checking promotable = 1 would wrongly no-op past it.
    root, db = _project(tmp_path)
    index_project(str(root), str(db))
    _sql(db, "INSERT INTO unresolved_edges (from_id, raw_target, "
             "kind, reason, owner_file, promotable) VALUES "
             "('b.py::b', 'a.py::a', 'extends', 'missing_symbol', "
             "'b.py', 2)")
    calls = _spy_generation(monkeypatch)
    promoted = index_project(str(root), str(db))
    assert calls
    assert promoted["unresolved_promoted"] == 1
    assert ("b.py::b", "a.py::a", "extends", "b.py") in _query(
        db, "SELECT from_id, to_id, kind, owner_file FROM edges")


def test_no_colon_raw_target_revalidation_identity(
        tmp_path, monkeypatch):
    # Revalidation compares the target's file with
    # raw_target.partition("::")[0] — the whole string when there
    # is no "::".  A substr(..., instr(...) - 1) gate yields ''
    # instead and would wrongly no-op past this crafted row,
    # whose target symbol ID is exactly its file path.
    root, db = _project(tmp_path)
    index_project(str(root), str(db))
    _sql(db, "INSERT INTO symbols (id, name, kind, file, "
             "line_start, line_end) VALUES "
             "('a.py', 'a', 'module', 'a.py', 1, 1)")
    # Keep FTS exactly in step, so only the revalidation-identity
    # check can catch this row.
    _sql(db, "INSERT INTO symbols_fts(rowid, name, file, kind) "
             "SELECT rowid, name, file, kind FROM symbols "
             "WHERE id = 'a.py'")
    _sql(db, "INSERT INTO unresolved_edges (from_id, raw_target, "
             "kind, reason, owner_file, promotable) VALUES "
             "('b.py::b', 'a.py', 'extends', 'missing_symbol', "
             "'b.py', 1)")
    calls = _spy_generation(monkeypatch)
    promoted = index_project(str(root), str(db))
    assert calls
    assert promoted["unresolved_promoted"] == 1
    assert ("b.py::b", "a.py", "extends", "b.py") in _query(
        db, "SELECT from_id, to_id, kind, owner_file FROM edges")


def test_empty_project_stamps_once_then_noops(tmp_path, monkeypatch):
    root = tmp_path / "empty"
    root.mkdir()
    db = tmp_path / "empty.db"
    first = index_project(str(root), str(db))
    assert first["indexed"] == 0 and first["complete"] is True
    assert _meta(db, "index_generation") == first["generation"]
    assert _meta(db, "index_complete") == "1"
    _forbid_recompute(monkeypatch)
    second = index_project(str(root), str(db))
    assert list(second) == list(first)
    assert second["indexed"] == second["skipped"] == 0
    assert second["generation"] == first["generation"]
    assert second["complete"] is True and second["failed"] == []

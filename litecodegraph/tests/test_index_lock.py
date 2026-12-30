"""Tests for the per-DB index lockfile (concurrent index serialization).

Deterministic: contention is created by holding the lock directly (or
in a child process / thread with events), and the wait bound is
monkeypatched down from its 30s default so timeouts are fast.
"""
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

import litecodegraph.core as core
from litecodegraph.core import (
    IndexLockTimeout,
    connect,
    connect_readonly,
    export_graph,
    index_project,
    query_search,
    watch_project,
)


@pytest.fixture
def proj(tmp_path):
    project = tmp_path / "proj"
    project.mkdir()
    (project / "a.py").write_text(
        "def alpha():\n    return 1\n\n\ndef beta():\n    return alpha()\n")
    return str(project)


@pytest.fixture
def db(tmp_path):
    return str(tmp_path / "index.db")


@pytest.fixture
def short_timeout(monkeypatch):
    monkeypatch.setattr(core, "_INDEX_LOCK_TIMEOUT_S", 0.2)


def _lock_path(db_path):
    return core._canonical_db_path(db_path) + ".lock"


def test_default_timeout_is_30s(monkeypatch):
    assert core._INDEX_LOCK_TIMEOUT_S == 30.0
    monkeypatch.setattr(core, "_INDEX_LOCK_TIMEOUT_S", 0.01)
    # Read at acquire time (monkeypatchable), not captured as a default.
    assert core._INDEX_LOCK_TIMEOUT_S == 0.01


def test_contention_times_out_with_holder_pid_and_db_unchanged(
        proj, db, short_timeout):
    index_project(proj, db, force=True)
    before = Path(db).read_bytes()
    canonical = core._canonical_db_path(db)
    with core._index_lock(canonical):
        with pytest.raises(IndexLockTimeout) as excinfo:
            index_project(proj, db)
    exc = excinfo.value
    assert isinstance(exc, OSError)
    assert exc.db_path == canonical
    assert exc.lock_path == canonical + ".lock"
    assert exc.holder_pid == os.getpid()
    assert 0 < exc.waited_s < 5
    message = str(exc)
    assert "another index running" in message
    assert f"holder pid {os.getpid()}" in message
    assert "retry" in message
    assert exc.lock_path in message
    assert Path(db).read_bytes() == before


def test_leftover_stale_metadata_succeeds_and_lock_file_persists(proj, db):
    # A crashed holder leaves metadata behind; the kernel lock is gone,
    # so this must index immediately — no stale-lock stealing, and the
    # sidecar is never unlinked.
    lock = Path(_lock_path(db))
    lock.write_bytes(b"\0pid=999999\nstarted=2000-01-01T00:00:00Z\n"
                     b"db=/gone.db\n")
    result = index_project(proj, db, force=True)
    assert result["complete"] is True
    assert lock.exists()
    # Holder metadata is truncated away before unlock.
    assert lock.read_bytes() == b"\0"


def test_lock_released_after_ownership_refusal(proj, db):
    Path(db).write_text("not a database")
    with pytest.raises(OSError, match="Refusing to overwrite"):
        index_project(proj, db, force=True)
    assert Path(db).read_text() == "not a database"
    Path(db).unlink()
    # The refusal happened inside the lock; it must not still be held.
    assert index_project(proj, db, force=True)["complete"] is True


def test_project_validation_before_any_lock_or_parent_creation(tmp_path):
    db_path = tmp_path / "new-dir" / "index.db"
    with pytest.raises(FileNotFoundError):
        index_project(str(tmp_path / "nope"), str(db_path))
    assert not (tmp_path / "new-dir").exists()


def _assert_serialized(monkeypatch, proj, db, patch_target,
                       holder_force, contender_force):
    entered = threading.Event()
    release = threading.Event()
    errors = []

    def blocking(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return {"db": args[1], "complete": True}

    monkeypatch.setattr(core, patch_target, blocking)

    def holder():
        try:
            index_project(proj, db, force=holder_force)
        except BaseException as e:  # surfaced by the assert below
            errors.append(e)

    thread = threading.Thread(target=holder)
    thread.start()
    try:
        assert entered.wait(5)
        with pytest.raises(IndexLockTimeout):
            index_project(proj, db, force=contender_force)
    finally:
        release.set()
        thread.join(5)
    assert not thread.is_alive()
    assert errors == []


def test_force_and_incremental_serialize_both_ways(
        proj, tmp_path, monkeypatch, short_timeout):
    # Force holder blocks an incremental contender...
    _assert_serialized(monkeypatch, proj, str(tmp_path / "a.db"),
                       "_atomic_force_rebuild",
                       holder_force=True, contender_force=False)
    monkeypatch.undo()
    monkeypatch.setattr(core, "_INDEX_LOCK_TIMEOUT_S", 0.2)
    # ...and an incremental holder blocks a force contender.
    _assert_serialized(monkeypatch, proj, str(tmp_path / "b.db"),
                       "_index_project_in_place",
                       holder_force=False, contender_force=True)


@pytest.mark.skipif(os.name != "posix",
                    reason="cross-process kill release is POSIX-tested")
def test_cross_process_lock_released_when_holder_killed(
        proj, db, short_timeout):
    canonical = core._canonical_db_path(db)
    script = (
        "import sys, time\n"
        "import litecodegraph.core as core\n"
        "with core._index_lock(sys.argv[1]):\n"
        "    print('ready', flush=True)\n"
        "    time.sleep(60)\n")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(core.__file__).resolve().parents[1])
    proc = subprocess.Popen(
        [sys.executable, "-c", script, canonical],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    try:
        assert proc.stdout.readline().strip() == "ready"
        with pytest.raises(IndexLockTimeout) as excinfo:
            index_project(proj, db, force=True)
        assert excinfo.value.holder_pid == proc.pid
        proc.kill()
        proc.wait(timeout=5)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
    # Kernel released the dead holder's lock; stale metadata is ignored.
    assert index_project(proj, db, force=True)["complete"] is True
    assert Path(canonical + ".lock").exists()


def test_readonly_paths_never_lock_or_create_and_work_while_held(
        proj, db, short_timeout):
    index_project(proj, db, force=True)
    lock = Path(_lock_path(db))
    lock.unlink()  # simulate a DB that predates lockfiles
    conn = connect_readonly(db)
    try:
        assert "alpha" in query_search(conn, "alpha")
    finally:
        conn.close()
    assert "alpha" in export_graph(db)
    assert not lock.exists()

    with core._index_lock(core._canonical_db_path(db)):
        conn = connect_readonly(db)
        try:
            assert "alpha" in query_search(conn, "alpha")
        finally:
            conn.close()
        assert "alpha" in export_graph(db)


def test_per_db_granularity(proj, tmp_path, short_timeout):
    db1 = str(tmp_path / "one.db")
    db2 = str(tmp_path / "two.db")
    with core._index_lock(core._canonical_db_path(db1)):
        # A different DB indexes fine while db1 is locked...
        assert index_project(proj, db2, force=True)["complete"] is True
        # ...while db1 itself times out.
        with pytest.raises(IndexLockTimeout):
            index_project(proj, db1, force=True)


def test_symlinked_parent_alias_shares_one_lock(
        proj, tmp_path, short_timeout):
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    try:
        link.symlink_to(real, target_is_directory=True)
    except OSError:
        pytest.skip("cannot create symlinks here")
    via_link = str(link / "index.db")
    via_real = str(real / "index.db")
    index_project(proj, via_link, force=True)
    assert (real / "index.db.lock").exists()
    with core._index_lock(core._canonical_db_path(via_real)):
        with pytest.raises(IndexLockTimeout) as excinfo:
            index_project(proj, via_link)
    assert excinfo.value.lock_path == (
        core._canonical_db_path(via_real) + ".lock")


def test_hostile_lock_directory_fails_closed(proj, db):
    lock = Path(_lock_path(db))
    lock.mkdir()
    with pytest.raises(OSError) as excinfo:
        index_project(proj, db, force=True)
    assert not isinstance(excinfo.value, IndexLockTimeout)
    assert lock.is_dir()
    assert not Path(db).exists()


def test_hostile_lock_symlink_fails_closed_sentinel_intact(
        proj, db, tmp_path):
    sentinel = tmp_path / "sentinel.txt"
    sentinel.write_text("do not touch")
    lock = Path(_lock_path(db))
    try:
        lock.symlink_to(sentinel)
    except OSError:
        pytest.skip("cannot create symlinks here")
    with pytest.raises(OSError) as excinfo:
        index_project(proj, db, force=True)
    assert not isinstance(excinfo.value, IndexLockTimeout)
    assert sentinel.read_text() == "do not touch"
    assert not Path(db).exists()


def test_busy_timeout_pragma_and_no_wal(proj, db):
    conn = connect(db)
    try:
        assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 5000
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] != "wal"
    finally:
        conn.close()
    index_project(proj, db, force=True)
    conn = connect_readonly(db)
    try:
        assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 5000
    finally:
        conn.close()


def test_watch_survives_held_lock_then_indexes_after_release(
        proj, db, short_timeout, capsys):
    with core._index_lock(core._canonical_db_path(db)):
        reindexes = watch_project(proj, db, interval=0.01, once=True)
    assert reindexes == 0
    assert not Path(db).exists()
    assert "will retry on the next poll" in capsys.readouterr().out
    # Released: the next watch run indexes normally.
    assert watch_project(proj, db, interval=0.01, once=True) == 0
    assert Path(db).exists()


def _fake_watch(monkeypatch, outcomes, sleep_effects):
    """Drive watch_project with scripted index outcomes and sleeps."""
    calls = []

    def fake_index(project_dir, db_path=None, force=False, **kwargs):
        calls.append((project_dir, db_path, force))
        outcome = outcomes[len(calls) - 1]
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    sleeps = []

    def fake_sleep(_seconds):
        effect = sleep_effects[len(sleeps)]
        sleeps.append(effect)
        if effect is not None:
            effect()

    monkeypatch.setattr(core, "index_project", fake_index)
    monkeypatch.setattr(core.time, "sleep", fake_sleep)
    return calls


def _interrupt():
    raise KeyboardInterrupt


def test_watch_initial_timeout_retries_unconditionally(
        proj, db, monkeypatch, capsys):
    timeout = IndexLockTimeout(db, db + ".lock", 0.2, 4242)
    calls = _fake_watch(
        monkeypatch,
        [timeout, timeout, {"indexed": 1}],
        [None, None, _interrupt])
    # Nothing changes on disk: calls 2 and 3 happen only because the
    # baseline=None sentinel forces an unconditional retry, and the
    # eventual initial index is not counted as a reindex.
    assert watch_project(proj, db, interval=0.01) == 0
    assert len(calls) == 3
    assert capsys.readouterr().out.count(
        "will retry on the next poll") == 2


def test_watch_initial_timeout_quiet_suppresses_warning(
        proj, db, monkeypatch, capsys):
    timeout = IndexLockTimeout(db, db + ".lock", 0.2, 4242)
    calls = _fake_watch(monkeypatch, [timeout, timeout],
                        [None, _interrupt])
    assert watch_project(proj, db, interval=0.01, quiet=True) == 0
    assert len(calls) == 2
    assert capsys.readouterr().out == ""


def test_watch_change_timeout_does_not_advance_baseline_or_count(
        proj, db, monkeypatch, capsys):
    timeout = IndexLockTimeout(db, db + ".lock", 0.2, 4242)

    def edit():
        Path(proj, "a.py").write_text(
            "def alpha():\n    return 2\n\n\n"
            "def beta():\n    return alpha()\n")

    calls = _fake_watch(
        monkeypatch,
        [{"indexed": 0}, timeout, {"indexed": 1}],
        [edit, None, _interrupt])
    # The timed-out change is retried next poll with no further edit
    # (baseline not advanced) and counted once, when it succeeds.
    assert watch_project(proj, db, interval=0.01) == 1
    assert len(calls) == 3
    assert "will retry on the next poll" in capsys.readouterr().out


def test_cli_index_lock_timeout_hint(proj, db, short_timeout,
                                     monkeypatch, capsys):
    from litecodegraph import cli

    index_project(proj, db, force=True)
    monkeypatch.setattr(
        sys, "argv", ["codegraph", "index", proj, "--db", db])
    with core._index_lock(core._canonical_db_path(db)):
        with pytest.raises(SystemExit) as excinfo:
            cli.main()
    assert excinfo.value.code == 1
    err = capsys.readouterr().err
    assert "another index running" in err
    assert "wait for the other index to finish, then retry" in err
    assert "do not delete the .lock file" in err


def test_mcp_index_lock_timeout_is_error_result(
        proj, db, short_timeout):
    from litecodegraph import mcp

    index_project(proj, db, force=True)
    with core._index_lock(core._canonical_db_path(db)):
        message, is_error = mcp._handle_tool(
            "codegraph_index", {"path": proj, "db": db})
    assert is_error is True
    assert "another index running" in message
    assert "retry" in message

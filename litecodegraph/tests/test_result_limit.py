"""Limit contract (#75, #82): callers/blast output is capped per matched
symbol / per hop (default 200) and search output as one list (default
30), always with exact total + truncated in JSON and a (+ N more) line
in text — never silently partial."""

import json
import sys

import pytest

from litecodegraph import cli, core, mcp


def _fanin(tmp_path, n=5):
    """target <- c0..c(n-1) <- u0..u(n-1), one file."""
    root = tmp_path / "proj"
    root.mkdir()
    lines = ["def target(): pass"]
    lines += [f"def c{i}(): target()" for i in range(n)]
    lines += [f"def u{i}(): c{i}()" for i in range(n)]
    (root / "m.py").write_text("\n".join(lines) + "\n")
    db = str(tmp_path / "t.db")
    core.index_project(str(root), db, force=True)
    return db, core.connect(db)


def test_callers_limit_contract(tmp_path):
    db, conn = _fanin(tmp_path)
    try:
        capped = json.loads(core.query_callers(
            conn, "target", as_json=True, limit=2))
        assert capped["total"] == 5 and capped["truncated"] is True
        entry = capped["callers"][0]
        assert entry["callers"] == ["m.py::c0", "m.py::c1"]
        assert entry["total"] == 5 and entry["truncated"] is True
        text = core.query_callers(conn, "target", limit=2)
        assert "(+ 3 more)" in text and "c2" not in text
        for limit in (5, 200):
            full = json.loads(core.query_callers(
                conn, "target", as_json=True, limit=limit))
            assert full["total"] == 5 and full["truncated"] is False
            assert len(full["callers"][0]["callers"]) == 5
            assert "(+" not in core.query_callers(
                conn, "target", limit=limit)
        # Default limit leaves a small result unchanged in shape.
        default = json.loads(core.query_callers(
            conn, "target", as_json=True))
        assert default["total"] == 5 and default["truncated"] is False
    finally:
        conn.close()


def test_blast_limit_contract_frontier_not_sliced(tmp_path):
    db, conn = _fanin(tmp_path)
    try:
        capped = json.loads(core.query_blast(
            conn, "target", hops=2, as_json=True, limit=2))
        assert capped["hop_totals"] == {"1": 5, "2": 5}
        assert capped["total"] == 10 and capped["truncated"] is True
        assert capped["hops"]["1"] == ["m.py::c0", "m.py::c1"]
        # Hop-2 total of 5 proves the frontier was not sliced to 2.
        assert len(capped["hops"]["2"]) == 2
        text = core.query_blast(conn, "target", hops=2, limit=2)
        assert "1-hop (5):" in text and "2-hop (5):" in text
        assert text.count("(+ 3 more)") == 2
        full = json.loads(core.query_blast(
            conn, "target", hops=2, as_json=True, limit=5))
        assert full["total"] == 10 and full["truncated"] is False
        assert "(+" not in core.query_blast(
            conn, "target", hops=2, limit=5)
    finally:
        conn.close()


def test_callers_limit_is_per_candidate(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    (root / "mod.py").write_text(
        "class A:\n"
        "    def run(self): return 1\n"
        "    def go(self): return self.run()\n"
        "class B:\n"
        "    def run(self): return 2\n"
        "    def go(self): return self.run()\n"
        "def use_a(): return A().run()\n")
    db = str(tmp_path / "t.db")
    core.index_project(str(root), db, force=True)
    conn = core.connect(db)
    try:
        result = json.loads(core.query_callers(
            conn, "run", as_json=True, limit=1))
        assert [(e["total"], e["truncated"]) for e in result["callers"]] \
            == [(2, True), (1, False)]
        assert result["total"] == 3 and result["truncated"] is True
        assert core.query_callers(conn, "run", limit=1).count(
            "(+ 1 more)") == 1
    finally:
        conn.close()


@pytest.mark.parametrize("limit", [0, -1, True, 1.5, "2", None])
def test_core_rejects_invalid_limit(tmp_path, limit):
    db, conn = _fanin(tmp_path, n=1)
    try:
        with pytest.raises(ValueError,
                           match="limit must be an integer of at least 1"):
            core.query_callers(conn, "target", limit=limit)
        with pytest.raises(ValueError,
                           match="limit must be an integer of at least 1"):
            core.query_blast(conn, "target", limit=limit)
        with pytest.raises(ValueError,
                           match="limit must be an integer of at least 1"):
            core.query_search(conn, "target", limit=limit)
    finally:
        conn.close()


@pytest.mark.parametrize("command", ["callers", "blast", "search"])
@pytest.mark.parametrize("limit", ["0", "-1"])
def test_cli_rejects_invalid_limit(tmp_path, monkeypatch, capsys,
                                   command, limit):
    db, conn = _fanin(tmp_path, n=1)
    conn.close()
    for flags in ([], ["--json"]):
        monkeypatch.setattr(sys, "argv", [
            "codegraph", command, "target", "--db", db,
            "--limit", limit, *flags])
        with pytest.raises(SystemExit) as exc:
            cli.main()
        assert exc.value.code == 1
        output = capsys.readouterr()
        assert output.out == ""
        assert "limit must be an integer of at least 1" in output.err


def test_cli_rejects_non_integer_limit(tmp_path, monkeypatch, capsys):
    db, conn = _fanin(tmp_path, n=1)
    conn.close()
    monkeypatch.setattr(sys, "argv", [
        "codegraph", "callers", "target", "--db", db, "--limit", "x"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2


@pytest.mark.parametrize("tool,args", [
    ("codegraph_callers", {"symbol": "target"}),
    ("codegraph_blast", {"target": "target"}),
    ("codegraph_search", {"query": "target"}),
])
@pytest.mark.parametrize("limit", [0, -1, "2", 1.5, True, None])
def test_mcp_rejects_invalid_limit(tmp_path, tool, args, limit):
    db, conn = _fanin(tmp_path, n=1)
    conn.close()
    message, is_error = mcp._handle_tool(
        tool, {**args, "db": db, "limit": limit})
    assert is_error
    assert "limit must be an integer of at least 1" in message


def test_cli_and_mcp_happy_path_limit(tmp_path, monkeypatch, capsys):
    db, conn = _fanin(tmp_path)
    conn.close()
    monkeypatch.setattr(sys, "argv", [
        "codegraph", "callers", "target", "--db", db,
        "--limit", "1", "--json"])
    cli.main()
    result = json.loads(capsys.readouterr().out)
    assert result["total"] == 5 and result["truncated"] is True
    assert len(result["callers"][0]["callers"]) == 1

    monkeypatch.setattr(sys, "argv", [
        "codegraph", "blast", "target", "--db", db, "--limit", "1"])
    cli.main()
    assert "(+ 4 more)" in capsys.readouterr().out

    for tool, args in (
            ("codegraph_callers", {"symbol": "target"}),
            ("codegraph_blast", {"target": "target"})):
        message, is_error = mcp._handle_tool(
            tool, {**args, "db": db, "limit": 1})
        assert not is_error and "(+ 4 more)" in message


def _same_named(tmp_path, n=35):
    """n methods named run, one per class, plus n helper_NN functions."""
    root = tmp_path / "proj"
    root.mkdir()
    lines = []
    for i in range(n):
        lines += [f"class C{i:02d}:", "    def run(self): pass",
                  f"def helper_{i:02d}(): pass"]
    (root / "m.py").write_text("\n".join(lines) + "\n")
    db = str(tmp_path / "t.db")
    core.index_project(str(root), db, force=True)
    return db, core.connect(db)


# "run" is an FTS token of every method; "elper" is a token of nothing,
# so only the LIKE fallback finds the helpers.
@pytest.mark.parametrize("query,first", [
    ("run", "m.py::C00.run"),
    ("elper", "m.py::helper_00"),
])
def test_search_limit_contract(tmp_path, query, first):
    db, conn = _same_named(tmp_path)
    try:
        default = json.loads(core.query_search(conn, query, as_json=True))
        assert default["query"] == query
        assert len(default["results"]) == 30
        assert default["total"] == 35 and default["truncated"] is True
        assert default["index_complete"] is True
        assert "(+ 5 more)" in core.query_search(conn, query)
        capped = json.loads(core.query_search(
            conn, query, as_json=True, limit=2))
        assert capped["results"] == default["results"][:2]
        assert capped["results"][0]["id"] == first
        assert capped["total"] == 35 and capped["truncated"] is True
        text = core.query_search(conn, query, limit=2)
        assert text.count("m.py:") == 2 and "(+ 33 more)" in text
        for limit in (35, 200, 2 ** 63):
            full = json.loads(core.query_search(
                conn, query, as_json=True, limit=limit))
            assert len(full["results"]) == full["total"] == 35
            assert full["truncated"] is False
            assert "(+" not in core.query_search(conn, query, limit=limit)
    finally:
        conn.close()


def test_search_limit_contract_qualified(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    for i in range(35):
        (root / f"m{i:02d}.py").write_text(
            "class A:\n    def run(self): pass\n")
    db = str(tmp_path / "t.db")
    core.index_project(str(root), db, force=True)
    conn = core.connect(db)
    try:
        default = json.loads(core.query_search(conn, "A.run", as_json=True))
        assert [r["id"] for r in default["results"]] \
            == [f"m{i:02d}.py::A.run" for i in range(30)]
        assert default["total"] == 35 and default["truncated"] is True
        assert "(+ 5 more)" in core.query_search(conn, "A.run")
        full = json.loads(core.query_search(
            conn, "A.run", as_json=True, limit=2 ** 63))
        assert len(full["results"]) == full["total"] == 35
        assert full["truncated"] is False
        one = json.loads(core.query_search(
            conn, "m03.py::A.run", as_json=True, limit=1))
        assert one["total"] == 1 and one["truncated"] is False
    finally:
        conn.close()


def test_search_without_match_keeps_the_shape(tmp_path):
    db, conn = _fanin(tmp_path, n=1)
    try:
        for query in ("zzzz", "zz.zz", '"'):
            none = json.loads(core.query_search(conn, query, as_json=True))
            assert none["results"] == [] and none["total"] == 0
            assert none["truncated"] is False
            assert core.query_search(conn, query) \
                == f"No symbols matching '{query}'."
    finally:
        conn.close()


def test_search_limit_cli_and_mcp(tmp_path, monkeypatch, capsys):
    db, conn = _same_named(tmp_path)
    conn.close()
    monkeypatch.setattr(sys, "argv", [
        "codegraph", "search", "run", "--db", db, "--limit", "1", "--json"])
    cli.main()
    result = json.loads(capsys.readouterr().out)
    assert len(result["results"]) == 1
    assert result["total"] == 35 and result["truncated"] is True
    message, is_error = mcp._handle_tool(
        "codegraph_search", {"query": "run", "db": db, "limit": 1})
    assert not is_error and "(+ 34 more)" in message
    message, is_error = mcp._handle_tool(
        "codegraph_search", {"query": "run", "db": db})
    assert not is_error and "(+ 5 more)" in message


def test_huge_limit_is_valid(tmp_path, monkeypatch, capsys):
    """No maximum means no maximum: a limit past SQLite's int64
    range must return everything, not OverflowError/traceback."""
    db, conn = _fanin(tmp_path)
    try:
        huge = 2 ** 63
        result = json.loads(core.query_callers(
            conn, "target", as_json=True, limit=huge))
        assert result["total"] == 5 and result["truncated"] is False
        assert len(result["callers"][0]["callers"]) == 5
        blast = json.loads(core.query_blast(
            conn, "target", hops=2, as_json=True, limit=huge))
        assert blast["total"] == 10 and blast["truncated"] is False
    finally:
        conn.close()
    monkeypatch.setattr(sys, "argv", [
        "codegraph", "callers", "target", "--db", db,
        "--limit", str(2 ** 63), "--json"])
    cli.main()
    assert json.loads(capsys.readouterr().out)["total"] == 5

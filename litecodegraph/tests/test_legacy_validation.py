"""Legacy validation pass: the plain-text tools/commands
(index/search/callers/blast/stats) validate arguments up front.

Core query_* raise ValueError, MCP collects every problem into
one plain-text ``ERROR: ...`` isError result (never the
show/explore envelope), and the CLI fails cleanly on stderr
with exit 1 — all before any DB lookup, so a missing index
never masks the real problem.  Search's LIKE fallback treats
``\\``, ``%`` and ``_`` literally, and a truthy non-object
import map is a clean error instead of a traceback.
"""

import json
import sys

import pytest

from litecodegraph import cli, core, mcp

BAD_TEXT = ["", " ", "\ud800", None, 123, "x" * 2049]
BAD_LIMIT = [0, -1, "2", 1.5, True, None]
BAD_DB = ["", 123, [], {}, True]


def _index(tmp_path, source, name="m.py"):
    root = tmp_path / "proj"
    root.mkdir(exist_ok=True)
    (root / name).write_text(source)
    db = str(tmp_path / "t.db")
    core.index_project(str(root), db, force=True)
    return db


def _search_names(conn, query):
    return [row["name"] for row in
            json.loads(core.query_search(
                conn, query, as_json=True))["results"]]


# ── core query_* text gate ───────────────────────────────────────────────

@pytest.mark.parametrize("bad", BAD_TEXT)
@pytest.mark.parametrize("fn,field", [
    (core.query_search, "query"),
    (core.query_callers, "symbol"),
    (core.query_blast, "target"),
])
def test_core_query_rejects_bad_text_first(fn, field, bad):
    # conn=None proves the gate is the first line: validation
    # fires before the connection (or any DB) is touched.
    with pytest.raises(ValueError, match=field):
        fn(None, bad)


def test_core_query_accepts_2048_chars(tmp_path):
    db = _index(tmp_path, "def plain(): pass\n")
    conn = core.connect(db)
    try:
        assert _search_names(conn, "x" * 2048) == []
        assert "No symbol" in core.query_callers(conn, "x" * 2048)
        assert "No symbol or file" in core.query_blast(
            conn, "x" * 2048)
    finally:
        conn.close()


def test_core_index_project_rejects_non_bool_force(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    (root / "m.py").write_text("def plain(): pass\n")
    for force in ("false", "true", 1, 0, None):
        db = tmp_path / "t.db"
        with pytest.raises(ValueError,
                           match="force must be a boolean"):
            core.index_project(str(root), str(db), force=force)
        assert not db.exists()


# ── search LIKE fallback escapes pattern characters ─────────────────────

def test_search_like_underscore_is_literal(tmp_path):
    db = _index(tmp_path,
                "def a_c(): pass\n"
                "def aXc(): pass\n")
    conn = core.connect(db)
    try:
        assert _search_names(conn, "a_c") == ["a_c"]
    finally:
        conn.close()


def test_search_like_partial_underscore_is_literal(tmp_path):
    # "nder_sco" is not an FTS token, so this reaches the LIKE
    # fallback: the _ must match an underscore, not any char.
    db = _index(tmp_path,
                "def under_score(): pass\n"
                "def underXsco(): pass\n")
    conn = core.connect(db)
    try:
        assert _search_names(conn, "nder_sco") == ["under_score"]
    finally:
        conn.close()


def test_search_bare_underscore_only_matches_underscores(tmp_path):
    db = _index(tmp_path,
                "def under_score(): pass\n"
                "def plain(): pass\n"
                "def other(): pass\n")
    conn = core.connect(db)
    try:
        assert _search_names(conn, "_") == ["under_score"]
        # The total counts the same literal matches as the rows.
        assert json.loads(core.query_search(
            conn, "_", as_json=True))["total"] == 1
    finally:
        conn.close()


@pytest.mark.parametrize("query", ["%", "\\"])
def test_search_pattern_chars_match_nothing(tmp_path, query):
    # Unescaped, "%" would match every symbol; escaped, it (and
    # a backslash) match only names containing them — none.
    db = _index(tmp_path,
                "def plain(): pass\n"
                "def other(): pass\n")
    conn = core.connect(db)
    try:
        assert _search_names(conn, query) == []
        assert "No symbols matching" in core.query_search(conn, query)
    finally:
        conn.close()


def test_search_empty_query_raises_not_matches_all(tmp_path):
    db = _index(tmp_path, "def plain(): pass\n")
    conn = core.connect(db)
    try:
        with pytest.raises(ValueError, match="query"):
            core.query_search(conn, "")
    finally:
        conn.close()


def test_search_fts_and_qualified_regressions(tmp_path):
    db = _index(tmp_path,
                "def compress_data(): pass\n"
                "class A:\n"
                "    def run(self): pass\n"
                "class B:\n"
                "    def run(self): pass\n")
    conn = core.connect(db)
    try:
        assert _search_names(conn, "compress") == ["compress_data"]
        qualified = json.loads(
            core.query_search(conn, "A.run", as_json=True))
        assert [row["id"] for row in qualified["results"]] == ["m.py::A.run"]
        full = json.loads(
            core.query_search(conn, "m.py::A.run", as_json=True))
        assert [row["id"] for row in full["results"]] == ["m.py::A.run"]
    finally:
        conn.close()


# ── import map shape ─────────────────────────────────────────────────────

def _write_json(tmp_path, payload):
    path = tmp_path / "map.json"
    path.write_text(json.dumps(payload))
    return str(path)


@pytest.mark.parametrize("payload,type_name", [
    (["secret-sentinel"], "list"),
    ("secret-sentinel", "str"),
    (123, "int"),
    (True, "bool"),
    ({"import_map": ["secret-sentinel"]}, "list"),
    ({"import_map": "secret-sentinel"}, "str"),
    ({"import_map": 123}, "int"),
    ({"import_map": True}, "bool"),
])
def test_load_import_map_rejects_truthy_non_object(
        tmp_path, payload, type_name):
    with pytest.raises(ValueError) as exc:
        core.load_import_map(_write_json(tmp_path, payload))
    assert str(exc.value) == (
        "invalid import map: expected object, got " + type_name)
    # The config content is never echoed back.
    assert "secret-sentinel" not in str(exc.value)


@pytest.mark.parametrize("payload", [
    [], None, {}, "", 0, False,
    {"import_map": None}, {"import_map": []},
    {"import_map": {}},
])
def test_load_import_map_preserves_falsy_as_empty(tmp_path, payload):
    assert core.load_import_map(_write_json(tmp_path, payload)) == {}


def test_load_import_map_valid_forms_still_work(tmp_path):
    assert core.load_import_map(
        _write_json(tmp_path, {"a": "x"})) == {"a": "x"}
    assert core.load_import_map(_write_json(
        tmp_path, {"import_map": {"a": "x"}})) == {"a": "x"}


def test_cli_index_bad_import_map_fails_cleanly(
        tmp_path, monkeypatch, capsys):
    root = tmp_path / "proj"
    root.mkdir()
    (root / "m.py").write_text("def plain(): pass\n")
    bad_map = _write_json(tmp_path, ["secret-sentinel"])
    db = tmp_path / "t.db"
    monkeypatch.setattr(sys, "argv", [
        "codegraph", "index", str(root), "--db", str(db),
        "--import-map", bad_map])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 1
    output = capsys.readouterr()
    assert output.out == ""
    assert "invalid import map: expected object, got list" \
        in output.err
    assert "secret-sentinel" not in output.err
    assert "Traceback" not in output.err
    assert not db.exists()


# ── MCP legacy matrix (nonexistent db proves pre-DB) ────────────────────

def _missing_db(tmp_path):
    return str(tmp_path / "nope.db")


@pytest.mark.parametrize("bad", BAD_TEXT)
@pytest.mark.parametrize("tool,field", [
    ("codegraph_search", "query"),
    ("codegraph_callers", "symbol"),
    ("codegraph_blast", "target"),
])
def test_mcp_rejects_bad_text_before_db(tmp_path, tool, field, bad):
    message, is_error = mcp._handle_tool(
        tool, {field: bad, "db": _missing_db(tmp_path)})
    assert is_error
    assert message.startswith("ERROR: ")
    assert field in message
    assert "does not exist" not in message
    assert "schema_version" not in message


@pytest.mark.parametrize("tool", [
    "codegraph_search", "codegraph_callers", "codegraph_blast",
    "codegraph_index",
])
def test_mcp_missing_required_field_is_validation_error(
        tmp_path, tool):
    message, is_error = mcp._handle_tool(
        tool, {"db": _missing_db(tmp_path)})
    assert is_error
    assert message.startswith("ERROR: ")
    assert "does not exist" not in message


@pytest.mark.parametrize("bad_db", BAD_DB)
@pytest.mark.parametrize("tool,args", [
    ("codegraph_search", {"query": "plain"}),
    ("codegraph_callers", {"symbol": "plain"}),
    ("codegraph_blast", {"target": "plain"}),
    ("codegraph_stats", {}),
])
def test_mcp_rejects_bad_db_before_lookup(
        tmp_path, tool, args, bad_db):
    message, is_error = mcp._handle_tool(
        tool, {**args, "db": bad_db})
    assert is_error
    assert "db must be a non-empty string path." in message


@pytest.mark.parametrize("limit", BAD_LIMIT)
@pytest.mark.parametrize("tool,args", [
    ("codegraph_search", {"query": "plain"}),
    ("codegraph_callers", {"symbol": "plain"}),
    ("codegraph_blast", {"target": "plain"}),
])
def test_mcp_rejects_bad_limit_before_db(tmp_path, tool, args, limit):
    message, is_error = mcp._handle_tool(
        tool, {**args, "db": _missing_db(tmp_path), "limit": limit})
    assert is_error
    assert "limit must be an integer of at least 1" in message
    assert "does not exist" not in message


@pytest.mark.parametrize("hops", BAD_LIMIT)
def test_mcp_rejects_bad_hops_before_db(tmp_path, hops):
    message, is_error = mcp._handle_tool("codegraph_blast", {
        "target": "plain", "db": _missing_db(tmp_path),
        "hops": hops})
    assert is_error
    assert "hops must be an integer of at least 1" in message
    assert "does not exist" not in message


def test_mcp_collects_all_problems_in_one_plain_error(tmp_path):
    message, is_error = mcp._handle_tool("codegraph_callers", {
        "symbol": "", "limit": 0, "db": ""})
    assert is_error
    assert message.startswith("ERROR: ")
    assert "symbol must be a non-empty string" in message
    assert "limit must be an integer of at least 1" in message
    assert "db must be a non-empty string path." in message
    assert "schema_version" not in message


@pytest.mark.parametrize("force", ["false", "true", 1, 0, None])
def test_mcp_index_rejects_non_bool_force_without_indexing(
        tmp_path, monkeypatch, force):
    calls = []
    monkeypatch.setattr(
        mcp, "index_project",
        lambda *a, **kw: calls.append((a, kw)))
    message, is_error = mcp._handle_tool("codegraph_index", {
        "path": str(tmp_path), "db": str(tmp_path / "t.db"),
        "force": force})
    assert is_error
    assert "force must be a boolean" in message
    assert calls == []


@pytest.mark.parametrize("path", ["", None, 123, []])
def test_mcp_index_rejects_bad_path_without_indexing(
        tmp_path, monkeypatch, path):
    calls = []
    monkeypatch.setattr(
        mcp, "index_project",
        lambda *a, **kw: calls.append((a, kw)))
    message, is_error = mcp._handle_tool("codegraph_index", {
        "path": path, "db": str(tmp_path / "t.db")})
    assert is_error
    assert "path must be a non-empty string." in message
    assert calls == []


def test_mcp_index_space_path_is_legal(tmp_path, monkeypatch):
    # " " is a (nonexistent) filesystem path, not lookup text:
    # it passes validation and reaches index_project.
    calls = []

    def fake_index(path, db, force=False):
        calls.append((path, db, force))
        return {"indexed": 0}

    monkeypatch.setattr(mcp, "index_project", fake_index)
    db = str(tmp_path / "t.db")
    message, is_error = mcp._handle_tool(
        "codegraph_index", {"path": " ", "db": db})
    assert not is_error
    assert calls == [(" ", db, False)]
    assert json.loads(message) == {"indexed": 0}


def test_mcp_unknown_args_still_ignored(tmp_path):
    db = _index(tmp_path,
                "def plain(): pass\n"
                "def caller(): plain()\n")
    # Legacy schemas are not strict, and blast has no force:
    # unknown/garbage extras never reach the query.
    for tool, args in [
            ("codegraph_search",
             {"query": "plain", "db": db, "bogus": 123}),
            ("codegraph_blast",
             {"target": "plain", "db": db, "force": "false"}),
            ("codegraph_stats", {"db": db, "limit": 0}),
            ("codegraph_callers",
             {"symbol": "plain", "db": db, "hops": "x"})]:
        message, is_error = mcp._handle_tool(tool, args)
        assert not is_error, (tool, message)


def test_mcp_legacy_happy_paths(tmp_path):
    db = _index(tmp_path,
                "def plain(): pass\n"
                "def caller(): plain()\n")
    for tool, args, needle in [
            ("codegraph_search", {"query": "plain", "db": db},
             "plain"),
            ("codegraph_callers", {"symbol": "plain", "db": db},
             "caller"),
            ("codegraph_blast", {"target": "plain", "db": db},
             "caller"),
            ("codegraph_stats", {"db": db}, "Symbols")]:
        message, is_error = mcp._handle_tool(tool, args)
        assert not is_error, (tool, message)
        assert needle in message


# ── CLI legacy text gate ─────────────────────────────────────────────────

@pytest.mark.parametrize("command,value,field", [
    ("search", "", "query"),
    ("search", " ", "query"),
    ("callers", "\ud800", "symbol"),
    ("callers", "x" * 2049, "symbol"),
    ("blast", "", "target"),
    ("blast", "\ud800", "target"),
])
@pytest.mark.parametrize("flags", [[], ["--json"]])
def test_cli_rejects_bad_text_before_db(
        tmp_path, monkeypatch, capsys, command, value, field, flags):
    # Nonexistent --db proves the text gate runs first; both
    # text and --json mode fail the same plain way.
    monkeypatch.setattr(sys, "argv", [
        "codegraph", command, value,
        "--db", _missing_db(tmp_path), *flags])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 1
    output = capsys.readouterr()
    assert output.out == ""
    assert field in output.err
    assert "does not exist" not in output.err
    assert "Traceback" not in output.err


# ── show/explore regressions (envelope untouched) ───────────────────────

def test_mcp_show_explore_still_envelope_errors(tmp_path):
    for tool, args in [
            ("codegraph_show", {"symbol": ""}),
            ("codegraph_show", {"symbol": "\ud800"}),
            ("codegraph_explore", {"question": "\ud800"}),
            ("codegraph_show",
             {"symbol": "plain", "bogus": 1}),
            ("codegraph_show",
             {"symbol": "plain", "db": 123})]:
        message, is_error = mcp._handle_tool(tool, args)
        assert is_error
        env = json.loads(message)
        assert env["ok"] is False
        assert env["error"]["code"] == "INVALID_ARGUMENT"


def test_mcp_show_valid_still_works(tmp_path):
    db = _index(tmp_path, "def plain(): pass\n")
    message, is_error = mcp._handle_tool(
        "codegraph_show", {"symbol": "plain", "db": db})
    assert not is_error
    assert json.loads(message)["ok"] is True


def test_cli_show_bad_text_still_envelope(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", [
        "codegraph", "show", "", "--db", _missing_db(tmp_path),
        "--json"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 1
    env = json.loads(capsys.readouterr().out)
    assert env["ok"] is False
    assert env["error"]["code"] == "INVALID_ARGUMENT"

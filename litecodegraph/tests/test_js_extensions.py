"""Coverage for JavaScript module and JSX extensions."""
import json
import time

import pytest

from litecodegraph.core import (
    connect, index_project, watch_project, query_search, query_callers,
    query_blast, RESOLVER_VERSION, detect_language, get_parser,
)
from litecodegraph.tests.test_indexer import _index_files, _all_edges, _unresolved


@pytest.mark.parametrize("ext", [".jsx", ".mjs", ".cjs"])
@pytest.mark.parametrize("layout", ["explicit", "extensionless", "index"])
def test_index_js_extensions(tmp_path, ext, layout):
    target = ("widget/index" if layout == "index" else "widget") + ext
    specifier = "./" + (target if layout == "explicit" else "widget")
    _, _, conn = _index_files(tmp_path, {
        target: "export function render() { return 1; }",
        "app" + ext: f'import {{render}} from "{specifier}";\n'
                     "export function run() { return render(); }",
        "skip.mts": "export function skipped() {}",
        "skip.cts": "export function skipped() {}",
    })
    caller = "app" + ext + "::run"
    assert (caller, target + "::render", "calls", "app" + ext) in _all_edges(conn)
    assert json.loads(query_search(conn, target + "::render", as_json=True))["results"][0]["id"] == target + "::render"
    assert json.loads(query_callers(conn, target + "::render", as_json=True))["callers"][0]["callers"] == [caller]
    assert json.loads(query_blast(conn, target + "::render", hops=1, as_json=True))["hops"] == {"1": [caller]}
    assert detect_language(target) == "javascript"
    assert get_parser(ext) is not None
    assert conn.execute("SELECT language FROM files WHERE path=?", (target,)).fetchone()[0] == "javascript"
    assert not conn.execute("SELECT path FROM files WHERE path LIKE 'skip.%'").fetchall()
    conn.close()


@pytest.mark.parametrize("ext", [".jsx", ".mjs", ".cjs"])
def test_new_extension_incremental_ambiguity(tmp_path, ext):
    project, db, conn = _index_files(tmp_path, {
        "widget.js": "export function render() {}",
        "app.js": 'import {render} from "./widget"; function run() {render();}',
    })
    edge = ("app.js::run", "widget.js::render", "calls", "app.js")
    assert edge in _all_edges(conn)
    target = project / ("widget" + ext)
    target.write_text("export function render() {}")
    index_project(str(project), db)
    assert edge not in _all_edges(conn)
    assert ("app.js::run", "widget::render", "calls", "ambiguous_symbol", "app.js") in _unresolved(conn)
    target.unlink()
    index_project(str(project), db)
    assert edge in _all_edges(conn)
    conn.close()


@pytest.mark.parametrize("ext", [".jsx", ".mjs", ".cjs"])
def test_watch_new_extension(tmp_path, monkeypatch, ext):
    project, db, conn = _index_files(tmp_path, {
        "app.js": 'import {render} from "./widget"; function run() {render();}',
    })
    conn.close()
    target = "widget" + ext
    monkeypatch.setattr(time, "sleep", lambda _: (project / target).write_text(
        "export function render() {}"))
    assert watch_project(str(project), db, interval=0.2, once=True, quiet=True) == 1
    conn = connect(db)
    assert ("app.js::run", target + "::render", "calls", "app.js") in _all_edges(conn)
    conn.close()


def test_jsx_type_only_fallback(tmp_path):
    _, _, conn = _index_files(tmp_path, {
        "widget.jsx": "export function render() { return <div/>; }",
        "app.jsx": 'import type {render} from "./widget.jsx"; function run() {render();}',
    })
    assert not any(e[1] == "widget.jsx::render" for e in _all_edges(conn))
    assert any(e[0] == "app.jsx::run" and e[3] == "missing_symbol"
               for e in _unresolved(conn))
    conn.close()


def test_cjs_and_mjs_override_package_type(tmp_path):
    _, _, conn = _index_files(tmp_path, {
        "package.json": '{"type":"module"}',
        "lib.cjs": "function f() {} module.exports = f;",
        "app.cjs": 'const f = require("./lib.cjs"); function run() {f();}',
        "app.jsx": 'const f = require("./lib.cjs"); function run() {f();}',
        "nested/package.json": '{"type":"commonjs"}',
        "nested/lib.mjs": "function f() {} module.exports = f;",
        "nested/app.cjs": 'const f = require("./lib.mjs"); function run() {f();}',
        "nested/esm.mjs": 'const f = require("../lib.cjs"); function run() {f();}',
    })
    edges = _all_edges(conn)
    assert ("app.cjs::run", "lib.cjs::f", "calls", "app.cjs") in edges
    assert not any(e[0] in ("app.jsx::run", "nested/app.cjs::run", "nested/esm.mjs::run")
                   and e[1].endswith("::f") for e in edges)
    conn.close()


def test_old_resolver_rebuilds_for_new_extensions(tmp_path):
    project, db, conn = _index_files(tmp_path, {
        "app.js": 'import {render} from "./widget.jsx"; function run() {render();}',
    })
    conn.execute("UPDATE meta SET value='4' WHERE key='resolver_version'")
    conn.commit()
    conn.close()
    (project / "widget.jsx").write_text("export function render() {return <div/>;}")
    assert index_project(str(project), db)["indexed"] == 2
    conn = connect(db)
    assert ("app.js::run", "widget.jsx::render", "calls", "app.js") in _all_edges(conn)
    assert conn.execute("SELECT value FROM meta WHERE key='resolver_version'").fetchone()[0] == RESOLVER_VERSION
    conn.close()
    assert index_project(str(project), db)["indexed"] == 0


def test_require_new_extensions(tmp_path):
    _, _, conn = _index_files(tmp_path, {
        "widget.jsx": "export function render() { return <div/>; }",
        "math.mjs": "export function calc() { return 1; }",
        "lib.cjs": "function f() {} module.exports = f;",
        "app.cjs": 'const {render} = require("./widget.jsx"); '
                   'const {calc} = require("./math.mjs"); '
                   'const f = require("./lib"); '
                   'function run() {render(); calc(); f();}',
    })
    edges = _all_edges(conn)
    for target in ("widget.jsx::render", "math.mjs::calc", "lib.cjs::f"):
        assert ("app.cjs::run", target, "calls", "app.cjs") in edges
    conn.close()

"""``hermes kanban list --json --links`` exposes direct parent and child ids per task.

The link fields come from the same bulk graph read as ``kanban diagnostics``
(``task_graph_contexts``), so a listing never issues one query per task.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from hermes_cli import kanban as kc
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _make_graph():
    """a -> b, a -> c, b -> c (c has two parents, a has two children)."""
    ids = {}
    for name in ("a", "b", "c"):
        out = kc.run_slash(f"create '{name}'")
        ids[name] = re.search(r"(t_[a-f0-9]+)", out).group(1)
    kc.run_slash(f"link {ids['a']} {ids['b']}")
    kc.run_slash(f"link {ids['a']} {ids['c']}")
    kc.run_slash(f"link {ids['b']} {ids['c']}")
    return ids


def test_list_json_without_links_has_no_link_keys(kanban_home):
    _make_graph()
    rows = json.loads(kc.run_slash("list --json"))
    assert rows
    for row in rows:
        assert "parents" not in row
        assert "children" not in row


def test_list_json_with_links_matches_graph(kanban_home):
    ids = _make_graph()
    rows = json.loads(kc.run_slash("list --json --links"))
    by_id = {row["id"]: row for row in rows}
    assert set(by_id) == set(ids.values())

    with kbc.connect_closing() as conn:
        for task_id, row in by_id.items():
            assert row["parents"] == kb.parent_ids(conn, task_id)
            assert row["children"] == kb.child_ids(conn, task_id)

    assert by_id[ids["a"]]["parents"] == []
    assert by_id[ids["a"]]["children"] == sorted([ids["b"], ids["c"]])
    assert by_id[ids["b"]]["parents"] == [ids["a"]]
    assert by_id[ids["b"]]["children"] == [ids["c"]]
    assert by_id[ids["c"]]["parents"] == sorted([ids["a"], ids["b"]])
    assert by_id[ids["c"]]["children"] == []


def test_list_links_reads_graph_in_one_bulk_call(kanban_home, monkeypatch):
    ids = _make_graph()

    def _forbidden(*_args, **_kwargs):
        raise AssertionError("per-task graph lookup used by list --links")

    monkeypatch.setattr(kb, "task_graph_context", _forbidden)
    monkeypatch.setattr(kb, "parent_ids", _forbidden)
    monkeypatch.setattr(kb, "child_ids", _forbidden)

    calls = []
    original = kb.task_graph_contexts

    def _spy(conn, task_ids):
        calls.append(list(task_ids))
        return original(conn, task_ids)

    monkeypatch.setattr(kb, "task_graph_contexts", _spy)

    rows = json.loads(kc.run_slash("list --json --links"))
    assert len(calls) == 1
    assert sorted(calls[0]) == sorted(ids.values())
    assert {row["id"] for row in rows} == set(ids.values())


def test_list_links_reports_archived_neighbours_as_ids(kanban_home):
    ids = _make_graph()
    with kbc.connect_closing() as conn:
        assert kb.archive_task(conn, ids["b"])

    rows = json.loads(kc.run_slash("list --json --links"))
    by_id = {row["id"]: row for row in rows}
    assert ids["b"] not in by_id  # archived tasks stay out of the default listing
    assert by_id[ids["a"]]["children"] == sorted([ids["b"], ids["c"]])
    assert by_id[ids["c"]]["parents"] == sorted([ids["a"], ids["b"]])


def test_list_links_without_json_is_refused(kanban_home):
    _make_graph()
    out = kc.run_slash("list --links")
    assert "kanban: --links is only valid with --json" in out
    assert "unrecognized" not in out

"""``hermes kanban list --json --links`` exposes direct parents/children per task."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from hermes_cli import kanban as kc
from hermes_cli import kanban_db as kb


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _make_graph(kanban_home):
    """a -> b, a -> c, b -> c  (c has two parents, a has two children)."""
    ids = {}
    for name in ("a", "b", "c"):
        out = kc.run_slash(f"create '{name}'")
        ids[name] = re.search(r"(t_[a-f0-9]+)", out).group(1)
    kc.run_slash(f"link {ids['a']} {ids['b']}")
    kc.run_slash(f"link {ids['a']} {ids['c']}")
    kc.run_slash(f"link {ids['b']} {ids['c']}")
    return ids


def test_list_json_without_links_has_no_link_keys(kanban_home):
    _make_graph(kanban_home)
    rows = json.loads(kc.run_slash("list --json"))
    assert rows
    for row in rows:
        assert "parents" not in row
        assert "children" not in row


def test_list_json_with_links_matches_link_relations(kanban_home):
    ids = _make_graph(kanban_home)
    rows = json.loads(kc.run_slash("list --json --links"))
    by_id = {row["id"]: row for row in rows}
    assert len(by_id) == 3

    with kb.connect_closing() as conn:
        for task_id, row in by_id.items():
            assert row["parents"] == kb.parent_ids(conn, task_id)
            assert row["children"] == kb.child_ids(conn, task_id)

    assert by_id[ids["a"]]["parents"] == []
    assert by_id[ids["a"]]["children"] == sorted([ids["b"], ids["c"]])
    assert by_id[ids["b"]]["parents"] == [ids["a"]]
    assert by_id[ids["b"]]["children"] == [ids["c"]]
    assert by_id[ids["c"]]["parents"] == sorted([ids["a"], ids["b"]])
    assert by_id[ids["c"]]["children"] == []


def test_list_links_uses_one_bulk_query(kanban_home, monkeypatch):
    ids = _make_graph(kanban_home)

    def _forbidden(*_args, **_kwargs):
        raise AssertionError("per-task link lookup used by list --links")

    monkeypatch.setattr(kb, "parent_ids", _forbidden)
    monkeypatch.setattr(kb, "child_ids", _forbidden)
    monkeypatch.setattr(kb, "get_task", _forbidden)

    calls = []
    original = kb.task_links_bulk

    def _spy(conn, task_ids):
        calls.append(list(task_ids))
        return original(conn, task_ids)

    monkeypatch.setattr(kb, "task_links_bulk", _spy)

    rows = json.loads(kc.run_slash("list --json --links"))
    assert len(calls) == 1
    assert sorted(calls[0]) == sorted(ids.values())
    assert {row["id"] for row in rows} == set(ids.values())

"""``list``, ``show`` and ``boards list`` are pure reads: they write nothing to the store.

Soushi, 2026-12-03: every agent and harness must be able to read the Hermes Kanban, and only orchestrators
write. A read that writes defeats both halves: ``list`` used to run ``recompute_ready`` (a write txn
promoting ``todo`` cards) and the CLI auto-ran ``init_db`` first, so a delegate_task child was refused
``list`` ("cannot mutate"), a read-only store could not be listed, and every poll of a board panel
rewrote the board. Promotion stays with the writers that change a dependency and the dispatcher tick.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
from pathlib import Path

import pytest

from hermes_cli import kanban as kc
from hermes_cli import kanban_db as kb

B = "--board work "


@pytest.fixture
def board(tmp_path, monkeypatch):
    """A board ``work`` with a done parent and a ``todo`` child the parent no longer blocks: exactly the
    state a ``recompute_ready`` would promote, so any write by a read shows."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    kc.run_slash("boards create work")
    parent = re.search(r"(t_[a-f0-9]+)", kc.run_slash(B + "create 'parent'")).group(1)
    child = re.search(r"(t_[a-f0-9]+)", kc.run_slash(B + f"create 'child' --parent {parent}")).group(1)
    db = kb.kanban_db_path(board="work")
    raw = sqlite3.connect(db)
    raw.execute("UPDATE tasks SET status='done' WHERE id=?", (parent,))
    raw.commit()
    raw.close()
    return {"db": db, "dir": db.parent, "parent": parent, "child": child}


def _status(db: Path, task_id: str) -> str:
    raw = sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True)
    try:
        return raw.execute("SELECT status FROM tasks WHERE id=?", (task_id,)).fetchone()[0]
    finally:
        raw.close()


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_list_does_not_promote(board):
    rows = json.loads(kc.run_slash(B + "list --json"))
    assert [r["status"] for r in rows if r["id"] == board["child"]] == ["todo"]
    assert _status(board["db"], board["child"]) == "todo"


def test_reads_leave_the_db_and_the_folder_as_they_were(board):
    # The first read of a fully checkpointed WAL database creates SQLite's -shm/-wal sidecars (its read
    # protocol, not a data write); on a live store the writers keep them, so start from that state.
    kc.run_slash(B + "list --json")
    names = sorted(p.name for p in board["dir"].iterdir())
    dir_mtime = board["dir"].stat().st_mtime_ns
    db_sha, meta_sha = _sha(board["db"]), _sha(board["dir"] / "board.json")
    kc.run_slash(B + "list --json --links")
    kc.run_slash(B + f"show {board['child']} --json")
    kc.run_slash("boards list --json")
    assert sorted(p.name for p in board["dir"].iterdir()) == names
    assert board["dir"].stat().st_mtime_ns == dir_mtime
    assert _sha(board["db"]) == db_sha
    assert _sha(board["dir"] / "board.json") == meta_sha
    assert _status(board["db"], board["child"]) == "todo"


def test_a_delegated_child_can_list_and_show(board):
    from agent.delegation_context import delegated_child_context

    with delegated_child_context():
        rows = json.loads(kc.run_slash(B + "list --json"))
        shown = json.loads(kc.run_slash(B + f"show {board['child']} --json"))
        refused = kc.run_slash(B + f"comment {board['child']} 'a write'")
    assert {r["id"] for r in rows} == {board["parent"], board["child"]}
    assert shown["task"]["id"] == board["child"]
    assert "cannot mutate" in refused  # writes stay fenced


def test_reads_work_on_a_read_only_board(board):
    files = [p for p in board["dir"].iterdir()]
    try:
        for p in files:
            os.chmod(p, 0o444)
        os.chmod(board["dir"], 0o555)
        rows = json.loads(kc.run_slash(B + "list --json"))
        assert {r["id"] for r in rows} == {board["parent"], board["child"]}
        assert json.loads(kc.run_slash(B + f"show {board['parent']} --json"))["task"]["status"] == "done"
    finally:
        os.chmod(board["dir"], 0o755)
        for p in files:
            os.chmod(p, 0o644)


def test_a_writer_still_promotes(board):
    # A dependency change through a writer recomputes readiness, so the board does not depend on reads.
    kc.run_slash(B + f"unlink {board['parent']} {board['child']}")
    assert _status(board["db"], board["child"]) == "ready"


def test_the_kanban_list_tool_is_a_pure_read_too(board):
    # The orchestrator's model tool reads the same way as the CLI: no promotion, no write.
    from tools import kanban_tools as kt

    kc.run_slash(B + "list --json")  # sidecars exist, as on a live store
    db_sha = _sha(board["db"])
    out = json.loads(kt._handle_list({"board": "work", "limit": 10}))
    assert {t["id"] for t in out["tasks"]} == {board["parent"], board["child"]}
    assert [t["status"] for t in out["tasks"] if t["id"] == board["child"]] == ["todo"]
    assert out["promoted"] == 0
    assert _sha(board["db"]) == db_sha
    assert _status(board["db"], board["child"]) == "todo"

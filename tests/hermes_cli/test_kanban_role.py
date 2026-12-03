"""The Kanban role marker: orchestrators write, every other agent reads (Soushi, 2026-12-03).

``HERMES_KANBAN_ROLE`` marks a session ``orchestrator``, ``worker`` or ``reader``. A session with no
marker is ``unmarked``, and the rollout is progressive (Soushi, Q14): unmarked sessions write while
harnesses are still being configured (``kanban.unmarked_role: writer``, the default), then read only
once the owner flips it to ``reader``. A reader has the rights of a delegate_task child: the same
fence in ``kanban_db`` refuses every mutation, and the pure reads keep working.
"""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

import pytest

from hermes_cli import kanban as kc
from hermes_cli import kanban_db as kb

B = "--board work "


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A Hermes home with a board ``work`` holding one card, created before any role is set."""
    h = tmp_path / ".hermes"
    h.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(h))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    for var in ("HERMES_KANBAN_ROLE", "HERMES_KANBAN_DB", "HERMES_KANBAN_HOME", "HERMES_KANBAN_BOARD",
                "HERMES_DELEGATED_CHILD_CONTEXT"):
        monkeypatch.delenv(var, raising=False)
    kb.init_db()
    kc.run_slash("boards create work")
    card = re.search(r"(t_[a-f0-9]+)", kc.run_slash(B + "create 'seed'")).group(1)
    return {"home": h, "card": card}


def _unmarked_role(home: Path, value: str) -> None:
    (home / "config.yaml").write_text(f"kanban:\n  unmarked_role: {value}\n", encoding="utf-8")


def _role() -> dict:
    return json.loads(kc.run_slash("role --json"))


def _titles() -> set[str]:
    return {t["title"] for t in json.loads(kc.run_slash(B + "list --json"))}


def test_unmarked_writes_by_default(home):
    assert _role() == {"role": "unmarked", "source": "unmarked, kanban.unmarked_role=writer", "may_write": True}
    kc.run_slash(B + "create 'by an unmarked session'")
    assert "by an unmarked session" in _titles()


def test_a_reader_reads_but_cannot_write(home, monkeypatch):
    monkeypatch.setenv("HERMES_KANBAN_ROLE", "reader")
    assert _role()["role"] == "reader" and _role()["may_write"] is False
    out = kc.run_slash(B + "create 'by a reader'")
    assert "readers cannot mutate" in out
    assert _titles() == {"seed"}
    assert home["card"] in kc.run_slash(B + f"show {home['card']}")
    # The fence is in kanban_db, not only in the CLI: a direct call is refused too.
    with pytest.raises(PermissionError, match="readers cannot mutate"):
        with kb.connect_closing(board="work") as conn:
            kb.create_task(conn, title="direct", assignee=None)
    assert _titles() == {"seed"}


def test_a_reader_cannot_move_the_current_board(home, monkeypatch):
    before = kb.get_current_board()
    monkeypatch.setenv("HERMES_KANBAN_ROLE", "reader")
    assert "readers cannot mutate" in kc.run_slash("boards switch work")
    assert kb.get_current_board() == before


def test_the_flip_makes_unmarked_sessions_read_only_and_orchestrators_still_write(home, monkeypatch):
    _unmarked_role(home["home"], "reader")
    assert _role() == {"role": "reader", "source": "unmarked, kanban.unmarked_role=reader", "may_write": False}
    assert "readers cannot mutate" in kc.run_slash(B + "create 'unmarked after the flip'")
    monkeypatch.setenv("HERMES_KANBAN_ROLE", "orchestrator")
    assert _role()["role"] == "orchestrator"
    kc.run_slash(B + "create 'by the orchestrator'")
    assert _titles() == {"seed", "by the orchestrator"}


def test_a_dispatched_worker_keeps_writing_after_the_flip(home, monkeypatch):
    _unmarked_role(home["home"], "reader")
    monkeypatch.setenv("HERMES_KANBAN_DB", str(kb.kanban_db_path(board="work")))
    assert _role()["role"] == "worker"
    kc.run_slash(f"comment {home['card']} 'worker note'")
    assert "worker note" in kc.run_slash(B + f"show {home['card']}")


@pytest.mark.parametrize("value", ["orchestrateur", "admin", "writer"])
def test_an_unknown_role_reads_only(home, monkeypatch, value):
    monkeypatch.setenv("HERMES_KANBAN_ROLE", value)
    role = _role()
    assert role["role"] == "reader" and value in role["source"]
    assert "readers cannot mutate" in kc.run_slash(B + "create 'typo'")


@pytest.mark.parametrize("value", ["", "everyone", "READER "])
def test_the_switch_only_narrows_on_purpose(home, value):
    _unmarked_role(home["home"], value or "''")
    expected = "reader" if value.strip().lower() == "reader" else "unmarked"
    assert _role()["role"] == expected


def test_the_kanban_list_tool_works_for_a_reader(home, monkeypatch):
    from tools import kanban_tools as kt

    monkeypatch.setenv("HERMES_KANBAN_ROLE", "reader")
    out = json.loads(kt._handle_list({"board": "work", "limit": 10}))
    assert [t["title"] for t in out["tasks"]] == ["seed"]


# Every read keeps working for a reader (pm review of #5: connect() ran the schema and migration pass, a write,
# on the first access, so every read that went through connect() was refused). One case per read.
READ_COMMANDS = [
    "show {card}",
    "stats",
    "diagnostics",
    "diag",
    "attachments {card}",
    "log {card}",
    "runs {card}",
    "context {card}",
    "assignees",
    "notify-list",
    "list",
    "role",
]


def _fresh_process_cache():
    # A new process has not initialized the board yet: the first connect() is the one that migrated.
    kb._INITIALIZED_PATHS.clear()


@pytest.mark.parametrize("command", READ_COMMANDS)
def test_every_cli_read_works_for_a_reader(home, monkeypatch, command):
    _fresh_process_cache()
    monkeypatch.setenv("HERMES_KANBAN_ROLE", "reader")
    out = kc.run_slash(B + command.format(card=home["card"]))
    assert "readers cannot mutate" not in out, out
    assert "could not initialize" not in out, out
    assert "Traceback" not in out, out


@pytest.mark.parametrize("tool,args", [
    ("_handle_show", {"task_id": "{card}", "board": "work"}),
    ("_handle_list", {"board": "work", "limit": 10}),
    ("_handle_attachments", {"task_id": "{card}", "board": "work"}),
])
def test_every_read_tool_works_for_a_reader(home, monkeypatch, tool, args):
    from tools import kanban_tools as kt

    _fresh_process_cache()
    monkeypatch.setenv("HERMES_KANBAN_ROLE", "reader")
    out = json.loads(getattr(kt, tool)({k: v.format(card=home["card"]) if isinstance(v, str) else v for k, v in args.items()}))
    assert "error" not in out, out


def test_a_reader_connection_is_read_only_at_the_sqlite_level(home, monkeypatch):
    _fresh_process_cache()
    monkeypatch.setenv("HERMES_KANBAN_ROLE", "reader")
    conn = kb.connect(board="work")
    try:
        assert conn.execute("SELECT count(*) FROM tasks").fetchone()[0] == 1
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("UPDATE tasks SET title='raw write'")
    finally:
        conn.close()
    assert _titles() == {"seed"}


def test_a_reader_does_not_create_a_missing_board(home, monkeypatch):
    _fresh_process_cache()
    monkeypatch.setenv("HERMES_KANBAN_ROLE", "reader")
    with pytest.raises(PermissionError, match="does not exist yet"):
        kb.connect(board="nowhere")
    assert not kb.board_dir("nowhere").exists()


def test_set_model_is_refused_to_a_reader(home, monkeypatch):
    monkeypatch.setenv("HERMES_KANBAN_ROLE", "reader")
    before = kc.run_slash(B + f"show {home['card']} --json")
    out = kc.run_slash(B + f"set-model {home['card']} some-model")
    # A write: the CLI fails fast with the short message, not the fence's traceback.
    assert out.strip().startswith("kanban: readers cannot mutate"), out
    assert "Traceback" not in out and len(out.strip().splitlines()) == 1, out
    assert kc.run_slash(B + f"show {home['card']} --json") == before

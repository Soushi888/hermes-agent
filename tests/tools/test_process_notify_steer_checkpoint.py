"""The notify='steer' opt-in survives a checkpoint round trip (review round 1, finding 5).

A process armed with notify='steer' must come back armed after a restart; otherwise its completion silently
falls back to the end-of-turn queue.
"""
import json

from tools import process_registry as pr
from tools.process_registry import ProcessRegistry, ProcessSession


def test_notify_steer_is_a_checkpoint_field_defaulting_to_off():
    assert "notify_steer" in pr._CHECKPOINT_FIELDS
    assert pr._CHECKPOINT_DEFAULTS["notify_steer"] is False


def test_notify_steer_round_trips_through_the_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / "processes.json"
    monkeypatch.setattr(pr, "_checkpoint_path", lambda: path)
    registry = ProcessRegistry()
    armed = ProcessSession(id="proc_armed", command="make", task_id="t1", notify_on_complete=True)
    armed.notify_steer = True
    plain = ProcessSession(id="proc_plain", command="make", task_id="t1", notify_on_complete=True)
    registry._running[armed.id] = armed
    registry._running[plain.id] = plain

    registry._write_checkpoint()

    entries = {e["session_id"]: e for e in json.loads(path.read_text())}
    assert entries["proc_armed"]["notify_steer"] is True
    assert entries["proc_plain"]["notify_steer"] is False
    # Recovery rebuilds a session from exactly these fields (process_registry_checkpoint.recover_from_checkpoint).
    restored = ProcessSession(id="proc_armed", detached=True, **{
        f: entries["proc_armed"].get(f, pr._CHECKPOINT_DEFAULTS[f]) for f in pr._CHECKPOINT_FIELDS})
    assert restored.notify_steer is True
    legacy = {f: v for f, v in entries["proc_plain"].items() if f != "notify_steer"}
    assert ProcessSession(id="x", detached=True, **{
        f: legacy.get(f, pr._CHECKPOINT_DEFAULTS[f]) for f in pr._CHECKPOINT_FIELDS}).notify_steer is False

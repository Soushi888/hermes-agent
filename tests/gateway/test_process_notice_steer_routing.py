"""Routing of process completions armed with notify='steer' (gateway side) and the tool surface."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

# Importing run_agent and gateway.run up front: their import-time bootstrap must run at collection, not
# inside a test (the home-I/O guard refuses it there when this checkout lives under the real Hermes home).
import gateway.run
import run_agent
from gateway import process_notice_steer as pns
from gateway.process_notice_steer import steer_requested
from gateway.run_notifications import _watch_notification_metadata
from tools import terminal_tool as tt
from tools.process_registry import ProcessSession


class _RunningAgent:
    """An agent that accepts process notices mid-turn (and the user steer seam, as AIAgent has both)."""

    def __init__(self):
        self.steered = []

    def steer(self, text, *, ticket=None):
        return True

    def steer_process_notice(self, text, *, ticket=None):
        self.steered.append((ticket, text))
        return True


class _PlainRunningAgent:
    """An agent that only knows the user steer seam."""

    def steer(self, text):
        return True


def _evt(**extra):
    base = {"type": "completion", "session_id": "proc_1", "session_key": "agent:main:x"}
    base.update(extra)
    return base


def test_schema_accepts_steer_as_a_notify_value():
    notify = tt.TERMINAL_SCHEMA["parameters"]["properties"]["notify"]
    enums = [branch.get("enum") for branch in notify["anyOf"] if "enum" in branch]
    assert ["steer"] in enums
    assert "steer" in notify["description"]


def test_handler_maps_notify_steer_to_completion_plus_steer_flag(monkeypatch):
    seen = {}

    def fake_terminal_tool(**kwargs):
        seen.update(kwargs)
        return "{}"

    monkeypatch.setattr(tt, "terminal_tool", fake_terminal_tool)
    tt._handle_terminal({"command": "make", "background": True, "notify": "steer"}, task_id="t1")
    assert seen["notify_on_complete"] is True
    assert seen["notify_steer"] is True
    assert seen["watch_patterns"] is None


def test_plain_notify_true_does_not_arm_steer(monkeypatch):
    seen = {}
    monkeypatch.setattr(tt, "terminal_tool", lambda **kw: seen.update(kw) or "{}")
    tt._handle_terminal({"command": "make", "background": True, "notify": True}, task_id="t1")
    assert seen["notify_on_complete"] is True
    assert seen.get("notify_steer", False) is False


def test_process_session_defaults_to_no_steer():
    assert ProcessSession(id="p", command="x").notify_steer is False


def test_completion_event_carries_steer_mode_only_when_armed():
    armed = ProcessSession(id="p", command="make")
    armed.notify_steer = True
    plain = ProcessSession(id="p", command="make")
    watcher = {"session_key": "agent:main:x"}
    assert _steer_mode(armed, watcher) == "steer"
    assert _steer_mode(plain, watcher) == ""


def _steer_mode(session, watcher):
    from gateway.run_notifications import GatewayNotificationsMixin

    evt = GatewayNotificationsMixin._build_process_completion_event(watcher, session, "p")
    return evt.get("notify_mode", "")


def test_steer_gate_admits_only_steer_armed_process_completions():
    assert steer_requested(_evt(notify_mode="steer")) is True
    assert steer_requested(_evt()) is False  # notify=true
    assert steer_requested(_evt(notify_mode="")) is False
    assert steer_requested({"type": "delegation", "notify_mode": "steer"}) is False
    assert steer_requested({"type": "plugin", "notify_mode": "steer"}) is False


def test_steer_target_has_no_orphan_gate():
    """Finding 4: the gate is steer_requested + transfer_admitted_notice; no unused router remains."""
    assert not hasattr(pns, "steer_target")


def test_steer_notice_metadata_flags_the_admitted_event_only_when_armed():
    source = SimpleNamespace(platform=None)
    armed = _watch_notification_metadata(_evt(notify_mode="steer"), source)
    plain = _watch_notification_metadata(_evt(), source)
    assert armed.get("process_notice_steer") is True
    assert not plain.get("process_notice_steer")


@pytest.mark.parametrize("bad", ["", None, "STEER", "true"])
def test_unknown_notify_mode_values_never_steer(bad):
    assert steer_requested(_evt(notify_mode=bad)) is False



class _Lock:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _Live:
    def __init__(self):
        self.event_stream = SimpleNamespace(lock=_Lock())


class _Handle:
    execution_state = "running"
    execution_generation = 7


class _Admissions:
    def __init__(self, fresh=True):
        self.fresh = fresh
        self.steered = []
        self.reverted = []

    def steer(self, *, epoch, admission_id, generation):
        self.steered.append(admission_id)
        return ({"admission_id": admission_id}, self.fresh)

    def revert_steer(self, *, epoch, admission_id, generation):
        self.reverted.append(admission_id)


class _Authority:
    epoch = 1

    def __init__(self, agent):
        self.sessions = {"sid": _Live()}
        self.adopted = {"sid": (7, agent)} if agent is not None else {}
        self.executing = {"sid": 7}
        self.steer_transfers = {}

    def _handle(self, ref):
        return _Handle()


def _transfer(monkeypatch, agent, *, fresh=True):
    import asyncio
    from gateway import process_notice_steer as pns
    from gateway import session_persistence, session_runtime_workers

    adm = _Admissions(fresh)

    class _Store:
        admissions = adm

    async def _tracked(authority, write, **_kw):
        return write()

    monkeypatch.setattr(session_persistence, "authority_persistence", lambda _a: _Store())
    monkeypatch.setattr(session_runtime_workers, "tracked_write", _tracked)
    authority = _Authority(agent)
    ref = SimpleNamespace(session_id="sid")
    ok = asyncio.run(pns.transfer_admitted_notice(authority, ref, "adm-9", "build done"))
    return ok, adm, authority


def test_transfer_into_running_turn_hands_notice_to_agent_with_ticket(monkeypatch):
    agent = _RunningAgent()
    ok, adm, authority = _transfer(monkeypatch, agent)
    assert ok is True
    assert agent.steered == [("adm-9", "build done")]
    assert adm.steered == ["adm-9"] and adm.reverted == []
    assert authority.steer_transfers["sid"][1]["adm-9"] is True


def test_transfer_with_no_running_agent_leaves_row_queued_untouched(monkeypatch):
    ok, adm, _ = _transfer(monkeypatch, None)
    assert ok is False
    assert adm.steered == [] and adm.reverted == []  # idle: the row runs as a normal turn


def test_transfer_to_agent_without_process_seam_never_touches_the_row(monkeypatch):
    ok, adm, _ = _transfer(monkeypatch, _PlainRunningAgent())
    assert ok is False
    assert adm.steered == []


# ---- Review round 1: fold across notify modes (finding 2) and the persisted opt-in (finding 2 support) --------

import json


def _queued_completion(*, steer: bool):
    descriptor = {"notification_category": "result", "identities": []}
    if steer:
        descriptor["process_notice_steer"] = True
    return SimpleNamespace(
        admission_id="a-tail", status="queued", principal_id="automation:agent:main:x",
        request_id=json.dumps(["completion", "proc_0", "e0"]),
        payload={"local_automation_v1": descriptor}, _steer=steer)


def _patch_waiting_queue(monkeypatch, tail):
    import gateway.session_automation as sa
    import gateway.session_authority as sauth
    import gateway.session_detached as sdet

    monkeypatch.setattr(sdet, "route_entry", lambda _a, _k: SimpleNamespace(session_key="agent:main:x"))
    monkeypatch.setattr(sa, "_route_owner", lambda _a, _e: "sid")
    store = SimpleNamespace(admissions=SimpleNamespace(list=lambda **_kw: [tail]))
    monkeypatch.setattr(sa, "authority_persistence", lambda _a: store)
    monkeypatch.setattr(sauth, "admission_row", lambda row: {
        "admission_id": row.admission_id, "request_id": row.request_id, "payload": row.payload,
        "principal_id": row.principal_id})


def _waiting(monkeypatch, *, waiting_steer: bool, evt: dict):
    import gateway.session_automation as sa

    _patch_waiting_queue(monkeypatch, _queued_completion(steer=waiting_steer))
    event = SimpleNamespace(text="new result", metadata={})
    return sa._waiting_completion(SimpleNamespace(), evt, event)


def test_notify_true_completion_never_folds_into_a_steer_armed_waiting_row(monkeypatch):
    """Finding 2: a queued notify=true completion must not be steered as part of a steer-armed row."""
    assert _waiting(monkeypatch, waiting_steer=True, evt=_evt()) is None


def test_steer_armed_completion_never_folds_into_a_notify_true_waiting_row(monkeypatch):
    assert _waiting(monkeypatch, waiting_steer=False, evt=_evt(notify_mode="steer")) is None


def test_steer_armed_completion_folds_into_a_steer_armed_waiting_row(monkeypatch):
    assert _waiting(monkeypatch, waiting_steer=True, evt=_evt(notify_mode="steer")) is not None


def test_plain_completion_still_folds_into_a_plain_waiting_row(monkeypatch):
    assert _waiting(monkeypatch, waiting_steer=False, evt=_evt()) is not None


def test_steer_opt_in_is_an_admissible_persisted_automation_key():
    """The fold reads the opt-in from the stored row, so the key must survive snapshot validation."""
    import gateway.session_automation as sa
    from persistence.core.errors import AuthorityRefusal

    assert "process_notice_steer" in sa._AUTOMATION_METADATA
    helper = getattr(sa, "automation_steer_metadata", None)
    assert helper is not None
    assert helper({"process_notice_steer": True}) == {"process_notice_steer": True}
    assert helper({}) == {}
    with pytest.raises(AuthorityRefusal):
        helper({"process_notice_steer": "yes"})


def test_steer_armed_watch_metadata_passes_the_automation_admission_gate():
    """snapshot_automation refuses any event metadata key outside _AUTOMATION_METADATA (invalid_params)."""
    import gateway.session_automation as sa

    meta = _watch_notification_metadata(_evt(notify_mode="steer"), SimpleNamespace(platform=None))
    assert set(meta) - sa._AUTOMATION_METADATA == set()

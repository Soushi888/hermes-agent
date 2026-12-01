"""Mid-turn delivery of background-process completions armed with ``notify='steer'``.

Opt-in per process (the terminal tool's ``notify='steer'``). When the owning session's agent is running a
turn, the completion is handed to the turn through ``agent.steer_process_notice`` at the next tool-batch
boundary, under the BACKGROUND PROCESS NOTICE marker: tool-output-grade data, never the user marker. When the
agent is idle the completion is queued exactly like ``notify=true`` (a new turn).

Only a ``completion`` event that the process armed with ``notify_mode == 'steer'`` may take this path. Plugin
events, delegation completions, heartbeats, and every other internal synthetic event keep queueing.
"""
from __future__ import annotations

import logging
from functools import partial
from typing import Any

logger = logging.getLogger(__name__)

STEER_MODE = "steer"


def steer_requested(evt: Any) -> bool:
    """True only for a process completion the process armed with ``notify='steer'``."""
    return isinstance(evt, dict) and evt.get("type") == "completion" and evt.get("notify_mode") == STEER_MODE


def steer_target(evt: Any, running_agent: Any) -> str:
    """``"steer"`` when a steer-armed completion meets a running agent that takes process notices;
    ``"queue"`` otherwise (idle, no seam, or not steer-armed)."""
    if not steer_requested(evt) or running_agent is None:
        return "queue"
    return "steer" if callable(getattr(running_agent, "steer_process_notice", None)) else "queue"


async def transfer_admitted_notice(authority: Any, ref: Any, admission_id: str, text: str) -> bool:
    """Transfer an already-admitted (queued) process-notice row into the running claim's turn.

    Mirrors ``gateway.session_queued_controls.steer_queued`` but for the gateway's own automation row, which
    needs no actor authorization and carries the process-notice kind to the agent. Returns True when the
    agent took the text; the row then reads as started until the claim's settlement decides it (withdrawn
    back to its queue place if no drain consumed it). False leaves the row queued, to run as a normal turn.
    """
    from gateway.session_persistence import authority_persistence
    from gateway.session_queued_controls import _receiving_agent, _register, _unregister
    from gateway.session_runtime_workers import tracked_write
    from persistence.core.errors import AuthorityRefusal

    session_id = ref.session_id
    handle = authority._handle(ref)
    if handle.execution_state != "running":
        return False
    generation = handle.execution_generation
    live = authority.sessions.get(session_id)
    if live is None:
        return False
    with live.event_stream.lock:
        agent = _receiving_agent(authority, session_id, generation)
        if agent is None or not callable(getattr(agent, "steer_process_notice", None)):
            return False  # refused before the row is touched: it stays queued and runs in FIFO order
        _register(authority, session_id, generation, admission_id)
    admissions = authority_persistence(authority).admissions
    try:
        _committed, fresh = await tracked_write(authority, partial(
            admissions.steer, epoch=authority.epoch, admission_id=admission_id, generation=generation))
    except AuthorityRefusal:
        with live.event_stream.lock:
            _unregister(authority, session_id, generation, admission_id)
        return False
    if not fresh:
        return False
    with live.event_stream.lock:
        entry = authority.steer_transfers.get(session_id)
        delivered = False
        if (entry is not None and entry[0] == generation
                and _receiving_agent(authority, session_id, generation) is agent):
            # Ticketed by its admission id: settlement withdraws exactly it if no drain consumed it.
            delivered = bool(agent.steer_process_notice(text, ticket=admission_id))
            entry[1][admission_id] = delivered
    if not delivered:
        await tracked_write(authority, partial(
            admissions.revert_steer, epoch=authority.epoch, admission_id=admission_id, generation=generation))
        with live.event_stream.lock:
            _unregister(authority, session_id, generation, admission_id)
        logger.info("Process notice steer not taken by the running turn; admission %s stays queued", admission_id)
    return delivered

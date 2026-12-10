"""Render on RenderBoy: render_on_renderboy, check_render and get_render_result.

The addon holds the RenderBoy token and does every request to RenderBoy, on
worker threads so Blender's main thread never waits on the network. Its socket
commands only start work or say where it is (renderboy_submit, renderboy_check,
renderboy_fetch), so this module does the waiting: it asks again every second,
with progress notifications, and stops well inside the client's tool timeout.

Errors come back as RenderBoy's own {code, message, fix}, unchanged, whether
RenderBoy or the addon raised them.
"""

import asyncio
import json
import time
import uuid
from typing import Any, Awaitable, Callable

from .generation import MAX_CALL_S

FINAL_STATES = ("done", "failed", "cancelled")
SUBMISSION_PREFIX = "rbsub_"
POLL_INTERVAL_S = 1.0
# Addons from this protocol on have RenderBoy.
RENDERBOY_PROTOCOL = 20

UNAVAILABLE = ("RenderBoy is switched off. Ask the user to tick Render on RenderBoy in the MCP for Blender sidebar "
               "in Blender (press N in the 3D Viewport) and click Connect with RenderBoy.")

Send = Callable[[str, dict], Any]
Progress = Callable[[float, float], Awaitable[None]]


class RenderBoyError(Exception):
    """A failure with RenderBoy's {code, message, fix}, relayed as is."""

    def __init__(self, fields: dict):
        super().__init__(fields.get("message") or fields.get("code"))
        self.fields = fields


def _relay(result: Any) -> dict:
    if not isinstance(result, dict):
        raise RenderBoyError({"code": "BAD_RESPONSE", "message": f"Unexpected reply from Blender: {result!r}",
                              "fix": "Update the Blender addon and try again."})
    if isinstance(result.get("error"), dict):
        raise RenderBoyError(result["error"])
    return result


def new_idempotency_key() -> str:
    """One per render_on_renderboy call: a retry inside the call never buys a second job."""
    return "mcp-" + uuid.uuid4().hex


def next_step(job: dict) -> str:
    state = job.get("state")
    job_id = job.get("job_id")
    if state == "done":
        return f'Call get_render_result(job_id="{job_id}") once to download the frames into Blender.'
    if state in ("failed", "cancelled"):
        fix = (job.get("error") or {}).get("fix")
        frames = " get_render_result downloads the frames it stored." if job.get("frames_done") else ""
        return (f"Tell the user what error.message says and do what error.fix says: {fix}" if fix
                else "Tell the user.") + frames
    return f'Call check_render(job_id="{job_id}") to keep following it. Never start another render to check it.'


def render_reply(payload: dict) -> str:
    return json.dumps(payload, indent=2)


def error_reply(error: RenderBoyError) -> str:
    return render_reply({"error": error.fields})


async def _wait(send: Send, command: str, params: dict, done: Callable[[dict], bool], wait_seconds: float,
                progress: Progress | None, sleep, clock, first: dict | None = None) -> tuple[bool, dict]:
    """Ask `command` every POLL_INTERVAL_S until `done` or out of time. (finished, last reply)."""
    start = clock()
    reply = first if first is not None else _relay(send(command, params))
    while not done(reply):
        elapsed = clock() - start
        if elapsed + POLL_INTERVAL_S > wait_seconds:
            return False, reply
        if progress:
            try:
                await progress(elapsed, wait_seconds)
            except Exception:
                pass
        await sleep(POLL_INTERVAL_S)
        reply = _relay(send(command, params))
    return True, reply


async def submit(send: Send, frames: str | None, gpus: int | None, max_spend_usd: float | None,
                 wait_seconds: float = MAX_CALL_S, progress: Progress | None = None,
                 sleep=asyncio.sleep, clock=time.monotonic) -> dict:
    """Start one render and wait until RenderBoy has its job (the scene packed
    and uploaded). Returns {"job": ...}, or {"submission": ...} if the upload
    outlasts the call."""
    params = {"frames": frames, "gpus": gpus, "max_spend_usd": max_spend_usd,
              "idempotency_key": new_idempotency_key()}
    first = _relay(send("renderboy_submit", params))
    finished, reply = await _wait(send, "renderboy_check", {"job_id": first.get("submission")},
                                  lambda r: bool(r.get("job")), wait_seconds, progress, sleep, clock, first)
    if finished:
        return {"job": reply["job"]}
    return {k: v for k, v in reply.items() if v is not None}


async def follow(send: Send, job_id: str, wait_seconds: float, progress: Progress | None = None,
                 sleep=asyncio.sleep, clock=time.monotonic) -> dict:
    """The job once its state changes or ends, or after wait_seconds: the
    long poll of GET /v1/jobs/{id}?wait_seconds=, done here so Blender
    doesn't hold its main thread on it."""
    first = _relay(send("renderboy_check", {"job_id": job_id}))
    seen: dict = {}

    def changed(reply: dict) -> bool:
        job = reply.get("job")
        if not job:
            return False
        if job.get("state") in FINAL_STATES:
            return True
        if "state" not in seen:
            seen["state"] = job.get("state")
            return False
        return job.get("state") != seen["state"]

    if wait_seconds <= 0:
        return first
    _done, reply = await _wait(send, "renderboy_check", {"job_id": job_id}, changed, wait_seconds, progress,
                               sleep, clock, first)
    return reply


async def fetch(send: Send, job_id: str, wait_seconds: float = MAX_CALL_S, progress: Progress | None = None,
                sleep=asyncio.sleep, clock=time.monotonic) -> tuple[bool, dict]:
    """Download the job's files into Blender. (finished, the addon's reply).
    The addon opens the result in the reply that first sees it finished."""
    finished, reply = await _wait(send, "renderboy_fetch", {"job_id": job_id},
                                  lambda r: r.get("state") in ("done", "failed"), wait_seconds, progress, sleep,
                                  clock)
    if reply.get("state") == "failed" and isinstance(reply.get("error"), dict):
        raise RenderBoyError(reply["error"])
    return finished, reply

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import multiprocessing
import os
import signal
import weakref
from collections import deque
from multiprocessing.shared_memory import SharedMemory
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from vllm.distributed.device_communicators.shm_broadcast import MessageQueue
from vllm.v1.executor.multiproc_executor import MultiprocExecutor, WorkerProc
from vllm.v1.outputs import DraftTokenIds


class _ExitWorkerLoop(RuntimeError):
    pass


class _RpcPayload:
    pass


class _PayloadLifetimeCheckingQueue:
    def __init__(self) -> None:
        self.payload_ref: weakref.ReferenceType[_RpcPayload] | None = None
        self.dequeue_count = 0

    def dequeue(self, *, indefinite: bool):
        assert indefinite
        self.dequeue_count += 1
        if self.dequeue_count == 1:
            payload = _RpcPayload()
            self.payload_ref = weakref.ref(payload)
            return "consume", (payload,), {}, None

        assert self.payload_ref is not None
        assert self.payload_ref() is None
        raise _ExitWorkerLoop


def test_worker_rpc_payload_released_before_next_dequeue():
    queue = _PayloadLifetimeCheckingQueue()
    worker_proc: Any = WorkerProc.__new__(WorkerProc)
    worker_proc.rpc_broadcast_mq = queue
    worker_proc.rank = 0
    worker_proc.worker = SimpleNamespace(consume=lambda payload: payload)
    worker_proc.handle_output = lambda output: None
    with pytest.raises(_ExitWorkerLoop):
        worker_proc.worker_busy_loop()

    assert queue.dequeue_count == 2


def test_execute_worker_rpc_returns_worker_exception():
    def fail():
        raise RuntimeError("test error")

    worker_proc: Any = WorkerProc.__new__(WorkerProc)
    worker_proc.rank = 0
    worker_proc.worker = SimpleNamespace(fail=fail)
    outputs: list[Any] = []
    worker_proc.handle_output = outputs.append
    worker_proc._execute_worker_rpc(("fail", (), {}, None))

    assert len(outputs) == 1
    assert isinstance(outputs[0], RuntimeError)
    assert str(outputs[0]) == "test error"


@pytest.mark.parametrize("stalled", [False, True])
@pytest.mark.parametrize(
    "method,result",
    [
        ("take_draft_token_ids", DraftTokenIds(["req"], [[1, 2, 3]])),
        ("execute_dummy_batch", None),
    ],
)
def test_model_rpc_uses_execute_model_timeout(monkeypatch, method, result, stalled):
    """A wedged model RPC must not block EngineCore forever. For
    execute_dummy_batch this is an idle DP rank stuck in a collective with a
    hung peer."""
    monkeypatch.setenv("VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS", "7")

    def dequeue(*, timeout=None):
        assert timeout is not None and 0 < timeout <= 7
        if stalled:
            raise TimeoutError
        return WorkerProc.ResponseStatus.SUCCESS, result

    executor: Any = MultiprocExecutor.__new__(MultiprocExecutor)
    executor.is_failed = False
    executor.output_rank = 1
    executor.futures_queue = deque()
    executor.rpc_broadcast_mq = SimpleNamespace(enqueue=lambda payload: None)
    executor.response_mqs = [
        SimpleNamespace(dequeue=lambda **_: (WorkerProc.ResponseStatus.SUCCESS, None)),
        SimpleNamespace(dequeue=dequeue),
    ]

    if stalled:
        with pytest.raises(TimeoutError, match=f"{method} timed out"):
            getattr(executor, method)()
    else:
        assert getattr(executor, method)() is result


def test_execute_worker_rpc_feeds_watchdog():
    """Verify the watchdog is fed immediately before and after each RPC."""

    def ok():
        calls.append("rpc")

    worker_proc: Any = WorkerProc.__new__(WorkerProc)
    worker_proc.rank = 0
    worker_proc.worker = SimpleNamespace(ok=ok)
    worker_proc.handle_output = lambda output: None
    calls: list[str] = []
    watchdog = MagicMock()
    watchdog.feed.side_effect = lambda: calls.append("feed")

    with patch(
        "vllm.v1.executor.multiproc_executor.get_watch_dog",
        return_value=watchdog,
    ):
        worker_proc._execute_worker_rpc(("ok", (), {}, None))

    assert calls == ["feed", "rpc", "feed"]


def _ignore_termination(ready):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    ready.set()
    signal.pause()


def test_killed_worker_is_reaped_before_executor_returns(monkeypatch):
    # poll()/exitcode can themselves reap a zombie. Ask the OS directly.
    ctx = multiprocessing.get_context("spawn")
    ready = ctx.Event()
    worker = ctx.Process(target=_ignore_termination, args=(ready,))
    monkeypatch.setenv("VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS", "0")
    worker.start()
    try:
        assert ready.wait(120)
        pid = worker.pid
        assert pid is not None
        MultiprocExecutor._ensure_worker_termination([worker])
        with pytest.raises(ChildProcessError):
            os.waitpid(pid, os.WNOHANG)
        assert worker.exitcode == -signal.SIGKILL
    finally:
        if worker.is_alive():
            worker.kill()
        worker.join(timeout=5)
        worker.close()


@pytest.mark.parametrize("fixed", [True, False])
def test_rpc_ring_name_lifetime(fixed):
    writer = MessageQueue(1, 1, max_chunk_bytes=1024, max_chunks=2)
    handle = writer.export_handle()
    reader = MessageQueue.create_from_handle(handle, 0)
    try:
        writer.wait_until_ready(unlink_after_attach=fixed)
        reader.wait_until_ready()
        assert handle.buffer_handle is not None
        name = handle.buffer_handle[-1]
        if fixed:
            with pytest.raises(FileNotFoundError):
                SharedMemory(name=name).close()
        else:
            SharedMemory(name=name).close()
        writer.enqueue("still mapped")
        assert reader.dequeue(timeout=5) == "still mapped"
    finally:
        reader.shutdown()
        writer.shutdown()


def test_rejoin_off_by_default(monkeypatch):
    from vllm.v1.executor import tp_rejoin

    monkeypatch.delenv("HUST_EXPERIMENTAL_TP2_REJOIN", raising=False)
    assert not tp_rejoin.enabled()
    monkeypatch.setenv("HUST_EXPERIMENTAL_TP2_REJOIN", "1")
    assert tp_rejoin.enabled()


@pytest.mark.parametrize(
    "method,failed,prior,eligible",
    [
        ("execute_model", [1], 0, True),
        ("execute_model", [1], 1, True),
        ("execute_model", [1], 2, False),
        ("execute_model", [0], 0, False),
        ("execute_model", [0, 1], 0, False),
        ("execute_model", [], 0, False),
        ("compile_or_warm_up_model", [1], 0, False),
    ],
)
def test_rejoin_requires_single_peer_at_completed_rpc(method, failed, prior, eligible):
    from vllm.v1.executor import tp_rejoin

    state = tp_rejoin.State(multiprocessing.get_context("spawn").Lock())
    state.generation = prior
    state.before("initialize_from_config", ([None, None],))
    state.after("initialize_from_config", [], [])
    state.before(method, ())
    if eligible:
        with pytest.raises(tp_rejoin.RankFailure, match="rank 1"):
            state.after(method, failed, ["rank 1: failure"])
    else:
        state.after(method, failed, [])
    assert state.repairing == eligible
    assert not state.busy


def test_rejoin_rejects_overlap_and_late_dispatch():
    from vllm.v1.executor.tp_rejoin import State

    state = State(multiprocessing.get_context("spawn").Lock())
    state.before("initialize_from_config", ([None, None],))
    with pytest.raises(RuntimeError, match="pipelined"):
        state.before("execute_model", ())
    state.after("initialize_from_config", [], [])
    state.lost = True
    with pytest.raises(RuntimeError, match="peer lost"):
        state.before("execute_model", ())


def test_rejoin_shutdown_tracks_the_new_input_queue():
    from vllm.v1.executor.tp_rejoin import InputQueue

    first, second, late = [MessageQueue(1, 1, max_chunk_bytes=4096) for _ in range(3)]
    queue = InputQueue(first)
    # The platform may retain a bound shutdown method from before replacement.
    notify_death = queue.shutdown
    queue.replace(second)
    assert first.shutting_down and not second.shutting_down
    notify_death()
    assert second.shutting_down
    with pytest.raises(RuntimeError, match="shutting down"):
        queue.replace(late)
    assert late.shutting_down

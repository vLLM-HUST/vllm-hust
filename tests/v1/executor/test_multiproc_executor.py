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


def test_cpu_preload_is_opt_in_and_bounded(monkeypatch):
    from vllm.v1.executor import tp_rejoin as tp

    ex = MagicMock()
    ex.rejoin = tp.State(multiprocessing.get_context("spawn").Lock())
    monkeypatch.delenv("HUST_TP2_CPU_PRELOAD", raising=False)
    with patch.object(WorkerProc, "make_worker_process") as spawn:
        tp.start_preloads(ex)
        spawn.assert_not_called()
        monkeypatch.setenv("HUST_TP2_CPU_PRELOAD", "1")
        spawn.side_effect = [MagicMock(), MagicMock()]
        tp.start_preloads(ex)
        assert len(ex.rejoin.preloads) == tp.RESTART_LIMIT == 2
        for call in spawn.call_args_list:
            assert call.kwargs["defer_device"]
            assert call.kwargs["input_shm_handle"] is None
            assert call.kwargs["distributed_init_method"] == ""
        first, spare = ex.rejoin.preloads.copy()
        first.ready_pipe.recv.return_value = ("CPU_READY", first.proc.pid, 0.0)
        assert tp.take_preload(ex.rejoin, "cfg", "new", "handle") is first
        first.death_writer.send.assert_called_once_with(("cfg", "new", "handle"))
        tp.stop_preloads(ex)
        tp.stop_preloads(ex)
        ex._ensure_worker_termination.assert_called_once_with([spare.proc])
        spare.death_writer.close.assert_called_once()
        spare.ready_pipe.close.assert_called_once()
        first.death_writer.close.assert_not_called()
        assert tp.take_preload(ex.rejoin, "cfg", "next", "other") is None


def test_cpu_preload_exit_before_activation():
    from vllm.v1.executor import tp_rejoin as tp

    state = tp.State(multiprocessing.get_context("spawn").Lock())
    dead = MagicMock()
    dead.proc.is_alive.return_value = False
    state.preloads.append(dead)
    assert tp.take_preload(state, "cfg", "new", "handle") is None
    dead.death_writer.send.assert_not_called()
    dead.ready_pipe.close.assert_called_once()
    dead.proc.join.assert_called_once()


def test_cpu_preload_ambiguous_handoff_aborts():
    from vllm.v1.executor import tp_rejoin as tp

    state = tp.State(multiprocessing.get_context("spawn").Lock())
    slot = MagicMock()
    slot.ready_pipe.recv.return_value = ("CPU_READY", slot.proc.pid, 0.0)
    slot.death_writer.send.side_effect = BrokenPipeError
    state.preloads.append(slot)
    with (
        patch.object(MultiprocExecutor, "_ensure_worker_termination") as stop,
        pytest.raises(BrokenPipeError),
    ):
        tp.take_preload(state, "cfg", "new", "handle")
    stop.assert_called_once_with([slot.proc])
    assert not state.preloads


def test_cpu_preload_parent_eof_no_worker(monkeypatch):
    import torch

    from vllm.v1.executor import tp_rejoin as tp

    reader = MagicMock()
    reader.recv.side_effect = EOFError
    monkeypatch.setattr(torch, "npu", None, raising=False)
    with patch.object(WorkerProc, "worker_main") as main:
        tp.wait_for_handoff(death_pipe=reader, ready_pipe=MagicMock())
        main.assert_not_called()


def test_cpu_preload_replaces_placeholder_before_start(monkeypatch):
    import torch

    from vllm.v1.executor import tp_rejoin as tp

    reader = MagicMock()
    ready = MagicMock()
    reader.recv.return_value = ("final", "fresh", "new")
    monkeypatch.setattr(torch, "npu", None, raising=False)
    with patch.object(WorkerProc, "worker_main") as main:
        tp.wait_for_handoff(
            death_pipe=reader,
            ready_pipe=ready,
            distributed_init_method="",
            input_shm_handle=None,
        )
        main.assert_called_once_with(
            death_pipe=reader,
            ready_pipe=ready,
            vllm_config="final",
            distributed_init_method="fresh",
            input_shm_handle="new",
        )


def test_cpu_preload_rejects_initialized_accelerator(monkeypatch):
    import torch

    from vllm.v1.executor import tp_rejoin as tp

    reader = MagicMock()
    monkeypatch.setattr(
        torch, "npu", SimpleNamespace(is_initialized=lambda: True), raising=False
    )
    with pytest.raises(RuntimeError, match="initialized NPU"):
        tp.wait_for_handoff(death_pipe=reader)
    reader.recv.assert_not_called()


def test_cpu_preload_does_not_accept_another_process():
    from vllm.v1.executor import tp_rejoin as tp

    state = tp.State(multiprocessing.get_context("spawn").Lock())
    slot = MagicMock()
    slot.proc.pid = 12
    slot.ready_pipe.recv.return_value = ("CPU_READY", 13, 0.0)
    state.preloads.append(slot)
    with (
        patch.object(MultiprocExecutor, "_ensure_worker_termination") as stop,
        pytest.raises(RuntimeError, match="acknowledgement"),
    ):
        tp.take_preload(state, "cfg", "new", "handle")
    slot.death_writer.send.assert_not_called()
    stop.assert_called_once_with([slot.proc])


def test_import_ahead_requires_all_three_switches(monkeypatch):
    from vllm.v1.executor import tp_rejoin as tp

    names = (
        "HUST_EXPERIMENTAL_TP2_REJOIN",
        "HUST_TP2_CPU_PRELOAD",
        "HUST_TP2_IMPORT_AHEAD",
    )
    for mask in range(8):
        for i, name in enumerate(names):
            monkeypatch.setenv(name, str((mask >> i) & 1))
        assert tp.import_ahead() is (mask == 7)


def test_retirement_distinguishes_signal_from_parent_loss():
    from vllm.v1.executor import tp_rejoin as tp

    worker = SimpleNamespace(_retire_after_shutdown=False)
    source = MagicMock()
    reader = tp.RetirementPipe(source, worker)
    source.recv.side_effect = [EOFError(), "RETIRE", tp.Control.RETIRE]
    with pytest.raises(EOFError):
        reader.recv()
    assert not worker._retire_after_shutdown
    assert reader.recv() == "RETIRE"
    assert not worker._retire_after_shutdown
    with pytest.raises(EOFError):
        reader.recv()
    assert worker._retire_after_shutdown


def test_import_ahead_rejects_device_before_ready(monkeypatch):
    import torch

    from vllm.v1.executor import tp_rejoin as tp

    npu = MagicMock()
    npu.is_initialized.side_effect = [False, True]
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    reader = MagicMock()
    writer = MagicMock()
    with (
        patch.object(tp, "import_ahead", return_value=True),
        patch("importlib.import_module"),
        pytest.raises(RuntimeError, match="initialized NPU"),
    ):
        tp.wait_for_handoff(death_pipe=reader, ready_pipe=writer)
    reader.recv.assert_not_called()
    writer.send.assert_not_called()
    assert "_HUST_IMPORTING_TP2_CPU" not in os.environ


def test_import_ahead_handoff_uses_resolved_layout(monkeypatch):
    import torch

    from vllm.v1.executor import tp_rejoin as tp

    monkeypatch.setattr(torch, "npu", MagicMock(), raising=False)
    torch.npu.is_initialized.return_value = False
    reader = MagicMock()
    reader.recv.return_value = ("resolved", "url", "queue")
    with (
        patch.object(tp, "import_ahead", return_value=True),
        patch.object(tp, "_import_worker_modules") as imports,
        patch("vllm.utils.gc_utils.freeze_gc_heap") as freeze,
        patch.object(WorkerProc, "worker_main") as main,
    ):
        tp.wait_for_handoff(death_pipe=reader, ready_pipe=MagicMock())
    imports.assert_called_once()
    freeze.assert_called_once()
    args = main.call_args.kwargs
    assert args["vllm_config"] == "resolved" and args["input_shm_handle"] == "queue"
    assert "_HUST_IMPORTING_TP2_CPU" not in os.environ

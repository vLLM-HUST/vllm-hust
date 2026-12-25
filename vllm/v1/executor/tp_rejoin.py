# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experimental single-node, eager, stateless Ascend pooling TP2 repair."""

import contextlib
import os
import threading
import time
from enum import Enum, auto

from vllm.config import set_current_vllm_config
from vllm.logger import init_logger

log = init_logger(__name__)


class Control(Enum):
    # A public collective_rpc method name must never be able to rebind queues.
    REBIND = auto()
    RETIRE = auto()


RESTART_LIMIT = 2
REPAIR_TIMEOUT = 155


class RankFailure(RuntimeError):
    pass


def enabled():
    return os.environ.get("HUST_EXPERIMENTAL_TP2_REJOIN") == "1"


def import_ahead():
    return (
        enabled()
        and os.environ.get("HUST_TP2_CPU_PRELOAD") == "1"
        and os.environ.get("HUST_TP2_IMPORT_AHEAD") == "1"
    )


def prepare(ex, lock):
    from . import multiproc_executor as mp

    cfg = ex.vllm_config
    p = cfg.parallel_config
    if not (
        ex.world_size == ex.local_world_size == p.tensor_parallel_size == 2
        and p.data_parallel_size == p.pipeline_parallel_size == 1
        and p.nnodes_within_dp == 1
        and cfg.device_config.device_type == "npu"
        and getattr(cfg.model_config.hf_config, "model_type", None) == "bert"
        and cfg.model_config.runner_type == "pooling"
        and cfg.model_config.enforce_eager
        and not cfg.scheduler_config.async_scheduling
        and cfg.max_concurrent_batches == 1
        and not cfg.cache_config.enable_prefix_caching
        and not cfg.kv_transfer_config
        and not cfg.ec_transfer_config
        and not cfg.lora_config
        and mp.get_mp_context().get_start_method() == "spawn"
    ):
        raise ValueError(
            "TP2 rejoin needs Ascend BERT, synchronous eager pooling and spawn"
        )
    ex.rejoin = State(lock)
    log.info("REJOIN enabled")


class InputQueue:
    """The death monitor captures this identity before the first RPC."""

    def __init__(self, queue):
        self.queue = queue
        self.guard = threading.Lock()
        self.closed = False

    def replace(self, queue):
        with self.guard:
            if self.closed:
                queue.shutdown()
                raise RuntimeError("worker already shutting down")
            self.queue.shutdown()
            self.queue = queue

    def shutdown(self):
        with self.guard:
            self.closed = True
            self.queue.shutdown()

    def dequeue(self, *args, **kwargs):
        return self.queue.dequeue(*args, **kwargs)

    def wait_until_ready(self):
        self.queue.wait_until_ready()


class State:
    def __init__(self, lock):
        self.lock = lock
        self.preloads: list = []
        self.generation = 0
        self.busy = False
        self.repairing = False
        self.init_args = None
        self.warm = False
        self.lost = False
        self.guard = threading.Lock()

    def before(self, method, args):
        with self.guard:
            if self.lost:
                raise RuntimeError("TP peer lost before dispatch")
            if self.busy:
                raise RuntimeError("pipelined RPCs not supported in TP2 rejoin")
            self.busy = True
        if method == "initialize_from_config":
            self.init_args = args
        if method == "compile_or_warm_up_model":
            self.warm = True

    def after(self, method, failed, errors):
        with self.guard:
            self.busy = False
            if (
                failed == [1]
                and method == "execute_model"
                and self.generation < RESTART_LIMIT
                and not self.repairing
                and self.init_args
            ):
                self.repairing = True
                raise RankFailure("Worker RPC failed: " + "; ".join(errors))

    def death(self, ex, workers, died):
        with self.guard:
            if workers is not ex.workers or self.repairing:
                return True
            if (
                not self.busy
                and self.init_args
                and self.generation < RESTART_LIMIT
                and list(died) == [workers[1].proc.sentinel]
                and workers[0].proc.is_alive()
                and ex.failure_callback
            ):
                self.lost = True
                self.repairing = True
                ex.failure_callback()
                return True
            return False


def rebind(proc, handle, rendezvous):
    import torch
    from vllm_ascend.distributed.parallel_state import destroy_ascend_model_parallel

    from . import multiproc_executor as mp

    if proc.rank != 0:
        raise RuntimeError("only the surviving rank may rebind")
    worker = proc.worker.worker
    torch.npu.synchronize()
    model = worker.model_runner.model
    pointers = tuple(p.data_ptr() for p in model.parameters())
    old_tp = mp.get_tp_group()
    # Ascend embedding and linear layers may retain the coordinator. Rebind
    # direct TP references by identity, never by a guessed attribute name.
    bindings = [
        (layer, key)
        for layer in model.modules()
        for key, value in vars(layer).items()
        if value is old_tp
    ]
    log.info("REJOIN survivor pid=%d releasing old TP group", os.getpid())
    with set_current_vllm_config(worker.vllm_config):
        destroy_ascend_model_parallel()
        mp.destroy_model_parallel()
        mp.destroy_distributed_environment()
        log.info("REJOIN survivor freed old groups")
        worker.distributed_init_method = rendezvous
        worker._init_worker_distributed_environment()
    new_tp = mp.get_tp_group()
    if (
        new_tp is old_tp
        or new_tp.ranks != old_tp.ranks
        or new_tp.rank_in_group != old_tp.rank_in_group
    ):
        raise RuntimeError("TP membership mismatch")
    for layer, key in bindings:
        setattr(layer, key, new_tp)
    log.info("REJOIN rebound %d layer references on survivor", len(bindings))
    if not pointers or tuple(p.data_ptr() for p in model.parameters()) != pointers:
        raise RuntimeError("survivor weight moved")
    log.info("REJOIN retained survivor weights pid=%d", os.getpid())
    proc.rpc_broadcast_mq.replace(mp.MessageQueue.create_from_handle(handle, 0))
    proc.rpc_broadcast_mq.wait_until_ready()


def restore(worker, kv_configs):
    """Use the executor's callable RPC path. Only the new rank needs a cache."""
    if worker.global_rank == 1:
        worker.initialize_from_config(kv_configs)


def probe(worker):
    import torch

    from vllm.distributed import get_tp_group

    t = torch.tensor([float(worker.global_rank + 1)], device="npu")
    result = get_tp_group().all_reduce(t)
    return os.getpid(), result.item()


def _import_worker_modules(npu):
    """Only import on the validated Ascend pooling path. No Worker or model."""
    import importlib

    # These backend modules are imported unconditionally by the tested
    # Ascend worker, including custom-op registration for non-BERT layers.
    # Keep registration, config handling and device probes in worker_main.
    for name in (
        "vllm_ascend.worker.worker",
        "vllm_ascend.patch.worker",
        "vllm_ascend.ops.bailing_moe_linear_attn",
        "vllm_ascend.ops.mla",
        "vllm_ascend.ops.mm_encoder_attention",
        "vllm_ascend.ops.qwen2_decoder",
        "vllm_ascend.ops.kimi_mla",
        "vllm_ascend.worker.v2.model_runner",
        "vllm.model_executor.models.bert",
        "vllm_ascend.model_executor.warmup.kernel_warmup",
    ):
        importlib.import_module(name)
        if npu is None or npu.is_initialized():
            raise RuntimeError("CPU preload unexpectedly initialized NPU")


class RetirementPipe:
    """Keep the backend watchdog's EOF protocol for explicit retirement."""

    def __init__(self, pipe, worker):
        self.pipe = pipe
        self.worker = worker

    def recv(self):
        message = self.pipe.recv()
        if message is Control.RETIRE:
            self.worker._retire_after_shutdown = True
            raise EOFError
        return message


def wait_for_handoff(**kwargs):
    """Spawn/import on CPU. Never create a worker until the old peer is gone."""
    import torch

    from .multiproc_executor import WorkerProc

    # Only the executor writes this private pipe. A parked process owns
    # neither a worker object nor a model, communicator or live queue.
    reader = kwargs["death_pipe"]
    npu = getattr(torch, "npu", None)
    if npu is not None and npu.is_initialized():
        raise RuntimeError("CPU preload unexpectedly initialized NPU")
    if import_ahead():
        from vllm.utils.gc_utils import freeze_gc_heap

        os.environ["_HUST_IMPORTING_TP2_CPU"] = "1"
        try:
            _import_worker_modules(npu)
        finally:
            os.environ.pop("_HUST_IMPORTING_TP2_CPU", None)
        # A spawned interpreter can already have permanent objects. Freeze
        # the CPU import graph too. The resolved config, model, device and
        # process groups are all created AFTER this point and remain tracked.
        freeze_gc_heap()
    kwargs["ready_pipe"].send(("CPU_READY", os.getpid(), time.monotonic()))
    try:
        config, rendezvous, handle = reader.recv()
    except EOFError:
        return  # unused slot, executor shutdown or parent death
    # Layout and cache sizing are resolved after the original ranks start.
    kwargs["vllm_config"] = config
    kwargs["distributed_init_method"] = rendezvous
    kwargs["input_shm_handle"] = handle
    WorkerProc.worker_main(**kwargs)


def start_preloads(ex):
    """Reserve at most one import-only child per allowed repair, using spawn."""
    if os.environ.get("HUST_TP2_CPU_PRELOAD") != "1":
        return
    from .multiproc_executor import WorkerProc

    state = ex.rejoin
    for _ in range(RESTART_LIMIT):
        slot = WorkerProc.make_worker_process(
            vllm_config=ex.vllm_config,
            local_rank=1,
            rank=1,
            distributed_init_method="",
            input_shm_handle=None,
            shared_worker_lock=state.lock,
            is_driver_worker=ex._is_driver_worker(1),
            defer_device=True,
        )
        state.preloads.append(slot)
        log.info("REJOIN CPU launched pid=%d", slot.proc.pid)


def stop_preloads(ex):
    state = getattr(ex, "rejoin", None)
    if state is None:
        return
    with state.guard:
        pending, state.preloads = state.preloads, []
    for slot in pending:
        slot.death_writer.close()
        slot.ready_pipe.close()
    if pending:
        ex._ensure_worker_termination([slot.proc for slot in pending])


def take_preload(state, config, rendezvous, handle):
    """Consume each child once. A failed handoff must not create two peers."""
    with state.guard:
        if not state.preloads:
            return None
        slot = state.preloads.pop(0)
    if not slot.proc.is_alive():
        slot.death_writer.close()
        slot.ready_pipe.close()
        slot.proc.join()
        log.warning("REJOIN CPU slot unavailable, spawning replacement")
        return None
    try:
        status, pid, parked_at = slot.ready_pipe.recv()
        if status != "CPU_READY" or pid != slot.proc.pid:
            raise RuntimeError("unexpected CPU preload acknowledgement")
        idle = time.monotonic() - parked_at
        slot.death_writer.send((config, rendezvous, handle))
        log.info("REJOIN CPU activated pid=%d parked_s=%.3f", pid, idle)
    except BaseException:
        slot.death_writer.close()
        slot.ready_pipe.close()
        from .multiproc_executor import MultiprocExecutor

        MultiprocExecutor._ensure_worker_termination([slot.proc])
        raise
    return slot


def repair(core, reason):
    from vllm.outputs import RequestError
    from vllm.v1.engine import FinishReason
    from vllm.v1.request import RequestStatus

    from . import multiproc_executor as mp

    ex = core.model_executor
    state = ex.rejoin
    if (
        not state.repairing
        or ex.futures_queue
        or core.batch_queue is not None
        or getattr(ex, "shutting_down", False)
    ):
        raise RuntimeError("no RPC fence for TP2 recovery")
    start = time.monotonic()
    survivor, old = ex.workers
    log.warning(
        "REJOIN begin %s pid=%d keep=%d old=%d",
        reason,
        os.getpid(),
        survivor.proc.pid,
        old.proc.pid,
    )
    if reason == "rpc":
        failed = core.scheduler.finish_requests(None, RequestStatus.FINISHED_ERROR)
        for req in failed:
            core._send_finish_outputs_to_client(
                [req.request_id],
                req.client_index,
                FinishReason.ERROR,
                RequestError(code="worker_failed", message="TP worker failed"),
            )
    elif not state.lost or core.scheduler.has_requests():
        raise RuntimeError("unsafe TP2 recovery with active requests")

    def expire():
        # Fail closed on a wedged collective. Workers observe death-pipe EOF.
        log.error("REJOIN deadline expired")
        # A wait for a failed rendezvous can block outside Python. Signal
        # children first, including an unpublished replacement, then let
        # the outer service supervisor handle this unrecoverable failure.
        for handle in (survivor, child):
            if handle is not None and handle.death_writer is not None:
                with contextlib.suppress(OSError):
                    handle.death_writer.close()
        os._exit(1)

    child = None
    deadline = threading.Timer(REPAIR_TIMEOUT, expire)
    deadline.daemon = True
    deadline.start()
    swapped = False
    try:
        if reason == "rpc" and import_ahead():
            # Acknowledge retirement only for a fenced, failed peer. EOF
            # alone must keep the normal parent-death/shutdown semantics.
            with contextlib.suppress(BrokenPipeError):
                old.death_writer.send(Control.RETIRE)
        old.death_writer.close()
        old.proc.join(23)
        if old.proc.is_alive():
            raise RuntimeError("old rank did not stop")
        old.worker_response_mq.shutdown()
        if not survivor.proc.is_alive():
            raise RuntimeError("rank 0 also exited")
        log.info("REJOIN retired old rank after %.3f", time.monotonic() - start)
        fresh = mp.MessageQueue(
            2,
            2,
            max_chunk_bytes=mp.envs.VLLM_MQ_MAX_CHUNK_BYTES_MB * 1024 * 1024,
            connect_ip=mp.get_ip(),
            enable_shm_tensor_arena=ex.parallel_config.enable_shm_tensor_arena,
        )
        rendezvous = mp.get_file_store_init_method()
        handle = fresh.export_handle()
        previous = ex.rpc_broadcast_mq
        previous.enqueue((Control.REBIND, (handle, rendezvous), {}, None))
        child = take_preload(state, ex.vllm_config, rendezvous, handle)
        if child is None:
            child = mp.WorkerProc.make_worker_process(
                vllm_config=ex.vllm_config,
                local_rank=1,
                rank=1,
                distributed_init_method=rendezvous,
                input_shm_handle=handle,
                shared_worker_lock=state.lock,
                is_driver_worker=ex._is_driver_worker(1),
            )
        log.info("REJOIN spawned rank1=%d", child.proc.pid)
        (new,) = mp.WorkerProc.wait_for_ready([child])
        ex.workers = [survivor, new]
        swapped = True
        ex.response_mqs = [survivor.worker_response_mq, new.worker_response_mq]
        ex.rpc_broadcast_mq = fresh
        fresh.wait_until_ready(unlink_after_attach=True)
        new.worker_response_mq.wait_until_ready()
        previous.shutdown()
        log.info("REJOIN queues ready after %.3f", time.monotonic() - start)
        with state.guard:
            state.lost = False
        ex.collective_rpc(restore, args=state.init_args, timeout=30)
        if state.warm:
            ex.collective_rpc("compile_or_warm_up_model", timeout=45)
        values = ex.collective_rpc(probe, timeout=20)
        if values != [(survivor.proc.pid, 3.0), (new.proc.pid, 3.0)]:
            raise RuntimeError("post-rejoin all-reduce failed")
        with state.guard:
            state.generation += 1
            state.repairing = False
        ex.start_worker_monitor()
        log.info(
            "REJOIN ready generation=%d all_reduce=%s seconds=%.4f",
            state.generation,
            values,
            time.monotonic() - start,
        )
    finally:
        deadline.cancel()
        if child is not None and not swapped:
            child.death_writer.close()
            ex._ensure_worker_termination([child.proc])

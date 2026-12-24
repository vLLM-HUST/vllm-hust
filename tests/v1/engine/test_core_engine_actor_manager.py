# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
import socket
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import ray
import zmq
from torch.distributed import TCPStore

from vllm.utils.network_utils import get_open_port, make_zmq_socket, split_zmq_path
from vllm.v1.engine.core import EngineCoreActorMixin
from vllm.v1.engine.core_client import BackgroundResources
from vllm.v1.engine.utils import (
    CoreEngineActorManager,
    EngineZmqAddresses,
    _dp_nodes_master_first,
    _node_ip_from_resources,
    bind_engine_zmq_listeners,
    launch_core_engines,
)
from vllm.v1.utils import APIServerProcessManager


class _StubEngineCoreActor(EngineCoreActorMixin):
    def __init__(
        self,
        vllm_config: Any,
        local_client: bool,
        addresses: EngineZmqAddresses,
        executor_class: type[Any],
        log_stats: bool,
        dp_rank: int = 0,
        local_dp_rank: int = 0,
    ):
        # Exercise the production Ray actor mixin without loading a model.
        EngineCoreActorMixin.__init__(
            self, vllm_config, addresses, dp_rank, local_dp_rank
        )

    def _set_visible_devices(self, vllm_config: Any, local_dp_rank: int) -> None:
        pass

    def wait_for_init(self) -> None:
        pass

    def run(self) -> None:
        pass

    def get_nixl_side_channel_host(self) -> str | None:
        return os.environ.get("VLLM_NIXL_SIDE_CHANNEL_HOST")

    def get_addresses(self) -> tuple[list[str], list[str]]:
        """Return the addresses snapshot the actor was constructed with.

        Used by the Ray-DP regression test to assert that no ``tcp://host:0``
        placeholders were pickled into the actor at ``.remote()`` time.
        """
        return list(self.addresses.inputs), list(self.addresses.outputs)


# Module-level stub worker for the Ray-DP regression test. Must be importable
# by ``multiprocessing.spawn`` (no closures, no nesting).
def _adopt_listener_worker(listen_address, sock, args, client_config):
    """Adopt the supervisor-bound ROUTER/PULL listeners, then exit."""
    ctx = zmq.Context()
    try:
        in_sock = make_zmq_socket(
            ctx,
            client_config["input_address"],
            zmq.ROUTER,
            bind=True,
            listener=client_config["input_listener"],
        )
        out_sock = make_zmq_socket(
            ctx,
            client_config["output_address"],
            zmq.PULL,
            bind=True,
            listener=client_config["output_listener"],
        )
        in_sock.close(linger=0)
        out_sock.close(linger=0)
    finally:
        ctx.term()


class _DummyExecutor:
    pass


def test_background_resources_passes_worker_shutdown_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    timeout = 7
    monkeypatch.setenv("VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS", str(timeout))
    engine_manager = Mock()
    resources = BackgroundResources(ctx=None, engine_manager=engine_manager)
    resources()
    engine_manager.shutdown.assert_called_once_with(timeout=timeout)


def _make_vllm_config() -> SimpleNamespace:
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            data_parallel_size=1,
            data_parallel_size_local=1,
            enable_elastic_ep=False,
            world_size=1,
        ),
        model_config=SimpleNamespace(is_moe=False),
        kv_transfer_config=None,
    )


def _make_addresses() -> EngineZmqAddresses:
    return EngineZmqAddresses(
        inputs=["tcp://127.0.0.1:12345"],
        outputs=["tcp://127.0.0.1:12346"],
    )


@pytest.mark.parametrize(
    ("overrides", "expect_store"),
    [
        ({"data_parallel_backend": "mp"}, True),
        ({}, True),
        (
            {
                "data_parallel_backend": "mp",
                "data_parallel_rank": 1,
                "local_engines_only": True,
            },
            False,
        ),
        ({"data_parallel_backend": "mp", "data_parallel_rank_local": 0}, False),
        ({"data_parallel_backend": "mp", "enable_elastic_ep": True}, True),
        ({"data_parallel_backend": "mp", "data_parallel_size": 1}, False),
    ],
    ids=["mp", "ray", "non-master-node", "offline", "elastic-ep", "single-engine"],
)
def test_coordination_store_held_only_by_the_online_dp_master(
    monkeypatch: pytest.MonkeyPatch, overrides: dict[str, Any], expect_store: bool
) -> None:
    """The DP master node holds a coordination store for both engine backends,
    so engines there pick world-group ports at bind time. Elastic EP also
    creates its coordination store before startup. The remaining cases
    below keep the pre-allocated ports and must not hold a store."""

    class FakeManager:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs

    vllm_config = _make_vllm_config_ray_dp_multinode()
    parallel_config = vllm_config.parallel_config
    for name, value in overrides.items():
        setattr(parallel_config, name, value)
    # A fresh port per case so a lingering handshake socket cannot fail the next.
    parallel_config.data_parallel_rpc_port = get_open_port()
    parallel_config._coord_store_port = 0
    monkeypatch.setattr("vllm.v1.engine.utils.CoreEngineProcManager", FakeManager)
    monkeypatch.setattr("vllm.v1.engine.utils.CoreEngineActorManager", FakeManager)
    monkeypatch.setattr(
        "vllm.v1.engine.utils.wait_for_engine_startup", lambda *args, **kwargs: None
    )

    with launch_core_engines(
        vllm_config,
        executor_class=_DummyExecutor,
        log_stats=False,
        addresses=_make_addresses(),
    ) as engine_launch:
        assert engine_launch.engine_manager is not None
        if not expect_store:
            assert not parallel_config._coord_store_port
            return
        assert parallel_config._coord_store_port
        # Engines look the store up while they start, so it must be reachable
        # for as long as this frame is alive.
        client = TCPStore(
            parallel_config.data_parallel_master_ip,
            parallel_config._coord_store_port,
            is_master=False,
            wait_for_workers=False,
        )
        client.set("probe", b"1")
        assert client.get("probe") == b"1"


def _make_cpu_placement_group():
    pg = ray.util.placement_group(
        [{"CPU": 0.001}, {"CPU": 1.0}],
        strategy="PACK",
    )
    ray.get(pg.ready())
    return pg


@pytest.fixture
def ray_context():
    started_ray = False
    if not ray.is_initialized():
        project_root = str(Path(__file__).resolve().parents[3])
        ray.init(
            num_cpus=2,
            runtime_env={"env_vars": {"PYTHONPATH": project_root}},
            log_to_driver=False,
        )
        started_ray = True

    yield

    if started_ray:
        ray.shutdown()


@pytest.mark.usefixtures("ray_context")
def test_driver_nixl_side_channel_host_does_not_leak_to_engine_core_actor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    driver_marker = f"driver-only-nixl-host-{uuid.uuid4()}"
    created_placement_groups: list[Any] = []
    manager: CoreEngineActorManager | None = None

    def create_dp_placement_groups(vllm_config: Any):
        pg = _make_cpu_placement_group()
        created_placement_groups.append(pg)
        return [pg], [0]

    monkeypatch.setenv("VLLM_NIXL_SIDE_CHANNEL_HOST", driver_marker)
    monkeypatch.setattr("vllm.v1.engine.core.EngineCoreActor", _StubEngineCoreActor)
    monkeypatch.setattr(
        CoreEngineActorManager,
        "create_dp_placement_groups",
        staticmethod(create_dp_placement_groups),
    )

    try:
        manager = CoreEngineActorManager(
            vllm_config=_make_vllm_config(),
            addresses=_make_addresses(),
            executor_class=_DummyExecutor,
            log_stats=False,
        )
        actor = manager.local_engine_actors[0]
        actor_host = ray.get(actor.get_nixl_side_channel_host.remote())
        node_host = ray.util.get_node_ip_address()

        assert actor_host != driver_marker
        assert actor_host == node_host
    finally:
        if manager is not None:
            manager.shutdown()
        else:
            for pg in created_placement_groups:
                ray.util.remove_placement_group(pg)


@pytest.fixture
def ray_context_dp2():
    """Ray context sized for two stub actors (each PG needs ~1 CPU)."""
    started_ray = False
    if not ray.is_initialized():
        project_root = str(Path(__file__).resolve().parents[3])
        ray.init(
            num_cpus=4,
            runtime_env={"env_vars": {"PYTHONPATH": project_root}},
            log_to_driver=False,
        )
        started_ray = True

    yield

    if started_ray:
        ray.shutdown()


def _make_vllm_config_ray_dp_multinode() -> SimpleNamespace:
    """Minimal vllm_config that drives the Ray-DP multi-API-server path:
    ``data_parallel_size != data_parallel_size_local`` forces TCP placeholders
    (multi-node fan-out), and ``data_parallel_backend="ray"`` routes
    ``launch_core_engines`` through the Ray branch.
    """
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            data_parallel_size=2,
            data_parallel_size_local=1,
            data_parallel_rank=0,
            data_parallel_rank_local=None,
            data_parallel_master_ip="127.0.0.1",
            data_parallel_backend="ray",
            data_parallel_rpc_port=29550,
            local_engines_only=False,
            enable_elastic_ep=False,
            world_size=1,
        ),
        model_config=SimpleNamespace(multimodal_config=None, is_moe=False),
        cache_config=SimpleNamespace(),
        needs_dp_coordinator=False,
        kv_transfer_config=None,
        # ``_apply_dp_identity_suffix`` reads and rewrites this.
        instance_id="vllm-ray-dp-regression-test",
    )


@pytest.mark.timeout(120)
@pytest.mark.usefixtures("ray_context_dp2")
def test_ray_dp_addresses_resolved_before_actor_creation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression guard for the Ray-DP + multi-API-server hang from PR #42585.

    ``launch_core_engines`` Ray branch pickles ``addresses`` into each engine
    actor at ``.remote()`` time, and ``EngineCoreActorMixin._perform_handshakes``
    is a no-op, so the actor uses that pickled snapshot for the rest of its
    life. The supervisor therefore binds the frontend listeners before actor
    construction and Ray pickles their resolved endpoints. This test asserts
    that each actor holds real (non-placeholder) endpoints.
    """
    created_placement_groups: list[Any] = []

    def create_dp_placement_groups(vllm_config: Any):
        pg1 = _make_cpu_placement_group()
        pg2 = _make_cpu_placement_group()
        created_placement_groups.extend([pg1, pg2])
        return [pg1, pg2], [0, 0]

    monkeypatch.setattr("vllm.v1.engine.core.EngineCoreActor", _StubEngineCoreActor)
    monkeypatch.setattr(
        CoreEngineActorManager,
        "create_dp_placement_groups",
        staticmethod(create_dp_placement_groups),
    )

    vllm_config = _make_vllm_config_ray_dp_multinode()

    # Mirror run_multi_api_server: bind listeners in the supervisor so the
    # addresses pickled into Ray actors contain kernel-assigned ports.
    listeners = bind_engine_zmq_listeners(vllm_config, num_api_servers=2)
    addresses = listeners.addresses

    sock = socket.socket()
    engine_manager: CoreEngineActorManager | None = None
    actor_snapshots: list[tuple[list[str], list[str]]] = []
    api_server_manager: APIServerProcessManager | None = None
    try:
        # Ray actors are spawned here, pickling ``addresses`` into each one.
        with launch_core_engines(
            vllm_config,
            executor_class=_DummyExecutor,
            log_stats=False,
            addresses=addresses,
        ) as engine_launch:
            engine_manager = engine_launch.engine_manager
            assert isinstance(engine_manager, CoreEngineActorManager)

            # API-server children adopt the already-bound listener FDs.
            api_server_manager = APIServerProcessManager(
                listen_address="tcp://127.0.0.1:0",
                sock=sock,
                args="test_args",
                num_servers=2,
                input_listeners=listeners.inputs,
                output_listeners=listeners.outputs,
                target_server_fn=_adopt_listener_worker,
            )

            # Snapshot what each Ray actor actually holds.
            actors = (
                engine_manager.local_engine_actors + engine_manager.remote_engine_actors
            )
            actor_snapshots = ray.get(
                [actor.get_addresses.remote() for actor in actors]
            )
    finally:
        if api_server_manager is not None:
            api_server_manager.shutdown()
            time.sleep(0.2)
        sock.close()
        if engine_manager is not None:
            engine_manager.shutdown()
        else:
            for pg in created_placement_groups:
                ray.util.remove_placement_group(pg)

    # Every Ray actor must hold real, non-placeholder addresses.
    assert actor_snapshots, "expected at least one Ray actor to be created"
    for actor_inputs, actor_outputs in actor_snapshots:
        for url in actor_inputs + actor_outputs:
            scheme, _host, port = split_zmq_path(url)
            assert scheme == "tcp", url
            assert port and int(port) > 0, (
                f"Ray actor was pickled with placeholder address {url!r}; "
                "``run_multi_api_server`` must bind frontend listeners before "
                "constructing Ray DP actors so they hold real endpoints when "
                "they DEALER-connect. See PR #42585 / Ray-DP "
                "multi-API-server regression."
            )


def test_dp_nodes_master_first_orders_and_validates():
    master = {"GPU": 2.0, "node:10.0.0.1": 1.0, "node:__internal_head__": 1.0}
    worker = {"GPU": 2.0, "node:10.0.0.2": 1.0}

    nodes = _dp_nodes_master_first({"w": worker, "m": master}, "10.0.0.1")
    assert [node_id for node_id, _ in nodes] == ["m", "w"]

    with pytest.raises(AssertionError, match="DP master node"):
        _dp_nodes_master_first({"w": worker}, "10.0.0.1")
    with pytest.raises(AssertionError, match="one head node"):
        _dp_nodes_master_first({"a": master, "b": dict(master)}, "10.0.0.1")


@pytest.fixture
def ray_2gpu_node(monkeypatch: pytest.MonkeyPatch):
    """Real single-node Ray with 2 virtual GPUs and no dashboard.

    Resource maps and placement groups are real. Without the dashboard any
    ``ray.util.state.list_nodes()`` call fails, the production condition this
    path must survive. Only the platform device key is patched ("" on CPU).
    """
    from ray._private.state import available_resources_per_node

    if ray.is_initialized():
        ray.shutdown()
    ray.init(num_cpus=4, num_gpus=2, include_dashboard=False, log_to_driver=False)
    monkeypatch.setattr("vllm.v1.engine.utils.current_platform.ray_device_key", "GPU")

    (node_resources,) = available_resources_per_node().values()
    master_ip = _node_ip_from_resources(node_resources)
    assert master_ip is not None
    created = []

    def hold_gpus(num_gpus: int):
        """Occupy GPUs so the node looks like it already runs engines."""
        pg = ray.util.placement_group([{"GPU": 1.0}] * num_gpus)
        ray.get(pg.ready(), timeout=60)
        created.append(pg)

    yield SimpleNamespace(master_ip=master_ip, hold_gpus=hold_gpus, created=created)

    for pg in created:
        ray.util.remove_placement_group(pg)
    ray.shutdown()


def _elastic_ep_config(dp_size: int, world_size: int, master_ip: str):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            data_parallel_size=dp_size,
            data_parallel_master_ip=master_ip,
            world_size=world_size,
        )
    )


@pytest.mark.timeout(120)
def test_add_dp_placement_groups_does_not_require_ray_default(ray_2gpu_node):
    """DP 1 -> 2 on an idle node: one schedulable group pinned to the master,
    found without the dashboard (``list_nodes`` would fail here)."""
    ip = ray_2gpu_node.master_ip

    pgs, local_ranks = CoreEngineActorManager.add_dp_placement_groups(
        _elastic_ep_config(dp_size=1, world_size=1, master_ip=ip), 2
    )
    ray_2gpu_node.created.extend(pgs)

    assert [pg.bundle_specs for pg in pgs] == [
        [{"GPU": 1.0, f"node:{ip}": 0.001}, {"CPU": 1.0}]
    ]
    assert local_ranks == [0]
    ray.get(pgs[0].ready(), timeout=60)


@pytest.mark.timeout(120)
def test_add_dp_placement_groups_counts_engines_already_on_node(ray_2gpu_node):
    """One GPU already held -> the new engine gets local rank 1."""
    ray_2gpu_node.hold_gpus(1)

    pgs, local_ranks = CoreEngineActorManager.add_dp_placement_groups(
        _elastic_ep_config(dp_size=1, world_size=1, master_ip=ray_2gpu_node.master_ip),
        2,
    )
    ray_2gpu_node.created.extend(pgs)

    assert len(pgs) == 1
    assert local_ranks == [1]
    ray.get(pgs[0].ready(), timeout=60)


@pytest.mark.timeout(120)
def test_add_dp_placement_groups_respects_world_size(ray_2gpu_node):
    """With TP=2 a node with one idle GPU cannot host a new engine."""
    ray_2gpu_node.hold_gpus(1)

    assert CoreEngineActorManager.add_dp_placement_groups(
        _elastic_ep_config(dp_size=1, world_size=2, master_ip=ray_2gpu_node.master_ip),
        2,
    ) == ([], [])


def test_add_dp_placement_groups_noop_without_growth():
    assert CoreEngineActorManager.add_dp_placement_groups(
        _elastic_ep_config(dp_size=2, world_size=1, master_ip="10.0.0.1"), 2
    ) == ([], [])


def test_background_resources_retry_preserves_other_cleanup():
    class Manager:
        attempts = 0

        def shutdown(self, timeout):
            self.attempts += 1
            if self.attempts == 1:
                raise TimeoutError("still running")

    class Coordinator:
        stops = 0

        def shutdown(self):
            self.stops += 1

    manager = Manager()
    coordinator = Coordinator()
    with zmq.Context() as ctx, ctx.socket(zmq.PULL) as output:
        resources = BackgroundResources(
            ctx=ctx,
            engine_manager=manager,
            coordinator=coordinator,
            output_socket=output,
        )
        with pytest.raises(TimeoutError, match="still running"):
            resources()
        assert resources.engine_dead and output.closed
        assert coordinator.stops == 1
        assert resources.engine_manager is manager
        resources()
        resources()
        assert manager.attempts == 2 and coordinator.stops == 1


@pytest.mark.parametrize("startup_failure", [True, False])
def test_mp_client_cleanup_after_startup_or_monitor_failure(
    monkeypatch, startup_failure
):
    from contextlib import contextmanager
    from threading import Event

    from vllm.v1.engine import core_client, utils
    from vllm.v1.engine.exceptions import EngineDeadError

    sockets = []
    make_socket = core_client.make_zmq_socket

    def open_socket(*args, **kwargs):
        socket = make_socket(*args, **kwargs)
        sockets.append(socket)
        return socket

    monkeypatch.setattr(core_client, "make_zmq_socket", open_socket)
    stopped = Event()
    attempts = []
    closed = []

    class Manager:
        def monitor_engine_liveness(self):
            raise TimeoutError("monitor failed")

        def shutdown(self, timeout):
            attempts.append(timeout)
            if len(attempts) == 1:
                raise TimeoutError("cleanup failed")

    class Coordinator:
        def get_stats_publish_address(self):
            return None

        def shutdown(self):
            closed.append(True)
            stopped.set()

    @contextmanager
    def launch(config, executor, log_stats, addresses):
        with zmq.Context() as ctx, ctx.socket(zmq.DEALER) as peer:
            peer.setsockopt(zmq.IDENTITY, b"\x00\x00")
            peer.setsockopt(zmq.LINGER, 1000)
            peer.connect(addresses.inputs[0])
            peer.send(b"")
            yield utils.CoreEngineLaunch(Manager(), Coordinator(), addresses, None)
            if startup_failure:
                raise ValueError("startup failed")

    endpoints = utils.EngineZmqBindAddresses(
        ["tcp://127.0.0.1:0"], ["tcp://127.0.0.1:0"]
    )
    monkeypatch.setattr(
        core_client, "get_engine_zmq_bind_addresses", lambda _: endpoints
    )
    monkeypatch.setattr(core_client, "launch_core_engines", launch)
    monkeypatch.setattr(core_client, "VLLM_ENGINE_READY_TIMEOUT_S", 5)
    config = _make_vllm_config()
    config.parallel_config.data_parallel_index = 0
    config.parallel_config.data_parallel_rank_local = None
    config.parallel_config.local_engines_only = True
    config.model_config.multimodal_config = None
    config.cache_config = SimpleNamespace()
    if startup_failure:
        with pytest.raises(ValueError, match="startup failed"):
            core_client.MPClient(False, config, _DummyExecutor, False)
        assert closed == [True]
        assert len(sockets) == 2 and all(sock.closed for sock in sockets)
    else:
        client = core_client.MPClient(False, config, _DummyExecutor, False)
        try:
            assert stopped.wait(5)
            with pytest.raises(EngineDeadError):
                client.ensure_alive()
            client.shutdown(timeout=1)
            assert client.input_socket.closed and client.resources.output_socket.closed
            assert len(attempts) == 2 and attempts[0] is not None
            assert closed == [True]
        finally:
            client.ctx.destroy(linger=0)


@pytest.mark.parametrize(
    "mode",
    ["shutdown", "cancel", "late", "reader", "send", "blocked", "closed", "duplicate"],
)
def test_async_utility_shutdown_ownership(monkeypatch, mode):
    """Use a real local transport and an empty peer, without an engine."""
    import asyncio
    from contextlib import contextmanager

    import msgspec
    import zmq.asyncio

    from vllm.v1.engine import EngineCoreOutputs, UtilityOutput, core_client, utils
    from vllm.v1.engine.exceptions import EngineDeadError
    from vllm.v1.serial_utils import MsgpackEncoder, UtilityResult

    async def run():
        with (
            zmq.Context() as ctx,
            ctx.socket(zmq.DEALER) as peer,
            ctx.socket(zmq.PUSH) as output,
        ):

            @contextmanager
            def launch(config, executor, log_stats, addresses):
                peer.setsockopt(zmq.IDENTITY, b"\x00\x00")
                peer.setsockopt(zmq.LINGER, 0)
                output.setsockopt(zmq.LINGER, 0)
                peer.connect(addresses.inputs[0])
                output.connect(addresses.outputs[0])
                peer.send(b"")
                yield utils.CoreEngineLaunch(None, None, addresses, None)

            endpoints = utils.EngineZmqBindAddresses(
                ["tcp://127.0.0.1:0"], ["tcp://127.0.0.1:0"]
            )
            monkeypatch.setattr(
                core_client, "get_engine_zmq_bind_addresses", lambda _: endpoints
            )
            monkeypatch.setattr(core_client, "launch_core_engines", launch)
            monkeypatch.setattr(core_client, "VLLM_ENGINE_READY_TIMEOUT_S", 5)
            config = _make_vllm_config()
            config.parallel_config.data_parallel_index = 0
            config.parallel_config.data_parallel_rank_local = None
            config.parallel_config.local_engines_only = True
            config.parallel_config.enable_fault_tolerance = False
            config.model_config.multimodal_config = None
            config.cache_config = SimpleNamespace()
            client = core_client.AsyncMPClient(config, _DummyExecutor, False)
            reader = client.resources.output_queue_task
            requests = zmq.asyncio.Socket.shadow(peer)

            def reply(call_id, value):
                result = UtilityOutput(call_id, result=UtilityResult(value))
                output.send_multipart(
                    MsgpackEncoder().encode(EngineCoreOutputs(utility_output=result))
                )

            try:
                if mode == "blocked":
                    blocked = asyncio.get_running_loop().create_future()
                    entered = asyncio.Event()

                    def hold_send(*args, **kwargs):
                        entered.set()
                        return blocked

                    monkeypatch.setattr(
                        client.input_socket, "send_multipart", hold_send
                    )
                    job = asyncio.create_task(client.call_utility_async("integer"))
                    await asyncio.wait_for(entered.wait(), 2)
                    await asyncio.to_thread(client.shutdown, 1)
                    with pytest.raises(EngineDeadError):
                        await asyncio.wait_for(job, 2)
                    assert blocked.cancelled()
                elif mode == "closed":
                    client.shutdown()
                    with pytest.raises(EngineDeadError):
                        await client.call_utility_async("integer")
                elif mode == "send":
                    client.input_socket.close(linger=0)
                    with pytest.raises(zmq.ZMQError):
                        await client.call_utility_async("integer")
                else:
                    job = asyncio.create_task(client.call_utility_async("integer"))
                    frames = await asyncio.wait_for(requests.recv_multipart(), 3)
                    call_id = msgspec.msgpack.decode(frames[1])[1]
                    if mode == "shutdown":
                        await asyncio.to_thread(client.shutdown, 1)
                    elif mode == "reader":
                        reader.cancel()
                    elif mode == "cancel":
                        job.cancel()
                    elif mode == "duplicate":
                        reply(call_id, 7)
                        reply(call_id, 8)
                        assert await asyncio.wait_for(job, 2) == 7
                        job = asyncio.create_task(client.call_utility_async("next"))
                        frames = await asyncio.wait_for(requests.recv_multipart(), 3)
                        reply(msgspec.msgpack.decode(frames[1])[1], 7)
                    else:
                        reply(call_id + 1, 42)
                        reply(call_id, 7)
                    if mode in ("late", "duplicate"):
                        assert await asyncio.wait_for(job, 2) == 7
                    else:
                        with pytest.raises(
                            asyncio.CancelledError
                            if mode == "cancel"
                            else EngineDeadError
                        ):
                            await asyncio.wait_for(job, 2)
                assert not client.utility_results
            finally:
                client.shutdown()
                await asyncio.gather(reader, return_exceptions=True)
                client.resources.ctx.destroy(linger=0)

    asyncio.run(asyncio.wait_for(run(), 10))


@pytest.mark.parametrize(
    "mode", ["stopped", "wake_race", "close_race", "dropped", "queued"]
)
def test_background_resources_loop_shutdown(monkeypatch, mode):
    import asyncio
    import weakref
    from concurrent.futures import ThreadPoolExecutor
    from threading import Lock

    import zmq.asyncio

    from vllm.v1.engine.core_client import MPClient

    loop = asyncio.SelectorEventLoop()
    manager, coordinator = Mock(), Mock()
    with zmq.asyncio.Context() as ctx, ctx.socket(zmq.PULL) as output:
        resources = BackgroundResources(
            ctx=ctx,
            engine_manager=manager,
            coordinator=coordinator,
            output_socket=output,
            output_queue_task=loop.create_future(),
            utility_stop=loop.create_future() if mode != "close_race" else None,
        )
        client = MPClient.__new__(MPClient)
        client.resources = resources
        client._shutdown_lock = Lock()
        client._finalizer = weakref.finalize(client, resources)
        try:
            if mode in ("wake_race", "close_race"):
                # Loop stops and closes just before thread-safe dispatch.
                with monkeypatch.context() as patch:

                    def close_before_enqueue(*args):
                        patch.undo()
                        loop.close()
                        raise RuntimeError("Event loop is closed")

                    patch.setattr(loop, "is_running", lambda: True)
                    patch.setattr(loop, "call_soon_threadsafe", close_before_enqueue)
                    client.shutdown(timeout=1)
            elif mode in ("queued", "dropped"):
                # Stop after this iteration, leaving cross-thread callbacks queued.
                with ThreadPoolExecutor(max_workers=1) as pool:

                    def schedule():
                        loop.stop()
                        pool.submit(client.shutdown, 1).result(timeout=5)

                    loop.call_soon(schedule)
                    loop.run_forever()
                assert not output.closed and not resources._transport_closed
                assert client._finalizer.alive
                if mode == "queued":
                    loop.run_until_complete(asyncio.sleep(0))
                    assert resources._transport_closed and output.closed
                loop.close()
                client.shutdown(timeout=1)
            else:
                client.shutdown(timeout=1)
                loop.close()
            assert output.closed and resources._transport_closed
            assert not client._finalizer.alive
            manager.shutdown.assert_called_once_with(timeout=1)
            coordinator.shutdown.assert_called_once_with()
        finally:
            client._finalizer.detach()
            loop.close()

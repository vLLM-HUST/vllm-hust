# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest

from vllm.v1.worker import worker_base
from vllm.v1.worker.worker_base import WorkerBase, WorkerWrapperBase

pytestmark = pytest.mark.skip_global_cleanup


class ExtensionA:
    events: list[str]

    def init_worker_extension(self):
        self.events.append("init-a")

    def destroy_worker_extension(self):
        self.events.append("destroy-a")


class ExtensionB: ...


class ConflictingExtension:
    def init_device(self):
        raise AssertionError("extension must not override worker initialization")


class RetryExtension:
    events: list[str]

    def destroy_worker_extension(self):
        self.events.append("attempt")
        if self.events.count("attempt") == 1:
            raise OSError("first release")


class FailingExtension:
    def destroy_worker_extension(self):
        raise RuntimeError("destroy failed")


@pytest.fixture
def make_wrapper(monkeypatch):
    class Worker(WorkerBase):
        def __init__(self, **_kwargs):
            self.events: list[str] = []

        def init_device(self):
            self.events.append("device")

        def shutdown(self):
            self.events.append("shutdown")

    classes = {
        cls.__name__: cls
        for cls in (
            Worker,
            ExtensionA,
            ExtensionB,
            FailingExtension,
            ConflictingExtension,
            RetryExtension,
        )
    }
    monkeypatch.setattr(worker_base, "resolve_obj_by_qualname", classes.__getitem__)
    monkeypatch.setattr(
        worker_base,
        "worker_receiver_cache_from_config",
        lambda *_args, **_kwargs: None,
    )

    def make(extension: str) -> WorkerWrapperBase:
        config = SimpleNamespace(
            parallel_config=SimpleNamespace(
                worker_cls="Worker", worker_extension_cls=extension
            ),
            enable_trace_function_call_for_thread=lambda: None,
        )
        wrapper = WorkerWrapperBase()
        wrapper.init_worker([{"vllm_config": config}])
        wrapper.init_device()
        return wrapper

    return make


def test_worker_extension_hooks_follow_configured_class(make_wrapper):
    for extension, expected in (
        ("ExtensionA", ["device", "init-a", "destroy-a", "shutdown"]),
        ("ExtensionB", ["device", "shutdown"]),
        ("ExtensionA", ["device", "init-a", "destroy-a", "shutdown"]),
    ):
        wrapper = make_wrapper(extension)
        worker = wrapper.worker
        wrapper.shutdown()
        assert worker.events == expected
        assert not hasattr(wrapper, "worker")


def test_failing_destroy_hook_is_logged_not_raised(make_wrapper, caplog_vllm):
    wrapper = make_wrapper("FailingExtension")
    worker = wrapper.worker
    wrapper.shutdown()
    assert worker.events == ["device", "shutdown"]
    assert "Worker extension destroy hook failed" in caplog_vllm.text


def test_worker_extension_is_local_to_wrapper(make_wrapper):
    a = make_wrapper("ExtensionA")
    plain = make_wrapper("")
    b = make_wrapper("ExtensionB")
    assert isinstance(a.worker, ExtensionA)
    assert not isinstance(plain.worker, (ExtensionA, ExtensionB))
    assert isinstance(b.worker, ExtensionB)
    assert not isinstance(b.worker, ExtensionA)
    assert not isinstance(a.worker, ExtensionB)


def test_worker_extension_repeated_shutdown(make_wrapper):
    wrapper = make_wrapper("ExtensionA")
    worker = wrapper.worker
    wrapper.shutdown()
    wrapper.shutdown()
    assert worker.events == ["device", "init-a", "destroy-a", "shutdown"]


def test_uninitialized_worker_shutdown():
    wrapper = WorkerWrapperBase()
    wrapper.shutdown()
    assert "worker" not in vars(wrapper)


def test_worker_extension_conflict_is_explicit(make_wrapper):
    with pytest.raises(ValueError, match="init_device"):
        make_wrapper("ConflictingExtension")


def test_worker_extension_retry_does_not_repeat_device_shutdown(make_wrapper):
    wrapper = make_wrapper("RetryExtension")
    worker = wrapper.worker
    wrapper.shutdown()
    wrapper.shutdown()
    wrapper.shutdown()
    assert worker.events == ["device", "attempt", "shutdown", "attempt"]


def test_worker_extension_failed_construction_drains_once(monkeypatch):
    from vllm.plugins import load_general_plugins
    from vllm.v1.events import EventBus

    calls = []

    class Sink:
        def emit(self, event):
            pass

        def close(self):
            calls.append("closed")

    def load():
        load_general_plugins()
        EventBus.register_sink(sink)

    sink = Sink()
    monkeypatch.setattr("vllm.plugins.load_general_plugins", load)
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            worker_cls="builtins.int", worker_extension_cls=""
        ),
        model_config=SimpleNamespace(supports_multimodal_inputs=False),
        enable_trace_function_call_for_thread=lambda: None,
    )
    failed = WorkerWrapperBase()
    try:
        with pytest.raises(TypeError):
            failed.init_worker([{"vllm_config": config}])
        WorkerWrapperBase().shutdown()
        assert calls == []
        failed.shutdown()
        assert calls == ["closed"]
        EventBus.register_sink(other := Sink())
        try:
            failed.shutdown()
            assert calls == ["closed"]
        finally:
            EventBus.unregister_sink(other)
    finally:
        EventBus.unregister_sink(sink)


def test_worker_extension_shared_bus_waits_for_last_wrapper(make_wrapper):
    from vllm.v1.events import EventBus

    calls = []

    class Sink:
        def emit(self, event):
            calls.append(event)

        def close(self):
            calls.append("close")

    first = make_wrapper("ExtensionA")
    last = make_wrapper("")
    sink = Sink()
    EventBus.register_sink(sink)
    try:
        first.shutdown()
        first.shutdown()
        EventBus.emit("active")
        assert calls == ["active"]
        last.shutdown()
        last.shutdown()
        assert calls == ["active", "close"]
    finally:
        EventBus.unregister_sink(sink)


def test_worker_extension_double_start_and_restart(make_wrapper):
    wrapper = make_wrapper("ExtensionA")
    previous = wrapper.worker
    kwargs = {"vllm_config": wrapper.vllm_config, "shared_worker_lock": None}
    try:
        with pytest.raises(RuntimeError, match="initialized"):
            wrapper.init_worker([kwargs])
        assert wrapper.worker is previous
        wrapper.shutdown()
        assert not hasattr(wrapper, "init_worker_extension")
        wrapper.vllm_config.parallel_config.worker_extension_cls = ""
        wrapper.init_worker([kwargs])
        assert "shared_worker_lock" in kwargs
        assert wrapper.worker is not previous
        assert not hasattr(wrapper, "init_worker_extension")
    finally:
        wrapper.shutdown()


def test_worker_extension_recursive_close(make_wrapper):
    wrapper = make_wrapper("")
    worker = wrapper.worker
    calls = []

    def shutdown():
        calls.append("closing")
        if len(calls) == 1:
            wrapper.shutdown()

    worker.shutdown = shutdown
    wrapper.shutdown()
    assert calls == ["closing"]
    assert not hasattr(wrapper, "worker")


def test_worker_extension_rejects_same_class(make_wrapper):
    with pytest.raises(ValueError, match="itself"):
        make_wrapper("Worker")


def test_worker_missing_before_init():
    assert not hasattr(WorkerWrapperBase(), "worker")


@pytest.mark.parametrize("starting", [True, False])
@pytest.mark.parametrize("start_again", [True, False])
def test_worker_lifecycle_excludes_competing_calls(
    make_wrapper, monkeypatch, starting, start_again
):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    wrapper = make_wrapper("")
    kwargs = [{"vllm_config": wrapper.vllm_config}]
    entered, release = Event(), Event()
    calls = []

    def hold_once():
        if not entered.is_set():
            entered.set()
            assert release.wait(5)

    if starting:
        wrapper.shutdown()

        class BlockingWorker:
            def __init__(self, **kwargs):
                calls.append("start")
                hold_once()

            def shutdown(self):
                calls.append("stop")

        monkeypatch.setattr(
            worker_base, "resolve_obj_by_qualname", lambda _: BlockingWorker
        )
    else:

        def stop():
            calls.append("stop")
            hold_once()

        wrapper.worker.shutdown = stop

    with ThreadPoolExecutor(max_workers=1) as pool:
        active = (
            pool.submit(wrapper.init_worker, kwargs)
            if starting
            else pool.submit(wrapper.shutdown)
        )
        try:
            assert entered.wait(5)
            with pytest.raises(RuntimeError):
                if start_again:
                    wrapper.init_worker(kwargs)
                else:
                    wrapper.shutdown()
            if starting:
                assert wrapper in wrapper._sink_users and not wrapper._sinks_drained
        finally:
            release.set()
            active.result(timeout=5)
            wrapper.shutdown()
    assert calls == (["start", "stop"] if starting else ["stop"])


@pytest.mark.parametrize("extension", ["RetryExtension", ""])
def test_worker_lifecycle_retry_only_in_owner(make_wrapper, monkeypatch, extension):
    wrapper = make_wrapper(extension)
    worker = wrapper.worker
    if extension:
        wrapper.shutdown()
    else:

        def fail_once():
            worker.events.append("stop")
            if worker.events.count("stop") == 1:
                raise OSError("device failed")

        worker.shutdown = fail_once
        with pytest.raises(OSError, match="device failed"):
            wrapper.shutdown()
    assert wrapper._sinks_drained
    first = worker.events.copy()
    with monkeypatch.context() as child:
        child.setattr(worker_base, "os", SimpleNamespace(getpid=lambda: -1))
        wrapper.shutdown()
        assert worker.events == first and wrapper.worker is worker
    wrapper.shutdown()
    assert worker.events == first + ["attempt" if extension else "stop"]
    assert not hasattr(wrapper, "worker")

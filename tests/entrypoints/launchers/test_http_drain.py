# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the actual HTTP server and its signal handler without a model."""

import asyncio
import signal
import socket
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI, Response

from vllm.entrypoints.launchers.launcher import serve_http, terminate_if_errored
from vllm.v1.engine.exceptions import EngineDeadError


@pytest.mark.parametrize("mode", ["drain", "timeout", "abort", "failure", "keep_alive"])
def test_http_shutdown(monkeypatch, mode):
    asyncio.run(asyncio.wait_for(_exercise(monkeypatch, mode), 10))


async def _exercise(monkeypatch, mode):
    loop = asyncio.get_running_loop()
    signals: dict[signal.Signals, Callable[[], None]] = {}
    monkeypatch.setattr(loop, "add_signal_handler", signals.__setitem__)
    app = FastAPI()
    entered = asyncio.Event()
    release = asyncio.Event()
    calls = []
    pool = ThreadPoolExecutor(max_workers=1)
    budget = {"timeout": 1, "abort": 0}.get(mode, 5)
    monkeypatch.setenv("VLLM_KEEP_ALIVE_ON_ENGINE_DEATH", "0")

    def shutdown(timeout):
        calls.append(timeout)
        pool.shutdown()
        loop.call_soon_threadsafe(release.set)

    app.state.engine_client = SimpleNamespace(
        vllm_config=SimpleNamespace(shutdown_timeout=budget),
        shutdown=shutdown,
    )

    @app.get("/")
    async def get():
        entered.set()
        if mode in ("failure", "keep_alive"):
            engine = app.state.engine_client
            engine.errored = True
            engine.is_running = False
            engine.should_keep_api_server_alive = mode == "keep_alive"
            terminate_if_errored(app.state.server, engine)
            return Response(status_code=500)
        await release.wait()
        # Embedding handlers postprocess on the renderer's shared executor.
        return await loop.run_in_executor(pool, lambda: 42)

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        url = f"http://127.0.0.1:{port}/"
        task = asyncio.create_task(serve_http(app, sock, port=port))
        pending = None
        try:
            while not hasattr(app.state, "server") or not app.state.server.started:
                await asyncio.sleep(0.01)
            server = app.state.server
            async with httpx.AsyncClient(trust_env=False) as client:
                pending = asyncio.create_task(client.get(url))
                await entered.wait()
                if mode == "failure":
                    assert (await pending).status_code == 500
                    with pytest.raises(EngineDeadError):
                        await task
                    return
                if mode == "keep_alive":
                    assert (await pending).status_code == 500
                    assert not server.should_exit
                signals[signal.SIGTERM]()
                signals[signal.SIGTERM]()
                if mode == "drain":
                    while not server.should_exit and not calls:
                        await asyncio.sleep(0.01)
                    assert not calls
                    try:
                        late = await client.get(url, timeout=1)
                    except httpx.TransportError as exc:
                        assert not isinstance(exc, httpx.TimeoutException)
                    else:
                        assert late.status_code == 503
                    release.set()
                    response = await pending
                    assert response.status_code == 200
                    assert response.json() == 42
                await (await task)
                assert len(calls) == 1
                if mode in ("drain", "keep_alive"):
                    assert 0 < calls[0] < budget
                else:
                    assert calls == [0]
        finally:
            release.set()
            pool.shutdown()
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            if pending is not None:
                await asyncio.gather(pending, return_exceptions=True)

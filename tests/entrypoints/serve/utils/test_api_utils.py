# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio

import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from vllm.entrypoints.generate.base.protocol import StreamOptions
from vllm.entrypoints.serve.utils import api_utils
from vllm.entrypoints.serve.utils.api_utils import (
    get_max_tokens,
    should_include_usage,
)


@pytest.mark.asyncio
async def test_with_cancellation_disconnect_skips_response_validation():
    """A disconnect must cancel the handler without a response_model 500."""
    app = FastAPI()
    app.state.enable_server_load_tracking = True
    app.state.server_load_metrics = 3
    started = asyncio.Event()
    cancelled = asyncio.Event()

    @app.post("/", response_model=str)
    @api_utils.with_cancellation
    async def handler(body: dict, raw_request: Request):
        started.set()
        try:
            await asyncio.Future()
        finally:
            cancelled.set()

    messages = []
    body_sent = False

    async def receive():
        nonlocal body_sent
        if not body_sent:
            body_sent = True
            return {"type": "http.request", "body": b"{}", "more_body": False}
        await started.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        messages.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/",
        "raw_path": b"/",
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
        "client": ("127.0.0.1", 1234),
        "server": ("test", 80),
    }
    await asyncio.wait_for(app(scope, receive, send), timeout=5)
    assert messages[0]["status"] == 200
    assert messages[1]["body"] == b""
    assert cancelled.is_set()
    assert app.state.server_load_metrics == 3


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stop", ["disconnect", "shutdown", "receive_error", "late", "repeated"]
)
async def test_cancellation_joins_both_tasks_before_returning(stop):
    app = FastAPI()
    app.state.enable_server_load_tracking = True
    app.state.server_load_metrics = 3
    started = asyncio.Event()
    listening = asyncio.Event()
    cleaning = asyncio.Event()
    allow_release = asyncio.Event()
    released = asyncio.Event()
    stopped = asyncio.Event()

    async def receive():
        listening.set()
        try:
            await started.wait()
            if stop == "receive_error":
                raise OSError("receive failed")
            if stop == "shutdown":
                await asyncio.Future()
            return {"type": "http.disconnect"}
        finally:
            stopped.set()

    @api_utils.with_cancellation
    @api_utils.load_aware_call
    async def handler(raw_request: Request):
        started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            cleaning.set()
            if stop == "repeated":
                await allow_release.wait()
            assert app.state.server_load_metrics == 4
            released.set()
            if stop == "late":
                return JSONResponse({"late": True})
            raise

    request = Request({"type": "http", "app": app}, receive)
    async with asyncio.timeout(5):
        task = asyncio.create_task(handler(raw_request=request))
        await listening.wait()
        if stop == "repeated":
            await cleaning.wait()
            task.cancel()
            asyncio.get_running_loop().call_soon(task.cancel)
            asyncio.get_running_loop().call_soon(allow_release.set)
            with pytest.raises(asyncio.CancelledError):
                await task
        elif stop == "shutdown":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        elif stop == "receive_error":
            with pytest.raises(OSError, match="receive failed"):
                await task
        else:
            assert (await task).body == b""
        assert stopped.is_set() and released.is_set()
        assert app.state.server_load_metrics == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("shutdown", [True, False])
async def test_cleanup_error_logged_without_replacing_primary(shutdown, caplog_vllm):
    listening = asyncio.Event()

    async def receive():
        listening.set()
        if shutdown:
            await asyncio.Future()
        raise OSError("receive failed")

    @api_utils.with_cancellation
    async def handler(raw_request: Request):
        try:
            await asyncio.Future()
        finally:
            raise RuntimeError("private detail")

    request = Request({"type": "http"}, receive)
    async with asyncio.timeout(5):
        task = asyncio.create_task(handler(raw_request=request))
        await listening.wait()
        if shutdown:
            task.cancel()
        with pytest.raises(asyncio.CancelledError if shutdown else OSError):
            await task

    assert caplog_vllm.messages.count("HTTP handler cleanup failed: RuntimeError") == 1
    assert "private detail" not in caplog_vllm.text


@pytest.mark.asyncio
async def test_simultaneous_disconnect_does_not_double_decrement_load():
    app = FastAPI()
    app.state.enable_server_load_tracking = True
    app.state.server_load_metrics = 3

    async def receive():
        return {"type": "http.disconnect"}

    @api_utils.with_cancellation
    @api_utils.load_aware_call
    async def handler(raw_request: Request):
        return "finished"

    request = Request({"type": "http", "app": app}, receive)
    assert await handler(raw_request=request) == "finished"
    assert app.state.server_load_metrics == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["shutdown", "disconnect", "simultaneous", "handoff"])
async def test_stream_releases_load_after_listener_handoff(stop):
    app = FastAPI()
    app.state.enable_server_load_tracking = True
    app.state.server_load_metrics = 3
    streaming = asyncio.Event()
    listening = asyncio.Event()
    readers = 0

    async def receive():
        nonlocal readers
        readers += 1
        try:
            assert readers == 1
            if stop == "simultaneous":
                return {"type": "http.disconnect"}
            if stop == "disconnect" and listening.is_set():
                await streaming.wait()
                return {"type": "http.disconnect"}
            listening.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                if stop == "handoff":
                    return {"type": "http.disconnect"}
                raise
        finally:
            readers -= 1

    async def chunks():
        yield b"hello"
        streaming.set()
        await asyncio.Future()

    @app.get("/")
    @api_utils.with_cancellation
    @api_utils.load_aware_call
    async def handler(raw_request: Request):
        if stop != "simultaneous":
            await listening.wait()
        return StreamingResponse(chunks())

    async def send(message):
        assert app.state.server_load_metrics == 4

    scope = {
        "type": "http",
        "path": "/",
        "method": "GET",
        "headers": [],
        "query_string": b"",
    }
    async with asyncio.timeout(5):
        task = asyncio.create_task(app(scope, receive, send))
        if stop == "shutdown":
            await streaming.wait()
            assert readers == 1
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            await task
            assert streaming.is_set() == (stop == "disconnect")
        assert readers == 0
        assert app.state.server_load_metrics == 3


@pytest.mark.parametrize(
    ("stream_options", "expected"),
    [
        (None, (True, True)),
        (StreamOptions(include_usage=False), (True, True)),
        (
            StreamOptions(include_usage=False, continuous_usage_stats=False),
            (True, True),
        ),
        (
            StreamOptions(include_usage=True, continuous_usage_stats=False),
            (True, True),
        ),
    ],
)
def test_should_include_usage_force_enables_continuous_usage(stream_options, expected):
    assert should_include_usage(stream_options, True) == expected


class TestGetMaxTokens:
    """Tests for get_max_tokens() to ensure generation_config's max_tokens
    acts as a default when from model author, and as a ceiling when
    explicitly set by the user."""

    def test_default_sampling_params_used_when_no_request_max_tokens(self):
        """When user doesn't specify max_tokens, generation_config default
        should apply."""
        result = get_max_tokens(
            max_model_len=24000,
            max_tokens=None,
            input_length=100,
            default_sampling_params={"max_tokens": 2048},
        )
        assert result == 2048

    def test_request_max_tokens_not_capped_by_default_sampling_params(self):
        """When user specifies max_tokens in request, model author's
        generation_config max_tokens must NOT cap it (fixes #34005)."""
        result = get_max_tokens(
            max_model_len=24000,
            max_tokens=5000,
            input_length=100,
            default_sampling_params={"max_tokens": 2048},
        )
        assert result == 5000

    def test_override_max_tokens_caps_request(self):
        """When user explicitly sets max_tokens, it acts as a ceiling."""
        result = get_max_tokens(
            max_model_len=24000,
            max_tokens=5000,
            input_length=100,
            default_sampling_params={"max_tokens": 2048},
            override_max_tokens=2048,
        )
        assert result == 2048

    def test_override_max_tokens_used_as_default(self):
        """When no request max_tokens, override still applies as default."""
        result = get_max_tokens(
            max_model_len=24000,
            max_tokens=None,
            input_length=100,
            default_sampling_params={"max_tokens": 2048},
            override_max_tokens=2048,
        )
        assert result == 2048

    def test_max_model_len_still_caps_output(self):
        """max_model_len - input_length is always the hard ceiling."""
        result = get_max_tokens(
            max_model_len=3000,
            max_tokens=5000,
            input_length=100,
            default_sampling_params={"max_tokens": 2048},
        )
        assert result == 2900  # 3000 - 100

    def test_request_max_tokens_smaller_than_default(self):
        """When user explicitly requests fewer tokens than gen_config default,
        that should be respected."""
        result = get_max_tokens(
            max_model_len=24000,
            max_tokens=512,
            input_length=100,
            default_sampling_params={"max_tokens": 2048},
        )
        assert result == 512

    def test_input_length_exceeds_max_model_len(self):
        with pytest.raises(
            ValueError,
            match="Input length .* exceeds model's maximum context length .*",
        ):
            get_max_tokens(
                max_model_len=100,
                max_tokens=50,
                input_length=150,
                default_sampling_params={"max_tokens": 2048},
            )

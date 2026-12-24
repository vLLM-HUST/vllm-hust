# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio

import pytest
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from starlette.requests import ClientDisconnect

from vllm.entrypoints.common.cli_args import FrontendArgs
from vllm.entrypoints.serve.middleware.register import init_entrypoints_middleware
from vllm.entrypoints.serve.utils.api_utils import with_cancellation


async def _passthrough(request, call_next):
    return await call_next(request)


@pytest.mark.asyncio
@pytest.mark.parametrize("spec", ["2.3", "2.4"])
@pytest.mark.parametrize("disconnect", [False, True])
async def test_function_middleware_stream_end(spec, disconnect):
    app = FastAPI()
    args = FrontendArgs(middleware=[f"{__name__}._passthrough"])
    init_entrypoints_middleware(args, app, ())
    first = asyncio.Event()
    sent = []

    async def body():
        yield b"first"
        if disconnect:
            await asyncio.Future()

    @app.get("/")
    @with_cancellation
    async def endpoint(raw_request: Request):
        return StreamingResponse(body())

    async def receive():
        if not disconnect:
            await asyncio.Future()
        await first.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.body":
            sent.append((message["body"], message.get("more_body", False)))
            first.set()

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": spec},
        "path": "/",
        "method": "GET",
        "headers": [],
        "query_string": b"",
    }
    async with asyncio.timeout(5):
        if disconnect and spec == "2.4":
            with pytest.raises(ClientDisconnect):
                await app(scope, receive, send)
        else:
            await app(scope, receive, send)

    expected = [(b"first", True)]
    if not disconnect:
        expected.append((b"", False))
    assert sent == expected

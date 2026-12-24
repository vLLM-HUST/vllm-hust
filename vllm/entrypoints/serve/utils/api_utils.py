# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import functools
import inspect
from contextlib import suppress
from http import HTTPStatus
from typing import Any

import anyio
from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel
from starlette.background import BackgroundTask, BackgroundTasks
from starlette.types import Send

from vllm.entrypoints.generate.base.protocol import StreamOptions
from vllm.entrypoints.openai.models.protocol import LoRAModulePath
from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)


async def listen_for_disconnect(request: Request) -> None:
    """Returns if a disconnect message is received."""
    while True:
        message = await request.receive()
        if message["type"] == "http.disconnect":
            return


async def _join_tasks(*tasks: asyncio.Future) -> None:
    cleanup = asyncio.gather(*tasks, return_exceptions=True)
    try:
        await asyncio.shield(cleanup)
    except asyncio.CancelledError:
        # A second cancellation must not interrupt the handler's
        # asynchronous cleanup. Shield both AnyIO and asyncio callers.
        with anyio.CancelScope(shield=True):
            while not cleanup.done():
                with suppress(asyncio.CancelledError):
                    await asyncio.shield(cleanup)
        raise


async def _drain_request_tasks(*tasks: asyncio.Task) -> None:
    for task in tasks:
        if not task.done():
            task.cancel()
    await _join_tasks(*tasks)


def _report_secondary(name: str, task: asyncio.Future) -> None:
    if not task.cancelled() and (error := task.exception()) is not None:
        if not isinstance(error, Exception):
            raise error
        logger.error("HTTP %s cleanup failed: %s", name, type(error).__name__)


async def _close_stream(response: StreamingResponse) -> None:
    # A send failure can strand an async generator at yield. A discarded
    # response may already have been primed by the handler.
    iterator = response.body_iterator
    if inspect.isasyncgen(iterator) and iterator.ag_frame is not None:
        closing = asyncio.ensure_future(iterator.aclose())
        try:
            await _join_tasks(closing)
        finally:
            _report_secondary("stream", closing)


class _WatchedStream(StreamingResponse):
    """ASGI 2.4 relies on send errors, but an idle producer may never send."""

    def __init__(self, response: StreamingResponse, peer: asyncio.Task | Request):
        super().__init__(
            response.body_iterator,
            status_code=response.status_code,
            media_type=response.media_type,
            background=response.background,
        )
        self.raw_headers = response.raw_headers
        self.peer = peer

    async def stream_response(self, send: Send) -> None:
        # Direct calls without a request stack can only own a task during send.
        listener = (
            asyncio.create_task(listen_for_disconnect(self.peer))
            if isinstance(self.peer, Request)
            else self.peer
        )
        closing = False
        stopping = False

        async def send_if_connected(message):
            if stopping or listener.done():
                raise asyncio.CancelledError
            await send(message)
            # A completed final send can itself wake receive(). It must
            # still run the ordinary response background tasks.
            if message.get("more_body", True) and (stopping or listener.done()):
                raise asyncio.CancelledError

        async def write():
            nonlocal closing
            try:
                await super(_WatchedStream, self).stream_response(send_if_connected)
            finally:
                # Keep generator finalizers in their original context.
                closing = True
                if inspect.isasyncgen(self.body_iterator):
                    try:
                        await self.body_iterator.aclose()
                    except Exception as exc:
                        logger.error(
                            "HTTP stream cleanup failed: %s", type(exc).__name__
                        )

        writer = asyncio.create_task(write())
        interrupted = None
        try:
            done, _ = await asyncio.wait(
                (writer, listener), return_when=asyncio.FIRST_COMPLETED
            )
        except asyncio.CancelledError as exc:
            interrupted = exc
            done = set()

        stopping = True
        if not closing:
            writer.cancel()
        listener.cancel()
        try:
            await _join_tasks(writer, listener)
        except asyncio.CancelledError as exc:
            interrupted = interrupted or exc

        if interrupted is not None:
            _report_secondary("listener", listener)
            _report_secondary("stream", writer)
            raise interrupted
        if writer in done and (not writer.cancelled() or listener not in done):
            _report_secondary("listener", listener)
            return writer.result()
        _report_secondary("stream", writer)
        listener.result()
        # Starlette translates a failed write into ClientDisconnect.
        raise OSError("Peer disconnected")


def with_cancellation(handler_func):
    """Decorator that allows a route handler to be cancelled by client
    disconnections.

    This does _not_ use request.is_disconnected, which does not work with
    middleware. Instead this follows the pattern from
    starlette.StreamingResponse, which simultaneously awaits on two tasks- one
    to wait for an http disconnect message, and the other to do the work that we
    want done. When the first task finishes, the other is cancelled.

    A core assumption of this method is that the body of the request has already
    been read. This is a safe assumption to make for fastapi handlers that have
    already parsed the body of the request into a pydantic model for us.
    This decorator is unsafe to use elsewhere, as it will consume and throw away
    all incoming messages for the request while it looks for a disconnect
    message.

    On ASGI 2.4 and later the native stream keeps the request listener.
    Earlier versions hand off to Starlette's own disconnect listener.
    """

    # Functools.wraps is required for this wrapper to appear to fastapi as a
    # normal route handler, with the correct request type hinting.
    @functools.wraps(handler_func)
    async def wrapper(*args, **kwargs):
        # The request is either the second positional arg or `raw_request`
        request = args[1] if len(args) > 1 else kwargs["raw_request"]

        handler_task = asyncio.create_task(handler_func(*args, **kwargs))
        cancellation_task = asyncio.create_task(listen_for_disconnect(request))

        tasks = (handler_task, cancellation_task)
        stack = request.scope.get("fastapi_inner_astack")
        interrupted = None
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        except asyncio.CancelledError as exc:
            interrupted = exc
            done = set()

        # Transfer only native responses whose lifetime FastAPI owns. Its
        # request stack also runs if the response is never called.
        if (
            stack is not None
            and cancellation_task not in done
            and handler_task in done
            and not handler_task.cancelled()
            and handler_task.exception() is None
            and type(response := handler_task.result()) is StreamingResponse
        ):
            spec = request.scope.get("asgi", {}).get("spec_version", "2.0")
            if tuple(map(int, spec.split("."))) >= (2, 4):
                stack.push_async_callback(_close_stream, response)
                stack.push_async_callback(_drain_request_tasks, cancellation_task)
                return _WatchedStream(response, cancellation_task)

        try:
            await _drain_request_tasks(*tasks)
        except asyncio.CancelledError as exc:
            interrupted = interrupted or exc

        # A late receive error during cleanup must not replace the
        # handler's result. A disconnect observed during cleanup still
        # prevents handing a stream to a departed client.
        disconnected = (
            not cancellation_task.cancelled() and cancellation_task.exception() is None
        )
        failed_read = cancellation_task in done and not disconnected
        succeeded = not handler_task.cancelled() and handler_task.exception() is None
        response = handler_task.result() if succeeded else None
        abandoned = interrupted is not None or failed_read or disconnected
        if isinstance(response, StreamingResponse):
            if abandoned:
                try:
                    await _close_stream(response)
                except asyncio.CancelledError as exc:
                    interrupted = interrupted or exc
            elif stack is not None:
                stack.push_async_callback(_close_stream, response)

        if interrupted is not None or cancellation_task not in done:
            _report_secondary("listener", cancellation_task)
        if abandoned:
            _report_secondary("handler", handler_task)
        if interrupted is not None:
            raise interrupted
        if failed_read:
            cancellation_task.result()
        if disconnected:
            if handler_task in done and succeeded:
                if isinstance(response, StreamingResponse):
                    return Response(background=response.background)
                return response
            return Response()
        if stack is None and type(response) is StreamingResponse:
            spec = request.scope.get("asgi", {}).get("spec_version", "2.0")
            if tuple(map(int, spec.split("."))) >= (2, 4):
                return _WatchedStream(response, request)
        return handler_task.result()

    return wrapper


_ERROR_REF = {"$ref": "#/components/schemas/ErrorResponse"}


def _sse_event_schema(chunk_ref: dict[str, str]) -> dict[str, Any]:
    # One SSE event: `data` is a JSON chunk, a JSON error, or "[DONE]". This is
    # the envelope FastAPI emits for EventSourceResponse routes, but published
    # under `schema` because OpenAPI 3.1 has no `itemSchema`.
    return {
        "type": "object",
        "required": ["data"],
        "properties": {
            "data": {
                "type": "string",
                "anyOf": [
                    {"const": "[DONE]"},
                    {
                        "contentMediaType": "application/json",
                        "contentSchema": chunk_ref,
                    },
                    {
                        "contentMediaType": "application/json",
                        "contentSchema": _ERROR_REF,
                    },
                ],
            },
            "event": {"type": "string"},
            "id": {"type": "string"},
            "retry": {"type": "integer", "minimum": 0},
        },
    }


def json_or_sse_responses(
    unary_model: type[BaseModel],
    chunk_model: type[BaseModel],
    error_responses: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    """Route kwargs for an endpoint answering with ``unary_model`` as JSON, or
    with SSE ``data`` events carrying ``chunk_model`` when ``stream=true``.

    FastAPI only registers models reachable from ``response_model`` or an
    additional response's ``model``. The chunk model rides on the 200 entry,
    which also overwrites the JSON schema, so ``openapi_extra`` restores it.
    """
    unary_ref = {"$ref": f"#/components/schemas/{unary_model.__name__}"}
    chunk_ref = {"$ref": f"#/components/schemas/{chunk_model.__name__}"}
    return {
        "response_model": unary_model,
        "responses": {
            HTTPStatus.OK.value: {
                "model": chunk_model,
                "description": (
                    "JSON body when stream=false; SSE events when stream=true."
                ),
                "content": {
                    "text/event-stream": {"schema": _sse_event_schema(chunk_ref)}
                },
            },
            **error_responses,
        },
        "openapi_extra": {
            "responses": {
                "200": {"content": {"application/json": {"schema": unary_ref}}}
            }
        },
    }


def decrement_server_load(request: Request):
    request.app.state.server_load_metrics -= 1


def load_aware_call(func):
    @functools.wraps(func)
    async def wrapper(*args, **kwargs):
        raw_request = kwargs.get("raw_request", args[1] if len(args) > 1 else None)

        if raw_request is None:
            raise ValueError(
                "raw_request required when server load tracking is enabled"
            )

        if not getattr(raw_request.app.state, "enable_server_load_tracking", False):
            return await func(*args, **kwargs)

        # ensure the counter exists
        if not hasattr(raw_request.app.state, "server_load_metrics"):
            raw_request.app.state.server_load_metrics = 0

        raw_request.app.state.server_load_metrics += 1
        try:
            response = await func(*args, **kwargs)
        except BaseException:
            decrement_server_load(raw_request)
            raise

        if isinstance(response, (JSONResponse, StreamingResponse)):
            # FastAPI unwinds the request stack even when a send fails or
            # an abandoned response never reaches its background tasks.
            stack = raw_request.scope.get("fastapi_inner_astack")
            if stack is not None:
                stack.callback(decrement_server_load, raw_request)
            elif (task := asyncio.current_task()) is not None and task.cancelling():
                # A direct caller without a request stack may discard a late reply.
                decrement_server_load(raw_request)
            elif response.background is None:
                response.background = BackgroundTask(decrement_server_load, raw_request)
            elif isinstance(response.background, BackgroundTasks):
                response.background.add_task(decrement_server_load, raw_request)
            elif isinstance(response.background, BackgroundTask):
                # Convert the single BackgroundTask to BackgroundTasks
                # and chain the decrement_server_load task to it
                tasks = BackgroundTasks()
                tasks.add_task(
                    response.background.func,
                    *response.background.args,
                    **response.background.kwargs,
                )
                tasks.add_task(decrement_server_load, raw_request)
                response.background = tasks
        else:
            decrement_server_load(raw_request)

        return response

    return wrapper


def get_max_tokens(
    max_model_len: int,
    max_tokens: int | None,
    input_length: int,
    default_sampling_params: dict,
    override_max_tokens: int | None = None,
    truncate_prompt_tokens: int | None = None,
) -> int:
    if truncate_prompt_tokens is not None:
        limit = truncate_prompt_tokens
        input_length = min(
            input_length,
            max_model_len if limit == -1 else limit,
        )
    if max_model_len < input_length:
        raise ValueError(
            f"Input length ({input_length}) exceeds model's maximum "
            f"context length ({max_model_len})."
        )
    model_max_tokens = max_model_len - input_length
    platform_max_tokens = current_platform.get_max_output_tokens(input_length)
    fallback_max_tokens = (
        max_tokens
        if max_tokens is not None
        else default_sampling_params.get("max_tokens")
    )

    return min(
        val
        for val in (
            model_max_tokens,
            fallback_max_tokens,
            override_max_tokens,
            platform_max_tokens,
        )
        if val is not None
    )


def should_include_usage(
    stream_options: StreamOptions | None, enable_force_include_usage: bool
) -> tuple[bool, bool]:
    if enable_force_include_usage:
        return True, True
    if stream_options:
        include_usage = bool(stream_options.include_usage)
        include_continuous_usage = include_usage and bool(
            stream_options.continuous_usage_stats
        )
    else:
        include_usage, include_continuous_usage = False, False
    return include_usage, include_continuous_usage


def process_lora_modules(
    args_lora_modules: list[LoRAModulePath], default_mm_loras: dict[str, str] | None
) -> list[LoRAModulePath]:
    from vllm.entrypoints.openai.models.serving import LoRAModulePath

    lora_modules = args_lora_modules
    if default_mm_loras:
        default_mm_lora_paths = [
            LoRAModulePath(
                name=modality,
                path=lora_path,
            )
            for modality, lora_path in default_mm_loras.items()
        ]
        if args_lora_modules is None:
            lora_modules = default_mm_lora_paths
        else:
            lora_modules += default_mm_lora_paths
    return lora_modules


async def validate_json_request(raw_request: Request):
    content_type = raw_request.headers.get("content-type", "").lower()
    media_type = content_type.split(";", maxsplit=1)[0]
    if media_type != "application/json":
        raise RequestValidationError(
            errors=["Unsupported Media Type: Only 'application/json' is allowed"]
        )

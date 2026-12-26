# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Independent DeepSeek Chat Completions recorder for the shared vLLM server."""

from __future__ import annotations

import http.client
import json
import logging
import math
import socket
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from hyper_rl.tool_protocol.protocol import inspect_tool_response

logger = logging.getLogger(__name__)


class _InvalidRequest(ValueError):
    """Distinguish malformed client bodies from failed backend calls."""


class _CallBudgetExceeded(ValueError):
    """Identify exhaustion of the gateway's explicit model-call budget."""


class _ToolResponseFailure(RuntimeError):
    """Preserve the original attribution while terminating one DeepSeek model call."""

    def __init__(self, outcome: dict[str, Any]) -> None:
        """Retain evidence-based failure fields for the session trace."""
        super().__init__(outcome["failure_reason"])
        self.outcome = outcome


class DeepSeekChatProtocol:
    """Preserve DeepSeek chat/tool semantics while collecting exact token evidence."""

    def transform_request(self, body: dict[str, Any], served_model: str) -> dict[str, Any]:
        """Convert a streaming Harness request into one non-streaming vLLM request."""
        if not isinstance(body, dict):
            raise ValueError("DeepSeek request must be a JSON object")
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError("DeepSeek request requires a non-empty messages list")
        request = dict(body)
        request.update(
            {
                "model": served_model,
                "stream": False,
                "logprobs": True,
                "top_logprobs": 0,
                "return_token_ids": True,
            }
        )
        request.pop("stream_options", None)
        effort = request.pop("reasoning_effort", None)
        if effort in {"off", "high", "max"}:
            chat_template_kwargs = request.get("chat_template_kwargs", {})
            if not isinstance(chat_template_kwargs, dict):
                raise ValueError("DeepSeek chat_template_kwargs must be a mapping")
            request["chat_template_kwargs"] = {
                **chat_template_kwargs,
                "enable_thinking": effort != "off",
            }
        elif effort is not None:
            raise ValueError(f"Unsupported DeepSeek reasoning_effort: {effort}")
        return request

    @staticmethod
    def _first_message(response: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        choices = response.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise ValueError("vLLM response omitted its first choice")
        choice = choices[0]
        message = choice.get("message")
        if not isinstance(message, dict):
            raise ValueError("vLLM response omitted its assistant message")
        return choice, message

    def stream_events(self, response: dict[str, Any]) -> Iterable[dict[str, Any]]:
        """Synthesize the OpenAI-compatible SSE chunks consumed by DeepSeek Harness."""
        choice, message = self._first_message(response)
        response_id = str(response.get("id") or f"chatcmpl-{uuid.uuid4().hex}")
        model = str(response.get("model") or "policy")
        created = int(response.get("created") or time.time())
        delta: dict[str, Any] = {"role": "assistant"}
        for name in ("content", "reasoning_content"):
            value = message.get(name)
            if value is not None:
                delta[name] = value
        tool_calls = message.get("tool_calls")
        if isinstance(tool_calls, list):
            delta["tool_calls"] = [
                {**tool_call, "index": index} if isinstance(tool_call, dict) else tool_call
                for index, tool_call in enumerate(tool_calls)
            ]
        yield self._chunk(response_id, model, created, delta, None)
        finish_reason = choice.get("finish_reason")
        if finish_reason is None:
            finish_reason = "tool_calls" if message.get("tool_calls") else "stop"
        final = self._chunk(response_id, model, created, {}, str(finish_reason))
        usage = response.get("usage")
        if isinstance(usage, dict):
            final["usage"] = dict(usage)
        yield final

    @staticmethod
    def _chunk(
        response_id: str,
        model: str,
        created: int,
        delta: dict[str, Any],
        finish_reason: str | None,
    ) -> dict[str, Any]:
        return {
            "id": response_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }


@dataclass
class _Session:
    policy_version: int
    artifact_dir: Path | None
    max_completions: int
    generation: dict[str, Any]
    completions: list[dict[str, Any]] = field(default_factory=list)
    failure: dict[str, Any] | None = None
    closing: bool = False
    active: bool = False
    event_lock: threading.Lock = field(default_factory=threading.Lock)


class _State:
    """Own registered gateway sessions and captured completion events."""
    def __init__(
        self, backend_url: str, model_name: str, request_timeout: float
    ) -> None:
        """Initialize independent DeepSeek protocol and per-session trace storage."""
        self.backend_url = backend_url.rstrip("/")
        self.model_name = model_name
        self.request_timeout = request_timeout
        self.protocol = DeepSeekChatProtocol()
        self.lock = threading.RLock()
        self.idle = threading.Condition(self.lock)
        self.closing = False
        self.sessions: dict[str, _Session] = {}
        self.registering: dict[str, _Session | None] = {}

    def register(self, session_id: str, payload: dict[str, Any], confirm: Callable[[], None] | None = None) -> None:
        """Validate and register a new gateway session and its artifact directory."""
        if not session_id:
            raise ValueError("DeepSeek session ID must be non-empty")
        artifact_value = payload.get("artifact_dir")
        artifact_dir = (
            Path(artifact_value).resolve() if isinstance(artifact_value, str) else None
        )
        if artifact_dir is not None:
            artifact_dir.mkdir(parents=True, exist_ok=True)
        max_completions = int(payload.get("max_completions", 0))
        if max_completions <= 0:
            raise ValueError("DeepSeek session requires positive max_completions")
        generation = payload.get("generation", {})
        if not isinstance(generation, Mapping):
            raise ValueError("DeepSeek session generation settings must be a mapping")
        allowed = {
            "max_tokens",
            "temperature",
            "top_p",
            "top_k",
            "seed",
            "ignore_eos",
            "reasoning_effort",
        }
        unknown = set(generation) - allowed
        if unknown:
            raise ValueError(f"Unknown DeepSeek generation settings: {sorted(unknown)}")
        reasoning_effort = generation.get("reasoning_effort")
        if reasoning_effort not in {None, "off", "high", "max"}:
            raise ValueError(
                "DeepSeek reasoning_effort must be 'off', 'high', or 'max'"
            )
        session = _Session(
            policy_version=int(payload["policy_version"]),
            artifact_dir=artifact_dir,
            max_completions=max_completions,
            generation=dict(generation),
        )
        self._register_session(session_id, session, payload, confirm)

    def _register_session(self, session_id: str, session: _Session, payload: dict[str, Any],
                          confirm: Callable[[], None] | None) -> None:
        """Reserve the ID through storage and receipt delivery without locking unrelated sessions."""
        with self.lock:
            if self.closing:
                raise RuntimeError("DeepSeek gateway is closing")
            if session_id in self.sessions or session_id in self.registering:
                raise ValueError(f"DeepSeek session already exists: {session_id}")
            self.registering[session_id] = None
        confirmed = False
        try:
            self._write_event(session, session_id, "session.registered", payload)
            with self.lock:
                if self.closing:
                    raise RuntimeError("DeepSeek gateway is closing")
                self.registering[session_id] = session
            if confirm is not None:
                confirm()
            confirmed = True
        finally:
            with self.idle:
                del self.registering[session_id]
                if confirmed and not self.closing:
                    self.sessions[session_id] = session
                self.idle.notify_all()

    def get(self, session_id: str) -> _Session:
        """Resolve an existing session without creating implicit request state."""
        with self.idle:
            # A client may send its first request as soon as receipt bytes arrive.
            # Never let a failed receipt bind that request to a later retry.
            pending = self.registering.get(session_id)
            if pending is not None:
                self.idle.wait_for(lambda: self.closing or self.registering.get(session_id) is not pending,
                                   self.request_timeout)
            session = self.sessions.get(session_id)
            if session is None or (pending is not None and pending is not session):
                raise ValueError(f"Unknown DeepSeek session: {session_id}")
            return session

    def stop_admission(self) -> None:
        """Wake queued requests before shutdown starts waiting on active calls."""
        with self.idle:
            self.closing = True
            self.idle.notify_all()

    def _seal(self, session_id: str) -> _Session:
        """Seal under the admission lock before waiting for the active request."""
        session = self.get(session_id)
        session.closing = True
        self.idle.notify_all()
        if not self.idle.wait_for(lambda: not session.active, self.request_timeout):
            raise RuntimeError(f"Timed out draining DeepSeek session: {session_id}")
        return session

    def remove(self, session_id: str) -> None:
        """Release only the session that was sealed, retaining its artifacts."""
        with self.idle:
            session = self._seal(session_id)
            if self.sessions.get(session_id) is not session:
                return
            del self.sessions[session_id]
        self._write_event(session, session_id, "session.released", {})

    def snapshot(self, session_id: str) -> dict[str, Any]:
        """Seal final admission and include any completed in-flight call and failure."""
        with self.idle:
            session = self._seal(session_id)
            return {"policy_version": session.policy_version, "completions": list(session.completions),
                    "failure": session.failure}

    @contextmanager
    def admit(self, session_id: str) -> Iterator[_Session]:
        """Serialize one session from body read through delivery, without blocking other sessions."""
        with self.idle:
            session = self.get(session_id)
            ready = self.idle.wait_for(
                lambda: self.closing or session.closing or not session.active, self.request_timeout
            )
            if self.closing or session.closing:
                raise ValueError(f"DeepSeek session is sealed: {session_id}")
            if not ready:
                error = "Timed out waiting for DeepSeek session admission"
                self.record_failure(session, {
                    "failure_origin": "infrastructure", "failure_reason": error, "trainable": False,
                })
                raise RuntimeError(error)
            if session.failure is not None:
                raise RuntimeError("DeepSeek session has an unresolved request failure")
            session.active = True
        try:
            yield session
        finally:
            with self.idle:
                session.active = False
                self.idle.notify_all()

    def record_failure(self, session: _Session, outcome: dict[str, Any]) -> None:
        """Preserve untrainable failures regardless of subsequent model-budget errors."""
        with self.lock:
            if session.failure is None or (session.failure.get("trainable") is True
                                           and outcome.get("trainable") is not True):
                session.failure = dict(outcome)

    def save_completion(self, session_id: str, record: dict[str, Any]) -> None:
        """Capture a raw response with a contiguous completion ordinal."""
        session = self.get(session_id)
        with self.lock:
            record["ordinal"] = len(session.completions)
            session.completions.append(record)
        self.event(session_id, "completion.recorded", record)

    def event(self, session_id: str, event_type: str, payload: dict[str, Any]) -> None:
        """Append a diagnostic event when the session has artifact storage."""
        try:
            session = self.get(session_id)
        except ValueError:
            return
        self._write_event(session, session_id, event_type, payload)

    @staticmethod
    def _write_event(session: _Session, session_id: str, event_type: str, payload: dict[str, Any]) -> None:
        if session.artifact_dir is None:
            return
        event = {
            "type": event_type,
            "timestamp": time.time(),
            "session_id": session_id,
            "payload": payload,
        }
        event_path = session.artifact_dir / "gateway-events.jsonl"
        with session.event_lock, event_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, ensure_ascii=False) + "\n")


class _Handler(BaseHTTPRequestHandler):
    """Translate HTTP gateway requests into versioned backend completions."""
    server: _GatewayServer
    _response_started = False

    def handle(self) -> None:
        """Bound the initial request line and headers, including clients sending one byte at a time."""
        try:
            self.server.watch(self.connection)
            try:
                super().handle()
            except ValueError as error:
                self._error(HTTPStatus.BAD_GATEWAY, str(error))
        except OSError as error:
            logger.debug("DeepSeek client disconnected: %s", error)
        finally:
            self.server.unwatch(check=False)

    def parse_request(self) -> bool:
        """Stop the header deadline before admission or a management operation waits."""
        valid = super().parse_request()
        self.server.unwatch()
        return valid

    def end_headers(self) -> None:
        """Apply one delivery deadline to headers and all JSON or SSE frames."""
        self.server.watch(self.connection)
        self._response_started = True
        super().end_headers()

    def do_GET(self) -> None:  # pylint: disable=C0103
        """Serve health and captured-session inspection."""
        path = urlparse(self.path).path
        if path == "/healthz":
            self._json(HTTPStatus.OK, {"status": "ok"})
            return
        prefix = "/internal/sessions/"
        if path.startswith(prefix):
            session_id = unquote(path[len(prefix) :])
            try:
                snapshot = self.server.state.snapshot(session_id)
            except ValueError as error:
                self._error(HTTPStatus.NOT_FOUND, str(error))
                return
            except RuntimeError as error:
                self._error(HTTPStatus.SERVICE_UNAVAILABLE, str(error))
                return
            self._json(HTTPStatus.OK, snapshot)
            return
        self._error(HTTPStatus.NOT_FOUND, "Unknown DeepSeek gateway route")

    def do_POST(self) -> None:  # pylint: disable=C0103
        """Register a session or proxy one DeepSeek chat request."""
        path = urlparse(self.path).path
        if path == "/internal/sessions":
            try:
                body = self._request_json()
                session_id = body.pop("session_id", None)
                self.server.state.register(
                    str(session_id or ""), body, lambda: self._json(HTTPStatus.CREATED, {"session_id": session_id}),
                )
            except (KeyError, TypeError, ValueError, OverflowError) as error:
                self._error(HTTPStatus.BAD_REQUEST, str(error))
                return
            except (RuntimeError, OSError) as error:
                self._error(HTTPStatus.SERVICE_UNAVAILABLE, str(error))
                return
            return
        if path.rstrip("/") not in {"/chat/completions", "/v1/chat/completions"}:
            self._error(HTTPStatus.NOT_FOUND, "Unknown DeepSeek gateway route")
            return
        try:
            self._proxy_chat()
        except _InvalidRequest as error:
            self._error(HTTPStatus.BAD_REQUEST, str(error))
        except (RuntimeError, ValueError, TypeError, OSError, OverflowError, http.client.HTTPException) as error:
            logger.exception("DeepSeek gateway request failed")
            self._error(HTTPStatus.BAD_GATEWAY, str(error))

    def do_DELETE(self) -> None:  # pylint: disable=C0103
        """Release one captured session while retaining its artifacts."""
        path = urlparse(self.path).path
        prefix = "/internal/sessions/"
        if not path.startswith(prefix):
            self._error(HTTPStatus.NOT_FOUND, "Unknown DeepSeek gateway route")
            return
        session_id = unquote(path[len(prefix) :])
        try:
            self.server.state.remove(session_id)
        except ValueError as error:
            self._error(HTTPStatus.NOT_FOUND, str(error))
            return
        except (RuntimeError, OSError) as error:
            self._error(HTTPStatus.SERVICE_UNAVAILABLE, str(error))
            return
        self._json(HTTPStatus.OK, {"released": session_id})

    def _proxy_chat(self, original: dict[str, Any] | None = None) -> None:
        """Forward a versioned chat request and capture its completion."""
        session_id = self.headers.get("x-deepseek-harness-session-id", "")
        if not session_id:
            session_id = self._bearer_token()
        with self.server.state.admit(session_id) as session:
            try:
                if original is None:
                    original = self._request_json()
                self._complete_chat(session_id, session, original)
            except _CallBudgetExceeded:
                self.server.state.record_failure(session, {
                    "failure_origin": "model", "failure_reason": "call_budget_exhausted", "trainable": True,
                })
                raise
            except _ToolResponseFailure as error:
                self.server.state.record_failure(session, error.outcome)
                raise
            except (RuntimeError, ValueError, TypeError, OSError, OverflowError, http.client.HTTPException) as error:
                self.server.state.record_failure(session, {
                    "failure_origin": "infrastructure", "failure_reason": str(error)[:2048], "trainable": False,
                })
                raise

    def _complete_chat(self, session_id: str, session: _Session, original: dict[str, Any]) -> None:
        """Keep budget checking, backend execution and evidence capture atomic per session."""
        if len(session.completions) >= session.max_completions:
            raise _CallBudgetExceeded(
                f"DeepSeek session exceeded max_completions={session.max_completions}"
            )
        if session.failure is not None:
            raise RuntimeError("DeepSeek session has an unresolved request failure")
        protocol_request = dict(original)
        reasoning_effort = session.generation.get("reasoning_effort")
        if reasoning_effort is not None:
            protocol_request["reasoning_effort"] = reasoning_effort
        transformed = self.server.state.protocol.transform_request(
            protocol_request, self.server.state.model_name
        )
        transformed.update(
            {
                name: value
                for name, value in session.generation.items()
                if name != "reasoning_effort"
            }
        )
        response = self._backend_request(transformed)
        outcome = inspect_tool_response(response)
        self.server.state.save_completion(
            session_id,
            {
                "timestamp": time.time(),
                "original_request": original,
                "request": transformed,
                "response": response,
                "metadata": {
                    "policy_version": session.policy_version,
                    **outcome,
                },
            },
        )
        if outcome["failure_origin"] is not None:
            raise _ToolResponseFailure(outcome)
        if bool(original.get("stream")):
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self._write_sse(response)
            return
        self._json(HTTPStatus.OK, response)

    def _write_sse(self, response: dict[str, Any]) -> None:
        """Propagate delivery failures without appending a second HTTP response."""
        done = b"data: [DONE]\n\n"
        total = len(done)
        for event in self.server.state.protocol.stream_events(response):
            payload = json.dumps(event, ensure_ascii=False).encode("utf-8")
            frame = b"data: " + payload + b"\n\n"
            total += len(frame)
            if total > self.server.max_response_bytes:
                raise ValueError("DeepSeek SSE exceeds max_response_bytes")
            self.wfile.write(frame)
            self.wfile.flush()
        self.wfile.write(done)
        self.wfile.flush()
        self.server.unwatch()

    def _backend_request(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Keep the backend socket cancellable through response headers and body."""
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        if len(data) > self.server.max_request_bytes:
            raise ValueError("DeepSeek backend request exceeds max_request_bytes")
        url = urlparse(self.server.state.backend_url)
        if url.scheme not in {"http", "https"} or not url.hostname:
            raise ValueError("DeepSeek backend requires an HTTP or HTTPS URL")
        client = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
        with closing(client(url.hostname, url.port, timeout=self.server.connect_timeout())) as connection:
            connection.connect()
            self.server.watch(connection.sock)
            try:
                connection.request(
                    "POST", f"{url.path}/v1/chat/completions", data, {"Content-Type": "application/json"}
                )
                with connection.getresponse() as response:
                    body = self._read_backend(response)
            finally:
                self.server.unwatch()
        try:
            decoded = json.loads(body)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise RuntimeError("vLLM chat completion returned invalid JSON") from error
        if not isinstance(decoded, dict):
            raise RuntimeError("vLLM chat completion returned a non-object response")
        return decoded

    def _read_backend(self, response: http.client.HTTPResponse) -> bytes:
        """Bound both successful and error bodies, never accepting truncated evidence."""
        limit = self.server.max_response_bytes
        if response.length is not None and response.length > limit:
            raise ValueError("DeepSeek backend response exceeds max_response_bytes")
        body = response.read(limit + 1)
        if len(body) > limit:
            raise ValueError("DeepSeek backend response exceeds max_response_bytes")
        if response.length:
            raise ValueError("DeepSeek backend response ended before Content-Length")
        if not 200 <= response.status < 300:
            detail = body[:1024].decode("utf-8", errors="replace")
            raise RuntimeError(f"vLLM chat completion failed with HTTP {response.status}: {detail}")
        return body

    def _request_json(self) -> dict[str, Any]:
        """Read and validate the HTTP request body as a JSON object."""
        if self.headers.get_all("Transfer-Encoding"):
            raise _InvalidRequest("Transfer-Encoding is unsupported")
        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdecimal():
            raise _InvalidRequest("Invalid Content-Length")
        try:
            length = int(lengths[0])
        except ValueError as error:
            raise _InvalidRequest("Invalid Content-Length") from error
        if length <= 0:
            raise _InvalidRequest("Request body must be non-empty")
        if length > self.server.max_request_bytes:
            raise _InvalidRequest("DeepSeek request exceeds max_request_bytes")
        self.server.watch(self.connection)
        try:
            encoded = self.rfile.read(length)
        finally:
            self.server.unwatch()
        if len(encoded) != length:
            raise _InvalidRequest("Request body ended before Content-Length")
        try:
            body = json.loads(encoded)
        except (ValueError, RecursionError) as error:
            raise _InvalidRequest("Request body must be valid JSON") from error
        if not isinstance(body, dict):
            raise _InvalidRequest("Request body must be a JSON object")
        return body

    def _bearer_token(self) -> str:
        authorization = self.headers.get("Authorization", "")
        prefix = "Bearer "
        if not authorization.startswith(prefix) or not authorization[len(prefix) :]:
            raise ValueError("DeepSeek gateway requires a session identity")
        return authorization[len(prefix) :]

    def _json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        if len(body) > self.server.max_response_bytes:
            if status < HTTPStatus.BAD_REQUEST:
                raise ValueError("DeepSeek response exceeds max_response_bytes")
            body = b""
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        self.server.unwatch()

    def _error(self, status: HTTPStatus, message: str) -> None:
        if not self._response_started:
            self._json(status, {"error": {"message": message[:2048], "type": "gateway_error"}})

    # BaseHTTPRequestHandler's first argument is positional; avoid shadowing the format builtin.
    def log_message(self, format_string: str, *args: Any) -> None:  # pylint: disable=arguments-differ
        """Route HTTP diagnostics through the application logger."""
        logger.debug("DeepSeek gateway: " + format_string, *args)


class _GatewayServer(ThreadingHTTPServer):
    """Track all handlers, including clients that have not yet supplied a session."""

    allow_reuse_address = True

    def __init__(
        self, address: tuple[str, int], state: _State, max_request_bytes: int, max_response_bytes: int,
        shutdown_timeout: float,
    ) -> None:
        """Bind the request handler to this gateway's protocol and sessions."""
        self.state = state
        self.max_request_bytes = max_request_bytes
        self.max_response_bytes = max_response_bytes
        self.shutdown_timeout = shutdown_timeout
        self._drain_deadline = math.inf
        self.workers: set[threading.Thread] = set()
        self._sockets: dict[threading.Thread, tuple[socket.socket, float]] = {}
        self._aborted = False
        self._io_lock = threading.Lock()
        super().__init__(address, _Handler)

    def process_request(self, request: socket.socket, client_address: tuple[str, int]) -> None:
        """Register threads before starting them so shutdown cannot miss a new handler."""
        worker = threading.Thread(
            target=self.process_request_thread, args=(request, client_address),
            name="hyper-rl-deepseek-request", daemon=True,
        )
        self.workers.add(worker)
        worker.start()

    def connect_timeout(self) -> float:
        """Limit TCP setup while no connected socket is available for cancellation."""
        remaining = self._drain_deadline - time.monotonic()
        if remaining <= 0 or self._aborted:
            raise ConnectionAbortedError("DeepSeek gateway drain timed out")
        return min(self.state.request_timeout, self.shutdown_timeout, remaining)

    def watch(self, connection: socket.socket) -> None:
        """Track a hard phase deadline in addition to the socket inactivity timeout."""
        connection.settimeout(self.state.request_timeout)
        with self._io_lock:
            if self._aborted:
                raise ConnectionAbortedError("DeepSeek gateway drain timed out")
            self._sockets[threading.current_thread()] = (connection, time.monotonic() + self.state.request_timeout)

    def unwatch(self, *, check: bool = True) -> None:
        """Stop watching a completed phase, rejecting late reads even if JSON looks complete."""
        with self._io_lock:
            entry = self._sockets.pop(threading.current_thread(), None)
        if check and entry is not None:
            if self._aborted:
                raise ConnectionAbortedError("DeepSeek gateway drain timed out")
            if time.monotonic() >= entry[1]:
                raise TimeoutError("DeepSeek gateway I/O exceeded request_timeout")

    def _interrupt(self, *, abort: bool) -> None:
        with self._io_lock:
            self._aborted |= abort
            for connection, deadline in self._sockets.values():
                if abort or time.monotonic() >= deadline:
                    try:
                        connection.shutdown(socket.SHUT_RDWR)
                        # makefile() keeps the handle alive, and shutdown alone may leave a
                        # Windows reader blocked until the peer sends another byte.
                        socket.close(connection.detach())
                    except OSError:
                        # The handler can finish and close its socket concurrently.
                        continue

    def service_actions(self) -> None:
        """Expire trickling reads without creating a timer thread for every socket."""
        self._interrupt(abort=False)
        self.workers = {worker for worker in self.workers if worker.is_alive()}

    def drain(self) -> None:
        """Wait on a single deadline across all HTTP handlers and cancel stalled I/O."""
        self._drain_deadline = time.monotonic() + self.shutdown_timeout
        while self.workers:
            remaining = self._drain_deadline - time.monotonic()
            if remaining <= 0:
                self._interrupt(abort=True)
                cleanup = time.monotonic() + 0.5
                for worker in self.workers:
                    worker.join(max(0.0, cleanup - time.monotonic()))
                self.service_actions()
                raise RuntimeError("Timed out draining DeepSeek gateway requests")
            next(iter(self.workers)).join(min(remaining, 0.025))
            self.service_actions()


class DeepSeekGateway:
    """Own the protocol adapter used only by DeepSeek Harness episodes."""

    def __init__(
        self,
        host: str,
        port: int,
        backend_url: str,
        model_name: str,
        request_timeout: float,
        *,
        max_request_bytes: int = 8 * 1024 * 1024,
        max_response_bytes: int = 32 * 1024 * 1024,
        shutdown_timeout_seconds: float = 5.0,
    ) -> None:
        """Initialize an unstarted DeepSeek gateway."""
        if not host:
            raise ValueError("DeepSeek gateway host must be non-empty")
        if not 0 <= port < 65536:
            raise ValueError("DeepSeek gateway port must be in [0, 65535]")
        for name, limit in (("max_request_bytes", max_request_bytes), ("max_response_bytes", max_response_bytes)):
            if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
                raise ValueError(f"DeepSeek gateway {name} must be a positive integer")
        timeouts = (("request_timeout", request_timeout), ("shutdown_timeout_seconds", shutdown_timeout_seconds))
        for name, timeout in timeouts:
            if isinstance(timeout, bool) or not math.isfinite(timeout) or timeout <= 0:
                raise ValueError(f"DeepSeek gateway {name} must be finite and positive")
        self._server = _GatewayServer(
            (host, port), _State(backend_url, model_name, request_timeout),
            max_request_bytes, max_response_bytes, shutdown_timeout_seconds,
        )
        self._lifecycle = threading.Lock()
        self._thread: threading.Thread | None = None

    @property
    def address(self) -> tuple[str, int]:
        """Return the bound gateway address."""
        host, port = self._server.server_address[:2]
        return str(host), int(port)

    def start(self) -> None:
        """Start request serving on a daemon thread."""
        with self._lifecycle:
            if self._server.state.closing:
                raise RuntimeError("DeepSeek gateway is closed")
            if self._thread is not None:
                raise RuntimeError("DeepSeek gateway is already running")
            thread = threading.Thread(
                target=self._server.serve_forever, kwargs={"poll_interval": 0.025},
                name="hyper-rl-deepseek-gateway", daemon=True,
            )
            thread.start()
            self._thread = thread

    def close(self) -> None:
        """Seal admission before draining, always releasing the listening socket."""
        with self._lifecycle:
            self._server.state.stop_admission()
            try:
                if self._thread is not None:
                    self._server.shutdown()
                    self._thread.join(timeout=self._server.shutdown_timeout)
                    if self._thread.is_alive():
                        raise RuntimeError("DeepSeek gateway thread did not stop")
                    self._thread = None
            finally:
                self._server.server_close()
            self._server.drain()

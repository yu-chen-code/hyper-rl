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
"""DeepSeek gateway lifecycle and evidence checks over loopback HTTP."""

from __future__ import annotations

import http.client
import json
import socket
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch

from hyper_rl.agentic.ds_harness.gateway import DeepSeekGateway

_SESSIONS = "/internal/sessions"
_SESSION = _SESSIONS + "/episode"
_CHAT = "/v1/chat/completions"
_MESSAGE = {"messages": [{"role": "user", "content": "question"}]}
_ANSWER = {
    "prompt_token_ids": [42, 3],
    "choices": [{
        "message": {"content": "answer"}, "finish_reason": "stop", "token_ids": [17],
        "logprobs": {"content": [{"token_id": 17, "logprob": -0.25}]},
    }],
}


class _Backend(BaseHTTPRequestHandler):
    """Model one controllable vLLM exchange, including stalled and truncated responses."""

    def do_POST(self) -> None:  # pylint: disable=invalid-name
        """Publish the exact transformed request before waiting for release."""
        self.server.calls.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        self.server.entered.set()
        if not self.server.release.wait(4):
            return
        try:
            self.send_response(self.server.status)
            self.send_header("Content-Length", str(len(self.server.body) + self.server.missing))
            self.end_headers()
            self.wfile.write(self.server.body)
        except ConnectionError:
            # Timeout tests intentionally interrupt this exchange from the gateway.
            return


class TestDeepSeekGateway(unittest.TestCase):
    """Exercise both sides of the gateway without a model runtime or external network."""

    def setUp(self) -> None:
        """Start one controllable backend on an ephemeral loopback port."""
        self.backend = HTTPServer(("127.0.0.1", 0), _Backend)
        self.backend.entered = threading.Event()
        self.backend.release = threading.Event()
        self.backend.calls = []
        self.backend.body = json.dumps(_ANSWER).encode()
        self.backend.missing = 0
        self.backend.status = 200
        thread = threading.Thread(target=self.backend.serve_forever, args=(0.025,), daemon=True)
        thread.start()
        self.addCleanup(self.backend.server_close)
        self.addCleanup(thread.join, 2)
        self.addCleanup(self.backend.shutdown)
        self.addCleanup(self.backend.release.set)
        self.backend_url = f"http://127.0.0.1:{self.backend.server_port}"

    def _start(self, timeout: float = 2, **options: Any) -> None:
        self.gateway = DeepSeekGateway("127.0.0.1", 0, self.backend_url, "policy", timeout, **options)
        self.gateway.start()
        self.addCleanup(self.gateway.close)
        self.addCleanup(self.backend.release.set)
        self.state = self.gateway._server.state
        status, _ = self._request("POST", _SESSIONS, {
            "session_id": "episode", "max_completions": 1, "policy_version": 7,
        })
        self.assertEqual(status, 201)

    def _request(self, method: str = "POST", path: str = _CHAT, body: dict | None = None) -> tuple[int, Any]:
        with closing(http.client.HTTPConnection(*self.gateway.address, timeout=3)) as connection:
            data = json.dumps(_MESSAGE if body is None else body).encode() if method == "POST" else None
            connection.request(method, path, data, {"Authorization": "Bearer episode"})
            with connection.getresponse() as response:
                content = response.read()
                if response.headers.get("Content-Type") == "text/event-stream":
                    return response.status, content
                return response.status, json.loads(content) if content else None

    def _assert_infrastructure_failure(self) -> dict:
        status, snapshot = self._request("GET", _SESSION)
        self.assertEqual(status, 200)
        self.assertEqual(snapshot["failure"]["failure_origin"], "infrastructure")
        self.assertIs(snapshot["failure"]["trainable"], False)
        return snapshot

    def test_failed_registration_never_admits_calls_and_can_be_retried(self) -> None:
        """A failed trace append releases the ID without granting inference access."""
        self._start()
        self.assertEqual(self._request("DELETE", _SESSION)[0], 200)
        self.backend.release.set()
        with TemporaryDirectory() as directory:
            payload = {"session_id": "episode", "max_completions": 1, "policy_version": 7,
                       "artifact_dir": directory}
            blocked = Path(directory) / "gateway-events.jsonl"
            blocked.mkdir()
            self.assertEqual(self._request("POST", _SESSIONS, payload)[0], 503)
            self.assertEqual(self._request()[0], 502)
            self.assertFalse(self.backend.calls)
            blocked.rmdir()
            self.assertEqual(self._request("POST", _SESSIONS, payload)[0], 201)
            self.assertEqual(self._request()[0], 200)
            self.assertEqual(len(self.backend.calls), 1)
            self.assertEqual(self._request("DELETE", _SESSION)[0], 200)

    def test_oversized_registration_receipt_never_publishes_the_session(self) -> None:
        """A UUID can fit the request but exceed the configured response limit."""
        self._start(max_response_bytes=32)
        identity = "0" * 32
        payload = {"session_id": identity, "max_completions": 1, "policy_version": 7}
        self.assertGreater(len(json.dumps({"session_id": identity})), 32)
        self.assertGreaterEqual(self._request("POST", _SESSIONS, payload)[0], 400)
        with self.assertRaisesRegex(ValueError, "Unknown"):
            self.state.get(identity)
        self.gateway._server.max_response_bytes = 4096
        self.assertEqual(self._request("POST", _SESSIONS, payload)[0], 201)
        self.assertEqual(self.state.get(identity).policy_version, 7)

    def test_failed_registration_delivery_releases_waiting_calls_and_id(self) -> None:
        """An unconfirmed session must not receive inference, even from a racing caller."""
        self._start()
        self.assertEqual(self._request("DELETE", _SESSION)[0], 200)
        payload = {"session_id": "episode", "max_completions": 1, "policy_version": 7}
        handler = self.gateway._server.RequestHandlerClass
        original = handler._json
        entered, release = threading.Event(), threading.Event()

        def interrupt_receipt(request, status, data):
            if status == 201:
                entered.set()
                release.wait(3)
                raise TimeoutError("Interrupted registration receipt")
            return original(request, status, data)

        self.backend.release.set()
        with patch.object(handler, "_json", interrupt_receipt), ThreadPoolExecutor(2) as pool:
            receipt = pool.submit(self._request, "POST", _SESSIONS, payload)
            try:
                self.assertTrue(entered.wait(1))
                chat = pool.submit(self._request)
                self.assertFalse(self.backend.entered.wait(0.1))
            finally:
                release.set()
            self.assertGreaterEqual(receipt.result(timeout=2)[0], 400)
            self.assertEqual(chat.result(timeout=2)[0], 502)
        self.assertFalse(self.backend.calls)
        self.assertEqual(self._request("POST", _SESSIONS, payload)[0], 201)
        self.assertEqual(self._request()[0], 200)

    def test_registration_in_progress_is_private_and_rechecks_shutdown(self) -> None:
        """Block event storage without locking out other sessions or racing shutdown."""
        self._start()
        entered, release = threading.Event(), threading.Event()
        payload = {"policy_version": 1, "max_completions": 1}

        def block_event(*_args):
            entered.set()
            if not release.wait(3):
                raise TimeoutError("Registration test failed to release event storage")

        with patch.object(self.state, "_write_event", side_effect=block_event), ThreadPoolExecutor(1) as pool:
            pending = pool.submit(self.state.register, "pending", payload)
            try:
                self.assertTrue(entered.wait(1))
                with self.assertRaisesRegex(ValueError, "Unknown"):
                    self.state.get("pending")
                with self.assertRaisesRegex(ValueError, "already exists"):
                    self.state.register("pending", payload)
                self.assertEqual(self.state.get("episode").policy_version, 7)
                self.state.stop_admission()
            finally:
                release.set()
            with self.assertRaisesRegex(RuntimeError, "closing"):
                pending.result(timeout=1)
        self.assertFalse(self.state.registering)
        self.assertNotIn("pending", self.state.sessions)

    def test_snapshot_seals_before_waiting_and_retains_streamed_call(self) -> None:
        """A late call cannot consume budget during the final snapshot."""
        self._start()
        original = {**_MESSAGE, "stream": True}
        with ThreadPoolExecutor(2) as pool:
            first = pool.submit(self._request, "POST", _CHAT, original)
            self.assertTrue(self.backend.entered.wait(1))
            snapshot = pool.submit(self._request, "GET", _SESSION)
            try:
                with self.state.idle:
                    self.assertTrue(self.state.idle.wait_for(lambda: self.state.get("episode").closing, 1))
                self.assertFalse(snapshot.done())
                self.assertEqual(self._request()[0], 502)
            finally:
                self.backend.release.set()
            status, stream = first.result(timeout=2)
            self.assertEqual(status, 200)
            self.assertTrue(stream.endswith(b"data: [DONE]\n\n"))
            status, captured = snapshot.result(timeout=2)
        self.assertEqual(status, 200)
        self.assertIsNone(captured["failure"])
        record, = captured["completions"]
        self.assertEqual(record["original_request"], original)
        self.assertEqual(record["response"], _ANSWER)
        self.assertEqual(record["metadata"]["policy_version"], 7)
        self.assertEqual(record["ordinal"], 0)
        self.assertEqual(self.backend.calls, [record["request"]])
        self.assertFalse(record["request"]["stream"])
        self.assertEqual(self._request("DELETE", _SESSION)[0], 200)

    def test_concurrent_calls_consume_one_budget_slot(self) -> None:
        """Concurrent valid requests preserve the explicit model-budget classification."""
        self._start()
        with ThreadPoolExecutor(2) as pool:
            first = pool.submit(self._request)
            self.assertTrue(self.backend.entered.wait(1))
            second = pool.submit(self._request)
            self.backend.release.set()
            self.assertEqual(first.result(timeout=2), (200, _ANSWER))
            self.assertEqual(second.result(timeout=2)[0], 502)
        _, captured = self._request("GET", _SESSION)
        self.assertEqual(len(self.backend.calls), 1)
        self.assertEqual(captured["failure"], {
            "failure_origin": "model", "failure_reason": "call_budget_exhausted", "trainable": True,
        })

    def test_close_drains_active_call_and_rejects_new_sessions(self) -> None:
        """Concurrent close callers both wait for the same in-flight exchange."""
        self._start()
        with ThreadPoolExecutor(3) as pool:
            pending = pool.submit(self._request)
            self.assertTrue(self.backend.entered.wait(1))
            stops = [pool.submit(self.gateway.close) for _ in range(2)]
            try:
                with self.state.idle:
                    self.assertTrue(self.state.idle.wait_for(lambda: self.state.closing, 1))
                with self.assertRaisesRegex(RuntimeError, "closing"):
                    self.state.register("new", {"policy_version": 7, "max_completions": 1})
                self.assertFalse(any(stop.done() for stop in stops))
            finally:
                self.backend.release.set()
            self.assertEqual(pending.result(timeout=2), (200, _ANSWER))
            for stop in stops:
                stop.result(timeout=2)
        self.assertFalse(self.gateway._server.workers)
        self.gateway.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            self.gateway.start()
        with self.assertRaises(OSError):
            socket.create_connection(self.gateway.address, timeout=0.2)

    def test_close_timeout_interrupts_stalled_backend_and_can_be_retried(self) -> None:
        """A blocked backend must not survive shutdown or yield a trainable episode."""
        self._start(timeout=10, shutdown_timeout_seconds=0.1)
        with ThreadPoolExecutor(1) as pool:
            pending = pool.submit(self._request)
            self.assertTrue(self.backend.entered.wait(1))
            started = time.monotonic()
            with self.assertRaisesRegex(RuntimeError, "Timed out draining"):
                self.gateway.close()
            self.assertLess(time.monotonic() - started, 1.5)
            with self.assertRaises((ConnectionError, http.client.RemoteDisconnected)):
                pending.result(timeout=1)
        self.assertFalse(any(worker.is_alive() for worker in self.gateway._server.workers))
        self.gateway.close()
        captured = self.state.snapshot("episode")
        self.assertEqual(captured["failure"]["failure_origin"], "infrastructure")
        self.assertEqual(captured["completions"], [])

    def test_backend_connect_timeout_is_bounded_before_socket_tracking(self) -> None:
        """The unconnected backend must use the shorter shutdown budget and fail closed."""
        self._start(timeout=10, shutdown_timeout_seconds=0.25)
        with closing(http.client.HTTPConnection(*self.gateway.address, timeout=2)) as client:
            client.connect()
            with patch.object(http.client.HTTPConnection, "connect", autospec=True,
                              side_effect=TimeoutError("connect timed out")) as connect:
                client.request("POST", _CHAT, json.dumps(_MESSAGE), {"Authorization": "Bearer episode"})
                with client.getresponse() as response:
                    self.assertEqual(response.status, 502)
            connect.assert_called_once()
            self.assertEqual(connect.call_args.args[0].timeout, 0.25)
        self.assertEqual(self._assert_infrastructure_failure()["completions"], [])

    def test_bad_framing_does_not_reach_backend(self) -> None:
        """Reject ambiguous lengths, unbounded encodings and oversized bodies before reading them."""
        self._start(max_request_bytes=512)
        for headers in (
            [("Content-Length", "513")], [("Content-Length", "-1")],
            [("Content-Length", "2"), ("Content-Length", "2")],
            [("Content-Length", "2"), ("Transfer-Encoding", "chunked")],
        ):
            connection = http.client.HTTPConnection(*self.gateway.address, timeout=1)
            with self.subTest(headers=headers), closing(connection):
                connection.putrequest("POST", _SESSIONS)
                for name, value in headers:
                    connection.putheader(name, value)
                connection.endheaders()
                self.assertEqual(connection.getresponse().status, 400)
        with closing(http.client.HTTPConnection(*self.gateway.address, timeout=1)) as connection:
            connection.request("POST", _CHAT, b"{}", {"Content-Length": "5", "Authorization": "Bearer episode"})
            connection.sock.shutdown(socket.SHUT_WR)
            self.assertEqual(connection.getresponse().status, 400)
        self.assertEqual(self._assert_infrastructure_failure()["completions"], [])
        self.assertEqual(self.backend.calls, [])

    def test_backend_sends_short_but_parseable_json(self) -> None:
        """Valid JSON cannot compensate for missing declared backend bytes."""
        self._start()
        self.backend.missing = 1
        self.backend.release.set()
        self.assertEqual(self._request()[0], 502)
        captured = self._assert_infrastructure_failure()
        self.assertIn("Content-Length", captured["failure"]["failure_reason"])
        self.assertEqual(captured["completions"], [])

    def test_read_deadline_stops_trickling_body(self) -> None:
        """Continual partial reads cannot reset the wall-clock limit for an admitted request."""
        self._start(timeout=0.25)
        with socket.create_connection(self.gateway.address, timeout=1) as client:
            client.sendall(b"POST /v1/chat/completions HTTP/1.0\r\nAuthorization: Bearer episode\r\n"
                           b"Content-Length: 512\r\n\r\n{")
            client.settimeout(0.03)
            deadline = time.monotonic() + 1.5
            while time.monotonic() < deadline:
                try:
                    client.sendall(b" ")
                    client.recv(1)
                    break
                except TimeoutError:
                    continue
                except ConnectionError:
                    break
            else:
                self.fail(f"Body still accepted after {deadline=}")
        captured = self._assert_infrastructure_failure()
        self.assertEqual(captured["completions"], [])
        self.assertEqual(self.backend.calls, [])

    def test_management_drain_timeout_preserves_trace(self) -> None:
        """Timed-out GET and DELETE return bounded errors and retain the busy session."""
        self._start(timeout=0.15)
        with self.state.admit("episode"):
            for method in ("GET", "DELETE"):
                status, body = self._request(method, _SESSION)
                self.assertEqual(status, 503)
                self.assertIn("Timed out draining", body["error"]["message"])
            self.assertTrue(self.state.get("episode").closing)
        self.assertEqual(self._request("DELETE", _SESSION)[0], 200)

    def test_stream_limit_invalidates_delivery_without_losing_backend_evidence(self) -> None:
        """Failed streaming cannot append JSON errors or discard the actual sampled tokens."""
        self._start(max_response_bytes=350)
        self.backend.release.set()
        status, stream = self._request(body={**_MESSAGE, "stream": True})
        self.assertEqual(status, 200)
        self.assertNotIn(b"HTTP/", stream)
        self.assertNotIn(b"[DONE]", stream)
        captured = self.state.snapshot("episode")
        self.assertIs(captured["failure"]["trainable"], False)
        self.assertEqual(captured["failure"]["failure_origin"], "infrastructure")
        self.assertEqual(captured["completions"][0]["response"], _ANSWER)
        self.assertEqual(self._request("GET", _SESSION)[0], 502)

    def test_oversized_error_cannot_become_model_failure(self) -> None:
        """Bound error bodies before decoding or reflecting backend details."""
        self._start(max_response_bytes=1024)
        self.backend.status = 500
        self.backend.body = b"private diagnostic" * 100
        self.backend.release.set()
        status, body = self._request()
        self.assertEqual(status, 502)
        self.assertIn("max_response_bytes", body["error"]["message"])
        self.assertNotIn("private diagnostic", body["error"]["message"])
        self.assertEqual(self._assert_infrastructure_failure()["completions"], [])

    def test_constructor_rejects_unbounded_limits(self) -> None:
        """Invalid direct constructor arguments fail before binding a socket."""
        for key, value in (
            ("request_timeout", float("nan")), ("shutdown_timeout_seconds", 0),
            ("max_request_bytes", True), ("max_response_bytes", -1),
        ):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                options = {"request_timeout": 1, key: value}
                DeepSeekGateway("127.0.0.1", 0, self.backend_url, "policy", **options)

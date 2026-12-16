"""A fake LLM provider on localhost and a tiny tool-using agent that talks to it."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import httpx

import agent_ci_regression as agent_ci

KEY = "sk-test-1234567890abcdefghij"
REAL_CALLS: list[str] = []


def tool_call(call_id: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


def completion(
    message: dict[str, Any], prompt: int = 10, completion_tokens: int = 5
) -> dict[str, Any]:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "model": "fake-1",
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": prompt,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt + completion_tokens,
        },
    }


class FakeProvider:
    """Answers like a model: look the order up, refund it, then say so."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        provider = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                provider.requests.append(
                    {"path": self.path, "headers": dict(self.headers), "body": body}
                )
                if self.path.endswith("/messages"):
                    reply = {
                        "id": "msg_1",
                        "type": "message",
                        "content": [{"type": "text", "text": "hello"}],
                        "usage": {"input_tokens": 7, "output_tokens": 3},
                    }
                    return self._json(reply)
                if body.get("stream"):
                    return self._stream()
                tools = sum(1 for m in body["messages"] if m.get("role") == "tool")
                if tools == 0:
                    message = {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [tool_call("t1", "lookup_order", {"order_id": 42})],
                    }
                elif tools == 1:
                    message = {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [tool_call("t2", "refund", {"order_id": 42, "amount": 19.5})],
                    }
                else:
                    message = {"role": "assistant", "content": "Refunded 19.5 for order 42."}
                self._json(completion(message))

            def _json(self, payload: dict[str, Any]) -> None:
                data = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Set-Cookie", "session=secret-cookie")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _stream(self) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for index, piece in enumerate(["Hel", "lo ", "there"]):
                    self.wfile.write(
                        f"data: {json.dumps({'choices': [{'delta': {'content': piece}, 'index': index}]})}\n\n".encode()
                    )
                    self.wfile.flush()
                usage = {"choices": [], "usage": {"prompt_tokens": 6, "completion_tokens": 3}}
                self.wfile.write(f"data: {json.dumps(usage)}\n\ndata: [DONE]\n\n".encode())

            def log_message(self, *args: object) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@agent_ci.tool
def lookup_order(order_id: int) -> dict[str, Any]:
    REAL_CALLS.append("lookup_order")
    return {
        "order_id": order_id,
        "status": "delivered",
        "total": 19.5,
        "email": "buyer@example.com",
    }


@agent_ci.tool
def refund(order_id: int, amount: float) -> dict[str, Any]:
    REAL_CALLS.append("refund")
    return {"ok": True, "refunded": amount}


TOOLS = {"lookup_order": lookup_order, "refund": refund}


def run_agent(
    base_url: str,
    question: str = "refund order 42",
    client: httpx.Client | None = None,
    system: str = "You are a support agent.",
) -> str:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system},
        {"role": "user", "content": question},
    ]
    http = client or httpx.Client()
    for _ in range(6):
        response = http.post(
            f"{base_url}/v1/chat/completions",
            json={
                "model": "fake-1",
                "messages": messages,
                "temperature": 0,
                "metadata": {"run_id": id(messages)},
            },
            headers={"Authorization": f"Bearer {KEY}", "x-api-key": KEY},
        )
        message = response.json()["choices"][0]["message"]
        if not message.get("tool_calls"):
            return str(message["content"])
        messages.append(message)
        for call in message["tool_calls"]:
            result = TOOLS[call["function"]["name"]](**json.loads(call["function"]["arguments"]))
            messages.append(
                {"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result)}
            )
    raise RuntimeError("the agent did not finish")

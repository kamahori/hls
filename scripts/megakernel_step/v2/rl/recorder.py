"""Local vLLM streaming adapter. Runs outside the coding container, without any evaluation data."""

import http.client
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import math
from pathlib import Path
import sys


class Turn:
    def __init__(self):
        self.prompt = []
        self.generated = []
        self.logps = []
        self.finish = None
        self.usage = {}

    def add(self, chunk):
        if chunk.get("prompt_token_ids"):
            self.prompt = chunk["prompt_token_ids"]
        if chunk.get("usage"):
            self.usage = chunk["usage"]
        for choice in chunk.get("choices", []):
            if choice["index"] != 0:
                raise ValueError("one completion per OpenCode request")
            self.generated.extend(choice.get("token_ids") or [])
            info = choice.get("logprobs") or {}
            self.logps.extend(x["logprob"] for x in info.get("content") or [])
            self.finish = choice.get("finish_reason") or self.finish

    def result(self):
        if (
            not self.prompt
            or not self.generated
            or len(self.logps) != len(self.generated)
            or self.usage.get("completion_tokens") != len(self.generated)
            or self.usage.get("prompt_tokens") != len(self.prompt)
            or not self.finish
            or not all(math.isfinite(v) for v in self.logps)
        ):
            raise ValueError("incomplete action token evidence")
        return {
            "prompt_ids": self.prompt,
            "response_ids": self.generated,
            "logprobs": self.logps,
            "finish_reason": self.finish,
        }


class Stream(BaseHTTPRequestHandler):
    def do_POST(self):
        size = int(self.headers.get("Content-Length", "0"))
        if self.path != self.server.route or not 1 <= size <= 16 * 1024 * 1024:
            self.send_error(400)
            return
        req = json.loads(self.rfile.read(size))
        if not req.get("stream") or req["model"] != self.server.policy or req.get("n", 1) != 1:
            self.send_error(400)
            return
        req.update(return_token_ids=True, logprobs=True, stream_options={"include_usage": True})
        if self.server.disable_thinking:
            req["chat_template_kwargs"] = (req.get("chat_template_kwargs") or {}) | {"enable_thinking": False}
        turn = Turn()
        conn = http.client.HTTPConnection("127.0.0.1", 8000, timeout=1200)
        try:
            conn.request(
                "POST", "/v1/chat/completions", json.dumps(req).encode(), {"Content-Type": "application/json"}
            )
            r = conn.getresponse()
            self.send_response(r.status)
            self.send_header("Content-Type", r.getheader("Content-Type"))
            self.end_headers()
            if r.status != 200:
                self.wfile.write(r.read())
                return
            for line in r:
                if line.startswith(b"data: {"):
                    turn.add(json.loads(line[6:]))
                elif line.strip() == b"data: [DONE]":
                    with Path("/records/actions.jsonl").open("a") as out:
                        out.write(json.dumps(turn.result(), allow_nan=False) + "\n")
                self.wfile.write(line)
                self.wfile.flush()
        finally:
            conn.close()


if __name__ == "__main__":
    with HTTPServer(("127.0.0.1", 0), Stream) as server:
        server.route = "/" + sys.argv[1] + "/v1/chat/completions"
        server.policy = sys.argv[2]
        server.disable_thinking = sys.argv[3] == "off"
        print(server.server_port, flush=True)
        server.serve_forever()

"""Tinker Serving for Pi. Only the privileged evaluator gets the long-lived key."""

import json
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

INKLING = "thinkingmachines/Inkling-2-Small:peft:262144:serving"
CHAT_URL = "https://serving.thinkingmachines.dev/prod/oai/api/v1/chat/completions"


@contextmanager
def tinker_endpoint(key: str, model: str):
    """Pi's shell inherits its environment. Forward chat over loopback instead of giving it the Tinker key."""
    import httpx

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/v1/chat/completions":
                return self.send_error(404)
            try:
                data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            except (TypeError, ValueError):
                return self.send_error(400)
            if not isinstance(data, dict) or data.get("model") != model:
                return self.send_error(400)
            started = False
            try:
                with client.stream("POST", CHAT_URL, json=data) as response:
                    self.send_response(response.status_code)
                    for name in ("content-type", "retry-after"):
                        if name in response.headers:
                            self.send_header(name, response.headers[name])
                    self.end_headers()
                    started = True
                    for chunk in response.iter_bytes():
                        self.wfile.write(chunk)
            except httpx.RequestError:
                if not started:
                    self.send_error(502, "Tinker request failed")
                self.close_connection = True

    with httpx.Client(headers={"Authorization": f"Bearer {key}"}, timeout=300) as client, \
            ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1"
        finally:
            server.shutdown()
            thread.join()

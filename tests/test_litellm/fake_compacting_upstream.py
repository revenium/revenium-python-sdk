"""A local OpenAI-shaped upstream for a conversation LiteLLM compacts itself with a summary model.

Not a test module (no test_ prefix) so pytest imports it rather than collecting it.
"""

import json
import threading
from http.server import ThreadingHTTPServer

from . import fake_openai_upstream

SUMMARY_MODEL = "summary-model"
COMPACTED_MODEL = "main-model"


class _CompactingHandler(fake_openai_upstream._Handler):
    """Answers the summary model with a summary and any other model with the plain reply, plain or streamed."""

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        self.server.models_called.append(body["model"])
        if body.get("stream"):
            self._send(
                "text/event-stream",
                fake_openai_upstream._stream_events("chatcmpl-main", True),
            )
            return
        reply = fake_openai_upstream._completion("chatcmpl-" + body["model"])
        if body["model"] == SUMMARY_MODEL:
            summary = "<summary>One long message.</summary>"
            reply["choices"][0]["message"]["content"] = summary
            reply["usage"] = {
                "prompt_tokens": 1800,
                "completion_tokens": 350,
                "total_tokens": 2150,
            }
        self._send("application/json", json.dumps(reply).encode())


def start_compacting_upstream():
    """Serve the upstream on a free loopback port; ``models_called`` lists the model of each call it saw."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _CompactingHandler)
    server.models_called = []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server

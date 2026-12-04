"""Metering of a non-streamed body that the caller of a raw-response call reads.

Shared by the OpenAI and Perplexity integrations. It lives in `_core` because
importing a provider package patches that provider's client. Each caller passes
its own logger and provider name, so a metering failure is logged where that
provider's other warnings go.
"""


def is_body_read(raw_response):
    return getattr(raw_response.http_response, "is_stream_consumed", True)


class _WholeBodyTap:
    """Hands the body to ``on_body`` once, when the caller's first read of it
    reaches the end. A read abandoned part-way hands over nothing."""

    def __init__(self, on_body, log, provider):
        self._on_body = on_body
        self._log = log
        self._provider = provider
        self.started = False

    def finish(self, chunks):
        try:
            self._on_body(b"".join(chunks))
        except Exception as e:
            self._log.warning("Error metering a %s raw response: %s", self._provider, e)

    def pieces(self, body):
        self.started = True
        chunks = []
        for chunk in body:
            chunks.append(chunk)
            yield chunk
        self.finish(chunks)

    async def apieces(self, body):
        self.started = True
        chunks = []
        async for chunk in body:
            chunks.append(chunk)
            yield chunk
        self.finish(chunks)


def tap_whole_body(raw_response, on_body, log, provider):
    http_response = raw_response.http_response
    read_bytes = http_response.iter_bytes
    tap = _WholeBodyTap(on_body, log, provider)

    def iter_bytes(chunk_size=None):
        if tap.started:
            return read_bytes(chunk_size)
        return tap.pieces(read_bytes(chunk_size))

    http_response.iter_bytes = iter_bytes


def tap_async_whole_body(raw_response, on_body, log, provider):
    http_response = raw_response.http_response
    read_bytes = http_response.aiter_bytes
    tap = _WholeBodyTap(on_body, log, provider)

    def aiter_bytes(chunk_size=None):
        if tap.started:
            return read_bytes(chunk_size)
        return tap.apieces(read_bytes(chunk_size))

    http_response.aiter_bytes = aiter_bytes

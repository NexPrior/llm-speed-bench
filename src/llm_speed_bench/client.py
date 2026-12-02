"""Observe a single completion request at the client boundary."""
import asyncio
import json
import re
import time

import aiohttp


class ProtocolError(ValueError):
    pass


async def stream_events(content):
    """SSE data fields are joined within an event, even across HTTP chunks."""
    fields = []
    pending = bytearray()
    after_cr = False
    first_line = True
    async for block in content.iter_any():
        observed = time.perf_counter()
        if after_cr and block.startswith(b"\n"):
            block = block[1:]
        after_cr = block.endswith(b"\r")
        offset = 0
        for end in re.finditer(rb"\r\n|\r|\n", block):
            pending.extend(block[offset:end.start()])
            line = pending.decode("utf-8-sig" if first_line else "utf-8")
            pending.clear()
            first_line = False
            offset = end.end()
            if not line and fields:
                yield "\n".join(fields), observed
                fields.clear()
            elif line == "data" or line.startswith("data:"):
                fields.append(line[5:].removeprefix(" "))
        pending.extend(block[offset:])
    raise ProtocolError("stream ended before [DONE]")


class Observation:
    def __init__(self, server_metrics=()):
        self.answer = []
        self.answer_times = []
        self.first_reasoning = None
        self.finish = None
        self.model = None
        self.usage = {}
        self.server = {}
        self.server_metrics = ("timings", "speculative", "system_fingerprint", *server_metrics)
        self.first_bytes = 0
        self.visible_tokens = []
        self.logprobs_complete = True

    def consume(self, event, timestamp, streaming, token_input=False):
        if not isinstance(event, dict) or "error" in event:
            raise ProtocolError("invalid response or server error event")
        self.model = event.get("model", self.model)
        for field in self.server_metrics:
            if field in event:
                self.server[field] = event[field]
        if event.get("usage") is not None:
            usage = event["usage"]
            if not isinstance(usage, dict):
                raise ProtocolError("invalid usage")
            for key in ("prompt_tokens", "completion_tokens"):
                count = usage.get(key)
                if count is not None and (type(count) is not int or count < 0):
                    raise ProtocolError("invalid " + key)
            self.usage = usage
        choices = event["choices"]
        if not choices and event.get("usage") is not None:
            return
        if len(choices) != 1 or choices[0].get("index", 0) != 0:
            raise ProtocolError("expected one completion")
        choice = choices[0]
        if choice.get("finish_reason"):
            if not isinstance(choice["finish_reason"], str):
                raise ProtocolError("invalid finish reason")
            self.finish = choice["finish_reason"]
        if token_input:
            delta = {"content": choice["text"]}
        else:
            delta = choice["delta" if streaming else "message"]
        if not isinstance(delta, dict):
            raise ProtocolError("invalid message")
        if self.first_reasoning is None and (delta.get("reasoning_content") or delta.get("reasoning")):
            self.first_reasoning = timestamp
        content = delta.get("content")
        if content:
            if not isinstance(content, str):
                raise ProtocolError("expected text content")
            size = len(content.encode("utf-8"))
            self.answer.append(content)
            if streaming:
                if not self.answer_times:
                    self.first_bytes = size
                self.answer_times.append(timestamp)
                tokens = (choice.get("logprobs") or {}).get("content")
                if isinstance(tokens, list) and tokens:
                    self.visible_tokens.append(len(tokens))
                else:
                    self.logprobs_complete = False

    def metrics(self):
        times = self.answer_times
        answer = "".join(self.answer)
        size = len(answer.encode())
        span = times[-1] - times[0] if times else 0
        token_rate = None
        if span > 0 and self.logprobs_complete:
            token_rate = sum(self.visible_tokens[1:]) / span
        first_events = ([times[0]] if times else []) + ([self.first_reasoning] if self.first_reasoning is not None else [])
        return dict(answer=answer, answer_bytes=size, answer_chunk_s=times,
                    first_output_s=min(first_events, default=None),
                    first_answer_s=times[0] if times else None,
                    last_answer_s=times[-1] if times else None,
                    first_reasoning_s=self.first_reasoning,
                    visible_bytes_per_s=(size - self.first_bytes) / span if span > 0 else None,
                    visible_tokens_per_s=token_rate, usage=self.usage,
                    finish_reason=self.finish, returned_model=self.model, server_metrics=self.server)


async def measure(session, url, payload, origin, scheduled):
    state = Observation(payload.get("server_metrics", ()))
    error = None
    status = None
    started = time.perf_counter()
    try:
        async with session.post(url, data=payload["body"], allow_redirects=False) as response:
            status = response.status
            if status != 200:
                raise ProtocolError(f"HTTP {status}: " + (await response.content.read(1024)).decode(errors="replace"))
            if payload["stream"]:
                if response.content_type != "text/event-stream":
                    raise ProtocolError("expected text/event-stream")
                async for data, observed in stream_events(response.content):
                    if data == "[DONE]":
                        ended = observed
                        break
                    state.consume(json.loads(data), observed - started, True, payload["token_input"])
            else:
                body = await response.read()
                ended = time.perf_counter()
                state.consume(json.loads(body), None, False, payload["token_input"])
            if not state.finish:
                raise ProtocolError("missing finish_reason")
    except (aiohttp.ClientError, OSError, ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
        ended = time.perf_counter()
        error = "timeout" if isinstance(exc, asyncio.TimeoutError) else f"{type(exc).__name__}: {exc}"
    return dict(scheduled_s=scheduled-origin, started_s=started-origin, ended_s=ended-origin,
                dispatch_lag_s=started-scheduled, elapsed_s=ended-started,
                http_status=status, error=error, **state.metrics())

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from aiohttp import web

from llm_speed_bench.__main__ import run
from llm_speed_bench.client import Observation, stream_events, ProtocolError
from llm_speed_bench.report import compare, distribution
from llm_speed_bench.workload import make_lengths


def chunk(delta, finish=None, logprobs=None):
    return {"choices": [{"index": 0, "delta": delta, "finish_reason": finish, "logprobs": logprobs}]}


class EventTests(unittest.TestCase):
    def test_known_timeline(self):
        state = Observation()
        state.consume(chunk({"role": "assistant"}), .01, True)
        state.consume(chunk({"reasoning_content": "think"}), .05, True)
        state.consume(chunk({"content": ""}), .1, True)
        state.consume(chunk({"content": "答"}, logprobs={"content": [{}, {}]}), .25, True)
        state.consume(chunk({"content": "abc"}, logprobs={"content": [{}]}), .75, True)
        state.consume(chunk({}, "stop"), 1., True)
        state.consume({"choices": [], "usage": {"completion_tokens": 12}}, 2., True)
        stats = state.metrics()
        self.assertEqual((.05, .25, .75), (stats["first_output_s"], stats["first_answer_s"], stats["last_answer_s"]))
        self.assertEqual(6, stats["answer_bytes"])
        self.assertEqual(6, stats["visible_bytes_per_s"])
        self.assertEqual(2, stats["visible_tokens_per_s"])
        self.assertEqual({"n": 2, "p50": 5., "p95": 9.5, "p99": 9.9}, distribution([0, 10, None]))


class StreamTests(unittest.IsolatedAsyncioTestCase):
    async def test_network_splits_and_sse_framing(self):
        class Fragments:
            async def iter_any(self):
                data = "\ufeff: comment\rdata: 答\r\ndata: two\r\n\r\ndata: [DONE]\n\n".encode()
                for byte in data:
                    yield bytes([byte])

        events = []
        async for event, _ in stream_events(Fragments()):
            events.append(event)
            if event == "[DONE]":
                break
        self.assertEqual(events, ["答\ntwo", "[DONE]"])

    async def test_undelimited_final_event_is_incomplete(self):
        class Partial:
            async def iter_any(self):
                yield b"data: [DONE]\n"
        with self.assertRaises(ProtocolError):
            async for _ in stream_events(Partial()):
                self.fail("incomplete event was dispatched")


class RunTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        app = web.Application()
        app.router.add_post("/v1/chat/completions", self.respond)
        app.router.add_post("/v1/completions", self.respond)
        self.server = web.AppRunner(app)
        await self.server.setup()
        self.addAsyncCleanup(self.server.cleanup)
        site = web.TCPSite(self.server, "127.0.0.1", 0)
        await site.start()
        self.url = f"http://127.0.0.1:{self.server.addresses[0][1]}/v1"

    async def respond(self, request):
        data = await request.json()
        if "prompt" in data:
            n = len(data["prompt"])
            return web.json_response({"choices": [{"text": "abc", "finish_reason": "length"}],
                                      "usage": {"prompt_tokens": n, "completion_tokens": 3}})
        name = data["messages"][0]["content"]
        if name == "http_error":
            return web.Response(status=429)
        if name == "timeout":
            await asyncio.sleep(.2)
        if not data["stream"]:
            return web.json_response({"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                                      "engine": {"decode_ms": 1}})
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        async def emit(obj):
            await resp.write(b"data: " + json.dumps(obj).encode() + b"\r\n\r\n")
        await resp.write(b": keep-alive\r\n\r\n")
        await emit(chunk({"role": "assistant"}))
        await emit(chunk({"reasoning_content": "h"}))
        await asyncio.sleep(.005)
        await emit(chunk({"content": "ok"}))
        if name != "disconnect":
            await emit(chunk({}, "length" if name == "short" else "stop"))
            if name != "missing_usage":
                await emit({"choices": [], "usage": {"completion_tokens": 6, "prompt_tokens": 8}})
            await resp.write(b"data: [DONE]\r\n\r\n")
        return resp

    async def bench(self, names, folder, **options):
        workload = self.root / "cases.jsonl"
        cases = [dict(id=n, messages=[dict(role="user", content=n)], expected_text="wrong" if n == "wrong" else "ok")
                 for n in names]
        workload.write_text("\n".join(map(json.dumps, cases)))
        defaults = dict(base_url=self.url, model="fixture", workload=workload, warmup=None, params={}, timeout=2.,
                        iterations=1, concurrency=1, rate=None, slo=2., api_key_env=None, non_stream=False,
                        environment={}, no_usage_option=False, out=self.root/folder, model_info=False,
                        server_metric=[])
        args = SimpleNamespace(**(defaults | options))
        status = await run(args)
        summary = json.loads((args.out/"summary.json").read_text())
        rows = [json.loads(x) for x in (args.out/"requests.jsonl").read_text().splitlines()]
        return status, summary, rows

    async def test_mixed_outcomes(self):
        names = ["ok", "disconnect", "short", "wrong", "http_error", "missing_usage"]
        status, summary, rows = await self.bench(names, "mixed", concurrency=2, rate=100)
        self.assertEqual(1, status)
        self.assertEqual({"completed": 2, "truncated": 1, "incorrect": 1, "error": 2}, summary["outcomes"])
        self.assertIsNone(summary["reported_completion_tokens_per_s"])
        self.assertEqual(2/summary["duration_s"], summary["completed_per_s"])
        by_id = {r["case_id"]: r for r in rows}
        self.assertEqual("ok", by_id["disconnect"]["answer"])
        self.assertEqual(429, by_id["http_error"]["http_status"])
        for r in rows:
            self.assertAlmostEqual(names.index(r["case_id"])/100, r["scheduled_s"])
        self.assertLess(by_id["ok"]["first_reasoning_s"], by_id["ok"]["first_answer_s"])
        self.assertIsNone(by_id["ok"]["visible_tokens_per_s"])

    async def test_non_stream_and_compare(self):
        _, _, rows = await self.bench(["ok"], "a", non_stream=True)
        self.assertIsNone(rows[0]["first_answer_s"])
        self.assertIsNone(rows[0]["visible_bytes_per_s"])
        self.assertEqual({}, rows[0]["server_metrics"])
        await self.bench(["ok"], "b", non_stream=True)
        diff = compare(self.root/"a", self.root/"b")
        self.assertEqual({}, diff["differing_conditions"])
        self.assertEqual(1, diff["comparable_successful_pairs"])

    async def test_record_selected_server_metric(self):
        _, _, rows = await self.bench(["ok"], "metadata", non_stream=True, server_metric=["engine"])
        self.assertEqual({"engine": {"decode_ms": 1}}, rows[0]["server_metrics"])

    async def test_timeout(self):
        _, summary, rows = await self.bench(["timeout"], "timeout", non_stream=True, timeout=.02)
        self.assertEqual("timeout", rows[0]["error"])
        self.assertEqual(0, summary["completed_per_s"])

    async def test_fixed_token_matrix(self):
        token_file = self.root/"tokens.json"
        token_file.write_text('{"tokens":[3,4,5,6]}')
        matrix = self.root/"matrix.jsonl"
        make_lengths(token_file, "fixture-v1", [2, 4], [2, 3], matrix)
        _, summary, _ = await self.bench([], "fixed", workload=matrix, non_stream=True)
        self.assertEqual({"completed": 2, "length_unverified": 2}, summary["outcomes"])

import argparse
import asyncio
import hashlib
import json
import math
import os
import platform
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from urllib.parse import urlsplit

import aiohttp

from .client import measure
from .report import compare, strata, summarize, length_strata
from .workload import make_lengths


def encoded(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def json_file(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_cases(path):
    cases = []
    seen = set()
    for line_no, line in enumerate(path.read_text(encoding="utf-8").split("\n"), 1):
        if not line.strip():
            continue
        case = json.loads(line)
        if not isinstance(case, dict):
            raise ValueError(f"{path}:{line_no}: expected an object")
        name = case.get("id")
        messages = case.get("messages")
        if not isinstance(name, str) or not name or name in seen:
            raise ValueError(f"{path}:{line_no}: missing or duplicate id")
        if "prompt_token_ids" in case:
            ids = case["prompt_token_ids"]
            if (messages is not None or not isinstance(ids, list) or not ids
                    or any(type(i) is not int or i < 0 for i in ids)
                    or type(case.get("output_tokens")) is not int or case["output_tokens"] < 1
                    or not isinstance(case.get("tokenizer"), str) or not case["tokenizer"].strip()):
                raise ValueError(f"{name}: invalid fixed-token workload")
        elif not isinstance(messages, list) or not messages or any(
            not isinstance(m, dict) or not isinstance(m.get("content"), str)
            or not isinstance(m.get("role"), str) or not m["role"]
            for m in messages
        ):
            raise ValueError(f"{name}: expected a list of text messages")
        if not isinstance(case.get("params", {}), dict):
            raise ValueError(f"{name}: params must be an object")
        if any(not isinstance(case[key], str) for key in ("language", "task", "expected_text") if key in case):
            raise ValueError(f"{name}: language, task and expected_text must be strings")
        if "expected_json" in case and "expected_text" in case:
            raise ValueError(f"{name}: select one answer check")
        seen.add(name)
        cases.append(case)
    if not cases:
        raise ValueError(f"{path}: empty workload")
    return cases


def prepare(case, args):
    params = args.params | case.get("params", {})
    if params.keys() & {"model", "messages", "prompt", "stream", "stream_options"} or params.get("n", 1) != 1:
        raise ValueError("use one choice and configure model/messages/stream through the CLI or workload")
    body = dict(params, model=args.model, stream=not args.non_stream)
    fixed = "prompt_token_ids" in case
    if fixed:
        if params.keys() & {"max_tokens", "max_completion_tokens"}:
            raise ValueError("fixed-length cases already specify output_tokens")
        body.update(prompt=case["prompt_token_ids"], max_tokens=case["output_tokens"])
    else:
        body["messages"] = case["messages"]
    if body["stream"] and not args.no_usage_option:
        body["stream_options"] = {"include_usage": True}
    return dict(body=encoded(body), stream=body["stream"], token_input=fixed,
                server_metrics=args.server_metric, case_hash=digest(encoded(case)))


def check_task(case, row):
    if "expected_json" in case:
        try:
            return encoded(json.loads(row["answer"])) == encoded(case["expected_json"])
        except ValueError:
            return False
    if "expected_text" in case:
        return row["answer"].strip() == case["expected_text"]
    return None


async def run_load(cases, payloads, iterations, concurrency, rate, session, url, output):
    rows = []
    completed = asyncio.Queue()
    work = iter(range(len(cases) * iterations))
    origin = time.perf_counter()

    async def worker():
        for index in work:
            iteration, position = divmod(index, len(cases))
            case, payload = cases[position], payloads[position]
            due = time.perf_counter() if rate is None else origin + index/rate
            if rate is not None:
                await asyncio.sleep(max(0, due-time.perf_counter()))
            endpoint = "/completions" if payload["token_input"] else "/chat/completions"
            row = await measure(session, url + endpoint, payload, origin, due)
            if payload["token_input"]:
                row["length_verified"] = (row["usage"].get("prompt_tokens") == len(case["prompt_token_ids"])
                                          and row["usage"].get("completion_tokens") == case["output_tokens"])
            row.update(sequence=index, iteration=iteration, case_id=case["id"], case_hash=payload["case_hash"],
                       language=case.get("language"), task=case.get("task"), task_ok=check_task(case, row))
            rows.append(row)
            completed.put_nowait(row)

    def persist(row):
        output.write(json.dumps(row, ensure_ascii=False) + "\n")
        output.flush()

    async def writer():
        while (row := await completed.get()) is not None:
            await asyncio.to_thread(persist, row)

    async with asyncio.TaskGroup() as group:
        group.create_task(writer())
        async with asyncio.TaskGroup() as workers:
            for _ in range(min(concurrency, len(cases)*iterations)):
                workers.create_task(worker())
        completed.put_nowait(None)
    return rows


async def run(args):
    if any(not math.isfinite(x) or x <= 0 for x in
           (args.concurrency, args.iterations, args.timeout, args.rate, args.slo) if x is not None):
        raise ValueError("load, timeout and SLO must be positive and finite")
    parsed = urlsplit(args.base_url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("use an HTTP(S) base URL without credentials, query or fragment")
    if not args.model.strip():
        raise ValueError("--model must identify a model")
    if not isinstance(args.params, dict):
        raise ValueError("--params must be a JSON object")
    if not isinstance(args.environment, dict):
        raise ValueError("--environment must be a JSON object")
    cases = load_cases(args.workload)
    warm = load_cases(args.warmup) if args.warmup else []
    def input_bytes(case):
        return encoded(case.get("messages", case.get("prompt_token_ids")))
    warm_messages = {input_bytes(c) for c in warm}
    if any(input_bytes(c) in warm_messages for c in cases):
        raise ValueError("warmup must use separate inputs")
    payloads = [prepare(c, args) for c in cases]
    warm_payloads = [prepare(c, args) for c in warm]
    token = os.environ.get(args.api_key_env) if args.api_key_env else None
    if args.api_key_env and not token:
        raise ValueError("API key environment variable is empty")
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    conditions = dict(workload_hash=digest(encoded(cases)), warmup_hash=digest(encoded(warm)),
                      parameters=args.params, stream=not args.non_stream, request_usage=not args.no_usage_option and not args.non_stream,
                      concurrency=args.concurrency, rate=args.rate, iterations=args.iterations,
                      timeout_s=args.timeout, slo_s=args.slo, server_metrics=args.server_metric)
    try:
        client_version = version("llm-speed-bench")
    except PackageNotFoundError:
        client_version = None
    manifest = dict(schema_version=1, model=args.model, base_url=args.base_url, conditions=conditions,
                    planned_requests=len(cases)*args.iterations, started_utc=datetime.now(timezone.utc).isoformat(),
                    client_version=client_version, python=platform.python_version(),
                    platform=platform.platform(), aiohttp=aiohttp.__version__,
                    client_source_sha256=digest(b"".join(p.read_bytes() for p in sorted(Path(__file__).parent.glob("*.py")))),
                    environment=args.environment, cache_state=args.environment.get("cache_state", "unknown"),
                    connection_policy="shared HTTP/1.1 session per run")
    folder = args.out
    folder.mkdir(parents=True, exist_ok=False)
    json_file(folder/"manifest.json", manifest)
    for name, dataset in (("workload", cases), ("warmup", warm)):
        (folder/f"{name}.jsonl").write_bytes(b"".join(encoded(c) + b"\n" for c in dataset))
    url = args.base_url.rstrip("/")
    # Discovery gets its own session to preserve the measured connection's cold start.
    if args.model_info:
        async with aiohttp.ClientSession(headers=headers, timeout=aiohttp.ClientTimeout(total=args.timeout)) as probe:
            try:
                async with probe.get(url+"/models", allow_redirects=False) as response:
                    response.raise_for_status()
                    models = (await response.json())["data"]
                    manifest["model_info"] = next((m for m in models if m.get("id") == args.model), None)
            except (aiohttp.ClientError, OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                manifest["model_info_error"] = str(exc)
        json_file(folder/"manifest.json", manifest)
    async with aiohttp.ClientSession(headers=headers, connector=aiohttp.TCPConnector(limit=args.concurrency),
                                     cookie_jar=aiohttp.DummyCookieJar(),
                                     timeout=aiohttp.ClientTimeout(total=args.timeout, ceil_threshold=math.inf)) as session:
        if warm:
            with (folder/"warmup-results.jsonl").open("w", encoding="utf-8") as f:
                warm_results = await run_load(warm, warm_payloads, 1, 1, None, session, url, f)
                if any(r["error"] for r in warm_results):
                    print("Warmup had errors; see warmup-results.jsonl", file=sys.stderr)
        with (folder/"requests.jsonl").open("w", encoding="utf-8") as f:
            rows = await run_load(cases, payloads, args.iterations, args.concurrency, args.rate, session, url, f)
    summary = summarize(rows, args.slo)
    json_file(folder/"summary.json", dict(**summary, by_case=strata(rows),
                                         by_language_task=strata(rows, ("language", "task")),
                                         by_iteration=strata(rows, ("iteration",)),
                                         by_observed_lengths=length_strata(rows)))
    print(f'{folder}: {summary["completed"]}/{len(rows)} completed; outcomes={summary["outcomes"]}')
    return int(summary["completed"] != len(rows))


def main():
    parser = argparse.ArgumentParser(prog="llm-speed-bench")
    commands = parser.add_subparsers(dest="command", required=True)
    bench = commands.add_parser("run", help="replay a JSONL text or fixed-token workload")
    for name in ("model", "base-url"):
        bench.add_argument("--"+name, required=True)
    for name in ("out", "workload"):
        bench.add_argument("--"+name, type=Path, required=True)
    bench.add_argument("--warmup", type=Path, help="separate untimed workload (saved separately)")
    bench.add_argument("--params", type=json.loads, default={}, help="generation parameters as a JSON object")
    bench.add_argument("--environment", type=json.loads, default={}, help="known hardware, revision, cache policy, location, etc.")
    bench.add_argument("--non-stream", action="store_true")
    bench.add_argument("--model-info", action="store_true", help="record matching /models metadata before the run")
    bench.add_argument("--server-metric", action="append", default=[], metavar="FIELD",
                       help="save an additional top-level response field verbatim (repeatable)")
    bench.add_argument("--no-usage-option", action="store_true", help="omit stream_options for endpoints without it")
    bench.add_argument("--api-key-env", help="name of an environment variable containing a bearer token")
    bench.add_argument("--iterations", type=int, default=1, help="passes through the complete workload")
    bench.add_argument("--concurrency", type=int, default=1, help="maximum in-flight requests")
    bench.add_argument("--rate", type=float, help="planned arrivals per second; omitted for closed-loop load")
    bench.add_argument("--timeout", type=float, required=True, help="total seconds per HTTP request")
    bench.add_argument("--slo", type=float, help="scheduled-to-completion latency budget in seconds")
    diff = commands.add_parser("compare", help="compare paired successful requests (right minus left)")
    diff.add_argument("left")
    diff.add_argument("right")
    matrix = commands.add_parser("lengths", help="generate a fixed-token workload")
    matrix.add_argument("--tokens", type=Path, required=True)
    matrix.add_argument("--tokenizer", required=True, help="tokenizer identity/revision used to obtain IDs")
    matrix.add_argument("--inputs", type=int, nargs="+", required=True)
    matrix.add_argument("--outputs", type=int, nargs="+", required=True)
    matrix.add_argument("--out", type=Path, required=True)
    chart = commands.add_parser("plot", help="plot throughput and first-answer latency by run")
    chart.add_argument("folders", nargs="+", type=Path)
    chart.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    try:
        if args.command == "lengths":
            make_lengths(args.tokens, args.tokenizer, args.inputs, args.outputs, args.out)
            return 0
        if args.command == "plot":
            from .plot import plot_runs
            plot_runs(args.folders, args.out)
            return 0
        if args.command == "compare":
            print(json.dumps(compare(args.left, args.right), indent=2, ensure_ascii=False))
            return 0
        return asyncio.run(run(args))
    except (OSError, ValueError, TypeError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())

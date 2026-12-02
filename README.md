# llm-speed-bench

Replay the same workload against local or hosted LLM APIs and measure latency,
throughput, and completion outcomes at the client. The CLI takes an
OpenAI-compatible API base URL and model ID. It runs wherever Python 3.11 or
newer can reach the inference endpoint.

## Install

```sh
git clone https://github.com/NexPrior/llm-speed-bench.git
cd llm-speed-bench
python -m pip install .
```

Use an activated virtual environment to isolate dependencies if needed. Install
with `python -m pip install ".[plot]"` to enable PNG charts. The CLI is also
available as `python -m llm_speed_bench`.

## Run a benchmark

With an inference service running, set `BENCH_BASE_URL` to its API root (including
`/v1` if required) and `BENCH_MODEL` to a model ID served there. In a POSIX shell,
run the bundled smoke workload from the checkout.

```sh
llm-speed-bench run \
  --base-url "$BENCH_BASE_URL" --model "$BENCH_MODEL" \
  --workload examples/pilot.jsonl --warmup examples/warmup.jsonl \
  --timeout 60 --out runs/pilot
```

For authenticated services, set an environment variable with the bearer token
and add `--api-key-env BENCH_API_KEY` if its name is `BENCH_API_KEY`. Pass
generation settings accepted by the endpoint via `--params`, as a JSON object.
`--non-stream` requests a single JSON response. Use `--no-usage-option` when an
endpoint accepts SSE streaming but rejects `stream_options.include_usage`. The
streaming endpoint must send a finish reason and the `[DONE]` marker.

Chat workloads post to `/chat/completions` under the supplied base URL. The
included examples contain synthetic English and Japanese prompts for extraction,
conversation, summarization, and code generation. They are smoke cases. Choose
representative inputs, explicitly record the supported generation settings,
and repeat across independent runs when measuring a performance difference.
Make the timeout long enough for the expected responses and use the same
timeout across runs when it is part of the comparison.

### Workload format

Create a UTF-8 JSONL file with one case per line in dispatch sequence. Each case
has a unique string `id` and one or more text `messages` with `role` and
`content`. A case can declare `language`, `task`, and optionally
`expected_text` or `expected_json` for an exact answer check. Case-level
`params` override `--params`. Other fields can capture dataset provenance,
revision, or sampling criteria. The tool saves a normalized copy of the cases
in each run.

```json
{"id":"room","language":"en","task":"extraction","messages":[{"role":"user","content":"Return only the room name from 'room Birch'."}],"expected_text":"Birch"}
```

| Option | Behavior |
| --- | --- |
| `--warmup PATH` | Run a separate set of inputs serially before measuring, using the same HTTP session. |
| `--concurrency C` | Keep up to C requests in flight. Defaults to one, starting the next case as a slot frees up. |
| `--rate R` | Schedule R requests per second, subject to the in-flight limit. Any wait for a slot is measured as dispatch lag. |
| `--iterations N` | Replay the entire workload N times in the same session. Repeated requests may benefit from a server cache. |
| `--slo S` | Report the rate of successful requests completed within S seconds of their scheduled start. |
| `--environment JSON` | Record known details such as hardware, serving software and version, model revision, and `cache_state`. |
| `--model-info` | Query `/models` separately before the run and save information for the selected model if available. |
| `--server-metric FIELD` | Save an additional top-level response field verbatim. Repeat for multiple fields. |

### Fixed token lengths

To compare equal token counts, generate a matrix from a JSON array of token
IDs or a JSON object with a `tokens` array. Use IDs obtained with the target
tokenizer. Record its name and revision and ensure it matches the model.

```sh
llm-speed-bench lengths --tokens ids.json --tokenizer "$TOKENIZER_REVISION" \
  --inputs 128 512 --outputs 32 64 --out fixed.jsonl
```

Run `fixed.jsonl` with the same `run` command and omit the sample chat warmup
when benchmarking only the token endpoint. Fixed-token cases post raw integer
prompts to `/completions` and use the requested output length as the generation
cap. This requires an endpoint that accepts integer prompts and reports usage.
Both reported counts must match the target. Early stops, mismatches, and missing
usage are recorded. A provider-specific generation option for reaching the
cap can be passed explicitly when supported. Rows produced by `lengths` share
input prefixes, so account for reuse when comparing runs.

## Read and compare runs

Choose a new directory for each `--out`. It receives:

- `manifest.json` with effective run settings, input hashes, timestamp, and
  client version information.
- `workload.jsonl` and `warmup.jsonl` with the input snapshots.
- `requests.jsonl` with per-request measurements, answers, usage, and errors
  in completion order. Use `sequence` to recover the scheduled order.
- `warmup-results.jsonl` with warmup observations, when requested.
- `summary.json` with rates, percentiles, outcome counts, and breakdowns by
  case, language/task, iteration, and observed token counts.

Run artifacts contain input and output text and can also contain endpoint
metadata and error messages. Review them before sharing. The CLI reads the
authentication token from the named environment variable for the HTTP header.

```sh
llm-speed-bench compare runs/baseline runs/candidate
llm-speed-bench plot runs/baseline runs/candidate --out runs/latency.png
```

`compare` reports latency changes as candidate minus baseline for matching
cases and iteration numbers where both requests succeeded. Check the reported
condition differences and each run's failure counts alongside the deltas.
`plot` shows successful requests per second against median and p95 first-answer
latency for streaming runs.

`run` exits with status 0 when all measured requests meet the completion
criteria, 1 when the benchmark finishes with other outcomes, and 2 for invalid
arguments or file errors. See [measurement definitions](docs/measurement.md)
for formulas and interpretation.

## License

llm-speed-bench is distributed under the [MIT License](LICENSE).

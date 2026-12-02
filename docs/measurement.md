# Measurement definitions

The client uses a monotonic clock. Request timing begins immediately before
handing the POST to the HTTP client. It includes connection setup when needed,
network time, server queuing and inference, and delivery to the client. A shared
HTTP/1.1 session can reuse connections. Requests are issued once and redirects
are disabled. The timeout applies from request dispatch.

## Latency and delivery

| Field | Unit | Observation |
| --- | --- | --- |
| `first_output_s` | seconds | Time to the first nonempty answer or separately labeled reasoning fragment. |
| `first_answer_s`, `first_reasoning_s` | seconds | Time to the first nonempty fragment of the indicated kind. Reasoning uses `reasoning_content` or `reasoning` when provided separately by the endpoint. |
| `last_answer_s` | seconds | Time to the last nonempty answer fragment. |
| `elapsed_s` | seconds | Time to the SSE `[DONE]` event, complete non-streaming body, or observed failure. |
| `dispatch_lag_s` | seconds | Client dispatch time minus scheduled arrival time. |
| `scheduled_to_completion_s` | seconds | Successful end time minus scheduled arrival time, including any client-side dispatch lag. |
| `answer_chunk_gap_ms` | milliseconds | Time between adjacent nonempty answer fragments. Each gap contributes one observation. |
| `visible_bytes_per_s` | UTF-8 bytes/s | Answer bytes after the first fragment divided by time from the first to last answer fragment. |
| `visible_tokens_per_s` | tokens/s | Same delivery window, counting visible tokens after the first fragment when every answer fragment supplies Chat Completions token logprobs. |

Timestamps for streamed fragments are recorded on the read that completes their
SSE event. Several events can share a timestamp when delivered together.
Initial role, empty, and usage-only events do not count as visible output.
Non-streaming responses have missing fragment timings. Delivery rates are
missing when the observed window is zero. These are client-observed timings,
so use measured engine phases separately when investigating prefill or decode.
The client preserves `timings`, `speculative` and `system_fingerprint` when
supplied, plus fields explicitly selected with `--server-metric`. Interpret
their measurements and units using the endpoint's documentation.

## Load and throughput

Closed-loop requests are scheduled when a worker becomes free. With
`--rate R`, request i (starting at zero) is scheduled at i/R seconds relative
to the start of the measurement window. Once the concurrency limit is reached,
new arrivals wait for a slot. The benchmark window starts at the run's load
origin, immediately before workers start, and ends at the last request's
completion or observed failure. The separate warmup phase is excluded.

| Field | Formula |
| --- | --- |
| `completed_per_s` | Successful requests divided by benchmark window seconds. |
| `slo_goodput_per_s` | Successful requests within the configured scheduled-to-completion budget divided by benchmark window seconds. |
| `reported_completion_tokens_per_s` | Sum of reported completion tokens for successful requests divided by benchmark window seconds. Omitted measurements yield `null` if any successful request lacks that count. |
| `reported_completion_tokens_per_elapsed_s` | Per successful request, reported completion tokens divided by its own dispatch-to-completion seconds. |

Token counts come from API usage and can include reasoning and special tokens
under the provider's counting rules. Equal chat text can produce different
token counts due to tokenization and chat templates, so interpret the token
rates alongside the text-case outcomes and byte counts. Raw token workloads
verify both counts against API usage. Their result still reflects the API
serving path. For capacity and latency comparisons, document which server
caches were warm, and compare runs with matching load, timeout, and generation
conditions to isolate the change of interest.

## Completion and aggregation

A successful chat request returns a clean `stop` finish, non-whitespace text,
and a matching answer when a check was specified. Text checks trim the returned
text before matching. JSON checks parse the whole answer and compare the
canonical JSON value. Fixed-token requests may finish with `stop` or `length`
if the usage matches both targets and any specified answer check passes.
HTTP and protocol errors, timeout, truncation, incorrect and empty answers, and
unverified token lengths are represented in the results. A run interrupted
before aggregation may leave partial request records and no summary.

Successful-request percentiles use linear interpolation between adjacent
sorted observations. Each statistic reports its sample count `n`.
Inspect outcome counts and sample counts when interpreting percentiles,
especially for small workloads. Successful paired comparisons include case
hashes and iteration numbers in the matching criteria.

## References

- Serving benchmarks and client-side timing definitions. [vLLM benchmarking documentation](https://github.com/vllm-project/vllm/blob/main/docs/benchmarking/cli.md)
- Request throughput, output-token throughput, and goodput. [NVIDIA LLM benchmarking concepts](https://developer.nvidia.com/blog/llm-benchmarking-fundamental-concepts/)
- Engine-level prompt processing and token generation benchmarks. [llama.cpp llama-bench](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md)

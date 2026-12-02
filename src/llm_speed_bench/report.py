"""Request-weighted distributions and paired comparisons from recorded observations."""
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median


def distribution(values):
    values = sorted(x for x in values if x is not None)
    if not values:
        return {"n": 0, "p50": None, "p95": None, "p99": None}

    def quantile(q):
        index = (len(values) - 1) * q
        lower = math.floor(index)
        return values[lower] + (values[math.ceil(index)] - values[lower]) * (index - lower)

    return {"n": len(values), "p50": median(values), "p95": quantile(.95), "p99": quantile(.99)}


def outcome(row):
    if row["error"]:
        return "error"
    if "length_verified" in row:
        if not row["length_verified"]:
            return "length_unverified"
        if row["finish_reason"] in {"stop", "length"} and row["task_ok"] is not False:
            return "completed"
    if row["finish_reason"] == "length":
        return "truncated"
    if row["finish_reason"] != "stop":
        return row["finish_reason"]
    if not row["answer"].strip():
        return "empty"
    if row["task_ok"] is False:
        return "incorrect"
    return "completed"


def summarize(rows, slo):
    accepted = [r for r in rows if outcome(r) == "completed"]
    metrics = ("first_answer_s", "first_reasoning_s", "first_output_s", "elapsed_s", "answer_bytes",
               "visible_bytes_per_s", "visible_tokens_per_s")
    stats = {k: distribution(r[k] for r in accepted) for k in metrics}
    stats["scheduled_to_completion_s"] = distribution(r["ended_s"] - r["scheduled_s"] for r in accepted)
    stats["reported_completion_tokens_per_elapsed_s"] = distribution(
        r["usage"]["completion_tokens"] / r["elapsed_s"] for r in accepted
        if r["usage"].get("completion_tokens") is not None and r["elapsed_s"] > 0)
    stats["answer_chunk_gap_ms"] = distribution(
        1000 * (b-a) for r in accepted for a, b in zip(r["answer_chunk_s"], r["answer_chunk_s"][1:]))
    tokens = [r["usage"].get("completion_tokens") for r in accepted]
    duration = max(r["ended_s"] for r in rows)
    good = sum(r["ended_s"] - r["scheduled_s"] <= slo for r in accepted) if slo is not None else None
    checked = [r for r in rows if r["task_ok"] is not None]
    return dict(total=len(rows), completed=len(accepted), outcomes=dict(Counter(map(outcome, rows))),
                answer_checks=dict(attempted=len(checked), passed=sum(outcome(r) == "completed" for r in checked)),
                errors=dict(Counter(r["error"] for r in rows if r["error"])),
                success_fraction=len(accepted)/len(rows), duration_s=duration,
                completed_per_s=len(accepted)/duration, slo_goodput_per_s=good/duration if good is not None else None,
                reported_completion_tokens_per_s=sum(tokens)/duration if all(t is not None for t in tokens) else None,
                requests_with_completion_tokens=sum(t is not None for t in tokens),
                dispatch_lag_s=distribution(r["dispatch_lag_s"] for r in rows), successful_request_metrics=stats)


def strata(rows, fields=("language", "task", "case_id")):
    groups = defaultdict(list)
    for r in rows:
        key = tuple(r[k] for k in fields)
        groups[key].append(r)
    result = []
    for key, members in groups.items():
        result.append(dict(**dict(zip(fields, key)), total=len(members),
                           outcomes=dict(Counter(map(outcome, members))),
                           prompt_tokens=distribution(r["usage"].get("prompt_tokens") for r in members),
                           completion_tokens=distribution(r["usage"].get("completion_tokens") for r in members),
                           elapsed_s=distribution(r["elapsed_s"] for r in members if outcome(r) == "completed")))
    return result


def length_strata(rows):
    groups = defaultdict(list)
    for row in rows:
        usage = row["usage"]
        groups[usage.get("prompt_tokens"), usage.get("completion_tokens")].append(row)
    return [dict(prompt_tokens=n, completion_tokens=m, total=len(members),
                 outcomes=dict(Counter(map(outcome, members))),
                 elapsed_s=distribution(r["elapsed_s"] for r in members if outcome(r) == "completed"))
            for (n, m), members in groups.items()]


def compare(left, right):
    def read(folder):
        folder = Path(folder)
        manifest = json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
        with (folder/"requests.jsonl").open(encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        if len(rows) != manifest["planned_requests"]:
            raise ValueError(f"incomplete run: {folder}")
        return manifest, {(r["iteration"], r["case_id"]): r for r in rows}

    a, ar = read(left)
    b, br = read(right)
    diffs = {k: [a["conditions"].get(k), b["conditions"].get(k)]
             for k in sorted(a["conditions"].keys() | b["conditions"].keys())
             if a["conditions"].get(k) != b["conditions"].get(k)}
    pairs = []
    for key in sorted(ar.keys() & br.keys()):
        x, y = ar[key], br[key]
        if x["case_hash"] != y["case_hash"] or outcome(x) != "completed" or outcome(y) != "completed":
            continue
        pairs.append(dict(iteration=key[0], case_id=key[1], elapsed_delta_s=y["elapsed_s"]-x["elapsed_s"],
                          completion_tokens=[r["usage"].get("completion_tokens") for r in (x, y)],
                          answer_bytes=[r["answer_bytes"] for r in (x, y)],
                          first_answer_delta_s=y["first_answer_s"]-x["first_answer_s"]
                          if None not in (x["first_answer_s"], y["first_answer_s"]) else None))
    context = {k: [a.get(k), b.get(k)] for k in ("base_url", "environment", "client_source_sha256", "model_info")
               if a.get(k) != b.get(k)}
    return dict(left=a["model"], right=b["model"], differing_conditions=diffs, differing_environment=context,
                left_total=len(ar), right_total=len(br), comparable_successful_pairs=len(pairs),
                elapsed_delta_s=distribution(p["elapsed_delta_s"] for p in pairs), pairs=pairs)

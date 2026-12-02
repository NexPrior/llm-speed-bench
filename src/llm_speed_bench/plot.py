"""Plot each run separately so repetitions and load conditions remain visible."""
import json


def plot_runs(folders, target):
    try:
        from matplotlib.figure import Figure
    except ImportError as exc:
        raise ValueError("plot requires matplotlib; install llm-speed-bench with its plot extra") from exc
    fig = Figure(figsize=(9, 5), layout="constrained")
    axis = fig.subplots()
    for folder in folders:
        summary = json.loads((folder/"summary.json").read_text(encoding="utf-8"))
        duration = summary["successful_request_metrics"]["first_answer_s"]
        if not duration["n"]:
            raise ValueError(f"{folder}: no successful streaming observations")
        x = summary["completed_per_s"]
        label = f'{folder.name} ({summary["completed"]}/{summary["total"]})'
        axis.scatter(x, duration["p50"], label=label)
        axis.plot([x, x], [duration["p50"], duration["p95"]], alpha=0.6)
    axis.set(xlabel="Completed requests / second", ylabel="First answer latency (s)",
             title="Median and 95th percentile by run")
    axis.legend()
    with target.open("xb") as f:
        fig.savefig(f, format="png", dpi=150)

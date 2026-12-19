"""Build plots/*.png from results/*.json and nothing else."""
import json
import sys

from bench.log_result import RESULTS_DIR, ROOT

PLOTS_DIR = ROOT / "plots"
MODES = ["hf_static", "no_cache", "kv_cache", "static", "continuous", "paged", "paged_half"]
COLORS = dict(zip(MODES, ["#7f7f7f", "#bcbd22", "#17becf", "#1f77b4", "#2ca02c", "#d62728", "#ff9896"]))


def label(record: dict) -> str:
    config = record["config"]
    budget, block = config.get("kv_token_budget"), config.get("block_size")
    if config["mode"] == "paged" and budget and block:
        from bench.workloads import MAX_LEN
        if budget < record["batch_size"] * MAX_LEN:
            return "paged_half"
    return config["mode"]


def load_latest() -> dict:
    """(workload, batch size, label) -> record. The newest file wins, so delete quick runs
    from results/ if they are newer than your full runs."""
    latest = {}
    for path in sorted(RESULTS_DIR.glob("*.json")):  # names start with the timestamp
        record = json.loads(path.read_text())
        if record["experiment"] == "throughput":
            record["file"] = path.name
            latest[(record["config"]["workload"], record["batch_size"], label(record))] = record
    return latest


def bar_chart(plt, records: dict, workload: str, metric: str, title: str, ylabel: str):
    """Bars grouped by batch size. Returns the result files used, or [] if there is no data."""
    data = {(b, m): r for (w, b, m), r in records.items()
            if w == workload and r["metrics"].get(metric) is not None}
    if not data:
        return []
    batches = sorted({b for b, _ in data})
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ticks, x, seen = [], 0.0, set()
    for batch in batches:
        present = [m for m in MODES if (batch, m) in data]
        for i, mode in enumerate(present):
            value = data[batch, mode]["metrics"][metric]
            ax.bar(x + i, value, width=0.9, color=COLORS[mode], label=None if mode in seen else mode)
            ax.text(x + i, value, f"{value:.3g}", ha="center", va="bottom", fontsize=8)
            seen.add(mode)
        ticks.append(x + (len(present) - 1) / 2)
        x += len(present) + 1
    hardware = {r["hardware"]["gpu_name"] or "CPU" for r in data.values()}
    ax.set_xticks(ticks, [f"batch {b}" for b in batches])
    ax.set_ylabel(ylabel)
    ax.set_title(f"{title}\n{workload} workload, {', '.join(sorted(hardware))}", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    path = PLOTS_DIR / f"{workload}_{metric}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT)}")
    return sorted(r["file"] for r in data.values())


def main():
    records = load_latest()
    if not records:
        sys.exit("No throughput results in results/. Run `make bench` first (on Kaggle).")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    PLOTS_DIR.mkdir(exist_ok=True)
    sources = {}
    for workload in sorted({key[0] for key in records}):
        for metric, title, ylabel in [
            ("throughput_tok_s", "Output throughput", "tokens / s"),
            ("ttft_p50_s", "Time to first token (p50, all requests arrive at t=0)", "seconds"),
            ("kv_internal_fragmentation_mean", "Reserved KV space left unused", "fraction"),
            ("gpu_util_mean_pct", "GPU utilisation (nvidia-smi)", "%"),
        ]:
            used = bar_chart(plt, records, workload, metric, title, ylabel)
            if used:
                sources[f"{workload}_{metric}.png"] = used
    (PLOTS_DIR / "sources.json").write_text(json.dumps(sources, indent=2) + "\n")


if __name__ == "__main__":
    main()

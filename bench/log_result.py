"""Write one experiment to results/ as JSON. Standard library only.

    from bench.log_result import log_result
    log_result(experiment="throughput", model=..., dtype="fp16", batch_size=8,
               sequence_lengths={"prompt": [16, 512], "output": [16, 256]},
               engine="mini-engine", engine_version="paged", metrics={...})
"""
import json
import math
import os
import re
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"


def _run(*cmd: str) -> str | None:
    try:
        done = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def git_info() -> dict:
    """Commit of this repo. Falls back to $GIT_COMMIT when there is no .git folder here
    (for example, code uploaded as a Kaggle dataset)."""
    if (ROOT / ".git").exists():
        commit = _run("git", "rev-parse", "HEAD")
        if commit:
            changes = _run("git", "status", "--porcelain", "--", "src", "bench")
            return {"git_commit": commit, "git_dirty": None if changes is None else bool(changes)}
    return {"git_commit": os.environ.get("GIT_COMMIT") or "unknown", "git_dirty": None}


def gpu_info() -> dict:
    """Name and total VRAM of GPU 0, the only one this project uses. Nulls without a GPU."""
    out = _run("nvidia-smi", "-i", "0", "--query-gpu=name,memory.total,driver_version",
               "--format=csv,noheader,nounits")
    try:
        name, vram, driver = [part.strip() for part in out.splitlines()[0].split(",")]
        return {"gpu_name": name, "vram_mb": int(vram), "driver": driver}
    except (AttributeError, IndexError, ValueError):
        return {"gpu_name": None, "vram_mb": None, "driver": None}


def _check_finite(value, where: str) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            _check_finite(item, f"{where}.{key}")
    elif isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            _check_finite(item, f"{where}[{i}]")
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{where} is {value}; find out why before logging it")


def log_result(*, experiment: str, model: str, dtype: str, batch_size: int, sequence_lengths: dict,
               engine: str, engine_version: str, metrics: dict, config: dict | None = None,
               results_dir: Path | str = RESULTS_DIR) -> Path:
    required = dict(experiment=experiment, model=model, dtype=dtype, batch_size=batch_size,
                    sequence_lengths=sequence_lengths, engine=engine,
                    engine_version=engine_version, metrics=metrics)
    empty = [name for name, value in required.items() if value in (None, "", {})]
    if empty:
        raise ValueError(f"missing required fields: {', '.join(empty)}")
    _check_finite(metrics, "metrics")

    now = datetime.now(timezone.utc)
    record = {
        "timestamp": now.isoformat(timespec="seconds"),
        **git_info(),
        "hardware": gpu_info(),
        "experiment": experiment,
        "model": model,
        "dtype": dtype,
        "batch_size": batch_size,
        "sequence_lengths": sequence_lengths,
        "engine": {"name": engine, "version": engine_version},
        "config": config or {},
        "metrics": metrics,
    }
    folder = Path(results_dir)
    folder.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", f"{experiment}_{engine}_{engine_version}_b{batch_size}")
    path = folder / f"{now:%Y%m%dT%H%M%S}_{slug}_{uuid.uuid4().hex[:6]}.json"
    path.write_text(json.dumps(record, indent=2) + "\n")
    return path

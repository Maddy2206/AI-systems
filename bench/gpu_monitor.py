"""Sample GPU utilisation in the background with nvidia-smi."""
import subprocess
import threading


class GpuMonitor:
    """with GpuMonitor() as m: ...; then m.mean_util, or None without a GPU.

    "Utilisation" is the share of time that any kernel was running. It does not say how
    much of the GPU that kernel used, so 100% can still be inefficient.
    """

    def __init__(self, interval: float = 0.5):
        self.interval = interval
        self.samples: list[float] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        cmd = ["nvidia-smi", "-i", "0", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"]
        while not self._stop.is_set():
            try:
                out = subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=True)
                self.samples.append(float(out.stdout.strip()))
            except (OSError, ValueError, subprocess.SubprocessError):
                return
            self._stop.wait(self.interval)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()

    @property
    def mean_util(self) -> float | None:
        return sum(self.samples) / len(self.samples) if self.samples else None

"""The whole experiment grid. Each run is its own process, so GPU memory starts clean.

    python -m bench.run_all            full grid
    python -m bench.run_all --quick    small runs to check that everything works
"""
import argparse
import subprocess
import sys

from bench.workloads import MAX_LEN, WORKLOADS

EXIT_NOT_IMPLEMENTED = 3  # same value as in bench_engine, which needs torch to import


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--only", choices=["hf", "engine"])
    p.add_argument("--workload", choices=WORKLOADS, help="default: all of them")
    args = p.parse_args()

    batch_sizes = [1, 8] if args.quick else [1, 8, 32]
    workloads = [args.workload] if args.workload else (["mixed"] if args.quick else list(WORKLOADS))
    size = ["--num-requests", "8" if args.quick else "64", "--repeats", "1" if args.quick else "3"]
    # One request at a time is slow, so these two modes use fewer requests.
    small = ["--num-requests", "2" if args.quick else "8", "--repeats", "1" if args.quick else "3"]

    jobs = []
    for w in workloads:
        if args.only != "engine":
            jobs += [["bench.bench_hf", "--batch-size", str(b), "--workload", w, *size] for b in batch_sizes]
        if args.only != "hf":
            engine = ["bench.bench_engine", "--workload", w]
            jobs += [[*engine, "--mode", m, *small] for m in ("no_cache", "kv_cache")]
            for b in batch_sizes:
                jobs += [[*engine, "--mode", m, "--batch-size", str(b), *size]
                         for m in ("static", "continuous", "paged")]
                if b > 1:  # same work with half the cache memory
                    jobs.append([*engine, "--mode", "paged", "--batch-size", str(b),
                                 "--kv-token-budget", str(b * MAX_LEN // 2), *size])
                    # A contiguous cache with that memory has half the slots.
                    jobs.append([*engine, "--mode", "continuous", "--batch-size", str(b // 2), *size])

    if args.only != "hf":
        if subprocess.run([sys.executable, "-m", "bench.check_parity", "--dtype", "fp32"]).returncode:
            sys.exit("The parity check failed, so no benchmarks were run.")

    skipped, failed = [], []
    for i, job in enumerate(jobs, 1):
        name = " ".join(job)
        print(f"\n[{i}/{len(jobs)}] {name}", flush=True)
        code = subprocess.run([sys.executable, "-m", *job]).returncode
        if code == EXIT_NOT_IMPLEMENTED:
            skipped.append(name)
        elif code:
            failed.append(name)

    print(f"\n{len(jobs) - len(skipped) - len(failed)} done, {len(skipped)} skipped "
          f"(CORE not written yet), {len(failed)} failed")
    for name in failed:
        print("  FAILED:", name)
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()

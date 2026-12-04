#!/usr/bin/env python3
"""Reproducible, fair wall-time benchmark comparing kohn against cclib.

Usage:
    .venv/bin/python scripts/benchmark_cclib.py
"""

from __future__ import annotations

import glob
import statistics
import time
from pathlib import Path

import cclib

import kohn

DATA_DIR = Path(__file__).resolve().parent.parent / ".cache" / "cclib-data"
SUBDIRS = [
    "Gaussian/Gaussian09",
    "Gaussian/Gaussian16",
    "ORCA/ORCA4.2",
    "ORCA/ORCA5.0",
    "QChem/QChem4.2",
    "QChem/QChem4.3",
    "QChem/QChem4.4",
    "QChem/QChem5.0",
    "QChem/QChem5.1",
    "QChem/QChem5.2",
    "QChem/QChem5.4",
    "QChem/QChem6.0",
    "Psi4/Psi4-beta5",
    "Psi4/Psi4-0.5",
    "Psi4/Psi4-1.0",
    "Psi4/Psi4-1.2",
    "XTB/basicXTB6.5.1",
]


def collect_valid_files() -> tuple[list[Path], float]:
    files: list[Path] = []
    for sub in SUBDIRS:
        d = DATA_DIR / sub
        if not d.exists():
            continue
        for ext in ("*.log", "*.out"):
            files.extend(Path(p) for p in sorted(glob.glob(str(d / ext))))

    valid: list[Path] = []
    t0 = time.perf_counter()
    for f in files:
        try:
            r = cclib.io.ccread(str(f))
            if r is not None:
                kohn.read(str(f))
                valid.append(f)
        except Exception:  # noqa: BLE001, S112
            continue
    return valid, time.perf_counter() - t0


def bench_single(path: Path, rounds: int = 3) -> tuple[float, float]:
    cclib_times = []
    kohn_times = []
    for _ in range(rounds):
        t0 = time.perf_counter()
        cclib.io.ccread(str(path))
        cclib_times.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        kohn.read(str(path))
        kohn_times.append(time.perf_counter() - t0)
    return statistics.median(cclib_times), statistics.median(kohn_times)


def main() -> None:
    files, _ = collect_valid_files()
    total_mb = sum(f.stat().st_size for f in files) / (1024 * 1024)
    print(f"Benchmark corpus: {len(files)} real QC logs ({total_mb:.1f} MB total)\n")

    # 1. Full corpus batch (no tracemalloc distortion)
    t0 = time.perf_counter()
    for f in files:
        cclib.io.ccread(str(f))
    t_cclib = time.perf_counter() - t0

    t0 = time.perf_counter()
    for f in files:
        kohn.read(str(f))
    t_kohn_seq = time.perf_counter() - t0

    paths = [str(f) for f in files]
    t0 = time.perf_counter()
    batch = kohn.read_files(paths)
    t_kohn_par = time.perf_counter() - t0

    print(f"Full corpus ({len(files)} files, {total_mb:.1f} MB):")
    print(f"  cclib.io.ccread (1 thread) : {t_cclib:7.3f} s  ({total_mb / t_cclib:6.1f} MB/s)")
    print(
        f"  kohn.read       (1 thread) : {t_kohn_seq:7.3f} s  "
        f"({total_mb / t_kohn_seq:6.1f} MB/s, {t_cclib / max(t_kohn_seq, 1e-9):.1f}x faster)"
    )
    print(
        f"  kohn.read_files (parallel) : {t_kohn_par:7.3f} s  "
        f"({total_mb / t_kohn_par:6.1f} MB/s, {t_cclib / max(t_kohn_par, 1e-9):.1f}x faster, "
        f"parsed={batch.parsed_count})"
    )

    # 2. Largest single files (median of 3 runs)
    largest = sorted(files, key=lambda p: p.stat().st_size, reverse=True)[:5]
    print("\nLargest single files (median of 3 runs):")
    print(f"{'File':<36s} {'Size':>8s} {'cclib':>9s} {'kohn':>9s} {'Speedup':>9s}")
    print("-" * 75)
    for f in largest:
        tc, tk = bench_single(f, rounds=3)
        mb = f.stat().st_size / (1024 * 1024)
        print(
            f"{f.name:<36s} {mb:6.2f}MB {tc * 1000:7.1f}ms {tk * 1000:7.2f}ms "
            f"{tc / max(tk, 1e-9):8.1f}x"
        )


if __name__ == "__main__":
    main()

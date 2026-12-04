#!/usr/bin/env python3
"""Local differential parity check comparing kohn against cclib on cclib-data.

Usage:
    .venv/bin/python scripts/parity_cclib.py --package gaussian
    .venv/bin/python scripts/parity_cclib.py --package orca
    .venv/bin/python scripts/parity_cclib.py --package all
"""

from __future__ import annotations

import argparse
import glob
import math
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import cclib
import numpy as np

import kohn

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / ".cache" / "cclib-data"

GAUSSIAN_DIRS = ["Gaussian/Gaussian09", "Gaussian/Gaussian16"]
ORCA_DIRS = ["ORCA/ORCA4.2", "ORCA/ORCA5.0", "ORCA/ORCA6.0", "ORCA/ORCA6.1"]
QCHEM_DIRS = [
    "QChem/QChem4.2",
    "QChem/QChem4.3",
    "QChem/QChem4.4",
    "QChem/QChem5.0",
    "QChem/QChem5.1",
    "QChem/QChem5.2",
    "QChem/QChem5.4",
    "QChem/QChem6.0",
    "QChem/QChem6.1",
]
PSI4_DIRS = ["Psi4/Psi4-beta5", "Psi4/Psi4-0.5", "Psi4/Psi4-1.0", "Psi4/Psi4-1.2"]
XTB_DIRS = ["XTB/basicXTB6.5.1", "XTB/basicXTB6.7.1"]

SCALAR_INT_ATTRS = ["charge", "mult", "natom"]
SCALAR_FLOAT_ATTRS = ["zpve", "enthalpy", "freeenergy", "entropy", "temperature", "pressure"]
ARRAY_INT_ATTRS = ["atomnos", "homos"]
ARRAY_FLOAT_ATTRS = [
    "atomcoords",
    "grads",
    "scfenergies",
    "vibfreqs",
    "vibirs",
    "vibdisps",
    "etenergies",
    "etoscs",
]


def compare_arrays(a: Any, b: Any, rtol: float = 1e-5, atol: float = 1e-5) -> tuple[bool, str]:
    try:
        arr_a = np.asarray(a, dtype=float)
    except ValueError as exc:
        return False, f"kohn inhomogeneous: {exc}"
    try:
        arr_b = np.asarray(b, dtype=float)
    except ValueError as exc:
        return False, f"cclib inhomogeneous: {exc}"
    if arr_a.shape != arr_b.shape:
        return False, f"shape {arr_a.shape} != {arr_b.shape}"
    if arr_a.size == 0:
        return True, ""
    if np.allclose(arr_a, arr_b, rtol=rtol, atol=atol, equal_nan=True):
        return True, ""
    diff = np.nanmax(np.abs(arr_a - arr_b))
    rel = np.nanmax(np.abs(arr_a - arr_b) / np.maximum(np.abs(arr_b), 1e-12))
    return False, f"max_abs={diff:.3e} max_rel={rel:.3e}"


def compare_vibdisps(a: Any, b: Any, rtol: float = 1e-4, atol: float = 1e-4) -> tuple[bool, str]:
    try:
        arr_a = np.asarray(a, dtype=float)
        arr_b = np.asarray(b, dtype=float)
    except ValueError as exc:
        return False, f"inhomogeneous: {exc}"
    if arr_a.shape != arr_b.shape:
        return False, f"shape {arr_a.shape} != {arr_b.shape}"
    for i in range(arr_a.shape[0]):
        if not (
            np.allclose(arr_a[i], arr_b[i], rtol=rtol, atol=atol)
            or np.allclose(arr_a[i], -arr_b[i], rtol=rtol, atol=atol)
        ):
            diff = np.max(np.abs(arr_a[i] - arr_b[i]))
            return False, f"mode {i} max_abs={diff:.3e}"
    return True, ""


def collect_files(base: Path, subdirs: list[str]) -> list[Path]:
    out: list[Path] = []
    for sub in subdirs:
        d = base / sub
        if not d.exists():
            continue
        for ext in ("*.log", "*.out", "*.LOG", "*.OUT"):
            out.extend(Path(p) for p in sorted(glob.glob(str(d / ext))))
    return sorted(set(out))


CACHE_FILE = Path(__file__).resolve().parent.parent / ".cache" / "cclib_ref_cache.pkl"


def load_ref_cache() -> dict[str, dict[str, Any] | str]:
    if CACHE_FILE.exists():
        with CACHE_FILE.open("rb") as fh:
            return pickle.load(fh)
    return {}


def save_ref_cache(cache: dict[str, dict[str, Any] | str]) -> None:
    CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with CACHE_FILE.open("wb") as fh:
        pickle.dump(cache, fh)


def extract_cclib_snapshot(path: Path) -> dict[str, Any] | str:
    try:
        ref = cclib.io.ccread(str(path))
    except Exception:  # noqa: BLE001
        return "CRASHED"
    if ref is None:
        return "NONE"
    snap: dict[str, Any] = {}
    for attr in SCALAR_INT_ATTRS + SCALAR_FLOAT_ATTRS + ARRAY_INT_ATTRS + ARRAY_FLOAT_ATTRS + ["moenergies", "moments", "atomcharges"]:
        if hasattr(ref, attr):
            snap[attr] = getattr(ref, attr)
    return snap


def check_file(
    path: Path,
    ref_cache: dict[str, dict[str, Any] | str],
    stats: dict[str, dict[str, int]],
    failures: list[str],
) -> tuple[float, float]:
    key = str(path)
    t_cclib = 0.0
    if key not in ref_cache:
        t0 = time.perf_counter()
        ref_cache[key] = extract_cclib_snapshot(path)
        t_cclib = time.perf_counter() - t0
    ref = ref_cache[key]
    if ref == "CRASHED":
        stats["_cclib_crashed"]["count"] += 1
        return t_cclib, 0.0
    if ref == "NONE":
        stats["_cclib_none"]["count"] += 1
        return t_cclib, 0.0
    assert isinstance(ref, dict)

    t0 = time.perf_counter()
    try:
        got = kohn.read(str(path))
    except Exception as exc:  # noqa: BLE001
        stats["_kohn_error"]["count"] += 1
        failures.append(f"{path.name}: kohn raised {exc}")
        return t_cclib, time.perf_counter() - t0
    t_kohn = time.perf_counter() - t0

    stats["_files_compared"]["count"] += 1

    # Scalar ints
    for attr in SCALAR_INT_ATTRS:
        if attr in ref:
            rv = int(ref[attr])
            gv = getattr(got, attr)
            if gv == rv:
                stats[attr]["pass"] += 1
            else:
                stats[attr]["fail"] += 1
                failures.append(f"{path.name}.{attr}: kohn={gv} cclib={rv}")

    # Scalar floats
    for attr in SCALAR_FLOAT_ATTRS:
        if attr in ref:
            rv = float(ref[attr])
            gv = getattr(got, attr)
            if gv is not None and math.isclose(gv, rv, rel_tol=1e-5, abs_tol=1e-5):
                stats[attr]["pass"] += 1
            else:
                stats[attr]["fail"] += 1
                failures.append(f"{path.name}.{attr}: kohn={gv} cclib={rv}")

    # Array ints
    for attr in ARRAY_INT_ATTRS:
        if attr in ref:
            rv = list(map(int, np.asarray(ref[attr]).tolist()))
            gv = getattr(got, attr)
            if gv == rv:
                stats[attr]["pass"] += 1
            else:
                stats[attr]["fail"] += 1
                failures.append(f"{path.name}.{attr}: kohn={gv} cclib={rv}")

    # Array floats
    for attr in ARRAY_FLOAT_ATTRS:
        if attr in ref:
            rv = ref[attr]
            gv = getattr(got, attr)
            if gv is None:
                stats[attr]["fail"] += 1
                failures.append(f"{path.name}.{attr}: kohn=None cclib_shape={np.asarray(rv).shape}")
                continue
            ok, msg = (
                compare_vibdisps(gv, rv) if attr == "vibdisps" else compare_arrays(gv, rv)
            )
            if ok:
                stats[attr]["pass"] += 1
            else:
                stats[attr]["fail"] += 1
                failures.append(f"{path.name}.{attr}: {msg}")

    # moenergies (list of arrays)
    if "moenergies" in ref:
        rv = ref["moenergies"]
        gv = got.moenergies
        if gv is None or len(gv) != len(rv):
            stats["moenergies"]["fail"] += 1
            failures.append(
                f"{path.name}.moenergies: channels kohn={None if gv is None else len(gv)} cclib={len(rv)}"
            )
        else:
            all_ok = True
            err_msg = ""
            for ch, (g_ch, r_ch) in enumerate(zip(gv, rv)):
                ok, msg = compare_arrays(g_ch, r_ch, rtol=1e-4, atol=1e-4)
                if not ok:
                    all_ok = False
                    err_msg = f"ch{ch} {msg}"
                    break
            if all_ok:
                stats["moenergies"]["pass"] += 1
            else:
                stats["moenergies"]["fail"] += 1
                failures.append(f"{path.name}.moenergies: {err_msg}")

    # Dipole (moments[1])
    if "moments" in ref and len(ref["moments"]) >= 2:
        rv = ref["moments"][1]
        gv = got.dipole
        if gv is None:
            stats["dipole"]["fail"] += 1
            failures.append(f"{path.name}.dipole: kohn=None cclib={rv}")
        else:
            ok, msg = compare_arrays(gv, rv, rtol=1e-3, atol=1e-3)
            if ok:
                stats["dipole"]["pass"] += 1
            else:
                stats["dipole"]["fail"] += 1
                failures.append(f"{path.name}.dipole: {msg}")

    # Mulliken / Lowdin / Hirshfeld charges
    if "atomcharges" in ref:
        for scheme in ("mulliken", "lowdin", "hirshfeld"):
            if scheme in ref["atomcharges"]:
                key_s = f"charge_{scheme}"
                rv = ref["atomcharges"][scheme]
                gv = got.atomcharges.get(scheme)
                if gv is None:
                    stats[key_s]["fail"] += 1
                    failures.append(f"{path.name}.{key_s}: kohn=None")
                else:
                    ok, msg = compare_arrays(gv, rv, rtol=1e-4, atol=1e-4)
                    if ok:
                        stats[key_s]["pass"] += 1
                    else:
                        stats[key_s]["fail"] += 1
                        failures.append(f"{path.name}.{key_s}: {msg}")
    return t_cclib, t_kohn


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--package",
        choices=["gaussian", "orca", "qchem", "psi4", "xtb", "all"],
        default="all",
    )
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--max-failures", type=int, default=40)
    args = ap.parse_args()

    subdirs = []
    if args.package in ("gaussian", "all"):
        subdirs.extend(GAUSSIAN_DIRS)
    if args.package in ("orca", "all"):
        subdirs.extend(ORCA_DIRS)
    if args.package in ("qchem", "all"):
        subdirs.extend(QCHEM_DIRS)
    if args.package in ("psi4", "all"):
        subdirs.extend(PSI4_DIRS)
    if args.package in ("xtb", "all"):
        subdirs.extend(XTB_DIRS)

    files = collect_files(args.data_dir, subdirs)
    print(f"Found {len(files)} log files in {subdirs}", flush=True)

    ref_cache = load_ref_cache()
    cache_before = len(ref_cache)

    stats: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    failures: list[str] = []
    tot_cclib = 0.0
    tot_kohn = 0.0

    for f in files:
        tc, tk = check_file(f, ref_cache, stats, failures)
        tot_cclib += tc
        tot_kohn += tk

    if len(ref_cache) != cache_before:
        save_ref_cache(ref_cache)

    print(
        f"\nCompared: {stats['_files_compared']['count']} | "
        f"cclib crashed/None: {stats['_cclib_crashed']['count']}/{stats['_cclib_none']['count']} | "
        f"kohn errors: {stats['_kohn_error']['count']}"
    )
    print(f"Timing: kohn={tot_kohn:.3f}s (newly parsed cclib={tot_cclib:.3f}s)")
    print(f"\n{'Attribute':<20s} {'Pass':>6s} {'Fail':>6s} {'Rate':>8s}")
    print("-" * 44)
    total_pass = 0
    total_fail = 0
    for attr in sorted(k for k in stats if not k.startswith("_")):
        p = stats[attr]["pass"]
        fl = stats[attr]["fail"]
        total_pass += p
        total_fail += fl
        rate = 100.0 * p / max(p + fl, 1)
        print(f"{attr:<20s} {p:6d} {fl:6d} {rate:7.1f}%")
    print("-" * 44)
    overall = 100.0 * total_pass / max(total_pass + total_fail, 1)
    print(f"{'TOTAL':<20s} {total_pass:6d} {total_fail:6d} {overall:7.1f}%")

    if failures:
        print(f"\nFirst {min(len(failures), args.max_failures)} of {len(failures)} mismatches:")
        for line in failures[: args.max_failures]:
            print("  -", line)
    return 0 if total_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

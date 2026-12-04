"""Fast Rust parser, thermochemistry toolkit, and dataset exporter for quantum chemistry logs."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

from kohn._kohn import (
    BatchResult,
    CalcData,
    __version__,
    boltzmann,
    export,
    read,
    read_all,
    read_dir,
    read_files,
    read_str,
    rmsd,
    spectrum,
    thermo,
)
from kohn._kohn import (
    main_cli as _main_cli,
)


def to_numpy(calc: CalcData) -> dict[str, Any]:
    """Convert array attributes of a `CalcData` object to NumPy arrays (requires `numpy`)."""
    try:
        import numpy as np
    except ImportError as exc:
        raise ImportError("to_numpy() requires numpy (`pip install numpy`)") from exc

    out: dict[str, Any] = {
        "package": calc.package,
        "package_version": calc.package_version,
        "functional": calc.functional,
        "basis_set": calc.basis_set,
        "solvent_model": calc.solvent_model,
        "solvent": calc.solvent,
        "success": calc.success,
        "optdone": calc.optdone,
        "formula": calc.formula,
        "molecular_weight": calc.molecular_weight,
        "charge": calc.charge,
        "mult": calc.mult,
        "natom": calc.natom,
        "nbasis": calc.nbasis,
        "nmo": calc.nmo,
        "s2": calc.s2,
        "s2_after": calc.s2_after,
        "fermi_energy_ev": calc.fermi_energy_ev,
        "band_gap_ev": calc.band_gap_ev,
        "total_magnetization": calc.total_magnetization,
        "wall_time_s": calc.wall_time_s,
        "zpve": calc.zpve,
        "enthalpy": calc.enthalpy,
        "freeenergy": calc.freeenergy,
        "entropy": calc.entropy,
        "temperature": calc.temperature,
        "pressure": calc.pressure,
    }
    for int_attr in ("atomnos", "homos", "scf_cycles"):
        val = getattr(calc, int_attr)
        if val is not None:
            out[int_attr] = np.asarray(val, dtype=np.int32)
    for float_attr in (
        "atomcoords",
        "grads",
        "forces_ev_ang",
        "scfenergies",
        "ccenergies",
        "vibfreqs",
        "vibirs",
        "vibramans",
        "vibdisps",
        "etenergies",
        "etoscs",
        "etrotats",
        "dipole",
        "polarizability",
        "nmr_shielding",
        "cell",
        "cells",
        "stress",
        "geovalues",
    ):
        val = getattr(calc, float_attr)
        if val is not None:
            out[float_attr] = np.asarray(val, dtype=np.float64)
    if calc.moenergies is not None:
        out["moenergies"] = [np.asarray(ch, dtype=np.float64) for ch in calc.moenergies]
    if calc.mpenergies is not None:
        out["mpenergies"] = [np.asarray(step, dtype=np.float64) for step in calc.mpenergies]
    if calc.atomcharges:
        out["atomcharges"] = {
            k: np.asarray(v, dtype=np.float64) for k, v in calc.atomcharges.items()
        }
    return out


def to_cclib(calc: CalcData) -> SimpleNamespace:
    """Return a cclib-like namespace with NumPy arrays for drop-in script compatibility."""
    try:
        import numpy as np
    except ImportError as exc:
        raise ImportError("to_cclib() requires numpy (`pip install numpy`)") from exc

    data = to_numpy(calc)
    ns = SimpleNamespace()
    for key, val in data.items():
        if val is not None and key != "dipole":
            setattr(ns, key, val)
    if calc.dipole is not None:
        ns.moments = [np.zeros(3, dtype=np.float64), np.asarray(calc.dipole, dtype=np.float64)]
    ns.metadata = {
        "package": calc.package,
        "package_version": calc.package_version,
        "success": calc.success,
        "functional": calc.functional,
        "basis_set": calc.basis_set,
        "solvent_model": calc.solvent_model,
        "solvent": calc.solvent,
        "wall_time_s": calc.wall_time_s,
    }
    return ns


def ccread(path: str, format: str | None = None) -> SimpleNamespace:
    """Drop-in convenience wrapper mirroring `cclib.io.ccread(path)`."""
    return to_cclib(read(path, format=format))


def main_cli(args: Sequence[str] | None = None) -> None:
    """CLI entry point registered as the `kohn` console script."""
    code = _main_cli(list(args) if args is not None else None)
    if code != 0:
        sys.exit(code)


__all__ = [
    "BatchResult",
    "CalcData",
    "__version__",
    "boltzmann",
    "ccread",
    "export",
    "main_cli",
    "read",
    "read_all",
    "read_dir",
    "read_files",
    "read_str",
    "rmsd",
    "spectrum",
    "thermo",
    "to_cclib",
    "to_numpy",
]

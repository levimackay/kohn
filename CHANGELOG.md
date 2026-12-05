# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-04

### Added

- Whole-buffer SIMD `AhoCorasick` parsers for Gaussian (03, 09, 16), ORCA (3.x through 6.x), Q-Chem (4.x through 6.x), Psi4 (0.5, 1.x), xTB (6.5, 6.7), Gaussian `.fchk`/`.fch`, and VASP (`OUTCAR` and `vasprun.xml`).
- Transparent `.gz` and `.zst` decompression by magic bytes, plus multi-job splitting (`--Link1--`, ORCA `$new_job` and compound jobs, Q-Chem multi-job outputs).
- Thermochemistry module implementing RRHO and Grimme quasi-RRHO (2012) free energies, 1 atm to molar concentration shifts, Boltzmann conformer weighting, reaction deltas, and Eyring rate constants.
- Kabsch-aligned all-atom and heavy-atom RMSD comparison (`kohn diff`, `kohn.rmsd`).
- Broadened Lorentzian IR/Raman and Gaussian UV-Vis spectrum generator with terminal Unicode Braille charts (`kohn spectrum`, `kohn.spectrum`).
- Cluster audit CLI (`kohn check`) for crashes, unconverged optimizations, imaginary frequencies, `<S^2>` spin contamination, and RMSD duplicate conformers.
- Constant-memory chunked export (`kohn export`, `kohn.export`) to Zstd Parquet, CSV, JSONL, XYZ, and ASE-compatible `extxyz` (with sign-normalized `eV/A` forces and periodic `Lattice`/`pbc`/`stress`), plus direct export to `cjson` and pure-Rust NumPy `.npz`.
- Zero-copy Arrow C Data Interface (`__arrow_c_stream__`) for Polars and PyArrow, plus `kohn.to_numpy()` and `kohn.ccread()` / `to_cclib()` adapters.
- Prebuilt zero-dependency `abi3` wheels for Python 3.9+ on Linux (`x86_64`, `aarch64`), macOS (`arm64`, `x86_64`), and Windows (`x64`), alongside standalone `kohn-cli` and `kohn-core` crates.

[Unreleased]: https://github.com/levimackay/kohn/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/levimackay/kohn/releases/tag/v0.1.0

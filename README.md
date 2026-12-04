# kohn

Fast Rust parser and batch dataset exporter for **Gaussian (03/09/16)** and **ORCA (4.x/5.x/6.x)** quantum chemistry output logs, shipped as a single zero-dependency Python wheel (`pip` / `uvx`) and a standalone Rust crate (`kohn-core`).

- **63.9x faster single-threaded, 224x faster in parallel** than `cclib` on 112 real Gaussian and ORCA logs (150.2 MB parsed in 62 ms).
- **Direct ML-ready exports** to Zstd Parquet (summary or per-step `--trajectories`), ASE-compatible `extxyz`, `xyz`, `jsonl`, `csv`, and `cjson`.
- **Zero-copy Arrow C Data Interface** (`__arrow_c_stream__`) straight into Polars (`pl.DataFrame(batch)`) and PyArrow (`pa.table(batch)`).
- **Cluster audit CLI (`kohn check`)** to flag abnormal terminations, unconverged optimizations, and imaginary frequencies across thousands of output files.
- **Handles ORCA 6.0 / 6.1 and Apple Silicon Gaussian 16** logs without crashing, while matching `cclib` attribute names and units (`eV`, `Å`, `Hartree/Bohr`, `cm⁻¹`, `Debye`, `Hartree`).

## Install

```bash
# Run CLI directly without installing
uvx kohn inspect molecule.out

# Or install CLI + Python library
pip install kohn
# uv add kohn
```

Zero required Python runtime dependencies (wheel size ~2.5 MB). Optional adapters `.to_numpy()` and `kohn.ccread()` work whenever `numpy` is installed; `pl.DataFrame(batch)` and `pa.table(batch)` work zero-copy with Polars and PyArrow.

## CLI Quickstart

```bash
# 1. Inspect a single Gaussian or ORCA log
kohn inspect water.out
kohn inspect water.out --json

# 2. Audit a directory of cluster runs (exits 1 on failures)
kohn check ./calcs/ --recursive --fail-on-imag

# 3. Query specific properties across files
kohn get formula,final_energy_ha,homo_lumo_gap_ev ./calcs/ --recursive --json

# 4. Export a directory of logs directly to Parquet or ASE extXYZ
kohn export ./calcs/ -o dataset.parquet --recursive
kohn export ./calcs/ -o frames.parquet --trajectories --recursive
kohn export opt.log -o opt.extxyz --trajectories
```

## Python API

```python
import kohn
import polars as pl

# Parse a single Gaussian or ORCA file (format auto-detected)
calc = kohn.read("molecule.out")
print(calc.formula, calc.final_energy_ha, calc.homo_lumo_gap_ev)
print(calc.vibfreqs, calc.dipole_magnitude)

# Parallel multi-core directory parse -> zero-copy Polars DataFrame
batch = kohn.read_dir("./calcs/", recursive=True)
df = pl.DataFrame(batch)

# Per-step optimization trajectories (for MLIP training: MACE, NequIP, etc.)
traj_df = pl.DataFrame(kohn.read_dir("./calcs/", recursive=True, trajectories=True))

# Direct Rust-side Parquet export without materializing Python objects
rows, parsed, errors = kohn.export("./calcs/", "dataset.parquet", recursive=True)

# Drop-in cclib-style namespace (requires numpy)
data = kohn.ccread("molecule.out")
print(data.atomcoords.shape, data.scfenergies[-1], data.homos)
```

## Benchmarks

Measured with `scripts/benchmark_cclib.py` on Apple Silicon (M-series, Python 3.13, `cclib 1.8.1`, `kohn 0.1.0`) across 112 valid Gaussian 09/16 and ORCA 4.2/5.0 files from `cclib-data` (150.2 MB total):

| Workload | `cclib 1.8.1` | `kohn 0.1.0` | Throughput | Speedup |
| :--- | ---: | ---: | ---: | ---: |
| 112 files, single-threaded | 13.839 s | 0.217 s | 693 MB/s | **63.9x** |
| 112 files, parallel (`read_files`) | 13.839 s | 0.062 s | 2,432 MB/s | **224.0x** |
| `2D-PES-one-unconverged.log` (25.2 MB) | 2,554.7 ms | 33.24 ms | 759 MB/s | **76.9x** |
| `longer-input.out` (17.1 MB) | 1,783.1 ms | 38.90 ms | 439 MB/s | **45.8x** |
| `issue_460.log` (15.0 MB) | 1,345.4 ms | 17.85 ms | 842 MB/s | **75.4x** |
| `issue962.log` (11.0 MB) | 1,426.3 ms | 14.87 ms | 740 MB/s | **95.9x** |

## `cclib` Parity

Verified locally against `cclib 1.8.1` across 124 files in `cclib/cclib-data` (`Gaussian09`, `Gaussian16`, `ORCA4.2`, `ORCA5.0`, `ORCA6.0`, `ORCA6.1`) using `scripts/parity_cclib.py`:

- **113 files compared** (`cclib 1.8.1` crashed on 10 files including ORCA 6.0/6.1 and Apple Silicon Gaussian 16; `kohn` parsed all of them with 0 errors).
- **1,336 / 1,370 attribute checks passed (97.5%)**, including **100%** on `atomnos`, `charge`, `mult`, `natom`, `zpve`, `enthalpy`, `freeenergy`, `entropy`, `temperature`, `pressure`, and Hirshfeld charges, **99.0%** on `moenergies`, **98.1%** on `dipole`, **97.3%** on `atomcoords`, and **97.1%** on `homos`.
- Remaining differences are exotic multi-layer/special methods (ONIOM extrapolated vs MM energy, anharmonic repeat blocks, CASSCF/SOC excited-state tables).
- Physical constants use CODATA 2018 (`1 Ha = 27.211386245988 eV`, `1 Bohr = 0.529177210903 Å`).

## Supported Properties & Units

| Category | Attributes | Units |
| :--- | :--- | :--- |
| Metadata | `package`, `package_version`, `success`, `optdone`, `formula`, `charge`, `mult`, `natom`, `nbasis`, `nmo`, `wall_time_s` | seconds (`wall_time_s`) |
| Geometry | `atomnos`, `atomcoords`, `grads` | Z, Å, Hartree/Bohr (Gaussian forces rotated to Standard orientation via Kabsch alignment) |
| Energies | `scfenergies`, `mpenergies`, `ccenergies`, `final_energy_ev`, `final_energy_ha` | eV (Hartree for `final_energy_ha`) |
| Thermochemistry | `zpve`, `enthalpy`, `freeenergy`, `entropy`, `temperature`, `pressure` | Hartree, Hartree/K, K, atm |
| Orbitals | `moenergies`, `homos`, `homo_lumo_gap_ev` | eV, 0-based index |
| Charges & Dipole | `atomcharges` (`mulliken`, `lowdin`, `hirshfeld`, `apt`), `dipole`, `dipole_magnitude` | e, Debye |
| Vibrations | `vibfreqs`, `vibirs`, `vibdisps`, `min_vibfreq`, `num_imaginary_freqs` | cm⁻¹, km/mol, ΔÅ |
| Excited States | `etenergies`, `etoscs` | cm⁻¹, dimensionless |

## Development

```bash
# Rust tests & lints
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test -p kohn-core

# Build Python extension & run pytest
uv venv
uv pip install maturin pytest numpy polars pyarrow ruff
uv run maturin develop --release
uv run pytest
uv run ruff check python tests scripts
```

## License

Dual-licensed under [MIT](https://github.com/levimackay/kohn/blob/main/LICENSE-MIT) or [Apache-2.0](https://github.com/levimackay/kohn/blob/main/LICENSE-APACHE).

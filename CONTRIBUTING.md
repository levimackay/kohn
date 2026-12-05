# Contributing to kohn

Bug reports, parser fixes, new format support, and benchmark regressions are welcome.

## Local Setup

You need a Rust toolchain (`rustup`) and Python 3.9+ (with `uv` recommended):

```bash
git clone https://github.com/levimackay/kohn.git
cd kohn

uv venv
uv pip install maturin pytest numpy polars pyarrow ruff
uv run --no-project maturin develop --release
```

## Checks Before Opening a PR

Run both the Rust and Python checks locally:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --exclude kohn-py
uv run --no-project pytest
uv run --no-project ruff check python tests scripts
```

## Adding or Fixing a Parser

- Keep `kohn-core` pure Rust and `pyproject.toml` free of required Python runtime dependencies (`dependencies = []`).
- Match existing `cclib` attribute names and units (`eV` for energies, `Angstrom` for coordinates, `Hartree/Bohr` for `grads`, `eV/A` with `F = -dE/dR` for `forces_ev_ang`, CODATA 2018 constants in `crates/core/src/constants.rs`).
- Add focused unit tests in `crates/core` using minimal, self-contained fixtures.
- Do not commit third-party log archives with restrictive licenses (such as `cclib-data`, which is non-free). Use `scripts/parity_cclib.py` and `scripts/benchmark_cclib.py` against a local ignored copy under `.cache/cclib-data/` instead.

## Pull Requests

- Keep each PR focused on one change with tests covering new parsing or analysis behavior.
- For parser fixes, include the package name and version plus a minimal sanitized snippet reproducing the issue.

## Licensing

By contributing to `kohn`, you agree that your contributions will be dual-licensed under the [MIT](LICENSE-MIT) and [Apache-2.0](LICENSE-APACHE) licenses.

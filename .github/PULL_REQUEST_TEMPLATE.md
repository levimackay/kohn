## Summary

- What changed and why.

## Verification

- [ ] `cargo fmt --all -- --check`
- [ ] `cargo clippy --workspace --all-targets -- -D warnings`
- [ ] `cargo test --workspace --exclude kohn-py`
- [ ] `uv run --no-project pytest`
- [ ] `uv run --no-project ruff check python tests scripts`
- [ ] No third-party non-free log archives (such as `cclib-data`) committed

"""Fast Rust parser and batch dataset exporter for Gaussian and ORCA quantum chemistry logs."""

from __future__ import annotations

import sys
from typing import Sequence

from kohn._kohn import CalcData, __version__, main_cli as _main_cli, read, read_str


def main_cli(args: Sequence[str] | None = None) -> None:
    """CLI entry point registered as the `kohn` console script."""
    code = _main_cli(list(args) if args is not None else None)
    if code != 0:
        sys.exit(code)


__all__ = [
    "CalcData",
    "__version__",
    "main_cli",
    "read",
    "read_str",
]

from pathlib import Path

import pytest

import kohn

FIXTURES = Path(__file__).resolve().parent.parent / "crates" / "core" / "tests" / "fixtures"


def test_read_gaussian_sp() -> None:
    calc = kohn.read(str(FIXTURES / "gaussian_sp_rhf.log"))
    assert calc.package == "Gaussian"
    assert calc.formula == "H2O"
    assert calc.natom == 3
    assert calc.charge == 0
    assert calc.mult == 1
    assert calc.success is True
    assert calc.homos == [4]
    assert calc.homo_lumo_gap_ev is not None and calc.homo_lumo_gap_ev > 9.0
    assert calc.dipole == [0.0, 0.0, -1.854]
    assert calc.dipole_magnitude == pytest.approx(1.854, abs=1e-6)
    as_dict = calc.to_dict()
    assert as_dict["package"] == "gaussian"
    assert as_dict["natom"] == 3


def test_read_orca5_opt_freq() -> None:
    calc = kohn.read(str(FIXTURES / "orca5_opt_freq.out"))
    assert calc.package == "ORCA"
    assert calc.package_version == "5.0.4"
    assert calc.formula == "H2O"
    assert calc.optdone is True
    assert calc.success is True
    assert calc.vibfreqs == [1625.50, 3650.25, 3755.80]
    assert calc.vibirs == [74.50, 22.10, 49.30]
    assert calc.num_imaginary_freqs == 0
    assert calc.zpve == pytest.approx(0.0211)
    assert calc.wall_time_s == pytest.approx(12.5)


def test_read_str_and_errors() -> None:
    with pytest.raises(ValueError):
        kohn.read_str("not a quantum chemistry log")

    with pytest.raises(OSError):
        kohn.read(str(FIXTURES / "does_not_exist.log"))

    calc = kohn.read_str((FIXTURES / "orca6_tddft_uhf.out").read_text())
    assert calc.package == "ORCA"
    assert calc.etenergies == [28229.4, 41940.8]
    assert calc.etoscs == [0.015, 0.25]


def test_gaussian_apple_silicon_version_and_empty_dir(tmp_path: Path) -> None:
    sample = " Entering Gaussian System, Link 0=g16\n Gaussian 16:  Apple M1-G16RevC.02  7-Dec-2021\n"
    calc = kohn.read_str(sample)
    assert calc.package_version == "G16RevC.02"

    empty = kohn.read_dir(str(tmp_path))
    assert len(empty) == 0
    assert empty.parsed_count == 0
    assert empty.error_count == 0

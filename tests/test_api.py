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


def test_thermo_boltzmann_rmsd_and_spectrum_apis() -> None:
    orca = kohn.read(str(FIXTURES / "orca5_opt_freq.out"))
    g16 = kohn.read(str(FIXTURES / "gaussian_sp_rhf.log"))

    th = kohn.thermo(orca, temperature=298.15, concentration=1.0)
    assert th["n_real_modes"] == 3
    assert th["zpve_ha"] > 0.015
    assert th["conc_correction_ha"] > 0.002
    assert th["gibbs_qrrho_ha"] < th["enthalpy_ha"]

    ens = kohn.boltzmann([orca, g16], temperature=298.15)
    assert len(ens["conformers"]) == 2
    assert sum(c["weight"] for c in ens["conformers"]) == pytest.approx(1.0, abs=1e-9)

    r = kohn.rmsd(orca, orca)
    assert r["all_atom_rmsd"] == pytest.approx(0.0, abs=1e-12)
    assert r["heavy_atom_rmsd"] == pytest.approx(0.0, abs=1e-12)

    spec = kohn.spectrum(orca, kind="ir", points=200)
    assert len(spec["points"]) == 200
    assert len(spec["peaks"]) >= 1

    tddft = kohn.read(str(FIXTURES / "orca6_tddft_uhf.out"))
    uv = kohn.spectrum(tddft, kind="uv", points=200)
    assert len(uv["points"]) == 200
    assert len(uv["peaks"]) >= 1


def test_vasp_outcar_and_multijob_read_all(tmp_path: Path) -> None:
    outcar = """\
 vasp.6.4.2 20Jul23 (build)
 POTCAR:    PAW_PBE Si 05Jan2001
   VRHFIN =Si: s2p2
   ions per type =               2
   NIONS =      2
 direct lattice vectors
     5.430000000  0.000000000  0.000000000
     0.000000000  5.430000000  0.000000000
     0.000000000  0.000000000  5.430000000
 POSITION                                       TOTAL-FORCE (eV/Angst)
 -----------------------------------------------------------------------------------
      0.00000      0.00000      0.00000         0.010000     -0.020000      0.030000
      1.35750      1.35750      1.35750        -0.010000      0.020000     -0.030000
 -----------------------------------------------------------------------------------
 in kB     1.20000     1.20000     1.20000     0.00000     0.00000     0.00000
 E-fermi :   5.4321
 free  energy   TOTEN  =       -10.84000000 eV
 energy  without entropy=      -10.84000000  energy(sigma->0) =      -10.84000000
 General timing and accounting informations for this job:
                         Elapsed time (sec):       1.250
"""
    calc = kohn.read_str(outcar)
    assert calc.package == "VASP"
    assert calc.formula == "Si2"
    assert calc.success is True
    assert calc.fermi_energy_ev == pytest.approx(5.4321)
    assert calc.cell is not None and calc.cell[0][0] == pytest.approx(5.43)
    assert calc.forces_ev_ang is not None
    assert calc.forces_ev_ang[0][0][0] == pytest.approx(0.01, abs=1e-6)

    # Multi-job --Link1-- Gaussian file
    link1 = tmp_path / "compound.log"
    link1.write_text(
        (FIXTURES / "gaussian_sp_rhf.log").read_text()
        + "\n Entering Link 1 = /usr/local/g16/l1.exe\n"
        + (FIXTURES / "gaussian_sp_rhf.log").read_text()
    )
    jobs = kohn.read_all(str(link1))
    assert len(jobs) == 2
    assert all(j.success for j in jobs)

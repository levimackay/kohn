import json
from pathlib import Path

import pytest

from kohn._kohn import main_cli

FIXTURES = Path(__file__).resolve().parent.parent / "crates" / "core" / "tests" / "fixtures"


def test_cli_inspect_human_and_json(capfd: pytest.CaptureFixture[str]) -> None:
    code = main_cli(["kohn", "inspect", str(FIXTURES / "gaussian_sp_rhf.log")])
    assert code == 0
    out = capfd.readouterr().out
    assert "Gaussian" in out
    assert "H2O" in out
    assert "status=OK" in out

    code = main_cli(["kohn", "inspect", str(FIXTURES / "orca5_opt_freq.out"), "--json"])
    assert code == 0
    payload = json.loads(capfd.readouterr().out)
    assert payload["package"] == "orca"
    assert payload["success"] is True


def test_cli_get_json(capfd: pytest.CaptureFixture[str]) -> None:
    code = main_cli(
        [
            "kohn",
            "get",
            "formula,final_energy_ha,success",
            str(FIXTURES / "gaussian_sp_rhf.log"),
            str(FIXTURES / "orca5_opt_freq.out"),
            "--json",
        ]
    )
    assert code == 0
    rows = json.loads(capfd.readouterr().out)
    assert len(rows) == 2
    assert rows[0]["formula"] == "H2O"
    assert rows[1]["success"] is True


def test_cli_check_detects_failed_runs(capfd: pytest.CaptureFixture[str]) -> None:
    # Directory contains gaussian_truncated.log and orca_failed_scf.out -> exit code 1
    code = main_cli(["kohn", "check", str(FIXTURES), "--json"])
    assert code == 1
    report = json.loads(capfd.readouterr().out)
    assert report["total"] == 7
    assert report["ok"] == 5
    assert report["abnormal_terminations"] == 2

    # Clean file alone passes with exit code 0
    code = main_cli(["kohn", "check", str(FIXTURES / "gaussian_sp_rhf.log")])
    assert code == 0


def test_cli_export_formats(tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
    pq_out = tmp_path / "runs.parquet"
    code = main_cli(["kohn", "export", str(FIXTURES), "-o", str(pq_out), "--recursive"])
    assert code == 0
    assert pq_out.exists()
    assert "Exported 7 rows/frames" in capfd.readouterr().out

    ext_out = tmp_path / "traj.extxyz"
    code = main_cli(
        ["kohn", "export", str(FIXTURES), "-o", str(ext_out), "--trajectories"]
    )
    assert code == 0
    txt = ext_out.read_text()
    assert "Properties=species:S:1:pos:R:3:forces:R:3" in txt

    npz_out = tmp_path / "traj.npz"
    code = main_cli(["kohn", "export", str(FIXTURES), "-o", str(npz_out), "--trajectories"])
    assert code == 0
    assert npz_out.exists()


def test_cli_thermo_diff_spectrum_and_completions(capfd: pytest.CaptureFixture[str]) -> None:
    orca = str(FIXTURES / "orca5_opt_freq.out")
    g16 = str(FIXTURES / "gaussian_sp_rhf.log")

    code = main_cli(["kohn", "thermo", orca, g16, "--json"])
    assert code == 0
    ens = json.loads(capfd.readouterr().out)
    assert len(ens["conformers"]) == 2

    code = main_cli(["kohn", "diff", orca, g16, "--json"])
    assert code == 0
    diff = json.loads(capfd.readouterr().out)
    assert diff["delta_e_ha"] is not None
    assert diff["rmsd"] is not None

    code = main_cli(["kohn", "spectrum", orca, "--type", "ir", "--width", "40", "--height", "8"])
    assert code == 0
    plot = capfd.readouterr().out
    assert "IR Spectrum" in plot
    assert "Peaks:" in plot

    code = main_cli(["kohn", "completions", "zsh"])
    assert code == 0
    assert "#compdef kohn" in capfd.readouterr().out

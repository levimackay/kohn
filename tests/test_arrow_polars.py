from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

import kohn

FIXTURES = Path(__file__).resolve().parent.parent / "crates" / "core" / "tests" / "fixtures"


def test_zero_copy_arrow_stream_to_polars_and_pyarrow() -> None:
    batch = kohn.read_dir(str(FIXTURES), recursive=True, jobs=2)
    assert len(batch) == 7
    assert batch.parsed_count == 7
    assert batch.error_count == 0
    assert batch.errors == []
    assert len(batch.items()) == 7

    # Zero-copy Arrow C Stream -> Polars DataFrame
    df = pl.DataFrame(batch)
    assert df.height == 7
    assert "final_scf_energy_ev" in df.columns
    assert "final_coords" in df.columns
    assert set(df["package"].to_list()) == {"Gaussian", "ORCA"}

    # Zero-copy Arrow C Stream -> PyArrow Table
    tbl = pa.table(batch)
    assert tbl.num_rows == 7
    assert tbl.num_columns == 33


def test_trajectory_mode_and_parquet_export(tmp_path: Path) -> None:
    traj_batch = kohn.read_dir(str(FIXTURES), recursive=True, trajectories=True)
    df = pl.DataFrame(traj_batch)
    assert df.height == 8
    assert "step" in df.columns
    assert "coords" in df.columns
    assert "grads" in df.columns

    out_pq = tmp_path / "dataset.parquet"
    written, parsed, errors = kohn.export(str(FIXTURES), str(out_pq), recursive=True)
    assert (written, parsed, errors) == (7, 7, 0)
    tbl = pq.read_table(out_pq)
    assert tbl.num_rows == 7

    out_traj = tmp_path / "traj.parquet"
    written_t, _, _ = kohn.export(
        str(FIXTURES), str(out_traj), recursive=True, trajectories=True, chunk_size=2
    )
    assert written_t == 8
    df_pq = pl.read_parquet(out_traj)
    assert df_pq.height == 8
    assert pq.ParquetFile(out_traj).num_row_groups >= 3


def test_pure_rust_npz_loads_with_numpy(tmp_path: Path) -> None:
    import numpy as np

    out_npz = tmp_path / "dataset.npz"
    written, parsed, errors = kohn.export(
        str(FIXTURES), str(out_npz), recursive=True, trajectories=True
    )
    assert (written, parsed, errors) == (8, 7, 0)
    data = np.load(out_npz)
    assert {"N", "ptr", "Z", "R", "E", "Q", "F"}.issubset(data.files)
    assert data["N"].shape == (8,)
    assert data["ptr"].shape == (9,)
    total_atoms = int(data["ptr"][-1])
    assert data["Z"].shape == (total_atoms,)
    assert data["R"].shape == (total_atoms, 3)
    assert data["F"].shape == (total_atoms, 3)
    assert data["E"].shape == (8,)

from pathlib import Path

import numpy as np

import kohn

FIXTURES = Path(__file__).resolve().parent.parent / "crates" / "core" / "tests" / "fixtures"


def test_to_numpy_and_ccread_shim() -> None:
    calc = kohn.read(str(FIXTURES / "gaussian_opt_freq_uhf.log"))
    arrs = kohn.to_numpy(calc)
    assert isinstance(arrs["atomnos"], np.ndarray)
    assert arrs["atomcoords"].shape == (2, 2, 3)
    assert arrs["grads"].shape == (2, 2, 3)
    assert len(arrs["moenergies"]) == 2

    cc = kohn.ccread(str(FIXTURES / "gaussian_sp_rhf.log"))
    assert cc.atomnos.tolist() == [8, 1, 1]
    assert cc.atomcoords.shape == (1, 3, 3)
    assert cc.scfenergies.shape == (1,)
    assert len(cc.moments) == 2
    assert np.allclose(cc.moments[1], [0.0, 0.0, -1.854])
    assert cc.metadata["package"] == "Gaussian"

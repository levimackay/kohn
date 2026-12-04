use std::collections::BTreeMap;

use kohn_core::model::CalcData;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[pyclass(name = "CalcData", frozen)]
#[derive(Clone)]
pub struct PyCalcData {
    pub(crate) inner: CalcData,
}

impl PyCalcData {
    pub fn from_core(inner: CalcData) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyCalcData {
    #[getter]
    fn source_path(&self) -> Option<&str> {
        self.inner.source_path.as_deref()
    }

    #[getter]
    fn package(&self) -> &'static str {
        self.inner.package.as_str()
    }

    #[getter]
    fn package_version(&self) -> Option<&str> {
        self.inner.package_version.as_deref()
    }

    #[getter]
    fn success(&self) -> bool {
        self.inner.success
    }

    #[getter]
    fn optdone(&self) -> Option<bool> {
        self.inner.optdone
    }

    #[getter]
    fn wall_time_s(&self) -> Option<f64> {
        self.inner.wall_time_s
    }

    #[getter]
    fn functional(&self) -> Option<&str> {
        self.inner.functional.as_deref()
    }

    #[getter]
    fn basis_set(&self) -> Option<&str> {
        self.inner.basis_set.as_deref()
    }

    #[getter]
    fn solvent_model(&self) -> Option<&str> {
        self.inner.solvent_model.as_deref()
    }

    #[getter]
    fn solvent(&self) -> Option<&str> {
        self.inner.solvent.as_deref()
    }

    #[getter]
    fn charge(&self) -> Option<i32> {
        self.inner.charge
    }

    #[getter]
    fn mult(&self) -> Option<i32> {
        self.inner.mult
    }

    #[getter]
    fn natom(&self) -> Option<usize> {
        self.inner.natom
    }

    #[getter]
    fn nbasis(&self) -> Option<usize> {
        self.inner.nbasis
    }

    #[getter]
    fn nmo(&self) -> Option<usize> {
        self.inner.nmo
    }

    #[getter]
    fn nsteps(&self) -> usize {
        self.inner.nsteps()
    }

    #[getter]
    fn formula(&self) -> Option<String> {
        self.inner.formula()
    }

    #[getter]
    fn molecular_weight(&self) -> Option<f64> {
        self.inner.molecular_weight()
    }

    #[getter]
    fn atomnos(&self) -> Option<Vec<i32>> {
        self.inner.atomnos.clone()
    }

    #[getter]
    fn atomcoords(&self) -> Option<Vec<Vec<[f64; 3]>>> {
        self.inner.atomcoords.clone()
    }

    #[getter]
    fn grads(&self) -> Option<Vec<Vec<[f64; 3]>>> {
        self.inner.grads.clone()
    }

    #[getter]
    fn forces_ev_ang(&self) -> Option<Vec<Vec<[f64; 3]>>> {
        self.inner.forces_ev_ang()
    }

    #[getter]
    fn scfenergies(&self) -> Option<Vec<f64>> {
        self.inner.scfenergies.clone()
    }

    #[getter]
    fn mpenergies(&self) -> Option<Vec<Vec<f64>>> {
        self.inner.mpenergies.clone()
    }

    #[getter]
    fn ccenergies(&self) -> Option<Vec<f64>> {
        self.inner.ccenergies.clone()
    }

    #[getter]
    fn final_energy_ev(&self) -> Option<f64> {
        self.inner.final_energy_ev()
    }

    #[getter]
    fn final_energy_ha(&self) -> Option<f64> {
        self.inner.final_energy_ha()
    }

    #[getter]
    fn zpve(&self) -> Option<f64> {
        self.inner.zpve
    }

    #[getter]
    fn enthalpy(&self) -> Option<f64> {
        self.inner.enthalpy
    }

    #[getter]
    fn freeenergy(&self) -> Option<f64> {
        self.inner.freeenergy
    }

    #[getter]
    fn entropy(&self) -> Option<f64> {
        self.inner.entropy
    }

    #[getter]
    fn temperature(&self) -> Option<f64> {
        self.inner.temperature
    }

    #[getter]
    fn pressure(&self) -> Option<f64> {
        self.inner.pressure
    }

    #[getter]
    fn moenergies(&self) -> Option<Vec<Vec<f64>>> {
        self.inner.moenergies.clone()
    }

    #[getter]
    fn homos(&self) -> Option<Vec<i32>> {
        self.inner.homos.clone()
    }

    #[getter]
    fn homo_lumo_gap_ev(&self) -> Option<f64> {
        self.inner.homo_lumo_gap_ev()
    }

    #[getter]
    fn s2(&self) -> Option<f64> {
        self.inner.s2
    }

    #[getter]
    fn s2_after(&self) -> Option<f64> {
        self.inner.s2_after
    }

    #[getter]
    fn expected_s2(&self) -> Option<f64> {
        self.inner.expected_s2()
    }

    #[getter]
    fn s2_deviation(&self) -> Option<f64> {
        self.inner.s2_deviation()
    }

    #[getter]
    fn atomcharges(&self) -> BTreeMap<String, Vec<f64>> {
        self.inner.atomcharges.clone()
    }

    #[getter]
    fn dipole(&self) -> Option<[f64; 3]> {
        self.inner.dipole
    }

    #[getter]
    fn dipole_magnitude(&self) -> Option<f64> {
        self.inner.dipole_magnitude()
    }

    #[getter]
    fn polarizability(&self) -> Option<[[f64; 3]; 3]> {
        self.inner.polarizability
    }

    #[getter]
    fn isotropic_polarizability(&self) -> Option<f64> {
        self.inner.isotropic_polarizability()
    }

    #[getter]
    fn nmr_shielding(&self) -> Option<Vec<f64>> {
        self.inner.nmr_shielding.clone()
    }

    #[getter]
    fn vibfreqs(&self) -> Option<Vec<f64>> {
        self.inner.vibfreqs.clone()
    }

    #[getter]
    fn vibirs(&self) -> Option<Vec<f64>> {
        self.inner.vibirs.clone()
    }

    #[getter]
    fn vibramans(&self) -> Option<Vec<f64>> {
        self.inner.vibramans.clone()
    }

    #[getter]
    fn vibdisps(&self) -> Option<Vec<Vec<[f64; 3]>>> {
        self.inner.vibdisps.clone()
    }

    #[getter]
    fn num_imaginary_freqs(&self) -> Option<usize> {
        self.inner.num_imaginary_freqs()
    }

    #[getter]
    fn min_vibfreq(&self) -> Option<f64> {
        self.inner.min_vibfreq()
    }

    #[getter]
    fn etenergies(&self) -> Option<Vec<f64>> {
        self.inner.etenergies.clone()
    }

    #[getter]
    fn etoscs(&self) -> Option<Vec<f64>> {
        self.inner.etoscs.clone()
    }

    #[getter]
    fn etrotats(&self) -> Option<Vec<f64>> {
        self.inner.etrotats.clone()
    }

    #[getter]
    fn cell(&self) -> Option<[[f64; 3]; 3]> {
        self.inner.final_cell()
    }

    #[getter]
    fn cells(&self) -> Option<Vec<[[f64; 3]; 3]>> {
        self.inner.cells.clone()
    }

    #[getter]
    fn stress(&self) -> Option<Vec<[f64; 6]>> {
        self.inner.stress.clone()
    }

    #[getter]
    fn fermi_energy_ev(&self) -> Option<f64> {
        self.inner.fermi_energy_ev
    }

    #[getter]
    fn band_gap_ev(&self) -> Option<f64> {
        self.inner.band_gap_ev
    }

    #[getter]
    fn total_magnetization(&self) -> Option<f64> {
        self.inner.total_magnetization
    }

    #[getter]
    fn scf_cycles(&self) -> Option<Vec<usize>> {
        self.inner.scf_cycles.clone()
    }

    #[getter]
    fn geovalues(&self) -> Option<Vec<[f64; 4]>> {
        self.inner.geovalues.clone()
    }

    #[getter]
    fn warnings(&self) -> Vec<(Option<usize>, String)> {
        self.inner
            .warnings
            .iter()
            .map(|w| (w.line, w.message.clone()))
            .collect()
    }

    fn to_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let json_str = self.to_json()?;
        let json_mod = py.import("json")?;
        json_mod.call_method1("loads", (json_str,))
    }

    fn __repr__(&self) -> String {
        format!(
            "CalcData(package='{}', formula={:?}, nsteps={}, success={})",
            self.inner.package,
            self.inner.formula(),
            self.inner.nsteps(),
            self.inner.success
        )
    }
}

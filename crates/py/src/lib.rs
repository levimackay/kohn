mod cli;

use kohn_core::model::{CalcData, Package};
use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;

fn map_err(err: kohn_core::model::KohnError) -> PyErr {
    match err {
        kohn_core::model::KohnError::Io(e) => PyIOError::new_err(e.to_string()),
        other => PyValueError::new_err(other.to_string()),
    }
}

fn parse_opt_format(format: Option<&str>) -> PyResult<Option<Package>> {
    match format {
        Some(s) => s.parse::<Package>().map(Some).map_err(map_err),
        None => Ok(None),
    }
}

#[pyclass(name = "CalcData", frozen)]
#[derive(Clone)]
pub struct PyCalcData {
    inner: CalcData,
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
    fn formula(&self) -> Option<String> {
        self.inner.formula()
    }

    fn to_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn __repr__(&self) -> String {
        format!(
            "CalcData(package='{}', formula={:?}, success={})",
            self.inner.package,
            self.inner.formula(),
            self.inner.success
        )
    }
}

#[pyfunction]
#[pyo3(signature = (path, format = None))]
fn read(py: Python<'_>, path: &str, format: Option<&str>) -> PyResult<PyCalcData> {
    let pkg = parse_opt_format(format)?;
    let path_owned = path.to_owned();
    let calc = py
        .detach(move || kohn_core::parse_file(&path_owned, pkg))
        .map_err(map_err)?;
    Ok(PyCalcData { inner: calc })
}

#[pyfunction]
#[pyo3(signature = (text, format = None))]
fn read_str(py: Python<'_>, text: &str, format: Option<&str>) -> PyResult<PyCalcData> {
    let pkg = parse_opt_format(format)?;
    let owned = text.to_owned();
    let calc = py
        .detach(move || kohn_core::parse_str(&owned, pkg))
        .map_err(map_err)?;
    Ok(PyCalcData { inner: calc })
}

#[pyfunction]
#[pyo3(signature = (args = None))]
fn main_cli(py: Python<'_>, args: Option<Vec<String>>) -> PyResult<i32> {
    let argv = match args {
        Some(a) => a,
        None => {
            let sys = py.import("sys")?;
            sys.getattr("argv")?.extract::<Vec<String>>()?
        }
    };
    match py.detach(move || cli::run_from_args(argv)) {
        Ok(code) => Ok(code),
        Err(msg) => {
            eprintln!("kohn: {msg}");
            Ok(1)
        }
    }
}

#[pymodule]
fn _kohn(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<PyCalcData>()?;
    m.add_function(wrap_pyfunction!(read, m)?)?;
    m.add_function(wrap_pyfunction!(read_str, m)?)?;
    m.add_function(wrap_pyfunction!(main_cli, m)?)?;
    Ok(())
}

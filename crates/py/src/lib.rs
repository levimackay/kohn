mod arrow_py;
mod calc_data;
mod cli;

use std::path::PathBuf;

use arrow_py::PyBatchResult;
use calc_data::PyCalcData;
use kohn_core::batch::{parse_batch, parse_paths, BatchOptions};
use kohn_core::export::{export_batch, ExportFormat};
use kohn_core::model::Package;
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

#[pyfunction]
#[pyo3(signature = (path, format = None))]
fn read(py: Python<'_>, path: &str, format: Option<&str>) -> PyResult<PyCalcData> {
    let pkg = parse_opt_format(format)?;
    let path_owned = path.to_owned();
    let calc = py
        .detach(move || kohn_core::parse_file(&path_owned, pkg))
        .map_err(map_err)?;
    Ok(PyCalcData::from_core(calc))
}

#[pyfunction]
#[pyo3(signature = (text, format = None))]
fn read_str(py: Python<'_>, text: &str, format: Option<&str>) -> PyResult<PyCalcData> {
    let pkg = parse_opt_format(format)?;
    let owned = text.to_owned();
    let calc = py
        .detach(move || kohn_core::parse_str(&owned, pkg))
        .map_err(map_err)?;
    Ok(PyCalcData::from_core(calc))
}

#[pyfunction]
#[pyo3(signature = (path, recursive = false, patterns = None, jobs = None, format = None, trajectories = false))]
fn read_dir(
    py: Python<'_>,
    path: &str,
    recursive: bool,
    patterns: Option<Vec<String>>,
    jobs: Option<usize>,
    format: Option<&str>,
    trajectories: bool,
) -> PyResult<PyBatchResult> {
    let pkg = parse_opt_format(format)?;
    let input = PathBuf::from(path);
    let opts = BatchOptions {
        recursive,
        patterns: patterns.unwrap_or_default(),
        jobs,
        package: pkg,
    };
    let entries = py
        .detach(move || parse_batch(&[input], &opts))
        .map_err(map_err)?;
    Ok(PyBatchResult::new(entries, trajectories))
}

#[pyfunction]
#[pyo3(signature = (paths, jobs = None, format = None, trajectories = false))]
fn read_files(
    py: Python<'_>,
    paths: Vec<String>,
    jobs: Option<usize>,
    format: Option<&str>,
    trajectories: bool,
) -> PyResult<PyBatchResult> {
    let pkg = parse_opt_format(format)?;
    let pb: Vec<PathBuf> = paths.into_iter().map(PathBuf::from).collect();
    let entries = py
        .detach(move || parse_paths(&pb, pkg, jobs))
        .map_err(map_err)?;
    Ok(PyBatchResult::new(entries, trajectories))
}

#[pyfunction]
#[pyo3(signature = (path, output, format = None, recursive = false, patterns = None, jobs = None, trajectories = false))]
#[allow(clippy::too_many_arguments)]
fn export(
    py: Python<'_>,
    path: &str,
    output: &str,
    format: Option<&str>,
    recursive: bool,
    patterns: Option<Vec<String>>,
    jobs: Option<usize>,
    trajectories: bool,
) -> PyResult<(usize, usize, usize)> {
    let out_pb = PathBuf::from(output);
    let fmt = match format {
        Some(f) => f.parse::<ExportFormat>().map_err(map_err)?,
        None => ExportFormat::from_path(&out_pb).ok_or_else(|| {
            PyValueError::new_err(format!(
                "could not infer export format from '{output}'; pass format="
            ))
        })?,
    };
    let input = PathBuf::from(path);
    let opts = BatchOptions {
        recursive,
        patterns: patterns.unwrap_or_default(),
        jobs,
        package: None,
    };
    py.detach(move || {
        let entries = parse_batch(&[input], &opts)?;
        let parsed = entries.iter().filter(|e| e.data.is_some()).count();
        let errors = entries.len() - parsed;
        let written = export_batch(&entries, &out_pb, fmt, trajectories)?;
        Ok((written, parsed, errors))
    })
    .map_err(map_err)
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
    m.add_class::<PyBatchResult>()?;
    m.add_function(wrap_pyfunction!(read, m)?)?;
    m.add_function(wrap_pyfunction!(read_str, m)?)?;
    m.add_function(wrap_pyfunction!(read_dir, m)?)?;
    m.add_function(wrap_pyfunction!(read_files, m)?)?;
    m.add_function(wrap_pyfunction!(export, m)?)?;
    m.add_function(wrap_pyfunction!(main_cli, m)?)?;
    Ok(())
}

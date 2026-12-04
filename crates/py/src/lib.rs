mod arrow_py;
mod calc_data;

use std::path::PathBuf;

use arrow_py::PyBatchResult;
use calc_data::PyCalcData;
use kohn_core::batch::{parse_batch, parse_paths, BatchOptions};
use kohn_core::export::{export_streaming, ExportFormat, DEFAULT_STREAM_CHUNK_SIZE};
use kohn_core::model::Package;
use kohn_core::rmsd::calc_rmsd;
use kohn_core::spectrum::{broaden_from_calc, find_peaks, SpectrumKind};
use kohn_core::thermo::{boltzmann_ensemble, compute_thermo, ThermoOptions};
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

fn json_to_py<'py, T: serde::Serialize>(py: Python<'py>, val: &T) -> PyResult<Bound<'py, PyAny>> {
    let s = serde_json::to_string(val).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let json_mod = py.import("json")?;
    json_mod.call_method1("loads", (s,))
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
#[pyo3(signature = (path, format = None))]
fn read_all(py: Python<'_>, path: &str, format: Option<&str>) -> PyResult<Vec<PyCalcData>> {
    let pkg = parse_opt_format(format)?;
    let path_owned = path.to_owned();
    let jobs = py
        .detach(move || kohn_core::parse_all_file(&path_owned, pkg))
        .map_err(map_err)?;
    Ok(jobs.into_iter().map(PyCalcData::from_core).collect())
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
#[pyo3(signature = (path, output, format = None, recursive = false, patterns = None, jobs = None, trajectories = false, chunk_size = DEFAULT_STREAM_CHUNK_SIZE))]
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
    chunk_size: usize,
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
        let stats = export_streaming(&[input], &opts, &out_pb, fmt, trajectories, chunk_size)?;
        Ok((stats.rows, stats.parsed, stats.errors))
    })
    .map_err(map_err)
}

fn build_thermo_options(
    temperature: f64,
    pressure: f64,
    concentration: Option<f64>,
    qrrho_cutoff: f64,
    freq_scale: f64,
    symmetry: usize,
) -> ThermoOptions {
    ThermoOptions {
        temperature_k: temperature,
        pressure_atm: pressure,
        concentration_m: concentration,
        qrrho_cutoff_cm1: qrrho_cutoff,
        freq_scale,
        symmetry_number: symmetry,
        ..Default::default()
    }
}

#[pyfunction]
#[pyo3(signature = (calc, temperature = 298.15, pressure = 1.0, concentration = None, qrrho_cutoff = 100.0, freq_scale = 1.0, symmetry = 1))]
#[allow(clippy::too_many_arguments)]
fn thermo<'py>(
    py: Python<'py>,
    calc: &PyCalcData,
    temperature: f64,
    pressure: f64,
    concentration: Option<f64>,
    qrrho_cutoff: f64,
    freq_scale: f64,
    symmetry: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let opts = build_thermo_options(
        temperature,
        pressure,
        concentration,
        qrrho_cutoff,
        freq_scale,
        symmetry,
    );
    let res = compute_thermo(&calc.inner, &opts).map_err(map_err)?;
    json_to_py(py, &res)
}

#[pyfunction]
#[pyo3(signature = (calcs, temperature = 298.15, pressure = 1.0, concentration = None, qrrho_cutoff = 100.0, freq_scale = 1.0, symmetry = 1))]
#[allow(clippy::too_many_arguments)]
fn boltzmann<'py>(
    py: Python<'py>,
    calcs: Vec<PyRef<'py, PyCalcData>>,
    temperature: f64,
    pressure: f64,
    concentration: Option<f64>,
    qrrho_cutoff: f64,
    freq_scale: f64,
    symmetry: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let opts = build_thermo_options(
        temperature,
        pressure,
        concentration,
        qrrho_cutoff,
        freq_scale,
        symmetry,
    );
    let pairs: Vec<(String, &kohn_core::model::CalcData)> = calcs
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let label = c
                .inner
                .source_path
                .clone()
                .unwrap_or_else(|| format!("conformer_{i}"));
            (label, &c.inner)
        })
        .collect();
    let ens = boltzmann_ensemble(&pairs, &opts).map_err(map_err)?;
    json_to_py(py, &ens)
}

#[pyfunction]
fn rmsd<'py>(py: Python<'py>, a: &PyCalcData, b: &PyCalcData) -> PyResult<Bound<'py, PyAny>> {
    let res = calc_rmsd(&a.inner, &b.inner).map_err(map_err)?;
    json_to_py(py, &res)
}

#[pyfunction]
#[pyo3(signature = (calc, kind = "ir", fwhm = None, x_min = None, x_max = None, points = 400))]
fn spectrum<'py>(
    py: Python<'py>,
    calc: &PyCalcData,
    kind: &str,
    fwhm: Option<f64>,
    x_min: Option<f64>,
    x_max: Option<f64>,
    points: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let skind = match kind.trim().to_ascii_lowercase().as_str() {
        "ir" => SpectrumKind::Ir,
        "raman" => SpectrumKind::Raman,
        "uv" | "uv_vis" | "uv-vis" | "uvvis" => SpectrumKind::UvVis,
        other => {
            return Err(PyValueError::new_err(format!(
                "unsupported spectrum kind '{other}' (expected 'ir', 'raman', or 'uv')"
            )))
        }
    };
    let (def_min, def_max) = skind.default_range();
    let xmin = x_min.unwrap_or(def_min);
    let xmax = x_max.unwrap_or(def_max);
    let width = fwhm.unwrap_or_else(|| skind.default_fwhm());
    if points == 0 {
        return Err(PyValueError::new_err("points must be >= 1"));
    }
    if !width.is_finite() || width <= 0.0 {
        return Err(PyValueError::new_err("fwhm must be finite and > 0"));
    }
    if !xmin.is_finite() || !xmax.is_finite() || xmin >= xmax {
        return Err(PyValueError::new_err(
            "x_min and x_max must be finite with x_min < x_max",
        ));
    }

    let curve =
        broaden_from_calc(&calc.inner, skind, xmin, xmax, points, width).ok_or_else(|| {
            PyValueError::new_err(format!("no stick data available for {kind} spectrum"))
        })?;
    let peaks = find_peaks(&curve, 6);
    let payload = serde_json::json!({
        "kind": skind,
        "fwhm": width,
        "peaks": peaks,
        "points": curve,
    });
    json_to_py(py, &payload)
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
    match py.detach(move || kohn_cli::run_from_args(argv)) {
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
    m.add_function(wrap_pyfunction!(read_all, m)?)?;
    m.add_function(wrap_pyfunction!(read_str, m)?)?;
    m.add_function(wrap_pyfunction!(read_dir, m)?)?;
    m.add_function(wrap_pyfunction!(read_files, m)?)?;
    m.add_function(wrap_pyfunction!(export, m)?)?;
    m.add_function(wrap_pyfunction!(thermo, m)?)?;
    m.add_function(wrap_pyfunction!(boltzmann, m)?)?;
    m.add_function(wrap_pyfunction!(rmsd, m)?)?;
    m.add_function(wrap_pyfunction!(spectrum, m)?)?;
    m.add_function(wrap_pyfunction!(main_cli, m)?)?;
    Ok(())
}

use arrow_array::ffi_stream::FFI_ArrowArrayStream;
use arrow_array::{RecordBatch, RecordBatchIterator, RecordBatchReader};
use kohn_core::export::arrow::{build_summary_batch, build_trajectory_batch};
use kohn_core::model::BatchEntry;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyCapsule;

use crate::calc_data::PyCalcData;

/// Batch result returned by `kohn.read_dir` and `kohn.read_files`.
///
/// Implements the Arrow PyCapsule Interface (`__arrow_c_stream__`) for zero-copy
/// handoff to Polars (`pl.from_arrow(batch)`), PyArrow (`pa.table(batch)`), and DuckDB.
#[pyclass(name = "BatchResult", frozen)]
pub struct PyBatchResult {
    entries: Vec<BatchEntry>,
    trajectories: bool,
}

impl PyBatchResult {
    pub fn new(entries: Vec<BatchEntry>, trajectories: bool) -> Self {
        Self {
            entries,
            trajectories,
        }
    }

    fn build_record_batch(&self) -> PyResult<RecordBatch> {
        let res = if self.trajectories {
            build_trajectory_batch(&self.entries)
        } else {
            build_summary_batch(&self.entries)
        };
        res.map_err(|e| PyValueError::new_err(e.to_string()))
    }
}

#[pymethods]
impl PyBatchResult {
    fn __len__(&self) -> usize {
        self.entries.len()
    }

    /// Number of files successfully parsed (regardless of calculation convergence).
    #[getter]
    fn parsed_count(&self) -> usize {
        self.entries.iter().filter(|e| e.data.is_some()).count()
    }

    /// Number of files that failed to parse, paired with error messages in `.errors`.
    #[getter]
    fn error_count(&self) -> usize {
        self.entries.iter().filter(|e| e.error.is_some()).count()
    }

    /// Map of `path -> error message` for files that failed to parse.
    #[getter]
    fn errors(&self) -> Vec<(String, String)> {
        self.entries
            .iter()
            .filter_map(|e| e.error.as_ref().map(|err| (e.path.clone(), err.clone())))
            .collect()
    }

    /// Return all successfully parsed `CalcData` objects as a Python list.
    fn items(&self) -> Vec<PyCalcData> {
        self.entries
            .iter()
            .filter_map(|e| e.data.clone().map(PyCalcData::from_core))
            .collect()
    }

    /// Export batch zero-copy via the Arrow C Stream PyCapsule protocol.
    #[pyo3(signature = (requested_schema = None))]
    fn __arrow_c_stream__<'py>(
        &self,
        py: Python<'py>,
        requested_schema: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyCapsule>> {
        let _ = requested_schema;
        let batch = self.build_record_batch()?;
        let schema = batch.schema();
        let reader: Box<dyn RecordBatchReader + Send> =
            Box::new(RecordBatchIterator::new(vec![Ok(batch)], schema));
        let stream = FFI_ArrowArrayStream::new(reader);
        PyCapsule::new_with_value(py, stream, c"arrow_array_stream")
    }

    fn __repr__(&self) -> String {
        format!(
            "BatchResult(files={}, parsed={}, errors={}, trajectories={})",
            self.entries.len(),
            self.parsed_count(),
            self.error_count(),
            self.trajectories
        )
    }
}

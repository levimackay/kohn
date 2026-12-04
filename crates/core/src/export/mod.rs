//! Export engines for Parquet, Arrow, JSONL, CJSON, CSV, XYZ, and ASE extXYZ.

pub mod arrow;
pub mod csv;
pub mod json;
pub mod parquet;
pub mod xyz;

use std::fs::File;
use std::io::BufWriter;
use std::path::Path;
use std::str::FromStr;

use crate::model::{BatchEntry, KohnError, Result};

/// Supported batch export formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportFormat {
    Parquet,
    Jsonl,
    Csv,
    Xyz,
    ExtXyz,
    Cjson,
}

impl ExportFormat {
    /// Infer export format from file extension.
    pub fn from_path(path: &Path) -> Option<Self> {
        let ext = path.extension()?.to_str()?.to_ascii_lowercase();
        match ext.as_str() {
            "parquet" | "pq" => Some(Self::Parquet),
            "jsonl" | "ndjson" => Some(Self::Jsonl),
            "csv" => Some(Self::Csv),
            "xyz" => Some(Self::Xyz),
            "extxyz" => Some(Self::ExtXyz),
            "cjson" => Some(Self::Cjson),
            _ => None,
        }
    }
}

impl FromStr for ExportFormat {
    type Err = KohnError;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "parquet" | "pq" => Ok(Self::Parquet),
            "jsonl" | "ndjson" => Ok(Self::Jsonl),
            "csv" => Ok(Self::Csv),
            "xyz" => Ok(Self::Xyz),
            "extxyz" => Ok(Self::ExtXyz),
            "cjson" => Ok(Self::Cjson),
            other => Err(KohnError::Export(format!(
                "unsupported export format '{other}' (expected parquet, jsonl, csv, xyz, extxyz, or cjson)"
            ))),
        }
    }
}

/// Export batch entries to `output` in the given format. Returns rows/frames written.
pub fn export_batch(
    entries: &[BatchEntry],
    output: impl AsRef<Path>,
    format: ExportFormat,
    trajectories: bool,
) -> Result<usize> {
    let out_path = output.as_ref();
    match format {
        ExportFormat::Parquet => parquet::write_parquet(entries, out_path, trajectories),
        ExportFormat::Jsonl => {
            let w = BufWriter::new(File::create(out_path)?);
            json::write_jsonl(entries, w)
        }
        ExportFormat::Csv => {
            let w = BufWriter::new(File::create(out_path)?);
            csv::write_csv(entries, w)
        }
        ExportFormat::Xyz => {
            let w = BufWriter::new(File::create(out_path)?);
            xyz::write_xyz(entries, w, trajectories, false)
        }
        ExportFormat::ExtXyz => {
            let w = BufWriter::new(File::create(out_path)?);
            xyz::write_xyz(entries, w, trajectories, true)
        }
        ExportFormat::Cjson => {
            let first = entries
                .iter()
                .find_map(|e| e.data.as_ref())
                .ok_or_else(|| {
                    KohnError::Export("no parsed calculations to export as CJSON".into())
                })?;
            let w = BufWriter::new(File::create(out_path)?);
            json::write_cjson(first, w, true)?;
            Ok(1)
        }
    }
}

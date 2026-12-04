//! Export engines for Parquet, Arrow, JSONL, CJSON, CSV, XYZ, ASE extXYZ, and NumPy NPZ.

pub mod arrow;
pub mod csv;
pub mod json;
pub mod npz;
pub mod parquet;
pub mod xyz;

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::str::FromStr;

use crate::batch::{discover_files, parse_paths, BatchOptions};
use crate::export::parquet::{write_parquet_streaming, StreamingStats};
use crate::model::{BatchEntry, KohnError, Result};

/// Default chunk size (files per batch) for constant-memory streaming export.
pub const DEFAULT_STREAM_CHUNK_SIZE: usize = 256;

/// Supported batch export formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportFormat {
    Parquet,
    Jsonl,
    Csv,
    Xyz,
    ExtXyz,
    Cjson,
    Npz,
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
            "npz" => Some(Self::Npz),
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
            "npz" => Ok(Self::Npz),
            other => Err(KohnError::Export(format!(
                "unsupported export format '{other}' (expected parquet, jsonl, csv, xyz, extxyz, cjson, or npz)"
            ))),
        }
    }
}

/// Export already-parsed batch entries to `output` in the given format. Returns rows/frames written.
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
            let mut w = BufWriter::new(File::create(out_path)?);
            let n = json::write_jsonl(entries, &mut w)?;
            w.flush()?;
            Ok(n)
        }
        ExportFormat::Csv => {
            let mut w = BufWriter::new(File::create(out_path)?);
            let n = csv::write_csv(entries, &mut w)?;
            w.flush()?;
            Ok(n)
        }
        ExportFormat::Xyz => {
            let mut w = BufWriter::new(File::create(out_path)?);
            let n = xyz::write_xyz(entries, &mut w, trajectories, false)?;
            w.flush()?;
            Ok(n)
        }
        ExportFormat::ExtXyz => {
            let mut w = BufWriter::new(File::create(out_path)?);
            let n = xyz::write_xyz(entries, &mut w, trajectories, true)?;
            w.flush()?;
            Ok(n)
        }
        ExportFormat::Cjson => {
            let first = entries
                .iter()
                .find_map(|e| e.data.as_ref())
                .ok_or_else(|| {
                    KohnError::Export("no parsed calculations to export as CJSON".into())
                })?;
            let mut w = BufWriter::new(File::create(out_path)?);
            json::write_cjson(first, &mut w, true)?;
            w.flush()?;
            Ok(1)
        }
        ExportFormat::Npz => npz::write_npz(entries, out_path, trajectories),
    }
}

/// Discover, parse in parallel chunks, and stream directly to `output` with bounded memory.
pub fn export_streaming(
    inputs: &[PathBuf],
    opts: &BatchOptions,
    output: impl AsRef<Path>,
    format: ExportFormat,
    trajectories: bool,
    chunk_size: usize,
) -> Result<StreamingStats> {
    let paths = discover_files(inputs, opts)?;
    let out_path = output.as_ref();
    let chunk_size = chunk_size.max(1);

    match format {
        ExportFormat::Parquet => write_parquet_streaming(
            &paths,
            out_path,
            trajectories,
            opts.package,
            opts.jobs,
            chunk_size,
        ),
        ExportFormat::Jsonl | ExportFormat::Csv | ExportFormat::Xyz | ExportFormat::ExtXyz => {
            let mut w = BufWriter::with_capacity(256 * 1024, File::create(out_path)?);
            if format == ExportFormat::Csv {
                csv::write_csv_header(&mut w)?;
            }
            let mut stats = StreamingStats {
                total_files: paths.len(),
                ..Default::default()
            };
            let pool = match opts.jobs {
                Some(n) if n > 0 => Some(
                    rayon::ThreadPoolBuilder::new()
                        .num_threads(n)
                        .build()
                        .map_err(|e| {
                            KohnError::Export(format!("failed to build thread pool: {e}"))
                        })?,
                ),
                _ => None,
            };
            for chunk in paths.chunks(chunk_size) {
                let entries = match &pool {
                    Some(p) => p.install(|| parse_paths(chunk, opts.package, None))?,
                    None => parse_paths(chunk, opts.package, None)?,
                };
                let parsed = entries.iter().filter(|e| e.data.is_some()).count();
                stats.parsed += parsed;
                stats.errors += entries.len() - parsed;
                let written = match format {
                    ExportFormat::Jsonl => json::write_jsonl(&entries, &mut w)?,
                    ExportFormat::Csv => csv::write_csv_rows(&entries, &mut w)?,
                    ExportFormat::Xyz => xyz::write_xyz(&entries, &mut w, trajectories, false)?,
                    ExportFormat::ExtXyz => xyz::write_xyz(&entries, &mut w, trajectories, true)?,
                    _ => unreachable!(),
                };
                stats.rows += written;
            }
            w.flush()?;
            Ok(stats)
        }
        ExportFormat::Cjson | ExportFormat::Npz => {
            let entries = parse_paths(&paths, opts.package, opts.jobs)?;
            let parsed = entries.iter().filter(|e| e.data.is_some()).count();
            let errors = entries.len() - parsed;
            let rows = export_batch(&entries, out_path, format, trajectories)?;
            Ok(StreamingStats {
                rows,
                parsed,
                errors,
                total_files: paths.len(),
            })
        }
    }
}

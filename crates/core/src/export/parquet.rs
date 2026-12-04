//! Zstd-compressed Apache Parquet writer (both in-memory and constant-memory streaming).

use std::fs::File;
use std::path::{Path, PathBuf};

use parquet::arrow::ArrowWriter;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterProperties;

use crate::batch::parse_paths;
use crate::export::arrow::{
    build_summary_batch, build_trajectory_batch, summary_schema, trajectory_schema,
};
use crate::model::{BatchEntry, KohnError, Package, Result};

/// Summary counts returned by streaming export operations.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StreamingStats {
    pub rows: usize,
    pub parsed: usize,
    pub errors: usize,
    pub total_files: usize,
}

/// Write parsed batch entries directly to a Zstd-compressed Parquet file.
/// Returns the number of rows written.
pub fn write_parquet(
    entries: &[BatchEntry],
    output: impl AsRef<Path>,
    trajectories: bool,
) -> Result<usize> {
    let batch = if trajectories {
        build_trajectory_batch(entries)?
    } else {
        build_summary_batch(entries)?
    };
    let rows = batch.num_rows();

    let file = File::create(output.as_ref())?;
    let props = WriterProperties::builder()
        .set_compression(Compression::ZSTD(ZstdLevel::default()))
        .build();
    let mut writer = ArrowWriter::try_new(file, batch.schema(), Some(props))
        .map_err(|e| KohnError::Export(e.to_string()))?;
    writer
        .write(&batch)
        .map_err(|e| KohnError::Export(e.to_string()))?;
    writer
        .close()
        .map_err(|e| KohnError::Export(e.to_string()))?;
    Ok(rows)
}

/// Parse `paths` in parallel chunks and stream each chunk directly into a Parquet row group.
/// Keeps peak memory bounded even when exporting hundreds of thousands of logs.
pub fn write_parquet_streaming(
    paths: &[PathBuf],
    output: impl AsRef<Path>,
    trajectories: bool,
    package: Option<Package>,
    jobs: Option<usize>,
    chunk_size: usize,
) -> Result<StreamingStats> {
    let chunk_size = chunk_size.max(1);
    let schema = if trajectories {
        trajectory_schema()
    } else {
        summary_schema()
    };

    let file = File::create(output.as_ref())?;
    let props = WriterProperties::builder()
        .set_compression(Compression::ZSTD(ZstdLevel::default()))
        .build();
    let mut writer = ArrowWriter::try_new(file, schema, Some(props))
        .map_err(|e| KohnError::Export(e.to_string()))?;

    let mut stats = StreamingStats {
        total_files: paths.len(),
        ..Default::default()
    };

    // Build custom Rayon pool once across all chunks (avoiding per-chunk thread churn).
    let pool = match jobs {
        Some(n) if n > 0 => Some(
            rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .map_err(|e| KohnError::Export(format!("failed to build thread pool: {e}")))?,
        ),
        _ => None,
    };

    for chunk in paths.chunks(chunk_size) {
        let entries = match &pool {
            Some(p) => p.install(|| parse_paths(chunk, package, None))?,
            None => parse_paths(chunk, package, None)?,
        };
        let parsed = entries.iter().filter(|e| e.data.is_some()).count();
        stats.parsed += parsed;
        stats.errors += entries.len() - parsed;

        let batch = if trajectories {
            build_trajectory_batch(&entries)?
        } else {
            build_summary_batch(&entries)?
        };
        let rows = batch.num_rows();
        if rows > 0 {
            writer
                .write(&batch)
                .map_err(|e| KohnError::Export(e.to_string()))?;
            writer
                .flush()
                .map_err(|e| KohnError::Export(e.to_string()))?;
            stats.rows += rows;
        }
        // `entries` and `batch` drop here before the next chunk begins.
    }

    writer
        .close()
        .map_err(|e| KohnError::Export(e.to_string()))?;
    Ok(stats)
}

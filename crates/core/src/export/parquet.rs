//! Zstd-compressed Apache Parquet writer for batch calculation results.

use std::fs::File;
use std::path::Path;

use parquet::arrow::ArrowWriter;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterProperties;

use crate::export::arrow::{build_summary_batch, build_trajectory_batch};
use crate::model::{BatchEntry, KohnError, Result};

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

//! Core streaming & whole-buffer SIMD parser and dataset export library for quantum chemistry logs.

pub mod batch;
pub mod constants;
pub mod detect;
pub mod elements;
pub mod export;
pub mod io;
pub mod kabsch;
pub mod model;
pub mod parsers;
pub mod rmsd;
pub mod scan;
pub mod spectrum;
pub mod thermo;

use std::io::{BufReader, Cursor, Read};
use std::path::Path;

use detect::{detect_from_prefix, sniff_reader};
use io::{decompress_if_needed, read_decompressed_bytes};
use model::{CalcData, KohnError, Package, Result};
use parsers::{parse_bytes_with_package, parse_with_package, split_multi_job};

/// Parse a quantum chemistry or solid-state log file on disk (transparently decompresses `.gz`/`.zst`),
/// auto-detecting format unless `package` is explicitly given.
pub fn parse_file(path: impl AsRef<Path>, package: Option<Package>) -> Result<CalcData> {
    let path_ref = path.as_ref();
    let bytes = read_decompressed_bytes(path_ref)?;
    let mut data = parse_bytes(&bytes, package)?;
    data.source_path = Some(path_ref.to_string_lossy().into_owned());
    Ok(data)
}

/// Parse all sub-jobs inside a compound multi-job log (e.g. Gaussian `--Link1--`, ORCA `$new_job`,
/// Q-Chem multi-job) into separate `CalcData` records. Single-job files return a 1-element `Vec`.
pub fn parse_all_file(path: impl AsRef<Path>, package: Option<Package>) -> Result<Vec<CalcData>> {
    let path_ref = path.as_ref();
    let bytes = read_decompressed_bytes(path_ref)?;
    let mut jobs = parse_all_bytes(&bytes, package)?;
    let src = path_ref.to_string_lossy().into_owned();
    for job in &mut jobs {
        job.source_path = Some(src.clone());
    }
    Ok(jobs)
}

/// Parse a log directly from an in-memory byte slice (auto-decompresses gzip/zstd if present).
pub fn parse_bytes(bytes: &[u8], package: Option<Package>) -> Result<CalcData> {
    let owned;
    let slice: &[u8] = if io::detect_compression(bytes) != io::Compression::None {
        owned = decompress_if_needed(bytes.to_vec())?;
        &owned
    } else {
        bytes
    };

    let pkg = match package {
        Some(p) => p,
        None => {
            let head = &slice[..slice.len().min(16 * 1024)];
            detect_from_prefix(head).ok_or_else(|| {
                KohnError::UnknownFormat(
                    "no Gaussian, ORCA, Q-Chem, Psi4, xTB, FChk, or VASP header found in initial 16 KB (pass explicit format to override)"
                        .to_string(),
                )
            })?
        }
    };

    parse_bytes_with_package(pkg, slice)
}

/// Parse all sub-jobs from an in-memory byte slice.
pub fn parse_all_bytes(bytes: &[u8], package: Option<Package>) -> Result<Vec<CalcData>> {
    let owned;
    let slice: &[u8] = if io::detect_compression(bytes) != io::Compression::None {
        owned = decompress_if_needed(bytes.to_vec())?;
        &owned
    } else {
        bytes
    };

    let pkg = match package {
        Some(p) => p,
        None => {
            let head = &slice[..slice.len().min(16 * 1024)];
            detect_from_prefix(head).ok_or_else(|| {
                KohnError::UnknownFormat(
                    "no supported quantum chemistry header found in initial 16 KB".to_string(),
                )
            })?
        }
    };

    let slices = split_multi_job(pkg, slice);
    let mut out = Vec::with_capacity(slices.len());
    for sub in slices {
        out.push(parse_bytes_with_package(pkg, sub)?);
    }
    Ok(out)
}

/// Parse from any `Read` stream, auto-detecting format unless `package` is explicitly supplied.
pub fn parse_reader<R: Read>(reader: R, package: Option<Package>) -> Result<CalcData> {
    match package {
        Some(pkg) => parse_with_package(pkg, BufReader::with_capacity(64 * 1024, reader)),
        None => {
            let (pkg, buffered) = sniff_reader(reader)?;
            parse_with_package(pkg, buffered)
        }
    }
}

/// Parse a log directly from an in-memory string slice.
pub fn parse_str(text: &str, package: Option<Package>) -> Result<CalcData> {
    parse_bytes(text.as_bytes(), package)
}

/// Parse directly from a `Cursor` (kept for backward compatibility).
pub fn parse_cursor(bytes: &[u8], package: Option<Package>) -> Result<CalcData> {
    parse_reader(Cursor::new(bytes), package)
}

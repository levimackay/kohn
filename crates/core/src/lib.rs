//! Core streaming parser and dataset export library for Gaussian and ORCA logs.

pub mod batch;
pub mod constants;
pub mod detect;
pub mod elements;
pub mod export;
pub mod kabsch;
pub mod model;
pub mod parsers;
pub mod scan;

use std::fs::File;
use std::io::{BufReader, Cursor, Read};
use std::path::Path;

use detect::sniff_reader;
use model::{CalcData, Package, Result};
use parsers::parse_with_package;

/// Parse a quantum chemistry log file on disk, auto-detecting format unless `package` is given.
pub fn parse_file(path: impl AsRef<Path>, package: Option<Package>) -> Result<CalcData> {
    let path_ref = path.as_ref();
    let file = File::open(path_ref)?;
    let mut data = parse_reader(file, package)?;
    data.source_path = Some(path_ref.to_string_lossy().into_owned());
    Ok(data)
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
    parse_reader(Cursor::new(text.as_bytes()), package)
}

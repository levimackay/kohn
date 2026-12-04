//! Pluggable quantum chemistry log parsers.

pub mod gaussian;
pub mod orca;

use std::io::BufRead;

use crate::model::{CalcData, Package, Result};

/// Trait implemented by each quantum chemistry log parser backend.
pub trait LogParser {
    fn package(&self) -> Package;
    fn parse<R: BufRead>(&self, reader: R) -> Result<CalcData>;
}

/// Dispatch parsing to the backend corresponding to `package`.
pub fn parse_with_package<R: BufRead>(package: Package, reader: R) -> Result<CalcData> {
    match package {
        Package::Gaussian => gaussian::GaussianParser.parse(reader),
        Package::Orca => orca::OrcaParser.parse(reader),
    }
}

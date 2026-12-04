//! Streaming parser for Gaussian 09 / 16 output log files.

use std::io::BufRead;

use crate::model::{CalcData, Package, Result};
use crate::parsers::LogParser;

pub struct GaussianParser;

impl LogParser for GaussianParser {
    fn package(&self) -> Package {
        Package::Gaussian
    }

    fn parse<R: BufRead>(&self, _reader: R) -> Result<CalcData> {
        Ok(CalcData::new(Package::Gaussian))
    }
}

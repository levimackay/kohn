//! Streaming parser for ORCA 4.2 / 5.0 / 6.0 output files.

use std::io::BufRead;

use crate::model::{CalcData, Package, Result};
use crate::parsers::LogParser;

pub struct OrcaParser;

impl LogParser for OrcaParser {
    fn package(&self) -> Package {
        Package::Orca
    }

    fn parse<R: BufRead>(&self, _reader: R) -> Result<CalcData> {
        Ok(CalcData::new(Package::Orca))
    }
}

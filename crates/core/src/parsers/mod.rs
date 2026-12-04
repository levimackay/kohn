//! Pluggable quantum chemistry & solid-state log parsers.

pub mod fchk;
pub mod gaussian;
pub mod orca;
pub mod psi4;
pub mod qchem;
pub mod vasp;
pub mod xtb;

use std::io::{BufRead, Cursor};

use crate::model::{CalcData, Package, Result};
use crate::scan::find_bytes;

/// Trait implemented by each quantum chemistry log parser backend.
pub trait LogParser {
    fn package(&self) -> Package;
    fn parse<R: BufRead>(&self, reader: R) -> Result<CalcData>;

    /// Fast whole-buffer parsing entry point. High-throughput parsers override this to run
    /// whole-buffer SIMD `AhoCorasick` directly over `&[u8]` without line-by-line reads.
    fn parse_bytes(&self, bytes: &[u8]) -> Result<CalcData> {
        self.parse(Cursor::new(bytes))
    }
}

/// Dispatch streaming parsing to the backend corresponding to `package`.
pub fn parse_with_package<R: BufRead>(package: Package, reader: R) -> Result<CalcData> {
    match package {
        Package::Gaussian => gaussian::GaussianParser.parse(reader),
        Package::Orca => orca::OrcaParser.parse(reader),
        Package::QChem => qchem::QChemParser.parse(reader),
        Package::Psi4 => psi4::Psi4Parser.parse(reader),
        Package::Xtb => xtb::XtbParser.parse(reader),
        Package::Fchk => fchk::FchkParser.parse(reader),
        Package::Vasp => vasp::VaspParser.parse(reader),
    }
}

/// Dispatch whole-buffer parsing to the backend corresponding to `package`.
pub fn parse_bytes_with_package(package: Package, bytes: &[u8]) -> Result<CalcData> {
    match package {
        Package::Gaussian => gaussian::GaussianParser.parse_bytes(bytes),
        Package::Orca => orca::OrcaParser.parse_bytes(bytes),
        Package::QChem => qchem::QChemParser.parse_bytes(bytes),
        Package::Psi4 => psi4::Psi4Parser.parse_bytes(bytes),
        Package::Xtb => xtb::XtbParser.parse_bytes(bytes),
        Package::Fchk => fchk::FchkParser.parse_bytes(bytes),
        Package::Vasp => vasp::VaspParser.parse_bytes(bytes),
    }
}

fn find_marker_line_starts(bytes: &[u8], marker: &[u8]) -> Vec<usize> {
    let mut starts = Vec::new();
    let mut offset = 0usize;
    while offset < bytes.len() {
        let Some(rel) = find_bytes(&bytes[offset..], marker) else {
            break;
        };
        let pos = offset + rel;
        let line_start = memchr::memrchr(b'\n', &bytes[..pos])
            .map(|n| n + 1)
            .unwrap_or(0);
        starts.push(line_start);
        offset = pos + marker.len();
    }
    starts.dedup();
    starts
}

/// Split compound multi-job files (Gaussian `--Link1--` / repeated `Entering Link 1`,
/// ORCA `$new_job` / repeated `COMPOUND JOB`, or Q-Chem `Running Job N of M`) into sub-slices.
pub fn split_multi_job(package: Package, bytes: &[u8]) -> Vec<&[u8]> {
    let primary_marker: Option<&[u8]> = match package {
        Package::Gaussian => Some(b"Initial command:"),
        Package::Orca => Some(b"COMPOUND JOB"),
        Package::QChem => Some(b"Running Job "),
        _ => None,
    };

    let Some(marker) = primary_marker else {
        return vec![bytes];
    };

    let mut starts = find_marker_line_starts(bytes, marker);

    if starts.len() <= 1 {
        if package == Package::Gaussian {
            let l1_starts = find_marker_line_starts(bytes, b"Entering Link 1");
            if l1_starts.len() > 1 {
                starts = l1_starts;
            } else if l1_starts.len() == 1
                && l1_starts[0] > 0
                && crate::scan::contains_bytes(&bytes[..l1_starts[0]], b"Normal termination")
            {
                starts = vec![0, l1_starts[0]];
            } else {
                return vec![bytes];
            }
        } else if package == Package::Orca {
            let exec_starts = find_marker_line_starts(bytes, b"NOW STARTING JOB");
            if exec_starts.len() > 1 {
                starts = exec_starts;
            } else if exec_starts.len() == 1
                && exec_starts[0] > 0
                && crate::scan::contains_bytes(
                    &bytes[..exec_starts[0]],
                    b"FINAL SINGLE POINT ENERGY",
                )
            {
                starts = vec![0, exec_starts[0]];
            } else {
                return vec![bytes];
            }
        } else {
            return vec![bytes];
        }
    }

    let mut slices = Vec::with_capacity(starts.len());
    for i in 0..starts.len() {
        let s = if i == 0 { 0 } else { starts[i] };
        let e = if i + 1 < starts.len() {
            starts[i + 1]
        } else {
            bytes.len()
        };
        if e > s {
            slices.push(&bytes[s..e]);
        }
    }
    if slices.is_empty() {
        vec![bytes]
    } else {
        slices
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_orca_and_qchem_multi_job_streams() {
        let orca_multi = b"* O   R   C   A *\nFINAL SINGLE POINT ENERGY -76.0\nNOW STARTING JOB 2\nFINAL SINGLE POINT ENERGY -76.5\n";
        let jobs = split_multi_job(Package::Orca, orca_multi);
        assert_eq!(jobs.len(), 2);

        let qchem_multi = b"Welcome to Q-Chem\nRunning Job 1 of 2\nTotal energy in the final basis set = -76.0\nRunning Job 2 of 2\nTotal energy in the final basis set = -76.5\n";
        let qjobs = split_multi_job(Package::QChem, qchem_multi);
        assert_eq!(qjobs.len(), 2);
    }
}

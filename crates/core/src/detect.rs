//! Fast header sniffing to auto-detect Gaussian vs ORCA log files.

use std::io::{self, BufReader, Cursor, Read};

use crate::model::{KohnError, Package, Result};
use crate::scan::contains_bytes;

const SNIFF_BYTES: usize = 16 * 1024;

/// Detect package from the initial bytes of a log file.
pub fn detect_from_prefix(prefix: &[u8]) -> Option<Package> {
    if contains_bytes(prefix, b"Entering Gaussian System")
        || contains_bytes(prefix, b"Gaussian, Inc.")
        || contains_bytes(prefix, b"Gaussian 16:")
        || contains_bytes(prefix, b"Gaussian 09:")
        || contains_bytes(prefix, b"Gaussian 03:")
    {
        return Some(Package::Gaussian);
    }

    if contains_bytes(prefix, b"* O   R   C   A *")
        || contains_bytes(
            prefix,
            b"An Ab Initio, DFT and Semiempirical electronic structure package",
        )
        || (contains_bytes(prefix, b"Max-Planck-Institut") && contains_bytes(prefix, b"ORCA"))
    {
        return Some(Package::Orca);
    }

    None
}

pub type SniffedReader<R> = BufReader<io::Chain<Cursor<Vec<u8>>, R>>;

/// Sniff the package from any `Read` stream and return the detected `Package`
/// along with a buffered reader that replays the sniffed bytes seamlessly.
pub fn sniff_reader<R: Read>(mut reader: R) -> Result<(Package, SniffedReader<R>)> {
    let mut prefix = vec![0u8; SNIFF_BYTES];
    let mut total = 0usize;

    while total < SNIFF_BYTES {
        let n = reader.read(&mut prefix[total..])?;
        if n == 0 {
            break;
        }
        total += n;
    }
    prefix.truncate(total);

    let pkg = detect_from_prefix(&prefix).ok_or_else(|| {
        KohnError::UnknownFormat(
            "no Gaussian or ORCA header found in initial 16 KB (pass explicit format to override)"
                .to_string(),
        )
    })?;

    let chained = Cursor::new(prefix).chain(reader);
    Ok((pkg, BufReader::with_capacity(64 * 1024, chained)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_gaussian_and_orca_headers() {
        assert_eq!(
            detect_from_prefix(b" Entering Gaussian System, Link 0=g16\n"),
            Some(Package::Gaussian)
        );
        assert_eq!(
            detect_from_prefix(b"                 * O   R   C   A *\nProgram Version 6.0.1\n"),
            Some(Package::Orca)
        );
        assert_eq!(detect_from_prefix(b"hello world\n"), None);
    }

    #[test]
    fn sniff_reader_replays_full_stream() {
        let raw = b" Entering Gaussian System, Link 0=g16\nSCF Done: E(RHF) = -76.0\n";
        let (pkg, mut reader) = sniff_reader(&raw[..]).unwrap();
        assert_eq!(pkg, Package::Gaussian);
        let mut out = Vec::new();
        reader.read_to_end(&mut out).unwrap();
        assert_eq!(out, raw);
    }
}

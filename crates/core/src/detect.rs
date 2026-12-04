//! Fast header sniffing to auto-detect Gaussian, ORCA, Q-Chem, Psi4, xTB, FChk, and VASP logs.

use std::io::{self, BufReader, Cursor, Read};

use crate::model::{KohnError, Package, Result};
use crate::scan::contains_bytes;

const SNIFF_BYTES: usize = 16 * 1024;

/// Detect package from the initial bytes of a log file.
pub fn detect_from_prefix(prefix: &[u8]) -> Option<Package> {
    // 1. Gaussian formatted checkpoint (.fchk / .fch) — check before Gaussian text logs
    // because FChk Route cards sometimes mention Gaussian keywords.
    if contains_bytes(prefix, b"Number of atoms")
        && contains_bytes(prefix, b"Number of electrons")
        && (contains_bytes(prefix, b"Atomic numbers")
            || contains_bytes(prefix, b"Multiplicity")
            || contains_bytes(prefix, b"Current cartesian coordinates"))
        && contains_bytes(prefix, b"   I   ")
    {
        return Some(Package::Fchk);
    }

    // 2. Gaussian (03 / 09 / 16)
    if contains_bytes(prefix, b"Entering Gaussian System")
        || contains_bytes(prefix, b"Gaussian, Inc.")
        || contains_bytes(prefix, b"Gaussian 16:")
        || contains_bytes(prefix, b"Gaussian 09:")
        || contains_bytes(prefix, b"Gaussian 03:")
    {
        return Some(Package::Gaussian);
    }

    // 3. ORCA (3.x / 4.x / 5.x / 6.x)
    if contains_bytes(prefix, b"* O   R   C   A *")
        || contains_bytes(
            prefix,
            b"An Ab Initio, DFT and Semiempirical electronic structure package",
        )
        || (contains_bytes(prefix, b"Max-Planck-Institut") && contains_bytes(prefix, b"ORCA"))
    {
        return Some(Package::Orca);
    }

    // 4. Q-Chem (4.x / 5.x / 6.x)
    if contains_bytes(prefix, b"Welcome to Q-Chem") || contains_bytes(prefix, b"Q-Chem, Inc.") {
        return Some(Package::QChem);
    }

    // 5. Psi4
    if contains_bytes(
        prefix,
        b"Psi4: An Open-Source Ab Initio Electronic Structure Package",
    ) || contains_bytes(
        prefix,
        b"PSI4: An Open-Source Ab Initio Electronic Structure Package",
    ) || contains_bytes(prefix, b"Psi4 started on:")
    {
        return Some(Package::Psi4);
    }

    // 6. xTB (GFN-xTB / CREST)
    if contains_bytes(
        prefix,
        b"|                           x T B                           |",
    ) || contains_bytes(prefix, b"* xtb version")
        || (contains_bytes(prefix, b"x T B") && contains_bytes(prefix, b"S. Grimme"))
    {
        return Some(Package::Xtb);
    }

    // 7. VASP (OUTCAR or vasprun.xml)
    if (contains_bytes(prefix, b"<modeling")
        && (contains_bytes(prefix, b">vasp<")
            || contains_bytes(prefix, b"\"program\"")
            || contains_bytes(prefix, b"<incar>")))
        || contains_bytes(prefix, b"vasp.6.")
        || contains_bytes(prefix, b"vasp.5.")
        || contains_bytes(prefix, b"vasp.4.")
        || (contains_bytes(prefix, b"POTCAR:") && contains_bytes(prefix, b"INCAR:"))
        || (contains_bytes(prefix, b"FREE ENERGIE OF THE ION-ELECTRON SYSTEM")
            && contains_bytes(prefix, b"POSITION"))
    {
        return Some(Package::Vasp);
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
            "no Gaussian, ORCA, Q-Chem, Psi4, xTB, FChk, or VASP header found in initial 16 KB (pass explicit format to override)"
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
    fn detects_all_seven_supported_headers() {
        assert_eq!(
            detect_from_prefix(b" Entering Gaussian System, Link 0=g16\n"),
            Some(Package::Gaussian)
        );
        assert_eq!(
            detect_from_prefix(b"                 * O   R   C   A *\nProgram Version 6.0.1\n"),
            Some(Package::Orca)
        );
        assert_eq!(
            detect_from_prefix(b"                  Welcome to Q-Chem\n Q-Chem 5.4\n"),
            Some(Package::QChem)
        );
        assert_eq!(
            detect_from_prefix(
                b"          Psi4: An Open-Source Ab Initio Electronic Structure Package\n"
            ),
            Some(Package::Psi4)
        );
        assert_eq!(
            detect_from_prefix(b"   * xtb version 6.7.1pre\n"),
            Some(Package::Xtb)
        );
        assert_eq!(
            detect_from_prefix(
                b"water\nSP RB3LYP\nNumber of atoms                            I                3\nMultiplicity                               I                1\nNumber of electrons                        I               10\n"
            ),
            Some(Package::Fchk)
        );
        assert_eq!(
            detect_from_prefix(b" vasp.6.4.2 20Jul23 (build ...)\n INCAR:\n"),
            Some(Package::Vasp)
        );
        assert_eq!(
            detect_from_prefix(
                b"<?xml version=\"1.0\"?>\n<modeling>\n <generator><i name=\"program\" type=\"string\">vasp</i></generator>\n"
            ),
            Some(Package::Vasp)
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

use kohn_core::model::{KohnError, Package};
use kohn_core::{parse_reader, parse_str};

#[test]
fn rejects_empty_or_unrecognized_input_cleanly() {
    assert!(matches!(
        parse_str("", None),
        Err(KohnError::UnknownFormat(_))
    ));
    assert!(matches!(
        parse_str("just some plain text\nnot a qc log\n", None),
        Err(KohnError::UnknownFormat(_))
    ));
}

#[test]
fn never_panics_on_binary_garbage_with_explicit_package() {
    let garbage: Vec<u8> = (0u8..=255).cycle().take(8192).collect();
    let g = parse_reader(&garbage[..], Some(Package::Gaussian)).unwrap();
    assert!(!g.success);
    let o = parse_reader(&garbage[..], Some(Package::Orca)).unwrap();
    assert!(!o.success);
}

#[test]
fn never_panics_on_truncated_gaussian_tables() {
    let truncated = "\
 Entering Gaussian System, Link 0=g16
 Charge = 0 Multiplicity = 1
                         Standard orientation:
 ---------------------------------------------------------------------
 Center     Atomic      Atomic             Coordinates (Angstroms)
 Number     Number       Type             X           Y           Z
 ---------------------------------------------------------------------
      1          8           0        0.000000    0.000000";
    let calc = parse_str(truncated, None).unwrap();
    assert_eq!(calc.package, Package::Gaussian);
    assert!(!calc.success);
}

#[test]
fn never_panics_on_truncated_orca_tables() {
    let truncated = "\
                 * O   R   C   A *
---------------------------------
CARTESIAN COORDINATES (ANGSTROEM)
---------------------------------
  O      0.000000    0.000000    0.117300
ORBITAL ENERGIES
----------------
  NO   OCC          E(Eh)            E(eV)
   0   2.0000     -19.12";
    let calc = parse_str(truncated, None).unwrap();
    assert_eq!(calc.package, Package::Orca);
    assert!(!calc.success);
    assert_eq!(calc.natom, Some(1));
}

#[test]
fn handles_non_utf8_bytes_in_header_and_comments() {
    let mut raw = Vec::new();
    raw.extend_from_slice(b" Entering Gaussian System, Link 0=g16\n");
    raw.extend_from_slice(b" Comment with bad utf8: \xff\xfe\x80\n");
    raw.extend_from_slice(b" SCF Done:  E(RHF) = -75.000000 A.U. after 5 cycles\n");
    raw.extend_from_slice(b" Normal termination of Gaussian 16.\n");

    let calc = parse_reader(&raw[..], None).unwrap();
    assert!(calc.success);
    assert_eq!(calc.scfenergies.as_ref().unwrap().len(), 1);
}

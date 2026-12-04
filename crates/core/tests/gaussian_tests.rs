use std::path::Path;

use kohn_core::constants::{ev_to_wavenumber, hartree_to_ev};
use kohn_core::model::Package;
use kohn_core::parse_file;

fn fixture(name: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join(name)
}

#[test]
fn parses_gaussian_sp_rhf() {
    let calc = parse_file(fixture("gaussian_sp_rhf.log"), None).unwrap();
    assert_eq!(calc.package, Package::Gaussian);
    assert_eq!(calc.package_version.as_deref(), Some("G16RevC.01"));
    assert_eq!(calc.functional.as_deref(), Some("B3LYP"));
    assert_eq!(calc.basis_set.as_deref(), Some("6-31G(d)"));
    assert_eq!(calc.charge, Some(0));
    assert_eq!(calc.mult, Some(1));
    assert_eq!(calc.natom, Some(3));
    assert_eq!(calc.nbasis, Some(19));
    assert_eq!(calc.nmo, Some(19));
    assert_eq!(calc.formula().as_deref(), Some("H2O"));
    assert!(calc.success);

    let scf = calc.scfenergies.as_ref().unwrap();
    assert_eq!(scf.len(), 1);
    assert!((scf[0] - hartree_to_ev(-76.4089533120)).abs() < 1e-8);

    assert_eq!(calc.homos.as_deref(), Some(&[4][..]));
    let mo = calc.moenergies.as_ref().unwrap();
    assert_eq!(mo.len(), 1);
    assert_eq!(mo[0].len(), 8);
    assert!((calc.homo_lumo_gap_ev().unwrap() - hartree_to_ev(0.085 - (-0.289))).abs() < 1e-8);

    let q = calc.atomcharges.get("mulliken").unwrap();
    assert_eq!(q.len(), 3);
    assert!((q[0] - (-0.712345)).abs() < 1e-8);

    assert_eq!(calc.dipole, Some([0.0, 0.0, -1.854]));
    assert!((calc.wall_time_s.unwrap() - 4.2).abs() < 1e-9);
}

#[test]
fn parses_gaussian_opt_freq_uhf_with_rotated_forces_and_merged_mos() {
    let calc = parse_file(fixture("gaussian_opt_freq_uhf.log"), None).unwrap();
    assert_eq!(calc.charge, Some(-1));
    assert_eq!(calc.mult, Some(2));
    assert_eq!(calc.optdone, Some(true));
    assert!(calc.success);

    // Extra final coordinate block trimmed to 2 opt steps.
    let coords = calc.atomcoords.as_ref().unwrap();
    assert_eq!(coords.len(), 2);

    // Input orientation along +X rotated to Standard orientation along +Y -> forces rotated too.
    let grads = calc.grads.as_ref().unwrap();
    assert_eq!(grads.len(), 2);
    assert!((grads[0][0][0]).abs() < 1e-8);
    assert!((grads[0][0][1] - 0.01).abs() < 1e-8);

    // Merged negative MO columns split cleanly for alpha and beta.
    assert_eq!(calc.homos.as_deref(), Some(&[3, 2][..]));
    let mo = calc.moenergies.as_ref().unwrap();
    assert_eq!(mo.len(), 2);
    assert_eq!(mo[0].len(), 6);
    assert!((mo[0][0] - hartree_to_ev(-102.34567)).abs() < 1e-7);
    assert!((mo[0][1] - hartree_to_ev(-100.12345)).abs() < 1e-7);

    // Vibrations and thermochemistry.
    assert_eq!(calc.vibfreqs.as_deref(), Some(&[3712.45][..]));
    assert_eq!(calc.vibirs.as_deref(), Some(&[42.15][..]));
    let disps = calc.vibdisps.as_ref().unwrap();
    assert_eq!(disps.len(), 1);
    assert_eq!(disps[0][1], [0.0, -0.99, 0.0]);
    assert_eq!(calc.zpve, Some(0.008456));
    assert!((calc.entropy.unwrap() - (0.02 / 298.15)).abs() < 1e-12);
    assert!((calc.wall_time_s.unwrap() - 72.5).abs() < 1e-9);
}

#[test]
fn parses_gaussian_tddft() {
    let calc = parse_file(fixture("gaussian_tddft.log"), None).unwrap();
    assert!(calc.success);
    let et = calc.etenergies.as_ref().unwrap();
    assert_eq!(et.len(), 2);
    assert!((et[0] - ev_to_wavenumber(4.125)).abs() < 1e-6);
    assert_eq!(calc.etoscs.as_deref(), Some(&[0.042, 0.185][..]));
}

#[test]
fn handles_gaussian_error_termination_gracefully() {
    let calc = parse_file(fixture("gaussian_truncated.log"), None).unwrap();
    assert!(!calc.success);
    assert_eq!(calc.scfenergies.as_ref().unwrap().len(), 1);
    assert!(!calc.warnings.is_empty());
}

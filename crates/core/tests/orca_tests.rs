use std::path::Path;

use kohn_core::constants::{au_to_debye, hartree_to_ev};
use kohn_core::model::Package;
use kohn_core::parse_file;

fn fixture(name: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join(name)
}

#[test]
fn parses_orca5_opt_freq() {
    let calc = parse_file(fixture("orca5_opt_freq.out"), None).unwrap();
    assert_eq!(calc.package, Package::Orca);
    assert_eq!(calc.package_version.as_deref(), Some("5.0.4"));
    assert_eq!(calc.charge, Some(0));
    assert_eq!(calc.mult, Some(1));
    assert_eq!(calc.natom, Some(3));
    assert_eq!(calc.nbasis, Some(24));
    assert_eq!(calc.formula().as_deref(), Some("H2O"));
    assert_eq!(calc.optdone, Some(true));
    assert!(calc.success);

    let scf = calc.scfenergies.as_ref().unwrap();
    assert_eq!(scf.len(), 1);
    assert!((scf[0] - hartree_to_ev(-76.41)).abs() < 1e-8);

    // Gradient stored as printed (Hartree / Bohr), matching cclib
    let grads = calc.grads.as_ref().unwrap();
    assert_eq!(grads.len(), 1);
    assert!((grads[0][0][2] - (-0.0005)).abs() < 1e-10);

    // Orbitals and HOMO
    assert_eq!(calc.homos.as_deref(), Some(&[4][..]));
    assert_eq!(calc.moenergies.as_ref().unwrap()[0].len(), 7);

    // Charges
    assert!((calc.atomcharges["mulliken"][0] - (-0.72)).abs() < 1e-8);
    assert!((calc.atomcharges["lowdin"][0] - (-0.44)).abs() < 1e-8);

    // Dipole converted a.u. -> Debye
    let dip = calc.dipole.unwrap();
    assert!((dip[2] - au_to_debye(-0.73)).abs() < 1e-8);

    // Vibrations (zeros filtered), IR intensities (km/mol), normal modes
    assert_eq!(
        calc.vibfreqs.as_deref(),
        Some(&[1625.50, 3650.25, 3755.80][..])
    );
    assert_eq!(calc.vibirs.as_deref(), Some(&[74.50, 22.10, 49.30][..]));
    let disps = calc.vibdisps.as_ref().unwrap();
    assert_eq!(disps.len(), 3);
    assert!((disps[0][1][1] - 0.43).abs() < 1e-8);

    // Thermochemistry & wall time
    assert_eq!(calc.temperature, Some(298.15));
    assert_eq!(calc.zpve, Some(0.0211));
    assert_eq!(calc.enthalpy, Some(-76.385));
    assert_eq!(calc.freeenergy, Some(-76.4065));
    assert!((calc.entropy.unwrap() - (0.0215 / 298.15)).abs() < 1e-12);
    assert!((calc.wall_time_s.unwrap() - 12.5).abs() < 1e-9);
}

#[test]
fn parses_orca6_tddft_uhf() {
    let calc = parse_file(fixture("orca6_tddft_uhf.out"), None).unwrap();
    assert_eq!(calc.package, Package::Orca);
    assert_eq!(calc.package_version.as_deref(), Some("6.0.1"));
    assert_eq!(calc.charge, Some(1));
    assert_eq!(calc.mult, Some(2));
    assert_eq!(calc.homos.as_deref(), Some(&[1, 0][..]));
    assert_eq!(calc.moenergies.as_ref().unwrap().len(), 2);
    assert_eq!(calc.etenergies.as_deref(), Some(&[28229.4, 41940.8][..]));
    assert_eq!(calc.etoscs.as_deref(), Some(&[0.015, 0.25][..]));
    assert!((calc.wall_time_s.unwrap() - 3.25).abs() < 1e-9);
    assert!(calc.success);
}

#[test]
fn handles_orca_failed_scf_gracefully() {
    let calc = parse_file(fixture("orca_failed_scf.out"), None).unwrap();
    assert!(!calc.success);
    assert_eq!(calc.warnings.len(), 2);
}

#[test]
fn parses_orca_metadata_s2_raman_polar_nmr_and_compressed_gz_zst() {
    use flate2::write::GzEncoder;
    use flate2::Compression;
    use std::io::Write;

    let log = "\
                 * O   R   C   A *
Program Version 6.0.1
INPUT FILE
================================================================================
|  1> ! wB97X-D3 def2-TZVP CPCM(Water) Opt Freq
****END OF INPUT****
Your calculation utilizes the basis: def2-TZVP
CPCM SOLVATION MODEL
Total Charge           Charge          ....    0
Multiplicity           Mult            ....    2
CARTESIAN COORDINATES (ANGSTROEM)
---------------------------------
  O      0.000000    0.000000    0.000000
  H      0.000000    0.000000    0.960000

SCF CONVERGED AFTER   9 CYCLES
Total Energy       :        -75.73000000 Eh
Expectation value of <S**2>     :     0.781200
Ideal value S*(S+1) for S=0.5   :     0.750000

THE POLARIZABILITY TENSOR
-------------------------
The raw cartesian tensor (atomic units):
   12.00000      0.20000      0.00000
    0.20000     11.00000      0.00000
    0.00000      0.00000     10.00000

VIBRATIONAL FREQUENCIES
-----------------------
   0:       0.00 cm**-1
   5:    3710.25 cm**-1

RAMAN SPECTRUM
--------------
 Mode    freq (cm**-1)   Activity   Depolarization
-------------------------------------------------------------------
   5:      3710.25      52.100000      0.320000

CHEMICAL SHIELDING SUMMARY (ppm)
--------------------------------
  Nucleus  Element    Isotropic     Anisotropy
  -------  -------  ------------   ------------
      0       O          310.500        40.000
      1       H           30.250         7.500

****ORCA TERMINATED NORMALLY****
";
    let tmp = tempfile::tempdir().unwrap();

    // Write as .out.gz and .out.zst and parse both transparently!
    let gz_path = tmp.path().join("oh_rad.out.gz");
    let mut gz = GzEncoder::new(Vec::new(), Compression::fast());
    gz.write_all(log.as_bytes()).unwrap();
    std::fs::write(&gz_path, gz.finish().unwrap()).unwrap();

    let zst_path = tmp.path().join("oh_rad.out.zst");
    let zst_bytes = zstd::stream::encode_all(log.as_bytes(), 1).unwrap();
    std::fs::write(&zst_path, zst_bytes).unwrap();

    for p in [&gz_path, &zst_path] {
        let c = parse_file(p, None).unwrap();
        assert_eq!(c.package, Package::Orca);
        assert_eq!(c.functional.as_deref(), Some("wB97X-D3"));
        assert_eq!(c.basis_set.as_deref(), Some("def2-TZVP"));
        assert_eq!(c.solvent_model.as_deref(), Some("CPCM"));
        assert_eq!(c.solvent.as_deref(), Some("Water"));
        assert_eq!(c.scf_cycles.as_deref(), Some(&[9][..]));
        assert!((c.s2.unwrap() - 0.7812).abs() < 1e-6);
        assert!((c.s2_deviation().unwrap() - 0.0312).abs() < 1e-6);
        assert!((c.isotropic_polarizability().unwrap() - 11.0).abs() < 1e-9);
        assert_eq!(c.vibramans.as_deref(), Some(&[52.1][..]));
        assert_eq!(c.nmr_shielding.as_deref(), Some(&[310.5, 30.25][..]));
        assert!(c.success);
    }
}

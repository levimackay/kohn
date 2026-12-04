//! Streaming parser for ORCA 4.x / 5.x / 6.x output files.
//!
//! Uses a single precompiled `AhoCorasick` SIMD automaton for fast line dispatch.

use std::io::BufRead;
use std::sync::OnceLock;

use aho_corasick::{AhoCorasick, MatchKind};

use crate::constants::{au_to_debye, bohr_to_angstrom, ev_to_wavenumber, hartree_to_ev};
use crate::elements::symbol_to_atomic_number;
use crate::model::{CalcData, Package, ParseWarning, Result};
use crate::parsers::LogParser;
use crate::scan::{
    contains_bytes, find_bytes, parse_fortran_f64, parse_i32, parse_usize, split_ws, trim_ascii,
    LineScanner,
};

pub struct OrcaParser;

const PAT_VERSION: usize = 0;
const PAT_CHARGE: usize = 1;
const PAT_MULT: usize = 2;
const PAT_NBASIS_1: usize = 3;
const PAT_NBASIS_2: usize = 4;
const PAT_COORDS_ANG: usize = 5;
const PAT_COORDS_AU: usize = 6;
const PAT_TOTAL_ENERGY: usize = 7;
const PAT_DISPERSION: usize = 8;
const PAT_FINAL_SP: usize = 9;
const PAT_MP2_TOTAL: usize = 10;
const PAT_CCSDT: usize = 11;
const PAT_CCSD: usize = 12;
const PAT_GRAD: usize = 13;
const PAT_MP2_GRAD: usize = 14;
const PAT_ORBITALS: usize = 15;
const PAT_VIB_FREQ: usize = 16;
const PAT_NORMAL_MODES: usize = 17;
const PAT_IR_SPEC: usize = 18;
const PAT_THERMO_AT: usize = 19;
const PAT_PRESSURE: usize = 20;
const PAT_ZPVE: usize = 21;
const PAT_ENTHALPY_1: usize = 22;
const PAT_ENTHALPY_2: usize = 23;
const PAT_ENTROPY_TS: usize = 24;
const PAT_GIBBS_1: usize = 25;
const PAT_GIBBS_2: usize = 26;
const PAT_MULLIKEN: usize = 27;
const PAT_LOEWDIN: usize = 28;
const PAT_HIRSHFELD: usize = 29;
const PAT_DIPOLE: usize = 30;
const PAT_ABS_ELEC: usize = 31;
const PAT_OPT_CYCLE: usize = 32;
const PAT_OPT_CONV: usize = 33;
const PAT_OPT_FAIL: usize = 34;
const PAT_TERM_OK: usize = 35;
const PAT_TERM_ERR: usize = 36;
const PAT_RUNTIME: usize = 37;

static ORCA_AC: OnceLock<AhoCorasick> = OnceLock::new();

fn orca_matcher() -> &'static AhoCorasick {
    ORCA_AC.get_or_init(|| {
        AhoCorasick::builder()
            .match_kind(MatchKind::LeftmostLongest)
            .build([
                "Program Version",                                            // 0
                "Total Charge",                                               // 1
                "Multiplicity",                                               // 2
                "Number of basis functions",                                  // 3
                "Basis Dimension",                                            // 4
                "CARTESIAN COORDINATES (ANGSTROEM)",                          // 5
                "CARTESIAN COORDINATES (A.U.)",                               // 6
                "Total Energy       :",                                       // 7
                "Dispersion correction",                                      // 8
                "FINAL SINGLE POINT ENERGY",                                  // 9
                "MP2 TOTAL ENERGY:",                                          // 10
                "E(CCSD(T))",                                                 // 11
                "E(CCSD)",                                                    // 12
                "CARTESIAN GRADIENT",                                         // 13
                "The final MP2 gradient",                                     // 14
                "ORBITAL ENERGIES",                                           // 15
                "VIBRATIONAL FREQUENCIES",                                    // 16
                "NORMAL MODES",                                               // 17
                "IR SPECTRUM",                                                // 18
                "THERMOCHEMISTRY AT",                                         // 19
                "Pressure",                                                   // 20
                "Zero point energy",                                          // 21
                "Total Enthalpy",                                             // 22
                "Total enthalpy",                                             // 23
                "Final entropy term",                                         // 24
                "Final Gibbs free energy",                                    // 25
                "Final Gibbs free enthalpy",                                  // 26
                "MULLIKEN ATOMIC CHARGES",                                    // 27
                "LOEWDIN ATOMIC CHARGES",                                     // 28
                "HIRSHFELD ANALYSIS",                                         // 29
                "Total Dipole Moment",                                        // 30
                "ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS", // 31
                "GEOMETRY OPTIMIZATION CYCLE",                                // 32
                "THE OPTIMIZATION HAS CONVERGED",                             // 33
                "The optimization did not converge",                          // 34
                "****ORCA TERMINATED NORMALLY****",                           // 35
                "ORCA finished by error termination",                         // 36
                "TOTAL RUN TIME:",                                            // 37
            ])
            .expect("static ORCA AhoCorasick patterns must compile")
    })
}

impl LogParser for OrcaParser {
    fn package(&self) -> Package {
        Package::Orca
    }

    fn parse<R: BufRead>(&self, reader: R) -> Result<CalcData> {
        let ac = orca_matcher();
        let mut sc = LineScanner::new(reader);
        let mut calc = CalcData::new(Package::Orca);

        let mut atomcoords: Vec<Vec<[f64; 3]>> = Vec::new();
        let mut grads: Vec<Vec<[f64; 3]>> = Vec::new();
        let mut scf_total_energies: Vec<f64> = Vec::new();
        let mut dispersion_energies: Vec<f64> = Vec::new();
        let mut final_sp_energies: Vec<f64> = Vec::new();
        let mut mpenergies: Vec<Vec<f64>> = Vec::new();
        let mut ccenergies: Vec<f64> = Vec::new();

        let mut alpha_mo: Vec<f64> = Vec::new();
        let mut beta_mo: Vec<f64> = Vec::new();
        let mut alpha_homo: Option<i32> = None;
        let mut beta_homo: Option<i32> = None;

        let mut vibfreqs: Vec<f64> = Vec::new();
        let mut kept_mode_indices: Vec<usize> = Vec::new();
        let mut vibirs_by_mode: Vec<(usize, f64)> = Vec::new();
        let mut vibdisps: Vec<Vec<[f64; 3]>> = Vec::new();

        let mut et_pairs: Vec<(f64, f64)> = Vec::new();
        let mut entropy_ts_eh: Option<f64> = None;
        let mut is_opt = false;

        while let Some(line_slice) = sc.next_line()? {
            if line_slice.is_empty() {
                continue;
            }

            let Some(m) = ac.find(line_slice) else {
                continue;
            };

            match m.pattern().as_usize() {
                PAT_VERSION => {
                    if calc.package_version.is_none() {
                        if let Some(pos) = find_bytes(line_slice, b"Program Version") {
                            if let Some(tok) = split_ws(&line_slice[pos + 15..]).next() {
                                calc.package_version =
                                    Some(String::from_utf8_lossy(tok).into_owned());
                            }
                        }
                    }
                }

                PAT_CHARGE => {
                    if contains_bytes(line_slice, b"Charge") && contains_bytes(line_slice, b"....")
                    {
                        if let Some(tok) = split_ws(line_slice).last() {
                            if let Some(c) = parse_i32(tok) {
                                calc.charge = Some(c);
                            }
                        }
                    }
                }

                PAT_MULT => {
                    if contains_bytes(line_slice, b"Mult") && contains_bytes(line_slice, b"....") {
                        if let Some(tok) = split_ws(line_slice).last() {
                            if let Some(mv) = parse_i32(tok) {
                                calc.mult = Some(mv);
                            }
                        }
                    }
                }

                PAT_NBASIS_1 | PAT_NBASIS_2 => {
                    if let Some(tok) = split_ws(line_slice).last() {
                        if let Some(nb) = parse_usize(tok) {
                            calc.nbasis = Some(nb);
                        }
                    }
                }

                PAT_COORDS_ANG => {
                    if trim_ascii(line_slice) == b"CARTESIAN COORDINATES (ANGSTROEM)" {
                        if let Some((atoms, coords)) = read_orca_coords(&mut sc, false)? {
                            if calc.atomnos.is_none() && !atoms.is_empty() {
                                calc.natom = Some(atoms.len());
                                calc.atomnos = Some(atoms);
                            }
                            atomcoords.push(coords);
                        }
                    }
                }

                PAT_COORDS_AU => {
                    if atomcoords.is_empty()
                        && trim_ascii(line_slice) == b"CARTESIAN COORDINATES (A.U.)"
                    {
                        if let Some((atoms, coords)) = read_orca_coords(&mut sc, true)? {
                            if calc.atomnos.is_none() && !atoms.is_empty() {
                                calc.natom = Some(atoms.len());
                                calc.atomnos = Some(atoms);
                            }
                            atomcoords.push(coords);
                        }
                    }
                }

                PAT_TOTAL_ENERGY => {
                    if let Some(colon) = line_slice.iter().position(|&b| b == b':') {
                        if let Some(tok) = split_ws(&line_slice[colon + 1..]).next() {
                            if let Some(ha) = parse_fortran_f64(tok) {
                                scf_total_energies.push(hartree_to_ev(ha));
                            }
                        }
                    }
                }

                PAT_DISPERSION => {
                    // "Dispersion correction           -0.014719932"
                    if let Some(pos) = find_bytes(line_slice, b"Dispersion correction") {
                        let rest = trim_ascii(&line_slice[pos + 21..]);
                        if let Some(tok) = split_ws(rest).next() {
                            if let Some(ha) = parse_fortran_f64(tok) {
                                dispersion_energies.push(hartree_to_ev(ha));
                            }
                        }
                    }
                }

                PAT_FINAL_SP => {
                    let not_converged_msg = if contains_bytes(line_slice, b"SCF not converged")
                        || contains_bytes(line_slice, b"not converged")
                    {
                        Some(String::from_utf8_lossy(trim_ascii(line_slice)).into_owned())
                    } else {
                        None
                    };
                    if let Some(pos) = find_bytes(line_slice, b"FINAL SINGLE POINT ENERGY") {
                        if let Some(tok) = split_ws(&line_slice[pos + 25..]).next() {
                            if let Some(ha) = parse_fortran_f64(tok) {
                                final_sp_energies.push(hartree_to_ev(ha));
                            }
                        }
                    }
                    if let Some(msg) = not_converged_msg {
                        calc.warnings
                            .push(ParseWarning::new(Some(sc.line_number()), msg));
                    }
                }

                PAT_MP2_TOTAL => {
                    if let Some(colon) = line_slice.iter().position(|&b| b == b':') {
                        if let Some(tok) = split_ws(&line_slice[colon + 1..]).next() {
                            if let Some(ha) = parse_fortran_f64(tok) {
                                mpenergies.push(vec![hartree_to_ev(ha)]);
                            }
                        }
                    }
                }

                PAT_CCSDT | PAT_CCSD => {
                    if let Some(dots) = find_bytes(line_slice, b"...") {
                        if let Some(tok) = split_ws(&line_slice[dots + 3..]).next() {
                            if let Some(ha) = parse_fortran_f64(tok) {
                                ccenergies.push(hartree_to_ev(ha));
                            }
                        }
                    }
                }

                PAT_GRAD => {
                    if trim_ascii(line_slice) == b"CARTESIAN GRADIENT" {
                        if let Some(frame) = read_orca_gradient(&mut sc)? {
                            grads.push(frame);
                        }
                    }
                }

                PAT_MP2_GRAD => {
                    if trim_ascii(line_slice).starts_with(b"The final MP2 gradient") {
                        if let Some(frame) = read_orca_gradient(&mut sc)? {
                            grads.push(frame);
                        }
                    }
                }

                PAT_ORBITALS => {
                    if trim_ascii(line_slice) == b"ORBITAL ENERGIES" {
                        read_orca_orbitals(
                            &mut sc,
                            &mut alpha_mo,
                            &mut beta_mo,
                            &mut alpha_homo,
                            &mut beta_homo,
                        )?;
                    }
                }

                PAT_VIB_FREQ => {
                    if trim_ascii(line_slice) == b"VIBRATIONAL FREQUENCIES" {
                        let (freqs, kept) = read_orca_vibfreqs(&mut sc)?;
                        if !freqs.is_empty() {
                            vibfreqs = freqs;
                            kept_mode_indices = kept;
                        }
                    }
                }

                PAT_NORMAL_MODES => {
                    if trim_ascii(line_slice) == b"NORMAL MODES" {
                        if let Some(natom) = calc.natom {
                            let disps = read_orca_normal_modes(&mut sc, natom, &kept_mode_indices)?;
                            if !disps.is_empty() {
                                vibdisps = disps;
                            }
                        }
                    }
                }

                PAT_IR_SPEC => {
                    if trim_ascii(line_slice) == b"IR SPECTRUM" {
                        let irs = read_orca_ir_spectrum(&mut sc)?;
                        if !irs.is_empty() {
                            vibirs_by_mode = irs;
                        }
                    }
                }

                PAT_THERMO_AT => {
                    if let Some(pos) = find_bytes(line_slice, b"THERMOCHEMISTRY AT") {
                        let rest = trim_ascii(&line_slice[pos + 18..]);
                        if let Some(tok) = split_ws(rest).next() {
                            let stripped = tok.strip_suffix(b"K").unwrap_or(tok);
                            if let Some(t) = parse_fortran_f64(stripped) {
                                calc.temperature = Some(t);
                            }
                        }
                    }
                }

                PAT_PRESSURE => {
                    // "Pressure                         ...     1.00 atm"
                    if contains_bytes(line_slice, b"...") && contains_bytes(line_slice, b"atm") {
                        if let Some(val) = parse_after_dots(line_slice) {
                            calc.pressure = Some(val);
                        }
                    }
                }

                PAT_ZPVE => {
                    if contains_bytes(line_slice, b"...") {
                        if let Some(val) = parse_after_dots(line_slice) {
                            calc.zpve = Some(val);
                        }
                    }
                }

                PAT_ENTHALPY_1 | PAT_ENTHALPY_2 => {
                    if contains_bytes(line_slice, b"...") {
                        if let Some(val) = parse_after_dots(line_slice) {
                            calc.enthalpy = Some(val);
                        }
                    }
                }

                PAT_ENTROPY_TS => {
                    if contains_bytes(line_slice, b"...") {
                        if let Some(val) = parse_after_dots(line_slice) {
                            entropy_ts_eh = Some(val);
                        }
                    }
                }

                PAT_GIBBS_1 | PAT_GIBBS_2 => {
                    if contains_bytes(line_slice, b"...") {
                        if let Some(val) = parse_after_dots(line_slice) {
                            calc.freeenergy = Some(val);
                        }
                    }
                }

                PAT_MULLIKEN => {
                    let t = trim_ascii(line_slice);
                    if t == b"MULLIKEN ATOMIC CHARGES"
                        || t == b"MULLIKEN ATOMIC CHARGES AND SPIN POPULATIONS"
                    {
                        if let Some(charges) = read_orca_charges(&mut sc)? {
                            calc.atomcharges.insert("mulliken".to_string(), charges);
                        }
                    }
                }

                PAT_LOEWDIN => {
                    let t = trim_ascii(line_slice);
                    if t == b"LOEWDIN ATOMIC CHARGES"
                        || t == b"LOEWDIN ATOMIC CHARGES AND SPIN POPULATIONS"
                    {
                        if let Some(charges) = read_orca_charges(&mut sc)? {
                            calc.atomcharges.insert("lowdin".to_string(), charges);
                        }
                    }
                }

                PAT_HIRSHFELD => {
                    if trim_ascii(line_slice) == b"HIRSHFELD ANALYSIS" {
                        if let Some(charges) = read_orca_hirshfeld(&mut sc)? {
                            calc.atomcharges.insert("hirshfeld".to_string(), charges);
                        }
                    }
                }

                PAT_DIPOLE => {
                    if let Some(colon) = line_slice.iter().position(|&b| b == b':') {
                        let toks: Vec<&[u8]> = split_ws(&line_slice[colon + 1..]).collect();
                        if toks.len() >= 3 {
                            if let (Some(x), Some(y), Some(z)) = (
                                parse_fortran_f64(toks[0]),
                                parse_fortran_f64(toks[1]),
                                parse_fortran_f64(toks[2]),
                            ) {
                                calc.dipole =
                                    Some([au_to_debye(x), au_to_debye(y), au_to_debye(z)]);
                            }
                        }
                    }
                }

                PAT_ABS_ELEC => {
                    let pairs = read_orca_absorption_spectrum(&mut sc)?;
                    if !pairs.is_empty() {
                        et_pairs = pairs;
                    }
                }

                PAT_OPT_CYCLE => {
                    is_opt = true;
                }

                PAT_OPT_CONV => {
                    is_opt = true;
                    calc.optdone = Some(true);
                }

                PAT_OPT_FAIL => {
                    is_opt = true;
                    if calc.optdone != Some(true) {
                        calc.optdone = Some(false);
                    }
                }

                PAT_TERM_OK => {
                    calc.success = true;
                }

                PAT_TERM_ERR => {
                    calc.success = false;
                    let msg = String::from_utf8_lossy(trim_ascii(line_slice)).into_owned();
                    calc.warnings
                        .push(ParseWarning::new(Some(sc.line_number()), msg));
                }

                PAT_RUNTIME => {
                    if let Some(sec) = parse_orca_runtime(line_slice) {
                        calc.wall_time_s = Some(sec);
                    }
                }

                _ => {}
            }
        }

        // --- Finalize parsed attributes matching cclib conventions ---

        if is_opt && atomcoords.len() >= 2 {
            let last = &atomcoords[atomcoords.len() - 1];
            let prev = &atomcoords[atomcoords.len() - 2];
            if coords_equal(last, prev, 1e-6) {
                atomcoords.pop();
            }
        }

        if !atomcoords.is_empty() {
            calc.atomcoords = Some(atomcoords);
        }
        if !grads.is_empty() {
            calc.grads = Some(grads);
        }

        // Add DFT-D dispersion corrections onto SCF Total Energy steps (matching cclib).
        if !scf_total_energies.is_empty() && !dispersion_energies.is_empty() {
            for (scf, disp) in scf_total_energies
                .iter_mut()
                .zip(dispersion_energies.iter())
            {
                *scf += *disp;
            }
        }

        let chosen_scf = if !scf_total_energies.is_empty() {
            scf_total_energies
        } else {
            final_sp_energies
        };
        if !chosen_scf.is_empty() {
            calc.scfenergies = Some(chosen_scf);
        }
        if !mpenergies.is_empty() {
            calc.mpenergies = Some(mpenergies);
        }
        if !ccenergies.is_empty() {
            calc.ccenergies = Some(ccenergies);
        }

        if !alpha_mo.is_empty() {
            if calc.nmo.is_none() {
                calc.nmo = Some(alpha_mo.len());
            }
            let mut mos = vec![alpha_mo];
            let mut homos = Vec::new();
            if let Some(ah) = alpha_homo {
                homos.push(ah);
            }
            if !beta_mo.is_empty() {
                mos.push(beta_mo);
                if let Some(bh) = beta_homo {
                    homos.push(bh);
                }
            }
            calc.moenergies = Some(mos);
            if !homos.is_empty() {
                calc.homos = Some(homos);
            }
        }

        if !vibfreqs.is_empty() {
            calc.vibfreqs = Some(vibfreqs);
        }
        if !vibirs_by_mode.is_empty() {
            let aligned: Vec<f64> = if !kept_mode_indices.is_empty() {
                kept_mode_indices
                    .iter()
                    .map(|&mode_idx| {
                        vibirs_by_mode
                            .iter()
                            .find(|&&(m, _)| m == mode_idx)
                            .map_or(0.0, |&(_, inten)| inten)
                    })
                    .collect()
            } else {
                vibirs_by_mode.iter().map(|&(_, inten)| inten).collect()
            };
            calc.vibirs = Some(aligned);
        }
        if !vibdisps.is_empty() {
            calc.vibdisps = Some(vibdisps);
        }

        if !et_pairs.is_empty() {
            et_pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            let (ens, oscs): (Vec<f64>, Vec<f64>) = et_pairs.into_iter().unzip();
            calc.etenergies = Some(ens);
            calc.etoscs = Some(oscs);
        }

        if let (Some(ts), Some(t)) = (entropy_ts_eh, calc.temperature) {
            if t > 0.0 {
                calc.entropy = Some(ts / t);
            }
        }

        Ok(calc)
    }
}

fn coords_equal(a: &[[f64; 3]], b: &[[f64; 3]], tol: f64) -> bool {
    if a.len() != b.len() {
        return false;
    }
    a.iter().zip(b.iter()).all(|(p, q)| {
        (p[0] - q[0]).abs() < tol && (p[1] - q[1]).abs() < tol && (p[2] - q[2]).abs() < tol
    })
}

fn parse_after_dots(line: &[u8]) -> Option<f64> {
    let pos = find_bytes(line, b"...")?;
    let mut rest = &line[pos + 3..];
    while rest.starts_with(b".") {
        rest = &rest[1..];
    }
    let tok = split_ws(rest).next()?;
    parse_fortran_f64(tok)
}

type CoordsBlock = (Vec<i32>, Vec<[f64; 3]>);

fn read_orca_coords<R: BufRead>(
    sc: &mut LineScanner<R>,
    is_bohr: bool,
) -> Result<Option<CoordsBlock>> {
    if sc.next_line()?.is_none() {
        return Ok(None);
    }
    if is_bohr && sc.next_line()?.is_none() {
        return Ok(None);
    }

    let mut atoms = Vec::new();
    let mut coords = Vec::new();

    while let Some(line) = sc.next_line()? {
        let t = trim_ascii(line);
        if t.is_empty() || t.iter().all(|&b| b == b'-') {
            break;
        }
        let toks: Vec<&[u8]> = split_ws(t).collect();
        if is_bohr {
            if toks.len() < 8 {
                continue;
            }
            let sym = String::from_utf8_lossy(toks[1]);
            let Some(z) = symbol_to_atomic_number(&sym) else {
                continue;
            };
            let n = toks.len();
            let (Some(x), Some(y), Some(zc)) = (
                parse_fortran_f64(toks[n - 3]),
                parse_fortran_f64(toks[n - 2]),
                parse_fortran_f64(toks[n - 1]),
            ) else {
                continue;
            };
            atoms.push(z);
            coords.push([
                bohr_to_angstrom(x),
                bohr_to_angstrom(y),
                bohr_to_angstrom(zc),
            ]);
        } else {
            if toks.len() < 4 {
                continue;
            }
            let sym = String::from_utf8_lossy(toks[0]);
            if sym == "-" || sym.starts_with('Q') || sym.ends_with(':') {
                continue;
            }
            let Some(z) = symbol_to_atomic_number(&sym) else {
                continue;
            };
            let (Some(x), Some(y), Some(zc)) = (
                parse_fortran_f64(toks[1]),
                parse_fortran_f64(toks[2]),
                parse_fortran_f64(toks[3]),
            ) else {
                continue;
            };
            atoms.push(z);
            coords.push([x, y, zc]);
        }
    }

    if coords.is_empty() {
        Ok(None)
    } else {
        Ok(Some((atoms, coords)))
    }
}

fn read_orca_gradient<R: BufRead>(sc: &mut LineScanner<R>) -> Result<Option<Vec<[f64; 3]>>> {
    let mut frame = Vec::new();
    let mut started = false;

    while let Some(line) = sc.next_line()? {
        let t = trim_ascii(line);
        if t.is_empty() {
            if started {
                break;
            }
            continue;
        }
        if t.iter().all(|&b| b == b'-') || t.starts_with(b"WARNING") || t.starts_with(b"#") {
            continue;
        }
        if t.starts_with(b"Difference") || t.starts_with(b"Norm") {
            break;
        }
        // Standard: "   1   O   :    0.000000000    0.000000000   -0.000500000"
        // MP2:      "   0:   0.01527469  -0.00292883   0.01125000"
        if let Some(colon) = t.iter().position(|&b| b == b':') {
            let toks: Vec<&[u8]> = split_ws(&t[colon + 1..]).collect();
            if toks.len() >= 3 {
                if let (Some(gx), Some(gy), Some(gz)) = (
                    parse_fortran_f64(toks[0]),
                    parse_fortran_f64(toks[1]),
                    parse_fortran_f64(toks[2]),
                ) {
                    started = true;
                    // Store as printed (Hartree / Bohr), matching cclib's orcaparser.
                    frame.push([gx, gy, gz]);
                    continue;
                }
            }
        }
        if started {
            break;
        }
    }

    if frame.is_empty() {
        Ok(None)
    } else {
        Ok(Some(frame))
    }
}

fn read_orca_orbitals<R: BufRead>(
    sc: &mut LineScanner<R>,
    alpha_mo: &mut Vec<f64>,
    beta_mo: &mut Vec<f64>,
    alpha_homo: &mut Option<i32>,
    beta_homo: &mut Option<i32>,
) -> Result<()> {
    alpha_mo.clear();
    beta_mo.clear();
    *alpha_homo = None;
    *beta_homo = None;

    let mut channel = 0usize;
    let mut saw_data = false;
    let mut blank_streak = 0usize;

    while let Some(line) = sc.next_line()? {
        let t = trim_ascii(line);
        if t.is_empty() {
            blank_streak += 1;
            if saw_data && blank_streak >= 2 {
                break;
            }
            continue;
        }
        blank_streak = 0;

        if t.iter().all(|&b| b == b'-') {
            if saw_data {
                break;
            }
            continue;
        }
        if contains_bytes(t, b"NO   OCC") || contains_bytes(t, b"SPIN UP ORBITALS") {
            if contains_bytes(t, b"SPIN UP ORBITALS") {
                channel = 0;
            }
            continue;
        }
        if contains_bytes(t, b"SPIN DOWN ORBITALS") {
            channel = 1;
            continue;
        }
        if contains_bytes(t, b"Only the first") || contains_bytes(t, b"* MULLIKEN") {
            break;
        }

        let toks: Vec<&[u8]> = split_ws(t).collect();
        if toks.len() < 4 {
            if saw_data {
                break;
            }
            continue;
        }
        let (Some(idx), Some(occ), Some(e_eh)) = (
            parse_i32(toks[0]),
            parse_fortran_f64(toks[1]),
            parse_fortran_f64(toks[2]),
        ) else {
            if saw_data {
                break;
            }
            continue;
        };

        saw_data = true;
        let e_ev = hartree_to_ev(e_eh);
        if channel == 0 {
            alpha_mo.push(e_ev);
            if occ > 0.0 {
                *alpha_homo = Some(idx);
            }
        } else {
            beta_mo.push(e_ev);
            if occ > 0.0 {
                *beta_homo = Some(idx);
            }
        }
    }
    Ok(())
}

fn read_orca_vibfreqs<R: BufRead>(sc: &mut LineScanner<R>) -> Result<(Vec<f64>, Vec<usize>)> {
    let mut freqs = Vec::new();
    let mut kept = Vec::new();
    let mut started = false;

    while let Some(line) = sc.next_line()? {
        let t = trim_ascii(line);
        if t.is_empty() {
            if started {
                break;
            }
            continue;
        }
        if t.iter().all(|&b| b == b'-') || contains_bytes(t, b"Scaling factor") {
            continue;
        }
        if let Some(colon) = t.iter().position(|&b| b == b':') {
            if let Some(idx) = parse_usize(&t[..colon]) {
                if let Some(tok) = split_ws(&t[colon + 1..]).next() {
                    if let Some(freq) = parse_fortran_f64(tok) {
                        started = true;
                        if freq != 0.0 {
                            freqs.push(freq);
                            kept.push(idx);
                        }
                        continue;
                    }
                }
            }
        }
        if started {
            break;
        }
    }
    Ok((freqs, kept))
}

fn read_orca_normal_modes<R: BufRead>(
    sc: &mut LineScanner<R>,
    natom: usize,
    kept_indices: &[usize],
) -> Result<Vec<Vec<[f64; 3]>>> {
    let ncoord = natom * 3;
    if ncoord == 0 {
        return Ok(Vec::new());
    }
    let mut matrix = vec![vec![0.0f64; ncoord]; ncoord];
    let mut col_indices: Vec<usize> = Vec::new();
    let mut saw_any = false;

    while let Some(line) = sc.next_line()? {
        let t = trim_ascii(line);
        if t.is_empty() {
            if saw_any {
                break;
            }
            continue;
        }
        if t.iter().all(|&b| b == b'-') {
            if saw_any {
                break;
            }
            continue;
        }
        let toks: Vec<&[u8]> = split_ws(t).collect();
        if !toks.is_empty()
            && !toks.iter().any(|tok| tok.contains(&b'.'))
            && toks.iter().all(|tok| parse_usize(tok).is_some())
        {
            col_indices = toks.iter().filter_map(|tok| parse_usize(tok)).collect();
            saw_any = true;
            continue;
        }
        if !col_indices.is_empty() && toks.len() > col_indices.len() {
            if let Some(row_idx) = parse_usize(toks[0]) {
                if row_idx < ncoord {
                    for (j, &mode_col) in col_indices.iter().enumerate() {
                        if mode_col < ncoord {
                            if let Some(val) = parse_fortran_f64(toks[1 + j]) {
                                matrix[mode_col][row_idx] = val;
                            }
                        }
                    }
                    continue;
                }
            }
        }
        if saw_any {
            break;
        }
    }

    if !saw_any {
        return Ok(Vec::new());
    }

    let indices: Vec<usize> = if kept_indices.is_empty() {
        (0..ncoord).collect()
    } else {
        kept_indices.to_vec()
    };

    let mut out = Vec::with_capacity(indices.len());
    for m in indices {
        if m >= ncoord {
            continue;
        }
        let mut mode_atoms = Vec::with_capacity(natom);
        for a in 0..natom {
            mode_atoms.push([matrix[m][a * 3], matrix[m][a * 3 + 1], matrix[m][a * 3 + 2]]);
        }
        out.push(mode_atoms);
    }
    Ok(out)
}

fn read_orca_ir_spectrum<R: BufRead>(sc: &mut LineScanner<R>) -> Result<Vec<(usize, f64)>> {
    let mut intensities = Vec::new();
    let mut intens_col: usize = 1;
    let mut started = false;

    while let Some(line) = sc.next_line()? {
        let t = trim_ascii(line);
        if t.is_empty() {
            if started {
                break;
            }
            continue;
        }
        if contains_bytes(t, b"Mode") && contains_bytes(t, b"freq") {
            if contains_bytes(t, b"Int") && contains_bytes(t, b"eps") {
                intens_col = 2;
            } else {
                intens_col = 1;
            }
            continue;
        }
        if t.iter().all(|&b| b == b'-') || contains_bytes(t, b"cm**-1") {
            continue;
        }
        if let Some(colon) = t.iter().position(|&b| b == b':') {
            if let Some(mode_idx) = parse_usize(&t[..colon]) {
                let toks: Vec<&[u8]> = split_ws(&t[colon + 1..]).collect();
                if toks.len() > intens_col {
                    if let Some(val) = parse_fortran_f64(toks[intens_col]) {
                        started = true;
                        intensities.push((mode_idx, val));
                        continue;
                    }
                }
            }
        }
        if started {
            break;
        }
    }
    Ok(intensities)
}

fn read_orca_charges<R: BufRead>(sc: &mut LineScanner<R>) -> Result<Option<Vec<f64>>> {
    let mut charges = Vec::new();
    let mut started = false;

    while let Some(line) = sc.next_line()? {
        let t = trim_ascii(line);
        if t.is_empty() {
            if started {
                break;
            }
            continue;
        }
        if t.iter().all(|&b| b == b'-') {
            continue;
        }
        if contains_bytes(t, b"Sum of atomic charges") {
            break;
        }
        if let Some(colon) = t.iter().position(|&b| b == b':') {
            if let Some(tok) = split_ws(&t[colon + 1..]).next() {
                if let Some(q) = parse_fortran_f64(tok) {
                    started = true;
                    charges.push(q);
                    continue;
                }
            }
        }
        if started {
            break;
        }
    }

    if charges.is_empty() {
        Ok(None)
    } else {
        Ok(Some(charges))
    }
}

fn read_orca_hirshfeld<R: BufRead>(sc: &mut LineScanner<R>) -> Result<Option<Vec<f64>>> {
    let mut charges = Vec::new();
    let mut in_table = false;

    while let Some(line) = sc.next_line()? {
        let t = trim_ascii(line);
        if t.is_empty() {
            if in_table && !charges.is_empty() {
                break;
            }
            continue;
        }
        if contains_bytes(t, b"ATOM") && contains_bytes(t, b"CHARGE") {
            in_table = true;
            continue;
        }
        if !in_table {
            continue;
        }
        if contains_bytes(t, b"TOTAL") {
            break;
        }
        let toks: Vec<&[u8]> = split_ws(t).collect();
        if toks.len() >= 3 && parse_usize(toks[0]).is_some() {
            if let Some(q) = parse_fortran_f64(toks[2]) {
                charges.push(q);
            }
        }
    }

    if charges.is_empty() {
        Ok(None)
    } else {
        Ok(Some(charges))
    }
}

fn read_orca_absorption_spectrum<R: BufRead>(sc: &mut LineScanner<R>) -> Result<Vec<(f64, f64)>> {
    let mut pairs = Vec::new();
    let mut is_orca6_layout = false;
    let mut saw_units = false;
    let mut started = false;

    while let Some(line) = sc.next_line()? {
        let t = trim_ascii(line);
        if t.is_empty() {
            if started {
                break;
            }
            continue;
        }
        if t.iter().all(|&b| b == b'-') {
            if started {
                break;
            }
            continue;
        }
        if contains_bytes(t, b"Transition") && contains_bytes(t, b"fosc") {
            is_orca6_layout = true;
            continue;
        }
        if contains_bytes(t, b"State") && contains_bytes(t, b"Energy") {
            is_orca6_layout = false;
            continue;
        }
        if contains_bytes(t, b"(cm-1)") || contains_bytes(t, b"(eV)") {
            saw_units = true;
            continue;
        }
        if !saw_units {
            continue;
        }

        let toks: Vec<&[u8]> = split_ws(t).collect();
        if is_orca6_layout {
            if let Some(arrow_pos) = toks.iter().position(|&tok| tok == b"->") {
                let after = &toks[arrow_pos + 2..];
                if after.len() >= 4 {
                    let energy_cm1 = parse_fortran_f64(after[1])
                        .or_else(|| parse_fortran_f64(after[0]).map(ev_to_wavenumber));
                    if let Some(cm1) = energy_cm1 {
                        let osc = parse_fortran_f64(after[3]).unwrap_or(0.0);
                        started = true;
                        pairs.push((cm1, osc));
                    }
                }
            }
        } else if toks.len() >= 4 && parse_usize(toks[0]).is_some() {
            if let Some(cm1) = parse_fortran_f64(toks[1]) {
                let osc = parse_fortran_f64(toks[3]).unwrap_or(0.0);
                started = true;
                pairs.push((cm1, osc));
            }
        }
    }
    Ok(pairs)
}

fn parse_orca_runtime(line: &[u8]) -> Option<f64> {
    let toks: Vec<&[u8]> = split_ws(line).collect();
    let mut total = 0.0f64;
    let mut matched = false;
    for w in toks.windows(2) {
        let Some(val) = parse_fortran_f64(w[0]) else {
            continue;
        };
        if w[1].starts_with(b"day") {
            total += val * 86_400.0;
            matched = true;
        } else if w[1].starts_with(b"hour") {
            total += val * 3_600.0;
            matched = true;
        } else if w[1].starts_with(b"min") {
            total += val * 60.0;
            matched = true;
        } else if w[1].starts_with(b"sec") {
            total += val;
            matched = true;
        } else if w[1].starts_with(b"msec") {
            total += val * 1e-3;
            matched = true;
        }
    }
    matched.then_some(total)
}

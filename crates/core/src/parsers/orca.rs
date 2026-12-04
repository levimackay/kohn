//! Whole-buffer SIMD parser for ORCA 3.x / 4.x / 5.x / 6.x output files.
//!
//! Uses a single precompiled `AhoCorasick` SIMD automaton scanning the raw byte buffer directly
//! so non-matching SCF/integral lines are skipped without line splitting or heap allocation.

use std::io::BufRead;
use std::sync::OnceLock;

use aho_corasick::{AhoCorasick, MatchKind};

use crate::constants::{au_to_debye, bohr_to_angstrom, ev_to_wavenumber, hartree_to_ev};
use crate::elements::symbol_to_atomic_number;
use crate::model::{CalcData, Package, ParseWarning, Result};
use crate::parsers::LogParser;
use crate::scan::{
    contains_bytes, enclosing_line, find_bytes, parse_fortran_f64, parse_i32, parse_usize,
    split_ws, trim_ascii, ByteCursor,
};

pub struct OrcaParser;

const PAT_VERSION: usize = 0;
const PAT_BASIS_UTIL: usize = 1;
const PAT_CPCM: usize = 2;
const PAT_CHARGE: usize = 3;
const PAT_MULT: usize = 4;
const PAT_NBASIS_1: usize = 5;
const PAT_NBASIS_2: usize = 6;
const PAT_COORDS_ANG: usize = 7;
const PAT_COORDS_AU: usize = 8;
const PAT_SCF_CONV: usize = 9;
const PAT_TOTAL_ENERGY: usize = 10;
const PAT_DISPERSION: usize = 11;
const PAT_FINAL_SP: usize = 12;
const PAT_MP2_TOTAL: usize = 13;
const PAT_CCSDT: usize = 14;
const PAT_CCSD: usize = 15;
const PAT_S2: usize = 16;
const PAT_GRAD: usize = 17;
const PAT_MP2_GRAD: usize = 18;
const PAT_ORBITALS: usize = 19;
const PAT_VIB_FREQ: usize = 20;
const PAT_NORMAL_MODES: usize = 21;
const PAT_IR_SPEC: usize = 22;
const PAT_RAMAN_SPEC: usize = 23;
const PAT_THERMO_AT: usize = 24;
const PAT_PRESSURE: usize = 25;
const PAT_ZPVE: usize = 26;
const PAT_ENTHALPY_1: usize = 27;
const PAT_ENTHALPY_2: usize = 28;
const PAT_ENTROPY_TS: usize = 29;
const PAT_GIBBS_1: usize = 30;
const PAT_GIBBS_2: usize = 31;
const PAT_MULLIKEN: usize = 32;
const PAT_LOEWDIN: usize = 33;
const PAT_HIRSHFELD: usize = 34;
const PAT_DIPOLE: usize = 35;
const PAT_POLAR: usize = 36;
const PAT_NMR: usize = 37;
const PAT_ABS_ELEC: usize = 38;
const PAT_ABS_PLAIN: usize = 39;
const PAT_CD_SPEC: usize = 40;
const PAT_OPT_CYCLE: usize = 41;
const PAT_OPT_CONV: usize = 42;
const PAT_OPT_FAIL: usize = 43;
const PAT_TERM_OK: usize = 44;
const PAT_TERM_ERR: usize = 45;
const PAT_RUNTIME: usize = 46;

static ORCA_AC: OnceLock<AhoCorasick> = OnceLock::new();

fn orca_matcher() -> &'static AhoCorasick {
    ORCA_AC.get_or_init(|| {
        AhoCorasick::builder()
            .match_kind(MatchKind::LeftmostLongest)
            .build([
                "Program Version",                                            // 0
                "Your calculation utilizes the basis:",                       // 1
                "CPCM SOLVATION MODEL",                                       // 2
                "Total Charge",                                               // 3
                "Multiplicity",                                               // 4
                "Number of basis functions",                                  // 5
                "Basis Dimension",                                            // 6
                "CARTESIAN COORDINATES (ANGSTROEM)",                          // 7
                "CARTESIAN COORDINATES (A.U.)",                               // 8
                "SCF CONVERGED AFTER",                                        // 9
                "Total Energy       :",                                       // 10
                "Dispersion correction",                                      // 11
                "FINAL SINGLE POINT ENERGY",                                  // 12
                "MP2 TOTAL ENERGY:",                                          // 13
                "E(CCSD(T))",                                                 // 14
                "E(CCSD)",                                                    // 15
                "Expectation value of <S**2>",                                // 16
                "CARTESIAN GRADIENT",                                         // 17
                "The final MP2 gradient",                                     // 18
                "ORBITAL ENERGIES",                                           // 19
                "VIBRATIONAL FREQUENCIES",                                    // 20
                "NORMAL MODES",                                               // 21
                "IR SPECTRUM",                                                // 22
                "RAMAN SPECTRUM",                                             // 23
                "THERMOCHEMISTRY AT",                                         // 24
                "Pressure",                                                   // 25
                "Zero point energy",                                          // 26
                "Total Enthalpy",                                             // 27
                "Total enthalpy",                                             // 28
                "Final entropy term",                                         // 29
                "Final Gibbs free energy",                                    // 30
                "Final Gibbs free enthalpy",                                  // 31
                "MULLIKEN ATOMIC CHARGES",                                    // 32
                "LOEWDIN ATOMIC CHARGES",                                     // 33
                "HIRSHFELD ANALYSIS",                                         // 34
                "Total Dipole Moment",                                        // 35
                "The raw cartesian tensor (atomic units):",                   // 36
                "CHEMICAL SHIELDING SUMMARY",                                 // 37
                "ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS", // 38
                "ABSORPTION SPECTRUM",                                        // 39
                "CD SPECTRUM",                                                // 40
                "GEOMETRY OPTIMIZATION CYCLE",                                // 41
                "THE OPTIMIZATION HAS CONVERGED",                             // 42
                "The optimization did not converge",                          // 43
                "****ORCA TERMINATED NORMALLY****",                           // 44
                "ORCA finished by error termination",                         // 45
                "TOTAL RUN TIME:",                                            // 46
            ])
            .expect("static ORCA AhoCorasick patterns must compile")
    })
}

impl LogParser for OrcaParser {
    fn package(&self) -> Package {
        Package::Orca
    }

    fn parse<R: BufRead>(&self, mut reader: R) -> Result<CalcData> {
        let mut buf = Vec::new();
        reader.read_to_end(&mut buf)?;
        self.parse_bytes(&buf)
    }

    fn parse_bytes(&self, bytes: &[u8]) -> Result<CalcData> {
        let ac = orca_matcher();
        let mut calc = CalcData::new(Package::Orca);

        let mut atomcoords: Vec<Vec<[f64; 3]>> = Vec::new();
        let mut grads: Vec<Vec<[f64; 3]>> = Vec::new();
        let mut scf_total_energies: Vec<f64> = Vec::new();
        let mut dispersion_energies: Vec<f64> = Vec::new();
        let mut final_sp_energies: Vec<f64> = Vec::new();
        let mut mpenergies: Vec<Vec<f64>> = Vec::new();
        let mut ccenergies: Vec<f64> = Vec::new();
        let mut scf_cycles: Vec<usize> = Vec::new();

        let mut alpha_mo: Vec<f64> = Vec::new();
        let mut beta_mo: Vec<f64> = Vec::new();
        let mut alpha_homo: Option<i32> = None;
        let mut beta_homo: Option<i32> = None;

        let mut vibfreqs: Vec<f64> = Vec::new();
        let mut kept_mode_indices: Vec<usize> = Vec::new();
        let mut vibirs_by_mode: Vec<(usize, f64)> = Vec::new();
        let mut vibramans_by_mode: Vec<(usize, f64)> = Vec::new();
        let mut vibdisps: Vec<Vec<[f64; 3]>> = Vec::new();

        let mut et_pairs: Vec<(f64, f64)> = Vec::new();
        let mut et_from_tddft = false;
        let mut etrotats: Vec<f64> = Vec::new();
        let mut entropy_ts_eh: Option<f64> = None;
        let mut is_opt = false;

        // Fast prefix scan of the echoed ORCA INPUT FILE for functional, basis, and solvation.
        scan_orca_input_prefix(&bytes[..bytes.len().min(65_536)], &mut calc);

        let mut cursor = 0usize;
        while cursor < bytes.len() {
            let Some(m) = ac.find(&bytes[cursor..]) else {
                break;
            };
            let abs_pos = cursor + m.start();
            let (line_slice, next_line) = enclosing_line(bytes, abs_pos);
            let mut bc = ByteCursor::from_offset(bytes, next_line);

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

                PAT_BASIS_UTIL => {
                    if let Some(colon) = line_slice.iter().position(|&b| b == b':') {
                        let b = String::from_utf8_lossy(trim_ascii(&line_slice[colon + 1..]))
                            .into_owned();
                        if !b.is_empty() {
                            calc.basis_set = Some(b);
                        }
                    }
                }

                PAT_CPCM => {
                    if calc.solvent_model.is_none() {
                        calc.solvent_model = Some("CPCM".to_string());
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
                        if let Some((atoms, coords)) = read_orca_coords(&mut bc, false) {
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
                        if let Some((atoms, coords)) = read_orca_coords(&mut bc, true) {
                            if calc.atomnos.is_none() && !atoms.is_empty() {
                                calc.natom = Some(atoms.len());
                                calc.atomnos = Some(atoms);
                            }
                            atomcoords.push(coords);
                        }
                    }
                }

                PAT_SCF_CONV => {
                    if let Some(pos) = find_bytes(line_slice, b"AFTER") {
                        if let Some(tok) = split_ws(&line_slice[pos + 5..]).next() {
                            if let Some(cyc) = parse_usize(tok) {
                                scf_cycles.push(cyc);
                            }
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
                        calc.warnings.push(ParseWarning::new(None, msg));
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

                PAT_S2 => {
                    if let Some(colon) = line_slice.iter().position(|&b| b == b':') {
                        if let Some(tok) = split_ws(&line_slice[colon + 1..]).next() {
                            if let Some(v) = parse_fortran_f64(tok) {
                                calc.s2 = Some(v);
                            }
                        }
                    }
                }

                PAT_GRAD => {
                    if trim_ascii(line_slice) == b"CARTESIAN GRADIENT" {
                        if let Some(frame) = read_orca_gradient(&mut bc) {
                            grads.push(frame);
                        }
                    }
                }

                PAT_MP2_GRAD => {
                    if trim_ascii(line_slice).starts_with(b"The final MP2 gradient") {
                        if let Some(frame) = read_orca_gradient(&mut bc) {
                            grads.push(frame);
                        }
                    }
                }

                PAT_ORBITALS => {
                    if trim_ascii(line_slice) == b"ORBITAL ENERGIES" {
                        read_orca_orbitals(
                            &mut bc,
                            &mut alpha_mo,
                            &mut beta_mo,
                            &mut alpha_homo,
                            &mut beta_homo,
                        );
                    }
                }

                PAT_VIB_FREQ => {
                    if trim_ascii(line_slice) == b"VIBRATIONAL FREQUENCIES" {
                        let (freqs, kept) = read_orca_vibfreqs(&mut bc);
                        if !freqs.is_empty() {
                            vibfreqs = freqs;
                            kept_mode_indices = kept;
                        }
                    }
                }

                PAT_NORMAL_MODES => {
                    if trim_ascii(line_slice) == b"NORMAL MODES" {
                        if let Some(natom) = calc.natom {
                            let disps = read_orca_normal_modes(&mut bc, natom, &kept_mode_indices);
                            if !disps.is_empty() {
                                vibdisps = disps;
                            }
                        }
                    }
                }

                PAT_IR_SPEC => {
                    if trim_ascii(line_slice) == b"IR SPECTRUM" {
                        let irs = read_orca_ir_spectrum(&mut bc);
                        if !irs.is_empty() {
                            vibirs_by_mode = irs;
                        }
                    }
                }

                PAT_RAMAN_SPEC => {
                    if trim_ascii(line_slice) == b"RAMAN SPECTRUM" {
                        let raman = read_orca_raman_spectrum(&mut bc);
                        if !raman.is_empty() {
                            vibramans_by_mode = raman;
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
                    if t.starts_with(b"MULLIKEN ATOMIC CHARGES") {
                        if let Some(charges) = read_orca_charges(&mut bc) {
                            calc.atomcharges.insert("mulliken".to_string(), charges);
                        }
                    }
                }

                PAT_LOEWDIN => {
                    let t = trim_ascii(line_slice);
                    if t.starts_with(b"LOEWDIN ATOMIC CHARGES") {
                        if let Some(charges) = read_orca_charges(&mut bc) {
                            calc.atomcharges.insert("lowdin".to_string(), charges);
                        }
                    }
                }

                PAT_HIRSHFELD => {
                    if trim_ascii(line_slice) == b"HIRSHFELD ANALYSIS" {
                        let saved = bc.pos();
                        if let Some(charges) = read_orca_hirshfeld(&mut bc) {
                            calc.atomcharges.insert("hirshfeld".to_string(), charges);
                        } else {
                            bc.set_pos(saved);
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

                PAT_POLAR => {
                    if let Some(mat) = read_orca_polarizability(&mut bc) {
                        calc.polarizability = Some(mat);
                    }
                }

                PAT_NMR => {
                    let saved = bc.pos();
                    let shielding = read_orca_nmr(&mut bc);
                    if !shielding.is_empty() {
                        calc.nmr_shielding = Some(shielding);
                    } else {
                        bc.set_pos(saved);
                    }
                }

                PAT_ABS_ELEC => {
                    // Match exact TD-DFT / ROCIS electric dipole absorption table; skip SOC-corrected tables
                    // (`SPIN ORBIT CORRECTED ...` / `SOC CORRECTED ...`) to match cclib.
                    if trim_ascii(line_slice)
                        == b"ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS"
                    {
                        let pairs = read_orca_absorption_spectrum(&mut bc);
                        if !pairs.is_empty() {
                            et_pairs = pairs;
                            et_from_tddft = true;
                        }
                    }
                }

                PAT_ABS_PLAIN => {
                    // CASSCF / NEVPT2 absorption spectrum table (`ABSORPTION SPECTRUM`).
                    if !et_from_tddft && trim_ascii(line_slice) == b"ABSORPTION SPECTRUM" {
                        let saved = bc.pos();
                        let pairs = read_orca_casscf_absorption(&mut bc);
                        if !pairs.is_empty() {
                            et_pairs = pairs;
                        } else {
                            bc.set_pos(saved);
                        }
                    }
                }

                PAT_CD_SPEC => {
                    let t = trim_ascii(line_slice);
                    if t == b"CD SPECTRUM"
                        || t == b"CD SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS"
                    {
                        let saved = bc.pos();
                        let rots = read_orca_cd_spectrum(&mut bc);
                        if !rots.is_empty() {
                            etrotats = rots;
                        } else {
                            bc.set_pos(saved);
                        }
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
                    calc.warnings.push(ParseWarning::new(None, msg));
                }

                PAT_RUNTIME => {
                    if let Some(sec) = parse_orca_runtime(line_slice) {
                        calc.wall_time_s = Some(sec);
                    }
                }

                _ => {}
            }

            cursor = bc.pos();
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
        if !scf_cycles.is_empty() {
            calc.scf_cycles = Some(scf_cycles);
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
            calc.vibirs = Some(align_mode_values(&vibirs_by_mode, &kept_mode_indices));
        }
        if !vibramans_by_mode.is_empty() {
            calc.vibramans = Some(align_mode_values(&vibramans_by_mode, &kept_mode_indices));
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
        if !etrotats.is_empty() {
            calc.etrotats = Some(etrotats);
        }

        if let (Some(ts), Some(t)) = (entropy_ts_eh, calc.temperature) {
            if t > 0.0 {
                calc.entropy = Some(ts / t);
            }
        }

        Ok(calc)
    }
}

fn align_mode_values(by_mode: &[(usize, f64)], kept: &[usize]) -> Vec<f64> {
    if !kept.is_empty() {
        kept.iter()
            .map(|&mode_idx| {
                by_mode
                    .iter()
                    .find(|&&(m, _)| m == mode_idx)
                    .map_or(0.0, |&(_, val)| val)
            })
            .collect()
    } else {
        by_mode.iter().map(|&(_, val)| val).collect()
    }
}

fn scan_orca_input_prefix(prefix: &[u8], calc: &mut CalcData) {
    let mut bc = ByteCursor::new(prefix);
    let mut in_input = false;

    while let Some(line) = bc.next_line() {
        let t = trim_ascii(line);
        if t == b"INPUT FILE" {
            in_input = true;
            continue;
        }
        if !in_input {
            continue;
        }
        if contains_bytes(t, b"****END OF INPUT****") {
            break;
        }
        // Lines look like: "|  1> ! B3LYP def2-TZVP D3BJ CPCM(Water) Opt Freq"
        let Some(gt) = t.iter().position(|&b| b == b'>') else {
            continue;
        };
        let content = trim_ascii(&t[gt + 1..]);
        let content_str = String::from_utf8_lossy(content);
        let lower = content_str.to_ascii_lowercase();

        if lower.contains("smd true") {
            calc.solvent_model = Some("SMD".to_string());
        }
        if let Some(pos) = lower.find("smdsolvent") {
            let tail = content_str[pos + 10..].trim();
            let s = tail.trim_matches(['"', '\'', ' ']);
            if !s.is_empty() {
                calc.solvent_model = Some("SMD".to_string());
                calc.solvent = Some(s.to_string());
            }
        }

        if let Some(bang_rest) = content_str.strip_prefix('!') {
            for tok in bang_rest.split_whitespace() {
                let tl = tok.to_ascii_lowercase();
                if let Some(inner) = strip_paren_arg(tok, "cpcm") {
                    calc.solvent_model = Some("CPCM".to_string());
                    if !inner.is_empty() {
                        calc.solvent = Some(inner.to_string());
                    }
                    continue;
                }
                if let Some(inner) = strip_paren_arg(tok, "smd") {
                    calc.solvent_model = Some("SMD".to_string());
                    if !inner.is_empty() {
                        calc.solvent = Some(inner.to_string());
                    }
                    continue;
                }
                if tl == "cpcm" && calc.solvent_model.is_none() {
                    calc.solvent_model = Some("CPCM".to_string());
                    continue;
                }
                if tl == "cosmo" && calc.solvent_model.is_none() {
                    calc.solvent_model = Some("COSMO".to_string());
                    continue;
                }
                if calc.functional.is_none() && looks_like_orca_method(&tl) {
                    calc.functional = Some(tok.to_string());
                    continue;
                }
                if calc.basis_set.is_none() && looks_like_orca_basis(&tl) {
                    calc.basis_set = Some(tok.to_string());
                }
            }
        }
    }
}

fn strip_paren_arg<'a>(tok: &'a str, key: &str) -> Option<&'a str> {
    let lower = tok.to_ascii_lowercase();
    if lower.starts_with(key) && tok.len() > key.len() {
        let rest = &tok[key.len()..];
        if let Some(inner) = rest.strip_prefix('(').and_then(|r| r.strip_suffix(')')) {
            return Some(inner.trim());
        }
    }
    None
}

fn looks_like_orca_method(tl: &str) -> bool {
    const METHODS: &[&str] = &[
        "b3lyp",
        "b3lyp/g",
        "pbe0",
        "pbe",
        "bp86",
        "blyp",
        "tpss",
        "tpssh",
        "m062x",
        "m06-2x",
        "m06l",
        "m06",
        "wb97x",
        "wb97x-d3",
        "wb97x-d4",
        "wb97x-v",
        "wb97m-v",
        "wb97m-d4",
        "cam-b3lyp",
        "r2scan",
        "r2scan-3c",
        "b97-3c",
        "b97-d3",
        "pbeh-3c",
        "hf-3c",
        "scan",
        "pw6b95",
        "b2plyp",
        "dsd-pbep86",
        "hf",
        "mp2",
        "ri-mp2",
        "dlpno-mp2",
        "ccsd",
        "ccsd(t)",
        "dlpno-ccsd",
        "dlpno-ccsd(t)",
        "steom-dlpno-ccsd",
        "casscf",
        "nevpt2",
        "am1",
        "pm3",
        "xtb2",
        "gfn2-xtb",
    ];
    METHODS
        .iter()
        .any(|&m| tl == m || tl.starts_with("wb97") || tl.starts_with("r2scan"))
}

fn looks_like_orca_basis(tl: &str) -> bool {
    tl.starts_with("def2-")
        || tl.starts_with("ma-def2-")
        || tl.starts_with("cc-pv")
        || tl.starts_with("aug-cc-pv")
        || tl.starts_with("6-31")
        || tl.starts_with("3-21")
        || tl.starts_with("sto-")
        || tl.starts_with("pcseg-")
        || tl.starts_with("pc-")
        || tl.starts_with("ano-")
        || tl.starts_with("sarc-")
        || tl == "svp"
        || tl == "tzvp"
        || tl == "tzvpp"
        || tl == "qzvp"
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

fn read_orca_coords(bc: &mut ByteCursor<'_>, is_bohr: bool) -> Option<CoordsBlock> {
    bc.next_line()?;
    if is_bohr {
        bc.next_line()?;
    }

    let mut atoms = Vec::new();
    let mut coords = Vec::new();

    while let Some(line) = bc.next_line() {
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
        None
    } else {
        Some((atoms, coords))
    }
}

fn read_orca_gradient(bc: &mut ByteCursor<'_>) -> Option<Vec<[f64; 3]>> {
    let mut frame = Vec::new();
    let mut started = false;

    while let Some(line) = bc.next_line() {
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
        if let Some(colon) = t.iter().position(|&b| b == b':') {
            let toks: Vec<&[u8]> = split_ws(&t[colon + 1..]).collect();
            if toks.len() >= 3 {
                if let (Some(gx), Some(gy), Some(gz)) = (
                    parse_fortran_f64(toks[0]),
                    parse_fortran_f64(toks[1]),
                    parse_fortran_f64(toks[2]),
                ) {
                    started = true;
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
        None
    } else {
        Some(frame)
    }
}

fn read_orca_orbitals(
    bc: &mut ByteCursor<'_>,
    alpha_mo: &mut Vec<f64>,
    beta_mo: &mut Vec<f64>,
    alpha_homo: &mut Option<i32>,
    beta_homo: &mut Option<i32>,
) {
    alpha_mo.clear();
    beta_mo.clear();
    *alpha_homo = None;
    *beta_homo = None;

    let mut channel = 0usize;
    let mut saw_data = false;
    let mut blank_streak = 0usize;

    while let Some(line) = bc.next_line() {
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
}

fn read_orca_vibfreqs(bc: &mut ByteCursor<'_>) -> (Vec<f64>, Vec<usize>) {
    let mut freqs = Vec::new();
    let mut kept = Vec::new();
    let mut started = false;

    while let Some(line) = bc.next_line() {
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
    (freqs, kept)
}

fn read_orca_normal_modes(
    bc: &mut ByteCursor<'_>,
    natom: usize,
    kept_indices: &[usize],
) -> Vec<Vec<[f64; 3]>> {
    let ncoord = natom * 3;
    if ncoord == 0 {
        return Vec::new();
    }
    let mut matrix = vec![vec![0.0f64; ncoord]; ncoord];
    let mut col_indices: Vec<usize> = Vec::new();
    let mut saw_any = false;

    while let Some(line) = bc.next_line() {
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
        return Vec::new();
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
    out
}

fn read_orca_ir_spectrum(bc: &mut ByteCursor<'_>) -> Vec<(usize, f64)> {
    let mut intensities = Vec::new();
    let mut intens_col: usize = 1;
    let mut started = false;

    while let Some(line) = bc.next_line() {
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
    intensities
}

fn read_orca_raman_spectrum(bc: &mut ByteCursor<'_>) -> Vec<(usize, f64)> {
    let mut activities = Vec::new();
    let mut started = false;

    while let Some(line) = bc.next_line() {
        let t = trim_ascii(line);
        if t.is_empty() {
            if started {
                break;
            }
            continue;
        }
        if t.iter().all(|&b| b == b'-') || contains_bytes(t, b"Activity") {
            continue;
        }
        if let Some(colon) = t.iter().position(|&b| b == b':') {
            if let Some(mode_idx) = parse_usize(&t[..colon]) {
                let toks: Vec<&[u8]> = split_ws(&t[colon + 1..]).collect();
                if toks.len() >= 2 {
                    if let Some(act) = parse_fortran_f64(toks[1]) {
                        started = true;
                        activities.push((mode_idx, act));
                        continue;
                    }
                }
            }
        }
        if started {
            break;
        }
    }
    activities
}

fn read_orca_charges(bc: &mut ByteCursor<'_>) -> Option<Vec<f64>> {
    let mut charges = Vec::new();
    let mut started = false;

    while let Some(line) = bc.next_line() {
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
        None
    } else {
        Some(charges)
    }
}

fn read_orca_hirshfeld(bc: &mut ByteCursor<'_>) -> Option<Vec<f64>> {
    let mut charges = Vec::new();
    let mut in_table = false;
    let mut pre_lines = 0usize;

    while let Some(line) = bc.next_line() {
        let t = trim_ascii(line);
        if t.is_empty() {
            if in_table && !charges.is_empty() {
                break;
            }
            if !in_table {
                pre_lines += 1;
                if pre_lines > 12 {
                    break;
                }
            }
            continue;
        }
        if contains_bytes(t, b"ATOM") && contains_bytes(t, b"CHARGE") {
            in_table = true;
            continue;
        }
        if !in_table {
            pre_lines += 1;
            if pre_lines > 12 {
                break;
            }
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
        None
    } else {
        Some(charges)
    }
}

fn read_orca_polarizability(bc: &mut ByteCursor<'_>) -> Option<[[f64; 3]; 3]> {
    let mut mat = [[0.0; 3]; 3];
    for row in &mut mat {
        let line = bc.next_line()?;
        let toks: Vec<&[u8]> = split_ws(line).collect();
        if toks.len() < 3 {
            return None;
        }
        row[0] = parse_fortran_f64(toks[0])?;
        row[1] = parse_fortran_f64(toks[1])?;
        row[2] = parse_fortran_f64(toks[2])?;
    }
    Some(mat)
}

fn read_orca_nmr(bc: &mut ByteCursor<'_>) -> Vec<f64> {
    let mut out = Vec::new();
    let mut in_table = false;
    let mut pre_lines = 0usize;
    while let Some(line) = bc.next_line() {
        let t = trim_ascii(line);
        if t.is_empty() {
            if in_table && !out.is_empty() {
                break;
            }
            if !in_table {
                pre_lines += 1;
                if pre_lines > 10 {
                    break;
                }
            }
            continue;
        }
        if contains_bytes(t, b"Nucleus") && contains_bytes(t, b"Isotropic") {
            in_table = true;
            continue;
        }
        if !in_table {
            pre_lines += 1;
            if pre_lines > 10 {
                break;
            }
            continue;
        }
        if t.iter().all(|&b| b == b'-' || b == b' ') {
            continue;
        }
        let toks: Vec<&[u8]> = split_ws(t).collect();
        if toks.len() >= 3 && parse_usize(toks[0]).is_some() {
            if let Some(iso) = parse_fortran_f64(toks[2]) {
                out.push(iso);
                continue;
            }
        }
        if !out.is_empty() {
            break;
        }
    }
    out
}

fn read_orca_absorption_spectrum(bc: &mut ByteCursor<'_>) -> Vec<(f64, f64)> {
    let mut pairs = Vec::new();
    let mut is_orca6_layout = false;
    let mut saw_units = false;
    let mut started = false;
    let mut pre_lines = 0usize;

    while let Some(line) = bc.next_line() {
        let t = trim_ascii(line);
        if t.is_empty() {
            if started {
                break;
            }
            pre_lines += 1;
            if pre_lines > 10 {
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
            pre_lines += 1;
            if pre_lines > 10 {
                break;
            }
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
    pairs
}

fn read_orca_casscf_absorption(bc: &mut ByteCursor<'_>) -> Vec<(f64, f64)> {
    let mut pairs = Vec::new();
    let mut saw_units = false;
    let mut started = false;
    let mut pre_lines = 0usize;

    while let Some(line) = bc.next_line() {
        let t = trim_ascii(line);
        if t.is_empty() {
            if started {
                break;
            }
            pre_lines += 1;
            if pre_lines > 8 {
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
        if contains_bytes(t, b"(cm-1)") {
            saw_units = true;
            continue;
        }
        if !saw_units {
            pre_lines += 1;
            if pre_lines > 8 {
                break;
            }
            continue;
        }
        // Format: "0( 1)-> 1( 1) 1   37192.8    268.9   0.000000004 ..."
        if let Some(arrow) = find_bytes(t, b"->") {
            if let Some(rp) = t[arrow + 2..].iter().position(|&b| b == b')') {
                let after = &t[arrow + 2 + rp + 1..];
                let toks: Vec<&[u8]> = split_ws(after).collect();
                // toks[0] may be state multiplicity (integer), followed by Energy (cm-1), Wavelength, fosc
                let offset = if toks.len() >= 4 && !toks[0].contains(&b'.') {
                    1
                } else {
                    0
                };
                if toks.len() >= offset + 3 {
                    if let (Some(cm1), Some(fosc)) = (
                        parse_fortran_f64(toks[offset]),
                        parse_fortran_f64(toks[offset + 2]),
                    ) {
                        started = true;
                        pairs.push((cm1, fosc));
                    }
                }
            }
        }
    }
    pairs
}

fn read_orca_cd_spectrum(bc: &mut ByteCursor<'_>) -> Vec<f64> {
    let mut rots = Vec::new();
    let mut saw_units = false;
    let mut started = false;
    let mut pre_lines = 0usize;

    while let Some(line) = bc.next_line() {
        let t = trim_ascii(line);
        if t.is_empty() {
            if started {
                break;
            }
            pre_lines += 1;
            if pre_lines > 8 {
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
        if contains_bytes(t, b"(cm-1)") || contains_bytes(t, b"1e40") {
            saw_units = true;
            continue;
        }
        if !saw_units {
            pre_lines += 1;
            if pre_lines > 8 {
                break;
            }
            continue;
        }
        let toks: Vec<&[u8]> = split_ws(t).collect();
        if toks.len() >= 4 && parse_usize(toks[0]).is_some() {
            if let Some(r_val) = parse_fortran_f64(toks[3]) {
                started = true;
                rots.push(r_val);
            }
        }
    }
    rots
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

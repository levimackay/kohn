//! Whole-buffer SIMD parser for Psi4 quantum chemistry log files.
//!
//! Uses a single precompiled `AhoCorasick` automaton with `MatchKind::LeftmostLongest`
//! over `&[u8]` plus `ByteCursor` / `enclosing_line` so non-matching lines are skipped
//! at SIMD scan speed without per-line allocations.

use std::io::BufRead;
use std::sync::OnceLock;

use aho_corasick::{AhoCorasick, MatchKind};

use crate::constants::{
    au_to_debye, bohr_to_angstrom, hartree_to_ev, ATM_TO_PA, CAL_MOL_K_TO_HARTREE_K,
};
use crate::elements::symbol_to_atomic_number;
use crate::model::{CalcData, Package, Result};
use crate::parsers::LogParser;
use crate::scan::{
    contains_bytes, enclosing_line, find_bytes, parse_fortran_f64, parse_i32, parse_usize,
    split_ws, trim_ascii, ByteCursor,
};

pub struct Psi4Parser;

const PAT_BANNER: usize = 0;
const PAT_GIT_REV: usize = 1;
const PAT_SECTION: usize = 2;
const PAT_AUX_BASIS: usize = 3;
const PAT_COMP_FUNC: usize = 4;
const PAT_FUNC_COLON: usize = 5;
const PAT_BASIS_SET: usize = 6;
const PAT_SET_BASIS: usize = 7;
const PAT_FD_GRAD_FREQ: usize = 8;
const PAT_GEOMETRY_IN: usize = 9;
const PAT_CHARGE_EQ: usize = 10;
const PAT_MULT_EQ: usize = 11;
const PAT_NBASIS_PLURAL: usize = 12;
const PAT_NBASIS_SINGULAR: usize = 13;
const PAT_NUM_BASIS_FUNC: usize = 14;
const PAT_ORBITAL_ENERGIES: usize = 15;
const PAT_FINAL_ENERGY: usize = 16;
const PAT_TOTAL_ENERGY_EQ: usize = 17;
const PAT_DF_MP2_ENERGIES: usize = 18;
const PAT_MP2_TOTAL: usize = 19;
const PAT_CCSD_TOTAL: usize = 20;
const PAT_CCSDT_TOTAL: usize = 21;
const PAT_TOTAL_GRADIENT: usize = 22;
const PAT_FD_GRADIENT: usize = 23;
const PAT_S2_OBS: usize = 24;
const PAT_S2_ANGLE: usize = 25;
const PAT_MULLIKEN: usize = 26;
const PAT_LOWDIN: usize = 27;
const PAT_MBIS: usize = 28;
const PAT_DIPOLE_MOMENT: usize = 29;
const PAT_MULTIPOLE_MOMENTS: usize = 30;
const PAT_OLD_FREQ_HDR: usize = 31;
const PAT_NEW_FREQ_ROW: usize = 32;
const PAT_TEMPERATURE: usize = 33;
const PAT_PRESSURE: usize = 34;
const PAT_TRANSLATIONAL_S: usize = 35;
const PAT_TOTAL_S: usize = 36;
const PAT_VIB_ZPE: usize = 37;
const PAT_TOTAL_H: usize = 38;
const PAT_TOTAL_G: usize = 39;
const PAT_OPT_COMPLETE: usize = 40;
const PAT_OPT_DID_NOT_CONV: usize = 41;
const PAT_OPT_COULD_NOT_CONV: usize = 42;
const PAT_WALL_TIME_EXEC: usize = 43;
const PAT_WALL_TIME_EQ_LOWER: usize = 44;
const PAT_WALL_TIME_EQ_TITLE: usize = 45;
const PAT_TOTAL_TIME_HDR: usize = 46;
const PAT_EXIT_SUCCESS: usize = 47;
const PAT_EXIT_BEER: usize = 48;

static PSI4_AC: OnceLock<AhoCorasick> = OnceLock::new();

fn psi4_matcher() -> &'static AhoCorasick {
    PSI4_AC.get_or_init(|| {
        AhoCorasick::builder()
            .match_kind(MatchKind::LeftmostLongest)
            .build([
                "An Open-Source Ab Initio Electronic Structure Package", // 0
                "Git: Rev",                                              // 1
                "==> ",                                                  // 2
                "=> Auxiliary Basis Set <=",                             // 3
                "Composite Functional",                                  // 4
                "Functional:",                                           // 5
                "Basis Set:",                                            // 6
                "set basis",                                             // 7
                "Using finite-differences of gradients",                 // 8
                "Geometry (in ",                                         // 9
                "Charge       =",                                        // 10
                "Multiplicity =",                                        // 11
                "Number of basis functions:",                            // 12
                "Number of basis function:",                             // 13
                "Num. basis func",                                       // 14
                "Orbital Energies",                                      // 15
                "Final Energy:",                                         // 16
                "Total Energy =",                                        // 17
                "DF-MP2 Energies",                                       // 18
                "MP2 Total Energy",                                      // 19
                "CCSD total energy",                                     // 20
                "CCSD(T) total energy",                                  // 21
                "Total Gradient",                                        // 22
                "## F-D gradient",                                       // 23
                "S^2 Observed",                                          // 24
                "<S^2>",                                                 // 25
                "Mulliken Charges",                                      // 26
                "Lowdin Charges",                                        // 27
                "MBIS Charges",                                          // 28
                "Dipole Moment:",                                        // 29
                "Multipole Moments:",                                    // 30
                "Irrep      Harmonic Frequency",                         // 31
                "Freq [cm^-1]",                                          // 32
                "Temperature:",                                          // 33
                "Pressure:",                                             // 34
                "Translational S",                                       // 35
                "Total S ",                                              // 36
                "Vibrational ZPE",                                       // 37
                "Total H,",                                              // 38
                "Total G,",                                              // 39
                "Optimization is complete!",                             // 40
                "Optimizer: Did not converge!",                          // 41
                "Could not converge geometry optimization",              // 42
                "Psi4 wall time for execution:",                         // 43
                "wall time =",                                           // 44
                "Wall Time =",                                           // 45
                "Total time:",                                           // 46
                "exiting successfully",                                  // 47
                "Buy a developer a beer",                                // 48
            ])
            .expect("static Psi4 AhoCorasick patterns must compile")
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Psi4Section {
    None,
    Geometry,
    PrimaryBasis,
    DftPotential,
    PreIterations,
    Iterations,
    PostIterations,
    ConvergenceCheck,
    Other,
}

impl LogParser for Psi4Parser {
    fn package(&self) -> Package {
        Package::Psi4
    }

    fn parse<R: BufRead>(&self, mut reader: R) -> Result<CalcData> {
        let mut buf = Vec::new();
        reader.read_to_end(&mut buf)?;
        self.parse_bytes(&buf)
    }

    fn parse_bytes(&self, bytes: &[u8]) -> Result<CalcData> {
        let ac = psi4_matcher();
        let mut calc = CalcData::new(Package::Psi4);

        // Quick header check over the initial lines to catch version even when
        // the full banner line is absent in compact logs.
        sniff_initial_version(bytes, &mut calc);

        let mut section = Psi4Section::None;
        let mut in_aux_basis = false;
        let mut in_finite_difference = false;
        let mut basis_from_set = false;
        let mut has_exact_wall_time = false;
        let mut last_cc_was_ccsd = false;

        let mut atomcoords: Vec<Vec<[f64; 3]>> = Vec::new();
        let mut grads: Vec<Vec<[f64; 3]>> = Vec::new();
        let mut scf_final_energies: Vec<f64> = Vec::new();
        let mut scf_fallback_energies: Vec<f64> = Vec::new();
        let mut mpenergies: Vec<Vec<f64>> = Vec::new();
        let mut ccenergies: Vec<f64> = Vec::new();

        let mut moenergies: Option<Vec<Vec<f64>>> = None;
        let mut homos: Option<Vec<i32>> = None;

        let mut vibfreqs: Vec<f64> = Vec::new();
        let mut vibirs: Vec<f64> = Vec::new();
        let mut vibdisps: Vec<Vec<[f64; 3]>> = Vec::new();

        let mut pos = 0usize;
        while pos < bytes.len() {
            let Some(m) = ac.find(&bytes[pos..]) else {
                break;
            };
            let abs_start = pos + m.start();
            let pat = m.pattern().as_usize();
            let (line, next_line_start) = enclosing_line(bytes, abs_start);
            pos = next_line_start;

            match pat {
                PAT_BANNER => {
                    let mut cur = ByteCursor::from_offset(bytes, next_line_start);
                    for _ in 0..4 {
                        let Some(vl) = cur.next_line() else {
                            break;
                        };
                        if let Some(ver) = parse_version_line(vl) {
                            calc.package_version = Some(ver);
                            break;
                        }
                        if contains_bytes(vl, b"Git: Rev") && calc.package_version.is_none() {
                            if let Some(rev) = parse_git_rev_line(vl) {
                                calc.package_version = Some(rev);
                                break;
                            }
                        }
                    }
                    pos = cur.pos();
                }

                PAT_GIT_REV => {
                    if calc.package_version.is_none() {
                        if let Some(rev) = parse_git_rev_line(line) {
                            calc.package_version = Some(rev);
                        }
                    }
                }

                PAT_SECTION => {
                    let trimmed = trim_ascii(line);
                    if trimmed.starts_with(b"==>") && trimmed.ends_with(b"<==") {
                        in_aux_basis = false;
                        let name = trim_ascii(&trimmed[3..trimmed.len() - 3]);
                        section = match name {
                            b"Geometry" => Psi4Section::Geometry,
                            b"Primary Basis" | b"Basis Set" => Psi4Section::PrimaryBasis,
                            b"DFT Potential" => Psi4Section::DftPotential,
                            b"Pre-Iterations" => Psi4Section::PreIterations,
                            b"Iterations" => Psi4Section::Iterations,
                            b"Post-Iterations" => Psi4Section::PostIterations,
                            b"Convergence Check" => Psi4Section::ConvergenceCheck,
                            _ => Psi4Section::Other,
                        };

                        if section == Psi4Section::PreIterations {
                            let mut cur = ByteCursor::from_offset(bytes, next_line_start);
                            if let Some((nso, nmo_val)) = parse_pre_iterations_table(&mut cur) {
                                calc.nbasis = Some(nso);
                                calc.nmo = Some(nmo_val);
                            }
                            pos = cur.pos();
                        } else if name == b"Harmonic Vibrational Analysis" {
                            let mut cur = ByteCursor::from_offset(bytes, next_line_start);
                            let (freqs, irs, disps) = parse_new_harmonic_analysis(&mut cur);
                            if !freqs.is_empty() {
                                vibfreqs = freqs;
                                vibirs = irs;
                                vibdisps = disps;
                            }
                            pos = cur.pos();
                        }
                    } else if contains_bytes(line, b"DF-MP2 Energies") {
                        let mut cur = ByteCursor::from_offset(bytes, next_line_start);
                        if let Some(e_ha) = parse_df_mp2_block(&mut cur) {
                            mpenergies.push(vec![hartree_to_ev(e_ha)]);
                        }
                        pos = cur.pos();
                    }
                }

                PAT_AUX_BASIS => {
                    in_aux_basis = true;
                }

                PAT_COMP_FUNC => {
                    if let Some(func) = parse_composite_functional(line) {
                        calc.functional = Some(func);
                    }
                }

                PAT_FUNC_COLON => {
                    if calc.functional.is_none() {
                        if let Some(func) = parse_after_colon_token(line, b"Functional:") {
                            calc.functional = Some(func);
                        }
                    }
                }

                PAT_BASIS_SET => {
                    if !in_aux_basis && (calc.basis_set.is_none() || basis_from_set) {
                        if let Some(basis) = parse_basis_set_line(line) {
                            calc.basis_set = Some(basis);
                            basis_from_set = false;
                        }
                    }
                }

                PAT_SET_BASIS => {
                    if calc.basis_set.is_none() {
                        if let Some(basis) = parse_set_basis_line(line) {
                            calc.basis_set = Some(basis);
                            basis_from_set = true;
                        }
                    }
                }

                PAT_FD_GRAD_FREQ => {
                    in_finite_difference = true;
                }

                PAT_GEOMETRY_IN => {
                    let is_bohr = contains_bytes(line, b"(in Bohr)")
                        || contains_bytes(line, b"(in bohr)")
                        || contains_bytes(line, b"(in a.u.)");
                    if let Some(c) = parse_key_eq_i32(line, b"charge") {
                        calc.charge = Some(c);
                    }
                    if let Some(mv) = parse_key_eq_i32(line, b"multiplicity") {
                        calc.mult = Some(mv);
                    }

                    let mut cur = ByteCursor::from_offset(bytes, next_line_start);
                    let (has_center, atoms, coords) = parse_geometry_block(&mut cur, is_bohr);
                    pos = cur.pos();

                    // Accept coordinates from `==> Geometry <==` or explicit `Center X Y Z`
                    // tables (or if no geometry has been captured yet). Skip un-evaluated
                    // optimizer next-step geometry echoes outside `==> Geometry <==`.
                    let accept =
                        section == Psi4Section::Geometry || has_center || atomcoords.is_empty();
                    if accept && !coords.is_empty() {
                        if calc.atomnos.is_none() && !atoms.is_empty() {
                            calc.natom = Some(atoms.len());
                            calc.atomnos = Some(atoms);
                        }
                        if atomcoords.is_empty()
                            || (!in_finite_difference && atomcoords.last() != Some(&coords))
                        {
                            atomcoords.push(coords);
                        }
                    }
                }

                PAT_CHARGE_EQ => {
                    if let Some(eq) = line.iter().position(|&b| b == b'=') {
                        if let Some(tok) = split_ws(&line[eq + 1..]).next() {
                            if let Some(c) = parse_i32(tok) {
                                calc.charge = Some(c);
                            }
                        }
                    }
                }

                PAT_MULT_EQ => {
                    if let Some(p) = find_bytes(line, b"Multiplicity =") {
                        if let Some(tok) = split_ws(&line[p + 14..]).next() {
                            if let Some(mv) = parse_i32(tok) {
                                calc.mult = Some(mv);
                            }
                        }
                    }
                }

                PAT_NBASIS_PLURAL => {
                    if !in_aux_basis {
                        if let Some(p) = find_bytes(line, b"Number of basis functions:") {
                            if let Some(tok) = split_ws(&line[p + 26..]).next() {
                                if let Some(nb) = parse_usize(tok) {
                                    calc.nbasis = Some(nb);
                                }
                            }
                        }
                    }
                }

                PAT_NBASIS_SINGULAR => {
                    if !in_aux_basis && calc.nbasis.is_none() {
                        if let Some(p) = find_bytes(line, b"Number of basis function:") {
                            if let Some(tok) = split_ws(&line[p + 25..]).next() {
                                if let Some(nb) = parse_usize(tok) {
                                    calc.nbasis = Some(nb);
                                }
                            }
                        }
                    }
                }

                PAT_NUM_BASIS_FUNC => {
                    if !in_aux_basis {
                        if let Some(tok) = split_ws(line).last() {
                            if let Some(nb) = parse_usize(tok) {
                                calc.nbasis = Some(nb);
                            }
                        }
                    }
                }

                PAT_ORBITAL_ENERGIES => {
                    let is_orb_hdr = contains_bytes(line, b"(a.u.)")
                        || contains_bytes(line, b"[Eh]")
                        || contains_bytes(line, b"[eV]");
                    if is_orb_hdr && !in_finite_difference {
                        let already_ev = contains_bytes(line, b"[eV]");
                        let mut cur = ByteCursor::from_offset(bytes, next_line_start);
                        if let Some((mo_e, h)) = parse_orbital_energies(&mut cur, already_ev) {
                            // Prefer Post-Iterations orbital tables; accept standalone blocks
                            // if we have not seen a Post-Iterations table yet.
                            if section == Psi4Section::PostIterations || moenergies.is_none() {
                                moenergies = Some(mo_e);
                                homos = Some(h);
                            }
                        }
                        pos = cur.pos();
                    }
                }

                PAT_FINAL_ENERGY => {
                    if !in_finite_difference {
                        let trimmed = trim_ascii(line);
                        if trimmed.starts_with(b"@") || section == Psi4Section::PostIterations {
                            if let Some(p) = find_bytes(line, b"Final Energy:") {
                                if let Some(tok) = split_ws(&line[p + 13..]).next() {
                                    if let Some(ha) = parse_fortran_f64(tok) {
                                        scf_final_energies.push(hartree_to_ev(ha));
                                    }
                                }
                            }
                        }
                    }
                }

                PAT_TOTAL_ENERGY_EQ => {
                    if !in_finite_difference {
                        let trimmed = trim_ascii(line);
                        if trimmed.starts_with(b"Total Energy =") {
                            if let Some(eq) = trimmed.iter().position(|&b| b == b'=') {
                                if let Some(tok) = split_ws(&trimmed[eq + 1..]).next() {
                                    if let Some(ha) = parse_fortran_f64(tok) {
                                        scf_fallback_energies.push(hartree_to_ev(ha));
                                    }
                                }
                            }
                        }
                    }
                }

                PAT_DF_MP2_ENERGIES => {
                    if !contains_bytes(line, b"SCS-MP2") {
                        let mut cur = ByteCursor::from_offset(bytes, next_line_start);
                        if let Some(e_ha) = parse_df_mp2_block(&mut cur) {
                            mpenergies.push(vec![hartree_to_ev(e_ha)]);
                        }
                        pos = cur.pos();
                    }
                }

                PAT_MP2_TOTAL => {
                    let trimmed = trim_ascii(line);
                    if trimmed.starts_with(b"MP2 Total Energy")
                        || trimmed.starts_with(b"* MP2 Total Energy")
                    {
                        if let Some(ha) = parse_last_energy_number(trimmed) {
                            mpenergies.push(vec![hartree_to_ev(ha)]);
                        }
                    }
                }

                PAT_CCSD_TOTAL => {
                    let trimmed = trim_ascii(line);
                    if (trimmed.starts_with(b"* CCSD total energy")
                        || trimmed.starts_with(b"CCSD total energy"))
                        && contains_bytes(trimmed, b"=")
                    {
                        if let Some(ha) = parse_last_energy_number(trimmed) {
                            ccenergies.push(hartree_to_ev(ha));
                            last_cc_was_ccsd = true;
                        }
                    }
                }

                PAT_CCSDT_TOTAL => {
                    let trimmed = trim_ascii(line);
                    if (trimmed.starts_with(b"* CCSD(T) total energy")
                        || trimmed.starts_with(b"CCSD(T) total energy"))
                        && contains_bytes(trimmed, b"=")
                    {
                        if let Some(ha) = parse_last_energy_number(trimmed) {
                            let ev = hartree_to_ev(ha);
                            if last_cc_was_ccsd {
                                if let Some(last) = ccenergies.last_mut() {
                                    *last = ev;
                                } else {
                                    ccenergies.push(ev);
                                }
                                last_cc_was_ccsd = false;
                            } else {
                                ccenergies.push(ev);
                            }
                        }
                    }
                }

                PAT_TOTAL_GRADIENT => {
                    let trimmed = trim_ascii(line);
                    if trimmed == b"-Total Gradient:"
                        || trimmed == b"Total Gradient:"
                        || (trimmed.starts_with(b"## Total Gradient") && trimmed.ends_with(b"##"))
                    {
                        let mut cur = ByteCursor::from_offset(bytes, next_line_start);
                        let g = parse_gradient_block(&mut cur);
                        if !g.is_empty() {
                            grads.push(g);
                        }
                        pos = cur.pos();
                    }
                }

                PAT_FD_GRADIENT => {
                    let trimmed = trim_ascii(line);
                    if trimmed.starts_with(b"## F-D gradient") {
                        let mut cur = ByteCursor::from_offset(bytes, next_line_start);
                        let g = parse_gradient_block(&mut cur);
                        if !g.is_empty() {
                            grads.push(g);
                        }
                        pos = cur.pos();
                    }
                }

                PAT_S2_OBS => {
                    if let Some(p) = find_bytes(line, b"S^2 Observed") {
                        if let Some(v) = parse_number_after_sep(&line[p + 12..]) {
                            calc.s2 = Some(v);
                        }
                    }
                }

                PAT_S2_ANGLE => {
                    if let Some(p) = find_bytes(line, b"<S^2>") {
                        if let Some(v) = parse_number_after_sep(&line[p + 5..]) {
                            calc.s2 = Some(v);
                        }
                    }
                }

                PAT_MULLIKEN | PAT_LOWDIN | PAT_MBIS => {
                    let trimmed = trim_ascii(line);
                    let scheme = if pat == PAT_MULLIKEN && trimmed.starts_with(b"Mulliken Charges")
                    {
                        Some("mulliken")
                    } else if pat == PAT_LOWDIN && trimmed.starts_with(b"Lowdin Charges") {
                        Some("lowdin")
                    } else if pat == PAT_MBIS && trimmed.starts_with(b"MBIS Charges") {
                        Some("mbis")
                    } else {
                        None
                    };
                    if let Some(name) = scheme {
                        let mut cur = ByteCursor::from_offset(bytes, next_line_start);
                        let charges = parse_charges_block(&mut cur);
                        if !charges.is_empty() {
                            calc.atomcharges.insert(name.to_string(), charges);
                        }
                        pos = cur.pos();
                    }
                }

                PAT_DIPOLE_MOMENT => {
                    let trimmed = trim_ascii(line);
                    if trimmed.starts_with(b"Dipole Moment:") {
                        let is_debye =
                            contains_bytes(trimmed, b"[D]") || contains_bytes(trimmed, b"(Debye)");
                        let is_au = contains_bytes(trimmed, b"(a.u.)")
                            || contains_bytes(trimmed, b"[e a0]");
                        if is_debye || is_au {
                            let mut cur = ByteCursor::from_offset(bytes, next_line_start);
                            if let Some(xyz) = parse_dipole_xyz_line(&mut cur) {
                                let dip = if is_debye {
                                    xyz
                                } else {
                                    [
                                        au_to_debye(xyz[0]),
                                        au_to_debye(xyz[1]),
                                        au_to_debye(xyz[2]),
                                    ]
                                };
                                calc.dipole = Some(dip);
                            }
                            pos = cur.pos();
                        }
                    }
                }

                PAT_MULTIPOLE_MOMENTS => {
                    if trim_ascii(line) == b"Multipole Moments:" {
                        let mut cur = ByteCursor::from_offset(bytes, next_line_start);
                        if let Some(dip_debye) = parse_multipole_dipole(&mut cur) {
                            calc.dipole = Some(dip_debye);
                        }
                        pos = cur.pos();
                    }
                }

                PAT_OLD_FREQ_HDR => {
                    if trim_ascii(line) == b"Irrep      Harmonic Frequency" {
                        let mut cur = ByteCursor::from_offset(bytes, next_line_start);
                        let (freqs, disps) = parse_old_harmonic_analysis(&mut cur);
                        if !freqs.is_empty() {
                            vibfreqs = freqs;
                            vibirs.clear();
                            vibdisps = disps;
                        }
                        pos = cur.pos();
                    }
                }

                PAT_NEW_FREQ_ROW => {
                    // Fallback when a log contains `Freq [cm^-1]` blocks without a preceding
                    // `==> Harmonic Vibrational Analysis <==` banner.
                    let mut cur = ByteCursor::from_offset(bytes, next_line_start);
                    let (freqs, irs, disps) = parse_single_new_vib_block(line, &mut cur);
                    if !freqs.is_empty() {
                        vibfreqs.extend(freqs);
                        vibirs.extend(irs);
                        vibdisps.extend(disps);
                    }
                    pos = cur.pos();
                }

                PAT_TEMPERATURE => {
                    if trim_ascii(line).starts_with(b"Temperature:")
                        && (contains_bytes(line, b"[K]") || contains_bytes(line, b" K"))
                    {
                        if let Some(p) = find_bytes(line, b"Temperature:") {
                            if let Some(tok) = split_ws(&line[p + 12..]).next() {
                                if let Some(t) = parse_fortran_f64(tok) {
                                    calc.temperature = Some(t);
                                }
                            }
                        }
                    }
                }

                PAT_PRESSURE => {
                    if trim_ascii(line).starts_with(b"Pressure:") {
                        if let Some(p) = find_bytes(line, b"Pressure:") {
                            if let Some(tok) = split_ws(&line[p + 9..]).next() {
                                if let Some(val) = parse_fortran_f64(tok) {
                                    if contains_bytes(line, b"[Pa]") {
                                        calc.pressure = Some(val / ATM_TO_PA);
                                    } else if contains_bytes(line, b"[atm]") {
                                        calc.pressure = Some(val);
                                    }
                                }
                            }
                        }
                    }
                }

                PAT_TRANSLATIONAL_S => {
                    if let Some(p_idx) = find_bytes(line, b"P =") {
                        let rest = &line[p_idx + 3..];
                        if let Some(tok) = split_ws(rest).next() {
                            if let Some(val) = parse_fortran_f64(tok) {
                                if contains_bytes(rest, b"[Pa]") {
                                    calc.pressure = Some(val / ATM_TO_PA);
                                } else if contains_bytes(rest, b"[atm]") {
                                    calc.pressure = Some(val);
                                }
                            }
                        }
                    }
                }

                PAT_TOTAL_S => {
                    let trimmed = trim_ascii(line);
                    if trimmed.starts_with(b"Total S ") {
                        if let Some(meh_k) = parse_value_before_unit(trimmed, b"[mEh/K]") {
                            calc.entropy = Some(meh_k * 1.0e-3);
                        } else if let Some(eh_k) = parse_value_before_unit(trimmed, b"[Eh/K]") {
                            calc.entropy = Some(eh_k);
                        } else if let Some(cal_k) =
                            parse_value_before_unit(trimmed, b"[cal/(mol K)]")
                        {
                            calc.entropy = Some(cal_k * CAL_MOL_K_TO_HARTREE_K);
                        }
                    }
                }

                PAT_VIB_ZPE => {
                    if let Some(eh) = parse_value_before_unit(line, b"[Eh]") {
                        calc.zpve = Some(eh);
                    }
                }

                PAT_TOTAL_H => {
                    if let Some(t) = parse_value_before_unit(line, b"[K]") {
                        calc.temperature = Some(t);
                    }
                    if let Some(eh) = parse_value_before_unit(line, b"[Eh]") {
                        calc.enthalpy = Some(eh);
                    }
                }

                PAT_TOTAL_G => {
                    if let Some(t) = parse_value_before_unit(line, b"[K]") {
                        calc.temperature = Some(t);
                    }
                    if let Some(eh) = parse_value_before_unit(line, b"[Eh]") {
                        calc.freeenergy = Some(eh);
                    }
                }

                PAT_OPT_COMPLETE => {
                    calc.optdone = Some(true);
                }

                PAT_OPT_DID_NOT_CONV | PAT_OPT_COULD_NOT_CONV => {
                    calc.optdone = Some(false);
                }

                PAT_WALL_TIME_EXEC => {
                    if let Some(p) = find_bytes(line, b"Psi4 wall time for execution:") {
                        if let Some(secs) = parse_hms_duration(&line[p + 29..]) {
                            calc.wall_time_s = Some(secs);
                            has_exact_wall_time = true;
                        }
                    }
                }

                PAT_WALL_TIME_EQ_LOWER | PAT_WALL_TIME_EQ_TITLE => {
                    if !has_exact_wall_time {
                        if let Some(eq) = line.iter().position(|&b| b == b'=') {
                            if let Some(tok) = split_ws(&line[eq + 1..]).next() {
                                if let Some(secs) = parse_fortran_f64(tok) {
                                    calc.wall_time_s = Some(secs);
                                }
                            }
                        }
                    }
                }

                PAT_TOTAL_TIME_HDR => {
                    if !has_exact_wall_time && trim_ascii(line) == b"Total time:" {
                        let mut cur = ByteCursor::from_offset(bytes, next_line_start);
                        for _ in 0..4 {
                            let line_pos = cur.pos();
                            let Some(tl) = cur.next_line() else {
                                break;
                            };
                            let tr = trim_ascii(tl);
                            if tr.starts_with(b"total time") {
                                if let Some(eq) = tr.iter().position(|&b| b == b'=') {
                                    if let Some(tok) = split_ws(&tr[eq + 1..]).next() {
                                        if let Some(secs) = parse_fortran_f64(tok) {
                                            calc.wall_time_s = Some(secs);
                                        }
                                    }
                                }
                                break;
                            }
                            if !tr.starts_with(b"user time") && !tr.starts_with(b"system time") {
                                cur.set_pos(line_pos);
                                break;
                            }
                        }
                        pos = cur.pos();
                    }
                }

                PAT_EXIT_SUCCESS | PAT_EXIT_BEER => {
                    calc.success = true;
                }

                _ => {}
            }
        }

        // Finalize collected fields.
        if !atomcoords.is_empty() {
            calc.atomcoords = Some(atomcoords);
        }
        if !grads.is_empty() {
            calc.grads = Some(grads);
        }
        if !scf_final_energies.is_empty() {
            calc.scfenergies = Some(scf_final_energies);
        } else if !scf_fallback_energies.is_empty() {
            calc.scfenergies = Some(scf_fallback_energies);
        }
        if !mpenergies.is_empty() {
            calc.mpenergies = Some(mpenergies);
        }
        if !ccenergies.is_empty() {
            calc.ccenergies = Some(ccenergies);
        }
        if let Some(mo_e) = moenergies {
            if calc.nmo.is_none() {
                calc.nmo = mo_e.first().map(Vec::len);
            }
            calc.moenergies = Some(mo_e);
            calc.homos = homos;
        } else if calc.nmo.is_none() {
            calc.nmo = calc.nbasis;
        }
        if !vibfreqs.is_empty() {
            let n_modes = vibfreqs.len();
            calc.vibfreqs = Some(vibfreqs);
            if vibirs.len() == n_modes {
                calc.vibirs = Some(vibirs);
            }
            if vibdisps.len() == n_modes {
                calc.vibdisps = Some(vibdisps);
            }
        }

        Ok(calc)
    }
}

fn sniff_initial_version(bytes: &[u8], calc: &mut CalcData) {
    let mut cur = ByteCursor::new(bytes);
    for _ in 0..25 {
        let Some(line) = cur.next_line() else {
            break;
        };
        if let Some(ver) = parse_version_line(line) {
            calc.package_version = Some(ver);
            return;
        }
    }
}

fn parse_version_line(line: &[u8]) -> Option<String> {
    let mut toks = split_ws(line);
    let first = toks.next()?;
    if first == b"Psi4" || first == b"PSI4" || first == b"PSI" {
        let ver = toks.next()?;
        if ver.first().is_some_and(u8::is_ascii_digit) {
            return Some(String::from_utf8_lossy(ver).into_owned());
        }
    }
    None
}

fn parse_git_rev_line(line: &[u8]) -> Option<String> {
    let p = find_bytes(line, b"Git: Rev")?;
    let rest = trim_ascii(&line[p + 8..]);
    if rest.is_empty() {
        return None;
    }
    // Format: `{master} dbe9080` or `fa5960b375...`
    for tok in split_ws(rest) {
        if !tok.starts_with(b"{") && tok != b"dirty" {
            return Some(String::from_utf8_lossy(tok).into_owned());
        }
    }
    None
}

fn parse_composite_functional(line: &[u8]) -> Option<String> {
    // Format A (Psi4 <= 1.0): `=> B3LYP Composite Functional <=`
    // Format B (Psi4 >= 1.2): `=> Composite Functional: B3LYP <=`
    if let Some(p) = find_bytes(line, b"Composite Functional:") {
        let rest = &line[p + 21..];
        for tok in split_ws(rest) {
            if tok != b"<=" && tok != b"<==" {
                return Some(String::from_utf8_lossy(tok).into_owned());
            }
        }
    }
    if let Some(p) = find_bytes(line, b"Composite Functional") {
        let before = trim_ascii(&line[..p]);
        let before = before.strip_prefix(b"=>").map(trim_ascii).unwrap_or(before);
        if let Some(tok) = split_ws(before).last() {
            if !tok.is_empty() && tok != b"=>" {
                return Some(String::from_utf8_lossy(tok).into_owned());
            }
        }
    }
    None
}

fn parse_after_colon_token(line: &[u8], key: &[u8]) -> Option<String> {
    let p = find_bytes(line, key)?;
    let rest = trim_ascii(&line[p + key.len()..]);
    let tok = split_ws(rest).next()?;
    if tok.is_empty() || tok == b"<=" || tok == b"<==" {
        return None;
    }
    Some(String::from_utf8_lossy(tok).into_owned())
}

fn parse_basis_set_line(line: &[u8]) -> Option<String> {
    let trimmed = trim_ascii(line);
    if !trimmed.starts_with(b"Basis Set:") {
        return None;
    }
    let rest = trim_ascii(&trimmed[10..]);
    let tok = split_ws(rest).next()?;
    if tok.is_empty() || tok.starts_with(b"(") {
        return None;
    }
    let s = String::from_utf8_lossy(tok);
    let upper = s.to_ascii_uppercase();
    if upper.ends_with("-JKFIT") || upper.ends_with("-RI") || upper.ends_with("-MP2FIT") {
        return None;
    }
    Some(s.into_owned())
}

fn parse_set_basis_line(line: &[u8]) -> Option<String> {
    let trimmed = trim_ascii(line);
    if trimmed.starts_with(b"#") {
        return None;
    }
    let p = find_bytes(trimmed, b"set basis")?;
    let after = &trimmed[p + 9..];
    if after.first().is_none_or(|b| !b.is_ascii_whitespace()) {
        return None;
    }
    let tok = split_ws(after).next()?;
    let cleaned = tok.trim_ascii_matches(|b| matches!(b, b'\'' | b'"' | b',' | b';'));
    if cleaned.is_empty() {
        return None;
    }
    Some(String::from_utf8_lossy(cleaned).into_owned())
}

trait ByteSliceTrimExt {
    fn trim_ascii_matches<F: Fn(u8) -> bool>(&self, f: F) -> &[u8];
}

impl ByteSliceTrimExt for [u8] {
    fn trim_ascii_matches<F: Fn(u8) -> bool>(&self, f: F) -> &[u8] {
        let mut s = self;
        while let Some((&first, rest)) = s.split_first() {
            if f(first) {
                s = rest;
            } else {
                break;
            }
        }
        while let Some((&last, rest)) = s.split_last() {
            if f(last) {
                s = rest;
            } else {
                break;
            }
        }
        s
    }
}

fn parse_key_eq_i32(line: &[u8], key: &[u8]) -> Option<i32> {
    let p = find_bytes(line, key)?;
    let rest = &line[p + key.len()..];
    let eq = rest.iter().position(|&b| b == b'=')?;
    let tok = split_ws(&rest[eq + 1..]).next()?;
    let cleaned = tok.trim_ascii_matches(|b| matches!(b, b',' | b':' | b';'));
    parse_i32(cleaned)
}

fn parse_geometry_block(
    cur: &mut ByteCursor<'_>,
    is_bohr: bool,
) -> (bool, Vec<i32>, Vec<[f64; 3]>) {
    let mut has_center = false;
    let mut atoms = Vec::new();
    let mut coords = Vec::new();

    // Skip blank lines and optional `Center  X  Y  Z  [Mass]` header + dashes.
    for _ in 0..4 {
        let start = cur.pos();
        let Some(l) = cur.next_line() else {
            return (has_center, atoms, coords);
        };
        let t = trim_ascii(l);
        if t.is_empty() {
            continue;
        }
        if t.starts_with(b"Center") {
            has_center = true;
            // Skip separator dashes line if present.
            let dash_start = cur.pos();
            if let Some(dl) = cur.next_line() {
                if !trim_ascii(dl).starts_with(b"---") {
                    cur.set_pos(dash_start);
                }
            }
            break;
        }
        cur.set_pos(start);
        break;
    }

    while let Some(l) = cur.peek_line() {
        let t = trim_ascii(l);
        if t.is_empty() {
            cur.next_line();
            break;
        }
        let toks: Vec<&[u8]> = split_ws(t).collect();
        if toks.len() < 4 || toks.len() > 6 {
            break;
        }
        let sym_raw = toks[0];
        let valid_sym = sym_raw
            .first()
            .is_some_and(|&b| b.is_ascii_alphabetic() || b == b'@');
        if !valid_sym {
            break;
        }
        let (Some(x), Some(y), Some(z)) = (
            parse_fortran_f64(toks[1]),
            parse_fortran_f64(toks[2]),
            parse_fortran_f64(toks[3]),
        ) else {
            break;
        };
        cur.next_line();

        let sym_str = String::from_utf8_lossy(sym_raw);
        let z_num = if sym_str.starts_with('@') || sym_str.starts_with("Gh(") {
            0
        } else {
            symbol_to_atomic_number(&sym_str).unwrap_or(0)
        };
        atoms.push(z_num);
        if is_bohr {
            coords.push([
                bohr_to_angstrom(x),
                bohr_to_angstrom(y),
                bohr_to_angstrom(z),
            ]);
        } else {
            coords.push([x, y, z]);
        }
    }

    (has_center, atoms, coords)
}

fn parse_pre_iterations_table(cur: &mut ByteCursor<'_>) -> Option<(usize, usize)> {
    let mut saw_irrep_hdr = false;
    let mut result = None;

    for _ in 0..32 {
        let start = cur.pos();
        let Some(l) = cur.next_line() else {
            break;
        };
        let t = trim_ascii(l);
        if t.starts_with(b"==>") {
            cur.set_pos(start);
            break;
        }
        if contains_bytes(t, b"Irrep") && contains_bytes(t, b"Nso") && contains_bytes(t, b"Nmo") {
            saw_irrep_hdr = true;
            continue;
        }
        if saw_irrep_hdr && t.starts_with(b"Total") {
            let toks: Vec<&[u8]> = split_ws(t).collect();
            if toks.len() >= 3 {
                if let (Some(nso), Some(nmo)) = (parse_usize(toks[1]), parse_usize(toks[2])) {
                    result = Some((nso, nmo));
                    break;
                }
            }
        }
    }

    result
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OrbGroup {
    None,
    DoublyOcc,
    SinglyOcc,
    Virtual,
    AlphaOcc,
    AlphaVirt,
    BetaOcc,
    BetaVirt,
}

fn parse_orbital_energies(
    cur: &mut ByteCursor<'_>,
    already_ev: bool,
) -> Option<(Vec<Vec<f64>>, Vec<i32>)> {
    let mut group = OrbGroup::None;
    let mut docc: Vec<f64> = Vec::new();
    let mut socc: Vec<f64> = Vec::new();
    let mut virt: Vec<f64> = Vec::new();
    let mut a_occ: Vec<f64> = Vec::new();
    let mut a_virt: Vec<f64> = Vec::new();
    let mut b_occ: Vec<f64> = Vec::new();
    let mut b_virt: Vec<f64> = Vec::new();

    let mut saw_socc = false;
    let mut saw_unrestricted = false;

    loop {
        let start = cur.pos();
        let Some(line) = cur.next_line() else {
            break;
        };
        let t = trim_ascii(line);
        if t.is_empty() || t.starts_with(b"---") {
            continue;
        }
        if t.starts_with(b"Final Occupation")
            || t.starts_with(b"Energy converged")
            || t.starts_with(b"@")
            || t.starts_with(b"==>")
            || t.starts_with(b"=>")
        {
            cur.set_pos(start);
            break;
        }

        if t.eq_ignore_ascii_case(b"Doubly Occupied:") {
            group = OrbGroup::DoublyOcc;
            continue;
        }
        if t.eq_ignore_ascii_case(b"Singly Occupied:") {
            group = OrbGroup::SinglyOcc;
            saw_socc = true;
            continue;
        }
        if t.eq_ignore_ascii_case(b"Virtual:") {
            group = OrbGroup::Virtual;
            continue;
        }
        if t.eq_ignore_ascii_case(b"Alpha Occupied:") {
            group = OrbGroup::AlphaOcc;
            saw_unrestricted = true;
            continue;
        }
        if t.eq_ignore_ascii_case(b"Alpha Virtual:") {
            group = OrbGroup::AlphaVirt;
            saw_unrestricted = true;
            continue;
        }
        if t.eq_ignore_ascii_case(b"Beta Occupied:") {
            group = OrbGroup::BetaOcc;
            saw_unrestricted = true;
            continue;
        }
        if t.eq_ignore_ascii_case(b"Beta Virtual:") {
            group = OrbGroup::BetaVirt;
            saw_unrestricted = true;
            continue;
        }

        if group == OrbGroup::None {
            cur.set_pos(start);
            break;
        }

        let target = match group {
            OrbGroup::DoublyOcc => &mut docc,
            OrbGroup::SinglyOcc => &mut socc,
            OrbGroup::Virtual => &mut virt,
            OrbGroup::AlphaOcc => &mut a_occ,
            OrbGroup::AlphaVirt => &mut a_virt,
            OrbGroup::BetaOcc => &mut b_occ,
            OrbGroup::BetaVirt => &mut b_virt,
            OrbGroup::None => unreachable!(),
        };

        let toks: Vec<&[u8]> = split_ws(t).collect();
        if toks.len() < 2 || toks.len() % 2 != 0 {
            cur.set_pos(start);
            break;
        }
        let mut parsed_any = false;
        for pair in toks.chunks_exact(2) {
            if let Some(val) = parse_fortran_f64(pair[1]) {
                let ev = if already_ev { val } else { hartree_to_ev(val) };
                target.push(ev);
                parsed_any = true;
            }
        }
        if !parsed_any {
            cur.set_pos(start);
            break;
        }
    }

    if saw_unrestricted {
        let a_homo = a_occ.len() as i32 - 1;
        let b_homo = b_occ.len() as i32 - 1;
        let mut alpha = a_occ;
        alpha.extend(a_virt);
        alpha.sort_by(f64::total_cmp);
        let mut beta = b_occ;
        beta.extend(b_virt);
        beta.sort_by(f64::total_cmp);
        if alpha.is_empty() && beta.is_empty() {
            return None;
        }
        Some((vec![alpha, beta], vec![a_homo, b_homo]))
    } else if saw_socc {
        let a_homo = (docc.len() + socc.len()) as i32 - 1;
        let b_homo = docc.len() as i32 - 1;
        let mut all = docc;
        all.extend(socc);
        all.extend(virt);
        all.sort_by(f64::total_cmp);
        if all.is_empty() {
            return None;
        }
        Some((vec![all], vec![a_homo, b_homo]))
    } else {
        let homo = docc.len() as i32 - 1;
        let mut all = docc;
        all.extend(virt);
        all.sort_by(f64::total_cmp);
        if all.is_empty() {
            return None;
        }
        Some((vec![all], vec![homo]))
    }
}

fn parse_df_mp2_block(cur: &mut ByteCursor<'_>) -> Option<f64> {
    for _ in 0..16 {
        let start = cur.pos();
        let Some(l) = cur.next_line() else {
            break;
        };
        let t = trim_ascii(l);
        if contains_bytes(t, b"DF-SCS-MP2") || t.starts_with(b"==>") {
            cur.set_pos(start);
            break;
        }
        if t.starts_with(b"Total Energy") && contains_bytes(t, b"=") {
            if let Some(eq) = t.iter().position(|&b| b == b'=') {
                if let Some(tok) = split_ws(&t[eq + 1..]).next() {
                    if let Some(ha) = parse_fortran_f64(tok) {
                        return Some(ha);
                    }
                }
            }
        }
    }
    None
}

fn parse_last_energy_number(line: &[u8]) -> Option<f64> {
    let sep = line
        .iter()
        .rposition(|&b| b == b'=' || b == b':')
        .unwrap_or(0);
    for tok in split_ws(&line[sep + 1..]) {
        if let Some(v) = parse_fortran_f64(tok) {
            return Some(v);
        }
    }
    None
}

fn parse_number_after_sep(slice: &[u8]) -> Option<f64> {
    let rest = if let Some(p) = slice.iter().position(|&b| b == b':' || b == b'=') {
        &slice[p + 1..]
    } else {
        slice
    };
    for tok in split_ws(rest) {
        if let Some(v) = parse_fortran_f64(tok) {
            return Some(v);
        }
    }
    None
}

fn parse_gradient_block(cur: &mut ByteCursor<'_>) -> Vec<[f64; 3]> {
    let mut grad = Vec::new();
    let mut started = false;

    for _ in 0..8 {
        let start = cur.pos();
        let Some(l) = cur.next_line() else {
            return grad;
        };
        let t = trim_ascii(l);
        if t.is_empty()
            || t.starts_with(b"Atom")
            || t.starts_with(b"---")
            || t.starts_with(b"Irrep:")
        {
            continue;
        }
        let toks: Vec<&[u8]> = split_ws(t).collect();
        if toks.len() == 4
            && parse_usize(toks[0]).is_some()
            && parse_fortran_f64(toks[1]).is_some()
            && parse_fortran_f64(toks[2]).is_some()
            && parse_fortran_f64(toks[3]).is_some()
        {
            cur.set_pos(start);
            started = true;
            break;
        }
        // Matrix column header line like `1   2   3` (3 tokens): skip and keep looking.
        if toks.len() == 3 && toks.iter().all(|tk| parse_usize(tk).is_some()) {
            continue;
        }
        cur.set_pos(start);
        return grad;
    }

    if !started {
        return grad;
    }

    while let Some(l) = cur.peek_line() {
        let t = trim_ascii(l);
        if t.is_empty() {
            cur.next_line();
            break;
        }
        let toks: Vec<&[u8]> = split_ws(t).collect();
        if toks.len() != 4 || parse_usize(toks[0]).is_none() {
            break;
        }
        let (Some(gx), Some(gy), Some(gz)) = (
            parse_fortran_f64(toks[1]),
            parse_fortran_f64(toks[2]),
            parse_fortran_f64(toks[3]),
        ) else {
            break;
        };
        cur.next_line();
        grad.push([gx, gy, gz]);
    }

    grad
}

fn parse_charges_block(cur: &mut ByteCursor<'_>) -> Vec<f64> {
    let mut charges = Vec::new();

    // Advance to column header `Center  Symbol  ...  Total`.
    let mut found_hdr = false;
    for _ in 0..5 {
        let start = cur.pos();
        let Some(l) = cur.next_line() else {
            return charges;
        };
        let t = trim_ascii(l);
        if contains_bytes(t, b"Center") && contains_bytes(t, b"Symbol") {
            found_hdr = true;
            break;
        }
        if t.is_empty() {
            continue;
        }
        cur.set_pos(start);
        return charges;
    }

    if !found_hdr {
        return charges;
    }

    while let Some(l) = cur.peek_line() {
        let t = trim_ascii(l);
        if t.is_empty() {
            cur.next_line();
            break;
        }
        let toks: Vec<&[u8]> = split_ws(t).collect();
        if toks.len() < 4 || parse_usize(toks[0]).is_none() {
            break;
        }
        let Some(total_q) = toks.last().and_then(|tk| parse_fortran_f64(tk)) else {
            break;
        };
        cur.next_line();
        charges.push(total_q);
    }

    charges
}

fn parse_dipole_xyz_line(cur: &mut ByteCursor<'_>) -> Option<[f64; 3]> {
    for _ in 0..2 {
        let start = cur.pos();
        let l = cur.next_line()?;
        let t = trim_ascii(l);
        if t.is_empty() {
            continue;
        }
        let toks: Vec<&[u8]> = split_ws(t).collect();
        let mut x = None;
        let mut y = None;
        let mut z = None;
        let mut i = 0;
        while i + 1 < toks.len() {
            if toks[i] == b"X:" {
                x = parse_fortran_f64(toks[i + 1]);
                i += 2;
            } else if toks[i] == b"Y:" {
                y = parse_fortran_f64(toks[i + 1]);
                i += 2;
            } else if toks[i] == b"Z:" {
                z = parse_fortran_f64(toks[i + 1]);
                i += 2;
            } else {
                i += 1;
            }
        }
        if let (Some(dx), Some(dy), Some(dz)) = (x, y, z) {
            return Some([dx, dy, dz]);
        }
        cur.set_pos(start);
        return None;
    }
    None
}

fn parse_multipole_dipole(cur: &mut ByteCursor<'_>) -> Option<[f64; 3]> {
    let mut dx = None;
    let mut dy = None;
    let mut dz = None;

    for _ in 0..20 {
        let start = cur.pos();
        let Some(l) = cur.next_line() else {
            break;
        };
        let t = trim_ascii(l);
        if t.starts_with(b"L = 2") || t.starts_with(b"Quadrupole") {
            cur.set_pos(start);
            break;
        }
        if t.starts_with(b"Dipole X") {
            dx = split_ws(t).last().and_then(parse_fortran_f64);
        } else if t.starts_with(b"Dipole Y") {
            dy = split_ws(t).last().and_then(parse_fortran_f64);
        } else if t.starts_with(b"Dipole Z") {
            dz = split_ws(t).last().and_then(parse_fortran_f64);
            break;
        }
    }

    match (dx, dy, dz) {
        (Some(x), Some(y), Some(z)) => Some([au_to_debye(x), au_to_debye(y), au_to_debye(z)]),
        _ => None,
    }
}

fn parse_vibfreq_token(tok: &[u8]) -> Option<f64> {
    if let Some(stripped) = tok.strip_suffix(b"i") {
        parse_fortran_f64(stripped).map(|v| -v)
    } else {
        parse_fortran_f64(tok)
    }
}

fn parse_old_harmonic_analysis(cur: &mut ByteCursor<'_>) -> (Vec<f64>, Vec<Vec<[f64; 3]>>) {
    let mut freqs = Vec::new();
    let mut disps = Vec::new();

    // Skip `(cm-1)` and dashed separator lines.
    for _ in 0..4 {
        let Some(l) = cur.next_line() else {
            return (freqs, disps);
        };
        if trim_ascii(l).starts_with(b"---") {
            break;
        }
    }

    // Read `Irrep   Frequency` rows until dashed separator.
    while let Some(l) = cur.next_line() {
        let t = trim_ascii(l);
        if t.starts_with(b"---") {
            break;
        }
        let toks: Vec<&[u8]> = split_ws(t).collect();
        if toks.len() >= 2 {
            if let Some(f) = parse_vibfreq_token(toks[1]) {
                freqs.push(f);
            }
        }
    }

    if freqs.is_empty() {
        return (freqs, disps);
    }

    // Advance to `Normal Modes` section and read displacement tables.
    let mut found_modes = false;
    for _ in 0..10 {
        let start = cur.pos();
        let Some(l) = cur.next_line() else {
            return (freqs, disps);
        };
        if contains_bytes(l, b"Normal Modes") {
            found_modes = true;
            break;
        }
        if trim_ascii(l).starts_with(b"==>") {
            cur.set_pos(start);
            return (freqs, disps);
        }
    }
    if !found_modes {
        return (freqs, disps);
    }

    for _ in 0..freqs.len() {
        // Find `Frequency:` line.
        let mut saw_freq = false;
        while let Some(l) = cur.peek_line() {
            let t = trim_ascii(l);
            if t.starts_with(b"Frequency:") {
                cur.next_line();
                saw_freq = true;
                break;
            }
            if t.starts_with(b"==>") || t.starts_with(b"***") {
                return (freqs, disps);
            }
            cur.next_line();
        }
        if !saw_freq {
            break;
        }

        // Advance past `Force constant:` and `X  Y  Z  mass` header.
        let mut saw_xyz_hdr = false;
        for _ in 0..5 {
            let Some(l) = cur.next_line() else {
                break;
            };
            if contains_bytes(l, b"X") && contains_bytes(l, b"mass") {
                saw_xyz_hdr = true;
                break;
            }
        }
        if !saw_xyz_hdr {
            break;
        }

        let mut mode_disps = Vec::new();
        while let Some(l) = cur.peek_line() {
            let t = trim_ascii(l);
            if t.is_empty() {
                cur.next_line();
                break;
            }
            let toks: Vec<&[u8]> = split_ws(t).collect();
            if toks.len() < 4 {
                break;
            }
            let (Some(dx), Some(dy), Some(dz)) = (
                parse_fortran_f64(toks[1]),
                parse_fortran_f64(toks[2]),
                parse_fortran_f64(toks[3]),
            ) else {
                break;
            };
            cur.next_line();
            mode_disps.push([dx, dy, dz]);
        }
        if !mode_disps.is_empty() {
            disps.push(mode_disps);
        }
    }

    (freqs, disps)
}

fn parse_new_harmonic_analysis(
    cur: &mut ByteCursor<'_>,
) -> (Vec<f64>, Vec<f64>, Vec<Vec<[f64; 3]>>) {
    let mut freqs = Vec::new();
    let mut irs = Vec::new();
    let mut disps = Vec::new();

    // Advance to the first `Vibration` block header.
    loop {
        let start = cur.pos();
        let Some(l) = cur.next_line() else {
            return (freqs, irs, disps);
        };
        let t = trim_ascii(l);
        if t.starts_with(b"==>") {
            cur.set_pos(start);
            return (freqs, irs, disps);
        }
        if t.starts_with(b"Vibration ") || t.starts_with(b"Vibration\t") {
            cur.set_pos(start);
            break;
        }
    }

    // Parse consecutive `Vibration` blocks.
    while let Some(l) = cur.peek_line() {
        let t = trim_ascii(l);
        if t.is_empty() {
            cur.next_line();
            continue;
        }
        if !t.starts_with(b"Vibration ") && !t.starts_with(b"Vibration\t") {
            break;
        }
        cur.next_line();

        // Next line must be `Freq [cm^-1]`.
        let Some(freq_line) = cur.next_line() else {
            break;
        };
        if !contains_bytes(freq_line, b"Freq") {
            break;
        }
        let (f_blk, ir_blk, d_blk) = parse_single_new_vib_block(freq_line, cur);
        freqs.extend(f_blk);
        irs.extend(ir_blk);
        disps.extend(d_blk);
    }

    (freqs, irs, disps)
}

fn parse_single_new_vib_block(
    freq_line: &[u8],
    cur: &mut ByteCursor<'_>,
) -> (Vec<f64>, Vec<f64>, Vec<Vec<[f64; 3]>>) {
    let mut freqs = Vec::new();
    let mut irs = Vec::new();

    let after_freq = if let Some(p) = find_bytes(freq_line, b"]") {
        &freq_line[p + 1..]
    } else if let Some(p) = find_bytes(freq_line, b"Freq") {
        &freq_line[p + 4..]
    } else {
        freq_line
    };
    for tok in split_ws(after_freq) {
        if let Some(f) = parse_vibfreq_token(tok) {
            freqs.push(f);
        }
    }
    let n = freqs.len();
    if n == 0 {
        return (freqs, irs, Vec::new());
    }

    // Read metadata lines until the dashed separator before atomic displacements.
    let mut saw_dashes = false;
    for _ in 0..16 {
        let start = cur.pos();
        let Some(l) = cur.next_line() else {
            break;
        };
        let t = trim_ascii(l);
        if t.starts_with(b"---") {
            saw_dashes = true;
            break;
        }
        if t.starts_with(b"IR activ") {
            let after_ir = if let Some(p) = find_bytes(t, b"]") {
                &t[p + 1..]
            } else {
                &t[8..]
            };
            for tok in split_ws(after_ir) {
                if let Some(v) = parse_fortran_f64(tok) {
                    irs.push(v);
                }
            }
        } else if t.starts_with(b"==>") || t.starts_with(b"Vibration ") {
            cur.set_pos(start);
            break;
        }
    }

    let mut disps: Vec<Vec<[f64; 3]>> = Vec::new();
    if saw_dashes {
        let mut modes: Vec<Vec<[f64; 3]>> = vec![Vec::new(); n];
        while let Some(l) = cur.peek_line() {
            let t = trim_ascii(l);
            if t.is_empty() {
                cur.next_line();
                break;
            }
            let toks: Vec<&[u8]> = split_ws(t).collect();
            if toks.len() < 3 * n + 2 || parse_usize(toks[0]).is_none() {
                break;
            }
            let base = toks.len() - 3 * n;
            let mut row_vals = Vec::with_capacity(3 * n);
            let mut ok = true;
            for &tk in &toks[base..] {
                if let Some(v) = parse_fortran_f64(tk) {
                    row_vals.push(v);
                } else {
                    ok = false;
                    break;
                }
            }
            if !ok {
                break;
            }
            cur.next_line();
            for (i, mode) in modes.iter_mut().enumerate() {
                mode.push([row_vals[3 * i], row_vals[3 * i + 1], row_vals[3 * i + 2]]);
            }
        }
        if modes.iter().all(|m| !m.is_empty()) {
            disps = modes;
        }
    }

    (freqs, irs, disps)
}

fn parse_value_before_unit(line: &[u8], unit: &[u8]) -> Option<f64> {
    let p = find_bytes(line, unit)?;
    let before = trim_ascii(&line[..p]);
    let tok = split_ws(before).last()?;
    parse_fortran_f64(tok)
}

fn parse_hms_duration(raw: &[u8]) -> Option<f64> {
    let trimmed = trim_ascii(raw);
    if trimmed.is_empty() {
        return None;
    }
    let mut total = 0.0f64;
    let rest = if let Some(d_pos) = find_bytes(trimmed, b"day") {
        if let Some(d_tok) = split_ws(&trimmed[..d_pos]).last() {
            total += parse_fortran_f64(d_tok)? * 86_400.0;
        }
        let after = &trimmed[d_pos..];
        let comma = after.iter().position(|&b| b == b',')?;
        trim_ascii(&after[comma + 1..])
    } else {
        trimmed
    };
    let time_tok = split_ws(rest).next()?;
    let parts: Vec<&[u8]> = time_tok.split(|&b| b == b':').collect();
    match parts.len() {
        3 => {
            let h = parse_fortran_f64(parts[0])?;
            let m = parse_fortran_f64(parts[1])?;
            let s = parse_fortran_f64(parts[2])?;
            Some(total + h * 3600.0 + m * 60.0 + s)
        }
        2 => {
            let m = parse_fortran_f64(parts[0])?;
            let s = parse_fortran_f64(parts[1])?;
            Some(total + m * 60.0 + s)
        }
        1 => parse_fortran_f64(parts[0]).map(|s| total + s),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constants::HARTREE_TO_EV;

    const SYNTHETIC_PSI4_OPT_FREQ: &str = r#"
    -----------------------------------------------------------------------
          Psi4: An Open-Source Ab Initio Electronic Structure Package
                              Psi4 1.8.2 release

                          Git: Rev {HEAD} a1b2c3d
    -----------------------------------------------------------------------

  ==> Geometry <==

    Molecular point group: c2v
    Full point group: C2v

    Geometry (in Angstrom), charge = 0, multiplicity = 1:

       Center              X                  Y                   Z               Mass
    ------------   -----------------  -----------------  -----------------  -----------------
         O            0.000000000000     0.000000000000    -0.065587000000    15.994914619570
         H            0.000000000000    -0.757136000000     0.520545000000     1.007825032230
         H            0.000000000000     0.757136000000     0.520545000000     1.007825032230

  Charge       = 0
  Multiplicity = 1

  ==> Primary Basis <==

  Basis Set: DEF2-SVP
    Number of shells: 10
    Number of basis function: 24

  ==> DFT Potential <==

   => Composite Functional: B3LYP <=

  ==> Pre-Iterations <==

   -------------------------------------------------------
    Irrep   Nso     Nmo     Nalpha   Nbeta   Ndocc  Nsocc
   -------------------------------------------------------
     A1        11      11       3       3       3       0
     A2         2       2       0       0       0       0
     B1         4       4       1       1       1       0
     B2         7       7       1       1       1       0
   -------------------------------------------------------
    Total      24      24       5       5       5       0
   -------------------------------------------------------

   => Auxiliary Basis Set <=

  Basis Set: (DEF2-SVP AUX)
    Number of basis function: 120

  ==> Post-Iterations <==

    Orbital Energies [Eh]
    ---------------------

    Doubly Occupied:

       1A1   -19.180000     2A1    -1.020000     1B2    -0.540000
       3A1    -0.380000     1B1    -0.290000

    Virtual:

       4A1     0.060000     2B2     0.140000

    Final Occupation by Irrep:
             A1    A2    B1    B2
    DOCC [     3,    0,    1,    1 ]

  @DF-RKS Final Energy:   -76.38472910000000

   => Energetics <=
    Total Energy =                        -76.38472910000000

  Dipole Moment: [e a0]
     X:     0.0000      Y:     0.0000      Z:     0.7400     Total:     0.7400

  Dipole Moment: [D]
     X:     0.0000      Y:     0.0000      Z:     1.8809     Total:     1.8809

  Mulliken Charges: (a.u.)
   Center  Symbol    Alpha    Beta     Spin     Total
       1     O     4.31000  4.31000  0.00000 -0.62000
       2     H     0.34500  0.34500  0.00000  0.31000
       3     H     0.34500  0.34500  0.00000  0.31000

  Lowdin Charges: (a.u.)
   Center  Symbol    Alpha    Beta     Spin     Total
       1     O     4.25000  4.25000  0.00000 -0.50000
       2     H     0.37500  0.37500  0.00000  0.25000
       3     H     0.37500  0.37500  0.00000  0.25000

  -Total Gradient:
     Atom            X                  Y                   Z
    ------   -----------------  -----------------  -----------------
       1        0.000000000000     0.000000000000    -0.012000000000
       2        0.000000000000    -0.004000000000     0.006000000000
       3        0.000000000000     0.004000000000     0.006000000000

  **** Optimization is complete! (in 1 steps) ****

  ==> Harmonic Vibrational Analysis <==

  Vibration                       7                   8                   9
  Freq [cm^-1]                1620.5000           3780.2500           3895.7500
  Irrep                           A1                  A1                  B2
  Reduced mass [u]              1.0800              1.0450              1.0820
  Force const [mDyne/A]         1.6700              8.8000              9.6700
  Turning point v=0 [a0]        0.2600              0.1750              0.1700
  RMS dev v=0 [a0 u^1/2]        0.1900              0.1250              0.1220
  IR activ [km/mol]             72.4000             11.2000             58.9000
  Char temp [K]               2331.5000           5439.0000           5605.0000
  ----------------------------------------------------------------------------------
      1   O                0.00  0.00  0.07    0.00  0.00 -0.05    0.00  0.07  0.00
      2   H                0.00  0.42 -0.55    0.00 -0.58  0.40    0.00 -0.55 -0.44
      3   H                0.00 -0.42 -0.55    0.00  0.58  0.40    0.00 -0.55  0.44

  ==> Thermochemistry Components <==

  Entropy, S
    Electronic S            0.000 [cal/(mol K)]        0.000 [J/(mol K)]       0.00000000 [mEh/K]
    Translational S        34.608 [cal/(mol K)]      144.800 [J/(mol K)]       0.05515100 [mEh/K] (mol. weight = 18.0106 [u], P = 101325.00 [Pa])
    Rotational S           10.480 [cal/(mol K)]       43.848 [J/(mol K)]       0.01670100 [mEh/K]
    Vibrational S           0.001 [cal/(mol K)]        0.004 [J/(mol K)]       0.00000160 [mEh/K]
  Total S                  45.089 [cal/(mol K)]      188.652 [J/(mol K)]       0.07185360 [mEh/K]

  ==> Thermochemistry Energy Analysis <==

  Zero-point energy, ZPE_vib = Sum_i nu_i / 2
    Vibrational ZPE        13.290 [kcal/mol]       55.605 [kJ/mol]       0.02117900 [Eh]
  Total H, Enthalpy at  298.15 [K]                                     -76.35976900 [Eh]
  Total G, Free enthalpy at  298.15 [K]                                -76.38119200 [Eh]

    Psi4 wall time for execution: 0:00:12.45

*** Psi4 exiting successfully. Buy a developer a beer!
"#;

    #[test]
    fn parses_psi4_rks_opt_freq_and_thermo() {
        let calc = Psi4Parser
            .parse_bytes(SYNTHETIC_PSI4_OPT_FREQ.as_bytes())
            .unwrap();

        assert_eq!(calc.package, Package::Psi4);
        assert_eq!(calc.package_version.as_deref(), Some("1.8.2"));
        assert!(calc.success);
        assert_eq!(calc.optdone, Some(true));
        assert_eq!(calc.functional.as_deref(), Some("B3LYP"));
        assert_eq!(calc.basis_set.as_deref(), Some("DEF2-SVP"));
        assert_eq!(calc.charge, Some(0));
        assert_eq!(calc.mult, Some(1));
        assert_eq!(calc.natom, Some(3));
        assert_eq!(calc.atomnos.as_deref(), Some(&[8, 1, 1][..]));
        assert_eq!(calc.nbasis, Some(24));
        assert_eq!(calc.nmo, Some(24));

        let coords = calc.atomcoords.as_ref().unwrap();
        assert_eq!(coords.len(), 1);
        assert!((coords[0][1][1] - (-0.757136)).abs() < 1e-9);

        let scf = calc.scfenergies.as_ref().unwrap();
        assert_eq!(scf.len(), 1);
        assert!((scf[0] - (-76.3847291 * HARTREE_TO_EV)).abs() < 1e-8);

        let mo = calc.moenergies.as_ref().unwrap();
        assert_eq!(mo.len(), 1);
        assert_eq!(mo[0].len(), 7);
        assert_eq!(calc.homos.as_deref(), Some(&[4][..]));
        assert!((mo[0][4] - (-0.29 * HARTREE_TO_EV)).abs() < 1e-9);
        assert!((mo[0][5] - (0.06 * HARTREE_TO_EV)).abs() < 1e-9);

        let dip = calc.dipole.unwrap();
        assert!((dip[2] - 1.8809).abs() < 1e-6);

        assert_eq!(
            calc.atomcharges.get("mulliken").map(Vec::as_slice),
            Some(&[-0.62, 0.31, 0.31][..])
        );
        assert_eq!(
            calc.atomcharges.get("lowdin").map(Vec::as_slice),
            Some(&[-0.50, 0.25, 0.25][..])
        );

        let grads = calc.grads.as_ref().unwrap();
        assert_eq!(grads.len(), 1);
        assert!((grads[0][0][2] - (-0.012)).abs() < 1e-12);

        assert_eq!(
            calc.vibfreqs.as_deref(),
            Some(&[1620.5, 3780.25, 3895.75][..])
        );
        assert_eq!(calc.vibirs.as_deref(), Some(&[72.4, 11.2, 58.9][..]));
        let disps = calc.vibdisps.as_ref().unwrap();
        assert_eq!(disps.len(), 3);
        assert_eq!(disps[0].len(), 3);
        assert!((disps[2][2][2] - 0.44).abs() < 1e-9);

        assert!((calc.zpve.unwrap() - 0.021179).abs() < 1e-10);
        assert!((calc.enthalpy.unwrap() - (-76.359769)).abs() < 1e-10);
        assert!((calc.freeenergy.unwrap() - (-76.381192)).abs() < 1e-10);
        assert!((calc.entropy.unwrap() - 7.18536e-5).abs() < 1e-12);
        assert!((calc.temperature.unwrap() - 298.15).abs() < 1e-9);
        assert!((calc.pressure.unwrap() - 1.0).abs() < 1e-9);
        assert!((calc.wall_time_s.unwrap() - 12.45).abs() < 1e-9);
    }

    #[test]
    fn parses_psi4_uhf_bohr_mp2_ccsd_and_failed_opt() {
        let log = r#"
          Psi4: An Open-Source Ab Initio Electronic Structure Package
                              Psi4 1.0.54 Driver

set basis cc-pvdz

  ==> Geometry <==

    Geometry (in Bohr), charge = 1, multiplicity = 2:

       Center              X                  Y                   Z
    ------------   -----------------  -----------------  -----------------
         H            0.000000000000     0.000000000000     0.000000000000
         H            0.000000000000     0.000000000000     2.000000000000

  ==> Post-Iterations <==

   @S^2 Expected:                7.500000000E-01
   @S^2 Observed:                7.512500000E-01

    Orbital Energies (a.u.)
    -----------------------

    Alpha Occupied:

       1Ag    -0.550000     2Ag    -1.100000

    Alpha Virtual:

       1Bu     0.120000

    Beta Occupied:

       1Ag    -1.080000

    Beta Virtual:

       1Bu     0.250000     2Ag    -0.100000

    Final Occupation by Irrep:
             Ag    Bu
    DOCC [     1,    0 ]
    SOCC [     1,    0 ]

  @DF-UHF Final Energy:   -0.60200000000000

	 ==================> DF-MP2 Energies <====================
	 Total Energy              =     -0.6150000000000000 [Eh]
	 ================> DF-SCS-MP2 Energies <==================
	 SCS Total Energy          =     -0.6180000000000000 [Eh]

      * CCSD total energy                     =  -0.620000000000000
      * CCSD(T) total energy                  =  -0.621500000000000

  ## Total Gradient (Symmetry 0) ##
  Irrep: 1 Size: 2 x 3

                 1                   2                   3

    1     0.00000000000000     0.00000000000000    -0.01500000000000
    2     0.00000000000000     0.00000000000000     0.01500000000000

  Could not converge geometry optimization
  Wall Time = 3.25 s
"#;

        let calc = Psi4Parser.parse(std::io::Cursor::new(log)).unwrap();
        assert_eq!(calc.package_version.as_deref(), Some("1.0.54"));
        assert!(!calc.success);
        assert_eq!(calc.optdone, Some(false));
        assert_eq!(calc.basis_set.as_deref(), Some("cc-pvdz"));
        assert_eq!(calc.charge, Some(1));
        assert_eq!(calc.mult, Some(2));
        assert!((calc.s2.unwrap() - 0.75125).abs() < 1e-12);

        // Bohr -> Angstrom conversion check
        let c = calc.atomcoords.as_ref().unwrap();
        assert!((c[0][1][2] - bohr_to_angstrom(2.0)).abs() < 1e-12);

        // Ascending sorted per spin channel
        let mo = calc.moenergies.as_ref().unwrap();
        assert_eq!(mo.len(), 2);
        assert_eq!(calc.homos.as_deref(), Some(&[1, 0][..]));
        assert!(mo[0][0] < mo[0][1] && mo[0][1] < mo[0][2]);
        assert!(mo[1][0] < mo[1][1] && mo[1][1] < mo[1][2]);

        // MP2 & CCSD(T) energies (eV)
        let mp = calc.mpenergies.as_ref().unwrap();
        assert_eq!(mp.len(), 1);
        assert!((mp[0][0] - (-0.615 * HARTREE_TO_EV)).abs() < 1e-9);
        let cc = calc.ccenergies.as_ref().unwrap();
        assert_eq!(cc.len(), 1);
        assert!((cc[0] - (-0.6215 * HARTREE_TO_EV)).abs() < 1e-9);

        let g = calc.grads.as_ref().unwrap();
        assert_eq!(g.len(), 1);
        assert!((g[0][1][2] - 0.015).abs() < 1e-12);
        assert!((calc.wall_time_s.unwrap() - 3.25).abs() < 1e-9);
    }

    #[test]
    fn parses_psi4_rohf_and_imaginary_freqs() {
        let log = r#"
  ==> Geometry <==
    Geometry (in Angstrom), charge = 1, multiplicity = 2:
       Center              X                  Y                   Z
    ------------   -----------------  -----------------  -----------------
         O            0.000000000000     0.000000000000     0.000000000000
         H            0.000000000000     0.000000000000     0.970000000000

  ==> Post-Iterations <==
    Orbital Energies (a.u.)
    -----------------------

    Doubly Occupied:
       1A1   -20.100000     2A1    -1.200000     3A1    -0.550000     1B1    -0.450000

    Singly Occupied:
       1B2    -0.420000

    Virtual:
       4A1     0.150000

    Final Occupation by Irrep:
             A1    B1    B2
    DOCC [     3,    1,    0 ]
    SOCC [     0,    0,    1 ]

  @ROHF Final Energy:   -75.35000000000000

  ==> Harmonic Vibrational Analysis <==

  Vibration                       1
  Freq [cm^-1]                412.5000i
  Irrep                           A1
  Reduced mass [u]              1.0500
  Force const [mDyne/A]        -0.1050
  Turning point v=0 [a0]        0.0000
  RMS dev v=0 [a0 u^1/2]        0.0000
  Char temp [K]                 0.0000
  ----------------------------------------------------------------------------------
      1   O                0.00  0.00  0.06
      2   H                0.00  0.00 -0.99

*** PSI4 exiting successfully. Buy a developer a beer!
"#;
        let calc = Psi4Parser.parse_bytes(log.as_bytes()).unwrap();
        assert!(calc.success);
        assert_eq!(calc.homos.as_deref(), Some(&[4, 3][..]));
        assert_eq!(calc.moenergies.as_ref().unwrap().len(), 1);
        assert_eq!(calc.moenergies.as_ref().unwrap()[0].len(), 6);
        assert_eq!(calc.vibfreqs.as_deref(), Some(&[-412.5][..]));
        assert_eq!(calc.num_imaginary_freqs(), Some(1));
        assert!(calc.vibirs.is_none());
        assert_eq!(calc.vibdisps.as_ref().unwrap().len(), 1);
    }

    #[test]
    fn parses_psi4_legacy_frequencies_and_handles_truncated_input() {
        let legacy = r#"
                          Git: Rev {master} dbe9080
  ==> Geometry <==
    Geometry (in Angstrom), charge = 0, multiplicity = 1:
       Center              X                  Y                   Z
    ------------   -----------------  -----------------  -----------------
         H            0.000000000000     0.000000000000     0.000000000000
         H            0.000000000000     0.000000000000     0.740000000000

  ==> Post-Iterations <==
   => Energetics <=
    Total Energy =                        -1.1320000000000000

  Dipole Moment: (a.u.)
     X:     0.0000      Y:     0.0000      Z:     0.5000     Total:     0.5000

      Irrep      Harmonic Frequency
                      (cm-1)
    -----------------------------------------------
         Ag         4395.2000
    -----------------------------------------------

    Normal Modes (non-mass-weighted).
    Molecular mass is    2.01565 amu.
    Frequencies in cm^-1; force constants in au.

  Frequency:       4395.20
  Force constant:   0.3600
            X       Y       Z           mass
  H      0.000   0.000  -0.707       1.007825
  H      0.000   0.000   0.707       1.007825

  Temperature:                       300.00 [K]
  Pressure:                       101325.00 [Pa]
  Total S                31.200 [cal/(mol K)]     130.540 [J/(mol K)]      0.04972037 [mEh/K]
"#;
        let calc = Psi4Parser.parse_bytes(legacy.as_bytes()).unwrap();
        assert_eq!(calc.package_version.as_deref(), Some("dbe9080"));
        assert!(!calc.success);
        assert!((calc.final_energy_ev().unwrap() - (-1.132 * HARTREE_TO_EV)).abs() < 1e-9);
        assert!((calc.dipole.unwrap()[2] - au_to_debye(0.5)).abs() < 1e-9);
        assert_eq!(calc.vibfreqs.as_deref(), Some(&[4395.2][..]));
        assert_eq!(calc.vibdisps.as_ref().unwrap().len(), 1);
        assert!((calc.vibdisps.as_ref().unwrap()[0][1][2] - 0.707).abs() < 1e-9);
        assert!((calc.temperature.unwrap() - 300.0).abs() < 1e-9);
        assert!((calc.pressure.unwrap() - 1.0).abs() < 1e-9);
        assert!((calc.entropy.unwrap() - 4.972037e-5).abs() < 1e-12);

        // Empty and truncated logs never panic.
        let empty = Psi4Parser.parse_bytes(b"").unwrap();
        assert_eq!(empty.package, Package::Psi4);
        assert!(!empty.success);
        let trunc = Psi4Parser
            .parse_bytes(
                b"  ==> Post-Iterations <==\n  Orbital Energies [Eh]\n  Doubly Occupied:\n",
            )
            .unwrap();
        assert!(trunc.moenergies.is_none());
    }
}

//! Whole-buffer SIMD parser for Q-Chem (4.x / 5.x / 6.x) quantum chemistry log files.
//!
//! Uses a single precompiled `AhoCorasick` SIMD automaton over the full `&[u8]` buffer
//! paired with a zero-copy `ByteCursor` for multi-line table extraction.

use std::io::BufRead;
use std::sync::OnceLock;

use aho_corasick::{AhoCorasick, MatchKind};

use crate::constants::{
    ev_to_wavenumber, hartree_to_ev, BOHR_TO_ANGSTROM, CAL_MOL_K_TO_HARTREE_K, HARTREE_TO_KCAL_MOL,
    HARTREE_TO_WAVENUMBER,
};
use crate::elements::symbol_to_atomic_number;
use crate::model::{CalcData, Package, ParseWarning, Result};
use crate::parsers::LogParser;
use crate::scan::{
    contains_bytes, enclosing_line, find_bytes, parse_fortran_f64, parse_i32, parse_merged_floats,
    parse_usize, split_ws, trim_ascii, ByteCursor,
};

pub struct QChemParser;

// Pattern IDs for the single-pass whole-buffer Aho-Corasick dispatcher.
const PAT_QCHEM_VER: usize = 0;
const PAT_UNREC_PLAT: usize = 1;
const PAT_VERSION_WORD: usize = 2;
const PAT_FRAG_START_1: usize = 3;
const PAT_FRAG_START_2: usize = 4;
const PAT_FRAG_END_1: usize = 5;
const PAT_FRAG_END_2: usize = 6;
const PAT_USER_INPUT: usize = 7;
const PAT_REQ_BASIS: usize = 8;
const PAT_SMD_CITE: usize = 9;
const PAT_SOLVENT_MODEL: usize = 10;
const PAT_SOLVENT_LINE: usize = 11;
const PAT_COSMO_DATA: usize = 12;
const PAT_STD_ORIENT: usize = 13;
const PAT_ALPHA_BETA_ELEC: usize = 14;
const PAT_CHARGE_MULT: usize = 15;
const PAT_BASIS_FUNCS: usize = 16;
const PAT_CALC_WILL_BE: usize = 17;
const PAT_SCF_CONV_MET: usize = 18;
const PAT_TOTAL_ENERGY: usize = 19;
const PAT_S2: usize = 20;
const PAT_OPT_CONV: usize = 21;
const PAT_OPT_MAX: usize = 22;
const PAT_MP2_TOTAL_1: usize = 23;
const PAT_MP2_TOTAL_2: usize = 24;
const PAT_RIMP2_TOTAL_1: usize = 25;
const PAT_RIMP2_TOTAL_2: usize = 26;
const PAT_RIMP2_TOTAL_3: usize = 27;
const PAT_MP2_ENERGY: usize = 28;
const PAT_EHF: usize = 29;
const PAT_CCD_TOTAL: usize = 30;
const PAT_CCSD_TOTAL: usize = 31;
const PAT_CCSDT_TOTAL: usize = 32;
const PAT_EXCITATION: usize = 33;
const PAT_EXCITED_STATE: usize = 34;
const PAT_ORBITAL_ENERGIES: usize = 35;
const PAT_MULLIKEN: usize = 36;
const PAT_LOWDIN: usize = 37;
const PAT_HIRSHFELD: usize = 38;
const PAT_CM5: usize = 39;
const PAT_CHELPG: usize = 40;
const PAT_ESP: usize = 41;
const PAT_RESP: usize = 42;
const PAT_DIPOLE: usize = 43;
const PAT_GRAD_FULL: usize = 44;
const PAT_GRAD_SCF: usize = 45;
const PAT_GRAD_MP2: usize = 46;
const PAT_GRAD_CCSD: usize = 47;
const PAT_POLAR_AU: usize = 48;
const PAT_POLAR_TENSOR_1: usize = 49;
const PAT_POLAR_TENSOR_2: usize = 50;
const PAT_POLAR_MATRIX: usize = 51;
const PAT_VIB_ANALYSIS: usize = 52;
const PAT_THERMO: usize = 53;
const PAT_TOTAL_JOB_TIME: usize = 54;
const PAT_THANK_YOU: usize = 55;
const PAT_NICE_DAY: usize = 56;
const PAT_FATAL_ERR: usize = 57;

static QCHEM_AC: OnceLock<AhoCorasick> = OnceLock::new();

fn qchem_matcher() -> &'static AhoCorasick {
    QCHEM_AC.get_or_init(|| {
        AhoCorasick::builder()
            .match_kind(MatchKind::LeftmostLongest)
            .build([
                "Q-Chem ",                                        // 0
                "Unrecognized platform!!!",                       // 1
                "Version ",                                       // 2
                "Guess MOs from converged MOs on fragments",      // 3
                "CP correction for fragment",                     // 4
                "Done with SCF on isolated fragments",            // 5
                "Done with counterpoise correction on fragments", // 6
                "User input:",                                    // 7
                "Requested basis set",                            // 8
                "Citation of the SMD model:",                     // 9
                "solvent model",                                  // 10
                "Solvent:",                                       // 11
                "==== cosmo data ====",                           // 12
                "Standard Nuclear Orientation",                   // 13
                "alpha and",                                      // 14
                "Charge =",                                       // 15
                "basis functions",                                // 16
                "calculation will be",                            // 17
                "Convergence criterion met",                      // 18
                "Total energy in the final basis set",            // 19
                "<S^2> =",                                        // 20
                "OPTIMIZATION CONVERGED",                         // 21
                "MAXIMUM OPTIMIZATION CYCLES REACHED",            // 22
                "MP2         total energy",                       // 23
                "MP2 total energy",                               // 24
                "RI-MP2 TOTAL ENERGY",                            // 25
                "RI-MP2 total energy",                            // 26
                "RIMP2 total energy",                             // 27
                "MP2 energy",                                     // 28
                "EHF  ",                                          // 29
                "CCD total energy",                               // 30
                "CCSD total energy",                              // 31
                "CCSD(T) total energy",                           // 32
                "Excitation Energies",                            // 33
                "Excited state",                                  // 34
                "Orbital Energies (a.u.)",                        // 35
                "Ground-State Mulliken Net Atomic Charges",       // 36
                "Ground-State Lowdin Net Atomic Charges",         // 37
                "Hirshfeld Atomic Charges",                       // 38
                "Charge Model 5",                                 // 39
                "Ground-State ChElPG Net Atomic Charges",         // 40
                "Merz-Kollman ESP Net Atomic Charges",            // 41
                "Merz-Kollman RESP Net Atomic Charges",           // 42
                "Dipole Moment (Debye)",                          // 43
                "Full Analytical Gradient",                       // 44
                "Gradient of SCF Energy",                         // 45
                "Gradient of MP2 Energy",                         // 46
                "Gradient of CCSD Energy",                        // 47
                "Polarizability (a.u.)",                          // 48
                "Static polarizability tensor [a.u.]",            // 49
                "Polarizability tensor      [a.u.]",              // 50
                "Polarizability Matrix (a.u.)",                   // 51
                "VIBRATIONAL ANALYSIS",                           // 52
                "STANDARD THERMODYNAMIC QUANTITIES AT",           // 53
                "Total job time:",                                // 54
                "Thank you very much for using Q-Chem",           // 55
                "Have a nice day",                                // 56
                "Q-Chem fatal error",                             // 57
            ])
            .expect("static Q-Chem AhoCorasick patterns must compile")
    })
}

impl LogParser for QChemParser {
    fn package(&self) -> Package {
        Package::QChem
    }

    fn parse<R: BufRead>(&self, mut reader: R) -> Result<CalcData> {
        let mut buf = Vec::new();
        reader.read_to_end(&mut buf)?;
        self.parse_bytes(&buf)
    }

    fn parse_bytes(&self, bytes: &[u8]) -> Result<CalcData> {
        let ac = qchem_matcher();
        let mut calc = CalcData::new(Package::QChem);

        let mut atomcoords: Vec<Vec<[f64; 3]>> = Vec::new();
        let mut grads: Vec<Vec<[f64; 3]>> = Vec::new();
        let mut scfenergies: Vec<f64> = Vec::new();
        let mut fallback_scf_energies: Vec<f64> = Vec::new();
        let mut last_scf_ha: Option<f64> = None;
        let mut mpenergies: Vec<Vec<f64>> = Vec::new();
        let mut ccenergies: Vec<f64> = Vec::new();
        let mut last_cc_was_ccsd = false;

        let mut etenergies: Vec<f64> = Vec::new();
        let mut etoscs: Vec<f64> = Vec::new();

        let mut user_charge: Option<i32> = None;
        let mut nalpha: Option<i32> = None;
        let mut nbeta: Option<i32> = None;
        let mut is_unrestricted = false;
        let mut in_fragment_section = false;
        let mut solvent_is_smd = false;
        let mut version_exact = false;

        let mut wall_time_total = 0.0f64;
        let mut saw_wall_time = false;

        let mut pos = 0usize;
        while pos < bytes.len() {
            let Some(m) = ac.find(&bytes[pos..]) else {
                break;
            };
            let abs_start = pos + m.start();
            let abs_end = pos + m.end();
            let (line, next_line_start) = enclosing_line(bytes, abs_start);
            let pat = m.pattern().as_usize();

            // Always track fragment section entry/exit and top-level job metadata/termination.
            match pat {
                PAT_FRAG_START_1 | PAT_FRAG_START_2 => {
                    in_fragment_section = true;
                    pos = next_line_start;
                    continue;
                }
                PAT_FRAG_END_1 | PAT_FRAG_END_2 => {
                    in_fragment_section = false;
                    pos = next_line_start;
                    continue;
                }
                PAT_QCHEM_VER => {
                    if let Some((ver, exact)) = parse_qchem_version_line(line) {
                        if exact || !version_exact {
                            calc.package_version = Some(ver);
                            if exact {
                                version_exact = true;
                            }
                        }
                        pos = next_line_start;
                    } else {
                        pos = abs_end;
                    }
                    continue;
                }
                PAT_UNREC_PLAT => {
                    if let Some(idx) = find_bytes(line, b"Unrecognized platform!!!") {
                        if let Some(tok) = split_ws(&line[idx + 24..]).next() {
                            if let Some(ver) = clean_version_token(tok) {
                                calc.package_version = Some(ver);
                                version_exact = true;
                            }
                        }
                    }
                    pos = next_line_start;
                    continue;
                }
                PAT_VERSION_WORD => {
                    if !contains_bytes(line, b"Additional authors")
                        && !contains_bytes(line, b"Inc.")
                    {
                        if let Some(idx) = find_bytes(line, b"Version ") {
                            let rest = trim_ascii(&line[idx + 8..]);
                            let mut toks = split_ws(rest);
                            if let (Some(tok), None) = (toks.next(), toks.next()) {
                                if let Some(ver) = clean_version_token(tok) {
                                    calc.package_version = Some(ver);
                                    version_exact = true;
                                    pos = next_line_start;
                                    continue;
                                }
                            }
                        }
                    }
                    pos = abs_end;
                    continue;
                }
                PAT_TOTAL_JOB_TIME => {
                    if trim_ascii(line).starts_with(b"Total job time:") {
                        calc.success = true;
                        if let Some(sec) = parse_wall_time(line) {
                            wall_time_total += sec;
                            saw_wall_time = true;
                        }
                        pos = next_line_start;
                    } else {
                        pos = abs_end;
                    }
                    continue;
                }
                PAT_THANK_YOU | PAT_NICE_DAY => {
                    calc.success = true;
                    pos = next_line_start;
                    continue;
                }
                PAT_FATAL_ERR => {
                    calc.success = false;
                    let msg = String::from_utf8_lossy(trim_ascii(line)).into_owned();
                    calc.warnings.push(ParseWarning::new(None, msg));
                    pos = next_line_start;
                    continue;
                }
                _ => {}
            }

            if in_fragment_section {
                pos = next_line_start;
                continue;
            }

            match pat {
                PAT_USER_INPUT => {
                    if trim_ascii(line) == b"User input:" {
                        let mut cur = ByteCursor::from_offset(bytes, next_line_start);
                        parse_user_input(
                            &mut cur,
                            &mut calc,
                            &mut user_charge,
                            &mut solvent_is_smd,
                        );
                        pos = cur.pos().max(next_line_start);
                    } else {
                        pos = abs_end;
                    }
                }

                PAT_REQ_BASIS => {
                    if let Some(tok) = split_ws(line).last() {
                        let s = String::from_utf8_lossy(tok);
                        if !s.is_empty()
                            && (calc.basis_set.is_none() || !s.eq_ignore_ascii_case("non-standard"))
                        {
                            calc.basis_set = Some(s.into_owned());
                        }
                    }
                    pos = next_line_start;
                }

                PAT_SMD_CITE => {
                    if trim_ascii(line) == b"Citation of the SMD model:" {
                        solvent_is_smd = true;
                        if calc.solvent_model.is_none() {
                            calc.solvent_model = Some("SMD".to_string());
                        }
                    }
                    pos = next_line_start;
                }

                PAT_SOLVENT_MODEL => {
                    if let Some(model) = parse_solvent_model_line(line, solvent_is_smd) {
                        calc.solvent_model = Some(model);
                        pos = next_line_start;
                    } else {
                        pos = abs_end;
                    }
                }

                PAT_SOLVENT_LINE => {
                    let trimmed = trim_ascii(line);
                    if trimmed.starts_with(b"Solvent:") {
                        if let Some(tok) = split_ws(&trimmed[8..]).next() {
                            if !tok.is_empty() {
                                calc.solvent = Some(String::from_utf8_lossy(tok).into_owned());
                            }
                        }
                        pos = next_line_start;
                    } else {
                        pos = abs_end;
                    }
                }

                PAT_COSMO_DATA => {
                    if trim_ascii(line) == b"==== cosmo data ====" {
                        calc.solvent_model = Some("COSMO".to_string());
                    }
                    pos = next_line_start;
                }

                PAT_STD_ORIENT => {
                    let mut cur = ByteCursor::from_offset(bytes, next_line_start);
                    if let Some((atoms, coords)) = read_standard_nuclear_orientation(&mut cur, line)
                    {
                        calc.natom = Some(atoms.len());
                        calc.atomnos = Some(atoms);
                        atomcoords.push(coords);
                        last_cc_was_ccsd = false;
                        pos = cur.pos().max(next_line_start);
                    } else {
                        pos = next_line_start;
                    }
                }

                PAT_ALPHA_BETA_ELEC => {
                    if contains_bytes(line, b"There are") && contains_bytes(line, b"beta electrons")
                    {
                        if let Some((na, nb)) = parse_alpha_beta_electrons(line) {
                            nalpha = Some(na);
                            nbeta = Some(nb);
                            let mult = (na - nb).abs() + 1;
                            calc.mult = Some(mult);
                            if na != nb {
                                is_unrestricted = true;
                            }
                            if let Some(ref atoms) = calc.atomnos {
                                let z_sum: i32 = atoms.iter().sum();
                                calc.charge = Some(z_sum - (na + nb));
                            }
                        }
                        pos = next_line_start;
                    } else {
                        pos = abs_end;
                    }
                }

                PAT_CHARGE_MULT => {
                    if contains_bytes(line, b"Multiplicity =") {
                        if let Some(p) = find_bytes(line, b"Charge =") {
                            if let Some(c) = split_ws(&line[p + 8..]).next().and_then(parse_i32) {
                                calc.charge = Some(c);
                                user_charge = Some(c);
                            }
                        }
                        if let Some(p) = find_bytes(line, b"Multiplicity =") {
                            if let Some(mv) = split_ws(&line[p + 14..]).next().and_then(parse_i32) {
                                calc.mult = Some(mv);
                            }
                        }
                        pos = next_line_start;
                    } else {
                        pos = abs_end;
                    }
                }

                PAT_BASIS_FUNCS => {
                    if calc.nbasis.is_none() && contains_bytes(line, b"shells and") {
                        let toks: Vec<&[u8]> = split_ws(line).collect();
                        if toks.len() >= 3 {
                            if let Some(nb) = parse_usize(toks[toks.len() - 3]) {
                                calc.nbasis = Some(nb);
                            }
                        }
                        pos = next_line_start;
                    } else {
                        pos = abs_end;
                    }
                }

                PAT_CALC_WILL_BE => {
                    if contains_bytes(line, b"unrestricted") {
                        is_unrestricted = true;
                    } else if contains_bytes(line, b" restricted") {
                        is_unrestricted = nalpha.zip(nbeta).is_some_and(|(a, b)| a != b);
                    }
                    pos = next_line_start;
                }

                PAT_SCF_CONV_MET => {
                    let toks: Vec<&[u8]> = split_ws(line).collect();
                    if toks.len() >= 3 {
                        if let Some(e_ha) = parse_fortran_f64(toks[1]) {
                            fallback_scf_energies.push(hartree_to_ev(e_ha));
                            if last_scf_ha.is_none() || scfenergies.is_empty() {
                                last_scf_ha = Some(e_ha);
                            }
                        }
                    }
                    pos = next_line_start;
                }

                PAT_TOTAL_ENERGY => {
                    if let Some(eq) = line.iter().position(|&b| b == b'=') {
                        if let Some(e_ha) =
                            split_ws(&line[eq + 1..]).next().and_then(parse_fortran_f64)
                        {
                            last_scf_ha = Some(e_ha);
                            scfenergies.push(hartree_to_ev(e_ha));
                            last_cc_was_ccsd = false;
                        }
                    }
                    pos = next_line_start;
                }

                PAT_S2 => {
                    if let Some(idx) = find_bytes(line, b"<S^2> =") {
                        if let Some(val) = split_ws(&line[idx + 7..])
                            .next()
                            .and_then(parse_fortran_f64)
                        {
                            calc.s2 = Some(val);
                        }
                    }
                    pos = next_line_start;
                }

                PAT_OPT_CONV => {
                    calc.optdone = Some(true);
                    pos = next_line_start;
                }

                PAT_OPT_MAX => {
                    calc.optdone = Some(false);
                    pos = next_line_start;
                }

                PAT_MP2_TOTAL_1 | PAT_MP2_TOTAL_2 | PAT_RIMP2_TOTAL_1 | PAT_RIMP2_TOTAL_2
                | PAT_RIMP2_TOTAL_3 => {
                    if let Some(eq) = line.iter().position(|&b| b == b'=') {
                        if let Some(e_ha) =
                            split_ws(&line[eq + 1..]).next().and_then(parse_fortran_f64)
                        {
                            mpenergies.push(vec![hartree_to_ev(e_ha)]);
                        }
                    }
                    pos = next_line_start;
                }

                PAT_MP2_ENERGY => {
                    let trimmed = trim_ascii(line);
                    if trimmed.starts_with(b"MP2 energy") && !contains_bytes(trimmed, b"read as") {
                        if let Some(eq) = trimmed.iter().position(|&b| b == b'=') {
                            if let Some(mp2_ha) = split_ws(&trimmed[eq + 1..])
                                .next()
                                .and_then(parse_fortran_f64)
                            {
                                let mut step = vec![hartree_to_ev(mp2_ha)];
                                let mut cur = ByteCursor::from_offset(bytes, next_line_start);
                                for _ in 0..3 {
                                    let Some(peeked) = cur.peek_line() else {
                                        break;
                                    };
                                    let pt = trim_ascii(peeked);
                                    if pt.starts_with(b"MP3 energy") {
                                        if let Some(eq3) = pt.iter().position(|&b| b == b'=') {
                                            if let Some(mp3_ha) = split_ws(&pt[eq3 + 1..])
                                                .next()
                                                .and_then(parse_fortran_f64)
                                            {
                                                step.push(hartree_to_ev(mp3_ha));
                                            }
                                        }
                                        cur.next_line();
                                        break;
                                    }
                                    if pt.starts_with(b"MP3 correlation") || pt.is_empty() {
                                        cur.next_line();
                                    } else {
                                        break;
                                    }
                                }
                                mpenergies.push(step);
                                pos = cur.pos().max(next_line_start);
                                continue;
                            }
                        }
                    }
                    pos = abs_end;
                }

                PAT_EHF => {
                    let trimmed = trim_ascii(line);
                    if trimmed.starts_with(b"EHF") && trimmed.contains(&b'=') {
                        let mut cur = ByteCursor::from_offset(bytes, next_line_start);
                        let step = read_mp4_block(&mut cur);
                        if !step.is_empty() {
                            mpenergies.push(step);
                        }
                        pos = cur.pos().max(next_line_start);
                    } else {
                        pos = abs_end;
                    }
                }

                PAT_CCD_TOTAL => {
                    if let Some(eq) = line.iter().position(|&b| b == b'=') {
                        if let Some(e_ha) =
                            split_ws(&line[eq + 1..]).next().and_then(parse_fortran_f64)
                        {
                            ccenergies.push(hartree_to_ev(e_ha));
                            last_cc_was_ccsd = false;
                        }
                    }
                    pos = next_line_start;
                }

                PAT_CCSD_TOTAL => {
                    if let Some(eq) = line.iter().position(|&b| b == b'=') {
                        if let Some(e_ha) =
                            split_ws(&line[eq + 1..]).next().and_then(parse_fortran_f64)
                        {
                            ccenergies.push(hartree_to_ev(e_ha));
                            last_cc_was_ccsd = true;
                        }
                    }
                    pos = next_line_start;
                }

                PAT_CCSDT_TOTAL => {
                    if let Some(eq) = line.iter().position(|&b| b == b'=') {
                        if let Some(e_ha) =
                            split_ws(&line[eq + 1..]).next().and_then(parse_fortran_f64)
                        {
                            let ev = hartree_to_ev(e_ha);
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
                    pos = next_line_start;
                }

                PAT_EXCITATION => {
                    let mut cur = ByteCursor::from_offset(bytes, next_line_start);
                    let (block_et, block_osc) =
                        read_excitation_energies_block(&mut cur, last_scf_ha);
                    if !block_et.is_empty() {
                        etenergies = block_et;
                    }
                    if !block_osc.is_empty() {
                        etoscs = block_osc;
                    }
                    pos = cur.pos().max(next_line_start);
                }

                PAT_EXCITED_STATE => {
                    // Standalone fallback when "Excited state" appears without an
                    // enclosing "Excitation Energies" banner.
                    if contains_bytes(line, b"excitation energy (eV)") {
                        let mut cur = ByteCursor::from_offset(bytes, next_line_start);
                        if let Some((state_idx, et_wn, osc)) =
                            read_single_excited_state(line, &mut cur, last_scf_ha)
                        {
                            if state_idx == 1 && !etenergies.is_empty() {
                                etenergies.clear();
                                etoscs.clear();
                            }
                            etenergies.push(et_wn);
                            if let Some(f) = osc {
                                etoscs.push(f);
                            }
                            pos = cur.pos().max(next_line_start);
                            continue;
                        }
                    }
                    pos = abs_end;
                }

                PAT_ORBITAL_ENERGIES => {
                    let trimmed = trim_ascii(line);
                    if trimmed == b"Orbital Energies (a.u.)"
                        || trimmed == b"Orbital Energies (a.u.) and Symmetries"
                    {
                        let mut cur = ByteCursor::from_offset(bytes, next_line_start);
                        if let Some((mos, homos)) =
                            read_orbital_energies_block(&mut cur, is_unrestricted)
                        {
                            if let Some(first) = mos.first() {
                                calc.nmo = Some(first.len());
                            }
                            calc.moenergies = Some(mos);
                            calc.homos = Some(homos);
                        }
                        pos = cur.pos().max(next_line_start);
                    } else {
                        pos = abs_end;
                    }
                }

                PAT_MULLIKEN | PAT_LOWDIN | PAT_HIRSHFELD | PAT_CM5 | PAT_CHELPG | PAT_ESP
                | PAT_RESP => {
                    let scheme = match pat {
                        PAT_MULLIKEN => "mulliken",
                        PAT_LOWDIN => "lowdin",
                        PAT_HIRSHFELD => "hirshfeld",
                        PAT_CM5 => "cm5",
                        PAT_CHELPG => "chelpg",
                        PAT_ESP => "esp",
                        PAT_RESP => "resp",
                        _ => unreachable!(),
                    };
                    let mut cur = ByteCursor::from_offset(bytes, next_line_start);
                    if let Some((charges, sum_charge)) = read_charge_block(&mut cur) {
                        calc.atomcharges.insert(scheme.to_string(), charges);
                        if calc.charge.is_none() && user_charge.is_none() {
                            if let Some(q) = sum_charge {
                                calc.charge = Some(q);
                            }
                        }
                    }
                    pos = cur.pos().max(next_line_start);
                }

                PAT_DIPOLE => {
                    if trim_ascii(line) == b"Dipole Moment (Debye)" {
                        let mut cur = ByteCursor::from_offset(bytes, next_line_start);
                        if let Some(dip) = read_dipole_block(&mut cur) {
                            calc.dipole = Some(dip);
                        }
                        pos = cur.pos().max(next_line_start);
                    } else {
                        pos = abs_end;
                    }
                }

                PAT_GRAD_FULL | PAT_GRAD_SCF | PAT_GRAD_MP2 | PAT_GRAD_CCSD => {
                    if let Some(natom) = calc.natom {
                        let mut cur = ByteCursor::from_offset(bytes, next_line_start);
                        if let Some(grad) = read_gradient_block(&mut cur, natom) {
                            grads.push(grad);
                        }
                        pos = cur.pos().max(next_line_start);
                    } else {
                        pos = next_line_start;
                    }
                }

                PAT_POLAR_AU => {
                    let mut cur = ByteCursor::from_offset(bytes, next_line_start);
                    if let Some(tensor) = read_polarizability_full_tensor(&mut cur) {
                        calc.polarizability = Some(tensor);
                        pos = cur.pos().max(next_line_start);
                    } else {
                        pos = next_line_start;
                    }
                }

                PAT_POLAR_TENSOR_1 | PAT_POLAR_TENSOR_2 => {
                    let trimmed = trim_ascii(line);
                    if trimmed == b"Static polarizability tensor [a.u.]"
                        || trimmed == b"Polarizability tensor      [a.u.]"
                    {
                        let mut cur = ByteCursor::from_offset(bytes, next_line_start);
                        if let Some(tensor) = read_polarizability_3x3(&mut cur, false) {
                            calc.polarizability = Some(tensor);
                        }
                        pos = cur.pos().max(next_line_start);
                    } else {
                        pos = abs_end;
                    }
                }

                PAT_POLAR_MATRIX => {
                    let mut cur = ByteCursor::from_offset(bytes, next_line_start);
                    if let Some(tensor) = read_polarizability_matrix(&mut cur) {
                        calc.polarizability = Some(tensor);
                    }
                    pos = cur.pos().max(next_line_start);
                }

                PAT_VIB_ANALYSIS => {
                    if !contains_bytes(line, b"ANHARMONIC") {
                        let mut cur = ByteCursor::from_offset(bytes, next_line_start);
                        let vib = read_vibrational_analysis(&mut cur, calc.natom);
                        if !vib.freqs.is_empty() {
                            calc.vibfreqs = Some(vib.freqs);
                        }
                        if !vib.irs.is_empty() {
                            calc.vibirs = Some(vib.irs);
                        }
                        if !vib.ramans.is_empty() {
                            calc.vibramans = Some(vib.ramans);
                        }
                        if !vib.disps.is_empty() {
                            calc.vibdisps = Some(vib.disps);
                        }
                        pos = cur.pos().max(next_line_start);
                    } else {
                        pos = next_line_start;
                    }
                }

                PAT_THERMO => {
                    let mut cur = ByteCursor::from_offset(bytes, next_line_start);
                    read_thermo_block(&mut cur, line, &mut calc);
                    pos = cur.pos().max(next_line_start);
                }

                _ => {
                    pos = abs_end;
                }
            }
        }

        // --- Finalize parsed attributes matching cclib conventions ---

        // Filter out stray fragment geometries whose atom count disagrees with the supersystem.
        if atomcoords.len() > 1 {
            let expected_len = atomcoords[0].len();
            atomcoords.retain(|frame| frame.len() == expected_len);
        }
        if !atomcoords.is_empty() {
            calc.atomcoords = Some(atomcoords);
        }

        // User-specified $molecule charge takes precedence over Z_sum - nelec (critical with ECPs).
        if let Some(q) = user_charge {
            calc.charge = Some(q);
        }

        if !grads.is_empty() {
            calc.grads = Some(grads);
        }

        if !scfenergies.is_empty() {
            calc.scfenergies = Some(scfenergies);
        } else if !fallback_scf_energies.is_empty() {
            calc.scfenergies = Some(fallback_scf_energies);
        }

        if !mpenergies.is_empty() {
            calc.mpenergies = Some(mpenergies);
        }

        if !ccenergies.is_empty() {
            calc.ccenergies = Some(ccenergies);
        }

        if !etenergies.is_empty() {
            calc.etenergies = Some(etenergies);
        }
        if !etoscs.is_empty() {
            calc.etoscs = Some(etoscs);
        }

        if calc.nmo.is_none() {
            calc.nmo = calc.nbasis;
        }

        if saw_wall_time {
            calc.wall_time_s = Some(wall_time_total);
        }

        Ok(calc)
    }
}

#[inline]
fn is_dashes_only(trimmed: &[u8]) -> bool {
    !trimmed.is_empty() && trimmed.iter().all(|&b| b == b'-')
}

/// Horizontal rule separator (at least 10 dashes), distinguishing Q-Chem section
/// borders from the `--` fragment delimiter inside `$molecule`.
#[inline]
fn is_rule_dashes(trimmed: &[u8]) -> bool {
    trimmed.len() >= 10 && trimmed.iter().all(|&b| b == b'-')
}

#[inline]
fn is_dashes_or_empty(line: &[u8]) -> bool {
    let t = trim_ascii(line);
    t.is_empty() || t.iter().all(|&b| b == b'-')
}

fn clean_version_token(tok: &[u8]) -> Option<String> {
    let trimmed = tok.strip_suffix(b",").unwrap_or(tok);
    if trimmed.is_empty()
        || !trimmed[0].is_ascii_digit()
        || !trimmed.iter().all(|&b| b.is_ascii_digit() || b == b'.')
    {
        return None;
    }
    Some(String::from_utf8_lossy(trimmed).into_owned())
}

/// Extract Q-Chem version from either:
/// - `Q-Chem 4.3.0 for Intel X86 EM64T Linux` (exact = true)
/// - `Q-Chem 5.2, Q-Chem, Inc., Pleasanton, CA (2019)` (exact = false)
fn parse_qchem_version_line(line: &[u8]) -> Option<(String, bool)> {
    let idx = find_bytes(line, b"Q-Chem ")?;
    let rest = &line[idx + 7..];
    let mut toks = split_ws(rest);
    let ver_tok = toks.next()?;
    let ver = clean_version_token(ver_tok)?;
    let next_tok = toks.next();
    if next_tok == Some(b"for") {
        Some((ver, true))
    } else if ver_tok.ends_with(b",") || next_tok == Some(b"Q-Chem,") {
        Some((ver, false))
    } else {
        None
    }
}

/// Parse a C99 hexadecimal floating-point literal (e.g. `0x1.729e4edap+5`),
/// which Q-Chem 4.3 `ccman2` occasionally leaves enabled on `stdout` before `Total job time:`.
fn parse_hex_f64(bytes: &[u8]) -> Option<f64> {
    let mut s = trim_ascii(bytes);
    let neg = if let Some(rest) = s.strip_prefix(b"-") {
        s = rest;
        true
    } else if let Some(rest) = s.strip_prefix(b"+") {
        s = rest;
        false
    } else {
        false
    };
    let s = s.strip_prefix(b"0x").or_else(|| s.strip_prefix(b"0X"))?;
    let p_pos = s.iter().position(|&b| b == b'p' || b == b'P')?;
    let mant_bytes = &s[..p_pos];
    let exp_bytes = &s[p_pos + 1..];
    let exp: i32 = std::str::from_utf8(exp_bytes).ok()?.parse().ok()?;

    let (int_part, frac_part) = match mant_bytes.iter().position(|&b| b == b'.') {
        Some(dot) => (&mant_bytes[..dot], &mant_bytes[dot + 1..]),
        None => (mant_bytes, &b""[..]),
    };
    if int_part.is_empty() && frac_part.is_empty() {
        return None;
    }

    let mut val = 0.0f64;
    for &b in int_part {
        let d = (b as char).to_digit(16)?;
        val = val * 16.0 + d as f64;
    }
    let mut frac_scale = 1.0f64 / 16.0;
    for &b in frac_part {
        let d = (b as char).to_digit(16)?;
        val += d as f64 * frac_scale;
        frac_scale /= 16.0;
    }

    let res = val * 2.0f64.powi(exp);
    let signed = if neg { -res } else { res };
    signed.is_finite().then_some(signed)
}

fn parse_wall_time(line: &[u8]) -> Option<f64> {
    let idx = find_bytes(line, b"Total job time:")?;
    for tok in split_ws(&line[idx + 15..]) {
        if let Some(pos) = find_bytes(tok, b"s(wall)") {
            let num = &tok[..pos];
            if num.starts_with(b"0x") || num.starts_with(b"0X") {
                return parse_hex_f64(num);
            }
            return parse_fortran_f64(num);
        }
    }
    None
}

fn strip_inline_comment(line: &[u8]) -> &[u8] {
    match line.iter().position(|&b| b == b'!') {
        Some(idx) => &line[..idx],
        None => line,
    }
}

/// Split a Q-Chem `$rem` / `$solvent` / `$smx` / `$pcm` key-value line supporting
/// `KEY VALUE`, `KEY = VALUE`, and `KEY=VALUE`.
fn split_qchem_kv(line: &[u8]) -> Option<(&[u8], &[u8])> {
    let cleaned = trim_ascii(strip_inline_comment(line));
    if cleaned.is_empty() {
        return None;
    }
    let mut toks = split_ws(cleaned);
    let first = toks.next()?;
    if let Some(eq) = first.iter().position(|&b| b == b'=') {
        let key = &first[..eq];
        let val = if eq + 1 < first.len() {
            &first[eq + 1..]
        } else {
            toks.next()?
        };
        if !key.is_empty() && !val.is_empty() {
            return Some((key, val));
        }
        return None;
    }
    let second = toks.next()?;
    if second == b"=" {
        let third = toks.next()?;
        Some((first, third))
    } else if let Some(val) = second.strip_prefix(b"=") {
        if !val.is_empty() {
            Some((first, val))
        } else {
            Some((first, toks.next()?))
        }
    } else {
        Some((first, second))
    }
}

fn parse_user_input(
    cur: &mut ByteCursor<'_>,
    calc: &mut CalcData,
    user_charge: &mut Option<i32>,
    solvent_is_smd: &mut bool,
) {
    // Expect opening dashed separator line immediately after "User input:".
    let Some(first_line) = cur.peek_line() else {
        return;
    };
    if !is_rule_dashes(trim_ascii(first_line)) {
        return;
    }
    cur.next_line();

    let mut rem_method: Option<String> = None;
    let mut rem_exchange: Option<String> = None;
    let mut rem_correlation: Option<String> = None;

    while let Some(line) = cur.next_line() {
        let trimmed = trim_ascii(line);
        if is_rule_dashes(trimmed) {
            break;
        }
        if !trimmed.starts_with(b"$") {
            continue;
        }
        let sec = String::from_utf8_lossy(trimmed).to_ascii_lowercase();
        match sec.as_str() {
            "$rem" => {
                let mut hit_outer_dashes = false;
                while let Some(rline) = cur.next_line() {
                    let rt = trim_ascii(rline);
                    if rt.eq_ignore_ascii_case(b"$end") {
                        break;
                    }
                    if is_rule_dashes(rt) {
                        hit_outer_dashes = true;
                        break;
                    }
                    let Some((k_bytes, v_bytes)) = split_qchem_kv(rt) else {
                        continue;
                    };
                    let key = String::from_utf8_lossy(k_bytes).to_ascii_lowercase();
                    let val = String::from_utf8_lossy(v_bytes).into_owned();
                    match key.as_str() {
                        "method" => rem_method = Some(val),
                        "exchange" => rem_exchange = Some(val),
                        "correlation" => rem_correlation = Some(val),
                        "basis" => {
                            let lower = val.to_ascii_lowercase();
                            if calc.basis_set.is_none()
                                || !matches!(lower.as_str(), "gen" | "general" | "mixed")
                            {
                                calc.basis_set = Some(val);
                            }
                        }
                        "solvent_method" => {
                            let upper = val.to_ascii_uppercase();
                            if upper == "SMD" {
                                *solvent_is_smd = true;
                            }
                            calc.solvent_model = Some(upper);
                        }
                        "solvent" => {
                            calc.solvent = Some(val);
                        }
                        _ => {}
                    }
                }
                if hit_outer_dashes {
                    break;
                }
            }
            "$molecule" => {
                let mut parsed_header = false;
                let mut hit_outer_dashes = false;
                while let Some(mline) = cur.next_line() {
                    let mt = trim_ascii(mline);
                    if mt.eq_ignore_ascii_case(b"$end") {
                        break;
                    }
                    if is_rule_dashes(mt) {
                        hit_outer_dashes = true;
                        break;
                    }
                    if parsed_header {
                        continue;
                    }
                    let cleaned = trim_ascii(strip_inline_comment(mt));
                    if cleaned.is_empty() {
                        continue;
                    }
                    parsed_header = true;
                    let mut toks = split_ws(cleaned);
                    if let Some(first) = toks.next() {
                        if first.eq_ignore_ascii_case(b"read") {
                            continue;
                        }
                        if let (Some(c), Some(mv)) =
                            (parse_i32(first), toks.next().and_then(parse_i32))
                        {
                            *user_charge = Some(c);
                            calc.charge = Some(c);
                            calc.mult = Some(mv);
                        }
                    }
                }
                if hit_outer_dashes {
                    break;
                }
            }
            "$solvent" | "$smx" | "$pcm" => {
                let mut hit_outer_dashes = false;
                while let Some(sline) = cur.next_line() {
                    let st = trim_ascii(sline);
                    if st.eq_ignore_ascii_case(b"$end") {
                        break;
                    }
                    if is_rule_dashes(st) {
                        hit_outer_dashes = true;
                        break;
                    }
                    let Some((k_bytes, v_bytes)) = split_qchem_kv(st) else {
                        continue;
                    };
                    let key = String::from_utf8_lossy(k_bytes).to_ascii_lowercase();
                    let val = String::from_utf8_lossy(v_bytes).into_owned();
                    match key.as_str() {
                        "solvent" | "solventname" => {
                            calc.solvent = Some(val);
                        }
                        "theory" if sec == "$pcm" => {
                            let upper = val.to_ascii_uppercase();
                            let normalized = match upper.as_str() {
                                "CPCM" | "C-PCM" => "CPCM".to_string(),
                                "IEFPCM" | "IEF-PCM" => "IEFPCM".to_string(),
                                "SSVPE" | "SS(V)PE" => "SS(V)PE".to_string(),
                                _ => upper,
                            };
                            if *solvent_is_smd {
                                calc.solvent_model = Some(format!("SMD-{normalized}"));
                            } else {
                                calc.solvent_model = Some(normalized);
                            }
                        }
                        _ => {}
                    }
                }
                if hit_outer_dashes {
                    break;
                }
            }
            "$end" => {}
            _ => {
                let mut hit_outer_dashes = false;
                while let Some(oline) = cur.next_line() {
                    let ot = trim_ascii(oline);
                    if ot.eq_ignore_ascii_case(b"$end") {
                        break;
                    }
                    if is_rule_dashes(ot) {
                        hit_outer_dashes = true;
                        break;
                    }
                }
                if hit_outer_dashes {
                    break;
                }
            }
        }
    }

    if let Some(m) = rem_method {
        calc.functional = Some(m);
    } else if let Some(exch) = rem_exchange {
        let func = match rem_correlation {
            Some(corr) if !corr.eq_ignore_ascii_case("none") => format!("{exch}-{corr}"),
            _ => exch,
        };
        calc.functional = Some(func);
    }
}

fn parse_solvent_model_line(line: &[u8], solvent_is_smd: bool) -> Option<String> {
    let idx = find_bytes(line, b"solvent model")?;
    if !contains_bytes(&line[idx..], b"solve by") {
        return None;
    }
    let raw_model = split_ws(&line[..idx]).last()?;
    let raw_str = String::from_utf8_lossy(raw_model);
    let base = if raw_str == "C-PCM" {
        if contains_bytes(&line[idx..], b"(eps-1)/(eps+0.5)") {
            "CPCM-COSMO"
        } else {
            "CPCM"
        }
    } else if raw_str == "IEF-PCM" {
        "IEFPCM"
    } else if raw_str == "SS(V)PE" {
        "SS(V)PE"
    } else {
        raw_str.as_ref()
    };

    if solvent_is_smd {
        Some(format!("SMD-{base}"))
    } else {
        Some(base.to_string())
    }
}

type OrientationBlock = (Vec<i32>, Vec<[f64; 3]>);

fn read_standard_nuclear_orientation(
    cur: &mut ByteCursor<'_>,
    header_line: &[u8],
) -> Option<OrientationBlock> {
    let scale = if contains_bytes(header_line, b"Bohr") {
        BOHR_TO_ANGSTROM
    } else {
        1.0
    };

    // Skip column header line ("I  Atom  X  Y  Z") and dashed separator line.
    cur.next_line()?;
    cur.next_line()?;

    let mut atomnos = Vec::new();
    let mut coords = Vec::new();

    while let Some(line) = cur.next_line() {
        let t = trim_ascii(line);
        if t.is_empty() || is_dashes_only(t) {
            break;
        }
        let toks: Vec<&[u8]> = split_ws(t).collect();
        if toks.len() < 5 {
            continue;
        }
        let sym_str = std::str::from_utf8(toks[1]).ok()?;
        let z = if sym_str.eq_ignore_ascii_case("gh") {
            0
        } else {
            symbol_to_atomic_number(sym_str).or_else(|| parse_i32(toks[1]))?
        };
        let (Some(x), Some(y), Some(zc)) = (
            parse_fortran_f64(toks[2]),
            parse_fortran_f64(toks[3]),
            parse_fortran_f64(toks[4]),
        ) else {
            continue;
        };
        atomnos.push(z);
        coords.push([x * scale, y * scale, zc * scale]);
    }

    if coords.is_empty() {
        None
    } else {
        Some((atomnos, coords))
    }
}

fn parse_alpha_beta_electrons(line: &[u8]) -> Option<(i32, i32)> {
    let toks: Vec<&[u8]> = split_ws(line).collect();
    let mut na = None;
    let mut nb = None;
    for i in 1..toks.len() {
        if toks[i] == b"alpha" {
            na = parse_i32(toks[i - 1]);
        } else if toks[i] == b"beta" {
            nb = parse_i32(toks[i - 1]);
        }
    }
    Some((na?, nb?))
}

fn read_mp4_block(cur: &mut ByteCursor<'_>) -> Vec<f64> {
    let mut step = Vec::new();
    while let Some(line) = cur.next_line() {
        let t = trim_ascii(line);
        if is_dashes_only(t) {
            break;
        }
        if t.starts_with(b"EMP2")
            || t.starts_with(b"EMP3")
            || t.starts_with(b"EMP4SDQ")
            || t.starts_with(b"EMP4 ")
            || t.starts_with(b"EMP4\t")
            || t.starts_with(b"EMP4=")
        {
            if let Some(eq) = t.iter().position(|&b| b == b'=') {
                if let Some(val) = split_ws(&t[eq + 1..]).next().and_then(parse_fortran_f64) {
                    step.push(hartree_to_ev(val));
                }
            }
        }
    }
    step
}

fn compute_excitation_wn(
    ev_opt: Option<f64>,
    tot_ha_opt: Option<f64>,
    last_scf_ha: Option<f64>,
) -> Option<f64> {
    if let (Some(tot_ha), Some(scf_ha)) = (tot_ha_opt, last_scf_ha) {
        let diff_ha = tot_ha - scf_ha;
        // Prefer full-precision total-energy difference when consistent with the printed
        // excitation energy (same ground-state reference, e.g. CIS/RPA/TDDFT/TDA).
        // Fall back to the printed excitation energy for correlated references like SOS-CIS(D0)
        // where `Total energy for state` is relative to SOS-MP2 rather than HF SCF.
        let consistent = ev_opt.is_none_or(|ev| (hartree_to_ev(diff_ha) - ev).abs() < 0.05);
        if consistent {
            return Some(diff_ha * HARTREE_TO_WAVENUMBER);
        }
    }
    ev_opt.map(ev_to_wavenumber)
}

fn parse_excited_state_header(line: &[u8]) -> Option<(usize, f64)> {
    let colon = line.iter().position(|&b| b == b':')?;
    let state_idx = split_ws(&line[..colon])
        .last()
        .and_then(|tok| {
            let digits = tok.strip_prefix(b"state").unwrap_or(tok);
            parse_usize(digits)
        })
        .unwrap_or(0);
    let eq = line[colon..].iter().position(|&b| b == b'=')?;
    let ev = split_ws(&line[colon + eq + 1..])
        .next()
        .and_then(parse_fortran_f64)?;
    Some((state_idx, ev))
}

fn parse_after_colon_f64(line: &[u8]) -> Option<f64> {
    let colon = line.iter().position(|&b| b == b':')?;
    split_ws(&line[colon + 1..])
        .next()
        .and_then(parse_fortran_f64)
}

fn read_excitation_energies_block(
    cur: &mut ByteCursor<'_>,
    last_scf_ha: Option<f64>,
) -> (Vec<f64>, Vec<f64>) {
    // Skip the banner's closing dashed line immediately under "Excitation Energies".
    if let Some(first) = cur.peek_line() {
        if is_dashes_only(trim_ascii(first)) {
            cur.next_line();
        }
    }

    let mut etenergies = Vec::new();
    let mut etoscs = Vec::new();

    let mut cur_ev: Option<f64> = None;
    let mut cur_tot_ha: Option<f64> = None;
    let mut in_state = false;

    let flush_state = |in_state: &mut bool,
                       cur_ev: &mut Option<f64>,
                       cur_tot_ha: &mut Option<f64>,
                       etenergies: &mut Vec<f64>| {
        if *in_state {
            if let Some(wn) = compute_excitation_wn(*cur_ev, *cur_tot_ha, last_scf_ha) {
                etenergies.push(wn);
            }
            *in_state = false;
            *cur_ev = None;
            *cur_tot_ha = None;
        }
    };

    while let Some(line) = cur.next_line() {
        let t = trim_ascii(line);
        if is_dashes_only(t) {
            break;
        }
        if t.is_empty() {
            continue;
        }
        if contains_bytes(t, b"Excited state") && contains_bytes(t, b"excitation energy") {
            flush_state(&mut in_state, &mut cur_ev, &mut cur_tot_ha, &mut etenergies);
            if let Some((_, ev)) = parse_excited_state_header(t) {
                cur_ev = Some(ev);
                in_state = true;
            }
        } else if contains_bytes(t, b"Total energy for state") {
            // Handles both "Total energy for state   1:  -382.16..." and Q-Chem 6.1
            // "Total energy for state100:  -766.82... au".
            if let Some(tot_ha) = parse_after_colon_f64(t) {
                cur_tot_ha = Some(tot_ha);
                in_state = true;
            }
        } else if contains_bytes(t, b"Strength") && t.contains(&b':') {
            if let Some(osc) = parse_after_colon_f64(t) {
                etoscs.push(osc);
            }
        }
    }

    flush_state(&mut in_state, &mut cur_ev, &mut cur_tot_ha, &mut etenergies);
    (etenergies, etoscs)
}

fn read_single_excited_state(
    header_line: &[u8],
    cur: &mut ByteCursor<'_>,
    last_scf_ha: Option<f64>,
) -> Option<(usize, f64, Option<f64>)> {
    let (state_idx, ev) = parse_excited_state_header(header_line)?;
    let mut tot_ha: Option<f64> = None;
    let mut osc: Option<f64> = None;

    while let Some(peeked) = cur.peek_line() {
        let t = trim_ascii(peeked);
        if t.is_empty() || is_dashes_only(t) || contains_bytes(t, b"Excited state") {
            break;
        }
        cur.next_line();
        if contains_bytes(t, b"Total energy for state") {
            tot_ha = parse_after_colon_f64(t);
        } else if contains_bytes(t, b"Strength") && t.contains(&b':') {
            osc = parse_after_colon_f64(t);
        }
    }

    let wn = compute_excitation_wn(Some(ev), tot_ha, last_scf_ha)?;
    Some((state_idx, wn, osc))
}

/// Parse one numeric line from Q-Chem's `Orbital Energies (a.u.)` block.
/// Returns `false` if the line is an MO symmetry label line (e.g. `1 Bu  1 Ag` or `0 xxx`).
///
/// Handles Q-Chem's fixed `%8.3f` overflow cases:
/// - `*******` / `********` overflow markers -> `f64::NAN`
/// - touching negative floats like `-0.107-101.191`
/// - touching large positive floats like `67.0321883.1131883.2691883.404`
fn parse_qchem_mo_energy_line(line: &[u8], out: &mut Vec<f64>) -> bool {
    let mut parsed: Vec<f64> = Vec::with_capacity(8);

    for tok in split_ws(line) {
        if let Some(v) = parse_fortran_f64(tok) {
            parsed.push(hartree_to_ev(v));
            continue;
        }

        let mut rest = tok;
        while !rest.is_empty() {
            if rest[0] == b'*' {
                let star_len = rest.iter().take_while(|&&b| b == b'*').count();
                let n_nan = star_len.div_ceil(8);
                for _ in 0..n_nan {
                    parsed.push(f64::NAN);
                }
                rest = &rest[star_len..];
                continue;
            }

            if let Some(v) = parse_fortran_f64(rest) {
                parsed.push(hartree_to_ev(v));
                break;
            }

            // Determine boundary of the leading float inside a merged token:
            // 1) next `*` or non-exponent `+`/`-`
            // 2) for abutting `%8.3f` positive numbers (two `.` in the same chunk),
            //    split 3 digits after the first `.`.
            let mut end = rest.len();
            let mut first_dot: Option<usize> = None;
            for i in 0..rest.len() {
                let b = rest[i];
                if b == b'*' {
                    end = i;
                    break;
                }
                if i > 0
                    && (b == b'-' || b == b'+')
                    && !matches!(rest[i - 1], b'e' | b'E' | b'd' | b'D')
                {
                    end = i;
                    break;
                }
                if b == b'.' {
                    if let Some(dot0) = first_dot {
                        if dot0 + 4 <= i {
                            end = dot0 + 4;
                        }
                        break;
                    }
                    first_dot = Some(i);
                }
            }

            if end == 0 || end == rest.len() {
                return false;
            }
            let Some(v) = parse_fortran_f64(&rest[..end]) else {
                return false;
            };
            parsed.push(hartree_to_ev(v));
            rest = &rest[end..];
        }
    }

    if parsed.is_empty() {
        return false;
    }
    out.extend_from_slice(&parsed);
    true
}

fn read_mo_spin_channel(cur: &mut ByteCursor<'_>) -> (Vec<f64>, Option<i32>, bool) {
    let mut energies = Vec::new();
    let mut homo: Option<i32> = None;
    let mut hit_closing_dashes = false;

    while let Some(peeked) = cur.peek_line() {
        let t = trim_ascii(peeked);
        if is_dashes_only(t) {
            cur.next_line();
            hit_closing_dashes = true;
            break;
        }
        if t.is_empty() || contains_bytes(t, b"Warning : Irrep of orbital") {
            cur.next_line();
            break;
        }
        if contains_bytes(t, b"Beta MOs") {
            break;
        }
        let line = cur.next_line().expect("peeked line must exist");
        if contains_bytes(line, b"Occupied") {
            continue;
        }
        if contains_bytes(line, b"Virtual") {
            homo = Some(energies.len() as i32 - 1);
            continue;
        }
        let _ = parse_qchem_mo_energy_line(line, &mut energies);
    }

    if homo.is_none() && !energies.is_empty() {
        homo = Some(energies.len() as i32 - 1);
    }

    (energies, homo, hit_closing_dashes)
}

fn read_orbital_energies_block(
    cur: &mut ByteCursor<'_>,
    is_unrestricted: bool,
) -> Option<(Vec<Vec<f64>>, Vec<i32>)> {
    // Skip opening dashed line immediately below "Orbital Energies (a.u.)".
    if let Some(first) = cur.peek_line() {
        if is_dashes_only(trim_ascii(first)) {
            cur.next_line();
        }
    }

    // Advance past blank lines and any "Warning : Irrep of orbital" lines to "Alpha MOs".
    let mut found_alpha = false;
    while let Some(line) = cur.next_line() {
        let t = trim_ascii(line);
        if is_dashes_only(t) {
            return None;
        }
        if contains_bytes(t, b"MOs") {
            found_alpha = true;
            break;
        }
    }
    if !found_alpha {
        return None;
    }

    let (alpha_mo, alpha_homo, hit_dashes) = read_mo_spin_channel(cur);
    if alpha_mo.is_empty() {
        return None;
    }

    let mut mos = vec![alpha_mo];
    let mut homos = vec![alpha_homo.unwrap_or(-1)];

    if !hit_dashes {
        // Advance past blank / warning lines looking for either "Beta MOs" or closing dashes.
        while let Some(line) = cur.next_line() {
            let t = trim_ascii(line);
            if is_dashes_only(t) {
                break;
            }
            if contains_bytes(t, b"Beta MOs") {
                let keep_beta = is_unrestricted || !contains_bytes(t, b"Restricted");
                let (beta_mo, beta_homo, _) = read_mo_spin_channel(cur);
                if keep_beta && !beta_mo.is_empty() {
                    mos.push(beta_mo);
                    homos.push(beta_homo.unwrap_or(-1));
                }
                break;
            }
        }
    }

    Some((mos, homos))
}

fn read_charge_block(cur: &mut ByteCursor<'_>) -> Option<(Vec<f64>, Option<i32>)> {
    // Advance to the dashed separator below the column header.
    let mut saw_dashes = false;
    for _ in 0..8 {
        let line = cur.next_line()?;
        if is_dashes_only(trim_ascii(line)) {
            saw_dashes = true;
            break;
        }
    }
    if !saw_dashes {
        return None;
    }

    let mut charges = Vec::new();
    while let Some(line) = cur.next_line() {
        let t = trim_ascii(line);
        if t.is_empty() || is_dashes_only(t) {
            break;
        }
        let toks: Vec<&[u8]> = split_ws(t).collect();
        if toks.len() < 3 {
            continue;
        }
        if let Some(q) = parse_fortran_f64(toks[2]) {
            charges.push(q);
        }
    }

    if charges.is_empty() {
        return None;
    }

    let mut sum_charge = None;
    if let Some(peeked) = cur.peek_line() {
        if contains_bytes(peeked, b"Sum of atomic charges") {
            if let Some(eq) = peeked.iter().position(|&b| b == b'=') {
                if let Some(v) = split_ws(&peeked[eq + 1..])
                    .next()
                    .and_then(parse_fortran_f64)
                {
                    sum_charge = Some(v.round() as i32);
                }
            }
            cur.next_line();
        }
    }

    Some((charges, sum_charge))
}

fn read_dipole_block(cur: &mut ByteCursor<'_>) -> Option<[f64; 3]> {
    let mut dx = None;
    let mut dy = None;
    let mut dz = None;

    for _ in 0..4 {
        let Some(peeked) = cur.peek_line() else {
            break;
        };
        let t = trim_ascii(peeked);
        if t.is_empty() || is_dashes_only(t) || contains_bytes(t, b"Moment") {
            break;
        }
        cur.next_line();
        let toks: Vec<&[u8]> = split_ws(t).collect();
        if toks.first().copied() == Some(b"Tot") {
            break;
        }
        for pair in toks.chunks_exact(2) {
            let val = if pair[1].iter().all(|&b| b == b'*') {
                Some(f64::NAN)
            } else {
                parse_fortran_f64(pair[1])
            };
            match pair[0] {
                b"X" => dx = val,
                b"Y" => dy = val,
                b"Z" => dz = val,
                _ => {}
            }
        }
        if dx.is_some() && dy.is_some() && dz.is_some() {
            break;
        }
    }

    Some([dx?, dy?, dz?])
}

/// Read a 3 x `natom` Cartesian gradient matrix printed in column blocks (typically 5 or 6 atoms
/// per block) and return it transposed to `[natom][3]` in Hartree / Bohr.
fn read_gradient_block(cur: &mut ByteCursor<'_>, natom: usize) -> Option<Vec<[f64; 3]>> {
    if natom == 0 {
        return None;
    }

    let mut grad = vec![[0.0f64; 3]; natom];
    let mut col_offset = 0usize;

    while col_offset < natom {
        let peeked = cur.peek_line()?;
        let t = trim_ascii(peeked);
        if t.is_empty() {
            break;
        }
        // Column header line must be 1-based integer atom indices.
        let col_indices: Vec<usize> = split_ws(t).filter_map(parse_usize).collect();
        let raw_tok_count = split_ws(t).count();
        if col_indices.is_empty()
            || col_indices.len() != raw_tok_count
            || col_indices[0] != col_offset + 1
        {
            break;
        }
        cur.next_line();
        let block_cols = col_indices.len();

        for (row, expected_digit) in (*b"123").into_iter().enumerate() {
            let row_line = cur.next_line()?;
            let mut vals = Vec::with_capacity(block_cols + 1);
            // Parse leading row index `1`/`2`/`3` (even if abutting a negative float),
            // then parse the row's gradient components.
            let rt = trim_ascii(row_line);
            if rt.first().copied() != Some(expected_digit) {
                return None;
            }
            let rest = &rt[1..];
            if rest.first().is_some_and(u8::is_ascii_digit) {
                return None;
            }
            parse_merged_floats(rest, &mut vals);
            if vals.len() < block_cols {
                return None;
            }
            for (c, &v) in vals.iter().take(block_cols).enumerate() {
                if let Some(atom_grad) = grad.get_mut(col_offset + c) {
                    atom_grad[row] = v;
                }
            }
        }

        col_offset += block_cols;
    }

    (col_offset == natom).then_some(grad)
}

fn read_polarizability_3x3(cur: &mut ByteCursor<'_>, negate: bool) -> Option<[[f64; 3]; 3]> {
    let mut mat = [[0.0f64; 3]; 3];
    let sign = if negate { -1.0 } else { 1.0 };
    for row in &mut mat {
        let line = cur.next_line()?;
        let mut vals = Vec::with_capacity(3);
        parse_merged_floats(line, &mut vals);
        if vals.len() < 3 {
            return None;
        }
        row[0] = vals[0] * sign;
        row[1] = vals[1] * sign;
        row[2] = vals[2] * sign;
    }
    Some(mat)
}

fn read_polarizability_full_tensor(cur: &mut ByteCursor<'_>) -> Option<[[f64; 3]; 3]> {
    for _ in 0..40 {
        let line = cur.next_line()?;
        if contains_bytes(line, b"Full Tensor") {
            // Skip blank line before the 3x3 tensor.
            if let Some(peeked) = cur.peek_line() {
                if trim_ascii(peeked).is_empty() {
                    cur.next_line();
                }
            }
            return read_polarizability_3x3(cur, false);
        }
    }
    None
}

fn read_polarizability_matrix(cur: &mut ByteCursor<'_>) -> Option<[[f64; 3]; 3]> {
    // Skip column index header line ("1  2  3").
    cur.next_line()?;
    let mut mat = [[0.0f64; 3]; 3];
    for (r, row) in mat.iter_mut().enumerate() {
        let line = cur.next_line()?;
        let rt = trim_ascii(line);
        // Row index `1`/`2`/`3` may abut directly against a negative entry (e.g. `1-142.5715328`).
        let expected_digit = b'1' + r as u8;
        if rt.first().copied() != Some(expected_digit) {
            return None;
        }
        let rest = &rt[1..];
        if let Some(&next_b) = rest.first() {
            if next_b.is_ascii_digit() {
                return None;
            }
        }
        let mut vals = Vec::with_capacity(3);
        parse_merged_floats(rest, &mut vals);
        if vals.len() < 3 {
            return None;
        }
        // Q-Chem prints the frequency-job Polarizability Matrix with inverted sign.
        row[0] = -vals[0];
        row[1] = -vals[1];
        row[2] = -vals[2];
    }
    Some(mat)
}

struct VibBlock {
    freqs: Vec<f64>,
    irs: Vec<f64>,
    ramans: Vec<f64>,
    disps: Vec<Vec<[f64; 3]>>,
}

fn read_vibrational_analysis(cur: &mut ByteCursor<'_>, natom: Option<usize>) -> VibBlock {
    let mut out = VibBlock {
        freqs: Vec::new(),
        irs: Vec::new(),
        ramans: Vec::new(),
        disps: Vec::new(),
    };

    while let Some(peeked) = cur.peek_line() {
        // Stop BEFORE consuming the next major section header.
        if contains_bytes(peeked, b"STANDARD THERMODYNAMIC QUANTITIES")
            || contains_bytes(peeked, b"VIBRATIONAL ANHARMONIC ANALYSIS")
            || contains_bytes(peeked, b"Total job time:")
            || contains_bytes(peeked, b"Q-Chem fatal error")
            || contains_bytes(peeked, b"Running Job ")
            || contains_bytes(peeked, b"Welcome to Q-Chem")
        {
            break;
        }

        let line = cur.next_line().expect("peeked line must exist");
        let t = trim_ascii(line);
        if t.is_empty() {
            continue;
        }

        if contains_bytes(t, b"Frequency:") {
            if let Some(colon) = t.iter().position(|&b| b == b':') {
                for tok in split_ws(&t[colon + 1..]) {
                    if let Some(v) = parse_fortran_f64(tok) {
                        out.freqs.push(v);
                    }
                }
            }
        } else if contains_bytes(t, b"IR Intens:") {
            if let Some(colon) = t.iter().position(|&b| b == b':') {
                for tok in split_ws(&t[colon + 1..]) {
                    if let Some(v) = parse_fortran_f64(tok) {
                        out.irs.push(v);
                    }
                }
            }
        } else if contains_bytes(t, b"Raman Intens:") {
            if let Some(colon) = t.iter().position(|&b| b == b':') {
                for tok in split_ws(&t[colon + 1..]) {
                    if let Some(v) = parse_fortran_f64(tok) {
                        out.ramans.push(v);
                    }
                }
            }
        } else {
            let mut toks = split_ws(t);
            if toks.next() == Some(b"X") && toks.next() == Some(b"Y") && toks.next() == Some(b"Z") {
                let mut block_modes: Vec<Vec<[f64; 3]>> = Vec::new();
                let max_rows = natom.unwrap_or(usize::MAX);
                for _ in 0..max_rows {
                    let Some(dpeek) = cur.peek_line() else {
                        break;
                    };
                    let dt = trim_ascii(dpeek);
                    if dt.is_empty()
                        || dt.starts_with(b"TransDip")
                        || dt.starts_with(b"Mode:")
                        || is_dashes_or_empty(dt)
                    {
                        break;
                    }
                    let dline = cur.next_line().expect("peeked disp line must exist");
                    let dtrim = trim_ascii(dline);
                    let first_len = dtrim
                        .iter()
                        .take_while(|b| !b.is_ascii_whitespace())
                        .count();
                    let mut nums = Vec::with_capacity(9);
                    parse_merged_floats(&dtrim[first_len..], &mut nums);
                    let n_modes = nums.len() / 3;
                    if n_modes == 0 {
                        break;
                    }
                    if block_modes.is_empty() {
                        block_modes = vec![Vec::with_capacity(natom.unwrap_or(8)); n_modes];
                    }
                    for (m_idx, mode) in block_modes.iter_mut().enumerate().take(n_modes) {
                        let base = 3 * m_idx;
                        mode.push([nums[base], nums[base + 1], nums[base + 2]]);
                    }
                }
                out.disps.extend(block_modes);
            }
        }
    }

    out
}

fn read_thermo_block(cur: &mut ByteCursor<'_>, header_line: &[u8], calc: &mut CalcData) {
    // Format: "STANDARD THERMODYNAMIC QUANTITIES AT   298.15 K  AND     1.00 ATM"
    let toks: Vec<&[u8]> = split_ws(header_line).collect();
    for i in 1..toks.len() {
        if toks[i].eq_ignore_ascii_case(b"K") {
            if let Some(temp) = parse_fortran_f64(toks[i - 1]) {
                calc.temperature = Some(temp);
            }
        } else if toks[i].eq_ignore_ascii_case(b"ATM") {
            if let Some(press) = parse_fortran_f64(toks[i - 1]) {
                calc.pressure = Some(press);
            }
        }
    }

    let mut enthalpy: Option<f64> = None;
    let mut entropy: Option<f64> = None;

    while let Some(peeked) = cur.peek_line() {
        let t = trim_ascii(peeked);
        if is_dashes_only(t)
            || contains_bytes(t, b"Total job time:")
            || contains_bytes(t, b"Thank you very much")
            || contains_bytes(t, b"Running Job ")
            || contains_bytes(t, b"Welcome to Q-Chem")
        {
            break;
        }
        let line = cur.next_line().expect("peeked thermo line must exist");
        if contains_bytes(line, b"Zero point vibrational energy:") {
            if let Some(kcal) = parse_after_colon_f64(line) {
                calc.zpve = Some(kcal / HARTREE_TO_KCAL_MOL);
            }
        } else if contains_bytes(line, b"Total Enthalpy:") {
            if let Some(kcal) = parse_after_colon_f64(line) {
                let h = kcal / HARTREE_TO_KCAL_MOL;
                enthalpy = Some(h);
                calc.enthalpy = Some(h);
            }
        } else if contains_bytes(line, b"Total Entropy:") {
            if let Some(cal_k) = parse_after_colon_f64(line) {
                let s = cal_k * CAL_MOL_K_TO_HARTREE_K;
                entropy = Some(s);
                calc.entropy = Some(s);
            }
            break;
        }
    }

    if let (Some(h), Some(s), Some(t)) = (enthalpy, entropy, calc.temperature) {
        calc.freeenergy = Some(h - s * t);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn parses_single_point_dft_with_charges_dipole_mos_and_solvation() {
        let log = "\
                  Welcome to Q-Chem
     A Quantum Leap Into The Future Of Chemistry

 Q-Chem 5.4, Q-Chem, Inc., Pleasanton, CA (2021)
 Q-Chem 5.4.2 for Intel X86 EM64T Linux

--------------------------------------------------------------
User input:
--------------------------------------------------------------
$molecule
0 1
O   0.000000   0.000000   0.117300
H   0.000000   0.757200  -0.469200
H   0.000000  -0.757200  -0.469200
$end

$rem
  METHOD = wB97X-D
  BASIS = def2-TZVP
  SOLVENT_METHOD = SMD
$end

$smx
  SOLVENT water
$end
--------------------------------------------------------------
 ----------------------------------------------------------------
             Standard Nuclear Orientation (Angstroms)
    I     Atom           X                Y                Z
 ----------------------------------------------------------------
    1      O       0.0000000000     0.0000000000     0.1173000000
    2      H       0.0000000000     0.7572000000    -0.4692000000
    3      H       0.0000000000    -0.7572000000    -0.4692000000
 ----------------------------------------------------------------
 Nuclear Repulsion Energy =     9.18824100 hartrees
 There are        5 alpha and        5 beta electrons
 Requested basis set is def2-TZVP
 There are 14 shells and 43 basis functions
 Citation of the SMD model:
   C-PCM solvent model [f = (eps-1)/eps], solve by CG
 A restricted SCF calculation will be performed using DIIS
    8     -76.4321000000      2.10e-09 Convergence criterion met
 ---------------------------------------
 SCF   energy in the final basis set =     -76.4321000000
 Total energy in the final basis set =     -76.4412500000

 --------------------------------------------------------------
             Orbital Energies (a.u.) and Symmetries
 --------------------------------------------------------------

 Alpha MOs, Restricted
 -- Occupied --
 -19.210  -1.050  -0.550  -0.420  -0.310
   1 A1    2 A1    1 B2    3 A1    1 B1
 -- Virtual --
   0.080   0.160   0.450
   4 A1    2 B2    5 A1

 Beta MOs, Restricted
 -- Occupied --
 -19.210  -1.050  -0.550  -0.420  -0.310
   1 A1    2 A1    1 B2    3 A1    1 B1
 -- Virtual --
   0.080   0.160   0.450
   4 A1    2 B2    5 A1
 --------------------------------------------------------------

          Ground-State Mulliken Net Atomic Charges

     Atom                 Charge (a.u.)
  ----------------------------------------
      1 O                    -0.642000
      2 H                     0.321000
      3 H                     0.321000
  ----------------------------------------
  Sum of atomic charges =     0.000000

          Ground-State Lowdin Net Atomic Charges

     Atom                 Charge (a.u.)
  ----------------------------------------
      1 O                    -0.510000
      2 H                     0.255000
      3 H                     0.255000
  ----------------------------------------
  Sum of atomic charges =     0.000000

    Dipole Moment (Debye)
         X       0.0000      Y       0.0000      Z      -1.8542
       Tot       1.8542

 Total job time:  3.45s(wall), 12.10s(cpu)
 *  Thank you very much for using Q-Chem.  Have a nice day.  *
";

        let parser = QChemParser;
        let via_reader = parser.parse(Cursor::new(log.as_bytes())).unwrap();
        let via_bytes = parser.parse_bytes(log.as_bytes()).unwrap();
        assert_eq!(via_reader, via_bytes);

        let d = via_bytes;
        assert_eq!(d.package, Package::QChem);
        assert_eq!(d.package_version.as_deref(), Some("5.4.2"));
        assert!(d.success);
        assert_eq!(d.functional.as_deref(), Some("wB97X-D"));
        assert_eq!(d.basis_set.as_deref(), Some("def2-TZVP"));
        assert_eq!(d.solvent_model.as_deref(), Some("SMD-CPCM"));
        assert_eq!(d.solvent.as_deref(), Some("water"));
        assert_eq!(d.charge, Some(0));
        assert_eq!(d.mult, Some(1));
        assert_eq!(d.natom, Some(3));
        assert_eq!(d.nbasis, Some(43));
        assert_eq!(d.nmo, Some(8));
        assert_eq!(d.atomnos.as_deref(), Some(&[8, 1, 1][..]));
        assert_eq!(d.nsteps(), 1);
        assert!((d.atomcoords.as_ref().unwrap()[0][1][1] - 0.7572).abs() < 1e-10);
        assert!((d.final_energy_ev().unwrap() - hartree_to_ev(-76.44125)).abs() < 1e-9);

        // Restricted calculation with symmetries emits only 1 spin channel.
        let mos = d.moenergies.as_ref().unwrap();
        assert_eq!(mos.len(), 1);
        assert_eq!(mos[0].len(), 8);
        assert_eq!(d.homos.as_deref(), Some(&[4][..]));
        assert!((mos[0][4] - hartree_to_ev(-0.310)).abs() < 1e-9);
        assert!((mos[0][5] - hartree_to_ev(0.080)).abs() < 1e-9);

        assert_eq!(d.atomcharges["mulliken"], vec![-0.642, 0.321, 0.321]);
        assert_eq!(d.atomcharges["lowdin"], vec![-0.510, 0.255, 0.255]);
        assert_eq!(d.dipole, Some([0.0, 0.0, -1.8542]));
        assert!((d.wall_time_s.unwrap() - 3.45).abs() < 1e-12);
    }

    #[test]
    fn parses_geometry_optimization_and_multi_block_gradients() {
        // 7-atom molecule to exercise multi-block 6+1 gradient layout.
        let log = "\
 Q-Chem 5.2.0 for Intel X86 EM64T Linux
User input:
--------------------------------------------------------------
$molecule
0 1
$end
$rem
  EXCHANGE b3lyp
  BASIS 6-31G*
$end
--------------------------------------------------------------
             Standard Nuclear Orientation (Angstroms)
    I     Atom           X                Y                Z
 ----------------------------------------------------------------
    1      C       0.0  0.0  0.0
    2      C       1.5  0.0  0.0
    3      H      -0.5  0.9  0.0
    4      H      -0.5 -0.9  0.0
    5      H       2.0  0.9  0.0
    6      H       2.0 -0.9  0.0
    7      H       1.5  0.0  1.0
 ----------------------------------------------------------------
 Total energy in the final basis set = -79.1000000000
 Gradient of SCF Energy
            1           2           3           4           5           6
    1   0.0100000  -0.0200000   0.0010000   0.0020000   0.0030000   0.0040000
    2   0.0110000  -0.0210000   0.0011000   0.0021000   0.0031000   0.0041000
    3   0.0120000  -0.0220000   0.0012000   0.0022000   0.0032000   0.0042000
            7
    1  -0.0050000
    2  -0.0060000
    3  -0.0070000
             Standard Nuclear Orientation (Angstroms)
    I     Atom           X                Y                Z
 ----------------------------------------------------------------
    1      C       0.0  0.0  0.0
    2      C       1.52 0.0  0.0
    3      H      -0.5  0.9  0.0
    4      H      -0.5 -0.9  0.0
    5      H       2.02 0.9  0.0
    6      H       2.02 -0.9 0.0
    7      H       1.52 0.0  1.0
 ----------------------------------------------------------------
 Total energy in the final basis set = -79.1250000000
 Gradient of SCF Energy
            1           2           3           4           5           6
    1   0.0001000  -0.0001000   0.0000000   0.0000000   0.0000000   0.0000000
    2   0.0000000   0.0000000   0.0000000   0.0000000   0.0000000   0.0000000
    3   0.0000000   0.0000000   0.0000000   0.0000000   0.0000000   0.0000000
            7
    1   0.0000000
    2   0.0000000
    3   0.0000000
 **  OPTIMIZATION CONVERGED  **
 Total job time:  12.00s(wall), 24.00s(cpu)
";

        let d = QChemParser.parse_bytes(log.as_bytes()).unwrap();
        assert_eq!(d.functional.as_deref(), Some("b3lyp"));
        assert_eq!(d.basis_set.as_deref(), Some("6-31G*"));
        assert_eq!(d.optdone, Some(true));
        assert!(d.success);
        assert_eq!(d.nsteps(), 2);
        assert_eq!(d.scfenergies.as_ref().unwrap().len(), 2);

        let grads = d.grads.as_ref().unwrap();
        assert_eq!(grads.len(), 2);
        assert_eq!(grads[0].len(), 7);
        assert!((grads[0][0][0] - 0.010).abs() < 1e-12);
        assert!((grads[0][1][2] - (-0.022)).abs() < 1e-12);
        assert!((grads[0][6][0] - (-0.005)).abs() < 1e-12);
        assert!((grads[0][6][1] - (-0.006)).abs() < 1e-12);
        assert!((grads[0][6][2] - (-0.007)).abs() < 1e-12);
        assert!((grads[1][0][0] - 0.0001).abs() < 1e-12);
    }

    #[test]
    fn parses_frequencies_ir_raman_displacements_thermo_and_polarizability() {
        let log = "\
 Q-Chem 4.3.0 for Intel X86 EM64T Linux
             Standard Nuclear Orientation (Angstroms)
    I     Atom           X                Y                Z
 ----------------------------------------------------------------
    1      O       0.000000     0.000000     0.117300
    2      H       0.000000     0.757200    -0.469200
    3      H       0.000000    -0.757200    -0.469200
 ----------------------------------------------------------------
 Polarizability Matrix (a.u.)
            1           2           3
    1  -5.5854984   0.0000000   0.0000000
    2   0.0000000  -0.0409346   0.0000000
    3   0.0000000   0.0000000  -2.3246756

 **                       VIBRATIONAL ANALYSIS                       **

 Mode:                 1                      2                      3
 Frequency:      1630.50                3810.25                3920.75
 Force Cnst:      1.6800                 8.9500                 9.8400
 Red. Mass:       1.0800                 1.0400                 1.0800
 IR Active:          YES                    YES                    YES
 IR Intens:       72.500                  4.200                 45.100
 Raman Active:       YES                    YES                    YES
 Raman Intens:     2.100                 85.400                 18.300
               X      Y      Z        X      Y      Z        X      Y      Z
 O          0.000  0.000 -0.070    0.000  0.000  0.050    0.000  0.070  0.000
 H          0.000 -0.430  0.560    0.000  0.580 -0.400    0.000 -0.560  0.430
 H          0.000  0.430  0.560    0.000 -0.580 -0.400    0.000 -0.560 -0.430
 TransDip   0.000  0.000 -0.100    0.000  0.000  0.020    0.000  0.080  0.000

 STANDARD THERMODYNAMIC QUANTITIES AT   298.15 K  AND     1.00 ATM

   This Molecule has  0 Imaginary Frequencies
   Zero point vibrational energy:       14.398 kcal/mol

   Translational Enthalpy:        0.889 kcal/mol
   Total Enthalpy:               16.769 kcal/mol
   Total Entropy:                45.245  cal/mol.K

 Total job time:  4.20s(wall), 4.10s(cpu)
";

        let d = QChemParser.parse_bytes(log.as_bytes()).unwrap();
        assert_eq!(
            d.vibfreqs.as_deref(),
            Some(&[1630.50, 3810.25, 3920.75][..])
        );
        assert_eq!(d.vibirs.as_deref(), Some(&[72.5, 4.2, 45.1][..]));
        assert_eq!(d.vibramans.as_deref(), Some(&[2.1, 85.4, 18.3][..]));

        let disps = d.vibdisps.as_ref().unwrap();
        assert_eq!(disps.len(), 3);
        assert_eq!(disps[0].len(), 3);
        assert!((disps[0][0][2] - (-0.070)).abs() < 1e-12);
        assert!((disps[1][1][1] - 0.580).abs() < 1e-12);
        assert!((disps[2][2][2] - (-0.430)).abs() < 1e-12);

        let pol = d.polarizability.unwrap();
        assert!((pol[0][0] - 5.5854984).abs() < 1e-7);
        assert!((pol[1][1] - 0.0409346).abs() < 1e-7);
        assert!((pol[2][2] - 2.3246756).abs() < 1e-7);

        assert!((d.temperature.unwrap() - 298.15).abs() < 1e-9);
        assert!((d.pressure.unwrap() - 1.00).abs() < 1e-9);
        assert!((d.zpve.unwrap() - 14.398 / HARTREE_TO_KCAL_MOL).abs() < 1e-10);
        let expected_h = 16.769 / HARTREE_TO_KCAL_MOL;
        let expected_s = 45.245 * CAL_MOL_K_TO_HARTREE_K;
        assert!((d.enthalpy.unwrap() - expected_h).abs() < 1e-10);
        assert!((d.entropy.unwrap() - expected_s).abs() < 1e-12);
        assert!((d.freeenergy.unwrap() - (expected_h - expected_s * 298.15)).abs() < 1e-10);
    }

    #[test]
    fn parses_tddft_rpa_and_qchem6_state100_without_crash() {
        let log = "\
 Q-Chem 6.1.0 for Intel X86 EM64T Linux
 Total energy in the final basis set =     -767.1091612568
 ---------------------------------------------------
          TDDFT/TDA Excitation Energies
 ---------------------------------------------------

 Excited state   1: excitation energy (eV) =    2.9365
 Total energy for state  1:                  -767.00124751 au
    Multiplicity: Triplet
    Strength   :     0.0000000000

 Excited state 100: excitation energy (eV) =    7.6364
 Total energy for state100:                  -766.82851376 au
    Multiplicity: Singlet
    Strength   :     0.1234567890
 ---------------------------------------------------
 *  Thank you very much for using Q-Chem.  Have a nice day.  *
";

        let d = QChemParser.parse_bytes(log.as_bytes()).unwrap();
        assert_eq!(d.package_version.as_deref(), Some("6.1.0"));
        assert!(d.success);
        let ets = d.etenergies.as_ref().unwrap();
        let oscs = d.etoscs.as_ref().unwrap();
        assert_eq!(ets.len(), 2);
        assert_eq!(oscs.len(), 2);
        let exp0 = (-767.00124751 - (-767.1091612568)) * HARTREE_TO_WAVENUMBER;
        let exp1 = (-766.82851376 - (-767.1091612568)) * HARTREE_TO_WAVENUMBER;
        assert!((ets[0] - exp0).abs() < 1e-6);
        assert!((ets[1] - exp1).abs() < 1e-6);
        assert!((oscs[0] - 0.0).abs() < 1e-12);
        assert!((oscs[1] - 0.123456789).abs() < 1e-12);
    }

    #[test]
    fn parses_uhf_spin_s2_orbital_overflow_and_mp_cc_energies() {
        let log = "\
 Q-Chem 4.4.2 for Intel X86 EM64T Linux
User input:
--------------------------------------------------------------
$molecule
1 2
$end
$rem
  method = ccsd(t)
  basis = cc-pvdz
$end
--------------------------------------------------------------
             Standard Nuclear Orientation (Bohr)
    I     Atom           X                Y                Z
 ----------------------------------------------------------------
    1      N       0.0000000000     0.0000000000     0.0000000000
    2      H       0.0000000000     0.0000000000     2.0000000000
 ----------------------------------------------------------------
 Nuclear Repulsion Energy =    3.50000000 hartrees
 There are        4 alpha and        3 beta electrons
 There are 8 shells and 19 basis functions
 An unrestricted SCF calculation will be performed using DIIS
    9     -54.8123456789      1.20E-09 Convergence criterion met
 ---------------------------------------
 <S^2> = 0.7582
 Total energy in the final basis set = -54.8123456789

 --------------------------------------------------------------
                    Orbital Energies (a.u.)
 --------------------------------------------------------------
 Warning : Irrep of orbital(   1) could not be determined

 Alpha MOs
 -- Occupied --
 ******** -14.500  -1.100  -0.500
 -- Virtual --
   0.150   0.420

 Beta MOs
 -- Occupied --
 ******** -14.480  -1.050
 -- Virtual --
  -0.250   0.180   0.450
 --------------------------------------------------------------

 MP2 energy                 = -54.95000000
 CCSD correlation energy    =  -0.16000000
 CCSD total energy          = -54.97234568
 CCSD(T) correlation energy =  -0.00200000
 CCSD(T) total energy       = -54.97434568

 Ground-State ChElPG Net Atomic Charges
 Atom                 Charge (a.u.)
 ----------------------------------------
    1 N                     0.620000
    2 H                     0.380000
 ----------------------------------------
 Total job time:  2.15s(wall), 4.30s(cpu)
";

        let d = QChemParser.parse_bytes(log.as_bytes()).unwrap();
        assert_eq!(d.charge, Some(1));
        assert_eq!(d.mult, Some(2));
        assert!((d.atomcoords.as_ref().unwrap()[0][1][2] - 2.0 * BOHR_TO_ANGSTROM).abs() < 1e-10);
        assert!((d.s2.unwrap() - 0.7582).abs() < 1e-9);

        let mos = d.moenergies.as_ref().unwrap();
        assert_eq!(mos.len(), 2);
        assert_eq!(mos[0].len(), 6);
        assert_eq!(mos[1].len(), 6);
        assert!(mos[0][0].is_nan());
        assert!(mos[1][0].is_nan());
        assert!((mos[0][3] - hartree_to_ev(-0.500)).abs() < 1e-9);
        assert!((mos[1][2] - hartree_to_ev(-1.050)).abs() < 1e-9);
        assert_eq!(d.homos.as_deref(), Some(&[3, 2][..]));

        assert_eq!(d.mpenergies.as_ref().unwrap().len(), 1);
        assert!((d.mpenergies.as_ref().unwrap()[0][0] - hartree_to_ev(-54.95)).abs() < 1e-9);
        assert_eq!(d.ccenergies.as_ref().unwrap().len(), 1);
        assert!((d.ccenergies.as_ref().unwrap()[0] - hartree_to_ev(-54.97434568)).abs() < 1e-9);
        assert_eq!(d.atomcharges["chelpg"], vec![0.62, 0.38]);
    }

    #[test]
    fn handles_unconverged_truncated_and_fragment_logs_gracefully() {
        let log = "\
 Q-Chem 4.2.0 for Intel X86 EM64T Linux
User input:
--------------------------------------------------------------
$molecule
-1 1
$end
$rem
  method = mp2
  basis = 6-31g*
$end
--------------------------------------------------------------
             Standard Nuclear Orientation (Angstroms)
    I     Atom           X                Y                Z
 ----------------------------------------------------------------
    1      O       0.0  0.0  0.0
    2      H       0.9  0.0  0.0
    3      H      -0.2  0.9  0.0
    4      F       2.5  0.0  0.0
 ----------------------------------------------------------------
 There are       10 alpha and       10 beta electrons
 There are 12 shells and 28 basis functions
 Guess MOs from converged MOs on fragments
             Standard Nuclear Orientation (Angstroms)
    I     Atom           X                Y                Z
 ----------------------------------------------------------------
    1      O       0.0  0.0  0.0
    2      H       0.9  0.0  0.0
    3      H      -0.2  0.9  0.0
 ----------------------------------------------------------------
 Total energy in the final basis set = -76.0000000000
 Done with SCF on isolated fragments
   10    -175.8500000000      1.00E-08 Convergence criterion met
 **  MAXIMUM OPTIMIZATION CYCLES REACHED  **
 Q-Chem fatal error occurred in module OPTMAIN.F, line 440:
";

        let d = QChemParser.parse_bytes(log.as_bytes()).unwrap();
        assert!(!d.success);
        assert_eq!(d.optdone, Some(false));
        assert_eq!(d.warnings.len(), 1);
        // Fragment geometry (3 atoms) and fragment SCF energy (-76.0) must be ignored.
        assert_eq!(d.natom, Some(4));
        assert_eq!(d.nsteps(), 1);
        assert_eq!(d.nmo, Some(28));
        // Fallback to "Convergence criterion met" when truncated before "Total energy in the final basis set".
        assert!((d.final_energy_ev().unwrap() - hartree_to_ev(-175.85)).abs() < 1e-9);
    }

    #[test]
    fn parses_rimp2_mp4_and_sos_cis_d0_fallback() {
        let log = "\
 Q-Chem 4.3.0 for Intel X86 EM64T Linux
 Total energy in the final basis set = -2015.1386084466
 RI-MP2 TOTAL ENERGY\t\t=            -2016.4322455221 au
 EHF                    =   -74.964328767
 EMP2                   =   -75.002378705
 EMP3                   =   -75.012879231
 EMP4SDQ                =   -75.016089019
 EMP4                   =   -75.016143404
 -----------------------------------------
 ---------------------------------------------------
           SOS-CIS(D0) Excitation Energies
 ---------------------------------------------------

 Excited state   1: excitation energy (eV) =    1.3269
    Total energy for state   1:  -2016.383482704288
    Strength   :  0.0150
 ---------------------------------------------------
 Have a nice day
";

        let d = QChemParser.parse_bytes(log.as_bytes()).unwrap();
        assert!(d.success);
        let mps = d.mpenergies.as_ref().unwrap();
        assert_eq!(mps.len(), 2);
        assert_eq!(mps[0].len(), 1);
        assert!((mps[0][0] - hartree_to_ev(-2016.4322455221)).abs() < 1e-8);
        assert_eq!(mps[1].len(), 4);
        assert!((mps[1][3] - hartree_to_ev(-75.016143404)).abs() < 1e-8);

        // SOS-CIS(D0) state total energy is relative to SOS-MP2, not HF SCF,
        // so excitation energy falls back to the printed positive eV value.
        let ets = d.etenergies.as_ref().unwrap();
        assert_eq!(ets.len(), 1);
        assert!(ets[0] > 0.0);
        assert!((ets[0] - ev_to_wavenumber(1.3269)).abs() < 1e-6);
        assert_eq!(d.etoscs.as_deref(), Some(&[0.015][..]));
    }

    #[test]
    fn parses_fixed_width_overflows_fragment_input_and_hexfloat_wall_time() {
        let log = "\
 Q-Chem 4.3.0 for Intel X86 EM64T Linux
User input:
--------------------------------------------------------------
$molecule
 1 1
 --
 0 1
 O  0.0  0.0  0.0
 --
 1 1
 Na 2.5  0.0  0.0
$end

$rem
 exchange b3lyp
 basis    def2-svp
$end
--------------------------------------------------------------
             Standard Nuclear Orientation (Angstroms)
    I     Atom           X                Y                Z
 ----------------------------------------------------------------
    1      O       0.000000     0.000000     0.000000
    2      Na      2.500000     0.000000     0.000000
 ----------------------------------------------------------------
 Polarizability Matrix (a.u.)
            1           2           3
    1-142.5715328   8.1707731  -0.0000000
    2   8.1707731 -68.5450458  -0.0000000
    3  -0.0000000  -0.0000000 -11.3467320

 --------------------------------------------------------------
                    Orbital Energies (a.u.)
 --------------------------------------------------------------

 Alpha MOs
 -- Occupied --
 -18.937  -0.107-101.191
 -- Virtual --
  67.0321883.1131883.269
 --------------------------------------------------------------

 Total job time:  0x1.729e4edap+5s(wall), 0x1.730a3b57c4e2fp+5s(cpu)
";

        let d = QChemParser.parse_bytes(log.as_bytes()).unwrap();
        assert!(d.success);
        assert_eq!(d.functional.as_deref(), Some("b3lyp"));
        assert_eq!(d.basis_set.as_deref(), Some("def2-svp"));
        assert_eq!(d.charge, Some(1));
        assert_eq!(d.mult, Some(1));

        let pol = d.polarizability.unwrap();
        assert!((pol[0][0] - 142.5715328).abs() < 1e-7);
        assert!((pol[0][1] - (-8.1707731)).abs() < 1e-7);
        assert!((pol[1][1] - 68.5450458).abs() < 1e-7);
        assert!((pol[2][2] - 11.3467320).abs() < 1e-7);

        let mos = d.moenergies.as_ref().unwrap();
        assert_eq!(mos.len(), 1);
        assert_eq!(mos[0].len(), 6);
        assert_eq!(d.homos.as_deref(), Some(&[2][..]));
        assert!((mos[0][1] - hartree_to_ev(-0.107)).abs() < 1e-9);
        assert!((mos[0][2] - hartree_to_ev(-101.191)).abs() < 1e-9);
        assert!((mos[0][3] - hartree_to_ev(67.032)).abs() < 1e-9);
        assert!((mos[0][4] - hartree_to_ev(1883.113)).abs() < 1e-9);
        assert!((mos[0][5] - hartree_to_ev(1883.269)).abs() < 1e-9);

        // 0x1.729e4edap+5 = 46.3272988...
        let expected_wall = (1.0 + 0x729e4edau64 as f64 / (1u64 << 32) as f64) * 32.0;
        assert!((d.wall_time_s.unwrap() - expected_wall).abs() < 1e-9);
    }

    #[test]
    fn parses_rohf_five_col_mp2_grad_cosmo_hirshfeld_and_monoatomic_thermo() {
        let log = "\
 Intel X86 EM64T Linux Version 4.1.0.1
             Standard Nuclear Orientation (Angstroms)
    I     Atom           X                Y                Z
 ----------------------------------------------------------------
    1      Ar      0.000000     0.000000     0.000000
 ----------------------------------------------------------------
 Nuclear Repulsion Energy =     0.00000000 hartrees
 There are        9 alpha and        8 beta electrons
 There are 6 shells and 15 basis functions
 ==== cosmo data ====
 A restricted open-shell SCF calculation will be performed using DIIS
 Total energy in the final basis set = -526.1000000000
 MP2         total energy =      -526.3500000000 au
 Full Analytical Gradient of MP2 Energy (in au.)
              1
     1    0.00123456
     2   -0.00234567
     3    0.00345678
 --------------------------------------------------------------
                    Orbital Energies (a.u.)
 --------------------------------------------------------------
 Alpha MOs
 -- Occupied --
 -10.0  -1.0
 -- Virtual --
   0.5
 Beta MOs
 -- Occupied --
  -9.8
 -- Virtual --
  -0.2   0.6
 --------------------------------------------------------------
 Hirshfeld Atomic Charges
 Atom                 Charge (a.u.)
 ----------------------------------------
    1 Ar                    1.000000
 ----------------------------------------
 STANDARD THERMODYNAMIC QUANTITIES AT   298.15 K  AND     1.00 ATM

   Translational Enthalpy:        0.889 kcal/mol
   Total Enthalpy:                1.481 kcal/mol
   Total Entropy:                36.983  cal/mol.K

 Total job time:  0.50s(wall), 0.50s(cpu)
";

        let d = QChemParser.parse_bytes(log.as_bytes()).unwrap();
        assert_eq!(d.package_version.as_deref(), Some("4.1.0.1"));
        assert_eq!(d.charge, Some(1));
        assert_eq!(d.mult, Some(2));
        assert_eq!(d.solvent_model.as_deref(), Some("COSMO"));
        assert_eq!(d.homos.as_deref(), Some(&[1, 0][..]));
        assert_eq!(d.moenergies.as_ref().unwrap().len(), 2);
        assert_eq!(d.atomcharges["hirshfeld"], vec![1.0]);
        assert!((d.grads.as_ref().unwrap()[0][0][0] - 0.00123456).abs() < 1e-12);
        assert!((d.grads.as_ref().unwrap()[0][0][1] - (-0.00234567)).abs() < 1e-12);
        assert_eq!(d.zpve, None);
        assert!((d.enthalpy.unwrap() - 1.481 / HARTREE_TO_KCAL_MOL).abs() < 1e-10);
        assert!((d.entropy.unwrap() - 36.983 * CAL_MOL_K_TO_HARTREE_K).abs() < 1e-12);
    }
}

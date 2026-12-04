//! Whole-buffer SIMD parser for xTB (GFN0/GFN1/GFN2-xTB / GFN-FF) log files.
//!
//! Uses a single precompiled `AhoCorasick` automaton with `MatchKind::LeftmostLongest`
//! over `&[u8]` plus `ByteCursor` / `enclosing_line` for high-throughput parsing.

use std::io::BufRead;
use std::sync::OnceLock;

use aho_corasick::{AhoCorasick, MatchKind};
use memchr::memrchr;

use crate::constants::{
    au_to_debye, bohr_to_angstrom, hartree_to_ev, AU_TO_DEBYE, CAL_MOL_K_TO_HARTREE_K,
};
use crate::elements::symbol_to_atomic_number;
use crate::model::{CalcData, Package, Result};
use crate::parsers::LogParser;
use crate::scan::{
    contains_bytes, enclosing_line, find_bytes, parse_fortran_f64, parse_i32, parse_usize,
    split_ws, trim_ascii, ByteCursor,
};

pub struct XtbParser;

const PAT_VERSION: usize = 0;
const PAT_PROGRAM_CALL: usize = 1;
const PAT_GFN2_BOX: usize = 2;
const PAT_GFN1_BOX: usize = 3;
const PAT_GFN0_BOX: usize = 4;
const PAT_GFNFF_BOX: usize = 5;
const PAT_HAMILTONIAN: usize = 6;
const PAT_GBSA_SOLV: usize = 7;
const PAT_ALPB_SOLV: usize = 8;
const PAT_GB_MODEL: usize = 9;
const PAT_SOLV_MODEL: usize = 10;
const PAT_ARROW_SOLVENT: usize = 11;
const PAT_SOLVENT_TITLE: usize = 12;
const PAT_NET_CHARGE: usize = 13;
const PAT_TOTAL_CHARGE: usize = 14;
const PAT_UNPAIRED_ELEC: usize = 15;
const PAT_SPIN_SETUP: usize = 16;
const PAT_NBASIS: usize = 17;
const PAT_NATOMIC_ORB: usize = 18;
const PAT_OPT_ENERGY: usize = 19;
const PAT_TOTAL_ENERGY_CAPS: usize = 20;
const PAT_SUMMARY_ENERGY: usize = 21;
const PAT_TOTAL_ENTHALPY: usize = 22;
const PAT_TOTAL_FREE_CAPS: usize = 23;
const PAT_TOTAL_FREE_LOWER: usize = 24;
const PAT_ZPVE: usize = 25;
const PAT_THERMO_TABLE: usize = 26;
const PAT_FINAL_STRUCT: usize = 27;
const PAT_TURBO_COORD: usize = 28;
const PAT_COORDS_HDR: usize = 29;
const PAT_ORBITAL_HDR: usize = 30;
const PAT_COVCN_TABLE: usize = 31;
const PAT_GFN1_CHARGES: usize = 32;
const PAT_DIPOLE: usize = 33;
const PAT_FREQ_PRINTOUT: usize = 34;
const PAT_PROJ_VIB_FREQ: usize = 35;
const PAT_PROJ_FREQ: usize = 36;
const PAT_EIGVAL: usize = 37;
const PAT_MOL_ALPHA_UTF8: usize = 38;
const PAT_MOL_ALPHA_ASCII: usize = 39;
const PAT_OPT_CONV: usize = 40;
const PAT_OPT_FAIL: usize = 41;
const PAT_NORMAL_TERM: usize = 42;
const PAT_FINISHED_RUN: usize = 43;
const PAT_ABNORMAL_TERM: usize = 44;
const PAT_WALL_TIME: usize = 45;
const PAT_TURBO_GRAD: usize = 46;

static XTB_AC: OnceLock<AhoCorasick> = OnceLock::new();

fn xtb_matcher() -> &'static AhoCorasick {
    XTB_AC.get_or_init(|| {
        AhoCorasick::builder()
            .match_kind(MatchKind::LeftmostLongest)
            .build([
                "xtb version",                              // 0
                "program call",                             // 1
                "G F N 2 - x T B",                          // 2
                "G F N 1 - x T B",                          // 3
                "G F N 0 - x T B",                          // 4
                "G F N - F F",                              // 5
                "Hamiltonian",                              // 6
                "GBSA solvation",                           // 7
                "ALPB solvation",                           // 8
                "Generalized Born model",                   // 9
                "Solvation model",                          // 10
                "-> solvent",                               // 11
                "Solvent",                                  // 12
                "net charge",                               // 13
                "total charge",                             // 14
                "unpaired electrons",                       // 15
                ":  spin",                                  // 16
                "# basis functions",                        // 17
                "# atomic orbitals",                        // 18
                "* total energy",                           // 19
                "TOTAL ENERGY",                             // 20
                ":: total energy",                          // 21
                "TOTAL ENTHALPY",                           // 22
                "TOTAL FREE ENERGY",                        // 23
                "total free energy",                        // 24
                "zero point energy",                        // 25
                "temp. (K)",                                // 26
                "final structure:",                         // 27
                "$coord",                                   // 28
                "Coordinates (",                            // 29
                "Energy/Eh",                                // 30
                "covCN",                                    // 31
                "Mulliken/CM5 charges",                     // 32
                "molecular dipole:",                        // 33
                "Frequency Printout",                       // 34
                "projected vibrational frequencies",        // 35
                "projected frequencies",                    // 36
                "eigval :",                                 // 37
                "Mol. \u{03b1}(0)",                         // 38
                "Mol. alpha(0)",                            // 39
                "GEOMETRY OPTIMIZATION CONVERGED",          // 40
                "FAILED TO CONVERGE GEOMETRY OPTIMIZATION", // 41
                "normal termination of xtb",                // 42
                "* finished run on",                        // 43
                "abnormal termination of xtb",              // 44
                "wall-time:",                               // 45
                "$grad",                                    // 46
            ])
            .expect("static xTB AhoCorasick patterns must compile")
    })
}

impl LogParser for XtbParser {
    fn package(&self) -> Package {
        Package::Xtb
    }

    fn parse<R: BufRead>(&self, mut reader: R) -> Result<CalcData> {
        let mut buf = Vec::new();
        reader.read_to_end(&mut buf)?;
        self.parse_bytes(&buf)
    }

    fn parse_bytes(&self, bytes: &[u8]) -> Result<CalcData> {
        let ac = xtb_matcher();
        let mut calc = CalcData::new(Package::Xtb);

        let mut opt_energies_ev: Vec<f64> = Vec::new();
        let mut final_energy_ev: Option<f64> = None;
        let mut summary_energy_ev: Option<f64> = None;
        let mut atomcoords: Vec<Vec<[f64; 3]>> = Vec::new();
        let mut grads: Vec<Vec<[f64; 3]>> = Vec::new();
        let mut vibfreqs: Vec<f64> = Vec::new();
        let mut vibirs: Vec<f64> = Vec::new();
        let mut saw_total_wall_time = false;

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
                PAT_VERSION => {
                    if calc.package_version.is_none() {
                        if let Some(p) = find_bytes(line, b"xtb version") {
                            if let Some(tok) = split_ws(&line[p + 11..]).next() {
                                calc.package_version =
                                    Some(String::from_utf8_lossy(tok).into_owned());
                            }
                        }
                    }
                }

                PAT_PROGRAM_CALL => {
                    parse_program_call(line, &mut calc);
                }

                PAT_GFN2_BOX => {
                    calc.functional = Some("GFN2-xTB".to_string());
                }
                PAT_GFN1_BOX => {
                    calc.functional = Some("GFN1-xTB".to_string());
                }
                PAT_GFN0_BOX => {
                    calc.functional = Some("GFN0-xTB".to_string());
                }
                PAT_GFNFF_BOX => {
                    calc.functional = Some("GFN-FF".to_string());
                }

                PAT_HAMILTONIAN => {
                    // Match SETUP box row `:  Hamiltonian   GFN2-xTB   :` (skip `* Hamiltonian:`).
                    let trimmed = trim_ascii(line);
                    if trimmed.starts_with(b":") {
                        if let Some(p) = find_bytes(trimmed, b"Hamiltonian") {
                            for tok in split_ws(&trimmed[p + 11..]) {
                                if tok != b":" {
                                    calc.functional =
                                        Some(String::from_utf8_lossy(tok).into_owned());
                                    break;
                                }
                            }
                        }
                    }
                }

                PAT_GBSA_SOLV => {
                    if setup_bool_is_true(line, b"GBSA solvation") {
                        calc.solvent_model = Some("GBSA".to_string());
                    }
                }

                PAT_ALPB_SOLV => {
                    if setup_bool_is_true(line, b"ALPB solvation") {
                        calc.solvent_model = Some("ALPB".to_string());
                    }
                }

                PAT_GB_MODEL => {
                    if contains_bytes(line, b"(ALPB)") {
                        calc.solvent_model = Some("ALPB".to_string());
                    } else if contains_bytes(line, b"(GBSA)") {
                        calc.solvent_model = Some("GBSA".to_string());
                    }
                }

                PAT_SOLV_MODEL => {
                    if let Some(p) = find_bytes(line, b"Solvation model") {
                        if let Some(val) = first_value_token(&line[p + 15..]) {
                            calc.solvent_model = Some(val);
                        }
                    }
                }

                PAT_ARROW_SOLVENT => {
                    if let Some(p) = find_bytes(line, b"-> solvent") {
                        if let Some(val) = first_value_token(&line[p + 10..]) {
                            if !is_non_solvent_word(&val) {
                                calc.solvent = Some(val);
                            }
                        }
                    }
                }

                PAT_SOLVENT_TITLE => {
                    let trimmed = trim_ascii(line);
                    if trimmed.starts_with(b"Solvent") {
                        if let Some(val) = first_value_token(&trimmed[7..]) {
                            if !is_non_solvent_word(&val) {
                                calc.solvent = Some(val);
                            }
                        }
                    }
                }

                PAT_NET_CHARGE => {
                    if let Some(p) = find_bytes(line, b"net charge") {
                        if let Some(c) = first_i32_token(&line[p + 10..]) {
                            calc.charge = Some(c);
                        }
                    }
                }

                PAT_TOTAL_CHARGE => {
                    if let Some(p) = find_bytes(line, b"total charge") {
                        if let Some(val) = first_f64_token(&line[p + 12..]) {
                            calc.charge = Some(val.round() as i32);
                        }
                    }
                }

                PAT_UNPAIRED_ELEC => {
                    if let Some(p) = find_bytes(line, b"unpaired electrons") {
                        if let Some(n) = first_i32_token(&line[p + 18..]) {
                            if n >= 0 {
                                calc.mult = Some(n + 1);
                            }
                        }
                    }
                }

                PAT_SPIN_SETUP => {
                    if calc.mult.is_none() {
                        if let Some(p) = find_bytes(line, b":  spin") {
                            let rest = &line[p + 7..];
                            // Only match the exact `spin` field, not `spin polarization`.
                            if rest.first().is_some_and(u8::is_ascii_whitespace) {
                                if let Some(tok) = split_ws(rest).find(|&t| t != b":") {
                                    if let Some(n) = parse_i32(tok) {
                                        if n >= 0 {
                                            calc.mult = Some(n + 1);
                                        }
                                    } else if let Some(s) = parse_fortran_f64(tok) {
                                        if s >= 0.0 {
                                            calc.mult = Some((2.0 * s).round() as i32 + 1);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                PAT_NBASIS => {
                    if let Some(p) = find_bytes(line, b"# basis functions") {
                        if let Some(nb) = first_usize_token(&line[p + 17..]) {
                            calc.nbasis = Some(nb);
                        }
                    }
                }

                PAT_NATOMIC_ORB => {
                    if let Some(p) = find_bytes(line, b"# atomic orbitals") {
                        if let Some(nao) = first_usize_token(&line[p + 17..]) {
                            calc.nmo = Some(nao);
                            if calc.nbasis.is_none() {
                                calc.nbasis = Some(nao);
                            }
                        }
                    }
                }

                PAT_OPT_ENERGY => {
                    if let Some(p) = find_bytes(line, b"* total energy") {
                        if let Some(ha) = first_f64_token(&line[p + 14..]) {
                            opt_energies_ev.push(hartree_to_ev(ha));
                        }
                    }
                }

                PAT_TOTAL_ENERGY_CAPS => {
                    if let Some(p) = find_bytes(line, b"TOTAL ENERGY") {
                        if let Some(ha) = first_f64_token(&line[p + 12..]) {
                            final_energy_ev = Some(hartree_to_ev(ha));
                        }
                    }
                }

                PAT_SUMMARY_ENERGY => {
                    if let Some(p) = find_bytes(line, b":: total energy") {
                        if let Some(ha) = first_f64_token(&line[p + 15..]) {
                            summary_energy_ev = Some(hartree_to_ev(ha));
                        }
                    }
                }

                PAT_TOTAL_ENTHALPY => {
                    if let Some(p) = find_bytes(line, b"TOTAL ENTHALPY") {
                        if let Some(ha) = first_f64_token(&line[p + 14..]) {
                            calc.enthalpy = Some(ha);
                        }
                    }
                }

                PAT_TOTAL_FREE_CAPS => {
                    if let Some(p) = find_bytes(line, b"TOTAL FREE ENERGY") {
                        if let Some(ha) = first_f64_token(&line[p + 17..]) {
                            calc.freeenergy = Some(ha);
                        }
                    }
                }

                PAT_TOTAL_FREE_LOWER => {
                    if calc.freeenergy.is_none() {
                        if let Some(p) = find_bytes(line, b"total free energy") {
                            if let Some(ha) = first_f64_token(&line[p + 17..]) {
                                calc.freeenergy = Some(ha);
                            }
                        }
                    }
                }

                PAT_ZPVE => {
                    if let Some(p) = find_bytes(line, b"zero point energy") {
                        if let Some(ha) = first_f64_token(&line[p + 17..]) {
                            calc.zpve = Some(ha);
                        }
                    }
                }

                PAT_THERMO_TABLE => {
                    let mut cur = ByteCursor::from_offset(bytes, next_line_start);
                    let (temp_k, entropy_ha_k) = parse_thermo_table(&mut cur);
                    if let Some(t) = temp_k {
                        calc.temperature = Some(t);
                    }
                    if let Some(s) = entropy_ha_k {
                        calc.entropy = Some(s);
                    }
                    pos = cur.pos();
                }

                PAT_FINAL_STRUCT => {
                    let mut cur = ByteCursor::from_offset(bytes, next_line_start);
                    let (atoms, coords) = parse_final_structure(&mut cur);
                    if !coords.is_empty() {
                        if !atoms.is_empty() {
                            calc.natom = Some(atoms.len());
                            calc.atomnos = Some(atoms);
                        }
                        atomcoords.push(coords);
                    }
                    pos = cur.pos();
                }

                PAT_TURBO_COORD => {
                    if trim_ascii(line).starts_with(b"$coord") {
                        let mut cur = ByteCursor::from_offset(bytes, next_line_start);
                        let (atoms, coords) = parse_turbomole_coord(&mut cur);
                        if !coords.is_empty() {
                            if calc.atomnos.is_none() && !atoms.is_empty() {
                                calc.natom = Some(atoms.len());
                                calc.atomnos = Some(atoms);
                            }
                            atomcoords.push(coords);
                        }
                        pos = cur.pos();
                    }
                }

                PAT_COORDS_HDR => {
                    let is_bohr = contains_bytes(line, b"Bohr")
                        || contains_bytes(line, b"bohr")
                        || contains_bytes(line, b"a.u.");
                    let is_ang = contains_bytes(line, b"Angstrom")
                        || contains_bytes(line, b"angstrom")
                        || contains_bytes(line, b"\xC3\x85");
                    if is_bohr || is_ang {
                        let mut cur = ByteCursor::from_offset(bytes, next_line_start);
                        let (atoms, coords) = parse_generic_coord_table(&mut cur, is_bohr);
                        if !coords.is_empty() {
                            if calc.atomnos.is_none() && !atoms.is_empty() {
                                calc.natom = Some(atoms.len());
                                calc.atomnos = Some(atoms);
                            }
                            atomcoords.push(coords);
                        }
                        pos = cur.pos();
                    }
                }

                PAT_ORBITAL_HDR => {
                    if contains_bytes(line, b"Occupation") && contains_bytes(line, b"Energy/eV") {
                        let mut cur = ByteCursor::from_offset(bytes, next_line_start);
                        if let Some((energies_ev, homo_idx)) = parse_orbital_table(&mut cur) {
                            if !energies_ev.is_empty() {
                                calc.nmo = Some(energies_ev.len());
                                calc.moenergies = Some(vec![energies_ev]);
                                if let Some(h) = homo_idx {
                                    calc.homos = Some(vec![h]);
                                }
                            }
                        }
                        pos = cur.pos();
                    }
                }

                PAT_COVCN_TABLE => {
                    let toks: Vec<&[u8]> = split_ws(line).collect();
                    if toks.len() >= 4 && toks[0] == b"#" && toks[1] == b"Z" && toks[2] == b"covCN"
                    {
                        let is_eeq = contains_bytes(line, b"EEQ")
                            || matches!(
                                calc.functional.as_deref(),
                                Some("GFN0-xTB") | Some("GFN-FF")
                            );
                        let mut cur = ByteCursor::from_offset(bytes, next_line_start);
                        let (atoms, charges) = parse_covcn_charges(&mut cur);
                        if !atoms.is_empty() && calc.atomnos.is_none() {
                            calc.natom = Some(atoms.len());
                            calc.atomnos = Some(atoms);
                        }
                        if !charges.is_empty() {
                            if calc.natom.is_none() {
                                calc.natom = Some(charges.len());
                            }
                            let key = if is_eeq { "eeq" } else { "mulliken" };
                            calc.atomcharges.insert(key.to_string(), charges);
                        }
                        pos = cur.pos();
                    }
                }

                PAT_GFN1_CHARGES => {
                    let mut cur = ByteCursor::from_offset(bytes, next_line_start);
                    let (mulliken, cm5) = parse_gfn1_charges(&mut cur);
                    if !mulliken.is_empty() {
                        if calc.natom.is_none() {
                            calc.natom = Some(mulliken.len());
                        }
                        calc.atomcharges.insert("mulliken".to_string(), mulliken);
                    }
                    if !cm5.is_empty() {
                        calc.atomcharges.insert("cm5".to_string(), cm5);
                    }
                    pos = cur.pos();
                }

                PAT_DIPOLE => {
                    let mut cur = ByteCursor::from_offset(bytes, next_line_start);
                    if let Some(dip) = parse_dipole_block(&mut cur) {
                        calc.dipole = Some(dip);
                    }
                    pos = cur.pos();
                }

                PAT_FREQ_PRINTOUT | PAT_PROJ_VIB_FREQ | PAT_PROJ_FREQ => {
                    let mut cur = ByteCursor::from_offset(bytes, next_line_start);
                    let (freqs, irs) = parse_frequency_section(&mut cur);
                    if !freqs.is_empty() {
                        vibfreqs = freqs;
                        vibirs = irs;
                    }
                    pos = cur.pos();
                }

                PAT_EIGVAL => {
                    if let Some(colon) = line.iter().position(|&b| b == b':') {
                        for tok in split_ws(&line[colon + 1..]) {
                            if let Some(v) = parse_fortran_f64(tok) {
                                vibfreqs.push(v);
                            }
                        }
                    }
                }

                PAT_MOL_ALPHA_UTF8 | PAT_MOL_ALPHA_ASCII => {
                    if let Some(colon) = line.iter().position(|&b| b == b':') {
                        if let Some(alpha) = first_f64_token(&line[colon + 1..]) {
                            calc.polarizability =
                                Some([[alpha, 0.0, 0.0], [0.0, alpha, 0.0], [0.0, 0.0, alpha]]);
                        }
                    }
                }

                PAT_OPT_CONV => {
                    calc.optdone = Some(true);
                }

                PAT_OPT_FAIL => {
                    calc.optdone = Some(false);
                }

                PAT_NORMAL_TERM | PAT_FINISHED_RUN => {
                    calc.success = true;
                }

                PAT_ABNORMAL_TERM => {
                    calc.success = false;
                }

                PAT_WALL_TIME => {
                    let is_total_block = previous_line_is_total(bytes, abs_start);
                    if is_total_block || (!saw_total_wall_time && calc.wall_time_s.is_none()) {
                        if let Some(p) = find_bytes(line, b"wall-time:") {
                            if let Some(secs) = parse_xtb_duration(&line[p + 10..]) {
                                calc.wall_time_s = Some(secs);
                                if is_total_block {
                                    saw_total_wall_time = true;
                                }
                            }
                        }
                    }
                }

                PAT_TURBO_GRAD if trim_ascii(line).starts_with(b"$grad") => {
                    let mut cur = ByteCursor::from_offset(bytes, next_line_start);
                    let g = parse_turbomole_grad(&mut cur);
                    if !g.is_empty() {
                        grads.push(g);
                    }
                    pos = cur.pos();
                }

                _ => {}
            }
        }

        // Finalize energies: prefer opt trajectory with final high-precision energy patched in.
        if !opt_energies_ev.is_empty() {
            if let Some(fe) = final_energy_ev {
                if let Some(last) = opt_energies_ev.last_mut() {
                    *last = fe;
                }
            }
            calc.scfenergies = Some(opt_energies_ev);
        } else if let Some(fe) = final_energy_ev.or(summary_energy_ev) {
            calc.scfenergies = Some(vec![fe]);
        }

        if !atomcoords.is_empty() {
            calc.atomcoords = Some(atomcoords);
        }
        if !grads.is_empty() {
            calc.grads = Some(grads);
        }
        if !vibfreqs.is_empty() {
            let n = vibfreqs.len();
            calc.vibfreqs = Some(vibfreqs);
            if vibirs.len() == n {
                calc.vibirs = Some(vibirs);
            }
        }

        Ok(calc)
    }
}

fn parse_program_call(line: &[u8], calc: &mut CalcData) {
    let Some(colon) = line.iter().position(|&b| b == b':') else {
        return;
    };
    let toks: Vec<&[u8]> = split_ws(&line[colon + 1..]).collect();
    let mut i = 0;
    while i < toks.len() {
        let t = toks[i];
        if (t == b"--uhf" || t == b"-u") && i + 1 < toks.len() {
            if let Some(n) = parse_i32(toks[i + 1]) {
                if n >= 0 {
                    calc.mult = Some(n + 1);
                }
            }
            i += 2;
        } else if (t == b"--chrg" || t == b"-c") && i + 1 < toks.len() {
            if let Some(c) = parse_i32(toks[i + 1]) {
                calc.charge = Some(c);
            }
            i += 2;
        } else if t == b"--alpb" && i + 1 < toks.len() {
            calc.solvent_model = Some("ALPB".to_string());
            calc.solvent = Some(String::from_utf8_lossy(toks[i + 1]).into_owned());
            i += 2;
        } else if let Some(solv) = t.strip_prefix(b"--alpb=") {
            calc.solvent_model = Some("ALPB".to_string());
            if !solv.is_empty() {
                calc.solvent = Some(String::from_utf8_lossy(solv).into_owned());
            }
            i += 1;
        } else if t == b"--gbsa" && i + 1 < toks.len() {
            calc.solvent_model = Some("GBSA".to_string());
            calc.solvent = Some(String::from_utf8_lossy(toks[i + 1]).into_owned());
            i += 2;
        } else if let Some(solv) = t.strip_prefix(b"--gbsa=") {
            calc.solvent_model = Some("GBSA".to_string());
            if !solv.is_empty() {
                calc.solvent = Some(String::from_utf8_lossy(solv).into_owned());
            }
            i += 1;
        } else {
            i += 1;
        }
    }
}

fn setup_bool_is_true(line: &[u8], key: &[u8]) -> bool {
    let Some(p) = find_bytes(line, key) else {
        return false;
    };
    for tok in split_ws(&line[p + key.len()..]) {
        if tok == b":" {
            continue;
        }
        return tok.eq_ignore_ascii_case(b"true");
    }
    false
}

fn first_value_token(slice: &[u8]) -> Option<String> {
    for tok in split_ws(slice) {
        if tok == b":" || tok == b"=" {
            continue;
        }
        return Some(String::from_utf8_lossy(tok).into_owned());
    }
    None
}

fn is_non_solvent_word(word: &str) -> bool {
    let lower = word.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "false" | "true" | "none" | "model" | "accessible" | "surface" | "area" | "grid" | "radii"
    )
}

fn first_i32_token(slice: &[u8]) -> Option<i32> {
    for tok in split_ws(slice) {
        if tok == b":" || tok == b"=" || tok == b"|" {
            continue;
        }
        if let Some(v) = parse_i32(tok) {
            return Some(v);
        }
    }
    None
}

fn first_usize_token(slice: &[u8]) -> Option<usize> {
    for tok in split_ws(slice) {
        if tok == b":" || tok == b"=" || tok == b"|" {
            continue;
        }
        if let Some(v) = parse_usize(tok) {
            return Some(v);
        }
    }
    None
}

fn first_f64_token(slice: &[u8]) -> Option<f64> {
    for tok in split_ws(slice) {
        if tok == b":" || tok == b"=" || tok == b"|" {
            continue;
        }
        if let Some(v) = parse_fortran_f64(tok) {
            return Some(v);
        }
    }
    None
}

fn parse_final_structure(cur: &mut ByteCursor<'_>) -> (Vec<i32>, Vec<[f64; 3]>) {
    // Skip `================` banner underline if present.
    if let Some(l) = cur.peek_line() {
        if trim_ascii(l).starts_with(b"===") {
            cur.next_line();
        }
    }

    // Peek the first line to distinguish Turbomole `$coord`, XYZ (`<natom>`), and SDF/MOL.
    let start_pos = cur.pos();
    let Some(first_line) = cur.next_line() else {
        return (Vec::new(), Vec::new());
    };
    let t0 = trim_ascii(first_line);

    if t0.starts_with(b"$coord") {
        return parse_turbomole_coord(cur);
    }

    // XYZ format: single positive integer `<natom>`, followed by 1 comment line, then `<natom>`
    // lines of `SYM  X  Y  Z` in Angstroms.
    let first_toks: Vec<&[u8]> = split_ws(t0).collect();
    if first_toks.len() == 1 {
        if let Some(expected_n) = parse_usize(first_toks[0]) {
            if expected_n > 0 {
                // Skip XYZ comment line.
                let _ = cur.next_line();
                let mut atoms = Vec::with_capacity(expected_n);
                let mut coords = Vec::with_capacity(expected_n);
                for _ in 0..expected_n {
                    let line_start = cur.pos();
                    let Some(l) = cur.next_line() else {
                        break;
                    };
                    let t = trim_ascii(l);
                    if t.is_empty() {
                        break;
                    }
                    let toks: Vec<&[u8]> = split_ws(t).collect();
                    if toks.len() < 4 {
                        cur.set_pos(line_start);
                        break;
                    }
                    let sym = String::from_utf8_lossy(toks[0]);
                    let (Some(z_num), Some(x), Some(y), Some(z)) = (
                        symbol_to_atomic_number(&sym),
                        parse_fortran_f64(toks[1]),
                        parse_fortran_f64(toks[2]),
                        parse_fortran_f64(toks[3]),
                    ) else {
                        cur.set_pos(line_start);
                        break;
                    };
                    atoms.push(z_num);
                    coords.push([x, y, z]);
                }
                if !coords.is_empty() {
                    return (atoms, coords);
                }
            }
        }
    }

    // SDF / MOL V2000 format: rewind to `start_pos`, scan up to 6 lines for `V2000` counts line.
    cur.set_pos(start_pos);
    let mut sdf_natom = None;
    for _ in 0..6 {
        let Some(l) = cur.next_line() else {
            break;
        };
        if contains_bytes(l, b"V2000") {
            // Standard V2000 counts line: first 3 columns are natom (also whitespace-separated for <100).
            if l.len() >= 3 {
                sdf_natom =
                    parse_usize(&l[..3]).or_else(|| split_ws(l).next().and_then(parse_usize));
            } else {
                sdf_natom = split_ws(l).next().and_then(parse_usize);
            }
            break;
        }
    }

    if let Some(n_expected) = sdf_natom {
        let mut atoms = Vec::with_capacity(n_expected);
        let mut coords = Vec::with_capacity(n_expected);
        for _ in 0..n_expected {
            let line_start = cur.pos();
            let Some(l) = cur.next_line() else {
                break;
            };
            let t = trim_ascii(l);
            if t.starts_with(b"M  END") || t.starts_with(b"$$$$") {
                break;
            }
            let toks: Vec<&[u8]> = split_ws(t).collect();
            if toks.len() < 4 {
                cur.set_pos(line_start);
                break;
            }
            let sym = String::from_utf8_lossy(toks[3]);
            let (Some(x), Some(y), Some(z), Some(z_num)) = (
                parse_fortran_f64(toks[0]),
                parse_fortran_f64(toks[1]),
                parse_fortran_f64(toks[2]),
                symbol_to_atomic_number(&sym),
            ) else {
                cur.set_pos(line_start);
                break;
            };
            atoms.push(z_num);
            coords.push([x, y, z]);
        }
        return (atoms, coords);
    }

    // Fallback: rewind if unknown structure format.
    cur.set_pos(start_pos);
    (Vec::new(), Vec::new())
}

fn parse_turbomole_coord(cur: &mut ByteCursor<'_>) -> (Vec<i32>, Vec<[f64; 3]>) {
    let mut atoms = Vec::new();
    let mut coords = Vec::new();

    while let Some(l) = cur.peek_line() {
        let t = trim_ascii(l);
        if t.is_empty() || t.starts_with(b"$") {
            if t.starts_with(b"$end") {
                cur.next_line();
            }
            break;
        }
        let toks: Vec<&[u8]> = split_ws(t).collect();
        if toks.len() < 4 {
            break;
        }
        let sym = String::from_utf8_lossy(toks[3]);
        let (Some(x), Some(y), Some(z), Some(z_num)) = (
            parse_fortran_f64(toks[0]),
            parse_fortran_f64(toks[1]),
            parse_fortran_f64(toks[2]),
            symbol_to_atomic_number(&sym),
        ) else {
            break;
        };
        cur.next_line();
        atoms.push(z_num);
        coords.push([
            bohr_to_angstrom(x),
            bohr_to_angstrom(y),
            bohr_to_angstrom(z),
        ]);
    }

    (atoms, coords)
}

fn parse_generic_coord_table(cur: &mut ByteCursor<'_>, is_bohr: bool) -> (Vec<i32>, Vec<[f64; 3]>) {
    let mut atoms = Vec::new();
    let mut coords = Vec::new();

    // Skip optional dashes / blank header lines.
    for _ in 0..3 {
        let Some(l) = cur.peek_line() else {
            return (atoms, coords);
        };
        let t = trim_ascii(l);
        if t.is_empty() || t.starts_with(b"---") || t.starts_with(b"===") {
            cur.next_line();
        } else {
            break;
        }
    }

    while let Some(l) = cur.peek_line() {
        let t = trim_ascii(l);
        if t.is_empty() || t.starts_with(b"---") {
            cur.next_line();
            break;
        }
        let toks: Vec<&[u8]> = split_ws(t).collect();
        if toks.len() < 4 {
            break;
        }
        // Support `SYM X Y Z`, `IDX SYM X Y Z`, and `X Y Z SYM`.
        let parsed = if let (Some(z_num), Some(x), Some(y), Some(z)) = (
            symbol_to_atomic_number(&String::from_utf8_lossy(toks[0])),
            parse_fortran_f64(toks[1]),
            parse_fortran_f64(toks[2]),
            parse_fortran_f64(toks[3]),
        ) {
            Some((z_num, x, y, z))
        } else if toks.len() >= 5 && parse_usize(toks[0]).is_some() {
            match (
                symbol_to_atomic_number(&String::from_utf8_lossy(toks[1])),
                parse_fortran_f64(toks[2]),
                parse_fortran_f64(toks[3]),
                parse_fortran_f64(toks[4]),
            ) {
                (Some(z_num), Some(x), Some(y), Some(z)) => Some((z_num, x, y, z)),
                _ => None,
            }
        } else {
            match (
                parse_fortran_f64(toks[0]),
                parse_fortran_f64(toks[1]),
                parse_fortran_f64(toks[2]),
                symbol_to_atomic_number(&String::from_utf8_lossy(toks[3])),
            ) {
                (Some(x), Some(y), Some(z), Some(z_num)) => Some((z_num, x, y, z)),
                _ => None,
            }
        };

        let Some((z_num, x, y, z)) = parsed else {
            break;
        };
        cur.next_line();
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

    (atoms, coords)
}

fn parse_orbital_table(cur: &mut ByteCursor<'_>) -> Option<(Vec<f64>, Option<i32>)> {
    // Skip dashed separator line.
    if let Some(l) = cur.peek_line() {
        if trim_ascii(l).starts_with(b"---") {
            cur.next_line();
        }
    }

    let mut energies_ev: Vec<f64> = Vec::new();
    let mut explicit_homo: Option<i32> = None;
    let mut last_occupied: Option<i32> = None;

    while let Some(l) = cur.peek_line() {
        let t = trim_ascii(l);
        if t.is_empty() || t.starts_with(b"---") {
            cur.next_line();
            break;
        }
        cur.next_line();

        // Skip ellipsis lines `...  ...  ...  ...`.
        if t.starts_with(b"...") {
            continue;
        }

        let is_homo = contains_bytes(t, b"(HOMO)");
        let is_lumo = contains_bytes(t, b"(LUMO)");
        let toks: Vec<&[u8]> = split_ws(t).collect();
        if toks.len() < 3 {
            continue;
        }
        let Some(orb_num_1based) = parse_usize(toks[0]) else {
            continue;
        };
        if orb_num_1based == 0 || orb_num_1based > 100_000 {
            continue;
        }
        let idx = orb_num_1based - 1;

        // Remove trailing `(HOMO)` / `(LUMO)` annotation token if present.
        let num_toks = if is_homo || is_lumo {
            &toks[..toks.len() - 1]
        } else {
            &toks[..]
        };

        // Occupied row: `[idx, occ, E_Eh, E_eV]` (4 tokens)
        // Virtual row:  `[idx, E_Eh, E_eV]`      (3 tokens)
        let (occ, e_ev) = if num_toks.len() == 4 {
            let Some(occ_val) = parse_fortran_f64(num_toks[1]) else {
                continue;
            };
            let Some(ev) = parse_fortran_f64(num_toks[3])
                .or_else(|| parse_fortran_f64(num_toks[2]).map(hartree_to_ev))
            else {
                continue;
            };
            (occ_val, ev)
        } else if num_toks.len() == 3 {
            let Some(ev) = parse_fortran_f64(num_toks[2])
                .or_else(|| parse_fortran_f64(num_toks[1]).map(hartree_to_ev))
            else {
                continue;
            };
            (0.0, ev)
        } else {
            continue;
        };

        if idx > energies_ev.len() {
            energies_ev.resize(idx, f64::NAN);
        }
        if idx == energies_ev.len() {
            energies_ev.push(e_ev);
        } else {
            energies_ev[idx] = e_ev;
        }

        if is_homo {
            explicit_homo = Some(idx as i32);
        }
        if occ > 0.0 {
            last_occupied = Some(idx as i32);
        }
    }

    if energies_ev.is_empty() {
        return None;
    }
    Some((energies_ev, explicit_homo.or(last_occupied)))
}

fn parse_covcn_charges(cur: &mut ByteCursor<'_>) -> (Vec<i32>, Vec<f64>) {
    let mut atoms = Vec::new();
    let mut charges = Vec::new();

    while let Some(l) = cur.peek_line() {
        let t = trim_ascii(l);
        if t.is_empty() {
            cur.next_line();
            break;
        }
        let toks: Vec<&[u8]> = split_ws(t).collect();
        // Format: `#   Z   sym   covCN   q   C6AA   alpha(0)` (5..=7 tokens)
        if toks.len() < 5 || parse_usize(toks[0]).is_none() {
            break;
        }
        let (Some(z_num), Some(q)) = (parse_i32(toks[1]), parse_fortran_f64(toks[4])) else {
            break;
        };
        cur.next_line();
        atoms.push(z_num);
        charges.push(q);
    }

    (atoms, charges)
}

fn parse_gfn1_charges(cur: &mut ByteCursor<'_>) -> (Vec<f64>, Vec<f64>) {
    let mut mulliken = Vec::new();
    let mut cm5 = Vec::new();

    while let Some(l) = cur.peek_line() {
        let t = trim_ascii(l);
        if t.is_empty() {
            cur.next_line();
            break;
        }
        let toks: Vec<&[u8]> = split_ws(t).collect();
        // Format A: `1O  -0.67113 -1.00681  1.689  4.982  0.000` (6 tokens)
        // Format B: `1  O  -0.67113 -1.00681  1.689  4.982  0.000` (7 tokens)
        let pair = if toks.len() == 6 {
            match (parse_fortran_f64(toks[1]), parse_fortran_f64(toks[2])) {
                (Some(m), Some(c)) => Some((m, c)),
                _ => None,
            }
        } else if toks.len() == 7 && parse_usize(toks[0]).is_some() {
            match (parse_fortran_f64(toks[2]), parse_fortran_f64(toks[3])) {
                (Some(m), Some(c)) => Some((m, c)),
                _ => None,
            }
        } else {
            None
        };
        let Some((m, c)) = pair else {
            break;
        };
        cur.next_line();
        mulliken.push(m);
        cm5.push(c);
    }

    (mulliken, cm5)
}

fn parse_dipole_block(cur: &mut ByteCursor<'_>) -> Option<[f64; 3]> {
    for _ in 0..6 {
        let start = cur.pos();
        let Some(l) = cur.next_line() else {
            break;
        };
        let t = trim_ascii(l);
        if t.is_empty() || t.starts_with(b"molecular quadrupole") {
            cur.set_pos(start);
            break;
        }
        if t.starts_with(b"full:") {
            let nums: Vec<f64> = split_ws(&t[5..]).filter_map(parse_fortran_f64).collect();
            if nums.len() >= 3 {
                let (x, y, z) = (nums[0], nums[1], nums[2]);
                let raw_norm = (x * x + y * y + z * z).sqrt();
                // Standard xTB prints `x y z` in a.u. and `tot (Debye)` in Debye.
                // Guard against pre-scaled Debye components if `norm(x,y,z) ~= tot`.
                let already_debye = nums.len() >= 4
                    && raw_norm > 1.0e-2
                    && (raw_norm - nums[3]).abs() < (raw_norm * AU_TO_DEBYE - nums[3]).abs();
                if already_debye {
                    return Some([x, y, z]);
                }
                return Some([au_to_debye(x), au_to_debye(y), au_to_debye(z)]);
            }
        }
    }
    None
}

fn parse_thermo_table(cur: &mut ByteCursor<'_>) -> (Option<f64>, Option<f64>) {
    let mut temp_k = None;
    let mut entropy_ha_k = None;

    for _ in 0..12 {
        let start = cur.pos();
        let Some(l) = cur.next_line() else {
            break;
        };
        let t = trim_ascii(l);
        if t.is_empty() {
            continue;
        }
        if t.starts_with(b"---") || t.starts_with(b":::") {
            cur.set_pos(start);
            break;
        }
        let toks: Vec<&[u8]> = split_ws(t).collect();
        if toks.len() >= 2 && toks[1] == b"VIB" {
            if let Some(tk) = parse_fortran_f64(toks[0]) {
                temp_k = Some(tk);
            }
        } else if toks.len() >= 4 && toks[0] == b"TOT" {
            // `TOT  <enthalpy cal/mol>  <Cv cal/K/mol>  <S cal/K/mol>  [<S J/K/mol>]`
            if let Some(s_cal) = parse_fortran_f64(toks[3]) {
                entropy_ha_k = Some(s_cal * CAL_MOL_K_TO_HARTREE_K);
            }
            break;
        }
    }

    (temp_k, entropy_ha_k)
}

fn parse_frequency_section(cur: &mut ByteCursor<'_>) -> (Vec<f64>, Vec<f64>) {
    let mut freqs = Vec::new();
    let mut irs = Vec::new();
    let mut in_ir = false;

    for _ in 0..100_000 {
        let start = cur.pos();
        let Some(l) = cur.next_line() else {
            break;
        };
        let t = trim_ascii(l);
        if t.starts_with(b"Raman intensities")
            || t.starts_with(b"output can be read")
            || t.starts_with(b"recommended")
            || t.starts_with(b":::")
            || t.starts_with(b"temp. (K)")
            || t.starts_with(b"| TOTAL ENERGY")
            || t.starts_with(b"* finished run")
        {
            cur.set_pos(start);
            break;
        }
        if t.starts_with(b"eigval") {
            in_ir = false;
            if let Some(colon) = t.iter().position(|&b| b == b':') {
                for tok in split_ws(&t[colon + 1..]) {
                    if let Some(v) = parse_fortran_f64(tok) {
                        freqs.push(v);
                    }
                }
            }
        } else if t.starts_with(b"IR intensities") {
            in_ir = true;
        } else if t.starts_with(b"reduced masses") {
            in_ir = false;
        } else if in_ir {
            if t.is_empty() {
                in_ir = false;
                continue;
            }
            parse_indexed_values(t, &mut irs);
        }
    }

    (freqs, irs)
}

fn parse_indexed_values(line: &[u8], out: &mut Vec<f64>) {
    // Handles both `1: 66.62   2:134.89` (spaced or tight after colon).
    let toks: Vec<&[u8]> = split_ws(line).collect();
    let mut i = 0;
    while i < toks.len() {
        let tok = toks[i];
        if let Some(colon) = tok.iter().position(|&b| b == b':') {
            let after = &tok[colon + 1..];
            if !after.is_empty() {
                if let Some(v) = parse_fortran_f64(after) {
                    out.push(v);
                }
                i += 1;
            } else if i + 1 < toks.len() {
                if let Some(v) = parse_fortran_f64(toks[i + 1]) {
                    out.push(v);
                }
                i += 2;
            } else {
                i += 1;
            }
        } else {
            i += 1;
        }
    }
}

fn previous_line_is_total(bytes: &[u8], match_pos: usize) -> bool {
    let cur_line_start = match memrchr(b'\n', &bytes[..match_pos]) {
        Some(nl) => nl + 1,
        None => return false,
    };
    if cur_line_start == 0 {
        return false;
    }
    let prev_end = cur_line_start - 1;
    let prev_start = match memrchr(b'\n', &bytes[..prev_end]) {
        Some(nl) => nl + 1,
        None => 0,
    };
    let prev = trim_ascii(&bytes[prev_start..prev_end]);
    prev == b"total:"
}

fn parse_xtb_duration(raw: &[u8]) -> Option<f64> {
    // Format: `0 d,  0 h,  0 min,  0.181 sec` or plain `12.34 sec`
    let toks: Vec<&[u8]> = split_ws(raw).collect();
    if toks.is_empty() {
        return None;
    }
    let mut total = 0.0f64;
    let mut parsed_any = false;
    let mut i = 0;
    while i < toks.len() {
        if let Some(val) = parse_fortran_f64(toks[i]) {
            let unit = toks
                .get(i + 1)
                .map(|u| u.strip_suffix(b",").unwrap_or(u))
                .unwrap_or(b"sec");
            match unit {
                b"d" | b"day" | b"days" => {
                    total += val * 86_400.0;
                    parsed_any = true;
                    i += 2;
                }
                b"h" | b"hr" | b"hrs" | b"hour" | b"hours" => {
                    total += val * 3_600.0;
                    parsed_any = true;
                    i += 2;
                }
                b"min" | b"m" => {
                    total += val * 60.0;
                    parsed_any = true;
                    i += 2;
                }
                b"sec" | b"s" | b"seconds" => {
                    total += val;
                    parsed_any = true;
                    i += 2;
                }
                _ => {
                    total += val;
                    parsed_any = true;
                    i += 1;
                }
            }
        } else {
            i += 1;
        }
    }
    parsed_any.then_some(total)
}

fn parse_turbomole_grad(cur: &mut ByteCursor<'_>) -> Vec<[f64; 3]> {
    let mut grad = Vec::new();
    while let Some(l) = cur.peek_line() {
        let t = trim_ascii(l);
        if t.starts_with(b"$end") {
            cur.next_line();
            break;
        }
        if t.starts_with(b"$") {
            break;
        }
        cur.next_line();
        let toks: Vec<&[u8]> = split_ws(t).collect();
        if toks.len() == 3 {
            if let (Some(gx), Some(gy), Some(gz)) = (
                parse_fortran_f64(toks[0]),
                parse_fortran_f64(toks[1]),
                parse_fortran_f64(toks[2]),
            ) {
                grad.push([gx, gy, gz]);
            }
        }
    }
    grad
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constants::HARTREE_TO_EV;

    const SYNTHETIC_XTB_OPT_FREQ: &str = r#"
      -----------------------------------------------------------
     |                           x T B                           |
     |                         S. Grimme                         |
      -----------------------------------------------------------

   * xtb version 6.7.1 (abc1234) compiled on 2024-08-01

   for ALPB and GBSA implicit solvation:
   * S. Ehlert et al.

          program call               : xtb water.xyz --ohess --alpb water
          coordinate file            : water.xyz

           -------------------------------------------------
          |                 G F N 2 - x T B                 |
           -------------------------------------------------

          ...................................................
          :                      SETUP                      :
          :.................................................:
          :  # basis functions                   7          :
          :  # atomic orbitals                   6          :
          :  Hamiltonian                  GFN2-xTB          :
          :  ALPB solvation                   true          :
          :  -> solvent                      water          :
          :  net charge                          0          :
          :  unpaired electrons                  0          :
          ...................................................

.............................. CYCLE    1 ..............................
 * total energy  :    -5.0702000 Eh     change       -0.1000000E-03 Eh

.............................. CYCLE    2 ..............................
 * total energy  :    -5.0705443 Eh     change       -0.3443000E-03 Eh

   *** GEOMETRY OPTIMIZATION CONVERGED AFTER 2 ITERATIONS ***

================
 final structure:
================
3
 xtb: 6.7.1 (abc1234)
O            0.00000000000000        0.00000000000000        0.11730000000000
H            0.00000000000000        0.75720000000000       -0.46920000000000
H            0.00000000000000       -0.75720000000000       -0.46920000000000

    * Orbital Energies and Occupations

         #    Occupation            Energy/Eh            Energy/eV
      -------------------------------------------------------------
         1        2.0000           -0.9500000             -25.8508
         2        2.0000           -0.5800000             -15.7826
         3        2.0000           -0.4900000             -13.3336
         4        2.0000           -0.4300000             -11.7009 (HOMO)
         5                          0.1200000               3.2654 (LUMO)
         6                          0.2500000               6.8028
      -------------------------------------------------------------

     #   Z          covCN         q      C6AA      α(0)
     1   8 O        1.610    -0.560    24.350     6.660
     2   1 H        0.805     0.280     0.780     1.380
     3   1 H        0.805     0.280     0.780     1.380

 Mol. α(0) /au        :          9.420000

molecular dipole:
                 x           y           z       tot (Debye)
 q only:        0.000       0.000      -0.450
   full:        0.000       0.000      -0.750       1.906

          -------------------------------------------------
          |               Frequency Printout                |
          -------------------------------------------------
projected vibrational frequencies (cm⁻¹)
eigval :       -0.00    -0.00     0.00     0.00     0.00     0.00
eigval :     1540.46  3639.49  3648.56
reduced masses (amu)
1:  1.86   2:  5.89   3: 14.59   4: 10.55   5: 13.64   6:  1.69   7:  2.15   8:  1.57
9:  2.11
IR intensities (km·mol⁻¹)
1:  0.00   2:  0.00   3:  0.00   4:  0.00   5:  0.00   6:  0.00   7: 66.62   8:134.89
9: 70.64
Raman intensities (amu)
1:  0.00   2:  0.00   3:  0.00   4:  0.00   5:  0.00   6:  0.00   7:  0.00   8:  0.00
9:  0.00

temp. (K)  partition function   enthalpy   heat capacity  entropy
                                cal/mol     cal/K/mol   cal/K/mol   J/K/mol
  298.15  VIB   1.00                    2.605      0.065      0.010
          ROT   0.45E+02              888.724      2.981     10.553
          TR    0.30E+07             1481.207      4.968     34.614
          TOT                        2372.536      8.014     45.177    189.020

         :::::::::::::::::::::::::::::::::::::::::::::::::::::
         ::                  THERMODYNAMIC                  ::
         :::::::::::::::::::::::::::::::::::::::::::::::::::::
         :: total free energy          -5.068050459618 Eh   ::
         :: total energy               -5.070544323569 Eh   ::
         :: zero point energy           0.020112815395 Eh   ::
         :::::::::::::::::::::::::::::::::::::::::::::::::::::

           -------------------------------------------------
          | TOTAL ENERGY               -5.070544323569 Eh   |
          | TOTAL ENTHALPY             -5.046650511691 Eh   |
          | TOTAL FREE ENERGY          -5.068050459618 Eh   |
           -------------------------------------------------

------------------------------------------------------------------------
 * finished run on 2024/08/01 at 12:00:01.250
------------------------------------------------------------------------
 total:
 * wall-time:     0 d,  0 h,  1 min,  2.345 sec
 SCF:
 * wall-time:     0 d,  0 h,  0 min,  0.120 sec
"#;

    #[test]
    fn parses_xtb_opt_freq_solvation_and_thermo() {
        let calc = XtbParser
            .parse_bytes(SYNTHETIC_XTB_OPT_FREQ.as_bytes())
            .unwrap();

        assert_eq!(calc.package, Package::Xtb);
        assert_eq!(calc.package_version.as_deref(), Some("6.7.1"));
        assert!(calc.success);
        assert_eq!(calc.optdone, Some(true));
        assert_eq!(calc.functional.as_deref(), Some("GFN2-xTB"));
        assert_eq!(calc.solvent_model.as_deref(), Some("ALPB"));
        assert_eq!(calc.solvent.as_deref(), Some("water"));
        assert_eq!(calc.charge, Some(0));
        assert_eq!(calc.mult, Some(1));
        assert_eq!(calc.natom, Some(3));
        assert_eq!(calc.atomnos.as_deref(), Some(&[8, 1, 1][..]));
        assert_eq!(calc.nbasis, Some(7));
        assert_eq!(calc.nmo, Some(6));

        let coords = calc.atomcoords.as_ref().unwrap();
        assert_eq!(coords.len(), 1);
        assert!((coords[0][0][2] - 0.1173).abs() < 1e-9);
        assert!((coords[0][1][1] - 0.7572).abs() < 1e-9);

        let scf = calc.scfenergies.as_ref().unwrap();
        assert_eq!(scf.len(), 2);
        assert!((scf[0] - (-5.0702 * HARTREE_TO_EV)).abs() < 1e-8);
        assert!((scf[1] - (-5.070544323569 * HARTREE_TO_EV)).abs() < 1e-8);

        let mo = calc.moenergies.as_ref().unwrap();
        assert_eq!(mo.len(), 1);
        assert_eq!(mo[0].len(), 6);
        assert_eq!(calc.homos.as_deref(), Some(&[3][..]));
        assert!((calc.homo_lumo_gap_ev().unwrap() - (3.2654 - (-11.7009))).abs() < 1e-6);

        assert_eq!(
            calc.atomcharges.get("mulliken").map(Vec::as_slice),
            Some(&[-0.56, 0.28, 0.28][..])
        );

        let dip = calc.dipole.unwrap();
        assert!((dip[2] - (-0.75 * AU_TO_DEBYE)).abs() < 1e-9);
        assert!((calc.dipole_magnitude().unwrap() - 0.75 * AU_TO_DEBYE).abs() < 1e-9);

        assert!((calc.isotropic_polarizability().unwrap() - 9.42).abs() < 1e-9);

        let freqs = calc.vibfreqs.as_ref().unwrap();
        assert_eq!(freqs.len(), 9);
        assert!((freqs[6] - 1540.46).abs() < 1e-9);
        assert!((freqs[8] - 3648.56).abs() < 1e-9);
        let irs = calc.vibirs.as_ref().unwrap();
        assert_eq!(irs.len(), 9);
        assert!((irs[7] - 134.89).abs() < 1e-9);

        assert!((calc.zpve.unwrap() - 0.020112815395).abs() < 1e-12);
        assert!((calc.enthalpy.unwrap() - (-5.046650511691)).abs() < 1e-12);
        assert!((calc.freeenergy.unwrap() - (-5.068050459618)).abs() < 1e-12);
        assert!((calc.temperature.unwrap() - 298.15).abs() < 1e-9);
        assert!((calc.entropy.unwrap() - 45.177 * CAL_MOL_K_TO_HARTREE_K).abs() < 1e-12);

        // Must preserve `total:` wall-time (62.345 s), not overwrite with `SCF:` (0.120 s).
        assert!((calc.wall_time_s.unwrap() - 62.345).abs() < 1e-9);
    }

    #[test]
    fn parses_xtb_sdf_gfn1_elided_orbitals_and_failed_opt() {
        let log = r#"
   * xtb version 6.6.1 (8d0f1dd)
          program call               : xtb mol.sdf --gfn 1 --uhf 2 --chrg -1 --gbsa toluene

           -------------------------------------------------
          |                 G F N 1 - x T B                 |
           -------------------------------------------------

   *** FAILED TO CONVERGE GEOMETRY OPTIMIZATION ***

================
 final structure:
================
 xtb: 6.6.1
          01012412003D

  2  1  0     0  0            999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.1280    0.0000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  3  0  0  0  0
M  END

         #    Occupation            Energy/Eh            Energy/eV
      -------------------------------------------------------------
         1        2.0000           -1.0000000             -27.2114
       ...           ...                  ...                  ...
         5        1.0000           -0.3000000              -8.1634 (HOMO)
         6                         -0.1000000              -2.7211 (LUMO)
       ...                                ...                  ...
        10                          0.5000000              13.6057
      -------------------------------------------------------------

Mulliken/CM5 charges         n(s)   n(p)   n(d)
    1C    -0.12000 -0.21000   1.500  2.620  0.000
    2O     0.12000  0.21000   1.800  4.080  0.000

 Mol. alpha(0) /au : 14.500000

           -------------------------------------------------
          | TOTAL ENERGY               -5.981234567890 Eh   |
           -------------------------------------------------

normal termination of xtb
"#;
        let calc = XtbParser.parse(std::io::Cursor::new(log)).unwrap();
        assert_eq!(calc.package_version.as_deref(), Some("6.6.1"));
        assert!(calc.success);
        assert_eq!(calc.optdone, Some(false));
        assert_eq!(calc.functional.as_deref(), Some("GFN1-xTB"));
        assert_eq!(calc.solvent_model.as_deref(), Some("GBSA"));
        assert_eq!(calc.solvent.as_deref(), Some("toluene"));
        assert_eq!(calc.charge, Some(-1));
        assert_eq!(calc.mult, Some(3));
        assert_eq!(calc.natom, Some(2));
        assert_eq!(calc.atomnos.as_deref(), Some(&[6, 8][..]));
        assert!((calc.atomcoords.as_ref().unwrap()[0][1][0] - 1.128).abs() < 1e-9);

        // Elided orbitals padded with NaN, preserving exact indices.
        let mo = calc.moenergies.as_ref().unwrap();
        assert_eq!(mo[0].len(), 10);
        assert!(mo[0][1].is_nan());
        assert_eq!(calc.homos.as_deref(), Some(&[4][..]));
        assert!((calc.homo_lumo_gap_ev().unwrap() - (-2.7211 - (-8.1634))).abs() < 1e-6);

        assert_eq!(
            calc.atomcharges.get("mulliken").map(Vec::as_slice),
            Some(&[-0.12, 0.12][..])
        );
        assert_eq!(
            calc.atomcharges.get("cm5").map(Vec::as_slice),
            Some(&[-0.21, 0.21][..])
        );
        assert!((calc.isotropic_polarizability().unwrap() - 14.5).abs() < 1e-9);
    }

    #[test]
    fn parses_xtb_turbomole_bohr_coords_and_gfnff_eeq() {
        let log = r#"
   * xtb version 6.5.1 (b24c23e)
           -------------------------------------------------
          |                   G F N - F F                   |
           -------------------------------------------------
================
 final structure:
================
$coord
    0.00000000000000      0.00000000000000      0.00000000000000      h
    0.00000000000000      0.00000000000000      1.40000000000000      h
$end

     #   Z          covCN         q      C6AA      α(0)
     1   1 H        1.000     0.000     2.000     1.500
     2   1 H        1.000     0.000     2.000     1.500

         :: total energy               -0.250000000000 Eh    ::
         :: total charge                0.000000000000 e     ::
 * finished run on 2024/06/26 at 17:01:54.974
"#;
        let calc = XtbParser.parse_bytes(log.as_bytes()).unwrap();
        assert_eq!(calc.functional.as_deref(), Some("GFN-FF"));
        assert_eq!(calc.atomnos.as_deref(), Some(&[1, 1][..]));
        assert!((calc.atomcoords.as_ref().unwrap()[0][1][2] - bohr_to_angstrom(1.4)).abs() < 1e-12);
        assert!(calc.atomcharges.contains_key("eeq"));
        assert!((calc.final_energy_ev().unwrap() - (-0.25 * HARTREE_TO_EV)).abs() < 1e-9);
        assert!(calc.success);

        // Empty and truncated inputs never panic.
        let empty = XtbParser.parse_bytes(b"").unwrap();
        assert_eq!(empty.package, Package::Xtb);
        assert!(!empty.success);
        let trunc = XtbParser
            .parse_bytes(b"final structure:\n================\n5\n")
            .unwrap();
        assert!(trunc.atomcoords.is_none());
    }
}

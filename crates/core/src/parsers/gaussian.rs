//! Whole-buffer SIMD parser for Gaussian 03 / 09 / 16 output log files.
//!
//! Uses a single precompiled `AhoCorasick` SIMD automaton scanning the raw byte buffer directly
//! so 99%+ of numeric/cycle lines are skipped without line splitting or heap allocation.

use std::io::BufRead;
use std::sync::OnceLock;

use aho_corasick::{AhoCorasick, MatchKind};

use crate::constants::{ev_to_wavenumber, hartree_to_ev};
use crate::kabsch::{apply_rotation, kabsch_rotation};
use crate::model::{CalcData, Package, ParseWarning, Result};
use crate::parsers::LogParser;
use crate::scan::{
    contains_bytes, enclosing_line, find_bytes, parse_fortran_f64, parse_i32, parse_merged_floats,
    parse_usize, split_ws, trim_ascii, ByteCursor,
};

pub struct GaussianParser;

const PAT_G16: usize = 0;
const PAT_G09: usize = 1;
const PAT_G03: usize = 2;
const PAT_CHARGE: usize = 3;
const PAT_ALPHA_ELEC: usize = 4;
const PAT_BASIS_FUNCS: usize = 5;
const PAT_NBSUSE: usize = 6;
const PAT_STD_ORIENT: usize = 7;
const PAT_INP_ORIENT: usize = 8;
const PAT_ZMAT_ORIENT: usize = 9;
const PAT_SCF_DONE: usize = 10;
const PAT_ONIOM_ENERGY: usize = 11;
const PAT_ONIOM_GEN: usize = 12;
const PAT_ONIOM_DIPOLE: usize = 13;
const PAT_EUMP2: usize = 14;
const PAT_EUMP3: usize = 15;
const PAT_UMP4: usize = 16;
const PAT_CCSDT: usize = 17;
const PAT_CC_CORR: usize = 18;
const PAT_FORCES: usize = 19;
const PAT_OPT_TABLE: usize = 20;
const PAT_OPT_DONE: usize = 21;
const PAT_OPT_STOP: usize = 22;
const PAT_POP_SCF: usize = 23;
const PAT_MO_EIG: usize = 24;
const PAT_HARMONIC_FREQ: usize = 25;
const PAT_FREQ_HP: usize = 26;
const PAT_IR_HP: usize = 27;
const PAT_COORD_ATOM: usize = 28;
const PAT_FREQ_STD: usize = 29;
const PAT_IR_STD: usize = 30;
const PAT_RAMAN: usize = 31;
const PAT_ATOM_AN: usize = 32;
const PAT_TEMP_PRESS: usize = 33;
const PAT_ZPVE: usize = 34;
const PAT_ENTHALPY: usize = 35;
const PAT_FREE_ENERGY: usize = 36;
const PAT_MULLIKEN_1: usize = 37;
const PAT_MULLIKEN_2: usize = 38;
const PAT_MULLIKEN_3: usize = 39;
const PAT_LOWDIN: usize = 40;
const PAT_APT_1: usize = 41;
const PAT_APT_2: usize = 42;
const PAT_HIRSHFELD: usize = 43;
const PAT_DIPOLE: usize = 44;
const PAT_POLAR: usize = 45;
const PAT_S2: usize = 46;
const PAT_NMR_ISO: usize = 47;
const PAT_EXCITED: usize = 48;
const PAT_ROTATORY: usize = 49;
const PAT_FRAG_MCBS: usize = 50;
const PAT_FRAG_FULL: usize = 51;
const PAT_D2NUMR: usize = 52;
const PAT_ELAPSED: usize = 53;
const PAT_NORMAL_TERM: usize = 54;
const PAT_ERROR_TERM: usize = 55;

static GAUSSIAN_AC: OnceLock<AhoCorasick> = OnceLock::new();

fn gaussian_matcher() -> &'static AhoCorasick {
    GAUSSIAN_AC.get_or_init(|| {
        AhoCorasick::builder()
            .match_kind(MatchKind::LeftmostLongest)
            .build([
                "Gaussian 16:",                                       // 0
                "Gaussian 09:",                                       // 1
                "Gaussian 03:",                                       // 2
                "Charge =",                                           // 3
                "alpha electrons",                                    // 4
                "basis functions,",                                   // 5
                "NBsUse=",                                            // 6
                "Standard orientation:",                              // 7
                "Input orientation:",                                 // 8
                "Z-Matrix orientation:",                              // 9
                "SCF Done:",                                          // 10
                "ONIOM: extrapolated energy =",                       // 11
                "ONIOM: generating point",                            // 12
                "ONIOM: Dipole moment (Debye):",                      // 13
                "EUMP2 =",                                            // 14
                "EUMP3=",                                             // 15
                "UMP4(SDTQ)=",                                        // 16
                "CCSD(T)=",                                           // 17
                "Wavefunction amplitudes converged. E(Corr)=",        // 18
                "Forces (Hartrees/Bohr)",                             // 19
                "Item               Value     Threshold  Converged?", // 20
                "Optimization completed.",                            // 21
                "Optimization stopped.",                              // 22
                "Population analysis using the SCF density.",         // 23
                "eigenvalues --",                                     // 24
                "Harmonic frequencies (cm**-1)",                      // 25
                "Frequencies ---",                                    // 26
                "IR Intensities ---",                                 // 27
                "Coord Atom Element:",                                // 28
                "Frequencies --",                                     // 29
                "IR Inten    --",                                     // 30
                "Raman Activ --",                                     // 31
                "Atom  AN",                                           // 32
                "Kelvin.  Pressure",                                  // 33
                "Zero-point correction=",                             // 34
                "Sum of electronic and thermal Enthalpies=",          // 35
                "Sum of electronic and thermal Free Energies=",       // 36
                "Mulliken charges:",                                  // 37
                "Mulliken atomic charges:",                           // 38
                "Mulliken charges and spin densities:",               // 39
                "Lowdin Atomic Charges:",                             // 40
                "APT charges:",                                       // 41
                "APT atomic charges:",                                // 42
                "Hirshfeld charges, spin densities, dipoles",         // 43
                "Dipole moment (field-independent basis, Debye):",    // 44
                "Exact polarizability:",                              // 45
                "S**2 before annihilation",                           // 46
                "Isotropic =",                                        // 47
                "Excited State",                                      // 48
                "Rotatory Strengths (R) in cgs",                      // 49
                "Fragment guess: doing MCBS calculation",             // 50
                "Fragment guess: doing full",                         // 51
                "Re-enter D2Numr:",                                   // 52
                "Elapsed time:",                                      // 53
                "Normal termination of Gaussian",                     // 54
                "Error termination",                                  // 55
            ])
            .expect("static Gaussian AhoCorasick patterns must compile")
    })
}

impl LogParser for GaussianParser {
    fn package(&self) -> Package {
        Package::Gaussian
    }

    fn parse<R: BufRead>(&self, mut reader: R) -> Result<CalcData> {
        let mut buf = Vec::new();
        reader.read_to_end(&mut buf)?;
        self.parse_bytes(&buf)
    }

    fn parse_bytes(&self, bytes: &[u8]) -> Result<CalcData> {
        let ac = gaussian_matcher();
        let mut calc = CalcData::new(Package::Gaussian);

        let mut std_coords: Vec<Vec<[f64; 3]>> = Vec::new();
        let mut input_coords: Vec<Vec<[f64; 3]>> = Vec::new();
        let mut zmat_coords: Vec<Vec<[f64; 3]>> = Vec::new();
        let mut raw_grads: Vec<Vec<[f64; 3]>> = Vec::new();

        let mut scfenergies: Vec<f64> = Vec::new();
        let mut oniom_energies: Vec<f64> = Vec::new();
        let mut mpenergies: Vec<Vec<f64>> = Vec::new();
        let mut ccenergies: Vec<f64> = Vec::new();
        let mut pending_ccenergy: Option<f64> = None;
        let mut scf_cycles: Vec<usize> = Vec::new();
        let mut geovalues: Vec<[f64; 4]> = Vec::new();

        let mut alpha_mo: Vec<f64> = Vec::new();
        let mut beta_mo: Vec<f64> = Vec::new();
        let mut alpha_homo: Option<i32> = None;
        let mut beta_homo: Option<i32> = None;
        let mut mo_saw_virt_or_beta = false;
        let mut fallback_alpha_elec: Option<i32> = None;
        let mut fallback_beta_elec: Option<i32> = None;
        let mut is_unrestricted = false;

        let mut vibfreqs: Vec<f64> = Vec::new();
        let mut vibirs: Vec<f64> = Vec::new();
        let mut vibramans: Vec<f64> = Vec::new();
        let mut vibdisps: Vec<Vec<[f64; 3]>> = Vec::new();
        let mut vibdisps_hp: Vec<Vec<[f64; 3]>> = Vec::new();
        let mut pending_freq_count: usize = 0;

        let mut etenergies: Vec<f64> = Vec::new();
        let mut etoscs: Vec<f64> = Vec::new();
        let mut etrotats: Vec<f64> = Vec::new();
        let mut nmr_shielding: Vec<f64> = Vec::new();

        let mut opt_converged_checks: usize = 0;
        let mut is_opt = false;
        let mut is_bomd = false;
        let mut is_oniom = false;
        let mut saw_hpmodes = false;
        let mut in_low_prec_after_hp = false;
        let mut in_sub_system = false;
        let mut in_anharm_num = false;
        let mut wall_time_total = 0.0f64;
        let mut saw_wall_time = false;

        // Fast prefix scan (first 64 KB) for the Gaussian route section (`#...`).
        scan_route_prefix(
            &bytes[..bytes.len().min(65_536)],
            &mut calc,
            &mut is_opt,
            &mut is_bomd,
            &mut is_oniom,
            &mut saw_hpmodes,
        );

        let mut cursor = 0usize;
        while cursor < bytes.len() {
            let Some(m) = ac.find(&bytes[cursor..]) else {
                break;
            };
            let abs_pos = cursor + m.start();
            let (line_slice, next_line) = enclosing_line(bytes, abs_pos);
            let mut bc = ByteCursor::from_offset(bytes, next_line);

            match m.pattern().as_usize() {
                PAT_G16 | PAT_G09 | PAT_G03 => {
                    if calc.package_version.is_none() {
                        for tok in split_ws(line_slice).skip(2) {
                            let s = String::from_utf8_lossy(tok);
                            if s.contains("Rev") {
                                if let Some(pos) = s.rfind('-') {
                                    calc.package_version = Some(s[pos + 1..].to_string());
                                } else {
                                    calc.package_version = Some(s.into_owned());
                                }
                                break;
                            }
                        }
                    }
                }

                PAT_CHARGE => {
                    if !in_sub_system && contains_bytes(line_slice, b"Multiplicity =") {
                        if let Some(pos) = find_bytes(line_slice, b"Charge =") {
                            if let Some(tok) = split_ws(&line_slice[pos + 8..]).next() {
                                calc.charge = parse_i32(tok);
                            }
                        }
                        if let Some(pos) = find_bytes(line_slice, b"Multiplicity =") {
                            if let Some(tok) = split_ws(&line_slice[pos + 14..]).next() {
                                calc.mult = parse_i32(tok);
                            }
                        }
                    }
                }

                PAT_ALPHA_ELEC => {
                    if !in_sub_system && contains_bytes(line_slice, b"beta electrons") {
                        let toks: Vec<&[u8]> = split_ws(line_slice).collect();
                        if toks.len() >= 6 {
                            fallback_alpha_elec = parse_i32(toks[0]);
                            fallback_beta_elec = parse_i32(toks[3]);
                        }
                    }
                }

                PAT_BASIS_FUNCS => {
                    if !in_sub_system {
                        if let Some(tok) = split_ws(line_slice).next() {
                            if let Some(nb) = parse_usize(tok) {
                                calc.nbasis = Some(nb);
                            }
                        }
                    }
                }

                PAT_NBSUSE => {
                    if !in_sub_system {
                        if let Some(pos) = find_bytes(line_slice, b"NBsUse=") {
                            if let Some(tok) = split_ws(&line_slice[pos + 7..]).next() {
                                if let Some(nmo) = parse_usize(tok) {
                                    calc.nmo = Some(nmo);
                                }
                            }
                        }
                    }
                }

                PAT_STD_ORIENT => {
                    if let Some((atoms, coords)) = read_orientation_block(&mut bc) {
                        if calc.atomnos.is_none() && !atoms.is_empty() {
                            calc.natom = Some(atoms.len());
                            calc.atomnos = Some(atoms);
                        }
                        if calc.natom.is_none_or(|n| coords.len() == n) {
                            std_coords.push(coords);
                        }
                    }
                }

                PAT_INP_ORIENT => {
                    if let Some((atoms, coords)) = read_orientation_block(&mut bc) {
                        if calc.atomnos.is_none() && !atoms.is_empty() {
                            calc.natom = Some(atoms.len());
                            calc.atomnos = Some(atoms);
                        }
                        if calc.natom.is_none_or(|n| coords.len() == n) {
                            input_coords.push(coords);
                        }
                    }
                }

                PAT_ZMAT_ORIENT => {
                    if let Some((atoms, coords)) = read_orientation_block(&mut bc) {
                        if calc.atomnos.is_none() && !atoms.is_empty() {
                            calc.natom = Some(atoms.len());
                            calc.atomnos = Some(atoms);
                        }
                        if calc.natom.is_none_or(|n| coords.len() == n) {
                            zmat_coords.push(coords);
                        }
                    }
                }

                PAT_SCF_DONE => {
                    if !is_bomd && !in_sub_system {
                        if let Some(eq_pos) = line_slice.iter().position(|&b| b == b'=') {
                            if let (Some(lp), Some(rp)) = (
                                find_bytes(&line_slice[..eq_pos], b"E("),
                                line_slice[..eq_pos].iter().rposition(|&b| b == b')'),
                            ) {
                                if rp > lp + 2 {
                                    let raw = String::from_utf8_lossy(&line_slice[lp + 2..rp]);
                                    let trimmed = raw.trim();
                                    if trimmed.starts_with('U') {
                                        is_unrestricted = true;
                                    }
                                    if calc.functional.is_none() {
                                        let cleaned = trimmed
                                            .strip_prefix("RO")
                                            .or_else(|| trimmed.strip_prefix('R'))
                                            .or_else(|| trimmed.strip_prefix('U'))
                                            .unwrap_or(trimmed);
                                        if !cleaned.is_empty() {
                                            calc.functional = Some(cleaned.to_string());
                                        }
                                    }
                                }
                            }
                            if let Some(tok) = split_ws(&line_slice[eq_pos + 1..]).next() {
                                if let Some(ha) = parse_fortran_f64(tok) {
                                    scfenergies.push(hartree_to_ev(ha));
                                }
                            }
                            if let Some(apos) = find_bytes(&line_slice[eq_pos..], b"after") {
                                if let Some(ctok) =
                                    split_ws(&line_slice[eq_pos + apos + 5..]).next()
                                {
                                    if let Some(cyc) = parse_usize(ctok) {
                                        scf_cycles.push(cyc);
                                    }
                                }
                            }
                        }
                    }
                }

                PAT_ONIOM_GEN => {
                    is_oniom = true;
                    in_sub_system = contains_bytes(line_slice, b"model system");
                }

                PAT_ONIOM_ENERGY => {
                    is_oniom = true;
                    in_sub_system = false;
                    if let Some(eq_pos) = line_slice.iter().position(|&b| b == b'=') {
                        if let Some(tok) = split_ws(&line_slice[eq_pos + 1..]).next() {
                            if let Some(ha) = parse_fortran_f64(tok) {
                                oniom_energies.push(hartree_to_ev(ha));
                            }
                        }
                    }
                }

                PAT_ONIOM_DIPOLE => {
                    if let Some(next_l) = bc.next_line() {
                        if let Some(dip) = parse_gaussian_dipole(next_l) {
                            calc.dipole = Some(dip);
                        }
                    }
                }

                PAT_EUMP2 => {
                    if !in_sub_system {
                        if let Some(pos) = find_bytes(line_slice, b"EUMP2 =") {
                            if let Some(tok) = split_ws(&line_slice[pos + 7..]).next() {
                                if let Some(ha) = parse_fortran_f64(tok) {
                                    mpenergies.push(vec![hartree_to_ev(ha)]);
                                }
                            }
                        }
                    }
                }

                PAT_EUMP3 => {
                    if !in_sub_system {
                        if let Some(pos) = find_bytes(line_slice, b"EUMP3=") {
                            if let Some(tok) = split_ws(&line_slice[pos + 6..]).next() {
                                if let Some(ha) = parse_fortran_f64(tok) {
                                    if let Some(last) = mpenergies.last_mut() {
                                        last.push(hartree_to_ev(ha));
                                    }
                                }
                            }
                        }
                    }
                }

                PAT_UMP4 => {
                    if !in_sub_system {
                        if let Some(pos) = find_bytes(line_slice, b"UMP4(SDTQ)=") {
                            if let Some(tok) = split_ws(&line_slice[pos + 11..]).next() {
                                if let Some(ha) = parse_fortran_f64(tok) {
                                    if let Some(last) = mpenergies.last_mut() {
                                        last.push(hartree_to_ev(ha));
                                    }
                                }
                            }
                        }
                    }
                }

                PAT_CCSDT => {
                    if !in_sub_system {
                        if let Some(pos) = find_bytes(line_slice, b"CCSD(T)=") {
                            if let Some(tok) = split_ws(&line_slice[pos + 8..]).next() {
                                if let Some(ha) = parse_fortran_f64(tok) {
                                    pending_ccenergy = Some(ha);
                                }
                            }
                        }
                    }
                }

                PAT_CC_CORR => {
                    if !in_sub_system {
                        if let Some(pos) = find_bytes(line_slice, b"E(Corr)=") {
                            if let Some(tok) = split_ws(&line_slice[pos + 8..]).next() {
                                if let Some(ha) = parse_fortran_f64(tok) {
                                    pending_ccenergy = Some(ha);
                                }
                            }
                        }
                    }
                }

                PAT_FORCES => {
                    if !is_bomd && !in_anharm_num {
                        if let Some(forces) = read_forces_block(&mut bc) {
                            if calc.natom.is_none_or(|n| forces.len() == n) {
                                raw_grads.push(forces);
                            }
                        }
                    }
                }

                PAT_OPT_TABLE => {
                    is_opt = true;
                    opt_converged_checks += 1;
                    let mut all_yes = true;
                    let mut vals = [f64::NAN; 4];
                    let mut got_vals = 0usize;
                    for slot in &mut vals {
                        if let Some(cl) = bc.next_line() {
                            let toks: Vec<&[u8]> = split_ws(cl).collect();
                            if let Some(&last_tok) = toks.last() {
                                if last_tok != b"YES" {
                                    all_yes = false;
                                }
                            }
                            if toks.len() >= 4 {
                                if let Some(v) = parse_fortran_f64(toks[toks.len() - 3]) {
                                    *slot = v;
                                    got_vals += 1;
                                }
                            }
                        }
                    }
                    if got_vals == 4 {
                        geovalues.push(vals);
                    }
                    if all_yes {
                        calc.optdone = Some(true);
                    } else if calc.optdone.is_none() {
                        calc.optdone = Some(false);
                    }
                }

                PAT_OPT_DONE => {
                    is_opt = true;
                    calc.optdone = Some(true);
                }

                PAT_OPT_STOP => {
                    is_opt = true;
                    if calc.optdone != Some(true) {
                        calc.optdone = Some(false);
                    }
                }

                PAT_FRAG_MCBS => {
                    in_sub_system = true;
                }

                PAT_FRAG_FULL => {
                    in_sub_system = false;
                }

                PAT_D2NUMR => {
                    in_anharm_num = true;
                }

                PAT_POP_SCF => {
                    if !in_sub_system {
                        alpha_mo.clear();
                        beta_mo.clear();
                        alpha_homo = None;
                        beta_homo = None;
                        mo_saw_virt_or_beta = false;
                    }
                }

                PAT_MO_EIG => {
                    if !in_sub_system {
                        let is_alpha = contains_bytes(line_slice, b"Alpha");
                        let is_beta = contains_bytes(line_slice, b"Beta");
                        let is_occ = contains_bytes(line_slice, b"occ.");
                        let is_virt = contains_bytes(line_slice, b"virt.");

                        if is_alpha && is_occ {
                            if mo_saw_virt_or_beta {
                                alpha_mo.clear();
                                beta_mo.clear();
                                alpha_homo = None;
                                beta_homo = None;
                                mo_saw_virt_or_beta = false;
                            }
                            if let Some(pos) = find_bytes(line_slice, b"--") {
                                let start = alpha_mo.len();
                                parse_merged_floats(&line_slice[pos + 2..], &mut alpha_mo);
                                for v in &mut alpha_mo[start..] {
                                    *v = hartree_to_ev(*v);
                                }
                                if !alpha_mo.is_empty() {
                                    alpha_homo = Some(alpha_mo.len() as i32 - 1);
                                }
                            }
                        } else if is_alpha && is_virt {
                            mo_saw_virt_or_beta = true;
                            if let Some(pos) = find_bytes(line_slice, b"--") {
                                let start = alpha_mo.len();
                                parse_merged_floats(&line_slice[pos + 2..], &mut alpha_mo);
                                for v in &mut alpha_mo[start..] {
                                    *v = hartree_to_ev(*v);
                                }
                            }
                        } else if is_beta && is_occ {
                            is_unrestricted = true;
                            mo_saw_virt_or_beta = true;
                            if let Some(pos) = find_bytes(line_slice, b"--") {
                                let start = beta_mo.len();
                                parse_merged_floats(&line_slice[pos + 2..], &mut beta_mo);
                                for v in &mut beta_mo[start..] {
                                    *v = hartree_to_ev(*v);
                                }
                                if !beta_mo.is_empty() {
                                    beta_homo = Some(beta_mo.len() as i32 - 1);
                                }
                            }
                        } else if is_beta && is_virt {
                            is_unrestricted = true;
                            mo_saw_virt_or_beta = true;
                            if let Some(pos) = find_bytes(line_slice, b"--") {
                                let start = beta_mo.len();
                                parse_merged_floats(&line_slice[pos + 2..], &mut beta_mo);
                                for v in &mut beta_mo[start..] {
                                    *v = hartree_to_ev(*v);
                                }
                            }
                        }
                    }
                }

                PAT_HARMONIC_FREQ => {
                    in_anharm_num = false;
                    // Entering a fresh harmonic frequencies section (overwrites any earlier hindered-rotor
                    // or preliminary freq printouts unless HPModes already ran for this section).
                    if vibdisps_hp.is_empty() {
                        vibfreqs.clear();
                        vibirs.clear();
                        vibramans.clear();
                        vibdisps.clear();
                        saw_hpmodes = false;
                        in_low_prec_after_hp = false;
                    }
                }

                PAT_FREQ_HP => {
                    saw_hpmodes = true;
                    if let Some(pos) = find_bytes(line_slice, b"---") {
                        let mut vals = Vec::new();
                        parse_merged_floats(&line_slice[pos + 3..], &mut vals);
                        pending_freq_count = vals.len();
                        vibfreqs.extend(vals);
                    }
                }

                PAT_IR_HP => {
                    if let Some(pos) = find_bytes(line_slice, b"---") {
                        parse_merged_floats(&line_slice[pos + 3..], &mut vibirs);
                    }
                }

                PAT_COORD_ATOM => {
                    if pending_freq_count > 0 {
                        if let Some(natom) = calc.natom {
                            let modes = read_hpmodes_block(&mut bc, natom, pending_freq_count);
                            vibdisps_hp.extend(modes);
                        }
                    }
                }

                PAT_FREQ_STD => {
                    if saw_hpmodes && !vibdisps_hp.is_empty() {
                        in_low_prec_after_hp = true;
                    } else if !in_anharm_num {
                        if let Some(pos) = find_bytes(line_slice, b"--") {
                            let mut vals = Vec::new();
                            parse_merged_floats(&line_slice[pos + 2..], &mut vals);
                            pending_freq_count = vals.len();
                            vibfreqs.extend(vals);
                        }
                    }
                }

                PAT_IR_STD => {
                    if !in_low_prec_after_hp && !in_anharm_num {
                        if let Some(pos) = find_bytes(line_slice, b"--") {
                            parse_merged_floats(&line_slice[pos + 2..], &mut vibirs);
                        }
                    }
                }

                PAT_RAMAN => {
                    if !in_low_prec_after_hp && !in_anharm_num {
                        if let Some(pos) = find_bytes(line_slice, b"--") {
                            parse_merged_floats(&line_slice[pos + 2..], &mut vibramans);
                        }
                    }
                }

                PAT_ATOM_AN => {
                    if !in_low_prec_after_hp
                        && !in_anharm_num
                        && contains_bytes(line_slice, b"X      Y      Z")
                        && pending_freq_count > 0
                    {
                        if let Some(natom) = calc.natom {
                            let modes = read_std_vibdisps_block(&mut bc, natom, pending_freq_count);
                            vibdisps.extend(modes);
                        }
                    }
                }

                PAT_TEMP_PRESS => {
                    if contains_bytes(line_slice, b"Temperature") {
                        let toks: Vec<&[u8]> = split_ws(line_slice).collect();
                        for w in toks.windows(2) {
                            if w[0] == b"Temperature" {
                                calc.temperature = parse_fortran_f64(w[1]);
                            } else if w[0] == b"Pressure" {
                                calc.pressure = parse_fortran_f64(w[1]);
                            }
                        }
                    }
                }

                PAT_ZPVE => {
                    if let Some(pos) = find_bytes(line_slice, b"Zero-point correction=") {
                        if let Some(tok) = split_ws(&line_slice[pos + 22..]).next() {
                            calc.zpve = parse_fortran_f64(tok);
                        }
                    }
                }

                PAT_ENTHALPY => {
                    if let Some(pos) =
                        find_bytes(line_slice, b"Sum of electronic and thermal Enthalpies=")
                    {
                        if let Some(tok) = split_ws(&line_slice[pos + 41..]).next() {
                            calc.enthalpy = parse_fortran_f64(tok);
                        }
                    }
                }

                PAT_FREE_ENERGY => {
                    if let Some(pos) =
                        find_bytes(line_slice, b"Sum of electronic and thermal Free Energies=")
                    {
                        if let Some(tok) = split_ws(&line_slice[pos + 44..]).next() {
                            calc.freeenergy = parse_fortran_f64(tok);
                        }
                    }
                }

                PAT_MULLIKEN_1 | PAT_MULLIKEN_2 | PAT_MULLIKEN_3 => {
                    if !in_sub_system && !contains_bytes(line_slice, b"summed into heavy") {
                        if let Some(natom) = calc.natom {
                            if let Some(charges) = read_gaussian_charges(&mut bc, natom) {
                                calc.atomcharges.insert("mulliken".to_string(), charges);
                            }
                        }
                    }
                }

                PAT_LOWDIN => {
                    if !in_sub_system && !contains_bytes(line_slice, b"summed into heavy") {
                        if let Some(natom) = calc.natom {
                            if let Some(charges) = read_gaussian_charges(&mut bc, natom) {
                                calc.atomcharges.insert("lowdin".to_string(), charges);
                            }
                        }
                    }
                }

                PAT_APT_1 | PAT_APT_2 => {
                    if !in_sub_system && !contains_bytes(line_slice, b"summed into heavy") {
                        if let Some(natom) = calc.natom {
                            if let Some(charges) = read_gaussian_charges(&mut bc, natom) {
                                calc.atomcharges.insert("apt".to_string(), charges);
                            }
                        }
                    }
                }

                PAT_HIRSHFELD => {
                    if !in_sub_system {
                        if let Some(natom) = calc.natom {
                            if let Some(charges) = read_gaussian_charges(&mut bc, natom) {
                                calc.atomcharges.insert("hirshfeld".to_string(), charges);
                            }
                        }
                    }
                }

                PAT_DIPOLE => {
                    if !in_sub_system {
                        if let Some(next_l) = bc.next_line() {
                            if let Some(dip) = parse_gaussian_dipole(next_l) {
                                calc.dipole = Some(dip);
                            }
                        }
                    }
                }

                PAT_POLAR => {
                    if let Some(pos) = find_bytes(line_slice, b"Exact polarizability:") {
                        let mut vals = Vec::new();
                        parse_merged_floats(&line_slice[pos + 21..], &mut vals);
                        if vals.len() >= 6 {
                            let [xx, xy, yy, xz, yz, zz] =
                                [vals[0], vals[1], vals[2], vals[3], vals[4], vals[5]];
                            calc.polarizability = Some([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]);
                        }
                    }
                }

                PAT_S2 => {
                    if !in_sub_system {
                        if let Some(pos) = find_bytes(line_slice, b"annihilation") {
                            let toks: Vec<&[u8]> = split_ws(&line_slice[pos + 12..]).collect();
                            if let Some(&first) = toks.first() {
                                let clean = first.strip_suffix(b",").unwrap_or(first);
                                if let Some(v) = parse_fortran_f64(clean) {
                                    calc.s2 = Some(v);
                                }
                            }
                            for w in toks.windows(2) {
                                if w[0] == b"after" {
                                    if let Some(v) = parse_fortran_f64(w[1]) {
                                        calc.s2_after = Some(v);
                                    }
                                }
                            }
                        }
                    }
                }

                PAT_NMR_ISO => {
                    if !in_sub_system && contains_bytes(line_slice, b"Anisotropy =") {
                        // Reset when atom 1 starts a fresh NMR shielding table.
                        let toks: Vec<&[u8]> = split_ws(line_slice).collect();
                        if toks.first().and_then(|t| parse_usize(t)) == Some(1)
                            && !nmr_shielding.is_empty()
                        {
                            nmr_shielding.clear();
                        }
                        if let Some(pos) = find_bytes(line_slice, b"Isotropic =") {
                            if let Some(tok) = split_ws(&line_slice[pos + 11..]).next() {
                                if let Some(iso) = parse_fortran_f64(tok) {
                                    nmr_shielding.push(iso);
                                }
                            }
                        }
                    }
                }

                PAT_EXCITED => {
                    if line_slice.contains(&b':') {
                        if let Some((state_idx, ev, osc)) = parse_gaussian_excited_state(line_slice)
                        {
                            if state_idx == 1 && !etenergies.is_empty() {
                                etenergies.clear();
                                etoscs.clear();
                            }
                            etenergies.push(ev_to_wavenumber(ev));
                            etoscs.push(osc);
                        }
                    }
                }

                PAT_ROTATORY => {
                    let rots = read_gaussian_rotatory(&mut bc);
                    if !rots.is_empty() {
                        etrotats = rots;
                    }
                }

                PAT_ELAPSED => {
                    if let Some(sec) = parse_gaussian_elapsed(line_slice) {
                        wall_time_total += sec;
                        saw_wall_time = true;
                    }
                }

                PAT_NORMAL_TERM => {
                    calc.success = true;
                }

                PAT_ERROR_TERM => {
                    calc.success = false;
                    let msg = String::from_utf8_lossy(trim_ascii(line_slice)).into_owned();
                    calc.warnings.push(ParseWarning::new(None, msg));
                }

                _ => {}
            }

            cursor = bc.pos();
        }

        // --- Finalize parsed attributes matching cclib conventions ---

        if is_opt && opt_converged_checks > 0 {
            if std_coords.len() > opt_converged_checks {
                std_coords.truncate(opt_converged_checks);
            }
            if input_coords.len() > opt_converged_checks {
                input_coords.truncate(opt_converged_checks);
            }
        }

        let used_standard = !std_coords.is_empty();
        let chosen_coords = if used_standard {
            std_coords
        } else if !input_coords.is_empty() {
            input_coords.clone()
        } else {
            zmat_coords
        };

        // Rotate Input-orientation Gaussian forces into Standard orientation when Standard coords are used.
        if !raw_grads.is_empty() {
            let final_grads = if used_standard && !input_coords.is_empty() {
                raw_grads
                    .iter()
                    .enumerate()
                    .map(|(idx, frame)| {
                        if let (Some(inp), Some(std_c)) =
                            (input_coords.get(idx), chosen_coords.get(idx))
                        {
                            let rot = kabsch_rotation(inp, std_c);
                            frame.iter().map(|&f| apply_rotation(&rot, f)).collect()
                        } else {
                            frame.clone()
                        }
                    })
                    .collect()
            } else {
                raw_grads
            };
            calc.grads = Some(final_grads);
        }

        if !chosen_coords.is_empty() {
            calc.atomcoords = Some(chosen_coords);
        }

        let chosen_scf = if is_oniom && !oniom_energies.is_empty() {
            oniom_energies
        } else {
            scfenergies
        };
        if !chosen_scf.is_empty() {
            calc.scfenergies = Some(chosen_scf);
        }
        if !mpenergies.is_empty() {
            calc.mpenergies = Some(mpenergies);
        }
        if let Some(cc) = pending_ccenergy {
            ccenergies.push(hartree_to_ev(cc));
        }
        if !ccenergies.is_empty() {
            calc.ccenergies = Some(ccenergies);
        }
        if !scf_cycles.is_empty() {
            calc.scf_cycles = Some(scf_cycles);
        }
        if !geovalues.is_empty() {
            calc.geovalues = Some(geovalues);
        }

        if !alpha_mo.is_empty() {
            let nmo = alpha_mo.len();
            if calc.nmo.is_none() {
                calc.nmo = Some(nmo);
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
        } else if let (Some(na), Some(nb)) = (fallback_alpha_elec, fallback_beta_elec) {
            if is_unrestricted || na != nb {
                calc.homos = Some(vec![na - 1, nb - 1]);
            } else {
                calc.homos = Some(vec![na - 1]);
            }
        }

        if !vibfreqs.is_empty() {
            calc.vibfreqs = Some(vibfreqs);
        }
        if !vibirs.is_empty() {
            calc.vibirs = Some(vibirs);
        }
        if !vibramans.is_empty() {
            calc.vibramans = Some(vibramans);
        }
        if !vibdisps_hp.is_empty() {
            calc.vibdisps = Some(vibdisps_hp);
        } else if !vibdisps.is_empty() {
            calc.vibdisps = Some(vibdisps);
        }

        if !etenergies.is_empty() {
            calc.etenergies = Some(etenergies);
        }
        if !etoscs.is_empty() {
            calc.etoscs = Some(etoscs);
        }
        if !etrotats.is_empty() {
            calc.etrotats = Some(etrotats);
        }
        if !nmr_shielding.is_empty() {
            calc.nmr_shielding = Some(nmr_shielding);
        }

        if let (Some(h), Some(g), Some(t)) = (calc.enthalpy, calc.freeenergy, calc.temperature) {
            if t > 0.0 {
                calc.entropy = Some((h - g) / t);
            }
        }

        if saw_wall_time {
            calc.wall_time_s = Some(wall_time_total);
        }

        Ok(calc)
    }
}

fn scan_route_prefix(
    prefix: &[u8],
    calc: &mut CalcData,
    is_opt: &mut bool,
    is_bomd: &mut bool,
    is_oniom: &mut bool,
    saw_hpmodes: &mut bool,
) {
    let mut bc = ByteCursor::new(prefix);
    while let Some(line) = bc.next_line() {
        let t = trim_ascii(line);
        if t.starts_with(b"#") {
            let mut route = String::from_utf8_lossy(t).into_owned();
            while let Some(next_l) = bc.next_line() {
                let nt = trim_ascii(next_l);
                if nt.starts_with(b"---") || nt.is_empty() {
                    break;
                }
                route.push(' ');
                route.push_str(&String::from_utf8_lossy(nt));
            }
            let lower = route.to_ascii_lowercase();
            if lower.contains("bomd") {
                *is_bomd = true;
            }
            if lower.contains(" opt")
                || lower.contains("#opt")
                || lower.contains("opt=")
                || lower.contains("opt(")
            {
                *is_opt = true;
            }
            if lower.contains("hpmodes") {
                *saw_hpmodes = true;
            }
            if lower.contains("oniom") {
                *is_oniom = true;
            }
            parse_route_method_basis(&route, calc);
            parse_route_solvation(&route, calc);
            return;
        }
    }
}

fn parse_route_method_basis(route: &str, calc: &mut CalcData) {
    for tok in route.split_whitespace() {
        if let Some((left, right)) = tok.split_once('/') {
            let m = left
                .trim_start_matches('#')
                .trim_start_matches(['p', 'P', 'n', 'N', 't', 'T']);
            let method = if m.is_empty() { left } else { m };
            let basis = right.trim_end_matches([',', ';']);
            if !method.is_empty() && !basis.is_empty() && !method.contains('=') {
                if calc.functional.is_none() {
                    let lower = method.to_ascii_lowercase();
                    let cleaned = if lower.starts_with("ro") && method.len() > 2 {
                        &method[2..]
                    } else if (lower.starts_with('r') || lower.starts_with('u')) && method.len() > 1
                    {
                        &method[1..]
                    } else {
                        method
                    };
                    calc.functional = Some(cleaned.to_string());
                }
                if calc.basis_set.is_none() {
                    calc.basis_set = Some(basis.to_string());
                }
                break;
            }
        }
    }
}

fn parse_route_solvation(route: &str, calc: &mut CalcData) {
    let lower = route.to_ascii_lowercase();
    let Some(pos) = lower.find("scrf") else {
        return;
    };
    let tail = &route[pos..];
    let inner = if let Some(lp) = tail.find('(') {
        if let Some(rp) = tail[lp + 1..].find(')') {
            &tail[lp + 1..lp + 1 + rp]
        } else {
            &tail[lp + 1..]
        }
    } else if let Some(eq) = tail.find('=') {
        tail[eq + 1..].split_whitespace().next().unwrap_or("")
    } else {
        ""
    };

    let mut model = "PCM";
    let mut solvent: Option<String> = None;
    for part in inner
        .split([',', ' '])
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let pl = part.to_ascii_lowercase();
        if pl == "smd" {
            model = "SMD";
        } else if pl == "cpcm" {
            model = "CPCM";
        } else if pl == "iefpcm" {
            model = "IEFPCM";
        } else if pl == "pcm" {
            model = "PCM";
        } else if let Some(sol) = pl.strip_prefix("solvent=") {
            let orig_idx = part.find('=').map(|i| i + 1).unwrap_or(0);
            let s = part[orig_idx..].trim();
            if !s.is_empty() {
                solvent = Some(s.to_string());
            } else if !sol.is_empty() {
                solvent = Some(sol.to_string());
            }
        }
    }
    calc.solvent_model = Some(model.to_string());
    if solvent.is_some() {
        calc.solvent = solvent;
    }
}

type OrientationBlock = (Vec<i32>, Vec<[f64; 3]>);

fn read_orientation_block(bc: &mut ByteCursor<'_>) -> Option<OrientationBlock> {
    for _ in 0..4 {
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
        if toks.len() < 5 {
            continue;
        }
        let Some(z) = parse_i32(toks[1]) else {
            continue;
        };
        if z < 0 {
            continue;
        }
        let n = toks.len();
        let (Some(x), Some(y), Some(zc)) = (
            parse_fortran_f64(toks[n - 3]),
            parse_fortran_f64(toks[n - 2]),
            parse_fortran_f64(toks[n - 1]),
        ) else {
            continue;
        };
        atoms.push(z);
        coords.push([x, y, zc]);
    }

    if coords.is_empty() {
        None
    } else {
        Some((atoms, coords))
    }
}

fn read_forces_block(bc: &mut ByteCursor<'_>) -> Option<Vec<[f64; 3]>> {
    for _ in 0..2 {
        bc.next_line()?;
    }

    let mut forces = Vec::new();
    while let Some(line) = bc.next_line() {
        let t = trim_ascii(line);
        if t.is_empty() || t.iter().all(|&b| b == b'-') {
            break;
        }
        let toks: Vec<&[u8]> = split_ws(t).collect();
        if toks.len() < 5 {
            continue;
        }
        if let Some(z) = parse_i32(toks[1]) {
            if z < 0 {
                continue;
            }
        }
        let n = toks.len();
        let fx = parse_fortran_f64(toks[n - 3]).unwrap_or(f64::NAN);
        let fy = parse_fortran_f64(toks[n - 2]).unwrap_or(f64::NAN);
        let fz = parse_fortran_f64(toks[n - 1]).unwrap_or(f64::NAN);
        forces.push([fx, fy, fz]);
    }

    if forces.is_empty() {
        None
    } else {
        Some(forces)
    }
}

fn read_std_vibdisps_block(
    bc: &mut ByteCursor<'_>,
    natom: usize,
    nmodes: usize,
) -> Vec<Vec<[f64; 3]>> {
    let mut modes = vec![vec![[0.0; 3]; natom]; nmodes];
    for atom_idx in 0..natom {
        let Some(line) = bc.next_line() else {
            break;
        };
        let toks: Vec<&[u8]> = split_ws(line).collect();
        if toks.len() < 2 + nmodes * 3 {
            break;
        }
        for (m, mode) in modes.iter_mut().enumerate().take(nmodes) {
            let base = 2 + m * 3;
            let x = parse_fortran_f64(toks[base]).unwrap_or(0.0);
            let y = parse_fortran_f64(toks[base + 1]).unwrap_or(0.0);
            let z = parse_fortran_f64(toks[base + 2]).unwrap_or(0.0);
            mode[atom_idx] = [x, y, z];
        }
    }
    modes
}

fn read_hpmodes_block(bc: &mut ByteCursor<'_>, natom: usize, nmodes: usize) -> Vec<Vec<[f64; 3]>> {
    let mut modes = vec![vec![[0.0; 3]; natom]; nmodes];
    for _ in 0..(natom * 3) {
        let Some(line) = bc.next_line() else {
            break;
        };
        let toks: Vec<&[u8]> = split_ws(line).collect();
        if toks.len() < 3 + nmodes {
            break;
        }
        let (Some(coord), Some(atom)) = (parse_usize(toks[0]), parse_usize(toks[1])) else {
            break;
        };
        if coord == 0 || coord > 3 || atom == 0 || atom > natom {
            continue;
        }
        for (m, mode) in modes.iter_mut().enumerate().take(nmodes) {
            if let Some(val) = parse_fortran_f64(toks[3 + m]) {
                mode[atom - 1][coord - 1] = val;
            }
        }
    }
    modes
}

fn read_gaussian_charges(bc: &mut ByteCursor<'_>, natom: usize) -> Option<Vec<f64>> {
    bc.next_line()?;
    let mut charges = Vec::with_capacity(natom);
    for _ in 0..natom {
        let Some(line) = bc.next_line() else {
            break;
        };
        let toks: Vec<&[u8]> = split_ws(line).collect();
        if toks.len() < 3 {
            break;
        }
        let Some(q) = parse_fortran_f64(toks[2]) else {
            break;
        };
        charges.push(q);
    }
    if charges.len() == natom {
        Some(charges)
    } else {
        None
    }
}

fn read_gaussian_rotatory(bc: &mut ByteCursor<'_>) -> Vec<f64> {
    let mut rots = Vec::new();
    let mut started = false;
    while let Some(line) = bc.next_line() {
        let t = trim_ascii(line);
        if t.is_empty() {
            if started {
                break;
            }
            continue;
        }
        if contains_bytes(t, b"state") && contains_bytes(t, b"XX") {
            continue;
        }
        let toks: Vec<&[u8]> = split_ws(t).collect();
        if toks.len() >= 5 && parse_usize(toks[0]).is_some() {
            if let Some(r_val) = parse_fortran_f64(toks[4]) {
                started = true;
                rots.push(r_val);
                continue;
            }
        }
        if started {
            break;
        }
    }
    rots
}

fn parse_gaussian_dipole(line: &[u8]) -> Option<[f64; 3]> {
    let toks: Vec<&[u8]> = split_ws(line).collect();
    let mut x = None;
    let mut y = None;
    let mut z = None;
    for w in toks.windows(2) {
        match w[0] {
            b"X=" => x = parse_fortran_f64(w[1]),
            b"Y=" => y = parse_fortran_f64(w[1]),
            b"Z=" => z = parse_fortran_f64(w[1]),
            _ => {}
        }
    }
    Some([x?, y?, z?])
}

fn parse_gaussian_excited_state(line: &[u8]) -> Option<(usize, f64, f64)> {
    let colon = line.iter().position(|&b| b == b':')?;
    let state_idx = split_ws(&line[..colon])
        .last()
        .and_then(parse_usize)
        .unwrap_or(0);
    let rest = &line[colon + 1..];
    let toks: Vec<&[u8]> = split_ws(rest).collect();
    let mut ev = None;
    let mut osc = None;
    for i in 0..toks.len() {
        if i + 1 < toks.len() && toks[i + 1] == b"eV" {
            ev = parse_fortran_f64(toks[i]);
        }
        if let Some(stripped) = toks[i].strip_prefix(b"f=") {
            osc = parse_fortran_f64(stripped);
        }
    }
    Some((state_idx, ev?, osc.unwrap_or(0.0)))
}

fn parse_gaussian_elapsed(line: &[u8]) -> Option<f64> {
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
        } else if w[1].starts_with(b"minute") {
            total += val * 60.0;
            matched = true;
        } else if w[1].starts_with(b"second") {
            total += val;
            matched = true;
        }
    }
    matched.then_some(total)
}

//! Whole-buffer SIMD parser for Gaussian Formatted Checkpoint (`.fchk` / `.fch`) files.
//!
//! Supports Gaussian 03 / 09 / 16 and Q-Chem formatted checkpoint files, converting
//! energies (Hartree -> eV), coordinates (Bohr -> Angstrom), and dipoles (a.u. -> Debye)
//! to `cclib` conventions.

use std::io::BufRead;
use std::sync::OnceLock;

use aho_corasick::{AhoCorasick, MatchKind};

use crate::constants::{au_to_debye, bohr_to_angstrom, hartree_to_ev};
use crate::model::{CalcData, Package, Result};
use crate::parsers::LogParser;
use crate::scan::{
    contains_bytes, enclosing_line, parse_fortran_f64, parse_i32, parse_usize, split_ws,
    trim_ascii, ByteCursor,
};

pub struct FchkParser;

const PAT_NATOM: usize = 0;
const PAT_CHARGE: usize = 1;
const PAT_MULT: usize = 2;
const PAT_NALPHA: usize = 3;
const PAT_NBETA: usize = 4;
const PAT_NBASIS: usize = 5;
const PAT_NMO_EN: usize = 6;
const PAT_NMO_G03: usize = 7;
const PAT_ATOMIC_NUMBERS: usize = 8;
const PAT_COORDS: usize = 9;
const PAT_SCF_ENERGY: usize = 10;
const PAT_TOTAL_ENERGY: usize = 11;
const PAT_MP2_ENERGY: usize = 12;
const PAT_MP3_ENERGY: usize = 13;
const PAT_MP4_ENERGY: usize = 14;
const PAT_CCSD_ENERGY: usize = 15;
const PAT_CART_GRAD: usize = 16;
const PAT_CART_FORCES: usize = 17;
const PAT_ALPHA_MO: usize = 18;
const PAT_BETA_MO: usize = 19;
const PAT_MULLIKEN: usize = 20;
const PAT_ESP: usize = 21;
const PAT_NPA: usize = 22;
const PAT_HIRSHFELD: usize = 23;
const PAT_CM5: usize = 24;
const PAT_LOWDIN: usize = 25;
const PAT_DIPOLE: usize = 26;
const PAT_DIPOLE_QCHEM: usize = 27;
const PAT_POLARIZABILITY: usize = 28;
const PAT_VIB_E2: usize = 29;
const PAT_VIB_MODES: usize = 30;
const PAT_VIB_NMODES: usize = 31;
const PAT_S2_AFTER: usize = 32;
const PAT_S2: usize = 33;
const PAT_OPT_NUM_RESULTS: usize = 34;
const PAT_OPT_NUM_VARS: usize = 35;
const PAT_OPT_POINT: usize = 36;
const PAT_JOB_STATUS: usize = 37;
const PAT_GAUSSIAN_VERSION: usize = 38;
const PAT_ROUTE: usize = 39;

const FCHK_PATTERNS: [&str; 40] = [
    "Number of atoms",                       // 0
    "Charge",                                // 1
    "Multiplicity",                          // 2
    "Number of alpha electrons",             // 3
    "Number of beta electrons",              // 4
    "Number of basis functions",             // 5
    "Number of independent functions",       // 6
    "Number of independant functions",       // 7 (Gaussian 03 spelling)
    "Atomic numbers",                        // 8
    "Current cartesian coordinates",         // 9
    "SCF Energy",                            // 10
    "Total Energy",                          // 11
    "MP2 Energy",                            // 12
    "MP3 Energy",                            // 13
    "MP4(SDTQ) Energy",                      // 14
    "Cluster Energy",                        // 15
    "Cartesian Gradient",                    // 16
    "Cartesian Forces",                      // 17 (Q-Chem fchk)
    "Alpha Orbital Energies",                // 18
    "Beta Orbital Energies",                 // 19
    "Mulliken Charges",                      // 20
    "ESP Charges",                           // 21
    "NPA Charges",                           // 22
    "Hirshfeld Charges",                     // 23
    "CM5 Charges",                           // 24
    "Lowdin Charges",                        // 25
    "Dipole Moment",                         // 26
    "Dipole_Data",                           // 27 (Q-Chem fchk)
    "Polarizability",                        // 28
    "Vib-E2",                                // 29
    "Vib-Modes",                             // 30
    "Number of Normal Modes",                // 31
    "S**2 after annihilation",               // 32
    "S**2",                                  // 33
    "Optimization Num results per geometry", // 34
    "Optimization Num geometry variables",   // 35
    "Opt point",                             // 36
    "Job Status",                            // 37
    "Gaussian Version",                      // 38
    "Route",                                 // 39
];

static FCHK_AC: OnceLock<AhoCorasick> = OnceLock::new();

fn fchk_matcher() -> &'static AhoCorasick {
    FCHK_AC.get_or_init(|| {
        AhoCorasick::builder()
            .match_kind(MatchKind::LeftmostLongest)
            .build(FCHK_PATTERNS)
            .expect("static FChk AhoCorasick patterns must compile")
    })
}

#[derive(Debug, Clone, Copy)]
enum RecordValue {
    ScalarInt(i32),
    ScalarReal(f64),
    Array { kind: u8, count: usize },
}

impl LogParser for FchkParser {
    fn package(&self) -> Package {
        Package::Fchk
    }

    fn parse<R: BufRead>(&self, mut reader: R) -> Result<CalcData> {
        let mut buf = Vec::new();
        reader.read_to_end(&mut buf)?;
        self.parse_bytes(&buf)
    }

    fn parse_bytes(&self, bytes: &[u8]) -> Result<CalcData> {
        let mut calc = CalcData::new(Package::Fchk);
        if bytes.is_empty() {
            return Ok(calc);
        }

        // Line 1: title; Line 2: job type, method/functional, basis set.
        let mut header_cur = ByteCursor::new(bytes);
        let _title = header_cur.next_line();
        if let Some(line2) = header_cur.next_line() {
            parse_line2_method_basis(line2, &mut calc);
        }

        let ac = fchk_matcher();

        let mut nalpha: Option<i32> = None;
        let mut nbeta: Option<i32> = None;
        let mut scf_energy_ha: Option<f64> = None;
        let mut total_energy_ha: Option<f64> = None;
        let mut mp2_energy_ha: Option<f64> = None;
        let mut mp3_energy_ha: Option<f64> = None;
        let mut mp4_energy_ha: Option<f64> = None;
        let mut cc_energy_ha: Option<f64> = None;
        let mut job_status: Option<i32> = None;

        let mut current_coords_raw: Vec<Vec<f64>> = Vec::new();
        let mut cart_grads_raw: Vec<Vec<f64>> = Vec::new();
        let mut cart_forces_raw: Vec<Vec<f64>> = Vec::new();

        let mut opt_num_results: Option<usize> = None;
        let mut opt_num_vars: Option<usize> = None;
        let mut opt_results_raw: Vec<Vec<f64>> = Vec::new();
        let mut opt_geoms_raw: Vec<Vec<f64>> = Vec::new();
        let mut opt_grads_raw: Vec<Vec<f64>> = Vec::new();

        let mut alpha_mo: Vec<f64> = Vec::new();
        let mut beta_mo: Vec<f64> = Vec::new();

        let mut dipole_au: Option<[f64; 3]> = None;
        let mut dipole_qchem_au: Option<[f64; 3]> = None;

        let mut vib_e2: Vec<f64> = Vec::new();
        let mut vib_modes: Vec<f64> = Vec::new();
        let mut explicit_nmodes: Option<usize> = None;
        let mut route_str: Option<String> = None;

        let mut cursor = header_cur.pos();
        while cursor < bytes.len() {
            let Some(m) = ac.find(&bytes[cursor..]) else {
                break;
            };
            let abs_pos = cursor + m.start();
            let (line, next_line) = enclosing_line(bytes, abs_pos);

            // FChk record headers always begin at column 0 of a line.
            if abs_pos > 0 && bytes[abs_pos - 1] != b'\n' {
                cursor = next_line;
                continue;
            }

            let pat_id = m.pattern().as_usize();
            let mut next_cursor = next_line;

            if pat_id == PAT_OPT_POINT {
                if let Some((label, RecordValue::Array { kind: b'R', count })) =
                    parse_opt_point_header(line)
                {
                    if contains_bytes(label, b"Results for each ge") {
                        let (vals, end_pos) = read_fchk_reals(bytes, next_line, count);
                        if !vals.is_empty() {
                            opt_results_raw.push(vals);
                        }
                        next_cursor = end_pos;
                    } else if contains_bytes(label, b"Geometries") {
                        let (vals, end_pos) = read_fchk_reals(bytes, next_line, count);
                        if !vals.is_empty() {
                            opt_geoms_raw.push(vals);
                        }
                        next_cursor = end_pos;
                    } else if contains_bytes(label, b"Gradient at each ge") {
                        let (vals, end_pos) = read_fchk_reals(bytes, next_line, count);
                        if !vals.is_empty() {
                            opt_grads_raw.push(vals);
                        }
                        next_cursor = end_pos;
                    }
                }
                cursor = next_cursor.max(next_line);
                continue;
            }

            let label_len = FCHK_PATTERNS[pat_id].len();
            let Some(val) = parse_exact_header(line, label_len) else {
                cursor = next_line;
                continue;
            };

            match (pat_id, val) {
                (PAT_NATOM, RecordValue::ScalarInt(v)) if v >= 0 => {
                    calc.natom = Some(v as usize);
                }
                (PAT_CHARGE, RecordValue::ScalarInt(v)) => {
                    calc.charge = Some(v);
                }
                (PAT_MULT, RecordValue::ScalarInt(v)) => {
                    calc.mult = Some(v);
                }
                (PAT_NALPHA, RecordValue::ScalarInt(v)) => {
                    nalpha = Some(v);
                }
                (PAT_NBETA, RecordValue::ScalarInt(v)) => {
                    nbeta = Some(v);
                }
                (PAT_NBASIS, RecordValue::ScalarInt(v)) if v >= 0 => {
                    calc.nbasis = Some(v as usize);
                }
                (PAT_NMO_EN | PAT_NMO_G03, RecordValue::ScalarInt(v)) if v >= 0 => {
                    calc.nmo = Some(v as usize);
                }
                (PAT_JOB_STATUS, RecordValue::ScalarInt(v)) => {
                    job_status = Some(v);
                }
                (PAT_OPT_NUM_RESULTS, RecordValue::ScalarInt(v)) if v > 0 => {
                    opt_num_results = Some(v as usize);
                }
                (PAT_OPT_NUM_VARS, RecordValue::ScalarInt(v)) if v > 0 => {
                    opt_num_vars = Some(v as usize);
                }
                (PAT_VIB_NMODES, RecordValue::ScalarInt(v)) if v > 0 => {
                    explicit_nmodes = Some(v as usize);
                }

                (PAT_SCF_ENERGY, RecordValue::ScalarReal(v)) => {
                    scf_energy_ha = Some(v);
                }
                (PAT_TOTAL_ENERGY, RecordValue::ScalarReal(v)) => {
                    total_energy_ha = Some(v);
                }
                (PAT_MP2_ENERGY, RecordValue::ScalarReal(v)) => {
                    mp2_energy_ha = Some(v);
                }
                (PAT_MP3_ENERGY, RecordValue::ScalarReal(v)) => {
                    mp3_energy_ha = Some(v);
                }
                (PAT_MP4_ENERGY, RecordValue::ScalarReal(v)) => {
                    mp4_energy_ha = Some(v);
                }
                (PAT_CCSD_ENERGY, RecordValue::ScalarReal(v)) => {
                    cc_energy_ha = Some(v);
                }
                (PAT_S2, RecordValue::ScalarReal(v)) => {
                    calc.s2 = Some(v);
                }
                (PAT_S2_AFTER, RecordValue::ScalarReal(v)) => {
                    calc.s2_after = Some(v);
                }

                (PAT_ATOMIC_NUMBERS, RecordValue::Array { kind: b'I', count }) => {
                    let (vals, end_pos) = read_fchk_ints(bytes, next_line, count);
                    if !vals.is_empty() {
                        if calc.natom.is_none() {
                            calc.natom = Some(vals.len());
                        }
                        calc.atomnos = Some(vals);
                    }
                    next_cursor = end_pos;
                }
                (PAT_COORDS, RecordValue::Array { kind: b'R', count }) => {
                    let (vals, end_pos) = read_fchk_reals(bytes, next_line, count);
                    if !vals.is_empty() {
                        current_coords_raw.push(vals);
                    }
                    next_cursor = end_pos;
                }
                (PAT_CART_GRAD, RecordValue::Array { kind: b'R', count }) => {
                    let (vals, end_pos) = read_fchk_reals(bytes, next_line, count);
                    if !vals.is_empty() {
                        cart_grads_raw.push(vals);
                    }
                    next_cursor = end_pos;
                }
                (PAT_CART_FORCES, RecordValue::Array { kind: b'R', count }) => {
                    let (vals, end_pos) = read_fchk_reals(bytes, next_line, count);
                    if !vals.is_empty() {
                        cart_forces_raw.push(vals);
                    }
                    next_cursor = end_pos;
                }
                (PAT_ALPHA_MO, RecordValue::Array { kind: b'R', count }) => {
                    let (vals, end_pos) = read_fchk_reals(bytes, next_line, count);
                    if !vals.is_empty() {
                        alpha_mo = vals.into_iter().map(hartree_to_ev).collect();
                    }
                    next_cursor = end_pos;
                }
                (PAT_BETA_MO, RecordValue::Array { kind: b'R', count }) => {
                    let (vals, end_pos) = read_fchk_reals(bytes, next_line, count);
                    if !vals.is_empty() {
                        beta_mo = vals.into_iter().map(hartree_to_ev).collect();
                    }
                    next_cursor = end_pos;
                }
                (PAT_MULLIKEN, RecordValue::Array { kind: b'R', count }) => {
                    let (vals, end_pos) = read_fchk_reals(bytes, next_line, count);
                    if !vals.is_empty() {
                        calc.atomcharges.insert("mulliken".to_string(), vals);
                    }
                    next_cursor = end_pos;
                }
                (PAT_ESP, RecordValue::Array { kind: b'R', count }) => {
                    let (vals, end_pos) = read_fchk_reals(bytes, next_line, count);
                    if !vals.is_empty() {
                        calc.atomcharges.insert("esp".to_string(), vals);
                    }
                    next_cursor = end_pos;
                }
                (PAT_NPA, RecordValue::Array { kind: b'R', count }) => {
                    let (vals, end_pos) = read_fchk_reals(bytes, next_line, count);
                    if !vals.is_empty() {
                        calc.atomcharges.insert("npa".to_string(), vals);
                    }
                    next_cursor = end_pos;
                }
                (PAT_HIRSHFELD, RecordValue::Array { kind: b'R', count }) => {
                    let (vals, end_pos) = read_fchk_reals(bytes, next_line, count);
                    if !vals.is_empty() {
                        calc.atomcharges.insert("hirshfeld".to_string(), vals);
                    }
                    next_cursor = end_pos;
                }
                (PAT_CM5, RecordValue::Array { kind: b'R', count }) => {
                    let (vals, end_pos) = read_fchk_reals(bytes, next_line, count);
                    if !vals.is_empty() {
                        calc.atomcharges.insert("cm5".to_string(), vals);
                    }
                    next_cursor = end_pos;
                }
                (PAT_LOWDIN, RecordValue::Array { kind: b'R', count }) => {
                    let (vals, end_pos) = read_fchk_reals(bytes, next_line, count);
                    if !vals.is_empty() {
                        calc.atomcharges.insert("lowdin".to_string(), vals);
                    }
                    next_cursor = end_pos;
                }
                (PAT_DIPOLE, RecordValue::Array { kind: b'R', count }) => {
                    let (vals, end_pos) = read_fchk_reals(bytes, next_line, count);
                    if vals.len() >= 3 {
                        dipole_au = Some([vals[0], vals[1], vals[2]]);
                    }
                    next_cursor = end_pos;
                }
                (PAT_DIPOLE_QCHEM, RecordValue::Array { kind: b'R', count }) => {
                    let (vals, end_pos) = read_fchk_reals(bytes, next_line, count);
                    if vals.len() >= 3 {
                        dipole_qchem_au = Some([vals[0], vals[1], vals[2]]);
                    }
                    next_cursor = end_pos;
                }
                (PAT_POLARIZABILITY, RecordValue::Array { kind: b'R', count }) => {
                    let (vals, end_pos) = read_fchk_reals(bytes, next_line, count);
                    if vals.len() >= 6 {
                        // Lower-triangle order: [xx, xy, yy, xz, yz, zz] in Bohr^3.
                        calc.polarizability = Some([
                            [vals[0], vals[1], vals[3]],
                            [vals[1], vals[2], vals[4]],
                            [vals[3], vals[4], vals[5]],
                        ]);
                    }
                    next_cursor = end_pos;
                }
                (PAT_VIB_E2, RecordValue::Array { kind: b'R', count }) => {
                    let (vals, end_pos) = read_fchk_reals(bytes, next_line, count);
                    if !vals.is_empty() {
                        vib_e2 = vals;
                    }
                    next_cursor = end_pos;
                }
                (PAT_VIB_MODES, RecordValue::Array { kind: b'R', count }) => {
                    let (vals, end_pos) = read_fchk_reals(bytes, next_line, count);
                    if !vals.is_empty() {
                        vib_modes = vals;
                    }
                    next_cursor = end_pos;
                }
                (PAT_GAUSSIAN_VERSION, RecordValue::Array { kind: b'C', count }) => {
                    let (ver, end_pos) = read_fchk_chars(bytes, next_line, count);
                    if !ver.is_empty() {
                        calc.package_version = Some(clean_gaussian_version(&ver));
                    }
                    next_cursor = end_pos;
                }
                (PAT_ROUTE, RecordValue::Array { kind: b'C', count }) => {
                    let (rt, end_pos) = read_fchk_chars(bytes, next_line, count);
                    if !rt.is_empty() {
                        route_str = Some(rt);
                    }
                    next_cursor = end_pos;
                }
                _ => {}
            }

            cursor = next_cursor.max(next_line);
        }

        // Fill method/basis fallback from Route card if Line 2 lacked them (e.g. Q-Chem bare "R").
        if let Some(ref rt) = route_str {
            if calc.functional.is_none() || calc.basis_set.is_none() {
                parse_route_fallback(rt, &mut calc);
            }
        }

        // Determine effective natom for reshaping 3N arrays.
        let natom = calc
            .natom
            .or_else(|| calc.atomnos.as_ref().map(Vec::len))
            .or_else(|| {
                current_coords_raw
                    .first()
                    .and_then(|v| (v.len() % 3 == 0 && !v.is_empty()).then_some(v.len() / 3))
            });
        if calc.natom.is_none() {
            calc.natom = natom;
        }

        // Coordinates: Bohr -> Angstrom. Prefer multi-step Opt point geometries when present.
        let mut has_opt_trajectory = false;
        if let Some(n) = natom {
            let stride3 = 3 * n;
            if stride3 > 0 {
                let mut opt_frames: Vec<Vec<[f64; 3]>> = Vec::new();
                let vars_ok = opt_num_vars.is_none_or(|v| v == stride3);
                if vars_ok && !opt_geoms_raw.is_empty() {
                    for arr in &opt_geoms_raw {
                        if arr.len() >= stride3 && arr.len() % stride3 == 0 {
                            for chunk in arr.chunks_exact(stride3) {
                                opt_frames.push(reshape_bohr_coords(chunk, n));
                            }
                        }
                    }
                }
                if !opt_frames.is_empty() {
                    has_opt_trajectory = true;
                    calc.atomcoords = Some(opt_frames);
                } else if !current_coords_raw.is_empty() {
                    let mut frames = Vec::with_capacity(current_coords_raw.len());
                    for arr in &current_coords_raw {
                        if arr.len() >= stride3 {
                            frames.push(reshape_bohr_coords(&arr[..stride3], n));
                        }
                    }
                    if !frames.is_empty() {
                        calc.atomcoords = Some(frames);
                    }
                }

                // Gradients in Hartree / Bohr (+dE/dR; Q-Chem Cartesian Forces are -dE/dR).
                let mut opt_grad_frames: Vec<Vec<[f64; 3]>> = Vec::new();
                if vars_ok && !opt_grads_raw.is_empty() {
                    for arr in &opt_grads_raw {
                        if arr.len() >= stride3 && arr.len() % stride3 == 0 {
                            for chunk in arr.chunks_exact(stride3) {
                                opt_grad_frames.push(reshape_triples(chunk, n, 1.0));
                            }
                        }
                    }
                }
                if !opt_grad_frames.is_empty() {
                    calc.grads = Some(opt_grad_frames);
                } else if !cart_grads_raw.is_empty() {
                    let mut frames = Vec::with_capacity(cart_grads_raw.len());
                    for arr in &cart_grads_raw {
                        if arr.len() >= stride3 {
                            frames.push(reshape_triples(&arr[..stride3], n, 1.0));
                        }
                    }
                    if !frames.is_empty() {
                        calc.grads = Some(frames);
                    }
                } else if !cart_forces_raw.is_empty() {
                    let mut frames = Vec::with_capacity(cart_forces_raw.len());
                    for arr in &cart_forces_raw {
                        if arr.len() >= stride3 {
                            // Negate forces (-dE/dR) into +dE/dR gradients matching Package::Fchk.
                            frames.push(reshape_triples(&arr[..stride3], n, -1.0));
                        }
                    }
                    if !frames.is_empty() {
                        calc.grads = Some(frames);
                    }
                }
            }
        }

        // Energies (Hartree -> eV).
        let mut scfenergies: Vec<f64> = Vec::new();
        if !opt_results_raw.is_empty() {
            let stride = opt_num_results.unwrap_or(2).max(1);
            for arr in &opt_results_raw {
                for chunk in arr.chunks(stride) {
                    if let Some(&e_ha) = chunk.first() {
                        scfenergies.push(hartree_to_ev(e_ha));
                    }
                }
            }
            // Refine final opt step energy with full-precision scalar energy when consistent.
            if let Some(last_ev) = scfenergies.last_mut() {
                let scalar_ha = total_energy_ha.or(scf_energy_ha);
                if let Some(ha) = scalar_ha {
                    let scalar_ev = hartree_to_ev(ha);
                    if (*last_ev - scalar_ev).abs() < 1e-2 {
                        *last_ev = scalar_ev;
                    }
                }
            }
        } else if let Some(ha) = scf_energy_ha.or(total_energy_ha) {
            scfenergies.push(hartree_to_ev(ha));
        }
        if !scfenergies.is_empty() {
            calc.scfenergies = Some(scfenergies);
        }

        // Post-HF correlated energies (MP2/MP3/MP4, CCSD).
        let mut mp_step: Vec<f64> = Vec::new();
        if let Some(ha) = mp2_energy_ha {
            mp_step.push(hartree_to_ev(ha));
        }
        if let Some(ha) = mp3_energy_ha {
            mp_step.push(hartree_to_ev(ha));
        }
        if let Some(ha) = mp4_energy_ha {
            mp_step.push(hartree_to_ev(ha));
        }
        if !mp_step.is_empty() {
            calc.mpenergies = Some(vec![mp_step]);
        }
        if let Some(ha) = cc_energy_ha {
            calc.ccenergies = Some(vec![hartree_to_ev(ha)]);
        }

        // Molecular orbital energies and HOMO indices.
        let has_beta_mo = !beta_mo.is_empty();
        if !alpha_mo.is_empty() {
            if has_beta_mo {
                calc.moenergies = Some(vec![alpha_mo, beta_mo]);
            } else {
                calc.moenergies = Some(vec![alpha_mo]);
            }
        }
        if let Some(na) = nalpha {
            if has_beta_mo {
                if let Some(nb) = nbeta {
                    calc.homos = Some(vec![na - 1, nb - 1]);
                } else {
                    calc.homos = Some(vec![na - 1]);
                }
            } else {
                calc.homos = Some(vec![na - 1]);
            }
        }

        // Electric dipole moment (a.u. -> Debye).
        if let Some([dx, dy, dz]) = dipole_au.or(dipole_qchem_au) {
            calc.dipole = Some([au_to_debye(dx), au_to_debye(dy), au_to_debye(dz)]);
        }

        // Vibrational frequencies, IR intensities, Raman activities, and normal modes.
        if !vib_e2.is_empty() || !vib_modes.is_empty() {
            let nmodes = resolve_nmodes(
                natom,
                explicit_nmodes,
                &vib_modes,
                &vib_e2,
                calc.final_coords(),
            );
            if let Some(nm) = nmodes {
                if nm > 0 {
                    if vib_e2.len() >= nm {
                        calc.vibfreqs = Some(vib_e2[..nm].to_vec());
                    }
                    if vib_e2.len() >= 4 * nm {
                        calc.vibirs = Some(vib_e2[3 * nm..4 * nm].to_vec());
                    }
                    if vib_e2.len() >= 5 * nm {
                        let raman = &vib_e2[4 * nm..5 * nm];
                        if vib_e2.len() == 5 * nm || raman.iter().any(|&v| v.abs() > 0.0) {
                            calc.vibramans = Some(raman.to_vec());
                        }
                    }
                    if let Some(n) = natom {
                        let stride3 = 3 * n;
                        if stride3 > 0 && vib_modes.len() >= nm * stride3 {
                            let mut disps = Vec::with_capacity(nm);
                            for m in 0..nm {
                                let base = m * stride3;
                                disps.push(reshape_triples(
                                    &vib_modes[base..base + stride3],
                                    n,
                                    1.0,
                                ));
                            }
                            calc.vibdisps = Some(disps);
                        }
                    }
                }
            }
        }

        // Optimization convergence status when Gaussian 16 Job Status is recorded.
        if has_opt_trajectory {
            match job_status {
                Some(1) => calc.optdone = Some(true),
                Some(3) => calc.optdone = Some(false),
                _ => {}
            }
        }

        // Completion check: SCF or Total Energy present along with geometry coordinates.
        calc.success =
            (scf_energy_ha.is_some() || total_energy_ha.is_some()) && calc.atomcoords.is_some();

        Ok(calc)
    }
}

fn parse_line2_method_basis(line2: &[u8], calc: &mut CalcData) {
    let trimmed = trim_ascii(line2);
    if trimmed.is_empty() {
        return;
    }

    let (method_raw, basis_raw): (&[u8], &[u8]) =
        if line2.len() > 70 && !trim_ascii(&line2[70..]).is_empty() {
            // Gaussian 03/09/16 layout: A10 job, A60 method, A20 basis
            (trim_ascii(&line2[10..70]), trim_ascii(&line2[70..]))
        } else if line2.len() > 40 && !trim_ascii(&line2[40..]).is_empty() {
            // Compact / Q-Chem layout: A10 job, A30 method, A30 basis
            (trim_ascii(&line2[10..40]), trim_ascii(&line2[40..]))
        } else {
            let mut toks = split_ws(trimmed);
            let _job = toks.next();
            let method = toks.next().unwrap_or(b"");
            let basis = toks.next().unwrap_or(b"");
            (method, basis)
        };

    if !method_raw.is_empty() {
        let s = String::from_utf8_lossy(method_raw);
        if let Some(cleaned) = clean_method_name(&s) {
            calc.functional = Some(cleaned);
        }
    }
    if !basis_raw.is_empty() {
        let s = String::from_utf8_lossy(basis_raw).trim().to_string();
        if !s.is_empty() {
            calc.basis_set = Some(s);
        }
    }
}

fn clean_method_name(raw: &str) -> Option<String> {
    let t = raw.trim();
    if t.is_empty()
        || t.eq_ignore_ascii_case("R")
        || t.eq_ignore_ascii_case("U")
        || t.eq_ignore_ascii_case("RO")
    {
        return None;
    }
    let upper = t.to_ascii_uppercase();
    let preserve_r = upper == "RPBE"
        || upper.starts_with("REVPBE")
        || upper.starts_with("R2SCAN")
        || upper.starts_with("RSCAN");
    let cleaned = if preserve_r {
        t
    } else {
        t.strip_prefix("RO")
            .or_else(|| t.strip_prefix('R'))
            .or_else(|| t.strip_prefix('U'))
            .unwrap_or(t)
    };
    if cleaned.is_empty() {
        None
    } else {
        Some(cleaned.to_string())
    }
}

fn parse_route_fallback(route: &str, calc: &mut CalcData) {
    for tok in route.split_whitespace() {
        if let Some((left, right)) = tok.split_once('/') {
            let m = left
                .trim_start_matches('#')
                .trim_start_matches(['p', 'P', 'n', 'N', 't', 'T']);
            let method = if m.is_empty() { left } else { m };
            let basis = right.trim_end_matches([',', ';']);
            if !method.is_empty() && !basis.is_empty() && !method.contains('=') {
                if calc.functional.is_none() {
                    if let Some(cleaned) = clean_method_name(method) {
                        calc.functional = Some(cleaned);
                    }
                }
                if calc.basis_set.is_none() {
                    calc.basis_set = Some(basis.to_string());
                }
                break;
            }
        }
    }
}

fn clean_gaussian_version(raw: &str) -> String {
    let t = raw.trim();
    if let Some(idx) = t.rfind('-') {
        let tail = &t[idx + 1..];
        if tail.contains("Rev") || tail.starts_with('G') {
            return tail.to_string();
        }
    }
    t.to_string()
}

/// Parse an FChk record header line whose exact label occupies `line[..label_len]`.
fn parse_exact_header(line: &[u8], label_len: usize) -> Option<RecordValue> {
    if line.len() <= label_len || !line[label_len].is_ascii_whitespace() {
        return None;
    }
    let rest = trim_ascii(&line[label_len..]);
    parse_type_and_value(rest)
}

/// Parse an `Opt point ...` array header line, returning `(label_slice, RecordValue)`.
fn parse_opt_point_header(line: &[u8]) -> Option<(&[u8], RecordValue)> {
    // Standard Gaussian column-43 layout: 40-char label + 3 spaces + type char + space + value.
    if line.len() > 44 && line[42] == b' ' && line[44] == b' ' && line[43].is_ascii_alphabetic() {
        let label = trim_ascii(&line[..43]);
        let val = parse_type_and_value(&line[43..])?;
        return Some((label, val));
    }

    // Flexible spacing fallback: locate ` N=` and the preceding single-letter type token.
    let n_pos = crate::scan::find_bytes(line, b"N=")?;
    let before = trim_ascii(&line[..n_pos]);
    let kind = *before.last()?;
    if !matches!(kind, b'I' | b'R' | b'C' | b'L' | b'H') {
        return None;
    }
    if before.len() < 2 || !before[before.len() - 2].is_ascii_whitespace() {
        return None;
    }
    let label = trim_ascii(&before[..before.len() - 1]);
    let count = parse_usize(&line[n_pos + 2..])?;
    Some((label, RecordValue::Array { kind, count }))
}

fn parse_type_and_value(rest: &[u8]) -> Option<RecordValue> {
    let mut toks = split_ws(rest);
    let kind_tok = toks.next()?;
    if kind_tok.len() != 1 {
        return None;
    }
    let kind = kind_tok[0];
    if !matches!(kind, b'I' | b'R' | b'C' | b'L' | b'H') {
        return None;
    }

    let next_tok = toks.next()?;
    if next_tok == b"N=" {
        let count_tok = toks.next()?;
        let count = parse_usize(count_tok)?;
        return Some(RecordValue::Array { kind, count });
    }
    if let Some(after_n) = next_tok.strip_prefix(b"N=") {
        let count = parse_usize(after_n)?;
        return Some(RecordValue::Array { kind, count });
    }

    match kind {
        b'I' => parse_i32(next_tok).map(RecordValue::ScalarInt),
        b'R' => parse_fortran_f64(next_tok).map(RecordValue::ScalarReal),
        _ => None,
    }
}

fn read_fchk_ints(bytes: &[u8], start: usize, count: usize) -> (Vec<i32>, usize) {
    let mut out = Vec::with_capacity(count);
    let mut cur = ByteCursor::from_offset(bytes, start);
    while out.len() < count {
        let line_start = cur.pos();
        let Some(line) = cur.next_line() else {
            break;
        };
        let mut ok = true;
        for tok in split_ws(line) {
            if let Some(v) = parse_i32(tok) {
                out.push(v);
                if out.len() == count {
                    break;
                }
            } else {
                ok = false;
                break;
            }
        }
        if !ok {
            cur.set_pos(line_start);
            break;
        }
    }
    (out, cur.pos())
}

fn read_fchk_reals(bytes: &[u8], start: usize, count: usize) -> (Vec<f64>, usize) {
    let mut out = Vec::with_capacity(count);
    let mut cur = ByteCursor::from_offset(bytes, start);
    while out.len() < count {
        let line_start = cur.pos();
        let Some(line) = cur.next_line() else {
            break;
        };
        let mut ok = true;
        for tok in split_ws(line) {
            if let Some(v) = parse_fortran_f64(tok) {
                out.push(v);
                if out.len() == count {
                    break;
                }
            } else {
                ok = false;
                break;
            }
        }
        if !ok {
            cur.set_pos(line_start);
            break;
        }
    }
    (out, cur.pos())
}

fn read_fchk_chars(bytes: &[u8], start: usize, count: usize) -> (String, usize) {
    let n_lines = count.div_ceil(5);
    let mut cur = ByteCursor::from_offset(bytes, start);
    let mut out = String::with_capacity(count * 12);
    for _ in 0..n_lines {
        let Some(line) = cur.next_line() else {
            break;
        };
        out.push_str(&String::from_utf8_lossy(line));
    }
    (out.trim().to_string(), cur.pos())
}

fn reshape_bohr_coords(flat: &[f64], natom: usize) -> Vec<[f64; 3]> {
    let mut frame = Vec::with_capacity(natom);
    for i in 0..natom {
        let b = 3 * i;
        frame.push([
            bohr_to_angstrom(flat[b]),
            bohr_to_angstrom(flat[b + 1]),
            bohr_to_angstrom(flat[b + 2]),
        ]);
    }
    frame
}

fn reshape_triples(flat: &[f64], natom: usize, scale: f64) -> Vec<[f64; 3]> {
    let mut frame = Vec::with_capacity(natom);
    for i in 0..natom {
        let b = 3 * i;
        frame.push([flat[b] * scale, flat[b + 1] * scale, flat[b + 2] * scale]);
    }
    frame
}

fn is_linear_geometry(coords: &[[f64; 3]]) -> bool {
    if coords.len() <= 2 {
        return true;
    }
    let p0 = coords[0];
    // Find a reference vector with non-negligible length.
    let mut ref_vec = None;
    for &p in &coords[1..] {
        let d = [p[0] - p0[0], p[1] - p0[1], p[2] - p0[2]];
        let norm2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        if norm2 > 1e-12 {
            let inv = 1.0 / norm2.sqrt();
            ref_vec = Some([d[0] * inv, d[1] * inv, d[2] * inv]);
            break;
        }
    }
    let Some(u) = ref_vec else {
        return true;
    };
    for &p in &coords[1..] {
        let d = [p[0] - p0[0], p[1] - p0[1], p[2] - p0[2]];
        let cx = d[1] * u[2] - d[2] * u[1];
        let cy = d[2] * u[0] - d[0] * u[2];
        let cz = d[0] * u[1] - d[1] * u[0];
        if (cx * cx + cy * cy + cz * cz).sqrt() > 1e-3 {
            return false;
        }
    }
    true
}

fn resolve_nmodes(
    natom: Option<usize>,
    explicit_nmodes: Option<usize>,
    vib_modes: &[f64],
    vib_e2: &[f64],
    final_coords: Option<&[[f64; 3]]>,
) -> Option<usize> {
    if let Some(n) = natom {
        let stride3 = 3 * n;
        if stride3 > 0 && !vib_modes.is_empty() && vib_modes.len() % stride3 == 0 {
            let nm = vib_modes.len() / stride3;
            if nm > 0 && (vib_e2.is_empty() || vib_e2.len() % nm == 0) {
                return Some(nm);
            }
        }
    }

    if let Some(nm) = explicit_nmodes {
        if nm > 0 && (vib_e2.is_empty() || vib_e2.len() % nm == 0) {
            return Some(nm);
        }
    }

    if let Some(n) = natom {
        if n >= 2 && !vib_e2.is_empty() {
            let linear = final_coords.map_or(n == 2, is_linear_geometry);
            let primary = if linear { 3 * n - 5 } else { 3 * n - 6 };
            let secondary = if linear {
                (3 * n).saturating_sub(6)
            } else {
                3 * n - 5
            };
            if primary > 0 && vib_e2.len() % primary == 0 {
                return Some(primary);
            }
            if secondary > 0 && vib_e2.len() % secondary == 0 {
                return Some(secondary);
            }
        }
    }

    if !vib_e2.is_empty() {
        for blocks in [14usize, 5, 4] {
            if vib_e2.len() % blocks == 0 {
                return Some(vib_e2.len() / blocks);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constants::{AU_TO_DEBYE, BOHR_TO_ANGSTROM, HARTREE_TO_EV};
    use crate::detect::detect_from_prefix;
    use crate::parse_bytes;

    const WATER_FREQ_FCHK: &str = "\
Water B3LYP/6-31G(d) freq + polarizability test
Freq      RB3LYP                                                      6-31G(d)            
Number of atoms                            I                3
Charge                                     I                0
Multiplicity                               I                1
Number of electrons                        I               10
Number of alpha electrons                  I                5
Number of beta electrons                   I                5
Number of basis functions                  I               19
Number of independent functions            I               19
SCF Energy                                 R     -7.640895331200000E+01
Total Energy                               R     -7.640895331200000E+01
MP2 Energy                                 R     -7.622100000000000E+01
Atomic numbers                             I   N=           3
           8           1           1
Current cartesian coordinates              R   N=           9
  0.00000000E+00  0.00000000E+00  2.21500000E-01  0.00000000E+00  1.43090000E+00
 -8.86000000E-01  0.00000000E+00 -1.43090000E+00 -8.86000000E-01
Alpha Orbital Energies                     R   N=           7
 -2.05500000E+01 -1.33000000E+00 -7.10000000E-01 -5.60000000E-01 -4.90000000E-01
  1.20000000E-01  2.40000000E-01
Cartesian Gradient                         R   N=           9
  0.00000000E+00  0.00000000E+00 -1.20000000E-04  0.00000000E+00  5.00000000E-05
  6.00000000E-05  0.00000000E+00 -5.00000000E-05  6.00000000E-05
Dipole Moment                              R   N=           3
  0.00000000E+00  0.00000000E+00 -7.50000000E-01
Polarizability                             R   N=           6
  5.10000000E+00  1.50000000E-01  6.20000000E+00 -2.00000000E-02  3.00000000E-02
  7.30000000E+00
Mulliken Charges                           R   N=           3
 -7.20000000E-01  3.60000000E-01  3.60000000E-01
ESP Charges                                R   N=           3
 -8.10000000E-01  4.05000000E-01  4.05000000E-01
NPA Charges                                R   N=           3
 -9.00000000E-01  4.50000000E-01  4.50000000E-01
Vib-E2                                     R   N=          15
  1.61520000E+03  3.75580000E+03  3.86240000E+03  1.08200000E+00  1.04500000E+00
  1.08100000E+00  1.66000000E+00  8.69000000E+00  9.51000000E+00  7.25000000E+01
  1.12000000E+01  4.48000000E+01  1.25000000E+00  8.84000000E+01  2.31000000E+01
Vib-Modes                                  R   N=          27
  0.00000000E+00  0.00000000E+00  7.00000000E-02  0.00000000E+00  4.30000000E-01
 -5.60000000E-01  0.00000000E+00 -4.30000000E-01 -5.60000000E-01  0.00000000E+00
  0.00000000E+00 -5.00000000E-02  0.00000000E+00  5.90000000E-01  3.90000000E-01
  0.00000000E+00 -5.90000000E-01  3.90000000E-01  0.00000000E+00  7.00000000E-02
  0.00000000E+00  0.00000000E+00 -5.60000000E-01  4.30000000E-01  0.00000000E+00
 -5.60000000E-01 -4.30000000E-01
Gaussian Version                           C   N=           2
ES64L-G16RevC.01        
";

    #[test]
    fn parses_fchk_sp_freq_properties_and_units() {
        assert_eq!(
            detect_from_prefix(WATER_FREQ_FCHK.as_bytes()),
            Some(Package::Fchk)
        );
        let calc = parse_bytes(WATER_FREQ_FCHK.as_bytes(), None).unwrap();

        assert_eq!(calc.package, Package::Fchk);
        assert_eq!(calc.package_version.as_deref(), Some("G16RevC.01"));
        assert_eq!(calc.functional.as_deref(), Some("B3LYP"));
        assert_eq!(calc.basis_set.as_deref(), Some("6-31G(d)"));
        assert!(calc.success);
        assert_eq!(calc.natom, Some(3));
        assert_eq!(calc.charge, Some(0));
        assert_eq!(calc.mult, Some(1));
        assert_eq!(calc.nbasis, Some(19));
        assert_eq!(calc.nmo, Some(19));
        assert_eq!(calc.atomnos.as_deref(), Some(&[8, 1, 1][..]));
        assert_eq!(calc.formula().as_deref(), Some("H2O"));

        // Coordinates converted Bohr -> Angstrom
        let coords = calc.atomcoords.as_ref().unwrap();
        assert_eq!(coords.len(), 1);
        assert_eq!(coords[0].len(), 3);
        assert!((coords[0][0][2] - 0.2215 * BOHR_TO_ANGSTROM).abs() < 1e-12);
        assert!((coords[0][1][1] - 1.4309 * BOHR_TO_ANGSTROM).abs() < 1e-12);

        // SCF & MP2 energies in eV
        let scf = calc.scfenergies.as_ref().unwrap();
        assert_eq!(scf.len(), 1);
        assert!((scf[0] - (-76.408953312 * HARTREE_TO_EV)).abs() < 1e-9);
        let mp = calc.mpenergies.as_ref().unwrap();
        assert!((mp[0][0] - (-76.221 * HARTREE_TO_EV)).abs() < 1e-9);

        // Gradients in Hartree/Bohr
        let grads = calc.grads.as_ref().unwrap();
        assert_eq!(grads.len(), 1);
        assert!((grads[0][0][2] - (-1.2e-4)).abs() < 1e-12);

        // MO energies (eV) and HOMO index
        let mo = calc.moenergies.as_ref().unwrap();
        assert_eq!(mo.len(), 1);
        assert_eq!(mo[0].len(), 7);
        assert_eq!(calc.homos.as_deref(), Some(&[4][..]));
        assert!((calc.homo_lumo_gap_ev().unwrap() - (0.12 - (-0.49)) * HARTREE_TO_EV).abs() < 1e-9);

        // Charges
        assert!((calc.atomcharges["mulliken"][0] - (-0.72)).abs() < 1e-12);
        assert!((calc.atomcharges["esp"][0] - (-0.81)).abs() < 1e-12);
        assert!((calc.atomcharges["npa"][0] - (-0.90)).abs() < 1e-12);

        // Dipole converted a.u. -> Debye
        let dip = calc.dipole.unwrap();
        assert!((dip[2] - (-0.75 * AU_TO_DEBYE)).abs() < 1e-12);

        // Polarizability reconstructed from lower triangle [xx, xy, yy, xz, yz, zz]
        let pol = calc.polarizability.unwrap();
        assert!((pol[0][0] - 5.10).abs() < 1e-12);
        assert!((pol[0][1] - 0.15).abs() < 1e-12);
        assert!((pol[1][0] - 0.15).abs() < 1e-12);
        assert!((pol[1][1] - 6.20).abs() < 1e-12);
        assert!((pol[0][2] - (-0.02)).abs() < 1e-12);
        assert!((pol[2][0] - (-0.02)).abs() < 1e-12);
        assert!((pol[1][2] - 0.03).abs() < 1e-12);
        assert!((pol[2][1] - 0.03).abs() < 1e-12);
        assert!((pol[2][2] - 7.30).abs() < 1e-12);

        // Vibrations: frequencies, IR, Raman, and normal mode displacements
        assert_eq!(
            calc.vibfreqs.as_deref(),
            Some(&[1615.2, 3755.8, 3862.4][..])
        );
        assert_eq!(calc.vibirs.as_deref(), Some(&[72.5, 11.2, 44.8][..]));
        assert_eq!(calc.vibramans.as_deref(), Some(&[1.25, 88.4, 23.1][..]));
        let disps = calc.vibdisps.as_ref().unwrap();
        assert_eq!(disps.len(), 3);
        assert_eq!(disps[0].len(), 3);
        assert!((disps[0][1][1] - 0.43).abs() < 1e-12);
        assert!((disps[2][2][2] - (-0.43)).abs() < 1e-12);
    }

    #[test]
    fn parses_fchk_unrestricted_multi_step_opt() {
        let fchk = "\
OH radical opt
FOpt      UM062X                        def2-TZVP                     
Number of atoms                            I                2
Charge                                     I                0
Multiplicity                               I                2
Number of electrons                        I                9
Number of alpha electrons                  I                5
Number of beta electrons                   I                4
Number of basis functions                  I               20
Number of independant functions            I               20
SCF Energy                                 R     -7.573450000000000E+01
Total Energy                               R     -7.573450000000000E+01
S**2                                       R      7.532000000000000E-01
S**2 after annihilation                    R      7.500100000000000E-01
Job Status                                 I                1
Atomic numbers                             I   N=           2
           8           1
Current cartesian coordinates              R   N=           6
  0.00000000E+00  0.00000000E+00  0.00000000E+00  0.00000000E+00  0.00000000E+00
  1.83500000E+00
Alpha Orbital Energies                     R   N=           6
 -2.06000000E+01 -1.25000000E+00 -6.10000000E-01 -5.50000000E-01 -4.80000000E-01
  1.50000000E-01
Beta Orbital Energies                      R   N=           6
 -2.05800000E+01 -1.20000000E+00 -5.90000000E-01 -5.10000000E-01  8.00000000E-02
  1.90000000E-01
Optimization Num results per geometry      I                2
Optimization Num geometry variables        I                6
Opt point       1 Results for each geome   R   N=           4
 -7.57200000E+01  6.50000000E-01 -7.57345000E+01  6.40000000E-01
Opt point       1 Geometries               R   N=          12
  0.00000000E+00  0.00000000E+00  0.00000000E+00  0.00000000E+00  0.00000000E+00
  1.90000000E+00  0.00000000E+00  0.00000000E+00  0.00000000E+00  0.00000000E+00
  0.00000000E+00  1.83500000E+00
Opt point       1 Gradient at each geome   R   N=          12
  0.00000000E+00  0.00000000E+00 -2.50000000E-02  0.00000000E+00  0.00000000E+00
  2.50000000E-02  0.00000000E+00  0.00000000E+00 -1.00000000E-05  0.00000000E+00
  0.00000000E+00  1.00000000E-05
";
        let calc = FchkParser.parse_bytes(fchk.as_bytes()).unwrap();
        assert!(calc.success);
        assert_eq!(calc.optdone, Some(true));
        assert_eq!(calc.functional.as_deref(), Some("M062X"));
        assert_eq!(calc.basis_set.as_deref(), Some("def2-TZVP"));
        assert_eq!(calc.nmo, Some(20));
        assert_eq!(calc.mult, Some(2));
        assert!((calc.s2.unwrap() - 0.7532).abs() < 1e-12);
        assert!((calc.s2_after.unwrap() - 0.75001).abs() < 1e-12);

        // Two spin channels and two HOMO indices
        let mo = calc.moenergies.as_ref().unwrap();
        assert_eq!(mo.len(), 2);
        assert_eq!(calc.homos.as_deref(), Some(&[4, 3][..]));

        // Two optimization steps
        let coords = calc.atomcoords.as_ref().unwrap();
        assert_eq!(coords.len(), 2);
        assert!((coords[0][1][2] - 1.900 * BOHR_TO_ANGSTROM).abs() < 1e-12);
        assert!((coords[1][1][2] - 1.835 * BOHR_TO_ANGSTROM).abs() < 1e-12);

        let scf = calc.scfenergies.as_ref().unwrap();
        assert_eq!(scf.len(), 2);
        assert!((scf[0] - (-75.72 * HARTREE_TO_EV)).abs() < 1e-9);
        assert!((scf[1] - (-75.7345 * HARTREE_TO_EV)).abs() < 1e-9);

        let grads = calc.grads.as_ref().unwrap();
        assert_eq!(grads.len(), 2);
        assert!((grads[0][1][2] - 0.025).abs() < 1e-12);
        assert!((grads[1][1][2] - 1.0e-5).abs() < 1e-12);
    }

    #[test]
    fn handles_unconverged_fchk_without_energy() {
        let fchk = "\
Unconverged QChem
SP        R                             STO-3G              
Number of atoms                            I                2
Charge                                     I                0
Multiplicity                               I                1
Number of electrons                        I                2
Number of alpha electrons                  I                1
Number of beta electrons                   I                1
Atomic numbers                             I   N=           2
           1           1
Current cartesian coordinates              R   N=           6
  0.00000000E+00  0.00000000E+00  0.00000000E+00  0.00000000E+00  0.00000000E+00
  1.40000000E+00
Cartesian Forces                           R   N=           6
  0.00000000E+00  0.00000000E+00 -1.00000000E-02  0.00000000E+00  0.00000000E+00
  1.00000000E-02
";
        let calc = FchkParser.parse_bytes(fchk.as_bytes()).unwrap();
        assert!(!calc.success);
        assert_eq!(calc.functional, None);
        assert_eq!(calc.basis_set.as_deref(), Some("STO-3G"));
        assert_eq!(calc.natom, Some(2));
        // Q-Chem Cartesian Forces negated to +dE/dR gradient so forces_ev_ang recovers positive force
        let grads = calc.grads.as_ref().unwrap();
        assert!((grads[0][1][2] - (-0.01)).abs() < 1e-12);
        let forces = calc.forces_ev_ang().unwrap();
        assert!(forces[0][1][2] > 0.0);
    }

    #[test]
    fn parses_14_block_vib_e2_and_streaming_reader_matches_bytes() {
        // Linear CO2 (3 atoms -> 4 modes), 14-block Gaussian Vib-E2 with all-zero Raman block.
        let mut vib_e2 = vec![0.0f64; 14 * 4];
        // Block 0: frequencies (cm^-1)
        vib_e2[0..4].copy_from_slice(&[667.4, 667.4, 1333.0, 2349.2]);
        // Block 1: reduced masses
        vib_e2[4..8].copy_from_slice(&[12.8, 12.8, 16.0, 12.8]);
        // Block 2: force constants
        vib_e2[8..12].copy_from_slice(&[0.57, 0.57, 16.7, 41.6]);
        // Block 3: IR intensities (km/mol)
        vib_e2[12..16].copy_from_slice(&[30.1, 30.1, 0.0, 620.5]);

        let mut fchk = String::from(
            "CO2 linear freq\n\
             Freq      RB3LYP                                                      6-31G(d)            \n\
             Number of atoms                            I                3\n\
             Charge                                     I                0\n\
             Multiplicity                               I                1\n\
             Number of alpha electrons                  I               11\n\
             Number of beta electrons                   I               11\n\
             SCF Energy                                 R     -1.885800000000000E+02\n\
             Atomic numbers                             I   N=           3\n\
                        6           8           8\n\
             Current cartesian coordinates              R   N=           9\n\
               0.00000000E+00  0.00000000E+00  0.00000000E+00  0.00000000E+00  0.00000000E+00\n\
               2.20000000E+00  0.00000000E+00  0.00000000E+00 -2.20000000E+00\n\
             Vib-E2                                     R   N=          56\n",
        );
        for chunk in vib_e2.chunks(5) {
            for v in chunk {
                fchk.push_str(&format!("{v:16.8E}"));
            }
            fchk.push('\n');
        }

        let from_bytes = FchkParser.parse_bytes(fchk.as_bytes()).unwrap();
        let from_reader = FchkParser
            .parse(std::io::Cursor::new(fchk.as_bytes()))
            .unwrap();
        assert_eq!(from_bytes, from_reader);
        assert!(from_bytes.success);
        assert_eq!(
            from_bytes.vibfreqs.as_deref(),
            Some(&[667.4, 667.4, 1333.0, 2349.2][..])
        );
        assert_eq!(
            from_bytes.vibirs.as_deref(),
            Some(&[30.1, 30.1, 0.0, 620.5][..])
        );
        // All-zero Raman block in 14-block non-Raman freq is omitted.
        assert_eq!(from_bytes.vibramans, None);
    }
}

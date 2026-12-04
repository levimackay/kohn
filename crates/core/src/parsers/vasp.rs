//! Whole-buffer SIMD parser for VASP (`OUTCAR` and `vasprun.xml`) periodic calculations.
//!
//! Automatically dispatches XML (`<modeling>`) inputs to a zero-dependency byte/tag scanner
//! and text `OUTCAR` inputs to a single precompiled `AhoCorasick` SIMD automaton.

use std::io::BufRead;
use std::sync::OnceLock;

use aho_corasick::{AhoCorasick, MatchKind};

use crate::constants::EV_ANG_TO_HA_BOHR;
use crate::elements::symbol_to_atomic_number;
use crate::model::{CalcData, Package, Result};
use crate::parsers::LogParser;
use crate::scan::{
    contains_bytes, enclosing_line, find_bytes, parse_fortran_f64, parse_i32, parse_merged_floats,
    parse_usize, split_ws, trim_ascii, ByteCursor,
};

pub struct VaspParser;

impl LogParser for VaspParser {
    fn package(&self) -> Package {
        Package::Vasp
    }

    fn parse<R: BufRead>(&self, mut reader: R) -> Result<CalcData> {
        let mut buf = Vec::new();
        reader.read_to_end(&mut buf)?;
        self.parse_bytes(&buf)
    }

    fn parse_bytes(&self, bytes: &[u8]) -> Result<CalcData> {
        let head = &bytes[..bytes.len().min(16 * 1024)];
        if contains_bytes(head, b"<modeling>") || contains_bytes(head, b"<modeling ") {
            parse_vasprun_xml(bytes)
        } else {
            parse_outcar(bytes)
        }
    }
}

// ---------------------------------------------------------------------------
// VASP OUTCAR parser (whole-buffer SIMD Aho-Corasick)
// ---------------------------------------------------------------------------

const PAT_VASP6: usize = 0;
const PAT_VASP5: usize = 1;
const PAT_VASP4: usize = 2;
const PAT_POTCAR: usize = 3;
const PAT_VRHFIN: usize = 4;
const PAT_TITEL: usize = 5;
const PAT_LEXCH: usize = 6;
const PAT_METAGGA: usize = 7;
const PAT_GGA: usize = 8;
const PAT_LHFCALC: usize = 9;
const PAT_HFSCREEN: usize = 10;
const PAT_IONS_PER_TYPE: usize = 11;
const PAT_NIONS: usize = 12;
const PAT_DIRECT_LATTICE: usize = 13;
const PAT_TOTAL_FORCE: usize = 14;
const PAT_TOTEN_IONIC: usize = 15;
const PAT_SIGMA0: usize = 16;
const PAT_STRESS_KB: usize = 17;
const PAT_EFERMI: usize = 18;
const PAT_NUM_ELEC: usize = 19;
const PAT_BAND_HEADER: usize = 20;
const PAT_OPT_DONE: usize = 21;
const PAT_TIMING: usize = 22;
const PAT_VOLUNTARY_CTX: usize = 23;
const PAT_ELAPSED_TIME: usize = 24;

static OUTCAR_AC: OnceLock<AhoCorasick> = OnceLock::new();

fn outcar_matcher() -> &'static AhoCorasick {
    OUTCAR_AC.get_or_init(|| {
        AhoCorasick::builder()
            .match_kind(MatchKind::LeftmostLongest)
            .build([
                "vasp.6.",                                    // 0
                "vasp.5.",                                    // 1
                "vasp.4.",                                    // 2
                "POTCAR:",                                    // 3
                "VRHFIN",                                     // 4
                "TITEL",                                      // 5
                "LEXCH",                                      // 6
                "METAGGA",                                    // 7
                "GGA",                                        // 8
                "LHFCALC",                                    // 9
                "HFSCREEN",                                   // 10
                "ions per type",                              // 11
                "NIONS",                                      // 12
                "direct lattice vectors",                     // 13
                "TOTAL-FORCE (eV/Angst)",                     // 14
                "free  energy   TOTEN",                       // 15
                "energy(sigma->0)",                           // 16
                "in kB",                                      // 17
                "E-fermi :",                                  // 18
                "number of electron",                         // 19
                "band No.",                                   // 20
                "reached required accuracy",                  // 21
                "General timing and accounting informations", // 22
                "Voluntary context switches:",                // 23
                "Elapsed time (sec):",                        // 24
            ])
            .expect("static VASP OUTCAR AhoCorasick patterns must compile")
    })
}

fn parse_outcar(bytes: &[u8]) -> Result<CalcData> {
    let mut calc = CalcData::new(Package::Vasp);
    if bytes.is_empty() {
        return Ok(calc);
    }

    let ac = outcar_matcher();

    let mut potcar_xc: Option<String> = None;
    let mut lexch: Option<String> = None;
    let mut gga_tag: Option<String> = None;
    let mut metagga_tag: Option<String> = None;
    let mut lhfcalc = false;
    let mut hfscreen: Option<f64> = None;

    let mut vrhfin_species: Vec<i32> = Vec::new();
    let mut titel_species: Vec<i32> = Vec::new();
    let mut potcar_species: Vec<i32> = Vec::new();
    let mut ions_per_type: Vec<usize> = Vec::new();
    let mut nions: Option<usize> = None;

    let mut current_cell: Option<[[f64; 3]; 3]> = None;
    let mut step_cells: Vec<[[f64; 3]; 3]> = Vec::new();
    let mut atomcoords: Vec<Vec<[f64; 3]>> = Vec::new();
    let mut grads: Vec<Vec<[f64; 3]>> = Vec::new();
    let mut scfenergies: Vec<f64> = Vec::new();
    let mut stress: Vec<[f64; 6]> = Vec::new();

    let mut last_toten_pos: Option<usize> = None;
    let mut band_entries: Vec<(f64, f64)> = Vec::new();
    let mut pending_band_reset = false;

    let mut cursor = 0usize;
    while cursor < bytes.len() {
        let Some(m) = ac.find(&bytes[cursor..]) else {
            break;
        };
        let abs_pos = cursor + m.start();
        let (line, next_line) = enclosing_line(bytes, abs_pos);
        let mut bc = ByteCursor::from_offset(bytes, next_line);

        match m.pattern().as_usize() {
            PAT_VASP6 | PAT_VASP5 | PAT_VASP4 => {
                if calc.package_version.is_none() {
                    if let Some(tok) = split_ws(&bytes[abs_pos..next_line]).next() {
                        calc.package_version = Some(String::from_utf8_lossy(tok).into_owned());
                    }
                }
            }

            PAT_POTCAR => {
                if let Some(pos) = find_bytes(line, b"POTCAR:") {
                    let mut toks = split_ws(&line[pos + 7..]);
                    if let Some(xc_tok) = toks.next() {
                        if potcar_xc.is_none() {
                            if let Some(xc) = map_potcar_xc(xc_tok) {
                                potcar_xc = Some(xc);
                            }
                        }
                        if let Some(sym_tok) = toks.next() {
                            let sym = String::from_utf8_lossy(sym_tok);
                            if let Some(z) = symbol_to_atomic_number(&sym) {
                                potcar_species.push(z);
                            }
                        }
                    }
                }
            }

            PAT_VRHFIN => {
                if let Some(val) = value_after_key_eq(line, b"VRHFIN") {
                    let sym_bytes = match val.iter().position(|&b| b == b':') {
                        Some(colon) => &val[..colon],
                        None => split_ws(val).next().unwrap_or(b""),
                    };
                    let sym = String::from_utf8_lossy(trim_ascii(sym_bytes));
                    if let Some(z) = symbol_to_atomic_number(&sym) {
                        vrhfin_species.push(z);
                    }
                }
            }

            PAT_TITEL => {
                if let Some(val) = value_after_key_eq(line, b"TITEL") {
                    let mut toks = split_ws(val);
                    if let Some(xc_tok) = toks.next() {
                        if potcar_xc.is_none() {
                            if let Some(xc) = map_potcar_xc(xc_tok) {
                                potcar_xc = Some(xc);
                            }
                        }
                        if let Some(sym_tok) = toks.next() {
                            let sym = String::from_utf8_lossy(sym_tok);
                            if let Some(z) = symbol_to_atomic_number(&sym) {
                                titel_species.push(z);
                            }
                        }
                    }
                }
            }

            PAT_LEXCH => {
                if lexch.is_none() {
                    if let Some(val) = value_after_key_eq(line, b"LEXCH") {
                        if let Some(tok) = split_ws(val).next() {
                            lexch = Some(String::from_utf8_lossy(tok).into_owned());
                        }
                    }
                }
            }

            PAT_METAGGA => {
                if let Some(val) = value_after_key_eq(line, b"METAGGA") {
                    if let Some(tok) = split_ws(val).next() {
                        let s = String::from_utf8_lossy(tok);
                        if !is_unset_tag(&s) {
                            metagga_tag = Some(s.into_owned());
                        }
                    }
                }
            }

            PAT_GGA => {
                if let Some(val) = value_after_key_eq(line, b"GGA") {
                    if let Some(tok) = split_ws(val).next() {
                        let s = String::from_utf8_lossy(tok);
                        if !is_unset_tag(&s) {
                            gga_tag = Some(s.into_owned());
                        }
                    }
                }
            }

            PAT_LHFCALC => {
                if let Some(val) = value_after_key_eq(line, b"LHFCALC") {
                    if let Some(tok) = split_ws(val).next() {
                        if is_vasp_true(tok) {
                            lhfcalc = true;
                        }
                    }
                }
            }

            PAT_HFSCREEN => {
                if let Some(val) = value_after_key_eq(line, b"HFSCREEN") {
                    if let Some(tok) = split_ws(val).next() {
                        if let Some(v) = parse_fortran_f64(tok) {
                            hfscreen = Some(v);
                        }
                    }
                }
            }

            PAT_IONS_PER_TYPE => {
                if ions_per_type.is_empty() {
                    if let Some(val) = value_after_key_eq(line, b"ions per type") {
                        for tok in split_ws(val) {
                            if let Some(cnt) = parse_usize(tok) {
                                ions_per_type.push(cnt);
                            }
                        }
                    }
                }
            }

            PAT_NIONS => {
                if nions.is_none() {
                    if let Some(val) = value_after_key_eq(line, b"NIONS") {
                        if let Some(tok) = split_ws(val).next() {
                            if let Some(n) = parse_usize(tok) {
                                nions = Some(n);
                            }
                        }
                    }
                }
            }

            PAT_DIRECT_LATTICE => {
                if let Some(mat) = read_outcar_lattice(&mut bc) {
                    current_cell = Some(mat);
                }
            }

            PAT_TOTAL_FORCE => {
                if contains_bytes(line, b"POSITION") {
                    let (frame_coords, frame_grads) = read_outcar_positions_forces(&mut bc);
                    if !frame_coords.is_empty() {
                        atomcoords.push(frame_coords);
                        grads.push(frame_grads);
                        if let Some(c) = current_cell {
                            step_cells.push(c);
                        }
                    }
                }
            }

            PAT_TOTEN_IONIC => {
                if let Some(eq_pos) = line.iter().position(|&b| b == b'=') {
                    if let Some(tok) = split_ws(&line[eq_pos + 1..]).next() {
                        if let Some(ev) = parse_fortran_f64(tok) {
                            scfenergies.push(ev);
                            last_toten_pos = Some(abs_pos);
                        }
                    }
                }
            }

            PAT_SIGMA0 => {
                if let Some(pos) = find_bytes(line, b"energy(sigma->0)") {
                    if let Some(eq_rel) = line[pos..].iter().position(|&b| b == b'=') {
                        if let Some(tok) = split_ws(&line[pos + eq_rel + 1..]).next() {
                            if let Some(ev) = parse_fortran_f64(tok) {
                                // Replace the TOTEN value from the immediately preceding block.
                                if let Some(prev_pos) = last_toten_pos {
                                    if abs_pos.saturating_sub(prev_pos) < 512 {
                                        if let Some(last) = scfenergies.last_mut() {
                                            *last = ev;
                                        }
                                        last_toten_pos = None;
                                    } else {
                                        scfenergies.push(ev);
                                        last_toten_pos = None;
                                    }
                                } else {
                                    scfenergies.push(ev);
                                }
                            }
                        }
                    }
                }
            }

            PAT_STRESS_KB => {
                let trimmed = trim_ascii(line);
                if let Some(after) = trimmed.strip_prefix(b"in kB") {
                    if let Some(st) = parse_six_floats(after) {
                        // OUTCAR prints XX YY ZZ XY YZ ZX; ZX == XZ for symmetric stress tensor.
                        stress.push(st);
                    }
                }
            }

            PAT_EFERMI => {
                if let Some(pos) = find_bytes(line, b"E-fermi :") {
                    if let Some(tok) = split_ws(&line[pos + 9..]).next() {
                        if let Some(ef) = parse_fortran_f64(tok) {
                            calc.fermi_energy_ev = Some(ef);
                            pending_band_reset = true;
                        }
                    }
                }
            }

            PAT_NUM_ELEC => {
                if let Some(pos) = find_bytes(line, b"magnetization") {
                    let mags: Vec<f64> = split_ws(&line[pos + 13..])
                        .filter_map(parse_fortran_f64)
                        .collect();
                    if let Some(&last_mag) = mags.last() {
                        calc.total_magnetization = Some(last_mag);
                    }
                }
            }

            PAT_BAND_HEADER => {
                if contains_bytes(line, b"occupation") {
                    if pending_band_reset {
                        band_entries.clear();
                        pending_band_reset = false;
                    }
                    read_outcar_band_block(&mut bc, &mut band_entries);
                }
            }

            PAT_OPT_DONE => {
                if contains_bytes(line, b"stopping structural energy minimisation")
                    || contains_bytes(line, b"stopping structural energy minimization")
                {
                    calc.optdone = Some(true);
                }
            }

            PAT_TIMING | PAT_VOLUNTARY_CTX => {
                calc.success = true;
            }

            PAT_ELAPSED_TIME => {
                calc.success = true;
                if let Some(pos) = find_bytes(line, b"Elapsed time (sec):") {
                    if let Some(tok) = split_ws(&line[pos + 19..]).next() {
                        if let Some(secs) = parse_fortran_f64(tok) {
                            calc.wall_time_s = Some(secs);
                        }
                    }
                }
            }

            _ => {}
        }

        cursor = bc.pos().max(next_line);
    }

    // Resolve functional hierarchy.
    calc.functional = resolve_vasp_functional(
        lhfcalc,
        hfscreen,
        metagga_tag.as_deref(),
        gga_tag.as_deref(),
        lexch.as_deref(),
        potcar_xc.as_deref(),
    );

    // Resolve atomic numbers from species list + ions per type.
    let atomnos = expand_outcar_species(
        &vrhfin_species,
        &titel_species,
        &potcar_species,
        &ions_per_type,
        nions,
    );
    if !atomnos.is_empty() {
        calc.natom = Some(nions.unwrap_or(atomnos.len()));
        calc.atomnos = Some(atomnos);
    } else if let Some(n) = nions {
        calc.natom = Some(n);
    } else if let Some(first) = atomcoords.first() {
        calc.natom = Some(first.len());
    }

    if !atomcoords.is_empty() {
        calc.atomcoords = Some(atomcoords);
    }
    if !grads.is_empty() {
        calc.grads = Some(grads);
    }
    if !scfenergies.is_empty() {
        calc.scfenergies = Some(scfenergies);
    }
    if !step_cells.is_empty() {
        calc.cell = step_cells.last().copied();
        calc.cells = Some(step_cells);
    } else if let Some(c) = current_cell {
        calc.cell = Some(c);
    }
    if !stress.is_empty() {
        calc.stress = Some(stress);
    }

    if !band_entries.is_empty() {
        calc.band_gap_ev = compute_band_gap_ev(&band_entries);
    }

    Ok(calc)
}

/// Match `key` as a standalone word followed by optional whitespace and `=`,
/// returning the slice immediately after `=`.
fn value_after_key_eq<'a>(line: &'a [u8], key: &[u8]) -> Option<&'a [u8]> {
    let mut offset = 0usize;
    while offset < line.len() {
        let rel = find_bytes(&line[offset..], key)?;
        let pos = offset + rel;
        let boundary_ok = pos == 0 || line[pos - 1].is_ascii_whitespace();
        let after = &line[pos + key.len()..];
        if boundary_ok {
            let trimmed_after = trim_ascii(after);
            if let Some(rhs) = trimmed_after.strip_prefix(b"=") {
                return Some(rhs);
            }
        }
        offset = pos + key.len();
    }
    None
}

fn read_outcar_lattice(bc: &mut ByteCursor<'_>) -> Option<[[f64; 3]; 3]> {
    let mut mat = [[0.0f64; 3]; 3];
    for row in &mut mat {
        let line = bc.next_line()?;
        let mut vals = [0.0f64; 3];
        let mut count = 0usize;
        for tok in split_ws(line) {
            if let Some(v) = parse_fortran_f64(tok) {
                vals[count] = v;
                count += 1;
                if count == 3 {
                    break;
                }
            }
        }
        if count < 3 {
            let mut merged = Vec::with_capacity(6);
            parse_merged_floats(line, &mut merged);
            if merged.len() < 3 {
                return None;
            }
            vals = [merged[0], merged[1], merged[2]];
        }
        *row = vals;
    }
    Some(mat)
}

fn read_outcar_positions_forces(bc: &mut ByteCursor<'_>) -> (Vec<[f64; 3]>, Vec<[f64; 3]>) {
    let mut coords = Vec::new();
    let mut grads = Vec::new();

    // Skip dashed separator line.
    if let Some(sep) = bc.peek_line() {
        let t = trim_ascii(sep);
        if t.starts_with(b"---") {
            bc.next_line();
        }
    }

    while let Some(line) = bc.next_line() {
        let trimmed = trim_ascii(line);
        if trimmed.is_empty()
            || trimmed.starts_with(b"---")
            || contains_bytes(trimmed, b"total drift")
        {
            break;
        }
        let Some(vals) = parse_six_floats(trimmed) else {
            break;
        };
        coords.push([vals[0], vals[1], vals[2]]);
        grads.push([
            vals[3] * EV_ANG_TO_HA_BOHR,
            vals[4] * EV_ANG_TO_HA_BOHR,
            vals[5] * EV_ANG_TO_HA_BOHR,
        ]);
    }

    (coords, grads)
}

fn read_outcar_band_block(bc: &mut ByteCursor<'_>, out: &mut Vec<(f64, f64)>) {
    while let Some(line) = bc.peek_line() {
        let trimmed = trim_ascii(line);
        if trimmed.is_empty() {
            bc.next_line();
            break;
        }
        let mut toks = split_ws(trimmed);
        let (Some(idx_tok), Some(e_tok), Some(occ_tok)) = (toks.next(), toks.next(), toks.next())
        else {
            break;
        };
        if parse_i32(idx_tok).is_none() {
            break;
        }
        let (Some(energy), Some(occ)) = (parse_fortran_f64(e_tok), parse_fortran_f64(occ_tok))
        else {
            break;
        };
        bc.next_line();
        out.push((energy, occ));
    }
}

fn parse_six_floats(slice: &[u8]) -> Option<[f64; 6]> {
    let mut out = [0.0f64; 6];
    let mut n = 0usize;
    for tok in split_ws(slice) {
        if let Some(v) = parse_fortran_f64(tok) {
            out[n] = v;
            n += 1;
            if n == 6 {
                return Some(out);
            }
        }
    }
    let mut merged = Vec::with_capacity(6);
    parse_merged_floats(slice, &mut merged);
    if merged.len() >= 6 && merged[..6].iter().all(|v| v.is_finite()) {
        return Some([
            merged[0], merged[1], merged[2], merged[3], merged[4], merged[5],
        ]);
    }
    None
}

fn expand_outcar_species(
    vrhfin: &[i32],
    titel: &[i32],
    potcar: &[i32],
    ions_per_type: &[usize],
    nions: Option<usize>,
) -> Vec<i32> {
    let ntypes = ions_per_type.len();
    let chosen: &[i32] = if ntypes > 0 {
        if vrhfin.len() == ntypes {
            vrhfin
        } else if titel.len() == ntypes {
            titel
        } else if potcar.len() == ntypes {
            potcar
        } else if potcar.len() == 2 * ntypes {
            // OUTCAR prints POTCAR summary list once, then repeats once per detailed block.
            &potcar[..ntypes]
        } else if !vrhfin.is_empty() {
            vrhfin
        } else if !titel.is_empty() {
            titel
        } else {
            potcar
        }
    } else if !vrhfin.is_empty() {
        vrhfin
    } else if !titel.is_empty() {
        titel
    } else {
        potcar
    };

    if chosen.is_empty() {
        return Vec::new();
    }

    if !ions_per_type.is_empty() {
        let total: usize = ions_per_type.iter().sum();
        let mut atomnos = Vec::with_capacity(total);
        for (&z, &cnt) in chosen.iter().zip(ions_per_type.iter()) {
            for _ in 0..cnt {
                atomnos.push(z);
            }
        }
        return atomnos;
    }

    if chosen.len() == 1 {
        if let Some(n) = nions {
            return vec![chosen[0]; n];
        }
    }
    Vec::new()
}

// ---------------------------------------------------------------------------
// VASP vasprun.xml parser (zero-dependency byte/tag scanner)
// ---------------------------------------------------------------------------

fn parse_vasprun_xml(bytes: &[u8]) -> Result<CalcData> {
    let mut calc = CalcData::new(Package::Vasp);
    if bytes.is_empty() {
        return Ok(calc);
    }

    let mut gga_tag: Option<String> = None;
    let mut metagga_tag: Option<String> = None;
    let mut lhfcalc = false;
    let mut hfscreen: Option<f64> = None;
    let mut potcar_xc: Option<String> = None;

    // 1. <generator> -> package_version
    if let Some((gen_block, _)) = find_tag_block(bytes, b"<generator", b"</generator>") {
        if let Some((ver_bytes, _)) = find_named_tag_block(gen_block, b"i", b"version", b"</i>") {
            let ver = String::from_utf8_lossy(trim_ascii(ver_bytes)).into_owned();
            if !ver.is_empty() {
                calc.package_version = Some(ver);
            }
        }
    }

    // 2. <incar> (and <parameters> fallback) -> functional parameters
    if let Some((incar, _)) = find_tag_block(bytes, b"<incar", b"</incar>") {
        extract_xml_xc_params(
            incar,
            &mut gga_tag,
            &mut metagga_tag,
            &mut lhfcalc,
            &mut hfscreen,
        );
    }
    if let Some((params, _)) = find_tag_block(bytes, b"<parameters", b"</parameters>") {
        extract_xml_xc_params(
            params,
            &mut gga_tag,
            &mut metagga_tag,
            &mut lhfcalc,
            &mut hfscreen,
        );
    }

    // 3. <atominfo> -> atomnos, natom, and fallback POTCAR XC tag
    if let Some((atominfo, _)) = find_tag_block(bytes, b"<atominfo", b"</atominfo>") {
        let mut atomnos = Vec::new();
        if let Some((atoms_arr, _)) =
            find_named_tag_block(atominfo, b"array", b"atoms", b"</array>")
        {
            let mut rc_off = 0usize;
            while rc_off < atoms_arr.len() {
                let Some((rc_inner, next_rc)) =
                    find_tag_block(&atoms_arr[rc_off..], b"<rc", b"</rc>")
                else {
                    break;
                };
                if let Some((c_inner, _)) = find_tag_block(rc_inner, b"<c", b"</c>") {
                    let sym = String::from_utf8_lossy(trim_ascii(c_inner));
                    if let Some(z) = symbol_to_atomic_number(&sym) {
                        atomnos.push(z);
                    }
                }
                rc_off += next_rc;
            }
        }
        if !atomnos.is_empty() {
            calc.natom = Some(atomnos.len());
            calc.atomnos = Some(atomnos);
        } else if let Some((n_bytes, _)) = find_tag_block(atominfo, b"<atoms", b"</atoms>") {
            calc.natom = parse_usize(n_bytes);
        }

        if potcar_xc.is_none() {
            if let Some((types_arr, _)) =
                find_named_tag_block(atominfo, b"array", b"atomtypes", b"</array>")
            {
                if let Some(pos) = find_bytes(types_arr, b"PAW") {
                    let tail = &types_arr[pos..];
                    let end = tail
                        .iter()
                        .position(|&b| b.is_ascii_whitespace() || b == b'<')
                        .unwrap_or(tail.len());
                    potcar_xc = map_potcar_xc(&tail[..end]);
                }
            }
        }
    }

    // 4. Iterate over all <calculation>...</calculation> blocks
    let mut step_cells: Vec<[[f64; 3]; 3]> = Vec::new();
    let mut last_basis: Option<[[f64; 3]; 3]> = None;
    let mut atomcoords: Vec<Vec<[f64; 3]>> = Vec::new();
    let mut grads: Vec<Vec<[f64; 3]>> = Vec::new();
    let mut stress: Vec<[f64; 6]> = Vec::new();
    let mut scfenergies: Vec<f64> = Vec::new();
    let mut last_calc_block: Option<&[u8]> = None;
    let mut calc_count = 0usize;

    let mut off = 0usize;
    while off < bytes.len() {
        let Some((calc_block, next_off)) =
            find_tag_block(&bytes[off..], b"<calculation", b"</calculation>")
        else {
            break;
        };
        off += next_off;
        calc_count += 1;
        last_calc_block = Some(calc_block);

        // <structure>: lattice basis (A) and fractional positions -> Cartesian (A)
        let mut step_basis: Option<[[f64; 3]; 3]> = None;
        if let Some((struct_block, _)) = find_tag_block(calc_block, b"<structure", b"</structure>")
        {
            if let Some((crystal_block, _)) =
                find_tag_block(struct_block, b"<crystal", b"</crystal>")
            {
                if let Some((basis_block, _)) =
                    find_named_tag_block(crystal_block, b"varray", b"basis", b"</varray>")
                {
                    let rows = parse_varray_triples(basis_block);
                    if rows.len() >= 3 {
                        let mat = [rows[0], rows[1], rows[2]];
                        step_basis = Some(mat);
                        last_basis = Some(mat);
                        step_cells.push(mat);
                    }
                }
            }
            if let Some((pos_block, _)) =
                find_named_tag_block(struct_block, b"varray", b"positions", b"</varray>")
            {
                let fracs = parse_varray_triples(pos_block);
                if !fracs.is_empty() {
                    let effective_basis = step_basis.or(last_basis);
                    let cart: Vec<[f64; 3]> = if let Some(b) = effective_basis {
                        fracs
                            .into_iter()
                            .map(|[u, v, w]| {
                                [
                                    u * b[0][0] + v * b[1][0] + w * b[2][0],
                                    u * b[0][1] + v * b[1][1] + w * b[2][1],
                                    u * b[0][2] + v * b[1][2] + w * b[2][2],
                                ]
                            })
                            .collect()
                    } else {
                        fracs
                    };
                    atomcoords.push(cart);
                }
            }
        }

        // <varray name="forces"> in eV/A -> Hartree/Bohr
        if let Some((forces_block, _)) =
            find_named_tag_block(calc_block, b"varray", b"forces", b"</varray>")
        {
            let f_rows = parse_varray_triples(forces_block);
            if !f_rows.is_empty() {
                grads.push(
                    f_rows
                        .into_iter()
                        .map(|[fx, fy, fz]| {
                            [
                                fx * EV_ANG_TO_HA_BOHR,
                                fy * EV_ANG_TO_HA_BOHR,
                                fz * EV_ANG_TO_HA_BOHR,
                            ]
                        })
                        .collect(),
                );
            }
        }

        // <varray name="stress"> 3x3 kBar matrix -> Voigt [xx, yy, zz, xy, yz, xz]
        if let Some((stress_block, _)) =
            find_named_tag_block(calc_block, b"varray", b"stress", b"</varray>")
        {
            let s = parse_varray_triples(stress_block);
            if s.len() >= 3 {
                stress.push([
                    s[0][0],
                    s[1][1],
                    s[2][2],
                    0.5 * (s[0][1] + s[1][0]),
                    0.5 * (s[1][2] + s[2][1]),
                    0.5 * (s[0][2] + s[2][0]),
                ]);
            }
        }

        // Ionic-step <energy> (skip any inner <scstep>...</scstep> electronic energies).
        let after_scsteps = find_last_end(calc_block, b"</scstep>").unwrap_or(0);
        if let Some((energy_block, _)) =
            find_tag_block(&calc_block[after_scsteps..], b"<energy", b"</energy>")
        {
            let e_0 = find_named_tag_block(energy_block, b"i", b"e_0_energy", b"</i>")
                .and_then(|(v, _)| parse_fortran_f64(v));
            let e_fr = find_named_tag_block(energy_block, b"i", b"e_fr_energy", b"</i>")
                .and_then(|(v, _)| parse_fortran_f64(v));
            if let Some(ev) = e_0.or(e_fr) {
                scfenergies.push(ev);
            }
        }

        // <dos><i name="efermi">
        if let Some((dos_block, _)) = find_tag_block(calc_block, b"<dos", b"</dos>") {
            if let Some((ef_bytes, _)) = find_named_tag_block(dos_block, b"i", b"efermi", b"</i>") {
                if let Some(ef) = parse_fortran_f64(ef_bytes) {
                    calc.fermi_energy_ev = Some(ef);
                }
            }
        }
    }

    // Parse <eigenvalues> from the final <calculation> block for band gap if present.
    if let Some(last_block) = last_calc_block {
        if let Some((eig_block, _)) = find_tag_block(last_block, b"<eigenvalues", b"</eigenvalues>")
        {
            let entries = parse_xml_eigenvalue_pairs(eig_block);
            if !entries.is_empty() {
                calc.band_gap_ev = compute_band_gap_ev(&entries);
            }
        }
    }

    calc.functional = resolve_vasp_functional(
        lhfcalc,
        hfscreen,
        metagga_tag.as_deref(),
        gga_tag.as_deref(),
        None,
        potcar_xc.as_deref(),
    );

    if calc.natom.is_none() {
        if let Some(first) = atomcoords.first() {
            calc.natom = Some(first.len());
        }
    }
    if !atomcoords.is_empty() {
        calc.atomcoords = Some(atomcoords);
    }
    if !grads.is_empty() {
        calc.grads = Some(grads);
    }
    if !scfenergies.is_empty() {
        calc.scfenergies = Some(scfenergies);
    }
    if !step_cells.is_empty() {
        calc.cell = step_cells.last().copied();
        calc.cells = Some(step_cells);
    }
    if !stress.is_empty() {
        calc.stress = Some(stress);
    }

    calc.success = contains_bytes(bytes, b"</modeling>") && calc_count > 0;

    Ok(calc)
}

fn extract_xml_xc_params(
    block: &[u8],
    gga_tag: &mut Option<String>,
    metagga_tag: &mut Option<String>,
    lhfcalc: &mut bool,
    hfscreen: &mut Option<f64>,
) {
    if metagga_tag.is_none() {
        if let Some((v, _)) = find_named_tag_block(block, b"i", b"METAGGA", b"</i>") {
            let s = String::from_utf8_lossy(trim_ascii(v));
            if !is_unset_tag(&s) {
                *metagga_tag = Some(s.into_owned());
            }
        }
    }
    if gga_tag.is_none() {
        if let Some((v, _)) = find_named_tag_block(block, b"i", b"GGA", b"</i>") {
            let s = String::from_utf8_lossy(trim_ascii(v));
            if !is_unset_tag(&s) {
                *gga_tag = Some(s.into_owned());
            }
        }
    }
    if !*lhfcalc {
        if let Some((v, _)) = find_named_tag_block(block, b"i", b"LHFCALC", b"</i>") {
            if is_vasp_true(trim_ascii(v)) {
                *lhfcalc = true;
            }
        }
    }
    if hfscreen.is_none() {
        if let Some((v, _)) = find_named_tag_block(block, b"i", b"HFSCREEN", b"</i>") {
            if let Some(val) = parse_fortran_f64(v) {
                *hfscreen = Some(val);
            }
        }
    }
}

/// Find the first `<open_prefix...>...close_tag` block in `haystack`, returning
/// `(inner_content, byte_offset_immediately_after_close_tag)`.
fn find_tag_block<'a>(
    haystack: &'a [u8],
    open_prefix: &[u8],
    close_tag: &[u8],
) -> Option<(&'a [u8], usize)> {
    let mut off = 0usize;
    while off < haystack.len() {
        let rel = find_bytes(&haystack[off..], open_prefix)?;
        let start = off + rel;
        let after_name = start + open_prefix.len();
        if after_name >= haystack.len() {
            return None;
        }
        let next_b = haystack[after_name];
        if next_b != b'>' && !next_b.is_ascii_whitespace() && next_b != b'/' {
            off = after_name;
            continue;
        }
        let gt_rel = memchr::memchr(b'>', &haystack[after_name..])?;
        let gt_pos = after_name + gt_rel;
        if gt_pos > start && haystack[gt_pos - 1] == b'/' {
            // Self-closing tag `<tag .../>`; skip.
            off = gt_pos + 1;
            continue;
        }
        let inner_start = gt_pos + 1;
        let close_rel = find_bytes(&haystack[inner_start..], close_tag)?;
        let inner_end = inner_start + close_rel;
        return Some((
            &haystack[inner_start..inner_end],
            inner_end + close_tag.len(),
        ));
    }
    None
}

/// Find the first `<tag ... name="attr_name" ...>inner</tag>` block regardless of attribute order.
fn find_named_tag_block<'a>(
    haystack: &'a [u8],
    tag: &[u8],
    attr_name: &[u8],
    close_tag: &[u8],
) -> Option<(&'a [u8], usize)> {
    let mut needle_buf = [0u8; 32];
    if tag.len() + 1 > needle_buf.len() {
        return None;
    }
    needle_buf[0] = b'<';
    needle_buf[1..1 + tag.len()].copy_from_slice(tag);
    let open_prefix = &needle_buf[..1 + tag.len()];

    let mut off = 0usize;
    while off < haystack.len() {
        let rel = find_bytes(&haystack[off..], open_prefix)?;
        let start = off + rel;
        let after_name = start + open_prefix.len();
        if after_name >= haystack.len() {
            return None;
        }
        if !haystack[after_name].is_ascii_whitespace() {
            off = after_name;
            continue;
        }
        let gt_rel = memchr::memchr(b'>', &haystack[after_name..])?;
        let gt_pos = after_name + gt_rel;
        let attrs = &haystack[after_name..gt_pos];

        if has_name_attr(attrs, attr_name) {
            if haystack[gt_pos - 1] == b'/' {
                off = gt_pos + 1;
                continue;
            }
            let inner_start = gt_pos + 1;
            let close_rel = find_bytes(&haystack[inner_start..], close_tag)?;
            let inner_end = inner_start + close_rel;
            return Some((
                &haystack[inner_start..inner_end],
                inner_end + close_tag.len(),
            ));
        }
        off = gt_pos + 1;
    }
    None
}

fn has_name_attr(attrs: &[u8], expected: &[u8]) -> bool {
    let mut off = 0usize;
    while off < attrs.len() {
        let Some(rel) = find_bytes(&attrs[off..], b"name=") else {
            return false;
        };
        let pos = off + rel;
        let boundary_ok = pos == 0 || attrs[pos - 1].is_ascii_whitespace();
        let val_start = pos + 5;
        if boundary_ok && val_start < attrs.len() {
            let quote = attrs[val_start];
            if quote == b'"' || quote == b'\'' {
                let inner = &attrs[val_start + 1..];
                if let Some(end_q) = memchr::memchr(quote, inner) {
                    if &inner[..end_q] == expected {
                        return true;
                    }
                    off = val_start + 1 + end_q + 1;
                    continue;
                }
            }
        }
        off = val_start;
    }
    false
}

fn find_last_end(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    let mut last = None;
    let mut off = 0usize;
    while off < haystack.len() {
        let Some(rel) = find_bytes(&haystack[off..], needle) else {
            break;
        };
        let end = off + rel + needle.len();
        last = Some(end);
        off = end;
    }
    last
}

fn parse_varray_triples(block: &[u8]) -> Vec<[f64; 3]> {
    let mut out = Vec::new();
    let mut off = 0usize;
    while off < block.len() {
        let Some((inner, next)) = find_tag_block(&block[off..], b"<v", b"</v>") else {
            break;
        };
        off += next;
        let mut toks = split_ws(inner);
        if let (Some(a), Some(b), Some(c)) = (
            toks.next().and_then(parse_fortran_f64),
            toks.next().and_then(parse_fortran_f64),
            toks.next().and_then(parse_fortran_f64),
        ) {
            out.push([a, b, c]);
        }
    }
    out
}

fn parse_xml_eigenvalue_pairs(block: &[u8]) -> Vec<(f64, f64)> {
    let mut out = Vec::new();
    let mut off = 0usize;
    while off < block.len() {
        let Some((inner, next)) = find_tag_block(&block[off..], b"<r", b"</r>") else {
            break;
        };
        off += next;
        let mut toks = split_ws(inner);
        if let (Some(e), Some(occ)) = (
            toks.next().and_then(parse_fortran_f64),
            toks.next().and_then(parse_fortran_f64),
        ) {
            out.push((e, occ));
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Shared VASP functional & electronic structure helpers
// ---------------------------------------------------------------------------

fn is_unset_tag(s: &str) -> bool {
    let t = s.trim();
    t.is_empty() || t == "--" || t.eq_ignore_ascii_case("none")
}

fn is_vasp_true(tok: &[u8]) -> bool {
    let t = trim_ascii(tok);
    t.eq_ignore_ascii_case(b"T")
        || t.eq_ignore_ascii_case(b".TRUE.")
        || t.eq_ignore_ascii_case(b"TRUE")
}

fn map_potcar_xc(xc_tok: &[u8]) -> Option<String> {
    let s = String::from_utf8_lossy(trim_ascii(xc_tok)).to_ascii_uppercase();
    if s.contains("PBE") {
        Some("PBE".to_string())
    } else if s.contains("GGA") || s.contains("PW91") {
        Some("PW91".to_string())
    } else if s.contains("LDA") || s == "PAW" || s == "USPP" {
        Some("LDA".to_string())
    } else {
        None
    }
}

fn map_vasp_gga_code(code: &str) -> Option<String> {
    let t = code.trim();
    if is_unset_tag(t) {
        return None;
    }
    let mapped = match t.to_ascii_uppercase().as_str() {
        "PE" | "PBE" => "PBE",
        "PS" | "PBESOL" => "PBEsol",
        "RP" | "RPBE" => "RPBE",
        "RE" | "REVPBE" => "revPBE",
        "91" | "PW91" => "PW91",
        "CA" | "PZ" | "HL" | "LDA" => "LDA",
        "AM" | "AM05" => "AM05",
        "B3" | "B5" | "B3LYP" => "B3LYP",
        _ => return Some(t.to_string()),
    };
    Some(mapped.to_string())
}

fn resolve_vasp_functional(
    lhfcalc: bool,
    hfscreen: Option<f64>,
    metagga: Option<&str>,
    gga: Option<&str>,
    lexch: Option<&str>,
    potcar_xc: Option<&str>,
) -> Option<String> {
    let base_gga = gga
        .and_then(map_vasp_gga_code)
        .or_else(|| lexch.and_then(map_vasp_gga_code))
        .or_else(|| potcar_xc.map(str::to_string));

    if lhfcalc {
        if base_gga.as_deref() == Some("B3LYP") {
            return Some("B3LYP".to_string());
        }
        if let Some(mu) = hfscreen {
            if mu.abs() < 1e-6 {
                return Some("PBE0".to_string());
            }
            if (mu - 0.3).abs() < 0.05 {
                return Some("HSE03".to_string());
            }
            return Some("HSE06".to_string());
        }
        return Some("HSE06".to_string());
    }

    if let Some(mg) = metagga {
        if !is_unset_tag(mg) {
            return Some(mg.trim().to_string());
        }
    }

    base_gga
}

/// Compute indirect band gap `min(CBM) - max(VBM)` from `(energy_ev, occupation)` pairs.
/// Returns `None` for metals (partial occupation or overlapping bands) or missing states.
fn compute_band_gap_ev(entries: &[(f64, f64)]) -> Option<f64> {
    let max_occ = entries.iter().map(|&(_, occ)| occ).fold(0.0f64, f64::max);
    if max_occ <= 0.0 {
        return None;
    }
    let full_occ = if max_occ > 1.05 { 2.0 } else { 1.0 };
    let half_occ = 0.5 * full_occ;

    let mut vbm: Option<f64> = None;
    let mut cbm: Option<f64> = None;
    for &(energy, occ) in entries {
        let frac = occ / full_occ;
        if frac > 0.05 && frac < 0.95 {
            // Partially occupied state at the Fermi level -> metallic.
            return None;
        }
        if occ >= half_occ {
            vbm = Some(match vbm {
                Some(prev) => prev.max(energy),
                None => energy,
            });
        } else {
            cbm = Some(match cbm {
                Some(prev) => prev.min(energy),
                None => energy,
            });
        }
    }

    let (Some(v), Some(c)) = (vbm, cbm) else {
        return None;
    };
    if c > v + 1e-4 {
        Some(c - v)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constants::HA_BOHR_TO_EV_ANG;
    use crate::detect::detect_from_prefix;
    use crate::parse_bytes;

    const SYNTHETIC_OUTCAR: &str = "\
 vasp.6.4.2 20Jul23 (build Aug 10 2023 14:22:10) complex
 executed on             LinuxIFC date 2026.05.01  12:00:00
 running    8 mpi-ranks, with    1 threads/rank

 INCAR:
 POTCAR:    PAW_PBE Si 05Jan2001
 POTCAR:    PAW_PBE O 08Apr2002
 POTCAR:    PAW_PBE Si 05Jan2001
   VRHFIN =Si: s2p2
   LEXCH  = PE
   TITEL  = PAW_PBE Si 05Jan2001
 POTCAR:    PAW_PBE O 08Apr2002
   VRHFIN =O: s2p4
   LEXCH  = PE
   TITEL  = PAW_PBE O 08Apr2002

   ions per type =               1   2

 Dimension of arrays:
   k-points           NKPTS =      4   k-points in BZ     NKDIM =      4   number of bands    NBANDS=     16
   number of dos      NEDOS =    301   number of ions     NIONS =      3

   ISPIN  =      2    spin polarized calculation?
   GGA     =    PE
   METAGGA =    --

 VOLUME and BASIS-vectors are now :
 -----------------------------------------------------------------------------
  energy-cutoff  :      520.00
  volume of cell :       45.00
      direct lattice vectors                 reciprocal lattice vectors
     4.000000000  0.000000000  0.000000000     0.250000000  0.000000000  0.000000000
     0.000000000  4.000000000  0.000000000     0.000000000  0.250000000  0.000000000
     0.000000000  0.000000000  4.000000000     0.000000000  0.000000000  0.250000000

 E-fermi :   4.1200     XC(G=0):  -7.5000     alpha+bet : -8.0000
 number of electron      16.0000000 magnetization       1.8500000

 FORCE on cell =-STRESS in cart. coord.  units (eV):
 Direction    XX          YY          ZZ          XY          YZ          ZX
 --------------------------------------------------------------------------------------
 in kB      15.50000    14.20000    13.10000     0.50000    -0.25000     0.75000
 external pressure =       14.27 kB  Pullay stress =        0.00 kB

 POSITION                                       TOTAL-FORCE (eV/Angst)
 -----------------------------------------------------------------------------------
      0.00000      0.00000      0.00000         0.100000     -0.200000      0.300000
      1.60000      0.00000      0.00000        -0.050000      0.100000     -0.150000
      0.00000      1.60000      0.00000        -0.050000      0.100000     -0.150000
 -----------------------------------------------------------------------------------
    total drift:                                0.000000      0.000000      0.000000

  FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)
  ---------------------------------------------------
  free  energy   TOTEN  =       -23.45000000 eV

  energy  without entropy=      -23.45100000  energy(sigma->0) =      -23.45050000

 VOLUME and BASIS-vectors are now :
 -----------------------------------------------------------------------------
      direct lattice vectors                 reciprocal lattice vectors
     4.050000000  0.000000000  0.000000000     0.246913580  0.000000000  0.000000000
     0.000000000  4.050000000  0.000000000     0.000000000  0.246913580  0.000000000
     0.000000000  0.000000000  4.050000000     0.000000000  0.000000000  0.246913580

 E-fermi :   4.3500     XC(G=0):  -7.4000     alpha+bet : -7.9000

 spin component 1

 k-point     1 :       0.0000    0.0000    0.0000
  band No.  band energies     occupation
      1      -4.5000      1.00000
      2       3.8000      1.00000
      3       5.2500      0.00000
      4       6.1000      0.00000

 spin component 2

 k-point     1 :       0.0000    0.0000    0.0000
  band No.  band energies     occupation
      1      -4.4000      1.00000
      2       3.6000      1.00000
      3       5.4000      0.00000

 number of electron      16.0000000 magnetization       2.0000000

 FORCE on cell =-STRESS in cart. coord.  units (eV):
 Direction    XX          YY          ZZ          XY          YZ          ZX
 --------------------------------------------------------------------------------------
 in kB       0.12000     0.11000     0.10000     0.01000    -0.02000     0.03000

 POSITION                                       TOTAL-FORCE (eV/Angst)
 -----------------------------------------------------------------------------------
      0.00000      0.00000      0.00000         0.001000     -0.002000      0.003000
      1.62000      0.00000      0.00000        -0.000500      0.001000     -0.001500
      0.00000      1.62000      0.00000        -0.000500      0.001000     -0.001500
 -----------------------------------------------------------------------------------
    total drift:                                0.000000      0.000000      0.000000

  FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)
  ---------------------------------------------------
  free  energy   TOTEN  =       -23.81000000 eV

  energy  without entropy=      -23.81020000  energy(sigma->0) =      -23.81010000

 reached required accuracy - stopping structural energy minimisation

 General timing and accounting informations for this job:
 ========================================================
                  Total CPU time used (sec):       18.420
                            User time (sec):       17.900
                          System time (sec):        0.520
                         Elapsed time (sec):       19.750
                 Voluntary context switches:          420
";

    #[test]
    fn parses_outcar_multistep_relaxation() {
        assert_eq!(
            detect_from_prefix(SYNTHETIC_OUTCAR.as_bytes()),
            Some(Package::Vasp)
        );
        let calc = parse_bytes(SYNTHETIC_OUTCAR.as_bytes(), None).unwrap();

        assert_eq!(calc.package, Package::Vasp);
        assert_eq!(calc.package_version.as_deref(), Some("vasp.6.4.2"));
        assert_eq!(calc.functional.as_deref(), Some("PBE"));
        assert_eq!(calc.natom, Some(3));
        assert_eq!(calc.atomnos.as_deref(), Some(&[14, 8, 8][..]));
        assert_eq!(calc.formula().as_deref(), Some("O2Si"));
        assert!(calc.success);
        assert_eq!(calc.optdone, Some(true));
        assert!((calc.wall_time_s.unwrap() - 19.75).abs() < 1e-9);
        assert!((calc.fermi_energy_ev.unwrap() - 4.35).abs() < 1e-9);
        assert!((calc.total_magnetization.unwrap() - 2.0).abs() < 1e-9);
        // Indirect gap: min CBM (5.25) - max VBM (3.80) = 1.45 eV
        assert!((calc.band_gap_ev.unwrap() - 1.45).abs() < 1e-9);

        // Two ionic steps: cells, coords, forces, energies, stress
        let cells = calc.cells.as_ref().unwrap();
        assert_eq!(cells.len(), 2);
        assert!((cells[0][0][0] - 4.0).abs() < 1e-12);
        assert!((cells[1][0][0] - 4.05).abs() < 1e-12);
        assert_eq!(calc.cell, Some(cells[1]));

        let coords = calc.atomcoords.as_ref().unwrap();
        assert_eq!(coords.len(), 2);
        assert!((coords[0][1][0] - 1.60).abs() < 1e-12);
        assert!((coords[1][1][0] - 1.62).abs() < 1e-12);

        // Forces round-trip exactly to eV/Angst via forces_ev_ang() with zero sign flip
        let grads = calc.grads.as_ref().unwrap();
        assert_eq!(grads.len(), 2);
        assert!((grads[0][0][0] - 0.1 * EV_ANG_TO_HA_BOHR).abs() < 1e-12);
        assert!((grads[0][0][0] * HA_BOHR_TO_EV_ANG - 0.1).abs() < 1e-12);
        let forces = calc.forces_ev_ang().unwrap();
        assert!((forces[0][0][0] - 0.1).abs() < 1e-12);
        assert!((forces[0][0][1] - (-0.2)).abs() < 1e-12);
        assert!((forces[0][0][2] - 0.3).abs() < 1e-12);
        assert!((forces[1][0][0] - 0.001).abs() < 1e-12);

        // Energies prefer energy(sigma->0) over TOTEN
        let scf = calc.scfenergies.as_ref().unwrap();
        assert_eq!(scf.len(), 2);
        assert!((scf[0] - (-23.4505)).abs() < 1e-9);
        assert!((scf[1] - (-23.8101)).abs() < 1e-9);

        // Stress tensor in kBar Voigt [xx, yy, zz, xy, yz, xz]
        let st = calc.stress.as_ref().unwrap();
        assert_eq!(st.len(), 2);
        assert!((st[0][0] - 15.5).abs() < 1e-9);
        assert!((st[0][4] - (-0.25)).abs() < 1e-9);
        assert!((st[0][5] - 0.75).abs() < 1e-9);
        assert!((st[1][5] - 0.03).abs() < 1e-9);
    }

    #[test]
    fn resolves_hse06_and_scan_functionals_in_outcar() {
        let hse_outcar = "\
 vasp.5.4.4 18Apr17 (build ...)
 INCAR:
   GGA     =    PE
   LHFCALC =      T
   HFSCREEN=     0.2000
 POTCAR:    PAW_PBE Si 05Jan2001
   VRHFIN =Si: s2p2
   ions per type =               2
   number of ions     NIONS =      2
  free  energy   TOTEN  =       -12.50000000 eV
 Elapsed time (sec):        4.500
";
        let calc = VaspParser.parse_bytes(hse_outcar.as_bytes()).unwrap();
        assert_eq!(calc.package_version.as_deref(), Some("vasp.5.4.4"));
        assert_eq!(calc.functional.as_deref(), Some("HSE06"));
        assert!(calc.success);
        assert!((calc.scfenergies.as_ref().unwrap()[0] - (-12.5)).abs() < 1e-9);

        let scan_outcar = "\
 vasp.6.3.2 27Jun22
 INCAR:
   METAGGA =    SCAN
   GGA     =    PE
 POTCAR:    PAW_PBE Fe_pv 06Sep2000
   VRHFIN =Fe: d7 s1
   ions per type =               1
   number of ions     NIONS =      1
 Voluntary context switches: 10
";
        let calc2 = VaspParser.parse_bytes(scan_outcar.as_bytes()).unwrap();
        assert_eq!(calc2.functional.as_deref(), Some("SCAN"));
        assert_eq!(calc2.atomnos.as_deref(), Some(&[26][..]));
        assert!(calc2.success);
    }

    const SYNTHETIC_VASPRUN_XML: &str = r#"<?xml version="1.0" encoding="ISO-8859-1"?>
<modeling>
 <generator>
  <i name="program" type="string">vasp                                    </i>
  <i name="version" type="string">6.4.2                                   </i>
 </generator>
 <incar>
  <i type="string" name="METAGGA">R2SCAN</i>
  <i type="string" name="GGA">PE</i>
 </incar>
 <atominfo>
  <atoms>       2 </atoms>
  <types>       1 </types>
  <array name="atoms" >
   <set>
    <rc><c>Si</c><c>   1</c></rc>
    <rc><c>Si</c><c>   1</c></rc>
   </set>
  </array>
 </atominfo>
 <calculation>
  <scstep>
   <energy>
    <i name="e_fr_energy">      -9.00000000 </i>
    <i name="e_0_energy">       -9.00000000 </i>
   </energy>
  </scstep>
  <structure>
   <crystal>
    <varray name="basis" >
     <v>       0.00000000       2.71500000       2.71500000 </v>
     <v>       2.71500000       0.00000000       2.71500000 </v>
     <v>       2.71500000       2.71500000       0.00000000 </v>
    </varray>
   </crystal>
   <varray name="positions" >
    <v>       0.00000000       0.00000000       0.00000000 </v>
    <v>       0.25000000       0.25000000       0.25000000 </v>
   </varray>
  </structure>
  <varray name="forces" >
   <v>       0.00000000       0.00000000       0.00000000 </v>
   <v>       0.05000000      -0.02500000       0.01250000 </v>
  </varray>
  <varray name="stress" >
   <v>      10.00000000       1.20000000       3.40000000 </v>
   <v>       1.20000000      20.00000000      -2.30000000 </v>
   <v>       3.40000000      -2.30000000      30.00000000 </v>
  </varray>
  <energy>
   <i name="e_fr_energy">     -10.84300000 </i>
   <i name="e_wo_energy">     -10.84320000 </i>
   <i name="e_0_energy">      -10.84310000 </i>
  </energy>
  <dos>
   <i name="efermi">       5.61230000 </i>
  </dos>
  <eigenvalues>
   <array>
    <set>
     <set comment="spin 1">
      <set comment="kpoint 1">
       <r>    -6.0000    1.0000 </r>
       <r>     5.1000    1.0000 </r>
       <r>     6.2200    0.0000 </r>
      </set>
     </set>
    </set>
   </array>
  </eigenvalues>
 </calculation>
</modeling>
"#;

    #[test]
    fn parses_vasprun_xml_fractional_coords_forces_and_stress() {
        assert_eq!(
            detect_from_prefix(SYNTHETIC_VASPRUN_XML.as_bytes()),
            Some(Package::Vasp)
        );
        let calc = parse_bytes(SYNTHETIC_VASPRUN_XML.as_bytes(), None).unwrap();

        assert_eq!(calc.package, Package::Vasp);
        assert_eq!(calc.package_version.as_deref(), Some("6.4.2"));
        assert_eq!(calc.functional.as_deref(), Some("R2SCAN"));
        assert!(calc.success);
        assert_eq!(calc.natom, Some(2));
        assert_eq!(calc.atomnos.as_deref(), Some(&[14, 14][..]));
        assert_eq!(calc.formula().as_deref(), Some("Si2"));

        // Lattice basis (row-major [a, b, c])
        let cell = calc.cell.unwrap();
        assert!((cell[0][1] - 2.715).abs() < 1e-12);
        assert!((cell[2][0] - 2.715).abs() < 1e-12);
        assert_eq!(calc.cells.as_ref().unwrap().len(), 1);

        // Fractional [0.25, 0.25, 0.25] * FCC basis => [1.3575, 1.3575, 1.3575] Angstrom
        let coords = calc.atomcoords.as_ref().unwrap();
        assert_eq!(coords.len(), 1);
        assert!((coords[0][0][0]).abs() < 1e-12);
        assert!((coords[0][1][0] - 1.3575).abs() < 1e-12);
        assert!((coords[0][1][1] - 1.3575).abs() < 1e-12);
        assert!((coords[0][1][2] - 1.3575).abs() < 1e-12);

        // Forces eV/A -> Ha/Bohr -> exact round-trip via forces_ev_ang()
        let forces = calc.forces_ev_ang().unwrap();
        assert!((forces[0][1][0] - 0.05).abs() < 1e-12);
        assert!((forces[0][1][1] - (-0.025)).abs() < 1e-12);
        assert!((forces[0][1][2] - 0.0125).abs() < 1e-12);

        // Stress 3x3 -> Voigt [xx, yy, zz, xy, yz, xz]
        let st = calc.stress.as_ref().unwrap();
        assert_eq!(st.len(), 1);
        assert!((st[0][0] - 10.0).abs() < 1e-12);
        assert!((st[0][1] - 20.0).abs() < 1e-12);
        assert!((st[0][2] - 30.0).abs() < 1e-12);
        assert!((st[0][3] - 1.2).abs() < 1e-12);
        assert!((st[0][4] - (-2.3)).abs() < 1e-12);
        assert!((st[0][5] - 3.4).abs() < 1e-12);

        // Ionic energy skips <scstep> energy (-9.0) and reads e_0_energy (-10.8431)
        let scf = calc.scfenergies.as_ref().unwrap();
        assert_eq!(scf.len(), 1);
        assert!((scf[0] - (-10.8431)).abs() < 1e-9);

        // Fermi energy and band gap
        assert!((calc.fermi_energy_ev.unwrap() - 5.6123).abs() < 1e-9);
        assert!((calc.band_gap_ev.unwrap() - 1.12).abs() < 1e-9);
    }

    #[test]
    fn handles_truncated_vasprun_xml_and_metallic_outcar() {
        let truncated =
            "<modeling><calculation><energy><i name=\"e_0_energy\">-5.0</i></energy></calculation>";
        let calc = VaspParser.parse_bytes(truncated.as_bytes()).unwrap();
        assert!(!calc.success);
        assert_eq!(calc.scfenergies.as_deref(), Some(&[-5.0][..]));

        let metal_outcar = "\
 vasp.6.4.2 20Jul23
 E-fermi :   7.5500     XC(G=0):  -5.0000
 k-point     1 :       0.0000    0.0000    0.0000
  band No.  band energies     occupation
      1       6.0000      2.00000
      2       7.5000      1.15000
      3       7.6500      0.85000
      4       9.0000      0.00000
 Elapsed time (sec):        1.200
";
        let metal = VaspParser.parse_bytes(metal_outcar.as_bytes()).unwrap();
        assert!(metal.success);
        assert_eq!(metal.band_gap_ev, None);
    }

    #[test]
    fn parses_multistep_vasprun_xml_and_exports_extxyz() {
        let xml = r#"<?xml version="1.0" encoding="ISO-8859-1"?>
<modeling>
 <generator>
  <i name="program" type="string">vasp</i>
  <i name="version" type="string">6.4.2</i>
 </generator>
 <incar>
  <i type="string" name="GGA">PS</i>
 </incar>
 <atominfo>
  <array name="atoms">
   <set>
    <rc><c>Mg</c><c>1</c></rc>
    <rc><c>O</c><c>2</c></rc>
   </set>
  </array>
 </atominfo>
 <calculation>
  <structure>
   <crystal>
    <varray name="basis">
     <v> 4.20 0.00 0.00 </v>
     <v> 0.00 4.20 0.00 </v>
     <v> 0.00 0.00 4.20 </v>
    </varray>
   </crystal>
   <varray name="positions">
    <v> 0.0 0.0 0.0 </v>
    <v> 0.5 0.5 0.5 </v>
   </varray>
  </structure>
  <varray name="forces">
   <v>  0.25 0.00 0.00 </v>
   <v> -0.25 0.00 0.00 </v>
  </varray>
  <varray name="stress">
   <v> 5.0 0.0 0.0 </v>
   <v> 0.0 5.0 0.0 </v>
   <v> 0.0 0.0 5.0 </v>
  </varray>
  <energy>
   <i name="e_fr_energy"> -11.50 </i>
  </energy>
 </calculation>
 <calculation>
  <structure>
   <crystal>
    <varray name="basis">
     <v> 4.22 0.00 0.00 </v>
     <v> 0.00 4.22 0.00 </v>
     <v> 0.00 0.00 4.22 </v>
    </varray>
   </crystal>
   <varray name="positions">
    <v> 0.0 0.0 0.0 </v>
    <v> 0.5 0.5 0.5 </v>
   </varray>
  </structure>
  <varray name="forces">
   <v>  0.01 0.00 0.00 </v>
   <v> -0.01 0.00 0.00 </v>
  </varray>
  <varray name="stress">
   <v> 0.1 0.0 0.0 </v>
   <v> 0.0 0.1 0.0 </v>
   <v> 0.0 0.0 0.1 </v>
  </varray>
  <energy>
   <i name="e_fr_energy"> -11.98 </i>
   <i name="e_0_energy">  -11.99 </i>
  </energy>
 </calculation>
</modeling>
"#;
        let calc = VaspParser
            .parse(std::io::Cursor::new(xml.as_bytes()))
            .unwrap();
        assert!(calc.success);
        assert_eq!(calc.functional.as_deref(), Some("PBEsol"));
        assert_eq!(calc.atomnos.as_deref(), Some(&[12, 8][..]));
        assert_eq!(calc.nsteps(), 2);
        assert_eq!(calc.scfenergies.as_deref(), Some(&[-11.50, -11.99][..]));

        let coords = calc.atomcoords.as_ref().unwrap();
        assert!((coords[0][1][0] - 2.10).abs() < 1e-12);
        assert!((coords[1][1][0] - 2.11).abs() < 1e-12);

        // Verify ASE extXYZ export preserves Lattice, stress, pbc, and exact forces sign
        let entry = crate::model::BatchEntry {
            path: "vasprun.xml".to_string(),
            data: Some(calc),
            error: None,
        };
        let mut buf = Vec::new();
        let written = crate::export::xyz::write_xyz(&[entry], &mut buf, true, true).unwrap();
        assert_eq!(written, 2);
        let text = String::from_utf8(buf).unwrap();
        assert!(text.contains("Lattice=\"4.2000000000"));
        assert!(text.contains("Lattice=\"4.2200000000"));
        assert!(text.contains("pbc=\"T T T\""));
        assert!(text.contains("stress=\""));
        assert!(text.contains("0.2500000000"));
        assert!(text.contains("-0.2500000000"));
    }
}

//! Standard XYZ and ASE-compatible extended XYZ (extxyz) geometry & trajectory writers.

use std::io::Write;

use crate::constants::{BOHR_TO_ANGSTROM, HARTREE_TO_EV};
use crate::elements::atomic_number_to_symbol;
use crate::model::{BatchEntry, Result};

/// Conversion from Hartree / Bohr to eV / Angstrom (ASE standard force unit in extxyz).
const HA_BOHR_TO_EV_ANG: f64 = HARTREE_TO_EV / BOHR_TO_ANGSTROM;

/// Write geometries from batch entries to XYZ or ASE-compatible extXYZ format.
/// Returns total number of coordinate frames written.
pub fn write_xyz(
    entries: &[BatchEntry],
    mut writer: impl Write,
    trajectories: bool,
    extended: bool,
) -> Result<usize> {
    let mut frames_written = 0usize;

    for entry in entries {
        let Some(calc) = &entry.data else {
            continue;
        };
        let (Some(atomnos), Some(coords_all)) =
            (calc.atomnos.as_deref(), calc.atomcoords.as_deref())
        else {
            continue;
        };
        if coords_all.is_empty() {
            continue;
        }

        let start_idx = if trajectories {
            0
        } else {
            coords_all.len() - 1
        };
        let scfs = calc.scfenergies.as_deref();
        let grads_all = calc.grads.as_deref();

        for (step_idx, frame) in coords_all.iter().enumerate().skip(start_idx) {
            let natom = atomnos.len().min(frame.len());
            let energy_ev = scfs.and_then(|s| s.get(step_idx).copied());
            let forces = grads_all
                .and_then(|g| g.get(step_idx))
                .filter(|f| f.len() >= natom);

            writeln!(writer, "{natom}")?;
            if extended {
                let mut comment = String::new();
                if forces.is_some() {
                    comment.push_str("Properties=species:S:1:pos:R:3:forces:R:3");
                } else {
                    comment.push_str("Properties=species:S:1:pos:R:3");
                }
                if let Some(e) = energy_ev {
                    comment.push_str(&format!(" energy={e:.10}"));
                }
                if let Some(c) = calc.charge {
                    comment.push_str(&format!(" charge={c}"));
                }
                if let Some(m) = calc.mult {
                    comment.push_str(&format!(" spin_multiplicity={m}"));
                }
                comment.push_str(&format!(
                    " step={step_idx} source=\"{}\" pbc=\"F F F\"",
                    entry.path.replace('"', "'")
                ));
                writeln!(writer, "{comment}")?;
            } else {
                match energy_ev {
                    Some(e) => writeln!(
                        writer,
                        "{} step={} energy_eV={:.8}",
                        entry.path, step_idx, e
                    )?,
                    None => writeln!(writer, "{} step={}", entry.path, step_idx)?,
                }
            }

            for i in 0..natom {
                let sym = atomic_number_to_symbol(atomnos[i]);
                let [x, y, z] = frame[i];
                if extended {
                    if let Some(f_frame) = forces {
                        let [fx, fy, fz] = f_frame[i];
                        writeln!(
                            writer,
                            "{sym:<2} {x:16.10} {y:16.10} {z:16.10} {:16.10} {:16.10} {:16.10}",
                            fx * HA_BOHR_TO_EV_ANG,
                            fy * HA_BOHR_TO_EV_ANG,
                            fz * HA_BOHR_TO_EV_ANG
                        )?;
                        continue;
                    }
                }
                writeln!(writer, "{sym:<2} {x:16.10} {y:16.10} {z:16.10}")?;
            }
            frames_written += 1;
        }
    }

    Ok(frames_written)
}

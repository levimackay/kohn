//! Standard XYZ and ASE-compatible extended XYZ (extxyz) geometry & trajectory writers.

use std::io::Write;

use crate::constants::{HA_BOHR_TO_EV_ANG, KBAR_TO_EV_ANG3};
use crate::elements::atomic_number_to_symbol;
use crate::model::{BatchEntry, Result};

/// Write geometries from batch entries to XYZ or ASE-compatible extXYZ format.
///
/// In `extxyz` mode:
/// - Forces are normalized to physical forces `F = -dE/dR` in `eV / Angstrom` across all packages.
/// - Periodic calculations (e.g. VASP) emit `Lattice="..." pbc="T T T"` and `stress="..."` (eV/A^3).
///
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
        let cells_all = calc.cells.as_deref();
        let stress_all = calc.stress.as_deref();
        let force_factor = calc.package.grads_to_force_sign() * HA_BOHR_TO_EV_ANG;

        for (step_idx, frame) in coords_all.iter().enumerate().skip(start_idx) {
            let natom = atomnos.len().min(frame.len());
            let energy_ev = if trajectories {
                scfs.and_then(|s| s.get(step_idx).copied())
            } else {
                calc.final_energy_ev()
            };
            let forces = if trajectories {
                grads_all.and_then(|g| g.get(step_idx)).map(Vec::as_slice)
            } else {
                calc.final_grads()
            }
            .filter(|f| f.len() >= natom);
            let step_cell = if trajectories {
                cells_all
                    .and_then(|cs| cs.get(step_idx).copied())
                    .or(calc.cell)
            } else {
                calc.final_cell()
            };
            let step_stress = if trajectories {
                stress_all.and_then(|ss| ss.get(step_idx).copied())
            } else {
                calc.final_stress()
            };
            let safe_path: String = entry
                .path
                .chars()
                .map(|ch| match ch {
                    '\n' | '\r' => ' ',
                    '"' => '\'',
                    '\\' => '/',
                    other => other,
                })
                .collect();

            writeln!(writer, "{natom}")?;
            if extended {
                let mut comment = String::new();
                if let Some(cell) = step_cell {
                    comment.push_str(&format!(
                        "Lattice=\"{:.10} {:.10} {:.10} {:.10} {:.10} {:.10} {:.10} {:.10} {:.10}\" ",
                        cell[0][0],
                        cell[0][1],
                        cell[0][2],
                        cell[1][0],
                        cell[1][1],
                        cell[1][2],
                        cell[2][0],
                        cell[2][1],
                        cell[2][2],
                    ));
                }
                if forces.is_some() {
                    comment.push_str("Properties=species:S:1:pos:R:3:forces:R:3");
                } else {
                    comment.push_str("Properties=species:S:1:pos:R:3");
                }
                if let Some(e) = energy_ev {
                    comment.push_str(&format!(" energy={e:.10}"));
                }
                if let Some(st) = step_stress {
                    // Voigt [xx, yy, zz, xy, yz, xz] in kBar -> ASE 3x3 stress in eV/A^3 (sign = -P)
                    let k = -KBAR_TO_EV_ANG3;
                    let (xx, yy, zz, xy, yz, xz) = (
                        st[0] * k,
                        st[1] * k,
                        st[2] * k,
                        st[3] * k,
                        st[4] * k,
                        st[5] * k,
                    );
                    comment.push_str(&format!(
                        " stress=\"{xx:.10} {xy:.10} {xz:.10} {xy:.10} {yy:.10} {yz:.10} {xz:.10} {yz:.10} {zz:.10}\""
                    ));
                }
                if let Some(c) = calc.charge {
                    comment.push_str(&format!(" charge={c}"));
                }
                if let Some(m) = calc.mult {
                    comment.push_str(&format!(" spin_multiplicity={m}"));
                }
                let pbc = if step_cell.is_some() {
                    "T T T"
                } else {
                    "F F F"
                };
                comment.push_str(&format!(
                    " step={step_idx} source=\"{safe_path}\" pbc=\"{pbc}\""
                ));
                writeln!(writer, "{comment}")?;
            } else {
                match energy_ev {
                    Some(e) => writeln!(writer, "{safe_path} step={step_idx} energy_eV={e:.8}")?,
                    None => writeln!(writer, "{safe_path} step={step_idx}")?,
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
                            fx * force_factor,
                            fy * force_factor,
                            fz * force_factor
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

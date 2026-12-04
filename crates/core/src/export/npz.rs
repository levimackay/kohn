//! Pure-Rust zero-dependency NumPy `.npz` dataset exporter for MLIP / PyTorch workflows.
//!
//! Writes a standard uncompressed ZIP archive containing NumPy `.npy` (v1.0, C-contiguous,
//! little-endian) arrays directly readable by `numpy.load("dataset.npz")`:
//! - `N.npy` (`int32`, shape `[n_frames]`): atom count per frame
//! - `Z.npy` (`int32`, shape `[total_atoms]`): flat atomic numbers across all frames
//! - `R.npy` (`float64`, shape `[total_atoms, 3]`): Cartesian coordinates in Angstroms
//! - `E.npy` (`float64`, shape `[n_frames]`): energies in eV (`NaN` if absent)
//! - `F.npy` (`float64`, shape `[total_atoms, 3]`): physical forces `F = -dE/dR` in eV / Angstrom
//!   (included whenever at least one frame has forces; missing atoms filled with `NaN`)
//! - `Q.npy` (`int32`, shape `[n_frames]`): net molecular charge per frame
//! - `cell.npy` (`float64`, shape `[n_frames, 3, 3]`): lattice vectors in Angstroms (when periodic)
//! - `stress.npy` (`float64`, shape `[n_frames, 6]`): stress tensor in kBar (when present)
//! - `ptr.npy` (`int64`, shape `[n_frames + 1]`): CSR atom index offsets (`R[ptr[i]:ptr[i+1]]`)

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::constants::HA_BOHR_TO_EV_ANG;
use crate::model::{BatchEntry, Result};

/// Write batch entries to an MLIP-ready `.npz` archive. Returns number of frames written.
pub fn write_npz(
    entries: &[BatchEntry],
    output: impl AsRef<Path>,
    trajectories: bool,
) -> Result<usize> {
    let mut n_atoms_per_frame: Vec<i32> = Vec::new();
    let mut ptr: Vec<i64> = vec![0];
    let mut z_flat: Vec<i32> = Vec::new();
    let mut r_flat: Vec<f64> = Vec::new();
    let mut e_frames: Vec<f64> = Vec::new();
    let mut q_frames: Vec<i32> = Vec::new();
    let mut f_flat: Vec<f64> = Vec::new();
    let mut has_any_forces = false;
    let mut cell_flat: Vec<f64> = Vec::new();
    let mut has_any_cell = false;
    let mut stress_flat: Vec<f64> = Vec::new();
    let mut has_any_stress = false;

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
            n_atoms_per_frame.push(natom as i32);
            let next_ptr = *ptr.last().unwrap_or(&0) + natom as i64;
            ptr.push(next_ptr);

            let energy_ev = if trajectories {
                scfs.and_then(|s| s.get(step_idx).copied())
            } else {
                calc.final_energy_ev()
            };
            e_frames.push(energy_ev.unwrap_or(f64::NAN));
            q_frames.push(calc.charge.unwrap_or(0));

            let forces = if trajectories {
                grads_all.and_then(|g| g.get(step_idx)).map(Vec::as_slice)
            } else {
                calc.final_grads()
            }
            .filter(|f| f.len() >= natom);
            if forces.is_some() {
                has_any_forces = true;
            }

            for i in 0..natom {
                z_flat.push(atomnos[i]);
                let [x, y, z] = frame[i];
                r_flat.extend_from_slice(&[x, y, z]);
                if let Some(ff) = forces {
                    let [fx, fy, fz] = ff[i];
                    f_flat.extend_from_slice(&[
                        fx * force_factor,
                        fy * force_factor,
                        fz * force_factor,
                    ]);
                } else {
                    f_flat.extend_from_slice(&[f64::NAN, f64::NAN, f64::NAN]);
                }
            }

            let step_cell = if trajectories {
                cells_all
                    .and_then(|cs| cs.get(step_idx).copied())
                    .or(calc.cell)
            } else {
                calc.final_cell()
            };
            if let Some(c) = step_cell {
                has_any_cell = true;
                for row in c {
                    cell_flat.extend_from_slice(&row);
                }
            } else {
                cell_flat.extend_from_slice(&[0.0; 9]);
            }

            let step_stress = if trajectories {
                stress_all.and_then(|ss| ss.get(step_idx).copied())
            } else {
                calc.final_stress()
            };
            if let Some(st) = step_stress {
                has_any_stress = true;
                stress_flat.extend_from_slice(&st);
            } else {
                stress_flat.extend_from_slice(&[f64::NAN; 6]);
            }
        }
    }

    let n_frames = n_atoms_per_frame.len();
    let total_atoms = z_flat.len();

    let file = File::create(output.as_ref())?;
    let mut zip = ZipStoreWriter::new(BufWriter::new(file));

    zip.add_entry("N.npy", &encode_npy_i32(&n_atoms_per_frame, &[n_frames]))?;
    zip.add_entry("ptr.npy", &encode_npy_i64(&ptr, &[n_frames + 1]))?;
    zip.add_entry("Z.npy", &encode_npy_i32(&z_flat, &[total_atoms]))?;
    zip.add_entry("R.npy", &encode_npy_f64(&r_flat, &[total_atoms, 3]))?;
    zip.add_entry("E.npy", &encode_npy_f64(&e_frames, &[n_frames]))?;
    zip.add_entry("Q.npy", &encode_npy_i32(&q_frames, &[n_frames]))?;

    if has_any_forces {
        zip.add_entry("F.npy", &encode_npy_f64(&f_flat, &[total_atoms, 3]))?;
    }
    if has_any_cell {
        zip.add_entry("cell.npy", &encode_npy_f64(&cell_flat, &[n_frames, 3, 3]))?;
    }
    if has_any_stress {
        zip.add_entry("stress.npy", &encode_npy_f64(&stress_flat, &[n_frames, 6]))?;
    }

    zip.finish()?;
    Ok(n_frames)
}

fn build_npy_header(descr: &str, shape: &[usize]) -> Vec<u8> {
    let shape_str = match shape.len() {
        0 => "()".to_string(),
        1 => format!("({},)", shape[0]),
        _ => {
            let inner: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
            format!("({})", inner.join(", "))
        }
    };
    let mut header =
        format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape_str}, }}")
            .into_bytes();
    // NPY v1.0: 6-byte magic + 2-byte version + 2-byte header_len = 10 bytes.
    // Total prefix (10 + header.len() + 1 newline) must be divisible by 64.
    let unaligned = 10 + header.len() + 1;
    let pad = (64 - (unaligned % 64)) % 64;
    header.resize(header.len() + pad, b' ');
    header.push(b'\n');

    let mut out = Vec::with_capacity(10 + header.len());
    out.extend_from_slice(b"\x93NUMPY\x01\x00");
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(&header);
    out
}

fn encode_npy_i32(vals: &[i32], shape: &[usize]) -> Vec<u8> {
    let mut out = build_npy_header("<i4", shape);
    out.reserve(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn encode_npy_i64(vals: &[i64], shape: &[usize]) -> Vec<u8> {
    let mut out = build_npy_header("<i8", shape);
    out.reserve(vals.len() * 8);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn encode_npy_f64(vals: &[f64], shape: &[usize]) -> Vec<u8> {
    let mut out = build_npy_header("<f8", shape);
    out.reserve(vals.len() * 8);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

struct ZipEntryMeta {
    name: String,
    crc32: u32,
    size: u32,
    offset: u32,
}

/// Minimal standards-compliant uncompressed (STORE) ZIP archive writer.
struct ZipStoreWriter<W: Write> {
    writer: W,
    offset: u32,
    entries: Vec<ZipEntryMeta>,
}

impl<W: Write> ZipStoreWriter<W> {
    fn new(writer: W) -> Self {
        Self {
            writer,
            offset: 0,
            entries: Vec::new(),
        }
    }

    fn add_entry(&mut self, name: &str, data: &[u8]) -> Result<()> {
        let crc = crc32(data);
        let size = u32::try_from(data.len()).map_err(|_| {
            crate::model::KohnError::Export(format!(
                "NPZ entry '{name}' exceeds 4 GiB ZIP32 limit; use Parquet for multi-GB datasets"
            ))
        })?;
        let name_bytes = name.as_bytes();
        let name_len = u16::try_from(name_bytes.len())
            .map_err(|_| crate::model::KohnError::Export("ZIP entry name too long".into()))?;
        let entry_offset = self.offset;
        let next_offset = self
            .offset
            .checked_add(30)
            .and_then(|v| v.checked_add(u32::from(name_len)))
            .and_then(|v| v.checked_add(size))
            .ok_or_else(|| {
                crate::model::KohnError::Export(
                    "NPZ archive exceeds 4 GiB ZIP32 limit; use Parquet for multi-GB datasets"
                        .into(),
                )
            })?;

        // Local file header (30 bytes + filename)
        self.writer.write_all(&0x0403_4b50u32.to_le_bytes())?;
        self.writer.write_all(&20u16.to_le_bytes())?; // version needed (2.0)
        self.writer.write_all(&0u16.to_le_bytes())?; // flags
        self.writer.write_all(&0u16.to_le_bytes())?; // method = STORE
        self.writer.write_all(&0u16.to_le_bytes())?; // mod time
        self.writer.write_all(&0u16.to_le_bytes())?; // mod date
        self.writer.write_all(&crc.to_le_bytes())?;
        self.writer.write_all(&size.to_le_bytes())?;
        self.writer.write_all(&size.to_le_bytes())?;
        self.writer.write_all(&name_len.to_le_bytes())?;
        self.writer.write_all(&0u16.to_le_bytes())?; // extra len
        self.writer.write_all(name_bytes)?;
        self.writer.write_all(data)?;

        self.offset = next_offset;
        self.entries.push(ZipEntryMeta {
            name: name.to_string(),
            crc32: crc,
            size,
            offset: entry_offset,
        });
        Ok(())
    }

    fn finish(mut self) -> std::io::Result<()> {
        let cd_start = self.offset;
        let mut cd_size = 0u32;

        for e in &self.entries {
            let name_bytes = e.name.as_bytes();
            self.writer.write_all(&0x0201_4b50u32.to_le_bytes())?;
            self.writer.write_all(&20u16.to_le_bytes())?; // version made by
            self.writer.write_all(&20u16.to_le_bytes())?; // version needed
            self.writer.write_all(&0u16.to_le_bytes())?; // flags
            self.writer.write_all(&0u16.to_le_bytes())?; // method = STORE
            self.writer.write_all(&0u16.to_le_bytes())?; // mod time
            self.writer.write_all(&0u16.to_le_bytes())?; // mod date
            self.writer.write_all(&e.crc32.to_le_bytes())?;
            self.writer.write_all(&e.size.to_le_bytes())?;
            self.writer.write_all(&e.size.to_le_bytes())?;
            self.writer
                .write_all(&(name_bytes.len() as u16).to_le_bytes())?;
            self.writer.write_all(&0u16.to_le_bytes())?; // extra len
            self.writer.write_all(&0u16.to_le_bytes())?; // comment len
            self.writer.write_all(&0u16.to_le_bytes())?; // disk start
            self.writer.write_all(&0u16.to_le_bytes())?; // internal attrs
            self.writer.write_all(&0u32.to_le_bytes())?; // external attrs
            self.writer.write_all(&e.offset.to_le_bytes())?;
            self.writer.write_all(name_bytes)?;
            cd_size += 46 + name_bytes.len() as u32;
        }

        // End of central directory record (22 bytes)
        let n = self.entries.len() as u16;
        self.writer.write_all(&0x0605_4b50u32.to_le_bytes())?;
        self.writer.write_all(&0u16.to_le_bytes())?; // disk number
        self.writer.write_all(&0u16.to_le_bytes())?; // cd disk
        self.writer.write_all(&n.to_le_bytes())?;
        self.writer.write_all(&n.to_le_bytes())?;
        self.writer.write_all(&cd_size.to_le_bytes())?;
        self.writer.write_all(&cd_start.to_le_bytes())?;
        self.writer.write_all(&0u16.to_le_bytes())?; // comment len
        self.writer.flush()
    }
}

/// Standard IEEE 802.3 CRC-32 (zero external dependency).
fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc ^= byte as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

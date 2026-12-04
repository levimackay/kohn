//! Scalar summary CSV exporter (RFC-4180 compliant quoting).

use std::io::Write;

use crate::model::{BatchEntry, Result};

const HEADER: &str = "path,package,package_version,functional,basis_set,solvent_model,solvent,success,optdone,formula,natom,charge,mult,nsteps,final_scf_energy_ev,final_scf_energy_ha,homo_lumo_gap_ev,s2,s2_deviation,zpve_ha,enthalpy_ha,freeenergy_ha,dipole_debye,min_vibfreq_cm1,num_imag_freqs,wall_time_s,error\n";

/// Write the CSV header line.
pub fn write_csv_header(mut writer: impl Write) -> Result<()> {
    writer.write_all(HEADER.as_bytes())?;
    Ok(())
}

/// Write scalar rows without the header (useful for streaming multi-chunk exports).
pub fn write_csv_rows(entries: &[BatchEntry], mut writer: impl Write) -> Result<usize> {
    for entry in entries {
        write_csv_cell(&mut writer, &entry.path)?;
        match &entry.data {
            Some(c) => {
                write_sep_str(&mut writer, Some(c.package.as_str()))?;
                write_sep_str(&mut writer, c.package_version.as_deref())?;
                write_sep_str(&mut writer, c.functional.as_deref())?;
                write_sep_str(&mut writer, c.basis_set.as_deref())?;
                write_sep_str(&mut writer, c.solvent_model.as_deref())?;
                write_sep_str(&mut writer, c.solvent.as_deref())?;
                write!(writer, ",{}", c.success)?;
                write_sep_disp(&mut writer, c.optdone)?;
                write_sep_str(&mut writer, c.formula().as_deref())?;
                write_sep_disp(&mut writer, c.natom)?;
                write_sep_disp(&mut writer, c.charge)?;
                write_sep_disp(&mut writer, c.mult)?;
                write!(writer, ",{}", c.nsteps())?;
                write_sep_disp(&mut writer, c.final_energy_ev())?;
                write_sep_disp(&mut writer, c.final_energy_ha())?;
                write_sep_disp(&mut writer, c.homo_lumo_gap_ev())?;
                write_sep_disp(&mut writer, c.s2)?;
                write_sep_disp(&mut writer, c.s2_deviation())?;
                write_sep_disp(&mut writer, c.zpve)?;
                write_sep_disp(&mut writer, c.enthalpy)?;
                write_sep_disp(&mut writer, c.freeenergy)?;
                write_sep_disp(&mut writer, c.dipole_magnitude())?;
                write_sep_disp(&mut writer, c.min_vibfreq())?;
                write_sep_disp(&mut writer, c.num_imaginary_freqs())?;
                write_sep_disp(&mut writer, c.wall_time_s)?;
                write_sep_str(&mut writer, entry.error.as_deref())?;
            }
            None => {
                // 6 empty before success, false, 5 empty before nsteps=0, 13 empty before error
                write!(writer, ",,,,,,,false,,,,,,0,,,,,,,,,,,,,")?;
                if let Some(err) = entry.error.as_deref() {
                    write_csv_cell(&mut writer, err)?;
                }
            }
        }
        writer.write_all(b"\n")?;
    }
    Ok(entries.len())
}

/// Write scalar calculation summary columns to CSV (header + rows).
pub fn write_csv(entries: &[BatchEntry], mut writer: impl Write) -> Result<usize> {
    write_csv_header(&mut writer)?;
    write_csv_rows(entries, writer)
}

fn write_sep_str(w: &mut impl Write, val: Option<&str>) -> std::io::Result<()> {
    w.write_all(b",")?;
    if let Some(s) = val {
        write_csv_cell(w, s)?;
    }
    Ok(())
}

fn write_sep_disp<T: std::fmt::Display>(w: &mut impl Write, val: Option<T>) -> std::io::Result<()> {
    w.write_all(b",")?;
    if let Some(v) = val {
        write!(w, "{v}")?;
    }
    Ok(())
}

fn write_csv_cell(w: &mut impl Write, s: &str) -> std::io::Result<()> {
    if s.contains([',', '"', '\n', '\r']) {
        w.write_all(b"\"")?;
        for b in s.bytes() {
            if b == b'"' {
                w.write_all(b"\"\"")?;
            } else {
                w.write_all(&[b])?;
            }
        }
        w.write_all(b"\"")
    } else {
        w.write_all(s.as_bytes())
    }
}

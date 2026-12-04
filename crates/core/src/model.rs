//! Core data model matching cclib attribute names and units.

use std::collections::BTreeMap;
use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::constants::ev_to_hartree;
use crate::elements::hill_formula;

/// Supported quantum chemistry software packages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Package {
    Gaussian,
    Orca,
}

impl Package {
    pub fn as_str(&self) -> &'static str {
        match self {
            Package::Gaussian => "Gaussian",
            Package::Orca => "ORCA",
        }
    }
}

impl fmt::Display for Package {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Package {
    type Err = KohnError;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "gaussian" | "g09" | "g16" | "g03" => Ok(Package::Gaussian),
            "orca" => Ok(Package::Orca),
            other => Err(KohnError::UnknownFormat(format!(
                "unsupported package '{other}' (expected 'gaussian' or 'orca')"
            ))),
        }
    }
}

/// Non-fatal parsing diagnostic collected while reading a log file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParseWarning {
    pub line: Option<usize>,
    pub message: String,
}

impl ParseWarning {
    pub fn new(line: Option<usize>, message: impl Into<String>) -> Self {
        Self {
            line,
            message: message.into(),
        }
    }
}

/// Top-level error type for parsing and export operations.
#[derive(Debug, Error)]
pub enum KohnError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("could not detect quantum chemistry log format: {0}")]
    UnknownFormat(String),

    #[error("parse error: {0}")]
    Parse(String),

    #[error("export error: {0}")]
    Export(String),
}

pub type Result<T> = std::result::Result<T, KohnError>;

/// Standardized calculation result extracted from a quantum chemistry log file.
///
/// Field names and units mirror `cclib` conventions:
/// - `scfenergies`, `mpenergies`, `ccenergies`, `moenergies`: eV
/// - `atomcoords`: Angstroms, shape `[nsteps][natom][3]`
/// - `grads`: Hartree / Bohr, shape `[nsteps][natom][3]`
/// - `zpve`, `enthalpy`, `freeenergy`: Hartree / particle
/// - `entropy`: Hartree / (particle * K)
/// - `temperature`: Kelvin; `pressure`: atm
/// - `dipole`: Debye (`[dx, dy, dz]`)
/// - `vibfreqs`: cm^-1; `vibirs`: km/mol; `vibdisps`: delta Angstroms `[nmodes][natom][3]`
/// - `etenergies`: cm^-1; `etoscs`: dimensionless
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalcData {
    pub source_path: Option<String>,
    pub package: Package,
    pub package_version: Option<String>,
    pub success: bool,
    pub optdone: Option<bool>,
    pub wall_time_s: Option<f64>,
    pub functional: Option<String>,
    pub basis_set: Option<String>,

    pub charge: Option<i32>,
    pub mult: Option<i32>,
    pub natom: Option<usize>,
    pub nbasis: Option<usize>,
    pub nmo: Option<usize>,

    pub atomnos: Option<Vec<i32>>,
    pub atomcoords: Option<Vec<Vec<[f64; 3]>>>,
    pub grads: Option<Vec<Vec<[f64; 3]>>>,

    pub scfenergies: Option<Vec<f64>>,
    pub mpenergies: Option<Vec<Vec<f64>>>,
    pub ccenergies: Option<Vec<f64>>,

    pub zpve: Option<f64>,
    pub enthalpy: Option<f64>,
    pub freeenergy: Option<f64>,
    pub entropy: Option<f64>,
    pub temperature: Option<f64>,
    pub pressure: Option<f64>,

    pub moenergies: Option<Vec<Vec<f64>>>,
    pub homos: Option<Vec<i32>>,

    pub atomcharges: BTreeMap<String, Vec<f64>>,
    pub dipole: Option<[f64; 3]>,

    pub vibfreqs: Option<Vec<f64>>,
    pub vibirs: Option<Vec<f64>>,
    pub vibdisps: Option<Vec<Vec<[f64; 3]>>>,

    pub etenergies: Option<Vec<f64>>,
    pub etoscs: Option<Vec<f64>>,

    pub warnings: Vec<ParseWarning>,
}

impl CalcData {
    pub fn new(package: Package) -> Self {
        Self {
            source_path: None,
            package,
            package_version: None,
            success: false,
            optdone: None,
            wall_time_s: None,
            functional: None,
            basis_set: None,
            charge: None,
            mult: None,
            natom: None,
            nbasis: None,
            nmo: None,
            atomnos: None,
            atomcoords: None,
            grads: None,
            scfenergies: None,
            mpenergies: None,
            ccenergies: None,
            zpve: None,
            enthalpy: None,
            freeenergy: None,
            entropy: None,
            temperature: None,
            pressure: None,
            moenergies: None,
            homos: None,
            atomcharges: BTreeMap::new(),
            dipole: None,
            vibfreqs: None,
            vibirs: None,
            vibdisps: None,
            etenergies: None,
            etoscs: None,
            warnings: Vec::new(),
        }
    }

    /// Molecular formula in Hill notation (e.g., `C6H6`, `H2O`).
    pub fn formula(&self) -> Option<String> {
        let atomnos = self.atomnos.as_deref()?;
        if atomnos.is_empty() {
            return None;
        }
        Some(hill_formula(atomnos))
    }

    /// Number of geometry frames parsed.
    pub fn nsteps(&self) -> usize {
        self.atomcoords.as_ref().map_or(0, Vec::len)
    }

    /// Final SCF energy in eV.
    pub fn final_energy_ev(&self) -> Option<f64> {
        self.scfenergies.as_ref()?.last().copied()
    }

    /// Final SCF energy in Hartrees.
    pub fn final_energy_ha(&self) -> Option<f64> {
        self.final_energy_ev().map(ev_to_hartree)
    }

    /// Final Cartesian coordinates in Angstroms.
    pub fn final_coords(&self) -> Option<&[[f64; 3]]> {
        self.atomcoords.as_ref()?.last().map(Vec::as_slice)
    }

    /// Final Cartesian gradients in Hartree / Bohr.
    pub fn final_grads(&self) -> Option<&[[f64; 3]]> {
        self.grads.as_ref()?.last().map(Vec::as_slice)
    }

    /// Minimum HOMO-LUMO gap across spin channels in eV.
    pub fn homo_lumo_gap_ev(&self) -> Option<f64> {
        let mo = self.moenergies.as_ref()?;
        let homos = self.homos.as_ref()?;
        let mut min_gap: Option<f64> = None;

        for (energies, &homo_idx) in mo.iter().zip(homos.iter()) {
            if homo_idx < 0 {
                continue;
            }
            let h = homo_idx as usize;
            let l = h + 1;
            if l < energies.len() {
                let gap = energies[l] - energies[h];
                min_gap = Some(match min_gap {
                    Some(prev) => prev.min(gap),
                    None => gap,
                });
            }
        }
        min_gap
    }

    /// Total electric dipole moment magnitude in Debye.
    pub fn dipole_magnitude(&self) -> Option<f64> {
        let [x, y, z] = self.dipole?;
        Some((x * x + y * y + z * z).sqrt())
    }

    /// Lowest vibrational frequency in cm^-1.
    pub fn min_vibfreq(&self) -> Option<f64> {
        self.vibfreqs
            .as_ref()?
            .iter()
            .copied()
            .reduce(f64::min)
    }

    /// Number of imaginary (negative) vibrational frequencies.
    pub fn num_imaginary_freqs(&self) -> Option<usize> {
        let freqs = self.vibfreqs.as_ref()?;
        Some(freqs.iter().filter(|&&f| f < 0.0).count())
    }
}

/// Outcome of parsing a single file in a batch run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchEntry {
    pub path: String,
    pub data: Option<CalcData>,
    pub error: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derived_helpers_compute_expected_values() {
        let mut calc = CalcData::new(Package::Gaussian);
        calc.atomnos = Some(vec![8, 1, 1]);
        calc.scfenergies = Some(vec![-2050.0, -2051.5]);
        calc.moenergies = Some(vec![vec![-10.0, -5.0, 2.5, 4.0]]);
        calc.homos = Some(vec![1]);
        calc.dipole = Some([0.0, 3.0, 4.0]);
        calc.vibfreqs = Some(vec![-120.5, 1600.0, 3700.0]);

        assert_eq!(calc.formula().as_deref(), Some("H2O"));
        assert_eq!(calc.final_energy_ev(), Some(-2051.5));
        assert!((calc.homo_lumo_gap_ev().unwrap() - 7.5).abs() < 1e-12);
        assert!((calc.dipole_magnitude().unwrap() - 5.0).abs() < 1e-12);
        assert_eq!(calc.num_imaginary_freqs(), Some(1));
        assert_eq!(calc.min_vibfreq(), Some(-120.5));
    }
}

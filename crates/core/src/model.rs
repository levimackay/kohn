//! Core data model matching cclib attribute names and units, extended for periodic & ML workflows.

use std::collections::BTreeMap;
use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::constants::{ev_to_hartree, HA_BOHR_TO_EV_ANG};
use crate::elements::{hill_formula, molecular_weight};

/// Supported quantum chemistry and materials-science software packages / formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Package {
    Gaussian,
    Orca,
    QChem,
    Psi4,
    Xtb,
    Fchk,
    Vasp,
}

impl Package {
    pub fn as_str(&self) -> &'static str {
        match self {
            Package::Gaussian => "Gaussian",
            Package::Orca => "ORCA",
            Package::QChem => "Q-Chem",
            Package::Psi4 => "Psi4",
            Package::Xtb => "xTB",
            Package::Fchk => "FChk",
            Package::Vasp => "VASP",
        }
    }

    /// Sign factor converting `CalcData::grads` (matching cclib convention) into true physical
    /// forces `F = -dE/dR`.
    ///
    /// Gaussian and VASP store forces (`-dE/dR`) directly, whereas ORCA, Q-Chem, Psi4, xTB, and
    /// FChk store Cartesian gradients (`+dE/dR`).
    #[inline]
    pub fn grads_to_force_sign(&self) -> f64 {
        match self {
            Package::Gaussian | Package::Vasp => 1.0,
            Package::Orca | Package::QChem | Package::Psi4 | Package::Xtb | Package::Fchk => -1.0,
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
            "qchem" | "q-chem" => Ok(Package::QChem),
            "psi4" | "psi" => Ok(Package::Psi4),
            "xtb" | "gfn2-xtb" => Ok(Package::Xtb),
            "fchk" | "fch" => Ok(Package::Fchk),
            "vasp" | "outcar" | "vasprun" => Ok(Package::Vasp),
            other => Err(KohnError::UnknownFormat(format!(
                "unsupported package '{other}' (expected gaussian, orca, qchem, psi4, xtb, fchk, or vasp)"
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

/// Standardized calculation result extracted from a quantum chemistry or solid-state log file.
///
/// Field names and units mirror `cclib` conventions:
/// - `scfenergies`, `mpenergies`, `ccenergies`, `moenergies`, `fermi_energy_ev`, `band_gap_ev`: eV
/// - `atomcoords`, `cell`, `cells`: Angstroms (`atomcoords` shape `[nsteps][natom][3]`)
/// - `grads`: Hartree / Bohr, shape `[nsteps][natom][3]` (matching cclib sign per package; use
///   [`CalcData::forces_ev_ang`] for physically uniform forces `F = -dE/dR` in eV / Angstrom)
/// - `stress`: kBar, Voigt order `[xx, yy, zz, xy, yz, xz]` per step (VASP)
/// - `zpve`, `enthalpy`, `freeenergy`: Hartree / particle
/// - `entropy`: Hartree / (particle * K)
/// - `temperature`: Kelvin; `pressure`: atm
/// - `dipole`: Debye (`[dx, dy, dz]`)
/// - `vibfreqs`: cm^-1; `vibirs`: km/mol; `vibramans`: A^4/amu; `vibdisps`: delta Angstroms
/// - `etenergies`: cm^-1; `etoscs`: dimensionless; `etrotats`: 10^-40 erg*esu*cm/Gauss
/// - `polarizability`: Bohr^3 (3x3 tensor); `nmr_shielding`: ppm (per atom)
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
    pub solvent_model: Option<String>,
    pub solvent: Option<String>,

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
    pub s2: Option<f64>,
    pub s2_after: Option<f64>,

    pub atomcharges: BTreeMap<String, Vec<f64>>,
    pub dipole: Option<[f64; 3]>,
    pub polarizability: Option<[[f64; 3]; 3]>,
    pub nmr_shielding: Option<Vec<f64>>,

    pub vibfreqs: Option<Vec<f64>>,
    pub vibirs: Option<Vec<f64>>,
    pub vibramans: Option<Vec<f64>>,
    pub vibdisps: Option<Vec<Vec<[f64; 3]>>>,

    pub etenergies: Option<Vec<f64>>,
    pub etoscs: Option<Vec<f64>>,
    pub etrotats: Option<Vec<f64>>,

    pub cell: Option<[[f64; 3]; 3]>,
    pub cells: Option<Vec<[[f64; 3]; 3]>>,
    pub stress: Option<Vec<[f64; 6]>>,
    pub fermi_energy_ev: Option<f64>,
    pub band_gap_ev: Option<f64>,
    pub total_magnetization: Option<f64>,

    pub scf_cycles: Option<Vec<usize>>,
    pub geovalues: Option<Vec<[f64; 4]>>,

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
            solvent_model: None,
            solvent: None,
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
            s2: None,
            s2_after: None,
            atomcharges: BTreeMap::new(),
            dipole: None,
            polarizability: None,
            nmr_shielding: None,
            vibfreqs: None,
            vibirs: None,
            vibramans: None,
            vibdisps: None,
            etenergies: None,
            etoscs: None,
            etrotats: None,
            cell: None,
            cells: None,
            stress: None,
            fermi_energy_ev: None,
            band_gap_ev: None,
            total_magnetization: None,
            scf_cycles: None,
            geovalues: None,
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

    /// Total molecular weight in Da (g/mol).
    pub fn molecular_weight(&self) -> Option<f64> {
        let atomnos = self.atomnos.as_deref()?;
        if atomnos.is_empty() {
            return None;
        }
        Some(molecular_weight(atomnos))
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

    /// Final Cartesian gradients/forces in Hartree / Bohr (matching cclib sign per package).
    pub fn final_grads(&self) -> Option<&[[f64; 3]]> {
        self.grads.as_ref()?.last().map(Vec::as_slice)
    }

    /// Per-step physical forces `F = -dE/dR` in eV / Angstrom, sign-normalized across all packages.
    pub fn forces_ev_ang(&self) -> Option<Vec<Vec<[f64; 3]>>> {
        let grads = self.grads.as_ref()?;
        let factor = self.package.grads_to_force_sign() * HA_BOHR_TO_EV_ANG;
        Some(
            grads
                .iter()
                .map(|frame| {
                    frame
                        .iter()
                        .map(|&[x, y, z]| [x * factor, y * factor, z * factor])
                        .collect()
                })
                .collect(),
        )
    }

    /// Final lattice cell vectors (Angstroms, row-major `[a, b, c]`) for periodic systems.
    pub fn final_cell(&self) -> Option<[[f64; 3]; 3]> {
        self.cells
            .as_ref()
            .and_then(|c| c.last().copied())
            .or(self.cell)
    }

    /// Final stress tensor in kBar (Voigt `[xx, yy, zz, xy, yz, xz]`) for periodic systems.
    pub fn final_stress(&self) -> Option<[f64; 6]> {
        self.stress.as_ref()?.last().copied()
    }

    /// Minimum HOMO-LUMO gap across spin channels in eV.
    pub fn homo_lumo_gap_ev(&self) -> Option<f64> {
        if let Some(bg) = self.band_gap_ev {
            return Some(bg);
        }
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

    /// Ideal spin-squared expectation value `S(S+1)` derived from spin multiplicity.
    pub fn expected_s2(&self) -> Option<f64> {
        let m = self.mult?;
        if m < 1 {
            return None;
        }
        let s = (m - 1) as f64 * 0.5;
        Some(s * (s + 1.0))
    }

    /// Absolute spin contamination `|<S^2> - S(S+1)|`.
    pub fn s2_deviation(&self) -> Option<f64> {
        let s2 = self.s2?;
        let ideal = self.expected_s2()?;
        Some((s2 - ideal).abs())
    }

    /// Total electric dipole moment magnitude in Debye.
    pub fn dipole_magnitude(&self) -> Option<f64> {
        let [x, y, z] = self.dipole?;
        Some((x * x + y * y + z * z).sqrt())
    }

    /// Isotropic static polarizability `(alpha_xx + alpha_yy + alpha_zz) / 3` in Bohr^3.
    pub fn isotropic_polarizability(&self) -> Option<f64> {
        let p = self.polarizability?;
        Some((p[0][0] + p[1][1] + p[2][2]) / 3.0)
    }

    /// Lowest vibrational frequency in cm^-1.
    pub fn min_vibfreq(&self) -> Option<f64> {
        self.vibfreqs.as_ref()?.iter().copied().reduce(f64::min)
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
        calc.mult = Some(2);
        calc.s2 = Some(0.81);
        calc.scfenergies = Some(vec![-2050.0, -2051.5]);
        calc.moenergies = Some(vec![vec![-10.0, -5.0, 2.5, 4.0]]);
        calc.homos = Some(vec![1]);
        calc.dipole = Some([0.0, 3.0, 4.0]);
        calc.vibfreqs = Some(vec![-120.5, 1600.0, 3700.0]);

        assert_eq!(calc.formula().as_deref(), Some("H2O"));
        assert_eq!(calc.final_energy_ev(), Some(-2051.5));
        assert!((calc.homo_lumo_gap_ev().unwrap() - 7.5).abs() < 1e-12);
        assert!((calc.dipole_magnitude().unwrap() - 5.0).abs() < 1e-12);
        assert!((calc.expected_s2().unwrap() - 0.75).abs() < 1e-12);
        assert!((calc.s2_deviation().unwrap() - 0.06).abs() < 1e-12);
        assert_eq!(calc.num_imaginary_freqs(), Some(1));
        assert_eq!(calc.min_vibfreq(), Some(-120.5));
    }
}

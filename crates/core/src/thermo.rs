//! Statistical mechanics thermochemistry: RRHO, Grimme quasi-RRHO, Boltzmann weighting, and Eyring rates.
//!
//! Implements standard rigid-rotor harmonic-oscillator (RRHO) thermochemistry together with
//! Grimme's quasi-RRHO vibrational entropy interpolation (S. Grimme, *Chem. Eur. J.* **2012**,
//! *18*, 9955-9964), solution standard-state concentration corrections, Boltzmann conformer
//! ensemble averaging, and Eyring transition-state rate constants.

use std::cmp::Ordering;
use std::f64::consts::{LN_2, PI};

use serde::{Deserialize, Serialize};

use crate::constants::{
    hartree_to_ev, hartree_to_kcal, hartree_to_kj, AMU_TO_KG, ATM_TO_PA, CAL_MOL_K_TO_HARTREE_K,
    C_LIGHT_CM_S, HARTREE_TO_JOULE, H_PLANCK_SI, K_B_HARTREE, K_B_SI, R_GAS_SI,
};
use crate::elements::atomic_mass;
use crate::model::{CalcData, KohnError, Result};

/// Conversion factor from `amu * Angstrom^2` to `kg * m^2`.
const AMU_ANG2_TO_KG_M2: f64 = AMU_TO_KG * 1.0e-20;

/// Relative principal-moment threshold below which a polyatomic molecule is treated as linear.
const LINEAR_MOMENT_RATIO_TOL: f64 = 1.0e-6;

/// Absolute principal-moment threshold (amu * Angstrom^2) below which all atoms are coincident.
const ZERO_MOMENT_AMU_ANG2_TOL: f64 = 1.0e-10;

/// Dimensionless reduced frequency `x = h*c*nu / (k_B*T)` above which vibrational thermal energy
/// and entropy are negligibly small (`< 1e-215`) and `exp(x)` would risk floating-point overflow.
const VIB_X_OVERFLOW_CUTOFF: f64 = 500.0;

/// Options controlling statistical mechanics thermochemistry calculations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThermoOptions {
    /// Temperature in Kelvin (default: `298.15`).
    pub temperature_k: f64,
    /// Ideal-gas reference pressure in atmospheres (default: `1.0`).
    pub pressure_atm: f64,
    /// Optional solution standard-state concentration in mol/L (M).
    ///
    /// When `Some(c)`, applies the standard-state correction
    /// `dG_conc = k_B * T * ln(1000 * c * R * T / P_Pa)` (e.g. `+1.894 kcal/mol`
    /// for 1 atm -> 1 M at 298.15 K) to `gibbs_rrho_ha` and `gibbs_qrrho_ha`.
    pub concentration_m: Option<f64>,
    /// Grimme quasi-RRHO cutoff frequency `omega_0` in cm^-1 (default: `100.0`).
    ///
    /// Set to `0.0` for pure RRHO (`s_vib_qrrho_ha_k == s_vib_rrho_ha_k`).
    pub qrrho_cutoff_cm1: f64,
    /// Multiplicative harmonic vibrational frequency scaling factor (default: `1.0`).
    pub freq_scale: f64,
    /// Rotational symmetry number `sigma` (default: `1`).
    pub symmetry_number: usize,
    /// Grimme average molecular moment of inertia `B_av` in kg*m^2 (default: `1.0e-44`).
    pub b_av_kg_m2: f64,
    /// Lower frequency cutoff in cm^-1 (default: `0.0`). Frequencies `<= imag_cutoff_cm1`
    /// are excluded unless rescued by `invert_imag_above_cm1`.
    pub imag_cutoff_cm1: f64,
    /// Optional threshold in cm^-1 for inverting small imaginary modes into positive modes.
    ///
    /// When `Some(thresh)`, negative frequencies `nu` satisfying `-thresh.abs() < nu < 0.0`
    /// are inverted to `-nu` before applying `imag_cutoff_cm1` and `freq_scale`.
    pub invert_imag_above_cm1: Option<f64>,
}

impl Default for ThermoOptions {
    fn default() -> Self {
        Self {
            temperature_k: 298.15,
            pressure_atm: 1.0,
            concentration_m: None,
            qrrho_cutoff_cm1: 100.0,
            freq_scale: 1.0,
            symmetry_number: 1,
            b_av_kg_m2: 1.0e-44,
            imag_cutoff_cm1: 0.0,
            invert_imag_above_cm1: None,
        }
    }
}

impl ThermoOptions {
    fn validate(&self) -> Result<()> {
        if !self.temperature_k.is_finite() || self.temperature_k <= 0.0 {
            return Err(KohnError::Parse(format!(
                "temperature_k must be finite and > 0 (got {})",
                self.temperature_k
            )));
        }
        if !self.pressure_atm.is_finite() || self.pressure_atm <= 0.0 {
            return Err(KohnError::Parse(format!(
                "pressure_atm must be finite and > 0 (got {})",
                self.pressure_atm
            )));
        }
        if let Some(c) = self.concentration_m {
            if !c.is_finite() || c <= 0.0 {
                return Err(KohnError::Parse(format!(
                    "concentration_m must be finite and > 0 (got {c})"
                )));
            }
        }
        if !self.qrrho_cutoff_cm1.is_finite() || self.qrrho_cutoff_cm1 < 0.0 {
            return Err(KohnError::Parse(format!(
                "qrrho_cutoff_cm1 must be finite and >= 0 (got {})",
                self.qrrho_cutoff_cm1
            )));
        }
        if !self.freq_scale.is_finite() || self.freq_scale <= 0.0 {
            return Err(KohnError::Parse(format!(
                "freq_scale must be finite and > 0 (got {})",
                self.freq_scale
            )));
        }
        if self.symmetry_number == 0 {
            return Err(KohnError::Parse(
                "symmetry_number must be >= 1 (got 0)".to_string(),
            ));
        }
        if self.qrrho_cutoff_cm1 > 0.0 && (!self.b_av_kg_m2.is_finite() || self.b_av_kg_m2 <= 0.0) {
            return Err(KohnError::Parse(format!(
                "b_av_kg_m2 must be finite and > 0 (got {})",
                self.b_av_kg_m2
            )));
        }
        if !self.imag_cutoff_cm1.is_finite() {
            return Err(KohnError::Parse(format!(
                "imag_cutoff_cm1 must be finite (got {})",
                self.imag_cutoff_cm1
            )));
        }
        if let Some(thresh) = self.invert_imag_above_cm1 {
            if !thresh.is_finite() {
                return Err(KohnError::Parse(format!(
                    "invert_imag_above_cm1 must be finite (got {thresh})"
                )));
            }
        }
        Ok(())
    }

    /// Standard-state concentration free-energy shift in Hartree:
    /// `dG_conc = k_B * T * ln(1000 * c * R * T / P_Pa)`.
    pub fn conc_correction_ha(&self) -> f64 {
        match self.concentration_m {
            Some(c) if c > 0.0 => {
                let p_pa = self.pressure_atm * ATM_TO_PA;
                let ratio = (1000.0 * c * R_GAS_SI * self.temperature_k) / p_pa;
                K_B_HARTREE * self.temperature_k * ratio.ln()
            }
            _ => 0.0,
        }
    }
}

/// Rotational geometry classification derived from principal moments of inertia.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RotorKind {
    Monatomic,
    Linear,
    Nonlinear,
}

/// Complete statistical mechanics thermochemistry breakdown in atomic units (Hartree, Hartree/K).
///
/// Relationships:
/// - `enthalpy_ha = e_elec_ha + zpve_ha + h_trans_ha + h_rot_ha + h_vib_ha`
/// - `entropy_rrho_ha_k = s_trans_ha_k + s_rot_ha_k + s_elec_ha_k + s_vib_rrho_ha_k`
/// - `entropy_qrrho_ha_k = s_trans_ha_k + s_rot_ha_k + s_elec_ha_k + s_vib_qrrho_ha_k`
/// - `gibbs_rrho_ha = enthalpy_ha - temperature_k * entropy_rrho_ha_k + conc_correction_ha`
/// - `gibbs_qrrho_ha = enthalpy_ha - temperature_k * entropy_qrrho_ha_k + conc_correction_ha`
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThermoResult {
    pub temperature_k: f64,
    pub pressure_atm: f64,
    pub concentration_m: Option<f64>,
    pub qrrho_cutoff_cm1: f64,
    pub freq_scale: f64,
    pub symmetry_number: usize,
    pub n_atoms: usize,
    pub molecular_mass_amu: f64,
    pub rotor_kind: RotorKind,
    /// Principal moments of inertia sorted ascending `[I_0, I_1, I_2]` in kg*m^2.
    pub moments_of_inertia_kg_m2: [f64; 3],
    /// Principal rotational temperatures in K matching `moments_of_inertia_kg_m2` (`0.0` for zero moments).
    pub rotational_temperatures_k: [f64; 3],
    pub n_real_modes: usize,
    pub n_imag_modes_skipped: usize,
    pub n_imag_modes_inverted: usize,

    pub e_elec_ha: f64,
    pub zpve_ha: f64,
    pub h_trans_ha: f64,
    pub h_rot_ha: f64,
    /// Thermal vibrational enthalpy above ZPVE: `sum_i h*c*nu_i / (exp(x_i) - 1)`.
    pub h_vib_ha: f64,

    pub s_trans_ha_k: f64,
    pub s_rot_ha_k: f64,
    pub s_elec_ha_k: f64,
    pub s_vib_rrho_ha_k: f64,
    pub s_vib_qrrho_ha_k: f64,

    pub enthalpy_ha: f64,
    pub entropy_rrho_ha_k: f64,
    pub entropy_qrrho_ha_k: f64,
    pub conc_correction_ha: f64,
    pub gibbs_rrho_ha: f64,
    pub gibbs_qrrho_ha: f64,
}

impl ThermoResult {
    /// Total thermal correction to enthalpy (`H - E_elec`) in Hartree.
    #[inline]
    pub fn thermal_correction_enthalpy_ha(&self) -> f64 {
        self.enthalpy_ha - self.e_elec_ha
    }

    /// Total RRHO thermal correction to Gibbs free energy (`G_RRHO - E_elec`) in Hartree.
    #[inline]
    pub fn thermal_correction_gibbs_rrho_ha(&self) -> f64 {
        self.gibbs_rrho_ha - self.e_elec_ha
    }

    /// Total Grimme qRRHO thermal correction to Gibbs free energy (`G_qRRHO - E_elec`) in Hartree.
    #[inline]
    pub fn thermal_correction_gibbs_qrrho_ha(&self) -> f64 {
        self.gibbs_qrrho_ha - self.e_elec_ha
    }

    /// Total RRHO entropy in cal / (mol * K).
    #[inline]
    pub fn entropy_rrho_cal_mol_k(&self) -> f64 {
        self.entropy_rrho_ha_k / CAL_MOL_K_TO_HARTREE_K
    }

    /// Total Grimme qRRHO entropy in cal / (mol * K).
    #[inline]
    pub fn entropy_qrrho_cal_mol_k(&self) -> f64 {
        self.entropy_qrrho_ha_k / CAL_MOL_K_TO_HARTREE_K
    }
}

/// Compute RRHO and Grimme quasi-RRHO thermochemistry directly from a parsed [`CalcData`].
///
/// Requires `atomnos`, `final_coords()`, `final_energy_ha()`, and (for polyatomic species)
/// `vibfreqs`. Spin multiplicity defaults to `1` if `calc.mult` is `None`.
pub fn compute_thermo(calc: &CalcData, opts: &ThermoOptions) -> Result<ThermoResult> {
    opts.validate()?;

    let atomnos = calc
        .atomnos
        .as_deref()
        .filter(|a| !a.is_empty())
        .ok_or_else(|| KohnError::Parse("missing atomnos for thermochemistry".to_string()))?;

    let coords = calc.final_coords().ok_or_else(|| {
        KohnError::Parse("missing final coordinates for thermochemistry".to_string())
    })?;

    if atomnos.len() != coords.len() {
        return Err(KohnError::Parse(format!(
            "atomnos length ({}) does not match final coordinates length ({})",
            atomnos.len(),
            coords.len()
        )));
    }

    let e_elec_ha = calc.final_energy_ha().ok_or_else(|| {
        KohnError::Parse("missing electronic energy (scfenergies) for thermochemistry".to_string())
    })?;

    if !e_elec_ha.is_finite() {
        return Err(KohnError::Parse(format!(
            "non-finite electronic energy: {e_elec_ha}"
        )));
    }

    let mult = match calc.mult {
        Some(m) if m >= 1 => m as usize,
        Some(m) => {
            return Err(KohnError::Parse(format!(
                "spin multiplicity must be >= 1 (got {m})"
            )));
        }
        None => 1,
    };

    // Count real (non-ghost) atoms and compute total mass.
    let mut n_real_atoms = 0usize;
    let mut mass_amu = 0.0f64;
    for (&z, c) in atomnos.iter().zip(coords.iter()) {
        if !c.iter().all(|v| v.is_finite()) {
            return Err(KohnError::Parse(
                "non-finite atomic coordinate in geometry".to_string(),
            ));
        }
        let m = atomic_mass(z);
        if m > 0.0 {
            n_real_atoms += 1;
            mass_amu += m;
        }
    }

    if n_real_atoms == 0 || mass_amu <= 0.0 {
        return Err(KohnError::Parse(
            "molecule has zero positive-mass atoms".to_string(),
        ));
    }

    let freqs: &[f64] = match calc.vibfreqs.as_deref() {
        Some(f) => f,
        None if n_real_atoms == 1 => &[],
        None => {
            return Err(KohnError::Parse(
                "missing vibrational frequencies (vibfreqs) for polyatomic thermochemistry"
                    .to_string(),
            ));
        }
    };

    let t = opts.temperature_k;
    let p_pa = opts.pressure_atm * ATM_TO_PA;

    // 1. Translation (ideal gas + Sackur-Tetrode).
    let mass_kg = mass_amu * AMU_TO_KG;
    let h_trans_ha = 2.5 * K_B_HARTREE * t;
    let thermal_factor = (2.0 * PI * mass_kg * K_B_SI * t) / (H_PLANCK_SI * H_PLANCK_SI);
    let q_trans = thermal_factor.powf(1.5) * (K_B_SI * t / p_pa);
    let s_trans_ha_k = K_B_HARTREE * (q_trans.ln() + 2.5);

    // 2. Rotation (exact 3x3 inertia tensor diagonalized by symmetric Jacobi).
    let inertia_amu_ang2 = principal_moments_amu_ang2(atomnos, coords, mass_amu);
    let moments_kg_m2 = [
        inertia_amu_ang2[0] * AMU_ANG2_TO_KG_M2,
        inertia_amu_ang2[1] * AMU_ANG2_TO_KG_M2,
        inertia_amu_ang2[2] * AMU_ANG2_TO_KG_M2,
    ];

    let rot_temp_from_i = |i_kg_m2: f64| -> f64 {
        if i_kg_m2 > 0.0 {
            (H_PLANCK_SI * H_PLANCK_SI) / (8.0 * PI * PI * i_kg_m2 * K_B_SI)
        } else {
            0.0
        }
    };

    let sigma = opts.symmetry_number as f64;
    let (rotor_kind, rotational_temperatures_k, h_rot_ha, s_rot_ha_k) =
        if n_real_atoms == 1 || inertia_amu_ang2[2] <= ZERO_MOMENT_AMU_ANG2_TOL {
            (RotorKind::Monatomic, [0.0, 0.0, 0.0], 0.0, 0.0)
        } else if inertia_amu_ang2[0] / inertia_amu_ang2[2] < LINEAR_MOMENT_RATIO_TOL {
            let i_lin = 0.5 * (moments_kg_m2[1] + moments_kg_m2[2]);
            let theta = rot_temp_from_i(i_lin);
            let q_rot = t / (sigma * theta);
            let h_rot = K_B_HARTREE * t;
            let s_rot = K_B_HARTREE * (q_rot.ln() + 1.0);
            (RotorKind::Linear, [0.0, theta, theta], h_rot, s_rot)
        } else {
            let th0 = rot_temp_from_i(moments_kg_m2[0]);
            let th1 = rot_temp_from_i(moments_kg_m2[1]);
            let th2 = rot_temp_from_i(moments_kg_m2[2]);
            let q_rot = (PI.sqrt() / sigma) * ((t * t * t) / (th0 * th1 * th2)).sqrt();
            let h_rot = 1.5 * K_B_HARTREE * t;
            let s_rot = K_B_HARTREE * (q_rot.ln() + 1.5);
            (RotorKind::Nonlinear, [th0, th1, th2], h_rot, s_rot)
        };

    // 3. Electronic spin entropy.
    let s_elec_ha_k = K_B_HARTREE * (mult as f64).ln();

    // 4. Vibrational ZPVE, thermal enthalpy, RRHO entropy, and Grimme quasi-RRHO entropy.
    let mut zpve_ha = 0.0f64;
    let mut h_vib_ha = 0.0f64;
    let mut s_vib_rrho_ha_k = 0.0f64;
    let mut s_vib_qrrho_ha_k = 0.0f64;
    let mut n_real_modes = 0usize;
    let mut n_imag_modes_skipped = 0usize;
    let mut n_imag_modes_inverted = 0usize;

    let min_cutoff = opts.imag_cutoff_cm1.max(0.0);
    let omega0 = opts.qrrho_cutoff_cm1;
    let b_av = opts.b_av_kg_m2;

    for &raw_freq in freqs {
        if !raw_freq.is_finite() {
            continue;
        }

        let pos_freq = if raw_freq < 0.0 {
            if let Some(thresh) = opts.invert_imag_above_cm1 {
                let candidate = -raw_freq;
                if raw_freq > -thresh.abs() && candidate > min_cutoff {
                    n_imag_modes_inverted += 1;
                    candidate
                } else {
                    n_imag_modes_skipped += 1;
                    continue;
                }
            } else {
                n_imag_modes_skipped += 1;
                continue;
            }
        } else {
            raw_freq
        };

        if pos_freq <= min_cutoff {
            continue;
        }

        let nu = pos_freq * opts.freq_scale;
        if nu <= 0.0 {
            continue;
        }
        n_real_modes += 1;

        let freq_hz = C_LIGHT_CM_S * nu;
        let eps_j = H_PLANCK_SI * freq_hz;
        let eps_ha = eps_j / HARTREE_TO_JOULE;
        let x = eps_j / (K_B_SI * t);

        zpve_ha += 0.5 * eps_ha;

        let (dh_vib, s_rrho) = if x > VIB_X_OVERFLOW_CUTOFF {
            (0.0, 0.0)
        } else {
            let exp_m1 = x.exp_m1();
            let one_minus_exp_neg = -(-x).exp_m1();
            let dh = eps_ha / exp_m1;
            let s = K_B_HARTREE * (x / exp_m1 - one_minus_exp_neg.ln());
            (dh, s)
        };

        h_vib_ha += dh_vib;
        s_vib_rrho_ha_k += s_rrho;

        let s_qrrho = if omega0 > 0.0 {
            let mu = H_PLANCK_SI / (8.0 * PI * PI * freq_hz);
            let mu_eff = (mu * b_av) / (mu + b_av);
            let rot_arg = (8.0 * PI * PI * PI * mu_eff * K_B_SI * t) / (H_PLANCK_SI * H_PLANCK_SI);
            let s_free_rot = K_B_HARTREE * (0.5 + 0.5 * rot_arg.ln());
            let ratio = omega0 / nu;
            let r2 = ratio * ratio;
            let w = 1.0 / (1.0 + r2 * r2);
            w * s_rrho + (1.0 - w) * s_free_rot
        } else {
            s_rrho
        };
        s_vib_qrrho_ha_k += s_qrrho;
    }

    let enthalpy_ha = e_elec_ha + zpve_ha + h_trans_ha + h_rot_ha + h_vib_ha;
    let entropy_rrho_ha_k = s_trans_ha_k + s_rot_ha_k + s_elec_ha_k + s_vib_rrho_ha_k;
    let entropy_qrrho_ha_k = s_trans_ha_k + s_rot_ha_k + s_elec_ha_k + s_vib_qrrho_ha_k;
    let conc_correction_ha = opts.conc_correction_ha();
    let gibbs_rrho_ha = enthalpy_ha - t * entropy_rrho_ha_k + conc_correction_ha;
    let gibbs_qrrho_ha = enthalpy_ha - t * entropy_qrrho_ha_k + conc_correction_ha;

    Ok(ThermoResult {
        temperature_k: t,
        pressure_atm: opts.pressure_atm,
        concentration_m: opts.concentration_m,
        qrrho_cutoff_cm1: omega0,
        freq_scale: opts.freq_scale,
        symmetry_number: opts.symmetry_number,
        n_atoms: n_real_atoms,
        molecular_mass_amu: mass_amu,
        rotor_kind,
        moments_of_inertia_kg_m2: moments_kg_m2,
        rotational_temperatures_k,
        n_real_modes,
        n_imag_modes_skipped,
        n_imag_modes_inverted,
        e_elec_ha,
        zpve_ha,
        h_trans_ha,
        h_rot_ha,
        h_vib_ha,
        s_trans_ha_k,
        s_rot_ha_k,
        s_elec_ha_k,
        s_vib_rrho_ha_k,
        s_vib_qrrho_ha_k,
        enthalpy_ha,
        entropy_rrho_ha_k,
        entropy_qrrho_ha_k,
        conc_correction_ha,
        gibbs_rrho_ha,
        gibbs_qrrho_ha,
    })
}

/// Source of the free energy used to rank and weight a conformer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EnergySource {
    Qrrho,
    Rrho,
    ParsedFreeEnergy,
    Electronic,
}

/// Single conformer entry inside a Boltzmann-weighted [`ConformerEnsemble`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConformerEntry {
    pub label: String,
    pub energy_source: EnergySource,
    pub e_ha: f64,
    pub g_ha: f64,
    pub rel_g_kcal: f64,
    pub rel_g_kj: f64,
    pub rel_e_kcal: f64,
    pub weight: f64,
    pub cumulative_weight: f64,
    pub dipole_debye: Option<f64>,
    pub homo_lumo_ev: Option<f64>,
    pub thermo: Option<ThermoResult>,
}

/// Boltzmann-weighted conformer ensemble sorted from lowest to highest free energy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConformerEnsemble {
    pub temperature_k: f64,
    pub conformers: Vec<ConformerEntry>,
    pub avg_e_ha: f64,
    pub avg_g_ha: f64,
    /// Conformational mixing entropy `-k_B * sum_i w_i * ln(w_i)` in Hartree/K.
    pub conformational_entropy_ha_k: f64,
    /// Total ensemble Gibbs free energy `G_min - k_B * T * ln(Z) = avg_g_ha - T * S_conf` in Hartree.
    pub ensemble_g_ha: f64,
    pub avg_dipole_debye: Option<f64>,
    pub avg_homo_lumo_ev: Option<f64>,
}

/// Rank conformers and compute Boltzmann weights and ensemble-averaged properties.
///
/// Uses Grimme qRRHO (or pure RRHO when `qrrho_cutoff_cm1 == 0.0`) whenever full vibrational
/// thermochemistry is available, falling back transparently to parsed `CalcData::freeenergy`
/// or `CalcData::final_energy_ha()` for conformers lacking frequencies.
pub fn boltzmann_ensemble(
    conformers: &[(String, &CalcData)],
    opts: &ThermoOptions,
) -> Result<ConformerEnsemble> {
    opts.validate()?;

    if conformers.is_empty() {
        return Err(KohnError::Parse(
            "cannot compute Boltzmann ensemble of an empty conformer list".to_string(),
        ));
    }

    let conc_corr = opts.conc_correction_ha();
    let mut entries = Vec::with_capacity(conformers.len());

    for (label, calc) in conformers {
        let (energy_source, e_ha, g_ha, thermo) = match compute_thermo(calc, opts) {
            Ok(tr) => {
                let src = if opts.qrrho_cutoff_cm1 > 0.0 {
                    EnergySource::Qrrho
                } else {
                    EnergySource::Rrho
                };
                (src, tr.e_elec_ha, tr.gibbs_qrrho_ha, Some(tr))
            }
            Err(_) => {
                if let Some(g_parsed) = calc.freeenergy.filter(|v| v.is_finite()) {
                    let e_elec = calc
                        .final_energy_ha()
                        .filter(|v| v.is_finite())
                        .unwrap_or(g_parsed);
                    (
                        EnergySource::ParsedFreeEnergy,
                        e_elec,
                        g_parsed + conc_corr,
                        None,
                    )
                } else if let Some(e_elec) = calc.final_energy_ha().filter(|v| v.is_finite()) {
                    (EnergySource::Electronic, e_elec, e_elec + conc_corr, None)
                } else {
                    return Err(KohnError::Parse(format!(
                        "conformer '{label}' has no vibrational thermochemistry, parsed free energy, or electronic energy"
                    )));
                }
            }
        };

        entries.push(ConformerEntry {
            label: label.clone(),
            energy_source,
            e_ha,
            g_ha,
            rel_g_kcal: 0.0,
            rel_g_kj: 0.0,
            rel_e_kcal: 0.0,
            weight: 0.0,
            cumulative_weight: 0.0,
            dipole_debye: calc.dipole_magnitude().filter(|v| v.is_finite()),
            homo_lumo_ev: calc.homo_lumo_gap_ev().filter(|v| v.is_finite()),
            thermo,
        });
    }

    entries.sort_by(|a, b| {
        a.g_ha
            .partial_cmp(&b.g_ha)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.label.cmp(&b.label))
    });

    let g_min = entries[0].g_ha;
    let e_min = entries.iter().map(|c| c.e_ha).fold(f64::INFINITY, f64::min);
    let kbt = K_B_HARTREE * opts.temperature_k;

    let mut unnorm = Vec::with_capacity(entries.len());
    let mut z_sum = 0.0f64;
    for entry in &entries {
        let dg = entry.g_ha - g_min;
        let u = (-dg / kbt).exp();
        unnorm.push(u);
        z_sum += u;
    }

    let mut cum = 0.0f64;
    let mut avg_e_ha = 0.0f64;
    let mut avg_g_ha = 0.0f64;
    let mut s_conf_sum = 0.0f64;
    let mut dip_num = 0.0f64;
    let mut dip_den = 0.0f64;
    let mut gap_num = 0.0f64;
    let mut gap_den = 0.0f64;

    for (entry, u) in entries.iter_mut().zip(unnorm) {
        let w = u / z_sum;
        cum += w;
        let dg_ha = entry.g_ha - g_min;
        let de_ha = entry.e_ha - e_min;

        entry.rel_g_kcal = hartree_to_kcal(dg_ha);
        entry.rel_g_kj = hartree_to_kj(dg_ha);
        entry.rel_e_kcal = hartree_to_kcal(de_ha);
        entry.weight = w;
        entry.cumulative_weight = cum;

        avg_e_ha += w * entry.e_ha;
        avg_g_ha += w * entry.g_ha;
        if w > 0.0 {
            s_conf_sum -= w * w.ln();
        }
        if let Some(d) = entry.dipole_debye {
            dip_num += w * d;
            dip_den += w;
        }
        if let Some(g) = entry.homo_lumo_ev {
            gap_num += w * g;
            gap_den += w;
        }
    }

    if let Some(last) = entries.last_mut() {
        last.cumulative_weight = 1.0;
    }

    let conformational_entropy_ha_k = K_B_HARTREE * s_conf_sum;
    let ensemble_g_ha = g_min - kbt * z_sum.ln();
    let avg_dipole_debye = (dip_den > 0.0).then_some(dip_num / dip_den);
    let avg_homo_lumo_ev = (gap_den > 0.0).then_some(gap_num / gap_den);

    Ok(ConformerEnsemble {
        temperature_k: opts.temperature_k,
        conformers: entries,
        avg_e_ha,
        avg_g_ha,
        conformational_entropy_ha_k,
        ensemble_g_ha,
        avg_dipole_debye,
        avg_homo_lumo_ev,
    })
}

/// Reaction or activation-barrier thermochemistry (products minus reactants).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReactionThermo {
    pub temperature_k: f64,
    pub pressure_atm: f64,
    pub concentration_m: Option<f64>,
    pub is_ts: bool,

    pub delta_e_ha: f64,
    pub delta_e_kcal: f64,
    pub delta_e_kj: f64,
    pub delta_e_ev: f64,

    pub delta_zpve_ha: f64,

    pub delta_h_ha: f64,
    pub delta_h_kcal: f64,
    pub delta_h_kj: f64,
    pub delta_h_ev: f64,

    pub delta_s_rrho_ha_k: f64,
    pub delta_s_qrrho_ha_k: f64,

    pub delta_g_rrho_ha: f64,
    pub delta_g_rrho_kcal: f64,
    pub delta_g_rrho_kj: f64,
    pub delta_g_rrho_ev: f64,

    pub delta_g_qrrho_ha: f64,
    pub delta_g_qrrho_kcal: f64,
    pub delta_g_qrrho_kj: f64,
    pub delta_g_qrrho_ev: f64,

    /// Equilibrium constant `K_eq = exp(-DeltaG_qRRHO / (k_B * T))`.
    pub k_eq: f64,
    /// Eyring transition-state rate constant `k(T) = (k_B*T/h) * exp(-DeltaG_ddagger / (k_B*T))` in s^-1 (only when `is_ts` is `true`).
    pub eyring_rate_s1: Option<f64>,
    /// First-order half-life `t_1/2 = ln(2) / k(T)` in seconds (only when `is_ts` is `true` and finite).
    pub half_life_s: Option<f64>,
}

/// Compute equilibrium constant `K_eq = exp(-delta_g_ha / (k_B * T))`.
#[inline]
pub fn equilibrium_constant(delta_g_ha: f64, temperature_k: f64) -> f64 {
    (-delta_g_ha / (K_B_HARTREE * temperature_k)).exp()
}

/// Compute Eyring transition-state rate constant `k(T) = (k_B * T / h) * exp(-delta_g_ha / (k_B * T))` in s^-1.
#[inline]
pub fn eyring_rate_constant(delta_g_ha: f64, temperature_k: f64) -> f64 {
    let prefactor = (K_B_SI * temperature_k) / H_PLANCK_SI;
    prefactor * equilibrium_constant(delta_g_ha, temperature_k)
}

/// Compute reaction (or activation barrier when `is_ts == true`) thermochemistry for
/// `reactants -> products` using [`compute_thermo`] on each species.
pub fn reaction_thermo(
    reactants: &[&CalcData],
    products: &[&CalcData],
    is_ts: bool,
    opts: &ThermoOptions,
) -> Result<ReactionThermo> {
    opts.validate()?;

    if reactants.is_empty() {
        return Err(KohnError::Parse(
            "reaction_thermo requires at least one reactant".to_string(),
        ));
    }
    if products.is_empty() {
        return Err(KohnError::Parse(
            "reaction_thermo requires at least one product".to_string(),
        ));
    }

    let mut r_e = 0.0;
    let mut r_zpve = 0.0;
    let mut r_h = 0.0;
    let mut r_s_rrho = 0.0;
    let mut r_s_qrrho = 0.0;
    let mut r_g_rrho = 0.0;
    let mut r_g_qrrho = 0.0;

    for calc in reactants {
        let tr = compute_thermo(calc, opts)?;
        r_e += tr.e_elec_ha;
        r_zpve += tr.zpve_ha;
        r_h += tr.enthalpy_ha;
        r_s_rrho += tr.entropy_rrho_ha_k;
        r_s_qrrho += tr.entropy_qrrho_ha_k;
        r_g_rrho += tr.gibbs_rrho_ha;
        r_g_qrrho += tr.gibbs_qrrho_ha;
    }

    let mut p_e = 0.0;
    let mut p_zpve = 0.0;
    let mut p_h = 0.0;
    let mut p_s_rrho = 0.0;
    let mut p_s_qrrho = 0.0;
    let mut p_g_rrho = 0.0;
    let mut p_g_qrrho = 0.0;

    for calc in products {
        let tr = compute_thermo(calc, opts)?;
        p_e += tr.e_elec_ha;
        p_zpve += tr.zpve_ha;
        p_h += tr.enthalpy_ha;
        p_s_rrho += tr.entropy_rrho_ha_k;
        p_s_qrrho += tr.entropy_qrrho_ha_k;
        p_g_rrho += tr.gibbs_rrho_ha;
        p_g_qrrho += tr.gibbs_qrrho_ha;
    }

    let delta_e_ha = p_e - r_e;
    let delta_zpve_ha = p_zpve - r_zpve;
    let delta_h_ha = p_h - r_h;
    let delta_s_rrho_ha_k = p_s_rrho - r_s_rrho;
    let delta_s_qrrho_ha_k = p_s_qrrho - r_s_qrrho;
    let delta_g_rrho_ha = p_g_rrho - r_g_rrho;
    let delta_g_qrrho_ha = p_g_qrrho - r_g_qrrho;

    let k_eq = equilibrium_constant(delta_g_qrrho_ha, opts.temperature_k);
    let (eyring_rate_s1, half_life_s) = if is_ts {
        let rate = eyring_rate_constant(delta_g_qrrho_ha, opts.temperature_k);
        let t_half = if rate > 0.0 && rate.is_finite() {
            let hl = LN_2 / rate;
            hl.is_finite().then_some(hl)
        } else {
            None
        };
        (Some(rate), t_half)
    } else {
        (None, None)
    };

    Ok(ReactionThermo {
        temperature_k: opts.temperature_k,
        pressure_atm: opts.pressure_atm,
        concentration_m: opts.concentration_m,
        is_ts,
        delta_e_ha,
        delta_e_kcal: hartree_to_kcal(delta_e_ha),
        delta_e_kj: hartree_to_kj(delta_e_ha),
        delta_e_ev: hartree_to_ev(delta_e_ha),
        delta_zpve_ha,
        delta_h_ha,
        delta_h_kcal: hartree_to_kcal(delta_h_ha),
        delta_h_kj: hartree_to_kj(delta_h_ha),
        delta_h_ev: hartree_to_ev(delta_h_ha),
        delta_s_rrho_ha_k,
        delta_s_qrrho_ha_k,
        delta_g_rrho_ha,
        delta_g_rrho_kcal: hartree_to_kcal(delta_g_rrho_ha),
        delta_g_rrho_kj: hartree_to_kj(delta_g_rrho_ha),
        delta_g_rrho_ev: hartree_to_ev(delta_g_rrho_ha),
        delta_g_qrrho_ha,
        delta_g_qrrho_kcal: hartree_to_kcal(delta_g_qrrho_ha),
        delta_g_qrrho_kj: hartree_to_kj(delta_g_qrrho_ha),
        delta_g_qrrho_ev: hartree_to_ev(delta_g_qrrho_ha),
        k_eq,
        eyring_rate_s1,
        half_life_s,
    })
}

/// Compute sorted ascending principal moments of inertia `[I_0, I_1, I_2]` in `amu * Angstrom^2`.
fn principal_moments_amu_ang2(atomnos: &[i32], coords: &[[f64; 3]], total_mass: f64) -> [f64; 3] {
    let mut cm = [0.0f64; 3];
    for (&z, c) in atomnos.iter().zip(coords.iter()) {
        let m = atomic_mass(z);
        cm[0] += m * c[0];
        cm[1] += m * c[1];
        cm[2] += m * c[2];
    }
    cm[0] /= total_mass;
    cm[1] /= total_mass;
    cm[2] /= total_mass;

    let mut ixx = 0.0;
    let mut iyy = 0.0;
    let mut izz = 0.0;
    let mut ixy = 0.0;
    let mut ixz = 0.0;
    let mut iyz = 0.0;

    for (&z, c) in atomnos.iter().zip(coords.iter()) {
        let m = atomic_mass(z);
        let dx = c[0] - cm[0];
        let dy = c[1] - cm[1];
        let dz = c[2] - cm[2];
        ixx += m * (dy * dy + dz * dz);
        iyy += m * (dx * dx + dz * dz);
        izz += m * (dx * dx + dy * dy);
        ixy -= m * dx * dy;
        ixz -= m * dx * dz;
        iyz -= m * dy * dz;
    }

    let tensor = [[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]];
    let mut evals = jacobi_eigenvalues_sym3(tensor);
    for e in &mut evals {
        if *e < 0.0 {
            *e = 0.0;
        }
    }
    evals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    evals
}

/// Pure-Rust Jacobi eigenvalue solver for a 3x3 real symmetric matrix.
fn jacobi_eigenvalues_sym3(mut a: [[f64; 3]; 3]) -> [f64; 3] {
    let scale = a[0][0].abs() + a[1][1].abs() + a[2][2].abs();
    let tol = scale * 1.0e-15 + 1.0e-30;

    for _ in 0..100 {
        let mut p = 0;
        let mut q = 1;
        let mut max_off = a[0][1].abs();
        if a[0][2].abs() > max_off {
            max_off = a[0][2].abs();
            p = 0;
            q = 2;
        }
        if a[1][2].abs() > max_off {
            max_off = a[1][2].abs();
            p = 1;
            q = 2;
        }
        if max_off <= tol {
            break;
        }

        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];

        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;

        #[allow(clippy::needless_range_loop)]
        for r in 0..3 {
            if r != p && r != q {
                let arp = a[r][p];
                let arq = a[r][q];
                a[r][p] = c * arp - s * arq;
                a[p][r] = a[r][p];
                a[r][q] = s * arp + c * arq;
                a[q][r] = a[r][q];
            }
        }
    }

    [a[0][0], a[1][1], a[2][2]]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constants::{hartree_to_ev, HARTREE_TO_KCAL_MOL};
    use crate::model::Package;

    fn make_water(e_elec_ha: f64, freqs: Vec<f64>) -> CalcData {
        // Experimental water geometry: r(O-H) = 0.9572 A, angle = 104.52 deg.
        let r = 0.9572;
        let half_angle = (104.52_f64 / 2.0).to_radians();
        let y = r * half_angle.sin();
        let z = r * half_angle.cos();

        let mut calc = CalcData::new(Package::Gaussian);
        calc.atomnos = Some(vec![8, 1, 1]);
        calc.atomcoords = Some(vec![vec![[0.0, 0.0, 0.0], [0.0, y, z], [0.0, -y, z]]]);
        calc.scfenergies = Some(vec![hartree_to_ev(e_elec_ha)]);
        calc.mult = Some(1);
        calc.vibfreqs = Some(freqs);
        calc
    }

    #[test]
    fn water_textbook_thermochemistry_at_298k() {
        let h2o = make_water(-76.40895, vec![1595.0, 3657.0, 3756.0]);
        let opts = ThermoOptions {
            symmetry_number: 2,
            ..ThermoOptions::default()
        };

        let res = compute_thermo(&h2o, &opts).expect("water thermo");
        assert_eq!(res.rotor_kind, RotorKind::Nonlinear);
        assert_eq!(res.n_atoms, 3);
        assert_eq!(res.n_real_modes, 3);
        assert_eq!(res.n_imag_modes_skipped, 0);

        // ZPVE = 0.5 * (1595 + 3657 + 3756) / 219474.631 = 0.0205217 Ha (~12.88 kcal/mol).
        assert!((res.zpve_ha - 0.0205217).abs() < 1e-6);

        // Translational entropy ~ 34.61 cal / (mol * K).
        let s_trans_cal = res.s_trans_ha_k / CAL_MOL_K_TO_HARTREE_K;
        assert!(
            (s_trans_cal - 34.61).abs() < 0.05,
            "s_trans = {s_trans_cal} cal/mol/K"
        );

        // Rotational entropy (sigma = 2) ~ 10.45 cal / (mol * K).
        let s_rot_cal = res.s_rot_ha_k / CAL_MOL_K_TO_HARTREE_K;
        assert!(
            (s_rot_cal - 10.45).abs() < 0.1,
            "s_rot = {s_rot_cal} cal/mol/K"
        );

        // Electronic entropy for singlet = 0.
        assert_eq!(res.s_elec_ha_k, 0.0);

        // Total H = E + ZPVE + 5/2 kT + 3/2 kT + H_vib.
        assert!(
            (res.enthalpy_ha
                - (res.e_elec_ha + res.zpve_ha + res.h_trans_ha + res.h_rot_ha + res.h_vib_ha))
                .abs()
                < 1e-14
        );
        // Total G = H - T*S + dG_conc.
        assert!(
            (res.gibbs_qrrho_ha
                - (res.enthalpy_ha - res.temperature_k * res.entropy_qrrho_ha_k
                    + res.conc_correction_ha))
                .abs()
                < 1e-14
        );
    }

    #[test]
    fn monatomic_and_linear_rotors() {
        // Monatomic Argon (no vibfreqs required).
        let mut ar = CalcData::new(Package::Orca);
        ar.atomnos = Some(vec![18]);
        ar.atomcoords = Some(vec![vec![[1.0, 2.0, 3.0]]]);
        ar.scfenergies = Some(vec![hartree_to_ev(-527.5)]);
        ar.mult = Some(1);
        let ar_res = compute_thermo(&ar, &ThermoOptions::default()).expect("argon thermo");
        assert_eq!(ar_res.rotor_kind, RotorKind::Monatomic);
        assert_eq!(ar_res.h_rot_ha, 0.0);
        assert_eq!(ar_res.s_rot_ha_k, 0.0);
        assert_eq!(ar_res.zpve_ha, 0.0);

        // Linear CO2 tilted off-axis to exercise 3x3 Jacobi diagonalization.
        let d = 1.162 / 3.0_f64.sqrt();
        let mut co2 = CalcData::new(Package::Gaussian);
        co2.atomnos = Some(vec![6, 8, 8]);
        co2.atomcoords = Some(vec![vec![[0.0, 0.0, 0.0], [d, d, d], [-d, -d, -d]]]);
        co2.scfenergies = Some(vec![hartree_to_ev(-188.5)]);
        co2.vibfreqs = Some(vec![667.0, 667.0, 1333.0, 2349.0]);
        let opts = ThermoOptions {
            symmetry_number: 2,
            ..ThermoOptions::default()
        };
        let co2_res = compute_thermo(&co2, &opts).expect("co2 thermo");
        assert_eq!(co2_res.rotor_kind, RotorKind::Linear);
        assert!((co2_res.h_rot_ha - K_B_HARTREE * 298.15).abs() < 1e-15);
        assert!(co2_res.s_rot_ha_k > 0.0);
        // CO2 rotational entropy at 298.15 K (sigma = 2) ~ 13.09 cal / (mol * K).
        let s_rot_cal = co2_res.s_rot_ha_k / CAL_MOL_K_TO_HARTREE_K;
        assert!(
            (s_rot_cal - 13.09).abs() < 0.15,
            "CO2 s_rot = {s_rot_cal} cal/mol/K"
        );
    }

    #[test]
    fn grimme_qrrho_dampens_low_frequency_entropy_explosion() {
        // Compare a molecule with a 5 cm^-1 soft mode under pure RRHO vs Grimme qRRHO.
        let mol = make_water(-76.4, vec![5.0, 1595.0, 3657.0, 3756.0]);

        let qrrho = compute_thermo(&mol, &ThermoOptions::default()).expect("qrrho");
        let pure = compute_thermo(
            &mol,
            &ThermoOptions {
                qrrho_cutoff_cm1: 0.0,
                ..ThermoOptions::default()
            },
        )
        .expect("pure rrho");

        // Pure RRHO gives identical RRHO and qRRHO values when cutoff = 0.
        assert!((pure.s_vib_rrho_ha_k - pure.s_vib_qrrho_ha_k).abs() < 1e-15);
        assert!((pure.gibbs_rrho_ha - pure.gibbs_qrrho_ha).abs() < 1e-15);

        // Grimme qRRHO significantly lowers the entropy on the 5 cm^-1 mode (~9.39 -> ~5.83 cal/mol/K).
        let s_rrho_cal = qrrho.s_vib_rrho_ha_k / CAL_MOL_K_TO_HARTREE_K;
        let s_qrrho_cal = qrrho.s_vib_qrrho_ha_k / CAL_MOL_K_TO_HARTREE_K;
        assert!(
            s_qrrho_cal < s_rrho_cal - 3.0,
            "expected qRRHO ({s_qrrho_cal}) << RRHO ({s_rrho_cal}) for 5 cm^-1 mode"
        );
        // Lower entropy means higher (less negative) Gibbs free energy.
        assert!(qrrho.gibbs_qrrho_ha > qrrho.gibbs_rrho_ha);
    }

    #[test]
    fn standard_state_1atm_to_1m_correction_is_1_89_kcal_mol() {
        let h2o = make_water(-76.4, vec![1595.0, 3657.0, 3756.0]);
        let gas = compute_thermo(&h2o, &ThermoOptions::default()).expect("gas");
        let sol = compute_thermo(
            &h2o,
            &ThermoOptions {
                concentration_m: Some(1.0),
                ..ThermoOptions::default()
            },
        )
        .expect("1M solution");

        let shift_kcal = hartree_to_kcal(sol.conc_correction_ha);
        assert!(
            (shift_kcal - 1.8943).abs() < 0.005,
            "1 atm -> 1 M shift = {shift_kcal} kcal/mol"
        );
        assert!(((sol.gibbs_qrrho_ha - gas.gibbs_qrrho_ha) - sol.conc_correction_ha).abs() < 1e-14);
        assert!((sol.enthalpy_ha - gas.enthalpy_ha).abs() < 1e-14);
    }

    #[test]
    fn imaginary_mode_skipping_and_optional_inversion() {
        let mol = make_water(-76.4, vec![-350.0, -20.0, 1595.0, 3657.0, 3756.0]);
        let skipped = compute_thermo(&mol, &ThermoOptions::default()).expect("skip imag");
        assert_eq!(skipped.n_imag_modes_skipped, 2);
        assert_eq!(skipped.n_imag_modes_inverted, 0);
        assert_eq!(skipped.n_real_modes, 3);

        let inverted = compute_thermo(
            &mol,
            &ThermoOptions {
                invert_imag_above_cm1: Some(-50.0),
                ..ThermoOptions::default()
            },
        )
        .expect("invert small imag");
        assert_eq!(inverted.n_imag_modes_skipped, 1);
        assert_eq!(inverted.n_imag_modes_inverted, 1);
        assert_eq!(inverted.n_real_modes, 4);
    }

    #[test]
    fn boltzmann_ensemble_weights_and_fallback() {
        let mut c1 = make_water(-76.4000, vec![1595.0, 3657.0, 3756.0]);
        c1.dipole = Some([0.0, 0.0, 1.85]);
        c1.moenergies = Some(vec![vec![-10.0, -5.0, 2.0]]);
        c1.homos = Some(vec![1]);

        // Higher energy by ~1.0 kcal/mol.
        let mut c2 = make_water(
            -76.4000 + 1.0 / HARTREE_TO_KCAL_MOL,
            vec![1595.0, 3657.0, 3756.0],
        );
        c2.dipole = Some([0.0, 0.0, 2.50]);
        c2.moenergies = Some(vec![vec![-10.0, -5.0, 3.0]]);
        c2.homos = Some(vec![1]);

        // Conformer 3 lacks frequencies -> falls back to parsed freeenergy (+2.0 kcal/mol above c1).
        let tr1 = compute_thermo(&c1, &ThermoOptions::default()).expect("tr1");
        let mut c3 = CalcData::new(Package::Orca);
        c3.scfenergies = Some(vec![hartree_to_ev(-76.4000 + 2.0 / HARTREE_TO_KCAL_MOL)]);
        c3.freeenergy = Some(tr1.gibbs_qrrho_ha + 2.0 / HARTREE_TO_KCAL_MOL);
        c3.dipole = Some([0.0, 0.0, 3.0]);

        let list = vec![
            ("conf_high".to_string(), &c3),
            ("conf_mid".to_string(), &c2),
            ("conf_low".to_string(), &c1),
        ];
        let ens = boltzmann_ensemble(&list, &ThermoOptions::default()).expect("ensemble");

        assert_eq!(ens.conformers.len(), 3);
        assert_eq!(ens.conformers[0].label, "conf_low");
        assert_eq!(ens.conformers[1].label, "conf_mid");
        assert_eq!(ens.conformers[2].label, "conf_high");
        assert_eq!(ens.conformers[0].energy_source, EnergySource::Qrrho);
        assert_eq!(
            ens.conformers[2].energy_source,
            EnergySource::ParsedFreeEnergy
        );

        let w_sum: f64 = ens.conformers.iter().map(|c| c.weight).sum();
        assert!((w_sum - 1.0).abs() < 1e-14);
        assert!((ens.conformers[2].cumulative_weight - 1.0).abs() < 1e-14);
        assert!(ens.conformers[0].weight > ens.conformers[1].weight);
        assert!(ens.conformers[1].weight > ens.conformers[2].weight);
        assert!((ens.conformers[0].rel_g_kcal).abs() < 1e-12);
        assert!((ens.conformers[1].rel_g_kcal - 1.0).abs() < 1e-9);
        assert!((ens.conformers[2].rel_g_kcal - 2.0).abs() < 1e-9);

        let avg_dip = ens.avg_dipole_debye.expect("dipole avg");
        assert!(avg_dip > 1.85 && avg_dip < 2.50);
        let avg_gap = ens.avg_homo_lumo_ev.expect("gap avg");
        assert!(avg_gap > 7.0 && avg_gap < 8.0);
        assert!(ens.ensemble_g_ha <= ens.conformers[0].g_ha);
    }

    #[test]
    fn reaction_thermo_and_eyring_rate_for_20_kcal_barrier() {
        let reactant = make_water(-76.4000, vec![1595.0, 3657.0, 3756.0]);
        // Construct a TS with the same real modes plus one imaginary mode and +20.0 kcal/mol E_elec.
        let barrier_ha = 20.0 / HARTREE_TO_KCAL_MOL;
        let ts = make_water(-76.4000 + barrier_ha, vec![-450.0, 1595.0, 3657.0, 3756.0]);

        let rxn = reaction_thermo(&[&reactant], &[&ts], true, &ThermoOptions::default())
            .expect("ts barrier");
        assert!(rxn.is_ts);
        assert!((rxn.delta_g_qrrho_kcal - 20.0).abs() < 1e-9);

        // At 298.15 K, a 20.0 kcal/mol Eyring barrier gives k ~ 0.01359 s^-1 and t_1/2 ~ 51.0 s.
        let k = rxn.eyring_rate_s1.expect("eyring rate");
        let t_half = rxn.half_life_s.expect("half life");
        assert!((k - 0.01359).abs() < 1e-4, "Eyring k = {k} s^-1");
        assert!((t_half - 51.01).abs() < 0.5, "Eyring t_1/2 = {t_half} s");

        // Non-TS reaction leaves Eyring fields None and computes K_eq.
        let prod = make_water(
            -76.4000 - 1.0 / HARTREE_TO_KCAL_MOL,
            vec![1595.0, 3657.0, 3756.0],
        );
        let eq = reaction_thermo(&[&reactant], &[&prod], false, &ThermoOptions::default())
            .expect("equilibrium");
        assert!(eq.eyring_rate_s1.is_none());
        assert!(eq.half_life_s.is_none());
        assert!(eq.k_eq > 5.0 && eq.k_eq < 6.0); // exp(1.0 / 0.5925) ~ 5.41
    }

    #[test]
    fn electronic_multiplicity_freq_scaling_and_serialization() {
        let mut radical = make_water(-76.4, vec![1600.0, 3600.0, 3700.0]);
        radical.mult = Some(2);

        let unscaled = compute_thermo(&radical, &ThermoOptions::default()).expect("unscaled");
        let scaled = compute_thermo(
            &radical,
            &ThermoOptions {
                freq_scale: 0.96,
                ..ThermoOptions::default()
            },
        )
        .expect("scaled");

        // Doublet electronic entropy = k_B * ln(2) ~ 1.3774 cal/(mol*K).
        let s_elec_cal = unscaled.s_elec_ha_k / CAL_MOL_K_TO_HARTREE_K;
        assert!((s_elec_cal - 1.3774).abs() < 0.005);

        // ZPVE scales linearly with freq_scale.
        assert!((scaled.zpve_ha - 0.96 * unscaled.zpve_ha).abs() < 1e-14);

        // Ensure JSON serialization succeeds cleanly.
        let json = serde_json::to_string(&scaled).expect("serialize ThermoResult");
        assert!(json.contains("\"gibbs_qrrho_ha\""));
    }
}

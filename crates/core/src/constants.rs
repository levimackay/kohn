//! CODATA 2018 physical constants and unit conversions matching cclib & ASE conventions.

/// 1 Hartree in electronvolts (CODATA 2018).
pub const HARTREE_TO_EV: f64 = 27.211_386_245_988;

/// 1 electronvolt in Hartrees.
pub const EV_TO_HARTREE: f64 = 1.0 / HARTREE_TO_EV;

/// 1 Bohr in Angstroms (CODATA 2018).
pub const BOHR_TO_ANGSTROM: f64 = 0.529_177_210_903;

/// 1 Hartree in kcal/mol (CODATA 2018).
pub const HARTREE_TO_KCAL_MOL: f64 = 627.509_474_063_1;

/// 1 Hartree in kJ/mol (CODATA 2018).
pub const HARTREE_TO_KJ_MOL: f64 = 2_625.499_639_479_9;

/// 1 eV in kcal/mol.
pub const EV_TO_KCAL_MOL: f64 = HARTREE_TO_KCAL_MOL / HARTREE_TO_EV;

/// 1 eV in kJ/mol.
pub const EV_TO_KJ_MOL: f64 = HARTREE_TO_KJ_MOL / HARTREE_TO_EV;

/// 1 electronvolt in reciprocal centimeters (cm^-1).
pub const EV_TO_WAVENUMBER: f64 = 8_065.543_937;

/// 1 Hartree in reciprocal centimeters (cm^-1).
pub const HARTREE_TO_WAVENUMBER: f64 = 219_474.631_363_20;

/// 1 atomic unit of electric dipole moment (e * a0) in Debye.
pub const AU_TO_DEBYE: f64 = 2.541_746_473;

/// 1 cal / (mol * K) in Hartree / (particle * K).
pub const CAL_MOL_K_TO_HARTREE_K: f64 = 1.0 / 627_509.474_063_1;

/// 1 Hartree / Bohr in eV / Angstrom.
pub const HA_BOHR_TO_EV_ANG: f64 = HARTREE_TO_EV / BOHR_TO_ANGSTROM;

/// 1 eV / Angstrom in Hartree / Bohr.
pub const EV_ANG_TO_HA_BOHR: f64 = BOHR_TO_ANGSTROM / HARTREE_TO_EV;

/// 1 kBar in eV / Angstrom^3 (1 eV/A^3 = 1602.176634 kBar).
pub const KBAR_TO_EV_ANG3: f64 = 1.0 / 1_602.176_634;

/// Boltzmann constant in J / K (exact SI 2019).
pub const K_B_SI: f64 = 1.380_649e-23;

/// Planck constant in J * s (exact SI 2019).
pub const H_PLANCK_SI: f64 = 6.626_070_15e-34;

/// Speed of light in m / s (exact SI 2019).
pub const C_LIGHT_SI: f64 = 299_792_458.0;

/// Speed of light in cm / s.
pub const C_LIGHT_CM_S: f64 = 2.997_924_58e10;

/// Avogadro constant in mol^-1 (exact SI 2019).
pub const N_AVOGADRO: f64 = 6.022_140_76e23;

/// Molar gas constant R = k_B * N_A in J / (mol * K).
pub const R_GAS_SI: f64 = K_B_SI * N_AVOGADRO;

/// 1 unified atomic mass unit (Da / amu) in kg (CODATA 2018).
pub const AMU_TO_KG: f64 = 1.660_539_066_60e-27;

/// 1 Hartree in Joules (CODATA 2018).
pub const HARTREE_TO_JOULE: f64 = 4.359_744_722_207_1e-18;

/// Boltzmann constant in Hartree / K.
pub const K_B_HARTREE: f64 = K_B_SI / HARTREE_TO_JOULE;

/// 1 atmosphere in Pascals.
pub const ATM_TO_PA: f64 = 101_325.0;

#[inline]
pub fn hartree_to_ev(val: f64) -> f64 {
    val * HARTREE_TO_EV
}

#[inline]
pub fn ev_to_hartree(val: f64) -> f64 {
    val * EV_TO_HARTREE
}

#[inline]
pub fn hartree_to_kcal(val: f64) -> f64 {
    val * HARTREE_TO_KCAL_MOL
}

#[inline]
pub fn hartree_to_kj(val: f64) -> f64 {
    val * HARTREE_TO_KJ_MOL
}

#[inline]
pub fn bohr_to_angstrom(val: f64) -> f64 {
    val * BOHR_TO_ANGSTROM
}

#[inline]
pub fn ev_to_wavenumber(val: f64) -> f64 {
    val * EV_TO_WAVENUMBER
}

#[inline]
pub fn au_to_debye(val: f64) -> f64 {
    val * AU_TO_DEBYE
}

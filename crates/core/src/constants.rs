//! CODATA physical constants and unit conversions matching cclib conventions.

/// 1 Hartree in electronvolts (CODATA 2018).
pub const HARTREE_TO_EV: f64 = 27.211_386_245_988;

/// 1 electronvolt in Hartrees.
pub const EV_TO_HARTREE: f64 = 1.0 / HARTREE_TO_EV;

/// 1 Bohr in Angstroms (CODATA 2018).
pub const BOHR_TO_ANGSTROM: f64 = 0.529_177_210_903;

/// 1 electronvolt in reciprocal centimeters (cm^-1).
pub const EV_TO_WAVENUMBER: f64 = 8_065.543_937;

/// 1 Hartree in reciprocal centimeters (cm^-1).
pub const HARTREE_TO_WAVENUMBER: f64 = 219_474.631_363_20;

/// 1 atomic unit of electric dipole moment (e * a0) in Debye.
pub const AU_TO_DEBYE: f64 = 2.541_746_473;

/// 1 cal / (mol * K) in Hartree / (particle * K).
/// 1 Hartree = 627.5094740631 kcal/mol = 627509.4740631 cal/mol.
pub const CAL_MOL_K_TO_HARTREE_K: f64 = 1.0 / 627_509.474_063_1;

#[inline]
pub fn hartree_to_ev(val: f64) -> f64 {
    val * HARTREE_TO_EV
}

#[inline]
pub fn ev_to_hartree(val: f64) -> f64 {
    val * EV_TO_HARTREE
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

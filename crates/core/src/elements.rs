//! Periodic table helpers, IUPAC atomic masses, and Hill-system molecular formula generation.

use std::collections::BTreeMap;

/// Element symbols indexed by atomic number Z (0 = dummy/ghost atom "X").
pub const SYMBOLS: [&str; 119] = [
    "X", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S",
    "Cl", "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge",
    "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd",
    "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm",
    "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn",
    "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
];

/// Standard atomic weights (Da / amu) indexed by atomic number Z (0 = dummy atom).
pub const ATOMIC_MASSES: [f64; 119] = [
    0.0,
    1.008,
    4.002602,
    6.94,
    9.0121831,
    10.81,
    12.011,
    14.007,
    15.999,
    18.998403163,
    20.1797,
    22.98976928,
    24.305,
    26.9815385,
    28.085,
    30.973761998,
    32.06,
    35.45,
    39.948,
    39.0983,
    40.078,
    44.955908,
    47.867,
    50.9415,
    51.9961,
    54.938044,
    55.845,
    58.933194,
    58.6934,
    63.546,
    65.38,
    69.723,
    72.630,
    74.921595,
    78.971,
    79.904,
    83.798,
    85.4678,
    87.62,
    88.90584,
    91.224,
    92.90637,
    95.95,
    98.0,
    101.07,
    102.90550,
    106.42,
    107.8682,
    112.414,
    114.818,
    118.710,
    121.760,
    127.60,
    126.90447,
    131.293,
    132.90545196,
    137.327,
    138.90547,
    140.116,
    140.90766,
    144.242,
    145.0,
    150.36,
    151.964,
    157.25,
    158.92535,
    162.500,
    164.93033,
    167.259,
    168.93422,
    173.045,
    174.9668,
    178.49,
    180.94788,
    183.84,
    186.207,
    190.23,
    192.217,
    195.084,
    196.966569,
    200.592,
    204.38,
    207.2,
    208.98040,
    209.0,
    210.0,
    222.0,
    223.0,
    226.0,
    227.0,
    232.0377,
    231.03588,
    238.02891,
    237.0,
    244.0,
    243.0,
    247.0,
    247.0,
    251.0,
    252.0,
    257.0,
    258.0,
    259.0,
    266.0,
    267.0,
    268.0,
    269.0,
    270.0,
    277.0,
    278.0,
    281.0,
    282.0,
    285.0,
    286.0,
    289.0,
    290.0,
    293.0,
    294.0,
    294.0,
];

/// Return the standard element symbol for atomic number `z`, or `"X"` if out of range.
pub fn atomic_number_to_symbol(z: i32) -> &'static str {
    if z >= 0 && (z as usize) < SYMBOLS.len() {
        SYMBOLS[z as usize]
    } else {
        "X"
    }
}

/// Return the standard atomic mass (amu / Da) for atomic number `z`, or `0.0` if out of range.
#[inline]
pub fn atomic_mass(z: i32) -> f64 {
    if z >= 0 && (z as usize) < ATOMIC_MASSES.len() {
        ATOMIC_MASSES[z as usize]
    } else {
        0.0
    }
}

/// Total molecular weight in Da (g/mol).
pub fn molecular_weight(atomnos: &[i32]) -> f64 {
    atomnos.iter().map(|&z| atomic_mass(z)).sum()
}

/// Convert an element symbol (case-insensitive, stripping trailing numeric/label suffixes
/// such as `C1`, `H_2`, or ghost markers `Bq`/`X`) to its atomic number.
pub fn symbol_to_atomic_number(raw: &str) -> Option<i32> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }

    // Handle Gaussian/ORCA ghost atoms ("Bq", "X", "DA", etc.)
    if trimmed.eq_ignore_ascii_case("bq") || trimmed.eq_ignore_ascii_case("x") {
        return Some(0);
    }

    // Handle isotope/dummy prefixes like "H(Iso=2)" or suffixes like "C1", "Fe_2", "O:"
    let letters: String = trimmed
        .chars()
        .take_while(|c| c.is_ascii_alphabetic())
        .collect();
    if letters.is_empty() || letters.len() > 2 {
        return None;
    }

    // Try exact case-insensitive match across elements 1..=118.
    for (z, sym) in SYMBOLS.iter().enumerate().skip(1) {
        if sym.eq_ignore_ascii_case(&letters) {
            return Some(z as i32);
        }
    }
    None
}

/// Build a canonical Hill-system molecular formula (e.g., `C6H6`, `H2O`, `NaCl`).
pub fn hill_formula(atomnos: &[i32]) -> String {
    if atomnos.is_empty() {
        return String::new();
    }

    let mut counts: BTreeMap<&'static str, usize> = BTreeMap::new();
    for &z in atomnos {
        if z <= 0 {
            continue;
        }
        *counts.entry(atomic_number_to_symbol(z)).or_insert(0) += 1;
    }

    let mut out = String::new();
    let has_carbon = counts.contains_key("C");

    let mut push_elem = |sym: &str, n: usize| {
        out.push_str(sym);
        if n > 1 {
            out.push_str(&n.to_string());
        }
    };

    if has_carbon {
        if let Some(c) = counts.remove("C") {
            push_elem("C", c);
        }
        if let Some(h) = counts.remove("H") {
            push_elem("H", h);
        }
    }

    for (sym, n) in counts {
        push_elem(sym, n);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn symbol_lookup_roundtrips() {
        assert_eq!(symbol_to_atomic_number("H"), Some(1));
        assert_eq!(symbol_to_atomic_number("fe"), Some(26));
        assert_eq!(symbol_to_atomic_number("C1"), Some(6));
        assert_eq!(symbol_to_atomic_number("O_2"), Some(8));
        assert_eq!(symbol_to_atomic_number("Bq"), Some(0));
        assert_eq!(symbol_to_atomic_number("Og"), Some(118));
        assert_eq!(atomic_number_to_symbol(79), "Au");
        assert!((molecular_weight(&[8, 1, 1]) - 18.015).abs() < 1e-3);
    }

    #[test]
    fn hill_formula_organic_and_inorganic() {
        assert_eq!(hill_formula(&[6, 6, 8, 1, 1, 1, 1, 1, 1]), "C2H6O");
        assert_eq!(hill_formula(&[8, 1, 1]), "H2O");
        assert_eq!(hill_formula(&[1, 1, 16, 8, 8, 8, 8]), "H2O4S");
    }
}

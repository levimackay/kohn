//! Periodic table helpers and Hill-system molecular formula generation.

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

/// Return the standard element symbol for atomic number `z`, or `"X"` if out of range.
pub fn atomic_number_to_symbol(z: i32) -> &'static str {
    if z >= 0 && (z as usize) < SYMBOLS.len() {
        SYMBOLS[z as usize]
    } else {
        "X"
    }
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
    }

    #[test]
    fn hill_formula_organic_and_inorganic() {
        // Ethanol: C2H6O
        assert_eq!(hill_formula(&[6, 6, 8, 1, 1, 1, 1, 1, 1]), "C2H6O");
        // Water: H2O (no carbon -> alphabetical)
        assert_eq!(hill_formula(&[8, 1, 1]), "H2O");
        // Sulfuric acid: H2O4S
        assert_eq!(hill_formula(&[1, 1, 16, 8, 8, 8, 8]), "H2O4S");
    }
}

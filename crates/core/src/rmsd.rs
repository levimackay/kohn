//! Kabsch-aligned all-atom and heavy-atom RMSD geometry comparison.

use serde::{Deserialize, Serialize};

use crate::kabsch::{apply_rotation, kabsch_rotation};
use crate::model::{CalcData, KohnError, Result};

/// Result of a Kabsch-aligned RMSD comparison between two molecular geometries.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RmsdResult {
    /// All-atom Kabsch-aligned root-mean-square deviation in Angstroms.
    pub all_atom_rmsd: f64,
    /// Heavy-atom-only (`Z > 1`) Kabsch-aligned RMSD in Angstroms, or `None` if no heavy atoms exist.
    pub heavy_atom_rmsd: Option<f64>,
    /// Maximum single-atom Euclidean displacement after optimal all-atom alignment, in Angstroms.
    pub max_atom_disp: f64,
    /// Total number of atoms compared.
    pub natom: usize,
    /// Number of heavy atoms (`Z > 1`).
    pub n_heavy: usize,
}

/// Compute optimal proper Kabsch-aligned all-atom and heavy-atom RMSD between two geometries.
///
/// Both geometries must be non-empty, have identical atom counts, finite coordinates, and
/// matching atomic number order (`atomnos_a == atomnos_b`).
pub fn compute_rmsd(
    atomnos_a: &[i32],
    coords_a: &[[f64; 3]],
    atomnos_b: &[i32],
    coords_b: &[[f64; 3]],
) -> Result<RmsdResult> {
    if atomnos_a.len() != coords_a.len() {
        return Err(KohnError::Parse(format!(
            "geometry A atomnos length ({}) does not match coordinates length ({})",
            atomnos_a.len(),
            coords_a.len()
        )));
    }
    if atomnos_b.len() != coords_b.len() {
        return Err(KohnError::Parse(format!(
            "geometry B atomnos length ({}) does not match coordinates length ({})",
            atomnos_b.len(),
            coords_b.len()
        )));
    }
    if atomnos_a.is_empty() {
        return Err(KohnError::Parse(
            "cannot compute RMSD on empty geometries".to_string(),
        ));
    }
    if atomnos_a.len() != atomnos_b.len() {
        return Err(KohnError::Parse(format!(
            "atom count mismatch between geometry A ({}) and geometry B ({})",
            atomnos_a.len(),
            atomnos_b.len()
        )));
    }
    for (idx, (&za, &zb)) in atomnos_a.iter().zip(atomnos_b.iter()).enumerate() {
        if za != zb {
            return Err(KohnError::Parse(format!(
                "atomic number mismatch at atom index {idx}: Z={za} vs Z={zb}"
            )));
        }
    }
    if !coords_a
        .iter()
        .chain(coords_b.iter())
        .all(|c| c.iter().all(|v| v.is_finite()))
    {
        return Err(KohnError::Parse(
            "non-finite atomic coordinates in RMSD comparison".to_string(),
        ));
    }

    let (all_atom_rmsd, max_atom_disp) = aligned_rmsd_and_max_disp(coords_a, coords_b);

    let mut heavy_a = Vec::new();
    let mut heavy_b = Vec::new();
    for ((&z, &ca), &cb) in atomnos_a.iter().zip(coords_a.iter()).zip(coords_b.iter()) {
        if z > 1 {
            heavy_a.push(ca);
            heavy_b.push(cb);
        }
    }

    let n_heavy = heavy_a.len();
    let heavy_atom_rmsd = if n_heavy > 0 {
        let (h_rmsd, _) = aligned_rmsd_and_max_disp(&heavy_a, &heavy_b);
        Some(h_rmsd)
    } else {
        None
    };

    Ok(RmsdResult {
        all_atom_rmsd,
        heavy_atom_rmsd,
        max_atom_disp,
        natom: atomnos_a.len(),
        n_heavy,
    })
}

/// Compute Kabsch-aligned RMSD between the final geometries of two parsed [`CalcData`] records.
pub fn calc_rmsd(a: &CalcData, b: &CalcData) -> Result<RmsdResult> {
    let atomnos_a = a
        .atomnos
        .as_deref()
        .ok_or_else(|| KohnError::Parse("calculation A is missing atomnos".to_string()))?;
    let coords_a = a.final_coords().ok_or_else(|| {
        KohnError::Parse("calculation A is missing final coordinates".to_string())
    })?;
    let atomnos_b = b
        .atomnos
        .as_deref()
        .ok_or_else(|| KohnError::Parse("calculation B is missing atomnos".to_string()))?;
    let coords_b = b.final_coords().ok_or_else(|| {
        KohnError::Parse("calculation B is missing final coordinates".to_string())
    })?;

    compute_rmsd(atomnos_a, coords_a, atomnos_b, coords_b)
}

fn centroid(coords: &[[f64; 3]]) -> [f64; 3] {
    let mut c = [0.0f64; 3];
    for p in coords {
        c[0] += p[0];
        c[1] += p[1];
        c[2] += p[2];
    }
    let inv_n = 1.0 / (coords.len() as f64);
    [c[0] * inv_n, c[1] * inv_n, c[2] * inv_n]
}

fn aligned_rmsd_and_max_disp(coords_a: &[[f64; 3]], coords_b: &[[f64; 3]]) -> (f64, f64) {
    if coords_a.len() <= 1 {
        return (0.0, 0.0);
    }

    let ca = centroid(coords_a);
    let cb = centroid(coords_b);
    let rot = kabsch_rotation(coords_a, coords_b);

    let mut sum_sq = 0.0f64;
    let mut max_disp = 0.0f64;

    for (a, b) in coords_a.iter().zip(coords_b.iter()) {
        let pa = [a[0] - ca[0], a[1] - ca[1], a[2] - ca[2]];
        let qb = [b[0] - cb[0], b[1] - cb[1], b[2] - cb[2]];
        let ra = apply_rotation(&rot, pa);
        let dx = ra[0] - qb[0];
        let dy = ra[1] - qb[1];
        let dz = ra[2] - qb[2];
        let d2 = dx * dx + dy * dy + dz * dz;
        sum_sq += d2;
        max_disp = max_disp.max(d2.sqrt());
    }

    let rmsd = (sum_sq / (coords_a.len() as f64)).sqrt();
    (rmsd, max_disp)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Package;

    fn rot_xyz(alpha: f64, beta: f64, gamma: f64) -> [[f64; 3]; 3] {
        let (sa, ca) = alpha.sin_cos();
        let (sb, cb) = beta.sin_cos();
        let (sg, cg) = gamma.sin_cos();

        let rx = [[1.0, 0.0, 0.0], [0.0, ca, -sa], [0.0, sa, ca]];
        let ry = [[cb, 0.0, sb], [0.0, 1.0, 0.0], [-sb, 0.0, cb]];
        let rz = [[cg, -sg, 0.0], [sg, cg, 0.0], [0.0, 0.0, 1.0]];

        let mul = |a: [[f64; 3]; 3], b: [[f64; 3]; 3]| -> [[f64; 3]; 3] {
            let mut out = [[0.0; 3]; 3];
            for r in 0..3 {
                for c in 0..3 {
                    out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
                }
            }
            out
        };
        mul(rz, mul(ry, rx))
    }

    #[test]
    fn rotated_and_translated_copy_has_zero_rmsd() {
        // Non-planar methane-like 3D geometry.
        let atomnos = [6, 1, 1, 1, 1];
        let coords_a = [
            [0.0, 0.0, 0.0],
            [0.629, 0.629, 0.629],
            [-0.629, -0.629, 0.629],
            [-0.629, 0.629, -0.629],
            [0.629, -0.629, -0.629],
        ];
        let rot = rot_xyz(0.65, -1.12, 2.03);
        let shift = [12.34, -5.67, 8.91];
        let coords_b: Vec<[f64; 3]> = coords_a
            .iter()
            .map(|&p| {
                let r = apply_rotation(&rot, p);
                [r[0] + shift[0], r[1] + shift[1], r[2] + shift[2]]
            })
            .collect();

        let res = compute_rmsd(&atomnos, &coords_a, &atomnos, &coords_b).expect("rmsd");
        assert!(res.all_atom_rmsd < 1e-12, "rmsd = {}", res.all_atom_rmsd);
        assert!(res.max_atom_disp < 1e-12);
        assert_eq!(res.natom, 5);
        assert_eq!(res.n_heavy, 1);
        assert!(res.heavy_atom_rmsd.unwrap() < 1e-12);
    }

    #[test]
    fn known_symmetric_perturbation_gives_exact_rmsd() {
        // Uniform radial expansion of a regular tetrahedron centered at origin:
        // optimal rotation is identity and centroid stays [0, 0, 0].
        // Each of the 4 outer atoms moves radially by delta = 0.2 A, center stays fixed.
        let atomnos = [6, 8, 8, 8, 8];
        let s = 1.0 / 3.0_f64.sqrt();
        let r0 = 1.5;
        let delta = 0.2;
        let r1 = r0 + delta;
        let dirs = [[s, s, s], [-s, -s, s], [-s, s, -s], [s, -s, -s]];

        let mut coords_a = vec![[0.0, 0.0, 0.0]];
        let mut coords_b = vec![[0.0, 0.0, 0.0]];
        for d in dirs {
            coords_a.push([d[0] * r0, d[1] * r0, d[2] * r0]);
            coords_b.push([d[0] * r1, d[1] * r1, d[2] * r1]);
        }

        let res = compute_rmsd(&atomnos, &coords_a, &atomnos, &coords_b).expect("rmsd");
        let expected_rmsd = (4.0 * delta * delta / 5.0).sqrt();
        assert!(
            (res.all_atom_rmsd - expected_rmsd).abs() < 1e-12,
            "got {}, expected {}",
            res.all_atom_rmsd,
            expected_rmsd
        );
        assert!((res.max_atom_disp - delta).abs() < 1e-12);
        assert!((res.heavy_atom_rmsd.unwrap() - expected_rmsd).abs() < 1e-12);
    }

    #[test]
    fn heavy_atom_rmsd_ignores_hydrogen_displacements() {
        let atomnos = [6, 6, 8, 1, 1, 1];
        let coords_a = [
            [0.0, 0.0, 0.0],
            [1.52, 0.0, 0.0],
            [2.10, 1.21, 0.0],
            [-0.4, 0.9, 0.5],
            [-0.4, -0.9, 0.5],
            [2.9, 1.2, -0.3],
        ];
        let mut coords_b = coords_a;
        // Perturb only the hydrogen atoms substantially, then rigidly rotate & shift B.
        coords_b[3] = [-0.9, 1.4, -0.6];
        coords_b[4] = [0.2, -1.5, 0.8];
        coords_b[5] = [1.8, 1.9, 0.9];

        let rot = rot_xyz(-0.4, 0.9, 1.3);
        for p in &mut coords_b {
            let r = apply_rotation(&rot, *p);
            *p = [r[0] - 3.0, r[1] + 4.0, r[2] - 2.0];
        }

        let res = compute_rmsd(&atomnos, &coords_a, &atomnos, &coords_b).expect("rmsd");
        assert_eq!(res.natom, 6);
        assert_eq!(res.n_heavy, 3);
        assert!(res.all_atom_rmsd > 0.2);
        assert!(
            res.heavy_atom_rmsd.unwrap() < 1e-12,
            "heavy RMSD should ignore H displacements, got {:?}",
            res.heavy_atom_rmsd
        );
    }

    #[test]
    fn calc_rmsd_and_error_handling() {
        let mut a = CalcData::new(Package::Gaussian);
        a.atomnos = Some(vec![8, 1, 1]);
        a.atomcoords = Some(vec![vec![
            [0.0, 0.0, 0.0],
            [0.0, 0.757, 0.586],
            [0.0, -0.757, 0.586],
        ]]);

        let mut b = a.clone();
        // Rotate B by 90 deg around Z and shift.
        b.atomcoords = Some(vec![vec![
            [1.0, 2.0, 3.0],
            [1.0 - 0.757, 2.0, 3.0 + 0.586],
            [1.0 + 0.757, 2.0, 3.0 + 0.586],
        ]]);

        let res = calc_rmsd(&a, &b).expect("calc_rmsd");
        assert!(res.all_atom_rmsd < 1e-12);

        // Incompatible atom ordering returns KohnError::Parse.
        let err = compute_rmsd(
            &[8, 1, 1],
            a.final_coords().unwrap(),
            &[1, 8, 1],
            b.final_coords().unwrap(),
        )
        .unwrap_err();
        assert!(matches!(err, KohnError::Parse(_)));

        // All-hydrogen molecule has heavy_atom_rmsd = None.
        let h2 = compute_rmsd(
            &[1, 1],
            &[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]],
            &[1, 1],
            &[[0.0, 0.0, 0.0], [0.84, 0.0, 0.0]],
        )
        .expect("h2");
        assert_eq!(h2.n_heavy, 0);
        assert!(h2.heavy_atom_rmsd.is_none());
        assert!((h2.all_atom_rmsd - 0.05).abs() < 1e-12);
    }

    #[test]
    fn proper_rotation_preserves_chirality_and_handles_collinear_flip() {
        // Chiral center: reflection across XY plane cannot be superimposed by proper rotation.
        let atomnos = [6, 9, 17, 35, 1];
        let l_enantiomer = [
            [0.0, 0.0, 0.0],
            [1.35, 0.0, 0.0],
            [-0.5, 1.70, 0.0],
            [-0.5, -0.8, 1.85],
            [-0.3, -0.5, -0.9],
        ];
        let d_enantiomer: Vec<[f64; 3]> =
            l_enantiomer.iter().map(|&[x, y, z]| [x, y, -z]).collect();

        let chiral =
            compute_rmsd(&atomnos, &l_enantiomer, &atomnos, &d_enantiomer).expect("chiral");
        assert!(
            chiral.all_atom_rmsd > 0.3,
            "proper Kabsch must not reflect enantiomers, got {}",
            chiral.all_atom_rmsd
        );

        // 180-degree flipped collinear diatomic superimposes exactly.
        let flipped = compute_rmsd(
            &[6, 8],
            &[[0.0, 0.0, 0.0], [1.13, 0.0, 0.0]],
            &[6, 8],
            &[[5.0, -2.0, 1.0], [3.87, -2.0, 1.0]],
        )
        .expect("flipped CO");
        assert!(flipped.all_atom_rmsd < 1e-12);
        assert!(flipped.heavy_atom_rmsd.unwrap() < 1e-12);

        let json = serde_json::to_string(&chiral).expect("serialize RmsdResult");
        assert!(json.contains("\"all_atom_rmsd\""));
    }
}

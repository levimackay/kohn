//! Zero-dependency 3x3 Kabsch rigid-body rotation for aligning coordinate frames
//! (e.g., transforming Gaussian Input-orientation forces into Standard orientation).

/// Compute a proper 3x3 rotation matrix `R` minimizing `||R * p_i - q_i||`
/// (with centering subtracted) so that `apply_rotation(&R, v)` transforms vectors
/// from frame `p` into frame `q`.
pub fn kabsch_rotation(p: &[[f64; 3]], q: &[[f64; 3]]) -> [[f64; 3]; 3] {
    let n = p.len().min(q.len());
    if n < 2 {
        return IDENTITY;
    }

    let inv_n = 1.0 / (n as f64);
    let mut cp = [0.0; 3];
    let mut cq = [0.0; 3];
    for i in 0..n {
        for k in 0..3 {
            cp[k] += p[i][k];
            cq[k] += q[i][k];
        }
    }
    for k in 0..3 {
        cp[k] *= inv_n;
        cq[k] *= inv_n;
    }

    // Cross-covariance matrix H = P_c^T * Q_c (3x3)
    let mut h = [[0.0f64; 3]; 3];
    for i in 0..n {
        let px = [p[i][0] - cp[0], p[i][1] - cp[1], p[i][2] - cp[2]];
        let qx = [q[i][0] - cq[0], q[i][1] - cq[1], q[i][2] - cq[2]];
        #[allow(clippy::needless_range_loop)]
        for r in 0..3 {
            for c in 0..3 {
                h[r][c] += px[r] * qx[c];
            }
        }
    }

    // Check if P and Q are already aligned (fast path).
    let mut max_diff = 0.0f64;
    for i in 0..n {
        for k in 0..3 {
            max_diff = max_diff.max(((p[i][k] - cp[k]) - (q[i][k] - cq[k])).abs());
        }
    }
    if max_diff < 1e-10 {
        return IDENTITY;
    }

    // SVD of H = U * S * V^T via symmetric eigendecomposition of H^T * H = V * S^2 * V^T.
    let hth = mat3_mul(&mat3_transpose(&h), &h);
    let (evals, mut v_cols) = jacobi_eigen_sym3(hth);

    // Sort eigenvalues descending and permute columns of V accordingly.
    let mut order = [0usize, 1, 2];
    order.sort_by(|&a, &b| {
        evals[b]
            .partial_cmp(&evals[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let s = [
        evals[order[0]].max(0.0).sqrt(),
        evals[order[1]].max(0.0).sqrt(),
        evals[order[2]].max(0.0).sqrt(),
    ];
    v_cols = [v_cols[order[0]], v_cols[order[1]], v_cols[order[2]]];

    // Ensure V is right-handed (det(V) = +1).
    if dot(cross(v_cols[0], v_cols[1]), v_cols[2]) < 0.0 {
        for x in &mut v_cols[2] {
            *x = -*x;
        }
    }

    // Compute U columns: u_k = (H * v_k) / s_k when s_k is non-negligible.
    let eps = s[0] * 1e-9 + 1e-14;
    let mut u_cols = [[0.0f64; 3]; 3];

    if s[0] <= eps {
        return IDENTITY;
    }
    u_cols[0] = scale(mat3_vec(&h, v_cols[0]), 1.0 / s[0]);

    if s[1] > eps {
        // Orthogonalize u_1 against u_0 for numerical stability.
        let raw_u1 = scale(mat3_vec(&h, v_cols[1]), 1.0 / s[1]);
        let proj = dot(raw_u1, u_cols[0]);
        let orth = [
            raw_u1[0] - proj * u_cols[0][0],
            raw_u1[1] - proj * u_cols[0][1],
            raw_u1[2] - proj * u_cols[0][2],
        ];
        u_cols[1] = normalize(orth);
    } else {
        // Collinear molecule: pick any unit vector perpendicular to u_0.
        u_cols[1] = any_perpendicular(u_cols[0]);
    }

    if s[2] > eps {
        let raw_u2 = scale(mat3_vec(&h, v_cols[2]), 1.0 / s[2]);
        let u2_cross = cross(u_cols[0], u_cols[1]);
        // Pick sign matching raw_u2 so det(V * U^T) reflects true handedness.
        if dot(raw_u2, u2_cross) < 0.0 {
            u_cols[2] = scale(u2_cross, -1.0);
        } else {
            u_cols[2] = u2_cross;
        }
    } else {
        // Planar or linear molecule: enforce proper rotation det(R) = +1.
        u_cols[2] = cross(u_cols[0], u_cols[1]);
    }

    // R = V * diag(1, 1, d) * U^T, where d = sign(det(V * U^T)) = sign(det(U)) since det(V) = +1.
    let d = if dot(cross(u_cols[0], u_cols[1]), u_cols[2]) < 0.0 {
        -1.0
    } else {
        1.0
    };

    let mut r = [[0.0f64; 3]; 3];
    for row in 0..3 {
        for col in 0..3 {
            r[row][col] = v_cols[0][row] * u_cols[0][col]
                + v_cols[1][row] * u_cols[1][col]
                + d * v_cols[2][row] * u_cols[2][col];
        }
    }
    r
}

/// Apply 3x3 rotation matrix `r` to a 3D vector `v` (`R * v`).
#[inline]
pub fn apply_rotation(r: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    mat3_vec(r, v)
}

const IDENTITY: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

#[inline]
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn normalize(a: [f64; 3]) -> [f64; 3] {
    let n = dot(a, a).sqrt();
    if n > 0.0 {
        scale(a, 1.0 / n)
    } else {
        [1.0, 0.0, 0.0]
    }
}

fn any_perpendicular(u: [f64; 3]) -> [f64; 3] {
    let cand = if u[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    normalize(cross(u, cand))
}

fn mat3_transpose(a: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    [
        [a[0][0], a[1][0], a[2][0]],
        [a[0][1], a[1][1], a[2][1]],
        [a[0][2], a[1][2], a[2][2]],
    ]
}

fn mat3_mul(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0f64; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
        }
    }
    out
}

#[inline]
fn mat3_vec(a: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        a[0][0] * v[0] + a[0][1] * v[1] + a[0][2] * v[2],
        a[1][0] * v[0] + a[1][1] * v[1] + a[1][2] * v[2],
        a[2][0] * v[0] + a[2][1] * v[1] + a[2][2] * v[2],
    ]
}

/// Jacobi eigendecomposition of a 3x3 real symmetric matrix.
/// Returns `(eigenvalues, eigenvectors_as_columns)`.
fn jacobi_eigen_sym3(mut a: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut v = IDENTITY;

    for _ in 0..50 {
        // Locate largest off-diagonal element.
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
        if max_off < 1e-15 {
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

        for row in &mut v {
            let vrp = row[p];
            let vrq = row[q];
            row[p] = c * vrp - s * vrq;
            row[q] = s * vrp + c * vrq;
        }
    }

    let evals = [a[0][0], a[1][1], a[2][2]];
    // Extract columns of V.
    let cols = [
        [v[0][0], v[1][0], v[2][0]],
        [v[0][1], v[1][1], v[2][1]],
        [v[0][2], v[1][2], v[2][2]],
    ];
    (evals, cols)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recovers_3d_rotation_and_planar_rotation() {
        // 90-degree rotation around Z + translation
        let p = [
            [1.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -2.0, 0.0],
        ];
        let q = [
            [0.5, 1.0 + 1.0, -2.0],
            [-2.0 + 0.5, 1.0, -2.0],
            [0.5, -1.0 + 1.0, -2.0],
            [2.0 + 0.5, 1.0, -2.0],
        ];
        let r = kabsch_rotation(&p, &q);
        let mapped = apply_rotation(&r, [1.0, 0.0, 0.0]);
        assert!((mapped[0] - 0.0).abs() < 1e-10);
        assert!((mapped[1] - 1.0).abs() < 1e-10);
        assert!((mapped[2] - 0.0).abs() < 1e-10);
    }
}

//! Lorentzian IR/Raman and Gaussian UV-Vis spectral broadening plus Unicode Braille terminal plotting.

use std::cmp::Ordering;
use std::f64::consts::LN_2;
use std::fmt::Write as _;

use serde::{Deserialize, Serialize};

use crate::constants::EV_TO_WAVENUMBER;
use crate::model::CalcData;

/// Conversion numerator from wavelength in nm to wavenumber in cm^-1 (`1 cm = 1e7 nm`).
const NM_CM1_PRODUCT: f64 = 1.0e7;

/// Unicode Braille cell dot bitmasks indexed by `[dx][dy]` with `dx in 0..2`, `dy in 0..4`.
const BRAILLE_BITS: [[u8; 4]; 2] = [
    [0x01, 0x02, 0x04, 0x40], // left column: dots 1, 2, 3, 7
    [0x08, 0x10, 0x20, 0x80], // right column: dots 4, 5, 6, 8
];

/// Unicode lower-block characters for 8-level sparklines.
const SPARK_BLOCKS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];

/// Supported molecular spectroscopy plot types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpectrumKind {
    Ir,
    Raman,
    UvVis,
}

impl SpectrumKind {
    /// Conventional `(x_min, x_max)` plotting range in native units (`cm^-1` for IR/Raman, `nm` for UV-Vis).
    pub fn default_range(&self) -> (f64, f64) {
        match self {
            SpectrumKind::Ir | SpectrumKind::Raman => (400.0, 4000.0),
            SpectrumKind::UvVis => (180.0, 800.0),
        }
    }

    /// Conventional default broadening FWHM (`cm^-1` for IR/Raman, `eV` for UV-Vis).
    pub fn default_fwhm(&self) -> f64 {
        match self {
            SpectrumKind::Ir | SpectrumKind::Raman => 20.0,
            SpectrumKind::UvVis => 0.4,
        }
    }

    /// Default X-axis label.
    pub fn default_x_label(&self) -> &'static str {
        match self {
            SpectrumKind::Ir | SpectrumKind::Raman => "Wavenumber (cm^-1)",
            SpectrumKind::UvVis => "Wavelength (nm)",
        }
    }

    /// Whether conventional spectra invert the horizontal axis (high-to-low wavenumber for IR).
    pub fn invert_x(&self) -> bool {
        matches!(self, SpectrumKind::Ir)
    }
}

/// Single `(x, y)` sample along a broadened spectrum curve.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SpectrumPoint {
    pub x: f64,
    pub y: f64,
}

/// Broaden vibrational stick spectra (IR or Raman) onto a uniform grid using normalized
/// Lorentzian line shapes `L(x) = (gamma/2)^2 / ((x - x_0)^2 + (gamma/2)^2)` where `gamma = fwhm`.
///
/// Peak height at each mode equals its stick intensity. Non-positive (imaginary) frequencies
/// and non-finite entries are skipped.
pub fn broaden_ir(
    freqs: &[f64],
    intensities: &[f64],
    x_min: f64,
    x_max: f64,
    n_points: usize,
    fwhm: f64,
) -> Vec<SpectrumPoint> {
    if n_points == 0 {
        return Vec::new();
    }

    let sticks: Vec<(f64, f64)> = freqs
        .iter()
        .zip(intensities.iter())
        .filter_map(|(&f, &i)| {
            if f.is_finite() && i.is_finite() && f > 0.0 {
                Some((f, i))
            } else {
                None
            }
        })
        .collect();

    let half_gamma = 0.5 * fwhm;
    let half_gamma_sq = half_gamma * half_gamma;
    let valid_width = half_gamma.is_finite() && half_gamma > 0.0;

    let mut out = Vec::with_capacity(n_points);
    for idx in 0..n_points {
        let x = grid_coord(x_min, x_max, idx, n_points);
        let y = if valid_width {
            let mut sum = 0.0f64;
            for &(x0, intensity) in &sticks {
                let dx = x - x0;
                sum += intensity * (half_gamma_sq / (dx * dx + half_gamma_sq));
            }
            sum
        } else {
            0.0
        };
        out.push(SpectrumPoint { x, y });
    }
    out
}

/// Broaden electronic excitation stick spectra (`etenergies` in cm^-1, `etoscs` oscillator strengths)
/// onto a uniform wavelength grid (`nm_min..=nm_max` in nm) using Gaussian broadening in energy space:
///
/// `y(lambda) = sum_i f_i * exp(-4 * ln(2) * ((E(lambda) - E_i) / fwhm_ev)^2)`
///
/// Non-positive or non-finite excitation energies are skipped.
pub fn broaden_uv_vis(
    etenergies_cm1: &[f64],
    etoscs: &[f64],
    nm_min: f64,
    nm_max: f64,
    n_points: usize,
    fwhm_ev: f64,
) -> Vec<SpectrumPoint> {
    if n_points == 0 {
        return Vec::new();
    }

    let sticks_ev: Vec<(f64, f64)> = etenergies_cm1
        .iter()
        .zip(etoscs.iter())
        .filter_map(|(&cm1, &osc)| {
            if cm1.is_finite() && osc.is_finite() && cm1 > 0.0 {
                Some((cm1 / EV_TO_WAVENUMBER, osc))
            } else {
                None
            }
        })
        .collect();

    let valid_width = fwhm_ev.is_finite() && fwhm_ev > 0.0;
    let coeff = -4.0 * LN_2;
    let inv_fwhm = if valid_width { 1.0 / fwhm_ev } else { 0.0 };

    let mut out = Vec::with_capacity(n_points);
    for idx in 0..n_points {
        let nm = grid_coord(nm_min, nm_max, idx, n_points);
        let y = if valid_width && nm.is_finite() && nm > 0.0 {
            let e_ev = (NM_CM1_PRODUCT / nm) / EV_TO_WAVENUMBER;
            let mut sum = 0.0f64;
            for &(e_i, osc) in &sticks_ev {
                let u = (e_ev - e_i) * inv_fwhm;
                sum += osc * (coeff * u * u).exp();
            }
            sum
        } else {
            0.0
        };
        out.push(SpectrumPoint { x: nm, y });
    }
    out
}

/// Convenience wrapper extracting stick data from [`CalcData`] according to [`SpectrumKind`].
pub fn broaden_from_calc(
    calc: &CalcData,
    kind: SpectrumKind,
    x_min: f64,
    x_max: f64,
    n_points: usize,
    fwhm: f64,
) -> Option<Vec<SpectrumPoint>> {
    match kind {
        SpectrumKind::Ir => {
            let freqs = calc.vibfreqs.as_deref()?;
            let irs = calc.vibirs.as_deref()?;
            Some(broaden_ir(freqs, irs, x_min, x_max, n_points, fwhm))
        }
        SpectrumKind::Raman => {
            let freqs = calc.vibfreqs.as_deref()?;
            let ramans = calc.vibramans.as_deref()?;
            Some(broaden_ir(freqs, ramans, x_min, x_max, n_points, fwhm))
        }
        SpectrumKind::UvVis => {
            let energies = calc.etenergies.as_deref()?;
            let oscs = calc.etoscs.as_deref()?;
            Some(broaden_uv_vis(energies, oscs, x_min, x_max, n_points, fwhm))
        }
    }
}

/// Detect up to `max_peaks` prominent local maxima sorted by descending intensity.
pub fn find_peaks(points: &[SpectrumPoint], max_peaks: usize) -> Vec<SpectrumPoint> {
    if points.len() < 3 || max_peaks == 0 {
        return Vec::new();
    }

    let mut x_min = f64::INFINITY;
    let mut x_max = f64::NEG_INFINITY;
    let mut y_min = f64::INFINITY;
    let mut y_max = f64::NEG_INFINITY;
    for p in points {
        if p.x.is_finite() && p.y.is_finite() {
            x_min = x_min.min(p.x);
            x_max = x_max.max(p.x);
            y_min = y_min.min(p.y);
            y_max = y_max.max(p.y);
        }
    }
    let y_span = y_max - y_min;
    if !y_span.is_finite() || y_span <= 1e-15 {
        return Vec::new();
    }
    let y_thresh = y_min + 0.05 * y_span;
    let min_sep = 0.02 * (x_max - x_min).abs();

    let mut candidates = Vec::new();
    for w in points.windows(3) {
        let (prev, cur, next) = (w[0], w[1], w[2]);
        if !(prev.y.is_finite() && cur.y.is_finite() && next.y.is_finite()) {
            continue;
        }
        if cur.y >= y_thresh
            && cur.y >= prev.y
            && cur.y >= next.y
            && (cur.y > prev.y || cur.y > next.y)
        {
            candidates.push(cur);
        }
    }

    candidates.sort_by(|a, b| b.y.partial_cmp(&a.y).unwrap_or(Ordering::Equal));

    let mut selected: Vec<SpectrumPoint> = Vec::with_capacity(max_peaks);
    for cand in candidates {
        if selected.len() >= max_peaks {
            break;
        }
        if selected.iter().all(|s| (s.x - cand.x).abs() >= min_sep) {
            selected.push(cand);
        }
    }
    selected
}

/// Render a high-resolution terminal spectrum chart using Unicode Braille (`U+2800..U+28FF`).
///
/// The Braille plotting area has exact character dimensions `width_cols x height_rows`
/// (`2 * width_cols` horizontal by `4 * height_rows` vertical sub-pixels), flanked by Y-axis
/// ticks, an X-axis rule with min/mid/max labels, optional title and X-axis label, and peak
/// annotations. Setting `invert_x = true` plots descending X from left to right (e.g. standard
/// IR convention 4000 -> 400 cm^-1).
pub fn render_braille_plot(
    points: &[SpectrumPoint],
    width_cols: usize,
    height_rows: usize,
    title: &str,
    x_label: &str,
    invert_x: bool,
) -> String {
    if width_cols == 0 || height_rows == 0 {
        return String::new();
    }

    let px_w = width_cols * 2;
    let px_h = height_rows * 4;
    let mut cells = vec![0u8; width_cols * height_rows];

    let finite_pts: Vec<SpectrumPoint> = points
        .iter()
        .copied()
        .filter(|p| p.x.is_finite() && p.y.is_finite())
        .collect();

    let (x_min, x_max, y_min, y_max) = if finite_pts.is_empty() {
        (0.0, 1.0, 0.0, 1.0)
    } else {
        let mut xmin = f64::INFINITY;
        let mut xmax = f64::NEG_INFINITY;
        let mut ymin = f64::INFINITY;
        let mut ymax = f64::NEG_INFINITY;
        for p in &finite_pts {
            xmin = xmin.min(p.x);
            xmax = xmax.max(p.x);
            ymin = ymin.min(p.y);
            ymax = ymax.max(p.y);
        }
        let ymin = ymin.min(0.0);
        let ymax = if (ymax - ymin).abs() < 1e-15 {
            ymin + 1.0
        } else {
            ymax
        };
        (xmin, xmax, ymin, ymax)
    };

    let x_span = x_max - x_min;
    let y_span = y_max - y_min;

    let map_point = |p: SpectrumPoint| -> (usize, usize) {
        let tx_raw = if x_span.abs() < 1e-15 {
            0.5
        } else {
            ((p.x - x_min) / x_span).clamp(0.0, 1.0)
        };
        let tx = if invert_x { 1.0 - tx_raw } else { tx_raw };
        let ty = ((p.y - y_min) / y_span).clamp(0.0, 1.0);
        let px = (tx * (px_w - 1) as f64).round() as usize;
        let py = ((1.0 - ty) * (px_h - 1) as f64).round() as usize;
        (px.min(px_w - 1), py.min(px_h - 1))
    };

    if finite_pts.len() == 1 {
        let (px, py) = map_point(finite_pts[0]);
        set_braille_pixel(&mut cells, width_cols, px, py);
    } else if finite_pts.len() >= 2 {
        let mut prev = map_point(finite_pts[0]);
        set_braille_pixel(&mut cells, width_cols, prev.0, prev.1);
        for &pt in &finite_pts[1..] {
            let cur = map_point(pt);
            draw_braille_line(&mut cells, width_cols, prev.0, prev.1, cur.0, cur.1);
            prev = cur;
        }
    }

    // Format Y-axis ticks (top, middle, bottom).
    let y_mid = 0.5 * (y_min + y_max);
    let y_top_lbl = format_axis_value(y_max, y_span);
    let y_mid_lbl = format_axis_value(y_mid, y_span);
    let y_bot_lbl = format_axis_value(y_min, y_span);
    let y_label_w = y_top_lbl
        .len()
        .max(y_mid_lbl.len())
        .max(y_bot_lbl.len())
        .max(5);

    let mut out = String::new();

    if !title.is_empty() {
        let prefix_pad = y_label_w + 2;
        let _ = writeln!(out, "{}{}", " ".repeat(prefix_pad), title);
    }

    let mid_row = height_rows / 2;
    for row in 0..height_rows {
        let (lbl, border) = if row == 0 {
            (y_top_lbl.as_str(), '┤')
        } else if row == height_rows - 1 {
            (y_bot_lbl.as_str(), '┤')
        } else if height_rows >= 3 && row == mid_row {
            (y_mid_lbl.as_str(), '┤')
        } else {
            ("", '│')
        };

        let _ = write!(out, "{lbl:>y_label_w$} {border}");
        for col in 0..width_cols {
            let bits = cells[row * width_cols + col];
            let ch = char::from_u32(0x2800 + u32::from(bits)).unwrap_or('\u{2800}');
            out.push(ch);
        }
        out.push('\n');
    }

    // Horizontal X-axis rule with left/mid/right tick marks.
    let _ = write!(out, "{} └", " ".repeat(y_label_w));
    let mid_col = width_cols / 2;
    for col in 0..width_cols {
        if col == 0 || col == width_cols - 1 || (width_cols >= 5 && col == mid_col) {
            out.push('┬');
        } else {
            out.push('─');
        }
    }
    out.push('\n');

    // X-axis min / mid / max labels respecting invert_x.
    let (left_val, right_val) = if invert_x {
        (x_max, x_min)
    } else {
        (x_min, x_max)
    };
    let mid_val = 0.5 * (x_min + x_max);
    let left_lbl = format_axis_value(left_val, x_span.abs());
    let mid_lbl = format_axis_value(mid_val, x_span.abs());
    let right_lbl = format_axis_value(right_val, x_span.abs());

    let tick_line = format_x_tick_line(width_cols, &left_lbl, &mid_lbl, &right_lbl);
    let _ = writeln!(out, "{}  {tick_line}", " ".repeat(y_label_w));

    if !x_label.is_empty() {
        let left_margin = y_label_w + 2 + width_cols.saturating_sub(x_label.chars().count()) / 2;
        let _ = writeln!(out, "{}{x_label}", " ".repeat(left_margin));
    }

    let peaks = find_peaks(&finite_pts, 5);
    if !peaks.is_empty() {
        let _ = write!(out, "{}  Peaks: ", " ".repeat(y_label_w));
        for (i, pk) in peaks.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            let x_str = format_axis_value(pk.x, x_span.abs());
            let y_str = format_axis_value(pk.y, y_span);
            let _ = write!(out, "{x_str} ({y_str})");
        }
        out.push('\n');
    }

    out
}

/// Render a compact Unicode block sparkline (`▁▂▃▄▅▆▇█`) for a numeric series such as SCF or
/// geometry-optimization energy convergence curves.
///
/// Constant series render as a flat mid-height bar (`▄`). Non-finite entries render as spaces.
pub fn render_sparkline(values: &[f64]) -> String {
    if values.is_empty() {
        return String::new();
    }

    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for &v in values {
        if v.is_finite() {
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }
    }

    if !min_v.is_finite() {
        return " ".repeat(values.len());
    }

    let span = max_v - min_v;
    let is_flat = span <= 1e-15 * max_v.abs().max(min_v.abs()).max(1.0);

    let mut out = String::with_capacity(values.len() * 3);
    for &v in values {
        if !v.is_finite() {
            out.push(' ');
        } else if is_flat {
            out.push(SPARK_BLOCKS[3]);
        } else {
            let norm = ((v - min_v) / span).clamp(0.0, 1.0);
            let idx = (norm * 7.0).round() as usize;
            out.push(SPARK_BLOCKS[idx.min(7)]);
        }
    }
    out
}

#[inline]
fn grid_coord(x_min: f64, x_max: f64, idx: usize, n_points: usize) -> f64 {
    if n_points <= 1 {
        x_min
    } else if idx + 1 == n_points {
        x_max
    } else {
        x_min + (x_max - x_min) * (idx as f64) / ((n_points - 1) as f64)
    }
}

#[inline]
fn set_braille_pixel(cells: &mut [u8], width_cols: usize, px: usize, py: usize) {
    let col = px / 2;
    let row = py / 4;
    let dx = px % 2;
    let dy = py % 4;
    if let Some(cell) = cells.get_mut(row * width_cols + col) {
        *cell |= BRAILLE_BITS[dx][dy];
    }
}

fn draw_braille_line(
    cells: &mut [u8],
    width_cols: usize,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
) {
    let mut x = x0 as isize;
    let mut y = y0 as isize;
    let tx = x1 as isize;
    let ty = y1 as isize;

    let dx = (tx - x).abs();
    let sx = if x < tx { 1 } else { -1 };
    let dy = -(ty - y).abs();
    let sy = if y < ty { 1 } else { -1 };
    let mut err = dx + dy;

    loop {
        set_braille_pixel(cells, width_cols, x as usize, y as usize);
        if x == tx && y == ty {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x += sx;
        }
        if e2 <= dx {
            err += dx;
            y += sy;
        }
    }
}

fn format_axis_value(val: f64, span: f64) -> String {
    let v = if val.abs() < 1e-12 { 0.0 } else { val };
    if v.abs() >= 1.0e6 || (span > 0.0 && span < 1.0e-3) {
        format!("{v:.1e}")
    } else if span >= 100.0 {
        format!("{v:.0}")
    } else if span >= 10.0 {
        format!("{v:.1}")
    } else if span >= 1.0 {
        format!("{v:.2}")
    } else {
        format!("{v:.3}")
    }
}

fn format_x_tick_line(width_cols: usize, left: &str, mid: &str, right: &str) -> String {
    let left_len = left.chars().count();
    let mid_len = mid.chars().count();
    let right_len = right.chars().count();
    let mut buf = vec![' '; width_cols.max(left_len + right_len + 1)];
    let total = buf.len();

    for (i, ch) in left.chars().enumerate() {
        if i < total {
            buf[i] = ch;
        }
    }

    let right_start = total.saturating_sub(right_len);
    for (i, ch) in right.chars().enumerate() {
        if right_start + i < total {
            buf[right_start + i] = ch;
        }
    }

    let mid_start = (width_cols / 2).saturating_sub(mid_len / 2);
    let mid_end = mid_start + mid_len;
    if mid_start > left_len && mid_end < right_start {
        for (i, ch) in mid.chars().enumerate() {
            buf[mid_start + i] = ch;
        }
    }

    buf.into_iter().collect::<String>().trim_end().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lorentzian_ir_peak_center_and_fwhm() {
        let freqs = [-120.0, 0.0, 1700.0];
        let ints = [500.0, 300.0, 80.0];
        let fwhm = 40.0;
        // Grid with exact 1 cm^-1 spacing from 1500 to 1900 (401 points).
        let pts = broaden_ir(&freqs, &ints, 1500.0, 1900.0, 401, fwhm);
        assert_eq!(pts.len(), 401);

        // Peak at 1700 cm^-1 (index 200) has exact height = 80.0 (imaginary/zero modes skipped).
        assert!((pts[200].x - 1700.0).abs() < 1e-12);
        assert!((pts[200].y - 80.0).abs() < 1e-12);

        // Half-maximum at x0 +/- fwhm/2 = 1680 and 1720 cm^-1 (indices 180 and 220).
        assert!((pts[180].x - 1680.0).abs() < 1e-12);
        assert!((pts[180].y - 40.0).abs() < 1e-12);
        assert!((pts[220].x - 1720.0).abs() < 1e-12);
        assert!((pts[220].y - 40.0).abs() < 1e-12);
    }

    #[test]
    fn uv_vis_gaussian_peak_wavelength_and_energy_fwhm() {
        // 40,000 cm^-1 corresponds to exact wavelength 1e7 / 40000 = 250.0 nm.
        let cm1 = [40_000.0];
        let osc = [0.65];
        let fwhm_ev = 0.5;
        let pts = broaden_uv_vis(&cm1, &osc, 200.0, 400.0, 201, fwhm_ev);
        assert_eq!(pts.len(), 201);

        // Index 50 is lambda = 250.0 nm -> exact peak value = 0.65.
        assert!((pts[50].x - 250.0).abs() < 1e-12);
        assert!((pts[50].y - 0.65).abs() < 1e-12);

        // Find wavelength at E_0 - fwhm_ev/2 and verify intensity = 0.5 * 0.65.
        let e0 = 40_000.0 / EV_TO_WAVENUMBER;
        let e_half = e0 - 0.5 * fwhm_ev;
        let nm_half = NM_CM1_PRODUCT / (e_half * EV_TO_WAVENUMBER);
        let single = broaden_uv_vis(&cm1, &osc, nm_half, nm_half, 1, fwhm_ev);
        assert!((single[0].y - 0.325).abs() < 1e-12);
    }

    #[test]
    fn braille_plot_renders_exact_dimensions_and_inverted_ir_axis() {
        let pts = broaden_ir(
            &[1595.0, 3657.0, 3756.0],
            &[70.0, 25.0, 60.0],
            400.0,
            4000.0,
            361,
            30.0,
        );
        let width_cols = 48;
        let height_rows = 12;
        let rendered = render_braille_plot(
            &pts,
            width_cols,
            height_rows,
            "H2O IR Spectrum",
            "Wavenumber (cm^-1)",
            true,
        );

        assert!(!rendered.is_empty());
        assert!(rendered.contains("H2O IR Spectrum"));
        assert!(rendered.contains("Wavenumber (cm^-1)"));
        assert!(rendered.contains("Peaks:"));

        // Count canvas lines containing Unicode Braille characters and check exact cell width.
        let braille_rows: Vec<usize> = rendered
            .lines()
            .filter_map(|line| {
                let count = line
                    .chars()
                    .filter(|&c| ('\u{2800}'..='\u{28FF}').contains(&c))
                    .count();
                (count > 0).then_some(count)
            })
            .collect();

        assert_eq!(braille_rows.len(), height_rows);
        assert!(braille_rows.iter().all(|&c| c == width_cols));

        // Verify at least some non-blank Braille pixels were drawn.
        assert!(rendered
            .chars()
            .any(|c| ('\u{2801}'..='\u{28FF}').contains(&c)));

        // With invert_x = true, 4000 appears before 400 on the X-axis tick line.
        let tick_line = rendered
            .lines()
            .find(|l| l.contains("4000") && l.contains("400"))
            .expect("x tick line");
        let pos_4000 = tick_line.find("4000").unwrap();
        let pos_400 = tick_line.rfind("400").unwrap();
        assert!(pos_4000 < pos_400, "expected 4000 left of 400: {tick_line}");
    }

    #[test]
    fn sparkline_handles_rising_falling_flat_and_empty() {
        assert_eq!(render_sparkline(&[]), "");
        assert_eq!(render_sparkline(&[42.0, 42.0, 42.0]), "▄▄▄");
        assert_eq!(
            render_sparkline(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]),
            "▁▂▃▄▅▆▇█"
        );
        assert_eq!(
            render_sparkline(&[7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0]),
            "█▇▆▅▄▃▂▁"
        );
        assert_eq!(render_sparkline(&[1.0, f64::NAN, 5.0]), "▁ █");
    }

    #[test]
    fn broaden_from_calc_and_empty_plot_safety() {
        use crate::model::Package;

        let mut calc = CalcData::new(Package::Orca);
        calc.vibfreqs = Some(vec![1595.0, 3657.0]);
        calc.vibirs = Some(vec![50.0, 30.0]);
        calc.etenergies = Some(vec![35_000.0]);
        calc.etoscs = Some(vec![0.4]);

        let (ir_min, ir_max) = SpectrumKind::Ir.default_range();
        let ir = broaden_from_calc(
            &calc,
            SpectrumKind::Ir,
            ir_min,
            ir_max,
            100,
            SpectrumKind::Ir.default_fwhm(),
        )
        .expect("IR spectrum");
        assert_eq!(ir.len(), 100);
        assert!(SpectrumKind::Ir.invert_x());

        let (uv_min, uv_max) = SpectrumKind::UvVis.default_range();
        let uv = broaden_from_calc(
            &calc,
            SpectrumKind::UvVis,
            uv_min,
            uv_max,
            100,
            SpectrumKind::UvVis.default_fwhm(),
        )
        .expect("UV-Vis spectrum");
        assert_eq!(uv.len(), 100);
        assert!(!SpectrumKind::UvVis.invert_x());

        assert!(broaden_from_calc(&calc, SpectrumKind::Raman, 400.0, 4000.0, 100, 20.0).is_none());

        // Empty or zero-dimension plot calls never panic.
        assert_eq!(render_braille_plot(&[], 0, 10, "Empty", "x", false), "");
        let empty_canvas = render_braille_plot(&[], 10, 4, "Empty", "x", false);
        assert_eq!(
            empty_canvas
                .lines()
                .filter(|l| l.chars().any(|c| ('\u{2800}'..='\u{28FF}').contains(&c)))
                .count(),
            4
        );

        let json = serde_json::to_string(&ir[0]).expect("serialize SpectrumPoint");
        assert!(json.contains("\"x\""));
    }
}

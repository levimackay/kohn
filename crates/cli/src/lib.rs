//! Shared CLI implementation backing both the standalone native `kohn` binary and the Python `kohn` entry point.

use std::collections::BTreeMap;
use std::io::{self, IsTerminal};
use std::path::PathBuf;
use std::time::Instant;

use clap::{CommandFactory, Parser, Subcommand, ValueEnum};
use clap_complete::{generate, Shell};
use kohn_core::batch::{parse_batch, BatchOptions};
use kohn_core::constants::{hartree_to_ev, hartree_to_kcal, hartree_to_kj};
use kohn_core::export::{export_streaming, ExportFormat, DEFAULT_STREAM_CHUNK_SIZE};
use kohn_core::model::{CalcData, Package};
use kohn_core::rmsd::calc_rmsd;
use kohn_core::spectrum::{
    broaden_from_calc, find_peaks, render_braille_plot, render_sparkline, SpectrumKind,
};
use kohn_core::thermo::{boltzmann_ensemble, compute_thermo, reaction_thermo, ThermoOptions};
use serde_json::{json, Map, Value};

#[derive(Debug, Parser)]
#[command(
    name = "kohn",
    version,
    about = "Fast Rust parser, thermochemistry toolkit, and dataset exporter for quantum chemistry logs"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum SpectrumTypeArg {
    Ir,
    Raman,
    Uv,
}

#[derive(Debug, Subcommand)]
pub enum Commands {
    /// Print a rich summary of a quantum chemistry or VASP log file
    Inspect {
        /// Path to a Gaussian, ORCA, Q-Chem, Psi4, xTB, FChk, or VASP file (.gz/.zst supported)
        path: PathBuf,
        /// Override auto-detection (gaussian, orca, qchem, psi4, xtb, fchk, vasp)
        #[arg(long)]
        format: Option<String>,
        /// Output full parsed calculation as JSON
        #[arg(long)]
        json: bool,
        /// Disable ANSI colors
        #[arg(long)]
        no_color: bool,
    },

    /// Extract one or more comma-separated attributes across files/directories
    Get {
        /// Comma-separated attribute names (e.g. formula,final_energy_ha,homo_lumo_gap_ev)
        attrs: String,
        /// Input log files or directories
        #[arg(required = true)]
        paths: Vec<PathBuf>,
        /// Recurse into subdirectories
        #[arg(short, long)]
        recursive: bool,
        /// Worker threads (defaults to CPU count)
        #[arg(short, long)]
        jobs: Option<usize>,
        /// Output as JSON array
        #[arg(long)]
        json: bool,
    },

    /// Audit cluster output directories for failures, unconverged opts, imaginary freqs, spin contamination, or duplicates
    Check {
        /// Input log files or directories
        #[arg(required = true)]
        paths: Vec<PathBuf>,
        /// Recurse into subdirectories
        #[arg(short, long)]
        recursive: bool,
        /// Worker threads (defaults to CPU count)
        #[arg(short, long)]
        jobs: Option<usize>,
        /// Treat imaginary vibrational frequencies as failures (exit code 1)
        #[arg(long)]
        fail_on_imag: bool,
        /// Flag open-shell runs whose |<S^2> - S(S+1)| exceeds this threshold (default: 0.10)
        #[arg(long, default_value_t = 0.10)]
        max_s2_dev: f64,
        /// Flag duplicate conformers with Kabsch all-atom RMSD below this threshold in Angstroms
        #[arg(long)]
        dedup_rmsd: Option<f64>,
        /// Output audit report as JSON
        #[arg(long)]
        json: bool,
    },

    /// Compute Grimme quasi-RRHO thermochemistry, Boltzmann conformer weights, or reaction barriers
    Thermo {
        /// Conformer log files or directories (omitted when using --reactants / --products)
        paths: Vec<PathBuf>,
        /// Reactant log file(s) for reaction / activation-barrier thermochemistry
        #[arg(long, num_args = 1..)]
        reactants: Vec<PathBuf>,
        /// Product (or transition-state) log file(s) for reaction / barrier thermochemistry
        #[arg(long, num_args = 1..)]
        products: Vec<PathBuf>,
        /// Treat --products as a transition state and compute Eyring rate constant k(T) and t_1/2
        #[arg(long)]
        ts: bool,
        /// Recurse into subdirectories
        #[arg(short, long)]
        recursive: bool,
        /// Temperature in Kelvin (default: 298.15)
        #[arg(short = 'T', long, default_value_t = 298.15)]
        temp: f64,
        /// Pressure in atmospheres (default: 1.0)
        #[arg(short = 'P', long, default_value_t = 1.0)]
        pressure: f64,
        /// Solution standard-state concentration in mol/L (e.g. 1.0 for 1 atm -> 1 M shift)
        #[arg(long)]
        conc: Option<f64>,
        /// Grimme quasi-RRHO frequency cutoff in cm^-1 (default: 100.0; 0 for pure RRHO)
        #[arg(long, default_value_t = 100.0)]
        qrrho_cutoff: f64,
        /// Use pure RRHO instead of Grimme quasi-RRHO
        #[arg(long)]
        pure_rrho: bool,
        /// Rank conformers by electronic SCF energy only (useful when files lack frequencies)
        #[arg(long)]
        electronic: bool,
        /// Harmonic frequency scaling factor (default: 1.0)
        #[arg(long, default_value_t = 1.0)]
        freq_scale: f64,
        /// Rotational symmetry number sigma (default: 1)
        #[arg(long, default_value_t = 1)]
        symmetry: usize,
        /// Worker threads (defaults to CPU count)
        #[arg(short, long)]
        jobs: Option<usize>,
        /// Output full thermochemistry report as JSON
        #[arg(long)]
        json: bool,
        /// Output conformer table as CSV
        #[arg(long)]
        csv: bool,
    },

    /// Compare two calculations (dE, dH, dG, Kabsch all-atom & heavy-atom RMSD, orbital/dipole shifts)
    Diff {
        /// Reference calculation file (A)
        file_a: PathBuf,
        /// Target calculation file (B, reported as B - A)
        file_b: PathBuf,
        /// Temperature in Kelvin for quasi-RRHO dG comparison
        #[arg(short = 'T', long, default_value_t = 298.15)]
        temp: f64,
        /// Output comparison as JSON
        #[arg(long)]
        json: bool,
    },

    /// Broaden and plot an IR, Raman, or UV-Vis spectrum in the terminal or export CSV/JSON
    Spectrum {
        /// Input log file containing frequencies (IR/Raman) or excited states (UV-Vis)
        path: PathBuf,
        /// Spectrum type: ir, raman, or uv
        #[arg(short = 't', long = "type", value_enum, default_value_t = SpectrumTypeArg::Ir)]
        kind: SpectrumTypeArg,
        /// Broadening FWHM (cm^-1 for IR/Raman, eV for UV-Vis)
        #[arg(long)]
        fwhm: Option<f64>,
        /// Lower X bound (cm^-1 or nm)
        #[arg(long)]
        min: Option<f64>,
        /// Upper X bound (cm^-1 or nm)
        #[arg(long)]
        max: Option<f64>,
        /// Number of broadened grid points
        #[arg(long, default_value_t = 400)]
        points: usize,
        /// Braille chart width in terminal columns
        #[arg(long, default_value_t = 72)]
        width: usize,
        /// Braille chart height in terminal rows
        #[arg(long, default_value_t = 16)]
        height: usize,
        /// Output broadened curve as CSV (x,y)
        #[arg(long)]
        csv: bool,
        /// Output broadened curve and peaks as JSON
        #[arg(long)]
        json: bool,
    },

    /// Stream-parse files/directories in parallel and export to Parquet, NPZ, extXYZ, XYZ, JSONL, CSV, or CJSON
    Export {
        /// Input log files or directories
        #[arg(required = true)]
        paths: Vec<PathBuf>,
        /// Output file path (extension infers format unless --format is passed)
        #[arg(short, long)]
        output: PathBuf,
        /// Explicit format: parquet, npz, extxyz, xyz, jsonl, csv, cjson
        #[arg(long)]
        format: Option<String>,
        /// Export one row/frame per optimization step instead of only final geometries
        #[arg(long)]
        trajectories: bool,
        /// Recurse into subdirectories
        #[arg(short, long)]
        recursive: bool,
        /// File glob filter(s) when scanning directories (e.g. --glob "*.out")
        #[arg(long = "glob")]
        patterns: Vec<String>,
        /// Files per streaming chunk / Parquet row group (default: 256)
        #[arg(long, default_value_t = DEFAULT_STREAM_CHUNK_SIZE)]
        chunk_size: usize,
        /// Worker threads (defaults to CPU count)
        #[arg(short, long)]
        jobs: Option<usize>,
        /// Exit non-zero if any input file fails to parse
        #[arg(long)]
        strict: bool,
    },

    /// Generate shell completion scripts for bash, zsh, fish, powershell, or elvish
    Completions {
        /// Target shell
        shell: Shell,
    },
}

pub fn run_from_args(args: Vec<String>) -> Result<i32, String> {
    let cli = match Cli::try_parse_from(args) {
        Ok(cli) => cli,
        Err(err) => {
            let code = if err.use_stderr() { 2 } else { 0 };
            let _ = err.print();
            return Ok(code);
        }
    };

    match cli.command {
        Commands::Inspect {
            path,
            format,
            json,
            no_color,
        } => cmd_inspect(path, format, json, no_color),
        Commands::Get {
            attrs,
            paths,
            recursive,
            jobs,
            json,
        } => cmd_get(&attrs, paths, recursive, jobs, json),
        Commands::Check {
            paths,
            recursive,
            jobs,
            fail_on_imag,
            max_s2_dev,
            dedup_rmsd,
            json,
        } => cmd_check(
            paths,
            recursive,
            jobs,
            fail_on_imag,
            max_s2_dev,
            dedup_rmsd,
            json,
        ),
        Commands::Thermo {
            paths,
            reactants,
            products,
            ts,
            recursive,
            temp,
            pressure,
            conc,
            qrrho_cutoff,
            pure_rrho,
            electronic,
            freq_scale,
            symmetry,
            jobs,
            json,
            csv,
        } => cmd_thermo(
            paths,
            reactants,
            products,
            ts,
            recursive,
            ThermoOptions {
                temperature_k: temp,
                pressure_atm: pressure,
                concentration_m: conc,
                qrrho_cutoff_cm1: if pure_rrho { 0.0 } else { qrrho_cutoff },
                freq_scale,
                symmetry_number: symmetry,
                ..Default::default()
            },
            electronic,
            jobs,
            json,
            csv,
        ),
        Commands::Diff {
            file_a,
            file_b,
            temp,
            json,
        } => cmd_diff(file_a, file_b, temp, json),
        Commands::Spectrum {
            path,
            kind,
            fwhm,
            min,
            max,
            points,
            width,
            height,
            csv,
            json,
        } => cmd_spectrum(path, kind, fwhm, min, max, points, width, height, csv, json),
        Commands::Export {
            paths,
            output,
            format,
            trajectories,
            recursive,
            patterns,
            chunk_size,
            jobs,
            strict,
        } => cmd_export(
            paths,
            output,
            format,
            trajectories,
            recursive,
            patterns,
            chunk_size,
            jobs,
            strict,
        ),
        Commands::Completions { shell } => {
            let mut cmd = Cli::command();
            generate(shell, &mut cmd, "kohn", &mut io::stdout());
            Ok(0)
        }
    }
}

struct Palette {
    bold: &'static str,
    dim: &'static str,
    green: &'static str,
    red: &'static str,
    yellow: &'static str,
    cyan: &'static str,
    reset: &'static str,
}

impl Palette {
    fn detect(no_color: bool) -> Self {
        let use_color =
            !no_color && std::env::var_os("NO_COLOR").is_none() && io::stdout().is_terminal();
        if use_color {
            Self {
                bold: "\x1b[1m",
                dim: "\x1b[2m",
                green: "\x1b[32m",
                red: "\x1b[31m",
                yellow: "\x1b[33m",
                cyan: "\x1b[36m",
                reset: "\x1b[0m",
            }
        } else {
            Self {
                bold: "",
                dim: "",
                green: "",
                red: "",
                yellow: "",
                cyan: "",
                reset: "",
            }
        }
    }
}

fn cmd_inspect(
    path: PathBuf,
    format: Option<String>,
    as_json: bool,
    no_color: bool,
) -> Result<i32, String> {
    let pkg = match format {
        Some(f) => Some(f.parse::<Package>().map_err(|e| e.to_string())?),
        None => None,
    };
    let calc = kohn_core::parse_file(&path, pkg).map_err(|e| e.to_string())?;
    if as_json {
        let s = serde_json::to_string_pretty(&calc).map_err(|e| e.to_string())?;
        println!("{s}");
        return Ok(0);
    }

    let p = Palette::detect(no_color);
    let ver = calc.package_version.as_deref().unwrap_or("unknown");
    let formula = calc.formula().unwrap_or_else(|| "?".to_string());
    let natom = calc.natom.map_or("?".to_string(), |n| n.to_string());
    let status = if calc.success {
        format!("{}OK{}", p.green, p.reset)
    } else {
        format!("{}FAILED{}", p.red, p.reset)
    };
    println!(
        "{}{}{}  {}[{} {}]{}  status={status}",
        p.bold,
        path.display(),
        p.reset,
        p.cyan,
        calc.package,
        ver,
        p.reset,
    );

    if calc.functional.is_some() || calc.basis_set.is_some() || calc.solvent_model.is_some() {
        let func = calc.functional.as_deref().unwrap_or("?");
        let basis = calc.basis_set.as_deref().unwrap_or("?");
        let solv = match (calc.solvent_model.as_deref(), calc.solvent.as_deref()) {
            (Some(m), Some(s)) => format!("  Solvent: {m} ({s})"),
            (Some(m), None) => format!("  Solvent: {m}"),
            (None, Some(s)) => format!("  Solvent: {s}"),
            (None, None) => String::new(),
        };
        println!("  Method:       {func} / {basis}{solv}");
    }

    let mw = calc
        .molecular_weight()
        .map(|m| format!(", {m:.2} Da"))
        .unwrap_or_default();
    println!(
        "  Formula:      {formula} ({natom} atoms{mw})  Charge: {}  Mult: {}  Steps: {}",
        opt_disp(calc.charge),
        opt_disp(calc.mult),
        calc.nsteps()
    );

    if let Some(cell) = calc.final_cell() {
        let norm = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        let fermi = calc
            .fermi_energy_ev
            .map(|f| format!("  Fermi: {f:.4} eV"))
            .unwrap_or_default();
        let mag = calc
            .total_magnetization
            .map(|m| format!("  Mag: {m:.3} uB"))
            .unwrap_or_default();
        println!(
            "  Periodic:     a={:.3} A  b={:.3} A  c={:.3} A{fermi}{mag}",
            norm(cell[0]),
            norm(cell[1]),
            norm(cell[2])
        );
    }

    if let Some(opt) = calc.optdone {
        let opt_str = if opt {
            format!("{}converged{}", p.green, p.reset)
        } else {
            format!("{}NOT converged{}", p.red, p.reset)
        };
        let spark = calc
            .scfenergies
            .as_deref()
            .filter(|s| s.len() >= 2)
            .map(|s| {
                let d_kcal =
                    hartree_to_kcal(kohn_core::constants::ev_to_hartree(s[s.len() - 1] - s[0]));
                format!("  {}  dE={d_kcal:+.2} kcal/mol", render_sparkline(s))
            })
            .unwrap_or_default();
        println!("  Optimization: {opt_str}{spark}");
    } else if let Some(scfs) = calc.scfenergies.as_deref().filter(|s| s.len() >= 3) {
        println!("  Energy trace: {}", render_sparkline(scfs));
    }

    if let (Some(e_ev), Some(e_ha)) = (calc.final_energy_ev(), calc.final_energy_ha()) {
        println!("  Final SCF:    {e_ha:.8} Ha  ({e_ev:.6} eV)");
    }
    if let Some(gap) = calc.homo_lumo_gap_ev() {
        println!("  HOMO-LUMO:    {gap:.4} eV");
    }
    if let Some(s2) = calc.s2 {
        let dev_str = match (calc.expected_s2(), calc.s2_deviation()) {
            (Some(ideal), Some(dev)) if dev > 0.10 => {
                format!(
                    "  (ideal {ideal:.4}, {}dev={dev:.4} SPIN CONTAMINATED{})",
                    p.yellow, p.reset
                )
            }
            (Some(ideal), Some(dev)) => format!("  (ideal {ideal:.4}, dev={dev:.4})"),
            _ => String::new(),
        };
        println!("  <S^2>:        {s2:.4}{dev_str}");
    }
    if let Some(dip) = calc.dipole_magnitude() {
        let pol = calc
            .isotropic_polarizability()
            .map(|a| format!("   alpha_iso={a:.2} Bohr^3"))
            .unwrap_or_default();
        println!("  Dipole:       {dip:.4} Debye{pol}");
    } else if let Some(a) = calc.isotropic_polarizability() {
        println!("  Polariz.:     alpha_iso={a:.2} Bohr^3");
    }

    let inspect_t = calc.temperature.unwrap_or(298.15);
    let inspect_p = calc.pressure.unwrap_or(1.0);
    let qrrho = compute_thermo(
        &calc,
        &ThermoOptions {
            temperature_k: inspect_t,
            pressure_atm: inspect_p,
            ..Default::default()
        },
    )
    .ok();
    if calc.zpve.is_some() || calc.freeenergy.is_some() || qrrho.is_some() {
        let qrrho_str = qrrho
            .as_ref()
            .map(|tr| format!("  G_qRRHO={:.6}", tr.gibbs_qrrho_ha))
            .unwrap_or_default();
        println!(
            "  Thermo (Ha):  ZPVE={}  H={}  G={}{qrrho_str}  T={inspect_t:.2} K",
            opt_f64(calc.zpve.or(qrrho.as_ref().map(|t| t.zpve_ha)), 6),
            opt_f64(calc.enthalpy.or(qrrho.as_ref().map(|t| t.enthalpy_ha)), 6),
            opt_f64(
                calc.freeenergy.or(qrrho.as_ref().map(|t| t.gibbs_rrho_ha)),
                6
            ),
        );
    }
    if let Some(freqs) = &calc.vibfreqs {
        let n_imag = calc.num_imaginary_freqs().unwrap_or(0);
        let min_f = calc.min_vibfreq().unwrap_or(0.0);
        let imag_badge = if n_imag > 0 {
            format!("{}imaginary={n_imag}{}", p.yellow, p.reset)
        } else {
            format!("{}imaginary=0{}", p.green, p.reset)
        };
        println!(
            "  Vibrations:   {} modes  min={min_f:.2} cm^-1  {imag_badge}",
            freqs.len()
        );
    }
    if let Some(et) = &calc.etenergies {
        if let Some(&first) = et.first() {
            let nm = if first > 0.0 { 1.0e7 / first } else { 0.0 };
            let osc = calc
                .etoscs
                .as_deref()
                .and_then(|o| o.first().copied())
                .map(|f| format!(", f={f:.4}"))
                .unwrap_or_default();
            println!(
                "  Excited:      {} states  lowest={first:.1} cm^-1 ({nm:.1} nm{osc})",
                et.len()
            );
        }
    }
    if let Some(wt) = calc.wall_time_s {
        println!("  Wall time:    {wt:.2} s");
    }
    if !calc.warnings.is_empty() {
        println!(
            "  {}Warnings:     {}{}",
            p.dim,
            calc.warnings.len(),
            p.reset
        );
        for w in calc.warnings.iter().take(5) {
            println!("    - {}", w.message);
        }
    }
    Ok(0)
}

fn cmd_get(
    attrs_raw: &str,
    paths: Vec<PathBuf>,
    recursive: bool,
    jobs: Option<usize>,
    as_json: bool,
) -> Result<i32, String> {
    let attrs: Vec<&str> = attrs_raw
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if attrs.is_empty() {
        return Err("at least one attribute name is required".to_string());
    }
    let probe = CalcData::new(Package::Gaussian);
    for &attr in &attrs {
        if extract_attr(&probe, attr).is_none() {
            return Err(format!("unknown attribute '{attr}'"));
        }
    }

    let opts = BatchOptions {
        recursive,
        jobs,
        ..Default::default()
    };
    let entries = parse_batch(&paths, &opts).map_err(|e| e.to_string())?;

    if as_json {
        let mut rows = Vec::with_capacity(entries.len());
        for entry in &entries {
            let mut obj = Map::new();
            obj.insert("path".to_string(), json!(entry.path));
            if let Some(calc) = &entry.data {
                for &attr in &attrs {
                    let val = extract_attr(calc, attr)
                        .ok_or_else(|| format!("unknown attribute '{attr}'"))?;
                    obj.insert(attr.to_string(), val);
                }
            } else {
                obj.insert("error".to_string(), json!(entry.error));
            }
            rows.push(Value::Object(obj));
        }
        println!(
            "{}",
            serde_json::to_string_pretty(&rows).map_err(|e| e.to_string())?
        );
        return Ok(0);
    }

    for entry in &entries {
        if let Some(calc) = &entry.data {
            let mut parts = Vec::with_capacity(attrs.len());
            for &attr in &attrs {
                let val = extract_attr(calc, attr)
                    .ok_or_else(|| format!("unknown attribute '{attr}'"))?;
                parts.push(format!("{attr}={val}"));
            }
            println!("{}: {}", entry.path, parts.join("  "));
        } else {
            println!(
                "{}: ERROR {}",
                entry.path,
                entry.error.as_deref().unwrap_or("unknown")
            );
        }
    }
    Ok(0)
}

fn cmd_check(
    paths: Vec<PathBuf>,
    recursive: bool,
    jobs: Option<usize>,
    fail_on_imag: bool,
    max_s2_dev: f64,
    dedup_rmsd: Option<f64>,
    as_json: bool,
) -> Result<i32, String> {
    let t0 = Instant::now();
    let opts = BatchOptions {
        recursive,
        jobs,
        ..Default::default()
    };
    let entries = parse_batch(&paths, &opts).map_err(|e| e.to_string())?;

    let mut ok_count = 0usize;
    let mut parse_err_count = 0usize;
    let mut failed_term_count = 0usize;
    let mut unconverged_opt_count = 0usize;
    let mut imag_count = 0usize;
    let mut spin_contam_count = 0usize;
    let mut dup_count = 0usize;
    let mut issues: Vec<Value> = Vec::new();

    // Optional Kabsch RMSD duplicate detection bucketed by (formula, natom).
    let mut dup_of: BTreeMap<usize, (String, f64)> = BTreeMap::new();
    if let Some(thresh) = dedup_rmsd {
        let mut buckets: BTreeMap<(String, usize), Vec<usize>> = BTreeMap::new();
        for (idx, entry) in entries.iter().enumerate() {
            if let Some(calc) = &entry.data {
                if let (Some(formula), Some(natom)) = (calc.formula(), calc.natom) {
                    if calc.final_coords().is_some() {
                        buckets.entry((formula, natom)).or_default().push(idx);
                    }
                }
            }
        }
        for idxs in buckets.values() {
            let mut kept: Vec<usize> = Vec::new();
            for &idx in idxs {
                let cur = entries[idx].data.as_ref().unwrap();
                let mut matched = None;
                for &ref_idx in &kept {
                    let prev = entries[ref_idx].data.as_ref().unwrap();
                    if let Ok(r) = calc_rmsd(prev, cur) {
                        if r.all_atom_rmsd < thresh {
                            matched = Some((entries[ref_idx].path.clone(), r.all_atom_rmsd));
                            break;
                        }
                    }
                }
                if let Some(m) = matched {
                    dup_of.insert(idx, m);
                } else {
                    kept.push(idx);
                }
            }
        }
    }

    for (idx, entry) in entries.iter().enumerate() {
        let Some(calc) = &entry.data else {
            parse_err_count += 1;
            issues.push(json!({
                "path": entry.path,
                "status": "parse_error",
                "detail": entry.error,
            }));
            continue;
        };

        let mut flags: Vec<&'static str> = Vec::new();
        if !calc.success {
            failed_term_count += 1;
            flags.push("abnormal_termination");
        }
        if calc.optdone == Some(false) {
            unconverged_opt_count += 1;
            flags.push("opt_not_converged");
        }
        let n_imag = calc.num_imaginary_freqs().unwrap_or(0);
        if n_imag > 0 {
            imag_count += 1;
            flags.push("imaginary_freqs");
        }
        let s2_dev = calc.s2_deviation();
        if s2_dev.is_some_and(|d| d > max_s2_dev) {
            spin_contam_count += 1;
            flags.push("spin_contamination");
        }
        let dup_info = dup_of.get(&idx);
        if dup_info.is_some() {
            dup_count += 1;
            flags.push("duplicate_geometry");
        }

        if flags.is_empty() {
            ok_count += 1;
        } else {
            let mut obj = json!({
                "path": entry.path,
                "package": calc.package.as_str(),
                "formula": calc.formula(),
                "flags": flags,
                "num_imag_freqs": n_imag,
                "min_vibfreq_cm1": calc.min_vibfreq(),
                "s2_deviation": s2_dev,
            });
            if let Some((ref_path, rmsd)) = dup_info {
                obj["duplicate_of"] = json!(ref_path);
                obj["rmsd_angstrom"] = json!(rmsd);
            }
            issues.push(obj);
        }
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let has_hard_fail = parse_err_count > 0
        || failed_term_count > 0
        || unconverged_opt_count > 0
        || (fail_on_imag && imag_count > 0);

    if as_json {
        let report = json!({
            "total": entries.len(),
            "ok": ok_count,
            "parse_errors": parse_err_count,
            "abnormal_terminations": failed_term_count,
            "unconverged_optimizations": unconverged_opt_count,
            "imaginary_frequency_files": imag_count,
            "spin_contaminated_files": spin_contam_count,
            "duplicate_geometries": dup_count,
            "elapsed_ms": elapsed_ms,
            "issues": issues,
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "Checked {} files in {:.1} ms: {} ok, {} abnormal, {} unconverged, {} imaginary, {} spin-contam, {} duplicates, {} parse errors",
            entries.len(),
            elapsed_ms,
            ok_count,
            failed_term_count,
            unconverged_opt_count,
            imag_count,
            spin_contam_count,
            dup_count,
            parse_err_count
        );
        for item in &issues {
            let p = item["path"].as_str().unwrap_or("?");
            if let Some(detail) = item["detail"].as_str() {
                println!("  [PARSE ERROR] {p}: {detail}");
            } else {
                let flags: Vec<&str> = item["flags"]
                    .as_array()
                    .map(|a| a.iter().filter_map(Value::as_str).collect())
                    .unwrap_or_default();
                let extra = if let Some(ref_p) = item["duplicate_of"].as_str() {
                    let r = item["rmsd_angstrom"].as_f64().unwrap_or(0.0);
                    format!(" (RMSD={r:.4} A vs {ref_p})")
                } else {
                    String::new()
                };
                println!("  [{}] {p}{extra}", flags.join(", "));
            }
        }
    }

    Ok(if has_hard_fail { 1 } else { 0 })
}

#[allow(clippy::too_many_arguments)]
fn cmd_thermo(
    paths: Vec<PathBuf>,
    reactants: Vec<PathBuf>,
    products: Vec<PathBuf>,
    is_ts: bool,
    recursive: bool,
    opts: ThermoOptions,
    electronic_only: bool,
    jobs: Option<usize>,
    as_json: bool,
    as_csv: bool,
) -> Result<i32, String> {
    if !reactants.is_empty() || !products.is_empty() {
        if reactants.is_empty() || products.is_empty() {
            return Err("reaction mode requires both --reactants and --products".to_string());
        }
        let r_calcs: Vec<CalcData> = reactants
            .iter()
            .map(|p| kohn_core::parse_file(p, None))
            .collect::<kohn_core::model::Result<_>>()
            .map_err(|e| e.to_string())?;
        let p_calcs: Vec<CalcData> = products
            .iter()
            .map(|p| kohn_core::parse_file(p, None))
            .collect::<kohn_core::model::Result<_>>()
            .map_err(|e| e.to_string())?;

        let r_refs: Vec<&CalcData> = r_calcs.iter().collect();
        let p_refs: Vec<&CalcData> = p_calcs.iter().collect();
        let rxn = reaction_thermo(&r_refs, &p_refs, is_ts, &opts).map_err(|e| e.to_string())?;

        if as_json {
            println!(
                "{}",
                serde_json::to_string_pretty(&rxn).map_err(|e| e.to_string())?
            );
            return Ok(0);
        }

        let label = if is_ts {
            "Activation Barrier (TS - Reactants)"
        } else {
            "Reaction Thermochemistry (Products - Reactants)"
        };
        let conc_note = opts
            .concentration_m
            .map(|c| format!(", c={c} M"))
            .unwrap_or_default();
        println!(
            "{label}  [T={:.2} K, P={:.2} atm, qRRHO={:.0} cm^-1{conc_note}]",
            rxn.temperature_k, rxn.pressure_atm, opts.qrrho_cutoff_cm1
        );
        println!(
            "  dE_elec : {:+12.6} Ha  ({:+9.3} kcal/mol  {:+9.3} kJ/mol  {:+8.4} eV)",
            rxn.delta_e_ha, rxn.delta_e_kcal, rxn.delta_e_kj, rxn.delta_e_ev
        );
        println!(
            "  dH      : {:+12.6} Ha  ({:+9.3} kcal/mol  {:+9.3} kJ/mol  {:+8.4} eV)",
            rxn.delta_h_ha, rxn.delta_h_kcal, rxn.delta_h_kj, rxn.delta_h_ev
        );
        println!(
            "  dG_RRHO : {:+12.6} Ha  ({:+9.3} kcal/mol  {:+9.3} kJ/mol  {:+8.4} eV)",
            rxn.delta_g_rrho_ha, rxn.delta_g_rrho_kcal, rxn.delta_g_rrho_kj, rxn.delta_g_rrho_ev
        );
        println!(
            "  dG_qRRHO: {:+12.6} Ha  ({:+9.3} kcal/mol  {:+9.3} kJ/mol  {:+8.4} eV)",
            rxn.delta_g_qrrho_ha,
            rxn.delta_g_qrrho_kcal,
            rxn.delta_g_qrrho_kj,
            rxn.delta_g_qrrho_ev
        );
        if is_ts {
            if let Some(k) = rxn.eyring_rate_s1 {
                let hl = rxn
                    .half_life_s
                    .map(|t| format!("   t_1/2 = {t:.3e} s"))
                    .unwrap_or_default();
                println!("  Eyring  : k(T) = {k:.4e} s^-1{hl}");
            }
        } else {
            println!("  K_eq    : {:.4e}", rxn.k_eq);
        }
        return Ok(0);
    }

    if paths.is_empty() {
        return Err(
            "provide one or more conformer files/directories, or --reactants/--products"
                .to_string(),
        );
    }

    let bopts = BatchOptions {
        recursive,
        jobs,
        ..Default::default()
    };
    let entries = parse_batch(&paths, &bopts).map_err(|e| e.to_string())?;
    let failed_count = entries.iter().filter(|e| e.data.is_none()).count();
    if failed_count > 0 && !as_json {
        eprintln!(
            "warning: skipped {failed_count} file(s) that failed to parse; run `kohn check` for details"
        );
    }
    let stripped: Vec<(String, CalcData)> = if electronic_only {
        entries
            .into_iter()
            .filter_map(|e| {
                e.data.map(|mut c| {
                    c.vibfreqs = None;
                    c.freeenergy = None;
                    (e.path, c)
                })
            })
            .collect()
    } else {
        entries
            .into_iter()
            .filter_map(|e| e.data.map(|c| (e.path, c)))
            .collect()
    };
    let pairs: Vec<(String, &CalcData)> = stripped.iter().map(|(p, c)| (p.clone(), c)).collect();
    if pairs.is_empty() {
        return Err("no parseable calculations found".to_string());
    }

    let ensemble = boltzmann_ensemble(&pairs, &opts).map_err(|e| e.to_string())?;
    let has_thermo_src = ensemble
        .conformers
        .iter()
        .any(|c| c.energy_source != kohn_core::thermo::EnergySource::Electronic);
    let has_elec_src = ensemble
        .conformers
        .iter()
        .any(|c| c.energy_source == kohn_core::thermo::EnergySource::Electronic);
    let mixed_sources = has_thermo_src && has_elec_src;

    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&ensemble).map_err(|e| e.to_string())?
        );
        return Ok(0);
    }

    if as_csv {
        println!("file,source,e_ha,g_ha,rel_g_kcal,rel_g_kj,weight_pct,cumul_pct");
        for c in &ensemble.conformers {
            println!(
                "\"{}\",{},{:.8},{:.8},{:.4},{:.4},{:.3},{:.3}",
                c.label.replace('"', "\"\""),
                energy_source_label(c.energy_source),
                c.e_ha,
                c.g_ha,
                c.rel_g_kcal,
                c.rel_g_kj,
                c.weight * 100.0,
                c.cumulative_weight * 100.0
            );
        }
        return Ok(0);
    }

    let mode = if electronic_only {
        "Electronic E_SCF".to_string()
    } else if opts.qrrho_cutoff_cm1 > 0.0 {
        format!("Grimme qRRHO (w0={:.0} cm^-1)", opts.qrrho_cutoff_cm1)
    } else {
        "RRHO".to_string()
    };
    println!(
        "Boltzmann Conformer Ensemble  [T={:.2} K, {mode}, N={}]",
        ensemble.temperature_k,
        ensemble.conformers.len()
    );
    if mixed_sources {
        eprintln!(
            "warning: mixed energy sources (thermal G vs electronic E without ZPVE); re-run with --electronic to compare SCF energies uniformly"
        );
    }
    println!(
        "{:<32} {:<7} {:>14} {:>14} {:>9} {:>9} {:>8} {:>8}",
        "File", "Source", "E (Ha)", "G (Ha)", "dG kcal", "dG kJ", "Pop %", "Cumul %"
    );
    println!("{}", "-".repeat(109));
    for c in &ensemble.conformers {
        let short = std::path::Path::new(&c.label)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(&c.label);
        println!(
            "{:<32} {:<7} {:>14.6} {:>14.6} {:>9.3} {:>9.3} {:>7.2}% {:>7.2}%",
            truncate_str(short, 32),
            energy_source_label(c.energy_source),
            c.e_ha,
            c.g_ha,
            c.rel_g_kcal,
            c.rel_g_kj,
            c.weight * 100.0,
            c.cumulative_weight * 100.0
        );
    }
    println!("{}", "-".repeat(109));
    println!(
        "Boltzmann averages: <E>={:.8} Ha  <G>={:.8} Ha  G_ens={:.8} Ha",
        ensemble.avg_e_ha, ensemble.avg_g_ha, ensemble.ensemble_g_ha
    );
    if ensemble.avg_dipole_debye.is_some() || ensemble.avg_homo_lumo_ev.is_some() {
        println!(
            "                    <Dipole>={} Debye   <HOMO-LUMO>={} eV",
            opt_f64(ensemble.avg_dipole_debye, 4),
            opt_f64(ensemble.avg_homo_lumo_ev, 4)
        );
    }
    Ok(0)
}

fn cmd_diff(file_a: PathBuf, file_b: PathBuf, temp: f64, as_json: bool) -> Result<i32, String> {
    let a = kohn_core::parse_file(&file_a, None).map_err(|e| e.to_string())?;
    let b = kohn_core::parse_file(&file_b, None).map_err(|e| e.to_string())?;

    let de_ha = match (a.final_energy_ha(), b.final_energy_ha()) {
        (Some(ea), Some(eb)) => Some(eb - ea),
        _ => None,
    };
    let opts = ThermoOptions {
        temperature_k: temp,
        ..Default::default()
    };
    let ta = compute_thermo(&a, &opts).ok();
    let tb = compute_thermo(&b, &opts).ok();
    let (dg_ha, dg_is_qrrho) = match (&ta, &tb) {
        (Some(x), Some(y)) => (Some(y.gibbs_qrrho_ha - x.gibbs_qrrho_ha), true),
        _ => match (a.freeenergy, b.freeenergy) {
            (Some(ga), Some(gb)) => (Some(gb - ga), false),
            _ => (None, false),
        },
    };
    let dh_ha = match (&ta, &tb) {
        (Some(x), Some(y)) => Some(y.enthalpy_ha - x.enthalpy_ha),
        _ => match (a.enthalpy, b.enthalpy) {
            (Some(ha), Some(hb)) => Some(hb - ha),
            _ => None,
        },
    };
    let rmsd = calc_rmsd(&a, &b).ok();
    let d_gap = match (a.homo_lumo_gap_ev(), b.homo_lumo_gap_ev()) {
        (Some(ga), Some(gb)) => Some(gb - ga),
        _ => None,
    };
    let d_dip = match (a.dipole_magnitude(), b.dipole_magnitude()) {
        (Some(da), Some(db)) => Some(db - da),
        _ => None,
    };

    if as_json {
        let out = json!({
            "file_a": file_a.to_string_lossy(),
            "file_b": file_b.to_string_lossy(),
            "delta_e_ha": de_ha,
            "delta_e_kcal": de_ha.map(hartree_to_kcal),
            "delta_e_kj": de_ha.map(hartree_to_kj),
            "delta_e_ev": de_ha.map(hartree_to_ev),
            "delta_h_ha": dh_ha,
            "delta_h_kcal": dh_ha.map(hartree_to_kcal),
            "delta_g_ha": dg_ha,
            "delta_g_kcal": dg_ha.map(hartree_to_kcal),
            "delta_g_source": dg_ha.map(|_| if dg_is_qrrho { "qrrho" } else { "parsed" }),
            "delta_g_qrrho_ha": if dg_is_qrrho { dg_ha } else { None },
            "delta_g_qrrho_kcal": if dg_is_qrrho { dg_ha.map(hartree_to_kcal) } else { None },
            "rmsd": rmsd,
            "delta_homo_lumo_ev": d_gap,
            "delta_dipole_debye": d_dip,
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())?
        );
        return Ok(0);
    }

    println!(
        "Diff (B - A): {}  vs  {}",
        file_b.display(),
        file_a.display()
    );
    if let Some(de) = de_ha {
        println!(
            "  dE_elec   : {:+12.6} Ha  ({:+9.3} kcal/mol  {:+9.3} kJ/mol  {:+8.4} eV)",
            de,
            hartree_to_kcal(de),
            hartree_to_kj(de),
            hartree_to_ev(de)
        );
    }
    if let Some(dh) = dh_ha {
        println!(
            "  dH        : {:+12.6} Ha  ({:+9.3} kcal/mol  {:+9.3} kJ/mol)",
            dh,
            hartree_to_kcal(dh),
            hartree_to_kj(dh)
        );
    }
    if let Some(dg) = dg_ha {
        let (lbl, note) = if dg_is_qrrho {
            ("dG_qRRHO  ", format!("  [T={temp:.2} K]"))
        } else {
            ("dG (log)  ", String::new())
        };
        println!(
            "  {lbl}: {:+12.6} Ha  ({:+9.3} kcal/mol  {:+9.3} kJ/mol){note}",
            dg,
            hartree_to_kcal(dg),
            hartree_to_kj(dg)
        );
    }
    if let Some(r) = rmsd {
        let heavy = r
            .heavy_atom_rmsd
            .map(|h| format!("   heavy-atom={h:.4} A ({} heavy)", r.n_heavy))
            .unwrap_or_default();
        println!(
            "  RMSD      : all-atom={:.4} A{heavy}   max_disp={:.4} A",
            r.all_atom_rmsd, r.max_atom_disp
        );
    }
    if let Some(dg) = d_gap {
        println!("  dHOMO-LUMO: {dg:+.4} eV");
    }
    if let Some(dd) = d_dip {
        println!("  dDipole   : {dd:+.4} Debye");
    }
    Ok(0)
}

#[allow(clippy::too_many_arguments)]
fn cmd_spectrum(
    path: PathBuf,
    kind_arg: SpectrumTypeArg,
    fwhm: Option<f64>,
    min_x: Option<f64>,
    max_x: Option<f64>,
    points: usize,
    width: usize,
    height: usize,
    as_csv: bool,
    as_json: bool,
) -> Result<i32, String> {
    let calc = kohn_core::parse_file(&path, None).map_err(|e| e.to_string())?;
    let kind = match kind_arg {
        SpectrumTypeArg::Ir => SpectrumKind::Ir,
        SpectrumTypeArg::Raman => SpectrumKind::Raman,
        SpectrumTypeArg::Uv => SpectrumKind::UvVis,
    };
    let (def_min, def_max) = kind.default_range();
    let x_min = min_x.unwrap_or(def_min);
    let x_max = max_x.unwrap_or(def_max);
    let width_fwhm = fwhm.unwrap_or_else(|| kind.default_fwhm());

    let curve =
        broaden_from_calc(&calc, kind, x_min, x_max, points, width_fwhm).ok_or_else(|| {
            format!(
                "file '{}' does not contain stick data for {:?} spectrum",
                path.display(),
                kind
            )
        })?;
    let peaks = find_peaks(&curve, 6);

    if as_json {
        let out = json!({
            "path": path.to_string_lossy(),
            "kind": kind,
            "fwhm": width_fwhm,
            "peaks": peaks,
            "points": curve,
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())?
        );
        return Ok(0);
    }

    if as_csv {
        println!("x,y");
        for pt in &curve {
            println!("{:.4},{:.6}", pt.x, pt.y);
        }
        return Ok(0);
    }

    let kind_label = match kind {
        SpectrumKind::Ir => "IR",
        SpectrumKind::Raman => "Raman",
        SpectrumKind::UvVis => "UV-Vis",
    };
    let title = format!(
        "{kind_label} Spectrum — {} ({})",
        calc.formula().unwrap_or_else(|| "?".to_string()),
        path.file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("unknown")
    );
    let plot = render_braille_plot(
        &curve,
        width,
        height,
        &title,
        kind.default_x_label(),
        kind.invert_x(),
    );
    println!("{plot}");
    Ok(0)
}

#[allow(clippy::too_many_arguments)]
fn cmd_export(
    paths: Vec<PathBuf>,
    output: PathBuf,
    format: Option<String>,
    trajectories: bool,
    recursive: bool,
    patterns: Vec<String>,
    chunk_size: usize,
    jobs: Option<usize>,
    strict: bool,
) -> Result<i32, String> {
    let fmt = match format {
        Some(f) => f.parse::<ExportFormat>().map_err(|e| e.to_string())?,
        None => ExportFormat::from_path(&output).ok_or_else(|| {
            format!(
                "could not infer export format from '{}'; pass --format",
                output.display()
            )
        })?,
    };

    let t0 = Instant::now();
    let opts = BatchOptions {
        recursive,
        patterns,
        jobs,
        package: None,
    };
    let stats = export_streaming(&paths, &opts, &output, fmt, trajectories, chunk_size)
        .map_err(|e| e.to_string())?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    println!(
        "Exported {} rows/frames from {}/{} files ({} errors) -> {} in {:.1} ms",
        stats.rows,
        stats.parsed,
        stats.total_files,
        stats.errors,
        output.display(),
        elapsed_ms
    );

    if strict && stats.errors > 0 {
        return Ok(1);
    }
    Ok(0)
}

fn extract_attr(calc: &CalcData, name: &str) -> Option<Value> {
    match name {
        "package" => Some(json!(calc.package.as_str())),
        "package_version" => Some(json!(calc.package_version)),
        "functional" => Some(json!(calc.functional)),
        "basis_set" => Some(json!(calc.basis_set)),
        "solvent_model" => Some(json!(calc.solvent_model)),
        "solvent" => Some(json!(calc.solvent)),
        "success" => Some(json!(calc.success)),
        "optdone" => Some(json!(calc.optdone)),
        "formula" => Some(json!(calc.formula())),
        "molecular_weight" => Some(json!(calc.molecular_weight())),
        "natom" => Some(json!(calc.natom)),
        "nbasis" => Some(json!(calc.nbasis)),
        "nmo" => Some(json!(calc.nmo)),
        "nsteps" => Some(json!(calc.nsteps())),
        "charge" => Some(json!(calc.charge)),
        "mult" => Some(json!(calc.mult)),
        "atomnos" => Some(json!(calc.atomnos)),
        "atomcoords" => Some(json!(calc.atomcoords)),
        "grads" => Some(json!(calc.grads)),
        "forces_ev_ang" => Some(json!(calc.forces_ev_ang())),
        "scfenergies" => Some(json!(calc.scfenergies)),
        "final_energy_ev" => Some(json!(calc.final_energy_ev())),
        "final_energy_ha" => Some(json!(calc.final_energy_ha())),
        "mpenergies" => Some(json!(calc.mpenergies)),
        "ccenergies" => Some(json!(calc.ccenergies)),
        "zpve" => Some(json!(calc.zpve)),
        "enthalpy" => Some(json!(calc.enthalpy)),
        "freeenergy" => Some(json!(calc.freeenergy)),
        "entropy" => Some(json!(calc.entropy)),
        "temperature" => Some(json!(calc.temperature)),
        "pressure" => Some(json!(calc.pressure)),
        "moenergies" => Some(json!(calc.moenergies)),
        "homos" => Some(json!(calc.homos)),
        "homo_lumo_gap_ev" => Some(json!(calc.homo_lumo_gap_ev())),
        "s2" => Some(json!(calc.s2)),
        "s2_after" => Some(json!(calc.s2_after)),
        "s2_deviation" => Some(json!(calc.s2_deviation())),
        "atomcharges" => Some(json!(calc.atomcharges)),
        "dipole" => Some(json!(calc.dipole)),
        "dipole_magnitude" => Some(json!(calc.dipole_magnitude())),
        "polarizability" => Some(json!(calc.polarizability)),
        "isotropic_polarizability" => Some(json!(calc.isotropic_polarizability())),
        "nmr_shielding" => Some(json!(calc.nmr_shielding)),
        "vibfreqs" => Some(json!(calc.vibfreqs)),
        "vibirs" => Some(json!(calc.vibirs)),
        "vibramans" => Some(json!(calc.vibramans)),
        "vibdisps" => Some(json!(calc.vibdisps)),
        "min_vibfreq" => Some(json!(calc.min_vibfreq())),
        "num_imaginary_freqs" => Some(json!(calc.num_imaginary_freqs())),
        "etenergies" => Some(json!(calc.etenergies)),
        "etoscs" => Some(json!(calc.etoscs)),
        "etrotats" => Some(json!(calc.etrotats)),
        "cell" => Some(json!(calc.final_cell())),
        "cells" => Some(json!(calc.cells)),
        "stress" => Some(json!(calc.stress)),
        "fermi_energy_ev" => Some(json!(calc.fermi_energy_ev)),
        "band_gap_ev" => Some(json!(calc.band_gap_ev)),
        "total_magnetization" => Some(json!(calc.total_magnetization)),
        "scf_cycles" => Some(json!(calc.scf_cycles)),
        "geovalues" => Some(json!(calc.geovalues)),
        "wall_time_s" => Some(json!(calc.wall_time_s)),
        _ => None,
    }
}

fn energy_source_label(src: kohn_core::thermo::EnergySource) -> &'static str {
    match src {
        kohn_core::thermo::EnergySource::Qrrho => "qRRHO",
        kohn_core::thermo::EnergySource::Rrho => "RRHO",
        kohn_core::thermo::EnergySource::ParsedFreeEnergy => "parsed",
        kohn_core::thermo::EnergySource::Electronic => "E_elec",
    }
}

fn opt_disp<T: std::fmt::Display>(v: Option<T>) -> String {
    v.map_or_else(|| "?".to_string(), |x| x.to_string())
}

fn opt_f64(v: Option<f64>, prec: usize) -> String {
    v.map_or_else(|| "?".to_string(), |x| format!("{x:.prec$}"))
}

fn truncate_str(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else if max > 3 {
        let mut out: String = s.chars().take(max - 3).collect();
        out.push_str("...");
        out
    } else {
        s.chars().take(max).collect()
    }
}

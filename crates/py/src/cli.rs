use std::path::PathBuf;
use std::time::Instant;

use clap::{Parser, Subcommand};
use kohn_core::batch::{parse_batch, BatchOptions};
use kohn_core::export::{export_batch, ExportFormat};
use kohn_core::model::{CalcData, Package};
use serde_json::{json, Map, Value};

#[derive(Debug, Parser)]
#[command(
    name = "kohn",
    version,
    about = "Fast Rust parser and batch dataset exporter for Gaussian and ORCA quantum chemistry logs"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Debug, Subcommand)]
pub enum Commands {
    /// Print a summary of a quantum chemistry log file
    Inspect {
        /// Path to a Gaussian (.log/.out) or ORCA (.out) file
        path: PathBuf,
        /// Override auto-detection ('gaussian' or 'orca')
        #[arg(long)]
        format: Option<String>,
        /// Output full parsed calculation as JSON
        #[arg(long)]
        json: bool,
    },

    /// Extract one or more comma-separated attributes across files/directories
    Get {
        /// Comma-separated attribute names (e.g. final_energy_ev,homo_lumo_gap_ev,vibfreqs)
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

    /// Audit cluster output directories for failed runs, unconverged optimizations, or imaginary frequencies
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
        /// Output audit report as JSON
        #[arg(long)]
        json: bool,
    },

    /// Parse files/directories in parallel and export to Parquet, JSONL, CSV, XYZ, extXYZ, or CJSON
    Export {
        /// Input log files or directories
        #[arg(required = true)]
        paths: Vec<PathBuf>,
        /// Output file path (extension infers format unless --format is passed)
        #[arg(short, long)]
        output: PathBuf,
        /// Explicit format: parquet, jsonl, csv, xyz, extxyz, cjson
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
        /// Worker threads (defaults to CPU count)
        #[arg(short, long)]
        jobs: Option<usize>,
        /// Exit non-zero if any input file fails to parse
        #[arg(long)]
        strict: bool,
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
        Commands::Inspect { path, format, json } => cmd_inspect(path, format, json),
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
            json,
        } => cmd_check(paths, recursive, jobs, fail_on_imag, json),
        Commands::Export {
            paths,
            output,
            format,
            trajectories,
            recursive,
            patterns,
            jobs,
            strict,
        } => cmd_export(
            paths,
            output,
            format,
            trajectories,
            recursive,
            patterns,
            jobs,
            strict,
        ),
    }
}

fn cmd_inspect(path: PathBuf, format: Option<String>, as_json: bool) -> Result<i32, String> {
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

    let ver = calc.package_version.as_deref().unwrap_or("unknown");
    let formula = calc.formula().unwrap_or_else(|| "?".to_string());
    let natom = calc.natom.map_or("?".to_string(), |n| n.to_string());
    let status = if calc.success { "OK" } else { "FAILED" };
    println!(
        "{}  [{} {}]  status={}",
        path.display(),
        calc.package,
        ver,
        status
    );
    println!(
        "  Formula: {formula} ({natom} atoms)  Charge: {}  Mult: {}  Steps: {}",
        opt_disp(calc.charge),
        opt_disp(calc.mult),
        calc.nsteps()
    );
    if let Some(opt) = calc.optdone {
        println!(
            "  Optimization: {}",
            if opt { "converged" } else { "NOT converged" }
        );
    }
    if let (Some(e_ev), Some(e_ha)) = (calc.final_energy_ev(), calc.final_energy_ha()) {
        println!("  Final SCF:    {e_ha:.8} Ha  ({e_ev:.6} eV)");
    }
    if let Some(gap) = calc.homo_lumo_gap_ev() {
        println!("  HOMO-LUMO:    {gap:.4} eV");
    }
    if let Some(dip) = calc.dipole_magnitude() {
        println!("  Dipole:       {dip:.4} Debye");
    }
    if calc.zpve.is_some() || calc.freeenergy.is_some() {
        println!(
            "  Thermo (Ha):  ZPVE={}  H={}  G={}  T={} K",
            opt_f64(calc.zpve, 6),
            opt_f64(calc.enthalpy, 6),
            opt_f64(calc.freeenergy, 6),
            opt_f64(calc.temperature, 2)
        );
    }
    if let Some(freqs) = &calc.vibfreqs {
        let n_imag = calc.num_imaginary_freqs().unwrap_or(0);
        let min_f = calc.min_vibfreq().unwrap_or(0.0);
        println!(
            "  Vibrations:   {} modes  min={min_f:.2} cm^-1  imaginary={n_imag}",
            freqs.len()
        );
    }
    if let Some(et) = &calc.etenergies {
        if let Some(&first) = et.first() {
            println!(
                "  Excited:      {} states  lowest={first:.1} cm^-1",
                et.len()
            );
        }
    }
    if let Some(wt) = calc.wall_time_s {
        println!("  Wall time:    {wt:.2} s");
    }
    if !calc.warnings.is_empty() {
        println!("  Warnings:     {}", calc.warnings.len());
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
    let mut issues: Vec<Value> = Vec::new();

    for entry in &entries {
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

        if flags.is_empty() {
            ok_count += 1;
        } else {
            issues.push(json!({
                "path": entry.path,
                "package": calc.package.as_str(),
                "formula": calc.formula(),
                "flags": flags,
                "num_imag_freqs": n_imag,
                "min_vibfreq_cm1": calc.min_vibfreq(),
            }));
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
            "elapsed_ms": elapsed_ms,
            "issues": issues,
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "Checked {} files in {:.1} ms: {} ok, {} abnormal, {} unconverged, {} imaginary, {} parse errors",
            entries.len(),
            elapsed_ms,
            ok_count,
            failed_term_count,
            unconverged_opt_count,
            imag_count,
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
                println!("  [{}] {p}", flags.join(", "));
            }
        }
    }

    Ok(if has_hard_fail { 1 } else { 0 })
}

#[allow(clippy::too_many_arguments)]
fn cmd_export(
    paths: Vec<PathBuf>,
    output: PathBuf,
    format: Option<String>,
    trajectories: bool,
    recursive: bool,
    patterns: Vec<String>,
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
    let entries = parse_batch(&paths, &opts).map_err(|e| e.to_string())?;
    let parsed = entries.iter().filter(|e| e.data.is_some()).count();
    let errors = entries.len() - parsed;

    let written = export_batch(&entries, &output, fmt, trajectories).map_err(|e| e.to_string())?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    println!(
        "Exported {written} rows/frames from {parsed}/{} files ({errors} errors) -> {} in {:.1} ms",
        entries.len(),
        output.display(),
        elapsed_ms
    );

    if strict && errors > 0 {
        return Ok(1);
    }
    Ok(0)
}

fn extract_attr(calc: &CalcData, name: &str) -> Option<Value> {
    match name {
        "package" => Some(json!(calc.package.as_str())),
        "package_version" => Some(json!(calc.package_version)),
        "success" => Some(json!(calc.success)),
        "optdone" => Some(json!(calc.optdone)),
        "formula" => Some(json!(calc.formula())),
        "natom" => Some(json!(calc.natom)),
        "nbasis" => Some(json!(calc.nbasis)),
        "nmo" => Some(json!(calc.nmo)),
        "nsteps" => Some(json!(calc.nsteps())),
        "charge" => Some(json!(calc.charge)),
        "mult" => Some(json!(calc.mult)),
        "atomnos" => Some(json!(calc.atomnos)),
        "atomcoords" => Some(json!(calc.atomcoords)),
        "grads" => Some(json!(calc.grads)),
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
        "atomcharges" => Some(json!(calc.atomcharges)),
        "dipole" => Some(json!(calc.dipole)),
        "dipole_magnitude" => Some(json!(calc.dipole_magnitude())),
        "vibfreqs" => Some(json!(calc.vibfreqs)),
        "vibirs" => Some(json!(calc.vibirs)),
        "vibdisps" => Some(json!(calc.vibdisps)),
        "min_vibfreq" => Some(json!(calc.min_vibfreq())),
        "num_imaginary_freqs" => Some(json!(calc.num_imaginary_freqs())),
        "etenergies" => Some(json!(calc.etenergies)),
        "etoscs" => Some(json!(calc.etoscs)),
        "wall_time_s" => Some(json!(calc.wall_time_s)),
        _ => None,
    }
}

fn opt_disp<T: std::fmt::Display>(v: Option<T>) -> String {
    v.map_or_else(|| "?".to_string(), |x| x.to_string())
}

fn opt_f64(v: Option<f64>, prec: usize) -> String {
    v.map_or_else(|| "?".to_string(), |x| format!("{x:.prec$}"))
}

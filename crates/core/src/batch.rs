//! Parallel multi-file discovery and batch parsing via Rayon.

use std::path::{Path, PathBuf};

use globset::{Glob, GlobSet, GlobSetBuilder};
use rayon::prelude::*;
use walkdir::WalkDir;

use crate::model::{BatchEntry, KohnError, Package, Result};
use crate::parse_file;

/// Configuration for batch file discovery and parallel parsing.
#[derive(Debug, Clone, Default)]
pub struct BatchOptions {
    pub recursive: bool,
    pub patterns: Vec<String>,
    pub jobs: Option<usize>,
    pub package: Option<Package>,
}

fn build_globset(patterns: &[String]) -> Result<GlobSet> {
    let mut builder = GlobSetBuilder::new();
    let defaults = [
        "*.log",
        "*.out",
        "*.LOG",
        "*.OUT",
        "*.fchk",
        "*.fch",
        "*.log.gz",
        "*.out.gz",
        "*.log.zst",
        "*.out.zst",
        "*.fchk.gz",
        "*.fchk.zst",
        "*.fch.gz",
        "*.fch.zst",
        "OUTCAR",
        "OUTCAR.*",
        "vasprun.xml",
        "vasprun.xml.gz",
        "vasprun.xml.zst",
    ];
    if patterns.is_empty() {
        for pat in defaults {
            builder.add(Glob::new(pat).map_err(|e| KohnError::Parse(e.to_string()))?);
        }
    } else {
        for pat in patterns {
            builder.add(Glob::new(pat).map_err(|e| KohnError::Parse(e.to_string()))?);
        }
    }
    builder.build().map_err(|e| KohnError::Parse(e.to_string()))
}

fn is_hidden(entry: &walkdir::DirEntry) -> bool {
    entry
        .file_name()
        .to_str()
        .map(|s| s.starts_with('.') && s != "." && s != "..")
        .unwrap_or(false)
}

/// Discover quantum chemistry & materials log files from a mix of files and directories.
/// Results are deduplicated and returned in deterministic lexicographical order.
pub fn discover_files(inputs: &[PathBuf], opts: &BatchOptions) -> Result<Vec<PathBuf>> {
    let globs = build_globset(&opts.patterns)?;
    let mut found: Vec<PathBuf> = Vec::new();

    for input in inputs {
        if input.is_file() {
            found.push(input.clone());
        } else if input.is_dir() {
            let max_depth = if opts.recursive { usize::MAX } else { 1 };
            let walker = WalkDir::new(input)
                .max_depth(max_depth)
                .into_iter()
                .filter_entry(|e| e.depth() == 0 || !is_hidden(e));

            for entry in walker.flatten() {
                if !entry.file_type().is_file() {
                    continue;
                }
                let fname = entry.file_name();
                if globs.is_match(fname) || globs.is_match(entry.path()) {
                    found.push(entry.into_path());
                }
            }
        } else {
            return Err(KohnError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("path not found: {}", input.display()),
            )));
        }
    }

    found.sort();
    found.dedup();
    Ok(found)
}

/// Parse an explicit list of paths in parallel while preserving input order.
pub fn parse_paths(
    paths: &[PathBuf],
    package: Option<Package>,
    jobs: Option<usize>,
) -> Result<Vec<BatchEntry>> {
    let run = || {
        paths
            .par_iter()
            .map(|path| parse_one_entry(path, package))
            .collect::<Vec<BatchEntry>>()
    };

    if let Some(n) = jobs {
        if n > 0 {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .map_err(|e| KohnError::Parse(format!("failed to build thread pool: {e}")))?;
            return Ok(pool.install(run));
        }
    }
    Ok(run())
}

/// Discover and parse files in parallel according to `opts`.
pub fn parse_batch(inputs: &[PathBuf], opts: &BatchOptions) -> Result<Vec<BatchEntry>> {
    let paths = discover_files(inputs, opts)?;
    parse_paths(&paths, opts.package, opts.jobs)
}

fn parse_one_entry(path: &Path, package: Option<Package>) -> BatchEntry {
    let path_str = path.to_string_lossy().into_owned();
    match parse_file(path, package) {
        Ok(data) => BatchEntry {
            path: path_str,
            data: Some(data),
            error: None,
        },
        Err(err) => BatchEntry {
            path: path_str,
            data: None,
            error: Some(err.to_string()),
        },
    }
}

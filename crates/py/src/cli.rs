use clap::{Parser, Subcommand};

#[derive(Debug, Parser)]
#[command(
    name = "kohn",
    version,
    about = "Fast Rust parser and dataset exporter for Gaussian and ORCA quantum chemistry logs"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Debug, Subcommand)]
pub enum Commands {
    /// Print a summary of a quantum chemistry log file
    Inspect {
        path: String,
        #[arg(long)]
        json: bool,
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
        Commands::Inspect { path, json } => {
            let calc = kohn_core::parse_file(&path, None).map_err(|e| e.to_string())?;
            if json {
                let s = serde_json::to_string_pretty(&calc).map_err(|e| e.to_string())?;
                println!("{s}");
            } else {
                println!(
                    "{} ({}) success={}",
                    calc.source_path.as_deref().unwrap_or(&path),
                    calc.package,
                    calc.success
                );
            }
            Ok(0)
        }
    }
}

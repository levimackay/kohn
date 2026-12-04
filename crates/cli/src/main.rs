use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    match kohn_cli::run_from_args(args) {
        Ok(code) => ExitCode::from((code.clamp(0, 255)) as u8),
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::from(1)
        }
    }
}

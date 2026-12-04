use std::path::Path;

use kohn_core::batch::{parse_batch, BatchOptions};
use kohn_core::export::arrow::{build_summary_batch, build_trajectory_batch};
use kohn_core::export::{export_batch, ExportFormat};

fn fixtures_dir() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
}

#[test]
fn batch_parses_all_fixtures_and_exports_all_formats() {
    let opts = BatchOptions {
        recursive: true,
        jobs: Some(2),
        ..Default::default()
    };
    let entries = parse_batch(&[fixtures_dir()], &opts).unwrap();
    assert_eq!(entries.len(), 7);
    assert!(entries
        .iter()
        .all(|e| e.data.is_some() && e.error.is_none()));

    // Summary Arrow batch has 1 row per file.
    let summary = build_summary_batch(&entries).unwrap();
    assert_eq!(summary.num_rows(), 7);
    assert_eq!(summary.num_columns(), 33);

    // Trajectory Arrow batch has 1 row per optimization step (opt fixture has 2 steps, 6 others have 1 -> 8 rows).
    let traj = build_trajectory_batch(&entries).unwrap();
    assert_eq!(traj.num_rows(), 8);
    assert_eq!(traj.num_columns(), 14);

    let tmp = tempfile::tempdir().unwrap();

    // Parquet (summary + trajectories)
    let pq_summary = tmp.path().join("summary.parquet");
    assert_eq!(
        export_batch(&entries, &pq_summary, ExportFormat::Parquet, false).unwrap(),
        7
    );
    assert!(pq_summary.metadata().unwrap().len() > 100);

    let pq_traj = tmp.path().join("traj.parquet");
    assert_eq!(
        export_batch(&entries, &pq_traj, ExportFormat::Parquet, true).unwrap(),
        8
    );

    // JSONL
    let jsonl = tmp.path().join("out.jsonl");
    assert_eq!(
        export_batch(&entries, &jsonl, ExportFormat::Jsonl, false).unwrap(),
        7
    );
    assert_eq!(std::fs::read_to_string(&jsonl).unwrap().lines().count(), 7);

    // CSV
    let csv = tmp.path().join("out.csv");
    assert_eq!(
        export_batch(&entries, &csv, ExportFormat::Csv, false).unwrap(),
        7
    );
    assert_eq!(std::fs::read_to_string(&csv).unwrap().lines().count(), 8); // header + 7 rows

    // XYZ & extXYZ
    let extxyz = tmp.path().join("traj.extxyz");
    assert_eq!(
        export_batch(&entries, &extxyz, ExportFormat::ExtXyz, true).unwrap(),
        8
    );
    let ext_txt = std::fs::read_to_string(&extxyz).unwrap();
    assert!(ext_txt.contains("Properties=species:S:1:pos:R:3:forces:R:3"));
    assert!(ext_txt.contains("energy="));

    // CJSON
    let cjson = tmp.path().join("first.cjson");
    assert_eq!(
        export_batch(&entries, &cjson, ExportFormat::Cjson, false).unwrap(),
        1
    );
    let cjson_txt = std::fs::read_to_string(&cjson).unwrap();
    assert!(cjson_txt.contains("\"chemical json\": 1"));

    // NPZ
    let npz = tmp.path().join("traj.npz");
    assert_eq!(
        export_batch(&entries, &npz, ExportFormat::Npz, true).unwrap(),
        8
    );
    assert!(npz.metadata().unwrap().len() > 200);

    // Streaming Parquet (chunk_size = 2 -> multiple row groups)
    let pq_stream = tmp.path().join("stream.parquet");
    let stats = kohn_core::export::export_streaming(
        &[fixtures_dir()],
        &opts,
        &pq_stream,
        ExportFormat::Parquet,
        false,
        2,
    )
    .unwrap();
    assert_eq!(stats.rows, 7);
    assert_eq!(stats.parsed, 7);
    assert_eq!(stats.errors, 0);
}

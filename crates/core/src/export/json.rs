//! JSONL and cclib-compatible Chemical JSON (CJSON) writers.

use std::io::Write;

use serde_json::{json, Map, Value};

use crate::model::{BatchEntry, CalcData, KohnError, Result};

/// Write one JSON object per batch entry as newline-delimited JSON (JSONL).
pub fn write_jsonl(entries: &[BatchEntry], mut writer: impl Write) -> Result<usize> {
    for entry in entries {
        serde_json::to_writer(&mut writer, entry).map_err(|e| KohnError::Export(e.to_string()))?;
        writer.write_all(b"\n")?;
    }
    Ok(entries.len())
}

/// Convert a `CalcData` object into Chemical JSON (CJSON v1) compatible with cclib/Avogadro.
pub fn to_cjson_value(calc: &CalcData) -> Value {
    let mut root = Map::new();
    root.insert("chemical json".to_string(), json!(1));

    let mut atoms = Map::new();
    if let Some(nos) = &calc.atomnos {
        atoms.insert("elements".to_string(), json!({ "number": nos }));
    }
    if let Some(coords) = calc.final_coords() {
        let flat: Vec<f64> = coords.iter().flat_map(|c| c.iter().copied()).collect();
        atoms.insert("coords".to_string(), json!({ "3d": flat }));
    }
    if !atoms.is_empty() {
        root.insert("atoms".to_string(), Value::Object(atoms));
    }

    let mut props = Map::new();
    if let Some(c) = calc.charge {
        props.insert("totalCharge".to_string(), json!(c));
    }
    if let Some(m) = calc.mult {
        props.insert("totalSpinMultiplicity".to_string(), json!(m));
    }
    if let Some(e) = calc.final_energy_ev() {
        props.insert("energy".to_string(), json!({ "total": e }));
    }
    if let Some(f) = calc.formula() {
        props.insert("formula".to_string(), json!(f));
    }
    if !props.is_empty() {
        root.insert("properties".to_string(), Value::Object(props));
    }

    if let Some(freqs) = &calc.vibfreqs {
        let mut vibs = Map::new();
        vibs.insert("frequencies".to_string(), json!(freqs));
        if let Some(irs) = &calc.vibirs {
            vibs.insert("intensities".to_string(), json!({ "IR": irs }));
        }
        root.insert("vibrations".to_string(), Value::Object(vibs));
    }

    if let Some(mos) = &calc.moenergies {
        let mut orb = Map::new();
        orb.insert("energies".to_string(), json!(mos));
        if let Some(homos) = &calc.homos {
            orb.insert("homos".to_string(), json!(homos));
        }
        root.insert("orbitals".to_string(), Value::Object(orb));
    }

    Value::Object(root)
}

/// Write Chemical JSON to any `Write` sink.
pub fn write_cjson(calc: &CalcData, mut writer: impl Write, pretty: bool) -> Result<()> {
    let val = to_cjson_value(calc);
    if pretty {
        serde_json::to_writer_pretty(&mut writer, &val)
    } else {
        serde_json::to_writer(&mut writer, &val)
    }
    .map_err(|e| KohnError::Export(e.to_string()))?;
    writer.write_all(b"\n")?;
    Ok(())
}

//! Arrow RecordBatch builders for summary and per-step trajectory schemas.

use std::sync::Arc;

use arrow_array::builder::{
    BooleanBuilder, FixedSizeListBuilder, Float64Builder, Int32Builder, ListBuilder, StringBuilder,
};
use arrow_array::{ArrayRef, RecordBatch};
use arrow_schema::{DataType, Field, Schema, SchemaRef};

use crate::constants::ev_to_hartree;
use crate::model::{BatchEntry, KohnError, Result};

/// Return the canonical Arrow schema for 1-row-per-file summary batches.
pub fn summary_schema() -> SchemaRef {
    let vec3_field = Arc::new(Field::new(
        "item",
        DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float64, true)), 3),
        true,
    ));

    Arc::new(Schema::new(vec![
        Field::new("path", DataType::Utf8, false),
        Field::new("package", DataType::Utf8, true),
        Field::new("package_version", DataType::Utf8, true),
        Field::new("functional", DataType::Utf8, true),
        Field::new("basis_set", DataType::Utf8, true),
        Field::new("solvent_model", DataType::Utf8, true),
        Field::new("solvent", DataType::Utf8, true),
        Field::new("success", DataType::Boolean, false),
        Field::new("optdone", DataType::Boolean, true),
        Field::new("formula", DataType::Utf8, true),
        Field::new("natom", DataType::Int32, true),
        Field::new("charge", DataType::Int32, true),
        Field::new("mult", DataType::Int32, true),
        Field::new("nsteps", DataType::Int32, false),
        Field::new("final_scf_energy_ev", DataType::Float64, true),
        Field::new("final_scf_energy_ha", DataType::Float64, true),
        Field::new("homo_lumo_gap_ev", DataType::Float64, true),
        Field::new("fermi_energy_ev", DataType::Float64, true),
        Field::new("s2", DataType::Float64, true),
        Field::new("s2_deviation", DataType::Float64, true),
        Field::new("zpve_ha", DataType::Float64, true),
        Field::new("enthalpy_ha", DataType::Float64, true),
        Field::new("freeenergy_ha", DataType::Float64, true),
        Field::new("dipole_debye", DataType::Float64, true),
        Field::new("min_vibfreq_cm1", DataType::Float64, true),
        Field::new("num_imag_freqs", DataType::Int32, true),
        Field::new("wall_time_s", DataType::Float64, true),
        Field::new(
            "atomnos",
            DataType::List(Arc::new(Field::new("item", DataType::Int32, true))),
            true,
        ),
        Field::new("final_coords", DataType::List(vec3_field.clone()), true),
        Field::new("final_grads", DataType::List(vec3_field.clone()), true),
        Field::new("final_cell", DataType::List(vec3_field), true),
        Field::new(
            "vibfreqs",
            DataType::List(Arc::new(Field::new("item", DataType::Float64, true))),
            true,
        ),
        Field::new("error", DataType::Utf8, true),
    ]))
}

/// Return the canonical Arrow schema for 1-row-per-geometry-step trajectory batches.
pub fn trajectory_schema() -> SchemaRef {
    let vec3_field = Arc::new(Field::new(
        "item",
        DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float64, true)), 3),
        true,
    ));

    Arc::new(Schema::new(vec![
        Field::new("path", DataType::Utf8, false),
        Field::new("step", DataType::Int32, false),
        Field::new("package", DataType::Utf8, false),
        Field::new("formula", DataType::Utf8, true),
        Field::new("natom", DataType::Int32, false),
        Field::new("charge", DataType::Int32, true),
        Field::new("mult", DataType::Int32, true),
        Field::new("energy_ev", DataType::Float64, true),
        Field::new("energy_ha", DataType::Float64, true),
        Field::new(
            "atomnos",
            DataType::List(Arc::new(Field::new("item", DataType::Int32, true))),
            true,
        ),
        Field::new("coords", DataType::List(vec3_field.clone()), true),
        Field::new("grads", DataType::List(vec3_field.clone()), true),
        Field::new("cell", DataType::List(vec3_field), true),
        Field::new(
            "stress_kbar",
            DataType::List(Arc::new(Field::new("item", DataType::Float64, true))),
            true,
        ),
    ]))
}

/// Build a 1-row-per-file Arrow RecordBatch containing summary metrics and final geometries.
pub fn build_summary_batch(entries: &[BatchEntry]) -> Result<RecordBatch> {
    let n = entries.len();
    let mut path_b = StringBuilder::with_capacity(n, n * 32);
    let mut pkg_b = StringBuilder::with_capacity(n, n * 10);
    let mut ver_b = StringBuilder::with_capacity(n, n * 12);
    let mut func_b = StringBuilder::with_capacity(n, n * 12);
    let mut basis_b = StringBuilder::with_capacity(n, n * 12);
    let mut solv_mod_b = StringBuilder::with_capacity(n, n * 8);
    let mut solv_b = StringBuilder::with_capacity(n, n * 10);
    let mut success_b = BooleanBuilder::with_capacity(n);
    let mut optdone_b = BooleanBuilder::with_capacity(n);
    let mut formula_b = StringBuilder::with_capacity(n, n * 12);
    let mut natom_b = Int32Builder::with_capacity(n);
    let mut charge_b = Int32Builder::with_capacity(n);
    let mut mult_b = Int32Builder::with_capacity(n);
    let mut nsteps_b = Int32Builder::with_capacity(n);
    let mut e_ev_b = Float64Builder::with_capacity(n);
    let mut e_ha_b = Float64Builder::with_capacity(n);
    let mut gap_b = Float64Builder::with_capacity(n);
    let mut fermi_b = Float64Builder::with_capacity(n);
    let mut s2_b = Float64Builder::with_capacity(n);
    let mut s2_dev_b = Float64Builder::with_capacity(n);
    let mut zpve_b = Float64Builder::with_capacity(n);
    let mut enth_b = Float64Builder::with_capacity(n);
    let mut free_b = Float64Builder::with_capacity(n);
    let mut dip_b = Float64Builder::with_capacity(n);
    let mut min_vib_b = Float64Builder::with_capacity(n);
    let mut imag_b = Int32Builder::with_capacity(n);
    let mut wall_b = Float64Builder::with_capacity(n);

    let mut atomnos_b = ListBuilder::new(Int32Builder::new());
    let mut coords_b = ListBuilder::new(FixedSizeListBuilder::new(Float64Builder::new(), 3));
    let mut grads_b = ListBuilder::new(FixedSizeListBuilder::new(Float64Builder::new(), 3));
    let mut cell_b = ListBuilder::new(FixedSizeListBuilder::new(Float64Builder::new(), 3));
    let mut vibfreqs_b = ListBuilder::new(Float64Builder::new());
    let mut err_b = StringBuilder::with_capacity(n, n * 16);

    for entry in entries {
        path_b.append_value(&entry.path);
        match &entry.data {
            Some(c) => {
                pkg_b.append_value(c.package.as_str());
                ver_b.append_option(c.package_version.as_deref());
                func_b.append_option(c.functional.as_deref());
                basis_b.append_option(c.basis_set.as_deref());
                solv_mod_b.append_option(c.solvent_model.as_deref());
                solv_b.append_option(c.solvent.as_deref());
                success_b.append_value(c.success);
                optdone_b.append_option(c.optdone);
                formula_b.append_option(c.formula().as_deref());
                natom_b.append_option(c.natom.map(|v| v as i32));
                charge_b.append_option(c.charge);
                mult_b.append_option(c.mult);
                nsteps_b.append_value(c.nsteps() as i32);
                e_ev_b.append_option(c.final_energy_ev());
                e_ha_b.append_option(c.final_energy_ha());
                gap_b.append_option(c.homo_lumo_gap_ev());
                fermi_b.append_option(c.fermi_energy_ev);
                s2_b.append_option(c.s2);
                s2_dev_b.append_option(c.s2_deviation());
                zpve_b.append_option(c.zpve);
                enth_b.append_option(c.enthalpy);
                free_b.append_option(c.freeenergy);
                dip_b.append_option(c.dipole_magnitude());
                min_vib_b.append_option(c.min_vibfreq());
                imag_b.append_option(c.num_imaginary_freqs().map(|v| v as i32));
                wall_b.append_option(c.wall_time_s);

                append_opt_i32_list(&mut atomnos_b, c.atomnos.as_deref());
                append_opt_vec3_list(&mut coords_b, c.final_coords());
                append_opt_vec3_list(&mut grads_b, c.final_grads());
                let cell_arr = c.final_cell();
                append_opt_vec3_list(&mut cell_b, cell_arr.as_ref().map(|m| m.as_slice()));
                append_opt_f64_list(&mut vibfreqs_b, c.vibfreqs.as_deref());
                err_b.append_option(entry.error.as_deref());
            }
            None => {
                pkg_b.append_null();
                ver_b.append_null();
                func_b.append_null();
                basis_b.append_null();
                solv_mod_b.append_null();
                solv_b.append_null();
                success_b.append_value(false);
                optdone_b.append_null();
                formula_b.append_null();
                natom_b.append_null();
                charge_b.append_null();
                mult_b.append_null();
                nsteps_b.append_value(0);
                e_ev_b.append_null();
                e_ha_b.append_null();
                gap_b.append_null();
                fermi_b.append_null();
                s2_b.append_null();
                s2_dev_b.append_null();
                zpve_b.append_null();
                enth_b.append_null();
                free_b.append_null();
                dip_b.append_null();
                min_vib_b.append_null();
                imag_b.append_null();
                wall_b.append_null();
                atomnos_b.append_null();
                coords_b.append_null();
                grads_b.append_null();
                cell_b.append_null();
                vibfreqs_b.append_null();
                err_b.append_option(entry.error.as_deref());
            }
        }
    }

    let arrays: Vec<ArrayRef> = vec![
        Arc::new(path_b.finish()),
        Arc::new(pkg_b.finish()),
        Arc::new(ver_b.finish()),
        Arc::new(func_b.finish()),
        Arc::new(basis_b.finish()),
        Arc::new(solv_mod_b.finish()),
        Arc::new(solv_b.finish()),
        Arc::new(success_b.finish()),
        Arc::new(optdone_b.finish()),
        Arc::new(formula_b.finish()),
        Arc::new(natom_b.finish()),
        Arc::new(charge_b.finish()),
        Arc::new(mult_b.finish()),
        Arc::new(nsteps_b.finish()),
        Arc::new(e_ev_b.finish()),
        Arc::new(e_ha_b.finish()),
        Arc::new(gap_b.finish()),
        Arc::new(fermi_b.finish()),
        Arc::new(s2_b.finish()),
        Arc::new(s2_dev_b.finish()),
        Arc::new(zpve_b.finish()),
        Arc::new(enth_b.finish()),
        Arc::new(free_b.finish()),
        Arc::new(dip_b.finish()),
        Arc::new(min_vib_b.finish()),
        Arc::new(imag_b.finish()),
        Arc::new(wall_b.finish()),
        Arc::new(atomnos_b.finish()),
        Arc::new(coords_b.finish()),
        Arc::new(grads_b.finish()),
        Arc::new(cell_b.finish()),
        Arc::new(vibfreqs_b.finish()),
        Arc::new(err_b.finish()),
    ];

    RecordBatch::try_new(summary_schema(), arrays).map_err(|e| KohnError::Export(e.to_string()))
}

/// Build a 1-row-per-geometry-step Arrow RecordBatch for ML force-field / trajectory training.
pub fn build_trajectory_batch(entries: &[BatchEntry]) -> Result<RecordBatch> {
    let mut path_b = StringBuilder::new();
    let mut step_b = Int32Builder::new();
    let mut pkg_b = StringBuilder::new();
    let mut formula_b = StringBuilder::new();
    let mut natom_b = Int32Builder::new();
    let mut charge_b = Int32Builder::new();
    let mut mult_b = Int32Builder::new();
    let mut e_ev_b = Float64Builder::new();
    let mut e_ha_b = Float64Builder::new();
    let mut atomnos_b = ListBuilder::new(Int32Builder::new());
    let mut coords_b = ListBuilder::new(FixedSizeListBuilder::new(Float64Builder::new(), 3));
    let mut grads_b = ListBuilder::new(FixedSizeListBuilder::new(Float64Builder::new(), 3));
    let mut cell_b = ListBuilder::new(FixedSizeListBuilder::new(Float64Builder::new(), 3));
    let mut stress_b = ListBuilder::new(Float64Builder::new());

    for entry in entries {
        let Some(c) = &entry.data else {
            continue;
        };
        let Some(coords_all) = c.atomcoords.as_deref() else {
            continue;
        };
        let formula = c.formula();
        let scfs = c.scfenergies.as_deref();
        let grads_all = c.grads.as_deref();
        let cells_all = c.cells.as_deref();
        let stress_all = c.stress.as_deref();

        for (idx, frame) in coords_all.iter().enumerate() {
            path_b.append_value(&entry.path);
            step_b.append_value(idx as i32);
            pkg_b.append_value(c.package.as_str());
            formula_b.append_option(formula.as_deref());
            natom_b.append_value(frame.len() as i32);
            charge_b.append_option(c.charge);
            mult_b.append_option(c.mult);

            let e_ev = scfs.and_then(|s| s.get(idx).copied());
            e_ev_b.append_option(e_ev);
            e_ha_b.append_option(e_ev.map(ev_to_hartree));

            append_opt_i32_list(&mut atomnos_b, c.atomnos.as_deref());
            append_opt_vec3_list(&mut coords_b, Some(frame.as_slice()));
            append_opt_vec3_list(
                &mut grads_b,
                grads_all.and_then(|g| g.get(idx).map(Vec::as_slice)),
            );
            let step_cell = cells_all.and_then(|cs| cs.get(idx).copied()).or(c.cell);
            append_opt_vec3_list(&mut cell_b, step_cell.as_ref().map(|m| m.as_slice()));
            let step_stress = stress_all.and_then(|ss| ss.get(idx).copied());
            append_opt_f64_list(&mut stress_b, step_stress.as_ref().map(|s| s.as_slice()));
        }
    }

    let arrays: Vec<ArrayRef> = vec![
        Arc::new(path_b.finish()),
        Arc::new(step_b.finish()),
        Arc::new(pkg_b.finish()),
        Arc::new(formula_b.finish()),
        Arc::new(natom_b.finish()),
        Arc::new(charge_b.finish()),
        Arc::new(mult_b.finish()),
        Arc::new(e_ev_b.finish()),
        Arc::new(e_ha_b.finish()),
        Arc::new(atomnos_b.finish()),
        Arc::new(coords_b.finish()),
        Arc::new(grads_b.finish()),
        Arc::new(cell_b.finish()),
        Arc::new(stress_b.finish()),
    ];

    RecordBatch::try_new(trajectory_schema(), arrays).map_err(|e| KohnError::Export(e.to_string()))
}

fn append_opt_i32_list(builder: &mut ListBuilder<Int32Builder>, vals: Option<&[i32]>) {
    match vals {
        Some(slice) => {
            for &v in slice {
                builder.values().append_value(v);
            }
            builder.append(true);
        }
        None => builder.append_null(),
    }
}

fn append_opt_f64_list(builder: &mut ListBuilder<Float64Builder>, vals: Option<&[f64]>) {
    match vals {
        Some(slice) => {
            for &v in slice {
                builder.values().append_value(v);
            }
            builder.append(true);
        }
        None => builder.append_null(),
    }
}

fn append_opt_vec3_list(
    builder: &mut ListBuilder<FixedSizeListBuilder<Float64Builder>>,
    vals: Option<&[[f64; 3]]>,
) {
    match vals {
        Some(slice) => {
            let fsl = builder.values();
            for &[x, y, z] in slice {
                let inner = fsl.values();
                inner.append_value(x);
                inner.append_value(y);
                inner.append_value(z);
                fsl.append(true);
            }
            builder.append(true);
        }
        None => builder.append_null(),
    }
}

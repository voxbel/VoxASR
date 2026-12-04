//! `voxasr-cuda-check isolator-batch`: many streams through one isolator batch on 48 kHz files, each joining and
//! leaving at its own tick and pushing 960 samples (a 20 ms tick) a tick, every stream's released output written as
//! its own blob directory (`s<i>`, as isolator-stream writes one) for tools/isolator/batch.py.
//!
//!     voxasr-cuda-check isolator-batch --checkpoint <denoiser_realtime.safetensors> --schedule <json> --out <dir> \
//!         --streams <the model's pinned streams> [--plain] [--keep-raw] [--graphs] [--sixteen] [--history fp8|bf16]
//!         [--frames 2|4, 4 by default]
//!         [--kernel <isolator.cu>]
//!
//! The schedule is `{"capacity": n, "streams": [{"input": <f32 file>, "join": tick, "leave": tick or null,
//! "shifted": optional}]}`; a stream marked shifted joins on the phase its join tick does not give it. A
//! stream pushes from its join until its input ends or its leave, then leaves. The products are pinned for
//! `--streams`, so runs given the same `--streams` share every algorithm whatever their batch. With `--graphs` each
//! step runs from a CUDA graph of its size's bucket. The tick loop's time goes to stderr, with the device memory
//! the run took (free memory before the model less free memory after the loop: other processes on the card count).
//! With `--sixteen` the inputs and outputs are 16 kHz, 320 samples a tick, through the resampling FIRs.

use std::path::PathBuf;
use std::sync::Arc;

use cudarc::driver::CudaContext;
use serde_json::Value;

use super::model::{Batch, Model, Options, TICK, TICK16};
use super::run::Dev;
use super::weights::{Checkpoint, Weights};
use crate::{Res, blob};

struct Plan {
    input: Vec<f32>,
    join: usize,
    leave: Option<usize>,
    shifted: bool,
}

fn read_f32(path: &str) -> Res<Vec<f32>> {
    let bytes = std::fs::read(path)?;
    if bytes.len() % 4 != 0 {
        return Err(format!("{path}: {} bytes is not f32 samples", bytes.len()).into());
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

pub fn main(ctx: &Arc<CudaContext>, argv: &[String]) -> Res<()> {
    let (mut checkpoint, mut schedule, mut out, mut kernel, mut streams) =
        (None, None, None, None, None);
    let mut options = Options {
        windows: true,
        ..Options::default()
    };
    let (mut keep_raw, mut graphs, mut sixteen) = (false, false, false);
    let mut it = argv.iter();
    while let Some(a) = it.next() {
        let mut val = || it.next().cloned().ok_or(format!("{a} wants a value"));
        match a.as_str() {
            "--checkpoint" => checkpoint = Some(PathBuf::from(val()?)),
            "--schedule" => schedule = Some(PathBuf::from(val()?)),
            "--out" => out = Some(PathBuf::from(val()?)),
            "--kernel" => kernel = Some(PathBuf::from(val()?)),
            "--streams" => {
                streams = Some(
                    val()?
                        .parse::<usize>()
                        .map_err(|e| format!("--streams: {e}"))?,
                )
            }
            "--plain" => options.windows = false,
            "--keep-raw" => keep_raw = true,
            "--graphs" => graphs = true,
            "--sixteen" => sixteen = true,
            "--history" => options.history = val()?.parse()?,
            "--frames" => options.frames = val()?.parse()?,
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    let (checkpoint, schedule) = (
        checkpoint.ok_or("--checkpoint is required")?,
        schedule.ok_or("--schedule is required")?,
    );
    let (out, streams) = (
        out.ok_or("--out is required")?,
        streams.ok_or("--streams is required")?,
    );
    let doc: Value = serde_json::from_slice(&std::fs::read(&schedule)?)?;
    let capacity = doc["capacity"]
        .as_u64()
        .ok_or("the schedule has no capacity")? as usize;
    let mut plans = Vec::new();
    for s in doc["streams"]
        .as_array()
        .ok_or("the schedule has no streams")?
    {
        plans.push(Plan {
            input: read_f32(s["input"].as_str().ok_or("a stream without an input")?)?,
            join: s["join"].as_u64().ok_or("a stream without a join")? as usize,
            leave: s["leave"].as_u64().map(|l| l as usize),
            shifted: s["shifted"].as_bool().unwrap_or(false),
        });
    }
    let (free_before, _) = cudarc::driver::result::mem_get_info()?;
    let weights = Weights::of(&Checkpoint::open(&checkpoint)?);
    let module = crate::module(
        ctx,
        "isolator.cu",
        "",
        crate::ISOLATOR_CU,
        kernel.as_deref(),
    )?;
    let model = Model::new(
        Dev::new(ctx.new_stream()?, &module)?,
        &weights,
        options,
        streams,
    )?;
    let mut batch = Batch::new(&model, capacity)?;
    if keep_raw {
        batch.raws = Some(Vec::new());
    }
    if graphs {
        batch.graphed();
    }
    if sixteen {
        batch.sixteen(&model)?;
    }
    let tick_samples = if sixteen { TICK16 } else { TICK };
    let begun = std::time::Instant::now();
    let mut rows: Vec<Option<usize>> = vec![None; plans.len()];
    let mut done = vec![false; plans.len()];
    let mut released: Vec<Vec<f32>> = vec![Vec::new(); plans.len()];
    let mut raws: Vec<Vec<f32>> = vec![Vec::new(); plans.len()];
    let mut pushed = vec![0usize; plans.len()];
    // Whether each stream's phase is not its join tick's parity (at 4 frames a step its blocks shift by 2).
    let mut shifted = vec![false; plans.len()];
    let mut tick = 0;
    while done.iter().any(|d| !d) {
        for (i, p) in plans.iter().enumerate() {
            if p.join == tick && rows[i].is_none() && !done[i] {
                let at = batch.ticks();
                if p.shifted {
                    batch.shift_next_join();
                }
                let row = batch.join(&model)?;
                shifted[i] = options.frames.count() > 2 && batch.phase_and_blocks(row).0 != at % 2;
                rows[i] = Some(row);
            }
        }
        let mut pushes = Vec::new();
        let mut who = Vec::new();
        for (i, p) in plans.iter().enumerate() {
            let Some(row) = rows[i] else { continue };
            let ended = pushed[i] >= p.input.len() || p.leave.is_some_and(|l| tick >= l);
            if ended {
                continue;
            }
            let end = (pushed[i] + tick_samples).min(p.input.len());
            pushes.push((row, &p.input[pushed[i]..end]));
            who.push(i);
            pushed[i] = end;
        }
        let outs = if pushes.is_empty() {
            Vec::new()
        } else {
            batch.tick(&model, &pushes)?
        };
        for (k, o) in who.iter().zip(outs) {
            released[*k].extend(o);
        }
        for (i, p) in plans.iter().enumerate() {
            let Some(row) = rows[i] else { continue };
            let ended = pushed[i] >= p.input.len() || p.leave.is_some_and(|l| tick + 1 >= l);
            if ended {
                if let Some(r) = batch.raws.as_ref().and_then(|r| r.get(row)) {
                    raws[i] = r.clone();
                }
                batch.leave(row)?;
                rows[i] = None;
                done[i] = true;
            }
        }
        tick += 1;
    }
    model.dev.stream.synchronize()?;
    let (free_after, _) = cudarc::driver::result::mem_get_info()?;
    eprintln!(
        "{tick} ticks in {:.3} s, {} streams through {capacity} rows{}, {:.2} GiB of the device taken",
        begun.elapsed().as_secs_f64(),
        plans.len(),
        if graphs { ", graphed" } else { "" },
        free_before.saturating_sub(free_after) as f64 / f64::from(1u32 << 30)
    );
    for (i, p) in plans.iter().enumerate() {
        let mut arrays = vec![blob::Out {
            key: "out",
            dtype: "f32",
            shape: vec![released[i].len()],
            bytes: blob::le(&released[i], f32::to_le_bytes),
        }];
        if keep_raw && !raws[i].is_empty() {
            arrays.push(blob::Out {
                key: "raw",
                dtype: "f32",
                shape: vec![raws[i].len() / (4 * super::BINS), super::BINS, 4],
                bytes: blob::le(&raws[i], f32::to_le_bytes),
            });
        }
        blob::save(
            &out.join(format!("s{i}")),
            &arrays,
            serde_json::json!({
                "join": p.join,
                "leave": p.leave,
                "samples": p.input.len(),
                "released": released[i].len(),
                "capacity": capacity,
                "streams": streams,
                "windows": options.windows,
                "graphs": graphs,
                "sixteen": sixteen,
                "history": options.history.name(),
                "frames": options.frames.count(),
                "shifted": shifted[i],
            }),
        )?;
    }
    Ok(())
}

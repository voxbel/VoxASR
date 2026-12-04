//! `voxasr-cuda-check isolator-stream`: one stream through the whole isolator on a 48 kHz file, pushed `--push`
//! samples at a time (by default 960, a 20 ms tick), its released output and its records of chosen steps written as
//! a blob directory for
//! tools/isolator/stream.py.
//!
//!     voxasr-cuda-check isolator-stream --checkpoint <denoiser_realtime.safetensors> --input <f32 48 kHz file> \
//!         --out <dir> [--plain] [--conv-fp32] [--condition-exact] [--raw <blob dir>] [--record <frame>,...] \
//!         [--kernel <isolator.cu>] [--keep-raw] [--push <samples>] [--history fp8|bf16] [--frames 2|4] [--shifted]
//!
//! At 4 frames a step (the default; `--frames 2` steps 2 every tick) the stream steps on the ticks of the phase its join gives it, in aligned blocks of 4; `--shifted`
//! puts it on the other phase, its blocks shifted by 2.
//!
//! `--raw` gives the decoder's output for every frame (key `raw`, [frame][BINS][4]) in place of the network's, to
//! check the analysis and the synthesis alone. `--keep-raw` writes every frame's decoder output (key `raw`).

use std::path::PathBuf;
use std::sync::Arc;

use cudarc::driver::CudaContext;

use super::model::{Model, Options, Stream};
use super::run::Dev;
use super::weights::{Checkpoint, Weights};
use crate::{Blob, Res, blob};

pub fn main(ctx: &Arc<CudaContext>, argv: &[String]) -> Res<()> {
    let (mut checkpoint, mut input, mut out, mut raw, mut kernel) = (None, None, None, None, None);
    let mut options = Options {
        windows: true,
        ..Options::default()
    };
    let mut record = Vec::new();
    let (mut keep_raw, mut shifted) = (false, false);
    // Samples a push: by default the engine's tick.
    let mut push = super::model::TICK;
    let mut it = argv.iter();
    while let Some(a) = it.next() {
        let mut val = || it.next().cloned().ok_or(format!("{a} wants a value"));
        match a.as_str() {
            "--checkpoint" => checkpoint = Some(PathBuf::from(val()?)),
            "--input" => input = Some(PathBuf::from(val()?)),
            "--out" => out = Some(PathBuf::from(val()?)),
            "--raw" => raw = Some(PathBuf::from(val()?)),
            "--kernel" => kernel = Some(PathBuf::from(val()?)),
            "--record" => {
                for f in val()?.split(',') {
                    record.push(f.parse::<u64>().map_err(|e| format!("--record {f}: {e}"))?);
                }
            }
            "--plain" => options.windows = false,
            "--keep-raw" => keep_raw = true,
            "--push" => push = val()?.parse().map_err(|e| format!("--push: {e}"))?,
            "--conv-fp32" => options.conv_fp32 = true,
            "--condition-exact" => options.condition_exact = true,
            "--history" => options.history = val()?.parse()?,
            "--frames" => options.frames = val()?.parse()?,
            "--shifted" => shifted = true,
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    let checkpoint = checkpoint.ok_or("--checkpoint is required")?;
    let (input, out) = (
        input.ok_or("--input is required")?,
        out.ok_or("--out is required")?,
    );
    let bytes = std::fs::read(&input)?;
    if bytes.len() % 4 != 0 {
        return Err(format!(
            "{}: {} bytes is not f32 samples",
            input.display(),
            bytes.len()
        )
        .into());
    }
    let samples: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let weights = Weights::of(&Checkpoint::open(&checkpoint)?);
    let module = crate::module(
        ctx,
        "isolator.cu",
        "",
        crate::ISOLATOR_CU,
        kernel.as_deref(),
    )?;
    let model = Model::new(Dev::new(ctx.new_stream()?, &module)?, &weights, options, 1)?;
    let mut stream = if shifted {
        Stream::shifted(&model)?
    } else {
        Stream::new(&model)?
    };
    stream.batch.record.at = record;
    if keep_raw {
        stream.batch.raws = Some(Vec::new());
    }
    if let Some(dir) = raw {
        stream.batch.external = Some(Blob::open(&dir)?.f32s("raw")?.0);
    }
    let mut released = Vec::with_capacity(samples.len());
    for chunk in samples.chunks(push.max(1)) {
        released.extend(stream.push(&model, chunk)?);
    }
    let mut arrays = vec![blob::Out {
        key: "out",
        dtype: "f32",
        shape: vec![released.len()],
        bytes: blob::le(&released, f32::to_le_bytes),
    }];
    let raws = stream.raws().cloned().unwrap_or_default();
    if !raws.is_empty() {
        arrays.push(blob::Out {
            key: "raw",
            dtype: "f32",
            shape: vec![raws.len() / (4 * super::BINS), super::BINS, 4],
            bytes: blob::le(&raws, f32::to_le_bytes),
        });
    }
    let tensors = std::mem::take(&mut stream.batch.record.tensors);
    for (key, shape, v) in &tensors {
        arrays.push(blob::Out {
            key,
            dtype: "f32",
            shape: shape.clone(),
            bytes: blob::le(v, f32::to_le_bytes),
        });
    }
    blob::save(
        &out,
        &arrays,
        serde_json::json!({
            "frames": stream.frames(),
            "samples": samples.len(),
            "released": released.len(),
            "windows": options.windows,
            "conv_fp32": options.conv_fp32,
            "condition_exact": options.condition_exact,
            "history": options.history.name(),
            "frames": options.frames.count(),
            "shifted": shifted,
        }),
    )
}

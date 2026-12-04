//! `voxasr-cuda-check isolator-fir`: the resampling FIRs alone on the device (fir.rs, kernels/isolator.cu's fir_up
//! and fir_down), as a 16 kHz batch runs them, over files: 16 kHz pushed 320 samples a tick through the up FIR, and
//! a 48 kHz file handed 960 samples a tick through the down FIR. tools/isolator/fir.py holds each to soxr's chain.
//!
//!     voxasr-cuda-check isolator-fir --input16 <f32 file> --input48 <f32 file> --out <dir> [--kernel <isolator.cu>]
//!     voxasr-cuda-check isolator-fir --list <file of "input16 input48 out" lines> [--kernel <isolator.cu>]
//!
//! Each blob directory holds "up" (the up FIR's 48 kHz output) and "down" (the down FIR's 16 kHz output).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream};

use super::fir::{FACTOR, taps_f32};
use super::run::{Dev, StreamRef};
use crate::{Res, blob};

const IN16_RING: usize = 4096;
const AUDIO_RING: usize = 8192;
const REL_RING: usize = 4096;
const TICK16: usize = 320;

fn read_f32(path: &PathBuf) -> Res<Vec<f32>> {
    let bytes = std::fs::read(path)?;
    if bytes.len() % 4 != 0 {
        return Err(format!(
            "{}: {} bytes is not f32 samples",
            path.display(),
            bytes.len()
        )
        .into());
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

/// `data` into `ring` from position `at` on, wrapping at its end.
fn put(s: &Arc<CudaStream>, ring: &mut CudaSlice<f32>, at: usize, data: &[f32]) -> Res<()> {
    let n = ring.len();
    let (p, first) = (at % n, data.len().min(n - at % n));
    s.memcpy_htod(&data[..first], &mut ring.slice_mut(p..p + first))?;
    if first < data.len() {
        s.memcpy_htod(&data[first..], &mut ring.slice_mut(0..data.len() - first))?;
    }
    Ok(())
}

/// `count` values of `ring` from position `at` on, wrapping at its end.
fn get(s: &Arc<CudaStream>, ring: &CudaSlice<f32>, at: usize, count: usize) -> Res<Vec<f32>> {
    let n = ring.len();
    let (p, first) = (at % n, count.min(n - at % n));
    let mut v = s.clone_dtoh(&ring.slice(p..p + first))?;
    if first < count {
        v.extend(s.clone_dtoh(&ring.slice(0..count - first))?);
    }
    Ok(v)
}

pub fn main(ctx: &Arc<CudaContext>, argv: &[String]) -> Res<()> {
    let (mut in16, mut in48, mut out, mut kernel, mut list) = (None, None, None, None, None);
    let mut it = argv.iter();
    while let Some(a) = it.next() {
        let mut val = || it.next().cloned().ok_or(format!("{a} wants a value"));
        match a.as_str() {
            "--input16" => in16 = Some(PathBuf::from(val()?)),
            "--input48" => in48 = Some(PathBuf::from(val()?)),
            "--out" => out = Some(PathBuf::from(val()?)),
            "--kernel" => kernel = Some(PathBuf::from(val()?)),
            "--list" => list = Some(PathBuf::from(val()?)),
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    let jobs: Vec<(PathBuf, PathBuf, PathBuf)> = match list {
        Some(l) => std::fs::read_to_string(&l)?
            .lines()
            .filter(|x| !x.trim().is_empty())
            .map(|x| {
                let w: Vec<&str> = x.split_whitespace().collect();
                match w[..] {
                    [a, b, c] => Ok((PathBuf::from(a), PathBuf::from(b), PathBuf::from(c))),
                    _ => Err(format!("{}: a line not of three paths: {x}", l.display())),
                }
            })
            .collect::<Result<_, _>>()?,
        None => vec![(
            in16.ok_or("--input16 is required")?,
            in48.ok_or("--input48 is required")?,
            out.ok_or("--out is required")?,
        )],
    };
    let module = crate::module(
        ctx,
        "isolator.cu",
        "",
        crate::ISOLATOR_CU,
        kernel.as_deref(),
    )?;
    let dev = Dev::new(ctx.new_stream()?, &module)?;
    let taps = dev.up(&taps_f32())?;
    for (in16, in48, out) in &jobs {
        one(&dev, &taps, in16, in48, out)?;
    }
    Ok(())
}

/// One file each way through the FIRs, as a stream from a cleared row.
fn one(dev: &Dev, taps: &CudaSlice<f32>, in16: &PathBuf, in48: &PathBuf, out: &Path) -> Res<()> {
    let (x16, x48) = (read_f32(in16)?, read_f32(in48)?);
    let s = dev.stream.clone();
    let mut ring16 = dev.zeros::<f32>(IN16_RING)?;
    let mut audio = dev.zeros::<f32>(AUDIO_RING)?;
    let mut up = Vec::with_capacity(FACTOR * x16.len());
    for (t, chunk) in x16.chunks(TICK16).enumerate() {
        let first = t * TICK16;
        put(&s, &mut ring16, first, chunk)?;
        let table = dev.up(&[StreamRef {
            row: 0,
            count: chunk.len() as i32,
            first: first as i64,
            total: 0,
        }])?;
        dev.fir_up(
            &ring16, IN16_RING, &mut audio, AUDIO_RING, taps, &table, TICK16, 1,
        )?;
        up.extend(get(&s, &audio, FACTOR * first, FACTOR * chunk.len())?);
    }
    let mut rel = dev.zeros::<f32>(REL_RING)?;
    let per = TICK16 * FACTOR;
    let mut src = dev.zeros::<f32>(per)?;
    let mut res = dev.zeros::<f32>(TICK16 + 1)?;
    let (mut down, mut emitted) = (Vec::with_capacity(x48.len() / FACTOR + 1), 0usize);
    for (t, chunk) in x48.chunks(per).enumerate() {
        let first = t * per;
        s.memcpy_htod(chunk, &mut src.slice_mut(0..chunk.len()))?;
        let put = dev.up(&[StreamRef {
            row: 0,
            count: chunk.len() as i32,
            first: first as i64,
            total: 0,
        }])?;
        dev.samples_put(&src, per, &mut rel, REL_RING, &put, per, 1)?;
        let ready = (first + chunk.len()).div_ceil(FACTOR);
        let table = dev.up(&[StreamRef {
            row: 0,
            count: (ready - emitted) as i32,
            first: emitted as i64,
            total: 0,
        }])?;
        dev.fir_down(
            &rel,
            REL_RING,
            taps,
            &table,
            &mut res,
            TICK16 + 1,
            TICK16 + 1,
            1,
        )?;
        down.extend(s.clone_dtoh(&res.slice(0..ready - emitted))?);
        emitted = ready;
    }
    blob::save(
        out,
        &[
            blob::Out {
                key: "up",
                dtype: "f32",
                shape: vec![up.len()],
                bytes: blob::le(&up, f32::to_le_bytes),
            },
            blob::Out {
                key: "down",
                dtype: "f32",
                shape: vec![down.len()],
                bytes: blob::le(&down, f32::to_le_bytes),
            },
        ],
        serde_json::json!({"input16": x16.len(), "input48": x48.len()}),
    )?;
    Ok(())
}

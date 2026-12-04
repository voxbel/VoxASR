//! `voxasr-cuda-check isolator-capacity`: N streams of noisy call mixes (`--clips`) stepped together at 20 ms
//! ticks, 16 kHz in and out, each level by levels.rs's rule: a warm-up level, discarded, then
//! `--levels` levels, one JSON line each to stdout.
//!
//!     voxasr-cuda-check isolator-capacity --checkpoint <denoiser_realtime.safetensors> --clips <dir of 16 kHz f32>
//!         --streams <n> [--pin <streams the model is pinned for, n>] [--levels 5] [--seconds 60]
//!         [--joins regular|random|aligned] [--aligned] [--seed <n>] [--eager] [--kernel <isolator.cu>] [--profile]
//!         [--history fp8|bf16] [--frames 2|4, 4 by default]
//!
//! Stream i joins at tick (i x 300) / n, so the streams' crossfades spread over a 600-frame window cycle; with
//! `--joins random` each joins at a tick drawn uniformly over the 300 from `--seed` (1), afresh each level; with
//! `--aligned` (`--joins aligned`) every stream joins at tick 0 and every crossfade falls on the same ticks. Each
//! plays the clips in turn from its own, looping. A level's warm-up lasts until every stream is past its first 800
//! frames; then it measures for `--seconds`. Each level joins every stream afresh, the model and the graphs kept:
//! the batch's tick count carries on from level to level, and its phases' counts return to 0 as every stream leaves.
//! With `--profile`, the last level's counted ticks alone lie between cuProfilerStart and cuProfilerStop, for `nsys
//! profile --capture-range=cudaProfilerApi`.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use cudarc::driver::CudaContext;
use serde_json::json;

use super::levels::{self, Clock, Delays, Joins, TICK_TIME};
use super::model::{Batch, Model, Options, TICK16};
use super::run::Dev;
use super::stream::{CROSSFADE, WINDOW, at};
use super::weights::{Checkpoint, Weights};
use crate::Res;

/// The FIRs' delay in 16 kHz samples: up and down, DELAY_OUT each at 48 kHz.
const DELAY16: u64 = (2 * super::fir::DELAY_OUT / super::fir::FACTOR) as u64;

/// The wall clock.
struct Wall(Instant);

impl Clock for Wall {
    fn now(&self) -> Duration {
        self.0.elapsed()
    }

    fn wait_until(&mut self, at: Duration) {
        loop {
            let now = self.0.elapsed();
            if now >= at {
                return;
            }
            let left = at - now;
            if left > Duration::from_millis(2) {
                std::thread::sleep(left - Duration::from_millis(1));
            } else {
                std::hint::spin_loop();
            }
        }
    }
}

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

/// A stream's audio: the clips in turn from its first, looping, TICK16 samples a tick.
struct Player {
    clip: usize,
    at: usize,
    buf: Vec<f32>,
}

impl Player {
    fn next<'a>(&'a mut self, clips: &[Vec<f32>]) -> &'a [f32] {
        self.buf.clear();
        while self.buf.len() < TICK16 {
            let c = &clips[self.clip % clips.len()];
            let n = (TICK16 - self.buf.len()).min(c.len() - self.at);
            self.buf.extend_from_slice(&c[self.at..self.at + n]);
            self.at += n;
            if self.at == c.len() {
                self.clip += 1;
                self.at = 0;
            }
        }
        &self.buf
    }
}

pub fn main(ctx: &Arc<CudaContext>, argv: &[String]) -> Res<()> {
    let (mut checkpoint, mut clips_dir, mut streams, mut pin, mut kernel) =
        (None, None, None, None, None);
    let (mut levels_n, mut seconds, mut eager, mut profile) = (5usize, 60.0f64, false, false);
    let (mut pattern, mut seed) = ("regular".to_string(), 1u64);
    let mut history = super::model::Precision::default();
    let mut frames = super::model::Frames::default();
    let mut it = argv.iter();
    while let Some(a) = it.next() {
        let mut val = || it.next().cloned().ok_or(format!("{a} wants a value"));
        match a.as_str() {
            "--checkpoint" => checkpoint = Some(PathBuf::from(val()?)),
            "--clips" => clips_dir = Some(PathBuf::from(val()?)),
            "--streams" => {
                streams = Some(
                    val()?
                        .parse::<usize>()
                        .map_err(|e| format!("--streams: {e}"))?,
                )
            }
            "--pin" => pin = Some(val()?.parse::<usize>().map_err(|e| format!("--pin: {e}"))?),
            "--levels" => levels_n = val()?.parse().map_err(|e| format!("--levels: {e}"))?,
            "--seconds" => seconds = val()?.parse().map_err(|e| format!("--seconds: {e}"))?,
            "--aligned" => pattern = "aligned".into(),
            "--joins" => pattern = val()?,
            "--seed" => seed = val()?.parse().map_err(|e| format!("--seed: {e}"))?,
            "--eager" => eager = true,
            "--profile" => profile = true,
            "--history" => history = val()?.parse()?,
            "--frames" => frames = val()?.parse()?,
            "--kernel" => kernel = Some(PathBuf::from(val()?)),
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    let n = streams.ok_or("--streams is required")?;
    let joins_of = match pattern.as_str() {
        "regular" => Joins::Regular,
        "aligned" => Joins::Aligned,
        "random" => Joins::Random(seed),
        other => return Err(format!("--joins {other}: regular, random or aligned").into()),
    };
    let aligned = joins_of == Joins::Aligned;
    let pin = pin.unwrap_or(n);
    let mut files: Vec<PathBuf> = std::fs::read_dir(clips_dir.ok_or("--clips is required")?)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "f32"))
        .collect();
    files.sort();
    let clips: Vec<Vec<f32>> = files.iter().map(read_f32).collect::<Res<_>>()?;
    if clips.is_empty() || clips.iter().any(|c| c.is_empty()) {
        return Err("no clips, or an empty one".into());
    }
    let (free0, total) = cudarc::driver::result::mem_get_info()?;
    let weights = Weights::of(&Checkpoint::open(
        &checkpoint.ok_or("--checkpoint is required")?,
    )?);
    let module = crate::module(
        ctx,
        "isolator.cu",
        "",
        crate::ISOLATOR_CU,
        kernel.as_deref(),
    )?;
    let options = Options {
        windows: true,
        history,
        frames,
        ..Options::default()
    };
    let model = Model::new(
        Dev::new(ctx.new_stream()?, &module)?,
        &weights,
        options,
        pin,
    )?;
    let mut batch = Batch::new(&model, n)?;
    if !eager {
        batch.graphed();
    }
    batch.sixteen(&model)?;
    let cycle = (WINDOW / 2) as usize;
    let measured = (seconds / TICK_TIME.as_secs_f64()).round() as usize;
    for level in 0..=levels_n {
        let joins = levels::join_ticks(joins_of, n, cycle, level);
        // Past its first 800 frames: 2 frames a tick.
        let warmup = joins.iter().max().copied().unwrap_or(0) + (WINDOW + CROSSFADE) as usize / 2;
        let mut phases = [0usize; 2];
        let mut rows: Vec<Option<usize>> = vec![None; n];
        let mut players: Vec<Player> = (0..n)
            .map(|i| Player {
                clip: i + level * n,
                at: 0,
                buf: Vec::with_capacity(TICK16),
            })
            .collect();
        let (mut fading, mut counted) = (0usize, 0usize);
        // Each stream's join tick in the batch, released samples so far, and blocks at the warm-up's end; each
        // counted tick's releases (stream, first sample, count, the tick's end in ms).
        let (mut joined, mut released, mut blocks0) = (vec![0u64; n], vec![0u64; n], vec![0u64; n]);
        let mut releases: Vec<(usize, u64, usize, f64)> = Vec::new();
        let mut totals0 = batch.blocks;
        let t0 = Instant::now();
        let mut clock = Wall(t0);
        let profiled = profile && level == levels_n;
        // Each tick, whether it ran a block of fewer frames than a step's (a shifted stream at a cut).
        let mut short = Vec::with_capacity(warmup + measured);
        let result = levels::run(&mut clock, warmup + measured, warmup, &mut |t| -> Res<()> {
            if profiled && t == warmup {
                ctx.synchronize()?;
                // SAFETY: no arguments; the context is current on this thread.
                unsafe { cudarc::driver::sys::cuProfilerStart() }.result()?;
            }
            for i in 0..n {
                if joins[i] == t {
                    joined[i] = batch.ticks();
                    rows[i] = Some(batch.join(&model)?);
                }
            }
            let (mut pushes, mut who) = (Vec::with_capacity(n), Vec::with_capacity(n));
            for (i, p) in players.iter_mut().enumerate() {
                if let Some(row) = rows[i] {
                    pushes.push((row, p.next(&clips).to_vec()));
                    who.push(i);
                }
            }
            let refs: Vec<(usize, &[f32])> =
                pushes.iter().map(|(r, v)| (*r, v.as_slice())).collect();
            let before: u64 = batch.blocks[1..frames.count()].iter().sum();
            let outs = batch.tick(&model, &refs)?;
            short.push(batch.blocks[1..frames.count()].iter().sum::<u64>() > before);
            let end_ms = t0.elapsed().as_secs_f64() * 1e3;
            if t == warmup {
                phases = batch.phases();
                totals0 = batch.blocks;
                for (i, r) in rows.iter().enumerate() {
                    blocks0[i] = r.map_or(0, |row| batch.phase_and_blocks(row).1);
                }
            }
            for (k, &i) in who.iter().enumerate() {
                if t >= warmup {
                    releases.push((i, released[i], outs[k].len(), end_ms));
                }
                released[i] += outs[k].len() as u64;
            }
            if t >= warmup {
                counted += rows.len();
                fading += rows
                    .iter()
                    .flatten()
                    .filter(|&&r| at(batch.frames(r).saturating_sub(1), true).second.is_some())
                    .count();
            }
            Ok(())
        })?;
        if profiled {
            ctx.synchronize()?;
            // SAFETY: no arguments; the context is current on this thread.
            unsafe { cudarc::driver::sys::cuProfilerStop() }.result()?;
        }
        // Per stream: whether its phase is its join tick's parity (at 4 frames a step its blocks are aligned), and
        // the blocks it stepped over the counted ticks.
        let mut matched = vec![true; n];
        let mut stepped = vec![0u64; n];
        for (i, r) in rows.iter().enumerate() {
            if let Some(row) = *r {
                let (phase, b) = batch.phase_and_blocks(row);
                matched[i] = frames.count() == 2 || joined[i] % 2 == phase;
                stepped[i] = b - blocks0[i];
            }
        }
        let (mut all, mut on, mut off) = (Delays::default(), Delays::default(), Delays::default());
        for &(i, first, count, end) in &releases {
            for d in [&mut all, if matched[i] { &mut on } else { &mut off }] {
                d.add(joins[i], first, count, end, TICK16, DELAY16);
            }
        }
        let per40 = |want: bool| -> f64 {
            let (b, k) = (0..n)
                .filter(|&i| matched[i] == want)
                .fold((0u64, 0usize), |(b, k), i| (b + stepped[i], k + 1));
            b as f64 / (k.max(1) as f64 * measured as f64 / 2.0)
        };
        let delta: Vec<u64> = (0..batch.blocks.len())
            .map(|c| batch.blocks[c] - totals0[c])
            .collect();
        let two_share = delta[2] as f64 / delta.iter().sum::<u64>().max(1) as f64;
        for row in rows.into_iter().flatten() {
            batch.leave(row)?;
        }
        let (free, _) = cudarc::driver::result::mem_get_info()?;
        let ms = |d: Duration| d.as_secs_f64() * 1e3;
        let line = json!({
            "streams": n, "pin": pin, "level": level, "warmup_level": level == 0, "aligned": aligned,
            "joins": joins_of.name(), "seed": if let Joins::Random(s) = joins_of { Some(s) } else { None },
            "phases": phases,
            "shifted_share": matched.iter().filter(|&&m| !m).count() as f64 / n.max(1) as f64,
            "history": history.name(),
            "frames": frames.count(),
            "graphs": !eager, "ticks": result.ticks.len(), "warmup_ticks": warmup, "held": result.holds(),
            "most_behind_ms": ms(result.most_behind()),
            "step_p50_ms": ms(result.step_percentile(50.0)), "step_p99_ms": ms(result.step_percentile(99.0)),
            "step_max_ms": ms(result.step_percentile(100.0)),
            "short_tick_share": result.counted_where(|t| short[t]) as f64 / result.counted().len().max(1) as f64,
            "step_p50_ms_short": ms(result.step_percentile_where(50.0, |t| short[t])),
            "step_p99_ms_short": ms(result.step_percentile_where(99.0, |t| short[t])),
            "step_p50_ms_full": ms(result.step_percentile_where(50.0, |t| !short[t])),
            "step_p99_ms_full": ms(result.step_percentile_where(99.0, |t| !short[t])),
            "crossfade_share": fading as f64 / counted.max(1) as f64,
            "delay_p50_ms": all.percentile(50.0), "delay_max_ms": all.max(),
            "delay_matched_p50_ms": on.percentile(50.0), "delay_matched_max_ms": on.max(),
            "delay_shifted_p50_ms": off.percentile(50.0), "delay_shifted_max_ms": off.max(),
            "two_frame_block_share": two_share,
            "reads_per_40ms_matched": per40(true), "reads_per_40ms_shifted": per40(false),
            "device_used_gib": (total - free) as f64 / f64::from(1u32 << 30),
            "taken_gib": free0.saturating_sub(free) as f64 / f64::from(1u32 << 30),
        });
        println!("{line}");
    }
    Ok(())
}

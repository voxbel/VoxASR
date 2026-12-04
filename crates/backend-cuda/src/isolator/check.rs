//! `voxasr-cuda-check isolator-stages`: each of the isolator's kernels and products alone on the package's own
//! inputs to it (tools/isolator/capture.py's records), then each whole block from its captured input, the outputs
//! written for tools/isolator/compare.py to read against the float64 readings.
//!
//!     voxasr-cuda-check isolator-stages --checkpoint <denoiser_realtime.safetensors> --capture <frame dir> \
//!         --out <dir> [--kernel <isolator.cu>]
//!
//! A capture made with the FP8 history (capture.py --history fp8) runs the history's kernels in FP8 too: its
//! history is stored again as E4M3 codes and scales, each head required to read back as the captured values, and
//! the FP8 write's codes and scales are written beside the bf16 write's keys and values.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice};

use super::fp8;
use super::run::{Attention, Dev, Fp8Slab, Hist, Hist8, History, LaneRef, MambaBlock, Seq};
use super::weights::{Checkpoint, Weights, bf16, bf16_to_f32};
use super::{BANDS, HEAD, HEADS, INNER, STATE, WIDTH};
use crate::{Blob, Res, blob};

struct Cap {
    blob: Blob,
}

impl Cap {
    fn f32(&self, key: &str) -> Res<(Vec<f32>, Vec<usize>)> {
        self.blob
            .f32s(key)
            .map_err(|e| format!("the capture's {key}: {e}").into())
    }
    fn up32(&self, dev: &Dev, key: &str) -> Res<CudaSlice<f32>> {
        dev.up(&self.f32(key)?.0)
    }
    /// A captured bf16 tensor (its values exact in f32) as bf16 bits on the device.
    fn up16(&self, dev: &Dev, key: &str) -> Res<CudaSlice<u16>> {
        let (v, _) = self.f32(key)?;
        let bits: Vec<u16> = v.iter().map(|&x| bf16(x)).collect();
        if let Some(i) = bits
            .iter()
            .zip(&v)
            .position(|(&b, &x)| bf16_to_f32(b) != x && !x.is_nan())
        {
            return Err(format!("the capture's {key}[{i}] = {} is not a bf16 value", v[i]).into());
        }
        dev.up(&bits)
    }
    /// A captured fp32 tensor rounded to bf16, as autocast hands an fp32 tensor to a product.
    fn up16_rounded(&self, dev: &Dev, key: &str) -> Res<CudaSlice<u16>> {
        let (v, _) = self.f32(key)?;
        dev.up(&v.iter().map(|&x| bf16(x)).collect::<Vec<_>>())
    }
}

struct Outs {
    keys: Vec<String>,
    shapes: Vec<Vec<usize>>,
    values: Vec<Vec<f32>>,
}

impl Outs {
    fn put(&mut self, key: &str, v: Vec<f32>, shape: Vec<usize>) {
        assert_eq!(v.len(), shape.iter().product::<usize>(), "{key}");
        self.keys.push(format!("got.{key}"));
        self.shapes.push(shape);
        self.values.push(v);
    }
    fn b16(&mut self, dev: &Dev, key: &str, s: &CudaSlice<u16>, shape: Vec<usize>) -> Res<()> {
        let v = dev.stream.clone_dtoh(s)?;
        self.put(key, v.into_iter().map(bf16_to_f32).collect(), shape);
        Ok(())
    }
    fn f32(&mut self, dev: &Dev, key: &str, s: &CudaSlice<f32>, shape: Vec<usize>) -> Res<()> {
        let v = dev.stream.clone_dtoh(s)?;
        self.put(key, v, shape);
        Ok(())
    }
}

fn args(argv: &[String]) -> Res<(PathBuf, PathBuf, PathBuf, Option<PathBuf>)> {
    let (mut checkpoint, mut capture, mut out, mut kernel) = (None, None, None, None);
    let mut it = argv.iter();
    while let Some(a) = it.next() {
        let mut val = || {
            it.next()
                .map(PathBuf::from)
                .ok_or(format!("{a} wants a value"))
        };
        match a.as_str() {
            "--checkpoint" => checkpoint = Some(val()?),
            "--capture" => capture = Some(val()?),
            "--out" => out = Some(val()?),
            "--kernel" => kernel = Some(val()?),
            _ => return Err(format!("unknown argument {a}").into()),
        }
    }
    Ok((
        checkpoint.ok_or("--checkpoint")?,
        capture.ok_or("--capture")?,
        out.ok_or("--out")?,
        kernel,
    ))
}

pub fn main(ctx: &Arc<CudaContext>, cmd: &str, argv: &[String]) -> Res<()> {
    if cmd == "isolator-stream" {
        return super::check_stream::main(ctx, argv);
    }
    if cmd == "isolator-batch" {
        return super::check_batch::main(ctx, argv);
    }
    if cmd == "isolator-fir" {
        return super::check_fir::main(ctx, argv);
    }
    if cmd == "isolator-capacity" {
        return super::check_capacity::main(ctx, argv);
    }
    if cmd != "isolator-stages" {
        return Err(format!("unknown command {cmd}").into());
    }
    let (checkpoint, capture, out, kernel) = args(argv)?;
    let weights = Weights::of(&Checkpoint::open(&checkpoint)?);
    let module = crate::module(
        ctx,
        "isolator.cu",
        "",
        crate::ISOLATOR_CU,
        kernel.as_deref(),
    )?;
    let dev = Dev::new(ctx.new_stream()?, &module)?;
    let cap = Cap {
        blob: Blob::open(&capture)?,
    };
    let frames = cap.blob.attr(&["frames"])? as usize;
    let attention = cap.blob.attr(&["attention"])? as usize;
    let mamba = cap.blob.attr(&["mamba"])? as usize;
    let mut outs = Outs {
        keys: vec![],
        shapes: vec![],
        values: vec![],
    };
    let fp8 = match cap.blob.attr_text(&["history"]).as_deref() {
        None | Some("bf16") => false,
        Some("fp8") => true,
        Some(other) => return Err(format!("the capture's history is {other}").into()),
    };
    attention_stages(&dev, &weights, &cap, &mut outs, attention, frames, fp8)?;
    mamba_stages(&dev, &weights, &cap, &mut outs, mamba, frames)?;
    write(&out, &outs, frames)?;
    eprintln!("wrote {} arrays to {}", outs.keys.len(), out.display());
    Ok(())
}

fn write(dir: &Path, outs: &Outs, frames: usize) -> Res<()> {
    let arrays: Vec<blob::Out> = outs
        .keys
        .iter()
        .zip(&outs.shapes)
        .zip(&outs.values)
        .map(|((k, s), v)| blob::Out {
            key: k,
            dtype: "f32",
            shape: s.clone(),
            bytes: blob::le(v, f32::to_le_bytes),
        })
        .collect();
    blob::save(dir, &arrays, serde_json::json!({"frames": frames}))
}

/// A history's values ([band][head][slot][HEAD]) stored as E4M3 codes and scales, each head required to read back
/// as the values it came from: a capture with the FP8 history holds stores, so its codes are the package's.
fn fp8_slab(dev: &Dev, values: &[f32], what: &str) -> Res<Fp8Slab> {
    let (mut codes, mut scales) = (Vec::with_capacity(values.len()), Vec::new());
    for (i, head) in values.chunks_exact(HEAD).enumerate() {
        let (c, s) = fp8::store(head);
        if let Some(d) = (0..HEAD).find(|&d| fp8::load(c[d], s).to_bits() != head[d].to_bits()) {
            return Err(format!(
                "{what}: slot vector {i}'s element {d} = {} does not read back from its store",
                head[d]
            )
            .into());
        }
        codes.extend_from_slice(&c);
        scales.push(s);
    }
    Ok(Fp8Slab {
        codes: dev.up(&codes)?,
        scales: dev.up(&scales)?,
    })
}

fn attention_stages(
    dev: &Dev,
    w: &Weights,
    cap: &Cap,
    outs: &mut Outs,
    block: usize,
    frames: usize,
    fp8: bool,
) -> Res<()> {
    let n = BANDS * frames;
    let a = Attention::new(dev, w, block, &[n as u64])?;
    let first = cap.f32("a.first")?.0[0] as usize;
    let slots = first + frames;
    let tok = |cols: usize| vec![n, cols];
    let heads = vec![n, HEADS, HEAD];

    // The history's values: the captured slots, then room for the step's.
    let history_values = |key: &str| -> Res<Vec<f32>> {
        let (v, _) = cap.f32(key)?;
        let mut h = vec![0f32; BANDS * HEADS * slots * HEAD];
        for r in 0..BANDS * HEADS {
            for s in 0..first {
                for d in 0..HEAD {
                    h[(r * slots + s) * HEAD + d] = v[(r * first + s) * HEAD + d];
                }
            }
        }
        Ok(h)
    };
    // The full history the package's attention read: the captured slots and the step's written ones.
    let full_values = |hist: &str, new: &str| -> Res<Vec<f32>> {
        let (old, _) = cap.f32(hist)?;
        let (fresh, _) = cap.f32(new)?;
        let mut h = vec![0f32; BANDS * HEADS * slots * HEAD];
        for b in 0..BANDS {
            for hh in 0..HEADS {
                let r = b * HEADS + hh;
                for s in 0..slots {
                    for d in 0..HEAD {
                        h[(r * slots + s) * HEAD + d] = if s < first {
                            old[(r * first + s) * HEAD + d]
                        } else {
                            fresh[(((b * frames + s - first) * HEADS) + hh) * HEAD + d]
                        };
                    }
                }
            }
        }
        Ok(h)
    };
    let up16 = |v: Vec<f32>| -> Res<CudaSlice<u16>> {
        dev.up(&v.into_iter().map(bf16).collect::<Vec<_>>())
    };
    let history = |key: &str| up16(history_values(key)?);
    let full = |hist: &str, new: &str| up16(full_values(hist, new)?);

    let mut b512 = dev.zeros::<u16>(n * WIDTH)?;
    dev.ln_bf16(&cap.up32(dev, "a.x")?, &mut b512, &a.norm1.0, &a.norm1.1, n)?;
    outs.b16(dev, "a.n1", &b512, tok(WIDTH))?;
    let mut qkv = dev.zeros::<u16>(n * 3 * WIDTH)?;
    a.qkv
        .run(dev, &cap.up16_rounded(dev, "a.n1")?, &mut qkv, n)?;
    outs.b16(dev, "a.qkv", &qkv, tok(3 * WIDTH))?;

    // One lane: its history the captured one, at the step's age.
    let one = dev.up(&[LaneRef {
        slots: slots as i32,
        first: first as i32,
        ..LaneRef::default()
    }])?;
    let hist = |k: &'_ CudaSlice<u16>, v: &'_ CudaSlice<u16>| -> (CudaSlice<u16>, CudaSlice<u16>) {
        (k.clone(), v.clone())
    };
    let (keys, values) = (history("a.hist_k")?, history("a.hist_v")?);
    let mut q = dev.zeros::<u16>(n * WIDTH)?;
    dev.rope_write(
        &cap.up16(dev, "a.qkv")?,
        &mut q,
        &Hist {
            main_k: &keys,
            main_v: &values,
            fade_k: &keys,
            fade_v: &values,
        },
        &one,
        frames,
        1,
    )?;
    outs.b16(dev, "a.q_rot", &q, heads.clone())?;
    let (k, v) = (
        dev.stream.clone_dtoh(&keys)?,
        dev.stream.clone_dtoh(&values)?,
    );
    let new = |all: &[u16]| -> Vec<f32> {
        let mut o = vec![0f32; n * HEADS * HEAD];
        for b in 0..BANDS {
            for f in 0..frames {
                for hh in 0..HEADS {
                    for d in 0..HEAD {
                        o[((b * frames + f) * HEADS + hh) * HEAD + d] =
                            bf16_to_f32(all[((b * HEADS + hh) * slots + first + f) * HEAD + d]);
                    }
                }
            }
        }
        o
    };
    outs.put("a.k_new", new(&k), heads.clone());
    outs.put("a.v_new", new(&v), heads.clone());
    if fp8 {
        // The FP8 write on the same input: its queries, and the new slots' codes [token][head][dim] and scales
        // [token][head].
        let (keys8, values8) = (
            fp8_slab(dev, &history_values("a.hist_k")?, "a.hist_k")?,
            fp8_slab(dev, &history_values("a.hist_v")?, "a.hist_v")?,
        );
        let mut q8 = dev.zeros::<u16>(n * WIDTH)?;
        dev.rope_write_fp8(
            &cap.up16(dev, "a.qkv")?,
            &mut q8,
            &Hist8 {
                main_k: &keys8,
                main_v: &values8,
                fade_k: &keys8,
                fade_v: &values8,
            },
            &one,
            frames,
            1,
        )?;
        outs.b16(dev, "a.q_rot8", &q8, heads.clone())?;
        for (kv, slab) in [("k", &keys8), ("v", &values8)] {
            let (codes, scales) = (
                dev.stream.clone_dtoh(&slab.codes)?,
                dev.stream.clone_dtoh(&slab.scales)?,
            );
            let (mut c, mut sc) = (vec![0f32; n * HEADS * HEAD], vec![0f32; n * HEADS]);
            for b in 0..BANDS {
                for f in 0..frames {
                    for hh in 0..HEADS {
                        let slot = (b * HEADS + hh) * slots + first + f;
                        let token = (b * frames + f) * HEADS + hh;
                        sc[token] = scales[slot];
                        for d in 0..HEAD {
                            c[token * HEAD + d] = f32::from(codes[slot * HEAD + d]);
                        }
                    }
                }
            }
            outs.put(&format!("a.{kv}_codes"), c, heads.clone());
            outs.put(&format!("a.{kv}_scales"), sc, vec![n, HEADS]);
        }
    }

    let mut att = dev.zeros::<u16>(n * WIDTH)?;
    if fp8 {
        let (fk, fv) = (
            fp8_slab(
                dev,
                &full_values("a.hist_k", "a.k_new")?,
                "a.hist_k and a.k_new",
            )?,
            fp8_slab(
                dev,
                &full_values("a.hist_v", "a.v_new")?,
                "a.hist_v and a.v_new",
            )?,
        );
        dev.time_attention_fp8(
            &cap.up16(dev, "a.q_rot")?,
            &Hist8 {
                main_k: &fk,
                main_v: &fv,
                fade_k: &fk,
                fade_v: &fv,
            },
            &one,
            &mut att,
            frames,
            1,
        )?;
    } else {
        let (fk, fv) = hist(&full("a.hist_k", "a.k_new")?, &full("a.hist_v", "a.v_new")?);
        dev.time_attention(
            &cap.up16(dev, "a.q_rot")?,
            &Hist {
                main_k: &fk,
                main_v: &fv,
                fade_k: &fk,
                fade_v: &fv,
            },
            &one,
            &mut att,
            frames,
            1,
        )?;
    }
    outs.b16(dev, "a.att", &att, heads.clone())?;
    let mut exc = cap.up16(dev, "a.att")?;
    dev.exclusive(&mut exc, &cap.up16(dev, "a.qkv")?, n)?;
    outs.b16(dev, "a.exc", &exc, heads.clone())?;
    a.proj.run(dev, &cap.up16(dev, "a.exc")?, &mut b512, n)?;
    outs.b16(dev, "a.proj", &b512, tok(WIDTH))?;
    let mut x1 = cap.up32(dev, "a.x")?;
    dev.add_bf16(&mut x1, &cap.up16(dev, "a.proj")?, n * WIDTH)?;
    outs.f32(dev, "a.x1", &x1, tok(WIDTH))?;
    dev.ln_bf16(
        &cap.up32(dev, "a.x1")?,
        &mut b512,
        &a.norm2.0,
        &a.norm2.1,
        n,
    )?;
    outs.b16(dev, "a.n2", &b512, tok(WIDTH))?;
    let mut f0 = dev.zeros::<u16>(n * super::FFN)?;
    a.ffn0
        .run(dev, &cap.up16_rounded(dev, "a.n2")?, &mut f0, n)?;
    outs.b16(dev, "a.f0", &f0, tok(super::FFN))?;
    dev.gelu(&cap.up16(dev, "a.f0")?, &mut f0, n * super::FFN)?;
    outs.b16(dev, "a.g", &f0, tok(super::FFN))?;
    a.ffn3.run(dev, &cap.up16(dev, "a.g")?, &mut b512, n)?;
    outs.b16(dev, "a.f3", &b512, tok(WIDTH))?;
    let mut x2 = cap.up32(dev, "a.x1")?;
    dev.add_bf16(&mut x2, &cap.up16(dev, "a.f3")?, n * WIDTH)?;
    outs.f32(dev, "a.x2", &x2, tok(WIDTH))?;

    dev.ln_bf16(
        &cap.up32(dev, "a.x2")?,
        &mut b512,
        &a.band_norm1.0,
        &a.band_norm1.1,
        n,
    )?;
    outs.b16(dev, "b.b1", &b512, tok(WIDTH))?;
    a.band_qkv
        .run(dev, &cap.up16_rounded(dev, "b.b1")?, &mut qkv, n)?;
    outs.b16(dev, "b.qkv", &qkv, tok(3 * WIDTH))?;
    dev.band_attention(&cap.up16(dev, "b.qkv")?, &mut att, frames, 1)?;
    outs.b16(dev, "b.att", &att, heads.clone())?;
    a.band_out
        .run(dev, &cap.up16(dev, "b.att")?, &mut b512, n)?;
    outs.b16(dev, "b.out", &b512, tok(WIDTH))?;
    let mut x3 = cap.up32(dev, "a.x2")?;
    dev.add_bf16(&mut x3, &cap.up16(dev, "b.out")?, n * WIDTH)?;
    outs.f32(dev, "b.x3", &x3, tok(WIDTH))?;
    dev.ln_bf16(
        &cap.up32(dev, "b.x3")?,
        &mut b512,
        &a.band_norm2.0,
        &a.band_norm2.1,
        n,
    )?;
    outs.b16(dev, "b.b2", &b512, tok(WIDTH))?;
    a.linear1
        .run(dev, &cap.up16_rounded(dev, "b.b2")?, &mut f0, n)?;
    outs.b16(dev, "b.l1", &f0, tok(super::FFN))?;
    dev.gelu(&cap.up16(dev, "b.l1")?, &mut f0, n * super::FFN)?;
    outs.b16(dev, "b.g", &f0, tok(super::FFN))?;
    a.linear2.run(dev, &cap.up16(dev, "b.g")?, &mut b512, n)?;
    outs.b16(dev, "b.l2", &b512, tok(WIDTH))?;
    let mut x4 = cap.up32(dev, "b.x3")?;
    dev.add_bf16(&mut x4, &cap.up16(dev, "b.l2")?, n * WIDTH)?;
    outs.f32(dev, "b.x4", &x4, tok(WIDTH))?;

    // The whole block from its captured input and history.
    let mut x = cap.up32(dev, "a.x")?;
    let mut scratch = super::run::Scratch::new(dev, BANDS * frames)?;
    if fp8 {
        let (keys, values) = (
            fp8_slab(dev, &history_values("a.hist_k")?, "a.hist_k")?,
            fp8_slab(dev, &history_values("a.hist_v")?, "a.hist_v")?,
        );
        let h = Hist8 {
            main_k: &keys,
            main_v: &values,
            fade_k: &keys,
            fade_v: &values,
        };
        a.run(dev, &mut x, History::Fp8(&h), &one, 1, frames, &mut scratch)?;
    } else {
        let (keys, values) = (history("a.hist_k")?, history("a.hist_v")?);
        let h = Hist {
            main_k: &keys,
            main_v: &values,
            fade_k: &keys,
            fade_v: &values,
        };
        a.run(
            dev,
            &mut x,
            History::Bf16(&h),
            &one,
            1,
            frames,
            &mut scratch,
        )?;
    }
    outs.f32(dev, "block.a", &x, tok(WIDTH))?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn mamba_parts(
    dev: &Dev,
    m: &super::run::Mamba,
    cap: &Cap,
    outs: &mut Outs,
    at: &str,
    input: &str,
    seq: Seq,
    tail: Option<&str>,
    state: Option<&str>,
) -> Res<()> {
    let n = BANDS * seq.frames as usize;
    let tok = |cols: usize| vec![n, cols];
    let mut xz = dev.zeros::<u16>(n * 2 * INNER)?;
    m.in_proj
        .run(dev, &cap.up16_rounded(dev, input)?, &mut xz, n)?;
    outs.b16(dev, &format!("{at}.xz"), &xz, tok(2 * INNER))?;
    let mut t = match tail {
        Some(k) => cap.up16(dev, k)?,
        None => dev.zeros::<u16>(1)?,
    };
    let mut u = dev.zeros::<u16>(n * INNER)?;
    dev.conv_silu(
        &cap.up16(dev, &format!("{at}.xz"))?,
        &mut t,
        &mut u,
        &m.conv_w,
        &m.conv_b,
        seq,
        &dev.up(&[LaneRef::default()])?,
        1,
    )?;
    outs.b16(dev, &format!("{at}.u"), &u, tok(INNER))?;
    if tail.is_some() {
        outs.b16(dev, &format!("{at}.tail_after"), &t, vec![BANDS, INNER, 3])?;
    }
    let ucap = cap.up16(dev, &format!("{at}.u"))?;
    let mut dt = dev.zeros::<u16>(n * super::DT_RANK)?;
    m.x_dt.run(dev, &ucap, &mut dt, n)?;
    outs.b16(dev, &format!("{at}.dt"), &dt, tok(super::DT_RANK))?;
    let mut bc = dev.zeros::<u16>(n * 2 * STATE)?;
    m.x_bc.run(dev, &ucap, &mut bc, n)?;
    outs.b16(dev, &format!("{at}.bc"), &bc, tok(2 * STATE))?;
    let mut dtp = dev.zeros::<u16>(n * INNER)?;
    m.dt_proj
        .run(dev, &cap.up16(dev, &format!("{at}.dt"))?, &mut dtp, n)?;
    outs.b16(dev, &format!("{at}.dtp"), &dtp, tok(INNER))?;
    let mut delta = dev.zeros::<f32>(n * INNER)?;
    dev.softplus_dt(
        &cap.up16(dev, &format!("{at}.dtp"))?,
        &m.dt_bias,
        &mut delta,
        n,
    )?;
    outs.f32(dev, &format!("{at}.delta"), &delta, tok(INNER))?;
    let mut s = match state {
        Some(k) => cap.up32(dev, k)?,
        None => dev.zeros::<f32>(1)?,
    };
    let mut y = dev.zeros::<u16>(n * INNER)?;
    dev.scan(
        &ucap,
        &cap.up32(dev, &format!("{at}.delta"))?,
        &cap.up16(dev, &format!("{at}.bc"))?,
        &cap.up16(dev, &format!("{at}.xz"))?,
        &m.a_log,
        &m.d,
        &mut s,
        &mut y,
        seq,
        &dev.up(&[LaneRef::default()])?,
        1,
    )?;
    outs.b16(dev, &format!("{at}.y"), &y, tok(INNER))?;
    if state.is_some() {
        outs.f32(
            dev,
            &format!("{at}.state_after"),
            &s,
            vec![BANDS, INNER, STATE],
        )?;
    }
    let mut o = dev.zeros::<u16>(n * WIDTH)?;
    m.out_proj
        .run(dev, &cap.up16(dev, &format!("{at}.y"))?, &mut o, n)?;
    outs.b16(dev, &format!("{at}.out"), &o, tok(WIDTH))?;
    Ok(())
}

fn mamba_stages(
    dev: &Dev,
    w: &Weights,
    cap: &Cap,
    outs: &mut Outs,
    block: usize,
    frames: usize,
) -> Res<()> {
    let n = BANDS * frames;
    let mb = MambaBlock::new(dev, w, block, &[n as u64])?;
    let tok = |cols: usize| vec![n, cols];
    mamba_parts(
        dev,
        &mb.time,
        cap,
        outs,
        "m",
        "m.x",
        Seq::time(frames),
        Some("m.tail"),
        Some("m.state"),
    )?;
    let mut oin = dev.zeros::<u16>(n * WIDTH)?;
    dev.add_cast(
        &cap.up16(dev, "m.out")?,
        &cap.up32(dev, "m.x")?,
        &mut oin,
        n * WIDTH,
    )?;
    outs.b16(dev, "m.oin", &oin, tok(WIDTH))?;
    let mut op = dev.zeros::<u16>(n * WIDTH)?;
    mb.time_out
        .run(dev, &cap.up16_rounded(dev, "m.oin")?, &mut op, n)?;
    outs.b16(dev, "m.op", &op, tok(WIDTH))?;
    let mut t = cap.up32(dev, "m.x")?;
    dev.ln_add(
        &cap.up16(dev, "m.op")?,
        &mut t,
        &mb.time_norm.0,
        &mb.time_norm.1,
        n,
    )?;
    outs.f32(dev, "m.t", &t, tok(WIDTH))?;
    mamba_parts(
        dev,
        &mb.fwd,
        cap,
        outs,
        "f",
        "m.t",
        Seq::bands(frames, false),
        None,
        None,
    )?;
    mamba_parts(
        dev,
        &mb.bwd,
        cap,
        outs,
        "r",
        "m.t",
        Seq::bands(frames, true),
        None,
        None,
    )?;
    let mut cat = dev.zeros::<u16>(n * 2 * WIDTH)?;
    dev.cat_cast(
        &cap.up16(dev, "f.out")?,
        &cap.up16(dev, "r.out")?,
        &cap.up32(dev, "m.t")?,
        &mut cat,
        n,
    )?;
    outs.b16(dev, "q.cat", &cat, tok(2 * WIDTH))?;
    mb.band_out
        .run(dev, &cap.up16_rounded(dev, "q.cat")?, &mut op, n)?;
    outs.b16(dev, "q.op", &op, tok(WIDTH))?;
    let mut q = cap.up32(dev, "m.t")?;
    dev.ln_add(
        &cap.up16(dev, "q.op")?,
        &mut q,
        &mb.band_norm.0,
        &mb.band_norm.1,
        n,
    )?;
    outs.f32(dev, "q.out", &q, tok(WIDTH))?;

    let mut x = cap.up32(dev, "m.x")?;
    let mut tail = cap.up16(dev, "m.tail")?;
    let mut state = cap.up32(dev, "m.state")?;
    mb.run(
        dev,
        &mut x,
        &mut tail,
        &mut state,
        &dev.up(&[LaneRef::default()])?,
        frames,
        1,
        &mut super::run::Scratch::new(dev, BANDS * frames)?,
    )?;
    outs.f32(dev, "block.m", &x, tok(WIDTH))?;
    outs.b16(dev, "block.m.tail", &tail, vec![BANDS, INNER, 3])?;
    outs.f32(dev, "block.m.state", &state, vec![BANDS, INNER, STATE])?;
    Ok(())
}

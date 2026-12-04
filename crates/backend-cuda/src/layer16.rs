//! One encoder layer of the fp16 path:
//! kernels/layer.cu's fp16 kernels around cuBLASLt's fp16 products, the
//! weights from the package's runtime.fp16.safetensors (params::Layer16),
//! on tools/cuda/encoder_refs.py --fp32's references.
//!
//!   voxasr-cuda-check layer16-stages --package DIR --right R --layer L --refs DIR --out DIR [--kernel layer.cu]
//!                                     [--trace-kernel trace-layer.cu]
//!   voxasr-cuda-check layer16-run    --package DIR --right R --layer L --refs DIR --out DIR [--kernel layer.cu]
//!
//! `layer16-stages` runs each kernel alone on the references' inputs to it,
//! rounded to fp16, twice: from the source as it ships (--kernel, or the
//! crate's), and from a TRACE16 build of --trace-kernel's copy of it
//! (tools/cuda/core_trace.py's), or of the same source. Every stored output
//! must be the same bits in both, so the traces describe what ships. It
//! writes the traced run's outputs and traces (`t_<kernel>`) for
//! tools/cuda/layer16.py check, and with VOXASR_TRACE_CORE the core's trace
//! for layer16.py core. `layer16-run` runs one step and writes the output
//! and both caches' new frames for layer16.py layer.

use std::path::Path;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, PushKernelArg};

use crate::held::Held;
use crate::layer::{
    FF, NT, Norm, Rows, conv_ring, f16_out, pos_table, ring_out, ring_positions, swap,
};
use crate::params::Layer16 as Params16;
use crate::ranges::{Kind, Ranges};
use crate::shape::Core;
use crate::{
    Args, Blob, CONV_CACHE, D, DK, HEADS, ParamsFrom, Res, Scales, Shape, WORKSPACE, blob,
    f32_to_half, grid, loaded_libraries, lt, ptr,
};

/// An fp16 product's weights [m][k], as fp16 bits.
pub struct Weight16 {
    w: Arc<CudaSlice<u16>>,
    m: usize,
    k: usize,
}

struct Fns16 {
    ln_in: CudaFunction,
    swish: CudaFunction,
    res_ln: [CudaFunction; 4],
    kv_write: CudaFunction,
    attn_core: CudaFunction,
    /// attn_core16c, in a CALIB16 build.
    attn_core_calib: Option<CudaFunction>,
    conv_module: CudaFunction,
    advance: CudaFunction,
}

/// What every fp16 step of a layer reads.
pub struct Weights16 {
    shape: Shape,
    att: Scales,
    conv_fill: f32,
    f: Fns16,
    norms: [Norm; 6],
    ff1a: Weight16,
    ff1b: Weight16,
    q: Weight16,
    kv: Weight16,
    out: Weight16,
    pw1: Weight16,
    pw2: Weight16,
    ff2a: Weight16,
    ff2b: Weight16,
    /// 1.0 for each of 2D channels: kv_write16's and the core's channel factors, which the fp16 path has none of.
    ones: Arc<CudaSlice<f32>>,
    wdw: Arc<CudaSlice<f32>>,
    /// The position table [HEADS][pos_table_rows][DK], fp16.
    p16: CudaSlice<u8>,
    /// The position product over every row the graph takes, [pos_rows][D]
    /// fp16, of which the table holds the rows the core reads.
    p_product: CudaSlice<u16>,
    bias_u: Arc<CudaSlice<f32>>,
    bias_v: Arc<CudaSlice<f32>>,
}

/// A layer's nine fp16 products, pinned for one row range.
pub struct Gemms16 {
    t: usize,
    ff1a: lt::Product,
    ff1b: lt::Product,
    q: lt::Product,
    kv: lt::Product,
    out: lt::Product,
    pw1: lt::Product,
    pw2: lt::Product,
    ff2a: lt::Product,
    ff2b: lt::Product,
}

impl Weights16 {
    /// Layer `p`'s fp16 weights at `shape` (its core fp16), with `pos`, the
    /// graph's position encoding [pos rows][D] fp16, through its own product.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        stream: &Arc<CudaStream>,
        kernels: &Arc<CudaModule>,
        harness: &Arc<CudaModule>,
        handle: &lt::Handle,
        p: &Params16,
        shape: Shape,
        pos: &[u16],
        ws: &CudaSlice<u8>,
        held: &mut Held,
        at: &str,
    ) -> Res<Self> {
        if shape.core != Core::Fp16 {
            return Err("the fp16 path's rings and position table are fp16".into());
        }
        for k in ["half_ff1", "half_ff2"] {
            if p.constant(k)? != 0.5 {
                return Err(format!("{k} is not 0.5: layer.cu's res_ln multiplies by 0.5").into());
            }
        }
        let att = Scales {
            x: 1.0,
            pos_in: 1.0,
            p: 1.0,
            q_u: 1.0,
            q_v: 1.0,
            k: 1.0,
            v: 1.0,
            ac: 1.0,
            prob: 1.0,
            ctx: 1.0,
            div: p.constant("div")?,
            fill: p.constant("fill")?,
            fill_after: p.constant("fill_after")?,
        };
        let mut weight = |key: &str, m: usize, k: usize| -> Res<Weight16> {
            let (w, wm, wk) = p.weight(key)?;
            if (wm, wk) != (m, k) {
                return Err(format!("{key} is [{wm}][{wk}], not [{m}][{k}]").into());
            }
            Ok(Weight16 {
                w: held.get(&format!("{at}.w16{key}"), || Ok(w))?,
                m,
                k,
            })
        };
        let ff1a = weight("ff1a", FF, D)?;
        let ff1b = weight("ff1b", D, FF)?;
        let q = weight("q", D, D)?;
        let kv = weight("kv", 2 * D, D)?;
        let out = weight("out", D, D)?;
        let pw1 = weight("pw1", 2 * D, D)?;
        let pw2 = weight("pw2", D, D)?;
        let ff2a = weight("ff2a", FF, D)?;
        let ff2b = weight("ff2b", D, FF)?;
        let wpos = weight("pos", D, D)?;
        let ones = held.get("ones2d", || Ok(vec![1.0f32; 2 * D]))?;
        let mut f32s = |key: &str| -> Res<Arc<CudaSlice<f32>>> {
            held.get(&format!("{at}.16{key}"), || Ok(p.f32s(key)?.0))
        };
        let mut norm = |key: &str| -> Res<Norm> {
            Ok(Norm {
                g: f32s(&format!("g_{key}"))?,
                b: f32s(&format!("b_{key}"))?,
                eps: p.eps(key)?,
            })
        };
        let norms = [
            norm("norm_feed_forward1")?,
            norm("norm_self_att")?,
            norm("norm_conv")?,
            norm("conv_batch_norm")?,
            norm("norm_feed_forward2")?,
            norm("norm_out")?,
        ];
        let f = Fns16 {
            ln_in: kernels.load_function("ln_in16")?,
            swish: kernels.load_function("swish16")?,
            res_ln: [
                kernels.load_function("res_ln16_ff1")?,
                kernels.load_function("res_ln16_att")?,
                kernels.load_function("res_ln16_conv")?,
                kernels.load_function("res_ln16_ff2")?,
            ],
            kv_write: kernels.load_function("kv_write16")?,
            attn_core: kernels.load_function("attn_core16h")?,
            attn_core_calib: kernels.load_function("attn_core16c").ok(),
            conv_module: kernels.load_function("conv_module16")?,
            advance: kernels.load_function("advance")?,
        };

        // The position table, once: the encoding through its fp16 product, laid out by head.
        let pos_rows = shape.pos_rows();
        if pos.len() > pos_rows * D {
            return Err(format!(
                "the position table has {} values, past {pos_rows} rows",
                pos.len()
            )
            .into());
        }
        let mut pos16 = vec![0u16; pos_rows * D];
        pos16[..pos.len()].copy_from_slice(pos);
        let pos16 = stream.clone_htod(&pos16)?;
        let big_p = stream.alloc_zeros::<u16>(pos_rows * D)?;
        let gpos = lt::Product::fp16(
            handle,
            "pos",
            D as u64,
            D as u64,
            pos_rows as u64,
            0,
            false,
            WORKSPACE,
        )?;
        // SAFETY: wpos is D x D, pos16 and big_p pos_rows x D, ws WORKSPACE bytes, all live until the sync below.
        unsafe {
            gpos.run(
                handle,
                gpos.rows(),
                ptr(&wpos.w, stream),
                ptr(&pos16, stream),
                ptr(&big_p, stream),
                ptr(ws, stream),
                stream.cu_stream() as _,
            )?
        };
        let p16 = stream.alloc_zeros::<u8>(HEADS * shape.pos_table_rows() * DK * 2)?;
        pos_table(stream, harness, &big_p, &ones, &p16, 1.0, shape)?;
        stream.synchronize()?;
        Ok(Self {
            shape,
            att,
            conv_fill: p.constant("conv_fill")?,
            f,
            norms,
            ff1a,
            ff1b,
            q,
            kv,
            out,
            pw1,
            pw2,
            ff2a,
            ff2b,
            ones,
            wdw: f32s("wdw")?,
            p16,
            p_product: big_p,
            bias_u: f32s("bias_u")?,
            bias_v: f32s("bias_v")?,
        })
    }

    /// The products pinned for the row range that holds `streams`.
    pub fn gemms(&self, handle: &lt::Handle, ranges: &Ranges, streams: usize) -> Res<Gemms16> {
        let t = self.shape.t;
        let make = |key: &str, w: &Weight16| -> Res<lt::Product> {
            Ok(
                ranges.product(key, Kind::Fp16, w.m, w.k, t, streams, |rows, choice| {
                    lt::Product::fp16_candidate(
                        handle,
                        key,
                        w.m as u64,
                        w.k as u64,
                        rows,
                        0,
                        false,
                        WORKSPACE,
                        choice,
                        lt::SERVED,
                    )
                })?,
            )
        };
        Ok(Gemms16 {
            t,
            ff1a: make("ff1a", &self.ff1a)?,
            ff1b: make("ff1b", &self.ff1b)?,
            q: make("q", &self.q)?,
            kv: make("kv", &self.kv)?,
            out: make("out", &self.out)?,
            pw1: make("pw1", &self.pw1)?,
            pw2: make("pw2", &self.pw2)?,
            ff2a: make("ff2a", &self.ff2a)?,
            ff2b: make("ff2b", &self.ff2b)?,
        })
    }
}

impl Gemms16 {
    /// Every product runs at `rows` step rows.
    pub fn check(&self, handle: &lt::Handle, rows: usize) -> Res<()> {
        let n = (rows * self.t) as u64;
        for g in [
            &self.ff1a, &self.ff1b, &self.q, &self.kv, &self.out, &self.pw1, &self.pw2, &self.ff2a,
            &self.ff2b,
        ] {
            g.check(handle, n)?;
        }
        Ok(())
    }
}

/// An fp16 step's activations, for up to `n` product rows and `kv` K/V product rows.
pub struct Acts16 {
    ff1_in: CudaSlice<u16>,
    h: CudaSlice<u16>,
    act: CudaSlice<u16>,
    o: CudaSlice<u16>,
    add: CudaSlice<u16>,
    att_in: CudaSlice<u16>,
    q: CudaSlice<u16>,
    kv: CudaSlice<u16>,
    ctx: CudaSlice<u16>,
    res2: CudaSlice<u16>,
    pw1_in: CudaSlice<u16>,
    pw1: CudaSlice<u16>,
    pw2_in: CudaSlice<u16>,
    res3: CudaSlice<u16>,
    ff2_in: CudaSlice<u16>,
    ws: CudaSlice<u8>,
}

impl Acts16 {
    pub fn sized(stream: &Arc<CudaStream>, n: usize, kv: usize) -> Res<Self> {
        let z = |len: usize| stream.alloc_zeros::<u16>(len);
        Ok(Self {
            ff1_in: z(n * D)?,
            h: z(n * FF)?,
            act: z(n * FF)?,
            o: z(n * D)?,
            add: z(n * D)?,
            att_in: z(n * D)?,
            q: z(n * D)?,
            kv: z(kv * 2 * D)?,
            ctx: z(n * D)?,
            res2: z(n * D)?,
            pw1_in: z(n * D)?,
            pw1: z(n * 2 * D)?,
            pw2_in: z(n * D)?,
            res3: z(n * D)?,
            ff2_in: z(n * D)?,
            ws: stream.alloc_zeros::<u8>(WORKSPACE)?,
        })
    }

    /// cuBLASLt's workspace.
    pub fn ws(&self) -> &CudaSlice<u8> {
        &self.ws
    }
}

/// Each fp16 kernel's trace buffer, for a TRACE16 build.
pub struct Traces {
    ln_in: CudaSlice<f32>,
    swish: [CudaSlice<f32>; 2],
    res_ln: [CudaSlice<f32>; 4],
    conv: CudaSlice<f32>,
}

impl Traces {
    fn new(stream: &Arc<CudaStream>, n: usize) -> Res<Self> {
        let z = |len: usize| stream.alloc_zeros::<f32>(len);
        Ok(Self {
            ln_in: z(n * D)?,
            swish: [z(2 * n * FF)?, z(2 * n * FF)?],
            res_ln: [z(3 * n * D)?, z(3 * n * D)?, z(3 * n * D)?, z(3 * n * D)?],
            conv: z(6 * n * D)?,
        })
    }
}

/// One fp16 layer's kernels over a step's rows.
impl Weights16 {
    /// The largest magnitude of the position product over every row the
    /// graph takes, as its quantiser reads it: calibration's reading of `p`,
    /// which no audio moves. The rows past them are zero inputs' products.
    pub fn position_max(&self, stream: &Arc<CudaStream>) -> Res<f32> {
        Ok(largest_half(stream.clone_dtoh(&self.p_product)?))
    }
}

/// The largest magnitude of fp16 values as little-endian bytes.
pub fn halves_max(bytes: &[u8]) -> f32 {
    largest_half(
        bytes
            .chunks_exact(2)
            .map(|b| u16::from_le_bytes([b[0], b[1]])),
    )
}

fn largest_half(bits: impl IntoIterator<Item = u16>) -> f32 {
    bits.into_iter()
        .map(|b| crate::half_to_f32(b).abs())
        .fold(0.0, voxasr_model::calibration::larger)
}

/// A layer's roles in calibration's readings,
/// in their slots from the layer's first: kernels/calibrate.cu's and, for
/// q_u to prob, attn_core16c's.
pub const ROLES16: [&str; 21] = [
    "ff1_in", "ff1_act", "ff1_half", "res1", "att_in", "q_u", "q_v", "k", "v", "ac", "prob", "ctx",
    "att_out", "res2", "pw1_in", "pw2_in", "res3", "ff2_in", "ff2_act", "ff2_half", "out",
];

fn slot(role: &str) -> usize {
    ROLES16
        .iter()
        .position(|r| *r == role)
        .expect("one of ROLES16")
}

/// kernels/calibrate.cu's functions.
pub struct CalibFns {
    pub zero: CudaFunction,
    pub absmax: CudaFunction,
    pub absmax_frames: CudaFunction,
}

impl CalibFns {
    pub fn load(module: &Arc<CudaModule>) -> Res<Self> {
        Ok(Self {
            zero: module.load_function("calib_zero")?,
            absmax: module.load_function("calib_absmax16")?,
            absmax_frames: module.load_function("calib_absmax16_frames")?,
        })
    }

    /// The largest magnitude of `x`'s first `n` values, times `scale`, into `out[slot]`.
    pub fn max(
        &self,
        s: &Arc<CudaStream>,
        x: &CudaSlice<u16>,
        n: usize,
        scale: f32,
        out: &CudaSlice<f32>,
        slot: usize,
    ) -> Res<()> {
        let (n32, slot32) = (n as i32, slot as i32);
        // SAFETY: x holds at least n values and out at least slot + 1, both outliving the launch.
        unsafe {
            s.launch_builder(&self.absmax)
                .arg(x)
                .arg(&n32)
                .arg(&scale)
                .arg(out)
                .arg(&slot32)
                .launch(grid(n.div_ceil(NT).min(64), 1, NT))?
        };
        Ok(())
    }

    /// Each of `x`'s first `rows` rows of `width` values: its largest magnitude into `out[slot + row]`.
    pub fn frames(
        &self,
        s: &Arc<CudaStream>,
        x: &CudaSlice<u16>,
        rows: usize,
        width: usize,
        out: &CudaSlice<f32>,
        slot: usize,
    ) -> Res<()> {
        let (w32, slot32) = (width as i32, slot as i32);
        // SAFETY: x holds at least rows * width values and out at least slot + rows, both outliving the launch.
        unsafe {
            s.launch_builder(&self.absmax_frames)
                .arg(x)
                .arg(&w32)
                .arg(out)
                .arg(&slot32)
                .launch(grid(rows, 1, NT))?
        };
        Ok(())
    }

    /// `out`'s first `n` slots to zero.
    pub fn zero(&self, s: &Arc<CudaStream>, out: &CudaSlice<f32>, n: usize) -> Res<()> {
        let n32 = n as i32;
        // SAFETY: out holds at least n values and outlives the launch.
        unsafe {
            s.launch_builder(&self.zero)
                .arg(out)
                .arg(&n32)
                .launch(grid(n.div_ceil(NT).max(1), 1, NT))?
        };
        Ok(())
    }
}

/// Calibration's instrument on one layer's step: `ROLES16` into `out` from
/// slot `at`, and the attention input's largest on each of member 0's new
/// frames from `frames_at`.
pub struct Probe16<'a> {
    pub f: &'a CalibFns,
    pub out: &'a CudaSlice<f32>,
    pub at: usize,
    pub frames_at: usize,
}

pub struct Run16<'a> {
    pub stream: &'a Arc<CudaStream>,
    pub handle: &'a lt::Handle,
    pub w: &'a Weights16,
    pub g: &'a Gemms16,
    pub a: &'a Acts16,
    pub rows: Rows<'a>,
    /// The fp16 kernels' traces, for a TRACE16 build.
    pub traces: Option<&'a Traces>,
    /// The core's, for core_trace.py's copy of layer.cu (VOXASR_TRACE_CORE).
    pub core_trace: Option<&'a CudaSlice<f32>>,
    /// Calibration's readings, in a CALIB16 build.
    pub probe: Option<Probe16<'a>>,
}

impl Run16<'_> {
    fn product(
        &self,
        g: &lt::Product,
        w: &CudaSlice<u16>,
        x: &CudaSlice<u16>,
        out: &CudaSlice<u16>,
        n: usize,
    ) -> Res<()> {
        let s = self.stream;
        // SAFETY: g's shapes are w's and the step's buffers', each sized for at least n rows; all outlive the run.
        unsafe {
            g.run(
                self.handle,
                n as u64,
                ptr(w, s),
                ptr(x, s),
                ptr(out, s),
                ptr(&self.a.ws, s),
                s.cu_stream() as _,
            )?
        };
        Ok(())
    }

    fn ln_in(&self, x: &CudaSlice<u16>, out: &CudaSlice<u16>) -> Res<()> {
        let nm = &self.w.norms[0];
        let mut b = self.stream.launch_builder(&self.w.f.ln_in);
        b.arg(x).arg(out).arg(&*nm.g).arg(&*nm.b).arg(&nm.eps);
        if let Some(t) = self.traces {
            b.arg(&t.ln_in);
        }
        unsafe { b.launch(grid(self.rows.n * self.w.shape.t, 1, NT))? };
        Ok(())
    }

    fn swish(&self, i: usize, h: &CudaSlice<u16>, out: &CudaSlice<u16>) -> Res<()> {
        let n = self.rows.n * self.w.shape.t * FF;
        let n32 = n as i32;
        let mut b = self.stream.launch_builder(&self.w.f.swish);
        b.arg(h).arg(out).arg(&n32);
        if let Some(t) = self.traces {
            b.arg(&t.swish[i]);
        }
        unsafe { b.launch(grid(n.div_ceil(NT * 8), 1, NT))? };
        Ok(())
    }

    fn res_ln(
        &self,
        i: usize,
        g: &CudaSlice<u16>,
        resid: &CudaSlice<u16>,
        sum_out: &CudaSlice<u16>,
        norm: &CudaSlice<u16>,
    ) -> Res<()> {
        let nm = &self.w.norms[[1, 2, 4, 5][i]];
        let mut b = self.stream.launch_builder(&self.w.f.res_ln[i]);
        b.arg(g)
            .arg(resid)
            .arg(sum_out)
            .arg(norm)
            .arg(&*nm.g)
            .arg(&*nm.b)
            .arg(&nm.eps);
        if let Some(t) = self.traces {
            b.arg(&t.res_ln[i]);
        }
        unsafe { b.launch(grid(self.rows.n * self.w.shape.t, 1, NT))? };
        Ok(())
    }

    fn kv_write(
        &self,
        kv: &CudaSlice<u16>,
        kring: u64,
        vring: u64,
        head: &CudaSlice<i32>,
        n: usize,
        p0: usize,
    ) -> Res<()> {
        let (n32, p32, one) = (n as i32, p0 as i32, 1.0f32);
        unsafe {
            self.stream
                .launch_builder(&self.w.f.kv_write)
                .arg(kv)
                .arg(&*self.w.ones)
                .arg(&kring)
                .arg(&vring)
                .arg(self.rows.idx)
                .arg(&self.rows.kv_stride)
                .arg(head)
                .arg(&n32)
                .arg(&p32)
                .arg(&one)
                .arg(&one)
                .launch(grid(n, self.rows.n, 128))?
        };
        Ok(())
    }

    /// The core on `q` and the rings, `p16` its position table.
    fn core(&self, q: &CudaSlice<u16>, p16: &CudaSlice<u8>, ctx: &CudaSlice<u16>) -> Res<()> {
        let (w, r) = (self.w, &self.rows);
        let f = match &self.probe {
            None => &w.f.attn_core,
            Some(_) => {
                w.f.attn_core_calib
                    .as_ref()
                    .ok_or("calibration's readings need a CALIB16 build of layer.cu")?
            }
        };
        let calib_slot = self.probe.as_ref().map(|p| (p.at + slot("q_u")) as i32);
        let mut b = self.stream.launch_builder(f);
        b.arg(q)
            .arg(&*w.ones)
            .arg(&r.kring)
            .arg(&r.vring)
            .arg(p16)
            .arg(&*w.bias_u)
            .arg(&*w.bias_v)
            .arg(r.mask)
            .arg(r.head)
            .arg(r.idx)
            .arg(&r.kv_stride)
            .arg(ctx)
            .arg(&w.att);
        if let Some(t) = self.core_trace {
            b.arg(t);
        }
        if let (Some(p), Some(slot)) = (&self.probe, &calib_slot) {
            b.arg(p.out).arg(slot);
        }
        unsafe { b.launch(grid(HEADS, r.n, 128))? };
        Ok(())
    }

    fn conv(
        &self,
        pw1: &CudaSlice<u16>,
        out: &CudaSlice<u16>,
        dw: Option<&CudaSlice<u16>>,
    ) -> Res<()> {
        let (w, r) = (self.w, &self.rows);
        let nm = &w.norms[3];
        let null = 0u64;
        let mut b = self.stream.launch_builder(&w.f.conv_module);
        b.arg(pw1)
            .arg(r.fmask)
            .arg(&r.cring)
            .arg(r.idx)
            .arg(&r.conv_stride)
            .arg(r.chead)
            .arg(&*w.wdw)
            .arg(&*nm.g)
            .arg(&*nm.b)
            .arg(&nm.eps)
            .arg(&w.conv_fill)
            .arg(out);
        match dw {
            Some(d) => b.arg(d),
            None => b.arg(&null),
        };
        if let Some(t) = self.traces {
            b.arg(&t.conv);
        }
        unsafe { b.launch(grid(r.n, 1, NT))? };
        Ok(())
    }

    /// The step on `x`, [rows][T][D] fp16, into `out`, the rings written and the heads left where they were.
    pub fn step(&self, x: &CudaSlice<u16>, out: &CudaSlice<u16>) -> Res<()> {
        let (w, g, a, r) = (self.w, self.g, self.a, &self.rows);
        let n = r.n * w.shape.t;
        self.ln_in(x, &a.ff1_in)?;
        self.read("ff1_in", &a.ff1_in, D, 1.0)?;
        self.product(&g.ff1a, &w.ff1a.w, &a.ff1_in, &a.h, n)?;
        self.swish(0, &a.h, &a.act)?;
        self.read("ff1_act", &a.act, FF, 1.0)?;
        self.product(&g.ff1b, &w.ff1b.w, &a.act, &a.o, n)?;
        // The graph's quantiser follows its Mul by 0.5, exact in fp16.
        self.read("ff1_half", &a.o, D, 0.5)?;
        self.res_ln(0, &a.o, x, &a.add, &a.att_in)?;
        self.read("res1", &a.add, D, 1.0)?;
        self.read("att_in", &a.att_in, D, 1.0)?;
        if let Some(p) = &self.probe {
            p.f.frames(self.stream, &a.att_in, w.shape.t, D, p.out, p.frames_at)?;
        }
        self.product(&g.q, &w.q.w, &a.att_in, &a.q, n)?;
        self.product(&g.kv, &w.kv.w, &a.att_in, &a.kv, n)?;
        self.kv_write(&a.kv, r.kring, r.vring, r.head, w.shape.t, w.shape.cached)?;
        self.core(&a.q, &w.p16, &a.ctx)?;
        self.read("ctx", &a.ctx, D, 1.0)?;
        self.product(&g.out, &w.out.w, &a.ctx, &a.o, n)?;
        self.read("att_out", &a.o, D, 1.0)?;
        self.res_ln(1, &a.o, &a.add, &a.res2, &a.pw1_in)?;
        self.read("res2", &a.res2, D, 1.0)?;
        self.read("pw1_in", &a.pw1_in, D, 1.0)?;
        self.product(&g.pw1, &w.pw1.w, &a.pw1_in, &a.pw1, n)?;
        self.conv(&a.pw1, &a.pw2_in, None)?;
        self.read("pw2_in", &a.pw2_in, D, 1.0)?;
        self.product(&g.pw2, &w.pw2.w, &a.pw2_in, &a.o, n)?;
        self.res_ln(2, &a.o, &a.res2, &a.res3, &a.ff2_in)?;
        self.read("res3", &a.res3, D, 1.0)?;
        self.read("ff2_in", &a.ff2_in, D, 1.0)?;
        self.product(&g.ff2a, &w.ff2a.w, &a.ff2_in, &a.h, n)?;
        self.swish(1, &a.h, &a.act)?;
        self.read("ff2_act", &a.act, FF, 1.0)?;
        self.product(&g.ff2b, &w.ff2b.w, &a.act, &a.o, n)?;
        self.read("ff2_half", &a.o, D, 0.5)?;
        self.res_ln(3, &a.o, &a.res3, &a.res3, out)?;
        self.read("out", out, D, 1.0)
    }

    /// With a probe, `role`'s reading: member 0's T frames of `width` in `x`, times `scale`.
    fn read(&self, role: &str, x: &CudaSlice<u16>, width: usize, scale: f32) -> Res<()> {
        match &self.probe {
            None => Ok(()),
            Some(p) => p.f.max(
                self.stream,
                x,
                self.w.shape.t * width,
                scale,
                p.out,
                p.at + slot(role),
            ),
        }
    }
}

/// A reference array as the kernels read it: fp16 bits, rounded from fp32 where the references hold fp32.
fn halves(r: &Blob, key: &str) -> Res<(Vec<u16>, Vec<usize>)> {
    match r.f16s(key) {
        Ok(v) => Ok(v),
        Err(_) => {
            let (v, s) = r.f32s(key)?;
            Ok((v.into_iter().map(f32_to_half).collect(), s))
        }
    }
}

/// One fp16 layer over the references' rows, with its own state and activations: the check's harness.
pub struct Layer16 {
    stream: Arc<CudaStream>,
    harness: Arc<CudaModule>,
    handle: lt::Handle,
    rows: usize,
    w: Weights16,
    g: Gemms16,
    kv_cached: lt::Product,
    a: Acts16,
    row_idx: CudaSlice<i32>,
    x16: CudaSlice<u16>,
    kring: CudaSlice<u8>,
    vring: CudaSlice<u8>,
    head: CudaSlice<i32>,
    cring: CudaSlice<u16>,
    chead: CudaSlice<i32>,
    mask: CudaSlice<u8>,
    fmask: CudaSlice<u8>,
    out16: CudaSlice<u16>,
    traces: Option<Traces>,
    core_trace: Option<CudaSlice<f32>>,
}

impl Layer16 {
    /// The layer of `p` on the references, from --kernel's source or the crate's; with `trace`, from a
    /// TRACE16 build of --trace-kernel's copy of it if given, and with VOXASR_TRACE_CORE the core's trace.
    pub fn new(
        ctx: &Arc<CudaContext>,
        a: &Args,
        p: &Params16,
        ranges: &Ranges,
        trace: bool,
        calib: bool,
    ) -> Res<Self> {
        let stream = ctx.new_stream()?;
        let shape = a.shape().with_core(Core::Fp16);
        let (t, frames) = (shape.t, shape.frames());
        let harness = crate::module(ctx, "setup.cu", "", crate::SETUP_CU, a.setup.as_deref())?;
        let header = shape.header()
            + if trace { "#define TRACE16\n" } else { "" }
            + if calib { "#define CALIB16\n" } else { "" };
        let source = match trace {
            true => a.trace_kernel.as_deref().or(a.kernel.as_deref()),
            false => a.kernel.as_deref(),
        };
        let kernels = crate::module(ctx, "layer.cu", &header, crate::LAYER_CU, source)?;
        let r = Blob::open(&a.refs)?;
        let handle = lt::Handle::new()?;
        let (x, xs) = halves(&r, "x")?;
        let rows = xs[0];
        if xs[1..] != [t, D] {
            return Err(format!(
                "the references' x is {xs:?}: R={} steps {t} frames of {D}",
                t - 1
            )
            .into());
        }
        let acts = Acts16::sized(&stream, rows * t, rows * shape.cached.max(t))?;
        let (pos, _) = halves(&r, "pos")?;
        let w = Weights16::new(
            &stream,
            &kernels,
            &harness,
            &handle,
            p,
            shape,
            &pos,
            &acts.ws,
            &mut Held::new(stream.clone()),
            "layer",
        )?;
        let g = w.gemms(&handle, ranges, rows)?;
        g.check(&handle, rows)?;
        let kv_cached = ranges
            .product(
                "kv",
                Kind::Fp16,
                w.kv.m,
                w.kv.k,
                t,
                rows,
                |pinned, choice| {
                    lt::Product::fp16_candidate(
                        &handle,
                        "kv over the cached frames",
                        w.kv.m as u64,
                        w.kv.k as u64,
                        pinned,
                        0,
                        false,
                        WORKSPACE,
                        choice,
                        lt::SERVED,
                    )
                },
            )?
            .running_at(&handle, (rows * shape.cached) as u64)?;
        let (heads, _) = r.i32s("ring_head")?;
        let (cheads, _) = r.i32s("conv_head")?;
        let (conv_cache, cs) = halves(&r, "conv_cache")?;
        if cs != [rows, D, CONV_CACHE] {
            return Err(format!("conv_cache is {cs:?}").into());
        }
        let cring =
            stream.clone_htod(&conv_ring(&conv_cache, &cheads, rows, shape.conv_slots()))?;
        let (mask, _) = r.u8s("mask")?;
        let (fmask, _) = r.u8s("conv_mask")?;
        if fmask.iter().any(|&m| m != 0)
            || mask
                .chunks(frames)
                .any(|q| q[shape.cached..].iter().any(|&m| m != 0))
        {
            return Err(
                "a new frame is masked: layer.cu's masked branches for new frames are untested"
                    .into(),
            );
        }
        let layer =
            Self {
                kring: stream.alloc_zeros::<u8>(rows * frames * D * 2)?,
                vring: stream.alloc_zeros::<u8>(rows * frames * D * 2)?,
                row_idx: stream.clone_htod(&(0..rows as i32).collect::<Vec<i32>>())?,
                head: stream.clone_htod(&heads)?,
                cring,
                chead: stream.clone_htod(&cheads)?,
                mask: stream.clone_htod(&mask)?,
                fmask: stream.clone_htod(&fmask)?,
                x16: stream.clone_htod(&x)?,
                out16: stream.alloc_zeros::<u16>(rows * t * D)?,
                traces: if trace {
                    Some(Traces::new(&stream, rows * t)?)
                } else {
                    None
                },
                core_trace: match std::env::var_os("VOXASR_TRACE_CORE")
                    .filter(|_| trace && a.trace_kernel.is_some())
                {
                    Some(_) => Some(stream.alloc_zeros::<f32>(
                        rows * HEADS * t * (frames * 5 + DK * 2) + rows * t * D,
                    )?),
                    None => None,
                },
                harness,
                handle,
                rows,
                w,
                g,
                kv_cached,
                a: acts,
                stream,
            };
        let (cache, _) = halves(&r, "att_cache")?;
        let cache = layer.stream.clone_htod(&cache)?;
        layer.project_cache(&cache, &layer.kring, &layer.vring)?;
        layer.stream.synchronize()?;
        Ok(layer)
    }

    fn at(&self) -> Run16<'_> {
        let s = &self.stream;
        Run16 {
            stream: s,
            handle: &self.handle,
            w: &self.w,
            g: &self.g,
            a: &self.a,
            rows: Rows {
                n: self.rows,
                idx: &self.row_idx,
                kring: ptr(&self.kring, s),
                vring: ptr(&self.vring, s),
                kv_stride: (self.w.shape.frames() * D * 2) as u64,
                cring: ptr(&self.cring, s),
                conv_stride: (self.w.shape.conv_slots() * D * 2) as u64,
                head: &self.head,
                chead: &self.chead,
                mask: &self.mask,
                fmask: &self.fmask,
            },
            traces: self.traces.as_ref(),
            core_trace: self.core_trace.as_ref(),
            probe: None,
        }
    }

    /// A row's cached attention frames, fp16, through the K/V product into rings at positions 0 to CACHED - 1.
    fn project_cache(
        &self,
        cache: &CudaSlice<u16>,
        kring: &CudaSlice<u8>,
        vring: &CudaSlice<u8>,
    ) -> Res<()> {
        let s = &self.stream;
        let at = self.at();
        at.product(
            &self.kv_cached,
            &self.w.kv.w,
            cache,
            &self.a.kv,
            self.rows * self.w.shape.cached,
        )?;
        at.kv_write(
            &self.a.kv,
            ptr(kring, s),
            ptr(vring, s),
            &self.head,
            self.w.shape.cached,
            0,
        )
    }

    fn step(&self) -> Res<()> {
        self.at().step(&self.x16, &self.out16)?;
        let rows = self.rows as i32;
        unsafe {
            self.stream
                .launch_builder(&self.w.f.advance)
                .arg(&self.head)
                .arg(&self.chead)
                .arg(&rows)
                .launch(grid(self.rows.div_ceil(128), 1, 128))?
        };
        Ok(())
    }
}

fn f32_out(key: &str, v: Vec<f32>, shape: Vec<usize>) -> blob::Out<'_> {
    blob::Out {
        key,
        dtype: "f32",
        shape,
        bytes: blob::le(&v, f32::to_le_bytes),
    }
}

/// One step: the output, the conv cache after it, the attention cache's new frames (attention's input) and
/// the K/V rings' cached positions after it, for tools/cuda/layer16.py layer.
fn write_run(layer: &Layer16, dir: &Path) -> Res<()> {
    let s = &layer.stream;
    let (rows, shape) = (layer.rows, layer.w.shape);
    let (t, slots) = (shape.t, shape.conv_slots());
    layer.step()?;
    s.synchronize()?;
    let heads = s.clone_dtoh(&layer.head)?;
    let cheads = s.clone_dtoh(&layer.chead)?;
    let conv = ring_positions(&s.clone_dtoh(&layer.cring)?, &cheads, slots, CONV_CACHE);
    blob::save(
        dir,
        &[
            f16_out("out", s.clone_dtoh(&layer.out16)?, vec![rows, t, D]),
            f16_out(
                "conv_next",
                swap(&conv, rows, CONV_CACHE, D),
                vec![rows, D, CONV_CACHE],
            ),
            f16_out("att_new", s.clone_dtoh(&layer.a.att_in)?, vec![rows, t, D]),
            ring_out(
                "k_next",
                s.clone_dtoh(&layer.kring)?,
                &heads,
                shape,
                shape.cached,
            ),
            ring_out(
                "v_next",
                s.clone_dtoh(&layer.vring)?,
                &heads,
                shape,
                shape.cached,
            ),
        ],
        serde_json::json!({"rows": rows, "precision": "fp16"}),
    )?;
    eprintln!("wrote {}", dir.display());
    Ok(())
}

/// Each kernel alone on the references' inputs to it: its stored outputs, and from a TRACE16 build each fp16
/// kernel's trace.
fn stages(
    layer: &Layer16,
    refs: &Path,
    probe: Option<Probe16<'_>>,
) -> Res<Vec<blob::Out<'static>>> {
    let s = &layer.stream;
    let (rows, shape) = (layer.rows, layer.w.shape);
    let t = shape.t;
    let n = rows * t;
    let r = Blob::open(refs)?;
    let up = |key: &str| -> Res<CudaSlice<u16>> { Ok(s.clone_htod(&halves(&r, key)?.0)?) };
    let mut at = layer.at();
    at.probe = probe;
    let a = &layer.a;
    let mut outs = Vec::new();
    let mut keep = |key: &'static str, v: &CudaSlice<u16>, shape: Vec<usize>| -> Res<()> {
        outs.push(f16_out(key, s.clone_dtoh(v)?, shape));
        Ok(())
    };
    // ln_in16 on the layer's input.
    let x8 = up("ref32_x8")?;
    at.ln_in(&x8, &a.ff1_in)?;
    keep("ff1_in", &a.ff1_in, vec![rows, t, D])?;
    at.read("ff1_in", &a.ff1_in, D, 1.0)?;
    // swish16 at each FF.
    at.swish(0, &up("ref32_ff1_h")?, &a.act)?;
    keep("ff1_act", &a.act, vec![rows, t, FF])?;
    at.read("ff1_act", &a.act, FF, 1.0)?;
    at.swish(1, &up("ref32_ff2_h")?, &a.act)?;
    keep("ff2_act", &a.act, vec![rows, t, FF])?;
    at.read("ff2_act", &a.act, FF, 1.0)?;
    // The products' outputs, the references' own: the halves after them, and the attention's.
    let ff1_out = up("ref32_ff1_out")?;
    at.read("ff1_half", &ff1_out, D, 0.5)?;
    at.read("ff2_half", &up("ref32_ff2_out")?, D, 0.5)?;
    at.read("att_out", &up("ref32_att_out")?, D, 1.0)?;
    // res_ln16 at its four places.
    at.res_ln(0, &ff1_out, &x8, &a.add, &a.att_in)?;
    keep("add", &a.add, vec![rows, t, D])?;
    keep("att_in", &a.att_in, vec![rows, t, D])?;
    at.read("res1", &a.add, D, 1.0)?;
    at.read("att_in", &a.att_in, D, 1.0)?;
    if let Some(p) = &at.probe {
        p.f.frames(s, &a.att_in, t, D, p.out, p.frames_at)?;
    }
    at.res_ln(
        1,
        &up("ref32_att_out")?,
        &up("ref32_add")?,
        &a.res2,
        &a.pw1_in,
    )?;
    keep("res2", &a.res2, vec![rows, t, D])?;
    keep("pw1_in", &a.pw1_in, vec![rows, t, D])?;
    at.read("res2", &a.res2, D, 1.0)?;
    at.read("pw1_in", &a.pw1_in, D, 1.0)?;
    // The pointwise conv's output is [rows][D][T] in the graph: the kernel reads [rows][T][D].
    let pw2 = halves(&r, "ref32_pw2_out")?.0;
    at.res_ln(
        2,
        &s.clone_htod(&swap(&pw2, rows, D, t))?,
        &up("ref32_res2")?,
        &a.res3,
        &a.ff2_in,
    )?;
    keep("res3", &a.res3, vec![rows, t, D])?;
    keep("ff2_in", &a.ff2_in, vec![rows, t, D])?;
    at.read("res3", &a.res3, D, 1.0)?;
    at.read("ff2_in", &a.ff2_in, D, 1.0)?;
    let out = s.alloc_zeros::<u16>(n * D)?;
    at.res_ln(3, &up("ref32_ff2_out")?, &up("ref32_res3")?, &a.o, &out)?;
    keep("out", &out, vec![rows, t, D])?;
    at.read("out", &out, D, 1.0)?;
    // conv_module16 on the first pointwise conv's output, [rows][2D][T] in the graph.
    let pw1 = halves(&r, "ref32_pw1_out")?.0;
    let dw = s.alloc_zeros::<u16>(n * D)?;
    at.conv(
        &s.clone_htod(&swap(&pw1, rows, 2 * D, t))?,
        &a.pw2_in,
        Some(&dw),
    )?;
    keep("pw2_in", &a.pw2_in, vec![rows, t, D])?;
    keep("dw_out", &dw, vec![rows, t, D])?;
    at.read("pw2_in", &a.pw2_in, D, 1.0)?;
    // The core on the references' projections: K and V over every frame into the rings.
    let kv: Vec<u16> = {
        let (k, ks) = halves(&r, "ref32_k")?;
        let (v, _) = halves(&r, "ref32_v")?;
        let frames = ks[1];
        (0..rows * frames)
            .flat_map(|i| {
                k[i * D..][..D]
                    .iter()
                    .chain(&v[i * D..][..D])
                    .copied()
                    .collect::<Vec<u16>>()
            })
            .collect()
    };
    let frames = shape.frames();
    let kv = s.clone_htod(&kv)?;
    at.kv_write(&kv, at.rows.kring, at.rows.vring, &layer.head, frames, 0)?;
    // Its position table from the references' own position product, as the FP8 stages take ref8's.
    let (pos, _) = halves(&r, "ref32_pos")?;
    let mut big = vec![0u16; shape.pos_rows() * D];
    big[..pos.len()].copy_from_slice(&pos);
    let p16 = s.alloc_zeros::<u8>(HEADS * shape.pos_table_rows() * DK * 2)?;
    pos_table(
        s,
        &layer.harness,
        &s.clone_htod(&big)?,
        &layer.w.ones,
        &p16,
        1.0,
        shape,
    )?;
    at.core(&up("ref32_q")?, &p16, &a.ctx)?;
    keep("att_ctx", &a.ctx, vec![rows, t, D])?;
    at.read("ctx", &a.ctx, D, 1.0)?;
    s.synchronize()?;
    let Some(traces) = layer.traces.as_ref() else {
        return Ok(outs);
    };
    outs.push(f32_out(
        "t_ln_in16",
        s.clone_dtoh(&traces.ln_in)?,
        vec![1, rows, t, D],
    ));
    outs.push(f32_out(
        "t_ff1_swish16",
        s.clone_dtoh(&traces.swish[0])?,
        vec![2, rows, t, FF],
    ));
    outs.push(f32_out(
        "t_ff2_swish16",
        s.clone_dtoh(&traces.swish[1])?,
        vec![2, rows, t, FF],
    ));
    for (i, key) in [
        "t_res_ln16_ff1",
        "t_res_ln16_att",
        "t_res_ln16_conv",
        "t_res_ln16_ff2",
    ]
    .into_iter()
    .enumerate()
    {
        outs.push(f32_out(
            key,
            s.clone_dtoh(&traces.res_ln[i])?,
            vec![3, rows, t, D],
        ));
    }
    outs.push(f32_out(
        "t_conv_module16",
        s.clone_dtoh(&traces.conv)?,
        vec![6, rows, t, D],
    ));
    if let Some(ct) = &layer.core_trace {
        let all = s.clone_dtoh(ct)?;
        let cut = rows * HEADS * t * (frames * 5 + DK * 2);
        outs.push(f32_out(
            "core_trace",
            all[..rows * HEADS * t * frames * 5].to_vec(),
            vec![rows, HEADS, t, frames, 5],
        ));
        outs.push(f32_out("core_ctx", all[cut..].to_vec(), vec![rows, t, D]));
    }
    Ok(outs)
}

/// The stages from the shipped build and the traced one: every stored output the same bits in both, the
/// traced run's outputs and traces written.
fn write_stages(
    ctx: &Arc<CudaContext>,
    a: &Args,
    p: &Params16,
    ranges: &Ranges,
    dir: &Path,
) -> Res<()> {
    let plain = stages(
        &Layer16::new(ctx, a, p, ranges, false, false)?,
        &a.refs,
        None,
    )?;
    let traced_layer = Layer16::new(ctx, a, p, ranges, true, false)?;
    let traced = stages(&traced_layer, &a.refs, None)?;
    let mut differ = Vec::new();
    for o in &plain {
        let t = traced
            .iter()
            .find(|x| x.key == o.key)
            .ok_or_else(|| format!("{} is not in the traced run", o.key))?;
        let n = o
            .bytes
            .chunks(2)
            .zip(t.bytes.chunks(2))
            .filter(|(x, y)| x != y)
            .count();
        if n > 0 {
            differ.push(format!("{}: {n} elements", o.key));
        }
    }
    if !differ.is_empty() {
        return Err(format!(
            "the traced build's stored outputs are not the shipped build's: {differ:?}"
        )
        .into());
    }
    eprintln!(
        "each of the {} stored outputs the same bits from the shipped build and the traced one",
        plain.len()
    );
    blob::save(
        dir,
        &traced,
        serde_json::json!({"rows": traced_layer.rows, "precision": "fp16"}),
    )?;
    eprintln!("wrote {}", dir.display());
    Ok(())
}

/// Calibration's instrument on the stages:
/// every stored output of the CALIB16 build the same bits as the shipped
/// build's, and its readings of member 0's roles beside them, `calib`
/// (`ROLES16`, then the attention input's largest on each new frame), for
/// tools/cuda/calib_check.py to hold to the stored outputs and the core's
/// float64 reading.
fn write_readings(
    ctx: &Arc<CudaContext>,
    a: &Args,
    p: &Params16,
    ranges: &Ranges,
    dir: &Path,
) -> Res<()> {
    let plain = stages(
        &Layer16::new(ctx, a, p, ranges, false, false)?,
        &a.refs,
        None,
    )?;
    let layer = Layer16::new(ctx, a, p, ranges, false, true)?;
    let s = &layer.stream;
    let f = CalibFns::load(&crate::module(
        ctx,
        "calibrate.cu",
        "",
        crate::CALIBRATE_CU,
        None,
    )?)?;
    let t = layer.w.shape.t;
    let out = s.alloc_zeros::<f32>(ROLES16.len() + t)?;
    let probe = Probe16 {
        f: &f,
        out: &out,
        at: 0,
        frames_at: ROLES16.len(),
    };
    let read = stages(&layer, &a.refs, Some(probe))?;
    let differ: Vec<String> = plain
        .iter()
        .filter(|o| {
            read.iter()
                .find(|x| x.key == o.key)
                .is_none_or(|x| x.bytes != o.bytes)
        })
        .map(|o| o.key.to_owned())
        .collect();
    if !differ.is_empty() {
        return Err(format!(
            "the CALIB16 build's stored outputs are not the shipped build's: {differ:?}"
        )
        .into());
    }
    eprintln!(
        "each of the {} stored outputs the same bits from the shipped build and the CALIB16 one",
        plain.len()
    );
    let mut outs = read;
    outs.push(f32_out(
        "calib",
        s.clone_dtoh(&out)?,
        vec![ROLES16.len() + t],
    ));
    outs.push(f32_out("calib_p", vec![layer.w.position_max(s)?], vec![1]));
    blob::save(
        dir,
        &outs,
        serde_json::json!({"rows": layer.rows, "precision": "fp16", "roles": ROLES16}),
    )?;
    eprintln!("wrote {}", dir.display());
    Ok(())
}

pub fn main(ctx: &Arc<CudaContext>, a: &Args) -> Res<()> {
    let ParamsFrom::Package { dir, .. } = &a.params else {
        return Err("layer16 commands take --package: the fp16 runtime file".into());
    };
    let package = crate::Opened::open_at(dir, voxasr_model::Precision::Fp16)?;
    let p = Params16 {
        rt: &package.runtime,
        layer: a.layer.ok_or("--layer")?,
    };
    let ranges = Ranges::of(ctx, a.shape().ms(), voxasr_model::Precision::Fp16)?;
    let (major, minor) = crate::nvrtc_version()?;
    eprintln!(
        "fp16 layer; NVRTC {major}.{minor}; {}; {}",
        loaded_libraries(),
        ranges
    );
    let out = a.out.as_deref().ok_or("--out")?;
    match a.cmd.as_str() {
        "layer16-run" => write_run(&Layer16::new(ctx, a, &p, &ranges, false, false)?, out),
        "layer16-stages" => write_stages(ctx, a, &p, &ranges, out),
        "layer16-readings" => write_readings(ctx, a, &p, &ranges, out),
        c => Err(format!("unknown command {c}").into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A NaN half anywhere reads NaN, for calibration to refuse.
    #[test]
    fn the_largest_half_keeps_a_nan() {
        let bytes = |h: &[f32]| -> Vec<u8> {
            h.iter()
                .flat_map(|&v| crate::f32_to_half(v).to_le_bytes())
                .collect()
        };
        assert_eq!(halves_max(&bytes(&[1.0, -3.0, 2.0])), 3.0);
        for at in 0..3 {
            let mut h = [1.0, -3.0, 2.0];
            h[at] = f32::NAN;
            assert!(halves_max(&bytes(&h)).is_nan(), "a NaN at {at}");
        }
    }
}

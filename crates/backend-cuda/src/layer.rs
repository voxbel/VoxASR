//! One whole encoder layer (kernels/layer.cu) around cuBLASLt's FP8
//! products, on tools/cuda/layer_reference.py's references, its parameters
//! from a package's runtime file or the trial's directories (params.rs).
//!
//!   voxasr-cuda-check layer-run    COMMON --out DIR
//!   voxasr-cuda-check layer-stages COMMON --out DIR
//!   voxasr-cuda-check layer-time   COMMON [--flush] [--iters N]
//!   voxasr-cuda-check layer-quant  COMMON
//!
//! COMMON is the parameters (--package DIR --right R --layer L, or --params
//! DIR), --refs DIR, and [--kernel layer.cu] [--setup setup.cu] in place of
//! the crate's.
//! `layer-run` writes one step's output, the conv cache, the attention
//! cache's two new frames, the K/V rings after the step and the rings our
//! K/V path makes from ref8's next attention cache. `layer-stages` runs each
//! kernel alone on ref8's own inputs to it (every channel factor 1) and
//! writes what tools/layer_ref.py compares.

use std::path::Path;
use std::sync::Arc;

use cudarc::driver::sys::{CUevent_flags, CUgraphInstantiate_flags, CUstreamCaptureMode};
use cudarc::driver::{CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, PushKernelArg};

use crate::held::Held;
use crate::params::Params;
use crate::ranges::{Kind, Ranges};
use crate::{
    Args, Blob, CONV_CACHE, Core, D, DK, FP16_NAN, HEADS, ParamsFrom, Res, Scales, Shape, TO_F16,
    WORKSPACE, blob, grid, loaded_libraries, lt, median, ptr,
};

pub(crate) const FF: usize = 4096;
pub(crate) const NT: usize = 256;

/// The step's phases, for the per-phase times; attn_core8 is attn_core16
/// for an fp16 core.
const PHASES: [&str; 20] = [
    "ln_in",
    "ff1a gemm",
    "ff1 swish",
    "ff1b gemm",
    "res_ln ff1",
    "q gemm",
    "kv gemm",
    "kv_write",
    "attn_core8",
    "out gemm",
    "res_ln att",
    "pw1 gemm",
    "conv_module",
    "pw2 gemm",
    "res_ln conv",
    "ff2a gemm",
    "ff2 swish",
    "ff2b gemm",
    "res_ln ff2",
    "advance",
];

pub(crate) struct Norm {
    pub(crate) g: Arc<CudaSlice<f32>>,
    pub(crate) b: Arc<CudaSlice<f32>>,
    pub(crate) eps: f32,
}

/// An FP8 product's weights [m][k], the per-channel factors its consumer
/// applies, and the device scales cuBLASLt reads: the smallest channel scale
/// (at `lw`, in `_least`) and its input's (at `sx`). The weights, factors and
/// smallest scale are every lookahead's; the input's scale is its own.
struct Weight {
    w: Arc<CudaSlice<u8>>,
    f: Arc<CudaSlice<f32>>,
    _least: Arc<CudaSlice<f32>>,
    m: usize,
    k: usize,
    lw: u64,
    sx: u64,
}

struct Sc {
    x_in: f32,
    ff1_in: f32,
    ff1_act: f32,
    ff1_half: f32,
    res1: f32,
    att_out: f32,
    res2: f32,
    pw1_in: f32,
    pw2_in: f32,
    res3: f32,
    ff2_in: f32,
    ff2_act: f32,
    ff2_half: f32,
    conv_fill: f32,
}

struct Fns {
    ln_in: CudaFunction,
    swish_q: CudaFunction,
    res_ln: [CudaFunction; 4],
    /// kv_write and attn_core8, or their fp16 twins for an fp16 core.
    kv_write: CudaFunction,
    attn_core: CudaFunction,
    conv_module: CudaFunction,
    advance: CudaFunction,
    quant: CudaFunction,
    dequant: CudaFunction,
    /// The quantiser against QuantizeLinear's division, in kernels that have it.
    q8_check: Option<CudaFunction>,
}

/// What every step of a layer reads: its weights, scales, norms, position
/// table and kernels, at its lookahead's shape.
pub struct Weights {
    shape: Shape,
    att: Scales,
    sc: Sc,
    f: Fns,
    norms: [Norm; 6],
    ff1a: Weight,
    ff1b: Weight,
    q: Weight,
    kv: Weight,
    out: Weight,
    pw1: Weight,
    pw2: Weight,
    ff2a: Weight,
    ff2b: Weight,
    /// A device 1.0, cuBLASLt's D scale.
    one: u64,
    wdw: Arc<CudaSlice<f32>>,
    p8: CudaSlice<u8>,
    bias_u: Arc<CudaSlice<f32>>,
    bias_v: Arc<CudaSlice<f32>>,
    _scales: Vec<CudaSlice<f32>>,
}

/// A layer's nine products, pinned for one row range; `t` product rows a step row.
pub struct Gemms {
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

impl Weights {
    /// Layer `params`' weights at `shape`, with `pos`, the graph's position
    /// table [2 FRAMES - 1][D] fp16, through its own product. Its weights,
    /// channel factors, norms and biases come from `held` under `at`, the
    /// layer's name, uploaded there the first time.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        stream: &Arc<CudaStream>,
        kernels: &Arc<CudaModule>,
        harness: &Arc<CudaModule>,
        handle: &lt::Handle,
        params: &dyn Params,
        shape: Shape,
        pos: &[u16],
        ws: &CudaSlice<u8>,
        held: &mut Held,
        at: &str,
    ) -> Res<Self> {
        let p = params;
        let s = |k: &str| -> Res<f32> { Ok(p.attr(&["scales", k])? as f32) };
        let fp8 = shape.core == Core::Fp8;
        // The FP8 core's own quantisers; an fp16 core has none and reads none.
        let sc8 = |k: &str| -> Res<f32> { if fp8 { s(k) } else { Ok(1.0) } };
        let att = Scales {
            x: s("x")?,
            pos_in: s("pos_in")?,
            p: sc8("p")?,
            q_u: sc8("q_u")?,
            q_v: sc8("q_v")?,
            k: sc8("k")?,
            v: sc8("v")?,
            ac: sc8("ac")?,
            prob: sc8("prob")?,
            ctx: s("ctx")?,
            div: p.attr(&["div"])? as f32,
            fill: p.attr(&["fill"])? as f32,
            fill_after: p.attr(&["fill_after"])? as f32,
        };
        let sc = Sc {
            x_in: s("x_in")?,
            ff1_in: s("ff1_in")?,
            ff1_act: s("ff1_act")?,
            ff1_half: s("ff1_half")?,
            res1: s("res1")?,
            att_out: s("att_out")?,
            res2: s("res2")?,
            pw1_in: s("pw1_in")?,
            pw2_in: s("pw2_in")?,
            res3: s("res3")?,
            ff2_in: s("ff2_in")?,
            ff2_act: s("ff2_act")?,
            ff2_half: s("ff2_half")?,
            conv_fill: p.attr(&["conv_fill"])? as f32,
        };
        for (k, want) in [("half_ff1", 0.5), ("half_ff2", 0.5)] {
            if p.attr(&[k])? != want {
                return Err(
                    format!("{k} is not {want}: layer.cu's res_ln multiplies by 0.5").into(),
                );
            }
        }
        // Each product's smallest channel scale goes to cuBLASLt with its
        // input's scale; the consumer applies f[o] = scale[o] / smallest.
        let mut bufs = Vec::new();
        let mut scale_ptr = |v: f32| -> Res<u64> {
            let b = stream.clone_htod(&[v])?;
            let at = ptr(&b, stream);
            bufs.push(b);
            Ok(at)
        };
        let one = scale_ptr(1.0)?;
        let mut weight = |key: &str, m: usize, k: usize, s_in: f32| -> Res<Weight> {
            let (sw, _) = p.f32s(&format!("s{key}"))?;
            if sw.len() != m {
                return Err(format!("s{key} has {} channels, not {m}", sw.len()).into());
            }
            let least = sw.iter().cloned().fold(f32::MAX, f32::min);
            let f = held.get(&format!("{at}.f{key}"), || {
                Ok(sw.iter().map(|v| v / least).collect())
            })?;
            let least = held.get(&format!("{at}.least{key}"), || Ok(vec![least]))?;
            Ok(Weight {
                w: held.get(&format!("{at}.w{key}"), || Ok(p.u8s(&format!("w{key}"))?.0))?,
                f,
                lw: ptr(&least, stream),
                _least: least,
                m,
                k,
                sx: scale_ptr(s_in)?,
            })
        };
        let ff1a = weight("ff1a", FF, D, sc.ff1_in)?;
        let ff1b = weight("ff1b", D, FF, sc.ff1_act)?;
        let q = weight("q", D, D, att.x)?;
        let kv = weight("kv", 2 * D, D, att.x)?;
        let out = weight("out", D, D, att.ctx)?;
        let pw1 = weight("pw1", 2 * D, D, sc.pw1_in)?;
        let pw2 = weight("pw2", D, D, sc.pw2_in)?;
        let ff2a = weight("ff2a", FF, D, sc.ff2_in)?;
        let ff2b = weight("ff2b", D, FF, sc.ff2_act)?;
        let (lpos, fpos) = {
            let (spos, _) = p.f32s("spos")?;
            let least = spos.iter().cloned().fold(f32::MAX, f32::min);
            (least, spos.iter().map(|v| v / least).collect::<Vec<f32>>())
        };
        let (b_lpos, b_spin) = (scale_ptr(lpos)?, scale_ptr(att.pos_in)?);

        let mut f32s = |key: &str| -> Res<Arc<CudaSlice<f32>>> {
            held.get(&format!("{at}.{key}"), || Ok(p.f32s(key)?.0))
        };
        let mut norm = |key: &str| -> Res<Norm> {
            Ok(Norm {
                g: f32s(&format!("g_{key}"))?,
                b: f32s(&format!("b_{key}"))?,
                eps: p.attr(&["eps", key])? as f32,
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
        let f = Fns {
            ln_in: kernels.load_function("ln_in")?,
            swish_q: kernels.load_function("swish_q")?,
            res_ln: [
                kernels.load_function("res_ln_ff1")?,
                kernels.load_function("res_ln_att")?,
                kernels.load_function("res_ln_conv")?,
                kernels.load_function("res_ln_ff2")?,
            ],
            kv_write: kernels.load_function(if fp8 { "kv_write" } else { "kv_write16" })?,
            attn_core: kernels.load_function(if fp8 { "attn_core8" } else { "attn_core16" })?,
            conv_module: kernels.load_function("conv_module")?,
            advance: kernels.load_function("advance")?,
            quant: harness.load_function("quant")?,
            dequant: harness.load_function("dequant")?,
            q8_check: kernels.load_function("q8_check").ok(),
        };

        // The position table, once (main.rs, Block::new).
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
        let pos8 = stream.alloc_zeros::<u8>(pos_rows * D)?;
        quant(stream, &f.quant, &pos16, &pos8, pos_rows * D, att.pos_in)?;
        let wpos = stream.clone_htod(&p.u8s("wpos")?.0)?;
        let big_p = stream.alloc_zeros::<u16>(pos_rows * D)?;
        let gpos = lt::Product::fp8(
            handle,
            "pos",
            D as u64,
            D as u64,
            pos_rows as u64,
            TO_F16,
            b_lpos,
            b_spin,
            one,
            WORKSPACE,
        )?;
        // SAFETY: wpos is D x D, pos8 and big_p pos_rows x D, ws WORKSPACE bytes, all live until the sync below.
        unsafe {
            gpos.run(
                handle,
                gpos.rows(),
                ptr(&wpos, stream),
                ptr(&pos8, stream),
                ptr(&big_p, stream),
                ptr(ws, stream),
                stream.cu_stream() as _,
            )?
        };
        let fpos = stream.clone_htod(&fpos)?;
        let p8 = stream
            .alloc_zeros::<u8>(HEADS * shape.pos_table_rows() * DK * shape.core.kv_bytes())?;
        pos_table(stream, harness, &big_p, &fpos, &p8, att.p, shape)?;
        stream.synchronize()?;
        Ok(Self {
            shape,
            att,
            sc,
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
            one,
            wdw: f32s("wdw")?,
            p8,
            bias_u: f32s("bias_u")?,
            bias_v: f32s("bias_v")?,
            _scales: bufs,
        })
    }

    /// The products pinned for the row range that holds `streams`.
    pub fn gemms(&self, handle: &lt::Handle, ranges: &Ranges, streams: usize) -> Res<Gemms> {
        let t = self.shape.t;
        let make = |key: &str, w: &Weight| -> Res<lt::Product> {
            Ok(
                ranges.product(key, Kind::Fp8, w.m, w.k, t, streams, |rows, choice| {
                    lt::Product::fp8_candidate(
                        handle,
                        key,
                        w.m as u64,
                        w.k as u64,
                        rows,
                        TO_F16,
                        w.lw,
                        w.sx,
                        self.one,
                        WORKSPACE,
                        choice,
                        lt::SERVED,
                    )
                })?,
            )
        };
        Ok(Gemms {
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

impl Gemms {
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

/// A step's activations, for up to `rows` step rows of `shape`; an encoder's
/// layers share one. `kv_frames` is the most frames a row the K/V product writes.
pub struct Acts {
    ff1_in8: CudaSlice<u8>,
    h16: CudaSlice<u16>,
    act8: CudaSlice<u8>,
    o16: CudaSlice<u16>,
    add16: CudaSlice<u16>,
    att_in8: CudaSlice<u8>,
    q16: CudaSlice<u16>,
    kv16: CudaSlice<u16>,
    ctx8: CudaSlice<u8>,
    res2_16: CudaSlice<u16>,
    pw1_in8: CudaSlice<u8>,
    pw1_16: CudaSlice<u16>,
    pw2_in8: CudaSlice<u8>,
    res3_16: CudaSlice<u16>,
    ff2_in8: CudaSlice<u8>,
    ws: CudaSlice<u8>,
}

impl Acts {
    /// cuBLASLt's workspace.
    pub fn ws(&self) -> &CudaSlice<u8> {
        &self.ws
    }

    pub fn new(stream: &Arc<CudaStream>, rows: usize, shape: Shape, kv_frames: usize) -> Res<Self> {
        let (n, kv) = Self::sizes(rows, shape, kv_frames);
        Self::sized(stream, n, kv)
    }

    /// The product rows `rows` step rows of `shape` take, and the K/V
    /// product's, which writes `kv_frames` a row.
    pub fn sizes(rows: usize, shape: Shape, kv_frames: usize) -> (usize, usize) {
        (rows * shape.t, rows * kv_frames.max(shape.t))
    }

    /// For `n` product rows and `kv` K/V product rows: the largest of
    /// several groups' sizes, so their steps share one.
    pub fn sized(stream: &Arc<CudaStream>, n: usize, kv: usize) -> Res<Self> {
        Ok(Self {
            ff1_in8: stream.alloc_zeros::<u8>(n * D)?,
            h16: stream.alloc_zeros::<u16>(n * FF)?,
            act8: stream.alloc_zeros::<u8>(n * FF)?,
            o16: stream.alloc_zeros::<u16>(n * D)?,
            add16: stream.alloc_zeros::<u16>(n * D)?,
            att_in8: stream.alloc_zeros::<u8>(n * D)?,
            q16: stream.alloc_zeros::<u16>(n * D)?,
            kv16: stream.alloc_zeros::<u16>(kv * 2 * D)?,
            ctx8: stream.alloc_zeros::<u8>(n * D)?,
            res2_16: stream.alloc_zeros::<u16>(n * D)?,
            pw1_in8: stream.alloc_zeros::<u8>(n * D)?,
            pw1_16: stream.alloc_zeros::<u16>(n * 2 * D)?,
            pw2_in8: stream.alloc_zeros::<u8>(n * D)?,
            res3_16: stream.alloc_zeros::<u16>(n * D)?,
            ff2_in8: stream.alloc_zeros::<u8>(n * D)?,
            ws: stream.alloc_zeros::<u8>(WORKSPACE)?,
        })
    }
}

/// Where a step's state is: each step row's state row, the rings with their
/// row strides in bytes, and the step rows' ring heads and masks.
#[derive(Clone, Copy)]
pub struct Rows<'a> {
    pub n: usize,
    pub idx: &'a CudaSlice<i32>,
    pub kring: u64,
    pub vring: u64,
    pub kv_stride: u64,
    pub cring: u64,
    pub conv_stride: u64,
    pub head: &'a CudaSlice<i32>,
    pub chead: &'a CudaSlice<i32>,
    pub mask: &'a CudaSlice<u8>,
    pub fmask: &'a CudaSlice<u8>,
}

/// One layer's kernels over a step's rows.
pub struct Run<'a> {
    pub stream: &'a Arc<CudaStream>,
    pub handle: &'a lt::Handle,
    pub w: &'a Weights,
    pub g: &'a Gemms,
    pub a: &'a Acts,
    pub rows: Rows<'a>,
    /// With VOXASR_TRACE_CORE set, the attention core's values in
    /// tools/core_trace.py's regions (its SLOTS), for its kernel, which takes
    /// them as its last argument.
    pub trace: Option<&'a CudaSlice<f32>>,
}

impl Run<'_> {
    /// `g` on `w` and `x` into `out`, at `n` product rows.
    fn product(
        &self,
        g: &lt::Product,
        w: &CudaSlice<u8>,
        x: &CudaSlice<u8>,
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

    #[allow(clippy::too_many_arguments)]
    fn kv_write(
        &self,
        kv16: &CudaSlice<u16>,
        f: &CudaSlice<f32>,
        kring: u64,
        vring: u64,
        head: &CudaSlice<i32>,
        n: usize,
        p0: usize,
    ) -> Res<()> {
        let (n32, p32) = (n as i32, p0 as i32);
        let w = self.w;
        unsafe {
            self.stream
                .launch_builder(&w.f.kv_write)
                .arg(kv16)
                .arg(f)
                .arg(&kring)
                .arg(&vring)
                .arg(self.rows.idx)
                .arg(&self.rows.kv_stride)
                .arg(head)
                .arg(&n32)
                .arg(&p32)
                .arg(&w.att.k)
                .arg(&w.att.v)
                .launch(grid(n, self.rows.n, 128))?
        };
        Ok(())
    }

    fn ln_in(&self, x: &CudaSlice<u16>, out8: &CudaSlice<u8>) -> Res<()> {
        let w = self.w;
        let nm = &w.norms[0];
        unsafe {
            self.stream
                .launch_builder(&w.f.ln_in)
                .arg(x)
                .arg(out8)
                .arg(&*nm.g)
                .arg(&*nm.b)
                .arg(&nm.eps)
                .arg(&w.sc.x_in)
                .arg(&w.sc.ff1_in)
                .launch(grid(self.rows.n * self.w.shape.t, 1, NT))?
        };
        Ok(())
    }

    fn swish(
        &self,
        h16: &CudaSlice<u16>,
        f: &CudaSlice<f32>,
        out8: &CudaSlice<u8>,
        s: f32,
    ) -> Res<()> {
        let n = (self.rows.n * self.w.shape.t * FF) as i32;
        let width = FF as i32;
        unsafe {
            self.stream
                .launch_builder(&self.w.f.swish_q)
                .arg(h16)
                .arg(f)
                .arg(out8)
                .arg(&n)
                .arg(&width)
                .arg(&s)
                .launch(grid(
                    (self.rows.n * self.w.shape.t * FF).div_ceil(NT * 8),
                    1,
                    NT,
                ))?
        };
        Ok(())
    }

    /// res_ln at place `i` (FF1, ATT, CONV, FF2 in layer.cu): `norm8` gets
    /// the norm's FP8 bytes, or for FF2 `norm16` its fp16 output.
    #[allow(clippy::too_many_arguments)]
    fn res_ln(
        &self,
        i: usize,
        g: &CudaSlice<u16>,
        f: &CudaSlice<f32>,
        resid: &CudaSlice<u16>,
        sum_out: &CudaSlice<u16>,
        norm8: &CudaSlice<u8>,
        norm16: &CudaSlice<u16>,
    ) -> Res<()> {
        let w = self.w;
        let sc = &w.sc;
        let (nm, s_branch, s_sum, s_norm) = match i {
            0 => (&w.norms[1], sc.ff1_half, sc.res1, w.att.x),
            1 => (&w.norms[2], sc.att_out, sc.res2, sc.pw1_in),
            2 => (&w.norms[4], 1.0, sc.res3, sc.ff2_in),
            _ => (&w.norms[5], sc.ff2_half, 1.0, 1.0),
        };
        unsafe {
            self.stream
                .launch_builder(&w.f.res_ln[i])
                .arg(g)
                .arg(f)
                .arg(resid)
                .arg(sum_out)
                .arg(norm8)
                .arg(norm16)
                .arg(&*nm.g)
                .arg(&*nm.b)
                .arg(&nm.eps)
                .arg(&s_branch)
                .arg(&s_sum)
                .arg(&s_norm)
                .launch(grid(self.rows.n * self.w.shape.t, 1, NT))?
        };
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn core(
        &self,
        q16: &CudaSlice<u16>,
        fq: &CudaSlice<f32>,
        kring: u64,
        vring: u64,
        p8: &CudaSlice<u8>,
        head: &CudaSlice<i32>,
        ctx8: &CudaSlice<u8>,
    ) -> Res<()> {
        let w = self.w;
        let mut b = self.stream.launch_builder(&w.f.attn_core);
        b.arg(q16)
            .arg(fq)
            .arg(&kring)
            .arg(&vring)
            .arg(p8)
            .arg(&*w.bias_u)
            .arg(&*w.bias_v)
            .arg(self.rows.mask)
            .arg(head)
            .arg(self.rows.idx)
            .arg(&self.rows.kv_stride)
            .arg(ctx8)
            .arg(&w.att);
        if let Some(t) = self.trace {
            b.arg(t);
        }
        unsafe { b.launch(grid(HEADS, self.rows.n, 128))? };
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn conv(
        &self,
        pw1_16: &CudaSlice<u16>,
        f: &CudaSlice<f32>,
        cring: u64,
        chead: &CudaSlice<i32>,
        out8: &CudaSlice<u8>,
        dw: Option<&CudaSlice<u16>>,
    ) -> Res<()> {
        let w = self.w;
        let nm = &w.norms[3];
        let null = 0u64;
        let mut b = self.stream.launch_builder(&w.f.conv_module);
        b.arg(pw1_16)
            .arg(f)
            .arg(self.rows.fmask)
            .arg(&cring)
            .arg(self.rows.idx)
            .arg(&self.rows.conv_stride)
            .arg(chead)
            .arg(&*w.wdw)
            .arg(&*nm.g)
            .arg(&*nm.b)
            .arg(&nm.eps)
            .arg(&w.sc.conv_fill)
            .arg(&w.sc.pw2_in)
            .arg(out8);
        match dw {
            Some(d) => b.arg(d),
            None => b.arg(&null),
        };
        unsafe { b.launch(grid(self.rows.n, 1, NT))? };
        Ok(())
    }

    /// The step on `x`, [rows][T][D] fp16, into `out`, the rings and the
    /// heads left where they were: the encoder's layers share one row's
    /// heads, which move once a step.
    pub fn step(
        &self,
        x: &CudaSlice<u16>,
        out: &CudaSlice<u16>,
        mark: &mut dyn FnMut(usize) -> Res<()>,
    ) -> Res<()> {
        let (w, g, a, r) = (self.w, self.g, self.a, &self.rows);
        let n = r.n * w.shape.t;
        let none16 = &a.o16;
        let none8 = &a.ctx8;
        mark(0)?;
        self.ln_in(x, &a.ff1_in8)?;
        mark(1)?;
        self.product(&g.ff1a, &w.ff1a.w, &a.ff1_in8, &a.h16, n)?;
        mark(2)?;
        self.swish(&a.h16, &w.ff1a.f, &a.act8, w.sc.ff1_act)?;
        mark(3)?;
        self.product(&g.ff1b, &w.ff1b.w, &a.act8, &a.o16, n)?;
        mark(4)?;
        self.res_ln(0, &a.o16, &w.ff1b.f, x, &a.add16, &a.att_in8, none16)?;
        mark(5)?;
        self.product(&g.q, &w.q.w, &a.att_in8, &a.q16, n)?;
        mark(6)?;
        self.product(&g.kv, &w.kv.w, &a.att_in8, &a.kv16, n)?;
        mark(7)?;
        self.kv_write(
            &a.kv16,
            &w.kv.f,
            r.kring,
            r.vring,
            r.head,
            w.shape.t,
            w.shape.cached,
        )?;
        mark(8)?;
        self.core(&a.q16, &w.q.f, r.kring, r.vring, &w.p8, r.head, &a.ctx8)?;
        mark(9)?;
        self.product(&g.out, &w.out.w, &a.ctx8, &a.o16, n)?;
        mark(10)?;
        self.res_ln(
            1, &a.o16, &w.out.f, &a.add16, &a.res2_16, &a.pw1_in8, none16,
        )?;
        mark(11)?;
        self.product(&g.pw1, &w.pw1.w, &a.pw1_in8, &a.pw1_16, n)?;
        mark(12)?;
        self.conv(&a.pw1_16, &w.pw1.f, r.cring, r.chead, &a.pw2_in8, None)?;
        mark(13)?;
        self.product(&g.pw2, &w.pw2.w, &a.pw2_in8, &a.o16, n)?;
        mark(14)?;
        self.res_ln(
            2, &a.o16, &w.pw2.f, &a.res2_16, &a.res3_16, &a.ff2_in8, none16,
        )?;
        mark(15)?;
        self.product(&g.ff2a, &w.ff2a.w, &a.ff2_in8, &a.h16, n)?;
        mark(16)?;
        self.swish(&a.h16, &w.ff2a.f, &a.act8, w.sc.ff2_act)?;
        mark(17)?;
        self.product(&g.ff2b, &w.ff2b.w, &a.act8, &a.o16, n)?;
        mark(18)?;
        self.res_ln(3, &a.o16, &w.ff2b.f, &a.res3_16, none16, none8, out)?;
        mark(19)
    }

    fn dequant(&self, src: &CudaSlice<u8>, n: usize, s: f32) -> Res<Vec<u16>> {
        let dst = self.stream.alloc_zeros::<u16>(n)?;
        let n32 = n as i32;
        unsafe {
            self.stream
                .launch_builder(&self.w.f.dequant)
                .arg(src)
                .arg(&dst)
                .arg(&n32)
                .arg(&s)
                .launch(grid(n.div_ceil(256), 1, 256))?
        };
        Ok(self.stream.clone_dtoh(&dst)?)
    }
}

/// One layer over references' rows, with its own state and activations:
/// the kernel trial's harness.
pub struct Layer {
    stream: Arc<CudaStream>,
    harness: Arc<CudaModule>,
    handle: lt::Handle,
    rows: usize,
    w: Weights,
    g: Gemms,
    /// The K/V product over a row's cached frames, for building rings.
    kv_cached: lt::Product,
    a: Acts,
    /// Each row's own index: these rings hold one row a step row.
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
    trace: Option<CudaSlice<f32>>,
}

impl Layer {
    pub fn new(
        ctx: &Arc<CudaContext>,
        a: &Args,
        params: &dyn Params,
        ranges: &Ranges,
    ) -> Res<Self> {
        Self::with(ctx, a, params, &a.refs, ctx.new_stream()?, ranges)
    }

    /// The layer whose parameters and references are `params` and `refs`,
    /// on `stream`: the encoder's layers share one, so a step's are ordered
    /// and one CUDA graph can hold them.
    pub fn with(
        ctx: &Arc<CudaContext>,
        a: &Args,
        params: &dyn Params,
        refs: &Path,
        stream: Arc<CudaStream>,
        ranges: &Ranges,
    ) -> Res<Self> {
        // The core is FP8 where the layer's graph quantises it (the runtime
        // file has its scales), fp16 where it does not.
        let core = Core::of(1, |_, role| params.attr(&["scales", role]).is_ok())?;
        let shape = a.shape().with_core(core);
        let (t, frames) = (shape.t, shape.frames());
        let harness = crate::module(ctx, "setup.cu", "", crate::SETUP_CU, a.setup.as_deref())?;
        let kernels = crate::module(
            ctx,
            "layer.cu",
            &shape.header(),
            crate::LAYER_CU,
            a.kernel.as_deref(),
        )?;
        let r = Blob::open(refs)?;
        let handle = lt::Handle::new()?;
        let (x, xs) = r.f16s("x")?;
        let rows = xs[0];
        if xs[1..] != [t, D] {
            return Err(format!(
                "the references' x is {xs:?}: R={} steps {t} frames of {D}",
                t - 1
            )
            .into());
        }
        let acts = Acts::new(&stream, rows, shape, shape.cached)?;
        let (pos, _) = r.f16s("pos")?;
        let w = Weights::new(
            &stream,
            &kernels,
            &harness,
            &handle,
            params,
            shape,
            &pos,
            &acts.ws,
            &mut Held::new(stream.clone()),
            "layer",
        )?;
        let g = w.gemms(&handle, ranges, rows)?;
        g.check(&handle, rows)?;
        // The step's own K/V algorithm: the projected cache must equal the
        // step's product two frames at a time, byte for byte.
        let kv_cached = ranges
            .product(
                "kv",
                Kind::Fp8,
                w.kv.m,
                w.kv.k,
                t,
                rows,
                |pinned, choice| {
                    lt::Product::fp8_candidate(
                        &handle,
                        "kv over the cached frames",
                        w.kv.m as u64,
                        w.kv.k as u64,
                        pinned,
                        TO_F16,
                        w.kv.lw,
                        w.kv.sx,
                        w.one,
                        WORKSPACE,
                        choice,
                        lt::SERVED,
                    )
                },
            )?
            .running_at(&handle, (rows * shape.cached) as u64)?;

        let (heads, _) = r.i32s("ring_head")?;
        let (cheads, _) = r.i32s("conv_head")?;
        let (conv_cache, cs) = r.f16s("conv_cache")?;
        if cs != [rows, D, CONV_CACHE] {
            return Err(format!("conv_cache is {cs:?}").into());
        }
        let cring =
            stream.clone_htod(&conv_ring(&conv_cache, &cheads, rows, shape.conv_slots()))?;
        let (mask, _) = r.u8s("mask")?;
        let (fmask, _) = r.u8s("conv_mask")?;
        // The server passes every window whole (backend-ort fills `length` with the window), so no new
        // frame is ever masked and layer.cu's masked branches for new frames are untested: refuse them.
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
                kring: stream.alloc_zeros::<u8>(rows * frames * D * shape.core.kv_bytes())?,
                vring: stream.alloc_zeros::<u8>(rows * frames * D * shape.core.kv_bytes())?,
                row_idx: stream.clone_htod(&(0..rows as i32).collect::<Vec<i32>>())?,
                head: stream.clone_htod(&heads)?,
                cring,
                chead: stream.clone_htod(&cheads)?,
                mask: stream.clone_htod(&mask)?,
                fmask: stream.clone_htod(&fmask)?,
                x16: stream.clone_htod(&x)?,
                out16: stream.alloc_zeros::<u16>(rows * t * D)?,
                trace: match std::env::var_os("VOXASR_TRACE_CORE") {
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
        // The K/V rings: our K/V path over each row's cached frames.
        let (cache, _) = r.f16s("att_cache")?;
        let cache = layer.stream.clone_htod(&cache)?;
        layer.project_cache(&cache, &layer.head, &layer.kring, &layer.vring)?;
        layer.stream.synchronize()?;
        Ok(layer)
    }

    /// The layer's kernels over its own rows, state and activations.
    fn at(&self) -> Run<'_> {
        let s = &self.stream;
        Run {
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
                kv_stride: (self.w.shape.frames() * D * self.w.shape.core.kv_bytes()) as u64,
                cring: ptr(&self.cring, s),
                conv_stride: (self.w.shape.conv_slots() * D * 2) as u64,
                head: &self.head,
                chead: &self.chead,
                mask: &self.mask,
                fmask: &self.fmask,
            },
            trace: self.trace.as_ref(),
        }
    }

    /// A row's cached attention frames (fp16, through attention's input
    /// quantiser) through the K/V product into rings at positions 0..69.
    fn project_cache(
        &self,
        cache: &CudaSlice<u16>,
        head: &CudaSlice<i32>,
        kring: &CudaSlice<u8>,
        vring: &CudaSlice<u8>,
    ) -> Res<()> {
        let s = &self.stream;
        let count = self.rows * self.w.shape.cached * D;
        let in8 = s.alloc_zeros::<u8>(count)?;
        quant(s, &self.w.f.quant, cache, &in8, count, self.w.att.x)?;
        let at = self.at();
        at.product(
            &self.kv_cached,
            &self.w.kv.w,
            &in8,
            &self.a.kv16,
            self.rows * self.w.shape.cached,
        )?;
        at.kv_write(
            &self.a.kv16,
            &self.w.kv.f,
            ptr(kring, s),
            ptr(vring, s),
            head,
            self.w.shape.cached,
            0,
        )
    }

    pub fn step(&self, mark: &mut dyn FnMut(usize) -> Res<()>) -> Res<()> {
        self.step_from(&self.x16, mark)
    }

    pub fn out(&self) -> &CudaSlice<u16> {
        &self.out16
    }

    pub fn input(&self) -> &CudaSlice<u16> {
        &self.x16
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn shape(&self) -> Shape {
        self.w.shape
    }

    /// The step on `x` as the layer's input, [rows][T][D] fp16: the layer
    /// before's `out16` in the encoder. Each layer of the trial has its own
    /// heads, and moves them.
    pub fn step_from(&self, x: &CudaSlice<u16>, mark: &mut dyn FnMut(usize) -> Res<()>) -> Res<()> {
        self.at().step(x, &self.out16, mark)?;
        let rows = self.rows as i32;
        unsafe {
            self.stream
                .launch_builder(&self.w.f.advance)
                .arg(&self.head)
                .arg(&self.chead)
                .arg(&rows)
                .launch(grid(self.rows.div_ceil(128), 1, 128))?
        };
        mark(20)
    }

    fn dequant(&self, src: &CudaSlice<u8>, n: usize, s: f32) -> Res<Vec<u16>> {
        self.at().dequant(src, n, s)
    }
}

fn quant(
    s: &CudaStream,
    f: &CudaFunction,
    src: &CudaSlice<u16>,
    dst: &CudaSlice<u8>,
    n: usize,
    sc: f32,
) -> Res<()> {
    let n32 = n as i32;
    unsafe {
        s.launch_builder(f)
            .arg(src)
            .arg(dst)
            .arg(&n32)
            .arg(&sc)
            .launch(grid(n.div_ceil(256), 1, 256))?
    };
    Ok(())
}

pub(crate) fn pos_table(
    s: &CudaStream,
    harness: &Arc<CudaModule>,
    big_p: &CudaSlice<u16>,
    f: &CudaSlice<f32>,
    p8: &CudaSlice<u8>,
    sp: f32,
    shape: Shape,
) -> Res<()> {
    let g = grid(HEADS, shape.pos_table_rows(), DK);
    match shape.core {
        Core::Fp8 => {
            let k = harness.load_function("pos_table")?;
            unsafe {
                s.launch_builder(&k)
                    .arg(big_p)
                    .arg(f)
                    .arg(p8)
                    .arg(&sp)
                    .launch(g)?
            };
        }
        Core::Fp16 => {
            let k = harness.load_function("pos_table16")?;
            unsafe { s.launch_builder(&k).arg(big_p).arg(f).arg(p8).launch(g)? };
        }
    }
    Ok(())
}

/// The conv cache [row][channel][8] (the graph's layout) as a ring of
/// `slots` slots [row][slot][channel], position p in slot (chead + p) %
/// `slots`; the step's free slots NaN, so reading one before writing it shows.
pub(crate) fn conv_ring(cache: &[u16], cheads: &[i32], rows: usize, slots: usize) -> Vec<u16> {
    let mut ring = vec![FP16_NAN; rows * slots * D];
    for (r, &h) in cheads.iter().enumerate() {
        for p in 0..CONV_CACHE {
            let slot = (h as usize + p) % slots;
            for c in 0..D {
                ring[(r * slots + slot) * D + c] = cache[(r * D + c) * CONV_CACHE + p];
            }
        }
    }
    ring
}

/// A ring's `n` positions from each row's head, in time order: [row][n][D].
pub(crate) fn ring_positions<V: Copy + Default>(
    ring: &[V],
    heads: &[i32],
    slots: usize,
    n: usize,
) -> Vec<V> {
    let rows = heads.len();
    let mut out = vec![V::default(); rows * n * D];
    for (r, &h) in heads.iter().enumerate() {
        for p in 0..n {
            let slot = (h as usize + p) % slots;
            out[(r * n + p) * D..][..D].copy_from_slice(&ring[(r * slots + slot) * D..][..D]);
        }
    }
    out
}

/// A ring's bytes as its elements' bits: FP8 bytes, or fp16 values.
pub(crate) fn ring_elements(bytes: Vec<u8>, core: Core) -> Vec<u16> {
    match core {
        Core::Fp8 => bytes.into_iter().map(u16::from).collect(),
        Core::Fp16 => bytes
            .chunks_exact(2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
            .collect(),
    }
}

/// `n` positions of a K or V ring from each row's head, as `key`: FP8 bytes,
/// or fp16 for an fp16 core.
pub(crate) fn ring_out<'a>(
    key: &'a str,
    bytes: Vec<u8>,
    heads: &[i32],
    shape: Shape,
    n: usize,
) -> blob::Out<'a> {
    let at = ring_positions(&ring_elements(bytes, shape.core), heads, shape.frames(), n);
    let dims = vec![heads.len(), n, D];
    match shape.core {
        Core::Fp8 => u8_out(key, at.into_iter().map(|v| v as u8).collect(), dims),
        Core::Fp16 => f16_out(key, at, dims),
    }
}

/// [row][a][b] to [row][b][a].
pub(crate) fn swap<V: Copy + Default>(v: &[V], rows: usize, a: usize, b: usize) -> Vec<V> {
    let mut out = vec![V::default(); v.len()];
    for r in 0..rows {
        for i in 0..a {
            for j in 0..b {
                out[(r * b + j) * a + i] = v[(r * a + i) * b + j];
            }
        }
    }
    out
}

pub(crate) fn f16_out(key: &str, v: Vec<u16>, shape: Vec<usize>) -> blob::Out<'_> {
    blob::Out {
        key,
        dtype: "f16",
        shape,
        bytes: blob::le(&v, u16::to_le_bytes),
    }
}

fn u8_out(key: &str, v: Vec<u8>, shape: Vec<usize>) -> blob::Out<'_> {
    blob::Out {
        key,
        dtype: "u8",
        shape,
        bytes: v,
    }
}

fn write_run(layer: &Layer, refs: &Path, dir: &Path) -> Res<()> {
    let s = &layer.stream;
    let rows = layer.rows;
    let shape = layer.w.shape;
    let (t, frames, slots) = (shape.t, shape.frames(), shape.conv_slots());
    layer.step(&mut |_| Ok(()))?;
    s.synchronize()?;
    let heads = s.clone_dtoh(&layer.head)?;
    let cheads = s.clone_dtoh(&layer.chead)?;
    let out = s.clone_dtoh(&layer.out16)?;
    let conv = ring_positions(&s.clone_dtoh(&layer.cring)?, &cheads, slots, CONV_CACHE);
    let conv = swap(&conv, rows, CONV_CACHE, D);
    let att_new = layer.dequant(&layer.a.att_in8, rows * t * D, layer.w.att.x)?;
    let e = shape.core.kv_bytes();
    let k_next = ring_out(
        "k_next",
        s.clone_dtoh(&layer.kring)?,
        &heads,
        shape,
        shape.cached,
    );
    let v_next = ring_out(
        "v_next",
        s.clone_dtoh(&layer.vring)?,
        &heads,
        shape,
        shape.cached,
    );
    // Our K/V path over ref8's next attention cache, at the next step's heads.
    let r = Blob::open(refs)?;
    let next = s.clone_htod(&r.f16s("ref8_att_next")?.0)?;
    let (kr, vr) = (
        s.alloc_zeros::<u8>(rows * frames * D * e)?,
        s.alloc_zeros::<u8>(rows * frames * D * e)?,
    );
    layer.project_cache(&next, &layer.head, &kr, &vr)?;
    let k_reproj = ring_out("k_reproj", s.clone_dtoh(&kr)?, &heads, shape, shape.cached);
    let v_reproj = ring_out("v_reproj", s.clone_dtoh(&vr)?, &heads, shape, shape.cached);
    // The same frames through the step's own product, two at a time, as a stream's
    // frames reach the ring: the cache's product must give the same bytes.
    let next8 = s.alloc_zeros::<u8>(rows * shape.cached * D)?;
    quant(
        s,
        &layer.w.f.quant,
        &next,
        &next8,
        rows * shape.cached * D,
        layer.w.att.x,
    )?;
    let next8 = s.clone_dtoh(&next8)?;
    let (kp, vp) = (
        s.alloc_zeros::<u8>(rows * frames * D * e)?,
        s.alloc_zeros::<u8>(rows * frames * D * e)?,
    );
    if !shape.cached.is_multiple_of(t) {
        return Err(format!(
            "the cache's {} frames are no whole number of steps of {t}",
            shape.cached
        )
        .into());
    }
    for pair in 0..shape.cached / t {
        let two: Vec<u8> = (0..rows)
            .flat_map(|row| next8[(row * shape.cached + pair * t) * D..][..t * D].to_vec())
            .collect();
        let two = s.clone_htod(&two)?;
        layer
            .at()
            .product(&layer.g.kv, &layer.w.kv.w, &two, &layer.a.kv16, rows * t)?;
        layer.at().kv_write(
            &layer.a.kv16,
            &layer.w.kv.f,
            ptr(&kp, s),
            ptr(&vp, s),
            &layer.head,
            t,
            pair * t,
        )?;
    }
    let k_pairs = ring_out("k_pairs", s.clone_dtoh(&kp)?, &heads, shape, shape.cached);
    let v_pairs = ring_out("v_pairs", s.clone_dtoh(&vp)?, &heads, shape, shape.cached);
    blob::save(
        dir,
        &[
            f16_out("out", out, vec![rows, t, D]),
            f16_out("conv_next", conv, vec![rows, D, CONV_CACHE]),
            f16_out("att_new", att_new, vec![rows, t, D]),
            k_next,
            v_next,
            k_reproj,
            v_reproj,
            k_pairs,
            v_pairs,
        ],
        serde_json::json!({"rows": rows}),
    )?;
    eprintln!("wrote {}", dir.display());
    Ok(())
}

/// Each kernel alone on ref8's own inputs to it, every channel factor 1.
fn write_stages(layer: &Layer, refs: &Path, dir: &Path) -> Res<()> {
    let s = &layer.stream;
    let rows = layer.rows;
    let shape = layer.w.shape;
    let (t, frames, slots, pos_rows) = (
        shape.t,
        shape.frames(),
        shape.conv_slots(),
        shape.pos_rows(),
    );
    let r = Blob::open(refs)?;
    let up16 = |k: &str| -> Res<CudaSlice<u16>> { Ok(s.clone_htod(&r.f16s(k)?.0)?) };
    let ones = |n: usize| -> Res<CudaSlice<f32>> { Ok(s.clone_htod(&vec![1f32; n])?) };
    let (tok, d) = (rows * t, D);
    let mut outs = Vec::new();
    let mut traced = Vec::new();

    let b8 = s.alloc_zeros::<u8>(tok * d)?;
    let s16 = s.alloc_zeros::<u16>(tok * d)?;
    let n16 = s.alloc_zeros::<u16>(tok * d)?;
    layer.at().ln_in(&layer.x16, &b8)?;
    outs.push((
        "ff1_in",
        layer.dequant(&b8, tok * d, layer.w.sc.ff1_in)?,
        vec![rows, t, d],
    ));

    let a8 = s.alloc_zeros::<u8>(tok * FF)?;
    for (key, src, sc) in [
        ("ff1_act", "ref8_ff1_h", layer.w.sc.ff1_act),
        ("ff2_act", "ref8_ff2_h", layer.w.sc.ff2_act),
    ] {
        layer.at().swish(&up16(src)?, &ones(FF)?, &a8, sc)?;
        outs.push((key, layer.dequant(&a8, tok * FF, sc)?, vec![rows, t, FF]));
    }

    layer.at().res_ln(
        0,
        &up16("ref8_ff1_out")?,
        &ones(d)?,
        &layer.x16,
        &s16,
        &b8,
        &n16,
    )?;
    outs.push(("add", s.clone_dtoh(&s16)?, vec![rows, t, d]));
    outs.push((
        "att_in",
        layer.dequant(&b8, tok * d, layer.w.att.x)?,
        vec![rows, t, d],
    ));

    // K and V: all 72 of ref8's frames into fresh rings at each row's head,
    // the new frames' through the same kernel at positions CACHED and on.
    let (k, _) = r.f16s("ref8_k")?;
    let (v, _) = r.f16s("ref8_v")?;
    let mut kv = vec![0u16; rows * frames * 2 * d];
    for i in 0..rows * frames {
        kv[i * 2 * d..][..d].copy_from_slice(&k[i * d..][..d]);
        kv[i * 2 * d + d..][..d].copy_from_slice(&v[i * d..][..d]);
    }
    let kv = s.clone_htod(&kv)?;
    let e = shape.core.kv_bytes();
    let (kr, vr) = (
        s.alloc_zeros::<u8>(rows * frames * d * e)?,
        s.alloc_zeros::<u8>(rows * frames * d * e)?,
    );
    layer.at().kv_write(
        &kv,
        &ones(2 * d)?,
        ptr(&kr, s),
        ptr(&vr, s),
        &layer.head,
        frames,
        0,
    )?;
    let heads = s.clone_dtoh(&layer.head)?;
    let all = |b: Vec<u8>| ring_positions(&ring_elements(b, shape.core), &heads, frames, frames);
    let (k_all, v_all) = (all(s.clone_dtoh(&kr)?), all(s.clone_dtoh(&vr)?));
    let new = |all: &[u16]| -> Vec<u16> {
        (0..rows)
            .flat_map(|row| all[(row * frames + shape.cached) * d..][..t * d].to_vec())
            .collect()
    };
    // FP8 bytes through their quantisers' scales, or the fp16 values as they are.
    let deq = |b: Vec<u16>, sc: f32| -> Res<Vec<u16>> {
        match shape.core {
            Core::Fp8 => {
                let bytes: Vec<u8> = b.iter().map(|&v| v as u8).collect();
                layer.dequant(&s.clone_htod(&bytes)?, bytes.len(), sc)
            }
            Core::Fp16 => Ok(b),
        }
    };
    outs.push(("k8", deq(new(&k_all), layer.w.att.k)?, vec![rows, t, d]));
    outs.push(("v8", deq(new(&v_all), layer.w.att.v)?, vec![rows, t, d]));

    // The core on ref8's projections: its Q, the rings above, its position table.
    let (pos, _) = r.f16s("ref8_pos")?;
    let mut big = vec![0u16; pos_rows * d];
    big[..pos.len()].copy_from_slice(&pos);
    let p8 = s.alloc_zeros::<u8>(HEADS * shape.pos_table_rows() * DK * e)?;
    pos_table(
        s,
        &layer.harness,
        &s.clone_htod(&big)?,
        &ones(d)?,
        &p8,
        layer.w.att.p,
        shape,
    )?;
    let c8 = s.alloc_zeros::<u8>(tok * d)?;
    layer.at().core(
        &up16("ref8_q")?,
        &ones(d)?,
        ptr(&kr, s),
        ptr(&vr, s),
        &p8,
        &layer.head,
        &c8,
    )?;
    outs.push((
        "att_ctx",
        layer.dequant(&c8, tok * d, layer.w.att.ctx)?,
        vec![rows, t, d],
    ));
    if let Some(tr) = &layer.trace {
        let v = s.clone_dtoh(tr)?;
        let (scores, rest) = v.split_at(rows * HEADS * t * frames * 5);
        let (q, sums) = rest.split_at(rows * HEADS * t * DK * 2);
        traced = vec![
            blob::Out {
                key: "core_trace",
                dtype: "f32",
                shape: vec![rows, HEADS, t, frames, 5],
                bytes: blob::le(scores, f32::to_le_bytes),
            },
            blob::Out {
                key: "core_q",
                dtype: "f32",
                shape: vec![rows, HEADS, t, DK, 2],
                bytes: blob::le(q, f32::to_le_bytes),
            },
            blob::Out {
                key: "core_ctx",
                dtype: "f32",
                shape: vec![rows, t, D],
                bytes: blob::le(sums, f32::to_le_bytes),
            },
        ];
    }

    layer.at().res_ln(
        1,
        &up16("ref8_att_out")?,
        &ones(d)?,
        &up16("ref8_add")?,
        &s16,
        &b8,
        &n16,
    )?;
    outs.push(("res2", s.clone_dtoh(&s16)?, vec![rows, t, d]));
    outs.push((
        "pw1_in",
        layer.dequant(&b8, tok * d, layer.w.sc.pw1_in)?,
        vec![rows, t, d],
    ));

    // The conv module on ref8's first product ([row][channel][frame] in the
    // graph), into a fresh ring.
    let (pw1, _) = r.f16s("ref8_pw1_out")?;
    let pw1 = s.clone_htod(&swap(&pw1, rows, 2 * d, t))?;
    let (cache, _) = r.f16s("conv_cache")?;
    let cheads = s.clone_dtoh(&layer.chead)?;
    let cring = s.clone_htod(&conv_ring(&cache, &cheads, rows, slots))?;
    let dw = s.alloc_zeros::<u16>(tok * d)?;
    layer.at().conv(
        &pw1,
        &ones(2 * d)?,
        ptr(&cring, s),
        &layer.chead,
        &b8,
        Some(&dw),
    )?;
    let ring = ring_positions(&s.clone_dtoh(&cring)?, &cheads, slots, slots);
    let glu: Vec<u16> = (0..rows)
        .flat_map(|row| ring[(row * slots + CONV_CACHE) * d..][..t * d].to_vec())
        .collect();
    let next: Vec<u16> = (0..rows)
        .flat_map(|row| ring[(row * slots + t) * d..][..CONV_CACHE * d].to_vec())
        .collect();
    outs.push(("glu", swap(&glu, rows, t, d), vec![rows, d, t]));
    outs.push((
        "conv_next",
        swap(&next, rows, CONV_CACHE, d),
        vec![rows, d, CONV_CACHE],
    ));
    outs.push((
        "dw_out",
        swap(&s.clone_dtoh(&dw)?, rows, t, d),
        vec![rows, d, t],
    ));
    outs.push((
        "pw2_in",
        layer.dequant(&b8, tok * d, layer.w.sc.pw2_in)?,
        vec![rows, t, d],
    ));

    let (pw2, _) = r.f16s("ref8_pw2_out")?;
    let pw2 = s.clone_htod(&swap(&pw2, rows, d, t))?;
    layer
        .at()
        .res_ln(2, &pw2, &ones(d)?, &up16("ref8_res2")?, &s16, &b8, &n16)?;
    outs.push(("res3", s.clone_dtoh(&s16)?, vec![rows, t, d]));
    outs.push((
        "ff2_in",
        layer.dequant(&b8, tok * d, layer.w.sc.ff2_in)?,
        vec![rows, t, d],
    ));

    layer.at().res_ln(
        3,
        &up16("ref8_ff2_out")?,
        &ones(d)?,
        &up16("ref8_res3")?,
        &s16,
        &b8,
        &n16,
    )?;
    outs.push(("out", s.clone_dtoh(&n16)?, vec![rows, t, d]));
    s.synchronize()?;

    let mut arrays: Vec<blob::Out> = outs
        .into_iter()
        .map(|(k, v, shape)| f16_out(k, v, shape))
        .collect();
    arrays.extend(traced);
    blob::save(dir, &arrays, serde_json::json!({"rows": rows}))?;
    eprintln!("wrote {}", dir.display());
    Ok(())
}

/// The step's GPU time: launched one by one and as a CUDA graph, warm L2;
/// each phase's share; or, with `flush`, each step after a 256 MB read.
fn time(ctx: &Arc<CudaContext>, layer: &Layer, iters: usize, flush: bool) -> Res<()> {
    let s = &layer.stream;
    let timing = Some(CUevent_flags::CU_EVENT_DEFAULT);
    let events: Vec<_> = (0..=PHASES.len())
        .map(|_| ctx.new_event(timing))
        .collect::<Result<_, _>>()?;
    let mut phase = [0f64; PHASES.len()];
    let fmt = |v: &[f64]| {
        format!(
            "{:.4} ms (min {:.4}, max {:.4})",
            median(v.to_vec()),
            v.iter().cloned().fold(f64::MAX, f64::min),
            v.iter().cloned().fold(0.0, f64::max)
        )
    };
    let parts = |phase: &[f64], n: usize| -> String {
        PHASES
            .iter()
            .zip(phase)
            .map(|(p, t)| format!("{p} {:.4}", t / n as f64))
            .collect::<Vec<_>>()
            .join(", ")
    };
    if flush {
        let fl = layer.harness.load_function("flush")?;
        let words: u64 = (256 << 20) / 16;
        let buf = s.alloc_zeros::<u8>((words * 16) as usize)?;
        let sink = s.alloc_zeros::<u32>(1)?;
        let mut steps = Vec::with_capacity(iters);
        for i in 0..iters + 50 {
            unsafe {
                s.launch_builder(&fl)
                    .arg(&buf)
                    .arg(&words)
                    .arg(&sink)
                    .launch(grid(1024, 1, 256))?
            };
            layer.step(&mut |i| Ok(events[i].record(s)?))?;
            events[PHASES.len()].synchronize()?;
            if i < 50 {
                continue;
            }
            steps.push(events[0].elapsed_ms(&events[PHASES.len()])? as f64);
            for (i, p) in phase.iter_mut().enumerate() {
                *p += events[i].elapsed_ms(&events[i + 1])? as f64;
            }
        }
        println!(
            "step, L2 flushed before each: {:.4} ms median, {:.4} mean, of {iters}",
            median(steps.clone()),
            steps.iter().sum::<f64>() / iters as f64
        );
        println!("phases (ms, mean): {}", parts(&phase, iters));
        return Ok(());
    }
    for _ in 0..50 {
        layer.step(&mut |_| Ok(()))?;
    }
    let mut launched = Vec::new();
    for _ in 0..5 {
        let e0 = s.record_event(timing)?;
        for _ in 0..iters {
            layer.step(&mut |_| Ok(()))?;
        }
        let e1 = s.record_event(timing)?;
        e1.synchronize()?;
        launched.push(e0.elapsed_ms(&e1)? as f64 / iters as f64);
    }
    s.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
    layer.step(&mut |_| Ok(()))?;
    let graph = s
        .end_capture(CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)?
        .ok_or("empty capture")?;
    graph.upload()?;
    for _ in 0..50 {
        graph.launch()?;
    }
    let mut graphed = Vec::new();
    for _ in 0..5 {
        let e0 = s.record_event(timing)?;
        for _ in 0..iters {
            graph.launch()?;
        }
        let e1 = s.record_event(timing)?;
        e1.synchronize()?;
        graphed.push(e0.elapsed_ms(&e1)? as f64 / iters as f64);
    }
    for _ in 0..iters {
        layer.step(&mut |i| Ok(events[i].record(s)?))?;
        events[PHASES.len()].synchronize()?;
        for (i, p) in phase.iter_mut().enumerate() {
            *p += events[i].elapsed_ms(&events[i + 1])? as f64;
        }
    }
    println!(
        "step, launched: {} per step, median of 5 x {iters}",
        fmt(&launched)
    );
    println!(
        "step, CUDA graph: {} per step, median of 5 x {iters}",
        fmt(&graphed)
    );
    println!(
        "phases (ms, each alone between events): {}",
        parts(&phase, iters)
    );
    Ok(())
}

/// e4m3's value for code `c` (0x7f, NaN, excluded by the caller).
fn e4m3(c: u8) -> f32 {
    let (e, m) = (((c >> 3) & 0xf) as i32, (c & 7) as f32);
    let v = if e == 0 {
        m / 8.0 * 2f32.powi(-6)
    } else {
        (1.0 + m / 8.0) * 2f32.powi(e - 7)
    };
    if c & 0x80 != 0 { -v } else { v }
}

/// The layer's quantiser (layer.cu's `q8_check`, built from its `q8`)
/// against QuantizeLinear's division, at each scale: every finite fp16
/// value, and each e4m3 midpoint times the scale with its fp32 neighbours
/// to 3 ulps either side. Returns how many values ran, and each scale whose
/// bytes differ with how many.
pub fn quantiser_check(
    s: &Arc<CudaStream>,
    check: &CudaFunction,
    scales: &[(String, f32)],
) -> Res<(usize, Vec<String>)> {
    let mut fp16: Vec<f32> = (0..=u16::MAX)
        .map(crate::half_to_f32)
        .filter(|v| v.is_finite())
        .collect();
    fp16.sort_by(|a, b| a.total_cmp(b));
    let (mut total, mut bad) = (0usize, Vec::new());
    for (k, sc) in scales {
        let sc = *sc;
        let mut v = fp16.clone();
        for c in 0u8..0x7e {
            let m = (e4m3(c) + e4m3(c + 1)) / 2.0;
            for sign in [1.0f32, -1.0] {
                let x = sign * m * sc;
                for d in -3i32..=3 {
                    v.push(f32::from_bits((x.to_bits() as i64 + d as i64) as u32));
                }
            }
        }
        let n = v.len();
        let vd = s.clone_htod(&v)?;
        let (fast, div) = (s.alloc_zeros::<u8>(n)?, s.alloc_zeros::<u8>(n)?);
        unsafe {
            s.launch_builder(check)
                .arg(&vd)
                .arg(&(n as i32))
                .arg(&sc)
                .arg(&fast)
                .arg(&div)
                .launch(grid(n.div_ceil(256), 1, 256))?
        };
        let (f, d) = (s.clone_dtoh(&fast)?, s.clone_dtoh(&div)?);
        let differ = f.iter().zip(&d).filter(|(a, b)| a != b).count();
        total += n;
        if differ > 0 {
            bad.push(format!("{k} ({sc}): {differ}"));
        }
    }
    Ok((total, bad))
}

fn quant_check(layer: &Layer, p: &dyn Params) -> Res<()> {
    let check = layer
        .w
        .f
        .q8_check
        .as_ref()
        .ok_or("the kernel has no q8_check")?;
    let mut keys = p.attr_keys(&["scales"])?;
    keys.sort();
    let scales = keys
        .iter()
        .map(|k| Ok((k.clone(), p.attr(&["scales", k])? as f32)))
        .collect::<Res<Vec<_>>>()?;
    let (total, bad) = quantiser_check(&layer.stream, check, &scales)?;
    println!(
        "quantiser vs QuantizeLinear's division: {total} values at {} scales; {}",
        keys.len(),
        if bad.is_empty() {
            "every byte equal".to_string()
        } else {
            format!("bytes differ at {}", bad.join(", "))
        }
    );
    if bad.is_empty() {
        Ok(())
    } else {
        Err("the quantiser is not QuantizeLinear's".into())
    }
}

pub fn main(ctx: &Arc<CudaContext>, a: &Args) -> Res<()> {
    let (blob, package, from_package);
    let p: &dyn Params = match &a.params {
        ParamsFrom::Trial(dir) => {
            blob = Blob::open(dir)?;
            &blob
        }
        ParamsFrom::Package { dir, right } => {
            package = crate::Opened::open(dir)?;
            from_package = crate::params::Layer {
                rt: &package.runtime,
                layer: a.layer.ok_or("--layer")?,
                right: *right,
            };
            &from_package
        }
    };
    let ranges = Ranges::of(ctx, a.shape().ms(), voxasr_model::Precision::Fp8)?;
    let layer = Layer::new(ctx, a, p, &ranges)?;
    let (major, minor) = crate::nvrtc_version()?;
    eprintln!(
        "{} rows, whole layer; NVRTC {major}.{minor}; {}; {}",
        layer.rows,
        loaded_libraries(),
        ranges
    );
    ranges.require_picks()?;
    match a.cmd.as_str() {
        "layer-run" => write_run(&layer, &a.refs, a.out.as_deref().ok_or("--out")?),
        "layer-stages" => write_stages(&layer, &a.refs, a.out.as_deref().ok_or("--out")?),
        "layer-time" => time(ctx, &layer, a.iters, a.flush),
        "layer-quant" => quant_check(&layer, p),
        c => Err(format!("unknown command {c}").into()),
    }
}

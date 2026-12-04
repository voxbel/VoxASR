//! The pre-encoder (kernels/pre.cu) around cuBLASLt's fp16 products, its
//! weights from a package's runtime file, on tools/cuda/pre_refs.py's
//! references.
//!
//!   voxasr-cuda-check pre-run    --package DIR --right R --refs PRE --out DIR
//!   voxasr-cuda-check pre-stages --package DIR --right R --refs PRE --out DIR
//!   voxasr-cuda-check pre-time   --package DIR --right R --refs PRE [--iters N]
//!
//! `pre-run` runs the whole pre-encoder on the references' features;
//! `pre-stages` runs each kernel alone on the references' own input to it.
//! Both write each stage in the graph's layout, as pre_refs.py names it, for
//! pre_ref.py. `pre-time` times it launched kernel by kernel and as one CUDA
//! graph. A `--kernel` replaces pre.cu, for mutants.

use std::path::Path;
use std::sync::Arc;

use cudarc::driver::sys::{CUevent_flags, CUgraphInstantiate_flags, CUstreamCaptureMode};
use cudarc::driver::{CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, PushKernelArg};
use serde_json::json;
use voxasr_model::runtime::Runtime;

use crate::held::Held;
use crate::ranges::{Kind, Ranges};
use crate::{
    Args, Blob, ParamsFrom, Res, WORKSPACE, blob, grid, loaded_libraries, lt, median, ptr,
};

pub const MEL: usize = 128;
pub const CH: usize = 256;
pub const D: usize = 1024;
/// The frames the graph's Slice drops: the pre-encode cache's.
pub const SKIP: usize = 2;

/// A stride-2 3x3 convolution's output length, padded 2 before and 1 after.
pub fn conv_len(n: usize) -> usize {
    (n + 3 - 3) / 2 + 1
}

pub struct PreEncoder {
    stream: Arc<CudaStream>,
    handle: lt::Handle,
    f: Fns,
    pub rows: usize,
    /// Time and frequency lengths: the window, then after each stride-2 convolution.
    t: [usize; 4],
    m: [usize; 4],
    w0: Arc<CudaSlice<u16>>,
    b0: Arc<CudaSlice<u16>>,
    w2: Arc<CudaSlice<u16>>,
    b2: Arc<CudaSlice<u16>>,
    w5: Arc<CudaSlice<u16>>,
    b5: Arc<CudaSlice<u16>>,
    w3: Arc<CudaSlice<u16>>,
    w6: Arc<CudaSlice<u16>>,
    wout: Arc<CudaSlice<u16>>,
    bout: Arc<CudaSlice<u16>>,
    // Read by the products' epilogues.
    b3: Arc<CudaSlice<u16>>,
    b6: Arc<CudaSlice<u16>>,
    g: PreGemms,
    pub features: CudaSlice<f32>,
    b: Arc<PreBufs>,
}

/// A step's pre-encoder activations and cuBLASLt's workspace, which several
/// groups' pre-encoders may share, each buffer the largest any asks for.
pub struct PreBufs {
    x16: CudaSlice<u16>,
    y0: CudaSlice<u16>,
    y2: CudaSlice<u16>,
    y3: CudaSlice<u16>,
    y5: CudaSlice<u16>,
    y6: CudaSlice<u16>,
    mm: CudaSlice<u16>,
    out: CudaSlice<u16>,
    ws: CudaSlice<u8>,
}

impl PreBufs {
    /// The fp16 elements of each activation, in the struct's order, for
    /// `rows` windows of `window` feature frames.
    pub fn sizes(rows: usize, window: usize) -> [usize; 8] {
        let (t, m) = lengths(window);
        [
            rows * window * MEL,
            rows * t[1] * m[1] * CH,
            rows * t[2] * m[2] * CH,
            rows * t[2] * m[2] * CH,
            rows * t[3] * m[3] * CH,
            rows * t[3] * m[3] * CH,
            rows * t[3] * D,
            rows * t[3].saturating_sub(SKIP) * D,
        ]
    }

    pub fn new(stream: &Arc<CudaStream>, sizes: [usize; 8]) -> Res<Self> {
        let z = |n: usize| stream.alloc_zeros::<u16>(n);
        Ok(Self {
            x16: z(sizes[0])?,
            y0: z(sizes[1])?,
            y2: z(sizes[2])?,
            y3: z(sizes[3])?,
            y5: z(sizes[4])?,
            y6: z(sizes[5])?,
            mm: z(sizes[6])?,
            out: z(sizes[7])?,
            ws: stream.alloc_zeros::<u8>(WORKSPACE)?,
        })
    }

    fn lens(&self) -> [usize; 8] {
        [
            &self.x16, &self.y0, &self.y2, &self.y3, &self.y5, &self.y6, &self.mm, &self.out,
        ]
        .map(|b| b.len())
    }
}

/// Time and frequency lengths: the window, then after each stride-2 convolution.
fn lengths(window: usize) -> ([usize; 4], [usize; 4]) {
    (
        [
            window,
            conv_len(window),
            conv_len(conv_len(window)),
            conv_len(conv_len(conv_len(window))),
        ],
        [
            MEL,
            conv_len(MEL),
            conv_len(conv_len(MEL)),
            conv_len(conv_len(conv_len(MEL))),
        ],
    )
}

/// The pre-encoder's three products, pinned for one row range.
pub struct PreGemms {
    pw3: lt::Product,
    pw6: lt::Product,
    out_mm: lt::Product,
}

struct Fns {
    cast_t: CudaFunction,
    conv0: CudaFunction,
    dw: CudaFunction,
    out_bias: CudaFunction,
}

fn f16s(rt: &Runtime, name: &str) -> Res<(Vec<u16>, Vec<usize>)> {
    let v = rt.f16(name)?;
    Ok((v.data.to_vec(), v.shape.to_vec()))
}

impl PreEncoder {
    /// The pre-encoder for `rows` windows of `window` feature frames, its
    /// weights from `rt`, pre.cu from `kernel` if given.
    pub fn new(
        ctx: &Arc<CudaContext>,
        stream: Arc<CudaStream>,
        rt: &Runtime,
        rows: usize,
        window: usize,
        kernel: Option<&Path>,
        ranges: &Ranges,
    ) -> Res<Self> {
        let module = crate::module(ctx, "pre.cu", "", crate::PRE_CU, kernel)?;
        let mut held = Held::new(stream.clone());
        let bufs = Arc::new(PreBufs::new(&stream, PreBufs::sizes(rows, window))?);
        Self::with_module(&module, stream, rt, rows, window, ranges, &mut held, bufs)
    }

    /// `new` with the crate's pre.cu compiled against the CUDA headers in
    /// `include`, kept in the cubin cache `cache`, its weights from `held`
    /// and its activations in `bufs`.
    #[allow(clippy::too_many_arguments)]
    pub fn new_in(
        ctx: &Arc<CudaContext>,
        stream: Arc<CudaStream>,
        rt: &Runtime,
        rows: usize,
        window: usize,
        include: &Path,
        cache: &Path,
        ranges: &Ranges,
        held: &mut Held,
        bufs: Arc<PreBufs>,
    ) -> Res<Self> {
        let module = crate::module_in(ctx, "pre.cu", crate::PRE_CU, include, cache)?;
        Self::with_module(&module, stream, rt, rows, window, ranges, held, bufs)
    }

    #[allow(clippy::too_many_arguments)]
    fn with_module(
        module: &Arc<CudaModule>,
        stream: Arc<CudaStream>,
        rt: &Runtime,
        rows: usize,
        window: usize,
        ranges: &Ranges,
        held: &mut Held,
        bufs: Arc<PreBufs>,
    ) -> Res<Self> {
        let f = Fns {
            cast_t: module.load_function("cast_t")?,
            conv0: module.load_function("conv0")?,
            dw: module.load_function("dw")?,
            out_bias: module.load_function("out_bias")?,
        };
        let (t, m) = lengths(window);
        if t[3] <= SKIP {
            return Err(format!(
                "a window of {window} frames leaves no frame past the {SKIP} the graph drops"
            )
            .into());
        }
        let mut load = |name: &str, shape: &[usize]| -> Res<Arc<CudaSlice<u16>>> {
            held.get(name, || {
                let (v, s) = f16s(rt, name)?;
                if s != shape {
                    return Err(format!("{name} is {s:?}, not {shape:?}").into());
                }
                Ok(v)
            })
        };
        let w0 = load("pre_encode.conv.0.weight", &[CH, 1, 3, 3])?;
        let w2 = load("pre_encode.conv.2.weight", &[CH, 1, 3, 3])?;
        let w5 = load("pre_encode.conv.5.weight", &[CH, 1, 3, 3])?;
        let w3 = load("pre_encode.conv.3.weight", &[CH, CH, 1, 1])?;
        let w6 = load("pre_encode.conv.6.weight", &[CH, CH, 1, 1])?;
        let [b0, b2, b3, b5, b6] =
            ["0", "2", "3", "5", "6"].map(|c| load(&format!("pre_encode.conv.{c}.bias"), &[CH]));
        let (b0, b2, b3, b5, b6) = (b0?, b2?, b3?, b5?, b6?);
        let bout = load("pre_encode.out.bias", &[D])?;
        // The output product's inputs are [frame][f][c], the graph's [frame][c][f]: its columns move to match.
        let wout = held.get("pre_encode.out.weight, by frame then channel", || {
            let (wo, ws_) = f16s(rt, "pre_encode.out.weight")?;
            let k = CH * m[3];
            if ws_ != [D, k] {
                return Err(format!("pre_encode.out.weight is {ws_:?}, not [{D}, {k}]").into());
            }
            let mut permuted = vec![0u16; wo.len()];
            for o in 0..D {
                for c in 0..CH {
                    for fr in 0..m[3] {
                        permuted[o * k + fr * CH + c] = wo[o * k + c * m[3] + fr];
                    }
                }
            }
            Ok(permuted)
        })?;
        let handle = lt::Handle::new()?;
        let g = gemms(
            &handle,
            ranges,
            rows,
            t,
            m,
            ptr(&*b3, &stream),
            ptr(&*b6, &stream),
        )?;
        g.check(&handle, rows, t, m)?;
        let want = PreBufs::sizes(rows, window);
        if bufs
            .lens()
            .iter()
            .zip(want)
            .any(|(&have, want)| have < want)
        {
            return Err(format!(
                "the shared buffers hold {:?} elements, short of {want:?}",
                bufs.lens()
            )
            .into());
        }
        Ok(Self {
            features: stream.alloc_zeros::<f32>(rows * MEL * window)?,
            b: bufs,
            stream,
            handle,
            f,
            rows,
            t,
            m,
            w0,
            b0,
            w2,
            b2,
            w5,
            b5,
            w3,
            w6,
            wout,
            bout,
            b3,
            b6,
            g,
        })
    }

    /// The step's output, [rows][frames][D] fp16.
    pub fn out(&self) -> &CudaSlice<u16> {
        &self.b.out
    }

    /// The activations, for a harness whose pre-encoder shares them with none.
    fn own_bufs(&mut self) -> Res<&mut PreBufs> {
        Arc::get_mut(&mut self.b).ok_or_else(|| "the pre-encoder's buffers are shared".into())
    }

    /// The products pinned for the row range that holds `streams` windows.
    pub fn gemms(&self, ranges: &Ranges, streams: usize) -> Res<PreGemms> {
        let s = &self.stream;
        let g = gemms(
            &self.handle,
            ranges,
            streams,
            self.t,
            self.m,
            ptr(&*self.b3, s),
            ptr(&*self.b6, s),
        )?;
        g.check(&self.handle, streams, self.t, self.m)?;
        Ok(g)
    }

    fn cast(&self, n: usize) -> Res<()> {
        let s = &self.stream;
        unsafe {
            s.launch_builder(&self.f.cast_t)
                .arg(&self.features)
                .arg(&self.b.x16)
                .arg(&(MEL as i32))
                .arg(&(self.t[0] as i32))
                .launch(grid(n, self.t[0], 128))?
        };
        Ok(())
    }

    fn conv0(&self, n: usize) -> Res<()> {
        let s = &self.stream;
        unsafe {
            s.launch_builder(&self.f.conv0)
                .arg(&self.b.x16)
                .arg(&*self.w0)
                .arg(&*self.b0)
                .arg(&self.b.y0)
                .arg(&(self.t[0] as i32))
                .arg(&(self.m[0] as i32))
                .arg(&(self.t[1] as i32))
                .arg(&(self.m[1] as i32))
                .launch(grid(n, self.t[1], CH))?
        };
        Ok(())
    }

    /// The depthwise convolution from stage `i` to `i + 1`.
    #[allow(clippy::too_many_arguments)]
    fn dw(
        &self,
        n: usize,
        i: usize,
        x: &CudaSlice<u16>,
        w: &CudaSlice<u16>,
        b: &CudaSlice<u16>,
        y: &CudaSlice<u16>,
    ) -> Res<()> {
        let s = &self.stream;
        unsafe {
            s.launch_builder(&self.f.dw)
                .arg(x)
                .arg(w)
                .arg(b)
                .arg(y)
                .arg(&(self.t[i] as i32))
                .arg(&(self.m[i] as i32))
                .arg(&(self.t[i + 1] as i32))
                .arg(&(self.m[i + 1] as i32))
                .launch(grid(n, self.t[i + 1], CH))?
        };
        Ok(())
    }

    /// `g` at `n` product rows.
    fn mm(
        &self,
        g: &lt::Product,
        n: usize,
        w: &CudaSlice<u16>,
        x: &CudaSlice<u16>,
        d: &CudaSlice<u16>,
    ) -> Res<()> {
        let s = &self.stream;
        // SAFETY: each product's shapes are its buffers' (PreEncoder::new), sized for at least n rows; every buffer lives as long as `self`.
        unsafe {
            g.run(
                &self.handle,
                n as u64,
                ptr(w, s),
                ptr(x, s),
                ptr(d, s),
                ptr(&self.b.ws, s),
                s.cu_stream() as _,
            )?
        };
        Ok(())
    }

    fn out_bias(&self, n: usize) -> Res<()> {
        let s = &self.stream;
        unsafe {
            s.launch_builder(&self.f.out_bias)
                .arg(&self.b.mm)
                .arg(&*self.bout)
                .arg(&self.b.out)
                .arg(&(self.t[3] as i32))
                .arg(&(SKIP as i32))
                .arg(&(D as i32))
                .launch(grid(n, self.t[3] - SKIP, 256))?
        };
        Ok(())
    }

    /// The whole pre-encoder: `features` to `out`.
    pub fn run(&self) -> Res<()> {
        self.run_at(self.rows, &self.g)
    }

    /// The whole pre-encoder on the first `n` windows, with `g`, pinned
    /// for the range that holds `n`.
    pub fn run_at(&self, n: usize, g: &PreGemms) -> Res<()> {
        if n > self.rows {
            return Err(format!("{n} windows, past the pre-encoder's {}", self.rows).into());
        }
        let (t, m) = (self.t, self.m);
        self.cast(n)?;
        self.conv0(n)?;
        self.dw(n, 1, &self.b.y0, &self.w2, &self.b2, &self.b.y2)?;
        self.mm(&g.pw3, n * t[2] * m[2], &self.w3, &self.b.y2, &self.b.y3)?;
        self.dw(n, 2, &self.b.y3, &self.w5, &self.b5, &self.b.y5)?;
        self.mm(&g.pw6, n * t[3] * m[3], &self.w6, &self.b.y5, &self.b.y6)?;
        self.mm(&g.out_mm, n * t[3], &self.wout, &self.b.y6, &self.b.mm)?;
        self.out_bias(n)
    }
}

/// The three products pinned for the range that holds `streams` windows,
/// the pointwise convolutions with `b3` and `b6` and their ReLU.
fn gemms(
    handle: &lt::Handle,
    ranges: &Ranges,
    streams: usize,
    t: [usize; 4],
    m: [usize; 4],
    b3: u64,
    b6: u64,
) -> Res<PreGemms> {
    // `per` is a product's rows a window: the pointwise convolutions' positions, the output's frames.
    let product = |what: &str, mm: usize, k: usize, per: usize, bias: u64, relu: bool| {
        ranges.product(what, Kind::Fp16, mm, k, per, streams, |rows, choice| {
            lt::Product::fp16_candidate(
                handle,
                what,
                mm as u64,
                k as u64,
                rows,
                bias,
                relu,
                WORKSPACE,
                choice,
                lt::SERVED,
            )
        })
    };
    Ok(PreGemms {
        pw3: product("pre_encode.conv.3", CH, CH, t[2] * m[2], b3, true)?,
        pw6: product("pre_encode.conv.6", CH, CH, t[3] * m[3], b6, true)?,
        out_mm: product("pre_encode.out", D, CH * m[3], t[3], 0, false)?,
    })
}

impl PreGemms {
    /// Every product runs at `n` windows.
    fn check(&self, handle: &lt::Handle, n: usize, t: [usize; 4], m: [usize; 4]) -> Res<()> {
        self.pw3.check(handle, (n * t[2] * m[2]) as u64)?;
        self.pw6.check(handle, (n * t[3] * m[3]) as u64)?;
        self.out_mm.check(handle, (n * t[3]) as u64)?;
        Ok(())
    }
}

/// [row][c][t][f] to [row][t][f][c].
fn channels_last(v: &[u16], rows: usize, c: usize, t: usize, f: usize) -> Vec<u16> {
    let mut out = vec![0u16; v.len()];
    for r in 0..rows {
        for ci in 0..c {
            for ti in 0..t {
                for fi in 0..f {
                    out[((r * t + ti) * f + fi) * c + ci] = v[((r * c + ci) * t + ti) * f + fi];
                }
            }
        }
    }
    out
}

/// [row][t][f][c] to [row][c][t][f].
fn channels_first(v: &[u16], rows: usize, c: usize, t: usize, f: usize) -> Vec<u16> {
    let mut out = vec![0u16; v.len()];
    for r in 0..rows {
        for ci in 0..c {
            for ti in 0..t {
                for fi in 0..f {
                    out[((r * c + ci) * t + ti) * f + fi] = v[((r * t + ti) * f + fi) * c + ci];
                }
            }
        }
    }
    out
}

/// Each stage as the graph lays it out, under pre_refs.py's names.
fn write(p: &PreEncoder, dir: &Path) -> Res<()> {
    let s = &p.stream;
    let (rows, t, m) = (p.rows, p.t, p.m);
    let back = |y: &CudaSlice<u16>, i: usize| -> Res<Vec<u16>> {
        Ok(channels_first(&s.clone_dtoh(y)?, rows, CH, t[i], m[i]))
    };
    let f16 = |key: &'static str, v: Vec<u16>, shape: Vec<usize>| blob::Out {
        key,
        dtype: "f16",
        shape,
        bytes: blob::le(&v, u16::to_le_bytes),
    };
    let arrays = vec![
        f16("x16", s.clone_dtoh(&p.b.x16)?, vec![rows, 1, t[0], MEL]),
        f16("conv0", back(&p.b.y0, 1)?, vec![rows, CH, t[1], m[1]]),
        f16("dw2", back(&p.b.y2, 2)?, vec![rows, CH, t[2], m[2]]),
        f16("pw3", back(&p.b.y3, 2)?, vec![rows, CH, t[2], m[2]]),
        f16("dw5", back(&p.b.y5, 3)?, vec![rows, CH, t[3], m[3]]),
        f16("pw6", back(&p.b.y6, 3)?, vec![rows, CH, t[3], m[3]]),
        f16("mm", s.clone_dtoh(&p.b.mm)?, vec![rows, t[3], D]),
        f16("out", s.clone_dtoh(&p.b.out)?, vec![rows, t[3] - SKIP, D]),
    ];
    blob::save(dir, &arrays, json!({}))?;
    println!("wrote {}", dir.display());
    Ok(())
}

/// Each kernel alone on the references' own input to it; every stage's
/// output is read back as soon as it runs, before the next stage's input
/// takes its buffer.
fn stages(p: &mut PreEncoder, refs: &Blob, dir: &Path) -> Res<()> {
    let s = p.stream.clone();
    let (rows, t, m) = (p.rows, p.t, p.m);
    let last = |key: &str, i: usize| -> Res<Vec<u16>> {
        Ok(channels_last(&refs.f16s(key)?.0, rows, CH, t[i], m[i]))
    };
    let first = |v: Vec<u16>, i: usize| channels_first(&v, rows, CH, t[i], m[i]);
    s.memcpy_htod(&refs.f32s("audio")?.0, &mut p.features)?;
    let (n, t, m) = (p.rows, p.t, p.m);
    p.cast(n)?;
    let x16 = s.clone_dtoh(&p.b.x16)?;
    s.memcpy_htod(&refs.f16s("x16")?.0, &mut p.own_bufs()?.x16)?;
    p.conv0(n)?;
    let conv0 = first(s.clone_dtoh(&p.b.y0)?, 1);
    let dw2_in = s.clone_htod(&last("dw2_in", 1)?)?;
    p.dw(n, 1, &dw2_in, &p.w2, &p.b2, &p.b.y2)?;
    let dw2 = first(s.clone_dtoh(&p.b.y2)?, 2);
    let pw3_in = s.clone_htod(&last("pw3_in", 2)?)?;
    p.mm(&p.g.pw3, n * t[2] * m[2], &p.w3, &pw3_in, &p.b.y3)?;
    let pw3 = first(s.clone_dtoh(&p.b.y3)?, 2);
    let dw5_in = s.clone_htod(&last("dw5_in", 2)?)?;
    p.dw(n, 2, &dw5_in, &p.w5, &p.b5, &p.b.y5)?;
    let dw5 = first(s.clone_dtoh(&p.b.y5)?, 3);
    let pw6_in = s.clone_htod(&last("pw6_in", 3)?)?;
    p.mm(&p.g.pw6, n * t[3] * m[3], &p.w6, &pw6_in, &p.b.y6)?;
    let pw6 = first(s.clone_dtoh(&p.b.y6)?, 3);
    // The output product's input: the graph's flat [frame][c * f + fr] as ours, [frame][fr][c].
    let (flat, fs) = refs.f16s("flat")?;
    let k = CH * m[3];
    if fs != [rows, t[3], k] {
        return Err(format!("flat is {fs:?}").into());
    }
    let mut ours = vec![0u16; flat.len()];
    for row in 0..rows * t[3] {
        for c in 0..CH {
            for fr in 0..m[3] {
                ours[row * k + fr * CH + c] = flat[row * k + c * m[3] + fr];
            }
        }
    }
    let flat = s.clone_htod(&ours)?;
    p.mm(&p.g.out_mm, n * t[3], &p.wout, &flat, &p.b.mm)?;
    let mm = s.clone_dtoh(&p.b.mm)?;
    s.memcpy_htod(&refs.f16s("mm")?.0, &mut p.own_bufs()?.mm)?;
    p.out_bias(n)?;
    let out = s.clone_dtoh(&p.b.out)?;
    let f16 = |key: &'static str, v: Vec<u16>, shape: Vec<usize>| blob::Out {
        key,
        dtype: "f16",
        shape,
        bytes: blob::le(&v, u16::to_le_bytes),
    };
    blob::save(
        dir,
        &[
            f16("x16", x16, vec![rows, 1, t[0], MEL]),
            f16("conv0", conv0, vec![rows, CH, t[1], m[1]]),
            f16("dw2", dw2, vec![rows, CH, t[2], m[2]]),
            f16("pw3", pw3, vec![rows, CH, t[2], m[2]]),
            f16("dw5", dw5, vec![rows, CH, t[3], m[3]]),
            f16("pw6", pw6, vec![rows, CH, t[3], m[3]]),
            f16("mm", mm, vec![rows, t[3], D]),
            f16("out", out, vec![rows, t[3] - SKIP, D]),
        ],
        json!({}),
    )?;
    println!("wrote {}", dir.display());
    Ok(())
}

fn time(p: &PreEncoder, iters: usize) -> Res<()> {
    let s = &p.stream;
    let timing = Some(CUevent_flags::CU_EVENT_DEFAULT);
    let each = |run: &dyn Fn() -> Res<()>| -> Res<Vec<f64>> {
        for _ in 0..20 {
            run()?;
        }
        let mut out = Vec::new();
        for _ in 0..5 {
            let e0 = s.record_event(timing)?;
            for _ in 0..iters {
                run()?;
            }
            let e1 = s.record_event(timing)?;
            e1.synchronize()?;
            out.push(f64::from(e0.elapsed_ms(&e1)?) / iters as f64);
        }
        Ok(out)
    };
    let launched = each(&|| p.run())?;
    s.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
    p.run()?;
    let graph = s
        .end_capture(CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)?
        .ok_or("no graph captured")?;
    let graphed = each(&|| Ok(graph.launch()?))?;
    let show = |v: &[f64]| {
        format!(
            "{:.4} ms (min {:.4}, max {:.4})",
            median(v.to_vec()),
            v.iter().cloned().fold(f64::MAX, f64::min),
            v.iter().cloned().fold(0.0, f64::max)
        )
    };
    println!(
        "{} rows, pre-encoder, launched: {} per step, median of 5 x {iters}",
        p.rows,
        show(&launched)
    );
    println!(
        "{} rows, pre-encoder, CUDA graph: {} per step, median of 5 x {iters}",
        p.rows,
        show(&graphed)
    );
    Ok(())
}

pub fn main(ctx: &Arc<CudaContext>, a: &Args) -> Res<()> {
    let ParamsFrom::Package { dir, .. } = &a.params else {
        return Err("pre-* reads a package's runtime file: --package DIR --right R".into());
    };
    let opened = crate::Opened::open(dir)?;
    let refs = Blob::open(&a.refs)?;
    let (audio, shape) = refs.f32s("audio")?;
    let (rows, window) = (shape[0], shape[2]);
    if shape[1] != MEL {
        return Err(format!("audio is {shape:?}, not [rows, {MEL}, window]").into());
    }
    let ranges = Ranges::of(ctx, a.shape().ms(), voxasr_model::Precision::Fp8)?;
    let mut p = PreEncoder::new(
        ctx,
        ctx.new_stream()?,
        &opened.runtime,
        rows,
        window,
        a.kernel.as_deref(),
        &ranges,
    )?;
    let (major, minor) = crate::nvrtc_version()?;
    eprintln!(
        "{rows} rows, pre-encoder; NVRTC {major}.{minor}; {}; {ranges}",
        loaded_libraries()
    );
    ranges.require_picks()?;
    let out = || a.out.as_deref().ok_or("--out");
    match a.cmd.as_str() {
        "pre-run" => {
            p.stream.memcpy_htod(&audio, &mut p.features)?;
            p.run()?;
            write(&p, out()?)
        }
        "pre-stages" => stages(&mut p, &refs, out()?),
        "pre-time" => {
            p.stream.memcpy_htod(&audio, &mut p.features)?;
            time(&p, a.iters)
        }
        c => Err(format!("unknown command {c}").into()),
    }
}

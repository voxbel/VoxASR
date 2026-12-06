//! The crate on the card. Behind the
//! `gpu` feature and run on a GPU machine with `--profile gpu`; the default
//! nextest profile filters this binary out, so CI builds it and never runs
//! it.
//!
//! Environment:
//! - `VOXASR_CUDA_INCLUDE`: the CUDA headers NVRTC's kernels include.
//! - `VOXASR_PACKAGE`: a package with its runtime file, for the tests on its parameters.
//! - `VOXASR_LOOKAHEADS` (as `160,560`): only these of the lookaheads the
//!   backend runs, which every test that depends on one runs at otherwise.
//! - `VOXASR_PRECISION` (`fp8` or `fp16`): only this of the encoder's
//!   precisions, which every test that depends on one runs in otherwise;
//!   the one the table search and the probes run in, fp8 if unset.
//! - `VOXASR_RELEASE`: NVIDIA's release at the package's revision, for the
//!   release reader's test (gpu/release.rs).
//! - `VOXASR_RELEASE_3_5`: the multilingual release, for its parity test
//!   (gpu/prompted.rs).
//! - The CUDA 13 driver, NVRTC and cuBLASLt libraries on the loader's path.
#![cfg(feature = "gpu")]
// Device buffers go to kernels and cuBLASLt by pointer.
#![allow(unsafe_code)]

use std::cell::Cell;
use std::path::PathBuf;
use std::sync::{Arc, LazyLock};

use cudarc::driver::sys::{CUevent_flags, CUgraphInstantiate_flags, CUstreamCaptureMode};
use cudarc::driver::{CudaContext, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;
use voxasr_backend_cuda::backend::buckets;
use voxasr_backend_cuda::lt::{self, Handle, LtError, Product};
use voxasr_backend_cuda::nvrtc::{self, Cache, Compiler, Nvrtc, NvrtcError};
use voxasr_backend_cuda::ranges::{Kind, Pin, Ranges, TABLES};
use voxasr_backend_cuda::{ENGLISH_CACHE, Shape, TO_F16};
use voxasr_model::Precision;

// The backend through the engine.
#[path = "gpu/backend.rs"]
mod backend;
// A model maker's release against the package built from it.
#[path = "gpu/release.rs"]
mod release;
// The multilingual release against NeMo's references.
#[path = "gpu/prompted.rs"]
mod prompted;
// The isolator's bf16 products.
#[path = "gpu/isolator.rs"]
mod isolator;
// The row-range search's choices, apart from the card.
#[path = "gpu/search.rs"]
mod search;

use search::{Measure, QUICK, STEADY};
// The batch-invariance probes: cuBLASLt's batch invariance modes, product by product.
#[path = "gpu/invariance.rs"]
mod invariance;

const WORKSPACE: usize = 32 << 20;

/// `VOXASR_PRECISION`, where it is set.
fn precision_asked() -> Option<Precision> {
    match std::env::var("VOXASR_PRECISION").as_deref() {
        Err(_) => None,
        Ok("fp8") => Some(Precision::Fp8),
        Ok("fp16") => Some(Precision::Fp16),
        Ok(v) => panic!("VOXASR_PRECISION={v}: fp8 or fp16"),
    }
}

/// The precisions a test runs in: both, or the one `VOXASR_PRECISION`
/// names, said on stderr so a narrowed run shows it.
fn precisions() -> Vec<Precision> {
    match precision_asked() {
        None => vec![Precision::Fp8, Precision::Fp16],
        Some(p) => {
            eprintln!("VOXASR_PRECISION={p}: this precision only");
            vec![p]
        }
    }
}

/// The precision the table search and the probes run in:
/// `VOXASR_PRECISION`, fp8 if unset.
fn search_precision() -> Precision {
    precision_asked().unwrap_or(Precision::Fp8)
}

/// Each lookahead of `lookaheads()` in each precision of `precisions()`.
fn runs() -> Vec<(u32, Precision)> {
    let all = lookaheads();
    precisions()
        .into_iter()
        .flat_map(|p| all.iter().map(move |&ms| (ms, p)))
        .collect()
}

/// The lookaheads of `runs()` in `precision`, said on stderr where
/// VOXASR_PRECISION leaves none.
fn runs_of(precision: Precision) -> Vec<u32> {
    let mss: Vec<u32> = runs()
        .into_iter()
        .filter(|&(_, p)| p == precision)
        .map(|(ms, _)| ms)
        .collect();
    if mss.is_empty() {
        eprintln!("no lookahead runs in {precision} under VOXASR_PRECISION");
    }
    mss
}

/// The English package's lookaheads, which the fixtures are of.
const LOOKAHEADS_MS: [u32; 4] = [80, 160, 560, 1120];

/// 3.5's attention cache and vocabulary, which the kernels also build and
/// run at.
const OTHER_CACHE: usize = 56;
const ENGLISH_VOCAB: usize = 1025;
const OTHER_VOCAB: usize = 13_088;

/// The steps at 3.5's cache: T of 1, 4, 7 and 14 (80, 320, 560 and 1,120 ms).
fn other_shapes() -> Vec<Shape> {
    [0, 3, 6, 13]
        .map(|r| Shape::of_right(r, OTHER_CACHE))
        .to_vec()
}

/// The lookaheads a test runs at: every one the backend runs, or those
/// `VOXASR_LOOKAHEADS` names, said on stderr so a narrowed run shows it.
fn lookaheads() -> Vec<u32> {
    let Ok(v) = std::env::var("VOXASR_LOOKAHEADS") else {
        return LOOKAHEADS_MS.to_vec();
    };
    let asked: Vec<u32> = v
        .split(',')
        .map(|ms| {
            ms.trim()
                .parse()
                .expect("VOXASR_LOOKAHEADS is ms, comma-separated")
        })
        .collect();
    assert!(
        !asked.is_empty() && asked.iter().all(|ms| LOOKAHEADS_MS.contains(ms)),
        "VOXASR_LOOKAHEADS={v}: the backend runs {LOOKAHEADS_MS:?}"
    );
    eprintln!("VOXASR_LOOKAHEADS={v}: these lookaheads only");
    asked
}

/// The package's framing at `ms`: its right context and feature window.
fn framing(ms: u32) -> (usize, usize) {
    match ms {
        80 => (0, 17),
        160 => (1, 25),
        560 => (6, 65),
        1120 => (13, 121),
        _ => panic!("no framing for {ms} ms"),
    }
}

fn shape(ms: u32) -> Shape {
    Shape::of_right(framing(ms).0, ENGLISH_CACHE)
}

/// The English package's steps at each lookahead a test runs at, then 3.5's,
/// each labelled with its lookahead and cache.
fn every_shape() -> Vec<(String, Shape)> {
    let label = |s: Shape| format!("{} ms at a cache of {}", s.ms(), s.cached);
    lookaheads()
        .into_iter()
        .map(shape)
        .chain(other_shapes())
        .map(|s| (label(s), s))
        .collect()
}

/// The card and one stream, which a graph can capture: every test works on
/// it alone, in order.
fn device() -> (Arc<CudaContext>, Arc<CudaStream>) {
    let ctx = voxasr_backend_cuda::context::blocking(0).expect("a CUDA device");
    // SAFETY: each test uses its buffers on this one stream only, so cudarc's
    // cross-stream events have nothing to order, and none may be recorded
    // into a capture.
    unsafe { ctx.disable_event_tracking() };
    let stream = ctx.new_stream().unwrap();
    (ctx, stream)
}

/// A context `context::blocking` makes waits on the card by blocking, and making another sets the flag again on the
/// active primary context without an error, every context of it still blocking.
#[test]
fn a_context_from_the_maker_blocks_its_waits_and_a_second_keeps_them_blocking() {
    use cudarc::driver::sys::{CUctx_flags, cuCtxGetFlags};
    let sched = |ctx: &CudaContext| {
        ctx.bind_to_thread().unwrap();
        let mut f = 0;
        // SAFETY: cuCtxGetFlags writes the flags of the context bound to this thread to a live c_uint.
        unsafe { cuCtxGetFlags(&mut f) }.result().unwrap();
        f & CUctx_flags::CU_CTX_SCHED_MASK as u32
    };
    let blocking = CUctx_flags::CU_CTX_SCHED_BLOCKING_SYNC as u32;
    let first = voxasr_backend_cuda::context::blocking(0).unwrap();
    assert_eq!(sched(&first), blocking, "the first context");
    let second = voxasr_backend_cuda::context::blocking(0).unwrap();
    assert_eq!(
        sched(&second),
        blocking,
        "a second context while the first is active"
    );
    assert_eq!(
        sched(&first),
        blocking,
        "the first context after the second was made"
    );
}

/// The card start-up reads from the driver, before any context is made, is
/// the one a context on it names, and this backend runs FP8 on it: the cards
/// these tests run on are 8.9 or newer (`backend::FP8_FLOOR`).
#[test]
fn the_card_read_without_a_context_is_the_one_its_context_names_and_is_served() {
    let card = voxasr_backend_cuda::backend::card(0).unwrap();
    let (ctx, _stream) = device();
    assert_eq!(card.name, ctx.name().unwrap());
    assert_eq!(card.capability, ctx.compute_capability().unwrap());
    eprintln!(
        "{}: compute capability {}.{}",
        card.name, card.capability.0, card.capability.1
    );
    assert_eq!(
        voxasr_backend_cuda::backend::served(card.clone(), Precision::Fp8).unwrap(),
        card
    );
}

fn ptr<T>(s: &CudaSlice<T>, stream: &CudaStream) -> u64 {
    s.device_ptr(stream).0
}

/// NVRTC, its compiles counted.
struct Counted {
    nvrtc: Nvrtc,
    compiles: Cell<usize>,
}

impl Compiler for Counted {
    fn version(&self) -> Result<(i32, i32), NvrtcError> {
        self.nvrtc.version()
    }
    fn options(&self) -> Vec<String> {
        self.nvrtc.options()
    }
    fn compile(&self, src: &str, name: &str, arch: &str) -> Result<Vec<u8>, NvrtcError> {
        self.compiles.set(self.compiles.get() + 1);
        self.nvrtc.compile(src, name, arch)
    }
}

const KERNEL: &str = r#"
#include <cuda_fp16.h>
extern "C" __global__ void twice(const __half* x, float* y, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = 2.f * __half2float(x[i]);
}
"#;

#[test]
fn nvrtc_builds_a_cubin_once_reuses_it_and_rebuilds_a_changed_source() {
    let (ctx, stream) = device();
    let arch = nvrtc::arch(ctx.compute_capability().unwrap());
    let include: PathBuf = std::env::var_os("VOXASR_CUDA_INCLUDE")
        .expect("VOXASR_CUDA_INCLUDE is not set: the gpu feature's tests need it")
        .into();
    let dir = tempfile::tempdir().unwrap();
    let nvrtc = Counted {
        nvrtc: Nvrtc { include },
        compiles: Cell::new(0),
    };
    let cubin = Cache::new(dir.path())
        .cubin(&nvrtc, KERNEL, "twice.cu", &arch)
        .unwrap();
    assert!(cubin.starts_with(nvrtc::ELF), "SASS, not PTX");
    let module = ctx.load_module(Ptx::from_binary(cubin.clone())).unwrap();
    let f = module.load_function("twice").unwrap();
    let x = stream.clone_htod(&[0x3c00u16, 0xc100, 0x7bff]).unwrap();
    let mut y = stream.alloc_zeros::<f32>(3).unwrap();
    let n = 3i32;
    // SAFETY: the kernel reads 3 halves and writes 3 floats, both buffers that size.
    unsafe {
        stream
            .launch_builder(&f)
            .arg(&x)
            .arg(&mut y)
            .arg(&n)
            .launch(LaunchConfig::for_num_elems(3))
            .unwrap();
    }
    assert_eq!(stream.clone_dtoh(&y).unwrap(), [2.0, -5.0, 131008.0]);
    // The next start reuses the cubin; a changed source builds again.
    let again = Cache::new(dir.path())
        .cubin(&nvrtc, KERNEL, "twice.cu", &arch)
        .unwrap();
    assert_eq!((again == cubin, nvrtc.compiles.get()), (true, 1));
    let changed = KERNEL.replace("2.f", "3.f");
    Cache::new(dir.path())
        .cubin(&nvrtc, &changed, "twice.cu", &arch)
        .unwrap();
    assert_eq!(nvrtc.compiles.get(), 2);
}

/// A deterministic byte stream.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }

    /// E4M3 codes of magnitude 2^-6 to 3.75: no NaN, products well inside fp16.
    fn fp8(&mut self, n: usize) -> Vec<u8> {
        (0..n)
            .map(|_| {
                let r = self.next();
                ((r & 0x80) | (((r >> 8) % 8 + 1) << 3) | ((r >> 16) & 7)) as u8
            })
            .collect()
    }

    fn f32(&mut self, n: usize) -> Vec<f32> {
        (0..n)
            .map(|_| (self.next() % 2001) as f32 / 1000.0 - 1.0)
            .collect()
    }

    /// fp16 values of magnitude 2^-6 to 2^0.
    fn f16(&mut self, n: usize) -> Vec<u16> {
        (0..n)
            .map(|_| {
                let r = self.next();
                ((r & 0x8000) | (((r >> 10) % 6 + 9) << 10) | (r & 0x3ff)) as u16
            })
            .collect()
    }

    /// E4M3 codes of magnitude 16 to 240: a product over 4,096 terms at the
    /// tests' scales of 1/16 stays inside fp16.
    fn fp8_large(&mut self, n: usize) -> Vec<u8> {
        (0..n)
            .map(|_| {
                let r = self.next();
                ((r & 0x80) | (((r >> 8) % 4 + 11) << 3) | ((r >> 16) & 7)) as u8
            })
            .collect()
    }

    /// fp16 values of magnitude 2 to 8.
    fn f16_large(&mut self, n: usize) -> Vec<u16> {
        (0..n)
            .map(|_| {
                let r = self.next();
                ((r & 0x8000) | (((r >> 10) % 2 + 16) << 10) | (r & 0x3ff)) as u16
            })
            .collect()
    }

    /// f32 values of magnitude 512 to 1,024.
    fn f32_large(&mut self, n: usize) -> Vec<f32> {
        (0..n)
            .map(|_| {
                let r = self.next();
                let v = 512.0 + (r % 513) as f32;
                if r & 0x8000_0000 != 0 { -v } else { v }
            })
            .collect()
    }

    /// `n` bytes of operands of `kind`, of large magnitude when `large`.
    fn draw(&mut self, kind: Kind, n: usize, large: bool) -> Vec<u8> {
        if !large {
            return self.bytes(kind, n);
        }
        match kind {
            Kind::Fp8 => self.fp8_large(n),
            Kind::Fp16 => self
                .f16_large(n / 2)
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
            Kind::Tf32 | Kind::Tf32Accumulate => self
                .f32_large(n / 4)
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
        }
    }

    /// `n` bytes of operands of `kind`.
    fn bytes(&mut self, kind: Kind, n: usize) -> Vec<u8> {
        match kind {
            Kind::Fp8 => self.fp8(n),
            Kind::Fp16 => self
                .f16(n / 2)
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
            Kind::Tf32 | Kind::Tf32Accumulate => self
                .f32(n / 4)
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
        }
    }
}

/// The state kernels (kernels/state.cu) against the encoder graph's cache
/// rule, at each lookahead: at a step, a cached position older than the
/// cache's length is masked for every query frame, the new frames never are;
/// after it, each ring head has moved by the step's frames and the length has
/// grown by them up to the cache's size. Rows the index does not name are
/// left as they were.
#[test]
fn the_state_kernels_mask_the_empty_cache_and_advance_the_rings() {
    let (ctx, stream) = device();
    let include: PathBuf = std::env::var_os("VOXASR_CUDA_INCLUDE")
        .expect("VOXASR_CUDA_INCLUDE is not set: the gpu feature's tests need it")
        .into();
    let dir = tempfile::tempdir().unwrap();
    for (ms, sh) in every_shape() {
        let module = voxasr_backend_cuda::module_in(
            &ctx,
            "state.cu",
            &sh.source(voxasr_backend_cuda::STATE_CU),
            &include,
            dir.path(),
        )
        .unwrap();
        state_kernels_at(&stream, &module, sh, &ms);
    }
}

fn state_kernels_at(
    stream: &Arc<CudaStream>,
    module: &Arc<cudarc::driver::CudaModule>,
    sh: Shape,
    ms: &str,
) {
    // The encoder's cache: CACHED frames, T new a step, a ring of CACHED + T
    // for attention and of 8 + T for the convolution.
    let (cached, t, frames, slots) = (
        sh.cached as i32,
        sh.t as i32,
        sh.frames() as i32,
        sh.conv_slots() as i32,
    );
    let (row, meta) = (64usize, 16usize);
    // head, convolution head and length a row, with every wrap (the rings'
    // last two slots to the first) and lengths from empty to full.
    let rows: [[i32; 3]; 8] = [
        [0, 0, 0],
        [frames - 2, slots - 2, 2],
        [frames - 1, slots - 1, 4],
        [5, 3, cached / 2 - 1],
        [36, 1, cached - 2],
        [1, 5, cached],
        [50, 7, cached - 1],
        [2, 2, 10],
    ];
    let idx: Vec<i32> = vec![5, 0, 7, 2, 4, 1];
    let mut host = vec![0xABu8; rows.len() * row];
    for (r, m) in rows.iter().enumerate() {
        for (k, v) in m.iter().enumerate() {
            let at = r * row + meta + 4 * k;
            host[at..at + 4].copy_from_slice(&v.to_le_bytes());
        }
    }
    let n = idx.len();
    let slab = stream.clone_htod(&host).unwrap();
    let d_idx = stream.clone_htod(&idx).unwrap();
    let mut head = stream.alloc_zeros::<i32>(n).unwrap();
    let mut chead = stream.alloc_zeros::<i32>(n).unwrap();
    let mut mask = stream
        .clone_htod(&vec![0xFFu8; n * (t * frames) as usize])
        .unwrap();
    let mut fmask = stream.clone_htod(&vec![0xFFu8; n * t as usize]).unwrap();
    let (row64, meta64, n32) = (row as u64, meta as u64, n as i32);
    let step_in = module.load_function("step_in").unwrap();
    let step_out = module.load_function("step_out").unwrap();
    let blocks = |grid: u32| LaunchConfig {
        grid_dim: (grid, 1, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    };
    // SAFETY: every buffer is sized for `n` step rows over `rows.len()` state
    // rows of `row` bytes, and the index names only rows in the slab.
    unsafe {
        stream
            .launch_builder(&step_in)
            .arg(&d_idx)
            .arg(&slab)
            .arg(&row64)
            .arg(&meta64)
            .arg(&mut head)
            .arg(&mut chead)
            .arg(&mut mask)
            .arg(&mut fmask)
            .launch(blocks(n as u32))
            .unwrap();
    }
    let (head, chead) = (
        stream.clone_dtoh(&head).unwrap(),
        stream.clone_dtoh(&chead).unwrap(),
    );
    let (mask, fmask) = (
        stream.clone_dtoh(&mask).unwrap(),
        stream.clone_dtoh(&fmask).unwrap(),
    );
    for (i, &r) in idx.iter().enumerate() {
        let [h, c, len] = rows[r as usize];
        assert_eq!(
            (head[i], chead[i]),
            (h, c),
            "{ms} ms: step row {i}, state row {r}: heads"
        );
        for q in 0..t {
            for p in 0..frames {
                let got = mask[i * (t * frames) as usize + (q * frames + p) as usize];
                assert_eq!(
                    got,
                    u8::from(p < cached - len),
                    "{ms} ms: step row {i}, state row {r} of length {len}: query frame {q}, position {p}"
                );
            }
        }
    }
    assert!(
        fmask.iter().all(|&b| b == 0),
        "{ms} ms: the convolution's mask: {fmask:?}"
    );
    let mut slab = slab;
    // SAFETY: as for step_in.
    unsafe {
        stream
            .launch_builder(&step_out)
            .arg(&d_idx)
            .arg(&mut slab)
            .arg(&row64)
            .arg(&meta64)
            .arg(&n32)
            .launch(blocks(1))
            .unwrap();
    }
    let after = stream.clone_dtoh(&slab).unwrap();
    let mut want = host.clone();
    for &r in &idx {
        let [h, c, len] = rows[r as usize];
        for (k, v) in [(h + t) % frames, (c + t) % slots, (len + t).min(cached)]
            .iter()
            .enumerate()
        {
            let at = r as usize * row + meta + 4 * k;
            want[at..at + 4].copy_from_slice(&v.to_le_bytes());
        }
    }
    for (r, (a, w)) in after.chunks(row).zip(want.chunks(row)).enumerate() {
        assert_eq!(a, w, "{ms} ms: state row {r} after step_out");
    }
}

/// A source's kernels: each `__global__` function, and each RES_LN instance.
fn kernel_names(src: &str) -> Vec<String> {
    let text = src.replace("\\\n", " ");
    let mut names: Vec<String> = text
        .split("__global__ void")
        .skip(1)
        .map(|part| {
            let rest = part.trim_start();
            let rest = rest
                .strip_prefix("__launch_bounds__")
                .map_or(rest, |r| r[r.find(')').unwrap() + 1..].trim_start());
            rest.chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect()
        })
        .filter(|n: &String| n != "name")
        .collect();
    names.extend(
        src.lines()
            .filter_map(|l| l.strip_prefix("RES_LN("))
            .map(|r| r.split(',').next().unwrap().to_owned()),
    );
    names
}

/// `src` without its `#ifdef CALIB16` blocks: what a serving build compiles.
fn without_calib16(src: &str) -> String {
    let mut out = String::new();
    let mut calib = false;
    for line in src.lines() {
        match line.trim() {
            "#ifdef CALIB16" => calib = true,
            "#endif" if calib => calib = false,
            _ if !calib => {
                out.push_str(line);
                out.push('\n');
            }
            _ => {}
        }
    }
    out
}

/// Every kernel of layer.cu and state.cu at each lookahead, as NVRTC builds
/// it for this card, of layer.cu as calibration builds it (CALIB16), and of
/// greedy.cu at each release's vocabulary: its registers, local and static
/// shared memory, printed; none keeps anything in local memory.
#[test]
fn no_kernel_spills_to_local_memory_at_any_lookahead() {
    let (ctx, _) = device();
    let include: PathBuf = std::env::var_os("VOXASR_CUDA_INCLUDE")
        .expect("VOXASR_CUDA_INCLUDE is not set: the gpu feature's tests need it")
        .into();
    let dir = tempfile::tempdir().unwrap();
    let mut spilled = Vec::new();
    for (ms, sh) in every_shape() {
        for (file, src, calib) in [
            ("layer.cu", voxasr_backend_cuda::LAYER_CU, false),
            ("layer.cu", voxasr_backend_cuda::LAYER_CU, true),
            ("state.cu", voxasr_backend_cuda::STATE_CU, false),
        ] {
            let (source, names) = match calib {
                false => (sh.source(src), kernel_names(&without_calib16(src))),
                true => (
                    format!("#define CALIB16\n{}", sh.source(src)),
                    kernel_names(src),
                ),
            };
            let module =
                voxasr_backend_cuda::module_in(&ctx, file, &source, &include, dir.path()).unwrap();
            let file = if calib { "layer.cu, CALIB16" } else { file };
            assert!(names.len() >= 4, "{file}: kernels {names:?}");
            for name in names {
                let f = module
                    .load_function(&name)
                    .unwrap_or_else(|e| panic!("{file}: {name}: {e}"));
                let (regs, local, shared) = (
                    f.num_regs().unwrap(),
                    f.local_size_bytes().unwrap(),
                    f.shared_size_bytes().unwrap(),
                );
                eprintln!(
                    "{ms}, {file} {name}: {regs} registers, {local} B local, {shared} B shared"
                );
                if local > 0 {
                    spilled.push(format!("{ms}, {name}: {local} B"));
                }
            }
        }
    }
    // The English release's vocabulary and the multilingual one's, blanks included.
    for vocab in [1025, 13088] {
        let source = format!(
            "{}{}",
            voxasr_backend_cuda::greedy::header(vocab),
            voxasr_backend_cuda::GREEDY_CU
        );
        let module =
            voxasr_backend_cuda::module_in(&ctx, "greedy.cu", &source, &include, dir.path())
                .unwrap();
        let names = kernel_names(voxasr_backend_cuda::GREEDY_CU);
        assert!(
            names.iter().any(|n| n == "prompt_relu"),
            "greedy.cu: kernels {names:?}"
        );
        for name in names {
            let f = module
                .load_function(&name)
                .unwrap_or_else(|e| panic!("greedy.cu: {name}: {e}"));
            let (regs, local, shared) = (
                f.num_regs().unwrap(),
                f.local_size_bytes().unwrap(),
                f.shared_size_bytes().unwrap(),
            );
            eprintln!(
                "vocabulary {vocab}, greedy.cu {name}: {regs} registers, {local} B local, {shared} B shared"
            );
            if local > 0 {
                spilled.push(format!("vocabulary {vocab}, {name}: {local} B"));
            }
        }
    }
    assert!(spilled.is_empty(), "kernels with local memory: {spilled:?}");
}

/// A greedy step clears which rows saturated before it: its references
/// saturate no row, so every flag set before the step must read clear after.
#[test]
fn a_greedy_step_clears_the_rows_saturated_before_it() {
    let (ctx, stream) = device();
    let dir: PathBuf = std::env::var_os("VOXASR_PACKAGE")
        .expect("VOXASR_PACKAGE is not set: the gpu feature's tests need it")
        .into();
    let refs: PathBuf = std::env::var_os("VOXASR_GREEDY_REFS")
        .expect("VOXASR_GREEDY_REFS is not set: greedy search's references at 160 ms")
        .into();
    let opened = voxasr_backend_cuda::Opened::open(&dir).unwrap();
    let look = opened
        .meta
        .lookaheads
        .iter()
        .find(|l| l.right == 1)
        .unwrap();
    let params = voxasr_backend_cuda::params::Greedy {
        rt: &opened.runtime,
        blank: opened.meta.decoder.blank,
        symbols: opened.meta.decoder.symbols,
        frames: look.framing.frames,
    };
    let ranges = Ranges::of(&ctx, 160, Precision::Fp8).unwrap();
    let gr = voxasr_backend_cuda::greedy::Greedy::with(
        &ctx,
        &params,
        &refs,
        None,
        stream.clone(),
        &ranges,
    )
    .unwrap();
    let (_, sat) = gr.out();
    // SAFETY: the flags are a byte a row, `gr.rows` of them, live past the step.
    unsafe {
        cudarc::driver::result::memset_d8_async(ptr(sat, &stream), 1, gr.rows, stream.cu_stream())
            .unwrap()
    };
    gr.step().unwrap();
    let got = stream.clone_dtoh(sat).unwrap();
    let set = got.iter().filter(|&&b| b != 0).count();
    assert_eq!(
        set, 0,
        "{set} of {} rows still flagged saturated after a step",
        gr.rows
    );
}

/// A step's products at a lookahead, as the layers, greedy search and the
/// pre-encoder make them: (what, kind, m, k, product rows a stream row, runs a
/// step, bias). An fp16 product with a bias has the ReLU too.
type Step = (&'static str, Kind, usize, usize, usize, usize, bool);

/// The products at `ms` in `precision`: T frames a row for the layers and
/// greedy search's encoder projection, each frame's up to 10 symbols for the
/// rest of greedy search, the pre-encoder's positions after each of its
/// convolutions.
fn step(ms: u32, precision: Precision) -> Vec<Step> {
    use voxasr_backend_cuda::pre::{CH, MEL, conv_len};
    let (t, window) = (shape(ms).t, framing(ms).1);
    let (t2, t3) = (
        conv_len(conv_len(window)),
        conv_len(conv_len(conv_len(window))),
    );
    let (m2, m3) = (conv_len(conv_len(MEL)), conv_len(conv_len(conv_len(MEL))));
    let symbols = 10 * t;
    let layer = match precision {
        Precision::Fp8 => Kind::Fp8,
        Precision::Fp16 => Kind::Fp16,
    };
    vec![
        ("q, out, pw2", layer, 1024, 1024, t, 3 * 24, false),
        ("kv, pw1", layer, 2048, 1024, t, 2 * 24, false),
        ("ff linear1", layer, 4096, 1024, t, 2 * 24, false),
        ("ff linear2", layer, 1024, 4096, t, 2 * 24, false),
        ("joint.enc", Kind::Tf32, 640, 1024, t, 1, true),
        ("joint.pred", Kind::Tf32, 640, 640, 1, symbols, true),
        ("joint.out", Kind::Tf32, 1025, 640, 1, symbols, true),
        ("lstm input", Kind::Tf32, 2560, 640, 1, 2 * symbols, false),
        (
            "lstm recurrent",
            Kind::Tf32Accumulate,
            2560,
            640,
            1,
            2 * symbols,
            false,
        ),
        ("pre_encode.conv.3", Kind::Fp16, CH, CH, t2 * m2, 1, true),
        ("pre_encode.conv.6", Kind::Fp16, CH, CH, t3 * m3, 1, true),
        ("pre_encode.out", Kind::Fp16, 1024, CH * m3, t3, 1, false),
    ]
}

/// `steps` and the multilingual release's projector products at `ms`
/// (greedy.rs `plans`), which no range table has: the position test's.
fn with_the_projector(mut steps: Vec<Step>, ms: u32) -> Vec<Step> {
    // prompt_intermediate_size in nemotron-3.5-asr-streaming-0.6b's config.json.
    const WIDTH: usize = 2048;
    let t = shape(ms).t;
    steps.push(("prompt.linear_1", Kind::Tf32, WIDTH, 1024, t, 1, false));
    steps.push(("prompt.linear_2", Kind::Tf32, 1024, WIDTH, t, 1, true));
    steps
}

/// The lookahead the table search and the probes run at: `VOXASR_LOOKAHEAD`,
/// 160 ms if unset.
fn search_ms() -> u32 {
    let ms = std::env::var("VOXASR_LOOKAHEAD").map_or(160, |v| {
        v.parse().expect("VOXASR_LOOKAHEAD is a lookahead in ms")
    });
    assert!(
        LOOKAHEADS_MS.contains(&ms),
        "the backend runs {LOOKAHEADS_MS:?}"
    );
    ms
}

/// The table search's grid, in streams: the backend's own buckets up to
/// $VOXASR_RANGE_TOP (512 if unset), the most rows a step runs on a card
/// whose table the search finds. The checks run on each card's own table's
/// grid, `buckets` to its last top.
static SEARCH_GRID: LazyLock<Vec<usize>> = LazyLock::new(|| {
    buckets(std::env::var("VOXASR_RANGE_TOP").map_or(512, |v| {
        v.parse().expect("VOXASR_RANGE_TOP is a count of streams")
    }))
});

fn bytes_of(kind: Kind) -> usize {
    match kind {
        Kind::Fp8 => 1,
        Kind::Fp16 => 2,
        Kind::Tf32 | Kind::Tf32Accumulate => 4,
    }
}

/// A step product's operands for up to `streams` streams, random.
struct Operands {
    w: CudaSlice<u8>,
    x: CudaSlice<u8>,
    /// D's starting bytes, which an accumulating product adds to.
    c: Vec<u8>,
    d: CudaSlice<u8>,
    bias: CudaSlice<u8>,
    scale: CudaSlice<f32>,
    ws: CudaSlice<u8>,
}

impl Operands {
    fn new(stream: &Arc<CudaStream>, rng: &mut Lcg, step: &Step, streams: usize) -> Self {
        Self::drawn(stream, rng, step, streams, false)
    }

    /// `new`, its values of large magnitude when `large`.
    fn drawn(
        stream: &Arc<CudaStream>,
        rng: &mut Lcg,
        step: &Step,
        streams: usize,
        large: bool,
    ) -> Self {
        let &(_, kind, m, k, per, _, _) = step;
        let (n, b) = (streams * per, bytes_of(kind));
        // D is fp16 for the FP8 and fp16 products, f32 for TF32.
        let db = if kind == Kind::Fp8 { 2 } else { b };
        let c = rng.draw(
            if kind == Kind::Fp8 { Kind::Fp16 } else { kind },
            n * m * db,
            large,
        );
        Self {
            w: stream
                .clone_htod(&rng.draw(kind, m * k * b, large))
                .unwrap(),
            x: stream
                .clone_htod(&rng.draw(kind, n * k * b, large))
                .unwrap(),
            d: stream.clone_htod(&c).unwrap(),
            c,
            bias: stream.clone_htod(&rng.draw(kind, m * b, large)).unwrap(),
            scale: stream.clone_htod(&[1.0f32 / 16.0]).unwrap(),
            ws: stream.alloc_zeros::<u8>(WORKSPACE).unwrap(),
        }
    }

    /// The product as the crate makes it, with the heuristic's pick at
    /// `pinned` product rows.
    fn product(
        &self,
        handle: &Handle,
        stream: &Arc<CudaStream>,
        step: &Step,
        pin: Pin,
    ) -> Result<Product, LtError> {
        self.product_under(handle, stream, step, pin, lt::SERVED)
    }

    /// `product` under the batch invariance flags `flags`.
    fn product_under(
        &self,
        handle: &Handle,
        stream: &Arc<CudaStream>,
        step: &Step,
        pin: Pin,
        flags: lt::Invariance,
    ) -> Result<Product, LtError> {
        let &(what, kind, m, k, _, _, bias) = step;
        let (m, k, rows) = (m as u64, k as u64, pin.rows);
        let b = if bias { ptr(&self.bias, stream) } else { 0 };
        let s = ptr(&self.scale, stream);
        pin.product(|choice| match kind {
            Kind::Fp8 => Product::fp8_candidate(
                handle, what, m, k, rows, TO_F16, s, s, s, WORKSPACE, choice, flags,
            ),
            Kind::Fp16 => {
                Product::fp16_candidate(handle, what, m, k, rows, b, bias, WORKSPACE, choice, flags)
            }
            Kind::Tf32 | Kind::Tf32Accumulate => Product::tf32_candidate(
                handle,
                what,
                m,
                k,
                rows,
                b,
                kind == Kind::Tf32Accumulate,
                WORKSPACE,
                choice,
                flags,
            ),
        })
    }

    /// `p` at `n` product rows, D in `d`.
    fn run(
        &self,
        handle: &Handle,
        stream: &Arc<CudaStream>,
        p: &Product,
        n: usize,
        d: &CudaSlice<u8>,
    ) {
        self.run_on(handle, stream, p, n, &self.x, d)
    }

    /// `run` on `x` in place of the operands' own.
    fn run_on(
        &self,
        handle: &Handle,
        stream: &Arc<CudaStream>,
        p: &Product,
        n: usize,
        x: &CudaSlice<u8>,
        d: &CudaSlice<u8>,
    ) {
        // SAFETY: w is m x k, x and d hold at least n rows, ws WORKSPACE bytes, all live past the run.
        unsafe {
            p.run(
                handle,
                n as u64,
                ptr(&self.w, stream),
                ptr(x, stream),
                ptr(d, stream),
                ptr(&self.ws, stream),
                stream.cu_stream() as _,
            )
            .unwrap()
        }
    }

    /// D's bytes for `p` at `n` product rows, from the same starting D each time.
    fn d_at(
        &self,
        handle: &Handle,
        stream: &Arc<CudaStream>,
        p: &Product,
        n: usize,
        row: usize,
    ) -> Vec<u8> {
        let d = stream.clone_htod(&self.c[..n * row]).unwrap();
        self.run(handle, stream, p, n, &d);
        stream.clone_dtoh(&d).unwrap()
    }
}

/// Inputs with every stream's rows the same block of distinct rows, each
/// with every stream's starting D the same: `BLOCKS` of them, for one step
/// product, up to `streams` streams.
struct Blocks {
    x: Vec<CudaSlice<u8>>,
    c: Vec<Vec<u8>>,
    /// One stream's rows of D, in bytes.
    block: usize,
}

/// How many independent inputs decide a product clean: one random input
/// passed pre_encode.conv.6 at 3 to 32 streams that another failed.
const BLOCKS: usize = 3;

/// One input of a range's position check: its generator's seed, and
/// whether its values are of large magnitude.
#[derive(Debug, Clone, Copy)]
struct Draw {
    seed: u64,
    large: bool,
}

/// A seed from the lookahead, the product, the range and the draw alone
/// (FNV-1a), so a range's inputs do not depend on which lookaheads,
/// products or ranges were drawn before it.
fn seed_of(ms: u32, what: &str, low: usize, top: usize, draw: usize) -> u64 {
    format!("{ms} {what} {low} {top} {draw}")
        .bytes()
        .fold(0xcbf2_9ce4_8422_2325, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
        })
}

/// The range `low..=top`'s draws: `n` seeded, then one of large magnitude.
fn range_draws(ms: u32, what: &str, low: usize, top: usize, n: usize) -> Vec<Draw> {
    (0..=n)
        .map(|i| Draw {
            seed: seed_of(ms, what, low, top, i),
            large: i == n,
        })
        .collect()
}

/// The position test's draws a range: a pick that fails one draw in eight
/// fails one of these with probability 0.986, one in sixteen with 0.87.
/// They find such picks; they do not show there are none.
const POSITION_DRAWS: usize = 32;

/// A draw's operands (its own weights, bias and starting D) and its block
/// of rows, up to `streams` streams.
fn drawn(stream: &Arc<CudaStream>, step: &Step, streams: usize, d: Draw) -> (Operands, Blocks) {
    let &(_, kind, m, k, per, _, _) = step;
    let mut rng = Lcg(d.seed);
    let ops = Operands::drawn(stream, &mut rng, step, streams, d.large);
    let row = m * if kind == Kind::Fp8 { 2 } else { bytes_of(kind) };
    let d_kind = if kind == Kind::Fp8 { Kind::Fp16 } else { kind };
    let x = rng
        .draw(kind, per * k * bytes_of(kind), d.large)
        .repeat(streams);
    let c = rng.draw(d_kind, per * row, d.large).repeat(streams);
    let blocks = Blocks {
        x: vec![stream.clone_htod(&x).unwrap()],
        c: vec![c],
        block: per * row,
    };
    (ops, blocks)
}

impl Blocks {
    fn new(stream: &Arc<CudaStream>, rng: &mut Lcg, step: &Step, streams: usize) -> Self {
        let &(_, kind, m, k, per, _, _) = step;
        let row = m * if kind == Kind::Fp8 { 2 } else { bytes_of(kind) };
        let d_kind = if kind == Kind::Fp8 { Kind::Fp16 } else { kind };
        let (mut x, mut c) = (Vec::new(), Vec::new());
        for _ in 0..BLOCKS {
            x.push(
                stream
                    .clone_htod(&rng.bytes(kind, per * k * bytes_of(kind)).repeat(streams))
                    .unwrap(),
            );
            c.push(rng.bytes(d_kind, per * row).repeat(streams));
        }
        Self {
            x,
            c,
            block: per * row,
        }
    }

    /// Whether `p` at `streams` streams gives every stream the same block of
    /// D on every input: then a hash of the inputs' blocks, which a product
    /// giving the same bytes at another count matches.
    fn same(
        &self,
        ops: &Operands,
        handle: &Handle,
        stream: &Arc<CudaStream>,
        p: &Product,
        streams: usize,
        per: usize,
    ) -> Option<u64> {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        for (x, c) in self.x.iter().zip(&self.c) {
            let d = stream.clone_htod(&c[..streams * self.block]).unwrap();
            ops.run_on(handle, stream, p, streams * per, x, &d);
            let d = stream.clone_dtoh(&d).unwrap();
            let b = self.block;
            if (1..streams).any(|i| d[i * b..][..b] != d[..b]) {
                return None;
            }
            d[..b].hash(&mut h);
        }
        Some(h.finish())
    }
}

/// The ranges' tops on this card: its table's, or the RTX PRO 6000's.
fn tops(ranges: &Ranges) -> &'static [usize] {
    ranges.table.map_or(TABLES[0].tops, |t| t.tops)
}

/// Within a range a product runs one algorithm,
/// so a row's D is the same bytes at every row count the range holds. Each
/// count's product is made as the crate makes it, through the range lookup,
/// at the range's lowest count and each bucket in it, against its top.
#[test]
fn a_rows_product_is_the_same_bytes_at_every_row_count_of_its_range() {
    let (ctx, stream) = device();
    let handle = Handle::new().unwrap();
    let mut rng = Lcg(1);
    let mut differ = Vec::new();
    for (ms, precision) in runs() {
        let ranges = Ranges::of(&ctx, ms, precision).unwrap();
        eprintln!("{}: {ranges}", ctx.name().unwrap());
        let tops = tops(&ranges);
        for step in &step(ms, precision) {
            let &(what, kind, m, k, per, _, _) = step;
            let ops = Operands::new(&stream, &mut rng, step, *tops.last().unwrap());
            let row = m * if kind == Kind::Fp8 { 2 } else { bytes_of(kind) };
            for (r, &top) in tops.iter().enumerate() {
                let low = if r == 0 { 1 } else { tops[r - 1] + 1 };
                let at = |streams: usize| {
                    ops.product(
                        &handle,
                        &stream,
                        step,
                        ranges.pin(what, kind, m, k, per, streams),
                    )
                    .and_then(|p| p.running_at(&handle, (streams * per) as u64))
                    .unwrap_or_else(|e| {
                        panic!("{ms} ms in {precision}: {what} at {streams} streams ({low} to {top}): {e}")
                    })
                };
                let pinned = at(top);
                eprintln!(
                    "{ms} ms in {precision}: {what}, {low} to {top} streams: pinned at {} rows, {}",
                    pinned.pinned_at(),
                    pinned.describe()
                );
                let whole = ops.d_at(&handle, &stream, &pinned, top * per, row);
                let counts = std::iter::once(low).chain(
                    buckets(*tops.last().unwrap())
                        .into_iter()
                        .filter(|&b| b > low && b < top),
                );
                for streams in counts {
                    let n = streams * per;
                    let d = ops.d_at(&handle, &stream, &at(streams), n, row);
                    let rows = (0..n)
                        .filter(|&i| d[i * row..][..row] != whole[i * row..][..row])
                        .count();
                    if rows > 0 {
                        differ.push(format!(
                        "{ms} ms in {precision}: {what} at {streams} streams ({low} to {top}): {rows} of {n} rows"
                    ));
                    }
                }
            }
        }
    }
    assert!(
        differ.is_empty(),
        "rows differ from the same rows at the range's top: {differ:#?}"
    );
}

/// A stream's result does not depend on where it
/// sits among the step's streams. With every stream's rows the same block
/// of inputs (distinct rows, as one stream's frames or positions are) and
/// the same starting D, every stream's block of D is the same bytes, at
/// each range's lowest count and every bucket in it, on each of the range's
/// POSITION_DRAWS seeded draws and its large-magnitude one.
#[test]
fn a_streams_product_is_the_same_bytes_at_every_position() {
    let (ctx, stream) = device();
    let handle = Handle::new().unwrap();
    let mut differ = Vec::new();
    for (ms, precision) in runs() {
        let ranges = Ranges::of(&ctx, ms, precision).unwrap();
        let tops = tops(&ranges);
        for step in &with_the_projector(step(ms, precision), ms) {
            let &(what, kind, m, k, per, _, _) = step;
            let most = *tops.last().unwrap();
            for (r, &top) in tops.iter().enumerate() {
                let low = if r == 0 { 1 } else { tops[r - 1] + 1 };
                let draws = range_draws(ms, what, low, top, POSITION_DRAWS);
                let counts: Vec<usize> = std::iter::once(low)
                    .chain(buckets(most).into_iter().filter(|&b| b > low && b <= top))
                    .collect();
                // Each count's failing draws, and the algorithm it ran.
                let mut bad = vec![(Vec::new(), String::new()); counts.len()];
                // One draw's inputs on the card at a time: a range's draws
                // held together take 28 GB at 1120 ms (pre_encode.conv.3 to
                // 512 streams), more than an L4 has.
                for (i, &d) in draws.iter().enumerate() {
                    let (ops, blocks) = drawn(&stream, step, top, d);
                    for (c, &streams) in counts.iter().enumerate() {
                        let p = ops
                            .product(
                                &handle,
                                &stream,
                                step,
                                ranges.pin(what, kind, m, k, per, streams),
                            )
                            .and_then(|p| p.running_at(&handle, (streams * per) as u64))
                            .unwrap_or_else(|e| {
                                panic!("{ms} ms in {precision}: {what} at {streams} streams: {e}")
                            });
                        bad[c].1 = p.describe();
                        if blocks
                            .same(&ops, &handle, &stream, &p, streams, per)
                            .is_none()
                        {
                            bad[c].0.push(i);
                        }
                    }
                }
                let name = |i: usize| {
                    if draws[i].large {
                        "large".to_string()
                    } else {
                        i.to_string()
                    }
                };
                for (streams, (bad, config)) in counts.iter().zip(&bad) {
                    if !bad.is_empty() {
                        differ.push(format!(
                            "{ms} ms in {precision}: {what} at {streams} streams ({config}): draws {} of {}",
                            bad.iter().map(|&i| name(i)).collect::<Vec<_>>().join(", "),
                            draws.len()
                        ));
                    }
                }
            }
        }
    }
    assert!(
        differ.is_empty(),
        "one stream's input gives other bytes at other positions: {differ:#?}"
    );
}

/// NVRTC's first error line in a failed compile, or the error itself.
fn first_error(e: &NvrtcError) -> String {
    match e {
        NvrtcError::Compile { log, .. } => log
            .lines()
            .find(|l| l.contains("error"))
            .unwrap_or(log.as_str())
            .trim()
            .to_owned(),
        e => e.to_string(),
    }
}

/// Every kernel the image runs, each lookahead group's modules and the
/// isolator's, built by NVRTC against VOXASR_CUDA_INCLUDE for the fp16 floor
/// and the two cards tested: the image's trimmed headers are all the kernels
/// need. No card needed; tools/image/check.sh runs it with an image's
/// headers and NVRTC.
#[test]
fn every_kernel_builds_against_the_cuda_include() {
    use voxasr_backend_cuda::backend::{FP16_FLOOR, modules};
    let nvrtc = Nvrtc {
        include: PathBuf::from(std::env::var("VOXASR_CUDA_INCLUDE").expect("VOXASR_CUDA_INCLUDE")),
    };
    for arch in [FP16_FLOOR, (8, 9), (12, 0)].map(nvrtc::arch) {
        for (ms, sh) in every_shape() {
            let vocab = match sh.cached {
                ENGLISH_CACHE => ENGLISH_VOCAB,
                _ => OTHER_VOCAB,
            };
            for (name, src) in modules(sh, vocab) {
                nvrtc
                    .compile(&src, name, &arch)
                    .unwrap_or_else(|e| panic!("{ms}, vocabulary {vocab}, {name} for {arch}: {e}"));
            }
        }
        nvrtc
            .compile(voxasr_backend_cuda::ISOLATOR_CU, "isolator.cu", &arch)
            .unwrap_or_else(|e| panic!("isolator.cu for {arch}: {e}"));
    }
}

/// The fp16 floor: every kernel module a group builds
/// (backend::modules), at each lookahead, builds for the fp16 floor
/// (backend::FP16_FLOOR) with the backend's NVRTC options, and at each
/// lookahead some module does not build for the architecture below it, so
/// no older card runs the fp16 path. No card needed: NVRTC and the CUDA
/// headers alone (VOXASR_CUDA_INCLUDE).
#[test]
fn every_kernel_module_builds_for_the_fp16_floor_and_none_below() {
    use voxasr_backend_cuda::backend::{FP16_FLOOR, modules};
    let nvrtc = Nvrtc {
        include: PathBuf::from(std::env::var("VOXASR_CUDA_INCLUDE").expect("VOXASR_CUDA_INCLUDE")),
    };
    // The architecture just below the floor, among Maxwell's, Pascal's and
    // Volta's and every one this NVRTC builds for.
    let mut all = vec![
        (5, 0),
        (5, 2),
        (5, 3),
        (6, 0),
        (6, 1),
        (6, 2),
        (7, 0),
        (7, 2),
    ];
    all.extend(nvrtc::supported().unwrap());
    let below = all
        .into_iter()
        .filter(|c| *c < FP16_FLOOR)
        .max()
        .expect("an architecture below the floor");
    let (floor, under) = (nvrtc::arch(FP16_FLOOR), nvrtc::arch(below));
    let mut refusals = std::collections::BTreeSet::new();
    for ms in lookaheads() {
        let mut built_below = 0;
        for (name, src) in modules(shape(ms), ENGLISH_VOCAB) {
            let cubin = nvrtc
                .compile(&src, name, &floor)
                .unwrap_or_else(|e| panic!("{ms} ms {name} for {floor}: {e}"));
            assert!(
                cubin.starts_with(nvrtc::ELF),
                "{ms} ms {name} for {floor}: not a cubin"
            );
            match nvrtc.compile(&src, name, &under) {
                Ok(_) => built_below += 1,
                Err(e) => {
                    refusals.insert(first_error(&e));
                }
            }
        }
        assert!(
            built_below < 5,
            "{ms} ms: every module builds for {under}, below the floor {floor}"
        );
    }
    eprintln!("every module builds for {floor}; for {under}: {refusals:?}");
}

/// Reported, run by name, no card needed: each kernel module a group
/// builds (backend::modules) at each lookahead of `lookaheads()`, compiled by
/// NVRTC with the backend's options for every architecture it supports and
/// the older ones below them; one line an architecture, with the first
/// error of each module that does not build (the fp16 floor,
/// backend::FP16_FLOOR).
#[test]
#[ignore = "a probe: run it by name"]
fn probe_kernel_modules_by_architecture() {
    let nvrtc = Nvrtc {
        include: PathBuf::from(std::env::var("VOXASR_CUDA_INCLUDE").expect("VOXASR_CUDA_INCLUDE")),
    };
    let supported = nvrtc::supported().unwrap();
    eprintln!(
        "NVRTC {:?} compiles for {supported:?}",
        nvrtc.version().unwrap()
    );
    let older = [
        (5, 0),
        (5, 2),
        (5, 3),
        (6, 0),
        (6, 1),
        (6, 2),
        (7, 0),
        (7, 2),
    ];
    let all = older
        .into_iter()
        .filter(|c| *c < supported[0])
        .chain(supported.iter().copied());
    for cap in all {
        let arch = nvrtc::arch(cap);
        let t = std::time::Instant::now();
        let mut failed = Vec::new();
        for ms in lookaheads() {
            for (name, src) in voxasr_backend_cuda::backend::modules(shape(ms), ENGLISH_VOCAB) {
                if let Err(e) = nvrtc.compile(&src, name, &arch) {
                    failed.push(format!("{ms} ms {name}: {}", first_error(&e)));
                }
            }
        }
        eprintln!(
            "{arch} ({:.0} s): {}",
            t.elapsed().as_secs_f64(),
            if failed.is_empty() {
                "every module builds".to_owned()
            } else {
                failed.join("; ")
            }
        );
    }
}

/// Reported, run by name: the largest one allocation the driver gives
/// against cuMemGetInfo's free, on a context and stream as a backend's start
/// makes them, from the stream as the slab is, bisected to 1 MiB, three times. Free less it is the margin
/// the start-up check must leave for its fit to allocate, in
/// FP8 or fp16. The card to itself.
#[test]
#[ignore = "a probe: run it by name"]
fn probe_largest_allocation_against_free() {
    const MIB: u64 = 1 << 20;
    let (_ctx, stream) = device();
    let free_now = || cudarc::driver::result::mem_get_info().unwrap();
    for round in 0..3 {
        let (free, total) = free_now();
        let (free, total) = (free as u64, total as u64);
        // Stream-ordered, as the slab's: a freed allocation goes back to the
        // pool, and to the driver only at the stream's next synchronisation.
        let fits = |n: u64| {
            let made = stream.alloc_zeros::<u8>(n as usize).is_ok();
            stream.synchronize().unwrap();
            made
        };
        let largest = if fits(free) {
            free
        } else {
            let (mut lo, mut hi) = (0u64, free);
            while hi - lo > MIB {
                let mid = lo + (hi - lo) / 2;
                if fits(mid) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            lo
        };
        eprintln!(
            "round {round}: free {free} of {total}; the largest allocation {largest}, {} bytes ({:.1} MiB) under free; free after {}",
            free - largest,
            (free - largest) as f64 / MIB as f64,
            free_now().0
        );
    }
}

/// lt::BARRED's algorithms are never made. On the RTX PRO 6000 with
/// cuBLASLt 13.8.0 the heuristic offers them where main's 160 ms table took
/// them on 2026-11-07: ff linear1's third alternative at 2 rows (tile 13)
/// and kv, pw1's at 80 rows (tile 313). There, and on any card, nothing the
/// heuristic's first eight make is barred, and the heuristic's own pick
/// standing in passes over a barred one.
#[test]
fn the_barred_algorithms_are_refused_where_the_heuristic_offers_them() {
    let (ctx, stream) = device();
    let handle = Handle::new().unwrap();
    let rtx = Ranges::of(&ctx, 160, Precision::Fp8)
        .unwrap()
        .table
        .is_some_and(|t| t.card == TABLES[0].card && t.cublaslt == TABLES[0].cublaslt);
    let steps = step(160, Precision::Fp8);
    for (what, rows, at) in [("ff linear1", 2u64, 3usize), ("kv, pw1", 80, 3)] {
        let step = steps.iter().find(|s| s.0 == what).unwrap();
        let ops = Operands::new(&stream, &mut Lcg(1), step, 1);
        let pin = |choice, fallback| Pin {
            rows,
            choice,
            fallback,
            algo: None,
        };
        let mut refused = Vec::new();
        for choice in 0..8 {
            match ops.product(&handle, &stream, step, pin(choice, false)) {
                Ok(p) => assert!(
                    !voxasr_backend_cuda::lt::barred(&p.config()),
                    "{what}: {}",
                    p.describe()
                ),
                Err(LtError::Barred { .. }) => refused.push(choice),
                Err(LtError::NoAlgorithm { .. }) => break,
                Err(e) => panic!("{what} at {rows} rows, choice {choice}: {e}"),
            }
        }
        if rtx {
            assert!(
                refused.contains(&at),
                "{what} at {rows} rows: refused {refused:?}, not {at}"
            );
        }
        let own = ops.product(&handle, &stream, step, pin(at, true)).unwrap();
        assert!(
            !voxasr_backend_cuda::lt::barred(&own.config()),
            "{what}: {}",
            own.describe()
        );
    }
}

/// An algorithm that adds its split-K partials in place or in the output
/// type (lt::reduces_outside_compute) is refused for a product whose output
/// is not fp32 and made for one whose output is. At
/// each lookahead's products, at 1, 8, 144 and 512 streams and each range's
/// lowest count and top, the heuristic's first eight: nothing made for an
/// FP8 or fp16 product adds its partials outside the compute type, nor does
/// the heuristic's own pick standing in, and no TF32 product's is refused
/// for it. With cuBLASLt 13.8.0 the heuristic offers one on the L4 as q,
/// out, pw2's own pick at 1,008 rows at 560 ms in fp16 (algo 5 tile 20
/// stages 7 split-K 2, in place), which put sums an fp16 step off, and on
/// the RTX PRO 6000 as pre_encode.out's fourth at 360 rows at 80 ms in fp16
/// (algo 21 tile 20 stages 10 split-K 7, in the output type); both are
/// refused. joint.out's committed pick at 8 streams, split-K 3 in the output
/// type, is made: at 160 ms in FP8 on the RTX PRO 6000, 560 ms in fp16 on
/// the L4.
#[test]
fn split_k_partials_outside_the_compute_type_are_refused_for_fp16_out_alone() {
    use voxasr_backend_cuda::lt::{Config, barred, reduces_outside_compute};
    let (ctx, stream) = device();
    let handle = Handle::new().unwrap();
    let card = |i: usize| {
        Ranges::of(&ctx, 160, Precision::Fp8)
            .unwrap()
            .table
            .is_some_and(|t| t.card == TABLES[i].card && t.cublaslt == TABLES[i].cublaslt)
    };
    let (rtx, l4) = (card(0), card(1));
    let mut wrong = Vec::new();
    // (ms, precision, product, rows, choice, algorithm): refused fp16-out ones, made fp32-out ones.
    let (mut refused, mut made) = (Vec::new(), Vec::new());
    for (ms, precision) in runs() {
        let ranges = Ranges::of(&ctx, ms, precision).unwrap();
        let mut counts = vec![1, 8, 144, 512];
        if ranges.table.is_some() {
            let tops = tops(&ranges);
            for (r, &top) in tops.iter().enumerate() {
                counts.extend([if r == 0 { 1 } else { tops[r - 1] + 1 }, top]);
            }
        }
        counts.sort_unstable();
        counts.dedup();
        for step in &step(ms, precision) {
            let &(what, kind, _, _, per, _, _) = step;
            let fp16_out = matches!(kind, Kind::Fp8 | Kind::Fp16);
            let ops = Operands::new(&stream, &mut Lcg(1), step, 1);
            for &streams in &counts {
                let rows = (streams * per) as u64;
                let at = |choice, fallback| Pin {
                    rows,
                    choice,
                    fallback,
                    algo: None,
                };
                let name = format!("{ms} ms in {precision}: {what} at {rows} rows");
                for choice in 0..8 {
                    match ops.product(&handle, &stream, step, at(choice, false)) {
                        Ok(p) if reduces_outside_compute(&p.config()) => {
                            if fp16_out {
                                wrong.push(format!(
                                    "{name}, choice {choice}, made: {}",
                                    p.describe()
                                ));
                            } else {
                                made.push((ms, precision, what, rows, choice, p.config()));
                            }
                        }
                        Ok(_) => {}
                        Err(LtError::Barred { algo, config, .. })
                            if !barred(&algo) && reduces_outside_compute(&algo) =>
                        {
                            if fp16_out {
                                refused.push((ms, precision, what, rows, choice, algo));
                            } else {
                                wrong.push(format!("{name}, choice {choice}, refused: {config}"));
                            }
                        }
                        Err(LtError::Barred { .. }) => {}
                        Err(LtError::NoAlgorithm { .. }) => break,
                        Err(e) => panic!("{name}, choice {choice}: {e}"),
                    }
                }
                let own = ops
                    .product(&handle, &stream, step, at(0, true))
                    .unwrap_or_else(|e| panic!("{name}, the own pick: {e}"));
                if fp16_out && reduces_outside_compute(&own.config()) {
                    wrong.push(format!("{name}, the own pick: {}", own.describe()));
                }
            }
        }
    }
    eprintln!(
        "split-K outside the compute type: {} refused for fp16 out, {} made for fp32 out",
        refused.len(),
        made.len()
    );
    assert!(
        wrong.is_empty(),
        "split-K partials outside the compute type made for fp16 out or refused for fp32 out: {wrong:#?}"
    );
    let ran = |ms, precision| runs().contains(&(ms, precision));
    let starts = |c: &Config, head: [u32; 5]| c[..5] == head;
    // (ms, precision, product, streams, choice, the algorithm's id, tile, stages, split-K, reduction; refused)
    type Case = (u32, Precision, &'static str, usize, usize, [u32; 5], bool);
    let mut cases: Vec<Case> = Vec::new();
    if l4 {
        cases.push((
            560,
            Precision::Fp16,
            "q, out, pw2",
            144,
            0,
            [5, 20, 7, 2, 1],
            true,
        ));
        cases.push((
            560,
            Precision::Fp16,
            "joint.out",
            8,
            3,
            [23, 18, 9, 3, 4],
            false,
        ));
    }
    if rtx {
        cases.push((
            80,
            Precision::Fp16,
            "pre_encode.out",
            120,
            3,
            [21, 20, 10, 7, 4],
            true,
        ));
        cases.push((
            160,
            Precision::Fp8,
            "joint.out",
            8,
            4,
            [23, 18, 9, 3, 4],
            false,
        ));
    }
    for (ms, precision, what, streams, choice, head, fp16_out) in cases {
        if !ran(ms, precision) {
            continue;
        }
        let per = step(ms, precision).iter().find(|s| s.0 == what).unwrap().4;
        let rows = (streams * per) as u64;
        let list = if fp16_out { &refused } else { &made };
        assert!(
            list.iter().any(
                |(m, p, w, r, c, a)| (*m, *p, *w, *r) == (ms, precision, what, rows)
                    && *c == choice
                    && starts(a, head)
            ),
            "{ms} ms in {precision}: {what} at {streams} streams, {rows} rows: no algorithm {head:?} {} at choice {choice}",
            if fp16_out { "refused" } else { "made" }
        );
    }
}

/// Every pick of this card's table at each lookahead, made at its range's
/// lowest count, gives the algorithm the table recorded for it, and none
/// is barred (lt::BARRED). A pick that moved would run the heuristic's own
/// pick in its range (Ranges::product); this names it.
#[test]
fn every_committed_pick_on_this_card_gives_its_recorded_algorithm() {
    let (ctx, stream) = device();
    let handle = Handle::new().unwrap();
    let mut barred = Vec::new();
    for (ms, precision) in runs() {
        let ranges = Ranges::of(&ctx, ms, precision).unwrap();
        if ranges.table.is_none() {
            eprintln!("{ms} ms in {precision}: no table on this card");
            continue;
        }
        let tops = tops(&ranges);
        for step in &step(ms, precision) {
            let &(what, kind, m, k, per, _, _) = step;
            let ops = Operands::new(&stream, &mut Lcg(1), step, 1);
            for (r, &top) in tops.iter().enumerate() {
                let low = if r == 0 { 1 } else { tops[r - 1] + 1 };
                let pin = ranges.pin(what, kind, m, k, per, low);
                match ops.product(&handle, &stream, step, pin) {
                    Err(e) => barred.push(format!("{ms} ms in {precision}: {what}, {low} to {top} streams: {e}")),
                    Ok(p) if pin.algo.is_some_and(|a| a != p.config()) => barred.push(format!(
                        "{ms} ms in {precision}: {what}, {low} to {top} streams: {} where the table recorded {:?}",
                        p.describe(),
                        pin.algo
                    )),
                    Ok(_) => {}
                }
            }
        }
    }
    assert!(
        barred.is_empty(),
        "committed picks barred or not their recorded algorithm: {barred:#?}"
    );
}

/// Reported, run by name: this card's table at VOXASR_LOOKAHEAD (160 if
/// unset) as src/ranges.rs holds it, each pick made at its range's lowest
/// count and printed with the algorithm it gives here (lt::Config), to
/// paste over the table's records; and how many differ from the records it
/// had.
#[test]
#[ignore = "a probe: run it by name"]
fn probe_records_of_committed_picks() {
    let (ctx, stream) = device();
    let ms = search_ms();
    let ranges = Ranges::of(&ctx, ms, search_precision()).unwrap();
    let handle = Handle::new().unwrap();
    let table = ranges.table.expect("a table for this card and lookahead");
    let mut out = String::new();
    let (mut differ, mut all, mut barred) = (0, 0, 0);
    for step in &step(ms, search_precision()) {
        let &(what, kind, m, k, per, _, _) = step;
        let ops = Operands::new(&stream, &mut Lcg(1), step, 1);
        let mut picks = Vec::new();
        for (r, &top) in table.tops.iter().enumerate() {
            let low = if r == 0 { 1 } else { table.tops[r - 1] + 1 };
            let pin = ranges.pin(what, kind, m, k, per, low);
            let exact = Pin {
                fallback: false,
                algo: None,
                ..pin
            };
            let config = match ops.product(&handle, &stream, step, exact) {
                Ok(p) => p.config(),
                Err(e @ LtError::Barred { .. }) => {
                    eprintln!("{ms} ms: {what}, {low} to {top} streams: barred, {e}");
                    (all, differ, barred) = (all + 1, differ + 1, barred + 1);
                    picks.push((pin.rows as usize / per, pin.choice, None));
                    continue;
                }
                Err(e) => panic!("{ms} ms: {what}, {low} to {top} streams: {e}"),
            };
            all += 1;
            if pin.algo != Some(config) {
                differ += 1;
            }
            picks.push((pin.rows as usize / per, pin.choice, Some(config)));
        }
        out += &format!(
            "        // {what}\n        ((Kind::{kind:?}, {m}, {k}, {per}), &{picks:?}),\n"
        );
    }
    eprintln!(
        "{ms} ms: {differ} of {all} picks give an algorithm other than their record, {barred} barred\n{out}"
    );
}

/// Reported, run by name: this card's table at VOXASR_LOOKAHEAD (160 if
/// unset), each range with whether every product's pick gives, at every
/// bucket of the range, the algorithm (lt::Config) the heuristic's own pick
/// gives there (its first not barred, as the search takes it), and the
/// ranges that do. Beside it, how many of those picks give that Config
/// from other bytes of cuBLASLt's than the own pick's (Product::algo), and
/// for the first in a range, the words that differ.
#[test]
#[ignore = "a probe: run it by name"]
fn probe_ranges_at_the_heuristics_own_picks() {
    let (ctx, stream) = device();
    let ms = search_ms();
    let ranges = Ranges::of(&ctx, ms, search_precision()).unwrap();
    let handle = Handle::new().unwrap();
    let table = ranges.table.expect("a table for this card and lookahead");
    let steps = step(ms, search_precision());
    let grid = buckets(*table.tops.last().unwrap());
    let most = *grid.last().unwrap();
    let ops: Vec<Operands> = steps
        .iter()
        .map(|s| Operands::new(&stream, &mut Lcg(1), s, most))
        .collect();
    let mut own_ranges = Vec::new();
    for (r, &top) in table.tops.iter().enumerate() {
        let low = if r == 0 { 1 } else { table.tops[r - 1] + 1 };
        let (mut differ, mut other_bytes, mut all) = (0, 0, 0);
        let mut first_other = String::new();
        for &streams in grid.iter().filter(|b| (low..=top).contains(*b)) {
            for (step, o) in steps.iter().zip(&ops) {
                let &(what, kind, m, k, per, _, _) = step;
                let made = |rows: u64, choice: usize| {
                    let pin = Pin {
                        rows,
                        choice,
                        fallback: false,
                        algo: None,
                    };
                    o.product(&handle, &stream, step, pin)
                        .map(|p| (p.config(), p.algo()))
                };
                let pin = ranges.pin(what, kind, m, k, per, streams);
                let ours = made(pin.rows, pin.choice)
                    .unwrap_or_else(|e| panic!("{ms} ms: {what}, {streams} streams: {e}"));
                let mut own = None;
                for choice in 0..CHOICES {
                    match made((streams * per) as u64, choice) {
                        Ok(a) => own = Some((a, choice)),
                        Err(LtError::Barred { .. }) => continue,
                        Err(_) => {}
                    }
                    break;
                }
                all += 1;
                match own {
                    Some((own, choice)) if own.0 == ours.0 => {
                        if own.1 != ours.1 {
                            other_bytes += 1;
                            if first_other.is_empty() {
                                let words: Vec<String> = (0..8)
                                    .filter(|&w| own.1[w] != ours.1[w])
                                    .map(|w| format!("{w}: {:#x} and {:#x}", ours.1[w], own.1[w]))
                                    .collect();
                                first_other = format!(
                                    "; the first, {what} at {streams} streams, its pick ({}, {}) and the own pick ({streams}, {choice}), by word: {}",
                                    pin.rows as usize / per,
                                    pin.choice,
                                    words.join(", ")
                                );
                            }
                        }
                    }
                    _ => differ += 1,
                }
            }
        }
        if differ == 0 {
            own_ranges.push(top);
            eprintln!(
                "{ms} ms: {low} to {top} streams: the heuristic's own picks, {other_bytes} of {all} from other bytes{first_other}"
            );
        } else {
            eprintln!(
                "{ms} ms: {low} to {top} streams: {differ} of {all} products at its buckets run another algorithm than the heuristic's own pick"
            );
        }
    }
    eprintln!(
        "{ms} ms: {} of {} ranges are the heuristic's own picks, tops {own_ranges:?}",
        own_ranges.len(),
        table.tops.len()
    );
}

/// Every product sets its descriptor's batch invariance flags to DISABLED
/// (cublasLt.h's experimental attribute 41), which takes precedence over
/// CUBLAS_BATCH_INVARIANCE_FLAGS: with that set to AUTO in this test's own
/// process, every product of each lookahead's table, as the crate makes it
/// at its range's lowest count, reads DISABLED back and gives the algorithm
/// its table recorded.
#[test]
fn every_product_disables_batch_invariance_whatever_the_environment() {
    // SAFETY: nextest runs each test in its own process, and nothing reads the
    // environment yet: cuBLASLt is not loaded until the handle below.
    unsafe { std::env::set_var("CUBLAS_BATCH_INVARIANCE_FLAGS", "8") };
    let (ctx, stream) = device();
    let handle = Handle::new().unwrap();
    let mut wrong = Vec::new();
    for (ms, precision) in runs() {
        let ranges = Ranges::of(&ctx, ms, precision).unwrap();
        let tops = tops(&ranges);
        for step in &step(ms, precision) {
            let &(what, kind, m, k, per, _, _) = step;
            let ops = Operands::new(&stream, &mut Lcg(1), step, 1);
            for (r, &top) in tops.iter().enumerate() {
                let low = if r == 0 { 1 } else { tops[r - 1] + 1 };
                let p = ranges
                    .product(what, kind, m, k, per, low, |rows, choice| {
                        ops.product(
                            &handle,
                            &stream,
                            step,
                            Pin {
                                rows,
                                choice,
                                fallback: false,
                                algo: None,
                            },
                        )
                    })
                    .unwrap_or_else(|e| {
                        panic!("{ms} ms in {precision}: {what}, {low} to {top} streams: {e}")
                    });
                if p.batch_invariance().unwrap() != 0 {
                    wrong.push(format!(
                        "{ms} ms in {precision}: {what}, {low} to {top}: flags {:?}",
                        p.batch_invariance()
                    ));
                }
            }
        }
        if !ranges.moved().is_empty() {
            wrong.push(format!(
                "{ms} ms in {precision}: picks not their recorded algorithm: {:?}",
                ranges.moved()
            ));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Reported, run by name: each pin VOXASR_PROBE_PINS names at
/// VOXASR_LOOKAHEAD (160 if unset), as `what:streams:choice:low:top`
/// separated by `|`, the heuristic's choice-th algorithm at `streams`
/// streams of product `what`: its record (lt::Config), and the accepting
/// draws of the range low..=top it fails, at the range's lowest count and
/// every bucket in it. To read and confirm what a search passed over.
#[test]
#[ignore = "a probe: run it by name"]
fn probe_pins_on_the_accepting_draws() {
    let (_ctx, stream) = device();
    let ms = search_ms();
    let handle = Handle::new().unwrap();
    let steps = step(ms, search_precision());
    let pins = std::env::var("VOXASR_PROBE_PINS").expect("VOXASR_PROBE_PINS names the pins");
    for spec in pins.split('|') {
        let f: Vec<&str> = spec.split(':').collect();
        let [what, streams, choice, low, top] = f[..] else {
            panic!("{spec}: not what:streams:choice:low:top")
        };
        let n = |v: &str| -> usize { v.parse().unwrap_or_else(|_| panic!("{spec}: {v}")) };
        let (streams, choice, low, top) = (n(streams), n(choice), n(low), n(top));
        let step = steps
            .iter()
            .find(|s| s.0 == what)
            .unwrap_or_else(|| panic!("{what} at {ms} ms"));
        let per = step.4;
        let pin = Pin {
            rows: (streams * per) as u64,
            choice,
            fallback: false,
            algo: None,
        };
        let counts: Vec<usize> = std::iter::once(low)
            .chain(buckets(top).into_iter().filter(|&b| b > low && b <= top))
            .collect();
        let draws = range_draws(ms, what, low, top, ACCEPT_DRAWS);
        let (mut config, mut bad) = (None, Vec::new());
        for (i, &d) in draws.iter().enumerate() {
            let (ops, blocks) = drawn(&stream, step, top, d);
            let p = match ops.product(&handle, &stream, step, pin) {
                Ok(p) => p,
                Err(e) => panic!("{ms} ms: {what} ({streams}, {choice}): {e}"),
            };
            config = Some((p.config(), p.describe()));
            let h = blocks.same(&ops, &handle, &stream, &p, top, per);
            let mut why = Vec::new();
            if h.is_none() {
                why.push(format!("position at {top}"));
            }
            for &c in &counts {
                match blocks.same(&ops, &handle, &stream, &p, c, per) {
                    None => why.push(format!("position at {c}")),
                    Some(x) if h.is_some() && Some(x) != h => {
                        why.push(format!("bytes at {c} against {top}"))
                    }
                    _ => {}
                }
            }
            if !why.is_empty() {
                let name = if d.large {
                    "large".to_string()
                } else {
                    i.to_string()
                };
                bad.push(format!("{name} ({})", why.join(", ")));
            }
        }
        let (config, described) = config.unwrap();
        eprintln!(
            "{ms} ms: {what} ({streams}, {choice}) {config:?} {described}: {} of {} draws fail at {low} to {top} streams{}",
            bad.len(),
            draws.len(),
            if bad.is_empty() {
                String::new()
            } else {
                format!(": {}", bad.join("; "))
            }
        );
    }
}

/// The draws a pick must pass in every range to be accepted, besides the
/// large one: a configuration that fails one draw in eight passes all 64
/// once in about 5,000.
const ACCEPT_DRAWS: usize = 64;

/// Reported, run by name: each committed pick at VOXASR_LOOKAHEAD (160 if
/// unset) on this card, at its range's lowest count and every bucket in it,
/// on the range's ACCEPT_DRAWS seeded draws and its large one: the draws
/// each fails, by product, range and algorithm. VOXASR_PROBE_PRODUCTS
/// (names separated by `;`, as "kv, pw1;ff linear1") narrows it to those.
#[test]
#[ignore = "a probe: run it by name"]
fn probe_committed_picks_on_the_accepting_draws() {
    let (ctx, stream) = device();
    let ms = search_ms();
    let ranges = Ranges::of(&ctx, ms, search_precision()).unwrap();
    let handle = Handle::new().unwrap();
    let tops = tops(&ranges);
    let most = *tops.last().unwrap();
    let only = probe_products();
    let (mut ranges_failing, mut checked) = (0, 0);
    for step in step(ms, search_precision())
        .iter()
        .filter(|s| only.as_ref().is_none_or(|o| o.iter().any(|n| n == s.0)))
    {
        let &(what, kind, m, k, per, _, _) = step;
        for (r, &top) in tops.iter().enumerate() {
            let low = if r == 0 { 1 } else { tops[r - 1] + 1 };
            let counts: Vec<usize> = std::iter::once(low)
                .chain(buckets(most).into_iter().filter(|&b| b > low && b <= top))
                .collect();
            let draws = range_draws(ms, what, low, top, ACCEPT_DRAWS);
            // A pick that is barred fails before any draw: say so, and go on.
            let first = drawn(&stream, step, top, draws[0]);
            if let Err(e @ LtError::Barred { .. }) = first.0.product(
                &handle,
                &stream,
                step,
                ranges.pin(what, kind, m, k, per, low),
            ) {
                checked += 1;
                ranges_failing += 1;
                eprintln!("{ms} ms: {what}, {low} to {top} streams: barred, {e}");
                continue;
            }
            let (mut bad, mut at, mut config) =
                (Vec::new(), std::collections::BTreeSet::new(), String::new());
            for (i, &d) in draws.iter().enumerate() {
                let (ops, blocks) = drawn(&stream, step, top, d);
                let mut failed = false;
                for &streams in &counts {
                    let p = ops
                        .product(
                            &handle,
                            &stream,
                            step,
                            ranges.pin(what, kind, m, k, per, streams),
                        )
                        .and_then(|p| p.running_at(&handle, (streams * per) as u64))
                        .unwrap_or_else(|e| panic!("{ms} ms: {what} at {streams} streams: {e}"));
                    config = p.describe();
                    if blocks
                        .same(&ops, &handle, &stream, &p, streams, per)
                        .is_none()
                    {
                        failed = true;
                        at.insert(streams);
                    }
                }
                if failed {
                    bad.push(if d.large {
                        "large".to_string()
                    } else {
                        i.to_string()
                    });
                }
            }
            checked += 1;
            if !bad.is_empty() {
                ranges_failing += 1;
            }
            eprintln!(
                "{ms} ms: {what}, {low} to {top} streams ({config}): {} of {} draws fail{}",
                bad.len(),
                draws.len(),
                if bad.is_empty() {
                    String::new()
                } else {
                    format!(" (draws {}; at {:?} streams)", bad.join(", "), at)
                }
            );
        }
    }
    eprintln!("{ms} ms: {ranges_failing} of {checked} ranges' picks fail a draw");
}

/// The products VOXASR_PROBE_PRODUCTS names, separated by `;` (as
/// "kv, pw1;ff linear1"), or every product when it is unset.
fn probe_products() -> Option<Vec<String>> {
    std::env::var("VOXASR_PROBE_PRODUCTS")
        .ok()
        .map(|v| v.split(';').map(|s| s.trim().to_string()).collect())
}

/// Reported, run by name: at VOXASR_LOOKAHEAD (160 if unset), each range
/// whose committed pick on this card is barred or fails one of the range's
/// ACCEPT_DRAWS draws or its large one (every range with VOXASR_PROBE_ALL
/// set; VOXASR_PROBE_PRODUCTS narrows the products), with the heuristic's
/// first eight candidates pinned at each count of the range. A candidate is
/// clean if, on every draw, every stream's block of D is the same bytes at
/// each count of the range as the first stream's at the top. The cleanest's
/// worst time against the heuristic's own pick over the counts is printed,
/// with every clean candidate within 5% of it.
#[test]
#[ignore = "a probe: run it by name"]
fn probe_clean_candidates_on_the_accepting_draws() {
    let (ctx, stream) = device();
    let ms = search_ms();
    let ranges = Ranges::of(&ctx, ms, search_precision()).unwrap();
    let handle = Handle::new().unwrap();
    let tops = tops(&ranges);
    let most = *tops.last().unwrap();
    let only = probe_products();
    let all = std::env::var_os("VOXASR_PROBE_ALL").is_some();
    let at = |rows: usize, choice: usize, fallback: bool| Pin {
        rows: rows as u64,
        choice,
        fallback,
        algo: None,
    };
    for step in step(ms, search_precision())
        .iter()
        .filter(|s| only.as_ref().is_none_or(|o| o.iter().any(|n| n == s.0)))
    {
        let &(what, kind, m, k, per, _, _) = step;
        for (r, &top) in tops.iter().enumerate() {
            let low = if r == 0 { 1 } else { tops[r - 1] + 1 };
            let counts: Vec<usize> = std::iter::once(low)
                .chain(buckets(most).into_iter().filter(|&b| b > low && b <= top))
                .collect();
            let draws = range_draws(ms, what, low, top, ACCEPT_DRAWS);
            // Clean on one draw: position-clean at each count, and the first
            // stream's block the same at every count.
            let clean_on = |ops: &Operands, blocks: &Blocks, pin: Pin| -> Option<bool> {
                let p = ops.product(&handle, &stream, step, pin).ok()?;
                let top_hash = blocks.same(ops, &handle, &stream, &p, top, per);
                Some(
                    top_hash.is_some()
                        && counts
                            .iter()
                            .all(|&c| blocks.same(ops, &handle, &stream, &p, c, per) == top_hash),
                )
            };
            let committed = ranges.pin(what, kind, m, k, per, low);
            let first = drawn(&stream, step, top, draws[0]);
            let described = first
                .0
                .product(&handle, &stream, step, committed)
                .map_or_else(|e| format!("not made: {e}"), |p| p.describe());
            let mut failing = Vec::new();
            for (i, &d) in draws.iter().enumerate() {
                let own;
                let (ops, blocks) = if i == 0 {
                    (&first.0, &first.1)
                } else {
                    own = drawn(&stream, step, top, d);
                    (&own.0, &own.1)
                };
                if clean_on(ops, blocks, committed) != Some(true) {
                    failing.push(i);
                }
            }
            if failing.is_empty() && !all {
                continue;
            }
            // The candidates, each algorithm once, as draw 0's operands make them.
            let mut cands: Vec<(usize, usize, [u64; 8], String)> = Vec::new();
            for &anchor in &counts {
                for choice in 0..8 {
                    let p = match first.0.product(
                        &handle,
                        &stream,
                        step,
                        at(anchor * per, choice, false),
                    ) {
                        Ok(p) => p,
                        Err(LtError::Barred { .. }) => continue,
                        Err(_) => break,
                    };
                    let runs = counts
                        .iter()
                        .all(|&c| p.check(&handle, (c * per) as u64).is_ok());
                    if runs && !cands.iter().any(|c| c.2 == p.algo()) {
                        cands.push((anchor, choice, p.algo(), p.describe()));
                    }
                }
            }
            let mut clean = vec![true; cands.len()];
            for (i, &d) in draws.iter().enumerate() {
                let own;
                let (ops, blocks) = if i == 0 {
                    (&first.0, &first.1)
                } else {
                    own = drawn(&stream, step, top, d);
                    (&own.0, &own.1)
                };
                for (j, c) in cands.iter().enumerate() {
                    if clean[j] && clean_on(ops, blocks, at(c.0 * per, c.1, false)) != Some(true) {
                        clean[j] = false;
                    }
                }
            }
            // Times on draw 0's operands, against the heuristic's own pick at each count.
            let ops = &first.0;
            let run_at = |pin: Pin, c: usize| {
                let p = ops.product(&handle, &stream, step, pin).unwrap();
                time(&stream, &|| ops.run(&handle, &stream, &p, c * per, &ops.d))
            };
            let own: Vec<f64> = counts
                .iter()
                .map(|&c| run_at(at(c * per, 0, true), c))
                .collect();
            let mut scored: Vec<(f64, usize)> = (0..cands.len())
                .filter(|&j| clean[j])
                .map(|j| {
                    let worst = counts
                        .iter()
                        .zip(&own)
                        .map(|(&c, &o)| run_at(at(cands[j].0 * per, cands[j].1, false), c) / o)
                        .fold(0.0, f64::max);
                    (worst, j)
                })
                .collect();
            scored.sort_by(|a, b| a.0.total_cmp(&b.0));
            let draw_names = failing
                .iter()
                .map(|&i| {
                    if draws[i].large {
                        "large".to_string()
                    } else {
                        i.to_string()
                    }
                })
                .collect::<Vec<_>>()
                .join(", ");
            eprintln!(
                "{ms} ms: {what}, {low} to {top} streams: committed ({}, {}) {described} fails {} of {} draws ({draw_names}); {} of {} candidates clean",
                committed.rows as usize / per,
                committed.choice,
                failing.len(),
                draws.len(),
                scored.len(),
                cands.len()
            );
            for &(worst, j) in scored.iter().filter(|s| s.0 <= 1.05).take(4) {
                let (anchor, choice, _, d) = &cands[j];
                eprintln!("    clean: ({anchor}, {choice}) {d}, worst {worst:.3} of the own picks");
            }
            match scored.first() {
                Some(&(worst, j)) if worst > 1.05 => eprintln!(
                    "    no clean candidate within 5%: the best ({}, {}) {} at {worst:.3}",
                    cands[j].0, cands[j].1, cands[j].3
                ),
                None => eprintln!("    no clean candidate"),
                _ => {}
            }
        }
    }
}

/// Milliseconds a run inside a CUDA graph, as a step runs its products:
/// 200 runs captured once, the graph launched
/// 3 times, then the median of 5 timed launches. Launched one by one, a
/// small bucket's products wait on the host, and the first run after a
/// build read 4% over the next two at 8 streams.
fn time(stream: &Arc<CudaStream>, run: &dyn Fn()) -> f64 {
    stream
        .begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
        .unwrap();
    for _ in 0..200 {
        run();
    }
    let graph = stream
        .end_capture(CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)
        .unwrap()
        .expect("a captured graph");
    graph.upload().unwrap();
    for _ in 0..3 {
        graph.launch().unwrap();
    }
    let timing = Some(CUevent_flags::CU_EVENT_DEFAULT);
    let mut out: Vec<f64> = (0..5)
        .map(|_| {
            let e0 = stream.record_event(timing).unwrap();
            graph.launch().unwrap();
            let e1 = stream.record_event(timing).unwrap();
            e1.synchronize().unwrap();
            f64::from(e0.elapsed_ms(&e1).unwrap()) / 200.0
        })
        .collect();
    out.sort_by(f64::total_cmp);
    out[2]
}

/// Products `a` and `b` timed by `how` (`search::pair`).
fn pair_by(stream: &Arc<CudaStream>, how: Measure, a: &dyn Fn(), b: &dyn Fn()) -> (f64, f64) {
    search::pair(how, |first| time(stream, if first { a } else { b }))
}

/// The 5% check's (`CHECK`) measure at one bucket: for
/// each of a step's products, its time a step (times its runs) with
/// `pin`'s algorithm and with the heuristic's own pick at the bucket, the
/// pair timed by `how`. The table search accepts its picks by this same
/// measure.
fn pair_at(
    handle: &Handle,
    stream: &Arc<CudaStream>,
    steps: &[Step],
    ops: &[Operands],
    streams: usize,
    pin: &dyn Fn(usize) -> Pin,
    how: Measure,
) -> Vec<(f64, f64)> {
    steps
        .iter()
        .zip(ops)
        .enumerate()
        .map(|(p, (step, o))| {
            let &(_, _, _, _, per, runs, _) = step;
            let n = streams * per;
            let pinned = o.product(handle, stream, step, pin(p)).unwrap();
            pinned.check(handle, n as u64).unwrap();
            let own = Pin {
                rows: n as u64,
                choice: 0,
                fallback: true,
                algo: None,
            };
            let best = o.product(handle, stream, step, own).unwrap();
            let (a, b) = pair_by(
                stream,
                how,
                &|| o.run(handle, stream, &pinned, n, &o.d),
                &|| o.run(handle, stream, &best, n, &o.d),
            );
            (runs as f64 * a, runs as f64 * b)
        })
        .collect()
}

/// At least how far `QUICK`'s ratio at one bucket moves between two runs of
/// it: a bucket it reads within this of the check's limit is timed again by
/// `STEADY`. The heuristic's own picks against themselves, four times a
/// bucket at an L4's worst buckets at 80 and 160 ms, read 0.983 to 1.016 by
/// `QUICK`, at most 0.026 apart at one bucket, and 1.000 on an RTX PRO 6000
/// (`probe_measures_of_the_own_picks_against_themselves`).
const QUICK_SPREAD: f64 = 0.03;

/// `CHECK`'s rule: at every bucket, a step's products summed
/// (each times its runs a step) with the committed table's algorithms cost
/// at most 5% more than with the heuristic's own pick at that bucket, by
/// `pair_at`: `QUICK` at every bucket, and `STEADY` at one that reads
/// within `QUICK_SPREAD` of the limit or over it, which then decides.
/// Needs the card to itself.
#[test]
fn every_buckets_product_time_is_within_five_percent_of_the_heuristics_own_pick() {
    let (ctx, stream) = device();
    let card = ctx.name().unwrap();
    let handle = Handle::new().unwrap();
    let mut rng = Lcg(7);
    let mut over = Vec::new();
    for (ms, precision) in runs() {
        let ranges = Ranges::of(&ctx, ms, precision).unwrap();
        if ranges.table.is_none() {
            over.push(format!(
                "{ms} ms in {precision}: no committed table for this card and cuBLASLt"
            ));
            continue;
        }
        let steps = step(ms, precision);
        let grid = buckets(*tops(&ranges).last().unwrap());
        let top = *grid.last().unwrap();
        let ops: Vec<Operands> = steps
            .iter()
            .map(|s| Operands::new(&stream, &mut rng, s, top))
            .collect();
        eprintln!(
            "{ms} ms in {precision}: ms of products a step at each bucket: the table's, the heuristic's own picks', ratio"
        );
        for &streams in grid.iter() {
            let sums = |how: Measure| {
                let pairs = pair_at(
                    &handle,
                    &stream,
                    &steps,
                    &ops,
                    streams,
                    &|p| {
                        let (what, kind, m, k, per, _, _) = steps[p];
                        ranges.pin(what, kind, m, k, per, streams)
                    },
                    how,
                );
                let ours: f64 = pairs.iter().map(|x| x.0).sum();
                let own: f64 = pairs.iter().map(|x| x.1).sum();
                (ours, own)
            };
            let (mut ours, mut own) = sums(QUICK);
            eprintln!("  {streams}: {ours:.3}, {own:.3}, {:.3}", ours / own);
            if ours > (CHECK - QUICK_SPREAD) * own {
                (ours, own) = sums(STEADY);
                eprintln!(
                    "  {streams}, by nine rounds: {ours:.3}, {own:.3}, {:.3}",
                    ours / own
                );
            }
            if ours > CHECK * own {
                over.push(format!(
                    "{ms} ms in {precision}, {streams} streams: {:.3}",
                    ours / own
                ));
            }
        }
    }
    assert!(
        over.is_empty(),
        "{card}: buckets more than 5% over the heuristic's own picks: {over:?}"
    );
}

/// A step's products summed at `n[p]` rows of product `p`, with `ours[p]`
/// and with `theirs[p]`, each pair timed by `how`.
fn sums_of(
    handle: &Handle,
    stream: &Arc<CudaStream>,
    steps: &[Step],
    ops: &[Operands],
    n: &[usize],
    (ours, theirs): (&[&Product], &[&Product]),
    how: Measure,
) -> (f64, f64) {
    let (mut a_sum, mut b_sum) = (0.0, 0.0);
    for (p, (step, o)) in steps.iter().zip(ops).enumerate() {
        let (a, b) = pair_by(
            stream,
            how,
            &|| o.run(handle, stream, ours[p], n[p], &o.d),
            &|| o.run(handle, stream, theirs[p], n[p], &o.d),
        );
        a_sum += step.5 as f64 * a;
        b_sum += step.5 as f64 * b;
    }
    (a_sum, b_sum)
}

/// The buckets a probe was asked for in `var`, as `64,88`.
fn probe_buckets(var: &str) -> Vec<usize> {
    std::env::var(var).map_or(Vec::new(), |v| {
        v.split(',')
            .map(|b| b.trim().parse().expect("a count of streams"))
            .collect()
    })
}

/// Reported, run by name: at VOXASR_LOOKAHEAD (160 if unset) and each
/// bucket of VOXASR_PROBE_BUCKETS (as `64,88`), where the table search
/// found no partition:
/// - for each step product, the heuristic's own pick and whether it gives
///   every stream the same block there, and the cheapest of the search's
///   candidates that does, each timed against the own pick by `QUICK`;
/// - the bucket's sum with each product's cheapest clean candidate against
///   the heuristic's own picks', by `STEADY`: the least a table could read
///   at that bucket alone.
#[test]
#[ignore = "a probe: run it by name"]
fn probe_best_clean_candidates_at_buckets() {
    let (_ctx, stream) = device();
    let ms = search_ms();
    let steps = step(ms, search_precision());
    let handle = Handle::new().unwrap();
    let top = *SEARCH_GRID.last().unwrap();
    let wanted = probe_buckets("VOXASR_PROBE_BUCKETS");
    assert!(
        !wanted.is_empty() && wanted.iter().all(|b| SEARCH_GRID.contains(b)),
        "VOXASR_PROBE_BUCKETS={wanted:?}: buckets of the grid, as 64,88"
    );
    let mut rng = Lcg(6);
    let ops: Vec<Operands> = steps
        .iter()
        .map(|s| Operands::new(&stream, &mut rng, s, top))
        .collect();
    let blocks: Vec<Blocks> = steps
        .iter()
        .map(|s| Blocks::new(&stream, &mut rng, s, top))
        .collect();
    // The search's candidates: every algorithm among the heuristic's first
    // CHOICES at every bucket of the grid, where it is first met.
    let picks: Vec<Vec<Pin>> = steps
        .iter()
        .zip(&ops)
        .map(|(step, o)| {
            let (mut seen, mut picks): (Vec<[u64; 8]>, Vec<Pin>) = (Vec::new(), Vec::new());
            for &a in SEARCH_GRID.iter() {
                for choice in 0..CHOICES {
                    let pin = Pin {
                        rows: (a * step.4) as u64,
                        choice,
                        fallback: false,
                        algo: None,
                    };
                    match o.product(&handle, &stream, step, pin) {
                        Ok(p) if !seen.contains(&p.algo()) => {
                            seen.push(p.algo());
                            picks.push(pin);
                        }
                        Ok(_) | Err(LtError::Barred { .. }) => {}
                        Err(_) => break,
                    }
                }
            }
            picks
        })
        .collect();
    for &b in &wanted {
        let n: Vec<usize> = steps.iter().map(|s| b * s.4).collect();
        let (mut own, mut cheapest): (Vec<Product>, Vec<Product>) = (Vec::new(), Vec::new());
        for (p, step) in steps.iter().enumerate() {
            let (what, per, o) = (step.0, step.4, &ops[p]);
            let pin = Pin {
                rows: n[p] as u64,
                choice: 0,
                fallback: true,
                algo: None,
            };
            let best = o.product(&handle, &stream, step, pin).unwrap();
            let own_is = match blocks[p].same(o, &handle, &stream, &best, b, per) {
                Some(_) => "clean",
                None => "NOT clean",
            };
            let mut clean: Vec<(Pin, Product, f64)> = picks[p]
                .iter()
                .filter_map(|&pin| {
                    let made = o.product(&handle, &stream, step, pin).ok()?;
                    if made.check(&handle, n[p] as u64).is_err()
                        || blocks[p].same(o, &handle, &stream, &made, b, per).is_none()
                    {
                        return None;
                    }
                    let (ours, theirs) = pair_by(
                        &stream,
                        QUICK,
                        &|| o.run(&handle, &stream, &made, n[p], &o.d),
                        &|| o.run(&handle, &stream, &best, n[p], &o.d),
                    );
                    Some((pin, made, ours / theirs))
                })
                .collect();
            let count = clean.len();
            let k = (0..count)
                .min_by(|&i, &j| clean[i].2.total_cmp(&clean[j].2))
                .unwrap_or_else(|| panic!("{ms} ms, {b} streams, {what}: no candidate is clean"));
            let (pin, made, ratio) = clean.swap_remove(k);
            eprintln!(
                "{ms} ms, {b} streams, {what}: own {} ({own_is}); {count} of {} candidates clean, the cheapest ({} rows, choice {}: {}) {ratio:.3} of own",
                best.describe(),
                picks[p].len(),
                pin.rows,
                pin.choice,
                made.describe(),
            );
            own.push(best);
            cheapest.push(made);
        }
        let (own, cheapest): (Vec<&Product>, Vec<&Product>) =
            (own.iter().collect(), cheapest.iter().collect());
        let (clean, sum) = sums_of(
            &handle,
            &stream,
            &steps,
            &ops,
            &n,
            (&cheapest, &own),
            STEADY,
        );
        eprintln!(
            "{ms} ms, {b} streams: the cheapest clean candidates against the heuristic's own picks ({sum:.3} ms a step) {:.3}",
            clean / sum
        );
    }
}

/// Reported, run by name: what the check's two measures, and its measure
/// before them (three rounds, the table's side leading, the least), read
/// for a pair that is one product twice. At VOXASR_LOOKAHEAD and each
/// bucket of VOXASR_PROBE_BUCKETS, a step's products summed with the
/// heuristic's own picks on both sides, four times a measure, with the
/// spread of the four: a neutral measure reads 1.000, and the spread is
/// what the check's first pass and the search's limit leave under 5%.
#[test]
#[ignore = "a probe: run it by name"]
fn probe_measures_of_the_own_picks_against_themselves() {
    let (_ctx, stream) = device();
    let ms = search_ms();
    let steps = step(ms, search_precision());
    let handle = Handle::new().unwrap();
    let top = *SEARCH_GRID.last().unwrap();
    let wanted = probe_buckets("VOXASR_PROBE_BUCKETS");
    assert!(!wanted.is_empty(), "VOXASR_PROBE_BUCKETS, as 64,88");
    let mut rng = Lcg(6);
    let ops: Vec<Operands> = steps
        .iter()
        .map(|s| Operands::new(&stream, &mut rng, s, top))
        .collect();
    let before = Measure {
        rounds: 3,
        settle: false,
        swap: false,
        median: false,
    };
    for &b in &wanted {
        let n: Vec<usize> = steps.iter().map(|s| b * s.4).collect();
        let own: Vec<Product> = steps
            .iter()
            .zip(&ops)
            .enumerate()
            .map(|(p, (step, o))| {
                let pin = Pin {
                    rows: n[p] as u64,
                    choice: 0,
                    fallback: true,
                    algo: None,
                };
                o.product(&handle, &stream, step, pin).unwrap()
            })
            .collect();
        let own: Vec<&Product> = own.iter().collect();
        for (name, how) in [
            ("three rounds, one order, the least", before),
            ("QUICK", QUICK),
            ("STEADY", STEADY),
        ] {
            let four: Vec<f64> = (0..4)
                .map(|_| {
                    let (a, b) = sums_of(&handle, &stream, &steps, &ops, &n, (&own, &own), how);
                    a / b
                })
                .collect();
            let spread = four.iter().copied().fold(0.0, f64::max)
                - four.iter().copied().fold(f64::INFINITY, f64::min);
            eprintln!(
                "{ms} ms, {b} streams, {name}: {}; spread {spread:.3}",
                four.iter()
                    .map(|r| format!("{r:.3}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        }
    }
}

/// The check's limit: a bucket's products at most 5% over the heuristic's
/// own picks', the bound each range's one algorithm is held to.
const CHECK: f64 = 1.05;
/// How far `STEADY`'s ratio at one bucket moves between two runs of it on
/// one card, unless $VOXASR_RANGE_SPREAD says (as `0.01`), which
/// `probe_measures_of_the_own_picks_against_themselves` measures. A table
/// accepted at the check's limit fails the check when it is timed again.
const SPREAD: f64 = 0.03;

/// The search's limit: the check's, less the card's spread.
fn search_limit() -> f64 {
    let spread = std::env::var("VOXASR_RANGE_SPREAD").map_or(SPREAD, |v| {
        v.parse()
            .expect("VOXASR_RANGE_SPREAD is a fraction, as 0.035")
    });
    assert!(
        (0.0..CHECK - 1.0).contains(&spread),
        "VOXASR_RANGE_SPREAD={spread}: not under the check's {CHECK}"
    );
    CHECK - spread
}
/// How many of the heuristic's candidates the search tries at each bucket.
const CHOICES: usize = 8;
/// The validation pass from which every bucket ever over by both measures
/// closes at the own picks: on the L4 at 80 ms, three passes found 6, 12
/// and 10 buckets over, each partition putting new buckets under picks
/// chosen on single first timings.
const EAGER_FROM: usize = 4;

/// One algorithm the search found for a product: where it is first asked
/// for, its time a step at each bucket (infinite where cuBLASLt refuses the
/// count), and at each bucket `Blocks::same`'s hash.
#[derive(Clone)]
struct Candidate {
    pick: (usize, usize),
    /// Its algorithm, as the table records it.
    config: voxasr_backend_cuda::lt::Config,
    t: Vec<f64>,
    block: Vec<Option<u64>>,
    /// At each bucket, whether `t` there is a `QUICK` measure against the own
    /// pick: the confirmation round's, or the wider round's.
    confirmed: Vec<bool>,
}

/// A step product's search candidates: every algorithm among the
/// heuristic's first `CHOICES` at every bucket of `SEARCH_GRID`, where it is
/// first met; their products; and which is the heuristic's own pick at each
/// bucket, its first algorithm not barred, as `Ranges::product` takes it
/// where no table picks. A candidate's times are left for `time_first`:
/// infinite at a bucket where it does not run, 0 elsewhere. With `blocks`,
/// whether it gives every stream the same block at each bucket.
fn gather(
    handle: &Handle,
    stream: &Arc<CudaStream>,
    step: &Step,
    o: &Operands,
    blocks: Option<&Blocks>,
) -> (Vec<Candidate>, Vec<Product>, Vec<usize>) {
    let per = step.4;
    let mut seen: Vec<[u64; 8]> = Vec::new();
    let (mut list, mut made): (Vec<Candidate>, Vec<Product>) = (Vec::new(), Vec::new());
    let mut own_at = vec![0usize; SEARCH_GRID.len()];
    for (ai, &a) in SEARCH_GRID.iter().enumerate() {
        let mut own = false;
        for choice in 0..CHOICES {
            let pin = Pin {
                rows: (a * per) as u64,
                choice,
                fallback: false,
                algo: None,
            };
            let p = match o.product(handle, stream, step, pin) {
                Ok(p) => p,
                Err(LtError::Barred { .. }) => continue,
                Err(_) => break,
            };
            if let Some(i) = seen.iter().position(|s| *s == p.algo()) {
                if !own {
                    (own_at[ai], own) = (i, true);
                }
                continue;
            }
            if !own {
                (own_at[ai], own) = (list.len(), true);
            }
            seen.push(p.algo());
            let (mut t, mut sig) = (Vec::new(), Vec::new());
            for &b in SEARCH_GRID.iter() {
                if p.check(handle, (b * per) as u64).is_err() {
                    t.push(f64::INFINITY);
                    sig.push(None);
                    continue;
                }
                t.push(0.0);
                sig.push(blocks.and_then(|k| k.same(o, handle, stream, &p, b, per)));
            }
            list.push(Candidate {
                pick: (a, choice),
                config: p.config(),
                t,
                block: sig,
                confirmed: vec![false; SEARCH_GRID.len()],
            });
            made.push(p);
        }
    }
    (list, made, own_at)
}

/// The search's first timing of `gather`'s candidates at the buckets
/// `at` (indices into `SEARCH_GRID`), a bucket at a time: every candidate
/// that runs there between two timings of the bucket's own pick, then the
/// `search::SHORTLIST` cheapest of those that give every stream the same
/// block there timed again by `QUICK` (`search::first_times`); a
/// candidate's time a step is the own pick's times its ratio, the own
/// pick's its median timing. With `again`, the own pick timed once more
/// after the others, as a candidate: its ratio at each bucket of `at`.
/// `secs` gains the seconds of each part, the timing once and the round.
#[allow(clippy::too_many_arguments)]
fn time_first(
    handle: &Handle,
    stream: &Arc<CudaStream>,
    step: &Step,
    o: &Operands,
    list: &mut [Candidate],
    made: &[Product],
    own_at: &[usize],
    at: &[usize],
    again: bool,
    secs: &mut [f64; 2],
) -> Vec<f64> {
    let (per, runs) = (step.4, step.5 as f64);
    let mut ratio_again = Vec::new();
    for &bi in at {
        let n = SEARCH_GRID[bi] * per;
        let mut timed: Vec<usize> = (0..list.len())
            .filter(|&c| list[c].t[bi].is_finite())
            .collect();
        if again {
            timed.push(own_at[bi]);
        }
        let own = &made[own_at[bi]];
        let real = timed.len() - usize::from(again);
        let clean = |i: usize| i < real && list[timed[i]].block[bi].is_some();
        let (ratios, own_t, took, short) = search::first_times(timed.len(), clean, QUICK, |c| {
            let p = c.map_or(own, |i| &made[timed[i]]);
            time(stream, &|| o.run(handle, stream, p, n, &o.d))
        });
        secs[0] += took[0];
        secs[1] += took[1];
        for (&c, r) in timed.iter().zip(&ratios) {
            list[c].t[bi] = runs * own_t * r;
        }
        list[own_at[bi]].t[bi] = runs * own_t;
        list[own_at[bi]].confirmed[bi] = true;
        for i in short {
            list[timed[i]].confirmed[bi] = true;
        }
        if again {
            ratio_again.push(*ratios.last().unwrap());
        }
    }
    ratio_again
}

/// The first timing as the search took it before `time_first`: each
/// candidate in turn, timed once at every bucket of `at` where it runs; the
/// own pick's time its own timing as a candidate. With `again`, the own
/// pick timed once more after every candidate: its ratio at each bucket of
/// `at`. Kept to measure `time_first` against (`probe_first_timing`).
#[allow(clippy::too_many_arguments)]
fn time_in_order(
    handle: &Handle,
    stream: &Arc<CudaStream>,
    step: &Step,
    o: &Operands,
    list: &mut [Candidate],
    made: &[Product],
    own_at: &[usize],
    at: &[usize],
    again: bool,
    secs: &mut [f64; 2],
) -> Vec<f64> {
    let (per, runs) = (step.4, step.5 as f64);
    let begun = std::time::Instant::now();
    for (c, p) in made.iter().enumerate() {
        for &bi in at {
            if list[c].t[bi].is_finite() {
                let n = SEARCH_GRID[bi] * per;
                list[c].t[bi] = runs * time(stream, &|| o.run(handle, stream, p, n, &o.d));
            }
        }
    }
    secs[0] += begun.elapsed().as_secs_f64();
    if !again {
        return Vec::new();
    }
    at.iter()
        .map(|&bi| {
            let n = SEARCH_GRID[bi] * per;
            let p = &made[own_at[bi]];
            runs * time(stream, &|| o.run(handle, stream, p, n, &o.d)) / list[own_at[bi]].t[bi]
        })
        .collect()
}

/// The buckets `the_searchs_first_timing_reads_the_own_pick_against_itself`
/// times where VOXASR_PROBE_BUCKETS names none: two the RTX PRO 6000's 80 ms
/// fp16 search read over on the first timing before `time_first`.
const FIRST_BUCKETS: [usize; 2] = [8, 224];

/// A step's products summed at each bucket of `at`: the own pick timed
/// again after every candidate, against its own time, from each product's
/// own time and the ratio the first timing gave it.
fn summed_again(own: &[Vec<f64>], again: &[Vec<f64>], at: &[usize]) -> Vec<f64> {
    (0..at.len())
        .map(|k| {
            let o: f64 = own.iter().map(|v| v[k]).sum();
            own.iter().zip(again).map(|(v, a)| v[k] * a[k]).sum::<f64>() / o
        })
        .collect()
}

/// The buckets a first-timing check times, as indices into `SEARCH_GRID`.
fn first_buckets() -> Vec<usize> {
    let mut wanted = probe_buckets("VOXASR_PROBE_BUCKETS");
    if wanted.is_empty() {
        wanted = FIRST_BUCKETS.to_vec();
    }
    wanted
        .iter()
        .map(|b| {
            SEARCH_GRID
                .iter()
                .position(|g| g == b)
                .unwrap_or_else(|| panic!("{b} streams: not a bucket of the search's grid"))
        })
        .collect()
}

/// The search's first timing is order-fair, each side's median over nine
/// rounds with the lead swapped every round, because on the L4 the side timed
/// first after a pause reads faster. That timing (`time_first`) reads the
/// heuristic's own pick, timed again as a candidate after every other one,
/// at 1 against itself within the search's spread (`CHECK` less
/// `search_limit`), a step's products summed. At VOXASR_LOOKAHEAD (160 if
/// unset) in `search_precision`, at the buckets of VOXASR_PROBE_BUCKETS or
/// `FIRST_BUCKETS`. Needs the card to itself.
#[test]
fn the_searchs_first_timing_reads_the_own_pick_against_itself() {
    let (_ctx, stream) = device();
    let (ms, precision) = (search_ms(), search_precision());
    let handle = Handle::new().unwrap();
    let top = *SEARCH_GRID.last().unwrap();
    let mut rng = Lcg(6);
    let at = first_buckets();
    let (mut own, mut again) = (Vec::new(), Vec::new());
    for step in &step(ms, precision) {
        let o = Operands::new(&stream, &mut rng, step, top);
        let (mut list, made, own_at) = gather(&handle, &stream, step, &o, None);
        again.push(time_first(
            &handle,
            &stream,
            step,
            &o,
            &mut list,
            &made,
            &own_at,
            &at,
            true,
            &mut [0.0; 2],
        ));
        own.push(
            at.iter()
                .map(|&bi| list[own_at[bi]].t[bi])
                .collect::<Vec<_>>(),
        );
    }
    let spread = CHECK - search_limit();
    let read = summed_again(&own, &again, &at);
    eprintln!(
        "{ms} ms in {precision}: the own pick timed again against itself: {}",
        at.iter()
            .zip(&read)
            .map(|(&bi, r)| format!("{} streams {r:.4}", SEARCH_GRID[bi]))
            .collect::<Vec<_>>()
            .join(", ")
    );
    let off: Vec<String> = at
        .iter()
        .zip(&read)
        .filter(|(_, r)| (*r - 1.0).abs() > spread)
        .map(|(&bi, r)| format!("{} streams: {r:.4}", SEARCH_GRID[bi]))
        .collect();
    assert!(
        off.is_empty(),
        "{ms} ms in {precision}: the first timing reads the own pick against itself past the spread {spread}: {off:?}"
    );
}

/// Reported, run by name: at VOXASR_LOOKAHEAD (160 if unset) in
/// `search_precision`, at the buckets of VOXASR_PROBE_BUCKETS or the whole
/// grid, the search's first timing by `time_in_order` and by `time_first`
/// on the same candidates: each's wall time, and the own pick timed again
/// after every candidate against itself at each bucket, a step's products
/// summed: the order-fair timing's cost, and its order measure. The candidates are
/// gathered without their blocks, so `time_first` confirms none. Then at each
/// bucket, each product's `search::SHORTLIST` cheapest candidates clean there by
/// `time_first`, timed again against the own pick by `QUICK`: whether that
/// reorders them, and a step's sums for the first timing's cheapest, by it
/// and by `QUICK`, and for the best of the shortlist by `QUICK`.
#[test]
#[ignore = "a probe: run it by name"]
fn probe_first_timing() {
    let (_ctx, stream) = device();
    let (ms, precision) = (search_ms(), search_precision());
    let handle = Handle::new().unwrap();
    let top = *SEARCH_GRID.last().unwrap();
    let mut rng = Lcg(6);
    let at: Vec<usize> = if probe_buckets("VOXASR_PROBE_BUCKETS").is_empty() {
        (0..SEARCH_GRID.len()).collect()
    } else {
        first_buckets()
    };
    let steps = step(ms, precision);
    let begun = std::time::Instant::now();
    let gathered: Vec<_> = steps
        .iter()
        .map(|step| {
            let o = Operands::new(&stream, &mut rng, step, top);
            let (list, made, own_at) = gather(&handle, &stream, step, &o, None);
            (o, list, made, own_at)
        })
        .collect();
    eprintln!(
        "{ms} ms in {precision}: candidates gathered in {:.0} s",
        begun.elapsed().as_secs_f64()
    );
    let mut timed = Vec::new();
    for fair in [false, true] {
        let name = if fair { "time_first" } else { "in order" };
        let begun = std::time::Instant::now();
        let (mut own, mut again) = (Vec::new(), Vec::new());
        timed.clear();
        for (step, (o, list, made, own_at)) in steps.iter().zip(&gathered) {
            let mut list = list.clone();
            let how = if fair { time_first } else { time_in_order };
            again.push(how(
                &handle,
                &stream,
                step,
                o,
                &mut list,
                made,
                own_at,
                &at,
                true,
                &mut [0.0; 2],
            ));
            own.push(
                at.iter()
                    .map(|&bi| list[own_at[bi]].t[bi])
                    .collect::<Vec<_>>(),
            );
            timed.push(list);
        }
        let secs = begun.elapsed().as_secs_f64();
        let read = summed_again(&own, &again, &at);
        let (lo, hi) = read.iter().fold((f64::INFINITY, 0.0f64), |(lo, hi), &r| {
            (lo.min(r), hi.max(r))
        });
        eprintln!(
            "{ms} ms in {precision}, {name}: {secs:.0} s at {} buckets; the own pick against itself {lo:.4} to {hi:.4}: {}",
            at.len(),
            at.iter()
                .zip(&read)
                .map(|(&bi, r)| format!("{} {r:.3}", SEARCH_GRID[bi]))
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    // The shortlist: at each bucket, each product's `search::SHORTLIST` cheapest
    // candidates clean there by `time_first`, each timed again against the
    // own pick by `QUICK`, in the order the first timing ranks them.
    let limit = search_limit();
    let n_at = at.len();
    let (mut own_sum, mut first_sum, mut quick_sum, mut best_sum) = (
        vec![0.0; n_at],
        vec![0.0; n_at],
        vec![0.0; n_at],
        vec![0.0; n_at],
    );
    let mut reordered: Vec<Vec<&str>> = vec![Vec::new(); n_at];
    for (p, (step, (o, _, made, own_at))) in steps.iter().zip(&gathered).enumerate() {
        let (what, per) = (step.0, step.4);
        let list = &timed[p];
        let blocks = Blocks::new(&stream, &mut rng, step, top);
        for (k, &bi) in at.iter().enumerate() {
            let b = SEARCH_GRID[bi];
            let n = b * per;
            let own_t = list[own_at[bi]].t[bi];
            let mut order: Vec<usize> = (0..list.len())
                .filter(|&c| list[c].t[bi].is_finite())
                .collect();
            order.sort_by(|&x, &y| list[x].t[bi].total_cmp(&list[y].t[bi]));
            let short: Vec<usize> = order
                .into_iter()
                .filter(|&c| blocks.same(o, &handle, &stream, &made[c], b, per).is_some())
                .take(search::SHORTLIST)
                .collect();
            assert!(
                !short.is_empty(),
                "{ms} ms, {b} streams, {what}: no candidate is clean"
            );
            let own = &made[own_at[bi]];
            let quick: Vec<f64> = short
                .iter()
                .map(|&c| {
                    let (ours, theirs) = pair_by(
                        &stream,
                        QUICK,
                        &|| o.run(&handle, &stream, &made[c], n, &o.d),
                        &|| o.run(&handle, &stream, own, n, &o.d),
                    );
                    ours / theirs
                })
                .collect();
            let best = (0..quick.len())
                .min_by(|&x, &y| quick[x].total_cmp(&quick[y]))
                .unwrap();
            if best != 0 {
                reordered[k].push(what);
            }
            own_sum[k] += own_t;
            first_sum[k] += list[short[0]].t[bi];
            quick_sum[k] += own_t * quick[0];
            best_sum[k] += own_t * quick[best];
            eprintln!(
                "{ms} ms in {precision}, {b} streams, {what}: by rank of the first timing, its ratio to the own pick then QUICK's: {}",
                short
                    .iter()
                    .zip(&quick)
                    .enumerate()
                    .map(|(r, (&c, q))| format!("{} {:.3} {q:.3}", r + 1, list[c].t[bi] / own_t))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        }
    }
    for (k, &bi) in at.iter().enumerate() {
        eprintln!(
            "{ms} ms in {precision}, {} streams, a step: the first timing's cheapest {:.3} by it, {:.3} by QUICK; the best of the shortlist by QUICK {:.3}; the limit {limit:.3}; QUICK reorders {:?}",
            SEARCH_GRID[bi],
            first_sum[k] / own_sum[k],
            quick_sum[k] / own_sum[k],
            best_sum[k] / own_sum[k],
            reordered[k]
        );
    }
}

/// Finds a card's table (src/ranges.rs), printed to paste. For each step
/// product, every algorithm among the heuristic's first `CHOICES`
/// candidates at every bucket, each timed at every bucket and checked
/// there with every stream's rows the same block of inputs. A range takes,
/// for each product, the cheapest algorithm that gives every stream the
/// same block at every bucket of the range (a
/// row's result depends on neither its bucket nor the other rows); the
/// fewest ranges keep every bucket's summed time within `search_limit` of
/// the heuristic's own picks'. Each candidate is timed once at each
/// bucket, between two timings of the bucket's own pick, and each product's
/// cheapest there again by `QUICK` (`time_first`). Each partition's chosen
/// picks are timed again by `QUICK` at every bucket of their range that has
/// no such measure, and the partition found again on those times until none
/// is left (`search::confirm_ranges`); the picks chosen are then timed by the
/// check's deciding measure
/// (`pair_at` by `STEADY`), and the partition is found again on those times
/// while a bucket is over the limit by it: of some thirty candidates timed
/// once each, the cheapest is often one timed at a good moment. At a bucket
/// found over, every candidate is timed again, each against the own pick
/// by `QUICK`; the heuristic's own pick for every product is the check's 1
/// and is not timed. A bucket counts as over only if a second `STEADY`
/// measure is over too (`search::kept`), and such a bucket may close a
/// range of its own at the own pick for every product, clean there
/// (`search::partition`), so the search ends with a table unless an own
/// pick fails its bucket's accepting draws. From the `EAGER_FROM`th
/// validation pass every bucket ever over by both closes at the own picks
/// and only the rest are partitioned again (`search::settle`), so each pass
/// adds such a range or ends. Needs the card to itself.
#[test]
#[ignore = "finds a card's table; run with --run-ignored only"]
fn row_ranges_within_five_percent_of_the_heuristic() {
    let (ctx, stream) = device();
    let ms = search_ms();
    let steps = step(ms, search_precision());
    eprintln!("the table at {ms} ms in {}", search_precision());
    let handle = Handle::new().unwrap();
    let top = *SEARCH_GRID.last().unwrap();
    let mut rng = Lcg(6);
    let nb = SEARCH_GRID.len();
    let mut cands: Vec<Vec<Candidate>> = Vec::new();
    let mut own: Vec<Vec<f64>> = Vec::new();
    // Each product's candidate that is the heuristic's own pick at each bucket.
    let mut own_idx: Vec<Vec<usize>> = Vec::new();
    let first = std::time::Instant::now();
    let mut secs = [0.0; 2];
    for step in &steps {
        let what = step.0;
        let o = Operands::new(&stream, &mut rng, step, top);
        let blocks = Blocks::new(&stream, &mut rng, step, top);
        let (mut list, made, own_at) = gather(&handle, &stream, step, &o, Some(&blocks));
        let all: Vec<usize> = (0..nb).collect();
        time_first(
            &handle, &stream, step, &o, &mut list, &made, &own_at, &all, false, &mut secs,
        );
        eprintln!("{what}: {} algorithms", list.len());
        own.push((0..nb).map(|b| list[own_at[b]].t[b]).collect());
        own_idx.push(own_at);
        cands.push(list);
    }
    eprintln!(
        "the first timing: {:.0} s, of it timing each candidate once {:.0} s and the confirmation round {:.0} s",
        first.elapsed().as_secs_f64(),
        secs[0],
        secs[1]
    );
    let mut own_sum: Vec<f64> = (0..nb).map(|b| own.iter().map(|o| o[b]).sum()).collect();
    assert!(
        own_sum.iter().all(|t| t.is_finite()),
        "a heuristic's own pick does not run at its own bucket: {own_sum:?}"
    );
    eprintln!(
        "ms of products a step, own picks: {}",
        SEARCH_GRID
            .iter()
            .zip(&own_sum)
            .map(|(r, v)| format!("{r}: {v:.3}"))
            .collect::<Vec<_>>()
            .join(", ")
    );
    // Whether pick `pick` of product `p` is clean on the range i..=j's
    // ACCEPT_DRAWS draws and its large one: on each, every stream's block
    // the same at the range's lowest count and every bucket in it as the
    // first stream's at the top.
    let accepts = |p: usize, pick: (usize, usize), i: usize, j: usize| -> bool {
        let step = &steps[p];
        let (what, per) = (step.0, step.4);
        let low = if i == 0 { 1 } else { SEARCH_GRID[i - 1] + 1 };
        let top = SEARCH_GRID[j];
        let counts: Vec<usize> = std::iter::once(low)
            .chain(SEARCH_GRID[i..=j].iter().copied().filter(|&b| b > low))
            .collect();
        range_draws(ms, what, low, top, ACCEPT_DRAWS)
            .into_iter()
            .all(|d| {
                let (ops, blocks) = drawn(&stream, step, top, d);
                let pin = Pin {
                    rows: (pick.0 * per) as u64,
                    choice: pick.1,
                    fallback: false,
                    algo: None,
                };
                let Ok(prod) = ops.product(&handle, &stream, step, pin) else {
                    return false;
                };
                let h = blocks.same(&ops, &handle, &stream, &prod, top, per);
                h.is_some()
                    && counts
                        .iter()
                        .all(|&c| blocks.same(&ops, &handle, &stream, &prod, c, per) == h)
            })
    };
    let limit = search_limit();
    eprintln!("the search's limit: {limit:.3}");
    let ops: Vec<Operands> = steps
        .iter()
        .map(|s| Operands::new(&stream, &mut rng, s, top))
        .collect();
    // The partition, found again without each chosen pick that fails a
    // range's accepting draws, and on the check's own times wherever a
    // bucket has been measured by it, until every chosen pick passes its
    // range's draws and every bucket is within the limit by that measure.
    let mut accepted = std::collections::HashSet::new();
    // The check's ratio at a bucket with one choice of each product's algorithm.
    let mut measured: std::collections::HashMap<(usize, Vec<usize>), f64> =
        std::collections::HashMap::new();
    // Buckets where every candidate has been timed again, as the check times.
    let mut retimed = vec![false; nb];
    // Each product's own pick at bucket b, as candidate indices.
    let own_at = |b: usize| -> Vec<usize> { own_idx.iter().map(|o| o[b]).collect() };
    // `floors`: the buckets ever over by both measures. Before `EAGER_FROM`
    // validation passes such a bucket may close a range of its own at the
    // own pick for every product; from it on, each one does.
    // The wider round's timings and seconds.
    let mut wider = (0usize, 0.0f64);
    let settled = search::settle(nb, EAGER_FROM, EAGER_FROM + nb, |floors, eager| {
        // A range i..=j: each product's cheapest algorithm that gives the same
        // block at every bucket of the range; the range's worst bucket ratio.
        let fit = |i: usize, j: usize| -> Option<(f64, Vec<usize>)> {
            let mut chosen = Vec::new();
            for list in &cands {
                let best = list
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| {
                        let h = c.block[i];
                        h.is_some() && (i..=j).all(|b| c.block[b] == h && c.t[b].is_finite())
                    })
                    .min_by(|(_, a), (_, b)| {
                        let sum = |c: &Candidate| (i..=j).map(|x| c.t[x]).sum::<f64>();
                        sum(a).total_cmp(&sum(b))
                    })?
                    .0;
                chosen.push(best);
            }
            let worst = (i..=j)
                .map(|b| {
                    measured
                        .get(&(b, chosen.clone()))
                        .copied()
                        .unwrap_or_else(|| {
                            chosen
                                .iter()
                                .zip(&cands)
                                .map(|(&c, list)| list[c].t[b])
                                .sum::<f64>()
                                / own_sum[b]
                        })
                })
                .fold(0.0, f64::max);
            Some((worst, chosen))
        };
        // Every product's own pick at bucket b is clean there.
        let clean_own = |b: usize| -> bool {
            own_at(b)
                .iter()
                .zip(&cands)
                .all(|(&c, list)| list[c].block[b].is_some())
        };
        let ratio = |i: usize, j: usize| fit(i, j).map(|f| f.0);
        let found = if eager {
            if let Some(b) = (0..nb).find(|&b| floors[b] && !clean_own(b)) {
                let unclean: Vec<String> = own_at(b)
                    .iter()
                    .zip(&cands)
                    .zip(&steps)
                    .filter(|((c, list), _)| list[**c].block[b].is_none())
                    .map(|((c, list), step)| format!("{} ({:?})", step.0, list[*c].config))
                    .collect();
                eprintln!(
                    "{} streams: an own pick is not clean there: {}",
                    SEARCH_GRID[b],
                    unclean.join(", ")
                );
                return None;
            }
            // Adjacent floors share a range only where every product's own
            // pick is the same algorithm, clean across both.
            let same_own = |b: usize| -> bool {
                own_at(b) == own_at(b + 1)
                    && own_at(b)
                        .iter()
                        .zip(&cands)
                        .all(|(&c, list)| list[c].block[b] == list[c].block[b + 1])
            };
            search::partition_around(nb, limit, ratio, floors, same_own)?
        } else {
            search::partition(nb, limit, ratio, |b| floors[b] && clean_own(b))?
        };
        let fits: Vec<(f64, Vec<usize>)> = found
            .iter()
            .map(|&(i, j, floor)| {
                if floor {
                    (1.0, own_at(i))
                } else {
                    fit(i, j).unwrap()
                }
            })
            .collect();
        // The wider round: each range's chosen algorithm, at every bucket of
        // the range where it has no `QUICK` measure yet, timed again against
        // the own pick by `QUICK` (`search::confirm_ranges`); the partition
        // is then found again on those times.
        let chosen: Vec<Vec<usize>> = fits.iter().map(|(_, c)| c.clone()).collect();
        let begun = std::time::Instant::now();
        let again = search::confirm_ranges(&found, &chosen, |p, c, b| {
            if std::mem::replace(&mut cands[p][c].confirmed[b], true) {
                return false;
            }
            let (step, o) = (&steps[p], &ops[p]);
            let n = SEARCH_GRID[b] * step.4;
            let own_pick = Pin {
                rows: n as u64,
                choice: 0,
                fallback: true,
                algo: None,
            };
            let best = o.product(&handle, &stream, step, own_pick).unwrap();
            let pin = Pin {
                rows: (cands[p][c].pick.0 * step.4) as u64,
                choice: cands[p][c].pick.1,
                fallback: false,
                algo: None,
            };
            let made = o.product(&handle, &stream, step, pin).unwrap();
            let (ours, theirs) = pair_by(
                &stream,
                QUICK,
                &|| o.run(&handle, &stream, &made, n, &o.d),
                &|| o.run(&handle, &stream, &best, n, &o.d),
            );
            cands[p][c].t[b] = own[p][b] * ours / theirs;
            wider.0 += 1;
            true
        });
        wider.1 += begun.elapsed().as_secs_f64();
        if again {
            return Some(search::Pass::Again);
        }
        let found: Vec<(usize, usize)> = found.iter().map(|&(i, j, _)| (i, j)).collect();
        let mut failed = Vec::new();
        for (&(i, j), (_, chosen)) in found.iter().zip(&fits) {
            for (p, &c) in chosen.iter().enumerate() {
                if accepted.contains(&(p, c, i, j)) {
                    continue;
                }
                if accepts(p, cands[p][c].pick, i, j) {
                    accepted.insert((p, c, i, j));
                } else {
                    failed.push((p, c, i, j));
                }
            }
        }
        if !failed.is_empty() {
            for (p, c, i, j) in failed {
                eprintln!(
                    "{}: {:?} ({:?}) fails an accepting draw at {} to {} streams; passed over there",
                    steps[p].0,
                    cands[p][c].pick,
                    cands[p][c].config,
                    SEARCH_GRID[i],
                    SEARCH_GRID[j]
                );
                for b in i..=j {
                    cands[p][c].block[b] = None;
                }
            }
            return Some(search::Pass::Again);
        }
        let (mut timed, mut over, mut over_at) = (0, Vec::new(), Vec::new());
        for (&(i, j), (_, chosen)) in found.iter().zip(&fits) {
            for b in i..=j {
                let key = (b, chosen.clone());
                if measured.contains_key(&key) {
                    continue;
                }
                // The heuristic's own pick for every product is the check's
                // other side: 1 by what it is, whatever a timing of it reads.
                if chosen.iter().zip(&own_idx).all(|(&c, own)| c == own[b]) {
                    measured.insert(key, 1.0);
                    continue;
                }
                let measure = || {
                    let pairs = pair_at(
                        &handle,
                        &stream,
                        &steps,
                        &ops,
                        SEARCH_GRID[b],
                        &|p| {
                            let c = &cands[p][chosen[p]];
                            Pin {
                                rows: (c.pick.0 * steps[p].4) as u64,
                                choice: c.pick.1,
                                fallback: false,
                                algo: None,
                            }
                        },
                        STEADY,
                    );
                    let ratio = pairs.iter().map(|x| x.0).sum::<f64>()
                        / pairs.iter().map(|x| x.1).sum::<f64>();
                    (pairs, ratio)
                };
                // A bucket over by one measure is measured again before the
                // partition changes, and counts as over only if both are: a
                // bucket near the limit flips between measures by their spread.
                let (mut pairs, first) = measure();
                let mut again = None;
                let (ratio, second) = search::kept(first, limit, || {
                    let (p, r) = measure();
                    again = Some(p);
                    r
                });
                if let (Some(p), Some(r)) = (again, second)
                    && r < first
                {
                    pairs = p;
                }
                for (p, &(ours, theirs)) in pairs.iter().enumerate() {
                    own[p][b] = theirs;
                    cands[p][own_idx[p][b]].t[b] = theirs;
                    if chosen[p] != own_idx[p][b] {
                        cands[p][chosen[p]].t[b] = ours;
                    }
                }
                own_sum[b] = pairs.iter().map(|x| x.1).sum();
                if ratio > limit {
                    over.push(format!(
                        "{} streams {first:.3} then {:.3}",
                        SEARCH_GRID[b],
                        second.unwrap_or(first)
                    ));
                    over_at.push(b);
                }
                measured.insert(key, ratio);
                timed += 1;
            }
        }
        // At a bucket found over, every candidate of every product is timed
        // again, each in its own alternation with the heuristic's own pick,
        // and takes that pair's ratio of the own pick's time: a partition
        // found again on one more single timing there would pick the next
        // candidate timed at a good moment, and candidates timed in a row
        // after the own pick all read slow on a card that slows its clock
        // under load.
        for &b in &over_at {
            if std::mem::replace(&mut retimed[b], true) {
                continue;
            }
            for (p, step) in steps.iter().enumerate() {
                let (o, n) = (&ops[p], SEARCH_GRID[b] * step.4);
                let own_pick = Pin {
                    rows: n as u64,
                    choice: 0,
                    fallback: true,
                    algo: None,
                };
                let best = o.product(&handle, &stream, step, own_pick).unwrap();
                for c in cands[p].iter_mut().filter(|c| c.t[b].is_finite()) {
                    let pin = Pin {
                        rows: (c.pick.0 * step.4) as u64,
                        choice: c.pick.1,
                        fallback: false,
                        algo: None,
                    };
                    let Ok(made) = o.product(&handle, &stream, step, pin) else {
                        continue;
                    };
                    if made.check(&handle, n as u64).is_err() {
                        continue;
                    }
                    let (ours, theirs) = pair_by(
                        &stream,
                        QUICK,
                        &|| o.run(&handle, &stream, &made, n, &o.d),
                        &|| o.run(&handle, &stream, &best, n, &o.d),
                    );
                    c.t[b] = own[p][b] * ours / theirs;
                }
            }
        }
        eprintln!(
            "the check's measure at {timed} buckets of {} ranges: {}",
            found.len(),
            if over.is_empty() {
                "none over".to_string()
            } else {
                format!("over, so the partition again: {}", over.join(", "))
            }
        );
        Some(if over.is_empty() {
            search::Pass::Done((found, fits))
        } else {
            search::Pass::Over(over_at)
        })
    });
    let ((found, fits), passes) = settled.unwrap_or_else(|e| {
        panic!("{e}: no partition holds every bucket within the limit with clean algorithms, own-pick floors included")
    });
    eprintln!("{passes} validation passes over the limit, eager from the {EAGER_FROM}th");
    eprintln!(
        "the wider round: {} picks timed again at a bucket of their range, {:.0} s",
        wider.0, wider.1
    );
    let own_floors = found
        .iter()
        .zip(&fits)
        .filter(|((i, _), (_, chosen))| *chosen == own_at(*i))
        .count();
    eprintln!(
        "{} ranges, {own_floors} of them the own picks:",
        found.len()
    );
    for (&(i, j), (_, chosen)) in found.iter().zip(&fits) {
        let worst = (i..=j)
            .map(|b| measured[&(b, chosen.clone())])
            .fold(0.0, f64::max);
        eprintln!(
            "  {} to {} streams: worst {worst:.3}{}",
            SEARCH_GRID[i],
            SEARCH_GRID[j],
            if *chosen == own_at(i) {
                ", the own picks"
            } else {
                ""
            }
        );
    }
    // SAFETY: cublasLtGetVersion takes no arguments and reads no state.
    let cublaslt = unsafe { cudarc::cublaslt::sys::cublasLtGetVersion() };
    let mut table = format!(
        "Table {{\n    card: {:?},\n    cublaslt: {cublaslt},\n    lookahead_ms: {ms},\n    precision: Precision::{:?},\n    tops: &{:?},\n    picks: &[\n",
        ctx.name().unwrap(),
        search_precision(),
        found
            .iter()
            .map(|&(_, j)| SEARCH_GRID[j])
            .collect::<Vec<_>>()
    );
    for (p, &(what, kind, m, k, per, _, _)) in steps.iter().enumerate() {
        let picks: Vec<(usize, usize, Option<voxasr_backend_cuda::lt::Config>)> = fits
            .iter()
            .map(|(_, c)| {
                let c = &cands[p][c[p]];
                (c.pick.0, c.pick.1, Some(c.config))
            })
            .collect();
        table += &format!(
            "        // {what}\n        ((Kind::{kind:?}, {m}, {k}, {per}), &{picks:?}),\n"
        );
    }
    eprintln!("{table}    ],\n}}");
}

/// The kernels' quantiser against QuantizeLinear's division at every
/// activation scale of each lookahead's encoder:
/// every finite fp16 value and the e4m3 midpoints' neighbours, byte for byte.
/// 560 and 1120 ms quantise the same tensors as 160 ms;
/// 80 ms none of its attention cores', seven a layer.
#[test]
fn the_quantiser_is_quantize_linear_at_every_scale_of_each_lookaheads_encoder() {
    let (ctx, stream) = device();
    let dir: PathBuf = std::env::var_os("VOXASR_PACKAGE")
        .expect("VOXASR_PACKAGE is not set: the gpu feature's tests need it")
        .into();
    let opened = voxasr_backend_cuda::Opened::open(&dir).unwrap();
    let mut scales: Vec<(String, f32)> = Vec::new();
    let mss = lookaheads();
    for &ms in &mss {
        let prefix = format!("r{}.", framing(ms).0);
        let mine: Vec<(String, f32)> = opened
            .runtime
            .names()
            .filter(|n| n.starts_with(&prefix))
            .map(|n| {
                (
                    n.to_owned(),
                    voxasr_backend_cuda::half_to_f32(opened.runtime.f16(n).unwrap().data[0]),
                )
            })
            .collect();
        let want = if ms == 80 { 553 - 7 * 24 } else { 553 };
        assert_eq!(
            mine.len(),
            want,
            "the {ms} ms graph's activation quantisers"
        );
        scales.extend(mine);
    }
    scales.sort_by(|a, b| a.1.total_cmp(&b.1));
    scales.dedup_by(|a, b| a.1 == b.1);
    let module = voxasr_backend_cuda::module(
        &ctx,
        "layer.cu",
        &shape(mss[0]).header(),
        voxasr_backend_cuda::LAYER_CU,
        None,
    )
    .unwrap();
    let check = module.load_function("q8_check").unwrap();
    let (total, bad) =
        voxasr_backend_cuda::layer::quantiser_check(&stream, &check, &scales).unwrap();
    eprintln!("{total} values at {} distinct scales", scales.len());
    assert!(
        bad.is_empty(),
        "bytes differ from QuantizeLinear's at {}",
        bad.join(", ")
    );
}

/// A product of fp16 operands, `p` at `n` rows of `k` (`signed` or
/// nonnegative, a zero bias where `bias`, through a ReLU where `relu`),
/// against the sum of the same operands in f64 on a sample of D: each
/// failure pushed to `bad` as `label`'s, and the count of elements rounded
/// otherwise than their exact sum added to `moved`.
#[allow(clippy::too_many_arguments)]
fn fp16_sums(
    handle: &Handle,
    stream: &Arc<CudaStream>,
    rng: &mut Lcg,
    p: &Product,
    (m, k, n): (usize, usize, usize),
    signed: bool,
    relu: bool,
    label: &str,
    bad: &mut Vec<String>,
    moved: &mut usize,
) {
    use voxasr_backend_cuda::{f32_to_half, half_to_f32};
    let ulp16 = |v: f64| {
        let h = f32_to_half(v.abs() as f32) & 0x7fff;
        f64::from(half_to_f32(h + 1)) - f64::from(half_to_f32(h))
    };
    let sign = |v: Vec<u16>| -> Vec<u16> {
        if signed {
            v
        } else {
            v.into_iter().map(|b| b & 0x7fff).collect()
        }
    };
    let (w, x) = (sign(rng.f16(m * k)), sign(rng.f16(n * k)));
    let (wd, xd) = (
        stream.clone_htod(&w).unwrap(),
        stream.clone_htod(&x).unwrap(),
    );
    let (dd, ws) = (
        stream.alloc_zeros::<u16>(n * m).unwrap(),
        stream.alloc_zeros::<u8>(WORKSPACE).unwrap(),
    );
    // SAFETY: w is m x k, x n x k, d n x m, ws WORKSPACE bytes, all live past the sync below.
    unsafe {
        p.run(
            handle,
            n as u64,
            ptr(&wd, stream),
            ptr(&xd, stream),
            ptr(&dd, stream),
            ptr(&ws, stream),
            stream.cu_stream() as _,
        )
        .unwrap()
    };
    let d = stream.clone_dtoh(&dd).unwrap();
    let f = |v: &[u16]| -> Vec<f64> { v.iter().map(|&b| f64::from(half_to_f32(b))).collect() };
    for _ in 0..2048 {
        let (i, j) = (rng.next() as usize % n, rng.next() as usize % m);
        let (row, col) = (f(&x[i * k..][..k]), f(&w[j * k..][..k]));
        let sum: f64 = row.iter().zip(&col).map(|(a, b)| a * b).sum();
        let exact = if relu { sum.max(0.0) } else { sum };
        let terms: f64 = row.iter().zip(&col).map(|(a, b)| (a * b).abs()).sum();
        let got = f64::from(half_to_f32(d[i * m + j]));
        let bound = k as f64 * 2f64.powi(-24) * terms;
        if f32_to_half(exact as f32) != d[i * m + j] {
            *moved += 1;
        }
        if (got - exact).abs() > 0.5 * ulp16(got).max(ulp16(exact)) + bound {
            bad.push(format!(
                "{label}, {}, {}, ({i}, {j}): exact {exact:e}, got {got:e}, bound {bound:e}",
                if signed { "signed" } else { "nonnegative" },
                p.describe()
            ));
        }
    }
}

/// Each fp16 product a step runs at each lookahead, its
/// fp16 operands accumulated in fp32, gives each element its exact sum rounded to
/// fp16, or an fp16 tie: the exact sum within k x 2^-24 x the sum of its
/// terms' magnitudes of the midpoint. The reference is the arithmetic: the
/// sum of the same fp16 operands in f64, on a sample of each output. Signed
/// operands, as the layer's are, and nonnegative ones, where the sum of the
/// terms' magnitudes is the sum's own and the bound is under half an fp16
/// ulp of it, so a result one ulp off fails (tools/cuda/product16_mutants.py).
/// The heuristic's own pick at each layer product's shapes, then every
/// committed pick of an fp16 product on this card (the FP8 tables' among
/// them) at its range's lowest count and top, built as the backend builds
/// it: a pick that adds its split-K partials in fp16 fails here.
#[test]
fn each_fp16_layer_product_gives_its_exact_sum_rounded_or_a_tie() {
    let (ctx, stream) = device();
    let handle = Handle::new().unwrap();
    let mut rng = Lcg(16);
    let mut bad = Vec::new();
    let mut moved = 0usize;
    for ms in runs_of(Precision::Fp16) {
        let t = shape(ms).t;
        for (what, m, k) in [
            ("q, out, pw2, pos", 1024, 1024),
            ("kv, pw1", 2048, 1024),
            ("ff linear1", 4096, 1024),
            ("ff linear2", 1024, 4096),
        ] {
            for (streams, signed) in [
                (1, true),
                (8, true),
                (144, true),
                (512, true),
                (8, false),
                (144, false),
            ] {
                let n = streams * t;
                let p = Product::fp16(
                    &handle, what, m as u64, k as u64, n as u64, 0, false, WORKSPACE,
                )
                .unwrap();
                let label = format!("{ms} ms: {what} at {streams} streams");
                fp16_sums(
                    &handle,
                    &stream,
                    &mut rng,
                    &p,
                    (m, k, n),
                    signed,
                    false,
                    &label,
                    &mut bad,
                    &mut moved,
                );
            }
        }
    }
    let mut picks = 0usize;
    for (ms, precision) in runs() {
        let ranges = Ranges::of(&ctx, ms, precision).unwrap();
        if ranges.table.is_none() {
            continue;
        }
        let tops = tops(&ranges);
        let zero = stream.alloc_zeros::<u16>(4096 * 2).unwrap();
        for step in step(ms, precision).iter().filter(|s| s.1 == Kind::Fp16) {
            let &(what, kind, m, k, per, _, bias) = step;
            for (r, &top) in tops.iter().enumerate() {
                let low = if r == 0 { 1 } else { tops[r - 1] + 1 };
                for (streams, signed) in [(low, false), (top, true), (top, false)] {
                    let pin = ranges.pin(what, kind, m, k, per, streams);
                    let b = if bias { ptr(&zero, &stream) } else { 0 };
                    let p = pin
                        .product(|choice| {
                            Product::fp16_candidate(
                                &handle,
                                what,
                                m as u64,
                                k as u64,
                                pin.rows,
                                b,
                                bias,
                                WORKSPACE,
                                choice,
                                lt::SERVED,
                            )
                        })
                        .unwrap_or_else(|e| {
                            panic!("{ms} ms in {precision}: {what} at {streams} streams: {e}")
                        });
                    let label = format!(
                        "{ms} ms in {precision}: {what} at {streams} streams ({low} to {top}), its pick"
                    );
                    fp16_sums(
                        &handle,
                        &stream,
                        &mut rng,
                        &p,
                        (m, k, streams * per),
                        signed,
                        bias,
                        &label,
                        &mut bad,
                        &mut moved,
                    );
                    picks += 1;
                }
            }
        }
    }
    eprintln!(
        "fp16 products: {moved} sampled elements rounded otherwise than their exact sum, {} of them outside their bound; {picks} committed picks sampled",
        bad.len()
    );
    assert!(
        bad.is_empty(),
        "fp16 products outside k 2^-24 sum|terms| of their exact sums: {} of them, the first {:#?}",
        bad.len(),
        &bad[..bad.len().min(20)]
    );
}

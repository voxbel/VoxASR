//! The batch-invariance probes: cuBLASLt's batch invariance modes
//! against the committed tables, product by product, at VOXASR_LOOKAHEAD
//! (160 if unset) in VOXASR_PRECISION (fp8 if unset). Reported, run by name
//! with the card to itself.
//!
//! Environment, besides the gpu binary's:
//! - `VOXASR_PROBE_PARTS` (as `batch,position`): the parts to run; all if
//!   unset.
//! - `VOXASR_PROBE_CONFIGS` (as `table,AUTO`): the configurations to run, by
//!   name; all if unset.

use std::path::PathBuf;
use std::sync::Arc;

use cudarc::driver::{CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;
use voxasr_backend_cuda::backend::buckets;
use voxasr_backend_cuda::lt::{self, Handle, Invariance, LtError, Product};
use voxasr_backend_cuda::nvrtc::{self, Cache, Nvrtc};
use voxasr_backend_cuda::ranges::{Pin, Ranges, range};

use super::{
    Kind, Lcg, Operands, POSITION_DRAWS, Step, bytes_of, device, drawn, range_draws, search_ms,
    search_precision, step, tops,
};

/// cublasLt.h's modes, by name.
pub const MODES: [(&str, Invariance); 5] = [
    ("ALIGN_2B", Invariance::CUBLASLT_BATCH_INVARIANCE_ALIGN_2B),
    ("ALIGN_4B", Invariance::CUBLASLT_BATCH_INVARIANCE_ALIGN_4B),
    ("ALIGN_8B", Invariance::CUBLASLT_BATCH_INVARIANCE_ALIGN_8B),
    ("ALIGN_16B", Invariance::CUBLASLT_BATCH_INVARIANCE_ALIGN_16B),
    ("AUTO", Invariance::CUBLASLT_BATCH_INVARIANCE_AUTO),
];

/// Where a configuration takes each product's algorithm at a bucket: the
/// committed table's pick, or the heuristic's own pick at the bucket's rows
/// under `flags`.
#[derive(Clone, Copy, Debug)]
struct Config {
    name: &'static str,
    flags: Invariance,
    table: bool,
}

/// The configurations: DISABLED at the heuristic's own pick at each bucket,
/// the table's picks (as the server runs), then each mode at its own picks;
/// those `VOXASR_PROBE_CONFIGS` names if set.
fn configs() -> Vec<Config> {
    let mut all = vec![
        Config {
            name: "DISABLED",
            flags: lt::SERVED,
            table: false,
        },
        Config {
            name: "table",
            flags: lt::SERVED,
            table: true,
        },
    ];
    all.extend(MODES.iter().map(|&(name, flags)| Config {
        name,
        flags,
        table: false,
    }));
    match std::env::var("VOXASR_PROBE_CONFIGS") {
        Ok(v) => {
            let asked: Vec<&str> = v.split(',').map(str::trim).collect();
            let kept: Vec<Config> = all
                .into_iter()
                .filter(|c| asked.contains(&c.name))
                .collect();
            assert_eq!(kept.len(), asked.len(), "VOXASR_PROBE_CONFIGS={v}");
            kept
        }
        Err(_) => all,
    }
}

fn part(name: &str) -> bool {
    std::env::var("VOXASR_PROBE_PARTS").map_or(true, |v| v.split(',').any(|p| p.trim() == name))
}

/// `step`'s product as `cfg` makes it for `streams` streams, on `ops`'s
/// operands, checked at its rows.
fn made(
    cfg: &Config,
    ranges: &Ranges,
    ops: &Operands,
    handle: &Handle,
    stream: &Arc<CudaStream>,
    step: &Step,
    streams: usize,
) -> Result<Product, LtError> {
    let &(what, kind, m, k, per, _, _) = step;
    let pin = if cfg.table {
        ranges.pin(what, kind, m, k, per, streams)
    } else {
        Pin {
            rows: (streams * per) as u64,
            choice: 0,
            fallback: true,
            algo: None,
        }
    };
    ops.product_under(handle, stream, step, pin, cfg.flags)?
        .running_at(handle, (streams * per) as u64)
}

/// Whether each of `streams` blocks of `block` bytes in D differs from the
/// first, one int a block, computed on the card.
const DIFFERS: &str = r#"
extern "C" __global__ void differs(const unsigned char* d, long long block, int streams, int* out) {
  const int s = blockIdx.x;
  if (s >= streams) return;
  const unsigned char* a = d;
  const unsigned char* b = d + (long long)s * block;
  int bad = 0;
  for (long long i = threadIdx.x; i < block; i += blockDim.x) bad |= a[i] != b[i];
  bad = __syncthreads_or(bad);
  if (threadIdx.x == 0) out[s] = bad;
}
"#;

fn differs_kernel(stream: &Arc<CudaStream>) -> CudaFunction {
    let ctx = stream.context();
    let arch = nvrtc::arch(ctx.compute_capability().unwrap());
    let include: PathBuf = std::env::var_os("VOXASR_CUDA_INCLUDE")
        .expect("VOXASR_CUDA_INCLUDE is not set: the gpu feature's tests need it")
        .into();
    let dir = tempfile::tempdir().unwrap();
    let cubin = Cache::new(dir.path())
        .cubin(&Nvrtc { include }, DIFFERS, "differs.cu", &arch)
        .unwrap();
    ctx.load_module(Ptx::from_binary(cubin))
        .unwrap()
        .load_function("differs")
        .unwrap()
}

/// Whether any of the first `streams` blocks of `block` bytes of `d` differs
/// from the first.
fn any_differs(
    f: &CudaFunction,
    stream: &Arc<CudaStream>,
    d: &CudaSlice<u8>,
    block: usize,
    streams: usize,
) -> bool {
    let mut out = stream.alloc_zeros::<i32>(streams).unwrap();
    let (block, n) = (block as i64, streams as i32);
    let cfg = LaunchConfig {
        grid_dim: (streams as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    // SAFETY: d holds at least `streams` blocks of `block` bytes and out `streams` ints.
    unsafe {
        stream
            .launch_builder(f)
            .arg(d)
            .arg(&block)
            .arg(&n)
            .arg(&mut out)
            .launch(cfg)
            .unwrap();
    }
    stream.clone_dtoh(&out).unwrap().iter().any(|&b| b != 0)
}

/// D's bytes a stream: its rows times m elements of D's type.
fn block_of(step: &Step) -> usize {
    let &(_, kind, m, _, per, _, _) = step;
    per * m * if kind == Kind::Fp8 { 2 } else { bytes_of(kind) }
}

/// The batch-size test: one stream's rows and starting D, alone (one
/// stream, at position 0) and at positions first, middle and last of every
/// bucket of `grid`, among other streams' random rows. Each bucket's
/// positions whose D is not the alone bytes, and each bucket's algorithm;
/// the first bucket where the configuration makes no product, if any.
#[allow(clippy::type_complexity)]
fn batch_size(
    cfg: &Config,
    ranges: &Ranges,
    handle: &Handle,
    stream: &Arc<CudaStream>,
    step: &Step,
    grid: &[usize],
    rng: &mut Lcg,
) -> Result<Vec<(usize, Vec<usize>, lt::Config)>, String> {
    let &(_, kind, _, k, per, _, _) = step;
    let top = *grid.last().unwrap();
    let mut ops = Operands::new(stream, rng, step, top);
    let (xb, cb) = (per * k * bytes_of(kind), block_of(step));
    let mut c_dev = stream.clone_htod(&ops.c).unwrap();
    let s_x = stream.clone_dtoh(&ops.x.slice(0..xb)).unwrap();
    let s_c = ops.c[..cb].to_vec();
    let run = |ops: &mut Operands, c_dev: &CudaSlice<u8>, p: &Product, streams: usize| {
        stream
            .memcpy_dtod(
                &c_dev.slice(0..streams * cb),
                &mut ops.d.slice_mut(0..streams * cb),
            )
            .unwrap();
        ops.run(handle, stream, p, streams * per, &ops.d);
    };
    let one =
        made(cfg, ranges, &ops, handle, stream, step, 1).map_err(|e| format!("alone: {e}"))?;
    run(&mut ops, &c_dev, &one, 1);
    let alone = stream.clone_dtoh(&ops.d.slice(0..cb)).unwrap();
    let mut out = Vec::new();
    for &b in grid {
        let mut at = vec![0, b / 2, b - 1];
        at.dedup();
        for &pos in at.iter().filter(|&&p| p > 0) {
            stream
                .memcpy_htod(&s_x, &mut ops.x.slice_mut(pos * xb..(pos + 1) * xb))
                .unwrap();
            stream
                .memcpy_htod(&s_c, &mut c_dev.slice_mut(pos * cb..(pos + 1) * cb))
                .unwrap();
        }
        let p = made(cfg, ranges, &ops, handle, stream, step, b)
            .map_err(|e| format!("at {b} streams: {e}"))?;
        run(&mut ops, &c_dev, &p, b);
        let bad: Vec<usize> = at
            .iter()
            .copied()
            .filter(|&pos| {
                stream
                    .clone_dtoh(&ops.d.slice(pos * cb..(pos + 1) * cb))
                    .unwrap()
                    != alone
            })
            .collect();
        out.push((b, bad, p.config()));
    }
    Ok(out)
}

/// The position test as a_streams_product_is_the_same_bytes_at_every_position
/// runs it, on the card's table's ranges: each range's POSITION_DRAWS
/// seeded draws and its large one, every stream's rows the same block, at
/// each bucket of the range. Each bucket's failing draws; the first bucket
/// where the configuration makes no product, if any.
fn position(
    cfg: &Config,
    ranges: &Ranges,
    handle: &Handle,
    stream: &Arc<CudaStream>,
    f: &CudaFunction,
    step: &Step,
    grid: &[usize],
) -> Result<Vec<(usize, Vec<usize>)>, String> {
    let &(what, _, _, _, per, _, _) = step;
    let ms = search_ms();
    let tops = tops(ranges);
    let block = block_of(step);
    let mut bad: Vec<(usize, Vec<usize>)> = grid.iter().map(|&b| (b, Vec::new())).collect();
    for (r, &top) in tops.iter().enumerate() {
        let low = if r == 0 { 1 } else { tops[r - 1] + 1 };
        let at: Vec<usize> = (0..grid.len())
            .filter(|&i| (low..=top).contains(&grid[i]))
            .collect();
        if at.is_empty() {
            continue;
        }
        for (i, &d) in range_draws(ms, what, low, top, POSITION_DRAWS)
            .iter()
            .enumerate()
        {
            let (mut ops, blocks) = drawn(stream, step, grid[*at.last().unwrap()], d);
            let c = stream.clone_htod(&blocks.c[0]).unwrap();
            for &g in &at {
                let b = grid[g];
                let p = made(cfg, ranges, &ops, handle, stream, step, b)
                    .map_err(|e| format!("at {b} streams: {e}"))?;
                stream
                    .memcpy_dtod(&c.slice(0..b * block), &mut ops.d.slice_mut(0..b * block))
                    .unwrap();
                ops.run_on(handle, stream, &p, b * per, &blocks.x[0], &ops.d);
                if any_differs(f, stream, &ops.d, block, b) {
                    bad[g].1.push(i);
                }
            }
        }
    }
    Ok(bad)
}

/// Runs of equal values as `value at a to b`.
fn runs<T: PartialEq + std::fmt::Debug>(grid: &[usize], v: &[T]) -> String {
    let mut out = Vec::new();
    let mut i = 0;
    while i < v.len() {
        let mut j = i;
        while j + 1 < v.len() && v[j + 1] == v[i] {
            j += 1;
        }
        out.push(format!("{:?} at {} to {}", v[i], grid[i], grid[j]));
        i = j + 1;
    }
    out.join("; ")
}

/// Reported: for every product of the step at VOXASR_LOOKAHEAD, in each
/// configuration (DISABLED and each mode at the heuristic's own pick at
/// each bucket, and the committed table's picks):
/// - the batch-size test at every bucket to the table's top: the buckets
///   where a stream's D at position first, middle or last is not its D
///   alone, and the algorithm (all nine attributes) at each bucket;
/// - the position test, each range's draws at each of its buckets;
/// - each algorithm's least alignment of A, B, C and D (cuBLASLt's
///   capabilities) beside the operands' leading dimensions in bytes.
///
/// DISABLED's own picks fail the batch-size test across buckets and the
/// table's across its ranges, so the test can see a difference.
#[test]
#[ignore = "a probe: run it by name"]
fn probe_batch_invariance_of_the_products() {
    let (ctx, stream) = device();
    let ms = search_ms();
    let handle = Handle::new().unwrap();
    let ranges = Ranges::of(&ctx, ms, search_precision()).unwrap();
    // SAFETY: cublasLtGetVersion takes no arguments and reads no state.
    let version = unsafe { cudarc::cublaslt::sys::cublasLtGetVersion() };
    eprintln!(
        "{}, cuBLASLt {version}, {ms} ms: {ranges}",
        ctx.name().unwrap()
    );
    let tops = tops(&ranges);
    let grid = buckets(*tops.last().unwrap());
    let steps = step(ms, search_precision());
    let configs = configs();
    let f = differs_kernel(&stream);
    for cfg in &configs {
        for (p, s) in steps.iter().enumerate() {
            let what = s.0;
            if part("batch") {
                let found = match batch_size(cfg, &ranges, &handle, &stream, s, &grid, &mut Lcg(7))
                {
                    Ok(f) => f,
                    Err(e) => {
                        eprintln!("{}: {what}: batch size: no product {e}", cfg.name);
                        continue;
                    }
                };
                let bad: Vec<String> = found
                    .iter()
                    .filter(|(_, bad, _)| !bad.is_empty())
                    .map(|(b, bad, _)| format!("{b} ({bad:?})"))
                    .collect();
                let across: Vec<usize> = found
                    .iter()
                    .filter(|(b, bad, _)| !bad.is_empty() && range(tops, *b) != range(tops, 1))
                    .map(|(b, _, _)| *b)
                    .collect();
                eprintln!(
                    "{}: {what}: batch size: {} of {} buckets differ from alone{}{}",
                    cfg.name,
                    bad.len(),
                    grid.len(),
                    if bad.is_empty() {
                        String::new()
                    } else {
                        format!(" (bucket (positions)): {}", bad.join(", "))
                    },
                    if bad.is_empty() {
                        String::new()
                    } else {
                        format!("; outside alone's range: {}", across.len())
                    }
                );
                let algos: Vec<lt::Config> = found.iter().map(|x| x.2).collect();
                let mut distinct = algos.clone();
                distinct.sort();
                distinct.dedup();
                eprintln!(
                    "{}: {what}: {} algorithm(s): {}",
                    cfg.name,
                    distinct.len(),
                    runs(&grid, &algos)
                );
                if p == 0 && cfg.name == configs[0].name {
                    eprintln!(
                        "(an algorithm is [id, tile, stages, split-K, reduction, swizzle, custom, inner, cluster])"
                    );
                }
                let Ok(one) = made(
                    cfg,
                    &ranges,
                    &Operands::new(&stream, &mut Lcg(7), s, 1),
                    &handle,
                    &stream,
                    s,
                    1,
                ) else {
                    continue;
                };
                let (types, ld) = one.operands();
                let size = |t: cudarc::cublaslt::sys::cudaDataType| -> u64 {
                    use cudarc::cublaslt::sys::cudaDataType::*;
                    match t {
                        CUDA_R_8F_E4M3 => 1,
                        CUDA_R_16F => 2,
                        _ => 4,
                    }
                };
                eprintln!(
                    "{}: {what}: at 1 stream the algorithm's least alignment of A, B, C, D {:?} bytes; leading dimensions A {} B {} C/D {} bytes",
                    cfg.name,
                    one.min_alignment(),
                    ld[0] * size(types[0]),
                    ld[1] * size(types[0]),
                    ld[2] * size(types[2]),
                );
            }
            if part("position") {
                let bad = match position(cfg, &ranges, &handle, &stream, &f, s, &grid) {
                    Ok(b) => b,
                    Err(e) => {
                        eprintln!("{}: {what}: position: no product {e}", cfg.name);
                        continue;
                    }
                };
                let failed: Vec<String> = bad
                    .iter()
                    .filter(|(_, d)| !d.is_empty())
                    .map(|(b, d)| format!("{b} (draws {d:?})"))
                    .collect();
                eprintln!(
                    "{}: {what}: position: {} of {} buckets fail a draw{}",
                    cfg.name,
                    failed.len(),
                    grid.len(),
                    if failed.is_empty() {
                        String::new()
                    } else {
                        format!(": {}", failed.join(", "))
                    }
                );
            }
        }
    }
}

/// A product's types as the status probe asks for them: name, A and B's
/// type, C and D's, the compute type and the scale type.
type Kinds = (
    &'static str,
    cudarc::cublaslt::sys::cudaDataType,
    cudarc::cublaslt::sys::cudaDataType,
    cudarc::cublaslt::sys::cublasComputeType_t,
    cudarc::cublaslt::sys::cudaDataType,
);

/// One question to the heuristic: the operations on A and B (1 is T), m, n
/// and k, the workspace, the batch invariance value (None: not set), the
/// batch count (1 is none) and the least alignment asked of A, B, C and D
/// (None: cuBLASLt's default, 256).
#[derive(Clone, Copy)]
struct Ask {
    ops: (u32, u32),
    mnk: (u64, u64, u64),
    workspace: usize,
    flags: Option<u32>,
    batch: i32,
    align: Option<u32>,
}

/// The heuristic's status and how many algorithms of 8 it returns for `ask`,
/// on descriptors and layouts built with cudarc's calls alone (none of lt.rs).
fn heuristic(
    handle: cudarc::cublaslt::sys::cublasLtHandle_t,
    kind: Kinds,
    ask: Ask,
) -> (cudarc::cublaslt::sys::cublasStatus_t, i32, String) {
    use cudarc::cublaslt::result as r;
    use cudarc::cublaslt::sys;
    use cudarc::cublaslt::sys::cublasLtMatmulDescAttributes_t as Desc;
    use cudarc::cublaslt::sys::cublasLtMatmulPreferenceAttributes_t as Pref;
    use cudarc::cublaslt::sys::cublasLtMatrixLayoutAttribute_t as Layout;
    use std::ffi::c_void;
    let (_, ab, cd, compute, scale) = kind;
    let ((ta, tb), (m, n, k)) = (ask.ops, ask.mnk);
    let desc = r::create_matmul_desc(compute, scale).unwrap();
    let set = |attr: Desc, val: u32| {
        // SAFETY: `desc` is live and the value is a 32-bit attribute's.
        unsafe { r::set_matmul_desc_attribute(desc, attr, &val as *const u32 as *const c_void, 4) }
    };
    set(Desc::CUBLASLT_MATMUL_DESC_TRANSA, ta).unwrap();
    set(Desc::CUBLASLT_MATMUL_DESC_TRANSB, tb).unwrap();
    let set_flags = ask
        .flags
        .map(|f| set(Desc::CUBLASLT_MATMUL_DESC_BATCH_INVARIANCE_FLAGS, f));
    // op(A) is m x k and op(B) k x n, column-major.
    let (ar, ac) = if ta == 1 { (k, m) } else { (m, k) };
    let (br, bc) = if tb == 1 { (n, k) } else { (k, n) };
    let layouts: Vec<_> = [(ab, ar, ac), (ab, br, bc), (cd, m, n), (cd, m, n)]
        .into_iter()
        .map(|(t, rows, cols)| {
            let l = r::create_matrix_layout(t, rows, cols, rows as i64).unwrap();
            if ask.batch > 1 {
                let stride = (rows * cols) as i64;
                // SAFETY: `l` is live and each value is its attribute's type.
                unsafe {
                    sys::cublasLtMatrixLayoutSetAttribute(
                        l,
                        Layout::CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                        &ask.batch as *const i32 as *const c_void,
                        4,
                    )
                    .result()
                    .unwrap();
                    sys::cublasLtMatrixLayoutSetAttribute(
                        l,
                        Layout::CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                        &stride as *const i64 as *const c_void,
                        8,
                    )
                    .result()
                    .unwrap();
                }
            }
            l
        })
        .collect();
    let pref = r::create_matmul_pref().unwrap();
    // SAFETY: `pref` is live and each value is its attribute's type.
    unsafe {
        r::set_matmul_pref_attribute(
            pref,
            Pref::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
            &ask.workspace as *const usize as *const c_void,
            8,
        )
        .unwrap();
        if let Some(a) = ask.align {
            for attr in [
                Pref::CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES,
                Pref::CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,
                Pref::CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES,
                Pref::CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES,
            ] {
                r::set_matmul_pref_attribute(pref, attr, &a as *const u32 as *const c_void, 4)
                    .unwrap();
            }
        }
    }
    let mut results: Vec<sys::cublasLtMatmulHeuristicResult_t> =
        // SAFETY: an all-zero result is a valid value to overwrite.
        (0..8).map(|_| unsafe { std::mem::zeroed() }).collect();
    let mut returned = 0;
    // SAFETY: every descriptor and layout is live and cuBLASLt writes at most 8 results.
    let status = unsafe {
        sys::cublasLtMatmulAlgoGetHeuristic(
            handle,
            desc,
            layouts[0],
            layouts[1],
            layouts[2],
            layouts[3],
            pref,
            8,
            results.as_mut_ptr(),
            &mut returned,
        )
    };
    // SAFETY: each was created above and nothing else holds it.
    unsafe {
        let _ = r::destroy_matmul_pref(pref);
        for l in layouts {
            let _ = r::destroy_matrix_layout(l);
        }
        let _ = r::destroy_matmul_desc(desc);
    }
    let note = match set_flags {
        Some(Err(e)) => format!(" (set: {e:?})"),
        _ => String::new(),
    };
    (status, returned, note)
}

/// Reported: what cuBLASLt's heuristic answers under each batch invariance
/// value, its status and how many algorithms of 8 it returns, for an FP8, an
/// fp16 (fp32 and fp16 compute), a bf16, a TF32 and an fp32 product, at
/// three shapes and two workspaces, TN (as every product here runs) and,
/// but for FP8, NN and NT too. Then, on one shape, TN, a 32 MB workspace:
/// - each value at a strided batch count of 2 and of 8 (FP8, fp16, TF32);
/// - each ALIGN_xB mode, and AUTO, with every least alignment asked of A, B,
///   C and D set to x bytes.
///
/// With `VOXASR_PROBE_STATUS_ONE` set, one question a type alone, under
/// ALIGN_16B, for cuBLASLt's log (`CUBLASLT_LOG_LEVEL`, `CUBLASLT_LOG_FILE`).
/// With `CUBLAS_BATCH_INVARIANCE_FLAGS` set in the environment the "UNSET"
/// and "not set" columns read what it does.
#[test]
#[ignore = "a probe: run it by name"]
fn probe_batch_invariance_heuristic_status() {
    use cudarc::cublaslt::result as r;
    use cudarc::cublaslt::sys;
    use cudarc::cublaslt::sys::cublasComputeType_t as Compute;
    use cudarc::cublaslt::sys::cudaDataType::*;
    let (ctx, _stream) = device();
    // SAFETY: cublasLtGetVersion takes no arguments and reads no state.
    let version = unsafe { sys::cublasLtGetVersion() };
    eprintln!(
        "{}, cuBLASLt {version}, CUBLAS_BATCH_INVARIANCE_FLAGS={:?}",
        ctx.name().unwrap(),
        std::env::var("CUBLAS_BATCH_INVARIANCE_FLAGS").ok()
    );
    let handle = r::create_handle().unwrap();
    let kinds: [Kinds; 6] = [
        (
            "FP8",
            CUDA_R_8F_E4M3,
            CUDA_R_16F,
            Compute::CUBLAS_COMPUTE_32F,
            CUDA_R_32F,
        ),
        (
            "fp16, fp32 compute",
            CUDA_R_16F,
            CUDA_R_16F,
            Compute::CUBLAS_COMPUTE_32F,
            CUDA_R_32F,
        ),
        (
            "fp16, fp16 compute",
            CUDA_R_16F,
            CUDA_R_16F,
            Compute::CUBLAS_COMPUTE_16F,
            CUDA_R_16F,
        ),
        (
            "bf16",
            CUDA_R_16BF,
            CUDA_R_16BF,
            Compute::CUBLAS_COMPUTE_32F,
            CUDA_R_32F,
        ),
        (
            "TF32",
            CUDA_R_32F,
            CUDA_R_32F,
            Compute::CUBLAS_COMPUTE_32F_FAST_TF32,
            CUDA_R_32F,
        ),
        (
            "fp32",
            CUDA_R_32F,
            CUDA_R_32F,
            Compute::CUBLAS_COMPUTE_32F,
            CUDA_R_32F,
        ),
    ];
    let mut values: Vec<(&str, Option<u32>)> = vec![("DISABLED", Some(0))];
    values.extend(MODES.iter().map(|&(n, f)| (n, Some(f as u32))));
    values.push((
        "UNSET",
        Some(Invariance::CUBLASLT_BATCH_INVARIANCE_UNSET as u32),
    ));
    values.push(("not set", None));
    let base = Ask {
        ops: (1, 0),
        mnk: (1024, 256, 1024),
        workspace: 32 << 20,
        flags: None,
        batch: 1,
        align: None,
    };
    let row = |kind: Kinds, ask: Ask, vals: &[(&str, Option<u32>)]| -> String {
        vals.iter()
            .map(|&(v, flags)| {
                let (status, n, note) = heuristic(handle, kind, Ask { flags, ..ask });
                format!("{v}{note}: {status:?} {n}")
            })
            .collect::<Vec<_>>()
            .join("; ")
    };
    if std::env::var_os("VOXASR_PROBE_STATUS_ONE").is_some() {
        let one = [(MODES[3].0, Some(MODES[3].1 as u32))];
        for kind in kinds {
            eprintln!(
                "one: {}, TN, m 1024 n 256 k 1024: {}",
                kind.0,
                row(kind, base, &one)
            );
        }
        // SAFETY: the handle was created above and nothing else holds it.
        let _ = unsafe { r::destroy_handle(handle) };
        return;
    }
    let op = ["N", "T"];
    for kind in kinds {
        let ops: &[(u32, u32)] = if kind.1 == CUDA_R_8F_E4M3 {
            &[(1, 0)]
        } else {
            &[(1, 0), (0, 0), (0, 1)]
        };
        for &ops in ops {
            for mnk in [
                (1024u64, 2u64, 1024u64),
                (1024, 256, 1024),
                (4096, 2048, 1024),
            ] {
                for workspace in [0usize, 32 << 20] {
                    let ask = Ask {
                        ops,
                        mnk,
                        workspace,
                        ..base
                    };
                    eprintln!(
                        "{}, {}{}, m {} n {} k {}, workspace {workspace}: {}",
                        kind.0,
                        op[ops.0 as usize],
                        op[ops.1 as usize],
                        mnk.0,
                        mnk.1,
                        mnk.2,
                        row(kind, ask, &values)
                    );
                }
            }
        }
    }
    for kind in kinds
        .iter()
        .filter(|k| ["FP8", "fp16, fp32 compute", "TF32"].contains(&k.0))
    {
        for batch in [2, 8] {
            eprintln!(
                "batch count {batch}: {}, TN, m 1024 n 256 k 1024: {}",
                kind.0,
                row(*kind, Ask { batch, ..base }, &values)
            );
        }
    }
    for kind in kinds {
        for (x, (name, mode)) in [2u32, 4, 8, 16].into_iter().zip(MODES) {
            let vals = [
                (name, Some(mode as u32)),
                (MODES[4].0, Some(MODES[4].1 as u32)),
            ];
            eprintln!(
                "least alignment {x} B: {}, TN, m 1024 n 256 k 1024: {}",
                kind.0,
                row(
                    kind,
                    Ask {
                        align: Some(x),
                        ..base
                    },
                    &vals
                )
            );
        }
    }
    // SAFETY: the handle was created above and nothing else holds it.
    let _ = unsafe { r::destroy_handle(handle) };
}

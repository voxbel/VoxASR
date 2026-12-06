//! Our own CUDA runtime: the FP8 encoder, the pre-encoder
//! and greedy search as CUDA kernels compiled by NVRTC and loaded through
//! cudarc, their products on cuBLASLt, their weights from the package's
//! runtime file. No ONNX Runtime, TensorRT or cuDNN.
//!
//! The encoder layer (kernels/layer.cu) and greedy search (kernels/greedy.cu)
//! come from an earlier kernel trial, with the
//! commands its checks drive (tools/cuda, the `voxasr-cuda-check` binary).

// Kernels take device memory by pointer and cuBLASLt by handle.
#![allow(unsafe_code)]

pub mod backend;
pub mod blob;
pub mod context;
pub mod encoder;
pub mod greedy;
pub mod held;
pub mod isolator;
pub mod layer;
pub mod layer16;
pub mod lt;
pub mod nvrtc;
pub mod params;
pub mod plan;
pub mod pre;
pub mod ranges;
pub mod shape;
pub mod state;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use cudarc::driver::{
    CudaContext, CudaModule, CudaSlice, CudaStream, DevicePtr, DeviceRepr, LaunchConfig,
};
use cudarc::nvrtc::Ptx;

pub use blob::{Blob, Res};
pub use shape::{Core, Shape};

/// The English release's attention cache, which the kernel trials'
/// references and a package hold; a release's is its own (src/shape.rs).
pub const ENGLISH_CACHE: usize = 70;
/// The convolution cache's frames, at every lookahead; a step's own frames
/// are its lookahead's.
pub const CONV_CACHE: usize = 8;
pub const D: usize = 1024;
pub const HEADS: usize = 8;
pub const DK: usize = 128;
/// cuBLASLt's workspace for every product.
pub const WORKSPACE: usize = 32 << 20;
pub const FP16_NAN: u16 = 0x7e00;

/// Every FP8 projection: one scale per operand, the only FP8 scaling
/// cuBLASLt plans on sm_120 and sm_89, and fp16 out.
pub const TO_F16: lt::Fp8 = lt::Fp8 {
    scaling: lt::Scaling::Scalar,
    c: cudarc::cublaslt::sys::cudaDataType::CUDA_R_16F,
    d: cudarc::cublaslt::sys::cudaDataType::CUDA_R_16F,
};

/// Attention's activation scales and constants, as layer.cu's `Scales`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Scales {
    pub x: f32,
    pub pos_in: f32,
    pub p: f32,
    pub q_u: f32,
    pub q_v: f32,
    pub k: f32,
    pub v: f32,
    pub ac: f32,
    pub prob: f32,
    pub ctx: f32,
    pub div: f32,
    pub fill: f32,
    pub fill_after: f32,
}

// SAFETY: a plain #[repr(C)] struct of f32, laid out as layer.cu's `Scales`.
unsafe impl DeviceRepr for Scales {}

/// The kernels' sources as built into the crate.
/// The Voice Isolator's kernels.
pub const ISOLATOR_CU: &str = include_str!("../kernels/isolator.cu");
pub const LAYER_CU: &str = include_str!("../kernels/layer.cu");
pub const GREEDY_CU: &str = include_str!("../kernels/greedy.cu");
pub const SETUP_CU: &str = include_str!("../kernels/setup.cu");
pub const PRE_CU: &str = include_str!("../kernels/pre.cu");
pub const STATE_CU: &str = include_str!("../kernels/state.cu");
/// FP8 calibration's readings.
pub const CALIBRATE_CU: &str = include_str!("../kernels/calibrate.cu");

/// What the check binary's commands take (tools/cuda).
pub struct Args {
    pub cmd: String,
    /// The trial's parameter directories (tools/cuda/layer_weights.py), or
    /// a package and lookahead whose runtime file holds them.
    pub params: ParamsFrom,
    /// The references: one layer's, or a directory of `<L>/refs`.
    pub refs: PathBuf,
    /// The layer, for `layer-*` from a package.
    pub layer: Option<usize>,
    /// layer.cu, greedy.cu and setup.cu in place of the crate's, for mutants.
    pub kernel: Option<PathBuf>,
    /// layer16-stages' traced build: tools/cuda/core_trace.py's copy of the kernel source.
    pub trace_kernel: Option<PathBuf>,
    pub greedy_kernel: Option<PathBuf>,
    pub setup: Option<PathBuf>,
    pub greedy_refs: Option<PathBuf>,
    pub greedy_params: Option<PathBuf>,
    pub out: Option<PathBuf>,
    pub iters: usize,
    pub flush: bool,
}

pub enum ParamsFrom {
    Trial(PathBuf),
    Package { dir: PathBuf, right: usize },
}

impl Args {
    /// The lookahead the parameters are for: the package's at `--right`, or
    /// the trial's 160 ms.
    pub fn shape(&self) -> Shape {
        match self.params {
            ParamsFrom::Package { right, .. } => Shape::of_right(right, ENGLISH_CACHE),
            ParamsFrom::Trial(_) => Shape::of_right(1, ENGLISH_CACHE),
        }
    }
}

/// A kernel module: `path`'s CUDA C++ if given, else `src`, after
/// `header`, as a cubin for the card from the cubin cache
/// (`VOXASR_CUBIN_CACHE`, or a directory under the system's temporary one),
/// the CUDA headers from `VOXASR_CUDA_INCLUDE` or `$CUDA_HOME/include`.
pub fn module(
    ctx: &Arc<CudaContext>,
    name: &str,
    header: &str,
    src: &str,
    path: Option<&Path>,
) -> Res<Arc<CudaModule>> {
    let (src, name) = match path {
        Some(p) => (
            format!("{header}{}", std::fs::read_to_string(p)?),
            p.file_name()
                .map_or(name.into(), |n| n.to_string_lossy().into_owned()),
        ),
        None => (format!("{header}{src}"), name.to_owned()),
    };
    let include = match std::env::var_os("VOXASR_CUDA_INCLUDE") {
        Some(dir) => PathBuf::from(dir),
        None => PathBuf::from(std::env::var("CUDA_HOME")?).join("include"),
    };
    let cache = std::env::var_os("VOXASR_CUBIN_CACHE")
        .map_or(std::env::temp_dir().join("voxasr-cubins"), PathBuf::from);
    module_in(ctx, &name, &src, &include, &cache)
}

/// `src` as a module, compiled by NVRTC with the CUDA headers in `include`
/// or taken from the cubin cache in `cache`.
pub fn module_in(
    ctx: &Arc<CudaContext>,
    name: &str,
    src: &str,
    include: &Path,
    cache: &Path,
) -> Res<Arc<CudaModule>> {
    let arch = nvrtc::arch(ctx.compute_capability()?);
    let cubin = nvrtc::Cache::new(cache).cubin(
        &nvrtc::Nvrtc {
            include: include.to_owned(),
        },
        src,
        name,
        &arch,
    )?;
    Ok(ctx.load_module(Ptx::from_binary(cubin))?)
}

pub fn ptr<T>(s: &CudaSlice<T>, stream: &CudaStream) -> u64 {
    s.device_ptr(stream).0
}

pub fn grid(x: usize, y: usize, threads: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (x as u32, y as u32, 1),
        block_dim: (threads as u32, 1, 1),
        shared_mem_bytes: 0,
    }
}

pub fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

/// The CUDA libraries this process loaded, for a run's log.
pub fn loaded_libraries() -> String {
    std::fs::read_to_string("/proc/self/maps")
        .unwrap_or_default()
        .lines()
        .filter_map(|l| l.split_whitespace().nth(5))
        .filter(|p| {
            ["libcuda.so", "libnvrtc.so", "libcublasLt.so"]
                .iter()
                .any(|n| p.contains(n))
        })
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect::<Vec<_>>()
        .join(" ")
}

/// An IEEE half's value.
pub fn half_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = i32::from((bits >> 10) & 0x1f);
    let man = f32::from(bits & 0x3ff);
    sign * match exp {
        0 => man * 2f32.powi(-24),
        31 if man == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        _ => (1.0 + man / 1024.0) * 2f32.powi(exp - 15),
    }
}

/// An f32 as IEEE half bits, rounded to nearest even, as `__float2half_rn`.
pub fn f32_to_half(v: f32) -> u16 {
    let x = v.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xff) as i32;
    let man = x & 0x7f_ffff;
    if exp == 0xff {
        return sign | if man != 0 { 0x7e00 } else { 0x7c00 };
    }
    let e = exp - 112;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    let round = |kept: u32, rem: u32, mid: u32| {
        kept + u32::from(rem > mid || (rem == mid && kept & 1 == 1))
    };
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        return sign | round(m >> shift, m & ((1 << shift) - 1), 1 << (shift - 1)) as u16;
    }
    sign | round(((e as u32) << 10) | (man >> 13), man & 0x1fff, 0x1000) as u16
}

/// NVRTC's version, for a run's log.
pub fn nvrtc_version() -> Res<(i32, i32)> {
    use nvrtc::Compiler;
    Ok(nvrtc::Nvrtc {
        include: PathBuf::new(),
    }
    .version()?)
}

/// A built package's metadata and runtime file, for the checks: they read a
/// package sealed on the GPU machine, and skip the hashing of all its files that
/// `voxasr_model::Package::open` does.
pub struct Opened {
    pub meta: voxasr_model::Meta,
    pub runtime: voxasr_model::runtime::Runtime,
}

impl Opened {
    /// The package's FP8 runtime file.
    pub fn open(dir: &Path) -> Res<Self> {
        Self::open_at(dir, voxasr_model::Precision::Fp8)
    }

    /// The package's runtime file at `precision`.
    pub fn open_at(dir: &Path, precision: voxasr_model::Precision) -> Res<Self> {
        let meta: voxasr_model::Meta =
            serde_json::from_slice(&std::fs::read(dir.join(voxasr_model::META))?)?;
        let file = meta
            .runtime
            .get(&precision)
            .cloned()
            .ok_or_else(|| format!("the package has no {precision} runtime file"))?;
        let runtime = voxasr_model::runtime::Runtime::open(dir.join(file))?;
        Ok(Self { meta, runtime })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every half rounds back to itself, and between each two neighbours of
    /// a sign the midpoint goes to the even one and the f32s beside it to
    /// the nearer, past the largest to infinity.
    #[test]
    fn f32_to_half_rounds_to_nearest_even_at_every_half() {
        for h in 0..=u16::MAX {
            let v = half_to_f32(h);
            if v.is_nan() {
                assert_eq!(f32_to_half(v) & 0x7c00, 0x7c00, "{h:#06x}");
                continue;
            }
            assert_eq!(f32_to_half(v), h, "{h:#06x} round trip");
            // The largest's neighbour is infinity, its overflow asserted below.
            if h & 0x7fff >= 0x7bff {
                continue;
            }
            let up = h + 1;
            let (a, b) = (f64::from(v), f64::from(half_to_f32(up)));
            let mid = ((a + b) / 2.0) as f32;
            assert_eq!(
                f64::from(mid),
                (a + b) / 2.0,
                "{h:#06x}: the midpoint is an f32"
            );
            let even = if h & 1 == 0 { h } else { up };
            assert_eq!(f32_to_half(mid), even, "{h:#06x}: the midpoint {mid:e}");
            let toward = |x: f32, to: f32| {
                let bits = x.to_bits();
                f32::from_bits(if (to > x) == (x > 0.0 || (x == 0.0 && to > 0.0)) {
                    bits + 1
                } else {
                    bits - 1
                })
            };
            assert_eq!(
                f32_to_half(toward(mid, v)),
                h,
                "{h:#06x}: below the midpoint"
            );
            assert_eq!(
                f32_to_half(toward(mid, half_to_f32(up))),
                up,
                "{h:#06x}: above the midpoint"
            );
        }
        assert_eq!(f32_to_half(65520.0), 0x7c00);
        assert_eq!(f32_to_half(65519.996), 0x7bff);
        assert_eq!(f32_to_half(2.0f32.powi(-25)), 0);
        assert_eq!(f32_to_half(-(2.0f32.powi(-25))), 0x8000);
        assert_eq!(f32_to_half(2.0f32.powi(-25) * 1.000_001), 1);
    }
}

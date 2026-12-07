//! Turn models for the engine: the scorer and the voice detector its pause
//! counts on, on VoxASR's own kernels (`cuda`). Their ONNX Runtime versions,
//! for tests and beside the fake backend, are behind the `ort` feature.

#[cfg(feature = "ort")]
use std::path::Path;

#[cfg(feature = "ort")]
use ort::session::Session;
#[cfg(feature = "ort")]
use ort::session::builder::GraphOptimizationLevel;

pub mod cuda;
#[doc(hidden)]
pub mod eot_bench;
pub mod features;
#[cfg(feature = "ort")]
pub mod silero;
pub mod smart_turn;

#[cfg(feature = "ort")]
pub use silero::Silero;
#[cfg(feature = "ort")]
pub use smart_turn::SmartTurn;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[cfg(feature = "ort")]
    #[error("ONNX Runtime: {0}")]
    Ort(String),
    #[error("{0}: {1}")]
    Model(String, String),
    #[error("CUDA: {0}")]
    Cuda(String),
}

/// Where a model runs on ONNX Runtime.
#[cfg(feature = "ort")]
#[derive(Debug, Clone, Copy)]
pub enum Device {
    Cpu {
        threads: usize,
    },
    /// ONNX Runtime's CUDA provider on this card. With no stream given, the provider runs on
    /// non-blocking streams it creates (onnxruntime 1.31 `cuda_stream_handle.cc`), apart from the
    /// backend's.
    Cuda {
        device_id: i32,
    },
}

/// ONNX Runtime from its library at `dylib`, before any model opens.
#[cfg(feature = "ort")]
pub fn init(dylib: &Path) -> Result<(), Error> {
    ort::init_from(dylib)
        .map_err(ort)?
        .with_name("voxasr")
        .commit();
    Ok(())
}

/// The model at `path` on `device`; ONNX Runtime must be initialised.
#[cfg(feature = "ort")]
fn session(path: &Path, device: Device) -> Result<Session, Error> {
    let mut b = Session::builder()
        .map_err(ort)?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(ort)?;
    match device {
        Device::Cpu { threads } => {
            b = b.with_intra_threads(threads).map_err(ort)?;
        }
        Device::Cuda { device_id } => {
            // fp32, as the CPU provider and the offline models run it: with TF32 a Smart
            // Turn window's probability moved 1.3e-4 between a batch and a run alone (RTX
            // PRO 6000, onnxruntime 1.31.1), past the 1e-4 the offline model's is held to.
            let cuda = ort::ep::CUDA::default()
                .with_device_id(device_id)
                .with_tf32(false)
                .build()
                .error_on_failure();
            b = b.with_execution_providers([cuda]).map_err(ort)?;
        }
    }
    b.commit_from_file(path)
        .map_err(|e| Error::Model(path.display().to_string(), e.to_string()))
}

#[cfg(feature = "ort")]
fn ort<E: std::fmt::Display>(e: E) -> Error {
    Error::Ort(e.to_string())
}

//! The turn models on VoxASR's own kernels, on the backend's card and CUDA
//! context, each on its own CUDA stream.

use std::path::PathBuf;

pub mod silero;
pub mod smart_turn;

pub use silero::Silero;
pub use smart_turn::SmartTurn;

/// Where the turn models' kernels are compiled from and kept: the CUDA headers
/// NVRTC compiles them with, and the cubin cache.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Kernels {
    pub include: PathBuf,
    pub cache: PathBuf,
}

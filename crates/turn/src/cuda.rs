//! The turn models on VoxASR's own kernels, on the backend's card and CUDA
//! context, each on its own CUDA stream.

pub mod silero;
pub mod smart_turn;

pub use silero::Silero;
pub use smart_turn::SmartTurn;

//! NVIDIA Riva's gRPC speech recognition, as Riva and Speech
//! NIM serve it: a request's config read into what the server runs, and a
//! stream's session from its first audio to its end.

pub mod params;
pub mod session;

pub use params::{Invalid, LANGUAGE, Languages, Params, UNSET_STOP_MS};
pub use session::{Action, Ending, NOT_FIRST, Session, Setup, recognized};

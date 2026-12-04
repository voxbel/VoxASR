//! What a session answers each input with: one type for every
//! protocol, over the protocol's message, its close and what it alone asks.

use voxasr_engine::engine::Input;

/// What the server does for a session, in order.
#[derive(Debug, Clone, PartialEq)]
pub enum Action<M, C, X = Never> {
    /// A message to the client.
    Send(M),
    /// Input for the session's engine stream.
    Engine(Input),
    /// End the session with this close; nothing follows.
    Close(C),
    /// What one protocol alone asks.
    Extra(X),
}

/// A WebSocket close frame's code and reason.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WsClose {
    pub code: u16,
    pub reason: &'static str,
}

/// A protocol's `Extra` when it has none.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Never {}

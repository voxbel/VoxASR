//! Riva's speech recognition API (nvidia-riva/common's riva_asr.proto): its
//! messages, client and server, which build.rs generates from the vendored
//! protos in proto/riva/proto.
#![allow(clippy::all, clippy::pedantic)]

tonic::include_proto!("nvidia.riva");

pub mod asr {
    tonic::include_proto!("nvidia.riva.asr");
}

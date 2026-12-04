// Riva's gRPC client and server from the vendored protos (proto/riva/proto/README.md). protox
// compiles them in Rust, so the build needs no protoc.
fn main() {
    let files = protox::compile(["riva/proto/riva_asr.proto"], ["proto"]).expect("Riva's protos");
    tonic_prost_build::configure()
        .compile_fds(files)
        .expect("Riva's gRPC code");
    println!("cargo:rerun-if-changed=proto");
}

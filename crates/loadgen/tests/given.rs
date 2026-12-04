//! The samples the load generator counts at each finish are the server
//! session's: its padding arithmetic starts from them (`Paddings`).

use std::sync::Arc;

use voxasr_audio::Encoding;
use voxasr_engine::engine::Input;
use voxasr_engine::framing::Framing;
use voxasr_engine::text::Text;
use voxasr_loadgen::Given;
use voxasr_protocol::deepgram::{Action, Model, ModelInfo, Params, Session, Setup, Timeline};

fn session(query: &str) -> Session {
    let setup = Setup {
        model: Model {
            uuid: "u".into(),
            info: ModelInfo {
                name: "voxasr-160".into(),
                version: "1".into(),
                arch: "voxasr".into(),
            },
        },
        text: Arc::new(Text::new(vec!["\u{2581}a".into()], &[]).unwrap()),
        timeline: Timeline::new(Framing::new(25, 25, 16, 2).unwrap(), 160),
        segment_s: 10.0,
    };
    Session::new(
        Arc::new(setup),
        Params::parse(query).unwrap(),
        "r".into(),
        "c".into(),
    )
}

fn given(actions: &[Action]) -> usize {
    actions
        .iter()
        .map(|a| match a {
            Action::Engine(Input::Audio(x) | Input::Finish { tail: x }) => x.len(),
            _ => 0,
        })
        .sum()
}

#[test]
fn the_samples_given_at_each_finish_are_the_deepgram_sessions() {
    for (encoding, rate, query, chunk) in [
        (
            Encoding::Mulaw,
            8_000,
            "encoding=mulaw&sample_rate=8000",
            160,
        ),
        (
            Encoding::Linear16,
            16_000,
            "encoding=linear16&sample_rate=16000",
            640,
        ),
    ] {
        let mut ours = Given::new(encoding, rate);
        let mut s = session(query);
        let mut theirs = 0;
        // Chunks of 20 ms, a finish after the 3rd, 4th (none between), 9th
        // and 10th, as a load's Finalize falls between chunks.
        for k in 0..12u8 {
            let bytes = vec![0x40 + k; chunk];
            ours.push(&bytes);
            theirs += given(&s.audio(&bytes));
            if [2, 3, 8, 9].contains(&k) {
                theirs += given(&s.text(r#"{"type":"Finalize"}"#));
                assert_eq!(ours.finish(), theirs, "{query}, after chunk {k}");
                if k == 3 {
                    theirs += given(&s.text(r#"{"type":"Finalize"}"#));
                    assert_eq!(ours.finish(), theirs, "{query}, a second finish at once");
                }
            }
        }
    }
}

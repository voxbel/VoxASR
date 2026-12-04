use super::*;

const ENGLISH: [u32; 4] = [80, 160, 560, 1120];

#[test]
fn intent_transcription_is_required_and_model_is_tolerated() {
    let c = Connect::parse("intent=transcription&model=gpt-4o-mini-transcribe").unwrap();
    assert_eq!(c.model.as_deref(), Some("gpt-4o-mini-transcribe"));
    assert_eq!(c.lookahead_ms(&ENGLISH), Ok(None));
    for q in ["", "model=gpt-realtime", "intent=conversation"] {
        let e = Connect::parse(q).unwrap_err();
        assert!(e.0.contains("intent=transcription"), "{q}: {e}");
    }
}

#[test]
fn the_lookahead_comes_from_a_voxasr_model_or_lookahead_ms() {
    let c = |q: &str| {
        Connect::parse(&format!("intent=transcription&{q}"))
            .unwrap()
            .lookahead_ms(&ENGLISH)
    };
    assert_eq!(c("model=voxasr-560"), Ok(Some(560)));
    assert_eq!(c("lookahead_ms=1120"), Ok(Some(1120)));
    assert_eq!(c("model=voxasr-80&lookahead_ms=80"), Ok(Some(80)));
    assert_eq!(
        c("model=voxasr-999"),
        Ok(None),
        "any other model gets the default"
    );
    assert!(
        c("model=voxasr-80&lookahead_ms=160").is_err(),
        "disagreeing"
    );
    assert!(c("lookahead_ms=100").is_err());
}

/// The server's set, not a fixed four.
#[test]
fn the_lookahead_is_one_of_the_servers_set() {
    let set = [80, 320, 560];
    let c = |q: &str| {
        Connect::parse(&format!("intent=transcription&{q}"))
            .unwrap()
            .lookahead_ms(&set)
    };
    assert_eq!(c("lookahead_ms=320"), Ok(Some(320)));
    assert_eq!(c("model=voxasr-320"), Ok(Some(320)));
    assert_eq!(c("model=voxasr-160"), Ok(None));
    assert_eq!(
        c("lookahead_ms=160"),
        Err(ParamError(
            "lookahead_ms 160 is not one of 80, 320 or 560".into()
        ))
    );
}

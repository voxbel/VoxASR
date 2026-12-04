use super::*;

/// The English release's lookaheads, and a set holding 320 ms as 3.5's does.
const ENGLISH: [u32; 4] = [80, 160, 560, 1120];
const OTHER: [u32; 3] = [80, 320, 560];

#[test]
fn a_voxasr_model_names_a_lookahead_of_the_servers_set_and_no_other() {
    assert_eq!(named_lookahead("voxasr-320", &OTHER), Some(320));
    assert_eq!(named_lookahead("voxasr-320", &ENGLISH), None);
    assert_eq!(named_lookahead("voxasr-160", &OTHER), None);
    assert_eq!(named_lookahead("voxasr-160", &ENGLISH), Some(160));
    for model in ["voxasr", "voxasr-", "VOXASR-80", "voxasr-80ms", "nova-3"] {
        assert_eq!(named_lookahead(model, &ENGLISH), None, "{model}");
    }
}

#[test]
fn lookahead_ms_outside_the_servers_set_is_refused_naming_the_set() {
    assert_eq!(lookahead(None, Some(320), &OTHER), Ok(Some(320)));
    assert_eq!(
        lookahead(None, Some(320), &ENGLISH),
        Err("lookahead_ms 320 is not one of 80, 160, 560 or 1120".into())
    );
    assert_eq!(
        lookahead(None, Some(160), &OTHER),
        Err("lookahead_ms 160 is not one of 80, 320 or 560".into())
    );
    assert_eq!(lookahead(None, Some(160), &[160]), Ok(Some(160)));
    assert_eq!(
        lookahead_ms_value("abc"),
        Err("lookahead_ms \"abc\" is not a number of ms".into())
    );
    assert_eq!(lookahead_ms_value("100"), Ok(100));
}

/// The rule against the release's set: an in-set model is taken, one
/// outside it ignored, and an in-set model that disagrees with lookahead_ms
/// refused.
#[test]
fn a_model_and_lookahead_ms_are_read_against_the_set() {
    let at = |model: &str, asked| lookahead(voxasr_ms(model), asked, &OTHER);
    assert_eq!(at("voxasr-160", Some(560)), Ok(Some(560)));
    assert_eq!(at("voxasr-160", None), Ok(None));
    assert_eq!(
        at("voxasr-320", Some(560)),
        Err("model voxasr-320 and lookahead_ms 560 ask for different lookaheads".into())
    );
    assert_eq!(at("voxasr-320", Some(320)), Ok(Some(320)));
    assert_eq!(at("voxasr-320", None), Ok(Some(320)));
    assert_eq!(at("nova-3", None), Ok(None));
    for model in ["voxasr-0320", "voxasr-320ms", "voxasr-", "VOXASR-320"] {
        assert_eq!(voxasr_ms(model), None, "{model}");
    }
}

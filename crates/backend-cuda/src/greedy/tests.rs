use super::*;

/// greedy.cu's vocabulary is the release's, written in its header: 3.5's
/// 13,088.
#[test]
fn the_greedy_header_writes_the_releases_vocabulary_then_restarts_the_line_count() {
    assert_eq!(header(13_088), "#define VOCAB 13088\n#line 1\n");
    assert_eq!(header(1025), "#define VOCAB 1025\n#line 1\n");
}

/// The shared buffers hold each search's logits: a row a token.
#[test]
fn the_buffers_hold_a_logit_for_each_token_of_each_row() {
    assert_eq!(
        GreedyBufs::sizes(3, 2, 10, 13_088, 0),
        [3, 6, 60, 39_264, 0]
    );
}

/// The projector's hidden layer: a row a frame, as wide as the projector.
#[test]
fn the_buffers_hold_the_projectors_hidden_layer_for_each_frame_of_each_row() {
    assert_eq!(GreedyBufs::sizes(3, 2, 10, 13_088, 2048)[4], 3 * 2 * 2048);
}

use super::*;
use crate::ENGLISH_CACHE;

/// The package's lookaheads by right context: 80, 160, 560 and 1,120 ms.
const LOOKAHEADS: [usize; 4] = [0, 1, 6, 13];

#[test]
fn a_step_is_the_right_context_and_one_frame_beside_the_70_cached() {
    // (right, T, FRAMES, the position encoding's 2 FRAMES - 1 rows padded to
    // 16, the rows the core reads a head, the convolution ring).
    for (right, want) in LOOKAHEADS.into_iter().zip([
        (1, 71, 144, 71, 9),
        (2, 72, 144, 73, 10),
        (7, 77, 160, 83, 15),
        (14, 84, 176, 97, 22),
    ]) {
        let s = Shape::of_right(right, ENGLISH_CACHE);
        assert_eq!(
            (
                s.t,
                s.frames(),
                s.pos_rows(),
                s.pos_table_rows(),
                s.conv_slots()
            ),
            want,
            "R={right}"
        );
        assert!(s.pos_rows() >= 2 * s.frames() - 1 && s.pos_rows().is_multiple_of(16));
    }
}

#[test]
fn the_core_reads_the_position_rows_from_the_newest_query_against_the_oldest_slot_to_the_oldest_query_against_the_newest()
 {
    for right in LOOKAHEADS {
        let s = Shape::of_right(right, ENGLISH_CACHE);
        // Query frame t sits at position CACHED + t, slot p at position p:
        // their distance's row in the 2 FRAMES - 1 rows that run from
        // FRAMES - 1 down to -(FRAMES - 1) is FRAMES - 1 - (CACHED + t - p).
        let row = |t: usize, p: usize| s.frames() - 1 + p - (s.cached + t);
        let rows: Vec<usize> = (0..s.t)
            .flat_map(|t| (0..s.frames()).map(move |p| row(t, p)))
            .collect();
        assert_eq!(rows.iter().min(), Some(&0), "R={right}");
        assert_eq!(
            rows.iter().max(),
            Some(&(s.pos_table_rows() - 1)),
            "R={right}"
        );
        assert!(s.pos_table_rows() < 2 * s.frames());
    }
}

/// A release's cache, not the English one's, sizes the step and its header:
/// 3.5's 56 frames at 1,120 ms.
#[test]
fn a_step_and_its_header_are_of_the_releases_cache() {
    let s = Shape::of_right(13, 56);
    assert_eq!((s.t, s.cached, s.frames()), (14, 56, 70));
    assert_eq!(s.pos_rows(), 144);
    assert_eq!(
        s.header(),
        "#define FRAMES 70\n#define CACHED 56\n#define T 14\n#define CONV_SLOTS 22\n#line 1\n"
    );
}

#[test]
fn the_kernels_header_defines_each_constant_once_then_restarts_the_line_count() {
    for right in LOOKAHEADS {
        let s = Shape::of_right(right, ENGLISH_CACHE);
        let h = s.header();
        for (name, v) in [
            ("FRAMES", s.frames()),
            ("CACHED", s.cached),
            ("T", s.t),
            ("CONV_SLOTS", s.conv_slots()),
        ] {
            let lines: Vec<&str> = h
                .lines()
                .filter(|l| l.starts_with(&format!("#define {name} ")))
                .collect();
            assert_eq!(lines, [format!("#define {name} {v}")], "R={right}: {h}");
        }
        assert_eq!(h.lines().last(), Some("#line 1"), "{h}");
        let src = s.source("extern \"C\" __global__ void k() {}\n");
        assert!(
            src.starts_with(&h) && src.ends_with("void k() {}\n"),
            "{src}"
        );
    }
}

/// Whether `line` defines the macro `name`: `#`, any blanks, `define`,
/// blanks, then the name as a whole word, as the preprocessor reads it.
fn defines(line: &str, name: &str) -> bool {
    let word = |c: char| c.is_ascii_alphanumeric() || c == '_';
    line.trim_start()
        .strip_prefix('#')
        .and_then(|r| r.trim_start().strip_prefix("define"))
        .filter(|r| r.starts_with(char::is_whitespace))
        .and_then(|r| r.trim_start().strip_prefix(name))
        .is_some_and(|after| !after.starts_with(word))
}

#[test]
fn the_guard_reads_a_define_however_it_is_spaced() {
    for (line, name) in [
        ("#define FRAMES 72", "FRAMES"),
        ("# define FRAMES 72", "FRAMES"),
        ("#  define CONV_SLOTS 10", "CONV_SLOTS"),
        ("#define\tT 2", "T"),
        ("  #\tdefine CACHED 70", "CACHED"),
        ("#define T(x) x", "T"),
    ] {
        assert!(defines(line, name), "{line:?} defines {name}");
    }
    for (line, name) in [
        ("#define FRAMES_A 72", "FRAMES"),
        ("#define TT 2", "T"),
        ("#defineT 2", "T"),
        ("// #define FRAMES 72", "FRAMES"),
        ("#ifndef FRAMES", "FRAMES"),
        ("#undef T", "T"),
        ("const int T = 2;", "T"),
    ] {
        assert!(!defines(line, name), "{line:?} does not define {name}");
    }
}

/// No kernel source carries a lookahead or vocabulary constant of its own:
/// layer.cu, state.cu and greedy.cu take them from the header the backend
/// puts in front of them, so one compiled without it does not build, and a
/// 160 ms constant cannot come back unseen. Every .cu file under kernels/ is read, not a list of them.
#[test]
fn guard_no_kernel_source_defines_a_lookahead_constant() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels");
    let mut read = Vec::new();
    for entry in std::fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|e| e != "cu") {
            continue;
        }
        let src = std::fs::read_to_string(&path).unwrap();
        for c in ["FRAMES", "CACHED", "T", "CONV_SLOTS", "VOCAB"] {
            let defined = src.lines().any(|l| defines(l, c));
            assert!(!defined, "{} defines {c}", path.display());
        }
        read.push(path.file_name().unwrap().to_string_lossy().into_owned());
    }
    read.sort();
    // The sources the crate builds in, so a moved directory cannot pass empty.
    for name in [
        "calibrate.cu",
        "greedy.cu",
        "isolator.cu",
        "layer.cu",
        "pre.cu",
        "setup.cu",
        "state.cu",
    ] {
        assert!(
            read.iter().any(|r| r == name),
            "{name} not under {}",
            dir.display()
        );
    }
    let built = [
        crate::CALIBRATE_CU,
        crate::GREEDY_CU,
        crate::ISOLATOR_CU,
        crate::LAYER_CU,
        crate::PRE_CU,
        crate::SETUP_CU,
        crate::STATE_CU,
    ];
    assert_eq!(read.len(), built.len(), "kernels/ holds {read:?}");
}

/// The FP8 core's quantisers, as the runtime file names a layer's roles.
const CORE_ROLES: [&str; 7] = ["q_u", "q_v", "k", "v", "p", "ac", "prob"];

#[test]
fn the_core_is_fp8_where_every_layer_quantises_it_and_fp16_where_none_does() {
    assert_eq!(Core::of(24, |_, _| true), Ok(Core::Fp8));
    assert_eq!(Core::of(24, |_, _| false), Ok(Core::Fp16));
    // The runtime file's other roles say nothing of the core.
    assert_eq!(
        Core::of(24, |_, role| !CORE_ROLES.contains(&role)),
        Ok(Core::Fp16)
    );
    for (layer, role) in [(0, "q_u"), (3, "k"), (23, "prob")] {
        let e = Core::of(24, |l, r| !(l == layer && r == role)).unwrap_err();
        assert!(
            e.contains(&format!("layer {layer}")) && e.contains(role),
            "{e}"
        );
    }
    let e = Core::of(24, |l, _| l < 12).unwrap_err();
    assert!(e.contains("layer 12"), "{e}");
}

#[test]
fn an_fp16_cores_rings_hold_two_bytes_an_element_and_an_fp8_cores_one() {
    assert_eq!((Core::Fp8.kv_bytes(), Core::Fp16.kv_bytes()), (1, 2));
    assert_eq!(Shape::of_right(1, ENGLISH_CACHE).core, Core::Fp8);
    let s = Shape::of_right(0, ENGLISH_CACHE).with_core(Core::Fp16);
    assert_eq!((s.t, s.frames(), s.core), (1, 71, Core::Fp16));
}

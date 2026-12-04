//! NVIDIA's release against the package built from it. The descriptions and
//! tokens are held bit for bit. The filterbank, position table and initial
//! state are held to the package within bounds: its copies come from
//! torch's and numpy's CPU kernels, which differ by machine. Environment,
//! besides the gpu binary's:
//! `VOXASR_RELEASE`, the release at the package's revision as
//! tools/cuda/release.py or the server fetches it. The tests here but the
//! last need no card; it, and the parity comparisons with
//! `VOXASR_FROM_RELEASE` set, take the release's runtime files from
//! `VOXASR_RUNTIME_CACHE`, converting them there where they are not.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use voxasr_backend_cuda::Shape;
use voxasr_backend_cuda::backend::BUILT_FOR;
use voxasr_model::release::weights::{self, ActivationScales};
use voxasr_model::release::{self, Release, WEIGHTS};
use voxasr_model::runtime::Dtype;
use voxasr_model::{Package, Precision};

fn need(name: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| panic!("{name} is not set; see the module docs"))
}

/// `x` as runtime.py's `half` gives it: to nearest even, but a nonzero
/// value below fp16's smallest subnormal is the smallest subnormal of its
/// sign.
fn half(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let man = b & 0x007f_ffff;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    assert!((b >> 23) & 0xff != 0xff && exp < 0x1f, "{x} is past fp16");
    let round = |kept: u32, dropped: u32, half_way: u32| match dropped > half_way
        || (dropped == half_way && kept & 1 == 1)
    {
        true => kept + 1,
        false => kept,
    };
    let h = if exp <= 0 {
        let shift = (14 - exp) as u32;
        if shift > 24 || (b & 0x7fff_ffff) == 0 {
            0
        } else {
            let m = man | 0x0080_0000;
            round(m >> shift, m & ((1 << shift) - 1), 1 << (shift - 1)) as u16
        }
    } else {
        round(((exp as u32) << 10) | (man >> 13), man & 0x1fff, 0x1000) as u16
    };
    match h == 0 && x != 0.0 {
        true => sign | 1,
        false => sign | h,
    }
}

/// A float's place among floats of its width, for distances in ULPs.
fn ordered(bits: u32, width: u32) -> i64 {
    let sign = 1u32 << (width - 1);
    match bits & sign {
        0 => bits as i64,
        _ => -((bits & !sign) as i64),
    }
}

/// How `got` stands to `want`, as (bits, value) pairs of floats `width`
/// wide.
struct Distance {
    differ: usize,
    of: usize,
    ulps: i64,
    relative: f64,
}

impl Distance {
    fn of(got: &[(u32, f64)], want: &[(u32, f64)], width: u32) -> Self {
        assert_eq!(got.len(), want.len(), "lengths");
        let mut d = Self {
            differ: 0,
            of: got.len(),
            ulps: 0,
            relative: 0.0,
        };
        for (&(gb, gv), &(wb, wv)) in got.iter().zip(want) {
            if gb != wb {
                d.differ += 1;
                d.ulps = d.ulps.max((ordered(gb, width) - ordered(wb, width)).abs());
                d.relative = d.relative.max(match wv {
                    0.0 => f64::INFINITY,
                    _ => ((gv - wv) / wv).abs(),
                });
            }
        }
        d
    }

    fn line(&self, what: &str) -> String {
        format!(
            "{what}: {} of {} differ, at most {} ULP, relative {:.3e}",
            self.differ, self.of, self.ulps, self.relative
        )
    }
}

fn f32s(v: &[f32]) -> Vec<(u32, f64)> {
    v.iter().map(|&x| (x.to_bits(), x as f64)).collect()
}

fn f16s(v: &[u16]) -> Vec<(u32, f64)> {
    v.iter()
        .map(|&h| {
            let (s, e, m) = (
                (h >> 15) as i32,
                ((h >> 10) & 0x1f) as i32,
                (h & 0x3ff) as f64,
            );
            let mag = match e {
                0 => m * 2f64.powi(-24),
                _ => (1.0 + m / 1024.0) * 2f64.powi(e - 15),
            };
            (h as u32, if s == 1 { -mag } else { mag })
        })
        .collect()
}

/// The prediction network on the blank from a zero state, as the release
/// gives it, in float64 from end to end: weights widened from float32,
/// PyTorch's gates (i, f, g, o), each value rounded once, at the end. g,
/// then h, then c.
fn init_state_f64(release: &Release, dir: &Path) -> Vec<f32> {
    let c = &release.config;
    let (hid, path) = (c.decoder_hidden_size, dir.join(WEIGHTS));
    let read = |name: &str, shape: &[usize]| -> Vec<f64> {
        release::read_tensor(&path, name, shape)
            .unwrap()
            .into_iter()
            .map(f64::from)
            .collect()
    };
    let embedding = read("decoder.embedding.weight", &[c.vocab_size, hid]);
    let mut x = embedding[c.blank_token_id * hid..(c.blank_token_id + 1) * hid].to_vec();
    let sigmoid = |v: f64| 1.0 / (1.0 + (-v).exp());
    let (mut hs, mut cs) = (Vec::new(), Vec::new());
    for l in 0..c.num_decoder_layers {
        let w = read(&format!("decoder.lstm.weight_ih_l{l}"), &[4 * hid, x.len()]);
        let b_ih = read(&format!("decoder.lstm.bias_ih_l{l}"), &[4 * hid]);
        let b_hh = read(&format!("decoder.lstm.bias_hh_l{l}"), &[4 * hid]);
        let gate = |j: usize| -> f64 {
            w[j * x.len()..(j + 1) * x.len()]
                .iter()
                .zip(&x)
                .map(|(a, b)| a * b)
                .sum::<f64>()
                + b_ih[j]
                + b_hh[j]
        };
        let cl: Vec<f64> = (0..hid)
            .map(|k| sigmoid(gate(k)) * gate(2 * hid + k).tanh())
            .collect();
        let hl: Vec<f64> = (0..hid)
            .map(|k| sigmoid(gate(3 * hid + k)) * cl[k].tanh())
            .collect();
        hs.extend(&hl);
        cs.extend(cl);
        x = hl;
    }
    x.iter().chain(&hs).chain(&cs).map(|&v| v as f32).collect()
}

/// The initial state's distance in ULPs from its float64 net: the figure
/// measured on NVIDIA's release at ebe59e5, ours rounding to float32 where
/// torch does (init_state.bin's own is 1,905).
const INIT_STATE_F64_ULPS: i64 = 83;

/// The initial state against the package's, relative: what torch's float32
/// LSTM kernel moves it by passes, and a structural mistake does not.
const INIT_STATE_PACKAGE_RELATIVE: f64 = 1e-3;

#[test]
fn the_release_gives_the_model_and_position_table_its_package_holds() {
    let mut package = Package::open(need("VOXASR_PACKAGE")).unwrap();
    let dir = need("VOXASR_RELEASE");
    let release = Release::open(&dir, &BUILT_FOR).unwrap();
    let (got, want) = (&release.model, package.model());
    assert_eq!(got.features, want.features, "meta.json's features");
    assert_eq!(got.encoder, want.encoder, "meta.json's encoder");
    assert_eq!(got.decoder, want.decoder, "meta.json's decoder");
    assert_eq!(got.punctuation, want.punctuation, "meta.json's punctuation");
    assert_eq!(got.lookaheads, want.lookaheads, "meta.json's framings");
    assert_eq!(got.pieces, want.pieces, "tokens.txt");
    let mut past = Vec::new();
    let mut report = |line: String, ok: bool| {
        eprintln!("{line}");
        if !ok {
            past.push(line);
        }
    };

    // NeMo's filterbank differs between machines: the package's mel_fb.bin
    // and the engine's NeMo fixture, which ours equals bit for bit (CI),
    // differ in the same places, each by 1 ULP.
    let fb = Distance::of(&f32s(&got.filterbank), &f32s(&want.filterbank), 32);
    report(fb.line("mel_fb.bin, at most 1 ULP"), fb.ulps <= 1);

    let f64_state = init_state_f64(&release, Path::new(&dir));
    let ours = Distance::of(&f32s(&got.init_state), &f32s(&f64_state), 32);
    report(
        ours.line(&format!(
            "the initial state against its float64 net, at most {INIT_STATE_F64_ULPS} ULP"
        )),
        ours.ulps <= INIT_STATE_F64_ULPS,
    );
    let theirs = Distance::of(&f32s(&want.init_state), &f32s(&f64_state), 32);
    report(
        theirs.line("init_state.bin against the float64 net, for the record"),
        true,
    );
    let to_package = Distance::of(&f32s(&got.init_state), &f32s(&want.init_state), 32);
    report(
        to_package.line(&format!(
            "the initial state against init_state.bin, relative at most {INIT_STATE_PACKAGE_RELATIVE:e}"
        )),
        to_package.relative <= INIT_STATE_PACKAGE_RELATIVE,
    );

    // The rows the kernels read: every lookahead's 2 FRAMES - 1 around the
    // centre (backend::position_table).
    let e = &release.config.encoder_config;
    let reach = e
        .supported_num_lookahead_tokens
        .iter()
        .map(|&r| Shape::of_right(r, e.sliding_window - 1).frames() - 1)
        .max()
        .unwrap();
    let width = got.encoder.cache_last_channel[2];
    let rows = release.positions.len() / width;
    let (first, last) = ((rows - 1) / 2 - reach, (rows - 1) / 2 + reach);
    let mine: Vec<u16> = release.positions[first * width..(last + 1) * width]
        .iter()
        .map(|&x| half(x))
        .collect();
    let mut runtime_files = 0;
    for p in [Precision::Fp16, Precision::Fp8] {
        let Some(name) = package.runtime_file(p).map(str::to_owned) else {
            continue;
        };
        package.check([name.as_str()]).unwrap();
        let rt = package.runtime(p).unwrap().unwrap();
        let pe = rt.f16("pos_enc.pe").unwrap();
        assert_eq!(pe.shape, [rows, width], "{name}'s pos_enc.pe");
        let theirs = &pe.data[first * width..(last + 1) * width];
        let d = Distance::of(&f16s(&mine), &f16s(theirs), 16);
        report(
            d.line(&format!(
                "{name}'s pos_enc.pe, |position| <= {reach}, at most 1 fp16 ULP"
            )),
            d.ulps <= 1,
        );
        runtime_files += 1;
    }
    assert!(runtime_files > 0, "the package has no runtime file");
    assert!(past.is_empty(), "past their bounds: {past:#?}");
}

#[test]
fn half_rounds_as_runtime_pys_half() {
    for (x, h) in [
        (1.0f32, 0x3c00u16),
        (-2.0, 0xc000),
        (0.0, 0x0000),
        (-0.0, 0x8000),
        (65504.0, 0x7bff),
        (2f32.powi(-24), 0x0001),
        (2f32.powi(-26), 0x0001),
        (-(2f32.powi(-30)), 0x8001),
        (2f32.powi(-14), 0x0400),
        (1.0 + 2f32.powi(-11), 0x3c00),
        (1.0 + 3.0 * 2f32.powi(-11), 0x3c02),
        (1.0 + 2f32.powi(-11) + 2f32.powi(-20), 0x3c01),
        (3.0 * 2f32.powi(-25), 0x0002),
        (2f32.powi(-25), 0x0001),
    ] {
        assert_eq!(half(x), h, "{x:e}");
    }
}

/// A runtime file's activation scales: `r<R>.` and a role.
fn is_activation(name: &str) -> bool {
    name.strip_prefix('r')
        .and_then(|rest| rest.split_once('.'))
        .is_some_and(|(r, _)| !r.is_empty() && r.bytes().all(|b| b.is_ascii_digit()))
}

/// How two arrays of one dtype differ: the count of elements and the
/// largest distance in ULPs.
fn element_distance(dtype: Dtype, a: &[u8], b: &[u8]) -> (usize, i64) {
    let width = match dtype {
        Dtype::F8E4M3 => 1,
        Dtype::F16 => 2,
        Dtype::F32 => 4,
    };
    let bits = |c: &[u8]| c.iter().rev().fold(0u32, |v, &x| (v << 8) | x as u32);
    a.chunks_exact(width)
        .zip(b.chunks_exact(width))
        .filter(|(x, y)| x != y)
        .fold((0, 0), |(n, m), (x, y)| {
            let w = 8 * width as u32;
            (
                n + 1,
                m.max((ordered(bits(x), w) - ordered(bits(y), w)).abs()),
            )
        })
}

/// Every key of NVIDIA's config.json and processor_config.json, nested
/// ones included, is one the English architecture's fields classify, and
/// every field there is one of theirs.
#[test]
fn every_key_of_nvidias_config_files_is_classified() {
    let dir = need("VOXASR_RELEASE");
    let mut seen = BTreeSet::new();
    for file in [release::CONFIG, release::PROCESSOR] {
        let bytes = std::fs::read(Path::new(&dir).join(file)).unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        let mut stack = vec![(String::new(), v)];
        while let Some((prefix, v)) = stack.pop() {
            for (k, v) in v.as_object().unwrap() {
                let path = match prefix.as_str() {
                    "" => k.clone(),
                    _ => format!("{prefix}.{k}"),
                };
                let rule = release::rule(release::ENGLISH, file, &path);
                eprintln!("{file}: {path} {rule:?}");
                assert!(rule.is_some(), "{file}: {path} is not classified");
                if rule == Some(release::Rule::Object) {
                    stack.push((path.clone(), v.clone()));
                }
                seen.insert((file, path));
            }
        }
    }
    let fields: BTreeSet<_> = release::fields(release::ENGLISH)
        .into_iter()
        .map(|(f, p, _)| (f, p.to_owned()))
        .collect();
    assert_eq!(seen, fields, "every field is a key of NVIDIA's files");
}

/// Every array of the package's runtime files from the release's weights:
/// bit for bit in name, shape, dtype and
/// bytes, none left unbuilt. The FP8 activation scales come from the
/// package's runtime.fp8 file, through the path the table's take.
/// pos_enc.pe is the position table, held by the test above.
#[test]
fn the_release_builds_the_runtime_files_bit_for_bit() {
    let mut package = Package::open(need("VOXASR_PACKAGE")).unwrap();
    let dir = need("VOXASR_RELEASE");
    let release = Release::open(&dir, &BUILT_FOR).unwrap();
    let mut past = Vec::new();
    for p in [Precision::Fp16, Precision::Fp8] {
        let file = package
            .runtime_file(p)
            .expect("both runtime files")
            .to_owned();
        package.check([file.as_str()]).unwrap();
        let rt = package.runtime(p).unwrap().unwrap();
        let scales = (p == Precision::Fp8).then(|| {
            ActivationScales(
                rt.names()
                    .filter(|n| is_activation(n))
                    .map(|n| (n.to_owned(), rt.f16(n).unwrap().data[0]))
                    .collect::<BTreeMap<_, _>>(),
            )
        });
        let built = weights::arrays(Path::new(&dir), &release, p, scales.as_ref()).unwrap();
        let theirs: BTreeSet<&str> = rt.names().collect();
        let ours: BTreeSet<&str> = built.keys().map(String::as_str).collect();
        for n in theirs.difference(&ours) {
            past.push(format!("{file}: {n} is not built"));
        }
        for n in ours.difference(&theirs) {
            past.push(format!("{file}: {n} is built but not in the file"));
        }
        let mut equal = 0;
        for &n in theirs.intersection(&ours) {
            if n == "pos_enc.pe" {
                continue;
            }
            let (dtype, shape, bytes) = rt.array(n).unwrap();
            let a = &built[n];
            if (a.dtype, a.shape.as_slice()) != (dtype, shape) {
                past.push(format!(
                    "{file}: {n} is {:?} {:?}, the file's {dtype:?} {shape:?}",
                    a.dtype, a.shape
                ));
            } else if a.bytes != bytes {
                let (count, ulps) = element_distance(dtype, &a.bytes, bytes);
                past.push(format!(
                    "{file}: {n}: {count} elements differ, at most {ulps} ULP"
                ));
            } else {
                equal += 1;
            }
        }
        eprintln!(
            "{file}: {equal} of {} arrays bit for bit, pos_enc.pe apart",
            theirs.len()
        );
    }
    assert!(
        past.is_empty(),
        "{} differences: {:#?}",
        past.len(),
        &past[..past.len().min(40)]
    );
}

/// The release's model and its runtime file in `precision`, from
/// `VOXASR_RUNTIME_CACHE`: found there, or converted once; read once a
/// process.
pub(super) fn served(precision: Precision) -> (voxasr_model::Model, std::path::PathBuf) {
    type Served = BTreeMap<Precision, (voxasr_model::Model, std::path::PathBuf)>;
    static SERVED: std::sync::Mutex<Served> = std::sync::Mutex::new(BTreeMap::new());
    SERVED
        .lock()
        .unwrap()
        .entry(precision)
        .or_insert_with(|| read_served(precision))
        .clone()
}

fn read_served(precision: Precision) -> (voxasr_model::Model, std::path::PathBuf) {
    read_served_at(&need("VOXASR_RELEASE"), precision)
}

/// The release at `dir`'s model and its runtime file in `precision`, as
/// `served` gives them.
pub(super) fn read_served_at(
    dir: &str,
    precision: Precision,
) -> (voxasr_model::Model, std::path::PathBuf) {
    let release = Release::open(dir, &BUILT_FOR).unwrap();
    let hashes = release::cache::hash_folder(Path::new(dir)).unwrap();
    let scales = release::weights::known_scales(&hashes.0[WEIGHTS]);
    let (file, made) = release::cache::runtime_file(
        Path::new(&need("VOXASR_RUNTIME_CACHE")),
        Path::new(dir),
        &release,
        &hashes,
        precision,
        scales.as_ref(),
    )
    .unwrap();
    eprintln!("the release's runtime file, {made:?}: {}", file.display());
    (release.model, file)
}

/// The tokens a step on `model` with `file`'s parameters, each clip at `ms`
/// in fp16.
fn tokens(
    model: &voxasr_model::Model,
    file: &Path,
    ms: u32,
    clips: &[(String, Vec<f32>)],
) -> Vec<Vec<Vec<i32>>> {
    clips
        .iter()
        .map(|(_, audio)| {
            super::backend::compare_model(model, ms, Precision::Fp16, audio, || {
                voxasr_model::runtime::Runtime::open(file).unwrap()
            })
            .steps
            .into_iter()
            .map(|s| s.tokens)
            .collect()
        })
        .collect()
}

/// The cuda backend in fp16 on the parity clips at every lookahead, from
/// the release and from the package.
/// The release's fp16 arrays are the package's but the position table, and
/// its filterbank and initial state differ from the package's within the
/// bounds `the_release_gives_the_model_and_position_table_its_package_holds` holds them to, so a step whose tokens differ is reported with its frame and its
/// cause: the clip run from the package again, then with the three taken
/// from the package alone and then in pairs, the fewest that give the
/// package's tokens back named. A difference none of them explains, or a
/// package that differs from its own run, fails. Whether a difference
/// matters is the fp16 bar's to say, run from the release with
/// `VOXASR_FROM_RELEASE` set, and WER's.
#[test]
fn each_step_the_release_differs_from_the_package_traces_to_an_array_189_bounds() {
    let mut package = Package::open(need("VOXASR_PACKAGE")).unwrap();
    voxasr_backend_cuda::backend::check(&mut package, Precision::Fp16).unwrap();
    let theirs = package.model();
    let their_file = package
        .path(package.runtime_file(Precision::Fp16).unwrap())
        .unwrap();
    let (ours, our_file) = served(Precision::Fp16);
    let clips = super::backend::clips();
    let (mut differ, mut untraced) = (Vec::new(), Vec::new());
    for ms in super::runs_of(Precision::Fp16) {
        let want = tokens(&theirs, &their_file, ms, &clips);
        let got = tokens(&ours, &our_file, ms, &clips);
        for (i, (id, _)) in clips.iter().enumerate() {
            let Some(step) =
                (0..want[i].len().max(got[i].len())).find(|&s| want[i].get(s) != got[i].get(s))
            else {
                eprintln!(
                    "{ms} ms, {id}: {} steps, the package's tokens",
                    want[i].len()
                );
                continue;
            };
            // The package's own run again first: a difference it shows
            // against itself is the backend's, not the release's. Then each
            // of the three from the package, alone and then in pairs: the
            // fewest that give the package's tokens back are the cause.
            let one = |model: &voxasr_model::Model, file: &Path| {
                tokens(model, file, ms, &clips[i..=i]).remove(0)
            };
            let again = one(&theirs, &their_file) == want[i];
            let from_package = |take: [bool; 3]| {
                let mut m = ours.clone();
                if take[1] {
                    m.filterbank = theirs.filterbank.clone();
                }
                if take[2] {
                    m.init_state = theirs.init_state.clone();
                }
                let file = if take[0] { &their_file } else { &our_file };
                one(&m, file) == want[i]
            };
            let names = ["the position table", "the filterbank", "the initial state"];
            let mut causes: Vec<String> = Vec::new();
            for singles in [true, false] {
                for take in [
                    [true, false, false],
                    [false, true, false],
                    [false, false, true],
                ] {
                    let take = match singles {
                        true => take,
                        false => take.map(|x| !x),
                    };
                    if from_package(take) {
                        let taken: Vec<_> = (0..3).filter(|&k| take[k]).map(|k| names[k]).collect();
                        causes.push(taken.join(" and "));
                    }
                }
                if !causes.is_empty() {
                    break;
                }
            }
            if !again {
                causes.insert(0, "its own run, which differs from itself".into());
            }
            let line = format!(
                "{ms} ms, {id}: step {step} (frame {}) differs: the package's {:?}, the release's {:?}; the package's tokens back with the package's {}",
                step * ours.lookahead(ms).unwrap().framing.frames,
                want[i].get(step),
                got[i].get(step),
                if causes.is_empty() {
                    "none of the three, alone or in pairs".to_owned()
                } else {
                    causes.join("; or ")
                }
            );
            eprintln!("{line}");
            if causes.is_empty() || !again {
                untraced.push(line.clone());
            }
            differ.push(line);
        }
    }
    eprintln!(
        "{} steps differ from the package's, all but {} traced to an array within its bounds (the_release_gives_the_model_and_position_table_its_package_holds)",
        differ.len(),
        untraced.len()
    );
    assert!(
        untraced.is_empty(),
        "differences not traced to the release's bounded arrays: {untraced:#?}"
    );
}

/// The English release's pieces start words as they did before scripts
/// without spaces had a rule: at `▁` alone, every one of them
/// (`Text::starts_word`).
#[test]
fn the_english_releases_pieces_start_words_at_the_underscore_alone() {
    let release = Release::open(need("VOXASR_RELEASE"), &BUILT_FOR).unwrap();
    let (model, text) = (&release.model, release.model.text());
    assert_eq!(model.pieces.len(), 1025, "1,024 pieces and the blank");
    let differ: Vec<(usize, &str)> = model
        .pieces
        .iter()
        .enumerate()
        .filter(|(i, p)| text.starts_word(*i as i32) != p.starts_with('\u{2581}'))
        .map(|(i, p)| (i, p.as_str()))
        .collect();
    assert!(
        differ.is_empty(),
        "pieces that start a word otherwise: {differ:?}"
    );
}

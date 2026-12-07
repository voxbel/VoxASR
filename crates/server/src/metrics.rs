//! `/metrics`, in Prometheus' text format.

use std::sync::Mutex;

use prometheus::{
    Encoder, Histogram, HistogramOpts, HistogramVec, IntCounter, IntCounterVec, IntGauge,
    IntGaugeVec, Opts, Registry, TextEncoder, exponential_buckets,
};
use voxasr_engine::admission::Admission;
use voxasr_engine::engine::Report;

/// A tick's buckets: a millisecond each to 100 ms, so a level's p50 reads to
/// a millisecond, then doubling to 1.6 s.
fn tick_buckets() -> Vec<f64> {
    (1..=100)
        .map(|ms| f64::from(ms) / 1000.0)
        .chain([0.2, 0.4, 0.8, 1.6])
        .collect()
}

pub struct Metrics {
    registry: Registry,
    streams: IntGaugeVec,
    sessions: IntGaugeVec,
    finishes: IntGauge,
    finish_ticks: Histogram,
    step_seconds: HistogramVec,
    tick_seconds: Histogram,
    tick_host_seconds: Histogram,
    /// The tick rule's gauges, registered at the first tick with a budget.
    tick_scale: prometheus::Gauge,
    tick_admits: IntGaugeVec,
    tick_rule: std::sync::Once,
    lag_seconds: HistogramVec,
    refused: IntCounterVec,
    saturated: IntCounter,
    tokens: IntCounterVec,
    rows: IntCounterVec,
    members: IntCounterVec,
    row_copies: IntCounterVec,
    class_members: IntCounterVec,
    failures: IntCounter,
    ignored_lookahead: IntCounter,
    binary_frames: IntCounter,
    startup: prometheus::GaugeVec,
    state_rows: IntGauge,
    precision: IntGaugeVec,
    backend: IntGaugeVec,
    isolated: IntGauge,
    isolator_seconds: Histogram,
    fallbacks: IntCounterVec,
    /// The backend's saturation count at the last tick.
    last_saturated: Mutex<u64>,
}

impl Metrics {
    pub fn new() -> Self {
        let registry = Registry::new();
        let streams = IntGaugeVec::new(
            Opts::new("voxasr_streams", "Streams open, by lookahead"),
            &["lookahead_ms"],
        )
        .expect("valid");
        let sessions = IntGaugeVec::new(
            Opts::new(
                "voxasr_sessions",
                "Sessions open, by protocol: deepgram, flux, realtime, file or riva",
            ),
            &["protocol"],
        )
        .expect("valid");
        let finishes = IntGauge::new(
            "voxasr_finishes_running",
            "Finishes asked and not yet answered at the last tick",
        )
        .expect("valid");
        let finish_ticks = Histogram::with_opts(
            HistogramOpts::new(
                "voxasr_finish_ticks",
                "Ticks from a finish's ask to its answer, both counted",
            )
            .buckets(vec![1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 32.0, 64.0]),
        )
        .expect("valid");
        let step_seconds = HistogramVec::new(
            HistogramOpts::new(
                "voxasr_step_seconds",
                "Time of one batched step, by lookahead and members rounded up to a power of two",
            )
            .buckets(exponential_buckets(0.0005, 2.0, 12).expect("valid")),
            &["lookahead_ms", "batch"],
        )
        .expect("valid");
        let tick_seconds = Histogram::with_opts(
            HistogramOpts::new(
                "voxasr_tick_seconds",
                "Time of one tick, from its start to the end of its work: the wait for the next tick is not counted",
            )
            .buckets(tick_buckets()),
        )
        .expect("valid");
        let tick_host_seconds = Histogram::with_opts(
            HistogramOpts::new(
                "voxasr_tick_host_seconds",
                "The part of a tick outside its steps: the tick less each step's time in voxasr_step_seconds",
            )
            .buckets(tick_buckets()),
        )
        .expect("valid");
        let lag_seconds = HistogramVec::new(
            HistogramOpts::new(
                "voxasr_lag_seconds",
                "From the arrival of the audio that completes a window to its events being sent, by lookahead",
            )
            .buckets(exponential_buckets(0.005, 2.0, 10).expect("valid")),
            &["lookahead_ms"],
        )
        .expect("valid");
        let tick_scale = prometheus::Gauge::new(
            "voxasr_tick_scale",
            "The host's scale the tick rule has fitted over the last minute's ticks",
        )
        .expect("valid");
        let tick_admits = IntGaugeVec::new(
            Opts::new(
                "voxasr_tick_admits",
                "The most streams of a lookahead alone the tick rule admits at the current scale",
            ),
            &["lookahead_ms"],
        )
        .expect("valid");
        let refused = IntCounterVec::new(
            Opts::new(
                "voxasr_refused_connects_total",
                "Connects refused, by reason",
            ),
            &["reason"],
        )
        .expect("valid");
        let saturated = IntCounter::new(
            "voxasr_saturated_frames_total",
            "Encoder frames where greedy search emitted at its symbol limit",
        )
        .expect("valid");
        let tokens = IntCounterVec::new(
            Opts::new("voxasr_tokens_total", "Tokens emitted, by lookahead"),
            &["lookahead_ms"],
        )
        .expect("valid");
        let rows = IntCounterVec::new(
            Opts::new(
                "voxasr_step_rows_total",
                "State rows the steps ran, holes between members included, by lookahead",
            ),
            &["lookahead_ms"],
        )
        .expect("valid");
        let members = IntCounterVec::new(
            Opts::new(
                "voxasr_step_members_total",
                "Streams the steps ran, by lookahead",
            ),
            &["lookahead_ms"],
        )
        .expect("valid");
        let row_copies = IntCounterVec::new(
            Opts::new(
                "voxasr_step_row_copies_total",
                "State rows copied before steps, by lookahead: the packing's moves",
            ),
            &["lookahead_ms"],
        )
        .expect("valid");
        let class_members = IntCounterVec::new(
            Opts::new(
                "voxasr_step_class_members_total",
                "Members the steps ran, by lookahead and class: live windows, closing windows, closing windows that had waited 5 s (overdue) and files' windows",
            ),
            &["lookahead_ms", "class"],
        )
        .expect("valid");
        let failures = IntCounter::new(
            "voxasr_backend_failures_total",
            "Backend steps that failed, each ending the streams it carried",
        )
        .expect("valid");
        let ignored_lookahead = IntCounter::new(
            "voxasr_realtime_lookahead_ignored_total",
            "Realtime updates naming another lookahead once audio was in, kept as they were",
        )
        .expect("valid");
        let binary_frames = IntCounter::new(
            "voxasr_realtime_binary_frames_total",
            "Binary frames on Realtime sockets, ignored: the protocol is text only",
        )
        .expect("valid");
        let startup = prometheus::GaugeVec::new(
            Opts::new(
                "voxasr_startup_seconds",
                "Seconds each startup phase took: package, engines (built or loaded and warmed, one lookahead at a time), warm_up (the fake backend's alone), turn_models (the scorer and the detector run at their batch sizes)",
            ),
            &["phase"],
        )
        .expect("valid");
        let state_rows = IntGauge::new(
            "voxasr_state_rows",
            "State rows the slabs hold: the stream limit's, its spare rows and two of the engine's",
        )
        .expect("valid");
        let precision = IntGaugeVec::new(
            Opts::new(
                "voxasr_precision",
                "1 for the encoder's precision: asked (auto for the package's own), the package's (none where its manifest names none) and running",
            ),
            &["asked", "package", "running"],
        )
        .expect("valid");
        let backend = IntGaugeVec::new(
            Opts::new(
                "voxasr_backend",
                "1 for the backend the server runs: cuda, our own kernels on the card",
            ),
            &["backend"],
        )
        .expect("valid");
        let isolated = IntGauge::new(
            "voxasr_isolated_streams",
            "Streams whose audio the isolator cleans, at the last tick",
        )
        .expect("valid");
        let isolator_seconds = Histogram::with_opts(
            HistogramOpts::new(
                "voxasr_isolator_step_seconds",
                "Time of one tick's isolator step, on its own thread",
            )
            .buckets(tick_buckets()),
        )
        .expect("valid");
        let fallbacks = IntCounterVec::new(
            Opts::new(
                "voxasr_isolator_fallbacks_total",
                "Isolated streams that fell back to the client's audio, by cause: bound (2 s behind), step_error, thread_lost or no_row",
            ),
            &["cause"],
        )
        .expect("valid");
        for c in [
            Box::new(streams.clone()) as Box<dyn prometheus::core::Collector>,
            Box::new(sessions.clone()),
            Box::new(finishes.clone()),
            Box::new(finish_ticks.clone()),
            Box::new(step_seconds.clone()),
            Box::new(tick_seconds.clone()),
            Box::new(tick_host_seconds.clone()),
            Box::new(lag_seconds.clone()),
            Box::new(refused.clone()),
            Box::new(saturated.clone()),
            Box::new(tokens.clone()),
            Box::new(rows.clone()),
            Box::new(members.clone()),
            Box::new(row_copies.clone()),
            Box::new(class_members.clone()),
            Box::new(failures.clone()),
            Box::new(ignored_lookahead.clone()),
            Box::new(binary_frames.clone()),
            Box::new(startup.clone()),
            Box::new(state_rows.clone()),
            Box::new(precision.clone()),
            Box::new(backend.clone()),
            Box::new(isolated.clone()),
            Box::new(isolator_seconds.clone()),
            Box::new(fallbacks.clone()),
        ] {
            registry.register(c).expect("names are unique");
        }
        Self {
            registry,
            streams,
            sessions,
            finishes,
            finish_ticks,
            step_seconds,
            tick_seconds,
            tick_host_seconds,
            tick_scale,
            tick_admits,
            tick_rule: std::sync::Once::new(),
            lag_seconds,
            refused,
            saturated,
            tokens,
            rows,
            members,
            row_copies,
            class_members,
            failures,
            ignored_lookahead,
            binary_frames,
            startup,
            state_rows,
            precision,
            backend,
            isolated,
            isolator_seconds,
            fallbacks,
            last_saturated: Mutex::new(0),
        }
    }

    pub fn startup(&self, phase: &str, took: std::time::Duration) {
        self.startup
            .with_label_values(&[phase])
            .set(took.as_secs_f64());
    }

    pub fn state_rows(&self, rows: usize) {
        self.state_rows.set(rows as i64);
    }

    pub fn precision(&self, asked: &str, package: &str, running: &str) {
        self.precision
            .with_label_values(&[asked, package, running])
            .set(1);
    }

    pub fn backend(&self, name: &str) {
        self.backend.with_label_values(&[name]).set(1);
    }

    pub fn ignored_lookahead(&self) {
        self.ignored_lookahead.inc();
    }

    pub fn binary_frame(&self) {
        self.binary_frames.inc();
    }

    /// A session of `protocol` opened (`by` 1) or ended (-1).
    pub fn session(&self, protocol: &str, by: i64) {
        self.sessions.with_label_values(&[protocol]).add(by);
    }

    pub fn refused(&self, reason: &str) {
        self.refused.with_label_values(&[reason]).inc();
    }

    /// One tick's time and the host's part of it, its time less its
    /// steps', as the engine measured them.
    pub fn tick(&self, report: &Report) {
        self.tick_seconds.observe(report.took.as_secs_f64());
        self.tick_host_seconds.observe(report.host.as_secs_f64());
    }

    /// The tick rule's scale and what it admits of each group alone, by
    /// group index in `lookaheads`; nothing without a budget.
    pub fn tick_rule(&self, admission: &Admission, lookaheads: &[u32]) {
        let admits: Vec<Option<usize>> =
            (0..lookaheads.len()).map(|g| admission.admits(g)).collect();
        if admits.iter().any(Option::is_none) {
            return;
        }
        self.tick_rule.call_once(|| {
            for c in [
                Box::new(self.tick_scale.clone()) as Box<dyn prometheus::core::Collector>,
                Box::new(self.tick_admits.clone()),
            ] {
                self.registry.register(c).expect("names are unique");
            }
        });
        self.tick_scale.set(admission.scale());
        for (ms, n) in lookaheads.iter().zip(admits.into_iter().flatten()) {
            self.tick_admits
                .with_label_values(&[&ms.to_string()])
                .set(n as i64);
        }
    }

    /// One tick. `lookaheads` and `open` by group index.
    pub fn observe(&self, report: &Report, lookaheads: &[u32], open: &[usize], saturated: u64) {
        let ms = |group: usize| lookaheads[group].to_string();
        for (group, &n) in open.iter().enumerate() {
            self.streams.with_label_values(&[&ms(group)]).set(n as i64);
        }
        self.finishes.set(report.finishes as i64);
        for &ticks in &report.finish_ticks {
            self.finish_ticks.observe(ticks as f64);
        }
        for st in &report.steps {
            let batch = st.members.next_power_of_two().to_string();
            self.step_seconds
                .with_label_values(&[&ms(st.group), &batch])
                .observe(st.took.as_secs_f64());
            self.tokens
                .with_label_values(&[&ms(st.group)])
                .inc_by(st.tokens as u64);
            self.rows
                .with_label_values(&[&ms(st.group)])
                .inc_by(st.rows as u64);
            self.members
                .with_label_values(&[&ms(st.group)])
                .inc_by(st.members as u64);
            self.row_copies
                .with_label_values(&[&ms(st.group)])
                .inc_by(st.copies as u64);
            for (class, n) in [
                ("live", st.live),
                ("closing", st.closing),
                ("overdue", st.overdue),
                ("file", st.files),
            ] {
                self.class_members
                    .with_label_values(&[ms(st.group).as_str(), class])
                    .inc_by(n as u64);
            }
        }
        for &(group, lag) in &report.lags {
            self.lag_seconds
                .with_label_values(&[&ms(group)])
                .observe(lag.as_secs_f64());
        }
        self.failures.inc_by(report.failures.len() as u64);
        self.isolated.set(report.isolated as i64);
        if let Some(took) = report.isolator {
            self.isolator_seconds.observe(took.as_secs_f64());
        }
        for cause in &report.fallbacks {
            self.fallbacks.with_label_values(&[cause.name()]).inc();
        }
        let mut last = self
            .last_saturated
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        self.saturated.inc_by(saturated.saturating_sub(*last));
        *last = saturated;
    }

    pub fn text(&self) -> String {
        let mut out = Vec::new();
        TextEncoder::new()
            .encode(&self.registry.gather(), &mut out)
            .expect("the text encoder writes to memory");
        String::from_utf8(out).expect("the text format is UTF-8")
    }
}

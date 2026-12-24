//! The dashboard's state ([`App`]: the last snapshots, the rates between them, a minute and
//! ten minutes of history, the log lines, the keys' state) and its drawing ([`draw`]).
//!
//! Two layouts: the full one (120 x 46 and up) with a row of link gauges and memory dials and
//! the sparklines, and a compact one where Tab picks the panel next to the request table.
//! Small terminals drop the sparklines first (under 36 rows), then the step bar (under 28);
//! 80 x 24 works.

use std::collections::{HashMap, VecDeque};

use ratatui::Frame;
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::layout::{Alignment, Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Cell, Clear, Paragraph, Row, Sparkline, Table, Wrap};

use super::gauge::{self, ColorDepth, LinkGauge};
use super::logs::{LogLine, level_rank};
use super::snapshot::{LinkKind, LinkSnap, Rates, RequestRow, SlotSnap, Snapshot};
use super::speedo::{MAX, Speedo, gb};

/// Log lines kept on the client (the server's ring size).
pub const LOG_LINES: usize = super::logs::CAPACITY;
/// One-second history points kept: ten minutes.
pub const HISTORY: usize = 600;
/// A peak holds this long (seconds of server time).
pub const PEAK_HOLD_S: f64 = 10.0;

/// Where the data comes from, and whether it is coming.
#[derive(Debug, Clone, PartialEq)]
pub enum Conn {
    /// `serve --tui`: in-process.
    Local,
    Connecting,
    Connected,
    /// The last error, and the seconds until the next try.
    Disconnected {
        error: String,
        retry_s: f64,
    },
}

/// The panels Tab cycles through.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Panel {
    Requests,
    Throughput,
    Links,
    Memory,
    Gpu,
    Spec,
    Kv,
    Moe,
    Conv,
    Steps,
    Latency,
    Logs,
}

pub const PANELS: [Panel; 12] = [
    Panel::Requests,
    Panel::Throughput,
    Panel::Links,
    Panel::Memory,
    Panel::Gpu,
    Panel::Spec,
    Panel::Kv,
    Panel::Moe,
    Panel::Conv,
    Panel::Steps,
    Panel::Latency,
    Panel::Logs,
];

impl Panel {
    pub fn title(self) -> &'static str {
        match self {
            Panel::Requests => "Slots",
            Panel::Throughput => "Throughput",
            Panel::Links => "Links",
            Panel::Memory => "Memory bandwidth",
            Panel::Gpu => "GPUs",
            Panel::Spec => "Speculative decoding",
            Panel::Kv => "KV cache",
            Panel::Moe => "MoE experts",
            Panel::Conv => "Conv tier",
            Panel::Steps => "Step breakdown",
            Panel::Latency => "Latency (5 min)",
            Panel::Logs => "Logs",
        }
    }
}

/// One second of history.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Point {
    pub prefill: f64,
    pub decode: f64,
    pub accepted: Option<f64>,
}

/// The counters a history point is taken from.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct Anchor {
    uptime: f64,
    prompt: u64,
    generated: u64,
    accepted: u64,
    steps: u64,
}

impl Anchor {
    fn of(s: &Snapshot) -> Self {
        Self {
            uptime: s.uptime_s,
            prompt: s.engine.prompt_tokens,
            generated: s.engine.generated_tokens,
            accepted: s.engine.spec.accepted,
            steps: s.engine.spec.steps,
        }
    }
}

/// A figure whose peak the dashboard shows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PeakOf {
    /// GPU key ([`crate::dashboard::snapshot::GpuSnap::key`]) and link number (the snapshot's
    /// order).
    Rx(u32, usize),
    Tx(u32, usize),
    Legion(u32, usize),
    /// The TP exchange's frames received and sent.
    NetRx,
    NetTx,
    /// A GPU's memory dial (by its key): measured, Legion's bytes.
    MemMeasured(u32),
    MemLegion(u32),
    Decode,
    Prefill,
    /// A GPU's SM utilization and power (by its key).
    Sm(u32),
    Power(u32),
}

/// The maximum over the last [`PEAK_HOLD_S`] (server uptime): `(at, v)` samples with `v`
/// falling from front to back, so the front is the peak.
#[derive(Debug, Clone, Default, PartialEq)]
struct Hold {
    q: VecDeque<(f64, f64)>,
}

impl Hold {
    /// A higher value takes over at once; a lower one once every higher sample is
    /// [`PEAK_HOLD_S`] old.
    fn update(&mut self, v: f64, now: f64) {
        while self.q.back().is_some_and(|&(_, b)| b <= v) {
            self.q.pop_back();
        }
        self.q.push_back((now, v));
        while self
            .q
            .front()
            .is_some_and(|&(at, _)| now - at > PEAK_HOLD_S)
        {
            self.q.pop_front();
        }
    }

    fn v(&self) -> Option<f64> {
        self.q.front().map(|&(_, v)| v)
    }
}

/// What a key asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    None,
    Quit,
    /// Ctrl-C.
    Interrupt,
}

/// Prefill tokens over the engine's prefill time. A long prompt lands one chunk per step (2,048
/// tokens every second or two), so tokens per snapshot interval read 0 or a spike; prompt tokens
/// and prefill seconds both move once per step, so their ratio since the last change is the rate.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PrefillRate {
    prompt: u64,
    seconds: f64,
    pub tok_s: f64,
}

impl PrefillRate {
    /// `first`: the first snapshot from this server (no rate before it).
    fn update(&mut self, s: &Snapshot, first: bool) {
        let e = &s.engine;
        let (prompt, seconds) = (e.prompt_tokens, e.prefill.seconds);
        if first || prompt < self.prompt || seconds < self.seconds {
            *self = Self {
                prompt,
                seconds,
                tok_s: 0.0,
            };
            return;
        }
        let (dp, ds) = (prompt - self.prompt, seconds - self.seconds);
        if dp > 0 && ds > 0.0 {
            *self = Self {
                prompt,
                seconds,
                tok_s: dp as f64 / ds,
            };
        } else if e.prefilling == 0 && dp == 0 {
            // Idle: no prompt in flight. (A step that is half published waits for its other half.)
            self.tok_s = 0.0;
        }
    }
}

/// The decode rate looks back at least this far (seconds of server time).
pub const DECODE_WINDOW_S: f64 = 1.0;

/// Generated tokens per second of wall time, measured from one landing of tokens to another at
/// least [`DECODE_WINDOW_S`] later. A step's tokens land together, and next to a long prompt a
/// step takes seconds, so tokens per snapshot interval read 0.0 most of the time and a spike when
/// they land. A stall longer than the time measured pulls the rate down as it goes on.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DecodeRate {
    /// `(uptime, generated)`: the last idle snapshot, then every one with new tokens. Empty
    /// after attaching to a server inside a step: when that step began is unknown, so the first
    /// tokens only start the clock.
    landed: VecDeque<(f64, u64)>,
    /// Generated tokens at the last snapshot.
    seen: u64,
    pub tok_s: f64,
}

impl DecodeRate {
    fn update(&mut self, s: &Snapshot, first: bool) {
        let (now, n) = (s.uptime_s, s.engine.generated_tokens);
        let was = std::mem::replace(&mut self.seen, n);
        if first || n < was {
            self.landed.clear();
        }
        if !first && n > was {
            self.landed.push_back((now, n));
            while self.landed.len() > 2 && now - self.landed[1].0 >= DECODE_WINDOW_S {
                self.landed.pop_front();
            }
        } else if s.engine.decoding == 0 {
            self.landed = VecDeque::from([(now, n)]);
        }
        let (Some(&(t0, n0)), Some(&(t1, n1))) = (self.landed.front(), self.landed.back()) else {
            self.tok_s = 0.0;
            return;
        };
        let seconds = (t1 - t0).max(now - t1);
        self.tok_s = if n1 > n0 && seconds > 0.0 {
            (n1 - n0) as f64 / seconds
        } else {
            0.0
        };
    }
}

pub struct App {
    pub snap: Option<Snapshot>,
    pub rates: Option<Rates>,
    /// The prefill figure shown (see `PrefillRate`).
    pub prefill: PrefillRate,
    /// The decode figure shown (see [`DecodeRate`]).
    pub decode: DecodeRate,
    anchor: Option<Anchor>,
    pub history: VecDeque<Point>,
    peaks: HashMap<PeakOf, Hold>,
    /// The highest value of each figure since the dashboard started or `r` (a server restart
    /// keeps them).
    maxes: HashMap<PeakOf, f64>,
    pub logs: VecDeque<LogLine>,
    pub conn: Conn,
    /// `serve --tui` or the URL `legion top` reads.
    pub source: String,
    pub paused: bool,
    pub focus: Panel,
    pub help: bool,
    /// The log widget shows this level and above (1 = ERROR ... 5 = TRACE).
    pub level: u8,
    pub search: String,
    pub searching: bool,
    /// `l`: the logs full screen.
    pub full_logs: bool,
    /// Lines up from the newest (0 follows the tail).
    pub scroll: usize,
    /// The colours the terminal shows ([`ColorDepth::detect`] once the terminal is ours).
    pub colors: ColorDepth,
}

impl App {
    pub fn new(source: impl Into<String>, conn: Conn) -> Self {
        Self {
            snap: None,
            rates: None,
            prefill: PrefillRate::default(),
            decode: DecodeRate::default(),
            anchor: None,
            history: VecDeque::new(),
            peaks: HashMap::new(),
            maxes: HashMap::new(),
            logs: VecDeque::new(),
            conn,
            source: source.into(),
            paused: false,
            focus: Panel::Requests,
            help: false,
            level: 3,
            search: String::new(),
            searching: false,
            full_logs: false,
            scroll: 0,
            colors: ColorDepth::default(),
        }
    }

    /// A new snapshot (ignored while paused).
    pub fn push_snapshot(&mut self, snap: Snapshot) {
        if self.paused {
            return;
        }
        if let Some(prev) = &self.snap
            && snap.uptime_s < prev.uptime_s
        {
            // The server restarted: its counters did too.
            self.history.clear();
            self.peaks.clear();
            self.anchor = None;
            self.snap = None;
            self.rates = None;
        }
        if let Some(prev) = &self.snap {
            let rates = Rates::after(self.rates.as_ref(), prev, &snap);
            let now = snap.uptime_s;
            for (g, links) in snap.gpus.iter().zip(&rates.links) {
                for (i, r) in links.iter().enumerate() {
                    self.hold(PeakOf::Rx(g.key(), i), r.rx_gb_s, now);
                    self.hold(PeakOf::Tx(g.key(), i), r.tx_gb_s, now);
                    // Legion's bytes stand only on rank 0 and never on peer copies, so a
                    // remote rank's link holds no history rather than a false zero floor -
                    // the same bound the gauge column draws with.
                    let legion = (g.rank == 0 && g.links[i].kind != LinkKind::NvlinkPeer)
                        .then_some(r.legion_gb_s);
                    self.hold(PeakOf::Legion(g.key(), i), legion, now);
                }
            }
            for (g, m) in snap.gpus.iter().zip(&rates.memory) {
                self.hold(PeakOf::MemMeasured(g.key()), m.measured_gb_s, now);
                self.hold(PeakOf::MemLegion(g.key()), Some(m.legion_gb_s), now);
            }
            if let Some(n) = &rates.network {
                self.hold(PeakOf::NetRx, Some(n.legion_rx_gb_s), now);
                self.hold(PeakOf::NetTx, Some(n.legion_tx_gb_s), now);
            }
            self.rates = Some(rates);
        }
        self.prefill.update(&snap, self.snap.is_none());
        self.decode.update(&snap, self.snap.is_none());
        let now = snap.uptime_s;
        if self.snap.is_some() {
            self.hold(PeakOf::Decode, Some(self.decode.tok_s), now);
        }
        self.hold(PeakOf::Prefill, Some(self.prefill.tok_s), now);
        for g in &snap.gpus {
            self.hold(PeakOf::Sm(g.key()), g.sm_busy_pct, now);
            self.hold(PeakOf::Power(g.key()), g.power_w, now);
        }
        let cur = Anchor::of(&snap);
        match self.anchor {
            None => self.anchor = Some(cur),
            Some(a) if cur.uptime - a.uptime >= 1.0 => {
                let dt = cur.uptime - a.uptime;
                let d_steps = cur.steps.saturating_sub(a.steps);
                self.history.push_back(Point {
                    prefill: cur.prompt.saturating_sub(a.prompt) as f64 / dt,
                    decode: cur.generated.saturating_sub(a.generated) as f64 / dt,
                    accepted: (d_steps > 0)
                        .then(|| cur.accepted.saturating_sub(a.accepted) as f64 / d_steps as f64),
                });
                while self.history.len() > HISTORY {
                    self.history.pop_front();
                }
                self.anchor = Some(cur);
            }
            Some(_) => {}
        }
        self.snap = Some(snap);
    }

    /// Feeds `v` (when there is one and it is a number) into `of`'s peak.
    fn hold(&mut self, of: PeakOf, v: Option<f64>, now: f64) {
        let Some(v) = v.filter(|v| v.is_finite()) else {
            return;
        };
        self.peaks.entry(of).or_default().update(v, now);
        let m = self.maxes.entry(of).or_insert(v);
        *m = m.max(v);
    }

    /// `of`'s peak over the last [`PEAK_HOLD_S`]; `None` before its first value.
    pub fn peak(&self, of: PeakOf) -> Option<f64> {
        self.peaks.get(&of).and_then(Hold::v)
    }

    /// `of`'s highest value since the dashboard started or `r`; it never decays.
    pub fn max(&self, of: PeakOf) -> Option<f64> {
        self.maxes.get(&of).copied()
    }

    /// New log lines (`reset`: the source sends its whole ring again).
    pub fn push_logs(&mut self, lines: Vec<LogLine>, reset: bool) {
        if reset {
            self.logs.clear();
            self.scroll = 0;
        }
        for l in lines {
            if self.scroll > 0 && self.shown(&l) {
                // Scrolled up: keep the view where it is.
                self.scroll += 1;
            }
            self.logs.push_back(l);
            if self.logs.len() > LOG_LINES {
                self.logs.pop_front();
            }
        }
    }

    fn shown(&self, l: &LogLine) -> bool {
        if level_rank(&l.level) > self.level {
            return false;
        }
        if self.search.is_empty() {
            return true;
        }
        let q = self.search.to_lowercase();
        l.message.to_lowercase().contains(&q) || l.target.to_lowercase().contains(&q)
    }

    /// The log lines the filter and the search let through, oldest first.
    pub fn visible_logs(&self) -> Vec<&LogLine> {
        self.logs.iter().filter(|l| self.shown(l)).collect()
    }

    pub fn handle_key(&mut self, k: KeyEvent) -> Action {
        if k.modifiers.contains(KeyModifiers::CONTROL) && k.code == KeyCode::Char('c') {
            return Action::Interrupt;
        }
        if self.searching {
            match k.code {
                KeyCode::Enter => self.searching = false,
                KeyCode::Esc => {
                    self.searching = false;
                    self.search.clear();
                }
                KeyCode::Backspace => {
                    self.search.pop();
                }
                KeyCode::Char(c) => self.search.push(c),
                _ => {}
            }
            self.scroll = 0;
            return Action::None;
        }
        match k.code {
            KeyCode::Char('q') => return Action::Quit,
            KeyCode::Char('p') => {
                self.paused = !self.paused;
                if !self.paused {
                    // Rates after a pause span it: start over from the next snapshot.
                    self.snap = None;
                    self.rates = None;
                    self.anchor = None;
                }
            }
            KeyCode::Char('r') => self.maxes.clear(),
            KeyCode::Tab => self.cycle(1),
            KeyCode::BackTab => self.cycle(PANELS.len() - 1),
            KeyCode::Char('?') => self.help = !self.help,
            KeyCode::Esc => {
                self.help = false;
                self.search.clear();
            }
            KeyCode::Char(c @ '1'..='5') => {
                self.level = c as u8 - b'0';
                self.scroll = 0;
            }
            KeyCode::Char('/') => {
                self.searching = true;
                self.search.clear();
            }
            KeyCode::Char('l') => self.full_logs = !self.full_logs,
            KeyCode::Up => self.scroll += 1,
            KeyCode::Down => self.scroll = self.scroll.saturating_sub(1),
            KeyCode::PageUp => self.scroll += 10,
            KeyCode::PageDown => self.scroll = self.scroll.saturating_sub(10),
            KeyCode::Home => self.scroll = self.logs.len(),
            KeyCode::End => self.scroll = 0,
            _ => {}
        }
        Action::None
    }

    fn cycle(&mut self, by: usize) {
        let i = PANELS.iter().position(|&p| p == self.focus).unwrap_or(0);
        self.focus = PANELS[(i + by) % PANELS.len()];
    }

    /// The last 60 s and the last 10 min (10-second means) of `f` over the history.
    pub fn series(&self, f: impl Fn(&Point) -> f64) -> (Vec<u64>, Vec<u64>) {
        let n = self.history.len();
        let minute = self
            .history
            .iter()
            .skip(n.saturating_sub(60))
            .map(|p| f(p).round().max(0.0) as u64)
            .collect();
        let all: Vec<f64> = self.history.iter().map(&f).collect();
        let ten = all
            .chunks(10)
            .map(|c| (c.iter().sum::<f64>() / c.len() as f64).round().max(0.0) as u64)
            .collect();
        (minute, ten)
    }

    /// Every link gauge (per GPU, then the network), in the snapshot's order. Under tensor
    /// parallelism over machines the network sits between rank 0's GPUs and the other ranks'.
    pub fn links(&self) -> Vec<LinkGauge> {
        let Some(s) = &self.snap else {
            return Vec::new();
        };
        let rates = self.rates.as_ref();
        let mut links = Vec::new();
        let mut network = s.network.as_ref();
        for (gi, g) in s.gpus.iter().enumerate() {
            if g.rank > 0
                && let Some(n) = network.take()
            {
                links.push(self.network_gauge(n, s));
            }
            for (i, l) in g.links.iter().enumerate() {
                let r = rates.and_then(|r| r.links.get(gi)).and_then(|v| v.get(i));
                let measured = l.tx_bytes.is_some() || l.rx_bytes.is_some();
                let rate = |v: Option<f64>| measured.then_some(v.unwrap_or(0.0));
                links.push(LinkGauge {
                    kind: l.kind,
                    gpu: Some(g.key()),
                    name: format!("{} {}", g.label(), l.kind.label()),
                    short: format!("{} {}", g.short_label(), short_kind(l.kind)),
                    full_scale: l.full_scale_gb_s,
                    rx: rate(r.and_then(|r| r.rx_gb_s)),
                    tx: rate(r.and_then(|r| r.tx_gb_s)),
                    // Peer copies are not in Legion's model bytes, and the other ranks' bytes
                    // are not counted.
                    legion: (l.kind != LinkKind::NvlinkPeer && g.rank == 0)
                        .then(|| r.map_or(0.0, |r| r.legion_gb_s)),
                    rx_peak: self.peak(PeakOf::Rx(g.key(), i)),
                    tx_peak: self.peak(PeakOf::Tx(g.key(), i)),
                    legion_peak: self.peak(PeakOf::Legion(g.key(), i)),
                    rx_max: self.max(PeakOf::Rx(g.key(), i)),
                    tx_max: self.max(PeakOf::Tx(g.key(), i)),
                    legion_max: self.max(PeakOf::Legion(g.key(), i)),
                    why: (!measured).then(|| {
                        if l.kind == LinkKind::C2c {
                            "no C2C counter".to_string()
                        } else {
                            "no NVML counter".to_string()
                        }
                    }),
                    detail: (!l.detail.is_empty()).then(|| l.detail.clone()),
                });
            }
        }
        if let Some(n) = network {
            links.push(self.network_gauge(n, s));
        }
        links
    }

    /// The TP exchange's gauge: `TP net`, or `TP net r0-r1` between two ranks' GPUs.
    fn network_gauge(&self, n: &LinkSnap, s: &Snapshot) -> LinkGauge {
        let r = self.rates.as_ref().and_then(|r| r.network);
        let ranks = match s.ranks.len() {
            0 | 1 => String::new(),
            k => format!(" r0-r{}", k - 1),
        };
        LinkGauge {
            kind: LinkKind::Network,
            gpu: None,
            name: format!("{}{ranks}", LinkKind::Network.label()),
            short: format!("{}{ranks}", short_kind(LinkKind::Network)),
            full_scale: n.full_scale_gb_s,
            // No NIC counter: Legion's own frames each way, against the per-direction
            // NIC speed; the title's Legion figure is both together.
            rx: Some(r.map_or(0.0, |r| r.legion_rx_gb_s)),
            tx: Some(r.map_or(0.0, |r| r.legion_tx_gb_s)),
            legion: Some(r.map_or(0.0, |r| r.legion_gb_s)),
            rx_peak: self.peak(PeakOf::NetRx),
            tx_peak: self.peak(PeakOf::NetTx),
            legion_peak: None,
            rx_max: self.max(PeakOf::NetRx),
            tx_max: self.max(PeakOf::NetTx),
            legion_max: None,
            why: None,
            detail: (!n.detail.is_empty()).then(|| n.detail.clone()),
        }
    }

    /// Every memory dial: GPUs with GPM (the measured needle), and this machine's GPUs without
    /// it: Legion's own bytes per second, an estimate from the bytes its steps read, over the
    /// memory's peak (NVML's busy figure is the share of time the memory was busy, not of its
    /// bandwidth: only a note).
    pub fn memory_dials(&self) -> Vec<Speedo> {
        let Some(s) = &self.snap else {
            return Vec::new();
        };
        let rates = self.rates.as_ref();
        let mut memory = Vec::new();
        for (gi, g) in s.gpus.iter().enumerate() {
            let m = &g.memory;
            let mr = rates.and_then(|r| r.memory.get(gi));
            // Another rank's Legion bytes are not counted: its dial needs GPM.
            if g.rank == 0 || m.gpm_dram_pct.is_some() {
                let gpm = m.gpm_dram_pct.is_some();
                let mem_of: fn(u32) -> PeakOf = if gpm {
                    PeakOf::MemMeasured
                } else {
                    PeakOf::MemLegion
                };
                memory.push(Speedo {
                    title: format!(
                        "{} memory{}",
                        g.label(),
                        if gpm {
                            " (GPM)"
                        } else if g.unified {
                            " (model bytes)"
                        } else {
                            " (est. model bytes)"
                        }
                    ),
                    full_scale: m.peak_gb_s,
                    measured: mr.and_then(|r| r.measured_gb_s),
                    legion: mr.map_or(0.0, |r| r.legion_gb_s),
                    // The ticks follow the measured needle, or Legion's where nothing measures.
                    peak: self.peak(mem_of(g.key())),
                    max: self.max(mem_of(g.key())),
                    note: (!gpm).then(|| match g.mem_busy_pct {
                        Some(p) => format!("busy {p:.0}% of time"),
                        None => "no GPM".into(),
                    }),
                });
            }
        }
        memory
    }
}

/// A link's kind in a narrow label: `CPU`, `peer`, `PCIe`, `C2C`, `TP net`.
fn short_kind(kind: LinkKind) -> &'static str {
    match kind {
        LinkKind::NvlinkCpu => "CPU",
        LinkKind::NvlinkPeer => "peer",
        k => k.label(),
    }
}

/// `1h02m`, `3m05s`, `2d04h`.
pub fn duration(s: f64) -> String {
    let s = s.max(0.0) as u64;
    if s >= 86_400 {
        format!("{}d{:02}h", s / 86_400, s % 86_400 / 3600)
    } else if s >= 3600 {
        format!("{}h{:02}m", s / 3600, s % 3600 / 60)
    } else if s >= 60 {
        format!("{}m{:02}s", s / 60, s % 60)
    } else {
        format!("{s}s")
    }
}

/// `850 ms`, `1.24 s`; `n/a`.
pub fn ms(v: Option<f64>) -> String {
    match v {
        None => "n/a".into(),
        Some(v) if v >= 1000.0 => format!("{:.2} s", v / 1e3),
        Some(v) if v >= 10.0 => format!("{v:.0} ms"),
        Some(v) => format!("{v:.1} ms"),
    }
}

/// The draft depth: `k3`, or `k default` without `--spec-k` (the engine picks the model's
/// default after the header is made).
pub fn spec_depth(k: u32) -> String {
    if k == 0 {
        "k default".into()
    } else {
        format!("k{k}")
    }
}

fn na<T>(v: Option<T>, f: impl Fn(T) -> String) -> String {
    v.map_or_else(|| "n/a".into(), f)
}

fn pct(v: Option<f64>) -> String {
    na(v, |v| format!("{v:.0}%"))
}

fn tokens(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1e6)
    } else if n >= 10_000 {
        format!("{}k", n / 1000)
    } else {
        n.to_string()
    }
}

fn dim() -> Style {
    Style::default().fg(Color::DarkGray)
}

fn bold() -> Style {
    Style::default().add_modifier(Modifier::BOLD)
}

fn panel_block(app: &App, panel: Panel, title: String) -> Block<'static> {
    let focused = app.focus == panel;
    Block::bordered()
        .title(Span::styled(title, bold()))
        .border_style(if focused {
            Style::default().fg(Color::White)
        } else {
            dim()
        })
}

/// Which parts the terminal's size leaves room for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mode {
    pub full: bool,
    pub sparklines: bool,
    pub step_bar: bool,
}

impl Mode {
    pub fn of(area: Rect) -> Self {
        let full = area.width >= 120 && area.height >= 46;
        Self {
            full,
            sparklines: full || area.height >= 36,
            step_bar: area.height >= 28,
        }
    }
}

pub fn draw(f: &mut Frame, app: &App) {
    let area = f.area();
    let mode = Mode::of(area);
    if app.full_logs {
        let [h, logs, foot] = Layout::vertical([
            Constraint::Length(2),
            Constraint::Min(1),
            Constraint::Length(1),
        ])
        .areas(area);
        draw_header(f, h, app);
        draw_logs(f, logs, app);
        draw_footer(f, foot, app);
    } else if mode.full {
        draw_full(f, area, app, mode);
    } else {
        draw_compact(f, area, app, mode);
    }
    if app.help {
        draw_help(f, area);
    }
}

fn draw_full(f: &mut Frame, area: Rect, app: &App, mode: Mode) {
    let steps_h = if mode.step_bar { 4 } else { 0 };
    // What the other rows leave, logs at their minimum of 3.
    let spare = area.height.saturating_sub(2 + 13 + 9 + steps_h + 3 + 1);
    let [h, row1, bandwidth, row3, steps, logs, foot] = Layout::vertical([
        Constraint::Length(2),
        Constraint::Length(13),
        Constraint::Length(bandwidth_height(app, area.width, spare)),
        Constraint::Length(9),
        Constraint::Length(steps_h),
        Constraint::Min(3),
        Constraint::Length(1),
    ])
    .areas(area);
    draw_header(f, h, app);
    let halves = Layout::horizontal([Constraint::Percentage(55), Constraint::Percentage(45)]);
    let [mut req, right] = halves.areas(row1);
    let [tp, lat] = Layout::vertical([Constraint::Min(5), Constraint::Length(4)]).areas(right);
    draw_throughput(f, tp, app, mode.sparklines);
    draw_latency(f, lat, app);
    if app.focus != Panel::Links && links_silent(app) {
        // Nothing to read off the links: the requests take the row's left half too.
        let [_, right] = halves.areas(bandwidth);
        req.height += bandwidth.height;
        draw_silent_links(f, right, app);
    } else {
        draw_bandwidth(f, bandwidth, app);
    }
    draw_requests(f, req, app);
    // With Conv focused, the MoE cell becomes the conv-tier panel: the full layout otherwise
    // never draws it, so Tab had no effect on this row. Three cells share the row instead.
    if app.focus == Panel::Conv {
        let [gpu, spec, kv, conv] = Layout::horizontal([
            Constraint::Percentage(34),
            Constraint::Percentage(24),
            Constraint::Percentage(21),
            Constraint::Percentage(21),
        ])
        .areas(row3);
        draw_gpus(f, gpu, app);
        draw_spec(f, spec, app, mode.sparklines);
        draw_kv(f, kv, app);
        draw_conv(f, conv, app);
    } else {
        let [gpu, spec, kv, moe] = Layout::horizontal([
            Constraint::Percentage(34),
            Constraint::Percentage(24),
            Constraint::Percentage(21),
            Constraint::Percentage(21),
        ])
        .areas(row3);
        draw_gpus(f, gpu, app);
        draw_spec(f, spec, app, mode.sparklines);
        draw_kv(f, kv, app);
        draw_moe(f, moe, app);
    }
    if mode.step_bar {
        draw_steps(f, steps, app);
    }
    draw_logs(f, logs, app);
    draw_footer(f, foot, app);
}

fn draw_compact(f: &mut Frame, area: Rect, app: &App, mode: Mode) {
    let logs_h = (area.height / 5).max(3);
    let [h, summary, body, steps, logs, foot] = Layout::vertical([
        Constraint::Length(2),
        Constraint::Length(1),
        Constraint::Min(6),
        Constraint::Length(if mode.step_bar { 3 } else { 0 }),
        Constraint::Length(logs_h),
        Constraint::Length(1),
    ])
    .areas(area);
    draw_header(f, h, app);
    draw_summary(f, summary, app);
    // The request table on the left, the panel Tab picked on the right.
    let side = match app.focus {
        Panel::Requests | Panel::Logs => Panel::Throughput,
        p => p,
    };
    if area.width >= 60 {
        let [left, right] =
            Layout::horizontal([Constraint::Percentage(50), Constraint::Percentage(50)])
                .areas(body);
        draw_requests(f, left, app);
        draw_panel(f, right, app, side, mode);
    } else {
        draw_panel(f, body, app, app.focus, mode);
    }
    if mode.step_bar {
        draw_steps(f, steps, app);
    }
    draw_logs(f, logs, app);
    draw_footer(f, foot, app);
}

/// Draws `panel` on its own in `area`.
pub fn draw_panel(f: &mut Frame, area: Rect, app: &App, panel: Panel, mode: Mode) {
    match panel {
        Panel::Requests => draw_requests(f, area, app),
        Panel::Throughput => draw_throughput(f, area, app, mode.sparklines),
        Panel::Links => draw_links(f, area, app),
        Panel::Memory => draw_memory_bars(f, area, app),
        Panel::Gpu => draw_gpus(f, area, app),
        Panel::Spec => draw_spec(f, area, app, mode.sparklines),
        Panel::Kv => draw_kv(f, area, app),
        Panel::Moe => draw_moe(f, area, app),
        Panel::Conv => draw_conv(f, area, app),
        Panel::Steps => draw_steps(f, area, app),
        Panel::Latency => draw_latency(f, area, app),
        Panel::Logs => draw_logs(f, area, app),
    }
}

fn conn_span(app: &App) -> Span<'static> {
    let s = match &app.conn {
        Conn::Local => Span::styled("serve --tui", dim()),
        Conn::Connecting => Span::styled(
            format!("connecting to {}", app.source),
            Style::default().fg(Color::Yellow),
        ),
        Conn::Connected => Span::styled(
            format!("live {}", app.source),
            Style::default().fg(Color::Green),
        ),
        Conn::Disconnected { error, retry_s } => Span::styled(
            format!("disconnected: {error} (retry in {retry_s:.0}s)"),
            Style::default().fg(Color::Red).add_modifier(Modifier::BOLD),
        ),
    };
    if app.paused {
        Span::styled(
            format!("{}  PAUSED", s.content),
            Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::BOLD),
        )
    } else {
        s
    }
}

pub fn draw_header(f: &mut Frame, area: Rect, app: &App) {
    let Some(s) = &app.snap else {
        let lines = vec![
            Line::from(vec![Span::styled("Legion ", bold()), conn_span(app)]),
            Line::styled("waiting for the first snapshot", dim()),
        ];
        f.render_widget(Paragraph::new(lines), area);
        return;
    };
    let h = &s.header;
    let layout = if h.tp > 1 {
        format!("TP{}", h.tp)
    } else if h.stages > 1 {
        format!("{} stages", h.stages)
    } else {
        "1 stage".into()
    };
    let spec = if h.spec.is_empty() || h.spec == "none" {
        "none".to_string()
    } else {
        format!("{} {}", h.spec, spec_depth(h.spec_k))
    };
    // The connection before the uptime: "disconnected" must fit at 80 columns.
    let line1 = Line::from(vec![
        Span::styled(format!("{} ", h.model), bold()),
        Span::styled(
            format!("{} ", h.quant.as_deref().unwrap_or("quant n/a")),
            Style::default().fg(Color::Cyan),
        ),
        conn_span(app),
        Span::raw(format!("  up {}", duration(s.uptime_s))),
    ]);
    let line2 = |devices: bool, version: &str| {
        let devices = if devices {
            format!(" [{}]", h.devices.join(", "))
        } else {
            String::new()
        };
        format!(
            "{} GPU {layout}{devices}  ctx {}  seqs {}  spec {spec}  {version}",
            h.gpus,
            tokens(u64::from(h.ctx_size)),
            h.max_seqs,
        )
    };
    // Too narrow for all of it: the version keeps its commit only, then the devices go.
    let short = short_version(&h.version);
    let fits = |l: &String| l.chars().count() <= usize::from(area.width);
    let line2 = [line2(true, &h.version), line2(true, &short)]
        .into_iter()
        .find(fits)
        .unwrap_or_else(|| line2(false, &short));
    let line2 = Line::styled(line2, dim());
    f.render_widget(Paragraph::new(vec![line1, line2]), area);
}

/// `0.1.0 (abc1234)` of `0.1.0 (abc1234, ggml 1a2b3c4, cuda on)`.
pub fn short_version(v: &str) -> String {
    match v.split_once(", ") {
        Some((head, _)) if head.contains('(') => format!("{head})"),
        _ => v.to_string(),
    }
}

fn draw_summary(f: &mut Frame, area: Rect, app: &App) {
    let Some(s) = &app.snap else { return };
    let e = &s.engine;
    let line = Line::from(vec![
        Span::styled(
            format!("decode {:.1} tok/s  ", app.decode.tok_s),
            Style::default().fg(Color::Green),
        ),
        Span::styled(
            format!("prefill {:.0} tok/s  ", app.prefill.tok_s),
            Style::default().fg(Color::Cyan),
        ),
        Span::raw(format!(
            "active {} queued {}{}  TTFT p50 {}",
            e.running,
            e.waiting,
            queue_age(e.waiting_oldest_ms),
            ms(s.latency.ttft_p50_ms)
        )),
    ]);
    f.render_widget(Paragraph::new(line), area);
}

/// `6.1K`, `850`: a token count in a few characters.
pub fn short_tokens(n: u32) -> String {
    if n >= 100_000 {
        format!("{}K", n / 1000)
    } else if n >= 1000 {
        format!("{:.1}K", f64::from(n) / 1e3)
    } else {
        n.to_string()
    }
}

/// `5,840`.
pub fn thousands(n: u32) -> String {
    let d = n.to_string();
    let mut out = String::new();
    for (i, c) in d.chars().enumerate() {
        if i > 0 && (d.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// A slot's context bar: `width` cells, `tokens` of `ctx` filled.
pub fn context_bar(tokens: u32, ctx: u32, width: usize) -> String {
    let frac = if ctx > 0 {
        (f64::from(tokens) / f64::from(ctx)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let mut full = (frac * width as f64).round() as usize;
    if tokens > 0 && ctx > 0 && full == 0 {
        full = 1;
    }
    let full = full.min(width);
    format!("{}{}", "█".repeat(full), "░".repeat(width - full))
}

/// The slots panel's title: `Slots (4: 1 busy, 1 warm, 2 free)`, with the replica count
/// when there are several engines.
pub fn slots_title(s: &Snapshot) -> String {
    let count = |st: &[&str]| {
        s.slots
            .iter()
            .filter(|x| st.contains(&x.state.as_str()))
            .count()
    };
    let groups = s.slots.iter().map(|x| x.group).max().map_or(0, |g| g + 1);
    let of = if groups > 1 {
        format!("{} in {groups} replicas", s.slots.len())
    } else {
        s.slots.len().to_string()
    };
    format!(
        "Slots ({of}: {} busy, {} warm, {} free)",
        count(&["prefill", "decode"]),
        count(&["warm"]),
        count(&["free"])
    )
}

/// One row per `--max-seqs` slot (the engine's slots view, #1406), the queued requests under it.
fn draw_slots(f: &mut Frame, area: Rect, app: &App, s: &Snapshot) {
    let block = panel_block(app, Panel::Requests, slots_title(s));
    let inner = block.inner(area);
    f.render_widget(block, area);
    let [table, foot] = Layout::vertical([Constraint::Min(0), Constraint::Length(1)]).areas(inner);
    let groups = s.slots.iter().any(|x| x.group > 0);
    // Narrow panels drop the bar and TTFT first, then the prompt and the rate.
    let keep: &[usize] = match table.width {
        72.. => &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        53.. => &[0, 1, 2, 4, 5, 6, 7, 9],
        _ => &[0, 1, 2, 4, 6, 9],
    };
    let pick = |cells: Vec<Cell<'static>>| -> Vec<Cell<'static>> {
        let mut cells: Vec<Option<Cell>> = cells.into_iter().map(Some).collect();
        keep.iter()
            .map(|&i| cells[i].take().unwrap_or_default())
            .collect()
    };
    let mut names = [
        "slot", "state", "req", "context", "", "prompt", "gen", "tok/s", "TTFT", "age",
    ];
    if !keep.contains(&3) {
        names[4] = "ctx";
    }
    let header = Row::new(pick(names.iter().map(|n| Cell::from(*n)).collect())).style(dim());
    let state_style = |st: &str| match st {
        "decode" => Style::default().fg(Color::Green),
        "prefill" => Style::default().fg(Color::Cyan),
        "warm" => Style::default().fg(Color::Yellow),
        _ => dim(),
    };
    let ctx = s.header.ctx_size;
    let shown = usize::from(table.height.saturating_sub(1));
    let slots = slots_by_need(&s.slots, shown);
    let rows: Vec<Row> = slots
        .iter()
        .map(|x| {
            let slot = Cell::from(if groups {
                format!("r{}:{}", x.group, x.slot)
            } else {
                x.slot.to_string()
            });
            let st = Cell::from(x.state.clone()).style(state_style(&x.state));
            if x.state == "free" {
                let mut cells = vec![slot, st];
                cells.resize(names.len(), Cell::default());
                return Row::new(pick(cells)).style(dim());
            }
            let req = Cell::from(na(x.request, |r| format!("#{r}")));
            let bar =
                Cell::from(context_bar(x.context_tokens, ctx, 10)).style(state_style(&x.state));
            let held = Cell::from(short_tokens(x.context_tokens));
            let age = Cell::from(na(x.age_ms, |a| duration(a as f64 / 1e3)));
            let cells = if x.state == "warm" {
                vec![
                    slot,
                    st,
                    req,
                    bar,
                    held,
                    Cell::from("(cached)").style(dim()),
                    Cell::default(),
                    Cell::default(),
                    Cell::default(),
                    age,
                ]
            } else {
                vec![
                    slot,
                    st,
                    req,
                    bar,
                    held,
                    Cell::from(na(x.prompt_tokens, thousands)),
                    Cell::from(na(x.generated, |g| g.to_string())),
                    Cell::from(na(x.tok_s, |t| format!("{t:.1}"))),
                    Cell::from(ms(x.ttft_ms.map(|t| t as f64))),
                    age,
                ]
            };
            Row::new(pick(cells))
        })
        .collect();
    let all = [if groups { 5 } else { 4 }, 7, 5, 10, 5, 8, 5, 6, 7, 6];
    let widths: Vec<Constraint> = keep.iter().map(|&i| Constraint::Length(all[i])).collect();
    f.render_widget(
        Table::new(rows, widths).header(header).column_spacing(1),
        table,
    );
    let queued = s.requests.iter().filter(|r| r.state == "queued").count() as u32;
    let mut line = vec![Span::styled(
        format!("queued: {}", queued.max(s.engine.waiting)),
        if queued.max(s.engine.waiting) > 0 {
            Style::default().fg(Color::Yellow)
        } else {
            dim()
        },
    )];
    if let Some(hidden) = slots.get(shown..).filter(|h| !h.is_empty()) {
        line.push(Span::styled(format!("  {}", not_shown(hidden)), dim()));
    }
    f.render_widget(Paragraph::new(Line::from(line)), foot);
}

/// The slots in the order the panel draws them: by number where all `rows` fit, else the ones
/// worth seeing first: reading a prompt, decoding, warm, free, the longest prompt first in each
/// (a prompt's length does not change, so the rows stay put).
pub fn slots_by_need(slots: &[SlotSnap], rows: usize) -> Vec<&SlotSnap> {
    let mut out: Vec<&SlotSnap> = slots.iter().collect();
    if out.len() > rows {
        out.sort_by_key(|x| {
            let prompt = x.prompt_tokens.unwrap_or(0);
            (state_order(&x.state), std::cmp::Reverse(prompt))
        });
    }
    out
}

fn state_order(state: &str) -> usize {
    ["prefill", "decode", "warm", "queued", "free"]
        .iter()
        .position(|s| *s == state)
        .unwrap_or(5)
}

/// `+6 not shown (2 decode, 4 free)`.
pub fn not_shown(hidden: &[&SlotSnap]) -> String {
    let parts: Vec<String> = ["prefill", "decode", "warm", "free"]
        .iter()
        .filter_map(|st| {
            let n = hidden.iter().filter(|x| x.state == *st).count();
            (n > 0).then(|| format!("{n} {st}"))
        })
        .collect();
    format!("+{} not shown ({})", hidden.len(), parts.join(", "))
}

pub fn draw_requests(f: &mut Frame, area: Rect, app: &App) {
    let Some(s) = &app.snap else {
        f.render_widget(panel_block(app, Panel::Requests, "Slots".into()), area);
        return;
    };
    if !s.slots.is_empty() {
        draw_slots(f, area, app, s);
        return;
    }
    // A server without the slots view: its request rows.
    let active = s.requests.iter().filter(|r| r.state != "queued").count() as u32;
    let queued = s.requests.len() as u32 - active;
    let block = panel_block(
        app,
        Panel::Requests,
        format!("Requests ({active} active, {queued} queued)"),
    );
    let header =
        Row::new(["#", "state", "api", "prompt", "gen", "tok/s", "TTFT", "age"]).style(dim());
    let state_style = |st: &str| match st {
        "decode" => Style::default().fg(Color::Green),
        "prefill" => Style::default().fg(Color::Cyan),
        "queued" => Style::default().fg(Color::Yellow),
        _ => dim(),
    };
    let mut requests: Vec<&RequestRow> = s.requests.iter().collect();
    // The border and the header take three rows; past them, as `slots_by_need`.
    if requests.len() > usize::from(area.height.saturating_sub(3)) {
        requests.sort_by_key(|r| {
            let prompt = r.prompt_tokens.unwrap_or(0);
            (state_order(&r.state), std::cmp::Reverse(prompt))
        });
    }
    let mut rows: Vec<Row> = requests
        .into_iter()
        .map(|r| {
            Row::new(vec![
                Cell::from(r.id.to_string()),
                Cell::from(r.state.clone()).style(state_style(&r.state)),
                Cell::from(r.endpoint.clone()),
                Cell::from(na(r.prompt_tokens, |p| tokens(u64::from(p)))),
                Cell::from(r.generated.to_string()),
                Cell::from(na(r.tok_s, |t| format!("{t:.1}"))),
                Cell::from(ms(r.ttft_ms.map(|t| t as f64))),
                Cell::from(duration(r.age_ms as f64 / 1e3)),
            ])
        })
        .collect();
    let free = s.header.max_seqs.saturating_sub(active);
    for _ in 0..free.min(area.height as u32) {
        rows.push(Row::new(["", "free", "", "", "", "", "", ""]).style(dim()));
    }
    let widths = [
        Constraint::Length(5),
        Constraint::Length(7),
        Constraint::Length(11),
        Constraint::Length(6),
        Constraint::Length(5),
        Constraint::Length(6),
        Constraint::Length(8),
        Constraint::Length(6),
    ];
    f.render_widget(
        Table::new(rows, widths)
            .header(header)
            .block(block)
            .column_spacing(1),
        area,
    );
}

pub fn draw_throughput(f: &mut Frame, area: Rect, app: &App, sparklines: bool) {
    let block = panel_block(app, Panel::Throughput, "Throughput".into());
    let inner = block.inner(area);
    f.render_widget(block, area);
    let Some(s) = &app.snap else { return };
    let e = &s.engine;
    let decode = app.decode.tok_s;
    let prefill = app.prefill.tok_s;
    let decoding: Vec<f64> = s
        .requests
        .iter()
        .filter(|q| q.state == "decode")
        .filter_map(|q| q.tok_s)
        .collect();
    let per_decode =
        (!decoding.is_empty()).then(|| decoding.iter().sum::<f64>() / decoding.len() as f64);
    let per_prefill = (e.prefilling > 0).then(|| prefill / f64::from(e.prefilling));
    // `decode  123.4 tok/s  pk 150.2  max 160.0  41.1 per request`; a narrow panel drops the
    // max first, then the per-request part.
    let rate =
        |name: &'static str, color: Color, v: String, pk: String, max: String, per: String| {
            let mut spans = vec![
                Span::styled(name, Style::default().fg(color)),
                Span::raw(format!("{v} tok/s")),
                Span::styled(format!("  pk {pk}"), dim()),
            ];
            let max = Span::styled(format!("  max {max}"), Style::default().fg(MAX));
            let per = Span::raw(format!("  {per} per request"));
            let room = usize::from(inner.width).saturating_sub(Line::from(spans.clone()).width());
            if max.width() + per.width() <= room {
                spans.extend([max, per]);
            } else if per.width() <= room {
                spans.push(per);
            }
            Line::from(spans)
        };
    let lines = vec![
        rate(
            "decode  ",
            Color::Green,
            format!("{decode:>8.1}"),
            na(app.peak(PeakOf::Decode), |v| format!("{v:.1}")),
            na(app.max(PeakOf::Decode), |v| format!("{v:.1}")),
            na(per_decode, |v| format!("{v:.1}")),
        ),
        rate(
            "prefill ",
            Color::Cyan,
            format!("{prefill:>8.0}"),
            na(app.peak(PeakOf::Prefill), |v| format!("{v:.0}")),
            na(app.max(PeakOf::Prefill), |v| format!("{v:.0}")),
            na(per_prefill, |v| format!("{v:.0}")),
        ),
        Line::raw(format!(
            "active {} (prefill {}, decode {})  queued {}{}",
            e.running,
            e.prefilling,
            e.decoding,
            e.waiting,
            queue_age(e.waiting_oldest_ms)
        )),
    ];
    let text_h = (lines.len() as u16).min(inner.height);
    let [text, rest] =
        Layout::vertical([Constraint::Length(text_h), Constraint::Min(0)]).areas(inner);
    f.render_widget(Paragraph::new(lines), text);
    if !sparklines || rest.height == 0 {
        return;
    }
    let (dec60, dec10) = app.series(|p| p.decode);
    let (pre60, pre10) = app.series(|p| p.prefill);
    let rows = [
        ("dec 60s", dec60, Color::Green),
        ("dec 10m", dec10, Color::Green),
        ("pre 60s", pre60, Color::Cyan),
        ("pre 10m", pre10, Color::Cyan),
    ];
    for (i, (label, data, color)) in rows.into_iter().enumerate() {
        if i as u16 >= rest.height {
            break;
        }
        let row = Rect {
            y: rest.y + i as u16,
            height: 1,
            ..rest
        };
        let [l, spark] = Layout::horizontal([Constraint::Length(8), Constraint::Min(1)]).areas(row);
        f.render_widget(Paragraph::new(Span::styled(label, dim())), l);
        let skip = data.len().saturating_sub(spark.width as usize);
        f.render_widget(
            Sparkline::default()
                .data(data.into_iter().skip(skip))
                .style(Style::default().fg(color)),
            spark,
        );
    }
}

pub fn draw_latency(f: &mut Frame, area: Rect, app: &App) {
    let block = panel_block(app, Panel::Latency, "Latency (5 min)".into());
    let Some(s) = &app.snap else {
        f.render_widget(block, area);
        return;
    };
    let l = &s.latency;
    let lines = vec![
        Line::raw(format!(
            "TTFT p50 {:>8}  p95 {:>8}  ({} req)",
            ms(l.ttft_p50_ms),
            ms(l.ttft_p95_ms),
            l.ttft_samples
        )),
        Line::raw(format!(
            "ITL  p50 {:>8}  p95 {:>8}  ({} tok)",
            ms(l.itl_p50_ms),
            ms(l.itl_p95_ms),
            l.itl_samples
        )),
    ];
    f.render_widget(Paragraph::new(lines).block(block), area);
}

fn hw_missing(app: &App) -> Option<String> {
    let s = app.snap.as_ref()?;
    if !s.hw.sampling {
        return Some(format!(
            "hardware counters n/a: {}",
            s.hw.reason.as_deref().unwrap_or("not started")
        ));
    }
    s.gpus.is_empty().then(|| "no GPU sampled".into())
}

/// A memory dial's size in the full layout.
pub const DIAL_W: u16 = 34;
pub const DIAL_H: u16 = 12;

/// The memory dials of the full layout's row and how many fit `width` (at most half of it).
fn dials_in(app: &App, width: u16) -> (Vec<Speedo>, usize) {
    let memory = if hw_missing(app).is_some() {
        Vec::new()
    } else {
        app.memory_dials()
    };
    let fit = memory.len().min(usize::from(width / 2 / DIAL_W));
    (memory, fit)
}

/// The full layout's link and memory row in `width` and at most `max` rows: as tall as the
/// link gauges' plan (titles and two bars per link, columns when they do not fit), and as a
/// memory dial where there is one.
pub fn bandwidth_height(app: &App, width: u16, max: u16) -> u16 {
    if hw_missing(app).is_some() {
        return 4;
    }
    let links = app.links();
    let (memory, fit) = dials_in(app, width);
    let h = if links.is_empty() {
        3
    } else {
        let inner_w = width.saturating_sub(fit as u16 * DIAL_W + 2);
        let p = gauge::plan(&links, inner_w, max.saturating_sub(2));
        (p.rows() + 2).min(max.max(3))
    };
    // A dial wants DIAL_H rows; short of them it draws smaller (or as bars).
    if memory.is_empty() {
        h
    } else {
        h.max(DIAL_H.min(max.max(3)))
    }
}

/// Whether no link has anything to show: no hardware counter, and none of Legion's bytes went
/// over one since the server started (a single GB10: one memory, and no C2C counter).
pub fn links_silent(app: &App) -> bool {
    let Some(s) = &app.snap else { return false };
    let mut links = s.gpus.iter().flat_map(|g| &g.links).peekable();
    hw_missing(app).is_none()
        && s.network.is_none()
        && links.peek().is_some()
        && links.all(|l| {
            l.tx_bytes.is_none()
                && l.rx_bytes.is_none()
                && l.legion_rx_bytes + l.legion_tx_bytes == 0.0
        })
}

/// The bandwidth row's right half where the links are silent ([`links_silent`]): the memory
/// dials, and the links in what is left when that is wide enough to say why.
fn draw_silent_links(f: &mut Frame, area: Rect, app: &App) {
    const MIN_LINKS: u16 = 30;
    let memory = app.memory_dials();
    let fit = memory.len().min(usize::from(area.width / DIAL_W));
    if fit == 0 {
        draw_links(f, area, app);
        return;
    }
    let left = area.width - fit as u16 * DIAL_W;
    let left = if left < MIN_LINKS { 0 } else { left };
    let [links, dials] =
        Layout::horizontal([Constraint::Length(left), Constraint::Min(0)]).areas(area);
    if left > 0 {
        draw_links(f, links, app);
    }
    let cells = Layout::horizontal(vec![Constraint::Ratio(1, fit as u32); fit]).split(dials);
    for (d, r) in memory.iter().zip(cells.iter()) {
        d.render(f, *r, app.focus == Panel::Memory);
    }
}

/// The full layout's row: the link gauges, then the memory dials on the right.
pub fn draw_bandwidth(f: &mut Frame, area: Rect, app: &App) {
    let (memory, fit) = dials_in(app, area.width);
    let [links, dials] =
        Layout::horizontal([Constraint::Min(0), Constraint::Length(fit as u16 * DIAL_W)])
            .areas(area);
    draw_links(f, links, app);
    for (i, d) in memory.iter().take(fit).enumerate() {
        let r = Rect {
            x: dials.x + i as u16 * DIAL_W,
            width: DIAL_W,
            ..dials
        };
        d.render(f, r, app.focus == Panel::Memory);
    }
    if memory.len() > fit {
        let more = format!(" +{} more (Tab: Memory) ", memory.len() - fit);
        let r = Rect {
            x: area.x + area.width.saturating_sub(more.len() as u16 + 1),
            y: area.y + area.height.saturating_sub(1),
            width: (more.len() as u16).min(area.width),
            height: 1.min(area.height),
        };
        f.render_widget(Paragraph::new(Span::styled(more, dim())), r);
    }
}

/// The links panel: RX and TX bars per link (both layouts).
pub fn draw_links(f: &mut Frame, area: Rect, app: &App) {
    let block = panel_block(app, Panel::Links, Panel::Links.title().into());
    let inner = block.inner(area);
    f.render_widget(block, area);
    if let Some(why) = hw_missing(app) {
        f.render_widget(
            Paragraph::new(Line::styled(why, dim())).wrap(Wrap { trim: true }),
            inner,
        );
        return;
    }
    gauge::render_stack(f, inner, &app.links(), app.colors);
}

/// The memory dials as bars, for the compact layout.
pub fn draw_memory_bars(f: &mut Frame, area: Rect, app: &App) {
    let block = panel_block(app, Panel::Memory, Panel::Memory.title().into());
    let inner = block.inner(area);
    f.render_widget(block, area);
    if let Some(why) = hw_missing(app) {
        f.render_widget(
            Paragraph::new(Line::styled(why, dim())).wrap(Wrap { trim: true }),
            inner,
        );
        return;
    }
    let dials = app.memory_dials();
    let mut lines = Vec::new();
    if dials.is_empty() {
        lines.push(Line::styled(
            "no gauge: another machine's GPU needs GPM (Hopper and newer)",
            dim(),
        ));
        if let Some(s) = &app.snap {
            for g in &s.gpus {
                lines.push(Line::raw(format!(
                    "{} busy {} (time, not bandwidth)",
                    g.label(),
                    pct(g.mem_busy_pct)
                )));
            }
        }
    }
    for d in dials {
        lines.push(Line::styled(d.title.clone(), bold()));
        lines.extend(d.bar_lines(inner.width as usize));
    }
    // The first GPU's dial first: what does not fit is cut at the bottom.
    f.render_widget(Paragraph::new(lines), inner);
}

fn gib(b: u64) -> String {
    format!("{:.1}", b as f64 / (1u64 << 30) as f64)
}

/// The GPU panel's title: `GPUs`, and under tensor parallelism over machines every rank's host
/// (`GPUs  r0 gb10-a  r1 gb10-b`), `n/a` for a rank without readings.
pub fn gpus_title(s: Option<&Snapshot>) -> String {
    let mut t = String::from("GPUs");
    for r in s.map_or(&[][..], |s| &s.ranks[..]) {
        t.push_str(&format!("  r{}", r.rank));
        if !r.host.is_empty() {
            t.push_str(&format!(" {}", r.host));
        }
        if !r.hw.sampling {
            t.push_str(" n/a");
        }
    }
    t
}

/// A GPU's first cell in the GPU panel: its index, `1:0` for rank 1's GPU 0.
pub fn gpu_cell(g: &crate::dashboard::snapshot::GpuSnap) -> String {
    if g.rank > 0 {
        format!("{}:{}", g.rank, g.index)
    } else {
        g.index.to_string()
    }
}

pub fn draw_gpus(f: &mut Frame, area: Rect, app: &App) {
    let block = panel_block(app, Panel::Gpu, gpus_title(app.snap.as_ref()));
    if let Some(why) = hw_missing(app) {
        f.render_widget(
            Paragraph::new(Line::styled(why, dim()))
                .block(block)
                .wrap(Wrap { trim: true }),
            area,
        );
        return;
    }
    let Some(s) = &app.snap else {
        f.render_widget(block, area);
        return;
    };
    // `pk`: the SM utilization's and the power's 10 s peaks; `max`: their highest since the
    // dashboard started (or `r`). The third field is the drop rank: when the panel is narrow
    // the highest rank goes first (the clocks, then the maxes); rank 0 always stays.
    const COLUMNS: [(&str, u16, u8); 12] = [
        ("GPU", 3, 0),
        ("SM", 4, 0),
        ("pk", 3, 0),
        ("max", 3, 1),
        ("mem", 4, 0),
        ("VRAM GiB", 10, 0),
        ("W", 4, 0),
        ("pk", 4, 0),
        ("max", 4, 2),
        ("NUMA", 5, 3),
        ("SM MHz", 6, 4),
        ("mem MHz", 7, 5),
    ];
    let inner_w = usize::from(block.inner(area).width);
    let mut keep = [true; COLUMNS.len()];
    let width = |keep: &[bool]| {
        COLUMNS
            .iter()
            .zip(keep)
            .filter(|(_, k)| **k)
            .map(|(c, _)| usize::from(c.1) + 1)
            .sum::<usize>()
            .saturating_sub(1)
    };
    for rank in (1..=5).rev() {
        if width(&keep) <= inner_w {
            break;
        }
        for (k, c) in keep.iter_mut().zip(&COLUMNS) {
            if c.2 == rank {
                *k = false;
            }
        }
    }
    let kept = |i: usize| keep[i];
    let header = Row::new(
        COLUMNS
            .iter()
            .enumerate()
            .filter(|(i, _)| kept(*i))
            .map(|(_, c)| c.0),
    )
    .style(dim());
    let max_style = Style::default().fg(MAX);
    let rows: Vec<Row> = s
        .gpus
        .iter()
        .map(|g| {
            let vram = match (g.vram_used, g.vram_total) {
                (Some(u), Some(t)) => format!("{}/{}", gib(u), gib(t)),
                _ if g.unified => "unified".into(),
                _ => "n/a".into(),
            };
            let cells = [
                Cell::from(gpu_cell(g)),
                Cell::from(pct(g.sm_busy_pct)),
                Cell::from(na(app.peak(PeakOf::Sm(g.key())), |v| format!("{v:.0}"))).style(dim()),
                Cell::from(na(app.max(PeakOf::Sm(g.key())), |v| format!("{v:.0}")))
                    .style(max_style),
                Cell::from(pct(g.mem_busy_pct)),
                Cell::from(vram),
                Cell::from(na(g.power_w, |w| format!("{w:.0}"))),
                Cell::from(na(app.peak(PeakOf::Power(g.key())), |w| format!("{w:.0}")))
                    .style(dim()),
                Cell::from(na(app.max(PeakOf::Power(g.key())), |w| format!("{w:.0}")))
                    .style(max_style),
                Cell::from(g.numa_node.map_or("-".into(), |n| n.to_string())),
                Cell::from(na(g.sm_clock_mhz, |m| m.to_string())),
                Cell::from(na(g.mem_clock_mhz, |m| m.to_string())),
            ];
            Row::new(
                cells
                    .into_iter()
                    .enumerate()
                    .filter(|(i, _)| kept(*i))
                    .map(|(_, c)| c),
            )
        })
        .collect();
    let widths = COLUMNS
        .iter()
        .enumerate()
        .filter(|(i, _)| kept(*i))
        .map(|(_, c)| Constraint::Length(c.1));
    f.render_widget(Table::new(rows, widths).header(header).block(block), area);
}

pub fn draw_spec(f: &mut Frame, area: Rect, app: &App, sparklines: bool) {
    let block = panel_block(app, Panel::Spec, "Speculative".into());
    let inner = block.inner(area);
    f.render_widget(block, area);
    let Some(s) = &app.snap else { return };
    let h = &s.header;
    let sp = &s.engine.spec;
    if h.spec.is_empty() || h.spec == "none" {
        f.render_widget(
            Paragraph::new(Line::styled("off (no --spec)", dim())),
            inner,
        );
        return;
    }
    let live = app.rates.as_ref().and_then(|r| r.accepted_per_step);
    let total = (sp.steps > 0).then(|| sp.accepted as f64 / sp.steps as f64);
    // What the steps drafted. The policy's own depth (`mean_k`) starts at its cap before it
    // has seen a single draft.
    let drafted = app
        .rates
        .as_ref()
        .and_then(|r| r.drafted_per_step)
        .or_else(|| (sp.steps > 0).then(|| sp.drafted as f64 / sp.steps as f64));
    let positions: Vec<String> = sp
        .by_position
        .iter()
        .enumerate()
        .map(|(i, [d, a])| {
            if *d == 0 {
                format!("{}:-", i + 1)
            } else {
                format!("{}:{:.0}%", i + 1, *a as f64 * 100.0 / *d as f64)
            }
        })
        .collect();
    let mut lines = vec![
        Line::raw(format!(
            "{} depth {} (mean {})",
            h.spec,
            spec_depth(h.spec_k),
            na(drafted, |v| format!("{v:.1}"))
        )),
        Line::from(vec![
            Span::raw("accepted/step "),
            Span::styled(
                na(live, |v| format!("{v:.2}")),
                Style::default().fg(Color::Green),
            ),
            Span::raw(format!("  all {}", na(total, |v| format!("{v:.2}")))),
        ]),
        Line::raw(if positions.is_empty() {
            "by position: n/a yet".to_string()
        } else {
            format!("by position {}", positions.join(" "))
        }),
    ];
    if !sparklines || inner.height <= lines.len() as u16 {
        lines.truncate(inner.height as usize);
        f.render_widget(Paragraph::new(lines).wrap(Wrap { trim: true }), inner);
        return;
    }
    let [text, spark] =
        Layout::vertical([Constraint::Length(lines.len() as u16), Constraint::Min(1)]).areas(inner);
    f.render_widget(Paragraph::new(lines), text);
    // Accepted per step x 10, so the sparkline has steps to show.
    let (minute, _) = app.series(|p| p.accepted.unwrap_or(0.0) * 10.0);
    let skip = minute.len().saturating_sub(spark.width as usize);
    f.render_widget(
        Sparkline::default()
            .data(minute.into_iter().skip(skip))
            .style(Style::default().fg(Color::Green)),
        spark,
    );
}

pub fn draw_kv(f: &mut Frame, area: Rect, app: &App) {
    let block = panel_block(app, Panel::Kv, "KV cache".into());
    let Some(s) = &app.snap else {
        f.render_widget(block, area);
        return;
    };
    let (h, e) = (&s.header, &s.engine);
    let used = (e.kv_blocks_total > 0)
        .then(|| f64::from(e.kv_blocks_used) * 100.0 / f64::from(e.kv_blocks_total));
    let hit_rate = {
        let all = e.prompt_tokens + e.prefix_cache_hit_tokens;
        (all > 0).then(|| e.prefix_cache_hit_tokens as f64 * 100.0 / all as f64)
    };
    let lines = vec![
        Line::raw(format!(
            "VRAM {} tok  host {} tok",
            tokens(h.kv_device_tokens),
            tokens(h.kv_host_tokens)
        )),
        Line::raw(format!(
            "blocks {}/{} ({})",
            e.kv_blocks_used,
            e.kv_blocks_total,
            pct(used)
        )),
        Line::raw(format!(
            "prefix hits {} ({} tok)",
            pct(hit_rate),
            tokens(e.prefix_cache_hit_tokens)
        )),
        Line::raw(format!(
            "types {}  warm {}",
            h.kv_types.as_deref().unwrap_or("n/a"),
            na(e.warm, |w| w.to_string())
        )),
    ];
    f.render_widget(Paragraph::new(lines).block(block), area);
}

pub fn draw_moe(f: &mut Frame, area: Rect, app: &App) {
    let block = panel_block(app, Panel::Moe, "MoE experts".into());
    let Some(s) = &app.snap else {
        f.render_widget(block, area);
        return;
    };
    let (h, e) = (&s.header, &s.engine);
    if h.expert_mode.is_none() && e.expert_cache_slots == 0 {
        f.render_widget(
            Paragraph::new(Line::styled("dense model", dim())).block(block),
            area,
        );
        return;
    }
    let r = app.rates.as_ref();
    let all = e.expert_cache_hits + e.expert_cache_misses;
    let total = (all > 0).then(|| e.expert_cache_hits as f64 * 100.0 / all as f64);
    let lines = vec![
        Line::raw(format!(
            "experts {}",
            h.expert_mode.as_deref().unwrap_or("n/a")
        )),
        Line::raw(if e.expert_cache_slots > 0 {
            format!(
                "resident {} slots, {} layers",
                e.expert_cache_slots, e.expert_cache_layers
            )
        } else {
            "resident: all (no cache)".into()
        }),
        Line::raw(format!(
            "hit rate {} (all {})",
            pct(r.and_then(|r| r.expert_hit_rate).map(|v| v * 100.0)),
            pct(total)
        )),
        Line::raw(format!(
            "read {} GB/s (model)",
            gb(r.map_or(0.0, |r| r.expert_stream_gb_s))
        )),
    ];
    f.render_widget(Paragraph::new(lines).block(block), area);
}

/// The cold-tier panel: what a revive gave back from disk, and the tier's index against its cap.
/// The held/cap bar turns red at the cap, where the trim is due.
pub fn draw_conv(f: &mut Frame, area: Rect, app: &App) {
    let block = panel_block(app, Panel::Conv, "Conv tier".into());
    let Some(s) = &app.snap else {
        f.render_widget(block, area);
        return;
    };
    let Some(c) = &s.engine.conv_tier else {
        f.render_widget(
            Paragraph::new(Line::styled("tier off (--conv-disk unset)", dim())).block(block),
            area,
        );
        return;
    };
    let r = app.rates.as_ref().and_then(|r| r.conv);
    let cap_frac = (c.cap_bytes > 0).then(|| c.held_bytes as f64 / c.cap_bytes as f64);
    let over = cap_frac.is_some_and(|x| x >= 1.0);
    let all = c.state_cache_hit + c.state_cache_miss;
    let hit_rate = (all > 0).then(|| c.state_cache_hit as f64 * 100.0 / all as f64);
    let hydrated_gb = format!("{:.1}", c.bytes_hydrated as f64 / 1e9);
    let cache_held_gib = format!("{:.1}", c.state_cache_bytes as f64 / (1u64 << 30) as f64);
    let lines = vec![
        Line::from(vec![
            Span::raw("index  "),
            Span::styled(
                format!(
                    "{} / {} GiB ({})",
                    gib(c.held_bytes),
                    gib(c.cap_bytes),
                    pct(cap_frac.map(|x| x * 100.0))
                ),
                if over {
                    Style::default().fg(Color::Red).add_modifier(Modifier::BOLD)
                } else {
                    Style::default()
                },
            ),
        ]),
        Line::raw(format!(
            "revives {}  gave back {} tok ({} GB)",
            c.walks,
            tokens(c.tokens_hydrated),
            hydrated_gb
        )),
        Line::raw(format!(
            "hydrate {}  ({} / walk)",
            na(r.map(|r| r.hydrate_gb_s), |v| format!("{v:.2} GB/s")),
            na(r.and_then(|r| r.hydrate_bytes_per_walk), |v| format!(
                "{} MiB",
                (v / (1u64 << 20) as f64).round() as u64
            ))
        )),
        Line::raw(format!(
            "state cache {} (all {}), {} GiB held",
            // draw_moe's order: the interval rate first, the lifetime one in the `all` slot.
            pct(r.and_then(|r| r.state_cache_hit_rate).map(|v| v * 100.0)),
            pct(hit_rate),
            cache_held_gib
        )),
        Line::raw(format!(
            "disk {} {} {}",
            s.header.conv_disk_desc.as_deref().unwrap_or("unseen"),
            na(r.and_then(|r| r.disk_read_gb_s), |v| format!(
                "{} GB/s read",
                (v * 10.0).round() / 10.0
            )),
            na(r.and_then(|r| r.disk_write_gb_s), |v| format!(
                "{} GB/s write (whole device)",
                (v * 10.0).round() / 10.0
            ))
        )),
        Line::raw(format!(
            "chain-present {}  pending {}  fails {}/{}",
            pct((c.walks > 0).then(|| c.chains_present as f64 * 100.0 / c.walks as f64)),
            gib(c.pending_bytes) + " GiB",
            c.alloc_fails + c.upload_fails,
            c.revive_aborts
        )),
    ];
    f.render_widget(Paragraph::new(lines).block(block), area);
}

/// The step breakdown's parts: the engine thread's phases grouped as the bar shows them.
pub fn step_parts(step_us: &[(String, f64)]) -> Vec<(&'static str, f64, Color)> {
    let get = |n: &str| {
        step_us
            .iter()
            .find(|(name, _)| name == n)
            .map_or(0.0, |(_, us)| *us)
    };
    vec![
        ("step", get("exec"), Color::Green),
        ("draft+verify", get("device"), Color::Magenta),
        ("sampling", get("sample"), Color::Cyan),
        (
            "host gaps",
            get("loop") + get("plan") + get("pack") + get("finish"),
            Color::Yellow,
        ),
    ]
}

pub fn draw_steps(f: &mut Frame, area: Rect, app: &App) {
    let block = panel_block(app, Panel::Steps, "Step (engine thread, us/step)".into());
    let inner = block.inner(area);
    f.render_widget(block, area);
    let Some(r) = &app.rates else {
        return;
    };
    let parts = step_parts(&r.step_us);
    let total: f64 = parts.iter().map(|p| p.1).sum();
    if r.step_us.is_empty() || total <= 0.0 {
        f.render_widget(
            Paragraph::new(Line::styled(
                if app.snap.as_ref().is_some_and(|s| s.engine.steps > 0) {
                    "waiting for the next step to end"
                } else {
                    "n/a: no steps timed yet (the engine times them while a dashboard is attached)"
                },
                dim(),
            )),
            inner,
        );
        return;
    }
    let width = inner.width as usize;
    let mut bar = Vec::new();
    let mut legend = Vec::new();
    let mut used = 0;
    for (i, (name, us, color)) in parts.iter().enumerate() {
        let w = if i + 1 == parts.len() {
            width.saturating_sub(used)
        } else {
            ((us / total) * width as f64).round() as usize
        };
        used += w;
        bar.push(Span::styled("█".repeat(w), Style::default().fg(*color)));
        legend.push(Span::styled(
            format!("{name} {us:.0}  "),
            Style::default().fg(*color),
        ));
    }
    legend.push(Span::styled(format!("= {total:.0} us"), dim()));
    let lines = if inner.height >= 2 {
        vec![Line::from(bar), Line::from(legend)]
    } else {
        vec![Line::from(legend)]
    };
    f.render_widget(Paragraph::new(lines), inner);
}

fn level_style(level: &str) -> Style {
    match level_rank(level) {
        1 => Style::default().fg(Color::Red),
        2 => Style::default().fg(Color::Yellow),
        3 => Style::default().fg(Color::Green),
        4 => Style::default().fg(Color::Blue),
        _ => dim(),
    }
}

/// `HH:MM:SS` (UTC) of Unix milliseconds.
pub fn clock(time_ms: u64) -> String {
    let s = time_ms / 1000 % 86_400;
    format!("{:02}:{:02}:{:02}", s / 3600, s % 3600 / 60, s % 60)
}

const LEVELS: [&str; 5] = ["ERROR", "WARN", "INFO", "DEBUG", "TRACE"];

pub fn draw_logs(f: &mut Frame, area: Rect, app: &App) {
    let mut title = format!(
        "Logs [{} and up]",
        LEVELS[(app.level as usize).clamp(1, 5) - 1]
    );
    if app.searching || !app.search.is_empty() {
        title.push_str(&format!(" /{}", app.search));
        if app.searching {
            title.push('_');
        }
    }
    if app.scroll > 0 {
        title.push_str(&format!(" (scrolled {})", app.scroll));
    }
    let block = panel_block(app, Panel::Logs, title);
    let inner = block.inner(area);
    f.render_widget(block, area);
    let lines = app.visible_logs();
    let h = inner.height as usize;
    let end = lines.len().saturating_sub(app.scroll.min(lines.len()));
    let start = end.saturating_sub(h);
    let text: Vec<Line> = lines[start..end]
        .iter()
        .map(|l| {
            let target = l.target.rsplit("::").next().unwrap_or(&l.target);
            Line::from(vec![
                Span::styled(format!("{} ", clock(l.time_ms)), dim()),
                Span::styled(format!("{:<5} ", l.level), level_style(&l.level)),
                Span::styled(format!("{target}: "), dim()),
                Span::raw(l.message.clone()),
            ])
        })
        .collect();
    f.render_widget(Paragraph::new(text), inner);
}

pub fn draw_footer(f: &mut Frame, area: Rect, app: &App) {
    let keys = "q quit  p pause  r reset max  Tab panel  ? help  1-5 level  / search  l logs";
    let line = Line::from(vec![
        Span::styled(keys, dim()),
        Span::raw("  "),
        Span::styled(format!("[{}]", app.focus.title()), bold()),
    ]);
    f.render_widget(Paragraph::new(line), area);
}

/// The help screen's text: the keys, and why a value can be n/a.
pub const HELP: &[&str] = &[
    "Keys",
    "  q  quit (serve --tui: the server keeps running, plain logs)   Ctrl-C  stop",
    "  p  pause   r  reset every max   Tab / Shift-Tab  cycle panels   ?  this help",
    "  Esc  close",
    "  1-5  log level (ERROR .. TRACE)   /  search logs   l  full-screen logs",
    "  Up/Down PgUp/PgDn Home/End  scroll the logs",
    "",
    "Link bars: RX and TX each over the link's per-direction full scale, green to yellow",
    "  to orange to red with load (16 colours: green under 60%, yellow under 85%, red",
    "  above); no counter: one bar of Legion's bytes. The shaded part runs on to the",
    "  direction's peak (pk) over the last 10 s; throughput and GPU pk are the same.",
    "  The bright tick and max: the highest value since the dashboard started; it never",
    "  decays (a server restart keeps it), r resets it. Narrow panels drop max before pk.",
    "Memory dial needles: measured cyan, Legion's own bytes yellow; the red tick: the peak,",
    "  the white tick: the max.",
    "Model bytes (L) are what the steps must read, re-reads included, over the time the steps",
    "  took: not measured traffic, so they can pass a link's or the memory's speed.",
    "",
    "Why n/a",
    "  hardware panels: NVML is missing or sees no GPU (the reason shows in place).",
    "  PCIe TX/RX: NVML has no PCIe throughput counter on this GPU (GB10).",
    "  C2C TX/RX: no NVML C2C counter (GPM); the bar shows Legion's bytes.",
    "  memory gauge: measured = GPM DRAM bandwidth x peak; without GPM NVML only",
    "    reports the time memory was busy, not its bandwidth (busy 20% is not 20% of",
    "    peak), so the dial shows Legion's bytes: an estimate from what its steps read,",
    "    over the peak (bus width x memory clock). GB10: no GPM, and NVML's",
    "    memory busy reads 0 under any load (mem n/a); no CPU DRAM PMU either, so the",
    "    shared memory's traffic is not counted. The dial shows Legion's bytes only.",
    "  VRAM: unified memory (GB10) has no VRAM of its own.",
    "  quant: the model's file name does not say.",
    "  warm: an older server without the slots view (it shows its request rows instead).",
    "  step bar: attention and the TP exchange are inside `step` (no device timers).",
    "  TP net: RX/TX are Legion's own frames each way (no NIC counters); scale from the NIC speed.",
    "",
    "Access: legion top sends --admin-key (LEGION_ADMIN_KEY); a server without --admin-key",
    "  answers only callers on its own machine. The web UI's Dashboard shows the same panels.",
];

fn draw_help(f: &mut Frame, area: Rect) {
    let w = area.width.saturating_sub(4).min(92);
    let h = area.height.saturating_sub(2).min(HELP.len() as u16 + 2);
    let r = Rect {
        x: area.x + (area.width - w) / 2,
        y: area.y + (area.height - h) / 2,
        width: w,
        height: h,
    };
    f.render_widget(Clear, r);
    let lines: Vec<Line> = HELP.iter().map(|l| Line::raw(*l)).collect();
    f.render_widget(
        Paragraph::new(lines)
            .block(Block::bordered().title(Span::styled("Help", bold())))
            .alignment(Alignment::Left),
        r,
    );
}

/// The waiting queue's oldest age for the header lines: empty queue or a fresh boot says
/// nothing, a waited-on queue says how long (`s` to one decimal under a minute).
fn queue_age(ms: Option<f64>) -> String {
    match ms {
        Some(v) if v >= 100.0 && v < 60_000.0 => format!(" (wait {:.1}s)", v / 1e3),
        Some(v) if v >= 60_000.0 => format!(" (wait {:.0}m)", v / 60e3),
        _ => String::new(),
    }
}

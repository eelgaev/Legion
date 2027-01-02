//! HTTP server: OpenAI-compatible and Anthropic-compatible routes over one [`Engine`].

mod collect;
pub mod config;
pub(crate) mod convert;
pub mod error;
pub mod fair_share;
pub mod history;
mod json_body;
mod listener;
pub mod metrics;
mod middleware;
pub mod registry;
mod response_format;
mod routes;
pub mod setup;
pub mod stats;
mod steering;
mod stop;
mod tls;

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use axum::Router;

pub use config::{ServerConfig, TlsConfig};

use crate::engine::{Engine, EngineError};

/// How long a shutdown that stopped waiting gives the cut-short response bodies to send their
/// end ([`middleware::InFlight::close`]) before it drops the connections.
const CLOSE_GRACE: Duration = Duration::from_secs(1);

/// From this long after the first stop signal, another one ends the process at once. Not sooner:
/// `timeout` sends its signal twice, to the server and to its process group.
const SIGNAL_AGAIN: Duration = Duration::from_secs(1);

#[derive(Clone)]
pub struct AppState {
    pub engine: Arc<dyn Engine>,
    pub config: Arc<ServerConfig>,
    in_flight: middleware::InFlight,
    metrics: Arc<metrics::Metrics>,
    /// The live dashboard's data (`/v1/stats`, `serve --tui`; #1198).
    pub stats: Arc<stats::StatsHub>,
    /// What `/v1/setup` tells a benchmark (#1470), set once the model is loaded.
    pub setup: Arc<std::sync::OnceLock<setup::Facts>>,
    /// The control vector's default for requests that don't say (`/v1/control_vector`, #1442).
    steering: steering::SteeringDefault,
}

impl AppState {
    pub fn new(engine: Arc<dyn Engine>) -> Self {
        Self::with_config(engine, ServerConfig::default())
    }

    pub fn with_config(engine: Arc<dyn Engine>, config: ServerConfig) -> Self {
        let mut metrics = metrics::Metrics::new();
        if let Some(c) = &config.hw_counters {
            metrics.add_hw_counters(c.clone());
        }
        let metrics = Arc::new(metrics);
        let stats = Arc::new(stats::StatsHub::new(config.hw_counters.clone()));
        Self {
            // Every route sees the engine through the metering wrapper.
            engine: Arc::new(
                metrics::MeteredEngine::new(engine, metrics.clone()).with_stats(stats.clone()),
            ),
            config: Arc::new(config),
            in_flight: Default::default(),
            metrics,
            stats,
            setup: Default::default(),
            steering: Default::default(),
        }
    }

    /// The engine's models, their control vector with the default requests get now.
    fn models(&self) -> Vec<crate::engine::ModelInfo> {
        let mut models = self.engine.models();
        for m in &mut models {
            self.steering.show(m);
        }
        models
    }

    /// Maps the requested model name to an engine model id, and the name responses echo. A
    /// served-model-name alias resolves to the engine's (first) model and is echoed back as
    /// requested. With a single model loaded, any name resolves to it, so clients with
    /// hard-coded model names (e.g. Claude Code) work.
    /// The sampling defaults of the model `requested` resolves to: the operator's over the
    /// model's over OpenAI's (see [`crate::engine::sampling_defaults`]).
    pub fn sampling_defaults(
        &self,
        requested: &str,
    ) -> Result<crate::engine::sampling_defaults::SamplingDefaults, EngineError> {
        let id = self.resolve_model(requested)?.engine_id;
        let model = self
            .engine
            .models()
            .into_iter()
            .find(|m| m.id == id)
            .map(|m| m.sampling)
            .unwrap_or_default();
        Ok(crate::engine::sampling_defaults::SamplingDefaults::resolve(
            self.config.sampling_mode,
            &self.config.sampling_overrides,
            &model,
        ))
    }

    pub fn resolve_model(&self, requested: &str) -> Result<ResolvedModel, EngineError> {
        let models = self.engine.models();
        let aliased = !self.config.served_model_names.is_empty();
        let resolved = |engine_id: &str| ResolvedModel {
            engine_id: engine_id.to_string(),
            served_name: if aliased { requested } else { engine_id }.to_string(),
        };
        if models.iter().any(|m| m.id == requested) {
            return Ok(resolved(requested));
        }
        if let Some(first) = models.first()
            && self
                .config
                .served_model_names
                .iter()
                .any(|n| n == requested)
        {
            return Ok(resolved(&first.id));
        }
        match models.as_slice() {
            [only] => Ok(resolved(&only.id)),
            _ => Err(EngineError::ModelNotFound(requested.to_string())),
        }
    }
}

/// The outcome of [`AppState::resolve_model`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedModel {
    /// The engine's model id, used to run the request.
    pub engine_id: String,
    /// The name to put in the response's `model` field.
    pub served_name: String,
}

pub fn router(state: AppState) -> Router {
    middleware::apply(routes::router(&state).with_state(state.clone()), &state)
}

/// Serves until a signal, or until the engine stopped for good ([`Engine::stopped`]): an error
/// then, so that the process ends with a status that has its supervisor start it again.
pub async fn serve(addr: SocketAddr, state: AppState) -> anyhow::Result<()> {
    let engine = state.engine.clone();
    tokio::select! {
        served = listen(addr, state) => served,
        why = stop::stopped(engine) => Err(anyhow::anyhow!("the engine stopped: {why}")),
    }
}

async fn listen(addr: SocketAddr, state: AppState) -> anyhow::Result<()> {
    if let Some(config) = state.config.tls.clone() {
        return tls::serve(addr, state, config).await;
    }
    let mut stop = StopSignals::install()?;
    let listener = listener::bind(addr).await?;
    let local = axum::serve::Listener::local_addr(&listener)?;
    tracing::info!("listening on http://{}", local);
    registry::start(&state.config, local);
    let timeout = Duration::from_secs(state.config.shutdown_timeout_secs);
    let in_flight = state.in_flight.clone();
    let closing = state.in_flight.clone();
    let engine = state.engine.clone();
    let (signalled_tx, signalled_rx) = tokio::sync::oneshot::channel();
    // The peer's address, for the admin routes' loopback rule (`middleware/auth.rs`).
    let app = router(state).into_make_service_with_connect_info::<SocketAddr>();
    let server = axum::serve(listener, app).with_graceful_shutdown(async move {
        stop.recv().await;
        tracing::info!("shutting down, {} requests in flight", in_flight.count());
        stop_by(engine.as_ref(), timeout);
        let _ = signalled_tx.send(());
    });
    tokio::select! {
        result = server => result?,
        // Graceful shutdown waits for every request; past the timeout, end the bodies still
        // streaming so their responses finish properly, give them a moment, then stop waiting.
        _ = async {
            if signalled_rx.await.is_ok() {
                tokio::time::sleep(timeout).await;
                closing.close();
                tokio::time::sleep(CLOSE_GRACE).await;
            } else {
                std::future::pending::<()>().await;
            }
        } => tracing::warn!("shutdown timeout reached, dropping remaining requests"),
    }
    Ok(())
}

/// Tells the engine when the process is to be gone (a timeout past the clock's end: never).
pub(super) fn stop_by(engine: &dyn Engine, timeout: Duration) {
    if let Some(by) = std::time::Instant::now().checked_add(timeout) {
        engine.stop_by(by);
    }
}

/// SIGINT and SIGTERM, caught from [`Self::install`] on. Installed before the port opens: axum
/// waits for the signal in a task of its own, which can start after the first replies, and a signal
/// that nothing catches yet ends the process with those replies cut.
pub(super) struct StopSignals {
    int: tokio::signal::unix::Signal,
    term: tokio::signal::unix::Signal,
}

impl StopSignals {
    pub(super) fn install() -> std::io::Result<Self> {
        use tokio::signal::unix::{SignalKind, signal};
        Ok(Self {
            int: signal(SignalKind::interrupt())?,
            term: signal(SignalKind::terminate())?,
        })
    }

    /// Resolves on the first of them, also when it came before this call. From [`SIGNAL_AGAIN`]
    /// later on, the next one kills the process.
    pub(super) async fn recv(&mut self) {
        tokio::select! {
            _ = self.int.recv() => {}
            _ = self.term.recv() => {}
        }
        // tokio's handlers stay for the life of the process and would swallow every later signal.
        std::thread::spawn(|| {
            use nix::sys::signal::{SigHandler, Signal, signal};
            std::thread::sleep(SIGNAL_AGAIN);
            for s in [Signal::SIGINT, Signal::SIGTERM] {
                // SAFETY: the default action, no handler of ours runs.
                let _ = unsafe { signal(s, SigHandler::SigDfl) };
            }
        });
    }
}

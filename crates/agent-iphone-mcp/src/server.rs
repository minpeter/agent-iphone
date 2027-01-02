//! Reusable MCP JSON-RPC 2.0 stdio/HTTP server dispatching the `phone_*` tool suite
//! to `agent_iphone_core::PhoneClient`.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use serde::{Deserialize, Serialize};

tokio::task_local! {
    static CURRENT_MCP_META: Option<Value>;
}

use agent_iphone_core::{
    AndroidAdbDriver, BatchOptions, Bounds, CanvasActRequest, CanvasActionItem, CanvasLayoutMode,
    CanvasObserveOptions, CanvasOrchestrator, CanvasPlatform, CoreError, CoreResult,
    DeviceFleetRouter, ExploreOptions, FileDomain, FileTransport, FillSecretRequest,
    FleetClientFactory, FlowRunOptions, InlineImageBlock, IosCoreDeviceBackend, IosSimulatorDriver,
    LeaseKind, LockPolicy, MAX_MCP_INLINE_IMAGE_DIM, MacroRecording, MacroReplayer,
    MockPhoneBackend, ObserveOptions, PhoneAction, PhoneBackend, PhoneClient, PilotConfig,
    PilotProvider, PrivacyConfig, PrivacyRedactor, ReadOptions, RedactionRegion, RegionCrop,
    ReplEvalOptions, ScreenshotRedactionConfig, ScriptRunOptions, SecretHandle, SyslogFilter,
    WaitAuthOptions, WaitLockOptions, WaitOptions, WaitReadyOptions, call_ipc,
    current_process_identity, device_runtime_dir_for, fence_untrusted_env_enabled,
    fence_untrusted_text, find_script, is_daemon_unreachable, is_sensitive_surface_text,
    list_scripts, parse_canvas_device_specs, quickjs_api_help, redact_png_regions,
    render_privacy_curtain_png, run_script,
};
use serde_json::{Map, Value};
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::sync::{Semaphore, broadcast};

use crate::audio::{
    AudioTranscriber, AudioTranscriberConfig, DEFAULT_SILENCE_GATE_DBFS, confine_audio_path,
    server_whisper_bin_from_env, server_whisper_model_from_env, validate_silence_gate_dbfs,
    validate_whisper_language,
};
use crate::schema_compat::{
    ArgumentValidationError, CompileDiagnostic, CompileOptions, CompileResult, DecoderKind,
    SchemaProfile, compile_schema_with_options, decode_wire_arguments, normalize_integer_floats,
    sanitize_untrusted_text, strip_wire_null_optionals, validate_arguments_against_source,
    validate_catalog,
};
use crate::schemas::{
    AppsParams, AudioParams, AxParams, BatchParams, CanvasParams, ClientElicitationCaps,
    CompactControlParams, CompactDescribeParams, ConnectParams, ControlLockParams, CrashesParams,
    DevicesParams, DiagnoseParams, DndParams, DoctorParams, ElicitationError, ElicitationSchema,
    FillSecretParams, FindParams, HelpParams, ManageWorkflowsParams, McpToolDefinition,
    ObserveParams, PauseParams, PullParams, PushParams, ReadParams, RecordParams, ReplParams,
    SEP_1865_UI_PROTOCOL_VERSION, ScriptParams, SyslogParams, ToolProfile, WaitAuthParams,
    WaitParams, WaitReadyParams, build_elicitation_fallback_guidance,
    build_form_elicitation_request, build_semantic_tool_definitions, build_url_elicitation_request,
    filter_tools, tool_definition_to_json,
};
#[cfg(test)]
use crate::schemas::{build_compact_tool_definitions, build_tool_definitions};
use crate::workflows::{
    DARWIN_EVENTS_RESOURCE_URI, FrameLeaseManager, LIVE_MIRROR_RESOURCE_URI, WorkflowGroup,
    WorkflowRegistry, build_darwin_events_resource_read, build_live_mirror_resource_read,
    darwin_events_resource_descriptor, live_mirror_resource_descriptor,
    tools_list_changed_notification,
};

pub const MCP_PROTOCOL_VERSION: &str = "2024-11-05";
/// MCP protocol versions negotiated during `initialize` (newest-first preference).
pub const SUPPORTED_MCP_PROTOCOL_VERSIONS: &[&str] = &["2025-11-25", "2025-03-26", "2024-11-05"];
/// Maximum buffered SSE events retained for `Last-Event-ID` replay.
const MAX_SSE_REPLAY_HISTORY: usize = 128;

/// Monotonically sequenced event envelope delivered over Streamable HTTP `GET /mcp` SSE.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SseEventEnvelope {
    pub id: u64,
    pub event: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uri: Option<String>,
    pub data: Value,
}

/// Evaluated fail-closed Privacy Curtain state for live mirror / frame endpoints.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrivacyCurtainState {
    pub active: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    pub source: String,
}

/// Snapshot returned by [`McpServer::capture_live_mirror_snapshot`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LiveMirrorSnapshot {
    pub curtain: PrivacyCurtainState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame_base64: Option<String>,
    pub mime_type: String,
    pub lease: Value,
}
/// Concise operational guidance returned in MCP `initialize.instructions`.
pub const MCP_INSTRUCTIONS: &str = "iPhone/iPad automation via agent-iphone (iOS CoreDevice/HID, WDA, Simulator, Android ADB).\n\
- Multi-agent exclusive control lock: for multi-step flows, call `phone_control_lock(operation=\"acquire\", owner=..., reason=...)` up front and `phone_control_lock(operation=\"release\")` as soon as you finish.\n\
- Adaptive auto-lock (default `AGENT_IPHONE_LOCK_POLICY=auto`): the first interactive read/action automatically acquires a short sliding per-session lease (blocking competing threads with `CONTROL_LOCKED`) and upgrades seamlessly if you later call explicit `acquire`; it releases automatically on idle or MCP exit (with instant dead-PID reclamation on Linux `/proc`, and EOF/signal teardown + short sliding TTL on macOS/Windows).\n\
- `phone_fill_secret` never cold-auto-acquires a lock — hold an explicit or auto lease (e.g. from `phone_observe` or `phone_control_lock(acquire)`) before injecting credentials.\n\
- If any call returns `CONTROL_LOCKED`, never busy-poll — wait in the event-driven FIFO queue with `phone_control_lock(operation=\"wait\", auto_acquire=true, owner=..., reason=...)` (or `phone_wait_ready(auto_acquire=true)`).\n\
- Observe-act loop: `phone_observe` -> `phone_act` (prefer `ref`/`text`/`label` over raw coordinates) -> verify; use `phone_fill_secret` for credentials/OTP so secrets never enter tool logs.";

pub const MCP_INSTRUCTIONS_CODE: &str = "iPhone/iPad Code Mode via agent-iphone (2-tool profile: `phone_repl` + `phone_help`).\n\
- Run synchronous JS in `phone_repl`: top-level `var`/`globalThis` state persists across calls (16 MiB cap, 10m idle TTL) and auto-wipes fail-closed on taint escalation, pause/stop, lock release, or human yield.\n\
- Discover APIs lazily with `phone_help(topic=\"overview\"|\"read\"|\"act\"|\"observe\"|\"repl\"|\"guides\"|\"safety\")` or `phone.help(topic)`.\n\
- Load <400-char iOS app tips lazily with `phone_help(kind=\"app_guide\", app=\"Settings\")` or `phone.appGuide(\"Settings\")`.";

pub const MCP_INSTRUCTIONS_REPL: &str = "iPhone/iPad Single-Tool REPL via agent-iphone (`phone_repl`).\n\
- Run synchronous JS in `phone_repl`: top-level `var`/`globalThis` state persists across calls (16 MiB cap, 10m idle TTL) and auto-wipes fail-closed on taint escalation, pause/stop, lock release, or human yield.\n\
- Call `phone.help(topic?)` for runtime API docs and `phone.appGuide(appOrBundle)` for lazy <400-char iOS app micro-guides.";

tokio::task_local! {
    /// Active Streamable HTTP `Mcp-Session-Id` scoped per HTTP request so concurrent HTTP clients
    /// receive isolated derived session keys instead of colliding on `default_session_key`.
    static CURRENT_HTTP_SESSION_ID: Option<String>;
    /// Explicit caller `session_key` preserved across compact-profile wrapper helpers
    /// (`phone_describe`, `phone_control`, `phone_eval`) and extended `phone_diagnose` sub-calls.
    static CURRENT_EXPLICIT_SESSION_KEY: Option<String>;
}
/// Maximum stdio JSON-RPC line length (4 MiB, matching Streamable HTTP).
const MAX_STDIO_LINE_BYTES: usize = 4 * 1024 * 1024;
/// Maximum concurrent in-flight stdio JSON-RPC request tasks.
const MAX_STDIO_CONCURRENT_REQUESTS: usize = 64;
/// Graceful drain window for in-flight requests after stdin reaches EOF.
const STDIO_EOF_DRAIN_TIMEOUT: Duration = Duration::from_secs(5);

struct InFlightRequest {
    token: u64,
    cancelled: Arc<AtomicBool>,
    handle: tokio::task::JoinHandle<()>,
}

/// Reusable MCP server wrapping an `Arc<PhoneClient>` and multi-device `DeviceFleetRouter`
/// with optional daemon IPC routing, concurrent stdio request dispatch, and
/// `notifications/cancelled` abort support.
pub struct McpServer {
    client: Arc<PhoneClient>,
    fleet: Arc<DeviceFleetRouter>,
    tools: Vec<McpToolDefinition>,
    semantic_schemas: BTreeMap<String, Value>,
    compiled_results: BTreeMap<String, CompileResult>,
    blocked_tools: BTreeMap<String, Vec<CompileDiagnostic>>,
    workflows: WorkflowRegistry,
    frame_leases: FrameLeaseManager,
    schema_profile: SchemaProfile,
    tool_profile: ToolProfile,
    default_session_key: String,
    ephemeral_session_key: bool,
    lock_policy: LockPolicy,
    daemon_endpoint: Option<PathBuf>,
    touched_daemon_udids: std::sync::Mutex<HashSet<Option<String>>>,
    in_flight: std::sync::Mutex<HashMap<String, InFlightRequest>>,
    next_flight_token: AtomicU64,
    subscribed_resources: Arc<std::sync::Mutex<HashSet<String>>>,
    supports_resource_push: Arc<AtomicBool>,
    supports_tools_list_changed: Arc<AtomicBool>,
    fence_untrusted: bool,
    privacy_config: PrivacyConfig,
    privacy_redactor: std::sync::Mutex<PrivacyRedactor>,
    privacy_curtain_override: AtomicBool,
    privacy_curtain_reason: std::sync::Mutex<Option<String>>,
    client_elicitation: std::sync::Mutex<HashMap<String, ClientElicitationCaps>>,
    sse_tx: broadcast::Sender<SseEventEnvelope>,
    sse_history: std::sync::Mutex<VecDeque<SseEventEnvelope>>,
    next_sse_id: AtomicU64,
    next_elicitation_id: AtomicU64,
    last_ui_context: std::sync::Mutex<Option<Value>>,
}

fn next_mcp_session_key() -> String {
    static NEXT_ID: AtomicU64 = AtomicU64::new(1);
    let seq = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("mcp-{}-{nanos}-{seq}", std::process::id())
}

impl McpServer {
    pub fn new(client: Arc<PhoneClient>, tool_filter: Option<&[String]>) -> Self {
        Self::with_schema_profile(client, tool_filter, SchemaProfile::Gemini)
    }

    pub fn with_schema_profile(
        client: Arc<PhoneClient>,
        tool_filter: Option<&[String]>,
        schema_profile: SchemaProfile,
    ) -> Self {
        let tool_profile = ToolProfile::from_env_or(ToolProfile::Full);
        Self::with_profiles(client, tool_filter, schema_profile, tool_profile)
    }

    pub fn with_profiles(
        client: Arc<PhoneClient>,
        tool_filter: Option<&[String]>,
        schema_profile: SchemaProfile,
        tool_profile: ToolProfile,
    ) -> Self {
        let control_enabled = client.policy().allow_control;
        let semantic_defs = filter_tools(
            build_semantic_tool_definitions(control_enabled, tool_profile),
            tool_filter,
        );
        let mut semantic_schemas = BTreeMap::new();
        let mut compiled_results = BTreeMap::new();
        let mut blocked_tools = BTreeMap::new();
        let mut defs = Vec::with_capacity(semantic_defs.len());
        let strict_profile = matches!(
            schema_profile,
            SchemaProfile::OpenAiStrict
                | SchemaProfile::AnthropicStrict
                | SchemaProfile::DeepSeekStrict
        );
        let compile_opts = CompileOptions {
            allow_lossy_widening: !strict_profile,
        };
        for def in semantic_defs {
            let compiled =
                compile_schema_with_options(&def.input_schema, schema_profile, compile_opts);
            let Some(wire_schema) = compiled.wire_schema.clone() else {
                let codes: Vec<&str> = compiled
                    .diagnostics
                    .iter()
                    .map(|d| d.code.as_str())
                    .collect();
                tracing::warn!(
                    tool = %def.name,
                    profile = schema_profile.as_str(),
                    diagnostics = ?codes,
                    "Withholding MCP tool whose schema cannot be compiled cleanly for strict profile"
                );
                blocked_tools.insert(def.name.clone(), compiled.diagnostics.clone());
                compiled_results.insert(def.name.clone(), compiled);
                continue;
            };
            semantic_schemas.insert(def.name.clone(), def.input_schema);
            compiled_results.insert(def.name.clone(), compiled);
            defs.push(McpToolDefinition {
                name: def.name,
                description: def.description,
                input_schema: wire_schema,
            });
        }
        let violations = validate_catalog(&defs, schema_profile);
        if !violations.is_empty() {
            tracing::warn!(
                profile = schema_profile.as_str(),
                tool_profile = tool_profile.as_str(),
                count = violations.len(),
                "MCP tool schema catalog validation reported violations"
            );
        }
        let (default_session_key, ephemeral_session_key) =
            match std::env::var(agent_iphone_core::SESSION_ENV)
                .ok()
                .filter(|s| !s.trim().is_empty())
            {
                Some(explicit) => (explicit, false),
                None => (next_mcp_session_key(), true),
            };
        let base_runtime_dir = client.base_runtime_dir().to_path_buf();
        let factory_base_dir = base_runtime_dir.clone();
        let factory_parent = Arc::clone(&client);
        let factory: FleetClientFactory = Arc::new(move |requested_udid: &str| {
            let dev_dir = device_runtime_dir_for(&factory_base_dir, requested_udid)?;
            let backend: Arc<dyn PhoneBackend> = if factory_parent.backend().is_mock() {
                Arc::new(MockPhoneBackend::default())
            } else {
                match factory_parent.backend().platform() {
                    "android" => Arc::new(AndroidAdbDriver::new(Some(requested_udid.to_string()))),
                    "ios_simulator" => {
                        Arc::new(IosSimulatorDriver::new(requested_udid.to_string()))
                    }
                    "x86sim" => Arc::new(agent_iphone_core::X86SimDriver::new(Some(
                        requested_udid.to_string(),
                    ))),
                    _ => {
                        let mut cfg = factory_parent.connection_config().unwrap_or_default();
                        cfg.udid = Some(requested_udid.to_string());
                        Arc::new(IosCoreDeviceBackend::new(cfg))
                    }
                }
            };
            Ok(Arc::new(factory_parent.for_fleet_device(backend, dev_dir)))
        });
        let initial_udid = client
            .connection_config()
            .and_then(|cfg| cfg.udid)
            .map(|u| u.trim().to_string())
            .filter(|u| !u.is_empty() && u != "default");
        let fleet = Arc::new(
            DeviceFleetRouter::new(Arc::clone(&client), initial_udid)
                .with_base_runtime_dir(base_runtime_dir)
                .with_factory(factory),
        );
        let lock_policy = if client.lock_policy() == LockPolicy::Strict {
            LockPolicy::Strict
        } else {
            LockPolicy::from_env_or(LockPolicy::Auto)
        };
        let privacy_config = PrivacyConfig::default();
        let (sse_tx, _) = broadcast::channel(MAX_SSE_REPLAY_HISTORY);
        Self {
            client,
            fleet,
            tools: defs,
            semantic_schemas,
            compiled_results,
            blocked_tools,
            workflows: WorkflowRegistry::all_enabled(),
            frame_leases: FrameLeaseManager::default(),
            schema_profile,
            tool_profile,
            default_session_key,
            ephemeral_session_key,
            lock_policy,
            daemon_endpoint: None,
            touched_daemon_udids: std::sync::Mutex::new(HashSet::new()),
            in_flight: std::sync::Mutex::new(HashMap::new()),
            next_flight_token: AtomicU64::new(1),
            subscribed_resources: Arc::new(std::sync::Mutex::new(HashSet::new())),
            supports_resource_push: Arc::new(AtomicBool::new(false)),
            supports_tools_list_changed: Arc::new(AtomicBool::new(false)),
            fence_untrusted: fence_untrusted_env_enabled(),
            privacy_redactor: std::sync::Mutex::new(PrivacyRedactor::new(privacy_config.clone())),
            privacy_config,
            privacy_curtain_override: AtomicBool::new(false),
            privacy_curtain_reason: std::sync::Mutex::new(None),
            client_elicitation: std::sync::Mutex::new(HashMap::new()),
            sse_tx,
            sse_history: std::sync::Mutex::new(VecDeque::with_capacity(MAX_SSE_REPLAY_HISTORY)),
            next_sse_id: AtomicU64::new(1),
            next_elicitation_id: AtomicU64::new(1),
            last_ui_context: std::sync::Mutex::new(None),
        }
    }

    /// Enable or disable `<untrusted>...</untrusted>` prompt-injection fencing on MCP observation outputs.
    pub fn with_untrusted_fencing(mut self, enabled: bool) -> Self {
        self.fence_untrusted = enabled;
        self
    }

    /// Configure PII/NER + screenshot redaction on MCP observation outputs.
    pub fn with_privacy_config(mut self, config: PrivacyConfig) -> Self {
        self.privacy_redactor = std::sync::Mutex::new(PrivacyRedactor::new(config.clone()));
        self.privacy_config = config;
        self
    }

    /// Activate streaming resource push notifications (called by stdio `run_io` and Streamable HTTP SSE).
    pub fn enable_resource_push(&self) {
        self.supports_resource_push.store(true, Ordering::Release);
    }

    /// Whether streaming resource push (`resources/subscribe`) is active.
    pub fn supports_resource_push(&self) -> bool {
        self.supports_resource_push.load(Ordering::Acquire)
    }

    /// Manually enable or disable the fail-closed Privacy Curtain on live mirror endpoints.
    pub fn set_privacy_curtain(&self, active: bool, reason: Option<String>) {
        self.privacy_curtain_override
            .store(active, Ordering::Release);
        *self
            .privacy_curtain_reason
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = if active { reason.clone() } else { None };
        let _ = self.publish_sse_event(
            "message",
            Some(LIVE_MIRROR_RESOURCE_URI.to_string()),
            serde_json::json!({
                "jsonrpc": "2.0",
                "method": "notifications/resources/updated",
                "params": {
                    "uri": LIVE_MIRROR_RESOURCE_URI,
                    "meta": {
                        "privacy_curtain_active": active,
                        "curtain_reason": reason,
                    }
                }
            }),
        );
    }

    /// Evaluate the fail-closed Privacy Curtain state for live mirror / frame endpoints.
    ///
    /// Fails closed (returns `active = true`) whenever manual curtain override is enabled,
    /// human takeover pause is active, emergency stop is active, the screen is locked, or
    /// any provided/observed surface text indicates a password/auth/OTP/payment surface.
    pub async fn evaluate_privacy_curtain(
        &self,
        surface_hint: Option<&str>,
    ) -> PrivacyCurtainState {
        if self.privacy_curtain_override.load(Ordering::Acquire) {
            let reason = self
                .privacy_curtain_reason
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone()
                .unwrap_or_else(|| "Privacy curtain manually enabled".to_string());
            return PrivacyCurtainState {
                active: true,
                reason: Some(reason),
                source: "manual_override".to_string(),
            };
        }
        let (paused, pause_reason) = self.client.policy().is_paused();
        if paused {
            return PrivacyCurtainState {
                active: true,
                reason: Some(
                    pause_reason.unwrap_or_else(|| "Control paused for human takeover".to_string()),
                ),
                source: "paused_by_human".to_string(),
            };
        }
        if self.client.estop_status().ok().is_some_and(|st| st.active) {
            return PrivacyCurtainState {
                active: true,
                reason: Some("Emergency stop active".to_string()),
                source: "estop".to_string(),
            };
        }
        if let Some(hint) = surface_hint
            && is_sensitive_surface_text(hint)
        {
            return PrivacyCurtainState {
                active: true,
                reason: Some("Sensitive authentication or credential surface detected".to_string()),
                source: "sensitive_surface".to_string(),
            };
        }
        if let Ok(status) = Box::pin(self.client.status()).await {
            if status.get("locked").and_then(Value::as_bool) == Some(true)
                || status.get("passcode_locked").and_then(Value::as_bool) == Some(true)
            {
                return PrivacyCurtainState {
                    active: true,
                    reason: Some("Device screen is locked".to_string()),
                    source: "device_locked".to_string(),
                };
            }
            for key in [
                "foreground_app",
                "foreground_bundle_id",
                "screen_title",
                "alert",
            ] {
                if let Some(text) = status.get(key).and_then(Value::as_str)
                    && is_sensitive_surface_text(text)
                {
                    return PrivacyCurtainState {
                        active: true,
                        reason: Some(format!("Sensitive foreground surface detected ({key})")),
                        source: "sensitive_foreground".to_string(),
                    };
                }
            }
        }
        PrivacyCurtainState {
            active: false,
            reason: None,
            source: "clear".to_string(),
        }
    }

    /// Capture a live-mirror snapshot with fail-closed Privacy Curtain enforcement.
    ///
    /// When the Privacy Curtain is active, zero source pixels are captured or transmitted;
    /// instead a synthetic blank curtain PNG is rendered locally.
    pub async fn capture_live_mirror_snapshot(
        &self,
        surface_hint: Option<&str>,
    ) -> LiveMirrorSnapshot {
        let lease = self.frame_leases.acquire_or_renew();
        let curtain = self.evaluate_privacy_curtain(surface_hint).await;
        if curtain.active {
            let curtain_b64 = render_privacy_curtain_png(360, 640)
                .ok()
                .map(|bytes| BASE64_STANDARD.encode(bytes));
            return LiveMirrorSnapshot {
                curtain,
                frame_base64: curtain_b64,
                mime_type: "image/png".to_string(),
                lease: lease.to_json(),
            };
        }
        let opts = ObserveOptions {
            elements_mode: Some("none".into()),
            include_image: true,
            image_format: Some("jpeg".into()),
            image_quality: Some(70),
            max_dim: Some(640),
            ..Default::default()
        };
        let (frame_b64, mime) = match self.client.observe(&opts).await {
            Ok(obs) => match obs.inline_image {
                Some(img) => (Some(img.data), img.mime_type),
                None => (None, "image/jpeg".to_string()),
            },
            Err(_) => (None, "image/jpeg".to_string()),
        };
        LiveMirrorSnapshot {
            curtain,
            frame_base64: frame_b64,
            mime_type: mime,
            lease: lease.to_json(),
        }
    }

    /// Publish an SSE event to live subscribers and append it to the bounded replay history.
    pub fn publish_sse_event(
        &self,
        event: impl Into<String>,
        uri: Option<String>,
        data: Value,
    ) -> SseEventEnvelope {
        let id = self.next_sse_id.fetch_add(1, Ordering::Relaxed);
        let env = SseEventEnvelope {
            id,
            event: event.into(),
            uri,
            data,
        };
        {
            let mut history = self.sse_history.lock().unwrap_or_else(|e| e.into_inner());
            while history.len() >= MAX_SSE_REPLAY_HISTORY {
                history.pop_front();
            }
            history.push_back(env.clone());
        }
        let _ = self.sse_tx.send(env.clone());
        env
    }

    /// Subscribe to live SSE events broadcast by this MCP server.
    pub fn subscribe_sse_events(&self) -> broadcast::Receiver<SseEventEnvelope> {
        self.sse_tx.subscribe()
    }

    /// Return all buffered SSE events whose `id` is strictly greater than `last_event_id`.
    pub fn replay_sse_events_since(&self, last_event_id: u64) -> Vec<SseEventEnvelope> {
        self.sse_history
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|ev| ev.id > last_event_id)
            .cloned()
            .collect()
    }

    /// Return the currently subscribed MCP resource URIs (sorted deterministically).
    pub fn subscribed_resource_uris(&self) -> Vec<String> {
        let mut uris: Vec<String> = self
            .subscribed_resources
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .cloned()
            .collect();
        uris.sort();
        uris
    }

    /// Return the client-advertised MCP Elicitation capabilities for `session_key` (or `"default"`).
    pub fn client_elicitation_caps(&self, session_key: Option<&str>) -> ClientElicitationCaps {
        let key = session_key
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("default");
        let guard = self
            .client_elicitation
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        guard
            .get(key)
            .copied()
            .or_else(|| guard.get("default").copied())
            .unwrap_or_default()
    }

    /// Build a form-mode `elicitation/create` request when the client supports form elicitation,
    /// or return structured fallback guidance (`ApprovalCard` / `phone_wait_auth`) when unsupported.
    pub fn build_elicitation_form_or_fallback(
        &self,
        session_key: Option<&str>,
        message: &str,
        schema: &ElicitationSchema,
    ) -> Result<Value, ElicitationError> {
        // Always validate schema first so sensitive fields (PIN/OTP/passcode) are refused even on fallback.
        schema.validate()?;
        let caps = self.client_elicitation_caps(session_key);
        if caps.form {
            let seq = self.next_elicitation_id.fetch_add(1, Ordering::Relaxed);
            build_form_elicitation_request(
                serde_json::json!(format!("elicit-form-{seq}")),
                message,
                schema,
                caps,
            )
        } else {
            Ok(build_elicitation_fallback_guidance(
                "form",
                message,
                "phone_wait_auth",
            ))
        }
    }

    /// Build a URL-mode `elicitation/create` request when the client supports URL elicitation,
    /// or return structured fallback guidance (`phone_wait_auth`) when unsupported.
    pub fn build_elicitation_url_or_fallback(
        &self,
        session_key: Option<&str>,
        message: &str,
        url: &str,
    ) -> Result<Value, ElicitationError> {
        let caps = self.client_elicitation_caps(session_key);
        if caps.url {
            let seq = self.next_elicitation_id.fetch_add(1, Ordering::Relaxed);
            let elicit_id = format!("elicit-url-{seq}");
            build_url_elicitation_request(
                serde_json::json!(elicit_id.clone()),
                message,
                url,
                &elicit_id,
                caps,
            )
        } else {
            Ok(build_elicitation_fallback_guidance(
                "url",
                message,
                "phone_wait_auth",
            ))
        }
    }

    /// Return the most recent SEP-1865 click-to-context payload sent via `ui/update-model-context`.
    pub fn last_ui_context(&self) -> Option<Value> {
        self.last_ui_context
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Replace the multi-device [`DeviceFleetRouter`] used for per-UDID concurrent tool routing.
    pub fn with_fleet_router(mut self, fleet: Arc<DeviceFleetRouter>) -> Self {
        self.fleet = fleet;
        self
    }

    /// Access the active multi-device [`DeviceFleetRouter`].
    pub fn fleet(&self) -> &Arc<DeviceFleetRouter> {
        &self.fleet
    }

    /// Route eligible MCP tool calls through the running local daemon IPC endpoint,
    /// falling back to direct in-process `PhoneClient` execution only if the daemon is unreachable.
    pub fn with_daemon_endpoint(mut self, endpoint: PathBuf) -> Self {
        self.daemon_endpoint = Some(endpoint);
        self
    }

    /// Optionally configure a daemon IPC endpoint for tool routing.
    pub fn with_optional_daemon_endpoint(mut self, endpoint: Option<PathBuf>) -> Self {
        self.daemon_endpoint = endpoint;
        self
    }

    /// Override the default per-process `session_key` attached when callers omit `session_key`.
    pub fn with_default_session_key(mut self, session_key: impl Into<String>) -> Self {
        self.default_session_key = session_key.into();
        self
    }

    pub fn default_session_key(&self) -> &str {
        &self.default_session_key
    }

    pub fn daemon_endpoint(&self) -> Option<&Path> {
        self.daemon_endpoint.as_deref()
    }

    /// Configure the unheld control-lock admission policy for this MCP server (`auto`, `strict`, `advisory`).
    /// Monotonically clamps against the underlying `PhoneClient`'s lock policy (`Strict > Auto > Advisory`).
    pub fn with_lock_policy(mut self, policy: LockPolicy) -> Self {
        self.lock_policy = self.client.lock_policy().max_strictness(policy);
        self
    }

    pub fn lock_policy(&self) -> LockPolicy {
        self.lock_policy
    }

    fn http_derived_session_key(&self, http_session_id: &str) -> String {
        format!(
            "{}:http:{}",
            self.default_session_key,
            http_session_id.trim()
        )
    }

    fn resolve_session_key(&self, explicit: Option<String>) -> Option<String> {
        if let Some(sk) = explicit.filter(|s| !s.trim().is_empty()) {
            return Some(sk);
        }
        if let Ok(Some(sk)) = CURRENT_EXPLICIT_SESSION_KEY.try_with(Clone::clone)
            && !sk.trim().is_empty()
        {
            return Some(sk);
        }
        if let Ok(Some(http_sid)) = CURRENT_HTTP_SESSION_ID.try_with(Clone::clone)
            && !http_sid.trim().is_empty()
        {
            return Some(self.http_derived_session_key(&http_sid));
        }
        Some(self.default_session_key.clone())
    }

    /// Release any control lock held by an evicted or deleted Streamable HTTP MCP session.
    pub async fn release_http_session_lock(&self, http_session_id: &str) {
        if !self.client.policy().allow_control || http_session_id.trim().is_empty() {
            return;
        }
        let derived_key = self.http_derived_session_key(http_session_id);
        self.release_session_key_lock(&derived_key).await;
    }

    async fn release_session_key_lock(&self, session_key: &str) {
        if !self.client.policy().allow_control || session_key.trim().is_empty() {
            return;
        }
        if let Some(endpoint) = self.daemon_endpoint.as_ref() {
            let mut udids: Vec<Option<String>> = self
                .touched_daemon_udids
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .cloned()
                .collect();
            if udids.is_empty() {
                udids.push(None);
            }
            for udid in udids {
                let mut rel = serde_json::json!({
                    "operation": "release",
                    "session_key": session_key,
                    "end_keep_awake": true,
                });
                if let Some(u) = udid {
                    rel.as_object_mut()
                        .unwrap()
                        .insert("udid".into(), Value::String(u));
                }
                let _ = agent_iphone_core::call_ipc_with_timeout(
                    endpoint,
                    "control_lock",
                    rel,
                    Duration::from_secs(2),
                )
                .await;
            }
        }
        let _ = tokio::time::timeout(
            Duration::from_secs(2),
            self.fleet.teardown_all_on_process_exit(Some(session_key)),
        )
        .await;
    }

    pub const fn schema_profile(&self) -> SchemaProfile {
        self.schema_profile
    }

    pub const fn tool_profile(&self) -> ToolProfile {
        self.tool_profile
    }

    pub fn tools(&self) -> &[McpToolDefinition] {
        &self.tools
    }

    /// Return the currently active tool definitions filtered by [`WorkflowRegistry`].
    pub fn active_tools(&self) -> Vec<McpToolDefinition> {
        self.workflows.filter_definitions(&self.tools)
    }

    /// Return the Layer-1 semantic source schema for `tool_name`, if registered.
    pub fn semantic_schema(&self, tool_name: &str) -> Option<&Value> {
        self.semantic_schemas.get(tool_name)
    }

    /// Return the Layer-3 [`CompileResult`] for `tool_name`, if registered.
    pub fn compiled_schema(&self, tool_name: &str) -> Option<&CompileResult> {
        self.compiled_results.get(tool_name)
    }

    /// Return tools withheld because their schemas failed closed under the active strict profile.
    pub fn blocked_tools(&self) -> &BTreeMap<String, Vec<CompileDiagnostic>> {
        &self.blocked_tools
    }

    /// Layer-4 decode + runtime semantic validation for incoming `tools/call` arguments.
    ///
    /// Decodes reversible wire encodings (such as `OpenAiStrict` `null-sentinel-to-missing`),
    /// strips non-strict wire `null`s on optional non-nullable fields for wire compatibility,
    /// validates strictly against the tool's Layer-1 semantic source contract, and normalizes
    /// whole-number JSON floats (e.g. `720.0`) to exact JSON integers for typed serde handlers.
    pub fn validate_tool_arguments(
        &self,
        name: &str,
        args: &Value,
    ) -> Result<Value, Box<ArgumentValidationError>> {
        let Some(source_schema) = self.semantic_schemas.get(name) else {
            return Err(Box::new(ArgumentValidationError {
                code: "UNKNOWN_TOOL".to_owned(),
                path: "$".to_owned(),
                message: format!(
                    "Tool '{}' is not registered on this server",
                    sanitize_untrusted_text(name, 40)
                ),
                retryable: false,
                retry_hint: "Call tools/list to inspect available tool names.".to_owned(),
                allowed_values: Some(self.active_tools().into_iter().map(|t| t.name).collect()),
            }));
        };

        let decoded = match self.compiled_results.get(name) {
            Some(compiled) if compiled.decoder == DecoderKind::NullSentinelToMissing => {
                decode_wire_arguments(args, compiled)
            }
            _ => strip_wire_null_optionals(source_schema, args),
        };

        validate_arguments_against_source(name, source_schema, &decoded)?;
        Ok(normalize_integer_floats(source_schema, &decoded))
    }

    /// Access the dynamic workflow registry.
    pub fn workflows(&self) -> &WorkflowRegistry {
        &self.workflows
    }

    /// Access the 5-second frame lease manager for the `ui://agent-iphone/live-mirror` sidebar.
    pub fn frame_leases(&self) -> &FrameLeaseManager {
        &self.frame_leases
    }

    /// Cancel an in-flight JSON-RPC request by its MCP `requestId` (`notifications/cancelled`).
    pub fn cancel_request(&self, request_id: &Value) -> bool {
        let key = canonical_request_id(request_id);
        let entry = self.in_flight.lock().unwrap().remove(&key);
        if let Some(entry) = entry {
            entry.cancelled.store(true, Ordering::Release);
            entry.handle.abort();
            true
        } else {
            false
        }
    }

    fn abort_all_in_flight(&self) {
        let entries: Vec<InFlightRequest> = {
            let mut map = self.in_flight.lock().unwrap();
            map.drain().map(|(_, v)| v).collect()
        };
        for entry in entries {
            entry.cancelled.store(true, Ordering::Release);
            entry.handle.abort();
        }
    }

    async fn drain_in_flight_gracefully(&self, grace_timeout: Duration) {
        let entries: Vec<InFlightRequest> = {
            let mut map = self.in_flight.lock().unwrap();
            map.drain().map(|(_, v)| v).collect()
        };
        if entries.is_empty() {
            return;
        }
        let deadline = tokio::time::Instant::now() + grace_timeout;
        for entry in entries {
            let mut handle = entry.handle;
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() {
                entry.cancelled.store(true, Ordering::Release);
                handle.abort();
                continue;
            }
            if tokio::time::timeout(remaining, &mut handle).await.is_err() {
                entry.cancelled.store(true, Ordering::Release);
                handle.abort();
            }
        }
    }

    /// Spawn the fleet-wide idle `DisplayService`/virtual-HID watchdog (`AGENT_IPHONE_IDLE_STREAM_TIMEOUT`,
    /// default 45s) for this MCP server so iOS Camera, Face ID, and software keyboard recover
    /// automatically during idle pauses even when running in-process without a separate daemon.
    pub fn spawn_idle_watchdog(&self) -> tokio::task::JoinHandle<()> {
        let daemon_cfg = agent_iphone_core::DaemonConfig::from_env();
        self.fleet.spawn_idle_watchdog(
            daemon_cfg.idle_stream_timeout_s,
            daemon_cfg.idle_keep_awake_timeout_s,
        )
    }

    /// Best-effort bounded teardown invoked when the MCP server exits (stdin EOF, `SIGINT`,
    /// `SIGTERM`, or `SIGHUP`): aborts in-flight tool tasks, releases any control lock held under
    /// this process's auto-generated ephemeral `mcp-<pid>-...` session key, and puts all active
    /// in-process `DisplayService` streams and keep-awake tasks to sleep.
    pub async fn teardown_on_shutdown(&self) {
        self.abort_all_in_flight();
        let ephemeral_key = (self.ephemeral_session_key && self.client.policy().allow_control)
            .then_some(self.default_session_key.as_str());
        if let (Some(sk), Some(endpoint)) = (ephemeral_key, self.daemon_endpoint.as_ref()) {
            let mut udids: Vec<Option<String>> = self
                .touched_daemon_udids
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .cloned()
                .collect();
            if udids.is_empty() {
                udids.push(None);
            }
            for udid in udids {
                let mut rel = serde_json::json!({
                    "operation": "release",
                    "session_key": sk,
                    "end_keep_awake": true,
                });
                if let Some(u) = udid {
                    rel.as_object_mut()
                        .unwrap()
                        .insert("udid".into(), Value::String(u));
                }
                let _ = agent_iphone_core::call_ipc_with_timeout(
                    endpoint,
                    "control_lock",
                    rel,
                    Duration::from_secs(2),
                )
                .await;
            }
        }
        let _ = tokio::time::timeout(
            Duration::from_secs(3),
            self.fleet.teardown_all_on_process_exit(ephemeral_key),
        )
        .await;
        self.fleet.finalize_trajectories_on_shutdown();
    }

    /// Run the concurrent JSON-RPC 2.0 MCP server loop over stdin/stdout until EOF or a process
    /// termination signal (`SIGINT`, `SIGTERM`, `SIGHUP`), tearing down any active `DisplayService`
    /// stream and ephemeral control lock cleanly before exit.
    ///
    /// Every request is dispatched in its own Tokio task so a slow device RPC or long-lived
    /// `phone_control_lock(wait)` / `phone_wait_ready` call never blocks `ping`,
    /// `phone_capabilities`, `phone_control_lock(status/release)`, or `notifications/cancelled`.
    pub async fn run_stdio(self: Arc<Self>) -> std::io::Result<()> {
        self.register_agent_pid_guard();
        let srv_for_io = Arc::clone(&self);
        tokio::select! {
            res = srv_for_io.run_io(tokio::io::stdin(), tokio::io::stdout()) => res,
            _ = agent_iphone_core::wait_for_shutdown_signal() => {
                self.teardown_on_shutdown().await;
                Ok(())
            }
        }
    }

    /// Record this MCP server PID (and any non-shell parent AI agent host PID) in
    /// `<runtime_dir>/active_agent_pids.json` (`0600`) so `env -i` subprocesses cannot self-approve/resume.
    pub fn register_agent_pid_guard(&self) {
        let _ = agent_iphone_core::register_active_agent_pids_in_dir(
            &self.runtime_dir(),
            std::process::id(),
        );
    }

    /// Run the concurrent JSON-RPC 2.0 MCP server loop over arbitrary async streams (also used
    /// by integration tests with in-memory `tokio::io::duplex` pipes).
    pub async fn run_io<R, W>(self: Arc<Self>, reader: R, writer: W) -> std::io::Result<()>
    where
        R: AsyncRead + Unpin,
        W: AsyncWrite + Send + Unpin + 'static,
    {
        struct AbortOnDrop(tokio::task::JoinHandle<()>);
        impl Drop for AbortOnDrop {
            fn drop(&mut self) {
                self.0.abort();
            }
        }

        self.supports_resource_push.store(true, Ordering::Release);
        self.supports_tools_list_changed
            .store(true, Ordering::Release);
        let _watchdog = AbortOnDrop(self.spawn_idle_watchdog());
        let writer = Arc::new(tokio::sync::Mutex::new(writer));
        let initial_push_rx = self.client.subscribe_push_events().await;
        let _push_task = AbortOnDrop({
            let weak_server = Arc::downgrade(&self);
            let writer_for_push = Arc::clone(&writer);
            tokio::spawn(async move {
                let mut push_rx = initial_push_rx;
                loop {
                    let Some(server) = weak_server.upgrade() else {
                        break;
                    };
                    if push_rx.is_none() {
                        push_rx = server.client.subscribe_push_events().await;
                        if push_rx.is_none() {
                            drop(server);
                            tokio::time::sleep(Duration::from_millis(500)).await;
                            continue;
                        }
                    }
                    drop(server);
                    let recv_res = match push_rx.as_mut() {
                        Some(rx) => rx.recv().await,
                        None => continue,
                    };
                    match recv_res {
                        Ok(ev) => {
                            let Some(server) = weak_server.upgrade() else {
                                break;
                            };
                            let mut uris: Vec<String> = {
                                let guard = server.subscribed_resources.lock().unwrap();
                                guard.iter().cloned().collect()
                            };
                            uris.sort();
                            for uri in uris {
                                if uri == LIVE_MIRROR_RESOURCE_URI
                                    && !server.frame_leases.is_leased()
                                {
                                    continue;
                                }
                                let notif = serde_json::json!({
                                    "jsonrpc": "2.0",
                                    "method": "notifications/resources/updated",
                                    "params": {
                                        "uri": uri,
                                        "meta": {
                                            "notification": ev.notification,
                                            "seq": ev.seq,
                                            "stateValue": ev.state_value,
                                        }
                                    }
                                });
                                let _ = server.publish_sse_event(
                                    "message",
                                    Some(uri.clone()),
                                    notif.clone(),
                                );
                                if write_json_line(&writer_for_push, &notif).await.is_err() {
                                    return;
                                }
                            }
                        }
                        Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                        Err(tokio::sync::broadcast::error::RecvError::Closed) => {
                            push_rx = None;
                            tokio::time::sleep(Duration::from_millis(500)).await;
                        }
                    }
                }
            })
        });

        let mut buf_reader = BufReader::new(reader);
        let concurrency_sem = Arc::new(Semaphore::new(MAX_STDIO_CONCURRENT_REQUESTS));

        let loop_res: std::io::Result<()> = async {
            loop {
                let mut line = String::new();
                let limit = (MAX_STDIO_LINE_BYTES as u64).saturating_add(1);
                let read = (&mut buf_reader).take(limit).read_line(&mut line).await?;
                if read == 0 {
                    break;
                }
                if read > MAX_STDIO_LINE_BYTES
                    || (!line.ends_with('\n') && read >= MAX_STDIO_LINE_BYTES)
                {
                    // Drain any remainder of the oversized line up to '\n' or EOF without buffering it.
                    if !line.ends_with('\n') {
                        let mut sink = Vec::new();
                        loop {
                            sink.clear();
                            let skipped = (&mut buf_reader)
                                .take(64 * 1024)
                                .read_until(b'\n', &mut sink)
                                .await?;
                            if skipped == 0 || sink.last() == Some(&b'\n') {
                                break;
                            }
                        }
                    }
                    let err_resp = serde_json::json!({
                        "jsonrpc": "2.0",
                        "id": Value::Null,
                        "error": {
                            "code": -32600,
                            "message": format!("Invalid Request: JSON-RPC line exceeds maximum size of {MAX_STDIO_LINE_BYTES} bytes")
                        }
                    });
                    write_json_line(&writer, &err_resp).await?;
                    continue;
                }

                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }

                let parsed: Value = match serde_json::from_str(trimmed) {
                    Ok(v) => v,
                    Err(err) => {
                        let err_resp = serde_json::json!({
                            "jsonrpc": "2.0",
                            "id": Value::Null,
                            "error": { "code": -32700, "message": format!("Parse error: {err}") }
                        });
                        write_json_line(&writer, &err_resp).await?;
                        continue;
                    }
                };

                if let Value::Array(items) = parsed {
                    if items.is_empty() {
                        let err_resp = serde_json::json!({
                            "jsonrpc": "2.0",
                            "id": Value::Null,
                            "error": { "code": -32600, "message": "Invalid Request: empty batch" }
                        });
                        write_json_line(&writer, &err_resp).await?;
                        continue;
                    }
                    let permit = match Arc::clone(&concurrency_sem).acquire_owned().await {
                        Ok(p) => p,
                        Err(_) => break,
                    };
                    let token = self.next_flight_token.fetch_add(1, Ordering::Relaxed);
                    let batch_key = format!("batch:{token}");
                    let cancelled = Arc::new(AtomicBool::new(false));
                    let mut map = self.in_flight.lock().unwrap();
                    let server = Arc::clone(&self);
                    let writer_clone = Arc::clone(&writer);
                    let key_for_task = batch_key.clone();
                    let cancelled_for_task = Arc::clone(&cancelled);
                    let handle = tokio::spawn(Box::pin(async move {
                        let _permit = permit;
                        let mut responses = Vec::new();
                        let mut emit_list_changed = false;
                        for item in items {
                            match validate_jsonrpc_object(&item) {
                                Err(err_obj) => responses.push(err_obj),
                                Ok((None, method, params)) => {
                                    if method == "notifications/cancelled"
                                        && let Some(cancel_id) = params
                                            .get("requestId")
                                            .or_else(|| params.get("request_id"))
                                    {
                                        server.cancel_request(cancel_id);
                                    }
                                }
                                Ok((Some(req_id), method, params)) => {
                                    let called_tool = if method == "tools/call" {
                                        params
                                            .get("name")
                                            .and_then(Value::as_str)
                                            .map(ToString::to_string)
                                    } else {
                                        None
                                    };
                                    let resp = Box::pin(
                                        server.handle_parsed_request(req_id, &method, params),
                                    )
                                    .await;
                                    if should_emit_tools_list_changed(
                                        &method,
                                        called_tool.as_deref(),
                                        &resp,
                                    ) {
                                        emit_list_changed = true;
                                    }
                                    responses.push(resp);
                                }
                            }
                        }
                        let should_write = {
                            let mut guard = server.in_flight.lock().unwrap();
                            let was_cancelled = cancelled_for_task.load(Ordering::Acquire);
                            if guard.get(&key_for_task).is_some_and(|e| e.token == token) {
                                guard.remove(&key_for_task);
                            }
                            !was_cancelled
                        };
                        if should_write && !responses.is_empty() {
                            let _ = write_json_line(&writer_clone, &Value::Array(responses)).await;
                            if emit_list_changed {
                                let _ = write_json_line(
                                    &writer_clone,
                                    &tools_list_changed_notification(),
                                )
                                .await;
                            }
                        }
                    }));
                    map.insert(
                        batch_key,
                        InFlightRequest {
                            token,
                            cancelled,
                            handle,
                        },
                    );
                    continue;
                }

                let (id, method, params) = match validate_jsonrpc_object(&parsed) {
                    Ok(valid) => valid,
                    Err(err_resp) => {
                        write_json_line(&writer, &err_resp).await?;
                        continue;
                    }
                };

                let Some(req_id) = id else {
                    // JSON-RPC notification (no response expected).
                    if method == "notifications/cancelled"
                        && let Some(cancel_id) =
                            params.get("requestId").or_else(|| params.get("request_id"))
                    {
                        self.cancel_request(cancel_id);
                    }
                    continue;
                };

                let permit = match Arc::clone(&concurrency_sem).acquire_owned().await {
                    Ok(p) => p,
                    Err(_) => break,
                };
                let key = canonical_request_id(&req_id);
                let token = self.next_flight_token.fetch_add(1, Ordering::Relaxed);
                let cancelled = Arc::new(AtomicBool::new(false));
                let called_tool = if method == "tools/call" {
                    params
                        .get("name")
                        .and_then(Value::as_str)
                        .map(ToString::to_string)
                } else {
                    None
                };

                // Hold the short synchronous map lock across `tokio::spawn` + insert so a fast task
                // can never race ahead of registration before `finish_in_flight` runs.
                let mut map = self.in_flight.lock().unwrap();
                let server = Arc::clone(&self);
                let writer_clone = Arc::clone(&writer);
                let key_for_task = key.clone();
                let cancelled_for_task = Arc::clone(&cancelled);
                let handle = tokio::spawn(Box::pin(async move {
                    let _permit = permit;
                    let resp =
                        Box::pin(server.handle_parsed_request(req_id, &method, params)).await;
                    let should_write = {
                        let mut guard = server.in_flight.lock().unwrap();
                        let was_cancelled = cancelled_for_task.load(Ordering::Acquire);
                        if guard.get(&key_for_task).is_some_and(|e| e.token == token) {
                            guard.remove(&key_for_task);
                        }
                        !was_cancelled
                    };
                    if should_write {
                        let _ = write_json_line(&writer_clone, &resp).await;
                        if should_emit_tools_list_changed(&method, called_tool.as_deref(), &resp) {
                            let _ =
                                write_json_line(&writer_clone, &tools_list_changed_notification())
                                    .await;
                        }
                    }
                }));
                if let Some(prev) = map.insert(
                    key,
                    InFlightRequest {
                        token,
                        cancelled,
                        handle,
                    },
                ) {
                    prev.cancelled.store(true, Ordering::Release);
                    prev.handle.abort();
                }
            }
            Ok(())
        }
        .await;

        // On graceful stdin EOF, allow already-dispatched in-flight tasks to finish writing
        // their responses within a bounded grace timeout before teardown.
        self.drain_in_flight_gracefully(STDIO_EOF_DRAIN_TIMEOUT)
            .await;

        drop(_push_task);
        drop(_watchdog);
        self.teardown_on_shutdown().await;
        loop_res
    }

    /// Process a single JSON-RPC 2.0 request line (or batch). Returns `None` for notifications.
    /// Handle a single JSON-RPC line scoped to a Streamable HTTP `Mcp-Session-Id` so each HTTP
    /// client receives an isolated derived session key for control-lock enforcement.
    pub async fn handle_json_line_for_session(
        &self,
        line: &str,
        http_session_id: Option<&str>,
    ) -> Option<Value> {
        let sid = http_session_id
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        CURRENT_HTTP_SESSION_ID
            .scope(sid, self.handle_json_line(line))
            .await
    }

    pub async fn handle_json_line(&self, line: &str) -> Option<Value> {
        let req: Value = match serde_json::from_str(line) {
            Ok(v) => v,
            Err(err) => {
                return Some(serde_json::json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": { "code": -32700, "message": format!("Parse error: {err}") }
                }));
            }
        };

        if let Value::Array(items) = req {
            if items.is_empty() {
                return Some(serde_json::json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": { "code": -32600, "message": "Invalid Request: empty batch" }
                }));
            }
            let mut responses = Vec::new();
            for item in items {
                match validate_jsonrpc_object(&item) {
                    Err(err_obj) => responses.push(err_obj),
                    Ok((None, method, params)) => {
                        if method == "notifications/cancelled"
                            && let Some(cancel_id) =
                                params.get("requestId").or_else(|| params.get("request_id"))
                        {
                            self.cancel_request(cancel_id);
                        }
                    }
                    Ok((Some(req_id), method, params)) => {
                        responses.push(self.handle_parsed_request(req_id, &method, params).await);
                    }
                }
            }
            return if responses.is_empty() {
                None
            } else {
                Some(Value::Array(responses))
            };
        }

        let (id, method, params) = match validate_jsonrpc_object(&req) {
            Ok(valid) => valid,
            Err(err_resp) => return Some(err_resp),
        };

        let Some(req_id) = id else {
            if method == "notifications/cancelled"
                && let Some(cancel_id) =
                    params.get("requestId").or_else(|| params.get("request_id"))
            {
                self.cancel_request(cancel_id);
            }
            return None;
        };

        Some(self.handle_parsed_request(req_id, &method, params).await)
    }

    async fn handle_parsed_request(&self, req_id: Value, method: &str, params: Value) -> Value {
        let result = match method {
            "initialize" => {
                let requested_version = params.get("protocolVersion").and_then(Value::as_str);
                let negotiated = requested_version
                    .and_then(|req_v| {
                        SUPPORTED_MCP_PROTOCOL_VERSIONS
                            .iter()
                            .copied()
                            .find(|&supported| supported == req_v)
                    })
                    .unwrap_or(MCP_PROTOCOL_VERSION);
                if let Some(client_caps) = params.get("capabilities") {
                    let elicit_caps = ClientElicitationCaps::from_client_capabilities(client_caps);
                    let session_key = CURRENT_HTTP_SESSION_ID
                        .try_with(|s| s.clone())
                        .ok()
                        .flatten()
                        .unwrap_or_else(|| "default".to_string());
                    self.client_elicitation
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(session_key, elicit_caps);
                }
                let push_supported = self.supports_resource_push.load(Ordering::Acquire);
                let tools_list_changed = self.supports_tools_list_changed.load(Ordering::Acquire);
                Ok(serde_json::json!({
                    "protocolVersion": negotiated,
                    "capabilities": {
                        "tools": { "listChanged": tools_list_changed },
                        "resources": {
                            "subscribe": push_supported,
                            "listChanged": false
                        },
                        "experimental": {
                            "mcpApps": {
                                "protocolVersion": SEP_1865_UI_PROTOCOL_VERSION,
                                "resourceUri": LIVE_MIRROR_RESOURCE_URI
                            }
                        }
                    },
                    "serverInfo": {
                        "name": "agent-iphone",
                        "version": env!("CARGO_PKG_VERSION"),
                    },
                    "instructions": match self.tool_profile {
                        ToolProfile::Full | ToolProfile::Compact => MCP_INSTRUCTIONS,
                        ToolProfile::Code => MCP_INSTRUCTIONS_CODE,
                        ToolProfile::Repl => MCP_INSTRUCTIONS_REPL,
                    },
                }))
            }
            "ping" => Ok(serde_json::json!({})),
            "tools/list" => {
                let serialized: Vec<Value> = self
                    .active_tools()
                    .iter()
                    .map(tool_definition_to_json)
                    .collect();
                Ok(serde_json::json!({ "tools": serialized }))
            }
            "ui/initialize" => {
                let curtain = self.evaluate_privacy_curtain(None).await;
                Ok(serde_json::json!({
                    "protocolVersion": SEP_1865_UI_PROTOCOL_VERSION,
                    "resourceUri": LIVE_MIRROR_RESOURCE_URI,
                    "displayModes": ["inline", "fullscreen"],
                    "hostCapabilities": {
                        "clickToContext": true,
                        "toolResultNotifications": true,
                        "privacyCurtain": true
                    },
                    "privacyCurtainActive": curtain.active,
                    "curtainReason": curtain.reason,
                }))
            }
            "ui/update-model-context" => {
                *self
                    .last_ui_context
                    .lock()
                    .unwrap_or_else(|e| e.into_inner()) = Some(params.clone());
                let _ = self.publish_sse_event(
                    "ui/update-model-context",
                    Some(LIVE_MIRROR_RESOURCE_URI.to_string()),
                    serde_json::json!({
                        "jsonrpc": "2.0",
                        "method": "ui/update-model-context",
                        "params": params,
                    }),
                );
                Ok(serde_json::json!({
                    "ok": true,
                    "recorded": true,
                    "resourceUri": LIVE_MIRROR_RESOURCE_URI,
                }))
            }
            "resources/list" => Ok(serde_json::json!({
                "resources": [
                    live_mirror_resource_descriptor(),
                    darwin_events_resource_descriptor(),
                ]
            })),
            "resources/read" => {
                let uri = params
                    .get("uri")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                if uri == LIVE_MIRROR_RESOURCE_URI {
                    if !self.workflows.is_tool_enabled("phone_observe") {
                        Err(serde_json::json!({
                            "code": -32001,
                            "message": "Live mirror resource requires Vision workflow ('phone_observe') to be enabled"
                        }))
                    } else {
                        let surface_hint = params.get("surface_hint").and_then(Value::as_str);
                        let snapshot = self.capture_live_mirror_snapshot(surface_hint).await;
                        let lease = self
                            .frame_leases
                            .current_lease()
                            .unwrap_or_else(|| self.frame_leases.acquire_or_renew());
                        let mut read_payload = if snapshot.curtain.active {
                            build_live_mirror_curtain_resource_read(
                                &lease,
                                &snapshot.curtain,
                                snapshot.frame_base64.as_deref(),
                                &snapshot.mime_type,
                            )
                        } else {
                            let mut base = build_live_mirror_resource_read(
                                &lease,
                                snapshot.frame_base64.as_deref(),
                                &snapshot.mime_type,
                            );
                            inject_sep1865_bridge_into_live_mirror(&mut base, &snapshot.curtain);
                            base
                        };
                        if let Some(meta) = read_payload
                            .get_mut("contents")
                            .and_then(Value::as_array_mut)
                            .and_then(|arr| arr.first_mut())
                            .and_then(|c| c.get_mut("_meta"))
                            .and_then(Value::as_object_mut)
                        {
                            meta.insert(
                                "privacy_curtain_active".into(),
                                Value::Bool(snapshot.curtain.active),
                            );
                            if let Some(ref reason) = snapshot.curtain.reason {
                                meta.insert("curtain_reason".into(), Value::String(reason.clone()));
                            }
                            if let Some(ui) = meta.get_mut("ui").and_then(Value::as_object_mut) {
                                ui.insert(
                                    "protocolVersion".into(),
                                    Value::String(SEP_1865_UI_PROTOCOL_VERSION.into()),
                                );
                                ui.insert(
                                    "csp".into(),
                                    serde_json::json!({
                                        "connectDomains": [],
                                        "resourceDomains": ["data:"]
                                    }),
                                );
                            }
                        }
                        Ok(read_payload)
                    }
                } else if uri == DARWIN_EVENTS_RESOURCE_URI {
                    let status = match Box::pin(self.client.status()).await {
                        Ok(v) => v,
                        Err(err) => err.to_json_envelope(),
                    };
                    let active_udids = self.fleet.list_active_udids();
                    let timestamp_ms = SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .map(|d| d.as_millis() as u64)
                        .unwrap_or(0);
                    Ok(build_darwin_events_resource_read(
                        &status,
                        &active_udids,
                        timestamp_ms,
                    ))
                } else {
                    Err(serde_json::json!({
                        "code": -32602,
                        "message": format!("Unknown resource URI: {uri}")
                    }))
                }
            }
            "resources/subscribe" => {
                let uri = params
                    .get("uri")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .unwrap_or_default();
                if uri == LIVE_MIRROR_RESOURCE_URI || uri == DARWIN_EVENTS_RESOURCE_URI {
                    if !self.supports_resource_push.load(Ordering::Acquire) {
                        Err(serde_json::json!({
                            "code": -32601,
                            "message": "resources/subscribe requires a streaming stdio or HTTP SSE MCP transport"
                        }))
                    } else {
                        if uri == LIVE_MIRROR_RESOURCE_URI {
                            self.frame_leases.acquire_or_renew();
                        }
                        self.subscribed_resources
                            .lock()
                            .unwrap()
                            .insert(uri.to_string());
                        let _ = self.publish_sse_event(
                            "message",
                            Some(uri.to_string()),
                            serde_json::json!({
                                "jsonrpc": "2.0",
                                "method": "notifications/resources/updated",
                                "params": {
                                    "uri": uri,
                                    "meta": { "subscribed": true }
                                }
                            }),
                        );
                        Ok(serde_json::json!({}))
                    }
                } else {
                    Err(serde_json::json!({
                        "code": -32602,
                        "message": format!("Unknown or missing resource URI: {uri}")
                    }))
                }
            }
            "resources/unsubscribe" => {
                let uri = params
                    .get("uri")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .unwrap_or_default();
                if uri == LIVE_MIRROR_RESOURCE_URI || uri == DARWIN_EVENTS_RESOURCE_URI {
                    if uri == LIVE_MIRROR_RESOURCE_URI {
                        self.frame_leases.revoke();
                    }
                    self.subscribed_resources.lock().unwrap().remove(uri);
                    Ok(serde_json::json!({}))
                } else {
                    Err(serde_json::json!({
                        "code": -32602,
                        "message": format!("Unknown or missing resource URI: {uri}")
                    }))
                }
            }
            "tools/call" => {
                let Some(params_obj) = params.as_object() else {
                    return serde_json::json!({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {
                            "code": -32602,
                            "message": "Invalid params: tools/call params must be an object"
                        }
                    });
                };
                let Some(name) = params_obj
                    .get("name")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                else {
                    return serde_json::json!({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {
                            "code": -32602,
                            "message": "Invalid params: tools/call requires a non-empty string 'name'"
                        }
                    });
                };
                let args = match params_obj.get("arguments") {
                    None | Some(Value::Null) => Value::Object(Map::new()),
                    Some(Value::Object(_)) => params_obj.get("arguments").cloned().unwrap(),
                    Some(_) => {
                        return serde_json::json!({
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "error": {
                                "code": -32602,
                                "message": "Invalid params: tools/call 'arguments' must be a JSON object"
                            }
                        });
                    }
                };
                let mcp_meta = params_obj.get("_meta").cloned().filter(|v| !v.is_null());
                Ok(CURRENT_MCP_META
                    .scope(mcp_meta, self.call_tool(name, args))
                    .await)
            }
            other => Err(serde_json::json!({
                "code": -32601,
                "message": format!("Method not found: {other}")
            })),
        };

        match result {
            Ok(res) => serde_json::json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": res,
            }),
            Err(err) => serde_json::json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": err,
            }),
        }
    }

    /// Invoke one of the enabled `phone_*` MCP tools and return an MCP `CallToolResult` JSON object.
    pub async fn call_tool(&self, name: &str, args: Value) -> Value {
        if let Some(diags) = self.blocked_tools.get(name) {
            let safe_name = sanitize_untrusted_text(name, 40);
            let codes: Vec<&str> = diags.iter().map(|d| d.code.as_str()).collect();
            return tool_error_result(&CoreError::with_details(
                "SCHEMA_PROFILE_UNSUPPORTED",
                format!(
                    "Tool {safe_name:?} is withheld under strict schema profile '{}'",
                    self.schema_profile.as_str()
                ),
                Some(
                    "Switch to a compatible schema profile (e.g. strict_mcp, gemini, or openai) or inspect tools/list for compiled tools."
                        .to_owned(),
                ),
                serde_json::json!({
                    "profile": self.schema_profile.as_str(),
                    "diagnostics": codes,
                }),
            ));
        }

        if !self.tools.iter().any(|t| t.name == name) || !self.workflows.is_tool_enabled(name) {
            let active_names: Vec<String> =
                self.active_tools().into_iter().map(|t| t.name).collect();
            let safe_name = sanitize_untrusted_text(name, 40);
            return tool_error_result(&CoreError::with_details(
                "UNKNOWN_TOOL",
                format!("Tool {safe_name:?} is not enabled on this server"),
                Some(
                    "Check tools/list for enabled tool names, or enable the owning workflow via phone_manage_workflows."
                        .to_owned(),
                ),
                serde_json::json!({ "allowed_tools": active_names }),
            ));
        }

        // Preserve `OPERATOR_ONLY` rejection for `allow_while_locked` smuggling ahead of
        // generic parameter-schema validation.
        if matches!(name, "phone_act" | "phone_batch" | "phone_flow") {
            if let Err(err) = reject_allow_while_locked(&args) {
                return tool_error_result(&err);
            }
        }

        // Layer-4 decode + runtime validation against the semantic source contract before dispatch.
        let validated_args = match self.validate_tool_arguments(name, &args) {
            Ok(decoded) => decoded,
            Err(val_err) => return tool_validation_error_result(&val_err),
        };

        let steering_udid = validated_args
            .get("udid")
            .and_then(Value::as_str)
            .or_else(|| {
                validated_args
                    .get("params")
                    .and_then(|p| p.get("udid"))
                    .and_then(Value::as_str)
            })
            .map(ToString::to_string);

        let is_mutating = tool_requires_control(name, &validated_args);

        match Box::pin(self.dispatch_tool(name, validated_args)).await {
            Ok((mut payload, mut inline_image)) => {
                strip_inline_image_field(&mut payload);
                let steering_client = self
                    .fleet
                    .resolve(steering_udid.as_deref())
                    .unwrap_or_else(|_| Arc::clone(&self.client));
                steering_client.steering().attach_to_response(&mut payload);

                if self.privacy_config.enabled {
                    let flagged_regions = self.apply_privacy_redaction(&mut payload);
                    if !flagged_regions.is_empty()
                        && let Some(ref mut img) = inline_image
                        && img.mime_type.eq_ignore_ascii_case("image/png")
                        && let Ok(raw_png) = BASE64_STANDARD.decode(&img.data)
                        && let Ok((masked_png, _report)) = redact_png_regions(
                            &raw_png,
                            &flagged_regions,
                            &ScreenshotRedactionConfig::default(),
                        )
                    {
                        img.data = BASE64_STANDARD.encode(masked_png);
                    }
                }
                if self.fence_untrusted && tool_has_untrusted_screen_text(name) {
                    apply_untrusted_fencing_to_value(&mut payload);
                }

                let mut content = vec![serde_json::json!({
                    "type": "text",
                    "text": serde_json::to_string(&payload).unwrap_or_else(|_| "{}".into()),
                })];
                if let Some(img) = inline_image {
                    content.push(serde_json::json!({
                        "type": "image",
                        "data": img.data,
                        "mimeType": img.mime_type,
                    }));
                }
                let is_error = payload.get("ok").and_then(Value::as_bool) == Some(false);
                let mut result = Map::new();
                result.insert("content".into(), Value::Array(content));
                if payload.is_object() {
                    result.insert("structuredContent".into(), payload);
                }
                result.insert("isError".into(), Value::Bool(is_error));
                Value::Object(result)
            }
            Err(err) => tool_error_result_for_tool(&err, is_mutating),
        }
    }

    fn apply_privacy_redaction(&self, payload: &mut Value) -> Vec<RedactionRegion> {
        let mut redactor = self
            .privacy_redactor
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut flagged_regions = Vec::new();
        let mut total_redacted_fields = 0usize;
        redact_json_observation_value(
            payload,
            &mut redactor,
            &mut flagged_regions,
            &mut total_redacted_fields,
        );
        if total_redacted_fields > 0
            && let Some(obj) = payload.as_object_mut()
        {
            obj.insert(
                "privacy_redaction".into(),
                serde_json::json!({
                    "enabled": true,
                    "redacted_fields": total_redacted_fields,
                    "masked_regions": flagged_regions.len(),
                }),
            );
        }
        flagged_regions
    }

    fn runtime_dir(&self) -> PathBuf {
        self.client
            .policy()
            .pause_state_path()
            .and_then(|p| p.parent().map(Path::to_path_buf))
            .or_else(|| {
                self.client
                    .quarantine()
                    .root_dir()
                    .parent()
                    .map(Path::to_path_buf)
            })
            .unwrap_or_else(agent_iphone_core::resolve_runtime_dir)
    }

    async fn dispatch_tool(
        &self,
        name: &str,
        args: Value,
    ) -> CoreResult<(Value, Option<InlineImageBlock>)> {
        let outer_sk = args
            .get("session_key")
            .or_else(|| args.get("params").and_then(|p| p.get("session_key")))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        if let Some(sk) = outer_sk {
            return CURRENT_EXPLICIT_SESSION_KEY
                .scope(Some(sk), Box::pin(self.dispatch_tool_scoped(name, args)))
                .await;
        }
        Box::pin(self.dispatch_tool_scoped(name, args)).await
    }

    async fn admit_local_helper(
        &self,
        client: &PhoneClient,
        method: &str,
        params: &Value,
    ) -> CoreResult<(agent_iphone_core::AdmitOutcome, Option<String>)> {
        let explicit_sk = params
            .get("session_key")
            .and_then(Value::as_str)
            .map(ToString::to_string);
        let resolved_sk = self.resolve_session_key(explicit_sk);
        let owner_hint = params
            .get("owner")
            .and_then(Value::as_str)
            .map(ToString::to_string);
        let admit = client
            .ensure_admitted_for_call(
                method,
                params,
                Some(self.lock_policy),
                self.client.policy().allow_control,
                resolved_sk.as_deref(),
                owner_hint.as_deref(),
                Some(current_process_identity()),
                "mcp",
            )
            .await?;
        Ok((admit, resolved_sk))
    }

    async fn dispatch_tool_scoped(
        &self,
        name: &str,
        args: Value,
    ) -> CoreResult<(Value, Option<InlineImageBlock>)> {
        // Normalize compact-profile wrapper tools (`phone_describe`, `phone_eval`,
        // `phone_control`) BEFORE daemon IPC dispatch and local control-policy checks
        // so `--profile compact` works identically whether a background daemon is
        // running or not (avoiding `UNKNOWN_METHOD` over daemon IPC).
        match name {
            "phone_describe" => {
                let p: CompactDescribeParams = serde_json::from_value(args)?;
                let mut inner = p.params.unwrap_or_default();
                if let Some(sk) = p.session_key {
                    inner.entry("session_key").or_insert(Value::String(sk));
                }
                if let Some(udid) = p.udid {
                    inner.entry("udid").or_insert(Value::String(udid));
                }
                let inner_udid = inner
                    .get("udid")
                    .and_then(Value::as_str)
                    .map(ToString::to_string);
                let op = p.op.trim().to_ascii_lowercase();
                match op.as_str() {
                    "webview" => {
                        if !self.workflows.is_tool_enabled("phone_read") {
                            return Err(CoreError::coded(
                                "UNKNOWN_TOOL",
                                "Tool \"phone_describe(op=webview)\" is disabled by workflow group policy",
                            ));
                        }
                        let mode = inner
                            .get("mode")
                            .or_else(|| inner.get("action"))
                            .and_then(Value::as_str)
                            .unwrap_or("list")
                            .trim()
                            .to_ascii_lowercase();
                        if matches!(mode.as_str(), "eval" | "evaluate") {
                            return Err(CoreError::coded(
                                "INVALID_PARAMS",
                                "phone_describe(op=webview) is read-only and supports list, dom, console, or network (use phone_act action='webview_eval' to evaluate JS)",
                            ));
                        }
                        let bundle_id = inner
                            .get("bundle_id")
                            .or_else(|| inner.get("app_id"))
                            .and_then(Value::as_str)
                            .map(ToString::to_string);
                        let arg = inner
                            .get("arg")
                            .or_else(|| inner.get("selector"))
                            .or_else(|| inner.get("expression"))
                            .and_then(Value::as_str)
                            .map(ToString::to_string);
                        let collect_ms = inner
                            .get("collect_ms")
                            .and_then(Value::as_u64)
                            .unwrap_or(1500);
                        let res = Box::pin(self.dispatch_webview_readonly(
                            &mode,
                            bundle_id.as_deref(),
                            arg.as_deref(),
                            collect_ms,
                            inner_udid.as_deref(),
                        ))
                        .await?;
                        return Ok((res, None));
                    }
                    "files" | "ls" => {
                        if !self.workflows.is_tool_enabled("phone_pull") {
                            return Err(CoreError::coded(
                                "UNKNOWN_TOOL",
                                "Tool \"phone_describe(op=files)\" is disabled by workflow group policy",
                            ));
                        }
                        let domain_str = inner
                            .get("domain")
                            .and_then(Value::as_str)
                            .map(ToString::to_string);
                        let ident = inner
                            .get("identifier")
                            .or_else(|| inner.get("bundle_id"))
                            .and_then(Value::as_str)
                            .map(ToString::to_string);
                        let remote_path = inner
                            .get("remote_path")
                            .or_else(|| inner.get("path"))
                            .and_then(Value::as_str)
                            .unwrap_or("/")
                            .to_string();
                        let res = Box::pin(self.dispatch_list_files(
                            domain_str.as_deref(),
                            ident.as_deref(),
                            &remote_path,
                            inner_udid.as_deref(),
                        ))
                        .await?;
                        return Ok((res, None));
                    }
                    "traffic" => {
                        if !self.workflows.is_tool_enabled("phone_diagnose") {
                            return Err(CoreError::coded(
                                "UNKNOWN_TOOL",
                                "Tool \"phone_describe(op=traffic)\" is disabled by workflow group policy",
                            ));
                        }
                        let duration_secs = inner
                            .get("duration_secs")
                            .or_else(|| inner.get("duration"))
                            .or_else(|| inner.get("capture_traffic_secs"))
                            .and_then(Value::as_f64)
                            .unwrap_or(5.0);
                        let max_packets = inner
                            .get("max_packets")
                            .and_then(Value::as_u64)
                            .map(|v| v as usize)
                            .unwrap_or(500);
                        let output_path = inner
                            .get("output_path")
                            .or_else(|| inner.get("pcap_output_path"))
                            .or_else(|| inner.get("pcap_path"))
                            .and_then(Value::as_str)
                            .map(ToString::to_string);
                        let process_filter = inner
                            .get("process_filter")
                            .or_else(|| inner.get("process"))
                            .and_then(Value::as_str)
                            .map(ToString::to_string);
                        let res = Box::pin(self.dispatch_traffic_capture(
                            duration_secs,
                            max_packets,
                            output_path.as_deref(),
                            process_filter.as_deref(),
                            inner_udid.as_deref(),
                        ))
                        .await?;
                        return Ok((res, None));
                    }
                    "history" => {
                        if !self.workflows.is_tool_enabled("phone_read") {
                            return Err(CoreError::coded(
                                "UNKNOWN_TOOL",
                                "Tool \"phone_describe(op=history)\" is disabled by workflow group policy",
                            ));
                        }
                        let res =
                            Box::pin(self.dispatch_screen_history(inner_udid.as_deref())).await?;
                        return Ok((res, None));
                    }
                    "appearance" => {
                        if !self.workflows.is_tool_enabled("phone_status") {
                            return Err(CoreError::coded(
                                "UNKNOWN_TOOL",
                                "Tool \"phone_describe(op=appearance)\" is disabled by workflow group policy",
                            ));
                        }
                        let mut rpc_args = serde_json::json!({ "action": "get" });
                        if let Some(ref u) = inner_udid {
                            rpc_args["udid"] = Value::String(u.clone());
                        }
                        if let Some(ref endpoint) = self.daemon_endpoint
                            && let Some(res) = Box::pin(self.try_dispatch_via_daemon(
                                endpoint,
                                "phone_appearance",
                                &rpc_args,
                            ))
                            .await
                        {
                            return res;
                        }
                        let client = self.fleet.resolve(inner_udid.as_deref())?;
                        let res = Box::pin(client.get_appearance()).await?;
                        return Ok((res, None));
                    }
                    "location_scenarios" => {
                        if !self.workflows.is_tool_enabled("phone_status") {
                            return Err(CoreError::coded(
                                "UNKNOWN_TOOL",
                                "Tool \"phone_describe(op=location_scenarios)\" is disabled by workflow group policy",
                            ));
                        }
                        let mut rpc_args = serde_json::json!({ "action": "scenarios" });
                        if let Some(ref u) = inner_udid {
                            rpc_args["udid"] = Value::String(u.clone());
                        }
                        if let Some(ref endpoint) = self.daemon_endpoint
                            && let Some(res) = Box::pin(self.try_dispatch_via_daemon(
                                endpoint,
                                "phone_location",
                                &rpc_args,
                            ))
                            .await
                        {
                            return res;
                        }
                        let client = self.fleet.resolve(inner_udid.as_deref())?;
                        let res = Box::pin(client.list_location_scenarios()).await?;
                        return Ok((res, None));
                    }
                    "live_activities" | "live-activities" => {
                        if !self.workflows.is_tool_enabled("phone_read") {
                            return Err(CoreError::coded(
                                "UNKNOWN_TOOL",
                                "Tool \"phone_describe(op=live_activities)\" is disabled by workflow group policy",
                            ));
                        }
                        let res =
                            Box::pin(self.dispatch_live_activities(inner_udid.as_deref())).await?;
                        return Ok((res, None));
                    }
                    "clipboard" | "clipboard_get" | "clipboard-get" => {
                        if !self.workflows.is_tool_enabled("phone_read") {
                            return Err(CoreError::coded(
                                "UNKNOWN_TOOL",
                                "Tool \"phone_describe(op=clipboard)\" is disabled by workflow group policy",
                            ));
                        }
                        let res =
                            Box::pin(self.dispatch_clipboard_get(inner_udid.as_deref())).await?;
                        return Ok((res, None));
                    }
                    "alert" | "alert_status" | "alert-status" => {
                        if !self.workflows.is_tool_enabled("phone_read") {
                            return Err(CoreError::coded(
                                "UNKNOWN_TOOL",
                                "Tool \"phone_describe(op=alert)\" is disabled by workflow group policy",
                            ));
                        }
                        let res =
                            Box::pin(self.dispatch_alert_status(inner_udid.as_deref())).await?;
                        return Ok((res, None));
                    }
                    "mitm" | "mitm_proxy" => {
                        if !self.workflows.is_tool_enabled("phone_diagnose") {
                            return Err(CoreError::coded(
                                "UNKNOWN_TOOL",
                                "Tool \"phone_describe(op=mitm)\" is disabled by workflow group policy",
                            ));
                        }
                        let action = inner
                            .get("action")
                            .or_else(|| inner.get("mitm_action"))
                            .and_then(Value::as_str)
                            .unwrap_or("status")
                            .trim()
                            .to_ascii_lowercase();
                        if !matches!(action.as_str(), "" | "status" | "exchanges") {
                            return Err(CoreError::coded(
                                "INVALID_PARAMS",
                                "phone_describe(op=mitm) is read-only and only supports status or exchanges (use phone_control op='mitm' to start, stop, or export_ca)",
                            ));
                        }
                        let read_action = if action.is_empty() {
                            "status"
                        } else {
                            action.as_str()
                        };
                        let res = Box::pin(self.dispatch_mitm_proxy(
                            read_action,
                            None,
                            None,
                            false,
                            inner_udid.as_deref(),
                        ))
                        .await?;
                        return Ok((res, None));
                    }
                    _ => {}
                }
                let target = match op.as_str() {
                    "devices" => "phone_devices",
                    "capabilities" => "phone_capabilities",
                    "status" => "phone_status",
                    "apps" => "phone_apps",
                    "icons" => "phone_icons",
                    "ax" => "phone_ax",
                    "read" => "phone_read",
                    "find" => "phone_find",
                    "crashes" => "phone_crashes",
                    "doctor" => "phone_doctor",
                    "diagnose" => "phone_diagnose",
                    "syslog" => "phone_syslog",
                    other => {
                        return Err(CoreError::coded(
                            "INVALID_PARAMS",
                            format!("Unknown phone_describe op: {other:?}"),
                        ));
                    }
                };
                if !self.workflows.is_tool_enabled(target) {
                    return Err(CoreError::coded(
                        "UNKNOWN_TOOL",
                        format!("Tool {target:?} is disabled by workflow group policy"),
                    ));
                }
                return Box::pin(self.dispatch_tool(target, Value::Object(inner))).await;
            }
            "phone_eval" => {
                if !self.workflows.is_tool_enabled("phone_script") {
                    return Err(CoreError::coded(
                        "UNKNOWN_TOOL",
                        "Tool \"phone_script\" is disabled by workflow group policy",
                    ));
                }
                return Box::pin(self.dispatch_tool("phone_script", args)).await;
            }
            "phone_control" => {
                let p: CompactControlParams = serde_json::from_value(args)?;
                let op = p.op.trim().to_ascii_lowercase();
                let mut inner = p.params.unwrap_or_default();
                if let Some(sk) = p.session_key {
                    inner.entry("session_key").or_insert(Value::String(sk));
                }
                if let Some(udid) = p.udid {
                    inner.entry("udid").or_insert(Value::String(udid));
                }
                let check_enabled = |target: &str| -> CoreResult<()> {
                    if !self.workflows.is_tool_enabled(target) {
                        return Err(CoreError::coded(
                            "UNKNOWN_TOOL",
                            format!("Tool {target:?} is disabled by workflow group policy"),
                        ));
                    }
                    Ok(())
                };
                return match op.as_str() {
                    "lock" => {
                        check_enabled("phone_control_lock")?;
                        Box::pin(self.dispatch_tool("phone_control_lock", Value::Object(inner)))
                            .await
                    }
                    "pause" => {
                        check_enabled("phone_pause")?;
                        Box::pin(self.dispatch_tool("phone_pause", Value::Object(inner))).await
                    }
                    "resume" => Err(CoreError::coded(
                        "RESUME_LOCAL_CLI_ONLY",
                        "Resuming a paused session is restricted to the local operator CLI (`agent-iphone resume`) and cannot be invoked over MCP",
                    )),
                    "wait" => {
                        check_enabled("phone_wait")?;
                        Box::pin(self.dispatch_tool("phone_wait", Value::Object(inner))).await
                    }
                    "wait_auth" => {
                        check_enabled("phone_wait_auth")?;
                        Box::pin(self.dispatch_tool("phone_wait_auth", Value::Object(inner))).await
                    }
                    "wait_ready" => {
                        check_enabled("phone_wait_ready")?;
                        Box::pin(self.dispatch_tool("phone_wait_ready", Value::Object(inner))).await
                    }
                    "connect" => {
                        check_enabled("phone_connect")?;
                        Box::pin(self.dispatch_tool("phone_connect", Value::Object(inner))).await
                    }
                    "record" => {
                        check_enabled("phone_record")?;
                        Box::pin(self.dispatch_tool("phone_record", Value::Object(inner))).await
                    }
                    "flow" => {
                        check_enabled("phone_batch")?;
                        if !inner.contains_key("flow_yaml") {
                            if let Some(v) = inner
                                .remove("content")
                                .or_else(|| inner.remove("yaml"))
                                .or_else(|| inner.remove("flow"))
                            {
                                inner.insert("flow_yaml".into(), v);
                            }
                        }
                        Box::pin(self.dispatch_tool("phone_batch", Value::Object(inner))).await
                    }
                    "explore" => {
                        check_enabled("phone_batch")?;
                        inner.entry("explore").or_insert(Value::Bool(true));
                        Box::pin(self.dispatch_tool("phone_batch", Value::Object(inner))).await
                    }
                    "pilot" => {
                        check_enabled("phone_batch")?;
                        if !inner.contains_key("pilot_goal") {
                            if let Some(v) = inner.remove("goal").or_else(|| inner.remove("text")) {
                                inner.insert("pilot_goal".into(), v);
                            }
                        }
                        for (short_key, full_key) in [
                            ("provider", "pilot_provider"),
                            ("base_url", "pilot_base_url"),
                            ("model", "pilot_model"),
                            ("api_key_handle", "pilot_api_key_handle"),
                        ] {
                            if !inner.contains_key(full_key) {
                                if let Some(v) = inner.remove(short_key) {
                                    inner.insert(full_key.into(), v);
                                }
                            }
                        }
                        let has_goal = inner
                            .get("pilot_goal")
                            .and_then(Value::as_str)
                            .map(str::trim)
                            .is_some_and(|s| !s.is_empty());
                        if !has_goal {
                            return Err(CoreError::coded(
                                "INVALID_PARAMS",
                                "phone_control(op=pilot) requires a non-empty `pilot_goal` (or `goal`/`text`) parameter",
                            ));
                        }
                        Box::pin(self.dispatch_tool("phone_batch", Value::Object(inner))).await
                    }
                    "mitm" | "mitm_proxy" => {
                        check_enabled("phone_diagnose")?;
                        let action = inner
                            .get("action")
                            .or_else(|| inner.get("mitm_action"))
                            .and_then(Value::as_str)
                            .unwrap_or("status")
                            .to_string();
                        let listen_addr = inner
                            .get("listen_addr")
                            .or_else(|| inner.get("listen"))
                            .or_else(|| inner.get("mitm_listen"))
                            .and_then(Value::as_str)
                            .map(ToString::to_string);
                        let export_dir = inner
                            .get("export_dir")
                            .or_else(|| inner.get("mitm_export_dir"))
                            .and_then(Value::as_str)
                            .map(ToString::to_string);
                        let clear = inner
                            .get("clear")
                            .or_else(|| inner.get("mitm_clear"))
                            .and_then(Value::as_bool)
                            .unwrap_or(false);
                        let udid = inner
                            .get("udid")
                            .and_then(Value::as_str)
                            .map(ToString::to_string);
                        let res = Box::pin(self.dispatch_mitm_proxy(
                            &action,
                            listen_addr.as_deref(),
                            export_dir.as_deref(),
                            clear,
                            udid.as_deref(),
                        ))
                        .await?;
                        Ok((res, None))
                    }
                    "estop" => {
                        check_enabled("phone_control_lock")?;
                        let action = inner
                            .get("action")
                            .and_then(Value::as_str)
                            .unwrap_or("status")
                            .to_ascii_lowercase();
                        if matches!(action.as_str(), "clear" | "reset") {
                            return Err(CoreError::coded(
                                "ESTOP_CLEAR_LOCAL_CLI_ONLY",
                                "Clearing an emergency stop is restricted to the local operator CLI (`agent-iphone resume` or `agent-iphone estop --clear`) and cannot be invoked over MCP.",
                            ));
                        }
                        if matches!(action.as_str(), "trigger" | "set") {
                            return Err(CoreError::coded(
                                "OPERATOR_ONLY",
                                "Triggering a manual stop is restricted to the local operator CLI (`agent-iphone stop`) and cannot be invoked over MCP.",
                            ));
                        }
                        if let Some(ref endpoint) = self.daemon_endpoint {
                            if let Some(res) = Box::pin(self.try_dispatch_via_daemon(
                                endpoint,
                                "phone_estop",
                                &Value::Object(inner.clone()),
                            ))
                            .await
                            {
                                return res;
                            }
                        }
                        let target_client = self
                            .fleet
                            .resolve(inner.get("udid").and_then(Value::as_str))?;
                        let state = target_client.estop_status()?;
                        Ok((serde_json::to_value(state)?, None))
                    }
                    other => Err(CoreError::coded(
                        "INVALID_PARAMS",
                        format!("Unknown phone_control op: {other:?}"),
                    )),
                };
            }
            "phone_act" => {
                if let Some(act_name) = args
                    .get("action")
                    .or_else(|| args.get("kind"))
                    .and_then(Value::as_str)
                    .map(|s| s.trim().to_ascii_lowercase())
                {
                    let mut obj = args.as_object().cloned().unwrap_or_default();
                    match act_name.as_str() {
                        "batch" => {
                            if !self.workflows.is_tool_enabled("phone_batch") {
                                return Err(CoreError::coded(
                                    "UNKNOWN_TOOL",
                                    "Tool \"phone_batch\" is disabled by workflow group policy",
                                ));
                            }
                            obj.remove("action");
                            obj.remove("kind");
                            if !obj.contains_key("steps")
                                && let Some(bs) = obj.remove("batch_steps")
                            {
                                obj.insert("steps".into(), bs);
                            }
                            return Box::pin(self.dispatch_tool("phone_batch", Value::Object(obj)))
                                .await;
                        }
                        "fill_secret" => {
                            if !self.workflows.is_tool_enabled("phone_fill_secret") {
                                return Err(CoreError::coded(
                                    "UNKNOWN_TOOL",
                                    "Tool \"phone_fill_secret\" is disabled by workflow group policy",
                                ));
                            }
                            obj.remove("action");
                            obj.remove("kind");
                            return Box::pin(
                                self.dispatch_tool("phone_fill_secret", Value::Object(obj)),
                            )
                            .await;
                        }
                        "push" => {
                            if !self.workflows.is_tool_enabled("phone_push") {
                                return Err(CoreError::coded(
                                    "UNKNOWN_TOOL",
                                    "Tool \"phone_push\" is disabled by workflow group policy",
                                ));
                            }
                            obj.remove("action");
                            obj.remove("kind");
                            return Box::pin(self.dispatch_tool("phone_push", Value::Object(obj)))
                                .await;
                        }
                        "pull" => {
                            if !self.workflows.is_tool_enabled("phone_pull") {
                                return Err(CoreError::coded(
                                    "UNKNOWN_TOOL",
                                    "Tool \"phone_pull\" is disabled by workflow group policy",
                                ));
                            }
                            obj.remove("action");
                            obj.remove("kind");
                            return Box::pin(self.dispatch_tool("phone_pull", Value::Object(obj)))
                                .await;
                        }
                        "dnd" => {
                            if !self.workflows.is_tool_enabled("phone_dnd") {
                                return Err(CoreError::coded(
                                    "UNKNOWN_TOOL",
                                    "Tool \"phone_dnd\" is disabled by workflow group policy",
                                ));
                            }
                            let sub_action = obj
                                .remove("dnd_action")
                                .or_else(|| obj.remove("op"))
                                .or_else(|| obj.remove("mode"))
                                .or_else(|| obj.remove("state"))
                                .and_then(|v| v.as_str().map(ToString::to_string))
                                .filter(|s| !s.trim().is_empty())
                                .unwrap_or_else(|| "status".to_string());
                            obj.remove("kind");
                            obj.insert("action".into(), Value::String(sub_action));
                            return Box::pin(self.dispatch_tool("phone_dnd", Value::Object(obj)))
                                .await;
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }

        self.enforce_local_control_policy(name, &args)?;
        self.validate_mcp_tool_inputs(name, &args)?;

        if let Some(ref endpoint) = self.daemon_endpoint {
            if let Some(res) = Box::pin(self.try_dispatch_via_daemon(endpoint, name, &args)).await {
                return res;
            }
        }
        self.dispatch_tool_local(name, args).await
    }

    async fn dispatch_webview_readonly(
        &self,
        mode: &str,
        bundle_id: Option<&str>,
        arg: Option<&str>,
        collect_ms: u64,
        udid: Option<&str>,
    ) -> CoreResult<Value> {
        let mode_low = mode.trim().to_ascii_lowercase();
        if !matches!(
            mode_low.as_str(),
            "" | "list" | "targets" | "dom" | "console" | "network"
        ) {
            return Err(CoreError::coded(
                "INVALID_PARAMS",
                format!(
                    "unsupported read-only webview mode {mode:?}; expected list, dom, console, or network"
                ),
            ));
        }
        let action_str = if mode_low.is_empty() {
            "list"
        } else {
            mode_low.as_str()
        };
        if let Some(ref endpoint) = self.daemon_endpoint {
            let mut rpc_args = Map::new();
            rpc_args.insert("action".into(), Value::String(action_str.to_string()));
            if let Some(bid) = bundle_id.filter(|s| !s.trim().is_empty()) {
                rpc_args.insert("bundle_id".into(), Value::String(bid.to_string()));
            }
            if let Some(a) = arg.filter(|s| !s.trim().is_empty()) {
                rpc_args.insert("arg".into(), Value::String(a.to_string()));
            }
            rpc_args.insert("collect_ms".into(), Value::from(collect_ms));
            if let Some(u) = udid.filter(|s| !s.trim().is_empty()) {
                rpc_args.insert("udid".into(), Value::String(u.to_string()));
            }
            if let Some(res) = Box::pin(self.try_dispatch_via_daemon(
                endpoint,
                "phone_webview",
                &Value::Object(rpc_args),
            ))
            .await
            {
                return res.map(|(v, _)| v);
            }
        }
        let client = self.fleet.resolve(udid)?;
        let admit_params = serde_json::json!({ "action": action_str });
        let (admit, resolved_sk) = self
            .admit_local_helper(&client, "phone_webview", &admit_params)
            .await?;
        let res = if matches!(action_str, "dom" | "console" | "network") {
            Box::pin(client.webview_inspect_rich(action_str, bundle_id, arg, collect_ms)).await
        } else {
            Box::pin(client.webview("list", bundle_id, None, None, true, None)).await
        };
        if let Err(ref err) = res {
            client
                .maybe_rollback_auto_acquire(&admit, resolved_sk.as_deref(), err)
                .await;
        }
        res
    }

    async fn dispatch_list_files(
        &self,
        domain_str: Option<&str>,
        identifier: Option<&str>,
        remote_path: &str,
        udid: Option<&str>,
    ) -> CoreResult<Value> {
        if let Some(ref endpoint) = self.daemon_endpoint {
            let mut rpc_args = Map::new();
            if let Some(d) = domain_str.filter(|s| !s.trim().is_empty()) {
                rpc_args.insert("domain".into(), Value::String(d.to_string()));
            }
            if let Some(id) = identifier.filter(|s| !s.trim().is_empty()) {
                rpc_args.insert("identifier".into(), Value::String(id.to_string()));
            }
            rpc_args.insert("remote_path".into(), Value::String(remote_path.to_string()));
            if let Some(u) = udid.filter(|s| !s.trim().is_empty()) {
                rpc_args.insert("udid".into(), Value::String(u.to_string()));
            }
            if let Some(res) = Box::pin(self.try_dispatch_via_daemon(
                endpoint,
                "phone_list_files",
                &Value::Object(rpc_args),
            ))
            .await
            {
                return res.map(|(v, _)| v);
            }
        }
        let client = self.fleet.resolve(udid)?;
        let domain = domain_str
            .and_then(FileDomain::parse)
            .unwrap_or(FileDomain::AppDataContainer);
        Box::pin(client.list_files(domain, identifier, remote_path)).await
    }

    async fn dispatch_traffic_capture(
        &self,
        duration_secs: f64,
        max_packets: usize,
        output_path: Option<&str>,
        process_filter: Option<&str>,
        udid: Option<&str>,
    ) -> CoreResult<Value> {
        if let Some(ref endpoint) = self.daemon_endpoint {
            let mut rpc_args = Map::new();
            rpc_args.insert("duration_secs".into(), serde_json::json!(duration_secs));
            rpc_args.insert("max_packets".into(), Value::from(max_packets));
            if let Some(out) = output_path.filter(|s| !s.trim().is_empty()) {
                rpc_args.insert("output_path".into(), Value::String(out.to_string()));
            }
            if let Some(pf) = process_filter.filter(|s| !s.trim().is_empty()) {
                rpc_args.insert("process_filter".into(), Value::String(pf.to_string()));
            }
            if let Some(u) = udid.filter(|s| !s.trim().is_empty()) {
                rpc_args.insert("udid".into(), Value::String(u.to_string()));
            }
            if let Some(res) = Box::pin(self.try_dispatch_via_daemon(
                endpoint,
                "phone_traffic",
                &Value::Object(rpc_args),
            ))
            .await
            {
                return res.map(|(v, _)| v);
            }
        }
        let client = self.fleet.resolve(udid)?;
        let admit_params = serde_json::json!({ "duration_secs": duration_secs });
        let (admit, resolved_sk) = self
            .admit_local_helper(&client, "phone_traffic", &admit_params)
            .await?;
        let res = Box::pin(client.capture_traffic(
            duration_secs,
            max_packets,
            output_path,
            process_filter,
        ))
        .await;
        if let Err(ref err) = res {
            client
                .maybe_rollback_auto_acquire(&admit, resolved_sk.as_deref(), err)
                .await;
        }
        res
    }

    async fn dispatch_screen_history(&self, udid: Option<&str>) -> CoreResult<Value> {
        if let Some(ref endpoint) = self.daemon_endpoint {
            let mut rpc_args = Map::new();
            if let Some(u) = udid.filter(|s| !s.trim().is_empty()) {
                rpc_args.insert("udid".into(), Value::String(u.to_string()));
            }
            if let Some(res) = Box::pin(self.try_dispatch_via_daemon(
                endpoint,
                "phone_history",
                &Value::Object(rpc_args),
            ))
            .await
            {
                return res.map(|(v, _)| v);
            }
        }
        let client = self.fleet.resolve(udid)?;
        Ok(screen_history_json(&client))
    }

    async fn dispatch_live_activities(&self, udid: Option<&str>) -> CoreResult<Value> {
        if let Some(ref endpoint) = self.daemon_endpoint {
            let mut rpc_args = Map::new();
            if let Some(u) = udid.filter(|s| !s.trim().is_empty()) {
                rpc_args.insert("udid".into(), Value::String(u.to_string()));
            }
            if let Some(res) = Box::pin(self.try_dispatch_via_daemon(
                endpoint,
                "phone_live_activities",
                &Value::Object(rpc_args),
            ))
            .await
            {
                return res.map(|(v, _)| v);
            }
        }
        let client = self.fleet.resolve(udid)?;
        Box::pin(client.live_activities()).await
    }

    async fn dispatch_clipboard_get(&self, udid: Option<&str>) -> CoreResult<Value> {
        if let Some(ref endpoint) = self.daemon_endpoint {
            let mut rpc_args = Map::new();
            if let Some(u) = udid.filter(|s| !s.trim().is_empty()) {
                rpc_args.insert("udid".into(), Value::String(u.to_string()));
            }
            if let Some(res) = Box::pin(self.try_dispatch_via_daemon(
                endpoint,
                "phone_clipboard_get",
                &Value::Object(rpc_args),
            ))
            .await
            {
                return res.map(|(v, _)| v);
            }
        }
        let client = self.fleet.resolve(udid)?;
        let (admit, resolved_sk) = self
            .admit_local_helper(&client, "phone_clipboard_get", &serde_json::json!({}))
            .await?;
        let res = Box::pin(client.clipboard_get()).await;
        if let Err(ref err) = res {
            client
                .maybe_rollback_auto_acquire(&admit, resolved_sk.as_deref(), err)
                .await;
        }
        res
    }

    async fn dispatch_alert_status(&self, udid: Option<&str>) -> CoreResult<Value> {
        if let Some(ref endpoint) = self.daemon_endpoint {
            let mut rpc_args = Map::new();
            if let Some(u) = udid.filter(|s| !s.trim().is_empty()) {
                rpc_args.insert("udid".into(), Value::String(u.to_string()));
            }
            if let Some(res) = Box::pin(self.try_dispatch_via_daemon(
                endpoint,
                "phone_alert_status",
                &Value::Object(rpc_args),
            ))
            .await
            {
                return res.map(|(v, _)| v);
            }
        }
        let client = self.fleet.resolve(udid)?;
        Box::pin(client.alert_status()).await
    }

    async fn dispatch_mitm_proxy(
        &self,
        action: &str,
        listen_addr: Option<&str>,
        export_dir: Option<&str>,
        clear: bool,
        udid: Option<&str>,
    ) -> CoreResult<Value> {
        let op = action.trim().to_ascii_lowercase();
        if (matches!(op.as_str(), "start" | "stop") || clear) && !self.client.policy().allow_control
        {
            return Err(CoreError::coded(
                "CONTROL_DISABLED",
                "Mutating MITM proxy lifecycle requires --allow-control.",
            ));
        }
        if let Some(ref endpoint) = self.daemon_endpoint {
            let mut rpc_args = Map::new();
            rpc_args.insert("action".into(), Value::String(action.to_string()));
            if let Some(la) = listen_addr.filter(|s| !s.trim().is_empty()) {
                rpc_args.insert("listen_addr".into(), Value::String(la.to_string()));
            }
            if let Some(ed) = export_dir.filter(|s| !s.trim().is_empty()) {
                rpc_args.insert("export_dir".into(), Value::String(ed.to_string()));
            }
            rpc_args.insert("clear".into(), Value::Bool(clear));
            if let Some(u) = udid.filter(|s| !s.trim().is_empty()) {
                rpc_args.insert("udid".into(), Value::String(u.to_string()));
            }
            if let Some(res) = Box::pin(self.try_dispatch_via_daemon(
                endpoint,
                "phone_mitm_proxy",
                &Value::Object(rpc_args),
            ))
            .await
            {
                return res.map(|(v, _)| v);
            }
        }
        let client = self.fleet.resolve(udid)?;
        let admit_params = serde_json::json!({ "action": action, "clear": clear });
        let (admit, resolved_sk) = self
            .admit_local_helper(&client, "phone_mitm_proxy", &admit_params)
            .await?;
        let res = Box::pin(client.mitm_proxy(action, listen_addr, export_dir, clear)).await;
        if let Err(ref err) = res {
            client
                .maybe_rollback_auto_acquire(&admit, resolved_sk.as_deref(), err)
                .await;
        }
        res
    }

    async fn dispatch_diagnose_extended(
        &self,
        p: DiagnoseParams,
        client: Arc<PhoneClient>,
    ) -> CoreResult<Value> {
        let want_traffic = p.capture_traffic_secs.is_some();
        let want_webview = p
            .webview_mode
            .as_deref()
            .map(str::trim)
            .is_some_and(|s| !s.is_empty());
        let want_files = p
            .list_files_domain
            .as_deref()
            .map(str::trim)
            .is_some_and(|s| !s.is_empty())
            || p.list_files_path
                .as_deref()
                .map(str::trim)
                .is_some_and(|s| !s.is_empty());
        let want_history = p.include_screen_history.unwrap_or(false);
        let want_live_activities = p.include_live_activities.unwrap_or(false);
        let want_mitm = p
            .mitm_action
            .as_deref()
            .map(str::trim)
            .is_some_and(|s| !s.is_empty());
        let has_specialized = want_traffic
            || want_webview
            || want_files
            || want_history
            || want_live_activities
            || want_mitm;

        if !has_specialized {
            return Box::pin(client.diagnose(p.output_path.as_deref())).await;
        }

        let want_base_report =
            p.output_path.is_some() || p.wifi.is_some() || p.duration_s.is_some();
        let udid = p.udid.as_deref();

        let mut payload = if want_base_report {
            if let Some(ref endpoint) = self.daemon_endpoint {
                let mut rpc_args = Map::new();
                if let Some(ref out) = p.output_path {
                    rpc_args.insert("output_path".into(), Value::String(out.clone()));
                }
                if let Some(u) = udid.filter(|s| !s.trim().is_empty()) {
                    rpc_args.insert("udid".into(), Value::String(u.to_string()));
                }
                match Box::pin(self.try_dispatch_via_daemon(
                    endpoint,
                    "phone_diagnose",
                    &Value::Object(rpc_args),
                ))
                .await
                {
                    Some(res) => res.map(|(v, _)| v)?,
                    None => Box::pin(client.diagnose(p.output_path.as_deref())).await?,
                }
            } else {
                Box::pin(client.diagnose(p.output_path.as_deref())).await?
            }
        } else {
            serde_json::json!({ "ok": true })
        };

        if let Some(secs) = p.capture_traffic_secs {
            let traffic = Box::pin(self.dispatch_traffic_capture(
                secs,
                p.max_packets.unwrap_or(500),
                p.pcap_output_path.as_deref(),
                p.process_filter.as_deref(),
                udid,
            ))
            .await?;
            if let Some(obj) = payload.as_object_mut() {
                obj.insert("traffic".into(), traffic);
            }
        }

        if let Some(ref mode) = p.webview_mode
            && !mode.trim().is_empty()
        {
            let webview = Box::pin(self.dispatch_webview_readonly(
                mode,
                p.bundle_id.as_deref(),
                p.webview_arg.as_deref(),
                p.webview_collect_ms.unwrap_or(1500),
                udid,
            ))
            .await?;
            if let Some(obj) = payload.as_object_mut() {
                obj.insert("webview".into(), webview);
            }
        }

        if want_files {
            let remote_path = p.list_files_path.as_deref().unwrap_or("/");
            let files = Box::pin(self.dispatch_list_files(
                p.list_files_domain.as_deref(),
                p.bundle_id.as_deref(),
                remote_path,
                udid,
            ))
            .await?;
            if let Some(obj) = payload.as_object_mut() {
                obj.insert("files".into(), files);
            }
        }

        if want_history {
            let history = Box::pin(self.dispatch_screen_history(udid)).await?;
            if let Some(obj) = payload.as_object_mut() {
                obj.insert("screen_history".into(), history);
            }
        }

        if want_live_activities {
            let la = Box::pin(self.dispatch_live_activities(udid)).await?;
            if let Some(obj) = payload.as_object_mut() {
                obj.insert("live_activities".into(), la);
            }
        }

        if let Some(ref act) = p.mitm_action
            && !act.trim().is_empty()
        {
            let mitm = Box::pin(self.dispatch_mitm_proxy(
                act,
                p.mitm_listen.as_deref(),
                p.mitm_export_dir.as_deref(),
                p.mitm_clear.unwrap_or(false),
                udid,
            ))
            .await?;
            if let Some(obj) = payload.as_object_mut() {
                obj.insert("mitm_proxy".into(), mitm);
            }
        }

        Ok(payload)
    }

    fn enforce_local_control_policy(&self, name: &str, args: &Value) -> CoreResult<()> {
        if self.client.policy().allow_control {
            return Ok(());
        }
        // `phone_script` / `phone_eval` / `phone_repl` execute inside QuickJS with monotonic
        // `allow_control` clamping (each mutating `phone.*` host call checks
        // `self.policy.allow_control` and fails closed with `CONTROL_DISABLED`, while pure
        // read-only scripts succeed).
        if matches!(name, "phone_script" | "phone_eval" | "phone_repl") {
            return Ok(());
        }
        if tool_requires_control(name, args) {
            return Err(CoreError::coded(
                "CONTROL_DISABLED",
                "Mutating device control requires --allow-control.",
            ));
        }
        Ok(())
    }

    fn validate_mcp_tool_inputs(&self, name: &str, args: &Value) -> CoreResult<()> {
        // 1. Block `allow_while_locked` smuggling across `phone_act`, `phone_batch`, and daemon IPC.
        if matches!(name, "phone_act" | "phone_batch" | "phone_flow") {
            reject_allow_while_locked(args)?;
        }

        // 2. Reject silently-ignored unsupported doctor/syslog parameters explicitly.
        if name == "phone_doctor" {
            let fix_wifi = args
                .get("fix_wifi")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let touch_test = args
                .get("touch_test")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            if fix_wifi || touch_test {
                return Err(CoreError::coded(
                    "UNSUPPORTED",
                    "phone_doctor flags `fix_wifi` and `touch_test` are not supported; use `phone_connect` for Wi-Fi pairing or `phone_act` for touch actions",
                ));
            }
        }
        if name == "phone_syslog" {
            for field in ["output_path", "max_mb", "buffer_entries", "buffer_mb"] {
                if args.get(field).is_some_and(|v| !v.is_null()) {
                    return Err(CoreError::coded(
                        "UNSUPPORTED",
                        format!(
                            "phone_syslog parameter `{field}` is not supported; use `max`, `after`, `processes`, `apps`, `pid`, `level`, and `grep`"
                        ),
                    ));
                }
            }
        }

        // 3. Confine MCP output paths (`.png`/`.jpg` for screenshots, `.mp4` for recordings)
        //    before BOTH local and daemon dispatch.
        let requested_udid = args
            .get("udid")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let rt_dir = self
            .fleet
            .resolve(requested_udid)
            .map(|c| c.runtime_dir().to_path_buf())
            .unwrap_or_else(|_| self.runtime_dir());

        match name {
            "phone_observe" | "phone_wait_auth" => {
                if let Some(raw) = args
                    .get("output_path")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                {
                    confine_mcp_output_path(raw, &rt_dir, "screenshots", &["png", "jpg", "jpeg"])?;
                }
            }
            "phone_act" => {
                if let Some(raw) = args
                    .get("observe_output_path")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                {
                    confine_mcp_output_path(raw, &rt_dir, "screenshots", &["png", "jpg", "jpeg"])?;
                }
            }
            "phone_record" => {
                if let Some(raw) = args
                    .get("output_path")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                {
                    confine_mcp_output_path(raw, &rt_dir, "recordings", &["mp4"])?;
                }
            }
            _ => {}
        }

        Ok(())
    }

    async fn try_dispatch_via_daemon(
        &self,
        endpoint: &Path,
        name: &str,
        args: &Value,
    ) -> Option<CoreResult<(Value, Option<InlineImageBlock>)>> {
        if let Err(err) = self.enforce_local_control_policy(name, args) {
            return Some(Err(err));
        }
        if let Err(err) = self.validate_mcp_tool_inputs(name, args) {
            return Some(Err(err));
        }

        // MCP-instance workflow management, multi-device canvas orchestration, local
        // whisper.cpp audio pipelines, persistent sticky REPL sessions, and local help
        // execute on the MCP server.
        if matches!(
            name,
            "phone_manage_workflows" | "phone_audio" | "phone_canvas" | "phone_repl" | "phone_help"
        ) {
            return None;
        }
        // Shared `read` control leases execute directly against `<runtime_dir>/read_leases.json`.
        if name == "phone_control_lock"
            && args
                .get("kind")
                .or_else(|| args.get("access"))
                .and_then(Value::as_str)
                .is_some_and(|k| k.trim().eq_ignore_ascii_case("read"))
        {
            return None;
        }

        // `phone_doctor(install_ddi=true)` executes locally against the fleet client for Cryptex DDI.
        if name == "phone_doctor"
            && args
                .get("install_ddi")
                .and_then(Value::as_bool)
                .unwrap_or(false)
        {
            return None;
        }

        // Extended `phone_diagnose` modes (`capture_traffic_secs`, `webview_mode`, `list_files_*`,
        // `include_screen_history`, `include_live_activities`, `mitm_action`) compose daemon
        // sub-RPCs inside `dispatch_diagnose_extended`.
        if name == "phone_diagnose"
            && (args
                .get("capture_traffic_secs")
                .is_some_and(|v| !v.is_null())
                || args
                    .get("webview_mode")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .is_some_and(|s| !s.is_empty())
                || args
                    .get("list_files_domain")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .is_some_and(|s| !s.is_empty())
                || args
                    .get("list_files_path")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .is_some_and(|s| !s.is_empty())
                || args
                    .get("include_screen_history")
                    .and_then(Value::as_bool)
                    .unwrap_or(false)
                || args
                    .get("include_live_activities")
                    .and_then(Value::as_bool)
                    .unwrap_or(false)
                || args
                    .get("mitm_action")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .is_some_and(|s| !s.is_empty()))
        {
            return None;
        }

        // Purely local script listing/inspection or scripts subject to `--require-human-approval`
        // run in-process; read-only scripts (`allow_control = false`) route through the targeted
        // daemon with monotonic `allow_control: false` clamping so multi-device daemon routing
        // never falls back to a different local USB device.
        if name == "phone_script" {
            let list_only = args
                .get("list_only")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let show = args.get("show").and_then(Value::as_str).is_some();
            if list_only || show || self.client.policy().require_human_approval {
                return None;
            }
        }

        let mut params = match args.as_object() {
            Some(map) => map.clone(),
            None => Map::new(),
        };
        // Strip explicit JSON `null` fields so serde `#[serde(default)]` on daemon RPC structs
        // behaves identically to local `Option<T>` MCP parameter structs.
        params.retain(|_, v| !v.is_null());
        // Always strip any caller-supplied `_mcp_meta` before optionally injecting verified MCP `_meta`
        // so tool callers cannot spoof `_mcp_meta` inside tool arguments.
        params.remove(agent_iphone_core::MCP_META_PARAM_KEY);
        if let Some(meta) = CURRENT_MCP_META.try_with(Clone::clone).ok().flatten() {
            params.insert(agent_iphone_core::MCP_META_PARAM_KEY.into(), meta);
        }

        let mut rpc_method = name;

        if name == "phone_script" {
            params.insert(
                "allow_control".into(),
                Value::Bool(self.client.policy().allow_control),
            );
        }

        // Route `phone_pull(list_only=true)` to daemon `phone_list_files`.
        if name == "phone_pull"
            && params
                .get("list_only")
                .and_then(Value::as_bool)
                .unwrap_or(false)
        {
            rpc_method = "phone_list_files";
        }

        // Route extended `phone_batch` sub-modes (`pilot_goal`, `flow_yaml`, `explore`, `macro_recording`).
        if name == "phone_batch" {
            if params.contains_key("macro_recording") {
                return None;
            }
            if let Some(pilot_goal) = params
                .get("pilot_goal")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string)
            {
                if self.client.policy().require_human_approval {
                    return None;
                }
                params.insert("goal".into(), Value::String(pilot_goal));
                rpc_method = "phone_pilot";
            } else if let Some(flow_yaml) = params
                .get("flow_yaml")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string)
            {
                if self.client.policy().require_human_approval {
                    return None;
                }
                params.insert("content".into(), Value::String(flow_yaml));
                rpc_method = "phone_flow";
            } else if params
                .get("explore")
                .and_then(Value::as_bool)
                .unwrap_or(false)
            {
                if let Some(bid) = params.remove("bundle_id") {
                    params.entry("confinement_bundle_id").or_insert(bid);
                }
                rpc_method = "phone_explore";
            }
        }

        // Monotonically enforce `--require-human-approval` and `--require-passkey` across daemon
        // IPC even if the shared background daemon was launched without those flags (`B2`/`M2`).
        if self.client.policy().require_human_approval
            && matches!(
                rpc_method,
                "phone_act" | "phone_batch" | "phone_fill_secret" | "phone_webview"
            )
        {
            params.insert("require_human_approval".into(), Value::Bool(true));
        }
        // Monotonically enforce `--require-passkey` across EVERY forwarded daemon RPC (including
        // `phone_act`, `phone_batch`, `phone_fill_secret`, `phone_webview`, `phone_pilot`,
        // `phone_flow`, `phone_script`, `phone_explore`); `dispatch_ipc_method` strips the flag
        // before inner method deserialization and scopes `FORCE_REQUIRE_PASSKEY`.
        if self.client.always_require_passkey() {
            params.insert("require_passkey".into(), Value::Bool(true));
        }

        // Strip any untrusted internal transport keys smuggled in tool arguments before stamping
        // verified MCP session, process-liveness, and lock-policy metadata.
        for internal_key in [
            "_process_bound",
            "_owner_pid",
            "_owner_start_ticks",
            "_lock_policy",
            "_allow_auto_acquire",
        ] {
            params.remove(internal_key);
        }

        // Ensure per-process session isolation, process-bound PID liveness, and adaptive lock
        // policy propagation across EVERY MCP call routed to the shared daemon.
        let explicit_sk = params
            .get("session_key")
            .and_then(Value::as_str)
            .map(ToString::to_string);
        if let Some(sk) = self.resolve_session_key(explicit_sk) {
            params.insert("session_key".into(), Value::String(sk));
        }
        let proc_id = current_process_identity();
        params.insert("_process_bound".into(), Value::Bool(true));
        params.insert("_owner_pid".into(), Value::from(proc_id.pid));
        if let Some(ticks) = proc_id.start_ticks {
            params.insert("_owner_start_ticks".into(), Value::from(ticks));
        }
        params.insert(
            "_lock_policy".into(),
            Value::String(self.lock_policy.as_str().to_string()),
        );
        params.insert(
            "_allow_auto_acquire".into(),
            Value::Bool(self.client.policy().allow_control),
        );
        let touched_udid = params
            .get("udid")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        self.touched_daemon_udids
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(touched_udid);

        // Preserve MCP's default `include_image: true` across observation-producing tools.
        if matches!(
            rpc_method,
            "phone_observe" | "phone_batch" | "phone_wait" | "phone_wait_auth"
        ) && params.get("include_image").is_none_or(Value::is_null)
        {
            params.insert("include_image".into(), Value::Bool(true));
        }

        // Keep relative runtime-confined paths untouched so daemon's
        // `confine_host_path_in_runtime_dir` resolves them identically to local execution
        // (do NOT rewrite relative paths against `current_dir()`).
        if rpc_method == "phone_ddi"
            && let Some(raw) = params.get("ddi_dir").and_then(Value::as_str)
            && !raw.trim().is_empty()
        {
            params.insert("ddi_dir".into(), Value::String(resolve_abs_path(raw)));
        }

        // Normalize `phone_crashes` parameters for exact local/daemon parity.
        let crashes_limit = if rpc_method == "phone_crashes" {
            let lim = params
                .get("limit")
                .and_then(Value::as_u64)
                .map(|v| v as usize)
                .unwrap_or(20);
            params.insert("limit".into(), Value::from(lim));
            Some(lim)
        } else {
            None
        };
        let crashes_process = if rpc_method == "phone_crashes" {
            params
                .get("process")
                .and_then(Value::as_str)
                .map(ToString::to_string)
        } else {
            None
        };
        let crashes_include_retired = if rpc_method == "phone_crashes" {
            let inc = params
                .get("include_retired")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            params.insert("include_retired".into(), Value::Bool(inc));
            Some(inc)
        } else {
            None
        };

        match call_ipc(endpoint, rpc_method, Value::Object(params)).await {
            Ok(mut payload) => {
                if matches!(rpc_method, "phone_capabilities" | "phone_status")
                    && !self.client.policy().allow_control
                {
                    if let Some(obj) = payload.as_object_mut() {
                        obj.insert("control_enabled".into(), Value::Bool(false));
                    }
                }
                if rpc_method == "phone_crashes"
                    && let Some(obj) = payload.as_object_mut()
                {
                    obj.entry("platform".to_string())
                        .or_insert_with(|| Value::String(self.client.platform().to_string()));
                    obj.insert(
                        "process_filter".into(),
                        crashes_process.map(Value::String).unwrap_or(Value::Null),
                    );
                    if let Some(lim) = crashes_limit {
                        obj.insert("limit".into(), Value::from(lim));
                    }
                    if let Some(inc) = crashes_include_retired {
                        obj.insert("include_retired".into(), Value::Bool(inc));
                    }
                }
                let img = extract_top_or_nested_inline_image(&mut payload);
                Some(Ok((payload, img)))
            }
            Err(err) if is_daemon_unreachable(&err) => None,
            Err(err) => Some(Err(err)),
        }
    }

    async fn dispatch_tool_local(
        &self,
        name: &str,
        args: Value,
    ) -> CoreResult<(Value, Option<InlineImageBlock>)> {
        let requested_udid: Option<String> = args
            .get("udid")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        let client = if matches!(
            name,
            "phone_devices" | "phone_connect" | "phone_manage_workflows" | "phone_canvas"
        ) {
            Arc::clone(&self.client)
        } else {
            self.fleet.resolve(requested_udid.as_deref())?
        };

        // Enforce local read-only control policy, validate inputs, and run adaptive/strict/advisory
        // control-lock admission BEFORE opening a trajectory step so malformed calls never touch
        // the lock, denied competing callers never pollute another session's trajectory, and
        // auto-acquired leases capture Step #1 natively.
        self.enforce_local_control_policy(name, &args)?;
        self.validate_mcp_tool_inputs(name, &args)?;
        let explicit_sk = args
            .get("session_key")
            .and_then(Value::as_str)
            .map(ToString::to_string);
        let resolved_sk = self.resolve_session_key(explicit_sk);
        let owner_hint = args
            .get("owner")
            .and_then(Value::as_str)
            .map(ToString::to_string);
        let proc_id = current_process_identity();
        let admit = client
            .ensure_admitted_for_call(
                name,
                &args,
                Some(self.lock_policy),
                self.client.policy().allow_control,
                resolved_sk.as_deref(),
                owner_hint.as_deref(),
                Some(proc_id),
                "mcp",
            )
            .await?;

        let started_at = std::time::Instant::now();
        let should_record = client.trajectory().is_enabled()
            && !matches!(name, "phone_trajectory_status" | "phone_fleet_devices");
        let is_lock_tool = matches!(name, "phone_control_lock" | "phone_wait_ready");
        let mcp_meta = CURRENT_MCP_META.try_with(Clone::clone).ok().flatten();
        let req_snapshot = should_record.then(|| args.clone());
        let step_token = if should_record {
            let lease_snap = client
                .control_lock_ref()
                .active_lease_snapshot()
                .ok()
                .flatten();
            let halted = client.trajectory_halted_reason();
            client
                .trajectory()
                .check_lease_expiry(lease_snap.as_ref(), halted);
            if halted.is_none() {
                client
                    .trajectory()
                    .begin_step("mcp", None, lease_snap.as_ref())
            } else {
                None
            }
        } else {
            None
        };

        let ctx = agent_iphone_core::TrajectoryCallContext {
            in_outer_step: true,
            source: "mcp",
            parent_seq: client.trajectory().current_next_seq(),
            step_id: step_token.as_ref().map(|t| t.step_id()),
            suppress_unchanged_screenshots: false,
        };
        let call_meta = Arc::new(agent_iphone_core::TrajectoryCallMeta::new(
            name.to_string(),
            "mcp",
            Some(std::process::id()),
            None,
            mcp_meta.clone(),
            req_snapshot.clone().unwrap_or(Value::Null),
            started_at,
        ));

        let result = agent_iphone_core::TRAJECTORY_CALL_META
            .scope(
                Arc::clone(&call_meta),
                agent_iphone_core::TRAJECTORY_CALL_CONTEXT.scope(
                    ctx,
                    Box::pin(self.dispatch_tool_local_inner(
                        name,
                        args,
                        Arc::clone(&client),
                        requested_udid,
                    )),
                ),
            )
            .await;

        let rolled_back = match &result {
            Err(err) => {
                client
                    .maybe_rollback_auto_acquire(&admit, resolved_sk.as_deref(), err)
                    .await
            }
            Ok(_) => false,
        };

        if should_record && !rolled_back {
            let step_input = match &result {
                Ok((val, _)) => agent_iphone_core::StepRecordInput {
                    method: name.to_string(),
                    peer_pid: Some(std::process::id()),
                    peer_uid: None,
                    mcp_meta,
                    request: req_snapshot.unwrap_or(Value::Null),
                    ok: true,
                    error_code: None,
                    error_message: None,
                    response: Some(val.clone()),
                },
                Err(err) => agent_iphone_core::StepRecordInput {
                    method: name.to_string(),
                    peer_pid: Some(std::process::id()),
                    peer_uid: None,
                    mcp_meta,
                    request: req_snapshot.unwrap_or(Value::Null),
                    ok: false,
                    error_code: Some(err.code().to_string()),
                    error_message: Some(err.to_string()),
                    response: None,
                },
            };
            let opened_sid = if result.is_ok() && is_lock_tool {
                call_meta.opened_session_id()
            } else {
                None
            };
            if let Some(tok) = step_token {
                let recorded = client
                    .trajectory()
                    .finish_step(Some(tok), step_input.clone());
                if recorded.is_none()
                    && let Some(ref sid) = opened_sid
                {
                    client
                        .trajectory()
                        .record_post_acquire_step("mcp", started_at, sid, step_input);
                }
            } else if let Some(ref sid) = opened_sid {
                client
                    .trajectory()
                    .record_post_acquire_step("mcp", started_at, sid, step_input);
            }
        }
        result
    }

    async fn dispatch_tool_local_inner(
        &self,
        name: &str,
        args: Value,
        client: Arc<PhoneClient>,
        requested_udid: Option<String>,
    ) -> CoreResult<(Value, Option<InlineImageBlock>)> {
        self.enforce_local_control_policy(name, &args)?;
        self.validate_mcp_tool_inputs(name, &args)?;

        match name {
            "phone_devices" => {
                let p: DevicesParams = serde_json::from_value(args).unwrap_or_default();
                let res = client
                    .devices_with_options(p.include_mdns.unwrap_or(false))
                    .await?;
                Ok((res, None))
            }
            "phone_capabilities" => Ok((client.capabilities().await, None)),
            "phone_status" => Ok((Box::pin(client.status()).await?, None)),
            "phone_control_lock" => {
                let action_alias = args
                    .get("action")
                    .and_then(Value::as_str)
                    .map(ToString::to_string);
                let p: ControlLockParams = serde_json::from_value(args)?;
                let raw_op = p
                    .operation
                    .as_deref()
                    .or(action_alias.as_deref())
                    .unwrap_or("status")
                    .trim()
                    .to_ascii_lowercase();
                let lease_kind = match p.kind.as_deref().or(p.access.as_deref()) {
                    Some(raw_k) if !raw_k.trim().is_empty() => {
                        LeaseKind::parse(raw_k).ok_or_else(|| {
                            CoreError::coded(
                                "INVALID_PARAMS",
                                format!(
                                    "Unsupported lease kind {raw_k:?}; expected 'read' or 'control'"
                                ),
                            )
                        })?
                    }
                    _ => LeaseKind::Control,
                };
                let sk = self.resolve_session_key(p.session_key);
                if matches!(raw_op.as_str(), "wait" | "watch") {
                    let resp = Box::pin(client.wait_control_lock_with_process(
                        &WaitLockOptions {
                            session_key: sk,
                            owner: p.owner,
                            reason: p.reason,
                            ttl: p.ttl,
                            auto_acquire: p.auto_acquire.unwrap_or(false),
                            timeout: p.timeout,
                            interval: p.interval,
                        },
                        Some(current_process_identity()),
                    ))
                    .await?;
                    Ok((serde_json::to_value(resp)?, None))
                } else {
                    let resp = client
                        .control_lock_with_kind(
                            &raw_op,
                            lease_kind,
                            sk.as_deref(),
                            p.owner.as_deref(),
                            p.reason.as_deref(),
                            p.ttl,
                            p.end_keep_awake.unwrap_or(false),
                            Some(current_process_identity()),
                        )
                        .await?;
                    Ok((serde_json::to_value(resp)?, None))
                }
            }
            "phone_repl" => {
                let p: ReplParams = serde_json::from_value(args)?;
                let sk = self.resolve_session_key(p.session_key);
                let code_trimmed = p.code.as_deref().map(str::trim).unwrap_or("");
                if p.status.unwrap_or(false) && code_trimmed.is_empty() && !p.reset.unwrap_or(false)
                {
                    let status = client.sticky_repl().status(sk.as_deref());
                    return Ok((
                        serde_json::json!({
                            "ok": true,
                            "initialized": status.is_some(),
                            "status": status,
                            "taint": client.session_taint().snapshot(),
                            "human_yield": client.human_yield().snapshot(),
                        }),
                        None,
                    ));
                }
                if p.reset.unwrap_or(false) && code_trimmed.is_empty() {
                    client
                        .sticky_repl()
                        .wipe_session(sk.as_deref(), "explicit_reset");
                    client
                        .app_guides()
                        .reset_session(sk.as_deref().unwrap_or("default"));
                    let status = client.sticky_repl().status(sk.as_deref());
                    return Ok((
                        serde_json::json!({
                            "ok": true,
                            "reset": true,
                            "status": status,
                        }),
                        None,
                    ));
                }
                if code_trimmed.is_empty() {
                    return Err(CoreError::coded(
                        "INVALID_PARAMS",
                        "phone_repl requires `code`, or set `status=true` or `reset=true`.",
                    ));
                }
                let timeout_secs = p.timeout_s.unwrap_or(30.0);
                if !timeout_secs.is_finite() || timeout_secs <= 0.0 {
                    return Err(CoreError::coded(
                        "INVALID_PARAMS",
                        "phone_repl `timeout_s` must be a finite positive number.",
                    ));
                }
                let res = client
                    .eval_repl(ReplEvalOptions {
                        code: p.code,
                        reset: p.reset.unwrap_or(false),
                        status_only: p.status.unwrap_or(false),
                        timeout_s: Some(timeout_secs.clamp(0.1, 120.0)),
                        session_key: sk,
                    })
                    .await?;
                Ok((serde_json::to_value(res)?, None))
            }
            "phone_help" => {
                let p: HelpParams = serde_json::from_value(args)?;
                let sk = self.resolve_session_key(p.session_key);
                let default_kind = if p
                    .app
                    .as_deref()
                    .map(str::trim)
                    .is_some_and(|s| !s.is_empty())
                {
                    "app_guide"
                } else {
                    "api"
                };
                let kind = p
                    .kind
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or(default_kind)
                    .to_ascii_lowercase();
                match kind.as_str() {
                    "app_guide" | "guide" | "app" => {
                        let target = p
                            .app
                            .as_deref()
                            .or(p.topic.as_deref())
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .ok_or_else(|| {
                                CoreError::coded(
                                    "INVALID_PARAMS",
                                    "phone_help(kind=\"app_guide\") requires `app` (bundle ID or app name).",
                                )
                            })?;
                        let lookup =
                            client.app_guide(sk.as_deref(), target, p.force.unwrap_or(false));
                        Ok((serde_json::to_value(lookup)?, None))
                    }
                    "list_apps" | "apps" | "list" => {
                        let guides = client.app_guides().list();
                        Ok((
                            serde_json::json!({
                                "ok": true,
                                "count": guides.len(),
                                "apps": guides,
                            }),
                            None,
                        ))
                    }
                    _ => {
                        let topic = p.topic.as_deref().map(str::trim).filter(|s| !s.is_empty());
                        let help_text = quickjs_api_help(topic);
                        let available_apps: Vec<String> = client
                            .app_guides()
                            .list()
                            .into_iter()
                            .map(|g| g.bundle_id)
                            .collect();
                        Ok((
                            serde_json::json!({
                                "ok": true,
                                "topic": topic.unwrap_or("overview"),
                                "help": help_text,
                                "available_app_guides": available_apps,
                            }),
                            None,
                        ))
                    }
                }
            }
            "phone_apps" => {
                let p: AppsParams = serde_json::from_value(args)?;
                let apps = client
                    .apps(
                        p.query.as_deref(),
                        p.include_hidden.unwrap_or(false),
                        p.include_internal.unwrap_or(false),
                    )
                    .await?;
                Ok((
                    serde_json::json!({ "ok": true, "count": apps.len(), "apps": apps }),
                    None,
                ))
            }
            "phone_icons" => {
                let icons = client.icons().await?;
                Ok((
                    serde_json::json!({ "ok": true, "count": icons.len(), "icons": icons }),
                    None,
                ))
            }
            "phone_ax" => {
                let p: AxParams = serde_json::from_value(args)?;
                Ok((client.ax_walk(p.max_elements).await?, None))
            }
            "phone_push" => {
                let p: PushParams = serde_json::from_value(args)?;
                let domain = p
                    .domain
                    .as_deref()
                    .and_then(FileDomain::parse)
                    .unwrap_or(FileDomain::Temporary);
                let transport = if p.transport.as_deref() == Some("afc") {
                    FileTransport::Afc
                } else {
                    FileTransport::Coredevice
                };
                let sk = self.resolve_session_key(p.session_key);
                let res = client
                    .push_file(
                        &PathBuf::from(&p.local_path),
                        &p.remote_path,
                        domain,
                        p.identifier.as_deref(),
                        transport,
                        sk.as_deref(),
                    )
                    .await?;
                Ok((res, None))
            }
            "phone_pull" => {
                let p: PullParams = serde_json::from_value(args)?;
                if p.list_only.unwrap_or(false) {
                    let domain = p
                        .domain
                        .as_deref()
                        .and_then(FileDomain::parse)
                        .unwrap_or(FileDomain::AppDataContainer);
                    let res = Box::pin(client.list_files(
                        domain,
                        p.identifier.as_deref(),
                        &p.remote_path,
                    ))
                    .await?;
                    return Ok((res, None));
                }
                let local_path = p
                    .local_path
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        CoreError::coded(
                            "INVALID_PARAMS",
                            "phone_pull requires `local_path` unless `list_only=true`.",
                        )
                    })?;
                let domain = p
                    .domain
                    .as_deref()
                    .and_then(FileDomain::parse)
                    .unwrap_or(FileDomain::Temporary);
                let transport = if p.transport.as_deref() == Some("afc") {
                    FileTransport::Afc
                } else {
                    FileTransport::Coredevice
                };
                let res = client
                    .pull_file(
                        &p.remote_path,
                        &PathBuf::from(local_path),
                        p.overwrite.unwrap_or(false),
                        domain,
                        p.identifier.as_deref(),
                        transport,
                    )
                    .await?;
                Ok((res, None))
            }
            "phone_observe" => {
                let p: ObserveParams = serde_json::from_value(args)?;
                let wants_compact_tree = matches!(
                    p.format
                        .as_deref()
                        .map(|s| s.trim().to_ascii_lowercase())
                        .as_deref(),
                    Some("tree" | "diff")
                );
                let opts = ObserveOptions {
                    output_path: p.output_path,
                    method: p.method,
                    elements_mode: p.elements_mode,
                    ocr_lang: p.ocr_lang,
                    max_dim: p.max_dim.map(|m| m.min(MAX_MCP_INLINE_IMAGE_DIM)),
                    region: p.region.map(|r| RegionCrop {
                        x: r.x,
                        y: r.y,
                        width: r.width,
                        height: r.height,
                    }),
                    grid: p.grid.unwrap_or(false),
                    grid_step: p.grid_step,
                    som: p.som.unwrap_or(false),
                    include_diff: p.include_diff.unwrap_or(false),
                    point_coords: p.point_coords.unwrap_or(false),
                    include_image: p.include_image.unwrap_or(true),
                    image_format: p.image_format,
                    image_quality: p.image_quality,
                    wait_stable: p.wait_stable.unwrap_or(false),
                    stable_timeout: p.stable_timeout,
                    stable_settle: p.stable_settle,
                    stable_poll_interval: p.stable_poll_interval,
                    stable_threshold: p.stable_threshold,
                    session_key: self.resolve_session_key(p.session_key),
                    skip_icon_detector: false,
                    format: p.format,
                    query: p.query,
                    scope: p.scope,
                    interactive: p.interactive.unwrap_or(false),
                    max_depth: p.max_depth,
                    auto_settle_ms: p.auto_settle_ms,
                };
                let mut obs = Box::pin(client.observe(&opts)).await?;
                let img = obs.inline_image.take();
                let mut val = serde_json::to_value(obs)?;
                if wants_compact_tree
                    && val.get("tree").is_some()
                    && let Some(obj) = val.as_object_mut()
                {
                    obj.remove("elements");
                }
                Ok((val, img))
            }
            "phone_act" => {
                reject_allow_while_locked(&args)?;
                let mut clean_args = args;
                if let Some(obj) = clean_args.as_object_mut() {
                    obj.remove("udid");
                    obj.remove("allow_while_locked");
                    obj.retain(|_, v| !v.is_null());
                }
                let mut act: PhoneAction = serde_json::from_value(clean_args)?;
                act.allow_while_locked = false;
                act.session_key = self.resolve_session_key(act.session_key);
                let mut res = Box::pin(client.act(&act)).await?;
                let img = extract_nested_inline_image(&mut res);
                Ok((res, img))
            }
            "phone_batch" => {
                let p: BatchParams = serde_json::from_value(args)?;
                let sk = self.resolve_session_key(p.session_key);
                if let Some(pilot_goal) = p
                    .pilot_goal
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    let provider_raw = p
                        .pilot_provider
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .unwrap_or("openai");
                    let provider = PilotProvider::parse(provider_raw).ok_or_else(|| {
                        CoreError::coded(
                            "INVALID_PARAMS",
                            format!(
                                "unsupported pilot_provider {provider_raw:?}; expected openai or anthropic"
                            ),
                        )
                    })?;
                    let default_base = match provider {
                        PilotProvider::OpenAiCompatible => "https://api.openai.com/v1",
                        PilotProvider::AnthropicMessages => "https://api.anthropic.com",
                    };
                    let env_base = std::env::var(agent_iphone_core::PILOT_BASE_URL_ENV)
                        .ok()
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty());
                    let base_url = p
                        .pilot_base_url
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(ToString::to_string)
                        .or(env_base)
                        .unwrap_or_else(|| default_base.to_string());
                    let model = p
                        .pilot_model
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .unwrap_or("gpt-4o");
                    let mut cfg = PilotConfig::new(pilot_goal, provider, &base_url, model);
                    let effective_handle = p
                        .pilot_api_key_handle
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(ToString::to_string)
                        .or_else(|| {
                            std::env::var(agent_iphone_core::PILOT_API_KEY_HANDLE_ENV)
                                .ok()
                                .map(|s| s.trim().to_string())
                                .filter(|s| !s.is_empty())
                        });
                    if let Some(ref handle) = effective_handle {
                        cfg = cfg.with_api_key_handle(handle);
                    }
                    // B1: Untrusted MCP callers MUST pass strict endpoint & secret-handle policy
                    // BEFORE any secret resolution or device observation occurs.
                    agent_iphone_core::validate_pilot_config_policy(&cfg)?;
                    if let Some(ms) = p.max_steps {
                        cfg = cfg.with_max_steps(ms);
                    }
                    if let Some(dur_s) = p.max_duration_secs
                        && dur_s.is_finite()
                        && dur_s > 0.0
                    {
                        cfg = cfg.with_max_duration(Duration::from_secs_f64(dur_s));
                    }
                    if let Some(ref sk_val) = sk {
                        cfg = cfg.with_session_key(sk_val);
                    }
                    cfg = cfg.with_confirm_risky(p.confirm_risky.unwrap_or(false));
                    cfg = cfg.with_require_passkey(self.client.always_require_passkey());
                    let res = Box::pin(client.run_pilot(&cfg)).await?;
                    return Ok((res, None));
                }
                if let Some(flow_yaml) = p.flow_yaml.filter(|s| !s.trim().is_empty()) {
                    let flow_args: HashMap<String, String> = p
                        .args
                        .unwrap_or_default()
                        .into_iter()
                        .map(|(k, v)| {
                            let s = v
                                .as_str()
                                .map(ToString::to_string)
                                .unwrap_or_else(|| v.to_string());
                            (k, s)
                        })
                        .collect();
                    let opts = FlowRunOptions {
                        args: flow_args,
                        stop_on_error: p.stop_on_error.unwrap_or(true),
                        session_key: sk,
                        confirm_risky: p.confirm_risky.unwrap_or(false),
                    };
                    let res = Box::pin(client.run_flow(&flow_yaml, opts)).await?;
                    return Ok((res, None));
                }
                if let Some(macro_val) = p.macro_recording {
                    reject_allow_while_locked(&macro_val)?;
                    let mut recording: MacroRecording = serde_json::from_value(macro_val)?;
                    let require_human = client.policy().require_human_approval;
                    for step in &mut recording.steps {
                        if step.action.allow_while_locked {
                            return Err(CoreError::coded(
                                "OPERATOR_ONLY",
                                "allow_while_locked is restricted to local operator CLI and cannot be set over MCP",
                            ));
                        }
                        step.action.allow_while_locked = false;
                        if step.action.session_key.is_none() {
                            step.action.session_key = sk.clone();
                        }
                        if require_human {
                            step.action.require_human_approval = true;
                        }
                    }
                    let outcome = Box::pin(MacroReplayer::new(&client).replay(&recording)).await?;
                    let completed = outcome.is_completed();
                    let mut val = serde_json::to_value(&outcome)?;
                    if let Some(obj) = val.as_object_mut() {
                        obj.insert("ok".into(), Value::Bool(completed));
                    }
                    return Ok((val, None));
                }
                if p.explore.unwrap_or(false) {
                    let defaults = ExploreOptions::default();
                    let opts = ExploreOptions {
                        max_steps: p.max_steps.unwrap_or(defaults.max_steps),
                        max_depth: p.max_depth.unwrap_or(defaults.max_depth),
                        confinement_bundle_id: p.bundle_id,
                        session_key: sk,
                        step_delay_ms: defaults.step_delay_ms,
                    };
                    let res = Box::pin(client.explore_ui(opts)).await?;
                    return Ok((res, None));
                }
                let steps: Vec<Value> = p.steps.into_iter().map(Value::Object).collect();
                let mut res = Box::pin(client.batch_with_options(
                    &steps,
                    p.args.as_ref(),
                    &BatchOptions {
                        stop_on_error: p.stop_on_error.unwrap_or(true),
                        observe_after: p.observe_after.unwrap_or(false),
                        observe_elements: p.observe_elements,
                        som: p.som.unwrap_or(false),
                        point_coords: p.point_coords.unwrap_or(false),
                        include_image: p.include_image.unwrap_or(true),
                        list_elements_at_end: p.list_elements_at_end.unwrap_or(false),
                        require_human_approval: client.policy().require_human_approval,
                        session_key: sk,
                    },
                ))
                .await?;
                let img = extract_nested_inline_image(&mut res);
                Ok((res, img))
            }
            "phone_pause" => {
                let p: PauseParams = serde_json::from_value(args)?;
                Ok((client.release_hid_for_human(p.reason).await?, None))
            }
            "phone_wait" => {
                let p: WaitParams = serde_json::from_value(args)?;
                let opts = WaitOptions {
                    text: p.text,
                    label: p.label,
                    identifier: p.identifier,
                    gone_text: p.gone_text,
                    gone_identifier: None,
                    screen_changed: p.screen_changed.unwrap_or(false),
                    since_observation_id: p.since_observation_id,
                    timeout: p.timeout,
                    interval: p.interval,
                    method: p.method,
                    ocr_lang: p.ocr_lang,
                    max_dim: p.max_dim,
                    point_coords: p.point_coords.unwrap_or(false),
                    include_image: p.include_image.unwrap_or(true),
                    image_format: p.image_format,
                    image_quality: p.image_quality,
                    session_key: self.resolve_session_key(p.session_key),
                };
                let mut res = Box::pin(client.wait(&opts)).await?;
                let img = extract_nested_inline_image(&mut res);
                Ok((res, img))
            }
            "phone_wait_auth" => {
                let p: WaitAuthParams = serde_json::from_value(args)?;
                let opts = WaitAuthOptions {
                    timeout: p.timeout,
                    interval: p.interval,
                    threshold: p.threshold,
                    settle: p.settle,
                    settle_threshold: p.settle_threshold,
                    ignore_top_ratio: p.ignore_top_ratio,
                    pixel_delta: p.pixel_delta,
                    output_path: p.output_path,
                    method: p.method,
                    max_dim: p.max_dim,
                    until_unlocked: p.until_unlocked.unwrap_or(false),
                    settle_delay: p.settle_delay,
                    point_coords: p.point_coords.unwrap_or(false),
                    include_image: p.include_image.unwrap_or(true),
                    image_format: p.image_format,
                    image_quality: p.image_quality,
                    session_key: self.resolve_session_key(p.session_key),
                };
                let mut res = Box::pin(client.wait_auth(&opts)).await?;
                let img = extract_nested_inline_image(&mut res);
                Ok((res, img))
            }
            "phone_wait_ready" => {
                let p: WaitReadyParams = serde_json::from_value(args)?;
                let opts = WaitReadyOptions {
                    timeout: p.timeout,
                    interval: p.interval,
                    wait_lock: p.wait_lock.unwrap_or(true),
                    wait_unlocked: p.wait_unlocked.unwrap_or(true),
                    wait_unpaused: p.wait_unpaused.unwrap_or(true),
                    gone_bundle_id: p.gone_bundle_id,
                    gone_bundle_ids: p.gone_bundle_ids.unwrap_or_default(),
                    gone_app: p.gone_app,
                    gone_apps: p.gone_apps.unwrap_or_default(),
                    auto_acquire: p.auto_acquire.unwrap_or(false),
                    owner: p.owner,
                    reason: p.reason,
                    ttl: p.ttl,
                    session_key: self.resolve_session_key(p.session_key),
                };
                Ok((
                    Box::pin(
                        client.wait_ready_with_process(&opts, Some(current_process_identity())),
                    )
                    .await?,
                    None,
                ))
            }
            "phone_doctor" => {
                let p: DoctorParams = serde_json::from_value(args)?;
                let udid = requested_udid.as_deref();
                let mut res = if let Some(ref endpoint) = self.daemon_endpoint {
                    let mut doc_args = Map::new();
                    if let Some(rs) = p.reset_stream {
                        doc_args.insert("reset_stream".into(), Value::Bool(rs));
                    }
                    if let Some(dc) = p.device_checks {
                        doc_args.insert("device_checks".into(), Value::Bool(dc));
                    }
                    if let Some(fw) = p.fix_wifi {
                        doc_args.insert("fix_wifi".into(), Value::Bool(fw));
                    }
                    if let Some(tt) = p.touch_test {
                        doc_args.insert("touch_test".into(), Value::Bool(tt));
                    }
                    if let Some(u) = udid {
                        doc_args.insert("udid".into(), Value::String(u.to_string()));
                    }
                    match Box::pin(self.try_dispatch_via_daemon(
                        endpoint,
                        "phone_doctor",
                        &Value::Object(doc_args),
                    ))
                    .await
                    {
                        Some(r) => r.map(|(v, _)| v)?,
                        None => {
                            Box::pin(client.doctor(
                                p.reset_stream.unwrap_or(false),
                                p.device_checks.unwrap_or(false),
                            ))
                            .await?
                        }
                    }
                } else {
                    Box::pin(client.doctor(
                        p.reset_stream.unwrap_or(false),
                        p.device_checks.unwrap_or(false),
                    ))
                    .await?
                };
                if p.install_ddi.unwrap_or(false) {
                    let ddi_dir_opt = p
                        .ddi_dir
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty());
                    let (ddi_install, ddi_status) = if let Some(ref endpoint) = self.daemon_endpoint
                    {
                        let mut mount_args = Map::new();
                        mount_args.insert("action".into(), Value::String("mount".into()));
                        if let Some(dir) = ddi_dir_opt {
                            mount_args.insert("ddi_dir".into(), Value::String(dir.to_string()));
                        }
                        if let Some(u) = udid {
                            mount_args.insert("udid".into(), Value::String(u.to_string()));
                        }
                        match Box::pin(self.try_dispatch_via_daemon(
                            endpoint,
                            "phone_ddi",
                            &Value::Object(mount_args),
                        ))
                        .await
                        {
                            Some(mount_res) => {
                                let installed = mount_res.map(|(v, _)| v)?;
                                let mut status_args = Map::new();
                                status_args.insert("action".into(), Value::String("status".into()));
                                if let Some(u) = udid {
                                    status_args.insert("udid".into(), Value::String(u.to_string()));
                                }
                                let status = match Box::pin(self.try_dispatch_via_daemon(
                                    endpoint,
                                    "phone_ddi",
                                    &Value::Object(status_args),
                                ))
                                .await
                                {
                                    Some(st_res) => st_res.map(|(v, _)| v)?,
                                    None => Box::pin(client.ddi_status()).await?,
                                };
                                (installed, status)
                            }
                            None => {
                                let installed = Box::pin(
                                    client.auto_mount_ddi(ddi_dir_opt.map(Path::new), None),
                                )
                                .await?;
                                let status = Box::pin(client.ddi_status()).await?;
                                (installed, status)
                            }
                        }
                    } else {
                        let installed =
                            Box::pin(client.auto_mount_ddi(ddi_dir_opt.map(Path::new), None))
                                .await?;
                        let status = Box::pin(client.ddi_status()).await?;
                        (installed, status)
                    };
                    if let Some(obj) = res.as_object_mut() {
                        if let Some(mc) = ddi_status.get("mounted_cryptexes").cloned() {
                            obj.insert("mounted_cryptexes".into(), mc);
                        }
                        obj.insert("ddi_install".into(), ddi_install);
                        obj.insert("ddi_status".into(), ddi_status);
                    }
                }
                Ok((res, None))
            }
            "phone_read" => {
                let p: ReadParams = serde_json::from_value(args)?;
                let res = client
                    .read_with_options(&ReadOptions {
                        app_only: p.app_only.unwrap_or(false),
                        include_offscreen: p.include_offscreen.unwrap_or(false),
                        full: p.full.unwrap_or(false),
                        raw: p.raw.unwrap_or(false),
                        max_age_ms: p.max_age_ms,
                        fallback: p.fallback,
                        format: p.format,
                        query: p.query,
                        scope: p.scope,
                        interactive: p.interactive.unwrap_or(false),
                        max_depth: p.max_depth,
                        max_chars: p.max_chars,
                        include_bounds: p.include_bounds.unwrap_or(false),
                        auto_settle_ms: p.auto_settle_ms,
                    })
                    .await?;
                Ok((res, None))
            }
            "phone_find" => {
                let p: FindParams = serde_json::from_value(args)?;
                let res = client
                    .find(&p.selector, p.include_offscreen.unwrap_or(false), p.limit)
                    .await?;
                Ok((res, None))
            }
            "phone_syslog" => {
                let p: SyslogParams = serde_json::from_value(args)?;
                let filter = SyslogFilter {
                    after: p.after,
                    pid: p.pid,
                    processes: p.processes.unwrap_or_default(),
                    apps: p.apps.unwrap_or_default(),
                    level: p.level,
                    grep: p.grep,
                    max: p.max,
                };
                Ok((client.syslog(&p.action, &filter).await?, None))
            }
            "phone_record" => {
                let p: RecordParams = serde_json::from_value(args)?;
                Ok((
                    client
                        .record(
                            &p.action,
                            p.output_path.as_deref(),
                            p.display_id,
                            p.rotation,
                            p.max_seconds,
                        )
                        .await?,
                    None,
                ))
            }
            "phone_script" => {
                let p: ScriptParams = serde_json::from_value(args)?;
                if p.list_only.unwrap_or(false) {
                    let scripts = list_scripts();
                    return Ok((serde_json::json!({ "ok": true, "scripts": scripts }), None));
                }
                if let Some(ref show_name) = p.show {
                    let found = find_script(show_name).ok_or_else(|| {
                        CoreError::coded(
                            "NOT_FOUND",
                            format!("saved script {show_name:?} not found"),
                        )
                    })?;
                    return Ok((serde_json::json!({ "ok": true, "script": found }), None));
                }
                let code = if let Some(c) = p.code.or(p.script) {
                    c
                } else if let Some(ref n) = p.name {
                    find_script(n)
                        .ok_or_else(|| {
                            CoreError::coded("NOT_FOUND", format!("saved script {n:?} not found"))
                        })?
                        .source
                } else {
                    return Err(CoreError::coded(
                        "INVALID_PARAMS",
                        "Provide `code`, `name`, `list_only=true`, or `show`.",
                    ));
                };
                let res = run_script(
                    Arc::clone(&client),
                    code,
                    ScriptRunOptions {
                        args: p.args.unwrap_or_default(),
                        timeout_s: p.timeout_s,
                        memory_mb: p.memory_mb,
                        session_key: self.resolve_session_key(p.session_key),
                    },
                )
                .await?;
                Ok((serde_json::to_value(res)?, None))
            }
            "phone_dnd" => {
                let p: DndParams = serde_json::from_value(args)?;
                let sk = self.resolve_session_key(p.session_key);
                let res = client
                    .dnd(
                        &p.action,
                        p.focus.as_deref(),
                        p.control.as_deref(),
                        sk.as_deref(),
                    )
                    .await?;
                Ok((res, None))
            }
            "phone_connect" => {
                let p: ConnectParams = serde_json::from_value(args)?;
                let res = Box::pin(client.connect_with_tailnet(
                    p.action.as_deref().unwrap_or("list"),
                    p.ip.as_deref(),
                    p.port,
                    p.udid.as_deref(),
                    p.tailnet_ip.as_deref(),
                ))
                .await?;
                Ok((res, None))
            }
            "phone_diagnose" => {
                let p: DiagnoseParams = serde_json::from_value(args)?;
                let res = Box::pin(self.dispatch_diagnose_extended(p, client)).await?;
                Ok((res, None))
            }
            "phone_crashes" => {
                let p: CrashesParams = serde_json::from_value(args)?;
                let limit = p.limit.unwrap_or(20);
                let include_retired = p.include_retired.unwrap_or(false);
                let mut result =
                    Box::pin(client.crashes_filtered(limit, p.process.as_deref(), include_retired))
                        .await?;
                if let Some(obj) = result.as_object_mut() {
                    obj.entry("platform".to_string())
                        .or_insert_with(|| Value::String(client.platform().to_string()));
                    obj.insert(
                        "process_filter".into(),
                        p.process.map(Value::String).unwrap_or(Value::Null),
                    );
                    obj.insert("limit".into(), Value::from(limit));
                    obj.insert("include_retired".into(), Value::Bool(include_retired));
                }
                Ok((result, None))
            }
            "phone_fill_secret" => {
                let p: FillSecretParams = serde_json::from_value(args)?;
                let handle = SecretHandle::parse_uri(&p.handle)?;
                let req = FillSecretRequest {
                    handle,
                    clear: p.clear.unwrap_or(false),
                    submit: p.submit.unwrap_or(false),
                    type_method: p.type_method,
                    session_key: self.resolve_session_key(p.session_key),
                    approval_card_id: p.approval_card_id,
                    require_human_approval: client.policy().require_human_approval,
                };
                Ok((client.fill_secret(&req).await?, None))
            }
            "phone_manage_workflows" => {
                let p: ManageWorkflowsParams = serde_json::from_value(args)?;
                let action = p
                    .action
                    .unwrap_or_else(|| "list".into())
                    .trim()
                    .to_ascii_lowercase();
                let parsed_groups: Vec<WorkflowGroup> = match p.workflows {
                    Some(raw_list) => {
                        let mut out = Vec::with_capacity(raw_list.len());
                        for item in raw_list {
                            let g = WorkflowGroup::parse(&item)
                                .map_err(|msg| CoreError::coded("INVALID_PARAMS", msg))?;
                            out.push(g);
                        }
                        out
                    }
                    None => Vec::new(),
                };
                if matches!(action.as_str(), "enable" | "disable") && parsed_groups.is_empty() {
                    return Err(CoreError::coded(
                        "INVALID_PARAMS",
                        format!(
                            "phone_manage_workflows action={action:?} requires a non-empty `workflows` array"
                        ),
                    ));
                }
                let list_changed = match action.as_str() {
                    "list" | "status" => false,
                    "enable" => self.workflows.enable(&parsed_groups),
                    "disable" => self.workflows.disable(&parsed_groups),
                    "set" => self.workflows.set_enabled(&parsed_groups),
                    other => {
                        return Err(CoreError::coded(
                            "INVALID_PARAMS",
                            format!(
                                "Unsupported phone_manage_workflows action {other:?}; expected list, enable, disable, or set"
                            ),
                        ));
                    }
                };
                let mut summary = self.workflows.summary_json(&self.tools);
                if let Some(obj) = summary.as_object_mut() {
                    obj.insert("ok".into(), Value::Bool(true));
                    obj.insert("action".into(), Value::String(action));
                    obj.insert("list_changed".into(), Value::Bool(list_changed));
                    if list_changed {
                        obj.insert("notification".into(), tools_list_changed_notification());
                    }
                }
                Ok((summary, None))
            }
            "phone_audio" => {
                if args.get("whisper_bin").is_some() || args.get("model_path").is_some() {
                    return Err(CoreError::coded(
                        "INVALID_PARAMS",
                        "whisper_bin and model_path are not permitted in MCP phone_audio arguments; configure AGENT_IPHONE_WHISPER_BIN and AGENT_IPHONE_WHISPER_MODEL on the server",
                    ));
                }
                let p: AudioParams = serde_json::from_value(args)?;
                let action = p
                    .action
                    .unwrap_or_else(|| {
                        if p.audio_path.is_some() {
                            "transcribe".into()
                        } else {
                            "status".into()
                        }
                    })
                    .trim()
                    .to_ascii_lowercase();
                let silence_gate_dbfs = match p.silence_gate_db {
                    Some(db) => validate_silence_gate_dbfs(db)
                        .map_err(|msg| CoreError::coded("INVALID_PARAMS", msg))?,
                    None => DEFAULT_SILENCE_GATE_DBFS,
                };
                let validated_language = match p.language {
                    Some(ref raw) if !raw.trim().is_empty() => Some(
                        validate_whisper_language(raw)
                            .map_err(|msg| CoreError::coded("INVALID_PARAMS", msg))?,
                    ),
                    _ => None,
                };
                let whisper_bin = server_whisper_bin_from_env();
                let model_path = server_whisper_model_from_env();

                if action == "status" {
                    return Ok((
                        serde_json::json!({
                            "ok": true,
                            "action": "status",
                            "silence_gate_dbfs": silence_gate_dbfs,
                            "whisper_available": whisper_bin.is_some(),
                            "model_configured": model_path.is_some(),
                            "live_capture_supported": true,
                        }),
                        None,
                    ));
                }

                let transcriber = AudioTranscriber::new(AudioTranscriberConfig {
                    whisper_bin,
                    model_path,
                    silence_gate_dbfs,
                    language: validated_language,
                    ..Default::default()
                });

                let client_runtime_dir = client.runtime_dir().to_path_buf();

                if matches!(action.as_str(), "capture" | "capture_and_transcribe") {
                    let mut cap_args = serde_json::json!({
                        "duration_secs": p.duration_secs,
                        "output_path": p.output_path.or(p.audio_path),
                    });
                    if let Some(ref u) = requested_udid {
                        cap_args["udid"] = Value::String(u.clone());
                    }
                    let mut cap_json = if let Some(ref endpoint) = self.daemon_endpoint {
                        match Box::pin(self.try_dispatch_via_daemon(
                            endpoint,
                            "phone_audio_capture",
                            &cap_args,
                        ))
                        .await
                        {
                            Some(Ok((val, _))) => val,
                            Some(Err(err)) => return Err(err),
                            None => {
                                Box::pin(client.capture_system_audio(
                                    p.duration_secs,
                                    cap_args.get("output_path").and_then(Value::as_str),
                                ))
                                .await?
                            }
                        }
                    } else {
                        Box::pin(client.capture_system_audio(
                            p.duration_secs,
                            cap_args.get("output_path").and_then(Value::as_str),
                        ))
                        .await?
                    };

                    let wav_str = cap_json
                        .get("wav_path")
                        .and_then(Value::as_str)
                        .ok_or_else(|| {
                            CoreError::coded("AUDIO_ERROR", "capture_system_audio omitted wav_path")
                        })?
                        .to_string();
                    let confined_wav = confine_audio_path(&wav_str, &client_runtime_dir)
                        .map_err(|msg| CoreError::coded("PATH_NOT_ALLOWED", msg))?;
                    let audio_res = if action == "capture_and_transcribe" {
                        Box::pin(transcriber.transcribe_wav_file(&confined_wav)).await
                    } else {
                        transcriber.check_wav_silence(&confined_wav)
                    }
                    .map_err(|e| CoreError::coded("AUDIO_ERROR", e.to_string()))?;

                    if let Some(obj) = cap_json.as_object_mut() {
                        obj.insert("action".into(), Value::String(action));
                        obj.insert("silent".into(), Value::Bool(audio_res.silent));
                        obj.insert("rms_dbfs".into(), serde_json::json!(audio_res.rms_dbfs));
                        obj.insert(
                            "silence_gate_dbfs".into(),
                            serde_json::json!(audio_res.silence_gate_dbfs),
                        );
                        obj.insert("text".into(), Value::String(audio_res.text));
                        obj.insert("backend".into(), Value::String(audio_res.backend));
                    }
                    return Ok((cap_json, None));
                }

                let audio_path = p.audio_path.ok_or_else(|| {
                    CoreError::coded(
                        "INVALID_PARAMS",
                        "phone_audio requires 'audio_path' for check_silence or transcribe",
                    )
                })?;
                let confined_path = confine_audio_path(&audio_path, &client_runtime_dir)
                    .map_err(|msg| CoreError::coded("PATH_NOT_ALLOWED", msg))?;
                let res = match action.as_str() {
                    "check_silence" => transcriber.check_wav_silence(&confined_path),
                    "transcribe" => Box::pin(transcriber.transcribe_wav_file(&confined_path)).await,
                    other => {
                        return Err(CoreError::coded(
                            "INVALID_PARAMS",
                            format!(
                                "Unsupported phone_audio action {other:?}; expected status, check_silence, transcribe, capture, or capture_and_transcribe"
                            ),
                        ));
                    }
                }
                .map_err(|e| CoreError::coded("AUDIO_ERROR", e.to_string()))?;
                Ok((serde_json::to_value(res)?, None))
            }
            "phone_canvas" => {
                let p: CanvasParams = serde_json::from_value(args)?;
                let op =
                    p.op.as_deref()
                        .unwrap_or("observe")
                        .trim()
                        .to_ascii_lowercase();
                let mut raw_devices = p.devices.unwrap_or_default();
                if raw_devices.is_empty()
                    && let Some(u) = p.udid.as_deref().map(str::trim).filter(|s| !s.is_empty())
                {
                    raw_devices.push(u.to_string());
                }
                let default_platform = match self.client.backend().platform() {
                    "android" => CanvasPlatform::Android,
                    "ios_simulator" => CanvasPlatform::IosSimulator,
                    "x86sim" => CanvasPlatform::X86Sim,
                    _ => CanvasPlatform::Ios,
                };
                let devices = parse_canvas_device_specs(&raw_devices, default_platform)?;
                let sk = self.resolve_session_key(p.session_key);
                let orch = CanvasOrchestrator::new(Arc::clone(&self.fleet));
                match op.as_str() {
                    "observe" => {
                        if !self.workflows.is_tool_enabled("phone_observe") {
                            return Err(CoreError::coded(
                                "UNKNOWN_TOOL",
                                "Tool \"phone_canvas(op=observe)\" is disabled by workflow group policy",
                            ));
                        }
                        let layout = match p.layout.as_deref() {
                            Some(raw) => CanvasLayoutMode::parse(raw).ok_or_else(|| {
                                CoreError::coded(
                                    "INVALID_PARAMS",
                                    format!(
                                        "Unsupported canvas layout {raw:?}; expected auto, horizontal, vertical, or grid."
                                    ),
                                )
                            })?,
                            None => CanvasLayoutMode::Auto,
                        };
                        let mut obs = orch
                            .observe(&CanvasObserveOptions {
                                devices,
                                layout,
                                columns: p.columns,
                                tile_max_dim: p.tile_max_dim,
                                per_device_timeout_ms: p.per_device_timeout_ms,
                                max_concurrency: p.max_concurrency,
                                output_path: p.output_path,
                                restrict_output_to_runtime: true,
                                include_image: p.include_image.unwrap_or(true),
                                elements_mode: p.elements_mode,
                                som: p.som.unwrap_or(false),
                                grid: p.grid.unwrap_or(false),
                                session_key: sk,
                                include_lucy_vd_events: p.include_lucy_vd_events.unwrap_or(false),
                            })
                            .await?;
                        let img = obs.inline_image.take();
                        Ok((serde_json::to_value(obs)?, img))
                    }
                    "act" => {
                        if !self.workflows.is_tool_enabled("phone_act") {
                            return Err(CoreError::coded(
                                "UNKNOWN_TOOL",
                                "Tool \"phone_canvas(op=act)\" is disabled by workflow group policy",
                            ));
                        }
                        let mut actions = Vec::with_capacity(p.actions.len());
                        for map in p.actions {
                            let item: CanvasActionItem =
                                serde_json::from_value(Value::Object(map))?;
                            actions.push(item);
                        }
                        let report = orch
                            .act(&CanvasActRequest {
                                devices,
                                actions,
                                per_device_timeout_ms: p.per_device_timeout_ms,
                                max_concurrency: p.max_concurrency,
                                observe_after: p.observe_after.unwrap_or(false),
                                session_key: sk,
                                include_lucy_vd_events: p.include_lucy_vd_events.unwrap_or(false),
                            })
                            .await?;
                        Ok((serde_json::to_value(report)?, None))
                    }
                    "status" => {
                        let report = orch
                            .status(
                                &devices,
                                p.per_device_timeout_ms,
                                p.include_lucy_vd_events.unwrap_or(false),
                            )
                            .await?;
                        Ok((serde_json::to_value(report)?, None))
                    }
                    other => Err(CoreError::coded(
                        "INVALID_PARAMS",
                        format!(
                            "Unsupported phone_canvas op {other:?}; expected observe, act, or status."
                        ),
                    )),
                }
            }
            other => Err(CoreError::coded(
                "UNKNOWN_TOOL",
                format!("Unsupported MCP tool: {other}"),
            )),
        }
    }
}

fn screen_history_json(client: &PhoneClient) -> Value {
    let history = client.screen_history();
    let screens = history.screens();
    let transitions = history.transitions();
    let loop_diagnosis = history.detect_stuck_or_loop();
    serde_json::json!({
        "ok": true,
        "count": screens.len(),
        "screens": screens,
        "transitions": transitions,
        "loop_diagnosis": loop_diagnosis,
    })
}

const AMBIGUOUS_MUTATION_TIMEOUT_HINT: &str = "Action outcome is unknown after timeout; call phone_observe or phone_status first to verify whether the action took effect before retrying.";

fn is_ambiguous_mutation_timeout(code: &str, details: Option<&Value>, is_mutating: bool) -> bool {
    if !is_mutating {
        return false;
    }
    let outcome = details
        .and_then(|d| d.get("outcome"))
        .and_then(Value::as_str);
    matches!(
        code,
        "TIMEOUT" | "AX_TIMEOUT" | "UPSTREAM_TIMEOUT" | "IPC_TIMEOUT"
    ) && !matches!(outcome, Some("not_applied" | "not_sent"))
}

fn is_error_code_retryable(code: &str, details: Option<&Value>, is_mutating: bool) -> bool {
    // Hard safety invariant: never mark `outcome: "unknown"` as auto-retryable.
    let explicit_outcome = details
        .and_then(|d| d.get("outcome"))
        .and_then(Value::as_str);
    if explicit_outcome == Some("unknown") {
        return false;
    }
    if matches!(
        code,
        "IPC_TIMEOUT" | "ACTION_OUTCOME_UNKNOWN" | "UNKNOWN_OUTCOME"
    ) && !matches!(explicit_outcome, Some("not_applied" | "not_sent"))
    {
        return false;
    }
    // Mutating calls that time out without an explicit `outcome: "not_applied"` have an
    // unknown side-effect outcome and must not be auto-retried blindly.
    if is_ambiguous_mutation_timeout(code, details, is_mutating) {
        return false;
    }
    matches!(
        code,
        "INVALID_PARAMS"
            | "VALIDATION_ERROR"
            | "JSON_ERROR"
            | "TIMEOUT"
            | "AX_TIMEOUT"
            | "LOCK_WAIT_TIMEOUT"
            | "WAIT_TIMEOUT"
            | "CONTROL_LOCKED"
            | "CONTROL_LOCK_NOT_HELD"
            | "DEVICE_LOCKED"
            | "DEVICE_NOT_FOUND"
            | "AX_UNAVAILABLE"
            | "APPSERVICE_UNAVAILABLE"
            | "STALE_OBSERVATION"
            | "SCREEN_CHANGED"
            | "RATE_LIMITED"
            | "UPSTREAM_TIMEOUT"
            | "UPSTREAM_UNAVAILABLE"
            | "CONFLICT"
    )
}

fn default_retry_hint_for_code(code: &str) -> &'static str {
    match code {
        "CONTROL_DISABLED" => {
            "This server is in read-only mode. Restart with --allow-control or use read-only observation tools."
        }
        "CONTROL_LOCKED" => {
            "Wait cleanly via phone_control_lock(operation=\"wait\", auto_acquire=true, reason=\"...\") or phone_wait_ready(auto_acquire=true, reason=\"...\")."
        }
        "CONTROL_LOCK_NOT_HELD" => {
            "Acquire an exclusive control lock with a descriptive reason first: phone_control_lock(operation=\"acquire\", reason=\"...\")."
        }
        "DEVICE_LOCKED" => {
            "Unlock the iPhone (Face ID or passcode) or call phone_wait_auth before retrying."
        }
        "UNKNOWN_TOOL" => {
            "Inspect tools/list for enabled tool names, or enable the workflow group via phone_manage_workflows."
        }
        "OPERATOR_ONLY" | "RESUME_LOCAL_CLI_ONLY" | "ESTOP_CLEAR_LOCAL_CLI_ONLY" => {
            "This action is restricted to the local human operator CLI and cannot be performed over MCP."
        }
        "DND_DEVICE_UNSUPPORTED" => {
            "iOS CoreDevice exposes no Focus/DND mutation service; use action=\"status\" or toggle via Control Center UI with phone_act."
        }
        "PATH_NOT_ALLOWED" => {
            "Use a relative filename or a path confined strictly inside the private runtime directory."
        }
        "UNSUPPORTED" => "Remove unsupported flags or switch to the documented alternative tool.",
        "INVALID_PARAMS" | "VALIDATION_ERROR" | "JSON_ERROR" => {
            "Fix the invalid argument according to the tool's inputSchema and retry."
        }
        "TIMEOUT" | "AX_TIMEOUT" | "LOCK_WAIT_TIMEOUT" | "WAIT_TIMEOUT" => {
            "Check device lock/connectivity with phone_status and retry with a higher timeout."
        }
        _ => "Inspect the error message and device status before retrying.",
    }
}

fn tool_validation_error_result(err: &ArgumentValidationError) -> Value {
    let mut env = Map::new();
    env.insert("ok".into(), Value::Bool(false));
    env.insert("error".into(), Value::String(err.code.clone()));
    env.insert("message".into(), Value::String(err.message.clone()));
    env.insert("path".into(), Value::String(err.path.clone()));
    env.insert("retryable".into(), Value::Bool(err.retryable));
    env.insert("retry_hint".into(), Value::String(err.retry_hint.clone()));
    env.insert("hint".into(), Value::String(err.retry_hint.clone()));
    if let Some(ref allowed) = err.allowed_values {
        env.insert("allowed_values".into(), serde_json::json!(allowed));
    }
    let env_val = Value::Object(env);
    serde_json::json!({
        "content": [{
            "type": "text",
            "text": serde_json::to_string(&env_val).unwrap_or_else(|_| err.message.clone()),
        }],
        "structuredContent": env_val,
        "isError": true,
    })
}

fn tool_error_result(err: &CoreError) -> Value {
    tool_error_result_for_tool(err, false)
}

#[cfg(test)]
fn tool_error_result_for_call(tool_name: &str, args: &Value, err: &CoreError) -> Value {
    tool_error_result_for_tool(err, tool_requires_control(tool_name, args))
}

fn tool_error_result_for_tool(err: &CoreError, is_mutating: bool) -> Value {
    let mut env = if is_mutating {
        err.to_json_envelope_for_mutation()
    } else {
        err.to_json_envelope()
    };
    if let Some(obj) = env.as_object_mut() {
        let code = obj
            .get("error")
            .and_then(Value::as_str)
            .unwrap_or("INTERNAL_ERROR")
            .to_owned();
        if let Some(msg) = obj
            .get("message")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned)
        {
            obj.insert(
                "message".into(),
                Value::String(sanitize_untrusted_text(&msg, 512)),
            );
        }
        let unknown_outcome = err.is_unknown_outcome()
            || obj.get("outcome").and_then(Value::as_str) == Some("unknown")
            || obj
                .get("details")
                .and_then(|d| d.get("outcome"))
                .and_then(Value::as_str)
                == Some("unknown");
        let ambiguous_timeout =
            is_ambiguous_mutation_timeout(&code, obj.get("details"), is_mutating);
        if unknown_outcome || ambiguous_timeout {
            obj.insert("outcome".to_owned(), Value::String("unknown".to_owned()));
            obj.insert(
                "side_effect".to_owned(),
                Value::String("uncertain".to_owned()),
            );
            let details_slot = obj
                .entry("details".to_owned())
                .or_insert_with(|| Value::Object(Map::new()));
            if let Some(details_obj) = details_slot.as_object_mut() {
                details_obj
                    .entry("outcome".to_owned())
                    .or_insert_with(|| Value::String("unknown".to_owned()));
                details_obj.insert("retryable".to_owned(), Value::Bool(false));
                details_obj
                    .entry("side_effect".to_owned())
                    .or_insert_with(|| Value::String("uncertain".to_owned()));
            }
        }
        let retryable = if unknown_outcome || ambiguous_timeout {
            false
        } else {
            is_error_code_retryable(&code, obj.get("details"), is_mutating)
        };
        obj.insert("retryable".to_owned(), Value::Bool(retryable));
        let existing_hint = obj
            .get("hint")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let hint_text = if ambiguous_timeout {
            AMBIGUOUS_MUTATION_TIMEOUT_HINT.to_owned()
        } else {
            existing_hint.unwrap_or_else(|| default_retry_hint_for_code(&code).to_owned())
        };
        if ambiguous_timeout {
            obj.insert("hint".to_owned(), Value::String(hint_text.clone()));
            obj.insert("retry_hint".to_owned(), Value::String(hint_text));
        } else {
            obj.entry("hint".to_owned())
                .or_insert_with(|| Value::String(hint_text.clone()));
            obj.entry("retry_hint".to_owned())
                .or_insert_with(|| Value::String(hint_text));
        }
    }
    let mut result = Map::new();
    result.insert(
        "content".into(),
        serde_json::json!([{
            "type": "text",
            "text": serde_json::to_string(&env).unwrap_or_else(|_| err.to_string()),
        }]),
    );
    if env.is_object() {
        result.insert("structuredContent".into(), env);
    }
    result.insert("isError".into(), Value::Bool(true));
    Value::Object(result)
}

fn strip_inline_image_field(val: &mut Value) {
    if let Some(obj) = val.as_object_mut() {
        obj.remove("inline_image");
        if let Some(obs) = obj.get_mut("observation").and_then(Value::as_object_mut) {
            obs.remove("inline_image");
        }
    }
}

fn extract_nested_inline_image(val: &mut Value) -> Option<InlineImageBlock> {
    let obs = val.get_mut("observation")?.as_object_mut()?;
    let raw = obs.remove("inline_image")?;
    serde_json::from_value(raw).ok()
}

fn extract_top_or_nested_inline_image(val: &mut Value) -> Option<InlineImageBlock> {
    if let Some(raw) = val
        .as_object_mut()
        .and_then(|obj| obj.remove("inline_image"))
    {
        if let Ok(img) = serde_json::from_value(raw) {
            return Some(img);
        }
    }
    extract_nested_inline_image(val)
}

fn resolve_abs_path(raw: &str) -> String {
    if raw.trim().is_empty() {
        return raw.to_string();
    }
    let p = PathBuf::from(raw);
    if p.is_absolute() {
        raw.to_string()
    } else if let Ok(cwd) = std::env::current_dir() {
        cwd.join(p).display().to_string()
    } else {
        raw.to_string()
    }
}

/// Canonical fail-closed classifier returning `true` iff invoking `tool_name` with `args`
/// mutates device or server control state (requiring `--allow-control` locally and the
/// `mcp:control` OAuth scope over Streamable HTTP).
pub(crate) fn tool_requires_control(tool_name: &str, args: &Value) -> bool {
    match tool_name {
        "phone_devices"
        | "phone_capabilities"
        | "phone_status"
        | "phone_apps"
        | "phone_icons"
        | "phone_ax"
        | "phone_pull"
        | "phone_observe"
        | "phone_wait"
        | "phone_wait_auth"
        | "phone_read"
        | "phone_find"
        | "phone_syslog"
        | "phone_crashes"
        | "phone_audio"
        | "phone_list_files"
        | "phone_traffic"
        | "phone_history"
        | "phone_live_activities"
        | "phone_audio_capture"
        | "phone_help" => false,
        "phone_webview" => {
            let action = args
                .get("action")
                .or_else(|| args.get("mode"))
                .and_then(Value::as_str)
                .unwrap_or("list")
                .trim()
                .to_ascii_lowercase();
            !matches!(
                action.as_str(),
                "" | "list" | "targets" | "dom" | "console" | "network"
            )
        }
        "phone_appearance" => {
            let action = args
                .get("action")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase();
            action != "get"
        }
        "phone_location" => {
            let action = args
                .get("action")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase();
            action != "scenarios"
        }
        "phone_estop" => {
            let action = args
                .get("action")
                .and_then(Value::as_str)
                .unwrap_or("status")
                .trim()
                .to_ascii_lowercase();
            action != "status"
        }
        "phone_wait_ready" => args
            .get("auto_acquire")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        "phone_doctor" => {
            args.get("install_ddi")
                .and_then(Value::as_bool)
                .unwrap_or(false)
                || args
                    .get("reset_stream")
                    .and_then(Value::as_bool)
                    .unwrap_or(false)
                || args
                    .get("fix_wifi")
                    .and_then(Value::as_bool)
                    .unwrap_or(false)
                || args
                    .get("touch_test")
                    .and_then(Value::as_bool)
                    .unwrap_or(false)
        }
        "phone_ddi" => {
            let action = args
                .get("action")
                .and_then(Value::as_str)
                .unwrap_or("status")
                .trim()
                .to_ascii_lowercase();
            action != "status"
        }
        "phone_diagnose" => {
            let mutating_action = args
                .get("mitm_action")
                .and_then(Value::as_str)
                .map(|s| s.trim().to_ascii_lowercase())
                .is_some_and(|a| matches!(a.as_str(), "start" | "stop"));
            let clearing = args
                .get("mitm_clear")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            mutating_action || clearing
        }
        "phone_mitm_proxy" => {
            let mutating_action = args
                .get("action")
                .or_else(|| args.get("mitm_action"))
                .and_then(Value::as_str)
                .map(|s| s.trim().to_ascii_lowercase())
                .is_some_and(|a| matches!(a.as_str(), "start" | "stop"));
            let clearing = args
                .get("clear")
                .or_else(|| args.get("mitm_clear"))
                .and_then(Value::as_bool)
                .unwrap_or(false);
            mutating_action || clearing
        }
        "phone_dnd" => {
            let action = args
                .get("action")
                .and_then(Value::as_str)
                .unwrap_or("status")
                .trim()
                .to_ascii_lowercase();
            action != "status"
        }
        "phone_record" => {
            let action = args
                .get("action")
                .or_else(|| args.get("operation"))
                .and_then(Value::as_str)
                .unwrap_or("status")
                .trim()
                .to_ascii_lowercase();
            action != "status"
        }
        "phone_connect" => {
            let action = args
                .get("action")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase();
            let has_tailnet_ip = args
                .get("tailnet_ip")
                .and_then(Value::as_str)
                .map(str::trim)
                .is_some_and(|s| !s.is_empty());
            let has_ip = args
                .get("ip")
                .and_then(Value::as_str)
                .map(str::trim)
                .is_some_and(|s| !s.is_empty());
            match action.as_str() {
                "tailnet_plan" => false,
                "list" | "" => has_tailnet_ip || has_ip,
                _ => true,
            }
        }
        "phone_control_lock" => {
            let op = args
                .get("operation")
                .or_else(|| args.get("action"))
                .and_then(Value::as_str)
                .unwrap_or("status")
                .trim()
                .to_ascii_lowercase();
            let is_read_kind = args
                .get("kind")
                .or_else(|| args.get("access"))
                .and_then(Value::as_str)
                .is_some_and(|k| k.trim().eq_ignore_ascii_case("read"));
            let auto_acquire = args
                .get("auto_acquire")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            match op.as_str() {
                "status" => false,
                "acquire" | "release" if is_read_kind => false,
                "wait" | "watch" => auto_acquire,
                // `acquire`, `release` (including `end_keep_awake`), and any unknown op fail closed.
                _ => true,
            }
        }
        "phone_repl" => {
            let has_code = args
                .get("code")
                .and_then(Value::as_str)
                .map(str::trim)
                .is_some_and(|s| !s.is_empty());
            let status_only = args.get("status").and_then(Value::as_bool).unwrap_or(false);
            let reset_only = args.get("reset").and_then(Value::as_bool).unwrap_or(false);
            has_code || !(status_only || reset_only)
        }
        "phone_manage_workflows" => {
            let action = args
                .get("action")
                .and_then(Value::as_str)
                .unwrap_or("list")
                .trim()
                .to_ascii_lowercase();
            !matches!(action.as_str(), "list" | "status")
        }
        "phone_script" | "phone_eval" => {
            let list_only = args
                .get("list_only")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let show = args
                .get("show")
                .and_then(Value::as_str)
                .map(str::trim)
                .is_some_and(|s| !s.is_empty());
            !(list_only || show)
        }
        "phone_canvas" => {
            let op = args
                .get("op")
                .and_then(Value::as_str)
                .unwrap_or("observe")
                .trim()
                .to_ascii_lowercase();
            !matches!(op.as_str(), "observe" | "status")
        }
        "phone_describe" => {
            let op = args
                .get("op")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase();
            let inner = args.get("params").unwrap_or(&Value::Null);
            match op.as_str() {
                "" | "devices" | "capabilities" | "status" | "apps" | "icons" | "ax" | "read"
                | "find" | "crashes" | "syslog" | "files" | "ls" | "traffic" | "history"
                | "appearance" | "location_scenarios" | "live_activities" | "live-activities"
                | "clipboard" | "clipboard_get" | "clipboard-get" | "alert" | "alert_status"
                | "alert-status" => false,
                "webview" => tool_requires_control("phone_webview", inner),
                "doctor" => tool_requires_control("phone_doctor", inner),
                "diagnose" => tool_requires_control("phone_diagnose", inner),
                "mitm" | "mitm_proxy" => tool_requires_control("phone_mitm_proxy", inner),
                _ => true,
            }
        }
        "phone_control" => {
            let op = args
                .get("op")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase();
            let inner = args.get("params").unwrap_or(args);
            match op.as_str() {
                "wait" | "wait_auth" => false,
                "wait_ready" => tool_requires_control("phone_wait_ready", inner),
                "lock" => tool_requires_control("phone_control_lock", inner),
                "record" => tool_requires_control("phone_record", inner),
                "estop" => tool_requires_control("phone_estop", inner),
                "connect" => tool_requires_control("phone_connect", inner),
                "mitm" | "mitm_proxy" => tool_requires_control("phone_mitm_proxy", inner),
                _ => true,
            }
        }
        "phone_act" => {
            let act = args
                .get("action")
                .or_else(|| args.get("kind"))
                .and_then(Value::as_str)
                .map(|s| s.trim().to_ascii_lowercase())
                .unwrap_or_default();
            !matches!(act.as_str(), "clipboard_get" | "get_clipboard" | "pbpaste")
        }
        "phone_batch" | "phone_pilot" | "phone_flow" | "phone_explore" | "phone_push"
        | "phone_fill_secret" | "phone_pause" => true,
        // Fail closed for any unknown or future tool.
        _ => true,
    }
}

fn validate_jsonrpc_object(req: &Value) -> Result<(Option<Value>, String, Value), Value> {
    let Some(map) = req.as_object() else {
        return Err(serde_json::json!({
            "jsonrpc": "2.0",
            "id": Value::Null,
            "error": { "code": -32600, "message": "Invalid Request: request must be a JSON object" }
        }));
    };
    let id = match map.get("id") {
        None => None,
        Some(v @ (Value::String(_) | Value::Number(_) | Value::Null)) => Some(v.clone()),
        Some(_) => {
            return Err(serde_json::json!({
                "jsonrpc": "2.0",
                "id": Value::Null,
                "error": { "code": -32600, "message": "Invalid Request: 'id' must be a string, number, or null" }
            }));
        }
    };
    let err_id = id.clone().unwrap_or(Value::Null);
    if map.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
        return Err(serde_json::json!({
            "jsonrpc": "2.0",
            "id": err_id,
            "error": { "code": -32600, "message": "Invalid Request: 'jsonrpc' must be \"2.0\"" }
        }));
    }
    let Some(method) = map
        .get("method")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    else {
        return Err(serde_json::json!({
            "jsonrpc": "2.0",
            "id": err_id,
            "error": { "code": -32600, "message": "Invalid Request: 'method' must be a non-empty string" }
        }));
    };
    let params = match map.get("params") {
        None => Value::Object(Map::new()),
        Some(v @ (Value::Object(_) | Value::Array(_))) => v.clone(),
        Some(_) => {
            return Err(serde_json::json!({
                "jsonrpc": "2.0",
                "id": err_id,
                "error": { "code": -32600, "message": "Invalid Request: 'params' must be an object or array" }
            }));
        }
    };
    Ok((id, method.to_string(), params))
}

/// Escape HTML special characters for safe live-mirror markup interpolation.
fn escape_mirror_html(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            other => out.push(other),
        }
    }
    out
}

const SEP_1865_BRIDGE_SCRIPT: &str = r#"<script>
(function(){
  if (typeof window === 'undefined' || !window.parent) return;
  var frame = document.getElementById('mirrorFrame');
  var placeholder = document.getElementById('mirrorPlaceholder');
  // A lock can block the resource snapshot. Only a waiting view may create a frame.
  if (placeholder) {
    frame = document.createElement('img');
    frame.id = 'mirrorFrame';
    frame.alt = 'iPhone Live Mirror';
    frame.style.cssText = 'max-width:100%;border-radius:12px;';
  }
  window.addEventListener('message', function(ev){
    var msg = ev.data;
    if (!frame || ev.source !== window.parent || !msg || msg.jsonrpc !== '2.0') return;
    if (msg.id === 1 && msg.result) {
      window.parent.postMessage({jsonrpc:'2.0',method:'ui/notifications/initialized'}, '*');
      return;
    }
    if (msg.method !== 'ui/notifications/tool-result' || !msg.params || msg.params.isError) return;
    var content = msg.params.content;
    var image = Array.isArray(content) && content.find(item => item?.type === 'image');
    var data = image ? image.data : msg.params.frameBase64;
    var mime = image ? image.mimeType : 'image/jpeg';
    if (!['image/jpeg', 'image/png', 'image/webp'].includes(mime)) return;
    if (typeof data !== 'string' || !/^[A-Za-z0-9+/=]+$/.test(data)) return;
    frame.src = 'data:' + mime + ';base64,' + data;
    if (placeholder) {
      placeholder.replaceWith(frame);
      placeholder = null;
    }
  });
  window.parent.postMessage({
    jsonrpc:'2.0',id:1,method:'ui/initialize',
    params:{
      protocolVersion:'2026-01-26',
      appInfo:{name:'agent-iphone-live-mirror',version:'1'},
      appCapabilities:{}
    }
  }, '*');
  if (frame) {
    frame.addEventListener('click', function(ev){
      var rect = frame.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      var nx = (ev.clientX - rect.left) / rect.width;
      var ny = (ev.clientY - rect.top) / rect.height;
      window.parent.postMessage({
        jsonrpc:'2.0',
        id: Date.now(),
        method:'ui/update-model-context',
        params:{ normalizedX: nx, normalizedY: ny, source: 'live-mirror-click' }
      }, '*');
    });
  }
})();
</script>"#;

fn build_live_mirror_curtain_resource_read(
    lease: &crate::workflows::FrameLease,
    curtain: &PrivacyCurtainState,
    curtain_b64: Option<&str>,
    mime_type: &str,
) -> Value {
    let reason = escape_mirror_html(
        curtain
            .reason
            .as_deref()
            .unwrap_or("Privacy Curtain Active — sensitive screen masked"),
    );
    let safe_lease_id = escape_mirror_html(&lease.lease_id);
    let img_markup = match (mime_type, curtain_b64) {
        ("image/png", Some(b64))
            if !b64.is_empty()
                && b64
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'=')) =>
        {
            format!(
                "<img id=\"mirrorCurtain\" src=\"data:image/png;base64,{b64}\" alt=\"Privacy Curtain Active\" style=\"max-width:100%;border-radius:12px;\" />"
            )
        }
        _ => String::new(),
    };
    let html = format!(
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\" />\
         <meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'\" />\
         <title>agent-iphone Live Mirror — Privacy Curtain</title></head>\
         <body style=\"margin:0;background:#0f1117;color:#eef2ff;font-family:-apple-system,sans-serif;padding:12px;\">\
         <div id=\"privacyCurtainBanner\" data-curtain=\"active\" style=\"padding:16px;border:1px solid #ef4444;border-radius:12px;background:#1f1215;margin-bottom:8px;\">\
         <strong>Privacy Curtain Active</strong><div style=\"margin-top:4px;font-size:12px;color:#fca5a5;\">{reason}</div>\
         <div style=\"margin-top:4px;font-size:11px;color:#94a3b8;\">Lease: {safe_lease_id} ({secs}s)</div></div>\
         {img_markup}{bridge}</body></html>",
        secs = lease.duration.as_secs(),
        bridge = SEP_1865_BRIDGE_SCRIPT,
    );
    serde_json::json!({
        "contents": [
            {
                "uri": LIVE_MIRROR_RESOURCE_URI,
                "mimeType": "text/html;profile=mcp-app",
                "text": html,
                "_meta": {
                    "ui": {
                        "visibility": ["app"]
                    },
                    "frameLease": lease.to_json()
                }
            }
        ]
    })
}

fn inject_sep1865_bridge_into_live_mirror(
    read_payload: &mut Value,
    _curtain: &PrivacyCurtainState,
) {
    if let Some(text_slot) = read_payload
        .get("contents")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .and_then(|c| c.get("text"))
        .and_then(Value::as_str)
        .map(ToString::to_string)
    {
        let updated = text_slot
            .replace(
                "<head>",
                "<head><meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'\" />",
            )
            .replace("</body>", &format!("{SEP_1865_BRIDGE_SCRIPT}</body>"));
        if let Some(c) = read_payload
            .get_mut("contents")
            .and_then(Value::as_array_mut)
            .and_then(|arr| arr.first_mut())
            .and_then(Value::as_object_mut)
        {
            c.insert("text".into(), Value::String(updated));
        }
    }
}

fn tool_has_untrusted_screen_text(name: &str) -> bool {
    matches!(
        name,
        "phone_observe"
            | "phone_read"
            | "phone_find"
            | "phone_ax"
            | "phone_icons"
            | "phone_syslog"
            | "phone_crashes"
            | "phone_describe"
            | "phone_canvas"
            | "phone_wait"
            | "phone_audio"
    )
}

fn is_untrusted_screen_field_key(key: &str) -> bool {
    matches!(
        key,
        "label"
            | "value"
            | "text"
            | "hint"
            | "tree"
            | "ocr_text"
            | "transcript"
            | "summary"
            | "clipboard"
            | "line"
            | "raw_text"
            | "title"
    )
}

fn apply_untrusted_fencing_to_value(value: &mut Value) {
    match value {
        Value::Object(map) => {
            for (k, v) in map.iter_mut() {
                if is_untrusted_screen_field_key(k) {
                    match v {
                        Value::String(s) if !s.trim().is_empty() => {
                            *s = fence_untrusted_text(s);
                        }
                        Value::Array(arr) => {
                            for item in arr.iter_mut() {
                                if let Value::String(s) = item
                                    && !s.trim().is_empty()
                                {
                                    *s = fence_untrusted_text(s);
                                } else {
                                    apply_untrusted_fencing_to_value(item);
                                }
                            }
                        }
                        _ => apply_untrusted_fencing_to_value(v),
                    }
                } else {
                    apply_untrusted_fencing_to_value(v);
                }
            }
        }
        Value::Array(arr) => {
            for item in arr.iter_mut() {
                apply_untrusted_fencing_to_value(item);
            }
        }
        _ => {}
    }
}

fn extract_bounds_from_json(obj: &Map<String, Value>) -> Option<Bounds> {
    let b = obj
        .get("bounds")
        .or_else(|| obj.get("frame"))?
        .as_object()?;
    let x = b.get("x").and_then(Value::as_f64)?;
    let y = b.get("y").and_then(Value::as_f64)?;
    let w = b.get("width").and_then(Value::as_f64)?;
    let h = b.get("height").and_then(Value::as_f64)?;
    if w > 0.0 && h > 0.0 {
        Some(Bounds {
            x: x.round() as i32,
            y: y.round() as i32,
            width: w.round() as i32,
            height: h.round() as i32,
        })
    } else {
        None
    }
}

fn redact_json_observation_value(
    value: &mut Value,
    redactor: &mut PrivacyRedactor,
    flagged_regions: &mut Vec<RedactionRegion>,
    total_redacted_fields: &mut usize,
) {
    match value {
        Value::Object(map) => {
            let elem_bounds = extract_bounds_from_json(map);
            let mut elem_flagged = false;
            for (k, v) in map.iter_mut() {
                if matches!(
                    k.as_str(),
                    "observation_id"
                        | "udid"
                        | "session_key"
                        | "ref"
                        | "id"
                        | "role"
                        | "mimeType"
                        | "elements_engine"
                        | "coord_source"
                ) {
                    continue;
                }
                match v {
                    Value::String(s) if !s.is_empty() => {
                        let (redacted, changed) = redactor.redact_text_with_audit(s, false);
                        if changed {
                            *s = redacted;
                            *total_redacted_fields += 1;
                            elem_flagged = true;
                        }
                    }
                    _ => redact_json_observation_value(
                        v,
                        redactor,
                        flagged_regions,
                        total_redacted_fields,
                    ),
                }
            }
            if elem_flagged && let Some(bounds) = elem_bounds {
                flagged_regions.push(RedactionRegion::new(bounds));
            }
        }
        Value::Array(arr) => {
            for item in arr.iter_mut() {
                redact_json_observation_value(
                    item,
                    redactor,
                    flagged_regions,
                    total_redacted_fields,
                );
            }
        }
        _ => {}
    }
}

/// Strictly gate `notifications/tools/list_changed` on `phone_manage_workflows` returning
/// `isError: false` with parsed JSON `list_changed: true` (never substring-matching arbitrary
/// untrusted tool output).
fn should_emit_tools_list_changed(method: &str, tool_name: Option<&str>, resp: &Value) -> bool {
    if method != "tools/call" || tool_name != Some("phone_manage_workflows") {
        return false;
    }
    let Some(result) = resp.get("result") else {
        return false;
    };
    if result.get("isError") != Some(&Value::Bool(false)) {
        return false;
    }
    let Some(text) = result
        .get("content")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .and_then(|c| c.get("text"))
        .and_then(Value::as_str)
    else {
        return false;
    };
    serde_json::from_str::<Value>(text)
        .ok()
        .and_then(|v| v.get("list_changed").and_then(Value::as_bool))
        == Some(true)
}

fn flow_yaml_enables_allow_while_locked(yaml: &str) -> bool {
    let lower = yaml.to_ascii_lowercase();
    let mut search_from = 0;
    while let Some(pos) = lower[search_from..].find("allow_while_locked") {
        let after = &lower[search_from + pos + "allow_while_locked".len()..];
        let trimmed = after.trim_start_matches(['"', '\'', ' ', '\t']);
        if let Some(rest) = trimmed.strip_prefix(':') {
            let val = rest.trim_start_matches([' ', '\t', '"', '\'']);
            if val.starts_with("true") || val.starts_with('1') || val.starts_with("yes") {
                return true;
            }
        }
        search_from += pos + "allow_while_locked".len();
    }
    false
}

/// Recursively reject `"allow_while_locked": true` anywhere in MCP arguments (`phone_act`,
/// `phone_batch.steps`, `then`/`else`, `macro_recording`, and `flow_yaml`).
fn reject_allow_while_locked(val: &Value) -> CoreResult<()> {
    match val {
        Value::Object(map) => {
            if let Some(v) = map.get("allow_while_locked") {
                let truthy = match v {
                    Value::Bool(b) => *b,
                    Value::Null => false,
                    Value::Number(n) => n.as_i64().unwrap_or(1) != 0,
                    Value::String(s) => !matches!(
                        s.trim().to_ascii_lowercase().as_str(),
                        "" | "false" | "0" | "no"
                    ),
                    _ => true,
                };
                if truthy {
                    return Err(CoreError::coded(
                        "OPERATOR_ONLY",
                        "allow_while_locked is restricted to local operator CLI and cannot be set over MCP",
                    ));
                }
            }
            if let Some(flow_str) = map
                .get("flow_yaml")
                .or_else(|| map.get("content"))
                .and_then(Value::as_str)
                && flow_yaml_enables_allow_while_locked(flow_str)
            {
                return Err(CoreError::coded(
                    "OPERATOR_ONLY",
                    "allow_while_locked is restricted to local operator CLI and cannot be set in MCP flow_yaml",
                ));
            }
            for (_, v) in map {
                reject_allow_while_locked(v)?;
            }
            Ok(())
        }
        Value::Array(arr) => {
            for item in arr {
                reject_allow_while_locked(item)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

const RESERVED_OUTPUT_FILENAMES: &[&str] = &[
    "pause.json",
    "active_agent_pids.json",
    "control_lock.json",
    "estop.json",
    "ca_key.pem",
    "ca_cert.pem",
    "audit.jsonl",
];

/// Strictly confine an MCP output path (`phone_observe`, `phone_act.observe_output_path`,
/// `phone_wait_auth`, `phone_record`) inside `<runtime_dir>/<subdir>/`, rejecting `..`,
/// external absolute paths, Windows drive prefixes, symlinks on any path component, reserved
/// control filenames, and extensions outside `allowed_exts` with `PATH_NOT_ALLOWED`.
pub(crate) fn confine_mcp_output_path(
    raw: &str,
    runtime_dir: &Path,
    subdir: &str,
    allowed_exts: &[&str],
) -> CoreResult<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.contains('\0') {
        return Err(CoreError::coded(
            "PATH_NOT_ALLOWED",
            "Output path must not be empty or contain NUL bytes.",
        ));
    }
    if trimmed.contains('\\') {
        return Err(CoreError::coded(
            "PATH_NOT_ALLOWED",
            format!("Output path {raw:?} contains forbidden backslash separator."),
        ));
    }
    let raw_path = Path::new(trimmed);
    for (idx, comp) in raw_path.components().enumerate() {
        match comp {
            Component::ParentDir => {
                return Err(CoreError::coded(
                    "PATH_NOT_ALLOWED",
                    format!("Output path {raw:?} contains forbidden parent traversal ('..')."),
                ));
            }
            Component::Prefix(_) => {
                return Err(CoreError::coded(
                    "PATH_NOT_ALLOWED",
                    format!("Output path {raw:?} contains a forbidden path prefix."),
                ));
            }
            Component::Normal(os) => {
                let s = os.to_string_lossy();
                if idx == 0
                    && (s == "~"
                        || s.starts_with('~')
                        || (s.len() >= 2
                            && s.as_bytes()[0].is_ascii_alphabetic()
                            && s.as_bytes()[1] == b':'))
                {
                    return Err(CoreError::coded(
                        "PATH_NOT_ALLOWED",
                        format!("Output path {raw:?} escapes private runtime directory."),
                    ));
                }
            }
            Component::RootDir | Component::CurDir => {}
        }
    }

    let ext_ok = raw_path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| allowed_exts.iter().any(|ok| e.eq_ignore_ascii_case(ok)));
    if !ext_ok {
        return Err(CoreError::coded(
            "PATH_NOT_ALLOWED",
            format!(
                "Output path {raw:?} must use an allowed extension ({}).",
                allowed_exts.join(", ")
            ),
        ));
    }

    let _ = std::fs::create_dir_all(runtime_dir);
    let canon_root = std::fs::canonicalize(runtime_dir).map_err(|e| {
        CoreError::coded(
            "PATH_NOT_ALLOWED",
            format!(
                "Failed to resolve private runtime directory {}: {e}",
                runtime_dir.display()
            ),
        )
    })?;

    let rel_under_root: PathBuf = if raw_path.is_absolute() {
        if let Ok(stripped) = raw_path.strip_prefix(&canon_root) {
            stripped.to_path_buf()
        } else if let Ok(stripped) = raw_path.strip_prefix(runtime_dir) {
            stripped.to_path_buf()
        } else {
            return Err(CoreError::coded(
                "PATH_NOT_ALLOWED",
                format!(
                    "Output path {raw:?} escapes private runtime directory {}.",
                    canon_root.display()
                ),
            ));
        }
    } else {
        // Relative path: if caller already prefixed `<subdir>/`, keep as-is under root;
        // otherwise resolve inside `<runtime_dir>/<subdir>/`.
        let first_is_subdir = raw_path
            .components()
            .next()
            .is_some_and(|c| matches!(c, Component::Normal(s) if s == subdir));
        if first_is_subdir {
            raw_path.to_path_buf()
        } else {
            Path::new(subdir).join(raw_path)
        }
    };

    let mut cur = canon_root.clone();
    let mut saw_normal = false;
    for comp in rel_under_root.components() {
        match comp {
            Component::CurDir => continue,
            Component::Normal(seg) => {
                saw_normal = true;
                let lower = seg.to_string_lossy().to_ascii_lowercase();
                if RESERVED_OUTPUT_FILENAMES.contains(&lower.as_str())
                    || matches!(lower.as_str(), "mitm-ca" | "quarantine")
                {
                    return Err(CoreError::coded(
                        "PATH_NOT_ALLOWED",
                        format!("Output path {raw:?} targets a reserved runtime path."),
                    ));
                }
                cur.push(seg);
                if let Ok(meta) = std::fs::symlink_metadata(&cur)
                    && meta.file_type().is_symlink()
                {
                    return Err(CoreError::coded(
                        "PATH_NOT_ALLOWED",
                        format!(
                            "Symlink component {} in output path is not allowed.",
                            cur.display()
                        ),
                    ));
                }
            }
            _ => {
                return Err(CoreError::coded(
                    "PATH_NOT_ALLOWED",
                    format!("Output path {raw:?} contains an invalid path component."),
                ));
            }
        }
    }
    if !saw_normal {
        return Err(CoreError::coded(
            "PATH_NOT_ALLOWED",
            "Output path must specify a filename inside the runtime directory.",
        ));
    }

    // Also check the effective flat destination `<canon_root>/<subdir>/<file_name>` that
    // core's `resolve_runtime_output_path` writes to, rejecting any pre-existing symlink there.
    if let Some(file_name) = cur.file_name() {
        let subdir_path = canon_root.join(subdir);
        if let Ok(meta) = std::fs::symlink_metadata(&subdir_path)
            && meta.file_type().is_symlink()
        {
            return Err(CoreError::coded(
                "PATH_NOT_ALLOWED",
                format!(
                    "Symlink directory {} is not allowed.",
                    subdir_path.display()
                ),
            ));
        }
        let flat_target = subdir_path.join(file_name);
        if let Ok(meta) = std::fs::symlink_metadata(&flat_target)
            && meta.file_type().is_symlink()
        {
            return Err(CoreError::coded(
                "PATH_NOT_ALLOWED",
                format!("Symlink target {} is not allowed.", flat_target.display()),
            ));
        }
    }

    Ok(cur)
}

fn canonical_request_id(id: &Value) -> String {
    match id {
        Value::String(s) => format!("s:{s}"),
        Value::Number(n) => format!("n:{n}"),
        other => format!("j:{other}"),
    }
}

async fn write_json_line<W: AsyncWrite + Unpin>(
    writer: &tokio::sync::Mutex<W>,
    payload: &Value,
) -> std::io::Result<()> {
    let mut out = serde_json::to_string(payload).unwrap_or_default();
    out.push('\n');
    let mut guard = writer.lock().await;
    guard.write_all(out.as_bytes()).await?;
    guard.flush().await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schemas::build_tool_definitions_for_profiles;

    const EXPECTED_29_TOOLS: &[&str] = &[
        "phone_devices",
        "phone_capabilities",
        "phone_status",
        "phone_control_lock",
        "phone_apps",
        "phone_icons",
        "phone_ax",
        "phone_push",
        "phone_pull",
        "phone_observe",
        "phone_act",
        "phone_batch",
        "phone_pause",
        "phone_wait",
        "phone_wait_auth",
        "phone_wait_ready",
        "phone_doctor",
        "phone_read",
        "phone_find",
        "phone_syslog",
        "phone_record",
        "phone_script",
        "phone_dnd",
        "phone_connect",
        "phone_diagnose",
        "phone_crashes",
        "phone_fill_secret",
        "phone_manage_workflows",
        "phone_audio",
        "phone_canvas",
    ];

    #[test]
    fn exposes_exact_29_mcp_tool_schemas() {
        let defs = build_tool_definitions(true);
        assert_eq!(defs.len(), 30);
        let names: Vec<&str> = defs.iter().map(|d| d.name.as_str()).collect();
        assert_eq!(names, EXPECTED_29_TOOLS);
        for d in &defs {
            assert!(
                d.input_schema.is_object(),
                "schema for {} must be JSON object",
                d.name
            );
        }
    }

    #[test]
    fn compact_profile_exposes_exact_5_tools() {
        let defs = build_compact_tool_definitions(true);
        let names: Vec<&str> = defs.iter().map(|d| d.name.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "phone_describe",
                "phone_observe",
                "phone_act",
                "phone_eval",
                "phone_control"
            ]
        );
    }

    #[tokio::test]
    async fn compact_profile_routes_describe_eval_and_control_and_full_handles_crashes_and_secrets()
    {
        let tmp = tempfile::tempdir().unwrap();
        let mem = Arc::new(agent_iphone_core::InMemorySecretProvider::new());
        mem.insert("APP_PIN", b"2468".to_vec());
        let client = Arc::new(
            PhoneClient::mock(true, false)
                .with_runtime_dir(tmp.path().to_path_buf())
                .with_secret_provider(mem),
        );

        let compact = McpServer::with_profiles(
            Arc::clone(&client),
            None,
            SchemaProfile::Gemini,
            ToolProfile::Compact,
        );
        assert_eq!(compact.tools().len(), 5);
        let desc = compact
            .call_tool("phone_describe", serde_json::json!({ "op": "status" }))
            .await;
        assert_eq!(desc["isError"], false);
        let ctrl = compact
            .call_tool(
                "phone_control",
                serde_json::json!({ "op": "estop", "params": { "action": "status" } }),
            )
            .await;
        assert_eq!(ctrl["isError"], false);

        let full = McpServer::new(client, None);
        let crashes = full
            .call_tool("phone_crashes", serde_json::json!({ "limit": 5 }))
            .await;
        // Wired to real `PhoneClient::crashes(limit)` — the mock store's sample
        // reports come back instead of a hardcoded empty list.
        assert_eq!(crashes["isError"], false);
        let crashes_body: Value =
            serde_json::from_str(crashes["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(crashes_body["source"], "mock_afc");
        assert_eq!(crashes_body["count"], 2);
        // `phone_fill_secret` never cold-auto-acquires: hold a lock before injecting credentials.
        let cold_fill = full
            .call_tool(
                "phone_fill_secret",
                serde_json::json!({ "handle": "memory://APP_PIN", "submit": true }),
            )
            .await;
        assert_eq!(cold_fill["isError"], true);
        assert!(
            cold_fill["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("CONTROL_LOCK_NOT_HELD")
        );
        let acq = full
            .call_tool(
                "phone_control_lock",
                serde_json::json!({ "operation": "acquire", "owner": "secret-test", "reason": "pin" }),
            )
            .await;
        assert_eq!(acq["isError"], false);
        let fill = full
            .call_tool(
                "phone_fill_secret",
                serde_json::json!({ "handle": "memory://APP_PIN", "submit": true }),
            )
            .await;
        assert_eq!(fill["isError"], false);
        assert!(!fill.to_string().contains("2468"));
    }

    #[tokio::test]
    async fn handles_initialize_tools_list_and_mock_tool_calls() {
        let tmp = tempfile::tempdir().unwrap();
        let client =
            Arc::new(PhoneClient::mock(true, false).with_runtime_dir(tmp.path().to_path_buf()));
        let server = McpServer::new(client, None);

        let init = server
            .handle_json_line(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#)
            .await
            .unwrap();
        assert_eq!(init["result"]["protocolVersion"], MCP_PROTOCOL_VERSION);

        let list = server
            .handle_json_line(r#"{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}"#)
            .await
            .unwrap();
        assert_eq!(list["result"]["tools"].as_array().unwrap().len(), 30);

        let obs = server
            .call_tool(
                "phone_observe",
                serde_json::json!({ "elements_mode": "none", "include_image": true }),
            )
            .await;
        assert_eq!(obs["isError"], false);
        assert_eq!(obs["content"].as_array().unwrap().len(), 2);
        assert_eq!(obs["content"][1]["type"], "image");
        assert_eq!(obs["content"][1]["mimeType"], "image/jpeg");

        let find = server
            .call_tool("phone_find", serde_json::json!({ "selector": "General" }))
            .await;
        assert_eq!(find["isError"], false);

        // Release server's ephemeral auto-lock from observe/find before testing explicit
        // multi-session lock contention with synthetic session keys `mcp-s1` / `mcp-s2`.
        server.teardown_on_shutdown().await;

        // phone_control_lock wait + auto_acquire
        let wait_acq = server
            .call_tool(
                "phone_control_lock",
                serde_json::json!({
                    "operation": "wait",
                    "auto_acquire": true,
                    "owner": "mcp-worker",
                    "reason": "test",
                    "session_key": "mcp-s1",
                    "timeout": 2.0
                }),
            )
            .await;
        assert_eq!(wait_acq["isError"], false);
        let parsed_acq: Value =
            serde_json::from_str(wait_acq["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(parsed_acq["ok"], true);
        assert_eq!(parsed_acq["acquired"], true);

        // Competing session times out with isError: true and LOCK_WAIT_TIMEOUT
        let wait_to = server
            .call_tool(
                "phone_control_lock",
                serde_json::json!({
                    "operation": "wait",
                    "session_key": "mcp-s2",
                    "timeout": 0.1,
                    "interval": 0.05
                }),
            )
            .await;
        assert_eq!(wait_to["isError"], true);
        let parsed_to: Value =
            serde_json::from_str(wait_to["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(parsed_to["error"], "LOCK_WAIT_TIMEOUT");

        // Release and verify phone_wait_ready
        let rel = server
            .call_tool(
                "phone_control_lock",
                serde_json::json!({ "operation": "release", "session_key": "mcp-s1", "end_keep_awake": true }),
            )
            .await;
        assert_eq!(rel["isError"], false);

        let ready = server
            .call_tool(
                "phone_wait_ready",
                serde_json::json!({
                    "auto_acquire": true,
                    "owner": "mcp-s2",
                    "reason": "ready-now",
                    "session_key": "mcp-s2",
                    "timeout": 2.0
                }),
            )
            .await;
        assert_eq!(ready["isError"], false);
        let parsed_ready: Value =
            serde_json::from_str(ready["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(parsed_ready["ok"], true);
        assert_eq!(parsed_ready["ready"], true);
        assert_eq!(parsed_ready["acquired"], true);

        let _ = server
            .call_tool(
                "phone_control_lock",
                serde_json::json!({ "operation": "release", "session_key": "mcp-s2", "end_keep_awake": true }),
            )
            .await;
    }

    #[test]
    fn all_25_mcp_tool_schemas_are_gemini_and_openapi_safe() {
        fn check_node(node: &Value, path: &str) {
            assert!(
                !node.is_boolean(),
                "boolean schema not allowed by Gemini/OpenAPI at {path}: {node}"
            );
            let Some(obj) = node.as_object() else {
                return;
            };
            assert!(
                !obj.contains_key("$ref") && !obj.contains_key("definitions"),
                "unresolved $ref/definitions at {path}: {node}"
            );
            assert!(
                !obj.contains_key("anyOf") && !obj.contains_key("oneOf"),
                "nullable combiner not unwrapped at {path}: {node}"
            );
            if let Some(ty) = obj.get("type") {
                assert!(
                    ty.is_string(),
                    "non-string type (e.g. nullable array) at {path}: {ty}"
                );
                if ty.as_str() == Some("array") {
                    let items = obj
                        .get("items")
                        .unwrap_or_else(|| panic!("array missing items at {path}"));
                    let items_obj = items
                        .as_object()
                        .unwrap_or_else(|| panic!("array items must be object at {path}: {items}"));
                    assert!(
                        items_obj.get("type").and_then(Value::as_str).is_some(),
                        "array items must have string type at {path}: {items}"
                    );
                    check_node(items, &format!("{path}.items"));
                }
            }
            if let Some(addl) = obj.get("additionalProperties") {
                assert!(
                    !addl.is_boolean(),
                    "boolean additionalProperties at {path}: {addl}"
                );
            }
            if let Some(props) = obj.get("properties").and_then(Value::as_object) {
                for (k, v) in props {
                    check_node(v, &format!("{path}.properties.{k}"));
                }
            }
        }

        let tools = build_tool_definitions(true);
        assert_eq!(tools.len(), 30);
        for t in &tools {
            check_node(&t.input_schema, &t.name);
        }
        let compact = build_compact_tool_definitions(true);
        assert_eq!(compact.len(), 5);
        for t in &compact {
            check_node(&t.input_schema, &t.name);
        }
        let batch = tools.iter().find(|t| t.name == "phone_batch").unwrap();
        assert_eq!(
            batch.input_schema["properties"]["steps"]["items"]["type"],
            "object"
        );
    }

    #[tokio::test]
    async fn mcp_server_auto_binds_default_session_key_when_omitted() {
        let tmp = tempfile::tempdir().unwrap();
        let client =
            Arc::new(PhoneClient::mock(true, false).with_runtime_dir(tmp.path().to_path_buf()));
        let server = McpServer::new(client, None);

        let acq = server
            .call_tool(
                "phone_control_lock",
                serde_json::json!({
                    "operation": "acquire",
                    "owner": "implicit-session-test",
                    "reason": "test default session_key"
                }),
            )
            .await;
        assert_eq!(acq["isError"], false, "acquire failed: {acq}");
        let parsed_acq: Value =
            serde_json::from_str(acq["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(parsed_acq["ok"], true);
        assert_eq!(parsed_acq["control_lock"]["mine"], true);

        let act = server
            .call_tool("phone_act", serde_json::json!({ "action": "home" }))
            .await;
        assert_eq!(act["isError"], false, "act failed: {act}");

        let rel = server
            .call_tool(
                "phone_control_lock",
                serde_json::json!({ "operation": "release", "end_keep_awake": true }),
            )
            .await;
        assert_eq!(rel["isError"], false, "release failed: {rel}");
        let parsed_rel: Value =
            serde_json::from_str(rel["content"][0]["text"].as_str().unwrap()).unwrap();
        assert!(parsed_rel["control_lock"].is_null());
    }

    #[tokio::test]
    async fn run_io_dispatches_concurrently_and_cancels_in_flight_tool_via_notification() {
        use std::time::Duration;
        use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

        let tmp = tempfile::tempdir().unwrap();
        let client =
            Arc::new(PhoneClient::mock(true, false).with_runtime_dir(tmp.path().to_path_buf()));
        // Hold the control lock under another session so `wait` blocks until cancelled.
        client
            .control_lock(
                "acquire",
                Some("other-session"),
                Some("blocker"),
                Some("holding lock"),
                Some(60),
                false,
            )
            .await
            .unwrap();

        let server = Arc::new(McpServer::new(client.clone(), None));
        let (mut stdin_tx, stdin_rx) = tokio::io::duplex(16 * 1024);
        let (stdout_tx, stdout_rx) = tokio::io::duplex(16 * 1024);

        let srv_handle = tokio::spawn({
            let srv = Arc::clone(&server);
            async move { srv.run_io(stdin_rx, stdout_tx).await }
        });

        let mut out_lines = BufReader::new(stdout_rx);

        // 1. Send a long-running blocking tool call (id = 1).
        let req_wait = serde_json::json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "phone_control_lock",
                "arguments": {
                    "operation": "wait",
                    "session_key": "waiter-1",
                    "timeout": 30.0,
                    "interval": 5.0
                }
            }
        });
        stdin_tx
            .write_all(format!("{req_wait}\n").as_bytes())
            .await
            .unwrap();

        // 2. Immediately send non-blocking requests (ping, phone_capabilities, phone_control_lock status).
        let req_ping =
            serde_json::json!({ "jsonrpc": "2.0", "id": 2, "method": "ping", "params": {} });
        let req_caps = serde_json::json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": { "name": "phone_capabilities", "arguments": {} }
        });
        let req_lock_status = serde_json::json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "phone_control_lock",
                "arguments": { "operation": "status", "session_key": "waiter-1" }
            }
        });
        for r in [&req_ping, &req_caps, &req_lock_status] {
            stdin_tx
                .write_all(format!("{r}\n").as_bytes())
                .await
                .unwrap();
        }
        stdin_tx.flush().await.unwrap();

        // All 3 fast requests must complete immediately while id=1 is still waiting.
        let mut received: HashMap<i64, Value> = HashMap::new();
        for _ in 0..3 {
            let mut line = String::new();
            tokio::time::timeout(Duration::from_secs(2), out_lines.read_line(&mut line))
                .await
                .expect("concurrent non-blocking request must respond immediately")
                .unwrap();
            let v: Value = serde_json::from_str(&line).unwrap();
            let id = v["id"].as_i64().unwrap();
            assert_ne!(id, 1, "id=1 should still be blocked waiting on lock");
            received.insert(id, v);
        }
        assert!(received.contains_key(&2));
        assert_eq!(received[&3]["result"]["isError"], false);
        assert_eq!(received[&4]["result"]["isError"], false);

        // 3. Cancel request id=1 via MCP `notifications/cancelled`.
        let cancel = serde_json::json!({
            "jsonrpc": "2.0",
            "method": "notifications/cancelled",
            "params": { "requestId": 1, "reason": "client timeout" }
        });
        stdin_tx
            .write_all(format!("{cancel}\n").as_bytes())
            .await
            .unwrap();
        stdin_tx.flush().await.unwrap();

        // Wait briefly and verify the waiter task was aborted and unregistered, then send a follow-up ping.
        tokio::time::sleep(Duration::from_millis(50)).await;
        let req_ping2 =
            serde_json::json!({ "jsonrpc": "2.0", "id": 5, "method": "ping", "params": {} });
        stdin_tx
            .write_all(format!("{req_ping2}\n").as_bytes())
            .await
            .unwrap();
        stdin_tx.flush().await.unwrap();

        let mut line = String::new();
        tokio::time::timeout(Duration::from_secs(2), out_lines.read_line(&mut line))
            .await
            .expect("follow-up ping after cancellation must respond")
            .unwrap();
        let v: Value = serde_json::from_str(&line).unwrap();
        assert_eq!(
            v["id"], 5,
            "cancelled request id=1 must not emit a response; got {v}"
        );

        // Close stdin and verify server exits cleanly.
        drop(stdin_tx);
        tokio::time::timeout(Duration::from_secs(2), srv_handle)
            .await
            .expect("run_io must exit cleanly on stdin EOF")
            .unwrap()
            .unwrap();

        let _ = client
            .control_lock("release", Some("other-session"), None, None, None, true)
            .await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn mcp_servers_route_through_daemon_ipc_for_fifo_lock_handoff_images_and_policy() {
        use agent_iphone_core::{RpcDispatcher, call_ipc, serve_ipc_until};
        use std::time::{Duration, Instant};

        let tmp = tempfile::tempdir().unwrap();
        let endpoint = tmp.path().join("mcp-daemon.sock");

        // Shared daemon process with --allow-control (disable rate limit so rapid test assertions never flake).
        let mut daemon_policy = agent_iphone_core::ControlPolicy::new(true, false);
        daemon_policy.min_action_interval_ms = 0.0;
        let daemon_client = Arc::new(
            PhoneClient::new(
                Arc::new(agent_iphone_core::MockPhoneBackend::default()),
                daemon_policy,
            )
            .with_runtime_dir(tmp.path().to_path_buf()),
        );
        let (shut_tx, shut_rx) = tokio::sync::oneshot::channel::<()>();
        let ep_srv = endpoint.clone();
        let disp: Arc<dyn RpcDispatcher> = daemon_client.clone();
        let srv = tokio::spawn(async move {
            let _ = serve_ipc_until(ep_srv, disp, async {
                let _ = shut_rx.await;
            })
            .await;
        });

        for _ in 0..40 {
            if call_ipc(&endpoint, "daemon_status", serde_json::json!({}))
                .await
                .is_ok()
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }

        // Two separate MCP server instances (simulating two separate `agent-iphone-mcp` processes)
        // with distinct default_session_key values, both pointing at the shared daemon socket.
        let local_a =
            Arc::new(PhoneClient::mock(true, false).with_runtime_dir(tmp.path().join("unused-a")));
        let local_b =
            Arc::new(PhoneClient::mock(true, false).with_runtime_dir(tmp.path().join("unused-b")));
        let mcp_a = Arc::new(
            McpServer::new(local_a, None)
                .with_daemon_endpoint(endpoint.clone())
                .with_default_session_key("mcp-proc-a"),
        );
        let mcp_b = Arc::new(
            McpServer::new(local_b, None)
                .with_daemon_endpoint(endpoint.clone())
                .with_default_session_key("mcp-proc-b"),
        );

        // 1. Process A acquires lock without explicit session_key (default_session_key forwarded).
        let acq_a = mcp_a
            .call_tool(
                "phone_control_lock",
                serde_json::json!({
                    "operation": "acquire",
                    "owner": "thread-a",
                    "reason": "ordering",
                    "ttl": 60
                }),
            )
            .await;
        assert_eq!(acq_a["isError"], false, "acq_a failed: {acq_a}");
        let parsed_a: Value =
            serde_json::from_str(acq_a["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(parsed_a["control_lock"]["mine"], true);

        // 2. Process B waits with auto_acquire=true and a 10s interval; must wake via daemon's
        //    shared LockCoordinator the instant Process A releases!
        let mcp_b_wait = Arc::clone(&mcp_b);
        let task_b = tokio::spawn(async move {
            mcp_b_wait
                .call_tool(
                    "phone_control_lock",
                    serde_json::json!({
                        "operation": "wait",
                        "auto_acquire": true,
                        "owner": "thread-b",
                        "reason": "passkey",
                        "ttl": 60,
                        "timeout": 5.0,
                        "interval": 10.0
                    }),
                )
                .await
        });

        tokio::time::sleep(Duration::from_millis(80)).await;
        let t0 = Instant::now();
        let rel_a = mcp_a
            .call_tool(
                "phone_control_lock",
                serde_json::json!({ "operation": "release" }),
            )
            .await;
        assert_eq!(rel_a["isError"], false, "rel_a failed: {rel_a}");

        let wait_b = tokio::time::timeout(Duration::from_secs(2), task_b)
            .await
            .expect("Process B must wake immediately via daemon LockCoordinator")
            .unwrap();
        assert!(t0.elapsed() < Duration::from_secs(2));
        assert_eq!(wait_b["isError"], false, "wait_b failed: {wait_b}");
        let parsed_b: Value =
            serde_json::from_str(wait_b["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(parsed_b["ok"], true);
        assert_eq!(parsed_b["acquired"], true);
        assert_eq!(parsed_b["release_reason"], "released");
        assert_eq!(parsed_b["control_lock"]["owner"], "thread-b");
        assert_eq!(parsed_b["control_lock"]["mine"], true);

        // 3. Process B calls phone_observe over daemon IPC -> inline JPEG image block preserved!
        let obs_b = mcp_b
            .call_tool(
                "phone_observe",
                serde_json::json!({ "elements_mode": "none", "include_image": true }),
            )
            .await;
        assert_eq!(obs_b["isError"], false, "obs_b failed: {obs_b}");
        assert_eq!(obs_b["content"].as_array().unwrap().len(), 2);
        assert_eq!(obs_b["content"][1]["type"], "image");
        assert_eq!(obs_b["content"][1]["mimeType"], "image/jpeg");

        // 4. Process A is rejected by daemon while Process B owns the lock (session isolation!).
        let denied_a = mcp_a
            .call_tool("phone_act", serde_json::json!({ "action": "home" }))
            .await;
        assert_eq!(denied_a["isError"], true);
        let parsed_denied: Value =
            serde_json::from_str(denied_a["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(parsed_denied["error"], "CONTROL_LOCKED");

        // 5. phone_script routes cleanly over daemon IPC.
        let script_b = mcp_b
            .call_tool(
                "phone_script",
                serde_json::json!({ "code": "const st = phone.status(); ({ udid: st.udid });" }),
            )
            .await;
        assert_eq!(script_b["isError"], false, "script_b failed: {script_b}");

        // 6. Read-only MCP server pointing at --allow-control daemon MUST reject mutations
        //    AND mask `control_enabled: false` on both `phone_status` and `phone_capabilities`.
        let ro_local = Arc::new(
            PhoneClient::mock(false, false).with_runtime_dir(tmp.path().join("unused-ro")),
        );
        let mcp_ro = McpServer::new(ro_local, None)
            .with_daemon_endpoint(endpoint.clone())
            .with_default_session_key("mcp-proc-ro");
        let ro_act = mcp_ro
            .call_tool("phone_act", serde_json::json!({ "action": "home" }))
            .await;
        assert_eq!(ro_act["isError"], true);
        let parsed_ro: Value =
            serde_json::from_str(ro_act["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(parsed_ro["error"], "CONTROL_DISABLED");

        for tool_name in ["phone_status", "phone_capabilities"] {
            let res = mcp_ro.call_tool(tool_name, serde_json::json!({})).await;
            assert_eq!(res["isError"], false, "{tool_name} failed: {res}");
            let parsed: Value =
                serde_json::from_str(res["content"][0]["text"].as_str().unwrap()).unwrap();
            assert_eq!(
                parsed["control_enabled"], false,
                "read-only MCP must mask control_enabled=false on {tool_name}"
            );
        }

        // 7. Explicit JSON `null` optional fields must not wipe sibling args or fail over daemon IPC.
        let obs_null = mcp_b
            .call_tool(
                "phone_observe",
                serde_json::json!({
                    "elements_mode": "none",
                    "som": true,
                    "grid": null,
                    "include_image": true
                }),
            )
            .await;
        assert_eq!(obs_null["isError"], false, "obs_null failed: {obs_null}");
        assert_eq!(obs_null["content"].as_array().unwrap().len(), 2);

        let lock_null = mcp_b
            .call_tool(
                "phone_control_lock",
                serde_json::json!({
                    "operation": "wait",
                    "auto_acquire": null,
                    "timeout": 0.2
                }),
            )
            .await;
        assert_eq!(lock_null["isError"], false, "lock_null failed: {lock_null}");

        // Explicit `null` bool fields on `phone_act` must succeed in BOTH daemon and local MCP modes.
        let act_null_daemon = mcp_b
            .call_tool(
                "phone_act",
                serde_json::json!({ "action": "home", "observe_after": null, "som": null }),
            )
            .await;
        assert_eq!(
            act_null_daemon["isError"], false,
            "act_null_daemon failed: {act_null_daemon}"
        );

        let local_rw = Arc::new(
            PhoneClient::mock(true, false).with_runtime_dir(tmp.path().join("local-null-act")),
        );
        let mcp_local = McpServer::new(local_rw, None);
        let act_null_local = mcp_local
            .call_tool(
                "phone_act",
                serde_json::json!({ "action": "home", "observe_after": null, "clear": null }),
            )
            .await;
        assert_eq!(
            act_null_local["isError"], false,
            "act_null_local failed: {act_null_local}"
        );

        let _ = mcp_b
            .call_tool(
                "phone_control_lock",
                serde_json::json!({ "operation": "release", "end_keep_awake": true }),
            )
            .await;

        // Omitted/null JSON-RPC params over direct daemon IPC must still succeed for defaultable RPCs,
        // and `batch` steps / `script` alias with explicit `null` fields must deserialize cleanly.
        let obs_omitted = agent_iphone_core::call_ipc(&endpoint, "observe", Value::Null)
            .await
            .expect("observe with Value::Null params should succeed");
        assert_eq!(obs_omitted["ok"], true);

        let batch_null = agent_iphone_core::call_ipc(
            &endpoint,
            "batch",
            serde_json::json!({
                "steps": [
                    { "action": "observe", "elements_mode": "none", "som": true, "grid": null },
                    { "action": null, "kind": "home", "observe_after": null }
                ]
            }),
        )
        .await
        .expect("batch with null step fields should succeed");
        assert_eq!(batch_null["ok"], true);
        assert_eq!(batch_null["steps_executed"], 2);

        let script_alias = agent_iphone_core::call_ipc(
            &endpoint,
            "script",
            serde_json::json!({ "code": null, "script": "2 + 3" }),
        )
        .await
        .expect("script alias with code=null should succeed");
        assert_eq!(script_alias["ok"], true);
        assert_eq!(script_alias["value"], 5);

        let _ = shut_tx.send(());
        let _ = srv.await;
    }

    #[test]
    fn mcp_server_request_futures_stay_small() {
        let client = Arc::new(PhoneClient::ios(
            agent_iphone_protocol::ConnectionConfig::default(),
            false,
            false,
        ));
        let server = McpServer::new(client, None);
        let call_fut = server.call_tool("phone_status", serde_json::json!({}));
        let call_size = std::mem::size_of_val(&call_fut);
        assert!(
            call_size <= 16 * 1024,
            "McpServer::call_tool future too large: {call_size} bytes"
        );
    }

    #[tokio::test]
    async fn dynamic_workflows_ui_live_mirror_resource_and_phone_audio() {
        let tmp = tempfile::tempdir().unwrap();
        let client =
            Arc::new(PhoneClient::mock(true, false).with_runtime_dir(tmp.path().to_path_buf()));
        let server = McpServer::new(client, None);

        // 1. Dynamic workflow toggle via phone_manage_workflows
        let disable = server
            .call_tool(
                "phone_manage_workflows",
                serde_json::json!({ "action": "disable", "workflows": ["diagnostics", "audio"] }),
            )
            .await;
        assert_eq!(disable["isError"], false);
        let parsed: Value =
            serde_json::from_str(disable["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(parsed["list_changed"], true);
        assert_eq!(
            parsed["notification"]["method"],
            "notifications/tools/list_changed"
        );
        assert!(
            !server
                .active_tools()
                .iter()
                .any(|t| t.name == "phone_audio")
        );

        // Disabled tool returns UNKNOWN_TOOL
        let blocked = server
            .call_tool("phone_audio", serde_json::json!({ "action": "status" }))
            .await;
        assert_eq!(blocked["isError"], true);

        // Re-enable audio workflow and invoke phone_audio
        let reenable = server
            .call_tool(
                "phone_manage_workflows",
                serde_json::json!({ "action": "enable", "workflows": ["audio"] }),
            )
            .await;
        assert_eq!(reenable["isError"], false);

        let wav_path = tmp.path().join("silent.wav");
        std::fs::write(
            &wav_path,
            crate::audio::encode_wav_pcm16(16_000, 1, &vec![0i16; 1600]),
        )
        .unwrap();
        let audio = server
            .call_tool(
                "phone_audio",
                serde_json::json!({
                    "action": "transcribe",
                    "audio_path": wav_path.display().to_string(),
                }),
            )
            .await;
        assert_eq!(audio["isError"], false, "audio failed: {audio}");
        let parsed_audio: Value =
            serde_json::from_str(audio["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(parsed_audio["silent"], true);
        assert_eq!(parsed_audio["backend"], "silence_gate");

        // 2. Codex ui://agent-iphone/live-mirror resources/list and resources/read
        let res_list = server
            .handle_json_line(r#"{"jsonrpc":"2.0","id":10,"method":"resources/list","params":{}}"#)
            .await
            .unwrap();
        assert_eq!(
            res_list["result"]["resources"][0]["uri"],
            LIVE_MIRROR_RESOURCE_URI
        );
        assert_eq!(
            res_list["result"]["resources"][0]["_meta"]["ui"]["visibility"],
            serde_json::json!(["app"])
        );

        let res_read = server
            .handle_json_line(
                r#"{"jsonrpc":"2.0","id":11,"method":"resources/read","params":{"uri":"ui://agent-iphone/live-mirror"}}"#,
            )
            .await
            .unwrap();
        let content = &res_read["result"]["contents"][0];
        assert_eq!(content["uri"], LIVE_MIRROR_RESOURCE_URI);
        assert_eq!(
            content["_meta"]["ui"]["visibility"],
            serde_json::json!(["app"])
        );
        assert_eq!(content["_meta"]["frameLease"]["duration_secs"], 5);
        assert!(server.frame_leases().is_leased());
    }

    #[tokio::test]
    async fn phone_audio_rejects_whisper_bin_model_path_and_external_paths() {
        let runtime_tmp = tempfile::tempdir().unwrap();
        let outside_tmp = tempfile::tempdir().unwrap();
        let client = Arc::new(
            PhoneClient::mock(true, false).with_runtime_dir(runtime_tmp.path().to_path_buf()),
        );
        let server = McpServer::new(client, None);

        // 1. Schema must NOT expose whisper_bin or model_path
        let audio_tool = server
            .active_tools()
            .into_iter()
            .find(|t| t.name == "phone_audio")
            .expect("phone_audio tool");
        let props = audio_tool.input_schema["properties"].as_object().unwrap();
        assert!(!props.contains_key("whisper_bin"));
        assert!(!props.contains_key("model_path"));

        // 2. Passing whisper_bin or model_path must be rejected
        let rce_attempt = server
            .call_tool(
                "phone_audio",
                serde_json::json!({
                    "action": "status",
                    "whisper_bin": "/bin/sh",
                }),
            )
            .await;
        assert_eq!(rce_attempt["isError"], true);
        let rce_body: Value =
            serde_json::from_str(rce_attempt["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(rce_body["error"], "INVALID_PARAMS");

        let model_attempt = server
            .call_tool(
                "phone_audio",
                serde_json::json!({
                    "action": "status",
                    "model_path": "/etc/passwd",
                }),
            )
            .await;
        assert_eq!(model_attempt["isError"], true);

        // 3. External file outside runtime_dir must be rejected with PATH_NOT_ALLOWED
        let outside_wav = outside_tmp.path().join("external.wav");
        std::fs::write(
            &outside_wav,
            crate::audio::encode_wav_pcm16(16_000, 1, &vec![0i16; 1600]),
        )
        .unwrap();
        let ext_res = server
            .call_tool(
                "phone_audio",
                serde_json::json!({
                    "action": "check_silence",
                    "audio_path": outside_wav.display().to_string(),
                }),
            )
            .await;
        assert_eq!(ext_res["isError"], true);
        let ext_body: Value =
            serde_json::from_str(ext_res["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(ext_body["error"], "PATH_NOT_ALLOWED");

        // 4. Parent traversal ('..') must be rejected with PATH_NOT_ALLOWED
        let trav_res = server
            .call_tool(
                "phone_audio",
                serde_json::json!({
                    "action": "check_silence",
                    "audio_path": "../escape.wav",
                }),
            )
            .await;
        assert_eq!(trav_res["isError"], true);
        let trav_body: Value =
            serde_json::from_str(trav_res["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(trav_body["error"], "PATH_NOT_ALLOWED");

        // 5. Symlink inside runtime_dir pointing outside must be rejected with PATH_NOT_ALLOWED
        #[cfg(unix)]
        {
            let link_path = runtime_tmp.path().join("link.wav");
            std::os::unix::fs::symlink(&outside_wav, &link_path).unwrap();
            let sym_res = server
                .call_tool(
                    "phone_audio",
                    serde_json::json!({
                        "action": "check_silence",
                        "audio_path": link_path.display().to_string(),
                    }),
                )
                .await;
            assert_eq!(sym_res["isError"], true);
            let sym_body: Value =
                serde_json::from_str(sym_res["content"][0]["text"].as_str().unwrap()).unwrap();
            assert_eq!(sym_body["error"], "PATH_NOT_ALLOWED");
        }
    }

    #[tokio::test]
    async fn phone_control_rejects_self_resume_and_self_estop_clear() {
        let tmp = tempfile::tempdir().unwrap();
        let client =
            Arc::new(PhoneClient::mock(true, false).with_runtime_dir(tmp.path().to_path_buf()));
        let server =
            McpServer::with_profiles(client, None, SchemaProfile::Gemini, ToolProfile::Compact);

        // Pause is allowed over MCP
        let paused = server
            .call_tool(
                "phone_control",
                serde_json::json!({ "op": "pause", "params": { "reason": "human takeover" } }),
            )
            .await;
        assert_eq!(paused["isError"], false, "pause failed: {paused}");

        // Resume MUST be rejected with RESUME_LOCAL_CLI_ONLY
        let resumed = server
            .call_tool("phone_control", serde_json::json!({ "op": "resume" }))
            .await;
        assert_eq!(resumed["isError"], true);
        let resumed_body: Value =
            serde_json::from_str(resumed["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(resumed_body["error"], "RESUME_LOCAL_CLI_ONLY");

        // Triggering estop over MCP is rejected (OPERATOR_ONLY) so agents cannot latch manual locks
        let triggered = server
            .call_tool(
                "phone_control",
                serde_json::json!({ "op": "estop", "params": { "action": "trigger", "reason": "safety" } }),
            )
            .await;
        assert_eq!(triggered["isError"], true);
        let triggered_body: Value =
            serde_json::from_str(triggered["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(triggered_body["error"], "OPERATOR_ONLY");

        // Clearing or resetting estop MUST be rejected with ESTOP_CLEAR_LOCAL_CLI_ONLY
        for action in ["clear", "reset"] {
            let cleared = server
                .call_tool(
                    "phone_control",
                    serde_json::json!({ "op": "estop", "params": { "action": action } }),
                )
                .await;
            assert_eq!(cleared["isError"], true);
            let cleared_body: Value =
                serde_json::from_str(cleared["content"][0]["text"].as_str().unwrap()).unwrap();
            assert_eq!(cleared_body["error"], "ESTOP_CLEAR_LOCAL_CLI_ONLY");
        }
    }

    #[tokio::test]
    async fn steering_human_said_is_injected_into_mcp_tool_responses() {
        // The steering queue is a file in the runtime dir, so a shared default dir
        // makes this test race with any other test that calls a tool: whoever gets
        // there first drains the queue and `human_said` comes back empty.
        let tmp = tempfile::tempdir().unwrap();
        let client =
            Arc::new(PhoneClient::mock(true, false).with_runtime_dir(tmp.path().to_path_buf()));
        let server = McpServer::new(Arc::clone(&client), None);

        client.steering().say("Stop and confirm with me first");
        client.steering().say("Check the recipient name");

        let res = server
            .call_tool("phone_capabilities", serde_json::json!({}))
            .await;
        assert_eq!(res["isError"], false);
        let body: Value =
            serde_json::from_str(res["content"][0]["text"].as_str().unwrap()).unwrap();
        let said = body["human_said"].as_array().expect("human_said array");
        assert_eq!(said.len(), 2);
        assert_eq!(said[0]["text"], "Stop and confirm with me first");
        assert_eq!(said[1]["text"], "Check the recipient name");

        // Queue is drained; next tool call should not repeat human_said
        let res2 = server
            .call_tool("phone_capabilities", serde_json::json!({}))
            .await;
        let body2: Value =
            serde_json::from_str(res2["content"][0]["text"].as_str().unwrap()).unwrap();
        assert!(body2.get("human_said").is_none());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn compact_profile_tools_dispatch_cleanly_over_live_daemon_ipc() {
        let tmp = tempfile::tempdir().unwrap();
        let sock_path = tmp.path().join("daemon.sock");
        let daemon_client =
            Arc::new(PhoneClient::mock(true, false).with_runtime_dir(tmp.path().to_path_buf()));
        let (shutdown_tx, mut shutdown_rx) = tokio::sync::watch::channel(false);
        let sock_for_daemon = sock_path.clone();
        let disp: Arc<dyn agent_iphone_core::RpcDispatcher> = daemon_client.clone();
        let daemon_task = tokio::spawn(async move {
            let _ = agent_iphone_core::ipc::serve_ipc_until(sock_for_daemon, disp, async move {
                let _ = shutdown_rx.changed().await;
            })
            .await;
        });

        // Wait for Unix socket bind
        for _ in 0..50 {
            if sock_path.exists() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        assert!(sock_path.exists(), "daemon socket failed to bind");

        // Local client in MCP server has control DISABLED, while daemon has control ENABLED,
        // proving calls actually route over daemon IPC when allowed, and enforce local policy!
        let mcp_client =
            Arc::new(PhoneClient::mock(true, false).with_runtime_dir(tmp.path().to_path_buf()));
        let server = McpServer::with_profiles(
            mcp_client,
            None,
            SchemaProfile::Gemini,
            ToolProfile::Compact,
        )
        .with_daemon_endpoint(sock_path.clone());

        let desc_status = server
            .call_tool("phone_describe", serde_json::json!({ "op": "status" }))
            .await;
        assert_eq!(
            desc_status["isError"], false,
            "phone_describe(status) failed: {desc_status}"
        );

        let desc_find = server
            .call_tool(
                "phone_describe",
                serde_json::json!({ "op": "find", "params": { "selector": "General" } }),
            )
            .await;
        assert_eq!(
            desc_find["isError"], false,
            "phone_describe(find) failed: {desc_find}"
        );

        let ctrl_lock = server
            .call_tool(
                "phone_control",
                serde_json::json!({ "op": "lock", "params": { "operation": "status" } }),
            )
            .await;
        assert_eq!(
            ctrl_lock["isError"], false,
            "phone_control(lock) failed: {ctrl_lock}"
        );

        let ctrl_estop_trigger = server
            .call_tool(
                "phone_control",
                serde_json::json!({ "op": "estop", "params": { "action": "trigger", "reason": "daemon-ipc-test" } }),
            )
            .await;
        assert_eq!(ctrl_estop_trigger["isError"], true);
        assert_eq!(
            parse_tool_json(&ctrl_estop_trigger)["error"],
            "OPERATOR_ONLY"
        );
        assert!(!daemon_client.estop_status().unwrap().active);

        let ctrl_estop_status = server
            .call_tool(
                "phone_control",
                serde_json::json!({ "op": "estop", "params": { "action": "status" } }),
            )
            .await;
        assert_eq!(
            ctrl_estop_status["isError"], false,
            "phone_control(estop status) failed: {ctrl_estop_status}"
        );

        let eval_list = server
            .call_tool("phone_eval", serde_json::json!({ "list_only": true }))
            .await;
        assert_eq!(
            eval_list["isError"], false,
            "phone_eval(list_only) failed: {eval_list}"
        );

        let _ = shutdown_tx.send(true);
        let _ = daemon_task.await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn phone_audio_live_capture_and_manage_workflows_work_over_daemon_ipc() {
        use agent_iphone_core::{ControlPolicy, LiveAudioPacket, MockPhoneBackend, PhoneBackend};

        let tmp = tempfile::tempdir().unwrap();
        let sock_path = tmp.path().join("daemon.sock");
        let backend = Arc::new(MockPhoneBackend::default());
        backend
            .mock_audio_enabled
            .store(true, std::sync::atomic::Ordering::Release);

        let daemon_client = Arc::new(
            PhoneClient::new(
                Arc::clone(&backend) as Arc<dyn PhoneBackend>,
                ControlPolicy::new(true, false),
            )
            .with_runtime_dir(tmp.path().to_path_buf()),
        );
        let (shutdown_tx, mut shutdown_rx) = tokio::sync::watch::channel(false);
        let sock_for_daemon = sock_path.clone();
        let disp: Arc<dyn agent_iphone_core::RpcDispatcher> = daemon_client.clone();
        let daemon_task = tokio::spawn(async move {
            let _ = agent_iphone_core::ipc::serve_ipc_until(sock_for_daemon, disp, async move {
                let _ = shutdown_rx.changed().await;
            })
            .await;
        });

        for _ in 0..50 {
            if sock_path.exists() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        assert!(sock_path.exists());

        let mcp_client =
            Arc::new(PhoneClient::mock(false, false).with_runtime_dir(tmp.path().to_path_buf()));
        let server = McpServer::new(mcp_client, None).with_daemon_endpoint(sock_path);

        // 1. phone_manage_workflows MUST run locally without UNKNOWN_METHOD from daemon
        let wf = server
            .call_tool(
                "phone_manage_workflows",
                serde_json::json!({ "action": "list" }),
            )
            .await;
        assert_eq!(wf["isError"], false, "phone_manage_workflows failed: {wf}");

        // 2. 0-packet silent stream -> digital_silence_zero_packets (-120 dBFS, silent=true)
        let silent_cap = server
            .call_tool(
                "phone_audio",
                serde_json::json!({
                    "action": "capture",
                    "duration_secs": 0.12,
                    "output_path": "silent_capture.wav",
                }),
            )
            .await;
        assert_eq!(
            silent_cap["isError"], false,
            "silent capture failed: {silent_cap}"
        );
        let silent_body: Value =
            serde_json::from_str(silent_cap["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(silent_body["silent"], true);
        assert_eq!(silent_body["packets_captured"], 0);
        assert_eq!(silent_body["decode_method"], "digital_silence_zero_packets");

        // 3. Live CoreDevice RFC 3551 RTP L16 (PT 11, 44.1 kHz mono big-endian PCM16) streamed during capture -> audible WAV!
        let tx = backend.mock_audio_tx.clone();
        tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(30)).await;
            let mut pcm_payload = Vec::with_capacity(3200);
            for _ in 0..1600 {
                pcm_payload.extend_from_slice(&14_000i16.to_be_bytes());
            }
            let _ = tx.send(LiveAudioPacket {
                sequence_number: 1,
                timestamp: 44100,
                payload_type: 11,
                payload: pcm_payload,
                raw_rtp: vec![],
            });
        });

        let audible_cap = server
            .call_tool(
                "phone_audio",
                serde_json::json!({
                    "action": "capture",
                    "duration_secs": 0.15,
                    "output_path": "audible_capture.wav",
                }),
            )
            .await;
        assert_eq!(
            audible_cap["isError"], false,
            "audible capture failed: {audible_cap}"
        );
        let audible_body: Value =
            serde_json::from_str(audible_cap["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(
            audible_body["silent"], false,
            "audible body: {audible_body}"
        );
        assert_eq!(audible_body["packets_captured"], 1);
        assert_eq!(audible_body["decode_method"], "native_rtp_l16");
        assert!(audible_body["rms_dbfs"].as_f64().unwrap() > -15.0);

        let _ = shutdown_tx.send(true);
        let _ = daemon_task.await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn r4_gemini_b2_require_human_approval_enforced_over_less_strict_daemon_and_compact_workflows()
     {
        use agent_iphone_core::{ApprovalDecisionKind, InMemorySecretProvider};

        let tmp = tempfile::tempdir().unwrap();
        let sock_path = tmp.path().join("daemon-r4.sock");
        let mem = Arc::new(InMemorySecretProvider::new());
        mem.insert("PIN", b"9999".to_vec());

        // Daemon is started WITHOUT `--require-human-approval`
        let daemon_client =
            Arc::new(
                PhoneClient::mock(true, false)
                    .with_runtime_dir(tmp.path().to_path_buf())
                    .with_secret_provider(
                        Arc::clone(&mem) as Arc<dyn agent_iphone_core::SecretProvider>
                    )
                    .with_skip_ambient_harness_check_for_test(true),
            );
        let (shutdown_tx, mut shutdown_rx) = tokio::sync::watch::channel(false);
        let sock_bg = sock_path.clone();
        let disp: Arc<dyn agent_iphone_core::RpcDispatcher> = daemon_client.clone();
        let daemon_task = tokio::spawn(async move {
            let _ = agent_iphone_core::serve_ipc_until(sock_bg, disp, async move {
                let _ = shutdown_rx.changed().await;
            })
            .await;
        });
        for _ in 0..50 {
            if sock_path.exists() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        assert!(sock_path.exists());

        // MCP server IS started WITH `--require-human-approval` and connected to that daemon!
        let mcp_client = Arc::new(
            PhoneClient::mock(true, false)
                .with_runtime_dir(tmp.path().to_path_buf())
                .with_secret_provider(mem)
                .with_require_human_approval(true),
        );
        let server =
            McpServer::new(Arc::clone(&mcp_client), None).with_daemon_endpoint(sock_path.clone());

        // 1. `phone_act` with `confirm_risky: true` MUST STILL be blocked with `APPROVAL_REQUIRED`!
        let act_res = server
            .call_tool(
                "phone_act",
                serde_json::json!({
                    "action": "tap",
                    "x": 0.5,
                    "y": 0.5,
                    "coord_space": "normalized",
                    "label": "송금",
                    "confirm_risky": true,
                }),
            )
            .await;
        assert_eq!(
            act_res["isError"], true,
            "expected APPROVAL_REQUIRED: {act_res}"
        );
        let act_err: Value =
            serde_json::from_str(act_res["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(act_err["error"], "APPROVAL_REQUIRED");
        assert_eq!(act_err["details"]["require_human_approval"], true);
        let card_id = act_err["details"]["approval_card_id"]
            .as_str()
            .unwrap()
            .to_string();

        // 2. `phone_fill_secret` over daemon IPC MUST ALSO require human approval!
        let fill_res = server
            .call_tool(
                "phone_fill_secret",
                serde_json::json!({ "handle": "memory://PIN" }),
            )
            .await;
        assert_eq!(fill_res["isError"], true);
        let fill_err: Value =
            serde_json::from_str(fill_res["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(fill_err["error"], "APPROVAL_REQUIRED");

        // 3. `phone_batch` with a risky step over daemon IPC MUST ALSO require human approval!
        let batch_res = server
            .call_tool(
                "phone_batch",
                serde_json::json!({
                    "steps": [{
                        "action": "tap",
                        "x": 0.5,
                        "y": 0.5,
                        "coord_space": "normalized",
                        "label": "송금",
                        "confirm_risky": true
                    }]
                }),
            )
            .await;
        assert_eq!(
            batch_res["isError"], true,
            "batch must fail risky step: {batch_res}"
        );

        // 4. After out-of-band operator approval, retrying `phone_act` with `approval_card_id` succeeds
        //    (respecting the daemon's 50ms default min_action_interval_ms rate-limit window)!
        agent_iphone_core::register_active_agent_pids_in_dir(tmp.path(), 999_992).unwrap();
        daemon_client.approval_broker().set_card_creator_for_test(
            &card_id,
            Some(999_992),
            Vec::new(),
        );
        daemon_client
            .decide_approval_operator(&card_id, ApprovalDecisionKind::AllowOnce, "human-op", None)
            .unwrap();
        tokio::time::sleep(std::time::Duration::from_millis(65)).await;
        let approved_res = server
            .call_tool(
                "phone_act",
                serde_json::json!({
                    "action": "tap",
                    "x": 0.5,
                    "y": 0.5,
                    "coord_space": "normalized",
                    "label": "송금",
                    "confirm_risky": true,
                    "approval_card_id": card_id,
                }),
            )
            .await;
        assert_eq!(
            approved_res["isError"], false,
            "approved retry failed: {approved_res}"
        );

        // 5. Compact profile respects disabled workflow groups (`diagnostics` disabled -> `phone_describe(op="doctor")` blocked).
        let compact = McpServer::with_profiles(
            mcp_client,
            None,
            SchemaProfile::Gemini,
            ToolProfile::Compact,
        )
        .with_daemon_endpoint(sock_path);
        compact.workflows.disable(&[WorkflowGroup::Diagnostics]);
        let disabled_doctor = compact
            .call_tool("phone_describe", serde_json::json!({ "op": "doctor" }))
            .await;
        assert_eq!(disabled_doctor["isError"], true);
        let disabled_err: Value =
            serde_json::from_str(disabled_doctor["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(disabled_err["error"], "UNKNOWN_TOOL");

        let _ = shutdown_tx.send(true);
        let _ = daemon_task.await;
    }

    fn parse_tool_json(resp: &Value) -> Value {
        serde_json::from_str(resp["content"][0]["text"].as_str().unwrap()).unwrap()
    }

    /// Drain an entire HTTP/1.1 request (headers through `\r\n\r\n` plus any
    /// `Content-Length` or chunked body) so closing a Windows loopback socket never
    /// emits TCP RST (`WSAECONNABORTED`, os error 10053) on unread request bytes.
    async fn drain_test_http_request(stream: &mut tokio::net::TcpStream) -> String {
        use tokio::io::AsyncReadExt;

        let mut buf = Vec::with_capacity(4096);
        let mut chunk = [0u8; 4096];
        let mut header_end: Option<usize> = None;
        let mut content_len: usize = 0;
        let mut is_chunked = false;

        while let Ok(n) = stream.read(&mut chunk).await {
            if n == 0 {
                break;
            }
            buf.extend_from_slice(&chunk[..n]);

            if header_end.is_none() {
                if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    let end = pos + 4;
                    header_end = Some(end);
                    let headers = String::from_utf8_lossy(&buf[..pos]);
                    for line in headers.lines().skip(1) {
                        if let Some((k, v)) = line.split_once(':') {
                            if k.trim().eq_ignore_ascii_case("content-length") {
                                content_len = v.trim().parse::<usize>().unwrap_or(0);
                            } else if k.trim().eq_ignore_ascii_case("transfer-encoding")
                                && v.to_ascii_lowercase().contains("chunked")
                            {
                                is_chunked = true;
                            }
                        }
                    }
                } else if buf.len() >= 64 * 1024 {
                    break;
                }
            }

            if let Some(end) = header_end {
                if is_chunked {
                    let body = &buf[end..];
                    if body.starts_with(b"0\r\n\r\n")
                        || body.windows(7).any(|w| w == b"\r\n0\r\n\r\n")
                    {
                        break;
                    }
                } else if buf.len() >= end.saturating_add(content_len) {
                    break;
                }
            }
        }

        let end = header_end.unwrap_or(buf.len());
        String::from_utf8_lossy(&buf[..end]).into_owned()
    }

    async fn write_test_http_response(
        stream: &mut tokio::net::TcpStream,
        content_type: Option<&str>,
        body: &[u8],
    ) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let header = match content_type {
            Some(ct) => format!(
                "HTTP/1.1 200 OK\r\nContent-Type: {ct}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            ),
            None => format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            ),
        };
        let _ = stream.write_all(header.as_bytes()).await;
        let _ = stream.write_all(body).await;
        let _ = stream.flush().await;
        let _ = stream.shutdown().await;
        let mut eof = [0u8; 64];
        let _ = tokio::time::timeout(std::time::Duration::from_millis(200), stream.read(&mut eof))
            .await;
    }

    #[test]
    fn stage_b1_catalog_validates_all_four_profiles_and_exposes_udid_on_per_device_tools() {
        for tool_profile in [
            ToolProfile::Full,
            ToolProfile::Compact,
            ToolProfile::Code,
            ToolProfile::Repl,
        ] {
            for schema_profile in [
                SchemaProfile::StrictMcp,
                SchemaProfile::Gemini,
                SchemaProfile::OpenAi,
                SchemaProfile::OpenApi,
            ] {
                let catalog =
                    build_tool_definitions_for_profiles(true, schema_profile, tool_profile);
                let expected_len = match tool_profile {
                    ToolProfile::Full => 30,
                    ToolProfile::Compact => 5,
                    ToolProfile::Code => 2,
                    ToolProfile::Repl => 1,
                };
                assert_eq!(catalog.len(), expected_len);
                let violations = validate_catalog(&catalog, schema_profile);
                assert!(
                    violations.is_empty(),
                    "profile {schema_profile:?} / {tool_profile:?} reported violations: {violations:?}"
                );
            }
        }

        // Every per-device tool in Full profile must expose `udid`
        let full = build_tool_definitions(true);
        let host_only = ["phone_devices", "phone_manage_workflows"];
        for tool in &full {
            if host_only.contains(&tool.name.as_str()) {
                continue;
            }
            let props = tool.input_schema["properties"].as_object().unwrap();
            assert!(
                props.contains_key("udid"),
                "per-device tool {} is missing `udid` schema property",
                tool.name
            );
        }

        // Every compact tool must expose `udid`
        let compact = build_compact_tool_definitions(true);
        for tool in &compact {
            let props = tool.input_schema["properties"].as_object().unwrap();
            assert!(
                props.contains_key("udid"),
                "compact tool {} is missing `udid` schema property",
                tool.name
            );
        }

        // Spot-check newly wired fields on phone_act, phone_pull, phone_doctor, phone_batch, phone_diagnose
        let find_props = |name: &str| {
            full.iter().find(|t| t.name == name).unwrap().input_schema["properties"]
                .as_object()
                .unwrap()
                .clone()
        };
        let act_props = find_props("phone_act");
        for k in [
            "uri",
            "local_path",
            "upgrade",
            "latitude",
            "longitude",
            "appearance",
            "locale",
            "udid",
        ] {
            assert!(act_props.contains_key(k), "phone_act missing {k}");
        }
        let pull_props = find_props("phone_pull");
        assert!(pull_props.contains_key("list_only"));
        let doc_props = find_props("phone_doctor");
        assert!(doc_props.contains_key("install_ddi"));
        assert!(doc_props.contains_key("ddi_dir"));
        let batch_props = find_props("phone_batch");
        for k in [
            "flow_yaml",
            "macro_recording",
            "explore",
            "max_steps",
            "max_depth",
            "bundle_id",
        ] {
            assert!(batch_props.contains_key(k), "phone_batch missing {k}");
        }
        let diag_props = find_props("phone_diagnose");
        for k in [
            "capture_traffic_secs",
            "max_packets",
            "pcap_output_path",
            "process_filter",
            "webview_mode",
            "list_files_domain",
            "list_files_path",
            "bundle_id",
            "include_screen_history",
        ] {
            assert!(diag_props.contains_key(k), "phone_diagnose missing {k}");
        }
    }

    #[tokio::test]
    async fn stage_b1_multi_device_concurrent_fleet_routing_isolates_state_per_udid() {
        let tmp = tempfile::tempdir().unwrap();
        let default_client =
            Arc::new(PhoneClient::mock(true, false).with_runtime_dir(tmp.path().to_path_buf()));
        let server = Arc::new(McpServer::new(Arc::clone(&default_client), None));

        // 1. Concurrent `tools/call` against 2 distinct UDIDs dynamically resolved via fleet factory.
        let (acq1, acq2) = tokio::join!(
            server.call_tool(
                "phone_control_lock",
                serde_json::json!({
                    "operation": "acquire",
                    "owner": "worker-1",
                    "reason": "device-1-task",
                    "session_key": "sess-1",
                    "udid": "00008140-DEV1"
                })
            ),
            server.call_tool(
                "phone_control_lock",
                serde_json::json!({
                    "operation": "acquire",
                    "owner": "worker-2",
                    "reason": "device-2-task",
                    "session_key": "sess-2",
                    "udid": "00008140-DEV2"
                })
            ),
        );
        assert_eq!(acq1["isError"], false, "acq1 failed: {acq1}");
        assert_eq!(acq2["isError"], false, "acq2 failed: {acq2}");
        assert_eq!(parse_tool_json(&acq1)["control_lock"]["owner"], "worker-1");
        assert_eq!(parse_tool_json(&acq2)["control_lock"]["owner"], "worker-2");

        // Verify isolated per-UDID runtime directories and active fleet UDIDs.
        let client1 = server.fleet().resolve(Some("00008140-DEV1")).unwrap();
        let client2 = server.fleet().resolve(Some("00008140-DEV2")).unwrap();
        assert!(!Arc::ptr_eq(&client1, &client2));
        assert_eq!(
            client1.runtime_dir(),
            tmp.path().join("devices").join("00008140-DEV1")
        );
        assert_eq!(
            client2.runtime_dir(),
            tmp.path().join("devices").join("00008140-DEV2")
        );
        assert_eq!(
            server.fleet().list_active_udids(),
            vec!["00008140-DEV1", "00008140-DEV2"]
        );

        // 2. Mutate appearance on DEV1 ONLY; DEV2 remains "light".
        let set_dark = server
            .call_tool(
                "phone_act",
                serde_json::json!({
                    "action": "set_appearance",
                    "appearance": "dark",
                    "session_key": "sess-1",
                    "udid": "00008140-DEV1"
                }),
            )
            .await;
        assert_eq!(set_dark["isError"], false, "set_dark failed: {set_dark}");
        assert_eq!(
            client1.get_appearance().await.unwrap()["appearance"],
            "dark"
        );
        assert_eq!(
            client2.get_appearance().await.unwrap()["appearance"],
            "light"
        );

        // 3. Trigger E-STOP on DEV1 ONLY via compact server sharing the same fleet router.
        let compact = McpServer::with_profiles(
            Arc::clone(&default_client),
            None,
            SchemaProfile::Gemini,
            ToolProfile::Compact,
        )
        .with_fleet_router(Arc::clone(server.fleet()));

        let desc_app1 = compact
            .call_tool(
                "phone_describe",
                serde_json::json!({ "op": "appearance", "udid": "00008140-DEV1" }),
            )
            .await;
        let desc_app2 = compact
            .call_tool(
                "phone_describe",
                serde_json::json!({ "op": "appearance", "udid": "00008140-DEV2" }),
            )
            .await;
        assert_eq!(parse_tool_json(&desc_app1)["appearance"], "dark");
        assert_eq!(parse_tool_json(&desc_app2)["appearance"], "light");

        // Triggering estop over MCP is rejected (OPERATOR_ONLY); only local CLI `agent-iphone stop` / `estop` can halt a device.
        let estop1_mcp = compact
            .call_tool(
                "phone_control",
                serde_json::json!({
                    "op": "estop",
                    "udid": "00008140-DEV1",
                    "params": { "action": "trigger", "reason": "dev1-halt" }
                }),
            )
            .await;
        assert_eq!(estop1_mcp["isError"], true);
        assert_eq!(parse_tool_json(&estop1_mcp)["error"], "OPERATOR_ONLY");

        // Triggering estop locally on DEV1's client blocks DEV1 while DEV2 keeps running actions concurrently!
        server
            .fleet
            .resolve(Some("00008140-DEV1"))
            .unwrap()
            .trigger_estop("dev1-halt")
            .unwrap();
        let act_dev1 = server
            .call_tool(
                "phone_act",
                serde_json::json!({
                    "action": "home",
                    "session_key": "sess-1",
                    "udid": "00008140-DEV1"
                }),
            )
            .await;
        assert_eq!(act_dev1["isError"], true);
        assert_eq!(parse_tool_json(&act_dev1)["error"], "DEVICE_ESTOPPED");

        let act_dev2 = server
            .call_tool(
                "phone_act",
                serde_json::json!({
                    "action": "home",
                    "session_key": "sess-2",
                    "udid": "00008140-DEV2"
                }),
            )
            .await;
        assert_eq!(act_dev2["isError"], false, "act_dev2 failed: {act_dev2}");

        // 4. Path traversal UDID fails closed with INVALID_UDID.
        let bad_udid = server
            .call_tool("phone_status", serde_json::json!({ "udid": "../escape" }))
            .await;
        assert_eq!(bad_udid["isError"], true);
        assert_eq!(parse_tool_json(&bad_udid)["error"], "INVALID_UDID");
    }

    #[tokio::test]
    async fn stage_b1_phone_act_pull_list_and_doctor_ddi_capabilities() {
        let tmp = tempfile::tempdir().unwrap();
        let mut policy = agent_iphone_core::ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        let client = Arc::new(
            PhoneClient::new(
                Arc::new(agent_iphone_core::MockPhoneBackend::default()),
                policy,
            )
            .with_runtime_dir(tmp.path().to_path_buf()),
        );
        let server = McpServer::new(Arc::clone(&client), None);

        // 1. open_url
        let open_url = server
            .call_tool(
                "phone_act",
                serde_json::json!({
                    "action": "open_url",
                    "uri": "https://example.com/docs"
                }),
            )
            .await;
        assert_eq!(open_url["isError"], false, "open_url failed: {open_url}");
        let open_body = parse_tool_json(&open_url);
        assert_eq!(open_body["url"], "https://example.com/docs");
        assert_eq!(open_body["bundle_id"], "com.apple.mobilesafari");

        // 2. install_app
        let ipa_path = tmp.path().join("demo.ipa");
        std::fs::write(&ipa_path, b"PK\x03\x04mock-ipa").unwrap();
        let install = server
            .call_tool(
                "phone_act",
                serde_json::json!({
                    "action": "install_app",
                    "local_path": ipa_path.display().to_string(),
                    "upgrade": true,
                    "confirm_risky": true
                }),
            )
            .await;
        assert_eq!(install["isError"], false, "install_app failed: {install}");
        assert_eq!(
            parse_tool_json(&install)["install"]["bundle_id"],
            "com.mock.installed"
        );

        // 3. uninstall_app (third-party allowed with confirm_risky; com.apple.* blocked!)
        let uninstall = server
            .call_tool(
                "phone_act",
                serde_json::json!({
                    "action": "uninstall_app",
                    "bundle_id": "com.example.demo",
                    "confirm_risky": true
                }),
            )
            .await;
        assert_eq!(
            uninstall["isError"], false,
            "uninstall_app failed: {uninstall}"
        );
        assert_eq!(parse_tool_json(&uninstall)["uninstalled"], true);

        let sys_uninstall = server
            .call_tool(
                "phone_act",
                serde_json::json!({
                    "action": "uninstall_app",
                    "bundle_id": "com.apple.Preferences",
                    "confirm_risky": true
                }),
            )
            .await;
        assert_eq!(sys_uninstall["isError"], true);
        assert_eq!(
            parse_tool_json(&sys_uninstall)["error"],
            "BLOCKED_SYSTEM_APP"
        );

        // 4. set_location & clear_location
        let set_loc = server
            .call_tool(
                "phone_act",
                serde_json::json!({
                    "action": "set_location",
                    "latitude": 37.5665,
                    "longitude": 126.9780
                }),
            )
            .await;
        assert_eq!(set_loc["isError"], false, "set_location failed: {set_loc}");
        assert_eq!(parse_tool_json(&set_loc)["latitude"], 37.5665);

        let clear_loc = server
            .call_tool(
                "phone_act",
                serde_json::json!({ "action": "clear_location" }),
            )
            .await;
        assert_eq!(
            clear_loc["isError"], false,
            "clear_location failed: {clear_loc}"
        );
        assert_eq!(parse_tool_json(&clear_loc)["location_cleared"], true);

        // 5. set_appearance & launch_app with locale
        let set_app = server
            .call_tool(
                "phone_act",
                serde_json::json!({
                    "action": "set_appearance",
                    "appearance": "dark"
                }),
            )
            .await;
        assert_eq!(
            set_app["isError"], false,
            "set_appearance failed: {set_app}"
        );
        assert_eq!(client.get_appearance().await.unwrap()["appearance"], "dark");

        let launch_loc = server
            .call_tool(
                "phone_act",
                serde_json::json!({
                    "action": "launch_app",
                    "bundle_id": "com.apple.Preferences",
                    "locale": "ko_KR"
                }),
            )
            .await;
        assert_eq!(
            launch_loc["isError"], false,
            "launch_app locale failed: {launch_loc}"
        );

        // 6. phone_pull with list_only=true -> house_arrest / list_files
        let ls = server
            .call_tool(
                "phone_pull",
                serde_json::json!({
                    "remote_path": "/",
                    "list_only": true,
                    "domain": "app_data",
                    "identifier": "com.example.demo"
                }),
            )
            .await;
        assert_eq!(ls["isError"], false, "phone_pull(list_only) failed: {ls}");
        let ls_body = parse_tool_json(&ls);
        assert_eq!(ls_body["count"], 3);
        assert_eq!(ls_body["entries"][0], "Documents");

        // 7. phone_doctor with install_ddi=true (offline loopback auto-mount & explicit ddi_dir)
        let valid_manifest = r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict><key>BuildIdentities</key><array><dict><key>Manifest</key><dict><key>Cryptex1,AppOS</key><dict/></dict></dict></array></dict></plist>"#;

        // Serve a local loopback DDI mirror so zero-config auto-mount tests stay 100% offline
        // without hitting GitHub or violating default pinned SHA-256 verification.
        let ddi_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let ddi_mirror_addr = ddi_listener.local_addr().unwrap();
        let manifest_bytes = valid_manifest.as_bytes().to_vec();
        let ddi_mirror_task = tokio::spawn(async move {
            for _ in 0..8 {
                let Ok((mut stream, _)) = ddi_listener.accept().await else {
                    break;
                };
                let manifest_c = manifest_bytes.clone();
                tokio::spawn(async move {
                    let req = drain_test_http_request(&mut stream).await;
                    let first_line = req.lines().next().unwrap_or_default();
                    let path = first_line.split_whitespace().nth(1).unwrap_or("/");
                    let body: Vec<u8> = if path.ends_with("/BuildManifest.plist") {
                        manifest_c
                    } else {
                        b"mock-ddi-artifact".to_vec()
                    };
                    write_test_http_response(&mut stream, None, &body).await;
                });
            }
        });
        let auto_res = client
            .auto_mount_ddi(None, Some(&format!("http://{ddi_mirror_addr}")))
            .await
            .expect("offline loopback auto_mount_ddi should succeed");
        assert_eq!(auto_res["installed"], true);
        assert_eq!(auto_res["auto_fetched"], true);
        ddi_mirror_task.abort();

        let ddi_dir = tmp.path().join("ddi-restore");
        std::fs::create_dir_all(&ddi_dir).unwrap();
        std::fs::write(ddi_dir.join("BuildManifest.plist"), valid_manifest).unwrap();
        for fname in [
            "Image.dmg",
            "Image.dmg.trustcache",
            "Image.dmg.cryptex_info",
            "Image.dmg.root_hash",
        ] {
            std::fs::write(ddi_dir.join(fname), b"mock-ddi-artifact").unwrap();
        }
        let doc_install = server
            .call_tool(
                "phone_doctor",
                serde_json::json!({
                    "install_ddi": true,
                    "ddi_dir": ddi_dir.display().to_string()
                }),
            )
            .await;
        assert_eq!(
            doc_install["isError"], false,
            "doctor install failed: {doc_install}"
        );
        let doc_i_body = parse_tool_json(&doc_install);
        assert_eq!(doc_i_body["ddi_install"]["installed"], true);
        assert_eq!(doc_i_body["ddi_status"]["mounted"], true);
        assert!(
            !doc_i_body["mounted_cryptexes"]
                .as_array()
                .unwrap()
                .is_empty()
        );

        // Read-only server must reject phone_doctor(install_ddi=true) both with and without ddi_dir.
        let ro_client =
            Arc::new(PhoneClient::mock(false, false).with_runtime_dir(tmp.path().join("ro")));
        let ro_server = McpServer::new(ro_client, None);
        for args in [
            serde_json::json!({ "install_ddi": true }),
            serde_json::json!({
                "install_ddi": true,
                "ddi_dir": ddi_dir.display().to_string()
            }),
        ] {
            let ro_install = ro_server.call_tool("phone_doctor", args).await;
            assert_eq!(ro_install["isError"], true);
            assert_eq!(parse_tool_json(&ro_install)["error"], "CONTROL_DISABLED");
        }
    }

    #[tokio::test]
    async fn stage_b1_phone_batch_flows_macros_and_explore_enforce_control_policy() {
        let tmp = tempfile::tempdir().unwrap();
        let mut policy = agent_iphone_core::ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        let client = Arc::new(
            PhoneClient::new(
                Arc::new(agent_iphone_core::MockPhoneBackend::default()),
                policy,
            )
            .with_runtime_dir(tmp.path().to_path_buf()),
        );
        let server = McpServer::new(Arc::clone(&client), None);

        // 1. Declarative Maestro YAML flow via phone_batch(flow_yaml=...)
        let yaml_flow = "appId: com.apple.Preferences\n---\n- launchApp\n- assertVisible: \"{{TARGET}}\"\n- home\n";
        let flow_res = server
            .call_tool(
                "phone_batch",
                serde_json::json!({
                    "flow_yaml": yaml_flow,
                    "args": { "TARGET": "General" }
                }),
            )
            .await;
        assert_eq!(flow_res["isError"], false, "flow_yaml failed: {flow_res}");
        let flow_body = parse_tool_json(&flow_res);
        assert_eq!(flow_body["ok"], true);
        assert_eq!(flow_body["completed_steps"], 3);
        assert_eq!(flow_body["total_steps"], 3);

        // 2. Deterministic MacroRecording replay via phone_batch(macro_recording=...)
        let mut rec = agent_iphone_core::MacroRecording::new("smoke-macro", "go home");
        rec.steps.push(agent_iphone_core::MacroStep {
            action: PhoneAction {
                action: Some("home".into()),
                ..Default::default()
            },
            description: Some("press home".into()),
            delay_ms: None,
            expect_label: None,
            expect_bundle_id: None,
        });
        let macro_res = server
            .call_tool(
                "phone_batch",
                serde_json::json!({
                    "macro_recording": serde_json::to_value(&rec).unwrap()
                }),
            )
            .await;
        assert_eq!(
            macro_res["isError"], false,
            "macro_recording failed: {macro_res}"
        );
        let macro_body = parse_tool_json(&macro_res);
        assert_eq!(macro_body["ok"], true);
        assert_eq!(macro_body["status"], "completed");
        assert_eq!(macro_body["steps_executed"], 1);

        // 3. Bounded BFS UI exploration via phone_batch(explore=true)
        let exp_res = server
            .call_tool(
                "phone_batch",
                serde_json::json!({
                    "explore": true,
                    "max_steps": 2,
                    "max_depth": 1,
                    "bundle_id": "com.apple.Preferences"
                }),
            )
            .await;
        assert_eq!(exp_res["isError"], false, "explore failed: {exp_res}");
        let exp_body = parse_tool_json(&exp_res);
        assert_eq!(exp_body["ok"], true);
        assert!(!exp_body["visited_screens"].as_array().unwrap().is_empty());

        // 4. Read-only MCP server blocks phone_batch for flow_yaml, macro_recording, and explore!
        let ro_client =
            Arc::new(PhoneClient::mock(false, false).with_runtime_dir(tmp.path().join("ro")));
        let ro_server = McpServer::new(ro_client, None);
        for payload in [
            serde_json::json!({ "flow_yaml": yaml_flow }),
            serde_json::json!({ "macro_recording": serde_json::to_value(&rec).unwrap() }),
            serde_json::json!({ "explore": true, "max_steps": 1 }),
        ] {
            let blocked = ro_server.call_tool("phone_batch", payload).await;
            assert_eq!(blocked["isError"], true);
            assert_eq!(parse_tool_json(&blocked)["error"], "CONTROL_DISABLED");
        }
    }

    #[tokio::test]
    async fn stage_b1_phone_diagnose_and_compact_describe_expose_files_traffic_webview_history() {
        let tmp = tempfile::tempdir().unwrap();
        let client =
            Arc::new(PhoneClient::mock(true, false).with_runtime_dir(tmp.path().to_path_buf()));
        let full = McpServer::new(Arc::clone(&client), None);
        let compact = McpServer::with_profiles(
            Arc::clone(&client),
            None,
            SchemaProfile::Gemini,
            ToolProfile::Compact,
        );

        // Seed screen_history with an observation
        let obs = full
            .call_tool(
                "phone_observe",
                serde_json::json!({ "elements_mode": "none", "include_image": false }),
            )
            .await;
        assert_eq!(obs["isError"], false);

        // 1. phone_diagnose combined specialized probes: traffic + webview(dom) + files + screen_history
        let diag = full
            .call_tool(
                "phone_diagnose",
                serde_json::json!({
                    "capture_traffic_secs": 0.2,
                    "max_packets": 10,
                    "pcap_output_path": "diag.pcap",
                    "process_filter": "Safari",
                    "webview_mode": "dom",
                    "bundle_id": "com.apple.mobilesafari",
                    "list_files_domain": "app_data",
                    "list_files_path": "/",
                    "include_screen_history": true
                }),
            )
            .await;
        assert_eq!(diag["isError"], false, "phone_diagnose failed: {diag}");
        let diag_body = parse_tool_json(&diag);
        assert_eq!(diag_body["ok"], true);
        assert_eq!(diag_body["traffic"]["packetsCaptured"], 1);
        assert!(tmp.path().join("diag.pcap").exists());
        assert_eq!(diag_body["webview"]["mode"], "dom");
        assert!(
            diag_body["webview"]["html"]
                .as_str()
                .unwrap()
                .contains("Mock WebView DOM")
        );
        assert_eq!(diag_body["files"]["count"], 3);
        assert!(diag_body["screen_history"]["count"].as_u64().unwrap() >= 1);

        // Verify webview console & network modes on phone_diagnose, and rejection of mutating eval
        for mode in ["list", "console", "network"] {
            let wv = full
                .call_tool(
                    "phone_diagnose",
                    serde_json::json!({ "webview_mode": mode }),
                )
                .await;
            assert_eq!(wv["isError"], false, "webview_mode={mode} failed: {wv}");
        }
        let wv_eval_denied = full
            .call_tool(
                "phone_diagnose",
                serde_json::json!({ "webview_mode": "eval" }),
            )
            .await;
        assert_eq!(wv_eval_denied["isError"], true);
        assert_eq!(parse_tool_json(&wv_eval_denied)["error"], "INVALID_PARAMS");

        // Release `full`'s auto-acquired lease before handing control to the separate `compact` server.
        full.teardown_on_shutdown().await;

        // 2. Compact phone_describe reaches 100% of new read-only capabilities
        for (op, params, check_key) in [
            (
                "files",
                serde_json::json!({ "domain": "app_data", "remote_path": "/" }),
                "entries",
            ),
            ("ls", serde_json::json!({ "path": "/" }), "entries"),
            ("webview", serde_json::json!({ "mode": "list" }), "targets"),
            ("webview", serde_json::json!({ "mode": "dom" }), "html"),
            (
                "webview",
                serde_json::json!({ "mode": "console" }),
                "entries",
            ),
            (
                "webview",
                serde_json::json!({ "mode": "network" }),
                "entries",
            ),
            (
                "traffic",
                serde_json::json!({ "duration_secs": 0.1, "max_packets": 5 }),
                "packetsCaptured",
            ),
            ("history", serde_json::json!({}), "screens"),
            ("appearance", serde_json::json!({}), "appearance"),
            ("location_scenarios", serde_json::json!({}), "scenarios"),
        ] {
            let res = compact
                .call_tool(
                    "phone_describe",
                    serde_json::json!({ "op": op, "params": params }),
                )
                .await;
            assert_eq!(
                res["isError"], false,
                "phone_describe(op={op}) failed: {res}"
            );
            let body = parse_tool_json(&res);
            assert!(
                body.get(check_key).is_some(),
                "phone_describe(op={op}) missing {check_key}: {body}"
            );
        }

        // Compact phone_describe(op="webview", mode="eval") must be refused (read-only)
        let compact_eval_denied = compact
            .call_tool(
                "phone_describe",
                serde_json::json!({ "op": "webview", "params": { "mode": "eval" } }),
            )
            .await;
        assert_eq!(compact_eval_denied["isError"], true);
        assert_eq!(
            parse_tool_json(&compact_eval_denied)["error"],
            "INVALID_PARAMS"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn stage_b1_daemon_ipc_fleet_routing_forwards_udid_and_new_capabilities() {
        let tmp = tempfile::tempdir().unwrap();
        let sock_path = tmp.path().join("fleet-daemon.sock");
        let base_dir = tmp.path().join("daemon-rt");

        let make_client = |dir: PathBuf| {
            let mut policy = agent_iphone_core::ControlPolicy::new(true, false);
            policy.min_action_interval_ms = 0.0;
            Arc::new(
                PhoneClient::new(
                    Arc::new(agent_iphone_core::MockPhoneBackend::default()),
                    policy,
                )
                .with_runtime_dir(dir),
            )
        };
        let default_daemon = make_client(base_dir.join("default"));
        let factory_base = base_dir.clone();
        let daemon_fleet = Arc::new(
            DeviceFleetRouter::new(Arc::clone(&default_daemon), None)
                .with_base_runtime_dir(base_dir)
                .with_factory(Arc::new(move |udid: &str| {
                    let dev_dir = device_runtime_dir_for(&factory_base, udid)?;
                    Ok(make_client(dev_dir))
                })),
        );

        let (shutdown_tx, mut shutdown_rx) = tokio::sync::watch::channel(false);
        let sock_bg = sock_path.clone();
        let disp: Arc<dyn agent_iphone_core::RpcDispatcher> = daemon_fleet.clone();
        let daemon_task = tokio::spawn(async move {
            let _ = agent_iphone_core::ipc::serve_ipc_until(sock_bg, disp, async move {
                let _ = shutdown_rx.changed().await;
            })
            .await;
        });

        for _ in 0..50 {
            if sock_path.exists() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        assert!(sock_path.exists());

        let local_client =
            Arc::new(PhoneClient::mock(true, false).with_runtime_dir(tmp.path().join("mcp-local")));
        let full =
            McpServer::new(Arc::clone(&local_client), None).with_daemon_endpoint(sock_path.clone());
        let compact = McpServer::with_profiles(
            local_client,
            None,
            SchemaProfile::Gemini,
            ToolProfile::Compact,
        )
        .with_daemon_endpoint(sock_path);

        // Set dark mode on DEV1 via daemon IPC; DEV2 stays light!
        let set1 = full
            .call_tool(
                "phone_act",
                serde_json::json!({
                    "action": "set_appearance",
                    "appearance": "dark",
                    "udid": "00008140-DEV1"
                }),
            )
            .await;
        assert_eq!(
            set1["isError"], false,
            "daemon set_appearance failed: {set1}"
        );

        let app1 = compact
            .call_tool(
                "phone_describe",
                serde_json::json!({ "op": "appearance", "udid": "00008140-DEV1" }),
            )
            .await;
        let app2 = compact
            .call_tool(
                "phone_describe",
                serde_json::json!({ "op": "appearance", "udid": "00008140-DEV2" }),
            )
            .await;
        assert_eq!(parse_tool_json(&app1)["appearance"], "dark");
        assert_eq!(parse_tool_json(&app2)["appearance"], "light");

        // Run Maestro YAML flow, list_files, traffic, and webview(dom) over daemon IPC with udid
        let flow = full
            .call_tool(
                "phone_batch",
                serde_json::json!({
                    "flow_yaml": "appId: com.apple.Preferences\n---\n- home\n",
                    "udid": "00008140-DEV2"
                }),
            )
            .await;
        assert_eq!(flow["isError"], false, "daemon phone_flow failed: {flow}");
        assert_eq!(parse_tool_json(&flow)["completed_steps"], 1);

        let pull_ls = full
            .call_tool(
                "phone_pull",
                serde_json::json!({
                    "remote_path": "/",
                    "list_only": true,
                    "udid": "00008140-DEV1"
                }),
            )
            .await;
        assert_eq!(
            pull_ls["isError"], false,
            "daemon phone_pull(list_only) failed: {pull_ls}"
        );
        assert_eq!(parse_tool_json(&pull_ls)["count"], 3);

        let diag = full
            .call_tool(
                "phone_diagnose",
                serde_json::json!({
                    "capture_traffic_secs": 0.1,
                    "webview_mode": "dom",
                    "include_screen_history": true,
                    "udid": "00008140-DEV2"
                }),
            )
            .await;
        assert_eq!(
            diag["isError"], false,
            "daemon phone_diagnose failed: {diag}"
        );
        let diag_body = parse_tool_json(&diag);
        assert_eq!(diag_body["traffic"]["packetsCaptured"], 1);
        assert_eq!(diag_body["webview"]["mode"], "dom");
        assert!(diag_body["screen_history"]["screens"].is_array());

        let _ = shutdown_tx.send(true);
        let _ = daemon_task.await;
    }

    #[test]
    fn r2_fix1_mcp_fleet_factory_preserves_platform_and_global_safety_controls() {
        let tmp = tempfile::tempdir().unwrap();

        // Android parent -> secondary fleet device must use AndroidAdbDriver ("android"), NOT iOS!
        let android_parent = Arc::new(
            PhoneClient::new(
                Arc::new(AndroidAdbDriver::new(Some("emu-primary".into()))),
                agent_iphone_core::ControlPolicy::new(true, false),
            )
            .with_runtime_dir(tmp.path().join("android")),
        );
        let android_srv = McpServer::new(Arc::clone(&android_parent), None);
        let android_secondary = android_srv.fleet().resolve(Some("emu-secondary")).unwrap();
        assert_eq!(android_secondary.backend().platform(), "android");
        assert_eq!(
            android_secondary.base_runtime_dir(),
            android_parent.base_runtime_dir()
        );
        android_parent.kill_switch().trip("global mcp panic");
        assert!(android_secondary.kill_switch().is_tripped());

        // Simulator parent -> secondary fleet device must use IosSimulatorDriver ("ios_simulator")!
        let sim_parent = Arc::new(
            PhoneClient::new(
                Arc::new(IosSimulatorDriver::new("SIM-PRIMARY")),
                agent_iphone_core::ControlPolicy::new(true, false),
            )
            .with_runtime_dir(tmp.path().join("sim")),
        );
        let sim_srv = McpServer::new(Arc::clone(&sim_parent), None);
        let sim_secondary = sim_srv.fleet().resolve(Some("SIM-SECONDARY")).unwrap();
        assert_eq!(sim_secondary.backend().platform(), "ios_simulator");
    }

    #[test]
    fn stage_b1_wave2_all_four_schema_profiles_validate_full_and_compact_with_new_fields() {
        for tool_profile in [
            ToolProfile::Full,
            ToolProfile::Compact,
            ToolProfile::Code,
            ToolProfile::Repl,
        ] {
            for schema_profile in [
                SchemaProfile::StrictMcp,
                SchemaProfile::Gemini,
                SchemaProfile::OpenAi,
                SchemaProfile::OpenApi,
            ] {
                let catalog =
                    build_tool_definitions_for_profiles(true, schema_profile, tool_profile);
                let expected_len = match tool_profile {
                    ToolProfile::Full => 30,
                    ToolProfile::Compact => 5,
                    ToolProfile::Code => 2,
                    ToolProfile::Repl => 1,
                };
                assert_eq!(catalog.len(), expected_len);
                let violations = validate_catalog(&catalog, schema_profile);
                assert!(
                    violations.is_empty(),
                    "profile {schema_profile:?} / {tool_profile:?} reported violations: {violations:?}"
                );
            }
        }

        let full = build_tool_definitions(true);
        let batch_props = full
            .iter()
            .find(|t| t.name == "phone_batch")
            .unwrap()
            .input_schema["properties"]
            .as_object()
            .unwrap();
        for field in [
            "pilot_goal",
            "pilot_provider",
            "pilot_base_url",
            "pilot_model",
            "pilot_api_key_handle",
            "max_duration_secs",
        ] {
            assert!(
                batch_props.contains_key(field),
                "phone_batch missing {field}"
            );
        }

        let diag_props = full
            .iter()
            .find(|t| t.name == "phone_diagnose")
            .unwrap()
            .input_schema["properties"]
            .as_object()
            .unwrap();
        for field in [
            "include_live_activities",
            "mitm_action",
            "mitm_listen",
            "mitm_export_dir",
            "mitm_clear",
        ] {
            assert!(
                diag_props.contains_key(field),
                "phone_diagnose missing {field}"
            );
        }

        assert!(WorkflowGroup::Input.description().contains("VLM"));
        assert!(WorkflowGroup::Diagnostics.description().contains("MITM"));
        assert!(
            WorkflowGroup::Diagnostics
                .description()
                .contains("Live Activities")
        );
    }

    #[tokio::test]
    async fn stage_b1_wave2_resources_subscribe_and_darwin_push_notifications_over_duplex_io() {
        use agent_iphone_protocol::{DarwinNotificationName, DarwinPushEvent};

        let tmp = tempfile::tempdir().unwrap();
        let mock = Arc::new(MockPhoneBackend::default());
        let client = Arc::new(
            PhoneClient::new(
                Arc::clone(&mock) as Arc<dyn PhoneBackend>,
                agent_iphone_core::ControlPolicy::new(true, false),
            )
            .with_runtime_dir(tmp.path().to_path_buf()),
        );
        let server = Arc::new(McpServer::new(client, None));

        // 1. Single-shot handle_json_line (HTTP / WAN relay) honestly reports subscribe == false
        //    and refuses resources/subscribe until a streaming stdio/duplex transport is active.
        let init_single_shot = server
            .handle_json_line(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#)
            .await
            .unwrap();
        assert_eq!(
            init_single_shot["result"]["capabilities"]["resources"]["subscribe"],
            false
        );
        let non_stream_sub = server
            .handle_json_line(
                r#"{"jsonrpc":"2.0","id":101,"method":"resources/subscribe","params":{"uri":"iphone://events/darwin"}}"#,
            )
            .await
            .unwrap();
        assert_eq!(non_stream_sub["error"]["code"], -32601);

        // 2. resources/list exposes both live-mirror and darwin events
        let list = server
            .handle_json_line(r#"{"jsonrpc":"2.0","id":2,"method":"resources/list","params":{}}"#)
            .await
            .unwrap();
        let resources = list["result"]["resources"].as_array().unwrap();
        let uris: Vec<&str> = resources
            .iter()
            .filter_map(|r| r.get("uri").and_then(Value::as_str))
            .collect();
        assert!(uris.contains(&LIVE_MIRROR_RESOURCE_URI));
        assert!(uris.contains(&DARWIN_EVENTS_RESOURCE_URI));

        // 3. resources/read serves iphone://events/darwin JSON content
        let read_darwin = server
            .handle_json_line(
                r#"{"jsonrpc":"2.0","id":3,"method":"resources/read","params":{"uri":"iphone://events/darwin"}}"#,
            )
            .await
            .unwrap();
        let darwin_content = &read_darwin["result"]["contents"][0];
        assert_eq!(darwin_content["uri"], DARWIN_EVENTS_RESOURCE_URI);
        assert_eq!(darwin_content["mimeType"], "application/json");
        let parsed_darwin: Value =
            serde_json::from_str(darwin_content["text"].as_str().unwrap()).unwrap();
        assert!(parsed_darwin.get("status").is_some());
        assert!(parsed_darwin["active_fleet_udids"].is_array());
        assert!(parsed_darwin["timestamp_ms"].as_u64().unwrap() > 0);

        // 4. Unknown URI rejected with -32602
        let bad_sub = server
            .handle_json_line(
                r#"{"jsonrpc":"2.0","id":4,"method":"resources/subscribe","params":{"uri":"iphone://unknown"}}"#,
            )
            .await
            .unwrap();
        assert_eq!(bad_sub["error"]["code"], -32602);

        // 5. Run over in-memory duplex stream, subscribe to both URIs, emit mock push, verify notifications
        let (mut stdin_tx, stdin_rx) = tokio::io::duplex(16 * 1024);
        let (stdout_tx, stdout_rx) = tokio::io::duplex(16 * 1024);
        let srv_handle = tokio::spawn({
            let srv = Arc::clone(&server);
            async move { srv.run_io(stdin_rx, stdout_tx).await }
        });
        let mut out_lines = BufReader::new(stdout_rx);

        // Over streaming run_io transport, initialize honestly advertises subscribe == true.
        stdin_tx
            .write_all(b"{\"jsonrpc\":\"2.0\",\"id\":9,\"method\":\"initialize\",\"params\":{}}\n")
            .await
            .unwrap();
        stdin_tx.flush().await.unwrap();
        let mut init_line = String::new();
        tokio::time::timeout(Duration::from_secs(2), out_lines.read_line(&mut init_line))
            .await
            .expect("streaming initialize response must arrive")
            .unwrap();
        let init_resp: Value = serde_json::from_str(&init_line).unwrap();
        assert_eq!(init_resp["id"], 9);
        assert_eq!(
            init_resp["result"]["capabilities"]["resources"]["subscribe"],
            true
        );

        for (id, uri) in [
            (10, LIVE_MIRROR_RESOURCE_URI),
            (11, DARWIN_EVENTS_RESOURCE_URI),
        ] {
            let sub = serde_json::json!({
                "jsonrpc": "2.0",
                "id": id,
                "method": "resources/subscribe",
                "params": { "uri": uri }
            });
            stdin_tx
                .write_all(format!("{sub}\n").as_bytes())
                .await
                .unwrap();
            stdin_tx.flush().await.unwrap();

            let mut line = String::new();
            tokio::time::timeout(Duration::from_secs(2), out_lines.read_line(&mut line))
                .await
                .expect("subscribe response must arrive")
                .unwrap();
            let resp: Value = serde_json::from_str(&line).unwrap();
            assert_eq!(resp["id"], id);
            assert_eq!(resp["result"], serde_json::json!({}));
        }

        // Emit synthetic DarwinPushEvent
        mock.emit_mock_push(DarwinPushEvent {
            notification: DarwinNotificationName::SpringBoardLockState,
            state_value: Some(0),
            aod_state: None,
            seq: 42,
        });

        let mut received_uris = Vec::new();
        for _ in 0..2 {
            let mut line = String::new();
            tokio::time::timeout(Duration::from_secs(2), out_lines.read_line(&mut line))
                .await
                .expect("notifications/resources/updated must arrive")
                .unwrap();
            let notif: Value = serde_json::from_str(&line).unwrap();
            assert_eq!(notif["method"], "notifications/resources/updated");
            assert_eq!(
                notif["params"]["meta"]["notification"],
                "spring_board_lock_state"
            );
            assert_eq!(notif["params"]["meta"]["seq"], 42);
            assert_eq!(notif["params"]["meta"]["stateValue"], 0);
            received_uris.push(notif["params"]["uri"].as_str().unwrap().to_string());
        }
        assert!(received_uris.contains(&LIVE_MIRROR_RESOURCE_URI.to_string()));
        assert!(received_uris.contains(&DARWIN_EVENTS_RESOURCE_URI.to_string()));

        // Unsubscribe live-mirror; next event should only fire for darwin events URI
        let unsub = serde_json::json!({
            "jsonrpc": "2.0",
            "id": 12,
            "method": "resources/unsubscribe",
            "params": { "uri": LIVE_MIRROR_RESOURCE_URI }
        });
        stdin_tx
            .write_all(format!("{unsub}\n").as_bytes())
            .await
            .unwrap();
        stdin_tx.flush().await.unwrap();
        let mut unsub_line = String::new();
        tokio::time::timeout(Duration::from_secs(2), out_lines.read_line(&mut unsub_line))
            .await
            .unwrap()
            .unwrap();
        let unsub_resp: Value = serde_json::from_str(&unsub_line).unwrap();
        assert_eq!(unsub_resp["id"], 12);
        assert_eq!(unsub_resp["result"], serde_json::json!({}));

        mock.emit_mock_push(DarwinPushEvent {
            notification: DarwinNotificationName::FrontmostAppChanged,
            state_value: None,
            aod_state: None,
            seq: 43,
        });
        let mut second_notif_line = String::new();
        tokio::time::timeout(
            Duration::from_secs(2),
            out_lines.read_line(&mut second_notif_line),
        )
        .await
        .expect("second push notification must arrive")
        .unwrap();
        let second_notif: Value = serde_json::from_str(&second_notif_line).unwrap();
        assert_eq!(second_notif["method"], "notifications/resources/updated");
        assert_eq!(second_notif["params"]["uri"], DARWIN_EVENTS_RESOURCE_URI);
        assert_eq!(second_notif["params"]["meta"]["seq"], 43);

        // Close stdin and ensure run_io aborts background push task and exits cleanly
        drop(stdin_tx);
        tokio::time::timeout(Duration::from_secs(2), srv_handle)
            .await
            .expect("run_io must exit cleanly after EOF")
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    async fn stage_b1_wave2_live_activities_in_compact_describe_and_phone_diagnose() {
        let tmp = tempfile::tempdir().unwrap();
        let mock = Arc::new(MockPhoneBackend::default());
        {
            let mut scr = mock.ax_screen.lock().await;
            scr.elements.push(agent_iphone_protocol::AxElement {
                id: "di-live-1".into(),
                role: "group".into(),
                label: Some("Uber arriving in 3 min".into()),
                value: None,
                identifier: Some("SBSystemApertureContainerView".into()),
                hint: None,
                frame: Some(agent_iphone_protocol::AxRect {
                    x: 100.0,
                    y: 12.0,
                    w: 193.0,
                    h: 36.0,
                }),
                traits: vec![],
                enabled: true,
                selected: false,
                focused: false,
                parent: None,
                depth: 1,
                pid: 55,
                app_pid: None,
                on_screen: true,
                raw: None,
                key: None,
            });
            scr.element_count = scr.elements.len();
        }

        let client = Arc::new(
            PhoneClient::new(
                Arc::clone(&mock) as Arc<dyn PhoneBackend>,
                agent_iphone_core::ControlPolicy::new(false, false),
            )
            .with_runtime_dir(tmp.path().to_path_buf()),
        );
        let full = McpServer::new(Arc::clone(&client), None);
        let compact =
            McpServer::with_profiles(client, None, SchemaProfile::Gemini, ToolProfile::Compact);

        let desc = compact
            .call_tool(
                "phone_describe",
                serde_json::json!({ "op": "live_activities" }),
            )
            .await;
        assert_eq!(
            desc["isError"], false,
            "describe live_activities failed: {desc}"
        );
        let desc_body = parse_tool_json(&desc);
        assert_eq!(desc_body["ok"], true);
        assert!(desc_body["count"].as_u64().unwrap() >= 1);
        assert!(
            desc_body["activities"]
                .to_string()
                .contains("Uber arriving in 3 min")
        );

        let diag = full
            .call_tool(
                "phone_diagnose",
                serde_json::json!({ "include_live_activities": true }),
            )
            .await;
        assert_eq!(
            diag["isError"], false,
            "diagnose live_activities failed: {diag}"
        );
        let diag_body = parse_tool_json(&diag);
        assert_eq!(diag_body["live_activities"]["ok"], true);
        assert!(diag_body["live_activities"]["count"].as_u64().unwrap() >= 1);
        assert!(
            diag_body["live_activities"]["activities"]
                .to_string()
                .contains("Uber arriving in 3 min")
        );

        // Read-only phone_describe(op="mitm") allows status, refuses mutating start/stop
        let mitm_ro = compact
            .call_tool("phone_describe", serde_json::json!({ "op": "mitm" }))
            .await;
        assert_eq!(
            mitm_ro["isError"], false,
            "describe mitm status failed: {mitm_ro}"
        );
        assert_eq!(parse_tool_json(&mitm_ro)["running"], false);

        for forbidden_act in ["start", "stop"] {
            let denied = compact
                .call_tool(
                    "phone_describe",
                    serde_json::json!({ "op": "mitm", "params": { "action": forbidden_act } }),
                )
                .await;
            assert_eq!(denied["isError"], true);
            assert_eq!(parse_tool_json(&denied)["error"], "INVALID_PARAMS");
        }
    }

    #[tokio::test]
    async fn stage_b1_wave2_mitm_proxy_ddi_zero_config_and_pilot_policy_and_lifecycle() {
        let tmp = tempfile::tempdir().unwrap();

        // 1. Read-only server MUST enforce CONTROL_DISABLED on mitm_action="start",
        //    phone_doctor(install_ddi=true) with ddi_dir: None, and pilot!
        let ro_client =
            Arc::new(PhoneClient::mock(false, false).with_runtime_dir(tmp.path().join("ro")));
        let ro_full = McpServer::new(Arc::clone(&ro_client), None);
        let ro_compact =
            McpServer::with_profiles(ro_client, None, SchemaProfile::Gemini, ToolProfile::Compact);

        let ro_mitm = ro_full
            .call_tool(
                "phone_diagnose",
                serde_json::json!({
                    "mitm_action": "start",
                    "mitm_listen": "127.0.0.1:0"
                }),
            )
            .await;
        assert_eq!(ro_mitm["isError"], true);
        assert_eq!(parse_tool_json(&ro_mitm)["error"], "CONTROL_DISABLED");

        let ro_ddi = ro_full
            .call_tool("phone_doctor", serde_json::json!({ "install_ddi": true }))
            .await;
        assert_eq!(ro_ddi["isError"], true);
        assert_eq!(parse_tool_json(&ro_ddi)["error"], "CONTROL_DISABLED");

        let ro_ctrl_mitm = ro_compact
            .call_tool(
                "phone_control",
                serde_json::json!({ "op": "mitm", "params": { "action": "start" } }),
            )
            .await;
        assert_eq!(ro_ctrl_mitm["isError"], true);
        assert_eq!(parse_tool_json(&ro_ctrl_mitm)["error"], "CONTROL_DISABLED");

        let ro_pilot = ro_compact
            .call_tool(
                "phone_control",
                serde_json::json!({ "op": "pilot", "params": { "pilot_goal": "open Settings" } }),
            )
            .await;
        assert_eq!(ro_pilot["isError"], true);
        assert_eq!(parse_tool_json(&ro_pilot)["error"], "CONTROL_DISABLED");

        // 2. Control-enabled server runs mitm_action="start" -> "status" -> "stop" end-to-end
        let mut policy = agent_iphone_core::ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        let rw_client = Arc::new(
            PhoneClient::new(Arc::new(MockPhoneBackend::default()), policy)
                .with_runtime_dir(tmp.path().join("rw")),
        );
        let rw_full = McpServer::new(Arc::clone(&rw_client), None);
        let rw_compact = McpServer::with_profiles(
            Arc::clone(&rw_client),
            None,
            SchemaProfile::Gemini,
            ToolProfile::Compact,
        );

        let started = rw_full
            .call_tool(
                "phone_diagnose",
                serde_json::json!({
                    "mitm_action": "start",
                    "mitm_listen": "127.0.0.1:0",
                    "mitm_export_dir": "mitm-export"
                }),
            )
            .await;
        assert_eq!(started["isError"], false, "mitm start failed: {started}");
        let start_body = parse_tool_json(&started);
        assert_eq!(start_body["mitm_proxy"]["running"], true);
        assert!(start_body["mitm_proxy"]["listen_addr"].as_str().is_some());

        let status = rw_full
            .call_tool(
                "phone_diagnose",
                serde_json::json!({ "mitm_action": "status" }),
            )
            .await;
        assert_eq!(status["isError"], false, "mitm status failed: {status}");
        assert_eq!(parse_tool_json(&status)["mitm_proxy"]["running"], true);

        let stopped = rw_full
            .call_tool(
                "phone_diagnose",
                serde_json::json!({ "mitm_action": "stop" }),
            )
            .await;
        assert_eq!(stopped["isError"], false, "mitm stop failed: {stopped}");
        assert_eq!(parse_tool_json(&stopped)["mitm_proxy"]["running"], false);

        // Compact phone_control(op="mitm") lifecycle
        rw_full.teardown_on_shutdown().await;
        let c_start = rw_compact
            .call_tool(
                "phone_control",
                serde_json::json!({
                    "op": "mitm",
                    "params": { "action": "start", "listen_addr": "127.0.0.1:0" }
                }),
            )
            .await;
        assert_eq!(
            c_start["isError"], false,
            "compact mitm start failed: {c_start}"
        );
        assert_eq!(parse_tool_json(&c_start)["running"], true);

        let c_stop = rw_compact
            .call_tool(
                "phone_control",
                serde_json::json!({ "op": "mitm", "params": { "action": "stop" } }),
            )
            .await;
        assert_eq!(
            c_stop["isError"], false,
            "compact mitm stop failed: {c_stop}"
        );
        assert_eq!(parse_tool_json(&c_stop)["running"], false);
        rw_compact.teardown_on_shutdown().await;

        // 3. VLM Pilot end-to-end against a local loopback mock OpenAI endpoint (both phone_batch & phone_control)
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let vlm_srv = tokio::spawn(async move {
            let mut handled = 0usize;
            while handled < 2 {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let req = drain_test_http_request(&mut stream).await;
                if !req.starts_with("POST ") {
                    continue;
                }
                handled += 1;
                let body = br#"{"choices":[{"message":{"content":"{\"thought\":\"goal already satisfied\",\"status\":\"done\",\"result\":\"complete\"}"}}]}"#;
                write_test_http_response(&mut stream, Some("application/json"), body).await;
            }
        });

        let base_url = format!("http://{addr}/v1");
        let batch_pilot = rw_full
            .call_tool(
                "phone_batch",
                serde_json::json!({
                    "pilot_goal": "verify home screen",
                    "pilot_provider": "openai",
                    "pilot_base_url": base_url,
                    "pilot_model": "gpt-4o",
                    "max_steps": 2,
                    "max_duration_secs": 15.0
                }),
            )
            .await;
        assert_eq!(
            batch_pilot["isError"], false,
            "batch pilot failed: {batch_pilot}"
        );
        let bp_body = parse_tool_json(&batch_pilot);
        assert_eq!(bp_body["ok"], true);
        assert_eq!(bp_body["outcome"]["kind"], "completed");

        rw_full.teardown_on_shutdown().await;
        let compact_pilot = rw_compact
            .call_tool(
                "phone_control",
                serde_json::json!({
                    "op": "pilot",
                    "params": {
                        "text": "verify home screen compact",
                        "pilot_provider": "openai",
                        "pilot_base_url": base_url,
                        "pilot_model": "gpt-4o",
                        "max_steps": 2
                    }
                }),
            )
            .await;
        assert_eq!(
            compact_pilot["isError"], false,
            "compact pilot failed: {compact_pilot}"
        );
        assert_eq!(parse_tool_json(&compact_pilot)["ok"], true);

        let _ = vlm_srv.await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn stage_b1_wave2_daemon_ipc_forwards_ddi_live_activities_mitm_and_pilot() {
        let tmp = tempfile::tempdir().unwrap();
        let sock_path = tmp.path().join("wave2-daemon.sock");
        let daemon_dir = tmp.path().join("daemon-rt");

        let mock = Arc::new(MockPhoneBackend::default());
        {
            let mut scr = mock.ax_screen.lock().await;
            scr.elements.push(agent_iphone_protocol::AxElement {
                id: "di-ipc-1".into(),
                role: "group".into(),
                label: Some("Timer 01:23".into()),
                value: None,
                identifier: Some("SBSystemApertureContainerView".into()),
                hint: None,
                frame: Some(agent_iphone_protocol::AxRect {
                    x: 100.0,
                    y: 12.0,
                    w: 193.0,
                    h: 36.0,
                }),
                traits: vec![],
                enabled: true,
                selected: false,
                focused: false,
                parent: None,
                depth: 1,
                pid: 55,
                app_pid: None,
                on_screen: true,
                raw: None,
                key: None,
            });
            scr.element_count = scr.elements.len();
        }
        let mut policy = agent_iphone_core::ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        let daemon_client = Arc::new(
            PhoneClient::new(Arc::clone(&mock) as Arc<dyn PhoneBackend>, policy)
                .with_runtime_dir(daemon_dir.clone()),
        );
        let (shutdown_tx, mut shutdown_rx) = tokio::sync::watch::channel(false);
        let sock_bg = sock_path.clone();
        let disp: Arc<dyn agent_iphone_core::RpcDispatcher> = daemon_client.clone();
        let daemon_task = tokio::spawn(async move {
            let _ = agent_iphone_core::ipc::serve_ipc_until(sock_bg, disp, async move {
                let _ = shutdown_rx.changed().await;
            })
            .await;
        });
        for _ in 0..50 {
            if sock_path.exists() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(sock_path.exists());

        let local_client =
            Arc::new(PhoneClient::mock(true, false).with_runtime_dir(tmp.path().join("mcp-local")));
        let server = McpServer::new(local_client, None).with_daemon_endpoint(sock_path.clone());

        // 1. phone_doctor(install_ddi=true) forwards via daemon phone_ddi and merges ddi_install + ddi_status
        let ddi_dir = tmp.path().join("ddi-ipc");
        std::fs::create_dir_all(&ddi_dir).unwrap();
        let doc = server
            .call_tool(
                "phone_doctor",
                serde_json::json!({
                    "install_ddi": true,
                    "ddi_dir": ddi_dir.display().to_string()
                }),
            )
            .await;
        assert_eq!(
            doc["isError"], false,
            "daemon doctor install_ddi failed: {doc}"
        );
        let doc_body = parse_tool_json(&doc);
        assert_eq!(doc_body["ddi_install"]["installed"], true);
        assert_eq!(doc_body["ddi_status"]["mounted"], true);

        // 2. phone_diagnose(include_live_activities=true, mitm_action="start") forwards via daemon IPC
        let diag = server
            .call_tool(
                "phone_diagnose",
                serde_json::json!({
                    "include_live_activities": true,
                    "mitm_action": "start",
                    "mitm_listen": "127.0.0.1:0"
                }),
            )
            .await;
        assert_eq!(diag["isError"], false, "daemon diagnose failed: {diag}");
        let diag_body = parse_tool_json(&diag);
        assert!(
            diag_body["live_activities"]["activities"]
                .to_string()
                .contains("Timer 01:23")
        );
        assert_eq!(diag_body["mitm_proxy"]["running"], true);

        let stop = server
            .call_tool(
                "phone_diagnose",
                serde_json::json!({ "mitm_action": "stop" }),
            )
            .await;
        assert_eq!(stop["isError"], false);
        assert_eq!(parse_tool_json(&stop)["mitm_proxy"]["running"], false);

        // 3. phone_batch(pilot_goal=...) & compact phone_control(op="pilot") forward via daemon phone_pilot
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let vlm_addr = listener.local_addr().unwrap();
        let vlm_srv = tokio::spawn(async move {
            let mut handled = 0usize;
            while handled < 2 {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let req = drain_test_http_request(&mut stream).await;
                if !req.starts_with("POST ") {
                    continue;
                }
                handled += 1;
                let body = br#"{"choices":[{"message":{"content":"{\"thought\":\"daemon pilot done\",\"status\":\"done\",\"result\":\"ipc-ok\"}"}}]}"#;
                write_test_http_response(&mut stream, Some("application/json"), body).await;
            }
        });
        let base_url = format!("http://{vlm_addr}/v1");

        let pilot_full = server
            .call_tool(
                "phone_batch",
                serde_json::json!({
                    "pilot_goal": "verify daemon pilot",
                    "pilot_provider": "openai",
                    "pilot_base_url": base_url,
                    "pilot_model": "gpt-4o",
                    "max_steps": 2
                }),
            )
            .await;
        assert_eq!(
            pilot_full["isError"], false,
            "daemon phone_pilot failed: {pilot_full}"
        );
        assert_eq!(parse_tool_json(&pilot_full)["ok"], true);

        server.teardown_on_shutdown().await;
        let compact = McpServer::with_profiles(
            Arc::new(
                PhoneClient::mock(true, false).with_runtime_dir(tmp.path().join("mcp-compact")),
            ),
            None,
            SchemaProfile::Gemini,
            ToolProfile::Compact,
        )
        .with_daemon_endpoint(sock_path);
        let pilot_compact = compact
            .call_tool(
                "phone_control",
                serde_json::json!({
                    "op": "pilot",
                    "params": {
                        "pilot_goal": "verify compact daemon pilot",
                        "pilot_provider": "openai",
                        "pilot_base_url": base_url,
                        "pilot_model": "gpt-4o",
                        "max_steps": 2
                    }
                }),
            )
            .await;
        assert_eq!(
            pilot_compact["isError"], false,
            "compact daemon phone_pilot failed: {pilot_compact}"
        );
        assert_eq!(parse_tool_json(&pilot_compact)["ok"], true);

        let _ = vlm_srv.await;
        let _ = shutdown_tx.send(true);
        let _ = daemon_task.await;
    }

    #[tokio::test]
    async fn r6_mcp_require_passkey_propagates_monotonically_to_permissive_daemon() {
        let tmp = tempfile::tempdir().unwrap();
        let rt_dir = tmp.path().join("shared-rt");
        let sock_path = rt_dir.join("daemon.sock");

        // Permissive daemon: `always_require_passkey == false`, `require_human_approval == false`.
        let daemon_client =
            Arc::new(PhoneClient::mock(true, false).with_runtime_dir(rt_dir.clone()));
        let (shutdown_tx, mut shutdown_rx) = tokio::sync::watch::channel(false);
        let disp: Arc<dyn agent_iphone_core::RpcDispatcher> = daemon_client.clone();
        let sp_clone = sock_path.clone();
        let daemon_task = tokio::spawn(async move {
            let _ = agent_iphone_core::ipc::serve_ipc_until(sp_clone, disp, async move {
                let _ = shutdown_rx.changed().await;
            })
            .await;
        });
        for _ in 0..50 {
            if sock_path.exists() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }

        // Strict MCP client launched with `--require-human-approval --require-passkey` forwarding
        // to the permissive shared daemon MUST create a passkey-required approval card!
        let strict_client = PhoneClient::mock(true, false)
            .with_runtime_dir(rt_dir.clone())
            .with_require_human_approval(true)
            .with_always_require_passkey(true);
        let mcp = McpServer::new(Arc::new(strict_client), None).with_daemon_endpoint(sock_path);

        let res = mcp
            .call_tool(
                "phone_act",
                serde_json::json!({
                    "action": "tap",
                    "x": 0.5,
                    "y": 0.5,
                    "coord_space": "normalized",
                    "label": "송금",
                    "confirm_risky": true
                }),
            )
            .await;
        assert_eq!(res["isError"], true, "expected APPROVAL_REQUIRED: {res}");
        let body = parse_tool_json(&res);
        assert_eq!(body["error"], "APPROVAL_REQUIRED", "body={body}");
        let card_id = body["details"]["approval_card_id"]
            .as_str()
            .expect("expected approval_card_id");
        let card = daemon_client
            .approval_broker()
            .get_card(card_id)
            .expect("card must exist in daemon broker");
        assert!(
            card.requires_passkey,
            "daemon approval card MUST inherit --require-passkey monotonically from MCP client"
        );
        assert!(card.passkey_challenge_id.is_some());

        let _ = shutdown_tx.send(true);
        let _ = daemon_task.await;
    }

    #[tokio::test]
    async fn r7_mcp_mitm_clear_requires_control_and_passkey_propagates_to_flow_explore() {
        let dir = tempfile::tempdir().unwrap();
        let rt_dir = dir.path().join("rt");
        let sock_path = dir.path().join("daemon.sock");

        let daemon_client = Arc::new(
            PhoneClient::mock(true, false)
                .with_runtime_dir(rt_dir.clone())
                .with_always_require_passkey(false),
        );
        let (shutdown_tx, mut shutdown_rx) = tokio::sync::watch::channel(false);
        let daemon_task = {
            let client = Arc::clone(&daemon_client);
            let sock = sock_path.clone();
            tokio::spawn(async move {
                let _ = agent_iphone_core::serve_ipc_until(sock, client, async move {
                    let _ = shutdown_rx.changed().await;
                })
                .await;
            })
        };
        for _ in 0..50 {
            if sock_path.exists() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }

        // 1. Read-only MCP client (`allow_control = false`) MUST block `mitm_clear: true` and
        //    `mitm_action: "stop"` locally BEFORE forwarding to a control-enabled daemon!
        let ro_client = PhoneClient::mock(false, false).with_runtime_dir(rt_dir.clone());
        let ro_mcp =
            McpServer::new(Arc::new(ro_client), None).with_daemon_endpoint(sock_path.clone());
        let diag_clear = ro_mcp
            .call_tool(
                "phone_diagnose",
                serde_json::json!({ "mitm_action": "status", "mitm_clear": true }),
            )
            .await;
        assert_eq!(diag_clear["isError"], true);
        assert_eq!(parse_tool_json(&diag_clear)["error"], "CONTROL_DISABLED");

        let diag_stop = ro_mcp
            .call_tool(
                "phone_diagnose",
                serde_json::json!({ "mitm_action": "stop" }),
            )
            .await;
        assert_eq!(diag_stop["isError"], true);
        assert_eq!(parse_tool_json(&diag_stop)["error"], "CONTROL_DISABLED");

        // 2. Strict MCP client (`--require-passkey`) MUST propagate `require_passkey: true` to
        //    `phone_flow` (via `phone_batch(flow_yaml=...)`) as well, not just `phone_act`.
        let strict_client = PhoneClient::mock(true, false)
            .with_runtime_dir(rt_dir.clone())
            .with_always_require_passkey(true);
        let strict_mcp =
            McpServer::new(Arc::new(strict_client), None).with_daemon_endpoint(sock_path);
        let flow_yaml = "- tapOn: \"송금\"\n";
        let flow_res = strict_mcp
            .call_tool("phone_batch", serde_json::json!({ "flow_yaml": flow_yaml }))
            .await;
        assert_eq!(
            flow_res["isError"], true,
            "expected APPROVAL_REQUIRED via phone_flow: {flow_res}"
        );
        let body = parse_tool_json(&flow_res);
        assert_eq!(body["ok"], false, "body={body}");
        assert_eq!(
            body["step_results"][0]["error_code"], "APPROVAL_REQUIRED",
            "body={body}"
        );
        let pending = daemon_client
            .approval_broker()
            .list_pending_checked()
            .expect("list pending cards");
        let card = pending
            .iter()
            .find(|c| c.summary.contains("송금") || c.binding.tool == "tap")
            .expect("phone_flow must create a pending approval card in daemon broker");
        assert!(
            card.requires_passkey,
            "phone_flow daemon approval card MUST inherit --require-passkey monotonically"
        );
        assert!(card.passkey_challenge_id.is_some());

        let _ = shutdown_tx.send(true);
        let _ = daemon_task.await;
    }

    #[tokio::test]
    async fn r8_mcp_phone_script_preserves_require_passkey_across_quickjs_thread() {
        let dir = tempfile::tempdir().unwrap();
        let rt_dir = dir.path().join("rt");
        let sock_path = dir.path().join("daemon.sock");

        // Permissive daemon (`always_require_passkey = false`) + strict MCP (`--require-passkey`).
        let daemon_client = Arc::new(
            PhoneClient::mock(true, false)
                .with_runtime_dir(rt_dir.clone())
                .with_always_require_passkey(false),
        );
        let (shutdown_tx, mut shutdown_rx) = tokio::sync::watch::channel(false);
        let daemon_task = {
            let client = Arc::clone(&daemon_client);
            let sock = sock_path.clone();
            tokio::spawn(async move {
                let _ = agent_iphone_core::serve_ipc_until(sock, client, async move {
                    let _ = shutdown_rx.changed().await;
                })
                .await;
            })
        };
        for _ in 0..50 {
            if sock_path.exists() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }

        let strict_client = PhoneClient::mock(true, false)
            .with_runtime_dir(rt_dir.clone())
            .with_always_require_passkey(true);
        let strict_mcp =
            McpServer::new(Arc::new(strict_client), None).with_daemon_endpoint(sock_path);

        // Execute a QuickJS script that triggers a risky tap requiring human approval.
        // Because QuickJS runs on a dedicated OS thread, `FORCE_REQUIRE_PASSKEY` must be bridged
        // across the thread boundary so the created approval card enforces `requires_passkey = true`.
        let script_res = strict_mcp
            .call_tool(
                "phone_script",
                serde_json::json!({
                    "code": "phone.act({ action: 'tap', x: 0.5, y: 0.5, coord_space: 'normalized', label: '송금' });"
                }),
            )
            .await;
        assert_eq!(
            script_res["isError"], true,
            "expected APPROVAL_REQUIRED via phone_script: {script_res}"
        );
        let pending = daemon_client
            .approval_broker()
            .list_pending_checked()
            .expect("list pending cards");
        let card = pending
            .iter()
            .find(|c| c.summary.contains("송금") || c.binding.tool == "tap")
            .unwrap_or_else(|| {
                panic!(
                    "phone_script must create a pending approval card in daemon broker; script_res={script_res}, pending={pending:?}"
                )
            });
        assert!(
            card.requires_passkey,
            "phone_script card created on QuickJS OS thread MUST preserve --require-passkey"
        );
        assert!(card.passkey_challenge_id.is_some());

        let _ = shutdown_tx.send(true);
        let _ = daemon_task.await;
    }

    #[tokio::test]
    async fn v6_mcp_dnd_schema_honesty_and_batch_with_options_wiring() {
        let defs = build_tool_definitions(true);
        let dnd_def = defs
            .iter()
            .find(|t| t.name == "phone_dnd")
            .expect("phone_dnd tool definition");
        assert!(
            dnd_def.description.contains("DND_DEVICE_UNSUPPORTED"),
            "phone_dnd description must document honest DND_DEVICE_UNSUPPORTED error: {}",
            dnd_def.description
        );
        let dnd_action_desc = dnd_def.input_schema["properties"]["action"]["description"]
            .as_str()
            .unwrap_or_default();
        assert!(
            dnd_action_desc.contains("DND_DEVICE_UNSUPPORTED")
                && dnd_action_desc.contains("supported: false"),
            "DndParams.action schema doc must honestly document status vs unsupported mutation: {dnd_action_desc}"
        );

        let batch_def = defs
            .iter()
            .find(|t| t.name == "phone_batch")
            .expect("phone_batch tool definition");
        let obs_after_desc = batch_def.input_schema["properties"]["observe_after"]["description"]
            .as_str()
            .unwrap_or_default();
        assert!(
            obs_after_desc.contains("observe_after_error"),
            "BatchParams.observe_after schema doc must document observe_after_error preservation: {obs_after_desc}"
        );

        // Verify `phone_batch` routes through `batch_with_options` (preserving `list_elements_at_end`).
        let dir = tempfile::tempdir().unwrap();
        let mut policy = agent_iphone_core::ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        let client = Arc::new(
            PhoneClient::new(Arc::new(MockPhoneBackend::default()), policy)
                .with_runtime_dir(dir.path().to_path_buf()),
        );
        let server = McpServer::new(client, None);
        let res = server
            .call_tool(
                "phone_batch",
                serde_json::json!({
                    "steps": [{ "action": "home" }],
                    "list_elements_at_end": true
                }),
            )
            .await;
        assert_eq!(res["isError"], false, "expected batch ok: {res}");
        let body: Value =
            serde_json::from_str(res["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(body["ok"], true);
        assert!(
            body.get("elements_at_end").is_some(),
            "phone_batch must wire list_elements_at_end through batch_with_options: {body}"
        );

        // Verify `phone_dnd` honest status vs `DND_DEVICE_UNSUPPORTED` mutation (`C3.6`).
        let dnd_status_res = server
            .call_tool("phone_dnd", serde_json::json!({ "action": "status" }))
            .await;
        assert_eq!(
            dnd_status_res["isError"], false,
            "status should succeed: {dnd_status_res}"
        );
        let dnd_status: Value =
            serde_json::from_str(dnd_status_res["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(dnd_status["ok"], true);
        assert_eq!(dnd_status["supported"], false);
        assert_eq!(dnd_status["applied_to_device"], false);

        let dnd_mut_res = server
            .call_tool(
                "phone_dnd",
                serde_json::json!({ "action": "on", "focus": "Work" }),
            )
            .await;
        assert_eq!(
            dnd_mut_res["isError"], true,
            "mutating phone_dnd must fail closed: {dnd_mut_res}"
        );
        let dnd_mut: Value =
            serde_json::from_str(dnd_mut_res["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(dnd_mut["error"], "DND_DEVICE_UNSUPPORTED");

        // Verify `phone_batch(observe_after=true)` preserves executed `results` + `observe_after_error` (`C4.4`).
        let batch_obs_err_res = server
            .call_tool(
                "phone_batch",
                serde_json::json!({
                    "steps": [{ "action": "home" }],
                    "observe_after": true,
                    "observe_elements": "invalid_elements_mode"
                }),
            )
            .await;
        assert_eq!(
            batch_obs_err_res["isError"], true,
            "failed observe_after must set MCP isError=true: {batch_obs_err_res}"
        );
        let batch_body: Value =
            serde_json::from_str(batch_obs_err_res["content"][0]["text"].as_str().unwrap())
                .unwrap();
        assert_eq!(batch_body["ok"], false);
        assert_eq!(batch_body["steps_executed"], 1);
        assert_eq!(
            batch_body["results"].as_array().map(|a| a.len()),
            Some(1),
            "executed step results MUST be preserved on observe_after failure: {batch_body}"
        );
        assert_eq!(batch_body["observe_after_error"]["error"], "INVALID_PARAMS");
    }

    #[tokio::test]
    async fn mcp_run_io_eof_releases_ephemeral_lock_and_sleeps_active_display_stream() {
        let dir = tempfile::tempdir().unwrap();
        let backend = Arc::new(MockPhoneBackend::default());
        let mut policy = agent_iphone_core::ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        let client = Arc::new(
            PhoneClient::new(Arc::clone(&backend) as Arc<dyn PhoneBackend>, policy)
                .with_runtime_dir(dir.path().to_path_buf()),
        );
        let server = Arc::new(McpServer::new(Arc::clone(&client), None));

        let (mut stdin_tx, stdin_rx) = tokio::io::duplex(8192);
        let (stdout_rx, stdout_tx) = tokio::io::duplex(8192);
        let srv_task = tokio::spawn({
            let srv = Arc::clone(&server);
            async move { srv.run_io(stdin_rx, stdout_tx).await }
        });

        let mut reader = tokio::io::BufReader::new(stdout_rx);
        let mut line = String::new();

        // 1. Acquire the control lock under the server's ephemeral session key.
        let acq = serde_json::json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "phone_control_lock",
                "arguments": {
                    "operation": "acquire",
                    "owner": "mcp-eof-test",
                    "reason": "verify auto cleanup",
                    "ttl": 300
                }
            }
        });
        stdin_tx
            .write_all(format!("{acq}\n").as_bytes())
            .await
            .unwrap();
        line.clear();
        reader.read_line(&mut line).await.unwrap();
        let acq_resp: Value = serde_json::from_str(&line).unwrap();
        assert_eq!(
            acq_resp["result"]["isError"], false,
            "acquire failed: {acq_resp}"
        );

        // 2. Perform a HID tap so the DisplayService/virtual HID stream is marked active.
        let tap = serde_json::json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "phone_act",
                "arguments": {
                    "action": "tap",
                    "x": 100,
                    "y": 200
                }
            }
        });
        stdin_tx
            .write_all(format!("{tap}\n").as_bytes())
            .await
            .unwrap();
        line.clear();
        reader.read_line(&mut line).await.unwrap();
        let tap_resp: Value = serde_json::from_str(&line).unwrap();
        assert_eq!(
            tap_resp["result"]["isError"], false,
            "tap failed: {tap_resp}"
        );

        // 3. Drop stdin (simulating host client exit / EOF) without calling lock release.
        drop(stdin_tx);
        srv_task
            .await
            .unwrap()
            .expect("run_io must exit cleanly on EOF");

        // 4. Verify ephemeral control lock was released and DisplayService was put to sleep!
        let lock_status = client
            .control_lock("status", None, None, None, None, false)
            .await
            .unwrap();
        assert!(
            lock_status.control_lock.is_none(),
            "ephemeral MCP control lock MUST be released on stdin EOF: {lock_status:?}"
        );
        let sleep_count = backend
            .actions
            .lock()
            .await
            .iter()
            .filter(|a| a.kind == "sleep_hid_and_display")
            .count();
        assert!(
            sleep_count >= 1,
            "active DisplayService/HID stream MUST be slept on MCP EOF (got {sleep_count})"
        );
    }

    #[tokio::test]
    async fn phone_canvas_mcp_observes_acts_and_enforces_read_only() {
        let tmp = tempfile::tempdir().unwrap();
        let ro_client =
            Arc::new(PhoneClient::mock(false, false).with_runtime_dir(tmp.path().join("ro")));
        let ro_server = McpServer::new(ro_client, None);

        // Read-only observe across 2 devices succeeds and returns composite image + namespaced refs.
        let obs_res = ro_server
            .call_tool(
                "phone_canvas",
                serde_json::json!({
                    "op": "observe",
                    "devices": ["iphone=ios:00008140-DEV1", "ipad=ios:00008140-DEV2"],
                    "layout": "horizontal",
                    "include_lucy_vd_events": true
                }),
            )
            .await;
        assert_eq!(
            obs_res["isError"], false,
            "canvas observe failed: {obs_res}"
        );
        assert_eq!(obs_res["content"].as_array().unwrap().len(), 2);
        let obs_body: Value =
            serde_json::from_str(obs_res["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(obs_body["schema"], "agent-canvas/v1");
        assert_eq!(obs_body["ok"], true);
        assert_eq!(obs_body["succeeded_count"], 2);
        assert_eq!(
            obs_body["lucy_vd_events"][0]["schema"],
            "lucy-vd/canvas-event/v1"
        );

        // Read-only server rejects phone_canvas(op="act") with CONTROL_DISABLED.
        let denied = ro_server
            .call_tool(
                "phone_canvas",
                serde_json::json!({
                    "op": "act",
                    "devices": ["iphone=ios:00008140-DEV1"],
                    "actions": [{ "action": "home", "target": "iphone" }]
                }),
            )
            .await;
        assert_eq!(denied["isError"], true);
        let denied_body: Value =
            serde_json::from_str(denied["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(denied_body["error"], "CONTROL_DISABLED");

        // Control-enabled server executes concurrent multi-device act with namespaced ref.
        let rw_client =
            Arc::new(PhoneClient::mock(true, false).with_runtime_dir(tmp.path().join("rw")));
        let rw_server = McpServer::new(rw_client, None);
        let obs2 = rw_server
            .call_tool(
                "phone_canvas",
                serde_json::json!({
                    "op": "observe",
                    "devices": ["iphone=ios:00008140-DEV1", "ipad=ios:00008140-DEV2"],
                    "include_image": false
                }),
            )
            .await;
        let obs2_body: Value =
            serde_json::from_str(obs2["content"][0]["text"].as_str().unwrap()).unwrap();
        let first_ref = obs2_body["elements"][0]["alias_ref"]
            .as_str()
            .unwrap()
            .to_string();

        let act_res = rw_server
            .call_tool(
                "phone_canvas",
                serde_json::json!({
                    "op": "act",
                    "devices": ["iphone=ios:00008140-DEV1", "ipad=ios:00008140-DEV2"],
                    "actions": [
                        { "action": "tap", "ref": first_ref },
                        { "action": "home", "target": "ipad" }
                    ]
                }),
            )
            .await;
        assert_eq!(act_res["isError"], false, "canvas act failed: {act_res}");
        let act_body: Value =
            serde_json::from_str(act_res["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(act_body["ok"], true);
        assert_eq!(act_body["outcome"], "done");
        assert_eq!(act_body["succeeded"], 2);
    }

    #[tokio::test]
    async fn audit01_allow_while_locked_smuggling_rejected_local_and_daemon() {
        let tmp = tempfile::tempdir().unwrap();
        let backend = Arc::new(MockPhoneBackend::default());
        *backend.locked.lock().await = Some(true);
        let mut policy = agent_iphone_core::ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        let client = Arc::new(
            PhoneClient::new(Arc::clone(&backend) as Arc<dyn PhoneBackend>, policy)
                .with_runtime_dir(tmp.path().join("local")),
        );
        let server = McpServer::new(Arc::clone(&client), None);

        // 1. Direct phone_act with smuggled allow_while_locked: true -> OPERATOR_ONLY
        let act = server
            .call_tool(
                "phone_act",
                serde_json::json!({"action": "tap", "x": 100, "y": 100, "allow_while_locked": true}),
            )
            .await;
        assert_eq!(act["isError"], true);
        assert_eq!(parse_tool_json(&act)["error"], "OPERATOR_ONLY");
        assert!(backend.actions.lock().await.is_empty());

        // 2. phone_batch steps with smuggled allow_while_locked: true -> OPERATOR_ONLY
        let batch = server
            .call_tool(
                "phone_batch",
                serde_json::json!({
                    "steps": [{"action": "tap", "x": 100, "y": 100, "allow_while_locked": true}]
                }),
            )
            .await;
        assert_eq!(batch["isError"], true);
        assert_eq!(parse_tool_json(&batch)["error"], "OPERATOR_ONLY");
        assert!(backend.actions.lock().await.is_empty());

        // 3. phone_batch flow_yaml with allow_while_locked: true -> OPERATOR_ONLY
        let flow = server
            .call_tool(
                "phone_batch",
                serde_json::json!({
                    "flow_yaml": "steps:\n  - action: tap\n    x: 10\n    y: 10\n    allow_while_locked: true\n"
                }),
            )
            .await;
        assert_eq!(flow["isError"], true);
        assert_eq!(parse_tool_json(&flow)["error"], "OPERATOR_ONLY");
        assert!(backend.actions.lock().await.is_empty());

        // 4. Daemon IPC path also rejects allow_while_locked: true before forwarding
        #[cfg(unix)]
        {
            let sock = tmp.path().join("locked_daemon.sock");
            let mut daemon_policy = agent_iphone_core::ControlPolicy::new(true, false);
            daemon_policy.min_action_interval_ms = 0.0;
            let daemon_client = Arc::new(
                PhoneClient::new(Arc::clone(&backend) as Arc<dyn PhoneBackend>, daemon_policy)
                    .with_runtime_dir(tmp.path().join("daemon")),
            );
            let (tx, mut rx) = tokio::sync::watch::channel(false);
            let disp: Arc<dyn agent_iphone_core::RpcDispatcher> = daemon_client.clone();
            let sock_bg = sock.clone();
            let daemon = tokio::spawn(async move {
                let _ = agent_iphone_core::ipc::serve_ipc_until(sock_bg, disp, async move {
                    let _ = rx.changed().await;
                })
                .await;
            });
            for _ in 0..50 {
                if sock.exists() {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            let mcp_daemon = McpServer::new(client, None).with_daemon_endpoint(sock);
            let d_act = mcp_daemon
                .call_tool(
                    "phone_act",
                    serde_json::json!({"action": "tap", "x": 50, "y": 50, "allow_while_locked": true}),
                )
                .await;
            assert_eq!(d_act["isError"], true);
            assert_eq!(parse_tool_json(&d_act)["error"], "OPERATOR_ONLY");
            assert!(backend.actions.lock().await.is_empty());
            let _ = tx.send(true);
            let _ = daemon.await;
        }
    }

    #[tokio::test]
    async fn audit02_read_only_mode_blocks_record_connect_doctor_reset_and_lock_action() {
        let tmp = tempfile::tempdir().unwrap();
        let ro_client =
            Arc::new(PhoneClient::mock(false, false).with_runtime_dir(tmp.path().join("ro")));
        let ro_server = McpServer::new(ro_client, None);

        for (tool, args) in [
            ("phone_record", serde_json::json!({"action": "start"})),
            ("phone_record", serde_json::json!({"action": "stop"})),
            ("phone_connect", serde_json::json!({"action": "pair"})),
            ("phone_connect", serde_json::json!({"action": "remove"})),
            (
                "phone_connect",
                serde_json::json!({"action": "connect", "ip": "192.168.1.5"}),
            ),
            ("phone_doctor", serde_json::json!({"reset_stream": true})),
            (
                "phone_control_lock",
                serde_json::json!({"action": "release", "end_keep_awake": true}),
            ),
        ] {
            let res = ro_server.call_tool(tool, args.clone()).await;
            assert_eq!(
                res["isError"], true,
                "{tool}({args}) should fail in read-only mode"
            );
            assert_eq!(
                parse_tool_json(&res)["error"],
                "CONTROL_DISABLED",
                "{tool}({args}) must return CONTROL_DISABLED"
            );
        }

        // Read-only status/list sub-actions still succeed
        for (tool, args) in [
            ("phone_record", serde_json::json!({"action": "status"})),
            ("phone_connect", serde_json::json!({"action": "list"})),
            (
                "phone_control_lock",
                serde_json::json!({"action": "status"}),
            ),
        ] {
            let res = ro_server.call_tool(tool, args.clone()).await;
            assert_eq!(
                res["isError"], false,
                "{tool}({args}) should succeed: {res}"
            );
        }
    }

    #[tokio::test]
    async fn audit03_output_path_confinement_and_relative_diagnose_daemon_parity() {
        let tmp = tempfile::tempdir().unwrap();
        let rt_dir = tmp.path().join("runtime");
        std::fs::create_dir_all(rt_dir.join("screenshots")).unwrap();
        std::fs::create_dir_all(rt_dir.join("recordings")).unwrap();
        let outside_dir = tmp.path().join("outside");
        std::fs::create_dir_all(&outside_dir).unwrap();

        let client = Arc::new(PhoneClient::mock(true, false).with_runtime_dir(rt_dir.clone()));
        let server = McpServer::new(Arc::clone(&client), None);

        // Traversal, external absolute, and bad extension rejected across observe / act / wait_auth / record
        for (tool, key, bad_path) in [
            ("phone_observe", "output_path", "../escape.png"),
            ("phone_observe", "output_path", "/tmp/outside.png"),
            ("phone_observe", "output_path", "shell.sh"),
            ("phone_act", "observe_output_path", "../escape.png"),
            ("phone_act", "observe_output_path", "evil.exe"),
            ("phone_wait_auth", "output_path", "/tmp/outside.png"),
            ("phone_record", "output_path", "bad.sh"),
            ("phone_record", "output_path", "../escape.mp4"),
        ] {
            let mut args = serde_json::json!({});
            if tool == "phone_act" {
                args["action"] = Value::String("home".into());
            } else if tool == "phone_record" {
                args["action"] = Value::String("start".into());
            }
            args[key] = Value::String(bad_path.into());
            let res = server.call_tool(tool, args).await;
            assert_eq!(res["isError"], true, "{tool}({bad_path}) must fail");
            assert_eq!(
                parse_tool_json(&res)["error"],
                "PATH_NOT_ALLOWED",
                "{tool}({bad_path}) must return PATH_NOT_ALLOWED"
            );
        }

        // Pre-existing symlink inside screenshots/ rejected with PATH_NOT_ALLOWED
        #[cfg(unix)]
        {
            let target = outside_dir.join("victim.png");
            std::fs::write(&target, b"victim").unwrap();
            std::os::unix::fs::symlink(&target, rt_dir.join("screenshots/link.png")).unwrap();
            let sym = server
                .call_tool(
                    "phone_observe",
                    serde_json::json!({"output_path": "link.png", "elements_mode": "none"}),
                )
                .await;
            assert_eq!(sym["isError"], true);
            assert_eq!(parse_tool_json(&sym)["error"], "PATH_NOT_ALLOWED");
        }

        // Relative phone_diagnose(output_path="diag.json") succeeds identically locally AND over daemon IPC
        let local_diag = server
            .call_tool(
                "phone_diagnose",
                serde_json::json!({"output_path": "diag_local.json"}),
            )
            .await;
        assert_eq!(
            local_diag["isError"], false,
            "local diag failed: {local_diag}"
        );

        #[cfg(unix)]
        {
            let sock = tmp.path().join("diag_daemon.sock");
            let daemon_client =
                Arc::new(PhoneClient::mock(true, false).with_runtime_dir(rt_dir.clone()));
            let (tx, mut rx) = tokio::sync::watch::channel(false);
            let disp: Arc<dyn agent_iphone_core::RpcDispatcher> = daemon_client.clone();
            let sock_bg = sock.clone();
            let daemon = tokio::spawn(async move {
                let _ = agent_iphone_core::ipc::serve_ipc_until(sock_bg, disp, async move {
                    let _ = rx.changed().await;
                })
                .await;
            });
            for _ in 0..50 {
                if sock.exists() {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            let mcp_daemon = McpServer::new(client, None).with_daemon_endpoint(sock);
            let daemon_diag = mcp_daemon
                .call_tool(
                    "phone_diagnose",
                    serde_json::json!({"output_path": "diag_daemon.json"}),
                )
                .await;
            assert_eq!(
                daemon_diag["isError"], false,
                "daemon relative diag failed: {daemon_diag}"
            );
            let _ = tx.send(true);
            let _ = daemon.await;
        }
    }

    #[tokio::test]
    async fn audit05_06_notification_spoofing_blocked_and_live_mirror_workflow_gate() {
        let tmp = tempfile::tempdir().unwrap();
        let client =
            Arc::new(PhoneClient::mock(true, false).with_runtime_dir(tmp.path().to_path_buf()));
        let server = Arc::new(McpServer::new(client, None));

        // 1. Substring "\"list_changed\": true" in non-workflow tool output NEVER triggers notification
        let spoofed_resp = serde_json::json!({
            "jsonrpc": "2.0",
            "id": 1,
            "result": {
                "content": [{ "type": "text", "text": "screen says: \"list_changed\": true" }],
                "isError": false
            }
        });
        assert!(!should_emit_tools_list_changed(
            "tools/call",
            Some("phone_observe"),
            &spoofed_resp
        ));
        assert!(!should_emit_tools_list_changed(
            "tools/call",
            Some("phone_syslog"),
            &spoofed_resp
        ));

        // 2. Over duplex stdio: phone_manage_workflows(disable audio) emits exactly 1 notification,
        //    whereas a regular tool call emits 0 notifications
        let (mut stdin_tx, stdin_rx) = tokio::io::duplex(16 * 1024);
        let (stdout_tx, stdout_rx) = tokio::io::duplex(16 * 1024);
        let srv_handle = tokio::spawn({
            let s = Arc::clone(&server);
            async move { s.run_io(stdin_rx, stdout_tx).await }
        });

        stdin_tx
            .write_all(
                b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\"phone_status\",\"arguments\":{}}}\n\
                  {\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"phone_manage_workflows\",\"arguments\":{\"action\":\"disable\",\"workflows\":[\"audio\"]}}}\n",
            )
            .await
            .unwrap();
        stdin_tx.flush().await.unwrap();
        drop(stdin_tx);

        let _ = srv_handle.await.unwrap();
        let mut out_bytes = Vec::new();
        let mut out_reader = stdout_rx;
        out_reader.read_to_end(&mut out_bytes).await.unwrap();
        let out_str = String::from_utf8_lossy(&out_bytes);
        let frames: Vec<Value> = out_str
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        let notif_count = frames
            .iter()
            .filter(|f| {
                f.get("method").and_then(Value::as_str) == Some("notifications/tools/list_changed")
            })
            .count();
        assert_eq!(
            notif_count, 1,
            "expected exactly 1 list_changed notification, frames={frames:?}"
        );

        // 3. Disabling Vision workflow blocks resources/read for ui://agent-iphone/live-mirror
        server.workflows().disable(&[WorkflowGroup::Vision]);
        let read_blocked = server
            .handle_json_line(
                &serde_json::json!({
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "resources/read",
                    "params": { "uri": LIVE_MIRROR_RESOURCE_URI }
                })
                .to_string(),
            )
            .await
            .unwrap();
        assert!(
            read_blocked.get("error").is_some(),
            "resources/read must fail when Vision workflow is disabled: {read_blocked}"
        );
    }

    #[tokio::test]
    async fn audit11_12_stdio_eof_drains_in_flight_and_jsonrpc_strict_validation() {
        let tmp = tempfile::tempdir().unwrap();
        let client =
            Arc::new(PhoneClient::mock(true, false).with_runtime_dir(tmp.path().to_path_buf()));
        let server = Arc::new(McpServer::new(client, None));

        // 1. Audit #11: Write 3 requests and immediately drop(stdin_tx) -> all 3 responses arrive!
        let (mut stdin_tx, stdin_rx) = tokio::io::duplex(32 * 1024);
        let (stdout_tx, stdout_rx) = tokio::io::duplex(64 * 1024);
        let srv_handle = tokio::spawn({
            let s = Arc::clone(&server);
            async move { s.run_io(stdin_rx, stdout_tx).await }
        });

        stdin_tx
            .write_all(
                b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{\"protocolVersion\":\"2025-03-26\"}}\n\
                  {\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/list\",\"params\":{}}\n\
                  {\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{\"name\":\"phone_status\",\"arguments\":{}}}\n",
            )
            .await
            .unwrap();
        stdin_tx.flush().await.unwrap();
        drop(stdin_tx);

        srv_handle.await.unwrap().unwrap();
        let mut out_buf = Vec::new();
        let mut out_reader = stdout_rx;
        out_reader.read_to_end(&mut out_buf).await.unwrap();
        let responses: Vec<Value> = String::from_utf8_lossy(&out_buf)
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        let mut ids: Vec<i64> = responses
            .iter()
            .filter_map(|r| r.get("id").and_then(Value::as_i64))
            .collect();
        ids.sort_unstable();
        assert_eq!(
            ids,
            vec![1, 2, 3],
            "all 3 in-flight responses must drain before EOF teardown"
        );

        let init_resp = responses.iter().find(|r| r["id"] == 1).unwrap();
        assert_eq!(init_resp["result"]["protocolVersion"], "2025-03-26");
        assert_eq!(
            init_resp["result"]["capabilities"]["tools"]["listChanged"],
            true
        );

        // 2. Audit #12: Strict JSON-RPC 2.0 validation table
        let cases: &[(&str, i64)] = &[
            ("42", -32600),
            ("[]", -32600),
            (r#"{"jsonrpc":"1.0","id":1,"method":"ping"}"#, -32600),
            (r#"{"jsonrpc":"2.0","id":1,"method":123}"#, -32600),
            (
                r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":42,"arguments":"bad"}}"#,
                -32602,
            ),
            (
                r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"phone_status","arguments":["bad"]}}"#,
                -32602,
            ),
        ];
        for (input, expected_code) in cases {
            let resp = server
                .handle_json_line(input)
                .await
                .unwrap_or_else(|| panic!("expected error response for {input}"));
            assert_eq!(
                resp["error"]["code"], *expected_code,
                "input {input} returned unexpected error: {resp}"
            );
        }
    }

    #[tokio::test]
    async fn audit14_15_observe_aether_docs_and_doctor_checks_and_unsupported_flags() {
        let full = build_tool_definitions(true);
        let obs = full.iter().find(|t| t.name == "phone_observe").unwrap();
        let em_desc = obs.input_schema["properties"]["elements_mode"]["description"]
            .as_str()
            .expect("elements_mode description");
        for mode in ["auto", "ax", "hybrid", "vision", "ocr", "none"] {
            assert!(
                em_desc.contains(mode),
                "elements_mode missing {mode}: {em_desc}"
            );
        }
        assert!(obs.description.contains("AetherUI"));
        assert!(obs.description.contains("on") && obs.description.contains("off"));

        let canvas = full.iter().find(|t| t.name == "phone_canvas").unwrap();
        let canvas_em = canvas.input_schema["properties"]["elements_mode"]["description"]
            .as_str()
            .unwrap();
        assert!(canvas_em.contains("hybrid") && canvas_em.contains("vision"));

        let doc_tool = full.iter().find(|t| t.name == "phone_doctor").unwrap();
        assert!(doc_tool.description.contains("AetherUI"));
        let cap_tool = full
            .iter()
            .find(|t| t.name == "phone_capabilities")
            .unwrap();
        assert!(cap_tool.description.contains("AetherUI"));

        // Compact phone_observe also documents AetherUI & switch value
        let compact = build_compact_tool_definitions(true);
        let c_obs = compact.iter().find(|t| t.name == "phone_observe").unwrap();
        assert!(c_obs.description.contains("AetherUI"));
        assert!(c_obs.description.contains("value"));

        // phone_doctor surfaces icon_detector & rejects unsupported fix_wifi / touch_test
        let tmp = tempfile::tempdir().unwrap();
        let client =
            Arc::new(PhoneClient::mock(true, false).with_runtime_dir(tmp.path().to_path_buf()));
        let server = McpServer::new(client, None);
        let doc = server
            .call_tool("phone_doctor", serde_json::json!({}))
            .await;
        assert_eq!(doc["isError"], false);
        let doc_body = parse_tool_json(&doc);
        assert!(doc_body["checks"]["ocr"].get("icon_detector").is_some());
        assert!(
            doc_body["checks"]["ocr"]
                .get("icon_detector_available")
                .is_some()
        );
        assert!(doc_body["checks"].get("vision_detector").is_some());

        for flag in ["fix_wifi", "touch_test"] {
            let unsup = server
                .call_tool("phone_doctor", serde_json::json!({ flag: true }))
                .await;
            assert_eq!(unsup["isError"], true);
            assert_eq!(parse_tool_json(&unsup)["error"], "UNSUPPORTED");
        }
    }

    #[tokio::test]
    async fn audit16_17_18_20_compact_act_syslog_crashes_parity_audio_and_workflows() {
        let tmp = tempfile::tempdir().unwrap();
        let mem = Arc::new(agent_iphone_core::InMemorySecretProvider::new());
        mem.insert("COMPACT_PIN", b"9876".to_vec());
        let backend = Arc::new(MockPhoneBackend::default());
        *backend.crash_reports.lock().await = Some(vec![
            agent_iphone_protocol::CrashReportEntry {
                name: "OtherApp-2026-12-08.ips".into(),
                path: "/CrashReports/OtherApp-2026-12-08.ips".into(),
                process_name: Some("OtherApp".into()),
                size_bytes: Some(2048),
                modified_at: None,
                is_ips: true,
            },
            agent_iphone_protocol::CrashReportEntry {
                name: "SpringBoard-2026-12-07.ips".into(),
                path: "/CrashReports/SpringBoard-2026-12-07.ips".into(),
                process_name: Some("SpringBoard".into()),
                size_bytes: Some(4096),
                modified_at: None,
                is_ips: true,
            },
            agent_iphone_protocol::CrashReportEntry {
                name: "SpringBoard-2026-12-01.ips".into(),
                path: "/CrashReports/Retired/SpringBoard-2026-12-01.ips".into(),
                process_name: Some("SpringBoard".into()),
                size_bytes: Some(1024),
                modified_at: None,
                is_ips: true,
            },
        ]);
        let mut policy = agent_iphone_core::ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        let client = Arc::new(
            PhoneClient::new(Arc::clone(&backend) as Arc<dyn PhoneBackend>, policy)
                .with_runtime_dir(tmp.path().join("rt"))
                .with_secret_provider(mem),
        );

        // 1. Audit #16: Compact profile phone_act multiplexes fill_secret, batch, dnd, pull;
        //    phone_control does not advertise `resume`
        let compact = McpServer::with_profiles(
            Arc::clone(&client),
            None,
            SchemaProfile::Gemini,
            ToolProfile::Compact,
        );
        let ctrl_def = compact
            .tools()
            .iter()
            .find(|t| t.name == "phone_control")
            .unwrap();
        assert!(
            !ctrl_def.description.contains("resume"),
            "phone_control must not advertise resume: {}",
            ctrl_def.description
        );

        let c_lock = compact
            .call_tool(
                "phone_control",
                serde_json::json!({"op": "lock", "params": {"operation": "acquire", "owner": "compact-test", "reason": "pin"}}),
            )
            .await;
        assert_eq!(
            c_lock["isError"], false,
            "compact lock acquire failed: {c_lock}"
        );
        let c_secret = compact
            .call_tool(
                "phone_act",
                serde_json::json!({"action": "fill_secret", "handle": "memory://COMPACT_PIN"}),
            )
            .await;
        assert_eq!(
            c_secret["isError"], false,
            "compact fill_secret failed: {c_secret}"
        );

        let c_batch = compact
            .call_tool(
                "phone_act",
                serde_json::json!({"action": "batch", "steps": [{"action": "home"}]}),
            )
            .await;
        assert_eq!(c_batch["isError"], false, "compact batch failed: {c_batch}");

        let c_dnd = compact
            .call_tool(
                "phone_act",
                serde_json::json!({"action": "dnd", "dnd_action": "status"}),
            )
            .await;
        assert_eq!(
            c_dnd["isError"], false,
            "compact dnd status failed: {c_dnd}"
        );

        let c_pull = compact
            .call_tool(
                "phone_act",
                serde_json::json!({"action": "pull", "remote_path": "/", "list_only": true}),
            )
            .await;
        assert_eq!(
            c_pull["isError"], false,
            "compact pull list_only failed: {c_pull}"
        );

        // Release `compact`'s active lease before switching to the separate `full` MCP server.
        compact.teardown_on_shutdown().await;

        // 2. Audit #17: phone_syslog rejects unsupported fields; phone_crashes has local/daemon parity
        let full = McpServer::new(Arc::clone(&client), None);
        for field in ["output_path", "max_mb", "buffer_entries", "buffer_mb"] {
            let val = if field == "output_path" {
                Value::String("sys.log".into())
            } else {
                Value::from(10)
            };
            let res = full
                .call_tool(
                    "phone_syslog",
                    serde_json::json!({"action": "read", field: val}),
                )
                .await;
            assert_eq!(res["isError"], true);
            assert_eq!(parse_tool_json(&res)["error"], "UNSUPPORTED");
        }

        let local_crashes = full
            .call_tool(
                "phone_crashes",
                serde_json::json!({"process": "SpringBoard", "limit": 1}),
            )
            .await;
        assert_eq!(local_crashes["isError"], false);
        let local_body = parse_tool_json(&local_crashes);
        assert_eq!(local_body["count"], 1);
        assert_eq!(local_body["process_filter"], "SpringBoard");

        #[cfg(unix)]
        {
            let sock = tmp.path().join("crashes_daemon.sock");
            let daemon_policy = agent_iphone_core::ControlPolicy::new(true, false);
            let daemon_client = Arc::new(
                PhoneClient::new(Arc::clone(&backend) as Arc<dyn PhoneBackend>, daemon_policy)
                    .with_runtime_dir(tmp.path().join("rt")),
            );
            let (tx, mut rx) = tokio::sync::watch::channel(false);
            let disp: Arc<dyn agent_iphone_core::RpcDispatcher> = daemon_client.clone();
            let sock_bg = sock.clone();
            let daemon = tokio::spawn(async move {
                let _ = agent_iphone_core::ipc::serve_ipc_until(sock_bg, disp, async move {
                    let _ = rx.changed().await;
                })
                .await;
            });
            for _ in 0..50 {
                if sock.exists() {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            let mcp_daemon = McpServer::new(Arc::clone(&client), None).with_daemon_endpoint(sock);
            let daemon_crashes = mcp_daemon
                .call_tool(
                    "phone_crashes",
                    serde_json::json!({"process": "SpringBoard", "limit": 1}),
                )
                .await;
            assert_eq!(daemon_crashes["isError"], false);
            let daemon_body = parse_tool_json(&daemon_crashes);
            assert_eq!(daemon_body["count"], local_body["count"]);
            assert_eq!(daemon_body["process_filter"], local_body["process_filter"]);
            assert_eq!(daemon_body["reports"], local_body["reports"]);
            let _ = tx.send(true);
            let _ = daemon.await;
        }

        // 3. Audit #18: phone_audio rejects invalid language and out-of-range silence_gate_db
        let bad_lang = full
            .call_tool(
                "phone_audio",
                serde_json::json!({"action": "status", "language": "--help"}),
            )
            .await;
        assert_eq!(bad_lang["isError"], true);
        assert_eq!(parse_tool_json(&bad_lang)["error"], "INVALID_PARAMS");

        let bad_gate = full
            .call_tool(
                "phone_audio",
                serde_json::json!({"action": "status", "silence_gate_db": 5.0}),
            )
            .await;
        assert_eq!(bad_gate["isError"], true);
        assert_eq!(parse_tool_json(&bad_gate)["error"], "INVALID_PARAMS");

        // 4. Audit #20: phone_canvas enforces Input/Vision workflow groups;
        //    phone_manage_workflows rejects empty workflows on enable/disable
        let empty_disable = full
            .call_tool(
                "phone_manage_workflows",
                serde_json::json!({"action": "disable"}),
            )
            .await;
        assert_eq!(empty_disable["isError"], true);
        assert_eq!(parse_tool_json(&empty_disable)["error"], "INVALID_PARAMS");

        let empty_enable = full
            .call_tool(
                "phone_manage_workflows",
                serde_json::json!({"action": "enable", "workflows": []}),
            )
            .await;
        assert_eq!(empty_enable["isError"], true);
        assert_eq!(parse_tool_json(&empty_enable)["error"], "INVALID_PARAMS");

        full.workflows().disable(&[WorkflowGroup::Input]);
        let canvas_act_blocked = full
            .call_tool("phone_canvas", serde_json::json!({"op": "act"}))
            .await;
        assert_eq!(canvas_act_blocked["isError"], true);
        assert_eq!(
            parse_tool_json(&canvas_act_blocked)["error"],
            "UNKNOWN_TOOL"
        );

        let canvas_status_ok = full
            .call_tool("phone_canvas", serde_json::json!({"op": "status"}))
            .await;
        assert_eq!(canvas_status_ok["isError"], false);

        full.workflows().disable(&[WorkflowGroup::Vision]);
        let canvas_obs_blocked = full
            .call_tool("phone_canvas", serde_json::json!({"op": "observe"}))
            .await;
        assert_eq!(canvas_obs_blocked["isError"], true);
        assert_eq!(
            parse_tool_json(&canvas_obs_blocked)["error"],
            "UNKNOWN_TOOL"
        );
    }

    #[tokio::test]
    async fn tools_call_envelopes_emit_compact_json_and_full_mode_has_30_tools() {
        let tmp = tempfile::tempdir().unwrap();
        let backend = Arc::new(MockPhoneBackend::default());
        let client = Arc::new(
            PhoneClient::new(
                Arc::clone(&backend) as Arc<dyn PhoneBackend>,
                agent_iphone_core::ControlPolicy::new(false, false),
            )
            .with_runtime_dir(tmp.path().to_path_buf()),
        );
        let full = McpServer::new(Arc::clone(&client), None);
        assert_eq!(full.tools().len(), 30);
        let compact = McpServer::with_profiles(
            Arc::clone(&client),
            None,
            SchemaProfile::Gemini,
            ToolProfile::Compact,
        );
        assert_eq!(compact.tools().len(), 5);

        let ok_res = full.call_tool("phone_status", serde_json::json!({})).await;
        assert_eq!(ok_res["isError"], false);
        let ok_text = ok_res["content"][0]["text"].as_str().unwrap();
        assert!(
            !ok_text.contains("\n  "),
            "success tools/call text envelope must be compact JSON, got: {ok_text}"
        );
        let parsed_ok: Value = serde_json::from_str(ok_text).unwrap();
        assert_eq!(parsed_ok["ok"], true);

        let err_res = full
            .call_tool("phone_nonexistent_tool", serde_json::json!({}))
            .await;
        assert_eq!(err_res["isError"], true);
        let err_text = err_res["content"][0]["text"].as_str().unwrap();
        assert!(
            !err_text.contains("\n  "),
            "error tools/call text envelope must be compact JSON, got: {err_text}"
        );
        let parsed_err: Value = serde_json::from_str(err_text).unwrap();
        assert_eq!(parsed_err["ok"], false);
    }

    #[tokio::test]
    async fn initialize_returns_control_lock_instructions() {
        let tmp = tempfile::tempdir().unwrap();
        let client =
            Arc::new(PhoneClient::mock(true, false).with_runtime_dir(tmp.path().to_path_buf()));
        let server = McpServer::new(client, None);
        let resp = server
            .handle_json_line(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#)
            .await
            .unwrap();
        let instructions = resp["result"]["instructions"]
            .as_str()
            .expect("initialize must include instructions");
        assert!(instructions.contains("phone_control_lock"));
        assert!(instructions.contains("CONTROL_LOCKED"));
    }

    #[tokio::test]
    async fn adaptive_auto_lock_prevents_multi_agent_contention_and_captures_step_one_trajectory() {
        let tmp = tempfile::tempdir().unwrap();
        let traj_dir = tmp.path().join("trajectories");
        let traj_cfg = agent_iphone_core::TrajectoryConfig {
            root_dir: traj_dir.clone(),
            source: agent_iphone_core::TrajectoryEnableSource::CliFlag,
        };
        let shared_client = Arc::new(
            PhoneClient::mock(true, false)
                .with_runtime_dir(tmp.path().to_path_buf())
                .with_trajectory_config(Some(traj_cfg), "mcp"),
        );

        let agent_a = McpServer::new(Arc::clone(&shared_client), None)
            .with_default_session_key("mcp-agent-a");
        let agent_b = McpServer::new(Arc::clone(&shared_client), None)
            .with_default_session_key("mcp-agent-b");

        // 1. Agent A calls phone_observe WITHOUT prior explicit acquire -> auto-acquires
        //    sliding Auto lease AND opens trajectory session before Step #1.
        let obs_a = agent_a
            .call_tool(
                "phone_observe",
                serde_json::json!({ "include_image": true }),
            )
            .await;
        assert_eq!(obs_a["isError"], false);
        let lock_after_a = shared_client
            .control_lock_ref()
            .status(Some("mcp-agent-a"))
            .unwrap()
            .expect("auto lease must be active");
        assert!(lock_after_a.mine);
        assert_eq!(lock_after_a.mode, agent_iphone_core::LeaseMode::Auto);

        // 2. Competing Agent B is immediately blocked with CONTROL_LOCKED (never interleaves,
        //    never pollutes Agent A's trajectory session).
        let obs_b = agent_b
            .call_tool("phone_observe", serde_json::json!({}))
            .await;
        assert_eq!(obs_b["isError"], true);
        let err_b = parse_tool_json(&obs_b);
        assert_eq!(err_b["error"], "CONTROL_LOCKED");

        // 3. Agent A seamlessly upgrades Auto -> Explicit lease without splitting trajectory.
        let acq_a = agent_a
            .call_tool(
                "phone_control_lock",
                serde_json::json!({
                    "operation": "acquire",
                    "owner": "agent-a",
                    "reason": "multi-step flow",
                    "ttl": 120,
                }),
            )
            .await;
        assert_eq!(acq_a["isError"], false);
        let lock_upgraded = shared_client
            .control_lock_ref()
            .status(Some("mcp-agent-a"))
            .unwrap()
            .unwrap();
        assert_eq!(lock_upgraded.mode, agent_iphone_core::LeaseMode::Explicit);

        // 4. Agent A releases (via shutdown teardown) -> Agent B immediately acquires!
        agent_a.teardown_on_shutdown().await;
        assert!(
            shared_client
                .control_lock_ref()
                .status(None)
                .unwrap()
                .is_none()
        );
        let obs_b_after = agent_b
            .call_tool("phone_observe", serde_json::json!({}))
            .await;
        assert_eq!(obs_b_after["isError"], false);

        // 5. Verify trajectory captured Agent A's Step #1 (`phone_observe`) natively with
        //    zero pollution from Agent B's rejected call.
        let sessions = agent_iphone_core::list_trajectory_sessions(&traj_dir).unwrap();
        assert!(
            !sessions.is_empty(),
            "expected captured trajectory sessions"
        );
        let a_session = sessions
            .iter()
            .find(|s| s.owner.contains("mcp-pid") || s.owner == "agent-a")
            .expect("Agent A trajectory session must exist");
        let steps_raw =
            std::fs::read_to_string(std::path::Path::new(&a_session.path).join("trajectory.jsonl"))
                .unwrap();
        let steps: Vec<Value> = steps_raw
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert!(
            steps
                .iter()
                .any(|s| s["method"] == "phone_observe" && s["ok"] == true),
            "Step #1 phone_observe must be recorded inside Agent A's auto-locked session: {steps:?}"
        );
        assert!(
            !steps.iter().any(|s| s["error_code"] == "CONTROL_LOCKED"),
            "Denied competing Agent B call must NOT pollute Agent A's trajectory: {steps:?}"
        );
    }

    #[tokio::test]
    async fn strict_lock_policy_rejects_unheld_and_read_only_never_auto_acquires() {
        let tmp = tempfile::tempdir().unwrap();

        // 1. Strict policy rejects unheld phone_observe with CONTROL_LOCK_NOT_HELD,
        //    while passive phone_status passes.
        let strict_client = Arc::new(
            PhoneClient::mock(true, false)
                .with_runtime_dir(tmp.path().join("strict"))
                .with_lock_policy(LockPolicy::Strict),
        );
        let strict_mcp =
            McpServer::new(Arc::clone(&strict_client), None).with_default_session_key("mcp-strict");
        assert_eq!(strict_mcp.lock_policy(), LockPolicy::Strict);

        let st = strict_mcp
            .call_tool("phone_status", serde_json::json!({}))
            .await;
        assert_eq!(st["isError"], false);

        let obs_denied = strict_mcp
            .call_tool("phone_observe", serde_json::json!({}))
            .await;
        assert_eq!(obs_denied["isError"], true);
        assert_eq!(
            parse_tool_json(&obs_denied)["error"],
            "CONTROL_LOCK_NOT_HELD"
        );

        // After explicit acquire, phone_observe succeeds.
        let acq = strict_mcp
            .call_tool(
                "phone_control_lock",
                serde_json::json!({ "operation": "acquire", "owner": "strict-a", "reason": "work" }),
            )
            .await;
        assert_eq!(acq["isError"], false);
        let obs_ok = strict_mcp
            .call_tool("phone_observe", serde_json::json!({}))
            .await;
        assert_eq!(obs_ok["isError"], false);

        // 2. Read-only MCP (`allow_control = false`) NEVER auto-acquires a lease.
        let ro_client =
            Arc::new(PhoneClient::mock(false, false).with_runtime_dir(tmp.path().join("ro")));
        let ro_mcp =
            McpServer::new(Arc::clone(&ro_client), None).with_default_session_key("mcp-ro");
        let ro_obs = ro_mcp
            .call_tool("phone_observe", serde_json::json!({}))
            .await;
        assert_eq!(ro_obs["isError"], false);
        assert!(
            ro_client.control_lock_ref().status(None).unwrap().is_none(),
            "read-only MCP must never auto-acquire lease.json"
        );
    }

    #[tokio::test]
    async fn tool_schema_design_runtime_validation_actionable_errors_and_byte_stable_tools_list() {
        let client = Arc::new(PhoneClient::mock(false, false));
        let server = McpServer::with_profiles(
            Arc::clone(&client),
            None,
            SchemaProfile::OpenAi,
            ToolProfile::Full,
        );

        // 1. Repeated `tools/list` responses are byte-identical (prompt-cache stability, C26/C35).
        let list1 = server
            .handle_json_line(r#"{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}"#)
            .await
            .unwrap();
        let list2 = server
            .handle_json_line(r#"{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}"#)
            .await
            .unwrap();
        assert_eq!(
            serde_json::to_string(&list1["result"]).unwrap(),
            serde_json::to_string(&list2["result"]).unwrap()
        );

        // 2. Invalid enum value blocked at Layer-4 before dispatch with `isError: true`,
        //    single-line compact JSON, `retryable: true`, `retry_hint`, and `allowed_values` (C27).
        let bad_enum = server
            .call_tool(
                "phone_observe",
                serde_json::json!({ "elements_mode": "turbo_invalid" }),
            )
            .await;
        assert_eq!(bad_enum["isError"], true);
        let raw_text = bad_enum["content"][0]["text"].as_str().unwrap();
        assert!(
            !raw_text.contains('\n'),
            "MCP error must be compact single-line JSON"
        );
        let parsed = parse_tool_json(&bad_enum);
        assert_eq!(parsed["error"], "INVALID_PARAMS");
        assert_eq!(parsed["retryable"], true);
        assert!(parsed["retry_hint"].as_str().is_some_and(|s| !s.is_empty()));
        assert!(
            parsed["allowed_values"]
                .as_array()
                .unwrap()
                .iter()
                .any(|v| v == "hybrid")
        );

        // 3. Unknown parameter returns did-you-mean hint + sanitized echo (C30).
        let typo = server
            .call_tool(
                "phone_observe",
                serde_json::json!({ "elements_mod": "hybrid" }),
            )
            .await;
        assert_eq!(typo["isError"], true);
        let typo_json = parse_tool_json(&typo);
        assert_eq!(typo_json["error"], "INVALID_PARAMS");
        assert!(
            typo_json["retry_hint"]
                .as_str()
                .unwrap()
                .contains("elements_mode"),
            "expected did-you-mean suggestion: {typo_json}"
        );

        // 4. Unauthorized control call returns `CONTROL_DISABLED` with `retryable: false` (C28).
        let ro_act = server
            .call_tool(
                "phone_act",
                serde_json::json!({ "action": "tap", "x": 100, "y": 200 }),
            )
            .await;
        assert_eq!(ro_act["isError"], true);
        let ro_json = parse_tool_json(&ro_act);
        assert_eq!(ro_json["error"], "CONTROL_DISABLED");
        assert_eq!(ro_json["retryable"], false);

        // 5. `outcome: "unknown"` error classification is strictly non-retryable (C29).
        let unknown_err = tool_error_result(&CoreError::with_details(
            "HID_TIMEOUT",
            "Touch delivery timed out",
            None,
            serde_json::json!({ "outcome": "unknown" }),
        ));
        let unk_json = parse_tool_json(&unknown_err);
        assert_eq!(unk_json["retryable"], false);

        // 6. Raw TIMEOUT / AX_TIMEOUT (without `details.outcome`) on mutating `phone_act`
        // must be classified `retryable: false` with an observe-first `retry_hint`.
        let tap_args = serde_json::json!({ "action": "tap", "x": 100, "y": 200 });
        for code in ["TIMEOUT", "AX_TIMEOUT"] {
            let raw_timeout = tool_error_result_for_call(
                "phone_act",
                &tap_args,
                &CoreError::coded(code, "Request timed out"),
            );
            let parsed = parse_tool_json(&raw_timeout);
            assert_eq!(
                parsed["retryable"], false,
                "{code} on phone_act must not be retryable"
            );
            assert_eq!(parsed["details"]["outcome"], "unknown");
            let hint = parsed["retry_hint"].as_str().unwrap();
            assert!(
                hint.contains("phone_observe") || hint.contains("phone_status"),
                "expected observe-first retry_hint, got: {hint}"
            );
        }

        // Explicit `outcome: "not_applied"` on mutating `phone_act` remains retryable.
        let not_applied = tool_error_result_for_call(
            "phone_act",
            &tap_args,
            &CoreError::with_details(
                "TIMEOUT",
                "Timed out before dispatch",
                None,
                serde_json::json!({ "outcome": "not_applied" }),
            ),
        );
        assert_eq!(parse_tool_json(&not_applied)["retryable"], true);

        // Read-only `phone_observe` timeout remains retryable.
        let ro_timeout = tool_error_result_for_call(
            "phone_observe",
            &serde_json::json!({}),
            &CoreError::coded("TIMEOUT", "Observe timed out"),
        );
        assert_eq!(parse_tool_json(&ro_timeout)["retryable"], true);

        // 7. Whole-number float (`max_dim: 720.0`) accepted by Layer-4 is normalized to JSON
        // integer and succeeds through handler deserialization.
        let float_obs = server
            .call_tool("phone_observe", serde_json::json!({ "max_dim": 720.0 }))
            .await;
        assert_ne!(
            float_obs["isError"], true,
            "whole-number float max_dim should succeed: {float_obs}"
        );

        // 8. Strict profiles fail closed (withholding blocked tools with diagnostics) rather
        // than silently publishing raw uncompiled source schemas.
        for strict_profile in [
            SchemaProfile::OpenAiStrict,
            SchemaProfile::AnthropicStrict,
            SchemaProfile::DeepSeekStrict,
        ] {
            let strict_server = McpServer::with_profiles(
                Arc::clone(&client),
                None,
                strict_profile,
                ToolProfile::Full,
            );
            let violations = validate_catalog(&strict_server.tools, strict_profile);
            assert!(
                violations.is_empty(),
                "strict profile {strict_profile:?} published invalid schemas: {violations:?}"
            );
            for (blocked_name, diags) in strict_server.blocked_tools() {
                assert!(
                    !strict_server.tools.iter().any(|t| &t.name == blocked_name),
                    "blocked tool {blocked_name} must not be published on {strict_profile:?}"
                );
                assert!(!diags.is_empty());
                let blocked_call = strict_server
                    .call_tool(blocked_name, serde_json::json!({}))
                    .await;
                assert_eq!(blocked_call["isError"], true);
                let parsed = parse_tool_json(&blocked_call);
                assert_eq!(parsed["error"], "SCHEMA_PROFILE_UNSUPPORTED");
            }
        }
    }

    #[tokio::test]
    async fn mcp_read_only_allows_read_only_phone_script_and_clamps_mutations() {
        let tmp = tempfile::tempdir().unwrap();
        let client =
            Arc::new(PhoneClient::mock(false, false).with_runtime_dir(tmp.path().to_path_buf()));
        let server = McpServer::new(client, None);

        // Read-only script succeeds without `--allow-control`.
        let ro_res = server
            .call_tool(
                "phone_script",
                serde_json::json!({
                    "code": "const s = phone.status(); ({ ok: !!s.ok, sum: 2 + 3 })"
                }),
            )
            .await;
        assert_eq!(
            ro_res["isError"], false,
            "read-only phone_script should succeed when allow_control=false: {ro_res}"
        );
        let parsed_ro = parse_tool_json(&ro_res);
        assert_eq!(parsed_ro["ok"], true);
        assert_eq!(parsed_ro["value"]["sum"], 5);

        // Mutating script call inside read-only server is still monotonically blocked.
        let mut_res = server
            .call_tool(
                "phone_script",
                serde_json::json!({
                    "code": "phone.tap(100, 100)"
                }),
            )
            .await;
        assert_eq!(
            mut_res["isError"], true,
            "mutating phone_script call must stay blocked in read-only mode: {mut_res}"
        );
        let parsed_mut = parse_tool_json(&mut_res);
        assert!(
            parsed_mut["error"] == "CONTROL_DISABLED"
                || (parsed_mut["error"] == "SCRIPT_ERROR"
                    && parsed_mut["message"]
                        .as_str()
                        .unwrap_or("")
                        .contains("CONTROL_DISABLED")),
            "expected CONTROL_DISABLED refusal from mutating script: {parsed_mut}"
        );
    }

    #[tokio::test]
    async fn mcp_read_dsl_observe_cap_and_stale_ref_fresh_state_stay_single_line() {
        let tmp = tempfile::tempdir().unwrap();
        let client =
            Arc::new(PhoneClient::mock(true, false).with_runtime_dir(tmp.path().to_path_buf()));
        let server = McpServer::new(client, None);

        // 1. phone_read(format="tree", interactive=true) returns single-line JSON with compact DSL.
        let read_tree = server
            .call_tool(
                "phone_read",
                serde_json::json!({ "format": "tree", "interactive": true }),
            )
            .await;
        assert_eq!(
            read_tree["isError"], false,
            "phone_read tree failed: {read_tree}"
        );
        let raw_text = read_tree["content"][0]["text"].as_str().unwrap();
        assert!(
            !raw_text.contains('\n'),
            "MCP tool JSON must be single-line"
        );
        let parsed_tree: Value = serde_json::from_str(raw_text).unwrap();
        assert_eq!(parsed_tree["format"], "tree");
        assert!(parsed_tree["tree"].as_str().is_some_and(|s| !s.is_empty()));

        // 2. phone_read(format="diff") returns incremental diff metadata.
        let read_diff = server
            .call_tool("phone_read", serde_json::json!({ "format": "diff" }))
            .await;
        assert_eq!(read_diff["isError"], false);
        let parsed_diff = parse_tool_json(&read_diff);
        assert_eq!(parsed_diff["format"], "diff");
        assert!(parsed_diff["generation"].as_u64().unwrap_or(0) >= 2);

        // 3. phone_observe(format="tree", max_dim=4096) enforces <=1920px cap, includes coord_space,
        // and omits bulky duplicate `elements` array.
        let obs = server
            .call_tool(
                "phone_observe",
                serde_json::json!({
                    "elements_mode": "ax",
                    "format": "tree",
                    "max_dim": 4096,
                    "point_coords": true,
                    "include_image": true
                }),
            )
            .await;
        assert_eq!(obs["isError"], false, "phone_observe tree failed: {obs}");
        let obs_raw = obs["content"][0]["text"].as_str().unwrap();
        assert!(
            !obs_raw.contains('\n'),
            "MCP observe JSON must be single-line"
        );
        let parsed_obs: Value = serde_json::from_str(obs_raw).unwrap();
        assert_eq!(parsed_obs["coord_space"], "point");
        assert!(parsed_obs["tree"].is_string());
        assert!(
            parsed_obs.get("elements").is_none(),
            "format=tree observe should omit duplicate elements array"
        );

        // 4. Stale observation_id error attaches fresh_state and stays single-line JSON.
        let stale = server
            .call_tool(
                "phone_act",
                serde_json::json!({
                    "action": "tap",
                    "label": "General",
                    "observation_id": "obs-stale-123"
                }),
            )
            .await;
        assert_eq!(stale["isError"], true);
        let stale_raw = stale["content"][0]["text"].as_str().unwrap();
        assert!(
            !stale_raw.contains('\n'),
            "MCP error JSON must be single-line"
        );
        let parsed_stale: Value = serde_json::from_str(stale_raw).unwrap();
        assert_eq!(parsed_stale["error"], "STALE_OBSERVATION");
        assert!(
            parsed_stale["details"]["fresh_state"]["tree"].is_string(),
            "stale error must carry inline fresh_state: {parsed_stale}"
        );
    }

    #[test]
    fn mcp_fleet_factory_inherits_parent_connection_config_and_avoids_split_brain() {
        let tmp = tempfile::tempdir().unwrap();
        let parent_cfg = agent_iphone_core::ConnectionConfig {
            udid: Some("00008140-PARENT0001".into()),
            wifi_host: Some("100.64.0.42".into()),
            wifi_port: Some(49152),
            tailnet_ip: Some("100.64.0.42".into()),
            tunneld_addr: Some("127.0.0.1:49151".into()),
            ..agent_iphone_core::ConnectionConfig::default()
        };
        let parent = Arc::new(
            PhoneClient::ios(parent_cfg, true, false).with_runtime_dir(tmp.path().to_path_buf()),
        );
        let server = McpServer::new(Arc::clone(&parent), None);

        // Resolving the default device's own UDID MUST return the exact same PhoneClient (no split-brain).
        let same = server.fleet().resolve(Some("00008140-PARENT0001")).unwrap();
        assert!(Arc::ptr_eq(&same, &parent));

        // Resolving a sibling UDID MUST inherit parent's wifi_host/wifi_port/tailnet_ip/tunneld_addr while updating udid.
        let sibling = server.fleet().resolve(Some("00008140-SIBLING002")).unwrap();
        assert!(!Arc::ptr_eq(&sibling, &parent));
        let sib_cfg = sibling
            .connection_config()
            .expect("sibling must inherit parent ConnectionConfig");
        assert_eq!(sib_cfg.udid.as_deref(), Some("00008140-SIBLING002"));
        assert_eq!(sib_cfg.wifi_host.as_deref(), Some("100.64.0.42"));
        assert_eq!(sib_cfg.wifi_port, Some(49152));
        assert_eq!(sib_cfg.tailnet_ip.as_deref(), Some("100.64.0.42"));
        assert_eq!(sib_cfg.tunneld_addr.as_deref(), Some("127.0.0.1:49151"));
    }

    #[tokio::test]
    async fn wave3_sep1865_meta_ui_handshake_and_click_to_context() {
        let tmp = tempfile::tempdir().unwrap();
        let client =
            Arc::new(PhoneClient::mock(false, false).with_runtime_dir(tmp.path().to_path_buf()));
        let server = McpServer::new(client, None);

        // 1. tools/list includes SEP-1865 _meta.ui.resourceUri on phone_observe & phone_canvas
        let list_resp = server
            .handle_json_line(r#"{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}"#)
            .await
            .unwrap();
        let tools = list_resp["result"]["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 30);
        let obs = tools.iter().find(|t| t["name"] == "phone_observe").unwrap();
        assert_eq!(obs["_meta"]["ui"]["resourceUri"], LIVE_MIRROR_RESOURCE_URI);
        let canvas = tools.iter().find(|t| t["name"] == "phone_canvas").unwrap();
        assert_eq!(
            canvas["_meta"]["ui"]["resourceUri"],
            LIVE_MIRROR_RESOURCE_URI
        );

        // 2. ui/initialize handshake
        let ui_init = server
            .handle_json_line(r#"{"jsonrpc":"2.0","id":2,"method":"ui/initialize","params":{}}"#)
            .await
            .unwrap();
        assert_eq!(
            ui_init["result"]["protocolVersion"],
            SEP_1865_UI_PROTOCOL_VERSION
        );
        assert_eq!(ui_init["result"]["resourceUri"], LIVE_MIRROR_RESOURCE_URI);
        assert_eq!(
            ui_init["result"]["hostCapabilities"]["clickToContext"],
            true
        );

        // 3. ui/update-model-context records click context and publishes SSE event
        let mut rx = server.subscribe_sse_events();
        let ctx_resp = server
            .handle_json_line(
                r#"{"jsonrpc":"2.0","id":3,"method":"ui/update-model-context","params":{"ref":"@e3","normalizedX":0.42,"normalizedY":0.71}}"#,
            )
            .await
            .unwrap();
        assert_eq!(ctx_resp["result"]["ok"], true);
        assert_eq!(server.last_ui_context().unwrap()["ref"], "@e3");
        let ev = rx.try_recv().expect("SSE event published");
        assert_eq!(ev.event, "ui/update-model-context");
    }

    #[tokio::test]
    async fn live_mirror_renders_tool_image_when_snapshot_is_unavailable() {
        // A host only delivers the tool result after the view acknowledges initialization.
        let script = [
            r#"
            let receive, rendered;
            const sent = [];
            const window = {
                parent: { postMessage: msg => sent.push(msg) },
                addEventListener: (_, handler) => { receive = handler; }
            };
            const placeholder = { replaceWith: frame => { rendered = frame; } };
            const document = {
                getElementById: id => id === 'mirrorPlaceholder' ? placeholder : null,
                createElement: () => ({ style: {}, addEventListener() {} })
            };
            "#,
            SEP_1865_BRIDGE_SCRIPT
                .trim_start_matches("<script>")
                .trim_end_matches("</script>"),
            r#"
            const send = msg => receive({ source: window.parent, data: { jsonrpc: '2.0', ...msg } });
            send({ id: sent[0].id, result: { protocolVersion: '2026-01-26' } });
            if (sent[1]?.method === 'ui/notifications/initialized') {
                send({ method: 'ui/notifications/tool-result', params: { content: [
                    { type: 'text', text: '{}' },
                    { type: 'image', mimeType: 'image/png', data: 'AQID' }
                ] } });
            }
            rendered?.src
            "#,
        ].concat();
        let tmp = tempfile::tempdir().unwrap();
        let client =
            Arc::new(PhoneClient::mock(false, false).with_runtime_dir(tmp.path().to_path_buf()));
        let result = run_script(client, script, ScriptRunOptions::default())
            .await
            .unwrap();
        assert_eq!(result.value, "data:image/png;base64,AQID");
    }

    #[tokio::test]
    async fn wave3_privacy_curtain_fails_closed_on_live_mirror() {
        let tmp = tempfile::tempdir().unwrap();
        let client =
            Arc::new(PhoneClient::mock(true, false).with_runtime_dir(tmp.path().to_path_buf()));
        let server = McpServer::new(Arc::clone(&client), None);

        // Clear state
        let clear = server
            .handle_json_line(
                r#"{"jsonrpc":"2.0","id":1,"method":"resources/read","params":{"uri":"ui://agent-iphone/live-mirror"}}"#,
            )
            .await
            .unwrap();
        assert_eq!(
            clear["result"]["contents"][0]["_meta"]["privacy_curtain_active"],
            false
        );

        // Trigger pause -> fail-closed Privacy Curtain
        client.policy().set_paused(true, Some("PIN entry".into()));
        let paused = server
            .handle_json_line(
                r#"{"jsonrpc":"2.0","id":2,"method":"resources/read","params":{"uri":"ui://agent-iphone/live-mirror"}}"#,
            )
            .await
            .unwrap();
        let content = &paused["result"]["contents"][0];
        assert_eq!(content["_meta"]["privacy_curtain_active"], true);
        let html = content["text"].as_str().unwrap();
        assert!(html.contains("Privacy Curtain Active"));
        assert!(html.contains("id=\"mirrorCurtain\""));
        assert!(!html.contains("id=\"mirrorFrame\""));

        // Clear pause, test explicit sensitive surface hint
        client.policy().set_paused(false, None);
        let sensitive = server
            .handle_json_line(
                r#"{"jsonrpc":"2.0","id":3,"method":"resources/read","params":{"uri":"ui://agent-iphone/live-mirror","surface_hint":"Enter verification code"}}"#,
            )
            .await
            .unwrap();
        assert_eq!(
            sensitive["result"]["contents"][0]["_meta"]["privacy_curtain_active"],
            true
        );
    }

    #[tokio::test]
    async fn wave3_untrusted_fencing_privacy_redaction_and_elicitation() {
        let tmp = tempfile::tempdir().unwrap();
        let client =
            Arc::new(PhoneClient::mock(false, false).with_runtime_dir(tmp.path().to_path_buf()));
        let server = McpServer::new(client, None)
            .with_untrusted_fencing(true)
            .with_privacy_config(PrivacyConfig::enabled_irreversible());

        // Initialize with form+url elicitation capabilities
        let init = server
            .handle_json_line(
                r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25","capabilities":{"elicitation":{"form":{},"url":{}}}}}"#,
            )
            .await
            .unwrap();
        assert_eq!(init["result"]["protocolVersion"], "2025-11-25");
        let caps = server.client_elicitation_caps(None);
        assert!(caps.form && caps.url);

        // Build form and URL elicitation requests
        let form_req = server
            .build_elicitation_form_or_fallback(
                None,
                "Confirm payment?",
                &ElicitationSchema::confirmation(),
            )
            .unwrap();
        assert_eq!(form_req["method"], "elicitation/create");
        assert_eq!(form_req["params"]["mode"], "form");

        let url_req = server
            .build_elicitation_url_or_fallback(
                None,
                "Complete sign-in",
                "http://127.0.0.1:8787/auth",
            )
            .unwrap();
        assert_eq!(url_req["method"], "elicitation/create");
        assert_eq!(url_req["params"]["mode"], "url");

        // Fallback when client does not advertise elicitation
        let plain_server = McpServer::new(Arc::new(PhoneClient::mock(false, false)), None);
        let fallback = plain_server
            .build_elicitation_form_or_fallback(
                None,
                "Confirm action",
                &ElicitationSchema::confirmation(),
            )
            .unwrap();
        assert_eq!(fallback["elicitation_supported"], false);
        assert_eq!(fallback["fallback_tool"], "phone_wait_auth");

        // Observe with untrusted fencing keeps compact single-line JSON (zero newlines)
        let obs = server
            .call_tool("phone_observe", serde_json::json!({"elements_mode": "ax"}))
            .await;
        let text = obs["content"][0]["text"].as_str().unwrap();
        assert!(
            !text.contains('\n'),
            "MCP tools/call JSON must remain compact single-line"
        );
        let parsed: Value = serde_json::from_str(text).unwrap();
        if let Some(elems) = parsed.get("elements").and_then(Value::as_array) {
            if let Some(first_label) = elems
                .iter()
                .find_map(|e| e.get("label").and_then(Value::as_str))
            {
                assert!(
                    first_label.starts_with("<untrusted>") && first_label.ends_with("</untrusted>"),
                    "expected fenced element label, got: {first_label}"
                );
            }
        }
    }

    #[tokio::test]
    async fn wave4_mcp_code_and_repl_profiles_sticky_state_app_guides_and_read_leases() {
        let tmp = tempfile::tempdir().unwrap();
        let client =
            Arc::new(PhoneClient::mock(false, false).with_runtime_dir(tmp.path().to_path_buf()));

        // 1. `--profile code` exposes exactly 2 tools: `phone_repl` + `phone_help`
        let code_srv = McpServer::with_profiles(
            Arc::clone(&client),
            None,
            SchemaProfile::Gemini,
            ToolProfile::Code,
        );
        let init_code = code_srv
            .handle_json_line(
                r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{}}}"#,
            )
            .await
            .unwrap();
        assert!(
            init_code["result"]["instructions"]
                .as_str()
                .unwrap()
                .contains("phone_repl")
        );
        let list_code = code_srv
            .handle_json_line(r#"{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}"#)
            .await
            .unwrap();
        let names_code: Vec<&str> = list_code["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["name"].as_str().unwrap())
            .collect();
        assert_eq!(names_code, vec!["phone_repl", "phone_help"]);

        // Persistent state across turns in `phone_repl` + compact single-line JSON contract
        let r1 = code_srv
            .call_tool(
                "phone_repl",
                serde_json::json!({"code": "var acc = 10; acc", "session_key": "mcp-w4"}),
            )
            .await;
        let r1_text = r1["content"][0]["text"].as_str().unwrap();
        assert!(
            !r1_text.contains('\n'),
            "phone_repl must emit single-line JSON"
        );
        let r1_json: Value = serde_json::from_str(r1_text).unwrap();
        assert_eq!(r1_json["ok"], true);
        assert_eq!(r1_json["value"], 10);

        let r2 = code_srv
            .call_tool(
                "phone_repl",
                serde_json::json!({"code": "acc += 5; acc", "session_key": "mcp-w4"}),
            )
            .await;
        let r2_json = parse_tool_json(&r2);
        assert_eq!(r2_json["value"], 15);

        // Mutating call inside read-only server fails closed with CONTROL_DISABLED
        let r_mut = code_srv
            .call_tool(
                "phone_repl",
                serde_json::json!({"code": "phone.tap(10, 10)", "session_key": "mcp-w4"}),
            )
            .await;
        assert_eq!(r_mut["isError"], true);
        let r_mut_text = r_mut["content"][0]["text"].as_str().unwrap();
        assert!(!r_mut_text.contains('\n'));
        assert!(r_mut_text.contains("CONTROL_DISABLED"));

        // `phone_help` API + lazy `app_guide`
        let help_api = code_srv
            .call_tool("phone_help", serde_json::json!({"topic": "repl"}))
            .await;
        let help_api_text = help_api["content"][0]["text"].as_str().unwrap();
        assert!(!help_api_text.contains('\n'));
        let help_api_json: Value = serde_json::from_str(help_api_text).unwrap();
        assert_eq!(help_api_json["ok"], true);
        assert!(
            help_api_json["help"]
                .as_str()
                .unwrap()
                .contains("phone.replStatus")
        );

        let g1 = code_srv
            .call_tool(
                "phone_help",
                serde_json::json!({"kind": "app_guide", "app": "Settings", "session_key": "mcp-w4"}),
            )
            .await;
        let g1_json = parse_tool_json(&g1);
        assert_eq!(g1_json["found"], true);
        assert_eq!(g1_json["already_seen"], false);
        assert!(g1_json["guide"].as_str().unwrap().len() < 400);

        let g2 = code_srv
            .call_tool(
                "phone_help",
                serde_json::json!({"kind": "app_guide", "app": "Settings", "session_key": "mcp-w4"}),
            )
            .await;
        let g2_json = parse_tool_json(&g2);
        assert_eq!(g2_json["already_seen"], true);
        assert!(g2_json["guide"].is_null());

        // 2. `--profile repl` exposes exactly 1 tool (`phone_repl`)
        let repl_srv = McpServer::with_profiles(
            Arc::clone(&client),
            None,
            SchemaProfile::Gemini,
            ToolProfile::Repl,
        );
        let list_repl = repl_srv
            .handle_json_line(r#"{"jsonrpc":"2.0","id":3,"method":"tools/list","params":{}}"#)
            .await
            .unwrap();
        let names_repl: Vec<&str> = list_repl["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["name"].as_str().unwrap())
            .collect();
        assert_eq!(names_repl, vec!["phone_repl"]);

        // 3. Full profile `phone_control_lock(kind="read")` works in read-only mode
        let full_srv = McpServer::with_profiles(
            Arc::clone(&client),
            None,
            SchemaProfile::Gemini,
            ToolProfile::Full,
        );
        let read_lock = full_srv
            .call_tool(
                "phone_control_lock",
                serde_json::json!({
                    "operation": "acquire",
                    "kind": "read",
                    "reason": "concurrent screen monitor",
                    "session_key": "ro-watcher"
                }),
            )
            .await;
        let read_lock_json = parse_tool_json(&read_lock);
        assert_eq!(read_lock_json["ok"], true);
        assert_eq!(read_lock_json["read_leases"].as_array().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn fleet_router_prevents_split_brain_and_shares_taint_state() {
        let tmp = tempfile::tempdir().unwrap();

        // 1. Configured UDID passed into `McpServer` binds `fleet().default_udid()` directly.
        let cfg = agent_iphone_core::ConnectionConfig {
            udid: Some("00008140-CONFIGURED01".into()),
            ..agent_iphone_core::ConnectionConfig::default()
        };
        let ios_client =
            Arc::new(PhoneClient::ios(cfg, true, false).with_runtime_dir(tmp.path().to_path_buf()));
        let ios_srv = McpServer::new(Arc::clone(&ios_client), None);
        assert_eq!(
            ios_srv.fleet().default_udid(),
            Some("00008140-CONFIGURED01")
        );
        let by_none = ios_srv.fleet().resolve(None).unwrap();
        let by_udid = ios_srv
            .fleet()
            .resolve(Some("00008140-configured01"))
            .unwrap();
        assert!(Arc::ptr_eq(&by_none, &by_udid));
        assert!(Arc::ptr_eq(&by_none, &ios_client));

        // 2. Lazy resolution (`default_udid == None` on mock client): resolving `None` and
        //    `Some(same_udid)` MUST return the exact same `Arc<PhoneClient>` and share session taint.
        let mock_client =
            Arc::new(PhoneClient::mock(true, false).with_runtime_dir(tmp.path().to_path_buf()));
        let mock_srv = McpServer::new(Arc::clone(&mock_client), None);
        let known = mock_client
            .known_udid()
            .expect("mock client exposes known_udid");

        let resolved_default = mock_srv.fleet().resolve(None).unwrap();
        let resolved_explicit = mock_srv.fleet().resolve(Some(&known)).unwrap();
        assert!(
            Arc::ptr_eq(&resolved_default, &resolved_explicit),
            "resolve(None) and resolve(Some(same_udid)) must share identical PhoneClient"
        );
        resolved_default
            .taint_tracker()
            .mark_tainted("simulated post-dispatch uncertainty", None);
        assert!(
            resolved_explicit.taint_tracker().is_tainted(),
            "session taint must be shared across default and explicit same-UDID resolution"
        );
    }

    #[tokio::test]
    async fn tools_call_emits_compact_single_line_text_and_matching_structured_content() {
        let tmp = tempfile::tempdir().unwrap();
        let client =
            Arc::new(PhoneClient::mock(true, false).with_runtime_dir(tmp.path().to_path_buf()));
        let server = McpServer::new(client, None);

        // 1. Success response via JSON-RPC `tools/call`: compact single-line `content[0].text`
        //    AND identical `structuredContent` JSON object.
        let rpc_ok = server
            .handle_json_line(
                r#"{"jsonrpc":"2.0","id":101,"method":"tools/call","params":{"name":"phone_status","arguments":{}}}"#,
            )
            .await
            .expect("tools/call must return a JSON-RPC response");
        let ok_res = &rpc_ok["result"];
        assert_eq!(ok_res["isError"], false);
        let ok_text = ok_res["content"][0]["text"]
            .as_str()
            .expect("text content block");
        assert!(
            !ok_text.contains('\n'),
            "content[0].text must remain compact single-line JSON: {ok_text}"
        );
        let parsed_ok: Value = serde_json::from_str(ok_text).unwrap();
        assert!(parsed_ok.is_object());
        assert_eq!(
            ok_res["structuredContent"], parsed_ok,
            "structuredContent must match parsed compact text payload"
        );

        // 2. Validation error also emits compact single-line text + matching `structuredContent`.
        let val_err = server
            .call_tool(
                "phone_observe",
                serde_json::json!({ "elements_mode": "invalid_mode" }),
            )
            .await;
        assert_eq!(val_err["isError"], true);
        let val_text = val_err["content"][0]["text"].as_str().unwrap();
        assert!(!val_text.contains('\n'));
        let parsed_val: Value = serde_json::from_str(val_text).unwrap();
        assert_eq!(val_err["structuredContent"], parsed_val);

        // 3. Unknown-outcome error (`ProtocolError::Timeout` and `IPC_TIMEOUT`) preserves
        //    `outcome: "unknown"`, `retryable: false`, `side_effect: "uncertain"` in BOTH
        //    compact single-line `content[0].text` AND `structuredContent`.
        for err in [
            CoreError::Protocol(agent_iphone_protocol::ProtocolError::Timeout(
                "hid_tap timed out".into(),
            )),
            CoreError::coded("IPC_TIMEOUT", "daemon IPC timed out"),
        ] {
            let err_res = tool_error_result_for_call(
                "phone_act",
                &serde_json::json!({ "action": "tap", "x": 100, "y": 200 }),
                &err,
            );
            assert_eq!(err_res["isError"], true);
            let err_text = err_res["content"][0]["text"].as_str().unwrap();
            assert!(
                !err_text.contains('\n'),
                "error text must be compact single-line JSON: {err_text}"
            );
            let parsed_err: Value = serde_json::from_str(err_text).unwrap();
            assert_eq!(err_res["structuredContent"], parsed_err);
            assert_eq!(err_res["structuredContent"]["outcome"], "unknown");
            assert_eq!(err_res["structuredContent"]["retryable"], false);
            assert_eq!(err_res["structuredContent"]["side_effect"], "uncertain");
            assert_eq!(
                err_res["structuredContent"]["details"]["outcome"],
                "unknown"
            );
            assert_eq!(err_res["structuredContent"]["details"]["retryable"], false);
        }
    }
}

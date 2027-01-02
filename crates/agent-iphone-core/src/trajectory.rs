//! Strictly opt-in, fail-closed agent trajectory & diagnostic collection ("ultimate mode").
//!
//! # Safety & Privacy Contract
//! - **Disabled by default**: Zero filesystem writes, zero directory creation, and near-zero
//!   runtime overhead unless explicitly enabled via CLI `--trajectory-dir <DIR>` OR **both**
//!   `AGENT_IPHONE_TRAJECTORY_CAPTURE=1` (strict `"1"` or `"true"`) **and**
//!   `AGENT_IPHONE_TRAJECTORY_DIR=<DIR>`.
//! - **Lock-scoped**: Recording begins only when an agent acquires `control_lock` and ends cleanly
//!   when the lock is released, force-released, preempted, halted (`estop`/`paused`), expired, or
//!   the session-owning server process shuts down.
//! - **Fail-open on disk I/O**: Trajectory write failures are logged via `tracing::warn!` and
//!   never fail, interrupt, or taint device actions.
//! - **Redacted & private**: All request/response JSON is scrubbed of secrets/credentials/typed
//!   text/raw `session_key`, giant base64 blobs and data URIs are stripped before regex scanning
//!   (full post-redaction images live in `artifacts/`), and all directories/files use `0700`/`0600`
//!   permissions with symlink & path-traversal refusal.
//! - **Zero-overhead agent thought/prompt preservation**: Never adds required reasoning fields to
//!   MCP tool schemas. Instead passively captures MCP `_meta` (0 LLM tokens) and supports explicit
//!   opt-in host transcript attachment (`attach_agent_transcript`) for Claude Code, Codex CLI,
//!   Antigravity, or generic JSONL logs.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::OsStr;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use chrono::{DateTime, Utc};
use fs2::FileExt;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use crate::error::{CoreError, CoreResult};
use crate::policy::redact_for_logging;

pub const TRAJECTORY_SCHEMA_VERSION: &str = "agent-trajectory/v1";
pub const STITCHED_SCHEMA_VERSION: &str = "agent-trajectory-stitched/v1";
pub const TRAJECTORY_CAPTURE_ENV: &str = "AGENT_IPHONE_TRAJECTORY_CAPTURE";
pub const TRAJECTORY_DIR_ENV: &str = "AGENT_IPHONE_TRAJECTORY_DIR";
pub const TRAJECTORY_TRACE_ID_ENV: &str = "AGENT_IPHONE_TRAJECTORY_TRACE_ID";
pub const TRAJECTORY_DUAL_CAPTURE_ENV: &str = "AGENT_IPHONE_TRAJECTORY_DUAL_CAPTURE";
/// Environment variable overriding cross-session total byte budget for `trajectories/` (`0` disables; default 2 GiB).
pub const TRAJECTORY_MAX_TOTAL_BYTES_ENV: &str = "AGENT_IPHONE_TRAJECTORY_MAX_TOTAL_BYTES";
/// Environment variable overriding cross-session maximum retained session count (`0` disables; default 50).
pub const TRAJECTORY_MAX_SESSIONS_ENV: &str = "AGENT_IPHONE_TRAJECTORY_MAX_SESSIONS";
/// Default cross-session disk retention ceiling (2 GiB).
pub const DEFAULT_TRAJECTORY_MAX_TOTAL_BYTES: u64 = 2 * 1024 * 1024 * 1024;
/// Default cross-session maximum retained session count.
pub const DEFAULT_TRAJECTORY_MAX_SESSIONS: usize = 50;

/// Strictly opt-in (`"1"` or `"true"`, default `false`) background dual-capture toggle.
/// When enabled alongside trajectory capture, AX-only `observe()` frames also run AetherUI
/// ONNX in a detached non-blocking task and write a `0600` sidecar JSON in `artifacts/`.
pub fn trajectory_dual_capture_enabled() -> bool {
    std::env::var(TRAJECTORY_DUAL_CAPTURE_ENV)
        .ok()
        .is_some_and(|v| is_strict_true(&v))
}
pub const MCP_META_PARAM_KEY: &str = "_mcp_meta";
const ACTIVE_SESSIONS_DIR: &str = ".active_sessions";
const MAX_COPIED_MEDIA_BYTES: u64 = 256 * 1024 * 1024;
const MAX_SESSION_ARTIFACT_BYTES: u64 = 512 * 1024 * 1024;
const MAX_SESSION_ARTIFACT_COUNT: u64 = 2000;
const MAX_TRANSCRIPT_BYTES: u64 = 128 * 1024 * 1024;
const MAX_INLINE_BASE64_LEN: usize = 4096;
const TRANSCRIPT_WINDOW_SLACK_MS: u64 = 60_000;

fn is_false(b: &bool) -> bool {
    !*b
}

fn is_zero_u64(v: &u64) -> bool {
    *v == 0
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrajectoryCallContext {
    pub in_outer_step: bool,
    pub source: &'static str,
    pub parent_seq: Option<u64>,
    pub step_id: Option<u64>,
    pub suppress_unchanged_screenshots: bool,
}

impl Default for TrajectoryCallContext {
    fn default() -> Self {
        Self {
            in_outer_step: false,
            source: "direct",
            parent_seq: None,
            step_id: None,
            suppress_unchanged_screenshots: false,
        }
    }
}

/// Optional metadata for the enclosing RPC/MCP/CLI step so lifecycle transitions (such as
/// `control_lock` acquire/release) can preserve peer identity, `_meta`, opened session ownership,
/// and request timing.
#[derive(Debug)]
pub struct TrajectoryCallMeta {
    pub method: String,
    pub source: &'static str,
    pub peer_pid: Option<u32>,
    pub peer_uid: Option<u32>,
    pub mcp_meta: Option<Value>,
    pub request: Value,
    pub started_at: Instant,
    opened_session_id: Mutex<Option<String>>,
}

impl TrajectoryCallMeta {
    pub fn new(
        method: String,
        source: &'static str,
        peer_pid: Option<u32>,
        peer_uid: Option<u32>,
        mcp_meta: Option<Value>,
        request: Value,
        started_at: Instant,
    ) -> Self {
        Self {
            method,
            source,
            peer_pid,
            peer_uid,
            mcp_meta,
            request,
            started_at,
            opened_session_id: Mutex::new(None),
        }
    }

    pub fn set_opened_session_id(&self, session_id: String) {
        *self
            .opened_session_id
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(session_id);
    }

    pub fn opened_session_id(&self) -> Option<String> {
        self.opened_session_id
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }
}

tokio::task_local! {
    pub static TRAJECTORY_CALL_CONTEXT: TrajectoryCallContext;
    pub static TRAJECTORY_CALL_META: Arc<TrajectoryCallMeta>;
}

pub fn current_call_context() -> TrajectoryCallContext {
    TRAJECTORY_CALL_CONTEXT
        .try_with(|ctx| *ctx)
        .unwrap_or_default()
}

pub fn current_call_meta() -> Option<Arc<TrajectoryCallMeta>> {
    TRAJECTORY_CALL_META.try_with(Arc::clone).ok()
}

/// How trajectory capture was explicitly enabled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrajectoryEnableSource {
    CliFlag,
    EnvVars,
    ConfigFile,
}

/// Resolved opt-in configuration for trajectory collection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrajectoryConfig {
    pub root_dir: PathBuf,
    pub source: TrajectoryEnableSource,
}

impl TrajectoryConfig {
    /// Resolve trajectory capture config strictly fail-closed:
    /// 1. Explicit CLI `--trajectory-dir <PATH>` (non-empty) enables capture (preserving non-UTF-8).
    /// 2. Otherwise BOTH `AGENT_IPHONE_TRAJECTORY_CAPTURE` (`"1"` or `"true"`) AND
    ///    non-empty `AGENT_IPHONE_TRAJECTORY_DIR` MUST be set.
    /// 3. In every other case returns `None` (strictly disabled).
    pub fn resolve(cli_dir: Option<&Path>) -> Option<Self> {
        Self::resolve_with_config(cli_dir, false, None)
    }

    /// Resolve trajectory capture config with optional persistent `config.toml` defaults:
    /// 1. Explicit CLI `--trajectory-dir <PATH>` always wins (`CliFlag`).
    /// 2. Explicit `AGENT_IPHONE_TRAJECTORY_CAPTURE` env var (when present) wins over `config.toml`:
    ///    - If non-true (e.g. `"0"` or `"false"`), capture is strictly disabled even if `config.toml` enabled it.
    ///    - If `"1"` or `"true"`, requires non-empty `AGENT_IPHONE_TRAJECTORY_DIR` (or `config_dir` fallback).
    /// 3. When env var is unset, persistent `config.toml` (`config_capture == true` AND non-empty `config_dir`) enables capture (`ConfigFile`).
    /// 4. Otherwise returns `None` (strictly disabled).
    pub fn resolve_with_config(
        cli_dir: Option<&Path>,
        config_capture: bool,
        config_dir: Option<&Path>,
    ) -> Option<Self> {
        if let Some(dir) = cli_dir {
            return normalize_cli_path(dir).map(|root_dir| Self {
                root_dir,
                source: TrajectoryEnableSource::CliFlag,
            });
        }
        if let Ok(flag_raw) = std::env::var(TRAJECTORY_CAPTURE_ENV) {
            if !is_strict_true(&flag_raw) {
                return None;
            }
            if let Some(dir_os) = std::env::var_os(TRAJECTORY_DIR_ENV) {
                let dir_path = normalize_cli_path(Path::new(&dir_os))?;
                return Some(Self {
                    root_dir: dir_path,
                    source: TrajectoryEnableSource::EnvVars,
                });
            }
            if let Some(dir) = config_dir {
                let dir_path = normalize_cli_path(dir)?;
                return Some(Self {
                    root_dir: dir_path,
                    source: TrajectoryEnableSource::EnvVars,
                });
            }
            return None;
        }
        if config_capture {
            let dir = config_dir?;
            let dir_path = normalize_cli_path(dir)?;
            return Some(Self {
                root_dir: dir_path,
                source: TrajectoryEnableSource::ConfigFile,
            });
        }
        None
    }

    pub fn from_env() -> Option<Self> {
        Self::resolve(None)
    }

    pub fn explicit_dir(dir: PathBuf) -> Option<Self> {
        normalize_cli_path(&dir).map(|root_dir| Self {
            root_dir,
            source: TrajectoryEnableSource::CliFlag,
        })
    }

    pub fn resolve_with_env<F>(cli_dir: Option<&Path>, env_get: F) -> Option<Self>
    where
        F: Fn(&str) -> Option<String>,
    {
        Self::resolve_with_env_and_config(cli_dir, env_get, false, None)
    }

    pub fn resolve_with_env_and_config<F>(
        cli_dir: Option<&Path>,
        env_get: F,
        config_capture: bool,
        config_dir: Option<&Path>,
    ) -> Option<Self>
    where
        F: Fn(&str) -> Option<String>,
    {
        if let Some(dir) = cli_dir {
            return normalize_cli_path(dir).map(|root_dir| Self {
                root_dir,
                source: TrajectoryEnableSource::CliFlag,
            });
        }

        if let Some(flag_raw) = env_get(TRAJECTORY_CAPTURE_ENV) {
            if !is_strict_true(&flag_raw) {
                return None;
            }
            if let Some(dir_raw) = env_get(TRAJECTORY_DIR_ENV) {
                let root_dir = normalize_cli_path(Path::new(&dir_raw))?;
                return Some(Self {
                    root_dir,
                    source: TrajectoryEnableSource::EnvVars,
                });
            }
            if let Some(dir) = config_dir {
                let root_dir = normalize_cli_path(dir)?;
                return Some(Self {
                    root_dir,
                    source: TrajectoryEnableSource::EnvVars,
                });
            }
            return None;
        }
        if config_capture {
            let dir = config_dir?;
            let root_dir = normalize_cli_path(dir)?;
            return Some(Self {
                root_dir,
                source: TrajectoryEnableSource::ConfigFile,
            });
        }
        None
    }

    /// Suppress implicit `config.toml` trajectory capture on mock devices (`--mock` or `MOCK-*`
    /// UDID) so smoke/CI runs do not pollute the user's default trajectory store. Explicit CLI
    /// `--trajectory-dir` (`CliFlag`) and `AGENT_IPHONE_TRAJECTORY_CAPTURE` +
    /// `AGENT_IPHONE_TRAJECTORY_DIR` (`EnvVars`) overrides remain enabled.
    pub fn filter_for_device(self, is_mock: bool, device_id: Option<&str>) -> Option<Self> {
        let looks_mock_udid = device_id
            .map(str::trim)
            .is_some_and(|id| id.to_ascii_uppercase().starts_with("MOCK-"));
        if (is_mock || looks_mock_udid) && self.source == TrajectoryEnableSource::ConfigFile {
            return None;
        }
        Some(self)
    }
}

fn normalize_cli_path(dir: &Path) -> Option<PathBuf> {
    if dir.as_os_str().is_empty() {
        return None;
    }
    let trimmed_path = if let Some(s) = dir.to_str() {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return None;
        }
        PathBuf::from(trimmed)
    } else {
        dir.to_path_buf()
    };
    Some(absolutize_lexical(&trimmed_path))
}

fn absolutize_lexical(path: &Path) -> PathBuf {
    let base = if path.is_absolute() {
        path.to_path_buf()
    } else if let Ok(cwd) = std::env::current_dir() {
        cwd.join(path)
    } else {
        path.to_path_buf()
    };
    let mut normalized = PathBuf::new();
    for comp in base.components() {
        match comp {
            Component::CurDir => {}
            other => normalized.push(other.as_os_str()),
        }
    }
    if normalized.as_os_str().is_empty() {
        base
    } else {
        normalized
    }
}

pub fn is_strict_true(raw: &str) -> bool {
    matches!(raw.trim().to_ascii_lowercase().as_str(), "1" | "true")
}

/// Snapshot of the currently active control lock (contains only public/hashed identity).
#[derive(Debug, Clone, PartialEq)]
pub struct TrajectoryLockSnapshot {
    pub owner: String,
    pub owner_hash: String,
    pub reason: String,
    pub control_epoch: u64,
    pub expires_at_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrajectoryLockInfo {
    pub owner: String,
    pub owner_hash: String,
    pub reason: String,
    pub control_epoch: u64,
    pub acquired_at_ms: u64,
    pub acquired_at_utc: String,
    pub expires_at_ms: u64,
    pub renew_count: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ended_at_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ended_at_utc: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub end_reason: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TrajectoryDeviceMetadata {
    pub device_kind: Option<String>,
    pub form_factor: Option<String>,
    pub device_model: Option<String>,
    pub os_version: Option<String>,
    pub locale: Option<String>,
}

fn infer_default_device_kind(platform: &str, mock: bool, device_id: Option<&str>) -> String {
    if mock || platform.eq_ignore_ascii_case("mock") {
        return "mock".to_string();
    }
    match platform.to_ascii_lowercase().as_str() {
        "x86sim" => "x86sim".to_string(),
        "ios_simulator" | "simulator" => "simulator".to_string(),
        "android" => {
            if device_id.is_some_and(|id| {
                id.starts_with("emulator-")
                    || id.starts_with("127.0.0.1:")
                    || id.starts_with("localhost:")
            }) {
                "emulator".to_string()
            } else {
                "real_device".to_string()
            }
        }
        _ => "real_device".to_string(),
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TrajectoryEnvironment {
    pub runtime_mode: String,
    pub allow_control: bool,
    pub dry_run: bool,
    pub mock: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device_kind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub form_factor: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub os_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub locale: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub correlation_hints: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub session_mcp_meta: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TrajectorySummary {
    pub step_count: u64,
    pub error_count: u64,
    pub artifact_count: u64,
    pub screenshot_count: u64,
    pub ax_snapshot_count: u64,
    pub total_duration_ms: u64,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub deduplicated_screenshot_count: u64,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub deduplicated_ax_count: u64,
    #[serde(default, skip_serializing_if = "is_false")]
    pub budget_exceeded: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TrajectoryAnnotations {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user_prompt: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub final_result: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub tainted: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub taint_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub redacted_steps: Vec<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttachedTranscriptRecord {
    pub agent: String,
    pub source_filename: String,
    pub stored_path: String,
    pub stitched_path: String,
    pub attached_at_utc: String,
    pub turn_count: usize,
    pub thinking_count: usize,
    pub tool_call_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrajectoryManifest {
    pub schema_version: String,
    pub session_id: String,
    pub tool: String,
    pub tool_version: String,
    pub platform: String,
    pub host_os: String,
    pub host_arch: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device_id: Option<String>,
    pub mode: String,
    pub status: String,
    pub lock: TrajectoryLockInfo,
    pub environment: TrajectoryEnvironment,
    pub summary: TrajectorySummary,
    #[serde(default)]
    pub annotations: TrajectoryAnnotations,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attached_transcripts: Vec<AttachedTranscriptRecord>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrajectoryArtifactRef {
    pub kind: String,
    pub path: String,
    pub mime_type: String,
    pub sha256: String,
    pub bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrajectoryStep {
    pub seq: u64,
    pub ts_ms: u64,
    pub ts_utc: String,
    pub duration_ms: u64,
    pub source: String,
    pub method: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent_seq: Option<u64>,
    pub control_epoch: u64,
    pub owner: String,
    pub owner_hash: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peer_pid: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peer_uid: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mcp_meta: Option<Value>,
    pub request: Value,
    pub ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub outcome: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error_code: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error_message: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub observation_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pre_observation_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub post_observation_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub foreground_app: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub flag_secure: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resolved_target: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub action_feedback: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub screen_changed: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub screen_dhash_distance: Option<u8>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub timing_ms: BTreeMap<String, u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response: Option<Value>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub artifacts: Vec<TrajectoryArtifactRef>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrajectoryStatus {
    pub enabled: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<TrajectoryEnableSource>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub root_dir: Option<String>,
    pub active: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_session_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_session_dir: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub step_count: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub artifact_count: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ActivePointer {
    session_id: String,
    session_dir: String,
    device_id: Option<String>,
    owner_hash: String,
    control_epoch: u64,
    expires_at_ms: u64,
}

pub struct StepToken {
    started_at: Instant,
    parent_seq: Option<u64>,
    step_id: u64,
    session_id: String,
    source: String,
    collector: Option<Arc<Mutex<CollectorState>>>,
    finished: bool,
}

impl std::fmt::Debug for StepToken {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StepToken")
            .field("step_id", &self.step_id)
            .field("session_id", &self.session_id)
            .field("source", &self.source)
            .field("parent_seq", &self.parent_seq)
            .finish()
    }
}

impl StepToken {
    pub fn step_id(&self) -> u64 {
        self.step_id
    }

    pub fn session_id(&self) -> &str {
        &self.session_id
    }
}

impl Drop for StepToken {
    fn drop(&mut self) {
        if self.finished {
            return;
        }
        if let Some(ref inner) = self.collector {
            let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(active) = guard.active.as_mut()
                && active.manifest.session_id == self.session_id
            {
                active.pending_artifacts.remove(&self.step_id);
                active.pending_telemetry.remove(&self.step_id);
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct StepRecordInput {
    pub method: String,
    pub peer_pid: Option<u32>,
    pub peer_uid: Option<u32>,
    pub mcp_meta: Option<Value>,
    pub request: Value,
    pub ok: bool,
    pub error_code: Option<String>,
    pub error_message: Option<String>,
    pub response: Option<Value>,
}

#[derive(Debug, Clone, Default)]
struct PendingStepTelemetry {
    timing_ms: BTreeMap<String, u64>,
    resolved_target: Option<Value>,
    action_feedback: Option<Value>,
    pre_observation_id: Option<String>,
    foreground_app: Option<String>,
    screen_changed: Option<bool>,
    screen_dhash_distance: Option<u8>,
}

struct ActiveSession {
    session_dir: PathBuf,
    manifest: TrajectoryManifest,
    next_seq: u64,
    next_artifact_seq: u64,
    pending_artifacts: HashMap<u64, Vec<TrajectoryArtifactRef>>,
    pending_telemetry: HashMap<u64, PendingStepTelemetry>,
    total_artifact_bytes: u64,
    reserved_artifact_count: u64,
    last_screenshot_sha256: Option<String>,
    last_screenshot_path: Option<String>,
    last_screenshot_dhash: Option<u64>,
    last_observation_id: Option<String>,
    last_ax_sha256: Option<String>,
    pending_dedup_screenshot: u64,
    pending_dedup_ax: u64,
}

struct CollectorState {
    config: TrajectoryConfig,
    tool: &'static str,
    tool_version: &'static str,
    platform: &'static str,
    device_id: Option<String>,
    device_meta: TrajectoryDeviceMetadata,
    runtime_mode: &'static str,
    allow_control: bool,
    dry_run: bool,
    mock: bool,
    dual_capture_default: bool,
    next_step_id: u64,
    active: Option<ActiveSession>,
}

/// Thread-safe, cheaply cloneable trajectory collector.
///
/// When disabled (`inner == None`), all operations are immediate no-ops with zero disk I/O.
#[derive(Clone)]
pub struct TrajectoryCollector {
    inner: Option<Arc<Mutex<CollectorState>>>,
}

impl std::fmt::Debug for TrajectoryCollector {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TrajectoryCollector")
            .field("enabled", &self.inner.is_some())
            .finish()
    }
}

impl TrajectoryCollector {
    pub fn disabled() -> Self {
        Self { inner: None }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        config: Option<TrajectoryConfig>,
        tool: &'static str,
        tool_version: &'static str,
        platform: &'static str,
        device_id: Option<String>,
        runtime_mode: &'static str,
        allow_control: bool,
        dry_run: bool,
        mock: bool,
    ) -> Self {
        let Some(cfg) = config else {
            return Self::disabled();
        };
        Self {
            inner: Some(Arc::new(Mutex::new(CollectorState {
                config: cfg,
                tool,
                tool_version,
                platform,
                device_id: sanitize_opt_str(device_id),
                device_meta: TrajectoryDeviceMetadata::default(),
                runtime_mode,
                allow_control,
                dry_run,
                mock,
                dual_capture_default: false,
                next_step_id: 1,
                active: None,
            }))),
        }
    }

    /// Set the persistent config default for background dual capture (explicit env var
    /// `AGENT_IPHONE_TRAJECTORY_DUAL_CAPTURE` still takes precedence).
    pub fn with_dual_capture(self, enabled: bool) -> Self {
        if let Some(ref inner) = self.inner {
            inner
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .dual_capture_default = enabled;
        }
        self
    }

    /// Whether background dual capture is active for this collector: explicit env var
    /// `AGENT_IPHONE_TRAJECTORY_DUAL_CAPTURE` wins (including `"0"`/`"false"` to disable),
    /// otherwise falls back to `dual_capture_default` from persistent config.
    pub fn dual_capture_enabled(&self) -> bool {
        let Some(inner) = &self.inner else {
            return false;
        };
        if let Ok(raw) = std::env::var(TRAJECTORY_DUAL_CAPTURE_ENV) {
            return is_strict_true(&raw);
        }
        inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .dual_capture_default
    }

    /// Derive a per-device collector sharing the same opt-in config (never inheriting parent `device_id`).
    pub fn for_device(&self, device_id: Option<String>) -> Self {
        let Some(inner) = &self.inner else {
            return Self::disabled();
        };
        let guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        Self::new(
            Some(guard.config.clone()),
            guard.tool,
            guard.tool_version,
            guard.platform,
            device_id,
            guard.runtime_mode,
            guard.allow_control,
            guard.dry_run,
            guard.mock,
        )
        .with_dual_capture(guard.dual_capture_default)
    }

    /// Derive a per-device collector with explicit device platform and mock flag (used by fleet routing).
    pub fn for_device_with_runtime(
        &self,
        device_id: Option<String>,
        platform: &'static str,
        mock: bool,
    ) -> Self {
        let Some(inner) = &self.inner else {
            return Self::disabled();
        };
        let guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        let filtered_cfg = guard
            .config
            .clone()
            .filter_for_device(mock, device_id.as_deref());
        Self::new(
            filtered_cfg,
            guard.tool,
            guard.tool_version,
            platform,
            device_id,
            guard.runtime_mode,
            guard.allow_control,
            guard.dry_run,
            mock,
        )
        .with_dual_capture(guard.dual_capture_default)
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.inner.is_some()
    }

    pub fn is_active(&self) -> bool {
        let Some(inner) = &self.inner else {
            return false;
        };
        inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .active
            .is_some()
    }

    pub fn active_session_dir(&self) -> Option<PathBuf> {
        let inner = self.inner.as_ref()?;
        let guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.active.as_ref().map(|a| a.session_dir.clone())
    }

    pub fn active_session_id(&self) -> Option<String> {
        let inner = self.inner.as_ref()?;
        let guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.active.as_ref().map(|a| a.manifest.session_id.clone())
    }

    /// Update device classification and hardware/OS metadata on both the collector and any active
    /// session manifest (`device_kind`, `form_factor`, `device_model`, `os_version`, `locale`).
    pub fn update_device_environment(&self, meta: TrajectoryDeviceMetadata) {
        let Some(inner) = &self.inner else {
            return;
        };
        let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(v) = sanitize_opt_str(meta.device_kind) {
            guard.device_meta.device_kind = Some(v);
        }
        if let Some(v) = sanitize_opt_str(meta.form_factor) {
            guard.device_meta.form_factor = Some(v);
        }
        if let Some(v) = sanitize_opt_str(meta.device_model) {
            guard.device_meta.device_model = Some(v);
        }
        if let Some(v) = sanitize_opt_str(meta.os_version) {
            guard.device_meta.os_version = Some(v);
        }
        if let Some(v) = sanitize_opt_str(meta.locale) {
            guard.device_meta.locale = Some(v);
        }
        let dm = guard.device_meta.clone();
        if let Some(active) = guard.active.as_mut() {
            let _file_lock = acquire_session_file_lock(&active.session_dir);
            refresh_manifest_from_disk_locked(active);
            let mut changed = false;
            let env = &mut active.manifest.environment;
            if dm.device_kind.is_some() && env.device_kind != dm.device_kind {
                env.device_kind = dm.device_kind;
                changed = true;
            }
            if dm.form_factor.is_some() && env.form_factor != dm.form_factor {
                env.form_factor = dm.form_factor;
                changed = true;
            }
            if dm.device_model.is_some() && env.device_model != dm.device_model {
                env.device_model = dm.device_model;
                changed = true;
            }
            if dm.os_version.is_some() && env.os_version != dm.os_version {
                env.os_version = dm.os_version;
                changed = true;
            }
            if dm.locale.is_some() && env.locale != dm.locale {
                env.locale = dm.locale;
                changed = true;
            }
            if changed {
                let _ = write_manifest_atomic(&active.session_dir, &active.manifest);
            }
        }
    }

    /// Record structured action outcome feedback (`action_feedback`) onto the current step
    /// for offline grounding / interactability supervision.
    pub fn stage_action_feedback(&self, feedback: Value) {
        let ctx = current_call_context();
        let Some(step_id) = ctx.step_id else {
            return;
        };
        let Some(inner) = &self.inner else {
            return;
        };
        let redacted = redact_trajectory_value(&feedback);
        let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(active) = guard.active.as_mut() {
            active
                .pending_telemetry
                .entry(step_id)
                .or_default()
                .action_feedback = Some(redacted);
        }
    }

    pub fn root_dir(&self) -> Option<PathBuf> {
        let inner = self.inner.as_ref()?;
        Some(
            inner
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .config
                .root_dir
                .clone(),
        )
    }

    pub fn set_device_id(&self, device_id: Option<String>) {
        let Some(inner) = &self.inner else {
            return;
        };
        let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        let Some(clean) = sanitize_opt_str(device_id) else {
            return;
        };
        if clean == "default" {
            return;
        }
        let old_dev = guard.device_id.clone();
        if old_dev.as_deref() == Some(clean.as_str()) {
            return;
        }
        let should_update = old_dev.is_none() || old_dev.as_deref() == Some("default");
        if should_update {
            guard.device_id = Some(clean.clone());
        }
        let root_dir = guard.config.root_dir.clone();
        let new_dev = guard.device_id.clone();
        if let Some(active) = guard.active.as_mut() {
            let mut changed = false;
            if active.manifest.device_id.is_none()
                || active.manifest.device_id.as_deref() == Some("default")
            {
                let _file_lock = acquire_session_file_lock(&active.session_dir);
                refresh_manifest_from_disk_locked(active);
                if active.manifest.device_id.is_none()
                    || active.manifest.device_id.as_deref() == Some("default")
                {
                    active.manifest.device_id = Some(clean);
                    changed = true;
                }
                if changed {
                    let _ = write_manifest_atomic(&active.session_dir, &active.manifest);
                }
            }
            if should_update && old_dev != new_dev {
                let _ = write_active_pointer(&root_dir, &new_dev, active);
                let _ = remove_active_pointer(&root_dir, &old_dev);
            }
        }
    }

    pub fn status(&self) -> TrajectoryStatus {
        let Some(inner) = &self.inner else {
            return TrajectoryStatus {
                enabled: false,
                source: None,
                root_dir: None,
                active: false,
                active_session_id: None,
                active_session_dir: None,
                step_count: None,
                artifact_count: None,
            };
        };
        let guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        TrajectoryStatus {
            enabled: true,
            source: Some(guard.config.source),
            root_dir: Some(guard.config.root_dir.display().to_string()),
            active: guard.active.is_some(),
            active_session_id: guard.active.as_ref().map(|a| a.manifest.session_id.clone()),
            active_session_dir: guard
                .active
                .as_ref()
                .map(|a| a.session_dir.display().to_string()),
            step_count: guard.active.as_ref().map(|a| a.manifest.summary.step_count),
            artifact_count: guard
                .active
                .as_ref()
                .map(|a| a.manifest.summary.artifact_count),
        }
    }

    /// Start a new lock-scoped trajectory session (or renew if the same owner already holds the
    /// active session). Fail-open on any I/O error.
    pub fn on_lock_acquired(&self, lease: &TrajectoryLockSnapshot, source: &str) {
        self.on_lock_acquired_with_prev(lease, None, source);
    }

    /// Start a new lock-scoped trajectory session or renew an active same-owner session when
    /// `ControlLock::change("acquire", ...)` bumped `control_epoch` from `prev_lease.control_epoch`
    /// to `lease.control_epoch`.
    pub fn on_lock_acquired_with_prev(
        &self,
        lease: &TrajectoryLockSnapshot,
        prev_lease: Option<&TrajectoryLockSnapshot>,
        source: &str,
    ) {
        let Some(inner) = &self.inner else {
            return;
        };
        let call_meta = current_call_meta();
        let in_outer_rpc = call_meta.is_some();
        let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        let now_ms = now_epoch_ms();

        let renewal_prev_epoch = prev_lease
            .filter(|prev| {
                prev.owner_hash == lease.owner_hash
                    && lease.control_epoch <= prev.control_epoch.saturating_add(1)
            })
            .map(|prev| prev.control_epoch);

        if guard.active.is_none() {
            try_reattach_from_pointer(&mut guard, Some(lease));
            if guard.active.is_none()
                && let Some(prev_ep) = renewal_prev_epoch
            {
                try_reattach_from_pointer_exact(&mut guard, &lease.owner_hash, prev_ep);
            }
        }

        let root_dir = guard.config.root_dir.clone();
        let device_id = guard.device_id.clone();

        if let Some(active) = guard.active.as_mut() {
            let same_owner = active.manifest.lock.owner_hash == lease.owner_hash;
            let same_or_renewed_epoch = active.manifest.lock.control_epoch == lease.control_epoch
                || renewal_prev_epoch == Some(active.manifest.lock.control_epoch);
            let not_expired = now_ms <= active.manifest.lock.expires_at_ms.saturating_add(1_000);
            if same_owner && same_or_renewed_epoch && not_expired {
                {
                    let _file_lock = acquire_session_file_lock(&active.session_dir);
                    refresh_manifest_from_disk_locked(active);
                    active.manifest.lock.control_epoch = lease.control_epoch;
                    active.manifest.lock.expires_at_ms = lease.expires_at_ms;
                    active.manifest.lock.renew_count =
                        active.manifest.lock.renew_count.saturating_add(1);
                    if !lease.reason.trim().is_empty() {
                        active.manifest.lock.reason = redact_trajectory_text(&lease.reason);
                    }
                    let _ = write_manifest_atomic(&active.session_dir, &active.manifest);
                    let _ = write_active_pointer(&root_dir, &device_id, active);
                    if !in_outer_rpc {
                        append_lifecycle_event_locked(
                            active,
                            source,
                            "control_lock_renew",
                            json!({
                                "owner": redact_trajectory_text(&lease.owner),
                                "control_epoch": lease.control_epoch,
                                "expires_at_ms": lease.expires_at_ms,
                            }),
                            None,
                        );
                    }
                }
                if let Some(ref cm) = call_meta {
                    cm.set_opened_session_id(active.manifest.session_id.clone());
                }
                return;
            }
            finalize_active_session(&mut guard, "preempted", "completed", None);
        }

        match open_new_session(&mut guard, lease, source, !in_outer_rpc) {
            Ok(()) => {
                if let Some(ref cm) = call_meta
                    && let Some(ref active) = guard.active
                {
                    cm.set_opened_session_id(active.manifest.session_id.clone());
                }
            }
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    "trajectory collector failed to open session directory (continuing fail-open)"
                );
            }
        }
    }

    /// Sync an in-place sliding lease renewal (e.g. `LeaseMode::Auto` TTL slide) into the
    /// active trajectory session manifest and `.active_sessions` pointer without emitting a
    /// duplicate lifecycle event (the enclosing RPC step is already recorded).
    pub fn on_lock_renewed(&self, lease: &TrajectoryLockSnapshot) {
        let Some(inner) = &self.inner else {
            return;
        };
        let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        if guard.active.is_none() {
            try_reattach_from_pointer(&mut guard, Some(lease));
        }
        let root_dir = guard.config.root_dir.clone();
        let device_id = guard.device_id.clone();
        if let Some(active) = guard.active.as_mut()
            && active.manifest.lock.owner_hash == lease.owner_hash
            && active.manifest.lock.control_epoch == lease.control_epoch
            && lease.expires_at_ms > active.manifest.lock.expires_at_ms
        {
            let _file_lock = acquire_session_file_lock(&active.session_dir);
            refresh_manifest_from_disk_locked(active);
            if lease.expires_at_ms > active.manifest.lock.expires_at_ms {
                active.manifest.lock.expires_at_ms = lease.expires_at_ms;
                active.manifest.lock.renew_count =
                    active.manifest.lock.renew_count.saturating_add(1);
                let _ = write_manifest_atomic(&active.session_dir, &active.manifest);
                let _ = write_active_pointer(&root_dir, &device_id, active);
            }
        }
    }

    /// Record a structured sub-phase latency measurement (milliseconds) onto the current step.
    pub fn stage_step_timing(&self, phase: &str, duration_ms: u64) {
        let ctx = current_call_context();
        let Some(step_id) = ctx.step_id else {
            return;
        };
        self.stage_step_timing_for_step(step_id, phase, duration_ms);
    }

    pub fn stage_step_timing_for_step(&self, step_id: u64, phase: &str, duration_ms: u64) {
        let Some(inner) = &self.inner else {
            return;
        };
        let key = phase.trim();
        if key.is_empty() {
            return;
        }
        let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(active) = guard.active.as_mut() {
            let entry = active
                .pending_telemetry
                .entry(step_id)
                .or_default()
                .timing_ms
                .entry(key.to_string())
                .or_insert(0);
            *entry = entry.saturating_add(duration_ms);
        }
    }

    /// Record the resolved target metadata (e.g. `@e8` label, bounds, pixel coords, HID coords)
    /// onto the current step for offline semantic-failure analysis.
    pub fn stage_resolved_target(&self, target: Value) {
        let ctx = current_call_context();
        let Some(step_id) = ctx.step_id else {
            return;
        };
        self.stage_resolved_target_for_step(step_id, target);
    }

    pub fn stage_resolved_target_for_step(&self, step_id: u64, target: Value) {
        let Some(inner) = &self.inner else {
            return;
        };
        let redacted = redact_trajectory_value(&target);
        let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(active) = guard.active.as_mut() {
            active
                .pending_telemetry
                .entry(step_id)
                .or_default()
                .resolved_target = Some(redacted);
        }
    }

    /// Record the pre-action observation ID onto the current step.
    pub fn stage_pre_observation_id(&self, obs_id: impl Into<String>) {
        let ctx = current_call_context();
        let Some(step_id) = ctx.step_id else {
            return;
        };
        let Some(inner) = &self.inner else {
            return;
        };
        let clean = obs_id.into();
        if clean.trim().is_empty() {
            return;
        }
        let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(active) = guard.active.as_mut() {
            active
                .pending_telemetry
                .entry(step_id)
                .or_default()
                .pre_observation_id = Some(clean);
        }
    }

    /// Record the best-known foreground app bundle/package onto the current step.
    pub fn stage_foreground_app(&self, app: impl Into<String>) {
        let ctx = current_call_context();
        let Some(step_id) = ctx.step_id else {
            return;
        };
        let Some(inner) = &self.inner else {
            return;
        };
        let clean = app.into();
        let trimmed = clean.trim();
        if trimmed.is_empty() {
            return;
        }
        let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(active) = guard.active.as_mut() {
            active
                .pending_telemetry
                .entry(step_id)
                .or_default()
                .foreground_app = Some(trimmed.to_string());
        }
    }

    /// Finalize the active trajectory session unconditionally (e.g. E-STOP or manual pause).
    ///
    /// Scoped strictly to this collector's own device pointer (`default.json` when `device_id` is
    /// `None`, or `<device_id>.json` when set) so ending a default client's lock never finalizes
    /// active trajectories belonging to other devices in a multi-device fleet.
    pub fn on_lock_ended(&self, end_reason: &str, status: &str) {
        let Some(inner) = &self.inner else {
            return;
        };
        let call_meta = current_call_meta();
        let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        if guard.active.is_some() {
            finalize_active_session(&mut guard, end_reason, status, call_meta.as_deref());
            return;
        }
        if let Some(ptr) = read_active_pointer(&guard.config.root_dir, &guard.device_id) {
            let orig_device_id = guard.device_id.clone();
            let ptr_session_id = ptr.session_id.clone();
            reattach_from_validated_pointer(&mut guard, &ptr);
            if guard.active.is_some() {
                finalize_active_session(&mut guard, end_reason, status, call_meta.as_deref());
                let _ = remove_active_pointer_if_matching(
                    &guard.config.root_dir,
                    &orig_device_id,
                    &ptr_session_id,
                );
            }
            guard.device_id = orig_device_id;
        }
    }

    /// Race-safe lock finalization for release/force-release: only finalizes if the active session
    /// matches `expected_owner_hash` and `control_epoch <= expected_epoch`, preventing a FIFO lock
    /// handoff from killing an incoming waiter's newly opened session.
    pub fn on_lock_ended_for(
        &self,
        expected_owner_hash: &str,
        expected_epoch: u64,
        end_reason: &str,
        status: &str,
    ) {
        let Some(inner) = &self.inner else {
            return;
        };
        let call_meta = current_call_meta();
        let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        if guard.active.is_none() {
            try_reattach_from_pointer_matching(&mut guard, expected_owner_hash, expected_epoch);
        }
        let matches = guard.active.as_ref().is_some_and(|a| {
            a.manifest.lock.owner_hash == expected_owner_hash
                && a.manifest.lock.control_epoch <= expected_epoch
        });
        if matches {
            finalize_active_session(&mut guard, end_reason, status, call_meta.as_deref());
        }
    }

    /// Discard an empty (0-step) active trajectory session matching `(expected_owner_hash,
    /// expected_epoch)` on preflight rollback so rejected cold calls leave zero junk session
    /// folders on disk and never disturb another session or device.
    pub fn discard_empty_or_end_for(
        &self,
        expected_owner_hash: &str,
        expected_epoch: u64,
        end_reason: &str,
        status: &str,
    ) {
        let Some(inner) = &self.inner else {
            return;
        };
        let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        let matches = guard.active.as_ref().is_some_and(|a| {
            a.manifest.lock.owner_hash == expected_owner_hash
                && a.manifest.lock.control_epoch == expected_epoch
        });
        if !matches {
            return;
        }
        let is_empty = guard
            .active
            .as_ref()
            .is_some_and(|a| a.manifest.summary.step_count == 0);
        if is_empty {
            if let Some(active) = guard.active.take() {
                let _ = remove_active_pointer(&guard.config.root_dir, &guard.device_id);
                let _ = fs::remove_dir_all(&active.session_dir);
            }
        } else {
            finalize_active_session(&mut guard, end_reason, status, None);
        }
    }

    /// Finalize ONLY an in-memory active session owned by this long-lived process on shutdown.
    /// Never reattaches from `.active_sessions` on disk so short-lived CLI commands cannot kill
    /// a multi-process `--no-daemon` session or a live daemon's session.
    pub fn on_process_shutdown(&self) {
        let Some(inner) = &self.inner else {
            return;
        };
        let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        if guard.active.is_some() {
            finalize_active_session(&mut guard, "shutdown", "interrupted", None);
        }
    }

    /// Check whether an active trajectory session's lock has expired, been released externally,
    /// been preempted, or been halted (`estop` / `paused`).
    pub fn check_lease_expiry(
        &self,
        current_lease: Option<&TrajectoryLockSnapshot>,
        halted_reason: Option<&str>,
    ) {
        let Some(inner) = &self.inner else {
            return;
        };
        let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        sync_state_locked(&mut guard, current_lease, halted_reason, true);
    }

    pub fn sync_with_lease(
        &self,
        current_lease: Option<&TrajectoryLockSnapshot>,
        halted_reason: Option<&str>,
    ) {
        let Some(inner) = &self.inner else {
            return;
        };
        let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        sync_state_locked(&mut guard, current_lease, halted_reason, false);
    }

    pub fn current_next_seq(&self) -> Option<u64> {
        let inner = self.inner.as_ref()?;
        let guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.active.as_ref().map(|a| a.next_seq)
    }

    pub fn begin_step(
        &self,
        source: &str,
        parent_seq: Option<u64>,
        current_lease: Option<&TrajectoryLockSnapshot>,
    ) -> Option<StepToken> {
        let inner = self.inner.as_ref()?;
        let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        if guard.active.is_none()
            && let Some(lease) = current_lease
        {
            try_reattach_from_pointer(&mut guard, Some(lease));
        }
        let session_id = guard.active.as_ref()?.manifest.session_id.clone();
        let step_id = guard.next_step_id;
        guard.next_step_id = guard.next_step_id.saturating_add(1);
        Some(StepToken {
            started_at: Instant::now(),
            parent_seq,
            step_id,
            session_id,
            source: source.to_string(),
            collector: Some(Arc::clone(inner)),
            finished: false,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn stage_artifact(
        &self,
        kind: &str,
        label: &str,
        ext: &str,
        mime_type: &str,
        bytes: &[u8],
        width: Option<u32>,
        height: Option<u32>,
    ) -> Option<String> {
        self.stage_artifact_with_dhash(kind, label, ext, mime_type, bytes, width, height, None)
    }

    /// Stage an artifact onto the current step, reusing a precomputed 64-bit perceptual dHash
    /// for screenshot frames so `stage_artifact` avoids re-decoding the encoded PNG/JPEG bytes.
    /// Returns the relative artifact path (e.g. `"artifacts/art-0001-xxxx-observe.png"`) when
    /// staged or deduplicated against an existing screenshot.
    #[allow(clippy::too_many_arguments)]
    pub fn stage_artifact_with_dhash(
        &self,
        kind: &str,
        label: &str,
        ext: &str,
        mime_type: &str,
        bytes: &[u8],
        width: Option<u32>,
        height: Option<u32>,
        precomputed_dhash: Option<u64>,
    ) -> Option<String> {
        let ctx = current_call_context();
        let step_id = ctx.step_id?;
        self.stage_artifact_for_step_with_dedup_key(
            step_id,
            ctx.suppress_unchanged_screenshots,
            kind,
            label,
            ext,
            mime_type,
            bytes,
            width,
            height,
            None,
            precomputed_dhash,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn stage_artifact_for_step(
        &self,
        step_id: u64,
        suppress_unchanged_screenshots: bool,
        kind: &str,
        label: &str,
        ext: &str,
        mime_type: &str,
        bytes: &[u8],
        width: Option<u32>,
        height: Option<u32>,
    ) -> Option<String> {
        self.stage_artifact_for_step_with_dedup_key(
            step_id,
            suppress_unchanged_screenshots,
            kind,
            label,
            ext,
            mime_type,
            bytes,
            width,
            height,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn stage_artifact_for_step_with_dedup_key(
        &self,
        step_id: u64,
        suppress_unchanged_screenshots: bool,
        kind: &str,
        label: &str,
        ext: &str,
        mime_type: &str,
        bytes: &[u8],
        width: Option<u32>,
        height: Option<u32>,
        dedup_sha256: Option<&str>,
        precomputed_dhash: Option<u64>,
    ) -> Option<String> {
        if bytes.is_empty() {
            return None;
        }
        let inner = self.inner.as_ref()?;

        // Compute SHA-256 and image dimensions OUTSIDE `Mutex<CollectorState>`.
        let mut hasher = Sha256::new();
        hasher.update(bytes);
        let sha256 = hex_lower(&hasher.finalize());
        let ax_dedup_hash = dedup_sha256.unwrap_or(sha256.as_str());
        let (eff_w, eff_h) = match (width, height) {
            (Some(w), Some(h)) => (Some(w), Some(h)),
            _ => match image_dimensions_from_bytes(bytes) {
                Some((w, h)) => (Some(w), Some(h)),
                None => (width, height),
            },
        };
        let is_screenshot = matches!(kind, "screenshot" | "canvas");
        let is_ax = matches!(kind, "ax_tree" | "elements");
        let cur_dhash = if is_screenshot {
            precomputed_dhash.or_else(|| compute_dhash64(bytes))
        } else {
            None
        };

        let reservation = {
            let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
            let active = guard.active.as_mut()?;
            if is_screenshot && active.last_screenshot_sha256.as_deref() == Some(sha256.as_str()) {
                let telem = active.pending_telemetry.entry(step_id).or_default();
                telem.screen_changed = Some(false);
                telem.screen_dhash_distance = Some(0);
                if suppress_unchanged_screenshots {
                    active.pending_dedup_screenshot =
                        active.pending_dedup_screenshot.saturating_add(1);
                    return active.last_screenshot_path.clone();
                }
            }
            if is_ax
                && suppress_unchanged_screenshots
                && active.last_ax_sha256.as_deref() == Some(ax_dedup_hash)
            {
                active.pending_dedup_ax = active.pending_dedup_ax.saturating_add(1);
                return None;
            }
            let bytes_len = bytes.len() as u64;
            if active.total_artifact_bytes.saturating_add(bytes_len) > MAX_SESSION_ARTIFACT_BYTES
                || active.reserved_artifact_count >= MAX_SESSION_ARTIFACT_COUNT
                || active.next_artifact_seq > MAX_SESSION_ARTIFACT_COUNT
                || active.manifest.summary.artifact_count >= MAX_SESSION_ARTIFACT_COUNT
            {
                if !active.manifest.summary.budget_exceeded {
                    active.manifest.summary.budget_exceeded = true;
                    tracing::warn!(
                        session_id = %active.manifest.session_id,
                        "trajectory session artifact budget reached; suppressing further heavy artifacts"
                    );
                }
                return None;
            }
            // Atomically reserve byte and count quota BEFORE releasing the lock for disk I/O
            // to eliminate the concurrent-writer quota TOCTOU race.
            active.total_artifact_bytes = active.total_artifact_bytes.saturating_add(bytes_len);
            active.reserved_artifact_count = active.reserved_artifact_count.saturating_add(1);
            let art_seq = active.next_artifact_seq;
            active.next_artifact_seq = active.next_artifact_seq.saturating_add(1);
            let safe_label = sanitize_filename_token(label, 24);
            let safe_ext = sanitize_filename_token(ext, 8);
            let rand_tag = &uuid::Uuid::new_v4().simple().to_string()[..4];
            let rel_path = format!("artifacts/art-{art_seq:04}-{rand_tag}-{safe_label}.{safe_ext}");
            let session_dir = active.session_dir.clone();
            let session_id = active.manifest.session_id.clone();
            (session_id, session_dir, rel_path, bytes_len)
        };

        let (session_id, session_dir, rel_path, bytes_len) = reservation;
        let artifacts_dir = session_dir.join("artifacts");
        let full_path = session_dir.join(&rel_path);
        if let Err(err) =
            ensure_private_dir(&artifacts_dir).and_then(|()| write_private_bytes(&full_path, bytes))
        {
            tracing::warn!(error = %err, kind, "failed to write trajectory artifact");
            let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(active) = guard.active.as_mut()
                && active.manifest.session_id == session_id
            {
                active.total_artifact_bytes = active.total_artifact_bytes.saturating_sub(bytes_len);
                active.reserved_artifact_count = active.reserved_artifact_count.saturating_sub(1);
            }
            return None;
        }

        let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        let Some(active) = guard.active.as_mut() else {
            let _ = fs::remove_file(&full_path);
            return None;
        };
        if active.manifest.session_id != session_id {
            let _ = fs::remove_file(&full_path);
            return None;
        }
        if is_screenshot {
            let exact_same = active.last_screenshot_sha256.as_deref() == Some(sha256.as_str());
            if let (Some(prev_h), Some(cur_h)) = (active.last_screenshot_dhash, cur_dhash) {
                let dist = if exact_same {
                    0
                } else {
                    (prev_h ^ cur_h).count_ones() as u8
                };
                let telem = active.pending_telemetry.entry(step_id).or_default();
                telem.screen_dhash_distance = Some(dist);
                telem.screen_changed = Some(!exact_same && dist > 2);
            } else if exact_same {
                let telem = active.pending_telemetry.entry(step_id).or_default();
                telem.screen_dhash_distance = Some(0);
                telem.screen_changed = Some(false);
            }
            active.last_screenshot_sha256 = Some(sha256.clone());
            active.last_screenshot_path = Some(rel_path.clone());
            if cur_dhash.is_some() {
                active.last_screenshot_dhash = cur_dhash;
            }
        }
        if is_ax {
            active.last_ax_sha256 = Some(ax_dedup_hash.to_string());
        }
        active
            .pending_artifacts
            .entry(step_id)
            .or_default()
            .push(TrajectoryArtifactRef {
                kind: kind.to_string(),
                path: rel_path.clone(),
                mime_type: mime_type.to_string(),
                sha256,
                bytes: bytes_len,
                width: eff_w,
                height: eff_h,
            });
        Some(rel_path)
    }

    /// Write an asynchronous `0600` sidecar JSON file into the active session's `artifacts/` dir
    /// while atomically enforcing session artifact byte and count caps (`I-P0-6`).
    pub fn write_sidecar_json(
        &self,
        expected_session_id: &str,
        label: &str,
        value: &Value,
    ) -> Option<String> {
        let inner = self.inner.as_ref()?;
        let redacted = redact_trajectory_value(value);
        let bytes = serde_json::to_vec_pretty(&redacted).ok()?;
        let bytes_len = bytes.len() as u64;
        let safe_label = sanitize_filename_token(label, 48);
        let rand_tag = &uuid::Uuid::new_v4().simple().to_string()[..6];
        let rel_path = format!("artifacts/sidecar-{safe_label}-{rand_tag}.json");

        let session_dir = {
            let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
            let active = guard.active.as_mut()?;
            if active.manifest.session_id != expected_session_id {
                return None;
            }
            if active.total_artifact_bytes.saturating_add(bytes_len) > MAX_SESSION_ARTIFACT_BYTES
                || active.reserved_artifact_count >= MAX_SESSION_ARTIFACT_COUNT
                || active.manifest.summary.artifact_count >= MAX_SESSION_ARTIFACT_COUNT
            {
                if !active.manifest.summary.budget_exceeded {
                    active.manifest.summary.budget_exceeded = true;
                    tracing::warn!(
                        session_id = %active.manifest.session_id,
                        "trajectory session artifact budget reached; suppressing dual-capture sidecar"
                    );
                }
                return None;
            }
            active.total_artifact_bytes = active.total_artifact_bytes.saturating_add(bytes_len);
            active.reserved_artifact_count = active.reserved_artifact_count.saturating_add(1);
            active.session_dir.clone()
        };

        let artifacts_dir = session_dir.join("artifacts");
        let full_path = session_dir.join(&rel_path);
        if let Err(err) = ensure_private_dir(&artifacts_dir)
            .and_then(|()| write_private_bytes(&full_path, &bytes))
        {
            tracing::warn!(error = %err, label, "failed to write trajectory sidecar JSON");
            let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(active) = guard.active.as_mut()
                && active.manifest.session_id == expected_session_id
            {
                active.total_artifact_bytes = active.total_artifact_bytes.saturating_sub(bytes_len);
                active.reserved_artifact_count = active.reserved_artifact_count.saturating_sub(1);
            }
            return None;
        }

        // Verify session did not close/rotate while writing so we don't leave orphaned sidecars.
        let guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        if guard
            .active
            .as_ref()
            .is_none_or(|a| a.manifest.session_id != expected_session_id)
        {
            let _ = fs::remove_file(&full_path);
            return None;
        }
        Some(rel_path)
    }

    /// Write an asynchronous `0600` sidecar JSON file into `<session_dir>/artifacts/` (used by
    /// opt-in non-blocking dual-capture tasks). Enforces session artifact byte/count caps on disk.
    pub fn write_sidecar_json_to_session_dir(
        session_dir: &Path,
        label: &str,
        value: &Value,
    ) -> Option<String> {
        let artifacts_dir = session_dir.join("artifacts");
        if ensure_private_dir(&artifacts_dir).is_err() {
            return None;
        }
        let redacted = redact_trajectory_value(value);
        let bytes = serde_json::to_vec_pretty(&redacted).ok()?;
        let bytes_len = bytes.len() as u64;
        let current_bytes = sum_dir_bytes(&artifacts_dir);
        let current_count = count_files_in_dir(&artifacts_dir);
        if current_bytes.saturating_add(bytes_len) > MAX_SESSION_ARTIFACT_BYTES
            || current_count >= MAX_SESSION_ARTIFACT_COUNT
        {
            tracing::warn!(
                session_dir = %session_dir.display(),
                current_bytes,
                current_count,
                "trajectory sidecar suppressed: session artifact byte/count cap reached"
            );
            return None;
        }
        let safe_label = sanitize_filename_token(label, 48);
        let rand_tag = &uuid::Uuid::new_v4().simple().to_string()[..6];
        let rel_path = format!("artifacts/sidecar-{safe_label}-{rand_tag}.json");
        let full_path = session_dir.join(&rel_path);
        match write_private_bytes(&full_path, &bytes) {
            Ok(()) => Some(rel_path),
            Err(err) => {
                tracing::warn!(error = %err, label, "failed to write trajectory sidecar JSON");
                None
            }
        }
    }

    pub fn stage_json_artifact(&self, kind: &str, label: &str, value: &Value) {
        let ctx = current_call_context();
        let Some(step_id) = ctx.step_id else {
            return;
        };
        self.stage_json_artifact_inner(
            step_id,
            ctx.suppress_unchanged_screenshots,
            kind,
            label,
            value,
        );
    }

    pub fn stage_json_artifact_for_step(
        &self,
        step_id: u64,
        kind: &str,
        label: &str,
        value: &Value,
    ) {
        self.stage_json_artifact_inner(step_id, false, kind, label, value);
    }

    fn stage_json_artifact_inner(
        &self,
        step_id: u64,
        suppress_unchanged: bool,
        kind: &str,
        label: &str,
        value: &Value,
    ) {
        if self.inner.is_none() || !self.is_active() {
            return;
        }
        let redacted = redact_trajectory_value(value);
        let Ok(bytes) = serde_json::to_vec_pretty(&redacted) else {
            return;
        };
        let dedup_sha256 = if matches!(kind, "ax_tree" | "elements") {
            let mut normalized = redacted;
            if let Value::Object(ref mut map) = normalized {
                for volatile in [
                    "observation_id",
                    "ts_ms",
                    "timestamp_ms",
                    "captured_at_ms",
                    "elapsed_ms",
                ] {
                    map.remove(volatile);
                }
            }
            serde_json::to_vec(&normalized).ok().map(|b| {
                let mut hasher = Sha256::new();
                hasher.update(&b);
                hex_lower(&hasher.finalize())
            })
        } else {
            None
        };
        self.stage_artifact_for_step_with_dedup_key(
            step_id,
            suppress_unchanged,
            kind,
            label,
            "json",
            "application/json",
            &bytes,
            None,
            None,
            dedup_sha256.as_deref(),
            None,
        );
    }

    pub fn stage_file_copy_artifact(
        &self,
        kind: &str,
        label: &str,
        src_path: &Path,
        ext: &str,
        mime_type: &str,
    ) {
        let ctx = current_call_context();
        let Some(step_id) = ctx.step_id else {
            return;
        };
        self.stage_file_copy_artifact_for_step(step_id, kind, label, src_path, ext, mime_type);
    }

    pub async fn stage_file_copy_artifact_async(
        &self,
        kind: &'static str,
        label: &'static str,
        src_path: PathBuf,
        ext: &'static str,
        mime_type: &'static str,
    ) {
        if self.inner.is_none() || !self.is_active() {
            return;
        }
        let ctx = current_call_context();
        let Some(step_id) = ctx.step_id else {
            return;
        };
        let collector = self.clone();
        let _ = tokio::task::spawn_blocking(move || {
            collector
                .stage_file_copy_artifact_for_step(step_id, kind, label, &src_path, ext, mime_type);
        })
        .await;
    }

    fn stage_file_copy_artifact_for_step(
        &self,
        step_id: u64,
        kind: &str,
        label: &str,
        src_path: &Path,
        ext: &str,
        mime_type: &str,
    ) {
        let Some(inner) = &self.inner else {
            return;
        };
        let Ok(meta) = fs::symlink_metadata(src_path) else {
            return;
        };
        if !meta.file_type().is_file() || meta.len() == 0 || meta.len() > MAX_COPIED_MEDIA_BYTES {
            return;
        }
        let file_len = meta.len();

        let reservation = {
            let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
            let Some(active) = guard.active.as_mut() else {
                return;
            };
            if active.total_artifact_bytes.saturating_add(file_len) > MAX_SESSION_ARTIFACT_BYTES
                || active.next_artifact_seq > MAX_SESSION_ARTIFACT_COUNT
                || active.manifest.summary.artifact_count >= MAX_SESSION_ARTIFACT_COUNT
            {
                active.manifest.summary.budget_exceeded = true;
                return;
            }
            let art_seq = active.next_artifact_seq;
            active.next_artifact_seq = active.next_artifact_seq.saturating_add(1);
            let safe_label = sanitize_filename_token(label, 24);
            let safe_ext = sanitize_filename_token(ext, 8);
            let rand_tag = &uuid::Uuid::new_v4().simple().to_string()[..4];
            let rel_path = format!("artifacts/art-{art_seq:04}-{rand_tag}-{safe_label}.{safe_ext}");
            (
                active.manifest.session_id.clone(),
                active.session_dir.clone(),
                rel_path,
            )
        };

        let (session_id, session_dir, rel_path) = reservation;
        let artifacts_dir = session_dir.join("artifacts");
        let full_path = session_dir.join(&rel_path);
        let copy_res = ensure_private_dir(&artifacts_dir).and_then(|()| {
            stream_copy_private_and_hash(src_path, &full_path, MAX_COPIED_MEDIA_BYTES)
        });
        let Ok((sha256, copied_bytes)) = copy_res else {
            let _ = fs::remove_file(&full_path);
            return;
        };

        let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        let Some(active) = guard.active.as_mut() else {
            return;
        };
        if active.manifest.session_id != session_id {
            return;
        }
        active.total_artifact_bytes = active.total_artifact_bytes.saturating_add(copied_bytes);
        active
            .pending_artifacts
            .entry(step_id)
            .or_default()
            .push(TrajectoryArtifactRef {
                kind: kind.to_string(),
                path: rel_path,
                mime_type: mime_type.to_string(),
                sha256,
                bytes: copied_bytes,
                width: None,
                height: None,
            });
    }

    pub fn finish_step(&self, mut token: Option<StepToken>, input: StepRecordInput) -> Option<u64> {
        let inner = self.inner.as_ref()?;
        let mut tok = token.take()?;
        tok.finished = true;
        let duration_ms = u64::try_from(tok.started_at.elapsed().as_millis()).unwrap_or(u64::MAX);

        let sanitized_req = sanitize_request_for_trajectory(&input.method, &input.request);
        let redacted_request = redact_trajectory_value(&sanitized_req);
        let redacted_response = input.response.as_ref().map(redact_trajectory_value);
        let redacted_meta = input.mcp_meta.as_ref().map(redact_trajectory_value);
        let redacted_error_msg = input.error_message.as_deref().map(redact_trajectory_text);

        let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        let active = guard.active.as_mut()?;

        if active.manifest.session_id != tok.session_id {
            return None;
        }

        let artifacts = active
            .pending_artifacts
            .remove(&tok.step_id)
            .unwrap_or_default();
        let telemetry = active
            .pending_telemetry
            .remove(&tok.step_id)
            .unwrap_or_default();

        commit_step_locked(
            active,
            tok.source.clone(),
            tok.parent_seq,
            duration_ms,
            input,
            redacted_request,
            redacted_response,
            redacted_meta,
            redacted_error_msg,
            artifacts,
            telemetry,
        )
    }

    /// Record a step when `begin_step` ran before a lock was acquired (e.g. `control_lock(acquire)`,
    /// `control_lock(preempt)` into a new session, or `wait_ready(auto_acquire)`).
    /// Requires `expected_session_id` (stamped on `TrajectoryCallMeta` by `on_lock_acquired*`)
    /// so concurrent/FIFO-handover calls can never pollute another agent's newly opened session.
    pub fn record_post_acquire_step(
        &self,
        source: &str,
        started_at: Instant,
        expected_session_id: &str,
        input: StepRecordInput,
    ) -> Option<u64> {
        let inner = self.inner.as_ref()?;
        if !self.is_active() {
            return None;
        }
        let duration_ms = u64::try_from(started_at.elapsed().as_millis()).unwrap_or(u64::MAX);
        let sanitized_req = sanitize_request_for_trajectory(&input.method, &input.request);
        let redacted_request = redact_trajectory_value(&sanitized_req);
        let redacted_response = input.response.as_ref().map(redact_trajectory_value);
        let redacted_meta = input.mcp_meta.as_ref().map(redact_trajectory_value);
        let redacted_error_msg = input.error_message.as_deref().map(redact_trajectory_text);

        let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        let active = guard.active.as_mut()?;
        if active.manifest.session_id != expected_session_id {
            return None;
        }
        commit_step_locked(
            active,
            source.to_string(),
            None,
            duration_ms,
            input,
            redacted_request,
            redacted_response,
            redacted_meta,
            redacted_error_msg,
            Vec::new(),
            PendingStepTelemetry::default(),
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn commit_step_locked(
    active: &mut ActiveSession,
    source: String,
    parent_seq: Option<u64>,
    duration_ms: u64,
    input: StepRecordInput,
    redacted_request: Value,
    redacted_response: Option<Value>,
    redacted_meta: Option<Value>,
    redacted_error_msg: Option<String>,
    artifacts: Vec<TrajectoryArtifactRef>,
    telemetry: PendingStepTelemetry,
) -> Option<u64> {
    let _file_lock = match acquire_session_file_lock(&active.session_dir) {
        Ok(lock) => lock,
        Err(err) => {
            tracing::warn!(
                error = %err,
                session_dir = %active.session_dir.display(),
                "failed to acquire exclusive trajectory file lock; refusing unlocked step append"
            );
            return None;
        }
    };
    let existing_max_seq = recover_max_seq_from_jsonl(&active.session_dir.join("trajectory.jsonl"));
    if existing_max_seq >= active.next_seq {
        active.next_seq = existing_max_seq.saturating_add(1);
    }
    let seq = active.next_seq;
    active.next_seq = active.next_seq.saturating_add(1);

    let now_ms = now_epoch_ms();
    let request_id = input
        .request
        .get("request_id")
        .and_then(Value::as_str)
        .map(ToString::to_string);
    let outcome = input
        .response
        .as_ref()
        .and_then(|v| v.get("outcome"))
        .and_then(Value::as_str)
        .map(ToString::to_string);
    let observation_id = input
        .response
        .as_ref()
        .and_then(|v| {
            v.get("observation_id")
                .or_else(|| v.get("observation").and_then(|o| o.get("observation_id")))
        })
        .and_then(Value::as_str)
        .map(ToString::to_string);
    let normalized_method = normalize_tool_method(&input.method);
    let is_mutating_method = is_mutating_trajectory_method(&normalized_method);
    let is_action_step = is_mutating_method || telemetry.action_feedback.is_some();
    let feedback_post_obs_id = telemetry
        .action_feedback
        .as_ref()
        .and_then(|fb| fb.get("post_observation_id"))
        .and_then(Value::as_str)
        .or_else(|| {
            input
                .response
                .as_ref()
                .and_then(|v| v.get("action_feedback"))
                .and_then(|fb| fb.get("post_observation_id"))
                .and_then(Value::as_str)
        })
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);
    let pre_observation_id = telemetry
        .pre_observation_id
        .or_else(|| {
            input
                .request
                .get("observation_id")
                .and_then(Value::as_str)
                .map(ToString::to_string)
        })
        .or_else(|| {
            if observation_id.is_some() || normalized_method == "observe" || is_action_step {
                active.last_observation_id.clone()
            } else {
                None
            }
        });
    let post_observation_id = feedback_post_obs_id.or_else(|| {
        if is_action_step {
            observation_id.clone()
        } else {
            None
        }
    });
    let screen_changed = telemetry.screen_changed.or_else(|| {
        input
            .response
            .as_ref()
            .and_then(|v| v.get("screen_changed"))
            .and_then(Value::as_bool)
    });
    let foreground_app = input
        .response
        .as_ref()
        .and_then(|v| {
            v.get("foreground_app")
                .or_else(|| v.get("foreground_bundle"))
                .or_else(|| v.get("bundle_id"))
                .or_else(|| v.get("foreground_package"))
                .or_else(|| v.get("package"))
                .or_else(|| {
                    v.get("observation").and_then(|o| {
                        o.get("foreground_app")
                            .or_else(|| o.get("foreground_bundle"))
                            .or_else(|| o.get("foreground_package"))
                    })
                })
        })
        .and_then(Value::as_str)
        .map(ToString::to_string)
        .or(telemetry.foreground_app);
    let flag_secure = input.response.as_ref().and_then(|v| {
        let fs = v.get("flag_secure").and_then(Value::as_bool);
        let cb = v.get("capture_blocked").and_then(Value::as_bool);
        match (fs, cb) {
            (Some(a), Some(b)) => Some(a || b),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    });

    let screenshot_added = artifacts
        .iter()
        .filter(|a| a.kind == "screenshot" || a.kind == "canvas")
        .count() as u64;
    let ax_added = artifacts
        .iter()
        .filter(|a| a.kind == "ax_tree" || a.kind == "elements")
        .count() as u64;
    let elements_artifact_path = artifacts
        .iter()
        .find(|a| a.kind == "ax_tree" || a.kind == "elements")
        .map(|a| a.path.clone());

    let redacted_response = redacted_response.map(|resp| {
        let mut resp = sanitize_response_for_trajectory(&input.method, &input.request, &resp);
        if let Some(ref art_path) = elements_artifact_path {
            strip_duplicate_elements_from_response(&mut resp, art_path);
        }
        resp
    });

    // Re-read manifest before hoisting static `mcp_meta` keys so multi-process updates stay synced.
    refresh_manifest_from_disk_locked(active);
    let delta_meta = hoist_and_delta_mcp_meta(
        &mut active.manifest.environment.session_mcp_meta,
        redacted_meta,
    );

    if let Some(obs_id) = post_observation_id.as_ref().or(observation_id.as_ref()) {
        active.last_observation_id = Some(obs_id.clone());
    } else if is_action_step {
        // Mutation consumed `last_observation_id` without capturing a fresh post-observation:
        // clear it so a subsequent mutation cannot silently reuse the stale observation ID.
        active.last_observation_id = None;
    }

    let action_feedback = telemetry.action_feedback.map(|mut fb| {
        if let Some(obj) = fb.as_object_mut() {
            if obj.get("pre_observation_id").is_none_or(Value::is_null)
                && let Some(ref pre_id) = pre_observation_id
            {
                obj.insert("pre_observation_id".into(), Value::String(pre_id.clone()));
            }
            if obj.get("post_observation_id").is_none_or(Value::is_null)
                && let Some(post_id) = post_observation_id.as_ref().or(observation_id.as_ref())
            {
                obj.insert("post_observation_id".into(), Value::String(post_id.clone()));
            }
            if obj.get("screen_changed").is_none_or(Value::is_null)
                && let Some(changed) = screen_changed
            {
                obj.insert("screen_changed".into(), Value::Bool(changed));
            }
            if obj.get("screen_dhash_distance").is_none_or(Value::is_null)
                && let Some(dist) = telemetry.screen_dhash_distance
            {
                obj.insert("screen_dhash_distance".into(), Value::from(dist));
            }
        }
        fb
    });

    if normalized_method == "observe"
        && input.ok
        && let Some(ref new_obs_id) = observation_id
    {
        backfill_preceding_mutating_step_locked(
            &active.session_dir,
            new_obs_id,
            screen_changed,
            telemetry.screen_dhash_distance,
        );
    }

    let step = TrajectoryStep {
        seq,
        ts_ms: now_ms,
        ts_utc: format_utc_ms(now_ms),
        duration_ms,
        source,
        method: input.method,
        parent_seq,
        control_epoch: active.manifest.lock.control_epoch,
        owner: active.manifest.lock.owner.clone(),
        owner_hash: active.manifest.lock.owner_hash.clone(),
        peer_pid: input.peer_pid,
        peer_uid: input.peer_uid,
        request_id,
        mcp_meta: delta_meta,
        request: redacted_request,
        ok: input.ok,
        outcome,
        error_code: input.error_code,
        error_message: redacted_error_msg,
        observation_id,
        pre_observation_id,
        post_observation_id,
        foreground_app,
        flag_secure,
        resolved_target: telemetry.resolved_target,
        action_feedback,
        screen_changed,
        screen_dhash_distance: telemetry.screen_dhash_distance,
        timing_ms: telemetry.timing_ms,
        response: redacted_response,
        artifacts,
    };

    if let Err(err) = append_step_jsonl(&active.session_dir, &step) {
        tracing::warn!(error = %err, seq, "failed to append trajectory step");
        return Some(seq);
    }

    // Re-read manifest from disk under the exclusive session flock so concurrent multi-process
    // `--no-daemon` invocations and concurrent `annotate`/`attach-transcript` updates are never lost.
    refresh_manifest_from_disk_locked(active);
    let dedup_ss = std::mem::take(&mut active.pending_dedup_screenshot);
    let dedup_ax = std::mem::take(&mut active.pending_dedup_ax);

    active.manifest.summary.step_count = active
        .manifest
        .summary
        .step_count
        .saturating_add(1)
        .max(seq);
    if !step.ok {
        active.manifest.summary.error_count = active.manifest.summary.error_count.saturating_add(1);
    }
    active.manifest.summary.artifact_count = active
        .manifest
        .summary
        .artifact_count
        .saturating_add(step.artifacts.len() as u64);
    active.manifest.summary.screenshot_count = active
        .manifest
        .summary
        .screenshot_count
        .saturating_add(screenshot_added);
    active.manifest.summary.ax_snapshot_count = active
        .manifest
        .summary
        .ax_snapshot_count
        .saturating_add(ax_added);
    active.manifest.summary.deduplicated_screenshot_count = active
        .manifest
        .summary
        .deduplicated_screenshot_count
        .saturating_add(dedup_ss);
    active.manifest.summary.deduplicated_ax_count = active
        .manifest
        .summary
        .deduplicated_ax_count
        .saturating_add(dedup_ax);
    active.manifest.summary.total_duration_ms = active
        .manifest
        .summary
        .total_duration_ms
        .saturating_add(duration_ms);

    if let Err(err) = write_manifest_atomic(&active.session_dir, &active.manifest) {
        tracing::warn!(error = %err, "failed to update trajectory manifest");
    }
    Some(seq)
}

fn sync_state_locked(
    guard: &mut CollectorState,
    current_lease: Option<&TrajectoryLockSnapshot>,
    halted_reason: Option<&str>,
    cleanup_stale_pointer: bool,
) {
    if let Some(reason) = halted_reason {
        if guard.active.is_some() {
            finalize_active_session(guard, reason, "halted", None);
            if guard.device_id.is_some() {
                return;
            }
        }
        if guard.device_id.is_none() {
            for ptr in scan_all_active_pointers(&guard.config.root_dir) {
                reattach_from_validated_pointer(guard, &ptr);
                if guard.active.is_some() {
                    finalize_active_session(guard, reason, "halted", None);
                }
                guard.device_id = None;
            }
        } else {
            try_reattach_from_pointer(guard, current_lease);
            if guard.active.is_none() {
                try_reattach_from_pointer(guard, None);
            }
            if guard.active.is_some() {
                finalize_active_session(guard, reason, "halted", None);
            }
        }
        return;
    }

    if guard.active.is_none() {
        if let Some(lease) = current_lease {
            try_reattach_from_pointer(guard, Some(lease));
        } else if cleanup_stale_pointer {
            let now_ms = now_epoch_ms();
            if guard.device_id.is_none() {
                for ptr in scan_all_active_pointers(&guard.config.root_dir) {
                    if now_ms > ptr.expires_at_ms.saturating_add(500) {
                        reattach_from_validated_pointer(guard, &ptr);
                        if guard.active.is_some() {
                            finalize_active_session(guard, "lease_expired", "expired", None);
                        }
                        guard.device_id = None;
                    }
                }
            } else if let Some(ptr) = read_active_pointer(&guard.config.root_dir, &guard.device_id)
                && now_ms > ptr.expires_at_ms.saturating_add(500)
            {
                try_reattach_from_pointer_matching(guard, &ptr.owner_hash, ptr.control_epoch);
                finalize_active_session(guard, "lease_expired", "expired", None);
            }
        }
        return;
    }

    let root_dir = guard.config.root_dir.clone();
    let device_id = guard.device_id.clone();
    if let (Some(active), Some(cur)) = (guard.active.as_mut(), current_lease)
        && cur.owner_hash == active.manifest.lock.owner_hash
        && cur.control_epoch == active.manifest.lock.control_epoch
        && cur.expires_at_ms > active.manifest.lock.expires_at_ms
    {
        match acquire_session_file_lock(&active.session_dir) {
            Ok(_file_lock) => {
                refresh_manifest_from_disk_locked(active);
                if cur.expires_at_ms > active.manifest.lock.expires_at_ms {
                    active.manifest.lock.expires_at_ms = cur.expires_at_ms;
                    let _ = write_manifest_atomic(&active.session_dir, &active.manifest);
                    let _ = write_active_pointer(&root_dir, &device_id, active);
                }
            }
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    "failed to acquire trajectory file lock during lease sync; skipping unlocked write"
                );
            }
        }
    }

    let now_ms = now_epoch_ms();
    let end_info = match (&guard.active, current_lease) {
        (Some(active), None) => {
            if now_ms > active.manifest.lock.expires_at_ms {
                Some(("lease_expired", "expired"))
            } else {
                Some(("released_externally", "completed"))
            }
        }
        (Some(active), Some(cur)) => {
            if cur.owner_hash != active.manifest.lock.owner_hash
                || cur.control_epoch != active.manifest.lock.control_epoch
            {
                Some(("preempted", "completed"))
            } else {
                None
            }
        }
        (None, _) => None,
    };
    if let Some((reason, status)) = end_info {
        finalize_active_session(guard, reason, status, None);
    }
}

/// Inspect `.active_sessions` on disk to report local status uniformly with daemon `trajectory_status`.
pub fn inspect_local_trajectory_status(
    config: Option<&TrajectoryConfig>,
    device_id: Option<&str>,
) -> TrajectoryStatus {
    let Some(cfg) = config else {
        return TrajectoryStatus {
            enabled: false,
            source: None,
            root_dir: None,
            active: false,
            active_session_id: None,
            active_session_dir: None,
            step_count: None,
            artifact_count: None,
        };
    };
    let dev_opt = device_id
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);
    let try_pointer = |ptr: &ActivePointer| -> Option<TrajectoryStatus> {
        let session_dir = validated_pointer_session_dir(&cfg.root_dir, &ptr.session_id)?;
        let raw = fs::read_to_string(session_dir.join("manifest.json")).ok()?;
        let manifest: TrajectoryManifest = serde_json::from_str(&raw).ok()?;
        if manifest.status != "active" {
            return None;
        }
        Some(TrajectoryStatus {
            enabled: true,
            source: Some(cfg.source),
            root_dir: Some(cfg.root_dir.display().to_string()),
            active: true,
            active_session_id: Some(manifest.session_id),
            active_session_dir: Some(session_dir.display().to_string()),
            step_count: Some(manifest.summary.step_count),
            artifact_count: Some(manifest.summary.artifact_count),
        })
    };
    if let Some(ptr) = read_active_pointer(&cfg.root_dir, &dev_opt)
        && let Some(status) = try_pointer(&ptr)
    {
        return status;
    }
    if dev_opt.is_none()
        && let Ok(entries) = fs::read_dir(cfg.root_dir.join(".active_sessions"))
    {
        let mut candidates: Vec<(SystemTime, ActivePointer)> = Vec::new();
        for entry in entries.flatten() {
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            let Ok(meta) = fs::symlink_metadata(&p) else {
                continue;
            };
            if meta.file_type().is_symlink() || !meta.is_file() {
                continue;
            }
            if let Ok(raw) = fs::read_to_string(&p)
                && let Ok(ptr) = serde_json::from_str::<ActivePointer>(&raw)
            {
                let mtime = meta.modified().unwrap_or(UNIX_EPOCH);
                candidates.push((mtime, ptr));
            }
        }
        candidates.sort_by_key(|a| std::cmp::Reverse(a.0));
        for (_, ptr) in candidates {
            if let Some(status) = try_pointer(&ptr) {
                return status;
            }
        }
    }
    TrajectoryStatus {
        enabled: true,
        source: Some(cfg.source),
        root_dir: Some(cfg.root_dir.display().to_string()),
        active: false,
        active_session_id: None,
        active_session_dir: None,
        step_count: None,
        artifact_count: None,
    }
}

/// Extract & strip internal `_mcp_meta` from RPC params before forwarding to command handlers.
pub fn take_mcp_meta(params: &mut Value) -> Option<Value> {
    params
        .as_object_mut()
        .and_then(|obj| obj.remove(MCP_META_PARAM_KEY))
        .filter(|v| !v.is_null())
}

/// Sanitize typed text, inline script code, and raw secrets on action requests BEFORE recording
/// in `trajectory.jsonl` or storing external agent transcripts.
pub fn sanitize_request_for_trajectory(method: &str, request: &Value) -> Value {
    let base = normalize_tool_method(method);
    let mut cloned = request.clone();
    if matches!(
        base.as_str(),
        "act"
            | "type"
            | "clipboard"
            | "clipboard_set"
            | "batch"
            | "canvas"
            | "flow"
            | "run_flow"
            | "control"
    ) {
        sanitize_action_object(&mut cloned);
    } else if matches!(base.as_str(), "script" | "eval") {
        sanitize_script_object(&mut cloned);
    } else if base == "fill_secret" {
        sanitize_fill_secret_object(&mut cloned);
    }
    cloned
}

/// Sanitize sensitive response fields (notably `clipboard_get` `"text"` across full, compact
/// `phone_control`/`phone_describe`, and `phone_act` shapes) before persisting to `trajectory.jsonl`.
pub fn sanitize_response_for_trajectory(method: &str, request: &Value, response: &Value) -> Value {
    let mut cloned = response.clone();
    let base = normalize_tool_method(method);
    let is_clipboard_req = is_clipboard_get_method(&base) || request_invokes_clipboard_get(request);
    redact_clipboard_response_value(&mut cloned, is_clipboard_req);
    cloned
}

fn is_clipboard_get_method(norm: &str) -> bool {
    matches!(
        norm,
        "clipboard_get" | "clipboard-get" | "get_clipboard" | "pbpaste"
    )
}

fn request_invokes_clipboard_get(req: &Value) -> bool {
    let Some(obj) = req.as_object() else {
        return false;
    };
    for key in ["action", "op", "kind", "operation"] {
        if let Some(val) = obj.get(key).and_then(Value::as_str) {
            let low = val.trim().to_ascii_lowercase();
            if matches!(
                low.as_str(),
                "clipboard" | "clipboard_get" | "clipboard-get" | "get_clipboard" | "pbpaste"
            ) {
                return true;
            }
        }
    }
    for nested in ["params", "args", "input"] {
        if let Some(child) = obj.get(nested)
            && request_invokes_clipboard_get(child)
        {
            return true;
        }
    }
    false
}

fn looks_like_clipboard_response(obj: &Map<String, Value>) -> bool {
    obj.contains_key("text")
        && (obj.contains_key("has_text")
            || obj.contains_key("change_count")
            || obj.contains_key("utis")
            || obj.contains_key("image_uti"))
}

fn redact_clipboard_response_value(val: &mut Value, force_clipboard: bool) {
    match val {
        Value::Object(obj) => {
            if (force_clipboard || looks_like_clipboard_response(obj))
                && let Some(s) = obj.get("text").and_then(Value::as_str)
            {
                let len = s.chars().count();
                obj.insert("text".into(), Value::String("<redacted:clipboard>".into()));
                obj.insert("text_len".into(), Value::Number(len.into()));
            }
            if let Some(s) = obj.get("clipboard").and_then(Value::as_str) {
                let len = s.chars().count();
                obj.insert(
                    "clipboard".into(),
                    Value::String("<redacted:clipboard>".into()),
                );
                obj.insert("clipboard_len".into(), Value::Number(len.into()));
            }
            if let Some(cb) = obj.get_mut("clipboard")
                && cb.is_object()
            {
                redact_clipboard_response_value(cb, true);
            }
            for nested in ["result", "data", "output"] {
                if let Some(child) = obj.get_mut(nested) {
                    redact_clipboard_response_value(child, force_clipboard);
                }
            }
        }
        Value::Array(items) => {
            for item in items {
                redact_clipboard_response_value(item, force_clipboard);
            }
        }
        _ => {}
    }
}

fn sanitize_script_object(val: &mut Value) {
    if let Value::Array(items) = val {
        for item in items {
            sanitize_script_object(item);
        }
        return;
    }
    let Some(obj) = val.as_object_mut() else {
        return;
    };
    for code_key in ["code", "script", "source", "js", "expression"] {
        if let Some(s) = obj.get(code_key).and_then(Value::as_str) {
            let len = s.chars().count();
            obj.insert(
                code_key.into(),
                Value::String("<redacted:script_code>".into()),
            );
            obj.insert(format!("{code_key}_len"), Value::Number(len.into()));
        }
    }
    sanitize_action_object(val);
}

fn sanitize_tool_call_arguments(name: &str, raw: &Value) -> Value {
    if let Some(s) = raw.as_str()
        && let Ok(parsed) = serde_json::from_str::<Value>(s)
        && (parsed.is_object() || parsed.is_array())
    {
        return redact_trajectory_value(&sanitize_request_for_trajectory(name, &parsed));
    }
    redact_trajectory_value(&sanitize_request_for_trajectory(name, raw))
}

fn is_vault_uri_str(s: &str) -> bool {
    let lower = s.trim().to_ascii_lowercase();
    lower.starts_with("op://")
        || lower.starts_with("bw://")
        || lower.starts_with("bw-totp://")
        || lower.starts_with("vault://")
        || lower.starts_with("<secret:op://")
        || lower.starts_with("<secret:bw://")
        || lower.starts_with("<secret:bw-totp://")
        || lower.starts_with("<secret:vault://")
}

fn is_structured_vault_handle_object(map: &Map<String, Value>) -> bool {
    let Some(prov) = map.get("provider").and_then(Value::as_str) else {
        return false;
    };
    let prov_lower = prov.trim().to_ascii_lowercase();
    let key_is_vault = map
        .get("key")
        .and_then(Value::as_str)
        .is_some_and(is_vault_uri_str);
    matches!(prov_lower.as_str(), "op" | "bw" | "bw-totp" | "vault") || key_is_vault
}

fn sanitize_fill_secret_object(val: &mut Value) {
    let Some(obj) = val.as_object_mut() else {
        return;
    };
    for key in ["value", "secret", "text", "clipboard"] {
        if obj.contains_key(key) {
            obj.insert(key.into(), Value::String("<redacted:secret>".into()));
        }
    }
    for handle_key in ["handle", "passcode", "secret_handle"] {
        if let Some(v) = obj.get(handle_key) {
            let is_vault = v.as_str().is_some_and(is_vault_uri_str)
                || v.as_object().is_some_and(is_structured_vault_handle_object);
            if is_vault {
                obj.insert(
                    handle_key.into(),
                    Value::String("[REDACTED:VAULT_URI]".into()),
                );
            }
        }
    }
}

fn sanitize_action_object(val: &mut Value) {
    if let Value::Array(items) = val {
        for item in items {
            sanitize_action_object(item);
        }
        return;
    }
    let Some(obj) = val.as_object_mut() else {
        return;
    };
    let is_fill_secret = ["action", "op", "kind"].iter().any(|k| {
        obj.get(*k)
            .and_then(Value::as_str)
            .is_some_and(|a| a.eq_ignore_ascii_case("fill_secret"))
    });
    let is_script_op = ["action", "op", "kind"].iter().any(|k| {
        obj.get(*k)
            .and_then(Value::as_str)
            .is_some_and(|a| matches!(a.to_ascii_lowercase().as_str(), "script" | "eval"))
    });
    if is_fill_secret {
        for key in ["value", "secret", "text", "clipboard"] {
            if obj.contains_key(key) {
                obj.insert(key.into(), Value::String("<redacted:secret>".into()));
            }
        }
    } else {
        if let Some(s) = obj.get("text").and_then(Value::as_str) {
            let len = s.chars().count();
            obj.insert("text".into(), Value::String("<redacted:text>".into()));
            obj.insert("text_len".into(), Value::Number(len.into()));
        }
        if let Some(s) = obj.get("clipboard").and_then(Value::as_str) {
            let len = s.chars().count();
            obj.insert("clipboard".into(), Value::String("<redacted:text>".into()));
            obj.insert("clipboard_len".into(), Value::Number(len.into()));
        }
    }
    for code_key in ["code", "script", "source", "js", "expression"] {
        if (is_script_op || code_key == "code" || code_key == "js")
            && let Some(s) = obj.get(code_key).and_then(Value::as_str)
        {
            let len = s.chars().count();
            obj.insert(
                code_key.into(),
                Value::String("<redacted:script_code>".into()),
            );
            obj.insert(format!("{code_key}_len"), Value::Number(len.into()));
        }
    }
    for nested_key in [
        "steps",
        "batch_steps",
        "actions",
        "then",
        "else",
        "else_steps",
        "when",
        "spec",
        "macro_recording",
        "params",
        "args",
        "input",
    ] {
        if let Some(child) = obj.get_mut(nested_key)
            && (child.is_array() || child.is_object())
        {
            sanitize_action_object(child);
        }
    }
    if let Some(action_val) = obj.get_mut("action")
        && action_val.is_object()
    {
        sanitize_action_object(action_val);
    }
}

/// Fast deterministic text redaction (policy regexes + multi-match bearer/token scrubbing).
pub fn redact_trajectory_text(input: &str) -> String {
    if input.is_empty() {
        return String::new();
    }
    let policy_scrubbed = redact_for_logging(input);
    scrub_bearer_and_kv(&policy_scrubbed)
}

fn scrub_bearer_and_kv(input: &str) -> String {
    let mut out = input.to_string();

    let mut search_from = 0usize;
    while search_from < out.len() {
        let slice = &out[search_from..];
        let lower = slice.to_ascii_lowercase();
        let Some(rel) = lower.find("bearer ") else {
            break;
        };
        let start = search_from + rel + "bearer ".len();
        if out[start..].starts_with("<redacted:") {
            search_from = start + "<redacted:".len();
            continue;
        }
        let end = out[start..]
            .find(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | ',' | '}' | ']'))
            .map(|off| start + off)
            .unwrap_or(out.len());
        if end > start {
            out.replace_range(start..end, "<redacted:bearer>");
            search_from = start + "<redacted:bearer>".len();
        } else {
            search_from = start;
        }
    }

    for key in [
        "session_key",
        "approval_token",
        "resume_token",
        "pairing_code",
        "access_token",
        "refresh_token",
        "api_key",
        "x-api-key",
    ] {
        out = scrub_inline_kv_token(&out, key);
    }
    out
}

fn scrub_inline_kv_token(input: &str, key: &str) -> String {
    let mut out = input.to_string();
    let mut search_from = 0usize;
    while search_from < out.len() {
        let lower = out[search_from..].to_ascii_lowercase();
        let Some(rel) = lower.find(key) else {
            break;
        };
        let key_end = search_from + rel + key.len();
        let rest = &out[key_end..];
        let mut idx = 0usize;
        let bytes = rest.as_bytes();
        if idx < bytes.len() && matches!(bytes[idx], b'"' | b'\'') {
            idx += 1;
        }
        while idx < bytes.len() && bytes[idx].is_ascii_whitespace() {
            idx += 1;
        }
        if idx >= bytes.len() || !matches!(bytes[idx], b'=' | b':') {
            search_from = key_end;
            continue;
        }
        idx += 1;
        while idx < bytes.len() && bytes[idx].is_ascii_whitespace() {
            idx += 1;
        }
        let quote = if idx < bytes.len() && matches!(bytes[idx], b'"' | b'\'') {
            let q = bytes[idx];
            idx += 1;
            Some(q)
        } else {
            None
        };
        let val_start = key_end + idx;
        if val_start >= out.len() || out[val_start..].starts_with("<redacted:") {
            search_from = val_start.min(out.len());
            continue;
        }
        let val_end = if let Some(q) = quote {
            out[val_start..]
                .find(q as char)
                .map(|off| val_start + off)
                .unwrap_or(out.len())
        } else {
            out[val_start..]
                .find(|c: char| {
                    c.is_whitespace() || matches!(c, '"' | '\'' | ',' | '}' | ']' | '&' | ';')
                })
                .map(|off| val_start + off)
                .unwrap_or(out.len())
        };
        if val_end > val_start {
            let replacement = format!("<redacted:{key}>");
            out.replace_range(val_start..val_end, &replacement);
            search_from = val_start + replacement.len();
        } else {
            search_from = val_start;
        }
    }
    out
}

/// Single-pass recursive scrubber: strips base64/data-URI blobs BEFORE regex scanning, preserves
/// boolean `"password"` metadata while redacting sibling credential-field text, and recursively
/// scrubs JSON-encoded `"arguments"` strings (e.g. Codex transcripts).
pub fn redact_trajectory_value(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            if is_structured_vault_handle_object(map) {
                return Value::String("[REDACTED:VAULT_URI]".into());
            }
            let is_cred_node = is_credential_ui_object(map);
            let sibling_tool_name = map
                .get("name")
                .or_else(|| map.get("tool"))
                .or_else(|| map.get("tool_name"))
                .and_then(Value::as_str);
            let mut out = Map::with_capacity(map.len());
            for (k, v) in map {
                let lower = k.to_ascii_lowercase();
                if lower == "password" && v.is_boolean() {
                    out.insert(k.clone(), v.clone());
                    continue;
                }
                if is_sensitive_trajectory_key(&lower) {
                    out.insert(k.clone(), Value::String(format!("<redacted:{k}>")));
                    continue;
                }
                if matches!(
                    lower.as_str(),
                    "handle" | "passcode" | "secret_handle" | "uri" | "reference"
                ) && v.as_str().is_some_and(is_vault_uri_str)
                {
                    out.insert(k.clone(), Value::String("[REDACTED:VAULT_URI]".into()));
                    continue;
                }
                if is_non_sensitive_hash_or_id_key(&lower)
                    && let Some(s) = v.as_str()
                    && s.len() <= 128
                {
                    out.insert(k.clone(), Value::String(s.to_string()));
                    continue;
                }
                if is_cred_node
                    && matches!(
                        lower.as_str(),
                        "text" | "value" | "label" | "content_desc" | "content-desc" | "raw"
                    )
                    && !v.is_null()
                {
                    let non_empty = v.as_str().map(|s| !s.is_empty()).unwrap_or(true);
                    if non_empty {
                        out.insert(
                            k.clone(),
                            Value::String("<redacted:credential_field>".into()),
                        );
                    } else {
                        out.insert(k.clone(), v.clone());
                    }
                    continue;
                }
                if is_base64_image_key(&lower)
                    && let Some(s) = v.as_str()
                    && s.len() > 128
                {
                    out.insert(
                        k.clone(),
                        Value::String(format!("[omitted_base64 len={}]", s.len())),
                    );
                    continue;
                }
                if matches!(lower.as_str(), "inline_image" | "_inline_image")
                    && let Some(img_obj) = v.as_object()
                {
                    let mut slim = Map::new();
                    for (ik, iv) in img_obj {
                        if ik == "data"
                            && let Some(s) = iv.as_str()
                        {
                            slim.insert(
                                "data".into(),
                                Value::String(format!("[omitted_base64 len={}]", s.len())),
                            );
                        } else {
                            slim.insert(ik.clone(), redact_trajectory_value(iv));
                        }
                    }
                    out.insert(k.clone(), Value::Object(slim));
                    continue;
                }
                if matches!(lower.as_str(), "input" | "args" | "arguments") {
                    if let Some(tn) = sibling_tool_name
                        && v.is_object()
                    {
                        let sanitized = sanitize_request_for_trajectory(tn, v);
                        out.insert(k.clone(), redact_trajectory_value(&sanitized));
                        continue;
                    }
                    if lower == "arguments"
                        && let Some(s) = v.as_str()
                    {
                        let trimmed = s.trim();
                        let looks_json = (trimmed.starts_with('{') && trimmed.ends_with('}'))
                            || (trimmed.starts_with('[') && trimmed.ends_with(']'));
                        if looks_json && let Ok(parsed) = serde_json::from_str::<Value>(trimmed) {
                            let method_hint = sibling_tool_name.unwrap_or("act");
                            let sanitized = sanitize_request_for_trajectory(method_hint, &parsed);
                            let scrubbed = redact_trajectory_value(&sanitized);
                            if let Ok(compact) = serde_json::to_string(&scrubbed) {
                                out.insert(k.clone(), Value::String(compact));
                                continue;
                            }
                        }
                    }
                }
                out.insert(k.clone(), redact_trajectory_value(v));
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.iter().map(redact_trajectory_value).collect()),
        Value::String(s) => {
            if is_data_uri_base64(s) || (s.len() > MAX_INLINE_BASE64_LEN && looks_like_base64(s)) {
                Value::String(format!("[omitted_base64 len={}]", s.len()))
            } else {
                Value::String(redact_trajectory_text(s))
            }
        }
        other => other.clone(),
    }
}

fn normalize_ui_token(s: &str) -> String {
    s.chars()
        .filter(|c| *c != '_' && *c != '-')
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

fn is_credential_ui_object(map: &Map<String, Value>) -> bool {
    if map.get("password").and_then(Value::as_bool) == Some(true) {
        return true;
    }
    for key in ["role", "type", "class", "class_name"] {
        if let Some(s) = map.get(key).and_then(Value::as_str) {
            let norm = normalize_ui_token(s);
            if norm.contains("securetextfield") || norm.contains("password") {
                return true;
            }
        }
    }
    if let Some(traits) = map.get("traits").and_then(Value::as_array)
        && traits.iter().filter_map(Value::as_str).any(|t| {
            let norm = normalize_ui_token(t);
            norm.contains("securetext") || norm.contains("password")
        })
    {
        return true;
    }
    let is_editable = map.get("editable").and_then(Value::as_bool) == Some(true)
        || ["class", "class_name", "role", "type"].iter().any(|k| {
            map.get(*k).and_then(Value::as_str).is_some_and(|s| {
                let norm = normalize_ui_token(s);
                norm == "input"
                    || norm.contains("edittext")
                    || norm.contains("textfield")
                    || norm.contains("searchfield")
                    || norm.contains("input")
            })
        });
    if is_editable {
        for key in [
            "hint",
            "label",
            "resource_id",
            "identifier",
            "placeholder",
            "labeled_by",
        ] {
            if let Some(s) = map.get(key).and_then(Value::as_str) {
                let l = s.to_ascii_lowercase();
                if l.contains("password")
                    || l.contains("passwd")
                    || l.contains("passcode")
                    || l.contains("pin")
                    || l.contains("otp")
                    || l.contains("verification")
                    || l.contains("security_code")
                    || l.contains("security code")
                    || l.contains("비밀번호")
                    || l.contains("인증번호")
                {
                    return true;
                }
            }
        }
    }
    false
}

fn is_non_sensitive_hash_or_id_key(lower: &str) -> bool {
    if matches!(
        lower,
        "frame_dhash"
            | "dhash"
            | "sha256"
            | "image_sha256"
            | "screenshot_sha256"
            | "clean_screenshot_sha256"
            | "owner_hash"
            | "observation_id"
            | "pre_observation_id"
            | "post_observation_id"
            | "session_id"
            | "step_id"
            | "artifact_id"
    ) {
        return true;
    }
    let is_hash_suffix =
        lower.ends_with("_hash") || lower.ends_with("_dhash") || lower.ends_with("_sha256");
    if !is_hash_suffix {
        return false;
    }
    !(lower.contains("password")
        || lower.contains("passwd")
        || lower.contains("secret")
        || lower.contains("token")
        || lower.contains("pin")
        || lower.contains("key"))
}

fn is_sensitive_trajectory_key(lower: &str) -> bool {
    matches!(
        lower,
        "session_key"
            | "owner_key"
            | "password"
            | "passwd"
            | "pwd"
            | "passcode"
            | "passphrase"
            | "pin"
            | "otp"
            | "otp_code"
            | "totp"
            | "mfa_code"
            | "verification_code"
            | "cvv"
            | "cvc"
            | "secret"
            | "secret_key"
            | "secret_value"
            | "client_secret"
            | "private_key"
            | "api_key"
            | "apikey"
            | "x-api-key"
            | "x_api_key"
            | "x-auth-token"
            | "x_auth_token"
            | "token"
            | "bearer_token"
            | "access_token"
            | "refresh_token"
            | "id_token"
            | "auth_token"
            | "session_token"
            | "csrf_token"
            | "resume_token"
            | "oauth_consent_token"
            | "authorization"
            | "cookie"
            | "set-cookie"
            | "set_cookie"
            | "approval_token"
            | "approval_receipt"
            | "receipt"
            | "pairing_code"
            | "mac_b64url"
            | "passkey_assertion"
            | "signature_b64url"
            | "authenticator_data_b64url"
            | "client_data_json_b64url"
            | "raw_xml"
    )
}

fn is_base64_image_key(lower: &str) -> bool {
    matches!(
        lower,
        "image_base64"
            | "png_base64"
            | "jpeg_base64"
            | "jpg_base64"
            | "thumbnail_b64"
            | "screenshot_base64"
            | "frame_base64"
    )
}

fn is_data_uri_base64(s: &str) -> bool {
    s.len() > 256 && s.starts_with("data:") && s[..s.len().min(128)].contains(";base64,")
}

fn looks_like_base64(s: &str) -> bool {
    let sample = &s[..s.len().min(256)];
    !sample.contains(' ')
        && !sample.contains('\n')
        && sample
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'=' | b'-' | b'_'))
}

/// Extract actual encoded `(width, height)` from PNG IHDR or JPEG SOF headers without full decode.
pub fn image_dimensions_from_bytes(bytes: &[u8]) -> Option<(u32, u32)> {
    if bytes.len() >= 24 && &bytes[0..8] == b"\x89PNG\r\n\x1a\n" && &bytes[12..16] == b"IHDR" {
        let w = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let h = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
        if w > 0 && h > 0 {
            return Some((w, h));
        }
    }
    if bytes.len() >= 4 && bytes[0] == 0xFF && bytes[1] == 0xD8 {
        let mut i = 2usize;
        while i + 4 <= bytes.len() {
            if bytes[i] != 0xFF {
                break;
            }
            while i < bytes.len() && bytes[i] == 0xFF {
                i += 1;
            }
            if i >= bytes.len() {
                break;
            }
            let marker = bytes[i];
            i += 1;
            if marker == 0xD9 || marker == 0xDA {
                break;
            }
            if i + 2 > bytes.len() {
                break;
            }
            let seg_len = u16::from_be_bytes([bytes[i], bytes[i + 1]]) as usize;
            if seg_len < 2 || i + seg_len > bytes.len() {
                break;
            }
            let is_sof = matches!(
                marker,
                0xC0..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF
            );
            if is_sof && seg_len >= 7 {
                let h = u16::from_be_bytes([bytes[i + 3], bytes[i + 4]]) as u32;
                let w = u16::from_be_bytes([bytes[i + 5], bytes[i + 6]]) as u32;
                if w > 0 && h > 0 {
                    return Some((w, h));
                }
            }
            i += seg_len;
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Session lifecycle & file I/O helpers (0700 dirs, 0600 files, symlink-safe)
// ---------------------------------------------------------------------------

fn open_new_session(
    state: &mut CollectorState,
    lease: &TrajectoryLockSnapshot,
    source: &str,
    emit_synthetic_step: bool,
) -> CoreResult<()> {
    ensure_private_dir(&state.config.root_dir)?;
    let now_ms = now_epoch_ms();
    let ts_compact = format_compact_utc(now_ms);
    let dev_tag = sanitize_filename_token(state.device_id.as_deref().unwrap_or("default"), 16);
    let short_id = &uuid::Uuid::new_v4().simple().to_string()[..8];
    let session_id = format!(
        "{ts_compact}_{}_{dev_tag}_epoch{}_{short_id}",
        state.platform, lease.control_epoch
    );
    let session_dir = state.config.root_dir.join(&session_id);
    ensure_private_dir(&session_dir)?;
    ensure_private_dir(&session_dir.join("artifacts"))?;

    let safe_owner = redact_trajectory_text(&lease.owner);
    let safe_reason = redact_trajectory_text(&lease.reason);

    let manifest = TrajectoryManifest {
        schema_version: TRAJECTORY_SCHEMA_VERSION.to_string(),
        session_id: session_id.clone(),
        tool: state.tool.to_string(),
        tool_version: state.tool_version.to_string(),
        platform: state.platform.to_string(),
        host_os: std::env::consts::OS.to_string(),
        host_arch: std::env::consts::ARCH.to_string(),
        device_id: state.device_id.clone(),
        mode: "ultimate".to_string(),
        status: "active".to_string(),
        lock: TrajectoryLockInfo {
            owner: safe_owner.clone(),
            owner_hash: lease.owner_hash.clone(),
            reason: safe_reason.clone(),
            control_epoch: lease.control_epoch,
            acquired_at_ms: now_ms,
            acquired_at_utc: format_utc_ms(now_ms),
            expires_at_ms: lease.expires_at_ms,
            renew_count: 0,
            ended_at_ms: None,
            ended_at_utc: None,
            end_reason: None,
        },
        environment: TrajectoryEnvironment {
            runtime_mode: state.runtime_mode.to_string(),
            allow_control: state.allow_control,
            dry_run: state.dry_run,
            mock: state.mock,
            device_kind: state.device_meta.device_kind.clone().or_else(|| {
                Some(infer_default_device_kind(
                    state.platform,
                    state.mock,
                    state.device_id.as_deref(),
                ))
            }),
            form_factor: state.device_meta.form_factor.clone(),
            device_model: state.device_meta.device_model.clone(),
            os_version: state.device_meta.os_version.clone(),
            locale: state.device_meta.locale.clone().or_else(|| {
                std::env::var("LC_ALL")
                    .or_else(|_| std::env::var("LANG"))
                    .ok()
                    .and_then(|v| sanitize_opt_str(Some(v)))
            }),
            correlation_hints: collect_correlation_hints(),
            session_mcp_meta: BTreeMap::new(),
        },
        summary: TrajectorySummary::default(),
        annotations: TrajectoryAnnotations::default(),
        attached_transcripts: Vec::new(),
    };

    write_manifest_atomic(&session_dir, &manifest)?;

    let mut active = ActiveSession {
        session_dir,
        manifest,
        next_seq: 1,
        next_artifact_seq: 1,
        pending_artifacts: HashMap::new(),
        pending_telemetry: HashMap::new(),
        total_artifact_bytes: 0,
        reserved_artifact_count: 0,
        last_screenshot_sha256: None,
        last_screenshot_path: None,
        last_screenshot_dhash: None,
        last_observation_id: None,
        last_ax_sha256: None,
        pending_dedup_screenshot: 0,
        pending_dedup_ax: 0,
    };
    if emit_synthetic_step {
        append_lifecycle_event(
            &mut active,
            source,
            "control_lock_acquire",
            json!({
                "owner": safe_owner,
                "reason": safe_reason,
                "control_epoch": lease.control_epoch,
                "expires_at_ms": lease.expires_at_ms,
            }),
            None,
        );
    }
    let _ = write_active_pointer(&state.config.root_dir, &state.device_id, &active);
    state.active = Some(active);
    let _ = gc_trajectory_root_from_env(&state.config.root_dir);
    Ok(())
}

fn finalize_active_session(
    state: &mut CollectorState,
    end_reason: &str,
    status: &str,
    call_meta: Option<&TrajectoryCallMeta>,
) {
    let Some(mut active) = state.active.take() else {
        let _ = remove_active_pointer(&state.config.root_dir, &state.device_id);
        return;
    };
    let now_ms = now_epoch_ms();
    let (src, details, meta_for_step) = match call_meta {
        Some(cm)
            if matches!(
                cm.method.as_str(),
                "control_lock" | "phone_control_lock" | "lock"
            ) =>
        {
            (
                cm.source,
                json!({
                    "end_reason": end_reason,
                    "status": status,
                    "request": redact_trajectory_value(&sanitize_request_for_trajectory(&cm.method, &cm.request)),
                }),
                Some(cm),
            )
        }
        _ => (
            "lifecycle",
            json!({
                "end_reason": end_reason,
                "status": status,
            }),
            None,
        ),
    };
    let mut file_lock = match acquire_session_file_lock(&active.session_dir) {
        Ok(lock) => lock,
        Err(err) => {
            tracing::warn!(
                error = %err,
                session_id = %active.manifest.session_id,
                "failed to acquire exclusive trajectory file lock during finalization; refusing unlocked write"
            );
            return;
        }
    };
    file_lock.mark_remove_on_drop();
    if !refresh_manifest_from_disk_locked(&mut active) {
        // Another process already finalized this session on disk (`status != "active"`).
        // Do NOT append duplicate `control_lock_end` rows or clobber `manifest.json`
        // (e.g. overwriting `end_reason: "released"` with `"preempted"`). Only remove the
        // `.active_sessions` pointer if it still points to this already-finalized session.
        let _ = remove_active_pointer_if_matching(
            &state.config.root_dir,
            &state.device_id,
            &active.manifest.session_id,
        );
        return;
    }
    let dedup_ss = std::mem::take(&mut active.pending_dedup_screenshot);
    let dedup_ax = std::mem::take(&mut active.pending_dedup_ax);
    active.manifest.summary.deduplicated_screenshot_count = active
        .manifest
        .summary
        .deduplicated_screenshot_count
        .saturating_add(dedup_ss);
    active.manifest.summary.deduplicated_ax_count = active
        .manifest
        .summary
        .deduplicated_ax_count
        .saturating_add(dedup_ax);
    append_lifecycle_event_locked(&mut active, src, "control_lock_end", details, meta_for_step);
    active.manifest.status = status.to_string();
    active.manifest.lock.ended_at_ms = Some(now_ms);
    active.manifest.lock.ended_at_utc = Some(format_utc_ms(now_ms));
    active.manifest.lock.end_reason = Some(end_reason.to_string());
    let _ = write_manifest_atomic(&active.session_dir, &active.manifest);
    let _ = remove_active_pointer_if_matching(
        &state.config.root_dir,
        &state.device_id,
        &active.manifest.session_id,
    );
    drop(file_lock);
    let _ = gc_trajectory_root_from_env(&state.config.root_dir);
}

/// Parse an unsigned integer environment variable, returning `default` if unset/empty/invalid.
fn env_u64_or(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(default)
}

fn sum_dir_bytes_recursive(dir: &Path) -> u64 {
    let Ok(meta) = fs::symlink_metadata(dir) else {
        return 0;
    };
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return 0;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
    };
    let mut total = 0u64;
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(em) = fs::symlink_metadata(&path) else {
            continue;
        };
        if em.file_type().is_symlink() {
            continue;
        }
        if em.is_file() {
            total = total.saturating_add(em.len());
        } else if em.is_dir() {
            total = total.saturating_add(sum_dir_bytes_recursive(&path));
        }
    }
    total
}

/// Evict the oldest finalized trajectory session directories under `root_dir` until both
/// `max_total_bytes` (when `> 0`) and `max_sessions` (when `> 0`) are satisfied (`I-P0-6`).
///
/// Active sessions (present in `.active_sessions/*.json` or with `manifest.status == "active"`)
/// are NEVER deleted. Returns the number of session directories removed.
pub fn gc_trajectory_root(
    root_dir: &Path,
    max_total_bytes: u64,
    max_sessions: usize,
) -> CoreResult<usize> {
    if max_total_bytes == 0 && max_sessions == 0 {
        return Ok(0);
    }
    let root_meta = match fs::symlink_metadata(root_dir) {
        Ok(m) => m,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(0),
        Err(err) => return Err(err.into()),
    };
    if root_meta.file_type().is_symlink() {
        return Err(CoreError::coded(
            "UNSAFE_PATH",
            format!(
                "Refusing to GC trajectory root through symlink: {}",
                root_dir.display()
            ),
        ));
    }
    if !root_meta.is_dir() {
        return Ok(0);
    }

    let active_ids: std::collections::HashSet<String> = scan_all_active_pointers(root_dir)
        .into_iter()
        .map(|p| p.session_id)
        .collect();

    struct SessionGcCandidate {
        session_id: String,
        path: PathBuf,
        bytes: u64,
        sort_ts_ms: u64,
        is_active: bool,
    }

    let Ok(entries) = fs::read_dir(root_dir) else {
        return Ok(0);
    };

    let mut sessions: Vec<SessionGcCandidate> = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if name_str.starts_with('.') {
            continue;
        }
        let path = entry.path();
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() || !meta.is_dir() {
            continue;
        }
        let manifest_path = path.join("manifest.json");
        let Ok(m_meta) = fs::symlink_metadata(&manifest_path) else {
            continue;
        };
        if m_meta.file_type().is_symlink() || !m_meta.is_file() {
            continue;
        }
        let manifest_opt: Option<TrajectoryManifest> = fs::read_to_string(&manifest_path)
            .ok()
            .and_then(|raw| serde_json::from_str(&raw).ok());
        let session_id = manifest_opt
            .as_ref()
            .map(|m| m.session_id.clone())
            .unwrap_or_else(|| name_str.to_string());
        let is_active = active_ids.contains(&session_id)
            || active_ids.contains(name_str)
            || manifest_opt
                .as_ref()
                .is_some_and(|m| m.status.eq_ignore_ascii_case("active"));
        let fallback_ms = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        let sort_ts_ms = manifest_opt
            .as_ref()
            .map(|m| m.lock.ended_at_ms.unwrap_or(m.lock.acquired_at_ms))
            .unwrap_or(fallback_ms);
        let bytes = sum_dir_bytes_recursive(&path);
        sessions.push(SessionGcCandidate {
            session_id,
            path,
            bytes,
            sort_ts_ms,
            is_active,
        });
    }

    let mut total_bytes: u64 = sessions.iter().map(|s| s.bytes).sum();
    let mut total_sessions: usize = sessions.len();
    let mut evictable: Vec<SessionGcCandidate> =
        sessions.into_iter().filter(|s| !s.is_active).collect();
    evictable.sort_by(|a, b| {
        a.sort_ts_ms
            .cmp(&b.sort_ts_ms)
            .then_with(|| a.session_id.cmp(&b.session_id))
    });

    let mut evicted = 0usize;
    for cand in evictable {
        let over_bytes = max_total_bytes > 0 && total_bytes > max_total_bytes;
        let over_count = max_sessions > 0 && total_sessions > max_sessions;
        if !over_bytes && !over_count {
            break;
        }
        // Re-check symlink & active pointer right before deletion.
        let Ok(meta) = fs::symlink_metadata(&cand.path) else {
            continue;
        };
        if meta.file_type().is_symlink() || !meta.is_dir() {
            continue;
        }
        if fs::remove_dir_all(&cand.path).is_ok() {
            total_bytes = total_bytes.saturating_sub(cand.bytes);
            total_sessions = total_sessions.saturating_sub(1);
            evicted = evicted.saturating_add(1);
        }
    }

    if evicted > 0 {
        tracing::info!(
            root_dir = %root_dir.display(),
            evicted,
            remaining_sessions = total_sessions,
            remaining_bytes = total_bytes,
            "evicted old finalized trajectory sessions to enforce disk cap"
        );
    }
    Ok(evicted)
}

/// Run [`gc_trajectory_root`] using `AGENT_IPHONE_TRAJECTORY_MAX_TOTAL_BYTES` (default 2 GiB,
/// `0` disables byte cap) and `AGENT_IPHONE_TRAJECTORY_MAX_SESSIONS` (default 50, `0` disables
/// count cap).
pub fn gc_trajectory_root_from_env(root_dir: &Path) -> CoreResult<usize> {
    let max_bytes = env_u64_or(
        TRAJECTORY_MAX_TOTAL_BYTES_ENV,
        DEFAULT_TRAJECTORY_MAX_TOTAL_BYTES,
    );
    let max_sessions = env_u64_or(
        TRAJECTORY_MAX_SESSIONS_ENV,
        DEFAULT_TRAJECTORY_MAX_SESSIONS as u64,
    ) as usize;
    gc_trajectory_root(root_dir, max_bytes, max_sessions)
}

/// Sync latest manifest counters from disk under `.trajectory.lock`.
/// Returns `false` if the session was already finalized on disk (`disk.status != "active"`).
fn refresh_manifest_from_disk_locked(active: &mut ActiveSession) -> bool {
    let manifest_path = active.session_dir.join("manifest.json");
    let Ok(raw) = fs::read_to_string(&manifest_path) else {
        return true;
    };
    let Ok(disk) = serde_json::from_str::<TrajectoryManifest>(&raw) else {
        return true;
    };
    if disk.session_id != active.manifest.session_id {
        return true;
    }
    if disk.status != "active" {
        active.manifest = disk;
        return false;
    }
    active.manifest.annotations = disk.annotations;
    active.manifest.attached_transcripts = disk.attached_transcripts;
    active.manifest.summary.step_count = disk.summary.step_count;
    active.manifest.summary.error_count = disk.summary.error_count;
    active.manifest.summary.artifact_count = disk.summary.artifact_count;
    active.manifest.summary.screenshot_count = disk.summary.screenshot_count;
    active.manifest.summary.ax_snapshot_count = disk.summary.ax_snapshot_count;
    active.manifest.summary.deduplicated_screenshot_count =
        disk.summary.deduplicated_screenshot_count;
    active.manifest.summary.deduplicated_ax_count = disk.summary.deduplicated_ax_count;
    active.manifest.summary.total_duration_ms = disk.summary.total_duration_ms;
    active.manifest.summary.budget_exceeded |= disk.summary.budget_exceeded;
    active.manifest.lock.renew_count = active.manifest.lock.renew_count.max(disk.lock.renew_count);
    active.manifest.lock.control_epoch = active
        .manifest
        .lock
        .control_epoch
        .max(disk.lock.control_epoch);
    active.manifest.lock.expires_at_ms = active
        .manifest
        .lock
        .expires_at_ms
        .max(disk.lock.expires_at_ms);
    if (active.manifest.device_id.is_none()
        || active.manifest.device_id.as_deref() == Some("default"))
        && disk.device_id.as_deref() != Some("default")
    {
        active.manifest.device_id = disk.device_id;
    }
    true
}

fn append_lifecycle_event(
    active: &mut ActiveSession,
    source: &str,
    method: &str,
    details: Value,
    call_meta: Option<&TrajectoryCallMeta>,
) {
    let _file_lock = match acquire_session_file_lock(&active.session_dir) {
        Ok(lock) => lock,
        Err(err) => {
            tracing::warn!(
                error = %err,
                method,
                "failed to acquire exclusive trajectory file lock for lifecycle event; refusing unlocked write"
            );
            return;
        }
    };
    refresh_manifest_from_disk_locked(active);
    append_lifecycle_event_locked(active, source, method, details, call_meta);
}

fn append_lifecycle_event_locked(
    active: &mut ActiveSession,
    source: &str,
    method: &str,
    details: Value,
    call_meta: Option<&TrajectoryCallMeta>,
) {
    let existing_max_seq = recover_max_seq_from_jsonl(&active.session_dir.join("trajectory.jsonl"));
    if existing_max_seq >= active.next_seq {
        active.next_seq = existing_max_seq.saturating_add(1);
    }
    let seq = active.next_seq;
    active.next_seq = active.next_seq.saturating_add(1);
    let now_ms = now_epoch_ms();
    let duration_ms = call_meta
        .map(|cm| u64::try_from(cm.started_at.elapsed().as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0);
    let step = TrajectoryStep {
        seq,
        ts_ms: now_ms,
        ts_utc: format_utc_ms(now_ms),
        duration_ms,
        source: source.to_string(),
        method: method.to_string(),
        parent_seq: None,
        control_epoch: active.manifest.lock.control_epoch,
        owner: active.manifest.lock.owner.clone(),
        owner_hash: active.manifest.lock.owner_hash.clone(),
        peer_pid: call_meta.and_then(|cm| cm.peer_pid),
        peer_uid: call_meta.and_then(|cm| cm.peer_uid),
        request_id: call_meta
            .and_then(|cm| cm.request.get("request_id"))
            .and_then(Value::as_str)
            .map(ToString::to_string),
        mcp_meta: hoist_and_delta_mcp_meta(
            &mut active.manifest.environment.session_mcp_meta,
            call_meta
                .and_then(|cm| cm.mcp_meta.as_ref())
                .map(redact_trajectory_value),
        ),
        request: details,
        ok: true,
        outcome: Some("done".to_string()),
        error_code: None,
        error_message: None,
        observation_id: None,
        pre_observation_id: None,
        post_observation_id: None,
        foreground_app: None,
        flag_secure: None,
        resolved_target: None,
        action_feedback: None,
        screen_changed: None,
        screen_dhash_distance: None,
        timing_ms: BTreeMap::new(),
        response: None,
        artifacts: Vec::new(),
    };
    if append_step_jsonl(&active.session_dir, &step).is_ok() {
        active.manifest.summary.step_count = active
            .manifest
            .summary
            .step_count
            .saturating_add(1)
            .max(seq);
        active.manifest.summary.total_duration_ms = active
            .manifest
            .summary
            .total_duration_ms
            .saturating_add(duration_ms);
        let _ = write_manifest_atomic(&active.session_dir, &active.manifest);
    }
}

fn pointer_path(root_dir: &Path, device_id: &Option<String>) -> PathBuf {
    let dev_tag = sanitize_filename_token(device_id.as_deref().unwrap_or("default"), 32);
    root_dir
        .join(ACTIVE_SESSIONS_DIR)
        .join(format!("{dev_tag}.json"))
}

fn write_active_pointer(
    root_dir: &Path,
    device_id: &Option<String>,
    active: &ActiveSession,
) -> CoreResult<()> {
    let dir = root_dir.join(ACTIVE_SESSIONS_DIR);
    ensure_private_dir(&dir)?;
    let ptr = ActivePointer {
        session_id: active.manifest.session_id.clone(),
        session_dir: active.session_dir.display().to_string(),
        device_id: active.manifest.device_id.clone(),
        owner_hash: active.manifest.lock.owner_hash.clone(),
        control_epoch: active.manifest.lock.control_epoch,
        expires_at_ms: active.manifest.lock.expires_at_ms,
    };
    let bytes = serde_json::to_vec_pretty(&ptr)?;
    write_private_atomic(&pointer_path(root_dir, device_id), &bytes)
}

fn read_active_pointer(root_dir: &Path, device_id: &Option<String>) -> Option<ActivePointer> {
    let path = pointer_path(root_dir, device_id);
    let meta = fs::symlink_metadata(&path).ok()?;
    if !meta.file_type().is_file() {
        return None;
    }
    let raw = fs::read_to_string(&path).ok()?;
    serde_json::from_str(&raw).ok()
}

fn remove_active_pointer(root_dir: &Path, device_id: &Option<String>) -> std::io::Result<()> {
    let path = pointer_path(root_dir, device_id);
    if let Ok(meta) = fs::symlink_metadata(&path)
        && meta.file_type().is_file()
    {
        fs::remove_file(path)?;
    }
    Ok(())
}

/// Remove the `.active_sessions` pointer ONLY if it still references `expected_session_id`,
/// so a late-finalizing sibling process never deletes a newer session's active pointer.
fn remove_active_pointer_if_matching(
    root_dir: &Path,
    device_id: &Option<String>,
    expected_session_id: &str,
) -> std::io::Result<()> {
    if read_active_pointer(root_dir, device_id)
        .is_some_and(|ptr| ptr.session_id == expected_session_id)
    {
        remove_active_pointer(root_dir, device_id)?;
    }
    Ok(())
}

fn is_single_normal_component(raw: &str) -> bool {
    if raw.is_empty() || raw.contains('\0') || raw.contains('/') || raw.contains('\\') {
        return false;
    }
    let mut comps = Path::new(raw).components();
    matches!(comps.next(), Some(Component::Normal(_))) && comps.next().is_none()
}

fn validated_pointer_session_dir(root_dir: &Path, session_id: &str) -> Option<PathBuf> {
    if !is_single_normal_component(session_id) || session_id.starts_with('.') {
        return None;
    }
    let candidate = root_dir.join(session_id);
    let dir_meta = fs::symlink_metadata(&candidate).ok()?;
    if dir_meta.file_type().is_symlink() || !dir_meta.file_type().is_dir() {
        return None;
    }
    let manifest_meta = fs::symlink_metadata(candidate.join("manifest.json")).ok()?;
    if manifest_meta.file_type().is_symlink() || !manifest_meta.file_type().is_file() {
        return None;
    }
    Some(candidate)
}

fn scan_all_active_pointers(root_dir: &Path) -> Vec<ActivePointer> {
    let Ok(entries) = fs::read_dir(root_dir.join(".active_sessions")) else {
        return Vec::new();
    };
    let mut candidates: Vec<(SystemTime, ActivePointer)> = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        if p.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let Ok(meta) = fs::symlink_metadata(&p) else {
            continue;
        };
        if meta.file_type().is_symlink() || !meta.is_file() {
            continue;
        }
        if let Ok(raw) = fs::read_to_string(&p)
            && let Ok(ptr) = serde_json::from_str::<ActivePointer>(&raw)
        {
            candidates.push((meta.modified().unwrap_or(UNIX_EPOCH), ptr));
        }
    }
    candidates.sort_by_key(|a| std::cmp::Reverse(a.0));
    candidates.into_iter().map(|(_, ptr)| ptr).collect()
}

fn scan_active_pointers_by_lease(
    root_dir: &Path,
    owner_hash: &str,
    max_epoch: u64,
    exact_epoch: bool,
) -> Option<ActivePointer> {
    scan_all_active_pointers(root_dir).into_iter().find(|ptr| {
        ptr.owner_hash == owner_hash
            && (if exact_epoch {
                ptr.control_epoch == max_epoch
            } else {
                ptr.control_epoch <= max_epoch
            })
    })
}

fn try_reattach_from_pointer(
    state: &mut CollectorState,
    expected_lease: Option<&TrajectoryLockSnapshot>,
) {
    let ptr_opt = read_active_pointer(&state.config.root_dir, &state.device_id)
        .filter(|ptr| {
            expected_lease.is_none_or(|lease| {
                ptr.owner_hash == lease.owner_hash && ptr.control_epoch == lease.control_epoch
            })
        })
        .or_else(|| {
            if state.device_id.is_none() {
                if let Some(lease) = expected_lease {
                    scan_active_pointers_by_lease(
                        &state.config.root_dir,
                        &lease.owner_hash,
                        lease.control_epoch,
                        true,
                    )
                } else {
                    scan_all_active_pointers(&state.config.root_dir)
                        .into_iter()
                        .next()
                }
            } else {
                None
            }
        });
    let Some(ptr) = ptr_opt else {
        return;
    };
    reattach_from_validated_pointer(state, &ptr);
}

fn try_reattach_from_pointer_exact(
    state: &mut CollectorState,
    expected_owner_hash: &str,
    expected_epoch: u64,
) {
    let ptr_opt = read_active_pointer(&state.config.root_dir, &state.device_id)
        .filter(|ptr| ptr.owner_hash == expected_owner_hash && ptr.control_epoch == expected_epoch)
        .or_else(|| {
            if state.device_id.is_none() {
                scan_active_pointers_by_lease(
                    &state.config.root_dir,
                    expected_owner_hash,
                    expected_epoch,
                    true,
                )
            } else {
                None
            }
        });
    let Some(ptr) = ptr_opt else {
        return;
    };
    reattach_from_validated_pointer(state, &ptr);
}

fn try_reattach_from_pointer_matching(
    state: &mut CollectorState,
    expected_owner_hash: &str,
    expected_epoch: u64,
) {
    let ptr_opt = read_active_pointer(&state.config.root_dir, &state.device_id)
        .filter(|ptr| ptr.owner_hash == expected_owner_hash && ptr.control_epoch <= expected_epoch)
        .or_else(|| {
            if state.device_id.is_none() {
                scan_active_pointers_by_lease(
                    &state.config.root_dir,
                    expected_owner_hash,
                    expected_epoch,
                    false,
                )
            } else {
                None
            }
        });
    let Some(ptr) = ptr_opt else {
        return;
    };
    reattach_from_validated_pointer(state, &ptr);
}

fn reattach_from_validated_pointer(state: &mut CollectorState, ptr: &ActivePointer) {
    let Some(session_dir) = validated_pointer_session_dir(&state.config.root_dir, &ptr.session_id)
    else {
        return;
    };
    let manifest_path = session_dir.join("manifest.json");
    let Ok(raw) = fs::read_to_string(&manifest_path) else {
        return;
    };
    let Ok(manifest) = serde_json::from_str::<TrajectoryManifest>(&raw) else {
        return;
    };
    if manifest.status != "active" || manifest.session_id != ptr.session_id {
        return;
    }
    if state.device_id.is_none()
        && let Some(dev_id) = manifest
            .device_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
    {
        state.device_id = Some(dev_id.to_string());
    }
    let existing_max_seq = recover_max_seq_from_jsonl(&session_dir.join("trajectory.jsonl"));
    let existing_artifacts = count_files_in_dir(&session_dir.join("artifacts"));
    let total_artifact_bytes = sum_dir_bytes(&session_dir.join("artifacts"));
    let restored = restore_observation_continuity(&session_dir);
    state.active = Some(ActiveSession {
        session_dir,
        manifest,
        next_seq: existing_max_seq.saturating_add(1),
        next_artifact_seq: existing_artifacts.saturating_add(1),
        pending_artifacts: HashMap::new(),
        pending_telemetry: HashMap::new(),
        total_artifact_bytes,
        reserved_artifact_count: existing_artifacts,
        last_screenshot_sha256: restored.last_screenshot_sha256,
        last_screenshot_path: restored.last_screenshot_path,
        last_screenshot_dhash: restored.last_screenshot_dhash,
        last_observation_id: restored.last_observation_id,
        last_ax_sha256: restored.last_ax_sha256,
        pending_dedup_screenshot: 0,
        pending_dedup_ax: 0,
    });
}

#[derive(Default)]
struct RestoredObservationContinuity {
    last_observation_id: Option<String>,
    last_screenshot_sha256: Option<String>,
    last_screenshot_path: Option<String>,
    last_screenshot_dhash: Option<u64>,
    last_ax_sha256: Option<String>,
}

fn is_mutating_trajectory_method(normalized_method: &str) -> bool {
    matches!(
        normalized_method,
        "act"
            | "open_url"
            | "fill_secret"
            | "batch"
            | "script"
            | "flow"
            | "unlock"
            | "webview"
            | "app"
            | "install_app"
            | "uninstall_app"
            | "pilot"
            | "explore"
    )
}

/// Restore the most recent observation ID, screenshot hash/dHash, and AX hash from disk when a
/// separate CLI process reattaches to an active lock-scoped session so `pre_observation_id` and
/// `screen_changed` continuity survive across processes.
fn restore_observation_continuity(session_dir: &Path) -> RestoredObservationContinuity {
    let mut out = RestoredObservationContinuity::default();
    let Ok(steps) = load_trajectory_steps(session_dir) else {
        return out;
    };
    let mut latest_ax_path: Option<String> = None;
    let mut obs_consumed_by_mutation = false;
    for step in steps.iter().rev() {
        if out.last_observation_id.is_none() && !obs_consumed_by_mutation {
            if let Some(obs_id) = step
                .post_observation_id
                .as_ref()
                .or(step.observation_id.as_ref())
            {
                out.last_observation_id = Some(obs_id.clone());
            } else if is_mutating_trajectory_method(&normalize_tool_method(&step.method))
                || step.action_feedback.is_some()
            {
                obs_consumed_by_mutation = true;
            }
        }
        for art in step.artifacts.iter().rev() {
            if out.last_screenshot_sha256.is_none()
                && matches!(art.kind.as_str(), "screenshot" | "canvas")
            {
                out.last_screenshot_sha256 = Some(art.sha256.clone());
                out.last_screenshot_path = Some(art.path.clone());
            }
            if out.last_ax_sha256.is_none() && matches!(art.kind.as_str(), "ax_tree" | "elements") {
                out.last_ax_sha256 = Some(art.sha256.clone());
                latest_ax_path = Some(art.path.clone());
            }
        }
        if (out.last_observation_id.is_some() || obs_consumed_by_mutation)
            && out.last_screenshot_sha256.is_some()
            && out.last_ax_sha256.is_some()
        {
            break;
        }
    }
    if let Some(ref ax_rel) = latest_ax_path
        && is_safe_artifact_rel_path(ax_rel)
        && let Ok(raw) = fs::read_to_string(session_dir.join(ax_rel))
        && let Ok(val) = serde_json::from_str::<Value>(&raw)
        && let Some(hex) = val
            .pointer("/ax_sync/frame_dhash")
            .and_then(Value::as_str)
            .map(str::trim)
        && let Ok(parsed) = u64::from_str_radix(hex, 16)
    {
        out.last_screenshot_dhash = Some(parsed);
    }
    if out.last_screenshot_dhash.is_none()
        && let Some(ref ss_rel) = out.last_screenshot_path
        && is_safe_artifact_rel_path(ss_rel)
        && let Ok(bytes) = fs::read(session_dir.join(ss_rel))
    {
        out.last_screenshot_dhash = compute_dhash64(&bytes);
    }
    out
}

/// When an `observe` step commits immediately after a mutating step (`act`, `open_url`, etc.) that
/// ran without inline `observe_after`, backfill `post_observation_id`, `screen_changed`,
/// `screen_dhash_distance`, and `action_feedback` onto that preceding step under the held session
/// lock so CLI `act` -> `observe` workflows preserve full visual/AX pairing parity with MCP.
fn backfill_preceding_mutating_step_locked(
    session_dir: &Path,
    new_obs_id: &str,
    screen_changed: Option<bool>,
    screen_dhash_distance: Option<u8>,
) {
    let jsonl_path = session_dir.join("trajectory.jsonl");
    let Ok(meta) = fs::symlink_metadata(&jsonl_path) else {
        return;
    };
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return;
    }
    let Ok(raw) = fs::read_to_string(&jsonl_path) else {
        return;
    };
    let mut lines: Vec<&str> = raw.lines().filter(|l| !l.trim().is_empty()).collect();
    let Some(last_line) = lines.pop() else {
        return;
    };
    let Ok(mut prev_step) = serde_json::from_str::<TrajectoryStep>(last_line) else {
        return;
    };
    let prev_norm = normalize_tool_method(&prev_step.method);
    if !prev_step.ok
        || !is_mutating_trajectory_method(&prev_norm)
        || prev_step.observation_id.is_some()
        || prev_step.post_observation_id.is_some()
    {
        return;
    }
    prev_step.post_observation_id = Some(new_obs_id.to_string());
    if prev_step.screen_changed.is_none() && screen_changed.is_some() {
        prev_step.screen_changed = screen_changed;
    }
    if prev_step.screen_dhash_distance.is_none() && screen_dhash_distance.is_some() {
        prev_step.screen_dhash_distance = screen_dhash_distance;
    }
    if let Some(Value::Object(ref mut fb)) = prev_step.action_feedback {
        if fb.get("post_observation_id").is_none_or(Value::is_null) {
            fb.insert(
                "post_observation_id".into(),
                Value::String(new_obs_id.to_string()),
            );
        }
        if fb.get("screen_changed").is_none_or(Value::is_null)
            && let Some(changed) = prev_step.screen_changed
        {
            fb.insert("screen_changed".into(), Value::Bool(changed));
        }
        if fb.get("screen_dhash_distance").is_none_or(Value::is_null)
            && let Some(dist) = prev_step.screen_dhash_distance
        {
            fb.insert("screen_dhash_distance".into(), Value::from(dist));
        }
    }
    let Ok(updated_last) = serde_json::to_string(&prev_step) else {
        return;
    };
    let mut rewritten = String::with_capacity(raw.len() + 128);
    for line in lines {
        rewritten.push_str(line);
        rewritten.push('\n');
    }
    rewritten.push_str(&updated_last);
    rewritten.push('\n');
    let _ = write_private_atomic(&jsonl_path, rewritten.as_bytes());
}

fn collect_correlation_hints() -> BTreeMap<String, String> {
    let mut hints = BTreeMap::new();
    for (env_key, hint_key) in [
        (TRAJECTORY_TRACE_ID_ENV, "trace_id"),
        ("CLAUDE_SESSION_ID", "claude_session_id"),
        ("CODEX_THREAD_ID", "codex_thread_id"),
        ("T3_THREAD_ID", "t3_thread_id"),
    ] {
        if let Ok(val) = std::env::var(env_key) {
            let trimmed = val.trim();
            if !trimmed.is_empty() && trimmed.len() <= 256 {
                hints.insert(hint_key.to_string(), trimmed.to_string());
            }
        }
    }
    hints
}

/// RAII guard for temporary files written before atomic rename so errors or unwinds never leave
/// orphaned hidden `.tmp` files behind.
struct TempFileGuard {
    path: Option<PathBuf>,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    fn disarm(&mut self) {
        self.path = None;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(path) = self.path.take() {
            let _ = fs::remove_file(path);
        }
    }
}

/// Inode-verified exclusive session file lock (`flock`) with race-safe RAII unlink on drop.
#[derive(Debug)]
struct SessionFileLock {
    file: Option<File>,
    path: PathBuf,
    #[cfg(unix)]
    inode: Option<(u64, u64)>,
    remove_on_drop: bool,
}

impl SessionFileLock {
    fn mark_remove_on_drop(&mut self) {
        self.remove_on_drop = true;
    }
}

impl Drop for SessionFileLock {
    fn drop(&mut self) {
        if self.remove_on_drop {
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                if let Some((dev, ino)) = self.inode
                    && let Ok(meta) = fs::symlink_metadata(&self.path)
                    && meta.file_type().is_file()
                    && meta.dev() == dev
                    && meta.ino() == ino
                {
                    let _ = fs::remove_file(&self.path);
                }
                drop(self.file.take());
                return;
            }
            #[cfg(not(unix))]
            {
                drop(self.file.take());
                let _ = fs::remove_file(&self.path);
                return;
            }
        }
        drop(self.file.take());
    }
}

#[cfg(unix)]
fn acquire_session_file_lock(session_dir: &Path) -> CoreResult<SessionFileLock> {
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt};

    let lock_path = session_dir.join(".trajectory.lock");
    for _ in 0..64 {
        reject_symlink(&lock_path)?;
        let mut opts = OpenOptions::new();
        opts.create(true).write(true).mode(0o600);
        let file = opts.open(&lock_path)?;
        file.lock_exclusive()?;
        let fd_meta = file.metadata()?;
        let fd_id = (fd_meta.dev(), fd_meta.ino());
        let path_meta = match fs::symlink_metadata(&lock_path) {
            Ok(m) if m.file_type().is_symlink() => {
                return Err(CoreError::coded(
                    "UNSAFE_PATH",
                    format!(
                        "Refusing to lock trajectory through symlink: {}",
                        lock_path.display()
                    ),
                ));
            }
            Ok(m) => m,
            Err(_) => {
                // The lock file was unlinked (e.g. by a concurrent finalizer) while we waited
                // for flock; drop this fd and re-open the live lock path so all active writers
                // synchronize on the exact same inode.
                continue;
            }
        };
        if (path_meta.dev(), path_meta.ino()) != fd_id {
            continue;
        }
        return Ok(SessionFileLock {
            file: Some(file),
            path: lock_path,
            inode: Some(fd_id),
            remove_on_drop: false,
        });
    }
    Err(CoreError::coded(
        "TRAJECTORY_LOCK_FAILED",
        format!(
            "Failed to acquire exclusive trajectory file lock at {} after 64 attempts",
            lock_path.display()
        ),
    ))
}

#[cfg(not(unix))]
fn acquire_session_file_lock(session_dir: &Path) -> CoreResult<SessionFileLock> {
    let lock_path = session_dir.join(".trajectory.lock");
    reject_symlink(&lock_path)?;
    let file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(false)
        .open(&lock_path)?;
    file.lock_exclusive()?;
    Ok(SessionFileLock {
        file: Some(file),
        path: lock_path,
        remove_on_drop: false,
    })
}

fn write_manifest_atomic(session_dir: &Path, manifest: &TrajectoryManifest) -> CoreResult<()> {
    let bytes = serde_json::to_vec_pretty(manifest)?;
    write_private_atomic(&session_dir.join("manifest.json"), &bytes)
}

fn append_step_jsonl(session_dir: &Path, step: &TrajectoryStep) -> CoreResult<()> {
    let path = session_dir.join("trajectory.jsonl");
    reject_symlink(&path)?;
    let mut buf = serde_json::to_vec(step)?;
    buf.push(b'\n');
    let mut opts = OpenOptions::new();
    opts.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut file = opts.open(&path)?;
    file.write_all(&buf)?;
    file.flush()?;
    Ok(())
}

/// Create `path` and any missing parent components with `0700` permissions while rejecting symlinks
/// along created/traversed segments.
fn ensure_private_dir(path: &Path) -> CoreResult<()> {
    if path.as_os_str().is_empty() {
        return Err(CoreError::coded("INVALID_PATH", "Empty trajectory path"));
    }

    let mut missing: Vec<&OsStr> = Vec::new();
    let mut cur = path;
    while !cur.exists() {
        if let Ok(meta) = fs::symlink_metadata(cur)
            && meta.file_type().is_symlink()
        {
            return Err(CoreError::coded(
                "UNSAFE_PATH",
                format!(
                    "Refusing to write trajectory through symlink: {}",
                    cur.display()
                ),
            ));
        }
        let Some(name) = cur.file_name() else {
            break;
        };
        missing.push(name);
        match cur.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => cur = parent,
            _ => break,
        }
    }

    if missing.is_empty() {
        let meta = fs::symlink_metadata(path)?;
        if meta.file_type().is_symlink() {
            return Err(CoreError::coded(
                "UNSAFE_PATH",
                format!(
                    "Refusing to write trajectory through symlink: {}",
                    path.display()
                ),
            ));
        }
        if !meta.file_type().is_dir() {
            return Err(CoreError::coded(
                "UNSAFE_PATH",
                format!(
                    "Trajectory path exists and is not a directory: {}",
                    path.display()
                ),
            ));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o700));
        }
        return Ok(());
    }

    if let Ok(meta) = fs::symlink_metadata(cur)
        && meta.file_type().is_symlink()
        && cur != Path::new("/tmp")
        && cur != Path::new("/var")
    {
        return Err(CoreError::coded(
            "UNSAFE_PATH",
            format!(
                "Refusing to create trajectory directory beneath symlink: {}",
                cur.display()
            ),
        ));
    }

    let mut built = cur.to_path_buf();
    for seg in missing.into_iter().rev() {
        built.push(seg);
        if let Ok(meta) = fs::symlink_metadata(&built) {
            if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
                return Err(CoreError::coded(
                    "UNSAFE_PATH",
                    format!(
                        "Refusing to write trajectory through non-directory/symlink: {}",
                        built.display()
                    ),
                ));
            }
            continue;
        }
        #[cfg_attr(not(unix), allow(unused_mut))]
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        if let Err(err) = builder.create(&built) {
            if err.kind() == std::io::ErrorKind::AlreadyExists {
                let meta = fs::symlink_metadata(&built)?;
                if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
                    return Err(CoreError::coded(
                        "UNSAFE_PATH",
                        format!("Unsafe path created concurrently: {}", built.display()),
                    ));
                }
            } else {
                return Err(err.into());
            }
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&built, fs::Permissions::from_mode(0o700));
        }
    }
    Ok(())
}

fn reject_symlink(path: &Path) -> CoreResult<()> {
    if let Ok(meta) = fs::symlink_metadata(path)
        && meta.file_type().is_symlink()
    {
        return Err(CoreError::coded(
            "UNSAFE_PATH",
            format!(
                "Refusing to write trajectory file through symlink: {}",
                path.display()
            ),
        ));
    }
    Ok(())
}

fn write_private_bytes(path: &Path, bytes: &[u8]) -> CoreResult<()> {
    reject_symlink(path)?;
    let mut opts = OpenOptions::new();
    opts.create(true).write(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut f = opts.open(path)?;
    f.write_all(bytes)?;
    f.flush()?;
    Ok(())
}

fn write_private_new_bytes(path: &Path, bytes: &[u8]) -> CoreResult<()> {
    let mut opts = OpenOptions::new();
    opts.create_new(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut f = opts.open(path)?;
    f.write_all(bytes)?;
    f.flush()?;
    f.sync_all()?;
    Ok(())
}

fn write_private_atomic(path: &Path, bytes: &[u8]) -> CoreResult<()> {
    reject_symlink(path)?;
    let parent = path.parent().ok_or_else(|| {
        CoreError::coded(
            "INVALID_PATH",
            "Trajectory file path has no parent directory",
        )
    })?;
    ensure_private_dir(parent)?;
    let tmp_name = format!(
        ".{}.{}.tmp",
        path.file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("trajectory"),
        uuid::Uuid::new_v4().simple()
    );
    let tmp_path = parent.join(tmp_name);
    let mut tmp_guard = TempFileGuard::new(tmp_path.clone());
    write_private_new_bytes(&tmp_path, bytes)?;
    fs::rename(&tmp_path, path)?;
    tmp_guard.disarm();
    Ok(())
}

fn stream_copy_private_and_hash(
    src_path: &Path,
    dest_path: &Path,
    max_bytes: u64,
) -> CoreResult<(String, u64)> {
    reject_symlink(src_path)?;
    reject_symlink(dest_path)?;
    let mut reader = BufReader::new(File::open(src_path)?);
    let mut opts = OpenOptions::new();
    opts.create_new(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut writer = BufWriter::new(opts.open(dest_path)?);
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    let mut total = 0u64;
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        total = total.saturating_add(n as u64);
        if total > max_bytes {
            return Err(CoreError::coded(
                "ARTIFACT_TOO_LARGE",
                "Media artifact exceeds maximum copy budget.",
            ));
        }
        hasher.update(&buf[..n]);
        writer.write_all(&buf[..n])?;
    }
    writer.flush()?;
    Ok((hex_lower(&hasher.finalize()), total))
}

// ---------------------------------------------------------------------------
// Session inspection, annotation & zero-overhead host transcript stitching
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrajectorySessionSummary {
    pub session_id: String,
    pub path: String,
    pub tool: String,
    pub tool_version: String,
    pub platform: String,
    pub device_id: Option<String>,
    pub status: String,
    pub owner: String,
    pub reason: String,
    pub control_epoch: u64,
    pub acquired_at_utc: String,
    pub ended_at_utc: Option<String>,
    pub end_reason: Option<String>,
    pub step_count: u64,
    pub error_count: u64,
    pub artifact_count: u64,
    pub screenshot_count: u64,
    pub has_transcript: bool,
}

#[derive(Debug, Clone, Default)]
pub struct TrajectoryAnnotationUpdate {
    pub user_prompt: Option<String>,
    pub final_result: Option<String>,
    pub note: Option<String>,
    pub tags: Vec<String>,
    pub tainted: Option<bool>,
    pub taint_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptToolCall {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arguments: Option<Value>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub matched_step_seqs: Vec<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentTranscriptTurn {
    pub turn_index: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ts_utc: Option<String>,
    pub role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<TranscriptToolCall>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StitchedTrajectory {
    pub schema_version: String,
    pub generated_at_utc: String,
    pub agent: String,
    pub manifest: TrajectoryManifest,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user_prompt: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub final_response: Option<String>,
    pub agent_turns: Vec<AgentTranscriptTurn>,
    pub device_steps: Vec<TrajectoryStep>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttachTranscriptReport {
    pub ok: bool,
    pub session_id: String,
    pub session_dir: String,
    pub agent: String,
    pub stored_transcript_path: String,
    pub stitched_trajectory_path: String,
    pub turn_count: usize,
    pub thinking_count: usize,
    pub tool_call_count: usize,
    pub aligned_tool_call_count: usize,
    pub device_step_count: usize,
    pub has_user_prompt: bool,
    pub has_final_response: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ClaudeHookPayload {
    pub session_id: Option<String>,
    pub transcript_path: Option<String>,
    pub cwd: Option<String>,
    pub last_assistant_message: Option<String>,
}

pub fn parse_claude_hook_stdin(raw: &str) -> CoreResult<ClaudeHookPayload> {
    serde_json::from_str::<ClaudeHookPayload>(raw.trim()).map_err(|err| {
        CoreError::coded(
            "INVALID_PARAMS",
            format!("Invalid Claude Code hook JSON on stdin: {err}"),
        )
    })
}

pub fn list_trajectory_sessions(root_dir: &Path) -> CoreResult<Vec<TrajectorySessionSummary>> {
    if !root_dir.exists() {
        return Ok(Vec::new());
    }
    let root_meta = fs::symlink_metadata(root_dir)?;
    if root_meta.file_type().is_symlink() || !root_meta.file_type().is_dir() {
        return Err(CoreError::coded(
            "UNSAFE_PATH",
            format!(
                "Trajectory root is not a real directory: {}",
                root_dir.display()
            ),
        ));
    }
    let mut sessions = Vec::new();
    for entry in fs::read_dir(root_dir)? {
        let entry = entry?;
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if !ft.is_dir() || ft.is_symlink() {
            continue;
        }
        if entry.file_name().to_string_lossy().starts_with('.') {
            continue;
        }
        let path = entry.path();
        let manifest_path = path.join("manifest.json");
        let Ok(m_meta) = fs::symlink_metadata(&manifest_path) else {
            continue;
        };
        if !m_meta.file_type().is_file() || m_meta.file_type().is_symlink() {
            continue;
        }
        let Ok(raw) = fs::read_to_string(&manifest_path) else {
            continue;
        };
        let Ok(manifest) = serde_json::from_str::<TrajectoryManifest>(&raw) else {
            continue;
        };
        sessions.push(TrajectorySessionSummary {
            session_id: manifest.session_id,
            path: path.display().to_string(),
            tool: manifest.tool,
            tool_version: manifest.tool_version,
            platform: manifest.platform,
            device_id: manifest.device_id,
            status: manifest.status,
            owner: manifest.lock.owner,
            reason: manifest.lock.reason,
            control_epoch: manifest.lock.control_epoch,
            acquired_at_utc: manifest.lock.acquired_at_utc,
            ended_at_utc: manifest.lock.ended_at_utc,
            end_reason: manifest.lock.end_reason,
            step_count: manifest.summary.step_count,
            error_count: manifest.summary.error_count,
            artifact_count: manifest.summary.artifact_count,
            screenshot_count: manifest.summary.screenshot_count,
            has_transcript: !manifest.attached_transcripts.is_empty(),
        });
    }
    sessions.sort_by(|a, b| b.acquired_at_utc.cmp(&a.acquired_at_utc));
    Ok(sessions)
}

fn validate_session_dir_non_symlink(dir: &Path) -> CoreResult<()> {
    let dir_meta = fs::symlink_metadata(dir)?;
    if dir_meta.file_type().is_symlink() || !dir_meta.file_type().is_dir() {
        return Err(CoreError::coded(
            "UNSAFE_PATH",
            format!(
                "Refusing symlink or non-directory session path: {}",
                dir.display()
            ),
        ));
    }
    let manifest_path = dir.join("manifest.json");
    let m_meta = fs::symlink_metadata(&manifest_path)?;
    if m_meta.file_type().is_symlink() || !m_meta.file_type().is_file() {
        return Err(CoreError::coded(
            "UNSAFE_PATH",
            format!("Refusing symlink manifest.json in {}", dir.display()),
        ));
    }
    Ok(())
}

pub fn resolve_session_dir(
    root_dir: Option<&Path>,
    session_id_or_path: Option<&str>,
) -> CoreResult<PathBuf> {
    if let Some(target) = session_id_or_path.map(str::trim).filter(|s| !s.is_empty()) {
        let direct = PathBuf::from(target);
        if direct
            .components()
            .any(|c| matches!(c, Component::ParentDir))
        {
            return Err(CoreError::coded(
                "UNSAFE_PATH",
                format!("Refusing path traversal in session target: {target}"),
            ));
        }
        if direct.join("manifest.json").exists() {
            validate_session_dir_non_symlink(&direct)?;
            return Ok(direct);
        }
        if let Some(root) = root_dir {
            if !is_single_normal_component(target) {
                return Err(CoreError::coded(
                    "UNSAFE_PATH",
                    format!("Invalid session ID '{target}'"),
                ));
            }
            let nested = root.join(target);
            if nested.join("manifest.json").exists() {
                validate_session_dir_non_symlink(&nested)?;
                return Ok(nested);
            }
        }
        return Err(CoreError::coded(
            "NOT_FOUND",
            format!("Trajectory session not found: {target}"),
        ));
    }

    let root = root_dir.ok_or_else(|| {
        CoreError::coded(
            "INVALID_PARAMS",
            "Specify a session directory/ID or pass --dir <TRAJECTORY_DIR>.",
        )
    })?;
    let sessions = list_trajectory_sessions(root)?;
    let latest = sessions.first().ok_or_else(|| {
        CoreError::coded(
            "NOT_FOUND",
            format!("No trajectory sessions found in {}", root.display()),
        )
    })?;
    let p = PathBuf::from(&latest.path);
    validate_session_dir_non_symlink(&p)?;
    Ok(p)
}

#[derive(Debug, Default)]
struct TranscriptCorrelation {
    min_ts_ms: Option<u64>,
    max_ts_ms: Option<u64>,
    turn_timestamps: Vec<u64>,
    positive_tool_call_count: usize,
    positive_tool_timestamps: Vec<u64>,
    tool_arg_strings: Vec<String>,
}

fn is_agent_iphone_mcp_tool_name(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    let without_ns = lower
        .strip_prefix("default_api:")
        .or_else(|| lower.strip_prefix("functions."))
        .or_else(|| lower.strip_prefix("functions:"))
        .unwrap_or(&lower);
    if without_ns.starts_with("phone_")
        || without_ns.starts_with("mcp__agent-iphone__")
        || without_ns.starts_with("mcp__agent_iphone__")
        || without_ns.starts_with("mcp_agent-iphone_")
        || without_ns.starts_with("mcp_agent_iphone_")
        || without_ns.starts_with("agent-iphone:")
        || without_ns.starts_with("agent_iphone:")
    {
        return true;
    }
    let parts: Vec<&str> = without_ns.split("__").collect();
    if parts.len() >= 2 {
        let last = parts.last().copied().unwrap_or("");
        if last.starts_with("phone_")
            || parts
                .iter()
                .any(|seg| *seg == "agent-iphone" || *seg == "agent_iphone")
        {
            return true;
        }
    }
    false
}

fn is_shell_exec_tool_name(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    let leaf = lower
        .rsplit("__")
        .next()
        .unwrap_or(&lower)
        .rsplit(':')
        .next()
        .unwrap_or(&lower)
        .rsplit('.')
        .next()
        .unwrap_or(&lower);
    matches!(
        leaf,
        "bash"
            | "shell"
            | "exec"
            | "exec_command"
            | "run_command"
            | "run_shell_command"
            | "terminal"
            | "sh"
            | "zsh"
    )
}

fn command_invokes_agent_iphone(cmd: &str) -> bool {
    for segment in cmd.split(['\n', ';', '|', '&']) {
        let mut iter = segment.split_whitespace().peekable();
        while let Some(raw_tok) = iter.next() {
            let tok = raw_tok.trim_matches(|c| matches!(c, '"' | '\'' | '(' | ')'));
            if tok.is_empty() {
                continue;
            }
            // Skip inline env var assignments like `AGENT_IPHONE_SOCKET=/tmp/s`
            if let Some((k, _)) = tok.split_once('=')
                && !k.is_empty()
                && k.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
            {
                continue;
            }
            let base = tok.rsplit('/').next().unwrap_or(tok);
            if matches!(base, "agent-iphone" | "agent-iphone-mcp") {
                return true;
            }
            // Skip common command wrappers (`sudo`, `env`, `nohup`, `nice`, `command`, `timeout N`).
            if matches!(base, "sudo" | "env" | "nohup" | "nice" | "command" | "time") {
                continue;
            }
            if base == "timeout" {
                // Skip optional flags and duration arg
                while let Some(next) = iter.peek() {
                    if next.starts_with('-') {
                        iter.next();
                    } else {
                        iter.next();
                        break;
                    }
                }
                continue;
            }
            if matches!(base, "bash" | "sh" | "zsh") {
                // Handle `bash -lc "agent-iphone observe"`
                let mut saw_c = false;
                while let Some(next) = iter.peek() {
                    if next.starts_with('-') {
                        let f = iter.next().unwrap_or("");
                        if f.starts_with('-') && !f.starts_with("--") && f[1..].contains('c') {
                            saw_c = true;
                            break;
                        }
                    } else {
                        break;
                    }
                }
                if saw_c {
                    let rest: String = iter.collect::<Vec<_>>().join(" ");
                    let unquoted = rest.trim().trim_matches(|c| matches!(c, '"' | '\''));
                    if command_invokes_agent_iphone(unquoted) {
                        return true;
                    }
                }
                break;
            }
            // Any other executable in this command segment (e.g. `rg`, `hermes`, `echo`, `git`)
            // does NOT invoke `agent-iphone`.
            break;
        }
    }
    false
}

fn collect_string_values(val: &Value, out: &mut Vec<String>, depth: usize) {
    if depth > 6 || out.len() >= 128 {
        return;
    }
    match val {
        Value::String(s) => {
            if !s.is_empty() && s.len() <= 4096 {
                out.push(s.clone());
            }
        }
        Value::Array(arr) => {
            for item in arr.iter().take(64) {
                collect_string_values(item, out, depth + 1);
            }
        }
        Value::Object(map) => {
            for v in map.values().take(64) {
                collect_string_values(v, out, depth + 1);
            }
        }
        _ => {}
    }
}

fn extract_shell_command_str(args: &Value) -> Option<&str> {
    if let Some(s) = args.as_str() {
        return Some(s);
    }
    let obj = args.as_object()?;
    for key in ["command", "cmd", "CommandLine", "command_line", "script"] {
        if let Some(s) = obj.get(key).and_then(Value::as_str) {
            return Some(s);
        }
    }
    None
}

fn is_agent_iphone_tool_call(tc: &TranscriptToolCall) -> bool {
    if is_agent_iphone_mcp_tool_name(&tc.name) {
        return true;
    }
    if is_shell_exec_tool_name(&tc.name)
        && let Some(ref args) = tc.arguments
        && let Some(cmd) = extract_shell_command_str(args)
        && command_invokes_agent_iphone(cmd)
    {
        return true;
    }
    false
}

fn inspect_transcript_for_correlation(tp: &Path) -> Option<TranscriptCorrelation> {
    let t_meta = fs::symlink_metadata(tp).ok()?;
    if t_meta.file_type().is_symlink()
        || !t_meta.file_type().is_file()
        || t_meta.len() > MAX_TRANSCRIPT_BYTES
    {
        return None;
    }
    let file = fs::File::open(tp).ok()?;
    let reader = BufReader::new(file);
    let mut corr = TranscriptCorrelation::default();
    for line in reader.lines().take(20_000).flatten() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };
        let Some((ts_ms, turn)) = parse_transcript_line(&val) else {
            continue;
        };
        if let Some(t) = ts_ms {
            corr.min_ts_ms = Some(corr.min_ts_ms.map_or(t, |cur| cur.min(t)));
            corr.max_ts_ms = Some(corr.max_ts_ms.map_or(t, |cur| cur.max(t)));
            corr.turn_timestamps.push(t);
        }
        for tc in &turn.tool_calls {
            if let Some(ref args) = tc.arguments {
                collect_string_values(args, &mut corr.tool_arg_strings, 0);
            }
            if is_agent_iphone_tool_call(tc) {
                corr.positive_tool_call_count += 1;
                if let Some(t) = ts_ms {
                    corr.positive_tool_timestamps.push(t);
                }
            }
        }
    }
    Some(corr)
}

fn transcript_overlaps_session_window(
    corr: &TranscriptCorrelation,
    manifest: &TrajectoryManifest,
    fallback_mtime_ms: Option<u64>,
) -> bool {
    let acq_ms = manifest.lock.acquired_at_ms;
    let end_ms = manifest.lock.ended_at_ms;
    if let (Some(min_ts), Some(max_ts)) = (corr.min_ts_ms, corr.max_ts_ms) {
        if let Some(end) = end_ms {
            // Strictly reject transcripts that started after the trajectory session ended
            // or finished before it began.
            if min_ts > end || max_ts < acq_ms {
                return false;
            }
            let win_start = acq_ms.saturating_sub(TRANSCRIPT_WINDOW_SLACK_MS);
            let win_end = end.saturating_add(TRANSCRIPT_WINDOW_SLACK_MS);
            if !corr
                .turn_timestamps
                .iter()
                .any(|&t| t >= win_start && t <= win_end)
            {
                return false;
            }
            if !corr.positive_tool_timestamps.is_empty()
                && !corr
                    .positive_tool_timestamps
                    .iter()
                    .any(|&t| t >= win_start && t <= win_end)
            {
                return false;
            }
            true
        } else {
            // Active session: transcript must not have finished before the session started, and
            // if tool timestamps are available at least one positive tool call must fall within
            // the active session window.
            max_ts >= acq_ms
                && (corr.positive_tool_timestamps.is_empty()
                    || corr
                        .positive_tool_timestamps
                        .iter()
                        .any(|&t| t >= acq_ms.saturating_sub(TRANSCRIPT_WINDOW_SLACK_MS)))
        }
    } else if let Some(mtime_ms) = fallback_mtime_ms {
        let end_ok =
            end_ms.is_none_or(|end| mtime_ms <= end.saturating_add(TRANSCRIPT_WINDOW_SLACK_MS));
        mtime_ms >= acq_ms && end_ok
    } else {
        manifest.status == "active"
    }
}

fn transcript_references_session_or_device(
    corr: &TranscriptCorrelation,
    manifest: &TrajectoryManifest,
) -> bool {
    let sid = manifest.session_id.as_str();
    let dev = manifest.device_id.as_deref().map(str::trim).filter(|d| {
        !d.is_empty() && *d != "default" && !d.to_ascii_uppercase().starts_with("MOCK-")
    });
    corr.tool_arg_strings
        .iter()
        .any(|arg| (!sid.is_empty() && arg.contains(sid)) || dev.is_some_and(|d| arg.contains(d)))
}

/// Correlate a Claude Code hook payload (`session_id` / transcript timestamp) against recorded
/// sessions in `root_dir`. Returns `Ok(None)` when no session matches so hooks exit 0 gracefully
/// on non-device coding turns.
pub fn resolve_session_dir_for_hook(
    root_dir: &Path,
    hook: &ClaudeHookPayload,
    transcript_path: Option<&Path>,
) -> CoreResult<Option<PathBuf>> {
    let sessions = list_trajectory_sessions(root_dir)?;
    if sessions.is_empty() {
        return Ok(None);
    }
    let hook_sid = hook
        .session_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let transcript_corr = match transcript_path {
        Some(tp) => match inspect_transcript_for_correlation(tp) {
            Some(c) => Some(c),
            None => return Ok(None),
        },
        None => None,
    };
    let fallback_mtime_ms = transcript_path
        .and_then(|p| fs::symlink_metadata(p).ok())
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX));

    let session_mcp_session_ids = |dir: &Path| -> Vec<String> {
        let mut ids = Vec::new();
        let Ok(file) = fs::File::open(dir.join("trajectory.jsonl")) else {
            return ids;
        };
        let reader = BufReader::new(file);
        for line in reader.lines().take(500).flatten() {
            let Ok(val) = serde_json::from_str::<Value>(&line) else {
                continue;
            };
            if let Some(meta) = val.get("mcp_meta").and_then(Value::as_object) {
                for key in ["session_id", "claude_session_id", "sessionId"] {
                    if let Some(s) = meta.get(key).and_then(Value::as_str).map(str::trim)
                        && !s.is_empty()
                        && !ids.iter().any(|existing| existing == s)
                    {
                        ids.push(s.to_string());
                    }
                }
            }
        }
        ids
    };

    if let Some(sid) = hook_sid {
        for s in &sessions {
            let dir = PathBuf::from(&s.path);
            let Ok(raw) = fs::read_to_string(dir.join("manifest.json")) else {
                continue;
            };
            let Ok(manifest) = serde_json::from_str::<TrajectoryManifest>(&raw) else {
                continue;
            };
            let sid_matches = manifest
                .environment
                .correlation_hints
                .get("claude_session_id")
                .is_some_and(|v| v == sid)
                || session_mcp_session_ids(&dir).iter().any(|v| v == sid);
            if sid_matches {
                if let Some(ref corr) = transcript_corr
                    && !transcript_overlaps_session_window(corr, &manifest, fallback_mtime_ms)
                {
                    continue;
                }
                return Ok(Some(dir));
            }
        }
    }

    // Without an explicit `claude_session_id` match, automatic discovery requires BOTH:
    // 1. Positive tool/CLI correlation (an `agent-iphone` CLI / `phone_*` MCP tool call, or a
    //    tool argument explicitly referencing the candidate session/device ID — never prose or
    //    unrelated memory-lookup text), AND
    // 2. Strict time-window overlap with the session (never starting strictly after `ended_at_ms`).
    let Some(ref corr) = transcript_corr else {
        return Ok(None);
    };

    let mut best: Option<(usize, u64, PathBuf)> = None;
    for s in &sessions {
        let dir = PathBuf::from(&s.path);
        let Ok(raw) = fs::read_to_string(dir.join("manifest.json")) else {
            continue;
        };
        let Ok(manifest) = serde_json::from_str::<TrajectoryManifest>(&raw) else {
            continue;
        };
        // Never hijack a trajectory already explicitly bound to a different Claude session ID.
        if let Some(sid) = hook_sid {
            if manifest
                .environment
                .correlation_hints
                .get("claude_session_id")
                .is_some_and(|v| !v.is_empty() && v != sid)
            {
                continue;
            }
            let recorded_ids = session_mcp_session_ids(&dir);
            if !recorded_ids.is_empty() && !recorded_ids.iter().any(|v| v == sid) {
                continue;
            }
        }
        let has_positive_correlation = corr.positive_tool_call_count > 0
            || transcript_references_session_or_device(corr, &manifest);
        if !has_positive_correlation {
            continue;
        }
        if !transcript_overlaps_session_window(corr, &manifest, fallback_mtime_ms) {
            continue;
        }
        let acq_ms = manifest.lock.acquired_at_ms;
        let end_ms = manifest.lock.ended_at_ms.unwrap_or(u64::MAX);
        let in_window_tool_hits = corr
            .positive_tool_timestamps
            .iter()
            .filter(|&&t| {
                t >= acq_ms.saturating_sub(TRANSCRIPT_WINDOW_SLACK_MS)
                    && t <= end_ms.saturating_add(TRANSCRIPT_WINDOW_SLACK_MS)
            })
            .count();
        let score = in_window_tool_hits * 10
            + usize::from(transcript_references_session_or_device(corr, &manifest)) * 5
            + usize::from(manifest.status == "active");
        let replace = match &best {
            None => true,
            Some((best_score, best_acq, _)) => {
                score > *best_score || (score == *best_score && acq_ms > *best_acq)
            }
        };
        if replace {
            best = Some((score, acq_ms, dir));
        }
    }
    Ok(best.map(|(_, _, dir)| dir))
}

pub fn annotate_trajectory_session(
    session_dir: &Path,
    update: TrajectoryAnnotationUpdate,
) -> CoreResult<TrajectoryManifest> {
    validate_session_dir_non_symlink(session_dir)?;
    let mut file_lock = acquire_session_file_lock(session_dir)?;
    let manifest_path = session_dir.join("manifest.json");
    let raw = fs::read_to_string(&manifest_path)?;
    let mut manifest: TrajectoryManifest = serde_json::from_str(&raw)?;
    if manifest.status != "active" {
        file_lock.mark_remove_on_drop();
    }
    if let Some(prompt) = update
        .user_prompt
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        manifest.annotations.user_prompt = Some(redact_trajectory_text(prompt));
    }
    if let Some(result) = update
        .final_result
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        manifest.annotations.final_result = Some(redact_trajectory_text(result));
    }
    if let Some(note) = update
        .note
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        manifest
            .annotations
            .notes
            .push(redact_trajectory_text(note));
    }
    for tag in update.tags {
        let trimmed = tag.trim();
        if !trimmed.is_empty() && !manifest.annotations.tags.iter().any(|t| t == trimmed) {
            manifest.annotations.tags.push(trimmed.to_string());
        }
    }
    if let Some(tainted) = update.tainted {
        manifest.annotations.tainted = tainted;
        if !tainted {
            manifest.annotations.taint_reason = None;
        }
    }
    if let Some(reason) = update
        .taint_reason
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        manifest.annotations.tainted = true;
        manifest.annotations.taint_reason = Some(redact_trajectory_text(reason));
    }
    write_manifest_atomic(session_dir, &manifest)?;
    Ok(manifest)
}

/// Redact and remove artifacts for a single recorded step (e.g., an accidental personal/PII
/// screen) in-place, preserving sequence numbering and manifest auditability.
pub fn redact_trajectory_step(
    session_dir: &Path,
    seq: u64,
    reason: Option<&str>,
) -> CoreResult<TrajectoryManifest> {
    validate_session_dir_non_symlink(session_dir)?;
    let mut file_lock = acquire_session_file_lock(session_dir)?;
    let manifest_path = session_dir.join("manifest.json");
    let raw_manifest = fs::read_to_string(&manifest_path)?;
    let mut manifest: TrajectoryManifest = serde_json::from_str(&raw_manifest)?;
    if manifest.status != "active" {
        file_lock.mark_remove_on_drop();
    }

    let jsonl_path = session_dir.join("trajectory.jsonl");
    let raw_jsonl = fs::read_to_string(&jsonl_path)?;
    let clean_reason = reason
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(redact_trajectory_text)
        .unwrap_or_else(|| "operator_redacted".to_string());

    let mut found = false;
    let mut removed_artifacts = 0u64;
    let mut removed_screenshots = 0u64;
    let mut removed_ax = 0u64;
    let mut candidate_artifact_paths: HashSet<String> = HashSet::new();
    let mut still_referenced_paths: HashSet<String> = HashSet::new();
    let mut rewritten = String::with_capacity(raw_jsonl.len());

    for line in raw_jsonl.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut step: TrajectoryStep = serde_json::from_str(trimmed)?;
        if step.seq == seq {
            found = true;
            for art in &step.artifacts {
                if is_safe_artifact_rel_path(&art.path) {
                    candidate_artifact_paths.insert(art.path.clone());
                }
                removed_artifacts = removed_artifacts.saturating_add(1);
                if art.kind == "screenshot" || art.kind == "canvas" {
                    removed_screenshots = removed_screenshots.saturating_add(1);
                } else if art.kind == "ax_tree" || art.kind == "elements" {
                    removed_ax = removed_ax.saturating_add(1);
                }
            }
            step.artifacts.clear();
            step.resolved_target = None;
            step.response = Some(json!({
                "redacted": true,
                "redaction_reason": clean_reason,
            }));
        } else {
            for art in &step.artifacts {
                if is_safe_artifact_rel_path(&art.path) {
                    still_referenced_paths.insert(art.path.clone());
                }
            }
        }
        rewritten.push_str(&serde_json::to_string(&step)?);
        rewritten.push('\n');
    }

    if !found {
        return Err(CoreError::coded(
            "NOT_FOUND",
            format!("Step seq={seq} not found in {}", jsonl_path.display()),
        ));
    }

    // Intent-first atomic commit: swap the rewritten JSONL stream and manifest BEFORE
    // unlinking any artifact files, and only remove artifacts with zero remaining references.
    write_private_atomic(&jsonl_path, rewritten.as_bytes())?;
    manifest.summary.artifact_count = manifest
        .summary
        .artifact_count
        .saturating_sub(removed_artifacts);
    manifest.summary.screenshot_count = manifest
        .summary
        .screenshot_count
        .saturating_sub(removed_screenshots);
    manifest.summary.ax_snapshot_count = manifest
        .summary
        .ax_snapshot_count
        .saturating_sub(removed_ax);
    if !manifest.annotations.redacted_steps.contains(&seq) {
        manifest.annotations.redacted_steps.push(seq);
        manifest.annotations.redacted_steps.sort_unstable();
    }
    write_manifest_atomic(session_dir, &manifest)?;

    for rel_path in candidate_artifact_paths {
        if still_referenced_paths.contains(&rel_path) {
            continue;
        }
        let target = session_dir.join(&rel_path);
        if let Ok(meta) = fs::symlink_metadata(&target)
            && !meta.file_type().is_symlink()
            && meta.file_type().is_file()
        {
            let _ = fs::remove_file(&target);
        }
    }
    Ok(manifest)
}

fn is_safe_artifact_rel_path(rel: &str) -> bool {
    let p = Path::new(rel);
    let mut comps = p.components();
    matches!(comps.next(), Some(Component::Normal(c)) if c == OsStr::new("artifacts"))
        && matches!(comps.next(), Some(Component::Normal(_)))
        && comps.next().is_none()
}

/// Compute a fast 64-bit perceptual difference hash (9x8 grayscale horizontal gradient) directly
/// from an in-memory 8-bit `RgbImage` without any PNG/JPEG decode or full-frame grayscale copy.
/// Uses strided box-averaging across each 9x8 cell (< 0.2 ms on 1179x2556 screenshots).
pub(crate) fn compute_dhash64_rgb(rgb: &image::RgbImage) -> u64 {
    let (w, h) = rgb.dimensions();
    if w == 0 || h == 0 {
        return 0;
    }
    let mut cells = [[0u32; 9]; 8];
    for (cy, row) in cells.iter_mut().enumerate() {
        let y0 = (cy as u32 * h) / 8;
        let y1 = (((cy as u32 + 1) * h) / 8).max(y0 + 1).min(h);
        let y_step = ((y1 - y0) / 8).max(1);
        for (cx, cell) in row.iter_mut().enumerate() {
            let x0 = (cx as u32 * w) / 9;
            let x1 = (((cx as u32 + 1) * w) / 9).max(x0 + 1).min(w);
            let x_step = ((x1 - x0) / 8).max(1);
            let mut sum = 0u64;
            let mut count = 0u64;
            let mut y = y0;
            while y < y1 {
                let mut x = x0;
                while x < x1 {
                    let p = rgb.get_pixel(x, y).0;
                    // Rec.601 integer luma: (77*R + 150*G + 29*B) >> 8
                    let luma =
                        (u64::from(p[0]) * 77 + u64::from(p[1]) * 150 + u64::from(p[2]) * 29) >> 8;
                    sum += luma;
                    count += 1;
                    x += x_step;
                }
                y += y_step;
            }
            *cell = sum.checked_div(count).unwrap_or(0) as u32;
        }
    }
    let mut hash = 0u64;
    let mut bit = 0u32;
    for row in &cells {
        for x in 0..8 {
            if row[x] > row[x + 1] {
                hash |= 1u64 << bit;
            }
            bit += 1;
        }
    }
    hash
}

/// Compute a fast 64-bit perceptual difference hash (9x8 grayscale horizontal gradient) from an
/// encoded PNG/JPEG frame. Used for zero-cost offline detection of no-op taps and screen jumps.
fn compute_dhash64(bytes: &[u8]) -> Option<u64> {
    let img = image::load_from_memory(bytes).ok()?;
    Some(compute_dhash64_rgb(&img.into_rgb8()))
}

/// Strip heavy `elements` arrays from a trajectory step's inline `response` when an `ax_tree` /
/// `elements` artifact file was already staged, replacing them with an `"elements_artifact"` link.
fn strip_duplicate_elements_from_response(resp: &mut Value, art_path: &str) {
    if let Some(obj) = resp.as_object_mut() {
        if obj.get("elements").is_some_and(Value::is_array) {
            obj.remove("elements");
            obj.insert(
                "elements_artifact".to_string(),
                Value::String(art_path.to_string()),
            );
        }
        if let Some(obs) = obj.get_mut("observation").and_then(Value::as_object_mut)
            && obs.get("elements").is_some_and(Value::is_array)
        {
            obs.remove("elements");
            obs.insert(
                "elements_artifact".to_string(),
                Value::String(art_path.to_string()),
            );
        }
    }
}

/// Hoist first-seen `_meta` entries onto `manifest.environment.session_mcp_meta` and emit only
/// first-seen or changed entries on `TrajectoryStep.mcp_meta` to eliminate per-step bloat.
fn hoist_and_delta_mcp_meta(
    session_meta: &mut BTreeMap<String, Value>,
    step_meta: Option<Value>,
) -> Option<Value> {
    let val = step_meta?;
    let Value::Object(map) = val else {
        return Some(val);
    };
    let mut delta = Map::new();
    for (k, v) in map {
        let is_transient = k == "progressToken" || k == "request_id" || k == "traceparent";
        if is_transient {
            delta.insert(k, v);
            continue;
        }
        match session_meta.get(&k) {
            Some(existing) if existing == &v => {
                // Already recorded identically on manifest.environment.session_mcp_meta.
            }
            Some(_) => {
                // Value changed mid-session: emit delta on this step (keep original on manifest).
                delta.insert(k, v);
            }
            None => {
                // First occurrence: hoist to manifest AND emit on this step for backward compat.
                session_meta.insert(k.clone(), v.clone());
                delta.insert(k, v);
            }
        }
    }
    if delta.is_empty() {
        None
    } else {
        Some(Value::Object(delta))
    }
}

/// Explicitly attach an external coding-agent transcript (Claude Code, Codex CLI, Antigravity,
/// or generic JSONL) to a recorded trajectory session with zero runtime overhead on the model.
/// Streams line-by-line to stay memory-safe on large transcripts and aligns tool calls to
/// recorded `device_steps`.
pub fn attach_agent_transcript(
    session_dir: &Path,
    transcript_path: &Path,
    agent_hint: Option<&str>,
    user_prompt_override: Option<&str>,
    final_result_override: Option<&str>,
) -> CoreResult<AttachTranscriptReport> {
    attach_agent_transcript_with_fallbacks(
        session_dir,
        transcript_path,
        agent_hint,
        user_prompt_override,
        final_result_override,
        None,
    )
}

/// Like [`attach_agent_transcript`], with an optional low-precedence `final_result_fallback`
/// (e.g., Claude Code hook `last_assistant_message`) that never overwrites existing manual
/// `manifest.annotations.final_result` entries.
pub fn attach_agent_transcript_with_fallbacks(
    session_dir: &Path,
    transcript_path: &Path,
    agent_hint: Option<&str>,
    user_prompt_override: Option<&str>,
    final_result_override: Option<&str>,
    final_result_fallback: Option<&str>,
) -> CoreResult<AttachTranscriptReport> {
    validate_session_dir_non_symlink(session_dir)?;
    let t_meta = fs::symlink_metadata(transcript_path).map_err(|err| {
        CoreError::coded(
            "IO_ERROR",
            format!(
                "Failed to inspect transcript {}: {err}",
                transcript_path.display()
            ),
        )
    })?;
    if t_meta.file_type().is_symlink() || !t_meta.file_type().is_file() {
        return Err(CoreError::coded(
            "UNSAFE_PATH",
            format!(
                "Refusing non-regular or symlink transcript file: {}",
                transcript_path.display()
            ),
        ));
    }
    if t_meta.len() > MAX_TRANSCRIPT_BYTES {
        return Err(CoreError::coded(
            "TRANSCRIPT_TOO_LARGE",
            format!(
                "Transcript file ({} bytes) exceeds 128 MiB limit.",
                t_meta.len()
            ),
        ));
    }

    let manifest_path = session_dir.join("manifest.json");
    let raw_manifest = fs::read_to_string(&manifest_path)?;
    let mut manifest: TrajectoryManifest = serde_json::from_str(&raw_manifest)?;

    let transcripts_dir = session_dir.join("transcripts");
    ensure_private_dir(&transcripts_dir)?;

    let explicit_agent = agent_hint
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"))
        .map(|s| s.to_ascii_lowercase());

    // Open the source transcript BEFORE creating any hidden `.transcript.*.tmp` file, and guard
    // the temp file with an RAII `TempFileGuard` so any error or unwind cleans it up automatically.
    let mut reader = BufReader::new(File::open(transcript_path)?);
    let tmp_name = format!(".transcript.{}.tmp", uuid::Uuid::new_v4().simple());
    let tmp_path = transcripts_dir.join(tmp_name);
    let mut tmp_guard = TempFileGuard::new(tmp_path.clone());
    let mut tmp_opts = OpenOptions::new();
    tmp_opts.create_new(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        tmp_opts.mode(0o600);
    }
    let mut writer = BufWriter::new(tmp_opts.open(&tmp_path)?);

    let mut detected_agent: Option<String> = explicit_agent;
    let mut parsed_turns: Vec<(Option<u64>, AgentTranscriptTurn)> = Vec::new();
    let mut line_buf = String::new();
    let mut line_idx = 0usize;

    loop {
        line_buf.clear();
        let n = reader.read_line(&mut line_buf)?;
        if n == 0 {
            break;
        }
        let trimmed = line_buf.trim();
        if trimmed.is_empty() {
            continue;
        }
        line_idx += 1;
        if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
            if detected_agent.is_none() && line_idx <= 100 {
                detected_agent = detect_transcript_agent_line(&val);
            }
            if let Some((ts_ms, turn)) = parse_transcript_line(&val) {
                parsed_turns.push((ts_ms, turn));
            }
            let safe_val = redact_trajectory_value(&val);
            if let Ok(serialized) = serde_json::to_string(&safe_val) {
                writeln!(writer, "{serialized}")?;
                continue;
            }
        }
        writeln!(writer, "{}", redact_trajectory_text(trimmed))?;
    }
    writer.flush()?;
    drop(writer);

    let detected_agent = detected_agent.unwrap_or_else(|| "generic".to_string());
    let ts_compact = format_compact_utc(now_epoch_ms());
    let short_id = &uuid::Uuid::new_v4().simple().to_string()[..6];
    let safe_agent = sanitize_filename_token(&detected_agent, 20);
    let stored_rel = format!("transcripts/{safe_agent}_{ts_compact}_{short_id}.jsonl");
    let stored_full = session_dir.join(&stored_rel);
    fs::rename(&tmp_path, &stored_full)?;
    tmp_guard.disarm();

    let device_steps = load_trajectory_steps(session_dir)?;

    let win_start = manifest
        .lock
        .acquired_at_ms
        .saturating_sub(TRANSCRIPT_WINDOW_SLACK_MS);
    let win_end = manifest
        .lock
        .ended_at_ms
        .unwrap_or_else(now_epoch_ms)
        .saturating_add(TRANSCRIPT_WINDOW_SLACK_MS);

    let has_in_window = parsed_turns
        .iter()
        .any(|(ts, _)| ts.is_some_and(|t| t >= win_start && t <= win_end));

    let mut windowed_turns: Vec<(Option<u64>, AgentTranscriptTurn)> = if has_in_window {
        let mut out = Vec::new();
        let preceding_user = parsed_turns
            .iter()
            .rev()
            .find(|(ts, turn)| {
                ts.is_some_and(|t| t < win_start)
                    && matches!(turn.role.as_str(), "user" | "human")
                    && turn.text.is_some()
            })
            .cloned();
        let has_user_in_window = parsed_turns.iter().any(|(ts, turn)| {
            ts.is_some_and(|t| t >= win_start && t <= win_end)
                && matches!(turn.role.as_str(), "user" | "human")
                && turn.text.is_some()
        });
        if !has_user_in_window && let Some(u) = preceding_user {
            out.push(u);
        }
        for item in parsed_turns {
            if item.0.is_some_and(|t| t >= win_start && t <= win_end) {
                out.push(item);
            }
        }
        out
    } else {
        parsed_turns
    };

    let aligned_tool_call_count = align_tool_calls_with_steps(&mut windowed_turns, &device_steps);

    let mut extracted_prompt: Option<String> = None;
    let mut extracted_final: Option<String> = None;
    let mut turns: Vec<AgentTranscriptTurn> = Vec::with_capacity(windowed_turns.len());
    for (idx, (_, mut turn)) in windowed_turns.into_iter().enumerate() {
        turn.turn_index = idx + 1;
        if matches!(turn.role.as_str(), "user" | "human")
            && extracted_prompt.is_none()
            && turn.text.is_some()
        {
            extracted_prompt = turn.text.clone();
        }
        if matches!(turn.role.as_str(), "assistant" | "model") && turn.text.is_some() {
            extracted_final = turn.text.clone();
        }
        turns.push(turn);
    }

    // Re-read manifest.json under the session file lock so concurrent finalization or
    // annotation updates cannot be clobbered during streaming transcript processing.
    let mut file_lock = acquire_session_file_lock(session_dir)?;
    if let Ok(fresh_raw) = fs::read_to_string(&manifest_path)
        && let Ok(fresh_manifest) = serde_json::from_str::<TrajectoryManifest>(&fresh_raw)
    {
        manifest = fresh_manifest;
    }
    if manifest.status != "active" {
        file_lock.mark_remove_on_drop();
    }

    let user_prompt = user_prompt_override
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(redact_trajectory_text)
        .or_else(|| manifest.annotations.user_prompt.clone())
        .or(extracted_prompt);
    let final_response = final_result_override
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(redact_trajectory_text)
        .or_else(|| manifest.annotations.final_result.clone())
        .or_else(|| {
            final_result_fallback
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(redact_trajectory_text)
        })
        .or(extracted_final);

    if user_prompt.is_some() {
        manifest.annotations.user_prompt = user_prompt.clone();
    }
    if final_response.is_some() {
        manifest.annotations.final_result = final_response.clone();
    }

    let thinking_count = turns.iter().filter(|t| t.thinking.is_some()).count();
    let tool_call_count: usize = turns.iter().map(|t| t.tool_calls.len()).sum();
    let attached_at_utc = format_utc_ms(now_epoch_ms());
    let stitched_rel = "stitched_trajectory.json".to_string();

    manifest
        .attached_transcripts
        .push(AttachedTranscriptRecord {
            agent: detected_agent.clone(),
            source_filename: transcript_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("transcript.jsonl")
                .to_string(),
            stored_path: stored_rel.clone(),
            stitched_path: stitched_rel.clone(),
            attached_at_utc: attached_at_utc.clone(),
            turn_count: turns.len(),
            thinking_count,
            tool_call_count,
        });
    write_manifest_atomic(session_dir, &manifest)?;

    let stitched = StitchedTrajectory {
        schema_version: STITCHED_SCHEMA_VERSION.to_string(),
        generated_at_utc: attached_at_utc,
        agent: detected_agent.clone(),
        manifest: manifest.clone(),
        user_prompt: user_prompt.clone(),
        final_response: final_response.clone(),
        agent_turns: turns.clone(),
        device_steps: device_steps.clone(),
    };
    let stitched_full = session_dir.join(&stitched_rel);
    write_private_atomic(&stitched_full, &serde_json::to_vec_pretty(&stitched)?)?;

    Ok(AttachTranscriptReport {
        ok: true,
        session_id: manifest.session_id,
        session_dir: session_dir.display().to_string(),
        agent: detected_agent,
        stored_transcript_path: stored_full.display().to_string(),
        stitched_trajectory_path: stitched_full.display().to_string(),
        turn_count: turns.len(),
        thinking_count,
        tool_call_count,
        aligned_tool_call_count,
        device_step_count: device_steps.len(),
        has_user_prompt: user_prompt.is_some(),
        has_final_response: final_response.is_some(),
    })
}

fn load_trajectory_steps(session_dir: &Path) -> CoreResult<Vec<TrajectoryStep>> {
    let path = session_dir.join("trajectory.jsonl");
    let Ok(meta) = fs::symlink_metadata(&path) else {
        return Ok(Vec::new());
    };
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return Ok(Vec::new());
    }
    let mut reader = BufReader::new(File::open(&path)?);
    let mut steps = Vec::new();
    let mut buf = Vec::new();
    loop {
        buf.clear();
        let n = reader.read_until(b'\n', &mut buf)?;
        if n == 0 {
            break;
        }
        let Ok(line) = std::str::from_utf8(&buf) else {
            continue;
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(step) = serde_json::from_str::<TrajectoryStep>(trimmed) {
            steps.push(step);
        }
    }
    Ok(steps)
}

fn normalize_tool_method(name: &str) -> String {
    let lower = name.trim().to_ascii_lowercase();
    let without_ns = lower
        .strip_prefix("default_api:")
        .or_else(|| lower.strip_prefix("functions."))
        .or_else(|| lower.strip_prefix("functions:"))
        .unwrap_or(&lower);
    let stripped = without_ns
        .rsplit("__")
        .next()
        .unwrap_or(without_ns)
        .trim_start_matches("mcp_");
    let stripped = stripped
        .rsplit_once("_phone_")
        .map(|(_, r)| r)
        .or_else(|| stripped.rsplit_once("_android_").map(|(_, r)| r))
        .unwrap_or(stripped);
    let without_tool = stripped
        .strip_prefix("phone_")
        .or_else(|| stripped.strip_prefix("android_"))
        .unwrap_or(stripped);
    without_tool
        .split(':')
        .next()
        .unwrap_or(without_tool)
        .to_string()
}

fn align_tool_calls_with_steps(
    turns: &mut [(Option<u64>, AgentTranscriptTurn)],
    steps: &[TrajectoryStep],
) -> usize {
    if steps.is_empty() {
        return 0;
    }
    let mut used_steps = vec![false; steps.len()];
    let mut aligned = 0usize;

    for (turn_ts, turn) in turns.iter_mut() {
        for tc in &mut turn.tool_calls {
            let norm = normalize_tool_method(&tc.name);
            let mut best_idx: Option<usize> = None;
            let mut best_dist = u64::MAX;

            for (i, step) in steps.iter().enumerate() {
                if used_steps[i] {
                    continue;
                }
                let step_norm = normalize_tool_method(&step.method);
                let method_matches = step_norm == norm
                    || (norm == "control_lock" && step_norm.starts_with("control_lock"));
                if !method_matches {
                    continue;
                }
                if let Some(t_ms) = *turn_ts {
                    let dist = step.ts_ms.abs_diff(t_ms);
                    if dist <= TRANSCRIPT_WINDOW_SLACK_MS && dist < best_dist {
                        best_dist = dist;
                        best_idx = Some(i);
                    }
                } else {
                    best_idx = Some(i);
                    break;
                }
            }
            if let Some(i) = best_idx {
                used_steps[i] = true;
                tc.matched_step_seqs.push(steps[i].seq);
                aligned += 1;
            }
        }
    }
    aligned
}

fn parse_rfc3339_ms(raw: &str) -> Option<u64> {
    DateTime::parse_from_rfc3339(raw)
        .ok()
        .and_then(|dt| u64::try_from(dt.timestamp_millis()).ok())
}

fn is_injected_boilerplate_prompt(text: &str) -> bool {
    let t = text.trim_start();
    t.starts_with("# AGENTS.md")
        || t.starts_with("<environment_context>")
        || t.starts_with("<INSTRUCTIONS>")
        || t.starts_with("<permissions instructions>")
        || t.starts_with("<collaboration_mode>")
        || t.starts_with("<local-command-caveat>")
        || t.starts_with("<command-name>")
}

fn detect_transcript_agent_line(val: &Value) -> Option<String> {
    if matches!(
        val.get("type").and_then(Value::as_str),
        Some("response_item" | "session_meta" | "event_msg")
    ) {
        return Some("codex".to_string());
    }
    if val.get("message").is_some()
        && matches!(
            val.get("type").and_then(Value::as_str),
            Some("user" | "assistant" | "system")
        )
    {
        return Some("claude-code".to_string());
    }
    if val.get("thought").is_some()
        || val.get("truncated_fields").is_some()
        || val
            .get("parts")
            .and_then(Value::as_array)
            .is_some_and(|arr| {
                arr.iter()
                    .any(|p| p.get("thought").is_some() || p.get("functionCall").is_some())
            })
    {
        return Some("antigravity".to_string());
    }
    None
}

fn parse_transcript_line(val: &Value) -> Option<(Option<u64>, AgentTranscriptTurn)> {
    if val.get("isMeta").and_then(Value::as_bool) == Some(true)
        || val.get("isSidechain").and_then(Value::as_bool) == Some(true)
    {
        return None;
    }

    let ts_utc = val
        .get("timestamp")
        .or_else(|| val.get("ts_utc"))
        .or_else(|| val.get("created_at"))
        .and_then(Value::as_str)
        .map(ToString::to_string);
    let ts_ms = ts_utc.as_deref().and_then(parse_rfc3339_ms);

    // 1. Claude Code JSONL (`{ type, message: { role, content } }`)
    if let Some(msg) = val.get("message").and_then(Value::as_object) {
        let role = msg
            .get("role")
            .or_else(|| val.get("type"))
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_ascii_lowercase();
        let (thinking, mut text, tool_calls) = extract_content_blocks(msg.get("content"));
        if role == "user" && text.as_deref().is_some_and(is_injected_boilerplate_prompt) {
            text = None;
        }
        if thinking.is_some() || text.is_some() || !tool_calls.is_empty() {
            return Some((
                ts_ms,
                AgentTranscriptTurn {
                    turn_index: 0,
                    ts_utc,
                    role,
                    thinking,
                    text,
                    tool_calls,
                },
            ));
        }
        return None;
    }

    // 2. Codex CLI `response_item`
    if val.get("type").and_then(Value::as_str) == Some("response_item")
        && let Some(payload) = val.get("payload").and_then(Value::as_object)
    {
        let ptype = payload.get("type").and_then(Value::as_str).unwrap_or("");
        match ptype {
            "message" => {
                let role = payload
                    .get("role")
                    .and_then(Value::as_str)
                    .unwrap_or("assistant")
                    .to_ascii_lowercase();
                let (thinking, mut text, tool_calls) =
                    extract_content_blocks(payload.get("content"));
                if role == "user" && text.as_deref().is_some_and(is_injected_boilerplate_prompt) {
                    text = None;
                }
                if thinking.is_some() || text.is_some() || !tool_calls.is_empty() {
                    return Some((
                        ts_ms,
                        AgentTranscriptTurn {
                            turn_index: 0,
                            ts_utc,
                            role,
                            thinking,
                            text,
                            tool_calls,
                        },
                    ));
                }
            }
            "reasoning" => {
                let mut parts = Vec::new();
                for field in ["summary", "content"] {
                    if let Some(arr) = payload.get(field).and_then(Value::as_array) {
                        for item in arr {
                            if let Some(t) = item
                                .get("text")
                                .and_then(Value::as_str)
                                .or_else(|| item.as_str())
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                            {
                                parts.push(redact_trajectory_text(t));
                            }
                        }
                    }
                }
                if !parts.is_empty() {
                    return Some((
                        ts_ms,
                        AgentTranscriptTurn {
                            turn_index: 0,
                            ts_utc,
                            role: "assistant".to_string(),
                            thinking: Some(parts.join("\n")),
                            text: None,
                            tool_calls: Vec::new(),
                        },
                    ));
                }
            }
            "function_call" | "custom_tool_call" | "mcp_tool_call" => {
                let name = payload
                    .get("name")
                    .or_else(|| payload.get("tool_name"))
                    .and_then(Value::as_str)
                    .unwrap_or("unknown")
                    .to_string();
                let call_id = payload
                    .get("call_id")
                    .or_else(|| payload.get("id"))
                    .and_then(Value::as_str)
                    .map(ToString::to_string);
                let args = payload
                    .get("arguments")
                    .or_else(|| payload.get("input"))
                    .map(|a| sanitize_tool_call_arguments(&name, a));
                return Some((
                    ts_ms,
                    AgentTranscriptTurn {
                        turn_index: 0,
                        ts_utc,
                        role: "assistant".to_string(),
                        thinking: None,
                        text: None,
                        tool_calls: vec![TranscriptToolCall {
                            name,
                            id: call_id,
                            arguments: args,
                            matched_step_seqs: Vec::new(),
                        }],
                    },
                ));
            }
            _ => {}
        }
        return None;
    }

    // 3. Codex CLI `event_msg` (`user_message`, `agent_reasoning`, `agent_message`)
    if val.get("type").and_then(Value::as_str) == Some("event_msg")
        && let Some(payload) = val.get("payload").and_then(Value::as_object)
    {
        let ptype = payload.get("type").and_then(Value::as_str).unwrap_or("");
        match ptype {
            "user_message" => {
                if let Some(msg) = payload
                    .get("message")
                    .or_else(|| payload.get("text"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty() && !is_injected_boilerplate_prompt(s))
                {
                    return Some((
                        ts_ms,
                        AgentTranscriptTurn {
                            turn_index: 0,
                            ts_utc,
                            role: "user".to_string(),
                            thinking: None,
                            text: Some(redact_trajectory_text(msg)),
                            tool_calls: Vec::new(),
                        },
                    ));
                }
            }
            "agent_reasoning" => {
                if let Some(msg) = payload
                    .get("text")
                    .or_else(|| payload.get("reasoning"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    return Some((
                        ts_ms,
                        AgentTranscriptTurn {
                            turn_index: 0,
                            ts_utc,
                            role: "assistant".to_string(),
                            thinking: Some(redact_trajectory_text(msg)),
                            text: None,
                            tool_calls: Vec::new(),
                        },
                    ));
                }
            }
            "agent_message" => {
                if let Some(msg) = payload
                    .get("message")
                    .or_else(|| payload.get("text"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    return Some((
                        ts_ms,
                        AgentTranscriptTurn {
                            turn_index: 0,
                            ts_utc,
                            role: "assistant".to_string(),
                            thinking: None,
                            text: Some(redact_trajectory_text(msg)),
                            tool_calls: Vec::new(),
                        },
                    ));
                }
            }
            _ => {}
        }
        return None;
    }

    // 4. Antigravity / Gemini / OpenAI / Generic JSONL
    let role = val
        .get("role")
        .or_else(|| val.get("type"))
        .and_then(Value::as_str)
        .unwrap_or("unknown")
        .to_ascii_lowercase();
    let thinking = val
        .get("thinking")
        .or_else(|| val.get("thought"))
        .or_else(|| val.get("reasoning"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(redact_trajectory_text);
    let (block_thinking, block_text, mut tool_calls) =
        extract_content_blocks(val.get("content").or_else(|| val.get("parts")));
    let direct_text = val
        .get("text")
        .or_else(|| val.get("prompt"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(redact_trajectory_text);
    if let Some(arr) = val.get("tool_calls").and_then(Value::as_array) {
        for tc in arr {
            let func = tc.get("function").and_then(Value::as_object);
            let name_opt = tc
                .get("name")
                .and_then(Value::as_str)
                .or_else(|| func.and_then(|f| f.get("name")).and_then(Value::as_str));
            if let Some(name) = name_opt {
                let raw_args = tc
                    .get("arguments")
                    .or_else(|| tc.get("input"))
                    .or_else(|| func.and_then(|f| f.get("arguments")));
                let parsed_args = raw_args.map(|a| sanitize_tool_call_arguments(name, a));
                tool_calls.push(TranscriptToolCall {
                    name: name.to_string(),
                    id: tc
                        .get("id")
                        .and_then(Value::as_str)
                        .map(ToString::to_string),
                    arguments: parsed_args,
                    matched_step_seqs: Vec::new(),
                });
            }
        }
    }
    if let Some(name) = val
        .get("tool_name")
        .or_else(|| val.get("tool"))
        .and_then(Value::as_str)
    {
        tool_calls.push(TranscriptToolCall {
            name: name.to_string(),
            id: val
                .get("call_id")
                .and_then(Value::as_str)
                .map(ToString::to_string),
            arguments: val
                .get("arguments")
                .or_else(|| val.get("input"))
                .map(|a| sanitize_tool_call_arguments(name, a)),
            matched_step_seqs: Vec::new(),
        });
    }
    let final_thinking = thinking.or(block_thinking);
    let mut final_text = direct_text.or(block_text);
    if matches!(role.as_str(), "user" | "human")
        && final_text
            .as_deref()
            .is_some_and(is_injected_boilerplate_prompt)
    {
        final_text = None;
    }
    if final_thinking.is_some() || final_text.is_some() || !tool_calls.is_empty() {
        return Some((
            ts_ms,
            AgentTranscriptTurn {
                turn_index: 0,
                ts_utc,
                role,
                thinking: final_thinking,
                text: final_text,
                tool_calls,
            },
        ));
    }
    None
}

fn extract_content_blocks(
    content: Option<&Value>,
) -> (Option<String>, Option<String>, Vec<TranscriptToolCall>) {
    let Some(content) = content else {
        return (None, None, Vec::new());
    };
    if let Some(s) = content.as_str() {
        let trimmed = s.trim();
        let text = (!trimmed.is_empty()).then(|| redact_trajectory_text(trimmed));
        return (None, text, Vec::new());
    }
    let Some(arr) = content.as_array() else {
        return (None, None, Vec::new());
    };
    let mut thoughts = Vec::new();
    let mut texts = Vec::new();
    let mut tool_calls = Vec::new();

    for item in arr {
        if item.get("thought").and_then(Value::as_bool) == Some(true) {
            if let Some(t) = item
                .get("text")
                .or_else(|| item.get("thinking"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                thoughts.push(redact_trajectory_text(t));
            }
            continue;
        }
        if let Some(fc) = item.get("functionCall").and_then(Value::as_object) {
            if let Some(name) = fc.get("name").and_then(Value::as_str) {
                tool_calls.push(TranscriptToolCall {
                    name: name.to_string(),
                    id: fc
                        .get("id")
                        .and_then(Value::as_str)
                        .map(ToString::to_string),
                    arguments: fc
                        .get("args")
                        .or_else(|| fc.get("arguments"))
                        .map(|a| sanitize_tool_call_arguments(name, a)),
                    matched_step_seqs: Vec::new(),
                });
            }
            continue;
        }

        let btype = item.get("type").and_then(Value::as_str).unwrap_or("");
        match btype {
            "thinking" | "thought" | "reasoning" => {
                if let Some(t) = item
                    .get("thinking")
                    .or_else(|| item.get("text"))
                    .or_else(|| item.get("thought"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    thoughts.push(redact_trajectory_text(t));
                }
            }
            "text" | "input_text" | "output_text" => {
                if let Some(t) = item
                    .get("text")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    texts.push(redact_trajectory_text(t));
                }
            }
            "tool_use" | "tool_call" | "function_call" => {
                if let Some(name) = item.get("name").and_then(Value::as_str) {
                    tool_calls.push(TranscriptToolCall {
                        name: name.to_string(),
                        id: item
                            .get("id")
                            .or_else(|| item.get("call_id"))
                            .and_then(Value::as_str)
                            .map(ToString::to_string),
                        arguments: item
                            .get("input")
                            .or_else(|| item.get("arguments"))
                            .map(|a| sanitize_tool_call_arguments(name, a)),
                        matched_step_seqs: Vec::new(),
                    });
                }
            }
            "tool_result" | "image" | "document" => {}
            _ => {
                if let Some(t) = item
                    .get("text")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    texts.push(redact_trajectory_text(t));
                }
            }
        }
    }

    let thinking = (!thoughts.is_empty()).then(|| thoughts.join("\n"));
    let text = (!texts.is_empty()).then(|| texts.join("\n"));
    (thinking, text, tool_calls)
}

fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

fn format_utc_ms(ms: u64) -> String {
    DateTime::<Utc>::from_timestamp_millis(ms as i64)
        .map(|dt| dt.format("%Y-%m-%dT%H:%M:%S%.3fZ").to_string())
        .unwrap_or_else(|| "1970-01-01T00:00:00.000Z".to_string())
}

fn format_compact_utc(ms: u64) -> String {
    DateTime::<Utc>::from_timestamp_millis(ms as i64)
        .map(|dt| dt.format("%Y%m%dT%H%M%SZ").to_string())
        .unwrap_or_else(|| "19700101T000000Z".to_string())
}

fn sanitize_filename_token(raw: &str, max_len: usize) -> String {
    let cleaned: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_') {
                c
            } else {
                '_'
            }
        })
        .take(max_len)
        .collect();
    if cleaned.trim_matches('_').is_empty() {
        "item".to_string()
    } else {
        cleaned
    }
}

fn sanitize_opt_str(opt: Option<String>) -> Option<String> {
    opt.map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
}

fn hex_lower(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Scan `trajectory.jsonl` using raw-byte line framing (`read_until(b'\n')`) so a mid-file
/// torn or non-UTF-8 record never truncates sequence recovery. Returns the highest valid `seq`
/// observed (or the count of valid non-empty lines if higher) so the next step always receives
/// `max_seq + 1`.
fn recover_max_seq_from_jsonl(path: &Path) -> u64 {
    let Ok(file) = File::open(path) else {
        return 0;
    };
    let mut reader = BufReader::new(file);
    let mut buf = Vec::new();
    let mut max_seq = 0u64;
    let mut valid_lines = 0u64;
    loop {
        buf.clear();
        match reader.read_until(b'\n', &mut buf) {
            Ok(0) => break,
            Ok(_) => {
                let Ok(line) = std::str::from_utf8(&buf) else {
                    continue;
                };
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                valid_lines = valid_lines.saturating_add(1);
                if let Ok(val) = serde_json::from_str::<Value>(trimmed)
                    && let Some(seq) = val.get("seq").and_then(Value::as_u64)
                {
                    max_seq = max_seq.max(seq);
                }
            }
            Err(_) => break,
        }
    }
    max_seq.max(valid_lines)
}

fn count_files_in_dir(path: &Path) -> u64 {
    fs::read_dir(path)
        .map(|rd| rd.filter_map(Result::ok).count() as u64)
        .unwrap_or(0)
}

fn sum_dir_bytes(path: &Path) -> u64 {
    fs::read_dir(path)
        .map(|rd| {
            rd.filter_map(Result::ok)
                .filter_map(|e| e.metadata().ok())
                .map(|m| m.len())
                .sum()
        })
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// Trajectory Flywheel: Compiler (`trajectory compile`) & Cross-Run Failure Diff
// ---------------------------------------------------------------------------

/// Output format for [`compile_trajectory_to_flow`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompileFormat {
    #[default]
    Yaml,
    Js,
}

impl CompileFormat {
    pub fn parse(raw: &str) -> CoreResult<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "yaml" | "yml" | "maestro" => Ok(Self::Yaml),
            "js" | "quickjs" | "javascript" => Ok(Self::Js),
            other => Err(CoreError::coded(
                "INVALID_PARAMS",
                format!("Unsupported compile format {other:?}; expected 'yaml' or 'js'"),
            )),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Yaml => "yaml",
            Self::Js => "js",
        }
    }

    pub const fn file_extension(self) -> &'static str {
        match self {
            Self::Yaml => "yaml",
            Self::Js => "js",
        }
    }
}

/// Configuration for distilling a recorded trajectory session into a deterministic flow.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrajectoryCompileOptions {
    #[serde(default)]
    pub format: CompileFormat,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_range: Option<(u64, u64)>,
    #[serde(default = "compile_default_true")]
    pub parameterize_inputs: bool,
    #[serde(default = "compile_default_true")]
    pub emit_cache_sidecar: bool,
    #[serde(default)]
    pub include_failed_steps: bool,
}

const fn compile_default_true() -> bool {
    true
}

impl Default for TrajectoryCompileOptions {
    fn default() -> Self {
        Self {
            format: CompileFormat::Yaml,
            name: None,
            step_range: None,
            parameterize_inputs: true,
            emit_cache_sidecar: true,
            include_failed_steps: false,
        }
    }
}

/// Compiled deterministic flow (Maestro YAML or QuickJS) + multi-signal locator cache sidecar.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledTrajectoryFlow {
    pub format: CompileFormat,
    pub flow_name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub app_id: Option<String>,
    pub source_session_id: String,
    pub source_step_count: usize,
    pub compiled_step_count: usize,
    pub skipped_step_count: usize,
    pub redacted_or_tainted_skipped: usize,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub parameters: BTreeMap<String, String>,
    pub content: String,
    pub locator_cache: crate::locator_cache::SemanticLocatorCache,
}

/// Load a trajectory session's manifest and step list (rejecting symlinks).
pub fn load_trajectory_session(
    session_dir: &Path,
) -> CoreResult<(TrajectoryManifest, Vec<TrajectoryStep>)> {
    validate_session_dir_non_symlink(session_dir)?;
    let manifest_raw = fs::read_to_string(session_dir.join("manifest.json"))?;
    let manifest: TrajectoryManifest = serde_json::from_str(&manifest_raw)?;
    let mut steps = load_trajectory_steps(session_dir)?;
    if steps.is_empty() {
        let fallback = session_dir.join("steps.jsonl");
        if let Ok(meta) = fs::symlink_metadata(&fallback)
            && !meta.file_type().is_symlink()
            && meta.file_type().is_file()
        {
            let reader = BufReader::new(File::open(&fallback)?);
            for line in reader.lines().map_while(Result::ok) {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                if let Ok(step) = serde_json::from_str::<TrajectoryStep>(trimmed) {
                    steps.push(step);
                }
            }
        }
    }
    Ok((manifest, steps))
}

/// Distill a recorded trajectory session directory into a deterministic Maestro YAML or
/// QuickJS flow plus an optional [`crate::locator_cache::SemanticLocatorCache`] sidecar.
pub fn compile_trajectory_to_flow(
    session_dir: &Path,
    opts: &TrajectoryCompileOptions,
) -> CoreResult<CompiledTrajectoryFlow> {
    let (manifest, steps) = load_trajectory_session(session_dir)?;
    compile_steps_to_flow(Some(&manifest), &steps, opts)
}

#[derive(Debug, Clone)]
enum DistilledStep {
    LaunchApp {
        app_id: String,
        clear_state: bool,
    },
    TerminateApp {
        app_id: String,
    },
    OpenLink {
        url: String,
    },
    TapOn {
        label: Option<String>,
        id: Option<String>,
        point: Option<String>,
        double: bool,
        long_press_ms: Option<u64>,
    },
    InputText {
        value_expr: String,
        clear: bool,
        submit: bool,
    },
    PressKey {
        key: String,
        count: usize,
    },
    Scroll {
        direction: String,
    },
    Swipe {
        direction: String,
    },
    Home,
    Back,
    FillSecretPlaceholder {
        handle: String,
    },
}

/// Pure in-memory distillation from [`TrajectoryStep`]s into Maestro YAML or QuickJS.
pub fn compile_steps_to_flow(
    manifest: Option<&TrajectoryManifest>,
    steps: &[TrajectoryStep],
    opts: &TrajectoryCompileOptions,
) -> CoreResult<CompiledTrajectoryFlow> {
    let source_session_id = manifest
        .map(|m| m.session_id.clone())
        .unwrap_or_else(|| "inline".to_string());
    let redacted_set: std::collections::HashSet<u64> = manifest
        .map(|m| m.annotations.redacted_steps.iter().copied().collect())
        .unwrap_or_default();

    let mut inferred_app_id: Option<String> = None;
    let mut distilled: Vec<DistilledStep> = Vec::new();
    let mut parameters: BTreeMap<String, String> = BTreeMap::new();
    let mut locator_cache = crate::locator_cache::SemanticLocatorCache::new();
    let mut skipped_step_count = 0usize;
    let mut redacted_or_tainted_skipped = 0usize;
    let mut input_counter = 0usize;
    let mut url_counter = 0usize;

    for step in steps {
        if let Some((start, end)) = opts.step_range
            && (step.seq < start || step.seq > end)
        {
            skipped_step_count += 1;
            continue;
        }
        if redacted_set.contains(&step.seq) || step.flag_secure == Some(true) {
            redacted_or_tainted_skipped += 1;
            skipped_step_count += 1;
            continue;
        }
        if !step.ok && !opts.include_failed_steps {
            skipped_step_count += 1;
            continue;
        }

        if inferred_app_id.is_none()
            && let Some(ref fg) = step.foreground_app
            && !fg.trim().is_empty()
        {
            inferred_app_id = Some(fg.trim().to_string());
        }

        let norm_method = normalize_tool_method(&step.method);
        let req = &step.request;
        let action_verb = req
            .get("action")
            .and_then(Value::as_str)
            .map(normalize_tool_method)
            .unwrap_or_else(|| norm_method.clone());

        // Filter out read-only observations, locks, and wait polls
        if matches!(
            action_verb.as_str(),
            "observe"
                | "read"
                | "find"
                | "ax"
                | "status"
                | "devices"
                | "capabilities"
                | "apps"
                | "icons"
                | "control_lock"
                | "lock"
                | "wait"
                | "wait_ready"
                | "wait_auth"
                | "diagnose"
                | "doctor"
        ) {
            skipped_step_count += 1;
            continue;
        }

        match action_verb.as_str() {
            "launch" | "launch_app" => {
                if let Some(bid) = req
                    .get("bundle_id")
                    .or_else(|| req.get("app_id"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    inferred_app_id.get_or_insert_with(|| bid.to_string());
                    distilled.push(DistilledStep::LaunchApp {
                        app_id: bid.to_string(),
                        clear_state: req
                            .get("kill_existing")
                            .and_then(Value::as_bool)
                            .unwrap_or(false),
                    });
                } else {
                    skipped_step_count += 1;
                }
            }
            "terminate" | "terminate_app" => {
                if let Some(bid) = req
                    .get("bundle_id")
                    .or_else(|| req.get("app_id"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    distilled.push(DistilledStep::TerminateApp {
                        app_id: bid.to_string(),
                    });
                } else {
                    skipped_step_count += 1;
                }
            }
            "open_url" | "open_link" => {
                if let Some(raw_url) = req
                    .get("uri")
                    .or_else(|| req.get("url"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    let expr = if opts.parameterize_inputs {
                        url_counter += 1;
                        let var = format!("URL_{url_counter}");
                        parameters.insert(var.clone(), raw_url.to_string());
                        format!("{{{{{var}}}}}")
                    } else {
                        raw_url.to_string()
                    };
                    distilled.push(DistilledStep::OpenLink { url: expr });
                } else {
                    skipped_step_count += 1;
                }
            }
            "tap" | "double_tap" | "long_press" => {
                let target_label = step
                    .resolved_target
                    .as_ref()
                    .and_then(|v| v.get("label").and_then(Value::as_str))
                    .or_else(|| req.get("label").and_then(Value::as_str))
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string);
                let target_id = step
                    .resolved_target
                    .as_ref()
                    .and_then(|v| {
                        v.get("identifier")
                            .or_else(|| v.get("id"))
                            .and_then(Value::as_str)
                    })
                    .or_else(|| req.get("identifier").and_then(Value::as_str))
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string);
                let point = if target_label.is_none() && target_id.is_none() {
                    match (
                        req.get("x").and_then(Value::as_f64),
                        req.get("y").and_then(Value::as_f64),
                    ) {
                        (Some(x), Some(y)) => Some(format!("{x:.0},{y:.0}")),
                        _ => None,
                    }
                } else {
                    None
                };
                if target_label.is_none() && target_id.is_none() && point.is_none() {
                    skipped_step_count += 1;
                    continue;
                }

                // Populate semantic locator cache sidecar when enabled and cacheable
                if opts.emit_cache_sidecar {
                    let app = step
                        .foreground_app
                        .as_deref()
                        .or(inferred_app_id.as_deref())
                        .unwrap_or("unknown.app");
                    let fp = step
                        .pre_observation_id
                        .as_deref()
                        .unwrap_or("compiled_screen");
                    let intent = format!(
                        "{action_verb}:{}",
                        target_label
                            .as_deref()
                            .or(target_id.as_deref())
                            .or(point.as_deref())
                            .unwrap_or("target")
                    );
                    let role = step
                        .resolved_target
                        .as_ref()
                        .and_then(|v| v.get("role").and_then(Value::as_str))
                        .map(ToString::to_string);
                    let key = crate::locator_cache::LocatorCacheKey::new(app, fp, intent);
                    let bundle = crate::locator_cache::LocatorBundle {
                        ax_id: target_id.clone(),
                        role,
                        label: target_label.clone(),
                        row_anchor: None,
                        normalized_bbox: extract_normalized_bbox_from_target(
                            step.resolved_target.as_ref(),
                        ),
                        screen_fingerprint: Some(fp.to_string()),
                    };
                    locator_cache.upsert(key, bundle, &action_verb, false, false);
                }

                let hold_ms = if action_verb == "long_press" {
                    req.get("hold")
                        .and_then(Value::as_f64)
                        .map(|s| (s * 1000.0).round() as u64)
                        .or(Some(600))
                } else {
                    None
                };

                distilled.push(DistilledStep::TapOn {
                    label: target_label,
                    id: target_id,
                    point,
                    double: action_verb == "double_tap",
                    long_press_ms: hold_ms,
                });
            }
            "type_text" | "type" | "fill" => {
                let raw_text = req
                    .get("text")
                    .and_then(Value::as_str)
                    .unwrap_or("[REDACTED_TEXT]");
                input_counter += 1;
                let var = format!("INPUT_{input_counter}");
                let value_expr = if opts.parameterize_inputs || raw_text.contains("[REDACTED") {
                    parameters.insert(var.clone(), format!("example_input_{input_counter}"));
                    format!("{{{{{var}}}}}")
                } else {
                    raw_text.to_string()
                };
                distilled.push(DistilledStep::InputText {
                    value_expr,
                    clear: req.get("clear").and_then(Value::as_bool).unwrap_or(false),
                    submit: req.get("submit").and_then(Value::as_bool).unwrap_or(false),
                });
            }
            "press_key" | "key" => {
                if let Some(k) = req.get("key").and_then(Value::as_str) {
                    let count = req.get("count").and_then(Value::as_u64).unwrap_or(1) as usize;
                    distilled.push(DistilledStep::PressKey {
                        key: k.to_string(),
                        count: count.max(1),
                    });
                } else {
                    skipped_step_count += 1;
                }
            }
            "scroll" => {
                let dir = req
                    .get("direction")
                    .and_then(Value::as_str)
                    .unwrap_or("down")
                    .to_string();
                distilled.push(DistilledStep::Scroll { direction: dir });
            }
            "swipe" => {
                let dir = req.get("direction").and_then(Value::as_str).unwrap_or("up");
                if dir.eq_ignore_ascii_case("back") {
                    distilled.push(DistilledStep::Back);
                } else {
                    distilled.push(DistilledStep::Swipe {
                        direction: dir.to_string(),
                    });
                }
            }
            "home" => distilled.push(DistilledStep::Home),
            "fill_secret" => {
                let handle = req
                    .get("handle")
                    .and_then(Value::as_str)
                    .unwrap_or("env://SECRET_REF")
                    .to_string();
                distilled.push(DistilledStep::FillSecretPlaceholder { handle });
            }
            _ => {
                skipped_step_count += 1;
            }
        }
    }

    let flow_name = opts
        .name
        .clone()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| format!("compiled-{source_session_id}"));

    let content = match opts.format {
        CompileFormat::Yaml => render_compiled_yaml(
            &flow_name,
            inferred_app_id.as_deref(),
            &parameters,
            &distilled,
        ),
        CompileFormat::Js => render_compiled_js(
            &flow_name,
            inferred_app_id.as_deref(),
            &parameters,
            &distilled,
        ),
    };

    Ok(CompiledTrajectoryFlow {
        format: opts.format,
        flow_name,
        app_id: inferred_app_id,
        source_session_id,
        source_step_count: steps.len(),
        compiled_step_count: distilled.len(),
        skipped_step_count,
        redacted_or_tainted_skipped,
        parameters,
        content,
        locator_cache,
    })
}

fn extract_normalized_bbox_from_target(
    target: Option<&Value>,
) -> Option<crate::locator_cache::NormalizedBbox> {
    let obj = target?.as_object()?;
    let b = obj.get("normalized_bbox").and_then(Value::as_object)?;
    Some(crate::locator_cache::NormalizedBbox {
        x: b.get("x")?.as_f64()?,
        y: b.get("y")?.as_f64()?,
        width: b.get("width")?.as_f64()?,
        height: b.get("height")?.as_f64()?,
    })
}

fn yaml_escape_scalar(s: &str) -> String {
    serde_json::to_string(s).unwrap_or_else(|_| format!("\"{}\"", s.replace('"', "\\\"")))
}

fn render_compiled_yaml(
    flow_name: &str,
    app_id: Option<&str>,
    params: &BTreeMap<String, String>,
    steps: &[DistilledStep],
) -> String {
    let mut out = String::new();
    out.push_str(&format!("name: {}\n", yaml_escape_scalar(flow_name)));
    if let Some(bid) = app_id {
        out.push_str(&format!("appId: {}\n", yaml_escape_scalar(bid)));
    }
    if !params.is_empty() {
        out.push_str("env:\n");
        for (k, v) in params {
            out.push_str(&format!("  {k}: {}\n", yaml_escape_scalar(v)));
        }
    }
    out.push_str("---\n");
    if steps.is_empty() {
        out.push_str("- waitForAnimationToEnd\n");
        return out;
    }
    for step in steps {
        match step {
            DistilledStep::LaunchApp {
                app_id,
                clear_state,
            } => {
                if *clear_state {
                    out.push_str("- launchApp:\n");
                    out.push_str(&format!("    appId: {}\n", yaml_escape_scalar(app_id)));
                    out.push_str("    clearState: true\n");
                } else {
                    out.push_str(&format!("- launchApp: {}\n", yaml_escape_scalar(app_id)));
                }
            }
            DistilledStep::TerminateApp { app_id } => {
                out.push_str(&format!("- terminateApp: {}\n", yaml_escape_scalar(app_id)));
            }
            DistilledStep::OpenLink { url } => {
                out.push_str(&format!("- openLink: {}\n", yaml_escape_scalar(url)));
            }
            DistilledStep::TapOn {
                label,
                id,
                point,
                double,
                long_press_ms,
            } => {
                let verb = if *double {
                    "doubleTapOn"
                } else if long_press_ms.is_some() {
                    "longPressOn"
                } else {
                    "tapOn"
                };
                if label.is_some() && id.is_none() && point.is_none() && long_press_ms.is_none() {
                    out.push_str(&format!(
                        "- {verb}: {}\n",
                        yaml_escape_scalar(label.as_deref().unwrap_or(""))
                    ));
                } else {
                    out.push_str(&format!("- {verb}:\n"));
                    if let Some(l) = label {
                        out.push_str(&format!("    text: {}\n", yaml_escape_scalar(l)));
                    }
                    if let Some(i) = id {
                        out.push_str(&format!("    id: {}\n", yaml_escape_scalar(i)));
                    }
                    if let Some(p) = point {
                        out.push_str(&format!("    point: {}\n", yaml_escape_scalar(p)));
                    }
                    if let Some(ms) = long_press_ms {
                        out.push_str(&format!("    hold: {ms}\n"));
                    }
                }
            }
            DistilledStep::InputText {
                value_expr,
                clear,
                submit,
            } => {
                if !clear && !submit {
                    out.push_str(&format!(
                        "- inputText: {}\n",
                        yaml_escape_scalar(value_expr)
                    ));
                } else {
                    out.push_str("- inputText:\n");
                    out.push_str(&format!("    text: {}\n", yaml_escape_scalar(value_expr)));
                    if *clear {
                        out.push_str("    clear: true\n");
                    }
                    if *submit {
                        out.push_str("    submit: true\n");
                    }
                }
            }
            DistilledStep::PressKey { key, count } => {
                if *count <= 1 {
                    out.push_str(&format!("- pressKey: {}\n", yaml_escape_scalar(key)));
                } else {
                    out.push_str("- pressKey:\n");
                    out.push_str(&format!("    key: {}\n", yaml_escape_scalar(key)));
                    out.push_str(&format!("    count: {count}\n"));
                }
            }
            DistilledStep::Scroll { direction } => {
                out.push_str(&format!("- scroll: {}\n", yaml_escape_scalar(direction)));
            }
            DistilledStep::Swipe { direction } => {
                out.push_str(&format!("- swipe: {}\n", yaml_escape_scalar(direction)));
            }
            DistilledStep::Home => out.push_str("- home\n"),
            DistilledStep::Back => out.push_str("- back\n"),
            DistilledStep::FillSecretPlaceholder { handle } => {
                out.push_str(&format!(
                    "# secret_ref placeholder (inject out-of-band via `fill-secret --handle {}`)\n",
                    handle
                ));
            }
        }
    }
    out
}

fn render_compiled_js(
    flow_name: &str,
    app_id: Option<&str>,
    params: &BTreeMap<String, String>,
    steps: &[DistilledStep],
) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "// Compiled deterministic QuickJS script: {flow_name}\n"
    ));
    if let Some(bid) = app_id {
        out.push_str(&format!("// Target appId: {bid}\n"));
    }
    out.push_str("const inputArgs = (typeof args === 'object' && args) ? args : {};\n");
    for (k, v) in params {
        let js_key = k.to_ascii_lowercase();
        out.push_str(&format!(
            "const {js_key} = inputArgs[{k_lit}] ?? {v_lit};\n",
            k_lit = yaml_escape_scalar(k),
            v_lit = yaml_escape_scalar(v)
        ));
    }
    out.push_str("const results = [];\n");
    for step in steps {
        match step {
            DistilledStep::LaunchApp {
                app_id,
                clear_state,
            } => {
                out.push_str(&format!(
                    "results.push(phone.act({{ action: 'launch_app', bundle_id: {}, kill_existing: {} }}));\n",
                    yaml_escape_scalar(app_id),
                    clear_state
                ));
            }
            DistilledStep::TerminateApp { app_id } => {
                out.push_str(&format!(
                    "results.push(phone.act({{ action: 'terminate_app', bundle_id: {} }}));\n",
                    yaml_escape_scalar(app_id)
                ));
            }
            DistilledStep::OpenLink { url } => {
                let expr = js_template_expr(url);
                out.push_str(&format!(
                    "results.push(phone.act({{ action: 'open_url', uri: {expr} }}));\n"
                ));
            }
            DistilledStep::TapOn {
                label,
                id,
                point,
                double,
                long_press_ms,
            } => {
                let act = if *double {
                    "double_tap"
                } else if long_press_ms.is_some() {
                    "long_press"
                } else {
                    "tap"
                };
                let mut fields = vec![format!("action: '{act}'")];
                if let Some(l) = label {
                    fields.push(format!("label: {}", yaml_escape_scalar(l)));
                }
                if let Some(i) = id {
                    fields.push(format!("identifier: {}", yaml_escape_scalar(i)));
                }
                if let Some(p) = point
                    && let Some((x, y)) = p.split_once(',')
                {
                    fields.push(format!("x: {x}, y: {y}, coord_space: 'point'"));
                }
                if let Some(ms) = long_press_ms {
                    fields.push(format!("hold: {:.3}", (*ms as f64) / 1000.0));
                }
                out.push_str(&format!(
                    "results.push(phone.act({{ {} }}));\n",
                    fields.join(", ")
                ));
            }
            DistilledStep::InputText {
                value_expr,
                clear,
                submit,
            } => {
                let expr = js_template_expr(value_expr);
                out.push_str(&format!(
                    "results.push(phone.act({{ action: 'type_text', text: {expr}, clear: {clear}, submit: {submit} }}));\n"
                ));
            }
            DistilledStep::PressKey { key, count } => {
                out.push_str(&format!(
                    "results.push(phone.act({{ action: 'press_key', key: {}, count: {count} }}));\n",
                    yaml_escape_scalar(key)
                ));
            }
            DistilledStep::Scroll { direction } => {
                out.push_str(&format!(
                    "results.push(phone.act({{ action: 'scroll', direction: {} }}));\n",
                    yaml_escape_scalar(direction)
                ));
            }
            DistilledStep::Swipe { direction } => {
                out.push_str(&format!(
                    "results.push(phone.act({{ action: 'swipe', direction: {} }}));\n",
                    yaml_escape_scalar(direction)
                ));
            }
            DistilledStep::Home => {
                out.push_str("results.push(phone.act({ action: 'home' }));\n");
            }
            DistilledStep::Back => {
                out.push_str("results.push(phone.act({ action: 'swipe', direction: 'back' }));\n");
            }
            DistilledStep::FillSecretPlaceholder { handle } => {
                out.push_str(&format!(
                    "// secret_ref placeholder: invoke fill_secret({})\n",
                    yaml_escape_scalar(handle)
                ));
            }
        }
    }
    out.push_str("({ ok: true, steps: results.length, results });\n");
    out
}

fn js_template_expr(raw: &str) -> String {
    if let Some(inner) = raw.strip_prefix("{{").and_then(|s| s.strip_suffix("}}")) {
        inner.trim().to_ascii_lowercase()
    } else {
        yaml_escape_scalar(raw)
    }
}

/// Atomically persist a compiled flow (`0600`, refusing symlinks) and, if non-empty, its
/// sibling `<stem>.cache.yaml` sidecar. Returns `(flow_path, optional_cache_path)`.
pub fn save_compiled_flow(
    compiled: &CompiledTrajectoryFlow,
    out_path: &Path,
) -> CoreResult<(PathBuf, Option<PathBuf>)> {
    if let Ok(meta) = fs::symlink_metadata(out_path)
        && meta.file_type().is_symlink()
    {
        return Err(CoreError::coded(
            "UNSAFE_PATH",
            format!("Refusing symlink flow output path: {}", out_path.display()),
        ));
    }
    write_private_atomic(out_path, compiled.content.as_bytes())?;
    let cache_path = if !compiled.locator_cache.is_empty() {
        let stem = out_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("flow");
        let sidecar = out_path.with_file_name(format!("{stem}.cache.yaml"));
        compiled.locator_cache.save_to_path(&sidecar)?;
        Some(sidecar)
    } else {
        None
    };
    Ok((out_path.to_path_buf(), cache_path))
}

/// Classified root cause for cross-run trajectory failure diffing (`trajectory diff`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum FailureRootCause {
    Identical,
    AppVersionUiDrift,
    UnexpectedModalOrPermission,
    LatencyTimeoutRace,
    ForegroundAppSwitch,
    ActionNoop,
    ErrorCodeDivergence,
    StepCountMismatch,
}

/// Per-step alignment and delta record inside [`TrajectoryDiffReport`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepDiffEntry {
    pub index: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub golden_seq: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_seq: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub golden_method: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_method: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub golden_app: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_app: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub golden_ok: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_ok: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub golden_duration_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_duration_ms: Option<u64>,
    pub duration_delta_ms: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dhash_delta: Option<i16>,
    pub diverged: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// Cross-run trajectory regression diff report isolating the first divergence step and root cause.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrajectoryDiffReport {
    pub golden_session_id: String,
    pub candidate_session_id: String,
    pub aligned_steps: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_divergence_index: Option<usize>,
    pub root_cause: FailureRootCause,
    pub summary: String,
    pub latency_regression_ms: i64,
    pub step_diffs: Vec<StepDiffEntry>,
}

/// Compare two recorded trajectory session directories offline and isolate the first divergence.
pub fn diff_trajectory_runs(
    golden_dir: &Path,
    candidate_dir: &Path,
) -> CoreResult<TrajectoryDiffReport> {
    let (g_manifest, g_steps) = load_trajectory_session(golden_dir)?;
    let (c_manifest, c_steps) = load_trajectory_session(candidate_dir)?;
    Ok(diff_trajectory_steps(
        &g_manifest.session_id,
        &g_steps,
        &c_manifest.session_id,
        &c_steps,
    ))
}

/// Pure offline cross-run diff over two slices of [`TrajectoryStep`].
pub fn diff_trajectory_steps(
    golden_session_id: &str,
    golden: &[TrajectoryStep],
    candidate_session_id: &str,
    candidate: &[TrajectoryStep],
) -> TrajectoryDiffReport {
    let max_len = golden.len().max(candidate.len());
    let mut step_diffs = Vec::with_capacity(max_len);
    let mut first_divergence_index: Option<usize> = None;
    let mut root_cause = FailureRootCause::Identical;
    let mut total_golden_ms: i64 = 0;
    let mut total_cand_ms: i64 = 0;

    for idx in 0..max_len {
        let g = golden.get(idx);
        let c = candidate.get(idx);
        let g_ms = g.map(|s| s.duration_ms);
        let c_ms = c.map(|s| s.duration_ms);
        total_golden_ms += g_ms.unwrap_or(0) as i64;
        total_cand_ms += c_ms.unwrap_or(0) as i64;
        let duration_delta_ms = c_ms.unwrap_or(0) as i64 - g_ms.unwrap_or(0) as i64;
        let dhash_delta = match (
            g.and_then(|s| s.screen_dhash_distance),
            c.and_then(|s| s.screen_dhash_distance),
        ) {
            (Some(gd), Some(cd)) => Some(i16::from(cd) - i16::from(gd)),
            _ => None,
        };

        let (diverged, cause, reason) = match (g, c) {
            (Some(gs), Some(cs)) => classify_step_pair_divergence(gs, cs),
            (Some(gs), None) => (
                true,
                FailureRootCause::StepCountMismatch,
                Some(format!(
                    "Candidate ended early before golden step seq={} ({})",
                    gs.seq, gs.method
                )),
            ),
            (None, Some(cs)) => (
                true,
                FailureRootCause::StepCountMismatch,
                Some(format!(
                    "Candidate executed extra step seq={} ({})",
                    cs.seq, cs.method
                )),
            ),
            (None, None) => (false, FailureRootCause::Identical, None),
        };

        if diverged && first_divergence_index.is_none() {
            first_divergence_index = Some(idx);
            root_cause = cause;
        }

        step_diffs.push(StepDiffEntry {
            index: idx,
            golden_seq: g.map(|s| s.seq),
            candidate_seq: c.map(|s| s.seq),
            golden_method: g.map(|s| s.method.clone()),
            candidate_method: c.map(|s| s.method.clone()),
            golden_app: g.and_then(|s| s.foreground_app.clone()),
            candidate_app: c.and_then(|s| s.foreground_app.clone()),
            golden_ok: g.map(|s| s.ok),
            candidate_ok: c.map(|s| s.ok),
            golden_duration_ms: g_ms,
            candidate_duration_ms: c_ms,
            duration_delta_ms,
            dhash_delta,
            diverged,
            reason,
        });
    }

    let latency_regression_ms = total_cand_ms - total_golden_ms;
    let summary = match first_divergence_index {
        None => format!(
            "Runs matched across {max_len} step(s) (latency delta {latency_regression_ms:+}ms)."
        ),
        Some(idx) => {
            let detail = step_diffs
                .get(idx)
                .and_then(|d| d.reason.as_deref())
                .unwrap_or("step diverged");
            format!("First divergence at step #{idx} ({root_cause:?}): {detail}")
        }
    };

    TrajectoryDiffReport {
        golden_session_id: golden_session_id.to_string(),
        candidate_session_id: candidate_session_id.to_string(),
        aligned_steps: golden.len().min(candidate.len()),
        first_divergence_index,
        root_cause,
        summary,
        latency_regression_ms,
        step_diffs,
    }
}

fn classify_step_pair_divergence(
    gs: &TrajectoryStep,
    cs: &TrajectoryStep,
) -> (bool, FailureRootCause, Option<String>) {
    if let (Some(ga), Some(ca)) = (&gs.foreground_app, &cs.foreground_app)
        && !ga.eq_ignore_ascii_case(ca)
    {
        return (
            true,
            FailureRootCause::ForegroundAppSwitch,
            Some(format!("Foreground app switched from {ga:?} to {ca:?}")),
        );
    }

    if gs.ok && !cs.ok {
        let code = cs.error_code.as_deref().unwrap_or("UNKNOWN_ERROR");
        let msg = cs.error_message.as_deref().unwrap_or("");
        let low = format!("{code} {msg}").to_ascii_lowercase();
        let cause = if low.contains("alert")
            || low.contains("modal")
            || low.contains("permission")
            || low.contains("dialog")
        {
            FailureRootCause::UnexpectedModalOrPermission
        } else if low.contains("timeout") || low.contains("stale") || low.contains("wait") {
            FailureRootCause::LatencyTimeoutRace
        } else if low.contains("not_found")
            || low.contains("selector")
            || low.contains("no_match")
            || low.contains("element")
        {
            FailureRootCause::AppVersionUiDrift
        } else {
            FailureRootCause::ErrorCodeDivergence
        };
        return (
            true,
            cause,
            Some(format!(
                "Golden step succeeded but candidate failed with {code} ({msg})"
            )),
        );
    }

    if gs.screen_changed == Some(true) && cs.screen_changed == Some(false) {
        return (
            true,
            FailureRootCause::ActionNoop,
            Some(format!(
                "Action `{}` changed screen in golden run but was a no-op in candidate",
                cs.method
            )),
        );
    }

    if normalize_tool_method(&gs.method) != normalize_tool_method(&cs.method) {
        return (
            true,
            FailureRootCause::AppVersionUiDrift,
            Some(format!(
                "Method diverged: golden `{}` vs candidate `{}`",
                gs.method, cs.method
            )),
        );
    }

    if gs.duration_ms > 0
        && cs.duration_ms > gs.duration_ms.saturating_mul(3).max(gs.duration_ms + 2_000)
    {
        return (
            true,
            FailureRootCause::LatencyTimeoutRace,
            Some(format!(
                "Latency regression: {}ms -> {}ms",
                gs.duration_ms, cs.duration_ms
            )),
        );
    }

    (false, FailureRootCause::Identical, None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use tempfile::TempDir;

    #[test]
    fn fail_closed_opt_in_matrix_never_enables_accidentally() {
        let empty: HashMap<&str, &str> = HashMap::new();
        assert!(
            TrajectoryConfig::resolve_with_env(None, |k| empty.get(k).map(|v| (*v).into()))
                .is_none()
        );

        let only_flag = HashMap::from([(TRAJECTORY_CAPTURE_ENV, "1")]);
        assert!(
            TrajectoryConfig::resolve_with_env(None, |k| only_flag.get(k).map(|v| (*v).into()))
                .is_none()
        );

        let only_dir = HashMap::from([(TRAJECTORY_DIR_ENV, "/tmp/traj")]);
        assert!(
            TrajectoryConfig::resolve_with_env(None, |k| only_dir.get(k).map(|v| (*v).into()))
                .is_none()
        );

        for bad in ["", "0", "false", "yes", "on", "2"] {
            let env = HashMap::from([
                (TRAJECTORY_CAPTURE_ENV, bad),
                (TRAJECTORY_DIR_ENV, "/tmp/traj"),
            ]);
            assert!(
                TrajectoryConfig::resolve_with_env(None, |k| env.get(k).map(|v| (*v).into()))
                    .is_none(),
                "flag value {bad:?} must stay disabled"
            );
        }

        let blank_dir = HashMap::from([(TRAJECTORY_CAPTURE_ENV, "1"), (TRAJECTORY_DIR_ENV, "   ")]);
        assert!(
            TrajectoryConfig::resolve_with_env(None, |k| blank_dir.get(k).map(|v| (*v).into()))
                .is_none()
        );

        let expected_root = std::env::temp_dir().join("traj-ok");
        let expected_root_str = expected_root.to_string_lossy().into_owned();
        for good in ["1", "true", "TRUE", " True "] {
            let env = HashMap::from([
                (TRAJECTORY_CAPTURE_ENV, good),
                (TRAJECTORY_DIR_ENV, expected_root_str.as_str()),
            ]);
            let cfg = TrajectoryConfig::resolve_with_env(None, |k| env.get(k).map(|v| (*v).into()))
                .expect("expected enabled");
            assert_eq!(cfg.source, TrajectoryEnableSource::EnvVars);
            assert_eq!(cfg.root_dir, expected_root);
        }

        let cli_cfg =
            TrajectoryConfig::resolve_with_env(Some(Path::new("/tmp/cli-traj")), |_| None)
                .expect("CLI flag should enable");
        assert_eq!(cli_cfg.source, TrajectoryEnableSource::CliFlag);

        // Persistent config.toml enables capture when env var is unset, and explicit env=0 overrides it.
        let cfg_dir = std::env::temp_dir().join("cfg-traj");
        let from_cfg =
            TrajectoryConfig::resolve_with_env_and_config(None, |_| None, true, Some(&cfg_dir))
                .expect("config.toml should enable when env unset");
        assert_eq!(from_cfg.source, TrajectoryEnableSource::ConfigFile);
        assert_eq!(from_cfg.root_dir, cfg_dir);

        let env_disabled = HashMap::from([(TRAJECTORY_CAPTURE_ENV, "0")]);
        assert!(
            TrajectoryConfig::resolve_with_env_and_config(
                None,
                |k| env_disabled.get(k).map(|v| (*v).into()),
                true,
                Some(&cfg_dir),
            )
            .is_none(),
            "explicit env TRAJECTORY_CAPTURE=0 must disable config.toml capture"
        );
    }

    #[test]
    fn disabled_collector_writes_nothing() {
        let collector = TrajectoryCollector::disabled();
        assert!(!collector.is_enabled());
        let lease = TrajectoryLockSnapshot {
            owner: "agent-a".into(),
            owner_hash: "abcdef0123456789".into(),
            reason: "testing".into(),
            control_epoch: 1,
            expires_at_ms: now_epoch_ms() + 60_000,
        };
        collector.on_lock_acquired(&lease, "ipc");
        assert!(collector.begin_step("ipc", None, Some(&lease)).is_none());
        collector.on_lock_ended("released", "completed");
        assert!(!collector.status().enabled);
        assert!(!collector.status().active);
    }

    #[test]
    fn lock_lifecycle_records_steps_artifacts_and_redacts_sensitive_fields() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("trajectories");
        let cfg = TrajectoryConfig::explicit_dir(root.clone()).unwrap();
        let collector = TrajectoryCollector::new(
            Some(cfg),
            "agent-iphone",
            "0.11.0",
            "ios",
            Some("00008140-TEST".into()),
            "daemon",
            true,
            false,
            true,
        );

        assert!(!root.exists());
        assert!(collector.begin_step("ipc", None, None).is_none());

        let lease = TrajectoryLockSnapshot {
            owner: "codex".into(),
            owner_hash: "1122334455667788".into(),
            reason: "Verify Wi-Fi toggle".into(),
            control_epoch: 4,
            expires_at_ms: now_epoch_ms() + 300_000,
        };
        collector.on_lock_acquired(&lease, "ipc");
        let st = collector.status();
        assert!(st.active);
        let session_dir = PathBuf::from(st.active_session_dir.unwrap());
        assert!(session_dir.join("manifest.json").is_file());

        let tok = collector.begin_step("ipc", None, Some(&lease)).unwrap();
        let step_id = tok.step_id();
        collector.stage_artifact_for_step(
            step_id,
            false,
            "screenshot",
            "observe",
            "png",
            "image/png",
            b"\x89PNG\r\n\x1a\nfake-png-bytes",
            Some(1170),
            Some(2532),
        );
        collector.stage_json_artifact_for_step(
            step_id,
            "ax_tree",
            "observe_ax",
            &json!({
                "elements": [
                    {"role": "Button", "label": "OK", "password": false},
                    {"role": "SecureTextField", "value": "abcd1239", "password": true}
                ],
                "session_key": "example-test-placeholder"
            }),
        );
        collector.finish_step(
            Some(tok),
            StepRecordInput {
                method: "observe".into(),
                peer_pid: Some(4242),
                peer_uid: Some(1000),
                mcp_meta: Some(json!({ "traceparent": "00-123-456-01" })),
                request: json!({
                    "session_key": "example-test-placeholder",
                    "resume_token": "abcd1239",
                    "include_image": true
                }),
                ok: true,
                error_code: None,
                error_message: None,
                response: Some(json!({
                    "ok": true,
                    "observation_id": "obs_1_deadbeef",
                    "foreground_bundle": "com.apple.Preferences",
                    "inline_image": {
                        "mime_type": "image/png",
                        "data": "B".repeat(500)
                    },
                    "data_url": format!("data:image/png;base64,{}", "C".repeat(300))
                })),
            },
        );
        collector.on_lock_ended_for("1122334455667788", 4, "released", "completed");

        let manifest: TrajectoryManifest =
            serde_json::from_str(&fs::read_to_string(session_dir.join("manifest.json")).unwrap())
                .unwrap();
        assert_eq!(manifest.status, "completed");
        assert_eq!(manifest.summary.screenshot_count, 1);
        assert_eq!(manifest.summary.ax_snapshot_count, 1);

        let jsonl = fs::read_to_string(session_dir.join("trajectory.jsonl")).unwrap();
        assert!(!jsonl.contains("example-test-placeholder"));
        assert!(!jsonl.contains("abcd1239"));
        assert!(jsonl.contains("[omitted_base64 len=500]"));
        assert!(jsonl.contains("[omitted_base64 len=322]"));
        assert!(jsonl.contains("traceparent"));

        let ax_file = fs::read_dir(session_dir.join("artifacts"))
            .unwrap()
            .filter_map(Result::ok)
            .find(|e| e.file_name().to_string_lossy().ends_with(".json"))
            .unwrap();
        let ax_json: Value =
            serde_json::from_str(&fs::read_to_string(ax_file.path()).unwrap()).unwrap();
        assert_eq!(ax_json["elements"][1]["password"], json!(true));
        assert_eq!(
            ax_json["elements"][1]["value"],
            json!("<redacted:credential_field>")
        );
        assert_eq!(ax_json["elements"][0]["password"], json!(false));
        assert_eq!(ax_json["elements"][0]["label"], json!("OK"));
    }

    #[test]
    fn concurrent_steps_cannot_steal_artifacts_and_fifo_handoff_is_safe() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("traj");
        let collector = TrajectoryCollector::new(
            TrajectoryConfig::explicit_dir(root.clone()),
            "agent-iphone",
            "0.11.0",
            "ios",
            Some("00008140-TEST".into()),
            "daemon",
            true,
            false,
            true,
        );
        let lease_a = TrajectoryLockSnapshot {
            owner: "agent-a".into(),
            owner_hash: "aaaa1111".into(),
            reason: "task-a".into(),
            control_epoch: 1,
            expires_at_ms: now_epoch_ms() + 60_000,
        };
        collector.on_lock_acquired(&lease_a, "ipc");

        let tok_a = collector.begin_step("ipc", None, Some(&lease_a)).unwrap();
        let tok_b = collector.begin_step("ipc", None, Some(&lease_a)).unwrap();
        collector.stage_artifact_for_step(
            tok_a.step_id(),
            false,
            "screenshot",
            "from_a",
            "png",
            "image/png",
            b"\x89PNG\r\n\x1a\nfrom-a",
            None,
            None,
        );
        collector.stage_json_artifact_for_step(
            tok_b.step_id(),
            "ax_tree",
            "from_b",
            &json!({"b": 1}),
        );

        collector.finish_step(
            Some(tok_b),
            StepRecordInput {
                method: "read".into(),
                peer_pid: None,
                peer_uid: None,
                mcp_meta: None,
                request: json!({}),
                ok: true,
                error_code: None,
                error_message: None,
                response: Some(json!({"ok": true})),
            },
        );
        collector.finish_step(
            Some(tok_a),
            StepRecordInput {
                method: "observe".into(),
                peer_pid: None,
                peer_uid: None,
                mcp_meta: None,
                request: json!({}),
                ok: true,
                error_code: None,
                error_message: None,
                response: Some(json!({"ok": true})),
            },
        );

        let session_a_dir = PathBuf::from(collector.status().active_session_dir.unwrap());
        let steps_a = load_trajectory_steps(&session_a_dir).unwrap();
        let read_step = steps_a.iter().find(|s| s.method == "read").unwrap();
        let obs_step = steps_a.iter().find(|s| s.method == "observe").unwrap();
        assert_eq!(read_step.artifacts.len(), 1);
        assert!(read_step.artifacts[0].path.contains("from_b"));
        assert_eq!(obs_step.artifacts.len(), 1);
        assert!(obs_step.artifacts[0].path.contains("from_a"));

        let lease_b = TrajectoryLockSnapshot {
            owner: "agent-b".into(),
            owner_hash: "bbbb2222".into(),
            reason: "task-b".into(),
            control_epoch: 2,
            expires_at_ms: now_epoch_ms() + 60_000,
        };
        collector.on_lock_acquired(&lease_b, "ipc");
        collector.on_lock_ended_for("aaaa1111", 1, "released", "completed");
        assert!(
            collector.status().active,
            "late Agent A release must not kill Agent B session"
        );
    }

    #[test]
    fn typed_text_and_multi_bearer_and_codex_arguments_are_redacted() {
        let req = sanitize_request_for_trajectory(
            "act",
            &json!({"action": "type", "text": "example-test-placeholder"}),
        );
        assert_eq!(req["text"], json!("<redacted:text>"));
        assert_eq!(req["text_len"], json!(24));

        let multi = redact_trajectory_text(
            "Authorization: Bearer tokOne123 and BEARER tokTwo456 resume_token=abcd1239",
        );
        assert!(!multi.contains("tokOne123"));
        assert!(!multi.contains("tokTwo456"));
        assert!(!multi.contains("abcd1239"));

        let codex_val = redact_trajectory_value(&json!({
            "type": "function_call",
            "arguments": "{\"session_key\":\"abcd1239\",\"text\":\"hello-typed\"}"
        }));
        let args_str = codex_val["arguments"].as_str().unwrap();
        assert!(!args_str.contains("abcd1239"));
        assert!(!args_str.contains("hello-typed"));
    }

    #[test]
    fn attach_codex_and_gemini_transcripts_align_steps_and_skip_boilerplate() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("traj");
        let collector = TrajectoryCollector::new(
            TrajectoryConfig::explicit_dir(root.clone()),
            "agent-iphone",
            "0.11.0",
            "ios",
            Some("00008140-TEST".into()),
            "daemon",
            true,
            false,
            true,
        );
        let lease = TrajectoryLockSnapshot {
            owner: "codex".into(),
            owner_hash: "0011223344556677".into(),
            reason: "Inspect settings".into(),
            control_epoch: 1,
            expires_at_ms: now_epoch_ms() + 60_000,
        };
        collector.on_lock_acquired(&lease, "ipc");
        let session_dir = PathBuf::from(collector.status().active_session_dir.unwrap());
        let tok = collector.begin_step("ipc", None, Some(&lease));
        collector.finish_step(
            tok,
            StepRecordInput {
                method: "observe".into(),
                peer_pid: None,
                peer_uid: None,
                mcp_meta: None,
                request: json!({"include_image": true}),
                ok: true,
                error_code: None,
                error_message: None,
                response: Some(json!({"ok": true})),
            },
        );
        collector.on_lock_ended_for("0011223344556677", 1, "released", "completed");

        let transcript_file = tmp.path().join("codex-rollout.jsonl");
        let now_iso = format_utc_ms(now_epoch_ms());
        let codex_jsonl = format!(
            concat!(
                "{{\"type\":\"response_item\",\"timestamp\":\"{ts}\",\"payload\":{{\"type\":\"message\",\"role\":\"user\",\"content\":[{{\"type\":\"input_text\",\"text\":\"# AGENTS.md boilerplate\"}}]}}}}\n",
                "{{\"type\":\"response_item\",\"timestamp\":\"{ts}\",\"payload\":{{\"type\":\"message\",\"role\":\"user\",\"content\":[{{\"type\":\"input_text\",\"text\":\"Check iOS Wi-Fi settings\"}}]}}}}\n",
                "{{\"type\":\"response_item\",\"timestamp\":\"{ts}\",\"payload\":{{\"type\":\"reasoning\",\"summary\":[{{\"text\":\"I should call phone_observe first.\"}}]}}}}\n",
                "{{\"type\":\"response_item\",\"timestamp\":\"{ts}\",\"payload\":{{\"type\":\"function_call\",\"name\":\"phone_observe\",\"call_id\":\"fc_1\",\"arguments\":\"{{\\\"include_image\\\":true,\\\"session_key\\\":\\\"abcd1239\\\"}}\"}}}}\n",
                "{{\"type\":\"response_item\",\"timestamp\":\"{ts}\",\"payload\":{{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{{\"type\":\"output_text\",\"text\":\"Wi-Fi is connected.\"}}]}}}}\n"
            ),
            ts = now_iso
        );
        fs::write(&transcript_file, codex_jsonl).unwrap();

        let report = attach_agent_transcript(&session_dir, &transcript_file, None, None, None)
            .expect("attach transcript");
        assert_eq!(report.agent, "codex");
        assert_eq!(report.aligned_tool_call_count, 1);

        let stitched: StitchedTrajectory = serde_json::from_str(
            &fs::read_to_string(session_dir.join("stitched_trajectory.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(
            stitched.user_prompt.as_deref(),
            Some("Check iOS Wi-Fi settings")
        );
        assert_eq!(
            stitched.final_response.as_deref(),
            Some("Wi-Fi is connected.")
        );
        let tc = stitched
            .agent_turns
            .iter()
            .flat_map(|t| t.tool_calls.iter())
            .next()
            .unwrap();
        assert_eq!(tc.matched_step_seqs, vec![2]);

        let stored_raw = fs::read_to_string(&report.stored_transcript_path).unwrap();
        assert!(!stored_raw.contains("abcd1239"));

        let (thought, text, calls) = extract_content_blocks(Some(&json!([
            {"thought": true, "text": "private chain of thought"},
            {"functionCall": {"name": "phone_observe", "args": {"include_image": true}}},
            {"text": "Done checking."}
        ])));
        assert_eq!(thought.as_deref(), Some("private chain of thought"));
        assert_eq!(text.as_deref(), Some("Done checking."));
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "phone_observe");
    }

    #[test]
    fn path_traversal_and_process_shutdown_isolation() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("traj");
        assert!(resolve_session_dir(Some(&root), Some("../escape")).is_err());

        let proc_a = TrajectoryCollector::new(
            TrajectoryConfig::explicit_dir(root.clone()),
            "agent-iphone",
            "0.11.0",
            "ios",
            None,
            "daemon",
            true,
            false,
            true,
        );
        let proc_b = TrajectoryCollector::new(
            TrajectoryConfig::explicit_dir(root.clone()),
            "agent-iphone",
            "0.11.0",
            "ios",
            None,
            "cli",
            true,
            false,
            true,
        );
        let lease = TrajectoryLockSnapshot {
            owner: "agent-a".into(),
            owner_hash: "deadbeef".into(),
            reason: "long task".into(),
            control_epoch: 1,
            expires_at_ms: now_epoch_ms() + 60_000,
        };
        proc_a.on_lock_acquired(&lease, "ipc");
        let session_dir = PathBuf::from(proc_a.status().active_session_dir.unwrap());

        proc_b.on_process_shutdown();
        let manifest: TrajectoryManifest =
            serde_json::from_str(&fs::read_to_string(session_dir.join("manifest.json")).unwrap())
                .unwrap();
        assert_eq!(
            manifest.status, "active",
            "unrelated process shutdown must not interrupt active session on disk"
        );
    }

    #[test]
    fn multi_process_finalization_is_idempotent_and_preserves_released_manifest_and_newer_pointer()
    {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("traj");
        let dev = Some("00008140-TEST".to_string());

        let mk = |src: &'static str| {
            TrajectoryCollector::new(
                TrajectoryConfig::explicit_dir(root.clone()),
                "agent-iphone",
                "0.4.24",
                "ios",
                dev.clone(),
                src,
                true,
                false,
                true,
            )
        };
        let proc_owner = mk("mcp");
        let proc_idle_1 = mk("mcp");
        let proc_idle_2 = mk("mcp");
        let proc_next = mk("mcp");

        let lease_1 = TrajectoryLockSnapshot {
            owner: "tour-owner".into(),
            owner_hash: "aaaa1111".into(),
            reason: "tour".into(),
            control_epoch: 10,
            expires_at_ms: now_epoch_ms() + 60_000,
        };
        proc_owner.on_lock_acquired(&lease_1, "mcp");
        let sess1_dir = PathBuf::from(proc_owner.status().active_session_dir.unwrap());

        // Simulate idle sibling MCP processes reattaching during periodic lease sync.
        proc_idle_1.sync_with_lease(Some(&lease_1), None);
        proc_idle_2.sync_with_lease(Some(&lease_1), None);

        // Owner releases cleanly -> finalized with `end_reason: "released"`.
        proc_owner.on_lock_ended_for(
            &lease_1.owner_hash,
            lease_1.control_epoch,
            "released",
            "completed",
        );

        // Next session acquires lock and writes a new `.active_sessions` pointer.
        let lease_2 = TrajectoryLockSnapshot {
            owner: "vision-bench".into(),
            owner_hash: "bbbb2222".into(),
            reason: "vision".into(),
            control_epoch: 11,
            expires_at_ms: now_epoch_ms() + 60_000,
        };
        proc_next.on_lock_acquired(&lease_2, "mcp");
        let sess2_id = proc_next.status().active_session_id.unwrap();

        // Idle siblings wake up on their poll timer and see `lease_2` != `lease_1`.
        proc_idle_1.sync_with_lease(Some(&lease_2), None);
        proc_idle_2.sync_with_lease(Some(&lease_2), None);

        // Session 1 manifest MUST remain `released` with exact original step count (no duplicate
        // `control_lock_end (preempted)` rows).
        let manifest1: TrajectoryManifest =
            serde_json::from_str(&fs::read_to_string(sess1_dir.join("manifest.json")).unwrap())
                .unwrap();
        assert_eq!(manifest1.status, "completed");
        assert_eq!(manifest1.lock.end_reason.as_deref(), Some("released"));
        let end_rows: Vec<Value> = fs::read_to_string(sess1_dir.join("trajectory.jsonl"))
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str::<Value>(l).unwrap())
            .filter(|v| v.get("method").and_then(Value::as_str) == Some("control_lock_end"))
            .collect();
        assert_eq!(
            end_rows.len(),
            1,
            "control_lock_end must be written exactly once across sibling processes"
        );

        // Session 2's active pointer MUST still exist and point to session 2.
        let ptr = read_active_pointer(&root, &dev).expect("session 2 active pointer preserved");
        assert_eq!(ptr.session_id, sess2_id);
    }

    #[test]
    fn compute_dhash64_rgb_detects_identical_and_inverted_gradients() {
        let mut grad_lr = image::RgbImage::new(90, 80);
        let mut grad_rl = image::RgbImage::new(90, 80);
        for y in 0..80 {
            for x in 0..90 {
                let v = ((x * 255) / 89) as u8;
                grad_lr.put_pixel(x, y, image::Rgb([v, v, v]));
                grad_rl.put_pixel(x, y, image::Rgb([255 - v, 255 - v, 255 - v]));
            }
        }
        let h_lr = compute_dhash64_rgb(&grad_lr);
        let h_lr_2 = compute_dhash64_rgb(&grad_lr);
        let h_rl = compute_dhash64_rgb(&grad_rl);
        assert_eq!(h_lr, h_lr_2);
        assert_eq!((h_lr ^ h_rl).count_ones(), 64);
    }

    #[test]
    fn redact_trajectory_value_preserves_numeric_frame_dhash_and_hashes() {
        let input = serde_json::json!({
            "ax_sync": {
                "frame_dhash": "0000000000000000",
                "image_sha256": "1234567890123456",
                "observation_id": "obs-0001-1234567890123456"
            },
            "note": "card 4111111111111111 should still redact"
        });
        let redacted = redact_trajectory_value(&input);
        assert_eq!(
            redacted
                .pointer("/ax_sync/frame_dhash")
                .and_then(Value::as_str),
            Some("0000000000000000")
        );
        assert_eq!(
            redacted
                .pointer("/ax_sync/image_sha256")
                .and_then(Value::as_str),
            Some("1234567890123456")
        );
        assert_eq!(
            redacted
                .pointer("/ax_sync/observation_id")
                .and_then(Value::as_str),
            Some("obs-0001-1234567890123456")
        );
        assert!(
            redacted
                .get("note")
                .and_then(Value::as_str)
                .is_some_and(|s| s.contains("<redacted:card>"))
        );
    }

    #[test]
    fn sanitize_request_redacts_control_script_and_eval_payloads() {
        let ctrl_req = json!({
            "op": "type",
            "params": {
                "text": "example-typed-input-1234",
                "clipboard": "example-clip-input"
            }
        });
        let ctrl_sanitized = sanitize_request_for_trajectory("phone_control", &ctrl_req);
        assert_eq!(
            ctrl_sanitized
                .pointer("/params/text")
                .and_then(Value::as_str),
            Some("<redacted:text>")
        );
        assert_eq!(
            ctrl_sanitized
                .pointer("/params/clipboard")
                .and_then(Value::as_str),
            Some("<redacted:text>")
        );

        let script_req = json!({
            "code": "const x = 'example-test-placeholder';",
            "params": { "text": "inline-input" }
        });
        let script_sanitized = sanitize_request_for_trajectory("phone_script", &script_req);
        assert_eq!(
            script_sanitized.get("code").and_then(Value::as_str),
            Some("<redacted:script_code>")
        );
        assert_eq!(
            script_sanitized
                .pointer("/params/text")
                .and_then(Value::as_str),
            Some("<redacted:text>")
        );

        let eval_req = json!({
            "expression": "document.cookie",
            "js": "return 42;"
        });
        let eval_sanitized = sanitize_request_for_trajectory("phone_eval", &eval_req);
        assert_eq!(
            eval_sanitized.get("expression").and_then(Value::as_str),
            Some("<redacted:script_code>")
        );
        assert_eq!(
            eval_sanitized.get("js").and_then(Value::as_str),
            Some("<redacted:script_code>")
        );
    }

    #[test]
    fn sanitize_response_redacts_clipboard_get_text_across_shapes() {
        let direct_resp = json!({
            "ok": true,
            "text": "example-clipboard-contents",
            "has_text": true,
            "change_count": 7
        });
        let direct = sanitize_response_for_trajectory("clipboard_get", &json!({}), &direct_resp);
        assert_eq!(
            direct.get("text").and_then(Value::as_str),
            Some("<redacted:clipboard>")
        );
        assert_eq!(direct.get("text_len").and_then(Value::as_u64), Some(26));

        let compact_req = json!({ "op": "clipboard" });
        let compact =
            sanitize_response_for_trajectory("phone_describe", &compact_req, &direct_resp);
        assert_eq!(
            compact.get("text").and_then(Value::as_str),
            Some("<redacted:clipboard>")
        );

        let act_req = json!({ "action": "clipboard_get" });
        let act_resp = json!({ "ok": true, "result": { "text": "nested-clip-data" } });
        let act_clean = sanitize_response_for_trajectory("phone_act", &act_req, &act_resp);
        assert_eq!(
            act_clean.pointer("/result/text").and_then(Value::as_str),
            Some("<redacted:clipboard>")
        );
    }

    #[test]
    fn on_lock_ended_with_none_device_id_does_not_finalize_other_fleet_device() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("trajectories");
        let cfg = TrajectoryConfig::explicit_dir(root.clone()).unwrap();

        let dev_a = TrajectoryCollector::new(
            Some(cfg.clone()),
            "agent-iphone",
            "0.2.2",
            "ios",
            Some("00008140-DEV-A".into()),
            "mcp",
            true,
            false,
            true,
        );
        let default_unset = TrajectoryCollector::new(
            Some(cfg),
            "agent-iphone",
            "0.2.2",
            "ios",
            None,
            "mcp",
            true,
            false,
            true,
        );

        let lease_a = TrajectoryLockSnapshot {
            owner: "agent-a".into(),
            owner_hash: "aaaa1111".into(),
            reason: "work-a".into(),
            control_epoch: 1,
            expires_at_ms: now_epoch_ms() + 60_000,
        };
        dev_a.on_lock_acquired(&lease_a, "mcp");
        let sess_a_id = dev_a.status().active_session_id.expect("dev_a active");

        // Ending lock on the unscoped default collector MUST NOT hijack/finalize dev_a.
        default_unset.on_lock_ended("released", "completed");

        let ptr_a = read_active_pointer(&root, &Some("00008140-DEV-A".to_string()))
            .expect("dev_a pointer must remain intact");
        assert_eq!(ptr_a.session_id, sess_a_id);
        let manifest_a: TrajectoryManifest = serde_json::from_str(
            &fs::read_to_string(root.join(&sess_a_id).join("manifest.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(manifest_a.status, "active");
    }

    #[test]
    fn gc_trajectory_root_evicts_oldest_finalized_and_preserves_active() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("trajectories");
        let cfg = TrajectoryConfig::explicit_dir(root.clone()).unwrap();

        // Create 3 finalized sessions with distinct timestamps and payloads.
        let mut finalized_ids = Vec::new();
        for idx in 1..=3u64 {
            let collector = TrajectoryCollector::new(
                Some(cfg.clone()),
                "agent-iphone",
                "0.2.2",
                "ios",
                Some(format!("DEV-{idx}")),
                "mcp",
                true,
                false,
                true,
            );
            let lease = TrajectoryLockSnapshot {
                owner: format!("owner-{idx}"),
                owner_hash: format!("hash{idx:04}"),
                reason: "gc-test".into(),
                control_epoch: idx,
                expires_at_ms: now_epoch_ms() + 60_000,
            };
            collector.on_lock_acquired(&lease, "mcp");
            let sid = collector.status().active_session_id.unwrap();
            let blob = vec![b'x'; 2048];
            let _ = collector.stage_artifact_for_step(
                1,
                false,
                "other",
                "blob",
                "bin",
                "application/octet-stream",
                &blob,
                None,
                None,
            );
            collector.on_lock_ended("released", "completed");
            // Stamp deterministic ended_at_ms ordering.
            let mpath = root.join(&sid).join("manifest.json");
            let mut manifest: TrajectoryManifest =
                serde_json::from_str(&fs::read_to_string(&mpath).unwrap()).unwrap();
            manifest.lock.ended_at_ms = Some(1_700_000_000_000 + idx * 1000);
            write_manifest_atomic(&root.join(&sid), &manifest).unwrap();
            finalized_ids.push(sid);
        }

        // Create 1 active session that must never be evicted even with aggressive caps.
        let active_col = TrajectoryCollector::new(
            Some(cfg),
            "agent-iphone",
            "0.2.2",
            "ios",
            Some("DEV-ACTIVE".into()),
            "mcp",
            true,
            false,
            true,
        );
        let active_lease = TrajectoryLockSnapshot {
            owner: "active".into(),
            owner_hash: "actv0001".into(),
            reason: "still-running".into(),
            control_epoch: 99,
            expires_at_ms: now_epoch_ms() + 60_000,
        };
        active_col.on_lock_acquired(&active_lease, "mcp");
        let active_id = active_col.status().active_session_id.unwrap();

        // Cap to max 2 sessions total -> must evict the 2 oldest finalized sessions,
        // preserving newest finalized + active session.
        let evicted = gc_trajectory_root(&root, 0, 2).unwrap();
        assert_eq!(evicted, 2);
        assert!(!root.join(&finalized_ids[0]).exists());
        assert!(!root.join(&finalized_ids[1]).exists());
        assert!(root.join(&finalized_ids[2]).exists());
        assert!(root.join(&active_id).exists());

        // Aggressive byte cap (1 byte) still preserves the active session.
        let evicted_more = gc_trajectory_root(&root, 1, 0).unwrap();
        assert_eq!(evicted_more, 1);
        assert!(!root.join(&finalized_ids[2]).exists());
        assert!(root.join(&active_id).exists());
    }

    fn make_synthetic_step(
        seq: u64,
        method: &str,
        request: Value,
        ok: bool,
        app: Option<&str>,
    ) -> TrajectoryStep {
        TrajectoryStep {
            seq,
            ts_ms: 1_700_000_000_000 + seq * 1000,
            ts_utc: "2026-12-25T00:00:00Z".into(),
            duration_ms: 120,
            source: "mcp".into(),
            method: method.into(),
            parent_seq: None,
            control_epoch: 1,
            owner: "tester".into(),
            owner_hash: "hash1".into(),
            peer_pid: None,
            peer_uid: None,
            request_id: None,
            mcp_meta: None,
            request,
            ok,
            outcome: Some(if ok { "done" } else { "error" }.into()),
            error_code: None,
            error_message: None,
            observation_id: Some(format!("obs_{seq}")),
            pre_observation_id: Some(format!("obs_{}", seq.saturating_sub(1))),
            post_observation_id: None,
            foreground_app: app.map(ToString::to_string),
            flag_secure: Some(false),
            resolved_target: None,
            action_feedback: None,
            screen_changed: Some(true),
            screen_dhash_distance: Some(12),
            timing_ms: BTreeMap::new(),
            response: None,
            artifacts: Vec::new(),
        }
    }

    #[test]
    fn compiles_trajectory_to_maestro_yaml_and_quickjs_with_cache_sidecar() {
        let dir = TempDir::new().unwrap();
        let mut tap_step = make_synthetic_step(
            3,
            "phone_act",
            json!({"action": "tap", "label": "General"}),
            true,
            Some("com.apple.Preferences"),
        );
        tap_step.resolved_target = Some(json!({
            "label": "General",
            "identifier": "GENERAL_ROW",
            "role": "cell",
            "normalized_bbox": { "x": 0.05, "y": 0.25, "width": 0.9, "height": 0.06 }
        }));

        let steps = vec![
            make_synthetic_step(
                1,
                "phone_observe",
                json!({}),
                true,
                Some("com.apple.Preferences"),
            ),
            make_synthetic_step(
                2,
                "phone_act",
                json!({"action": "launch_app", "bundle_id": "com.apple.Preferences"}),
                true,
                Some("com.apple.Preferences"),
            ),
            make_synthetic_step(
                99,
                "phone_act",
                json!({"action": "tap", "label": "RetryFailed"}),
                false,
                Some("com.apple.Preferences"),
            ),
            tap_step,
            make_synthetic_step(
                4,
                "phone_act",
                json!({"action": "type_text", "text": "Wi-Fi", "submit": true}),
                true,
                Some("com.apple.Preferences"),
            ),
            make_synthetic_step(
                5,
                "phone_act",
                json!({"action": "home"}),
                true,
                Some("com.apple.Preferences"),
            ),
        ];

        let yaml_compiled = compile_steps_to_flow(
            None,
            &steps,
            &TrajectoryCompileOptions {
                format: CompileFormat::Yaml,
                name: Some("settings-flow".into()),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(yaml_compiled.compiled_step_count, 4);
        assert_eq!(yaml_compiled.skipped_step_count, 2);
        assert_eq!(yaml_compiled.locator_cache.len(), 1);
        assert!(yaml_compiled.parameters.contains_key("INPUT_1"));
        // Compiled YAML must parse cleanly through our own Maestro flow parser!
        let parsed = crate::flows::parse_flow_yaml(&yaml_compiled.content).unwrap();
        assert_eq!(parsed.steps.len(), 4);

        // Save flow + sidecar .cache.yaml
        let out_yaml = dir.path().join("settings.yaml");
        let (saved_flow, saved_cache) = save_compiled_flow(&yaml_compiled, &out_yaml).unwrap();
        assert!(saved_flow.exists());
        let sidecar = saved_cache.expect("expected .cache.yaml sidecar");
        assert!(sidecar.exists());
        let loaded_cache =
            crate::locator_cache::SemanticLocatorCache::load_from_path(&sidecar).unwrap();
        assert_eq!(loaded_cache.len(), 1);

        // QuickJS compilation
        let js_compiled = compile_steps_to_flow(
            None,
            &steps,
            &TrajectoryCompileOptions {
                format: CompileFormat::Js,
                name: Some("settings-js".into()),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(js_compiled.content.contains("phone.act("));
        assert!(js_compiled.content.contains("input_1"));
    }

    #[test]
    fn diffs_trajectory_runs_and_classifies_root_causes() {
        let g1 = make_synthetic_step(
            1,
            "tap",
            json!({"label": "General"}),
            true,
            Some("com.apple.Preferences"),
        );
        let g2 = make_synthetic_step(
            2,
            "tap",
            json!({"label": "About"}),
            true,
            Some("com.apple.Preferences"),
        );

        // Identical runs
        let identical = diff_trajectory_steps(
            "g",
            &[g1.clone(), g2.clone()],
            "c",
            &[g1.clone(), g2.clone()],
        );
        assert_eq!(identical.root_cause, FailureRootCause::Identical);
        assert!(identical.first_divergence_index.is_none());

        // Foreground app switch at step #1
        let mut c_switch = g2.clone();
        c_switch.foreground_app = Some("com.apple.mobilesafari".into());
        let switch_diff =
            diff_trajectory_steps("g", &[g1.clone(), g2.clone()], "c", &[g1.clone(), c_switch]);
        assert_eq!(switch_diff.first_divergence_index, Some(1));
        assert_eq!(
            switch_diff.root_cause,
            FailureRootCause::ForegroundAppSwitch
        );

        // UI drift (ELEMENT_NOT_FOUND)
        let mut c_drift = g2.clone();
        c_drift.ok = false;
        c_drift.error_code = Some("ELEMENT_NOT_FOUND".into());
        c_drift.error_message = Some("Selector did not match About".into());
        let drift_diff =
            diff_trajectory_steps("g", &[g1.clone(), g2.clone()], "c", &[g1.clone(), c_drift]);
        assert_eq!(drift_diff.first_divergence_index, Some(1));
        assert_eq!(drift_diff.root_cause, FailureRootCause::AppVersionUiDrift);

        // Action no-op
        let mut c_noop = g2.clone();
        c_noop.screen_changed = Some(false);
        let noop_diff = diff_trajectory_steps("g", &[g1.clone(), g2], "c", &[g1, c_noop]);
        assert_eq!(noop_diff.first_divergence_index, Some(1));
        assert_eq!(noop_diff.root_cause, FailureRootCause::ActionNoop);
    }

    #[test]
    fn acquire_session_file_lock_fails_closed_on_missing_dir_and_symlink() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("does-not-exist");
        assert!(
            acquire_session_file_lock(&missing).is_err(),
            "lock acquisition must fail closed when session directory is missing"
        );

        #[cfg(unix)]
        {
            let session_dir = dir.path().join("sess");
            fs::create_dir_all(&session_dir).unwrap();
            let target = dir.path().join("outside.txt");
            fs::write(&target, b"keep").unwrap();
            std::os::unix::fs::symlink(&target, session_dir.join(".trajectory.lock")).unwrap();
            let err = acquire_session_file_lock(&session_dir)
                .expect_err("symlink .trajectory.lock must fail closed");
            assert_eq!(err.code(), "UNSAFE_PATH");
        }
    }

    #[test]
    fn recover_max_seq_from_jsonl_tolerates_torn_utf8_without_collapsing_seq() {
        let dir = tempfile::tempdir().unwrap();
        let session_dir = dir.path();
        let jsonl_path = session_dir.join("trajectory.jsonl");

        let s1 = make_synthetic_step(1, "observe", json!({}), true, Some("com.example.app"));
        let s5 = make_synthetic_step(
            5,
            "act",
            json!({"action": "tap"}),
            true,
            Some("com.example.app"),
        );

        let mut raw = Vec::new();
        raw.extend_from_slice(serde_json::to_string(&s1).unwrap().as_bytes());
        raw.push(b'\n');
        // Mid-file torn write with invalid UTF-8 bytes
        raw.extend_from_slice(b"{\"seq\":2,\"torn\":\xff\xfe}\n");
        raw.extend_from_slice(serde_json::to_string(&s5).unwrap().as_bytes());
        raw.push(b'\n');
        fs::write(&jsonl_path, &raw).unwrap();

        assert_eq!(
            recover_max_seq_from_jsonl(&jsonl_path),
            5,
            "torn UTF-8 line mid-file must not truncate seq recovery to 1"
        );

        let loaded = load_trajectory_steps(session_dir).unwrap();
        let seqs: Vec<u64> = loaded.iter().map(|s| s.seq).collect();
        assert_eq!(seqs, vec![1, 5]);
    }

    #[test]
    fn redact_trajectory_step_is_intent_first_and_preserves_shared_deduped_artifacts() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = TrajectoryConfig {
            root_dir: dir.path().to_path_buf(),
            source: TrajectoryEnableSource::CliFlag,
        };
        let collector = TrajectoryCollector::new(
            Some(cfg),
            "agent-iphone",
            "0.0.0",
            "ios",
            Some("UDID-TEST-01".into()),
            "daemon",
            true,
            false,
            true,
        );
        collector.on_lock_acquired(
            &TrajectoryLockSnapshot {
                owner: "owner-1".into(),
                owner_hash: "hash-1".into(),
                reason: "redaction refcount test".into(),
                control_epoch: 1,
                expires_at_ms: now_epoch_ms() + 60_000,
            },
            "cli",
        );
        let session_dir = PathBuf::from(collector.status().active_session_dir.unwrap());
        let artifacts_dir = session_dir.join("artifacts");
        fs::create_dir_all(&artifacts_dir).unwrap();

        let shared_rel = "artifacts/shared-ss.png";
        let only1_rel = "artifacts/only-step1.png";
        let only2_rel = "artifacts/only-step2.png";
        fs::write(session_dir.join(shared_rel), b"PNG_SHARED").unwrap();
        fs::write(session_dir.join(only1_rel), b"PNG_ONLY1").unwrap();
        fs::write(session_dir.join(only2_rel), b"PNG_ONLY2").unwrap();

        let mut s1 = make_synthetic_step(10, "observe", json!({}), true, Some("com.example.app"));
        s1.artifacts = vec![
            TrajectoryArtifactRef {
                kind: "screenshot".into(),
                path: shared_rel.into(),
                mime_type: "image/png".into(),
                bytes: 10,
                sha256: "sha_shared".into(),
                width: None,
                height: None,
            },
            TrajectoryArtifactRef {
                kind: "ax_tree".into(),
                path: only1_rel.into(),
                mime_type: "application/json".into(),
                bytes: 9,
                sha256: "sha_only1".into(),
                width: None,
                height: None,
            },
        ];
        let mut s2 = make_synthetic_step(11, "observe", json!({}), true, Some("com.example.app"));
        s2.artifacts = vec![
            TrajectoryArtifactRef {
                kind: "screenshot".into(),
                path: shared_rel.into(),
                mime_type: "image/png".into(),
                bytes: 10,
                sha256: "sha_shared".into(),
                width: None,
                height: None,
            },
            TrajectoryArtifactRef {
                kind: "ax_tree".into(),
                path: only2_rel.into(),
                mime_type: "application/json".into(),
                bytes: 9,
                sha256: "sha_only2".into(),
                width: None,
                height: None,
            },
        ];
        append_step_jsonl(&session_dir, &s1).unwrap();
        append_step_jsonl(&session_dir, &s2).unwrap();

        // Redacting step 10 must commit the rewritten JSONL first, delete unreferenced `only1`,
        // and KEEP `shared-ss.png` because step 11 still references it!
        let m1 = redact_trajectory_step(&session_dir, 10, Some("pii screen")).unwrap();
        assert!(m1.annotations.redacted_steps.contains(&10));
        assert!(
            !session_dir.join(only1_rel).exists(),
            "unreferenced artifact from redacted step must be deleted"
        );
        assert!(
            session_dir.join(shared_rel).exists(),
            "SHA-deduped artifact still referenced by step 11 must NOT be deleted"
        );
        assert!(session_dir.join(only2_rel).exists());

        // Redacting a non-existent step must fail without deleting any files.
        let not_found = redact_trajectory_step(&session_dir, 999, None).unwrap_err();
        assert_eq!(not_found.code(), "NOT_FOUND");
        assert!(session_dir.join(shared_rel).exists());
        assert!(session_dir.join(only2_rel).exists());

        // Once step 11 is also redacted, `shared-ss.png` now has zero references and is deleted.
        let m2 = redact_trajectory_step(&session_dir, 11, Some("cleanup")).unwrap();
        assert!(m2.annotations.redacted_steps.contains(&11));
        assert!(
            !session_dir.join(shared_rel).exists(),
            "shared artifact must be deleted once zero steps reference it"
        );
        assert!(!session_dir.join(only2_rel).exists());
    }

    #[tokio::test]
    async fn consecutive_mutations_do_not_reuse_pre_observation_id_and_promote_feedback_post_obs() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = TrajectoryConfig {
            root_dir: dir.path().to_path_buf(),
            source: TrajectoryEnableSource::CliFlag,
        };
        let collector = TrajectoryCollector::new(
            Some(cfg),
            "agent-iphone",
            "0.0.0",
            "ios",
            Some("UDID-TEST-02".into()),
            "daemon",
            true,
            false,
            true,
        );
        collector.on_lock_acquired(
            &TrajectoryLockSnapshot {
                owner: "owner-1".into(),
                owner_hash: "hash-1".into(),
                reason: "pre/post obs hygiene".into(),
                control_epoch: 1,
                expires_at_ms: now_epoch_ms() + 60_000,
            },
            "cli",
        );
        let session_dir = PathBuf::from(collector.status().active_session_dir.unwrap());

        // 1. observe -> produces obs-1
        let t_obs = collector.begin_step("cli", None, None);
        collector.finish_step(
            t_obs,
            StepRecordInput {
                method: "observe".into(),
                request: json!({}),
                ok: true,
                error_code: None,
                error_message: None,
                response: Some(json!({ "ok": true, "observation_id": "obs-1" })),
                mcp_meta: None,
                peer_pid: None,
                peer_uid: None,
            },
        );

        // 2. First mutation (no observe_after) consumes obs-1
        let t_act1 = collector.begin_step("cli", None, None);
        collector.finish_step(
            t_act1,
            StepRecordInput {
                method: "act".into(),
                request: json!({ "action": "tap", "x": 100, "y": 200 }),
                ok: true,
                error_code: None,
                error_message: None,
                response: Some(json!({ "ok": true, "outcome": "done" })),
                mcp_meta: None,
                peer_pid: None,
                peer_uid: None,
            },
        );

        // Cross-process reattach right after an un-observed mutation must NOT resurrect obs-1.
        assert_eq!(
            restore_observation_continuity(&session_dir).last_observation_id,
            None
        );

        // 3. Second consecutive mutation without intervening observe must NOT reuse obs-1
        let t_act2 = collector.begin_step("cli", None, None);
        collector.finish_step(
            t_act2,
            StepRecordInput {
                method: "act".into(),
                request: json!({ "action": "swipe" }),
                ok: true,
                error_code: None,
                error_message: None,
                response: Some(json!({ "ok": true, "outcome": "done" })),
                mcp_meta: None,
                peer_pid: None,
                peer_uid: None,
            },
        );

        // 4. Third action has `action_feedback.post_observation_id` even without top-level
        //    `response.observation`: must promote to top-level `post_observation_id` AND seed next step!
        let t_act3 = collector.begin_step("cli", None, None);
        let act3_step_id = t_act3.as_ref().map(|t| t.step_id);
        TRAJECTORY_CALL_CONTEXT
            .scope(
                TrajectoryCallContext {
                    step_id: act3_step_id,
                    ..Default::default()
                },
                async {
                    collector.stage_action_feedback(json!({
                        "action": "tap",
                        "post_observation_id": "obs-promoted-3"
                    }));
                },
            )
            .await;
        collector.finish_step(
            t_act3,
            StepRecordInput {
                method: "custom_tap".into(),
                request: json!({ "action": "tap" }),
                ok: true,
                error_code: None,
                error_message: None,
                response: Some(json!({ "ok": true })),
                mcp_meta: None,
                peer_pid: None,
                peer_uid: None,
            },
        );

        // 5. Fourth mutation consumes fresh `obs-promoted-3`, fifth gets None.
        let t_act4 = collector.begin_step("cli", None, None);
        collector.finish_step(
            t_act4,
            StepRecordInput {
                method: "act".into(),
                request: json!({ "action": "home" }),
                ok: true,
                error_code: None,
                error_message: None,
                response: Some(json!({ "ok": true })),
                mcp_meta: None,
                peer_pid: None,
                peer_uid: None,
            },
        );
        let t_act5 = collector.begin_step("cli", None, None);
        collector.finish_step(
            t_act5,
            StepRecordInput {
                method: "act".into(),
                request: json!({ "action": "home" }),
                ok: true,
                error_code: None,
                error_message: None,
                response: Some(json!({ "ok": true })),
                mcp_meta: None,
                peer_pid: None,
                peer_uid: None,
            },
        );

        let steps = load_trajectory_steps(&session_dir).unwrap();
        let non_lifecycle: Vec<&TrajectoryStep> = steps
            .iter()
            .filter(|s| !s.method.starts_with("control_lock_"))
            .collect();
        assert_eq!(non_lifecycle.len(), 6);
        assert_eq!(
            non_lifecycle[1].pre_observation_id.as_deref(),
            Some("obs-1")
        );
        assert_eq!(
            non_lifecycle[2].pre_observation_id, None,
            "second consecutive mutation must NOT reuse stale obs-1"
        );
        assert_eq!(
            non_lifecycle[3].post_observation_id.as_deref(),
            Some("obs-promoted-3"),
            "action_feedback.post_observation_id must be promoted to top-level post_observation_id"
        );
        assert_eq!(
            non_lifecycle[4].pre_observation_id.as_deref(),
            Some("obs-promoted-3")
        );
        assert_eq!(non_lifecycle[5].pre_observation_id, None);
    }

    #[test]
    fn redact_trajectory_scrubs_vault_uris_in_text_errors_and_structured_handles() {
        let err_msg = redact_trajectory_text(
            "Failed reading op://example-vault/item-1/field and bw://item-2 and bw-totp://item-3 and vault://kv/item-4",
        );
        assert!(!err_msg.contains("example-vault"), "{err_msg}");
        assert!(!err_msg.contains("item-1"), "{err_msg}");
        assert!(!err_msg.contains("item-2"), "{err_msg}");
        assert!(!err_msg.contains("item-3"), "{err_msg}");
        assert!(!err_msg.contains("item-4"), "{err_msg}");
        assert_eq!(err_msg.matches("[REDACTED:VAULT_URI]").count(), 4);

        let quoted = redact_trajectory_text(
            "CLI error for \"op://Example Vault/Item One/field\" and <secret:op://Example Vault/Item Two/field>",
        );
        assert!(!quoted.contains("Example Vault"), "{quoted}");
        assert!(!quoted.contains("Item One"), "{quoted}");
        assert!(!quoted.contains("Item Two"), "{quoted}");
        assert_eq!(quoted.matches("[REDACTED:VAULT_URI]").count(), 2);

        let payload = redact_trajectory_value(&json!({
            "handle": "op://Example Vault/Item One/field",
            "bw_handle": "bw://totp/item-99",
            "structured": { "provider": "op", "key": "example-vault/item-1/field" },
            "error": "could not read op://example-vault/item-1/field"
        }));
        assert_eq!(payload["handle"], json!("[REDACTED:VAULT_URI]"));
        assert_eq!(payload["bw_handle"], json!("[REDACTED:VAULT_URI]"));
        assert_eq!(payload["structured"], json!("[REDACTED:VAULT_URI]"));
        assert_eq!(
            payload["error"],
            json!("could not read [REDACTED:VAULT_URI]")
        );
    }
}

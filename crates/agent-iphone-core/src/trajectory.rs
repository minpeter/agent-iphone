//! Strictly opt-in, fail-closed agent trajectory & diagnostic collection ("ultimate mode").
//!
//! # Safety & Privacy Contract
//! - **Disabled by default**: Zero filesystem writes, zero directory creation, and near-zero
//!   runtime overhead unless explicitly enabled via CLI `--trajectory-dir <DIR>` OR **both**
//!   `AGENT_IPHONE_TRAJECTORY_CAPTURE=1` (strict `"1"` or `"true"`) **and**
//!   `AGENT_IPHONE_TRAJECTORY_DIR=<DIR>`.
//! - **Lock-scoped**: Recording begins only when an agent acquires `control_lock` and ends cleanly
//!   when the lock is released, force-released, preempted, halted (`estop`), expired, or the
//!   process shuts down.
//! - **Fail-open on disk I/O**: Trajectory write failures are logged via `tracing::warn!` and
//!   never fail, interrupt, or taint device actions.
//! - **Redacted & private**: All request/response JSON is scrubbed of secrets/credentials/raw
//!   `session_key`, giant base64 blobs are stripped from JSONL (full post-redaction images live
//!   in `artifacts/`), and all directories/files use `0700`/`0600` permissions with symlink refusal.
//! - **Zero-overhead agent thought/prompt preservation**: Never adds required reasoning fields to
//!   MCP tool schemas. Instead passively captures MCP `_meta` (0 LLM tokens) and supports explicit
//!   opt-in host transcript attachment (`attach_agent_transcript`) for Claude Code, Codex CLI,
//!   Antigravity, or generic JSONL logs.

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use crate::error::{CoreError, CoreResult};
use crate::policy::{redact_for_logging, redact_json_for_logging};

pub const TRAJECTORY_SCHEMA_VERSION: &str = "agent-trajectory/v1";
pub const STITCHED_SCHEMA_VERSION: &str = "agent-trajectory-stitched/v1";
pub const TRAJECTORY_CAPTURE_ENV: &str = "AGENT_IPHONE_TRAJECTORY_CAPTURE";
pub const TRAJECTORY_DIR_ENV: &str = "AGENT_IPHONE_TRAJECTORY_DIR";
pub const TRAJECTORY_TRACE_ID_ENV: &str = "AGENT_IPHONE_TRAJECTORY_TRACE_ID";
pub const MCP_META_PARAM_KEY: &str = "_mcp_meta";
const ACTIVE_SESSIONS_DIR: &str = ".active_sessions";
const MAX_COPIED_MEDIA_BYTES: u64 = 256 * 1024 * 1024;
const MAX_INLINE_BASE64_LEN: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrajectoryCallContext {
    pub in_outer_step: bool,
    pub source: &'static str,
    pub parent_seq: Option<u64>,
}

tokio::task_local! {
    pub static TRAJECTORY_CALL_CONTEXT: TrajectoryCallContext;
}

pub fn current_call_context() -> TrajectoryCallContext {
    TRAJECTORY_CALL_CONTEXT
        .try_with(|ctx| *ctx)
        .unwrap_or(TrajectoryCallContext {
            in_outer_step: false,
            source: "direct",
            parent_seq: None,
        })
}

/// How trajectory capture was explicitly enabled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrajectoryEnableSource {
    CliFlag,
    EnvVars,
}

/// Resolved opt-in configuration for trajectory collection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrajectoryConfig {
    pub root_dir: PathBuf,
    pub source: TrajectoryEnableSource,
}

impl TrajectoryConfig {
    /// Resolve trajectory capture config strictly fail-closed:
    /// 1. Explicit CLI `--trajectory-dir <PATH>` (non-empty) enables capture.
    /// 2. Otherwise BOTH `AGENT_IPHONE_TRAJECTORY_CAPTURE` (`"1"` or `"true"`) AND
    ///    non-empty `AGENT_IPHONE_TRAJECTORY_DIR` MUST be set.
    /// 3. In every other case returns `None` (strictly disabled).
    pub fn resolve(cli_dir: Option<&Path>) -> Option<Self> {
        Self::resolve_with_env(cli_dir, |k| std::env::var(k).ok())
    }

    pub fn from_env() -> Option<Self> {
        Self::resolve(None)
    }

    pub fn explicit_dir(dir: PathBuf) -> Option<Self> {
        Self::resolve_with_env(Some(dir.as_path()), |_| None)
    }

    pub fn resolve_with_env<F>(cli_dir: Option<&Path>, env_get: F) -> Option<Self>
    where
        F: Fn(&str) -> Option<String>,
    {
        if let Some(dir) = cli_dir {
            let s = dir.to_string_lossy();
            let trimmed = s.trim();
            if !trimmed.is_empty() {
                return Some(Self {
                    root_dir: PathBuf::from(trimmed),
                    source: TrajectoryEnableSource::CliFlag,
                });
            }
            return None;
        }

        let flag_raw = env_get(TRAJECTORY_CAPTURE_ENV)?;
        if !is_strict_true(&flag_raw) {
            return None;
        }
        let dir_raw = env_get(TRAJECTORY_DIR_ENV)?;
        let dir_trimmed = dir_raw.trim();
        if dir_trimmed.is_empty() {
            return None;
        }
        Some(Self {
            root_dir: PathBuf::from(dir_trimmed),
            source: TrajectoryEnableSource::EnvVars,
        })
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

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TrajectoryEnvironment {
    pub runtime_mode: String,
    pub allow_control: bool,
    pub dry_run: bool,
    pub mock: bool,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub correlation_hints: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TrajectorySummary {
    pub step_count: u64,
    pub error_count: u64,
    pub artifact_count: u64,
    pub screenshot_count: u64,
    pub ax_snapshot_count: u64,
    pub total_duration_ms: u64,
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
    pub foreground_app: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub flag_secure: Option<bool>,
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

#[derive(Debug, Clone)]
pub struct StepToken {
    started_at: Instant,
    parent_seq: Option<u64>,
    artifact_cursor: usize,
    source: String,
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

struct ActiveSession {
    session_dir: PathBuf,
    manifest: TrajectoryManifest,
    next_seq: u64,
    next_artifact_seq: u64,
    pending_artifacts: Vec<TrajectoryArtifactRef>,
}

struct CollectorState {
    config: TrajectoryConfig,
    tool: &'static str,
    tool_version: &'static str,
    platform: &'static str,
    device_id: Option<String>,
    runtime_mode: &'static str,
    allow_control: bool,
    dry_run: bool,
    mock: bool,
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
                runtime_mode,
                allow_control,
                dry_run,
                mock,
                active: None,
            }))),
        }
    }

    /// Derive a per-device collector sharing the same opt-in config (used by fleet/multi-device).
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
            device_id.or_else(|| guard.device_id.clone()),
            guard.runtime_mode,
            guard.allow_control,
            guard.dry_run,
            guard.mock,
        )
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.inner.is_some()
    }

    pub fn set_device_id(&self, device_id: Option<String>) {
        let Some(inner) = &self.inner else {
            return;
        };
        let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(clean) = sanitize_opt_str(device_id) {
            if guard.device_id.is_none() {
                guard.device_id = Some(clean.clone());
            }
            if let Some(active) = guard.active.as_mut()
                && active.manifest.device_id.is_none()
            {
                active.manifest.device_id = Some(clean);
                let _ = write_manifest_atomic(&active.session_dir, &active.manifest);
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

    /// Start a new lock-scoped trajectory session (or renew if the same owner already has an active
    /// session). Fail-open on any I/O error.
    pub fn on_lock_acquired(&self, lease: &TrajectoryLockSnapshot, source: &str) {
        let Some(inner) = &self.inner else {
            return;
        };
        let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        let now_ms = now_epoch_ms();

        // Try reattaching from disk pointer first (multi-process --no-daemon CLI support).
        if guard.active.is_none() {
            try_reattach_from_pointer(&mut guard, Some(lease));
        }

        let root_dir = guard.config.root_dir.clone();
        let device_id = guard.device_id.clone();

        // Same owner renewing an active unexpired session -> keep one cohesive folder.
        if let Some(active) = guard.active.as_mut() {
            let same_owner = active.manifest.lock.owner_hash == lease.owner_hash;
            let not_expired = now_ms <= active.manifest.lock.expires_at_ms.saturating_add(1_000);
            if same_owner && not_expired {
                active.manifest.lock.expires_at_ms = lease.expires_at_ms;
                active.manifest.lock.control_epoch = lease.control_epoch;
                active.manifest.lock.renew_count =
                    active.manifest.lock.renew_count.saturating_add(1);
                if !lease.reason.trim().is_empty() {
                    active.manifest.lock.reason = redact_for_logging(&lease.reason);
                }
                let _ = write_manifest_atomic(&active.session_dir, &active.manifest);
                let _ = write_active_pointer(&root_dir, &device_id, active);
                append_lifecycle_event(
                    active,
                    source,
                    "control_lock_renew",
                    json!({
                        "owner": lease.owner,
                        "control_epoch": lease.control_epoch,
                        "expires_at_ms": lease.expires_at_ms,
                    }),
                );
                return;
            }
            // Different owner or expired prior session -> finalize previous cleanly.
            finalize_active_session(&mut guard, "superseded", "completed");
        }

        if let Err(err) = open_new_session(&mut guard, lease, source) {
            tracing::warn!(
                error = %err,
                "trajectory collector failed to open session directory (continuing fail-open)"
            );
        }
    }

    /// Finalize the active trajectory session when the lock ends.
    pub fn on_lock_ended(&self, end_reason: &str, status: &str) {
        let Some(inner) = &self.inner else {
            return;
        };
        let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        if guard.active.is_none() {
            try_reattach_from_pointer(&mut guard, None);
        }
        finalize_active_session(&mut guard, end_reason, status);
    }

    /// Check whether an active trajectory session's lock has expired (called by daemon watchdog
    /// and before step recording).
    pub fn check_lease_expiry(&self, current_lease: Option<&TrajectoryLockSnapshot>) {
        let Some(inner) = &self.inner else {
            return;
        };
        let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        if guard.active.is_none() {
            if let Some(lease) = current_lease {
                try_reattach_from_pointer(&mut guard, Some(lease));
            } else {
                // Check if an orphaned pointer exists whose lease has expired.
                if let Some(ptr) = read_active_pointer(&guard.config.root_dir, &guard.device_id)
                    && now_epoch_ms() > ptr.expires_at_ms.saturating_add(500)
                {
                    try_reattach_from_pointer(&mut guard, None);
                    finalize_active_session(&mut guard, "lease_expired", "expired");
                }
            }
            return;
        }

        let now_ms = now_epoch_ms();
        let should_expire = match (&guard.active, current_lease) {
            (Some(active), None) => now_ms > active.manifest.lock.expires_at_ms.saturating_add(500),
            (Some(active), Some(cur)) => {
                cur.owner_hash != active.manifest.lock.owner_hash
                    && cur.control_epoch != active.manifest.lock.control_epoch
            }
            (None, _) => false,
        };
        if should_expire {
            finalize_active_session(&mut guard, "lease_expired", "expired");
        }
    }

    /// Ensure an active session is attached if a lock is currently held (useful for `--no-daemon`
    /// multi-process CLI calls).
    pub fn sync_with_lease(&self, current_lease: Option<&TrajectoryLockSnapshot>) {
        let Some(inner) = &self.inner else {
            return;
        };
        let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        if guard.active.is_none() {
            if let Some(lease) = current_lease {
                try_reattach_from_pointer(&mut guard, Some(lease));
            }
        } else if let Some(active) = &guard.active {
            let now_ms = now_epoch_ms();
            let expired = match current_lease {
                None => now_ms > active.manifest.lock.expires_at_ms.saturating_add(500),
                Some(cur) => {
                    cur.owner_hash != active.manifest.lock.owner_hash
                        && cur.control_epoch != active.manifest.lock.control_epoch
                }
            };
            if expired {
                finalize_active_session(&mut guard, "lease_expired", "expired");
            }
        }
    }

    /// Return current active sequence number (for establishing `parent_seq` on nested calls).
    pub fn current_next_seq(&self) -> Option<u64> {
        let inner = self.inner.as_ref()?;
        let guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.active.as_ref().map(|a| a.next_seq)
    }

    /// Begin tracking a step. Returns `None` immediately if capture is disabled or no lock session
    /// is active.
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
        let active = guard.active.as_ref()?;
        Some(StepToken {
            started_at: Instant::now(),
            parent_seq,
            artifact_cursor: active.pending_artifacts.len(),
            source: source.to_string(),
        })
    }

    /// Stage raw artifact bytes (e.g., post-OTP-redaction screenshot PNG/JPEG) into the active
    /// session's `artifacts/` folder. Fail-open on any I/O error.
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
    ) {
        if bytes.is_empty() {
            return;
        }
        let Some(inner) = &self.inner else {
            return;
        };
        let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        let Some(active) = guard.active.as_mut() else {
            return;
        };
        if let Err(err) =
            stage_artifact_locked(active, kind, label, ext, mime_type, bytes, width, height)
        {
            tracing::warn!(error = %err, kind, "failed to write trajectory artifact");
        }
    }

    /// Stage a JSON artifact (e.g., full AX tree / UI elements / diagnose report) after redaction.
    pub fn stage_json_artifact(&self, kind: &str, label: &str, value: &Value) {
        let Some(inner) = &self.inner else {
            return;
        };
        let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        let Some(active) = guard.active.as_mut() else {
            return;
        };
        let redacted = redact_trajectory_value(value);
        let Ok(bytes) = serde_json::to_vec_pretty(&redacted) else {
            return;
        };
        if let Err(err) = stage_artifact_locked(
            active,
            kind,
            label,
            "json",
            "application/json",
            &bytes,
            None,
            None,
        ) {
            tracing::warn!(error = %err, kind, "failed to write trajectory JSON artifact");
        }
    }

    /// Copy an existing file (e.g., finished MP4 recording) into `artifacts/` up to size cap.
    pub fn stage_file_copy_artifact(
        &self,
        kind: &str,
        label: &str,
        src_path: &Path,
        ext: &str,
        mime_type: &str,
    ) {
        if self.inner.is_none() {
            return;
        }
        let Ok(meta) = fs::symlink_metadata(src_path) else {
            return;
        };
        if !meta.file_type().is_file() || meta.len() == 0 || meta.len() > MAX_COPIED_MEDIA_BYTES {
            return;
        }
        let Ok(bytes) = fs::read(src_path) else {
            return;
        };
        self.stage_artifact(kind, label, ext, mime_type, &bytes, None, None);
    }

    /// Complete a step, attach staged artifacts, scrub secrets, append to `trajectory.jsonl`,
    /// and update `manifest.json`.
    pub fn finish_step(&self, token: Option<StepToken>, input: StepRecordInput) -> Option<u64> {
        let inner = self.inner.as_ref()?;
        let tok = token?;
        let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        let active = guard.active.as_mut()?;

        let duration_ms = u64::try_from(tok.started_at.elapsed().as_millis()).unwrap_or(u64::MAX);
        let cursor = tok.artifact_cursor.min(active.pending_artifacts.len());
        let artifacts: Vec<TrajectoryArtifactRef> =
            active.pending_artifacts.drain(cursor..).collect();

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
        let foreground_app = input
            .response
            .as_ref()
            .and_then(|v| {
                v.get("foreground_app")
                    .or_else(|| v.get("foreground_bundle_id"))
                    .or_else(|| v.get("foreground_package"))
                    .or_else(|| {
                        v.get("apps")
                            .and_then(Value::as_array)
                            .and_then(|arr| arr.first())
                            .and_then(|a| a.get("bundle_id").or_else(|| a.get("bundleId")))
                    })
            })
            .and_then(Value::as_str)
            .map(ToString::to_string);
        let flag_secure = input
            .response
            .as_ref()
            .and_then(|v| {
                v.get("flag_secure")
                    .or_else(|| v.get("drm_detected"))
                    .or_else(|| v.get("capture_blocked"))
            })
            .and_then(Value::as_bool);

        let redacted_request = redact_trajectory_value(&input.request);
        let redacted_response = input.response.as_ref().map(redact_trajectory_value);
        let redacted_meta = input.mcp_meta.as_ref().map(redact_trajectory_value);
        let redacted_error_msg = input.error_message.as_deref().map(redact_for_logging);

        let screenshot_added = artifacts
            .iter()
            .filter(|a| a.kind == "screenshot" || a.kind == "canvas")
            .count() as u64;
        let ax_added = artifacts
            .iter()
            .filter(|a| a.kind == "ax_tree" || a.kind == "elements")
            .count() as u64;

        let step = TrajectoryStep {
            seq,
            ts_ms: now_ms,
            ts_utc: format_utc_ms(now_ms),
            duration_ms,
            source: tok.source,
            method: input.method,
            parent_seq: tok.parent_seq,
            control_epoch: active.manifest.lock.control_epoch,
            owner: active.manifest.lock.owner.clone(),
            owner_hash: active.manifest.lock.owner_hash.clone(),
            peer_pid: input.peer_pid,
            peer_uid: input.peer_uid,
            request_id,
            mcp_meta: redacted_meta,
            request: redacted_request,
            ok: input.ok,
            outcome,
            error_code: input.error_code,
            error_message: redacted_error_msg,
            observation_id,
            foreground_app,
            flag_secure,
            response: redacted_response,
            artifacts,
        };

        if let Err(err) = append_step_jsonl(&active.session_dir, &step) {
            tracing::warn!(error = %err, seq, "failed to append trajectory step");
            return Some(seq);
        }

        active.manifest.summary.step_count = active.manifest.summary.step_count.saturating_add(1);
        if !step.ok {
            active.manifest.summary.error_count =
                active.manifest.summary.error_count.saturating_add(1);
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
}

/// Extract & strip internal `_mcp_meta` from RPC params before forwarding to command handlers.
pub fn take_mcp_meta(params: &mut Value) -> Option<Value> {
    params
        .as_object_mut()
        .and_then(|obj| obj.remove(MCP_META_PARAM_KEY))
        .filter(|v| !v.is_null())
}

/// Redact secrets, credentials, raw `session_key`, and giant inline base64 blobs from JSON values
/// prior to persisting in `trajectory.jsonl` or `artifacts/*.json`.
pub fn redact_trajectory_value(value: &Value) -> Value {
    let base = redact_json_for_logging(value);
    scrub_trajectory_fields(&base)
}

fn scrub_trajectory_fields(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut out = Map::with_capacity(map.len());
            for (k, v) in map {
                let lower = k.to_ascii_lowercase();
                if is_sensitive_trajectory_key(&lower) {
                    out.insert(k.clone(), Value::String(format!("<redacted:{k}>")));
                    continue;
                }
                if is_base64_image_key(&lower)
                    && let Some(s) = v.as_str()
                    && s.len() > 256
                {
                    out.insert(
                        k.clone(),
                        Value::String(format!("[omitted_base64 len={}]", s.len())),
                    );
                    continue;
                }
                if lower == "inline_image"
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
                            slim.insert(ik.clone(), scrub_trajectory_fields(iv));
                        }
                    }
                    out.insert(k.clone(), Value::Object(slim));
                    continue;
                }
                out.insert(k.clone(), scrub_trajectory_fields(v));
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.iter().map(scrub_trajectory_fields).collect()),
        Value::String(s) => {
            if s.len() > MAX_INLINE_BASE64_LEN && looks_like_base64(s) {
                Value::String(format!("[omitted_base64 len={}]", s.len()))
            } else {
                Value::String(s.clone())
            }
        }
        other => other.clone(),
    }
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
            | "pin"
            | "otp"
            | "secret"
            | "client_secret"
            | "private_key"
            | "api_key"
            | "token"
            | "bearer_token"
            | "authorization"
            | "cookie"
            | "approval_token"
            | "approval_receipt"
            | "pairing_code"
            | "mac_b64url"
            | "passkey_assertion"
            | "signature_b64url"
            | "authenticator_data_b64url"
            | "client_data_json_b64url"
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

fn looks_like_base64(s: &str) -> bool {
    let sample = &s[..s.len().min(256)];
    !sample.contains(' ')
        && !sample.contains('\n')
        && sample
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'=' | b'-' | b'_'))
}

// ---------------------------------------------------------------------------
// Session lifecycle & file I/O helpers (0700 dirs, 0600 files, symlink-safe)
// ---------------------------------------------------------------------------

fn open_new_session(
    state: &mut CollectorState,
    lease: &TrajectoryLockSnapshot,
    source: &str,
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
            owner: lease.owner.clone(),
            owner_hash: lease.owner_hash.clone(),
            reason: redact_for_logging(&lease.reason),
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
            correlation_hints: collect_correlation_hints(),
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
        pending_artifacts: Vec::new(),
    };
    append_lifecycle_event(
        &mut active,
        source,
        "control_lock_acquire",
        json!({
            "owner": lease.owner,
            "reason": redact_for_logging(&lease.reason),
            "control_epoch": lease.control_epoch,
            "expires_at_ms": lease.expires_at_ms,
        }),
    );
    let _ = write_active_pointer(&state.config.root_dir, &state.device_id, &active);
    state.active = Some(active);
    Ok(())
}

fn finalize_active_session(state: &mut CollectorState, end_reason: &str, status: &str) {
    let Some(mut active) = state.active.take() else {
        let _ = remove_active_pointer(&state.config.root_dir, &state.device_id);
        return;
    };
    let now_ms = now_epoch_ms();
    append_lifecycle_event(
        &mut active,
        "lifecycle",
        "control_lock_end",
        json!({
            "end_reason": end_reason,
            "status": status,
        }),
    );
    active.manifest.status = status.to_string();
    active.manifest.lock.ended_at_ms = Some(now_ms);
    active.manifest.lock.ended_at_utc = Some(format_utc_ms(now_ms));
    active.manifest.lock.end_reason = Some(end_reason.to_string());
    let _ = write_manifest_atomic(&active.session_dir, &active.manifest);
    let _ = remove_active_pointer(&state.config.root_dir, &state.device_id);
}

fn append_lifecycle_event(active: &mut ActiveSession, source: &str, method: &str, details: Value) {
    let seq = active.next_seq;
    active.next_seq = active.next_seq.saturating_add(1);
    let now_ms = now_epoch_ms();
    let step = TrajectoryStep {
        seq,
        ts_ms: now_ms,
        ts_utc: format_utc_ms(now_ms),
        duration_ms: 0,
        source: source.to_string(),
        method: method.to_string(),
        parent_seq: None,
        control_epoch: active.manifest.lock.control_epoch,
        owner: active.manifest.lock.owner.clone(),
        owner_hash: active.manifest.lock.owner_hash.clone(),
        peer_pid: None,
        peer_uid: None,
        request_id: None,
        mcp_meta: None,
        request: details,
        ok: true,
        outcome: Some("done".to_string()),
        error_code: None,
        error_message: None,
        observation_id: None,
        foreground_app: None,
        flag_secure: None,
        response: None,
        artifacts: Vec::new(),
    };
    if append_step_jsonl(&active.session_dir, &step).is_ok() {
        active.manifest.summary.step_count = active.manifest.summary.step_count.saturating_add(1);
        let _ = write_manifest_atomic(&active.session_dir, &active.manifest);
    }
}

#[allow(clippy::too_many_arguments)]
fn stage_artifact_locked(
    active: &mut ActiveSession,
    kind: &str,
    label: &str,
    ext: &str,
    mime_type: &str,
    bytes: &[u8],
    width: Option<u32>,
    height: Option<u32>,
) -> CoreResult<()> {
    let art_seq = active.next_artifact_seq;
    active.next_artifact_seq = active.next_artifact_seq.saturating_add(1);

    let safe_label = sanitize_filename_token(label, 24);
    let safe_ext = sanitize_filename_token(ext, 8);
    let rel_path = format!("artifacts/art-{art_seq:04}-{safe_label}.{safe_ext}");
    let full_path = active.session_dir.join(&rel_path);
    ensure_private_dir(&active.session_dir.join("artifacts"))?;
    write_private_bytes(&full_path, bytes)?;

    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let sha256 = hex_lower(&hasher.finalize());

    active.pending_artifacts.push(TrajectoryArtifactRef {
        kind: kind.to_string(),
        path: rel_path,
        mime_type: mime_type.to_string(),
        sha256,
        bytes: bytes.len() as u64,
        width,
        height,
    });
    Ok(())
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
    if path.exists() {
        fs::remove_file(path)?;
    }
    Ok(())
}

fn try_reattach_from_pointer(
    state: &mut CollectorState,
    expected_lease: Option<&TrajectoryLockSnapshot>,
) {
    let Some(ptr) = read_active_pointer(&state.config.root_dir, &state.device_id) else {
        return;
    };
    if let Some(lease) = expected_lease
        && (ptr.owner_hash != lease.owner_hash || ptr.control_epoch != lease.control_epoch)
    {
        return;
    }
    let session_dir = PathBuf::from(&ptr.session_dir);
    let manifest_path = session_dir.join("manifest.json");
    let Ok(raw) = fs::read_to_string(&manifest_path) else {
        return;
    };
    let Ok(manifest) = serde_json::from_str::<TrajectoryManifest>(&raw) else {
        return;
    };
    if manifest.status != "active" {
        return;
    }
    let existing_steps = count_jsonl_lines(&session_dir.join("trajectory.jsonl"));
    let existing_artifacts = count_files_in_dir(&session_dir.join("artifacts"));
    state.active = Some(ActiveSession {
        session_dir,
        manifest,
        next_seq: existing_steps.saturating_add(1),
        next_artifact_seq: existing_artifacts.saturating_add(1),
        pending_artifacts: Vec::new(),
    });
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

fn write_manifest_atomic(session_dir: &Path, manifest: &TrajectoryManifest) -> CoreResult<()> {
    let bytes = serde_json::to_vec_pretty(manifest)?;
    write_private_atomic(&session_dir.join("manifest.json"), &bytes)
}

fn append_step_jsonl(session_dir: &Path, step: &TrajectoryStep) -> CoreResult<()> {
    let path = session_dir.join("trajectory.jsonl");
    reject_symlink(&path)?;
    let line = serde_json::to_string(step)?;
    let mut opts = OpenOptions::new();
    opts.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut file = opts.open(&path)?;
    writeln!(file, "{line}")?;
    file.flush()?;
    Ok(())
}

fn ensure_private_dir(path: &Path) -> CoreResult<()> {
    if let Ok(meta) = fs::symlink_metadata(path) {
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
        return Ok(());
    }
    fs::create_dir_all(path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o700));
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
    write_private_bytes(&tmp_path, bytes)?;
    fs::rename(&tmp_path, path)?;
    Ok(())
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
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptToolCall {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arguments: Option<Value>,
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
    pub device_step_count: usize,
    pub has_user_prompt: bool,
    pub has_final_response: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ClaudeHookPayload {
    pub session_id: Option<String>,
    pub transcript_path: Option<String>,
    pub cwd: Option<String>,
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
    let mut sessions = Vec::new();
    for entry in fs::read_dir(root_dir)? {
        let entry = entry?;
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        if entry.file_name().to_string_lossy().starts_with('.') {
            continue;
        }
        let manifest_path = path.join("manifest.json");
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

pub fn resolve_session_dir(
    root_dir: Option<&Path>,
    session_id_or_path: Option<&str>,
) -> CoreResult<PathBuf> {
    if let Some(target) = session_id_or_path.map(str::trim).filter(|s| !s.is_empty()) {
        let direct = PathBuf::from(target);
        if direct.join("manifest.json").is_file() {
            return Ok(direct);
        }
        if let Some(root) = root_dir {
            let nested = root.join(target);
            if nested.join("manifest.json").is_file() {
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
    Ok(PathBuf::from(&latest.path))
}

pub fn annotate_trajectory_session(
    session_dir: &Path,
    update: TrajectoryAnnotationUpdate,
) -> CoreResult<TrajectoryManifest> {
    let manifest_path = session_dir.join("manifest.json");
    let raw = fs::read_to_string(&manifest_path)?;
    let mut manifest: TrajectoryManifest = serde_json::from_str(&raw)?;
    if let Some(prompt) = update
        .user_prompt
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        manifest.annotations.user_prompt = Some(redact_for_logging(prompt));
    }
    if let Some(result) = update
        .final_result
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        manifest.annotations.final_result = Some(redact_for_logging(result));
    }
    if let Some(note) = update
        .note
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        manifest.annotations.notes.push(redact_for_logging(note));
    }
    for tag in update.tags {
        let trimmed = tag.trim();
        if !trimmed.is_empty() && !manifest.annotations.tags.iter().any(|t| t == trimmed) {
            manifest.annotations.tags.push(trimmed.to_string());
        }
    }
    write_manifest_atomic(session_dir, &manifest)?;
    Ok(manifest)
}

/// Explicitly attach an external coding-agent transcript (Claude Code, Codex CLI, Antigravity,
/// or generic JSONL) to a recorded trajectory session with zero runtime overhead on the model.
pub fn attach_agent_transcript(
    session_dir: &Path,
    transcript_path: &Path,
    agent_hint: Option<&str>,
    user_prompt_override: Option<&str>,
    final_result_override: Option<&str>,
) -> CoreResult<AttachTranscriptReport> {
    let manifest_path = session_dir.join("manifest.json");
    let raw_manifest = fs::read_to_string(&manifest_path)?;
    let mut manifest: TrajectoryManifest = serde_json::from_str(&raw_manifest)?;

    let raw_transcript = fs::read_to_string(transcript_path).map_err(|err| {
        CoreError::coded(
            "IO_ERROR",
            format!(
                "Failed to read transcript {}: {err}",
                transcript_path.display()
            ),
        )
    })?;

    let (detected_agent, turns, extracted_prompt, extracted_final) =
        parse_agent_transcript(&raw_transcript, agent_hint);

    let transcripts_dir = session_dir.join("transcripts");
    ensure_private_dir(&transcripts_dir)?;
    let ts_compact = format_compact_utc(now_epoch_ms());
    let safe_agent = sanitize_filename_token(&detected_agent, 20);
    let stored_rel = format!("transcripts/{safe_agent}_{ts_compact}.jsonl");
    let stored_full = session_dir.join(&stored_rel);

    // Scrub secrets line-by-line before storing the transcript copy.
    let mut redacted_lines = String::with_capacity(raw_transcript.len());
    for line in raw_transcript.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
            let safe_val = redact_trajectory_value(&val);
            if let Ok(serialized) = serde_json::to_string(&safe_val) {
                redacted_lines.push_str(&serialized);
                redacted_lines.push('\n');
                continue;
            }
        }
        redacted_lines.push_str(&redact_for_logging(trimmed));
        redacted_lines.push('\n');
    }
    write_private_bytes(&stored_full, redacted_lines.as_bytes())?;

    let device_steps = load_trajectory_steps(session_dir)?;

    let user_prompt = user_prompt_override
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(redact_for_logging)
        .or(extracted_prompt)
        .or_else(|| manifest.annotations.user_prompt.clone());
    let final_response = final_result_override
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(redact_for_logging)
        .or(extracted_final)
        .or_else(|| manifest.annotations.final_result.clone());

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
        device_step_count: device_steps.len(),
        has_user_prompt: user_prompt.is_some(),
        has_final_response: final_response.is_some(),
    })
}

fn load_trajectory_steps(session_dir: &Path) -> CoreResult<Vec<TrajectoryStep>> {
    let path = session_dir.join("trajectory.jsonl");
    if !path.is_file() {
        return Ok(Vec::new());
    }
    let raw = fs::read_to_string(&path)?;
    let mut steps = Vec::new();
    for line in raw.lines() {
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

fn parse_agent_transcript(
    raw: &str,
    agent_hint: Option<&str>,
) -> (
    String,
    Vec<AgentTranscriptTurn>,
    Option<String>,
    Option<String>,
) {
    let parsed_lines: Vec<Value> = raw
        .lines()
        .filter_map(|l| {
            let trimmed = l.trim();
            if trimmed.is_empty() {
                None
            } else {
                serde_json::from_str::<Value>(trimmed).ok()
            }
        })
        .collect();

    let detected = match agent_hint
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"))
    {
        Some(explicit) => explicit.to_ascii_lowercase(),
        None => detect_transcript_agent(&parsed_lines),
    };

    let mut turns = Vec::new();
    let mut first_user_prompt: Option<String> = None;
    let mut last_assistant_text: Option<String> = None;

    for val in &parsed_lines {
        let ts_utc = val
            .get("timestamp")
            .or_else(|| val.get("ts_utc"))
            .or_else(|| val.get("created_at"))
            .and_then(Value::as_str)
            .map(ToString::to_string);

        // 1. Claude Code JSONL (`type: "user"|"assistant"`, `message: { role, content }`)
        if let Some(msg) = val.get("message").and_then(Value::as_object) {
            let role = msg
                .get("role")
                .or_else(|| val.get("type"))
                .and_then(Value::as_str)
                .unwrap_or("unknown")
                .to_string();
            let (thinking, text, tool_calls) = extract_content_blocks(msg.get("content"));
            if thinking.is_some() || text.is_some() || !tool_calls.is_empty() {
                if role == "user" && first_user_prompt.is_none() {
                    first_user_prompt = text.clone();
                }
                if role == "assistant" && text.is_some() {
                    last_assistant_text = text.clone();
                }
                turns.push(AgentTranscriptTurn {
                    turn_index: turns.len() + 1,
                    ts_utc,
                    role,
                    thinking,
                    text,
                    tool_calls,
                });
            }
            continue;
        }

        // 2. Codex CLI rollout JSONL (`type: "response_item"`, `payload: { type, role, content, ... }`)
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
                        .to_string();
                    let (thinking, text, tool_calls) =
                        extract_content_blocks(payload.get("content"));
                    if role == "user" && first_user_prompt.is_none() {
                        first_user_prompt = text.clone();
                    }
                    if role == "assistant" && text.is_some() {
                        last_assistant_text = text.clone();
                    }
                    if thinking.is_some() || text.is_some() || !tool_calls.is_empty() {
                        turns.push(AgentTranscriptTurn {
                            turn_index: turns.len() + 1,
                            ts_utc,
                            role,
                            thinking,
                            text,
                            tool_calls,
                        });
                    }
                }
                "reasoning" => {
                    let thought = payload
                        .get("summary")
                        .and_then(Value::as_array)
                        .map(|arr| {
                            arr.iter()
                                .filter_map(|item| {
                                    item.get("text")
                                        .and_then(Value::as_str)
                                        .or_else(|| item.as_str())
                                })
                                .collect::<Vec<_>>()
                                .join("\n")
                        })
                        .filter(|s| !s.trim().is_empty())
                        .map(|s| redact_for_logging(&s));
                    if thought.is_some() {
                        turns.push(AgentTranscriptTurn {
                            turn_index: turns.len() + 1,
                            ts_utc,
                            role: "assistant".to_string(),
                            thinking: thought,
                            text: None,
                            tool_calls: Vec::new(),
                        });
                    }
                }
                "function_call" => {
                    let name = payload
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or("unknown")
                        .to_string();
                    let call_id = payload
                        .get("call_id")
                        .and_then(Value::as_str)
                        .map(ToString::to_string);
                    let args = payload.get("arguments").map(|a| {
                        a.as_str()
                            .and_then(|s| serde_json::from_str::<Value>(s).ok())
                            .map(|v| redact_trajectory_value(&v))
                            .unwrap_or_else(|| redact_trajectory_value(a))
                    });
                    turns.push(AgentTranscriptTurn {
                        turn_index: turns.len() + 1,
                        ts_utc,
                        role: "assistant".to_string(),
                        thinking: None,
                        text: None,
                        tool_calls: vec![TranscriptToolCall {
                            name,
                            id: call_id,
                            arguments: args,
                        }],
                    });
                }
                _ => {}
            }
            continue;
        }

        // 3. Antigravity / generic JSONL (`role` / `type`, `thought`/`thinking`, `text`/`content`, `tool_calls`)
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
            .map(redact_for_logging);
        let (block_thinking, block_text, mut tool_calls) =
            extract_content_blocks(val.get("content").or_else(|| val.get("parts")));
        let direct_text = val
            .get("text")
            .or_else(|| val.get("prompt"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(redact_for_logging);
        if let Some(arr) = val.get("tool_calls").and_then(Value::as_array) {
            for tc in arr {
                if let Some(name) = tc.get("name").and_then(Value::as_str) {
                    tool_calls.push(TranscriptToolCall {
                        name: name.to_string(),
                        id: tc
                            .get("id")
                            .and_then(Value::as_str)
                            .map(ToString::to_string),
                        arguments: tc
                            .get("arguments")
                            .or_else(|| tc.get("input"))
                            .map(redact_trajectory_value),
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
                    .map(redact_trajectory_value),
            });
        }
        let final_thinking = thinking.or(block_thinking);
        let final_text = direct_text.or(block_text);
        if final_thinking.is_some() || final_text.is_some() || !tool_calls.is_empty() {
            if matches!(role.as_str(), "user" | "human") && first_user_prompt.is_none() {
                first_user_prompt = final_text.clone();
            }
            if matches!(role.as_str(), "assistant" | "model") && final_text.is_some() {
                last_assistant_text = final_text.clone();
            }
            turns.push(AgentTranscriptTurn {
                turn_index: turns.len() + 1,
                ts_utc,
                role,
                thinking: final_thinking,
                text: final_text,
                tool_calls,
            });
        }
    }

    (detected, turns, first_user_prompt, last_assistant_text)
}

fn detect_transcript_agent(lines: &[Value]) -> String {
    for val in lines.iter().take(20) {
        if val.get("type").and_then(Value::as_str) == Some("response_item")
            || val.get("type").and_then(Value::as_str) == Some("session_meta")
        {
            return "codex".to_string();
        }
        if val.get("message").is_some()
            && matches!(
                val.get("type").and_then(Value::as_str),
                Some("user" | "assistant" | "system")
            )
        {
            return "claude-code".to_string();
        }
        if val.get("thought").is_some() || val.get("truncated_fields").is_some() {
            return "antigravity".to_string();
        }
    }
    "generic".to_string()
}

fn extract_content_blocks(
    content: Option<&Value>,
) -> (Option<String>, Option<String>, Vec<TranscriptToolCall>) {
    let Some(content) = content else {
        return (None, None, Vec::new());
    };
    if let Some(s) = content.as_str() {
        let trimmed = s.trim();
        let text = (!trimmed.is_empty()).then(|| redact_for_logging(trimmed));
        return (None, text, Vec::new());
    }
    let Some(arr) = content.as_array() else {
        return (None, None, Vec::new());
    };
    let mut thoughts = Vec::new();
    let mut texts = Vec::new();
    let mut tool_calls = Vec::new();

    for item in arr {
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
                    thoughts.push(redact_for_logging(t));
                }
            }
            "text" | "input_text" | "output_text" => {
                if let Some(t) = item
                    .get("text")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    texts.push(redact_for_logging(t));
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
                            .map(redact_trajectory_value),
                    });
                }
            }
            _ => {
                if let Some(t) = item
                    .get("text")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    texts.push(redact_for_logging(t));
                }
            }
        }
    }

    let thinking = (!thoughts.is_empty()).then(|| thoughts.join("\n"));
    let text = (!texts.is_empty()).then(|| texts.join("\n"));
    (thinking, text, tool_calls)
}

// ---------------------------------------------------------------------------
// Utility helpers
// ---------------------------------------------------------------------------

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

fn count_jsonl_lines(path: &Path) -> u64 {
    fs::read_to_string(path)
        .map(|s| s.lines().filter(|l| !l.trim().is_empty()).count() as u64)
        .unwrap_or(0)
}

fn count_files_in_dir(path: &Path) -> u64 {
    fs::read_dir(path)
        .map(|rd| rd.filter_map(Result::ok).count() as u64)
        .unwrap_or(0)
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

        // Only CAPTURE=1 without DIR -> disabled!
        let only_flag = HashMap::from([(TRAJECTORY_CAPTURE_ENV, "1")]);
        assert!(
            TrajectoryConfig::resolve_with_env(None, |k| only_flag.get(k).map(|v| (*v).into()))
                .is_none()
        );

        // Only DIR without CAPTURE=1 -> disabled!
        let only_dir = HashMap::from([(TRAJECTORY_DIR_ENV, "/tmp/traj")]);
        assert!(
            TrajectoryConfig::resolve_with_env(None, |k| only_dir.get(k).map(|v| (*v).into()))
                .is_none()
        );

        // Ambiguous/falsy values with DIR -> disabled!
        for bad in ["", "0", "false", "yes", "on", "TRUE_ISH", "2"] {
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

        // Whitespace DIR with CAPTURE=1 -> disabled!
        let blank_dir = HashMap::from([(TRAJECTORY_CAPTURE_ENV, "1"), (TRAJECTORY_DIR_ENV, "   ")]);
        assert!(
            TrajectoryConfig::resolve_with_env(None, |k| blank_dir.get(k).map(|v| (*v).into()))
                .is_none()
        );

        // Both valid -> enabled (EnvVars)!
        for good in ["1", "true", "TRUE", " True "] {
            let env = HashMap::from([
                (TRAJECTORY_CAPTURE_ENV, good),
                (TRAJECTORY_DIR_ENV, "/tmp/traj-ok"),
            ]);
            let cfg = TrajectoryConfig::resolve_with_env(None, |k| env.get(k).map(|v| (*v).into()))
                .expect("expected enabled");
            assert_eq!(cfg.source, TrajectoryEnableSource::EnvVars);
            assert_eq!(cfg.root_dir, PathBuf::from("/tmp/traj-ok"));
        }

        // Explicit CLI dir -> enabled (CliFlag)!
        let cli_cfg =
            TrajectoryConfig::resolve_with_env(Some(Path::new("/tmp/cli-traj")), |_| None)
                .expect("CLI flag should enable");
        assert_eq!(cli_cfg.source, TrajectoryEnableSource::CliFlag);
        assert_eq!(cli_cfg.root_dir, PathBuf::from("/tmp/cli-traj"));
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
            "0.4.18",
            "ios",
            Some("00008140-TEST".into()),
            "daemon",
            true,
            false,
            true,
        );

        // Before lock acquire, no session folder is created!
        assert!(!root.exists());
        assert!(collector.begin_step("ipc", None, None).is_none());

        let lease = TrajectoryLockSnapshot {
            owner: "claude-code".into(),
            owner_hash: "1122334455667788".into(),
            reason: "Verify settings screen".into(),
            control_epoch: 3,
            expires_at_ms: now_epoch_ms() + 300_000,
        };
        collector.on_lock_acquired(&lease, "ipc");
        let st = collector.status();
        assert!(st.active);
        let session_dir = PathBuf::from(st.active_session_dir.unwrap());
        assert!(session_dir.join("manifest.json").is_file());

        // Same-owner renew keeps the exact same session folder.
        let renewed = TrajectoryLockSnapshot {
            expires_at_ms: now_epoch_ms() + 600_000,
            ..lease.clone()
        };
        collector.on_lock_acquired(&renewed, "ipc");
        assert_eq!(
            collector.status().active_session_dir.as_deref(),
            Some(session_dir.to_string_lossy().as_ref())
        );

        // Record a step with screenshot + AX JSON + sensitive keys + base64 blob.
        let tok = collector.begin_step("ipc", None, Some(&renewed));
        collector.stage_artifact(
            "screenshot",
            "observe",
            "png",
            "image/png",
            b"\x89PNG\r\n\x1a\nfake-png-bytes",
            Some(1179),
            Some(2556),
        );
        collector.stage_json_artifact(
            "ax_tree",
            "observe_ax",
            &json!({
                "elements": [{"role": "Button", "label": "Continue"}],
                "session_key": "example-test-placeholder"
            }),
        );
        let seq = collector.finish_step(
            tok,
            StepRecordInput {
                method: "observe".into(),
                peer_pid: Some(4242),
                peer_uid: Some(1000),
                mcp_meta: Some(json!({ "traceparent": "00-abc-def-01" })),
                request: json!({
                    "session_key": "example-test-placeholder",
                    "approval_token": "abcd1239",
                    "include_image": true
                }),
                ok: true,
                error_code: None,
                error_message: None,
                response: Some(json!({
                    "ok": true,
                    "observation_id": "obs_1_deadbeef",
                    "inline_image": {
                        "mime_type": "image/png",
                        "data": "A".repeat(6000)
                    }
                })),
            },
        );
        assert!(seq.is_some());

        collector.on_lock_ended("released", "completed");
        assert!(!collector.status().active);

        let manifest: TrajectoryManifest =
            serde_json::from_str(&fs::read_to_string(session_dir.join("manifest.json")).unwrap())
                .unwrap();
        assert_eq!(manifest.status, "completed");
        assert_eq!(manifest.lock.end_reason.as_deref(), Some("released"));
        assert_eq!(manifest.lock.renew_count, 1);
        assert_eq!(manifest.summary.screenshot_count, 1);
        assert_eq!(manifest.summary.ax_snapshot_count, 1);

        let jsonl = fs::read_to_string(session_dir.join("trajectory.jsonl")).unwrap();
        assert!(!jsonl.contains("example-test-placeholder"));
        assert!(!jsonl.contains("abcd1239"));
        assert!(jsonl.contains("[omitted_base64 len=6000]"));
        assert!(jsonl.contains("traceparent"));

        let steps = load_trajectory_steps(&session_dir).unwrap();
        let obs_step = steps.iter().find(|s| s.method == "observe").unwrap();
        assert_eq!(obs_step.artifacts.len(), 2);
        for art in &obs_step.artifacts {
            assert!(session_dir.join(&art.path).is_file());
        }
    }

    #[test]
    fn attach_claude_and_codex_transcripts_preserves_prompt_thinking_and_final_result() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("traj");
        let collector = TrajectoryCollector::new(
            TrajectoryConfig::explicit_dir(root.clone()),
            "agent-iphone",
            "0.4.18",
            "ios",
            Some("SIM-1".into()),
            "daemon",
            true,
            false,
            true,
        );
        let lease = TrajectoryLockSnapshot {
            owner: "claude".into(),
            owner_hash: "0011223344556677".into(),
            reason: "Toggle airplane mode".into(),
            control_epoch: 1,
            expires_at_ms: now_epoch_ms() + 60_000,
        };
        collector.on_lock_acquired(&lease, "ipc");
        let session_dir = PathBuf::from(collector.status().active_session_dir.unwrap());
        collector.on_lock_ended("released", "completed");

        let transcript_file = tmp.path().join("claude-session.jsonl");
        let claude_jsonl = concat!(
            r#"{"type":"user","timestamp":"2026-12-21T09:00:00Z","message":{"role":"user","content":"Open Settings and check Wi-Fi"}}"#,
            "\n",
            r#"{"type":"assistant","timestamp":"2026-12-21T09:00:02Z","message":{"role":"assistant","content":[{"type":"thinking","thinking":"First I will observe the screen."},{"type":"tool_use","id":"tu_1","name":"phone_observe","input":{"include_image":true}}]}}"#,
            "\n",
            r#"{"type":"assistant","timestamp":"2026-12-21T09:00:05Z","message":{"role":"assistant","content":[{"type":"text","text":"Wi-Fi is currently enabled."}]}}"#,
            "\n"
        );
        fs::write(&transcript_file, claude_jsonl).unwrap();

        let report = attach_agent_transcript(&session_dir, &transcript_file, None, None, None)
            .expect("attach transcript");
        assert_eq!(report.agent, "claude-code");
        assert_eq!(report.turn_count, 3);
        assert_eq!(report.thinking_count, 1);
        assert_eq!(report.tool_call_count, 1);
        assert!(report.has_user_prompt);
        assert!(report.has_final_response);

        let stitched: StitchedTrajectory = serde_json::from_str(
            &fs::read_to_string(session_dir.join("stitched_trajectory.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(
            stitched.user_prompt.as_deref(),
            Some("Open Settings and check Wi-Fi")
        );
        assert_eq!(
            stitched.final_response.as_deref(),
            Some("Wi-Fi is currently enabled.")
        );
        assert_eq!(
            stitched.agent_turns[1].thinking.as_deref(),
            Some("First I will observe the screen.")
        );
    }

    #[test]
    fn lease_expiry_finalizes_session_automatically() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("traj-exp");
        let collector = TrajectoryCollector::new(
            TrajectoryConfig::explicit_dir(root.clone()),
            "agent-iphone",
            "0.4.18",
            "ios",
            Some("DEV-EXP".into()),
            "daemon",
            true,
            false,
            true,
        );
        let past_lease = TrajectoryLockSnapshot {
            owner: "agent-exp".into(),
            owner_hash: "aabbccddeeff0011".into(),
            reason: "short lease".into(),
            control_epoch: 9,
            expires_at_ms: now_epoch_ms().saturating_sub(2_000),
        };
        collector.on_lock_acquired(&past_lease, "ipc");
        let session_dir = PathBuf::from(collector.status().active_session_dir.unwrap());

        collector.check_lease_expiry(None);
        assert!(!collector.status().active);

        let manifest: TrajectoryManifest =
            serde_json::from_str(&fs::read_to_string(session_dir.join("manifest.json")).unwrap())
                .unwrap();
        assert_eq!(manifest.status, "expired");
        assert_eq!(manifest.lock.end_reason.as_deref(), Some("lease_expired"));
    }
}

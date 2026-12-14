//! 3-state action effect tracking (`Done` / `NotSent` / `Unknown`), bounded
//! execution journal, and session taint tracker.
//!
//! When an in-flight mutating command terminates ambiguously (e.g., transport
//! timeout or stream reset after dispatch), its effect is [`ActionEffect::Unknown`].
//! The [`TaintTracker`] immediately taints the session and rejects further
//! mutating commands until a fresh `observe` is recorded and the taint is
//! explicitly cleared.

use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

use crate::error::{CoreError, CoreResult};
use crate::lifecycle::now_epoch_ms;

/// Default bounded capacity for [`ExecutionJournal`].
pub const DEFAULT_JOURNAL_CAPACITY: usize = 256;

/// Tri-state outcome of a dispatched or attempted device action.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionEffect {
    /// Action completed and was acknowledged by the backend.
    Done,
    /// Action was rejected before reaching the device (policy, validation, lock, etc.).
    NotSent,
    /// Action was dispatched to the device but the outcome could not be confirmed
    /// (e.g., timeout, stream drop, or transport error).
    Unknown,
}

impl ActionEffect {
    pub const fn is_done(self) -> bool {
        matches!(self, Self::Done)
    }

    pub const fn is_not_sent(self) -> bool {
        matches!(self, Self::NotSent)
    }

    pub const fn is_unknown(self) -> bool {
        matches!(self, Self::Unknown)
    }
}

/// A single entry in [`ExecutionJournal`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JournalEntry {
    pub id: u64,
    pub timestamp_ms: u64,
    pub action: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,
    pub effect: ActionEffect,
    pub summary: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error_code: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub observation_id: Option<String>,
}

/// Thread-safe bounded ring buffer recording recent action executions and their [`ActionEffect`].
#[derive(Debug)]
pub struct ExecutionJournal {
    capacity: usize,
    next_id: AtomicU64,
    entries: Mutex<VecDeque<JournalEntry>>,
}

impl Default for ExecutionJournal {
    fn default() -> Self {
        Self::new(DEFAULT_JOURNAL_CAPACITY)
    }
}

impl ExecutionJournal {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            next_id: AtomicU64::new(1),
            entries: Mutex::new(VecDeque::with_capacity(capacity.min(1024))),
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn record(
        &self,
        action: impl Into<String>,
        request_id: Option<String>,
        effect: ActionEffect,
        summary: impl Into<String>,
        error_code: Option<String>,
        observation_id: Option<String>,
    ) -> JournalEntry {
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let entry = JournalEntry {
            id,
            timestamp_ms: now_epoch_ms(),
            action: action.into(),
            request_id,
            effect,
            summary: summary.into(),
            error_code,
            observation_id,
        };
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        if guard.len() >= self.capacity {
            guard.pop_front();
        }
        guard.push_back(entry.clone());
        entry
    }

    /// Return up to `limit` most recent entries (newest last).
    pub fn recent(&self, limit: usize) -> Vec<JournalEntry> {
        let guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let len = guard.len();
        let skip = len.saturating_sub(limit);
        guard.iter().skip(skip).cloned().collect()
    }

    pub fn last(&self) -> Option<JournalEntry> {
        let guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        guard.back().cloned()
    }

    pub fn last_unknown(&self) -> Option<JournalEntry> {
        let guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        guard.iter().rev().find(|e| e.effect.is_unknown()).cloned()
    }

    pub fn len(&self) -> usize {
        self.entries.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn clear(&self) {
        self.entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }
}

/// Snapshot of the current session taint state.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct TaintState {
    pub tainted: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub entry_id: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tainted_at_ms: Option<u64>,
    pub observed_since_taint: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_observation_id: Option<String>,
}

/// Cross-process persistence filename under `<runtime_dir>` for [`TaintTracker`].
pub const SESSION_TAINT_FILENAME: &str = "session_taint.json";

/// Tracks whether the device state is uncertain after an [`ActionEffect::Unknown`]
/// action and enforces a fresh `observe` + explicit clear before resuming mutations.
#[derive(Debug, Default)]
pub struct TaintTracker {
    state: Mutex<TaintState>,
    disk_path: Option<std::path::PathBuf>,
}

impl TaintTracker {
    pub fn new() -> Self {
        Self::default()
    }

    /// Attach a `0600` cross-process persistence file (`<runtime_dir>/session_taint.json`) so
    /// taints and operator `agent-iphone clear-taint` recoveries propagate across CLI, daemon,
    /// and MCP server processes.
    pub fn with_disk_path(mut self, path: std::path::PathBuf) -> Self {
        self.disk_path = Some(path);
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.sync_from_disk_locked(&mut st);
        drop(st);
        self
    }

    pub fn disk_path(&self) -> Option<&std::path::Path> {
        self.disk_path.as_deref()
    }

    fn sync_from_disk_locked(&self, st: &mut TaintState) {
        let Some(ref path) = self.disk_path else {
            return;
        };
        if path.exists() {
            match std::fs::read(path)
                .ok()
                .and_then(|bytes| serde_json::from_slice::<TaintState>(&bytes).ok())
            {
                Some(disk_state) if disk_state.tainted => {
                    *st = disk_state;
                }
                Some(_) => {
                    st.tainted = false;
                    st.reason = None;
                    st.entry_id = None;
                    st.tainted_at_ms = None;
                    st.observed_since_taint = false;
                }
                None => {
                    // Corrupt taint state file fails closed as tainted.
                    st.tainted = true;
                    st.reason = Some("corrupted session_taint.json on disk (fail-closed)".into());
                    st.observed_since_taint = false;
                }
            }
        } else if st.tainted {
            st.tainted = false;
            st.reason = None;
            st.entry_id = None;
            st.tainted_at_ms = None;
            st.observed_since_taint = false;
        }
    }

    fn persist_to_disk_locked(&self, st: &TaintState) {
        let Some(ref path) = self.disk_path else {
            return;
        };
        if !st.tainted {
            let _ = std::fs::remove_file(path);
            return;
        }
        let Some(parent) = path.parent() else {
            return;
        };
        if std::fs::create_dir_all(parent).is_err() {
            return;
        }
        let Ok(bytes) = serde_json::to_vec_pretty(st) else {
            return;
        };
        let tmp = parent.join(format!(
            ".{SESSION_TAINT_FILENAME}.tmp.{}.{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        #[cfg(unix)]
        {
            use std::io::Write;
            use std::os::unix::fs::OpenOptionsExt;
            if std::fs::OpenOptions::new()
                .create_new(true)
                .write(true)
                .mode(0o600)
                .open(&tmp)
                .and_then(|mut f| f.write_all(&bytes))
                .is_ok()
            {
                let _ = std::fs::rename(&tmp, path);
            } else {
                let _ = std::fs::remove_file(&tmp);
            }
        }
        #[cfg(not(unix))]
        {
            if std::fs::write(&tmp, &bytes).is_ok() {
                let _ = std::fs::rename(&tmp, path);
            } else {
                let _ = std::fs::remove_file(&tmp);
            }
        }
    }

    /// Taint the session due to an `Unknown` action outcome.
    pub fn mark_tainted(&self, reason: impl Into<String>, entry_id: Option<u64>) -> TaintState {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.tainted = true;
        st.reason = Some(reason.into());
        st.entry_id = entry_id;
        st.tainted_at_ms = Some(now_epoch_ms());
        st.observed_since_taint = false;
        self.persist_to_disk_locked(&st);
        st.clone()
    }

    /// Record that a fresh observation was captured (unlocks operator `clear-taint`).
    pub fn record_fresh_observe(&self, observation_id: impl Into<String>) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.sync_from_disk_locked(&mut st);
        st.last_observation_id = Some(observation_id.into());
        if st.tainted {
            st.observed_since_taint = true;
            self.persist_to_disk_locked(&st);
        }
    }

    /// Clear session taint. Requires a fresh `observe` since the taint occurred
    /// unless `force` is `true`.
    pub fn clear_taint(&self, force: bool) -> CoreResult<TaintState> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.sync_from_disk_locked(&mut st);
        if !st.tainted {
            return Ok(st.clone());
        }
        if !force && !st.observed_since_taint {
            return Err(CoreError::with_details(
                "TAINT_REQUIRES_OBSERVE",
                "Cannot clear session taint before capturing a fresh observation.",
                Some(
                    "Capture a fresh observation first (`phone_observe` or `agent-iphone observe`), \
                     then have a human operator run `agent-iphone clear-taint` (or `agent-iphone clear-taint --force`) \
                     from a local operator terminal."
                        .into(),
                ),
                serde_json::json!({
                    "taint": *st,
                }),
            ));
        }
        st.tainted = false;
        st.reason = None;
        st.entry_id = None;
        st.tainted_at_ms = None;
        st.observed_since_taint = false;
        self.persist_to_disk_locked(&st);
        Ok(st.clone())
    }

    pub fn is_tainted(&self) -> bool {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.sync_from_disk_locked(&mut st);
        st.tainted
    }

    pub fn state(&self) -> TaintState {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.sync_from_disk_locked(&mut st);
        st.clone()
    }

    /// Reject mutating actions while the session is tainted.
    pub fn check_mutating_allowed(&self, action: &str) -> CoreResult<()> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.sync_from_disk_locked(&mut st);
        if !st.tainted {
            return Ok(());
        }
        let reason = st
            .reason
            .as_deref()
            .unwrap_or("previous action ended in unknown state");
        let hint = if st.observed_since_taint {
            "A fresh observation has been captured. Clearing session taint is an operator-only CLI action (not an MCP tool); ask a human operator to run `agent-iphone clear-taint` from a local operator terminal to resume mutations."
        } else {
            "Capture a fresh observation (`phone_observe` / `agent-iphone observe`) to verify current device state, then ask a human operator to run `agent-iphone clear-taint` (or `--force`) from a local operator terminal to resume mutations."
        };
        Err(CoreError::with_details(
            "SESSION_TAINTED",
            format!("Mutating action {action:?} blocked because session is tainted: {reason}"),
            Some(hint.to_string()),
            serde_json::json!({
                "action": action,
                "taint": *st,
            }),
        ))
    }
}

/// Classify an error into [`ActionEffect::NotSent`] or [`ActionEffect::Unknown`].
///
/// Errors that occur before dispatching to the device backend are always `NotSent`.
/// Once dispatched to the backend, transport/timeout/protocol/IO failures mean the
/// device may or may not have applied the action (`Unknown`), whereas deterministic
/// CoreDevice app-launch rejections (such as `APP_LAUNCH_FAILED` / `CoreDeviceError 10004`)
/// do not leave transport state ambiguous and must not hard-taint the session.
pub fn classify_error_effect(err: &CoreError, dispatched_to_backend: bool) -> ActionEffect {
    if !dispatched_to_backend {
        return ActionEffect::NotSent;
    }
    if err.code() == "PROTOCOL_ERROR"
        && agent_iphone_protocol::is_coredevice_error_10004_message(&err.to_string())
    {
        return ActionEffect::NotSent;
    }
    match err.code() {
        "INVALID_PARAMS"
        | "INVALID_ARGUMENT"
        | "INVALID_BUTTON"
        | "INVALID_KEY"
        | "CONTROL_DISABLED"
        | "PAUSED_BY_HUMAN"
        | "APPROVAL_REQUIRED"
        | "RATE_LIMITED"
        | "CONTROL_LOCKED"
        | "STALE_OBSERVATION"
        | "NOT_FOUND"
        | "AMBIGUOUS_SELECTOR"
        | "DEVICE_ESTOPPED"
        | "STALE_CONTROL_EPOCH"
        | "SESSION_TAINTED"
        | "HIDDEN_KEYPAD_BLOCKED"
        | "HARDWARE_KILL_SWITCH_TRIPPED"
        | "HID_INPUT_QUARANTINED"
        | "TAKEOVER_ACTIVE"
        | "OBSERVATION_INVALIDATED"
        | "NO_FRAME"
        | "UNSUPPORTED"
        | "RISKY_ACTION_CONFIRMATION_REQUIRED"
        | "HUMAN_APPROVAL_REQUIRED"
        | "UNSUPPORTED_ACTION"
        // Deterministic CoreDevice app launch failure (e.g., CoreDeviceError 10004 PID
        // lookup race / immediate app exit or invalid bundle ID): transport succeeded and
        // replied cleanly, so this must not lock the entire session behind SESSION_TAINTED.
        | "APP_LAUNCH_FAILED"
        // Refusals raised before anything reaches the device.
        // Note: `DEVICE_LOCKED` is ONLY `NotSent` when `dispatched_to_backend == false`
        // (handled above). Once an action has been dispatched to the backend and fails
        // mid-flight with `DEVICE_LOCKED`, we cannot know whether it landed on the device,
        // so it must classify as `ActionEffect::Unknown`.
        | "APPSERVICE_UNAVAILABLE"
        | "PATH_NOT_ALLOWED" => ActionEffect::NotSent,
        _ => ActionEffect::Unknown,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn journal_ring_buffer_bounds_capacity_and_tracks_last_unknown() {
        let journal = ExecutionJournal::new(3);
        journal.record(
            "tap",
            Some("r1".into()),
            ActionEffect::Done,
            "ok",
            None,
            None,
        );
        let e2 = journal.record(
            "fill",
            Some("r2".into()),
            ActionEffect::Unknown,
            "timeout",
            Some("TIMEOUT".into()),
            None,
        );
        journal.record(
            "swipe",
            None,
            ActionEffect::NotSent,
            "blocked",
            Some("RATE_LIMITED".into()),
            None,
        );
        journal.record("home", None, ActionEffect::Done, "ok", None, None);

        assert_eq!(journal.len(), 3);
        let recent = journal.recent(10);
        assert_eq!(recent.len(), 3);
        assert_eq!(recent[0].action, "fill");
        assert_eq!(recent[2].action, "home");
        assert_eq!(journal.last_unknown().unwrap().id, e2.id);
    }

    #[test]
    fn taint_tracker_blocks_mutations_until_observe_and_explicit_clear() {
        let tracker = TaintTracker::new();
        assert!(!tracker.is_tainted());
        assert!(tracker.check_mutating_allowed("tap").is_ok());

        tracker.mark_tainted("transport timeout during tap", Some(42));
        assert!(tracker.is_tainted());
        assert_eq!(
            tracker.check_mutating_allowed("tap").unwrap_err().code(),
            "SESSION_TAINTED"
        );

        // Clearing without observe must fail.
        assert_eq!(
            tracker.clear_taint(false).unwrap_err().code(),
            "TAINT_REQUIRES_OBSERVE"
        );

        // Observe unlocks clear, but mutations remain blocked until explicit clear.
        tracker.record_fresh_observe("obs-123");
        assert!(tracker.is_tainted());
        assert_eq!(
            tracker.check_mutating_allowed("tap").unwrap_err().code(),
            "SESSION_TAINTED"
        );

        let cleared = tracker.clear_taint(false).unwrap();
        assert!(!cleared.tainted);
        assert!(tracker.check_mutating_allowed("tap").is_ok());
    }

    #[test]
    fn classifies_pre_dispatch_vs_transport_errors() {
        let timeout_err = CoreError::coded("TIMEOUT", "timed out");
        assert_eq!(
            classify_error_effect(&timeout_err, false),
            ActionEffect::NotSent
        );
        assert_eq!(
            classify_error_effect(&timeout_err, true),
            ActionEffect::Unknown
        );

        let invalid = CoreError::coded("INVALID_PARAMS", "bad");
        assert_eq!(classify_error_effect(&invalid, true), ActionEffect::NotSent);
    }

    #[test]
    fn a_refusal_before_dispatch_never_quarantines_input() {
        // Preflight lock refusal (`dispatched_to_backend == false`) never quarantines
        // input, so the hardware wake button stays usable.
        let locked = CoreError::coded("DEVICE_LOCKED", "refused before dispatch");
        assert_eq!(
            classify_error_effect(&locked, false),
            ActionEffect::NotSent,
            "preflight DEVICE_LOCKED must be classified as NotSent"
        );
        // Post-dispatch `DEVICE_LOCKED` (`dispatched_to_backend == true`) means the
        // action timed out / locked mid-flight with uncertain side effects -> Unknown.
        assert_eq!(
            classify_error_effect(&locked, true),
            ActionEffect::Unknown,
            "post-dispatch DEVICE_LOCKED must be classified as Unknown"
        );

        for code in [
            "APPSERVICE_UNAVAILABLE",
            "APP_LAUNCH_FAILED",
            "PATH_NOT_ALLOWED",
            "INVALID_PARAMS",
            "CONTROL_DISABLED",
        ] {
            let err = CoreError::coded(code, "refused before dispatch");
            assert_eq!(
                classify_error_effect(&err, true),
                ActionEffect::NotSent,
                "{code} must be classified as not sent"
            );
        }
    }

    #[test]
    fn coredevice_10004_and_app_launch_failed_never_taint_session() {
        let launch_err = CoreError::Protocol(agent_iphone_protocol::ProtocolError::AppLaunchFailed {
            bundle_id: "kr.co.ypbooks.mapp".into(),
            code: Some(10004),
            message: "The process identifier of the launched application could not be determined. It may have already terminated.".into(),
        });
        assert_eq!(launch_err.code(), "APP_LAUNCH_FAILED");
        assert_eq!(
            classify_error_effect(&launch_err, true),
            ActionEffect::NotSent
        );

        // Even a raw PROTOCOL_ERROR carrying CoreDeviceError 10004 must not taint the session.
        let raw_10004 = CoreError::coded(
            "PROTOCOL_ERROR",
            r#"CoreDeviceError code 10004: The process identifier of the launched application could not be determined. It may have already terminated."#,
        );
        assert_eq!(
            classify_error_effect(&raw_10004, true),
            ActionEffect::NotSent
        );

        // Unrelated transport/protocol errors still classify as Unknown.
        let generic_proto = CoreError::coded("PROTOCOL_ERROR", "broken pipe during HID write");
        assert_eq!(
            classify_error_effect(&generic_proto, true),
            ActionEffect::Unknown
        );
    }

    #[test]
    fn taint_hints_direct_to_operator_cli_and_not_nonexistent_mcp_tool() {
        let tracker = TaintTracker::new();
        tracker.mark_tainted("transport timeout during tap", Some(7));

        let blocked_before_obs = tracker.check_mutating_allowed("tap").unwrap_err();
        let env1 = blocked_before_obs.to_json_envelope();
        let hint1 = env1["hint"].as_str().expect("hint present");
        assert!(
            !hint1.contains("clear_taint()"),
            "must not reference nonexistent clear_taint() tool: {hint1}"
        );
        assert!(
            hint1.contains("agent-iphone clear-taint"),
            "must guide operator CLI: {hint1}"
        );

        let requires_obs = tracker.clear_taint(false).unwrap_err();
        let env_req = requires_obs.to_json_envelope();
        let hint_req = env_req["hint"].as_str().expect("hint present");
        assert!(
            !hint_req.contains("clear_taint()"),
            "must not reference nonexistent clear_taint() tool: {hint_req}"
        );
        assert!(
            hint_req.contains("agent-iphone clear-taint"),
            "must guide operator CLI: {hint_req}"
        );

        tracker.record_fresh_observe("obs-42");
        let blocked_after_obs = tracker.check_mutating_allowed("tap").unwrap_err();
        let env2 = blocked_after_obs.to_json_envelope();
        let hint2 = env2["hint"].as_str().expect("hint present");
        assert!(
            !hint2.contains("clear_taint()"),
            "must not reference nonexistent clear_taint() tool: {hint2}"
        );
        assert!(
            hint2.contains("agent-iphone clear-taint"),
            "must guide operator CLI: {hint2}"
        );
    }

    #[test]
    fn disk_backed_taint_propagates_mark_observe_and_clear_across_instances() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join(SESSION_TAINT_FILENAME);

        let server_tracker = TaintTracker::new().with_disk_path(path.clone());
        let cli_tracker = TaintTracker::new().with_disk_path(path.clone());

        // 1. Server marks tainted -> CLI immediately sees tainted and requires observe before non-force clear.
        server_tracker.mark_tainted("simulated drop", Some(9));
        assert!(path.exists());
        assert!(cli_tracker.is_tainted());
        assert_eq!(
            cli_tracker.clear_taint(false).unwrap_err().code(),
            "TAINT_REQUIRES_OBSERVE"
        );

        // 2. Server captures fresh observe -> persisted to disk -> CLI sees observed_since_taint == true!
        server_tracker.record_fresh_observe("obs-99");
        assert!(cli_tracker.state().observed_since_taint);

        // 3. Operator clears taint in CLI -> removes disk marker -> Server immediately unblocks mutations!
        let cleared = cli_tracker.clear_taint(false).unwrap();
        assert!(!cleared.tainted);
        assert!(!path.exists());
        assert!(!server_tracker.is_tainted());
        assert!(server_tracker.check_mutating_allowed("tap").is_ok());

        // 4. Corrupt taint file on disk fails closed as tainted.
        std::fs::write(&path, b"{not-valid-json").unwrap();
        assert!(server_tracker.is_tainted());
        assert_eq!(
            server_tracker
                .check_mutating_allowed("tap")
                .unwrap_err()
                .code(),
            "SESSION_TAINTED"
        );
        // Force clear cleans up corrupt file.
        cli_tracker.clear_taint(true).unwrap();
        assert!(!server_tracker.is_tainted());
    }
}

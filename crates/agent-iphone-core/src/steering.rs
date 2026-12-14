//! Mid-run human steering (`said`) and Takeover/Handback observation invalidation (`#5`).
//!
//! - [`SteeringQueue`]: bounded, thread-safe FIFO queue allowing human operators to push live
//!   steering messages (`say`) that drain into the next agent tool response (`human_said`).
//! - [`TakeoverObservationGuard`]: tracks an observation epoch that is invalidated whenever
//!   a human Takeover or Handback occurs, rejecting mutating actions until a fresh `observe`
//!   succeeds under the new epoch.

use std::collections::VecDeque;
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex as StdMutex;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{CoreError, CoreResult};
use crate::lifecycle::now_epoch_ms;

/// Default maximum queued steering messages before oldest messages are evicted.
pub const DEFAULT_STEERING_CAPACITY: usize = 128;

/// Default filename inside `runtime_dir` for cross-process disk-backed steering messages.
pub const STEERING_QUEUE_FILENAME: &str = "steering.jsonl";

#[cfg(unix)]
fn set_file_mode_0600(path: &Path) -> std::io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(path, fs::Permissions::from_mode(0o600))
}

#[cfg(not(unix))]
fn set_file_mode_0600(_path: &Path) -> std::io::Result<()> {
    Ok(())
}

fn append_steering_line(path: &Path, msg: &SteeringMessage) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut line =
        serde_json::to_string(msg).map_err(|e| std::io::Error::new(ErrorKind::InvalidData, e))?;
    line.push('\n');

    let mut opts = OpenOptions::new();
    opts.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut file = opts.open(path)?;
    file.write_all(line.as_bytes())?;
    file.flush()?;
    let _ = set_file_mode_0600(path);
    Ok(())
}

fn drain_steering_file(path: &Path) -> Vec<SteeringMessage> {
    let drain_name = format!(
        ".drain-{}-{}.steering.jsonl",
        std::process::id(),
        uuid::Uuid::new_v4().simple()
    );
    let drain_path = path
        .parent()
        .map(|p| p.join(&drain_name))
        .unwrap_or_else(|| PathBuf::from(&drain_name));

    if let Err(err) = fs::rename(path, &drain_path) {
        if err.kind() != ErrorKind::NotFound {
            tracing::warn!(
                path = %path.display(),
                error = %err,
                "failed to atomically claim disk steering queue"
            );
        }
        return Vec::new();
    }

    let mut out = Vec::new();
    if let Ok(file) = fs::File::open(&drain_path) {
        for line in BufReader::new(file).lines().map_while(Result::ok) {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Ok(msg) = serde_json::from_str::<SteeringMessage>(trimmed) {
                out.push(msg);
            }
        }
    }
    let _ = fs::remove_file(&drain_path);
    out
}

fn count_steering_file(path: &Path) -> usize {
    let Ok(file) = fs::File::open(path) else {
        return 0;
    };
    BufReader::new(file)
        .lines()
        .map_while(Result::ok)
        .filter(|line| {
            let trimmed = line.trim();
            !trimmed.is_empty() && serde_json::from_str::<SteeringMessage>(trimmed).is_ok()
        })
        .count()
}

/// A live mid-run steering message sent by a human operator.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SteeringMessage {
    pub id: String,
    pub sender: String,
    pub text: String,
    pub created_at_ms: u64,
}

/// Thread-safe FIFO queue for mid-run human steering (`say` -> drained as `human_said`).
///
/// When configured with a `disk_path` (`<runtime_dir>/steering.jsonl`, `0600`), `say()`
/// atomically appends JSON lines and `drain_said()` atomically drains both in-memory and
/// disk-backed messages so separate processes (e.g. `serve-mirror` `POST /api/say` and
/// a running MCP/daemon) share live steering messages.
#[derive(Debug)]
pub struct SteeringQueue {
    max_messages: usize,
    disk_path: Option<PathBuf>,
    messages: StdMutex<VecDeque<SteeringMessage>>,
}

impl Default for SteeringQueue {
    fn default() -> Self {
        Self::new()
    }
}

impl SteeringQueue {
    pub fn new() -> Self {
        Self::with_capacity(DEFAULT_STEERING_CAPACITY)
    }

    pub fn with_capacity(max_messages: usize) -> Self {
        Self {
            max_messages: max_messages.max(1),
            disk_path: None,
            messages: StdMutex::new(VecDeque::new()),
        }
    }

    /// Enable cross-process disk backing at `path` (e.g. `<runtime_dir>/steering.jsonl`).
    pub fn with_disk_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.disk_path = Some(path.into());
        self
    }

    /// Configured disk backing path, if any.
    pub fn disk_path(&self) -> Option<&Path> {
        self.disk_path.as_deref()
    }

    /// Push a live operator steering message (`sender = "operator"`).
    pub fn say(&self, text: impl Into<String>) -> SteeringMessage {
        self.say_from("operator", text)
    }

    /// Push a live steering message with an explicit sender identifier.
    pub fn say_from(&self, sender: impl Into<String>, text: impl Into<String>) -> SteeringMessage {
        let msg = SteeringMessage {
            id: uuid::Uuid::new_v4().to_string(),
            sender: sender.into(),
            text: text.into(),
            created_at_ms: now_epoch_ms(),
        };
        if let Some(ref path) = self.disk_path {
            if let Err(err) = append_steering_line(path, &msg) {
                tracing::warn!(
                    path = %path.display(),
                    error = %err,
                    "failed to append steering message to disk; falling back to in-memory queue"
                );
            } else {
                return msg;
            }
        }
        let mut q = self.messages.lock().unwrap_or_else(|e| e.into_inner());
        while q.len() >= self.max_messages {
            q.pop_front();
        }
        q.push_back(msg.clone());
        msg
    }

    /// Drain all queued steering messages (in-memory and disk-backed) in FIFO order.
    pub fn drain_said(&self) -> Vec<SteeringMessage> {
        let mut q = self.messages.lock().unwrap_or_else(|e| e.into_inner());
        let mut drained: Vec<SteeringMessage> = q.drain(..).collect();
        if let Some(ref path) = self.disk_path {
            let disk_msgs = drain_steering_file(path);
            drained.extend(disk_msgs);
        }
        if drained.len() > self.max_messages {
            let excess = drained.len() - self.max_messages;
            drained.drain(..excess);
        }
        drained
    }

    /// Number of currently queued (undrained) steering messages.
    pub fn pending_count(&self) -> usize {
        let mem = self
            .messages
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len();
        let disk = self
            .disk_path
            .as_deref()
            .map(count_steering_file)
            .unwrap_or(0);
        (mem + disk).min(self.max_messages)
    }

    pub fn is_empty(&self) -> bool {
        self.pending_count() == 0
    }

    /// Drain queued steering messages and attach them as `"human_said"` on a JSON object
    /// tool response if any messages were pending. Returns the number of attached messages.
    pub fn attach_to_response(&self, response: &mut Value) -> usize {
        let drained = self.drain_said();
        if drained.is_empty() {
            return 0;
        }
        let count = drained.len();
        if let Some(obj) = response.as_object_mut()
            && let Ok(val) = serde_json::to_value(&drained)
        {
            obj.insert("human_said".to_string(), val);
        }
        count
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ObservationGuardState {
    epoch: u64,
    in_takeover: bool,
    requires_fresh_observe: bool,
    last_observed_epoch: Option<u64>,
}

impl Default for ObservationGuardState {
    fn default() -> Self {
        Self {
            epoch: 1,
            in_takeover: false,
            requires_fresh_observe: false,
            last_observed_epoch: None,
        }
    }
}

/// Snapshot of [`TakeoverObservationGuard`] status for diagnostics or JSON responses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TakeoverObservationStatus {
    pub epoch: u64,
    pub in_takeover: bool,
    pub requires_fresh_observe: bool,
    pub last_observed_epoch: Option<u64>,
}

/// Guard invalidating the observation epoch on human Takeover and Handback,
/// rejecting mutating actions until a fresh `observe` succeeds (`#5`).
#[derive(Debug, Default)]
pub struct TakeoverObservationGuard {
    state: StdMutex<ObservationGuardState>,
}

impl TakeoverObservationGuard {
    pub fn new() -> Self {
        Self::default()
    }

    /// Enter human takeover: bumps observation epoch and invalidates all prior observations.
    pub fn on_takeover(&self) -> u64 {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.in_takeover = true;
        st.epoch = st.epoch.saturating_add(1);
        st.requires_fresh_observe = true;
        st.last_observed_epoch = None;
        st.epoch
    }

    /// Complete human handback: exits takeover, bumps observation epoch again, and requires
    /// a fresh `observe` before any mutating action is permitted.
    pub fn on_handback(&self) -> u64 {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.in_takeover = false;
        st.epoch = st.epoch.saturating_add(1);
        st.requires_fresh_observe = true;
        st.last_observed_epoch = None;
        st.epoch
    }

    /// Reconcile in-memory takeover state against cross-process disk `pause_state.json`.
    ///
    /// - `Some(false)` while `in_takeover` is `true` transitions `in_takeover` to `false`,
    ///   bumps the observation epoch, and preserves `requires_fresh_observe = true` (same
    ///   effect as [`Self::on_handback`]) so a local CLI `agent-iphone resume` never leaves
    ///   a running MCP/daemon deadlocked in `TAKEOVER_ACTIVE`.
    /// - `Some(true)` while `in_takeover` is `false` enters takeover (same effect as
    ///   [`Self::on_takeover`]).
    /// - `None` (no `pause_state.json` present on disk) is a no-op.
    pub fn reconcile_disk_pause_state(&self, disk_paused: Option<bool>) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        match disk_paused {
            Some(false) if st.in_takeover => {
                st.in_takeover = false;
                st.epoch = st.epoch.saturating_add(1);
                st.requires_fresh_observe = true;
                st.last_observed_epoch = None;
            }
            Some(true) if !st.in_takeover => {
                st.in_takeover = true;
                st.epoch = st.epoch.saturating_add(1);
                st.requires_fresh_observe = true;
                st.last_observed_epoch = None;
            }
            _ => {}
        }
    }

    /// Record a successful `observe` call. If not currently in takeover, validates the current
    /// epoch and clears the fresh-observe requirement.
    pub fn record_observe_success(&self) -> u64 {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !st.in_takeover {
            st.last_observed_epoch = Some(st.epoch);
            st.requires_fresh_observe = false;
        }
        st.epoch
    }

    /// Current observation epoch.
    pub fn epoch(&self) -> u64 {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).epoch
    }

    /// Full status snapshot.
    pub fn status(&self) -> TakeoverObservationStatus {
        let st = *self.state.lock().unwrap_or_else(|e| e.into_inner());
        TakeoverObservationStatus {
            epoch: st.epoch,
            in_takeover: st.in_takeover,
            requires_fresh_observe: st.requires_fresh_observe,
            last_observed_epoch: st.last_observed_epoch,
        }
    }

    /// Returns `true` when mutating actions are currently allowed without a fresh `observe`.
    pub fn is_observation_valid(&self) -> bool {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        !st.in_takeover && !st.requires_fresh_observe
    }

    /// Convenience alias for [`Self::check_mutating_action`] when no action name is specified.
    pub fn check_mutation_allowed(&self) -> CoreResult<()> {
        self.check_mutating_action("mutate")
    }

    /// Reject mutating actions while human takeover is active or until a fresh `observe`
    /// succeeds after takeover/handback.
    pub fn check_mutating_action(&self, action: &str) -> CoreResult<()> {
        let st = *self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.in_takeover {
            return Err(CoreError::with_details(
                "TAKEOVER_ACTIVE",
                format!(
                    "Refusing mutating action {action:?}: human takeover is currently active (epoch={}).",
                    st.epoch
                ),
                Some("Wait for human handback, then run observe before mutating actions.".into()),
                serde_json::json!({
                    "action": action,
                    "epoch": st.epoch,
                    "in_takeover": true,
                }),
            ));
        }
        if st.requires_fresh_observe || st.last_observed_epoch.is_some_and(|e| e < st.epoch) {
            return Err(CoreError::with_details(
                "OBSERVATION_INVALIDATED",
                format!(
                    "Refusing mutating action {action:?}: observation epoch ({}) was invalidated by human takeover/handback; a fresh observe is required.",
                    st.epoch
                ),
                Some("Call observe to capture fresh post-handback screen state before mutating actions.".into()),
                serde_json::json!({
                    "action": action,
                    "epoch": st.epoch,
                    "last_observed_epoch": st.last_observed_epoch,
                }),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn steering_queue_fifo_drain_and_attach_to_response() {
        let q = SteeringQueue::with_capacity(2);
        assert!(q.is_empty());

        q.say("first message (evicted)");
        q.say("stop and check the cart total");
        q.say_from("alice", "use the coupon code SAVE10");
        assert_eq!(q.pending_count(), 2);

        let mut resp = json!({"ok": true, "action": "observe"});
        let attached = q.attach_to_response(&mut resp);
        assert_eq!(attached, 2);
        assert!(q.is_empty());

        let said = resp.get("human_said").unwrap().as_array().unwrap();
        assert_eq!(said.len(), 2);
        assert_eq!(said[0]["text"], "stop and check the cart total");
        assert_eq!(said[0]["sender"], "operator");
        assert_eq!(said[1]["text"], "use the coupon code SAVE10");
        assert_eq!(said[1]["sender"], "alice");

        // Second attach with empty queue does not overwrite or insert empty array
        let mut resp2 = json!({"ok": true});
        assert_eq!(q.attach_to_response(&mut resp2), 0);
        assert!(resp2.get("human_said").is_none());
    }

    #[test]
    fn takeover_and_handback_invalidate_observation_until_fresh_observe() {
        let guard = TakeoverObservationGuard::new();
        assert!(guard.is_observation_valid());
        assert!(guard.check_mutating_action("tap").is_ok());

        // Human takes over -> epoch bumps, mutating actions blocked with TAKEOVER_ACTIVE
        let e1 = guard.on_takeover();
        assert_eq!(e1, 2);
        assert!(!guard.is_observation_valid());
        assert_eq!(
            guard.check_mutating_action("tap").unwrap_err().code(),
            "TAKEOVER_ACTIVE"
        );

        // Observe during takeover does NOT unlock mutating actions
        guard.record_observe_success();
        assert_eq!(
            guard.check_mutating_action("tap").unwrap_err().code(),
            "TAKEOVER_ACTIVE"
        );

        // Human hands back -> epoch bumps again, mutating actions blocked until fresh observe
        let e2 = guard.on_handback();
        assert_eq!(e2, 3);
        assert!(!guard.is_observation_valid());
        assert_eq!(
            guard.check_mutating_action("tap").unwrap_err().code(),
            "OBSERVATION_INVALIDATED"
        );

        // Fresh observe succeeds -> mutating actions permitted again
        let obs_epoch = guard.record_observe_success();
        assert_eq!(obs_epoch, 3);
        assert!(guard.is_observation_valid());
        assert!(guard.check_mutating_action("tap").is_ok());
    }

    #[test]
    fn disk_backed_steering_queue_delivers_across_instances_with_0600_perms() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join(STEERING_QUEUE_FILENAME);

        let mirror_q = SteeringQueue::with_capacity(4).with_disk_path(&path);
        let daemon_q = SteeringQueue::with_capacity(4).with_disk_path(&path);

        mirror_q.say("pause before checkout");
        mirror_q.say_from("mirror-ui", "pick the blue option");
        assert_eq!(daemon_q.pending_count(), 2);

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "steering.jsonl must be 0600");
        }

        let drained = daemon_q.drain_said();
        assert_eq!(drained.len(), 2);
        assert_eq!(drained[0].text, "pause before checkout");
        assert_eq!(drained[0].sender, "operator");
        assert_eq!(drained[1].text, "pick the blue option");
        assert_eq!(drained[1].sender, "mirror-ui");

        // Both instances see empty queue after drain
        assert!(daemon_q.is_empty());
        assert!(mirror_q.is_empty());
        assert!(mirror_q.drain_said().is_empty());
    }

    #[test]
    fn takeover_guard_reconciles_cross_process_disk_pause_transitions() {
        let guard = TakeoverObservationGuard::new();
        // None (no file) is a no-op
        guard.reconcile_disk_pause_state(None);
        assert!(guard.is_observation_valid());

        // Cross-process pause (false -> true) enters takeover
        guard.reconcile_disk_pause_state(Some(true));
        assert!(guard.status().in_takeover);
        assert_eq!(
            guard.check_mutating_action("tap").unwrap_err().code(),
            "TAKEOVER_ACTIVE"
        );

        // Cross-process resume (true -> false) triggers handback (NOT TAKEOVER_ACTIVE deadlock)
        guard.reconcile_disk_pause_state(Some(false));
        assert!(!guard.status().in_takeover);
        assert!(guard.status().requires_fresh_observe);
        assert_eq!(
            guard.check_mutating_action("tap").unwrap_err().code(),
            "OBSERVATION_INVALIDATED"
        );

        // Fresh observe unlocks mutations
        guard.record_observe_success();
        assert!(guard.check_mutating_action("tap").is_ok());
    }
}

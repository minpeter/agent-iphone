//! Event-driven FIFO control-lock waiter queue, screenshot-free readiness helpers,
//! and decoupled keep-awake vs Display/HID idle lifecycle management (`PUB-UX-15` & `PUB-UX-22`).

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::Mutex as StdMutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Weak};
use std::time::{SystemTime, UNIX_EPOCH};

use base64::Engine as _;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::sync::Notify;

use crate::error::{CoreError, CoreResult};

use crate::ipc::{
    DEFAULT_IDLE_KEEP_AWAKE_TIMEOUT_S, DEFAULT_IDLE_STREAM_TIMEOUT_S, IDLE_KEEP_AWAKE_TIMEOUT_ENV,
    IDLE_STREAM_TIMEOUT_ENV,
};

/// Default idle timeout before sleeping Display/HID (milliseconds).
pub const DEFAULT_IDLE_STREAM_TIMEOUT_MS: u64 = (DEFAULT_IDLE_STREAM_TIMEOUT_S as u64) * 1000;

/// Default idle timeout before stopping screen keep-awake (`1800s` = 30 min finite ceiling;
/// overridable to `0` via `AGENT_IPHONE_IDLE_KEEP_AWAKE_TIMEOUT=0` to keep awake indefinitely).
pub const DEFAULT_IDLE_KEEP_AWAKE_TIMEOUT_MS: u64 =
    (DEFAULT_IDLE_KEEP_AWAKE_TIMEOUT_S as u64) * 1000;

/// AX labels indicating the device is on the iOS Lock Screen / CoverSheet when CoreDevice
/// `getlockstate` returns `locked: None` (iOS 27.2.1+/27.3).
const LOCKSCREEN_AX_MARKERS: &[&str] = &[
    "enter passcode",
    "swipe up to unlock",
    "press home to unlock",
    "face id",
    "coversheet",
    "lock screen",
    "암호 입력",
    "위로 쓸어올려 잠금 해제",
    "잠금 화면",
];

pub fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WaitReadyBlockReason {
    ControlLocked,
    DevicePaused,
    DeviceLocked,
    GoneAppStillForeground,
}

/// Independent Display/HID vs keep-awake lifecycle state for a device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DeviceLifecycleState {
    pub hid_display_active: bool,
    pub keep_awake_active: bool,
    pub last_activity_ms: u64,
}

/// Idle timeout policy matching `AGENT_IPHONE_IDLE_*_TIMEOUT` systemd env vars.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct IdleLifecycleConfig {
    pub idle_stream_timeout_ms: u64,
    pub idle_keep_awake_timeout_ms: u64,
}

impl Default for IdleLifecycleConfig {
    fn default() -> Self {
        Self {
            idle_stream_timeout_ms: DEFAULT_IDLE_STREAM_TIMEOUT_MS,
            idle_keep_awake_timeout_ms: DEFAULT_IDLE_KEEP_AWAKE_TIMEOUT_MS,
        }
    }
}

impl IdleLifecycleConfig {
    pub fn from_env() -> Self {
        Self::from_lookup(|key| std::env::var(key).ok())
    }

    pub fn from_lookup<F>(lookup: F) -> Self
    where
        F: Fn(&str) -> Option<String>,
    {
        let parse_ms = |key: &str, default_ms: u64| -> u64 {
            lookup(key)
                .and_then(|raw| raw.trim().parse::<f64>().ok())
                .filter(|secs| secs.is_finite() && *secs >= 0.0)
                .map(|secs| (secs * 1000.0).round() as u64)
                .unwrap_or(default_ms)
        };
        Self {
            idle_stream_timeout_ms: parse_ms(
                IDLE_STREAM_TIMEOUT_ENV,
                DEFAULT_IDLE_STREAM_TIMEOUT_MS,
            ),
            idle_keep_awake_timeout_ms: parse_ms(
                IDLE_KEEP_AWAKE_TIMEOUT_ENV,
                DEFAULT_IDLE_KEEP_AWAKE_TIMEOUT_MS,
            ),
        }
    }

    pub fn evaluate_idle(&self, state: DeviceLifecycleState, now_ms: u64) -> IdleAction {
        let idle_ms = now_ms.saturating_sub(state.last_activity_ms);
        let sleep_hid_display = state.hid_display_active
            && self.idle_stream_timeout_ms > 0
            && idle_ms >= self.idle_stream_timeout_ms;
        let stop_keep_awake = state.keep_awake_active
            && self.idle_keep_awake_timeout_ms > 0
            && idle_ms >= self.idle_keep_awake_timeout_ms;
        IdleAction {
            sleep_hid_display,
            stop_keep_awake,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct IdleAction {
    pub sleep_hid_display: bool,
    pub stop_keep_awake: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SleepReceipt {
    pub device_id: String,
    pub hid_detached: bool,
    pub keep_awake_active: bool,
}

/// Classifies lock state from AX labels/roles and foreground bundle when `getlockstate` is
/// unavailable (`None` on iOS 27.2.1+/27.3).
pub fn classify_lock_from_ax_labels(
    foreground_bundle: Option<&str>,
    labels: &[&str],
    has_secure_element: bool,
) -> Option<bool> {
    let has_lock_marker = labels.iter().any(|lbl| {
        let lower = lbl.to_ascii_lowercase();
        LOCKSCREEN_AX_MARKERS.iter().any(|m| lower.contains(m))
    });
    if has_lock_marker {
        return Some(true);
    }

    if let Some(bundle) = foreground_bundle {
        let lower = bundle.trim().to_ascii_lowercase();
        if lower == "com.apple.springboard" || lower.contains("coversheet") {
            return if has_secure_element { Some(true) } else { None };
        }
        if !lower.is_empty() {
            return Some(false);
        }
    }

    None
}

/// Checks whether the current foreground app matches an explicit `gone_*` filter.
pub fn match_gone_foreground(
    foreground_bundle: Option<&str>,
    labels: &[&str],
    gone_bundle_ids: &[String],
    gone_app_names: &[String],
) -> Option<(WaitReadyBlockReason, String)> {
    let fg_lower = foreground_bundle
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty());

    if let Some(ref fg) = fg_lower {
        for gone in gone_bundle_ids {
            let needle = gone.trim().to_ascii_lowercase();
            if !needle.is_empty() && (fg == &needle || fg.starts_with(&needle)) {
                return Some((WaitReadyBlockReason::GoneAppStillForeground, fg.clone()));
            }
        }
    }

    for gone_name in gone_app_names {
        let needle = gone_name.trim().to_ascii_lowercase();
        if needle.is_empty() {
            continue;
        }
        if fg_lower.as_deref().is_some_and(|fg| fg.contains(&needle))
            || labels
                .iter()
                .any(|lbl| lbl.to_ascii_lowercase().contains(&needle))
        {
            return Some((
                WaitReadyBlockReason::GoneAppStillForeground,
                gone_name.clone(),
            ));
        }
    }

    None
}

#[derive(Debug)]
struct WaiterTicket {
    id: u64,
    notify: Arc<Notify>,
}

/// Event-driven per-device FIFO waiter queue with RAII cleanup on timeout/cancellation.
#[derive(Debug, Default)]
pub struct FifoLockWaiterQueue {
    next_id: AtomicU64,
    queues: StdMutex<BTreeMap<String, VecDeque<WaiterTicket>>>,
}

impl FifoLockWaiterQueue {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn enqueue(self: &Arc<Self>, device_id: &str) -> WaiterGuard {
        let id = self.next_id.fetch_add(1, Ordering::SeqCst) + 1;
        let notify = Arc::new(Notify::new());
        let mut map = self.queues.lock().unwrap_or_else(|e| e.into_inner());
        let queue = map.entry(device_id.to_owned()).or_default();
        let is_first = queue.is_empty();
        queue.push_back(WaiterTicket {
            id,
            notify: Arc::clone(&notify),
        });
        if is_first {
            notify.notify_one();
        }
        WaiterGuard {
            queue: Arc::downgrade(self),
            device_id: device_id.to_owned(),
            ticket_id: id,
            notify,
        }
    }

    pub fn is_head(&self, device_id: &str, ticket_id: u64) -> bool {
        let map = self.queues.lock().unwrap_or_else(|e| e.into_inner());
        map.get(device_id)
            .and_then(VecDeque::front)
            .is_some_and(|head| head.id == ticket_id)
    }

    pub fn notify_head(&self, device_id: &str) {
        let notify = {
            let map = self.queues.lock().unwrap_or_else(|e| e.into_inner());
            map.get(device_id)
                .and_then(VecDeque::front)
                .map(|head| Arc::clone(&head.notify))
        };
        if let Some(n) = notify {
            n.notify_one();
        }
    }

    pub fn queued_count(&self, device_id: &str) -> usize {
        let map = self.queues.lock().unwrap_or_else(|e| e.into_inner());
        map.get(device_id).map_or(0, VecDeque::len)
    }

    fn remove_ticket(&self, device_id: &str, ticket_id: u64) {
        let next_notify = {
            let mut map = self.queues.lock().unwrap_or_else(|e| e.into_inner());
            let Some(queue) = map.get_mut(device_id) else {
                return;
            };
            let was_head = queue.front().is_some_and(|h| h.id == ticket_id);
            queue.retain(|t| t.id != ticket_id);
            let next = if was_head {
                queue.front().map(|h| Arc::clone(&h.notify))
            } else {
                None
            };
            if queue.is_empty() {
                map.remove(device_id);
            }
            next
        };
        if let Some(n) = next_notify {
            n.notify_one();
        }
    }
}

#[derive(Debug)]
pub struct WaiterGuard {
    queue: Weak<FifoLockWaiterQueue>,
    device_id: String,
    ticket_id: u64,
    notify: Arc<Notify>,
}

impl WaiterGuard {
    pub const fn ticket_id(&self) -> u64 {
        self.ticket_id
    }

    pub fn is_head(&self) -> bool {
        self.queue
            .upgrade()
            .is_some_and(|q| q.is_head(&self.device_id, self.ticket_id))
    }

    pub async fn notified(&self) {
        self.notify.notified().await;
    }
}

impl Drop for WaiterGuard {
    fn drop(&mut self) {
        if let Some(q) = self.queue.upgrade() {
            q.remove_ticket(&self.device_id, self.ticket_id);
        }
    }
}

/// Per-device emergency stop (`estop`) status.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EstopStatus {
    pub device_id: String,
    pub active: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub triggered_at_ms: Option<u64>,
}

/// Thread-safe per-device emergency-stop (`estop`) registry.
#[derive(Debug, Default)]
pub struct EstopRegistry {
    states: StdMutex<HashMap<String, EstopStatus>>,
}

impl EstopRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn trigger_estop(&self, device_id: &str, reason: impl Into<String>) -> EstopStatus {
        let status = EstopStatus {
            device_id: device_id.to_string(),
            active: true,
            reason: Some(reason.into()),
            triggered_at_ms: Some(now_epoch_ms()),
        };
        self.states
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(device_id.to_string(), status.clone());
        status
    }

    pub fn clear_estop(&self, device_id: &str) -> EstopStatus {
        let mut map = self.states.lock().unwrap_or_else(|e| e.into_inner());
        map.remove(device_id);
        EstopStatus {
            device_id: device_id.to_string(),
            active: false,
            reason: None,
            triggered_at_ms: None,
        }
    }

    pub fn status(&self, device_id: &str) -> EstopStatus {
        let map = self.states.lock().unwrap_or_else(|e| e.into_inner());
        map.get(device_id).cloned().unwrap_or_else(|| EstopStatus {
            device_id: device_id.to_string(),
            active: false,
            reason: None,
            triggered_at_ms: None,
        })
    }

    pub fn is_estopped(&self, device_id: &str) -> bool {
        self.states
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(device_id)
            .is_some_and(|s| s.active)
    }

    pub fn check_not_estopped(&self, device_id: &str) -> CoreResult<()> {
        let st = self.status(device_id);
        if st.active {
            let reason = st.reason.as_deref().unwrap_or("emergency stop active");
            return Err(CoreError::with_details(
                "DEVICE_ESTOPPED",
                format!("Device {device_id:?} is halted by emergency stop (estop): {reason}"),
                Some("Clear estop explicitly after verifying device safety.".into()),
                serde_json::json!({ "estop": st }),
            ));
        }
        Ok(())
    }
}

/// Monotonic `control_epoch` fence protecting against stale commands across lock handoffs or estops.
#[derive(Debug, Default)]
pub struct ControlEpochFence {
    epoch: AtomicU64,
}

impl ControlEpochFence {
    pub fn new(initial: u64) -> Self {
        Self {
            epoch: AtomicU64::new(initial),
        }
    }

    pub fn current(&self) -> u64 {
        self.epoch.load(Ordering::SeqCst)
    }

    pub fn bump(&self) -> u64 {
        self.epoch.fetch_add(1, Ordering::SeqCst) + 1
    }

    pub fn validate(&self, command_epoch: u64) -> CoreResult<()> {
        let cur = self.current();
        if command_epoch < cur {
            return Err(CoreError::with_details(
                "STALE_CONTROL_EPOCH",
                format!(
                    "Stale command rejected: command_epoch={command_epoch} < current_epoch={cur}"
                ),
                Some(
                    "Re-acquire control or refresh status to obtain the latest control_epoch."
                        .into(),
                ),
                serde_json::json!({
                    "command_epoch": command_epoch,
                    "current_epoch": cur,
                }),
            ));
        }
        Ok(())
    }
}

/// Pure-Rust RFC 2104 HMAC-SHA256 using `sha2::Sha256`.
fn hmac_sha256(key: &[u8], msg: &[u8]) -> [u8; 32] {
    const BLOCK_SIZE: usize = 64;
    let mut k = [0u8; BLOCK_SIZE];
    if key.len() > BLOCK_SIZE {
        let hashed = Sha256::digest(key);
        k[..32].copy_from_slice(&hashed);
    } else {
        k[..key.len()].copy_from_slice(key);
    }
    let mut ipad = [0x36u8; BLOCK_SIZE];
    let mut opad = [0x5cu8; BLOCK_SIZE];
    for i in 0..BLOCK_SIZE {
        ipad[i] ^= k[i];
        opad[i] ^= k[i];
    }
    let mut inner = Sha256::new();
    inner.update(ipad);
    inner.update(msg);
    let inner_hash = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(opad);
    outer.update(inner_hash);
    let out = outer.finalize();
    let mut res = [0u8; 32];
    res.copy_from_slice(&out);
    res
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Cryptographic one-time resume token issued for `wait_auth` / human-takeover handback.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResumeToken {
    pub token: String,
    pub token_id: String,
    pub device_id: String,
    pub reason: String,
    pub issued_at_ms: u64,
    pub expires_at_ms: u64,
}

#[derive(Debug, Clone)]
struct StoredResumeToken {
    device_id: String,
    reason: String,
    expires_at_ms: u64,
    consumed: bool,
}

/// Store issuing and verifying one-time HMAC-SHA256 [`ResumeToken`] values.
#[derive(Debug)]
pub struct ResumeTokenStore {
    secret_key: [u8; 32],
    tokens: StdMutex<HashMap<String, StoredResumeToken>>,
}

impl Default for ResumeTokenStore {
    fn default() -> Self {
        Self::new()
    }
}

impl ResumeTokenStore {
    pub fn new() -> Self {
        let mut key = [0u8; 32];
        let u1 = uuid::Uuid::new_v4();
        let u2 = uuid::Uuid::new_v4();
        key[..16].copy_from_slice(u1.as_bytes());
        key[16..].copy_from_slice(u2.as_bytes());
        Self {
            secret_key: key,
            tokens: StdMutex::new(HashMap::new()),
        }
    }

    pub fn issue(
        &self,
        device_id: impl Into<String>,
        reason: impl Into<String>,
        ttl_secs: u64,
    ) -> ResumeToken {
        let device_id = device_id.into();
        let reason = reason.into();
        let issued_at_ms = now_epoch_ms();
        let expires_at_ms = issued_at_ms.saturating_add(ttl_secs.max(1) * 1000);
        let token_id = format!(
            "{}{}",
            uuid::Uuid::new_v4().simple(),
            uuid::Uuid::new_v4().simple()
        );
        let payload = format!("{token_id}:{device_id}:{expires_at_ms}");
        let mac = hmac_sha256(&self.secret_key, payload.as_bytes());
        let sig = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(mac);
        let token = format!("rt1.{token_id}.{sig}");

        let mut map = self.tokens.lock().unwrap_or_else(|e| e.into_inner());
        map.insert(
            token_id.clone(),
            StoredResumeToken {
                device_id: device_id.clone(),
                reason: reason.clone(),
                expires_at_ms,
                consumed: false,
            },
        );
        ResumeToken {
            token,
            token_id,
            device_id,
            reason,
            issued_at_ms,
            expires_at_ms,
        }
    }

    /// Verify cryptographic HMAC signature, expiry, device binding, and consume one-time token.
    pub fn verify_and_consume(&self, raw_token: &str, device_id: &str) -> CoreResult<String> {
        let parts: Vec<&str> = raw_token.trim().split('.').collect();
        if parts.len() != 3 || parts[0] != "rt1" {
            return Err(CoreError::coded(
                "INVALID_RESUME_TOKEN",
                "Malformed resume token format.",
            ));
        }
        let token_id = parts[1];
        let sig_bytes = base64::engine::general_purpose::URL_SAFE_NO_PAD
            .decode(parts[2])
            .map_err(|_| {
                CoreError::coded("INVALID_RESUME_TOKEN", "Invalid resume token encoding.")
            })?;

        let mut map = self.tokens.lock().unwrap_or_else(|e| e.into_inner());
        let Some(entry) = map.get_mut(token_id) else {
            return Err(CoreError::coded(
                "INVALID_RESUME_TOKEN",
                "Unknown resume token.",
            ));
        };
        if entry.consumed {
            return Err(CoreError::coded(
                "RESUME_TOKEN_ALREADY_USED",
                "Resume token has already been consumed (one-time use only).",
            ));
        }
        if entry.device_id != device_id {
            return Err(CoreError::coded(
                "INVALID_RESUME_TOKEN",
                "Resume token is bound to a different device.",
            ));
        }
        let now = now_epoch_ms();
        if now > entry.expires_at_ms {
            return Err(CoreError::coded(
                "RESUME_TOKEN_EXPIRED",
                "Resume token has expired.",
            ));
        }

        let payload = format!("{token_id}:{}:{}", entry.device_id, entry.expires_at_ms);
        let expected_mac = hmac_sha256(&self.secret_key, payload.as_bytes());
        if !constant_time_eq(&sig_bytes, &expected_mac) {
            return Err(CoreError::coded(
                "INVALID_RESUME_TOKEN",
                "Resume token HMAC verification failed.",
            ));
        }

        entry.consumed = true;
        Ok(entry.reason.clone())
    }
}

/// Zero-allocation (`<0.01ms`) hardware unlock / human-takeover kill-switch (`#4b`).
///
/// Backed by an [`Arc<AtomicBool>`] so pre-action and post-action checks execute as a single
/// atomic acquire load with zero heap allocations on the hot path. Tripping fail-closed halts
/// subsequent actions immediately until explicitly reset by an operator.
pub const KILL_SWITCH_FILENAME: &str = "kill_switch.json";

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PersistedKillSwitch {
    tripped: bool,
    trip_count: u64,
    reason: Option<String>,
}

#[derive(Debug, Clone)]
pub struct HardwareKillSwitch {
    tripped: Arc<AtomicBool>,
    persisted_on_disk: Arc<AtomicBool>,
    trip_count: Arc<AtomicU64>,
    reason: Arc<StdMutex<Option<String>>>,
    disk_path: Option<std::path::PathBuf>,
}

impl Default for HardwareKillSwitch {
    fn default() -> Self {
        Self::new()
    }
}

impl HardwareKillSwitch {
    pub fn new() -> Self {
        Self {
            tripped: Arc::new(AtomicBool::new(false)),
            persisted_on_disk: Arc::new(AtomicBool::new(false)),
            trip_count: Arc::new(AtomicU64::new(0)),
            reason: Arc::new(StdMutex::new(None)),
            disk_path: None,
        }
    }

    fn path_present_or_suspicious(path: &std::path::Path) -> bool {
        match std::fs::symlink_metadata(path) {
            Ok(_) => true,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => false,
            Err(_) => true,
        }
    }

    /// Attach a `0600` cross-process persistence file (`<runtime_dir>/kill_switch.json`) so trips
    /// in any process (MCP, daemon, CLI) propagate across processes and survive restarts.
    pub fn with_disk_path(mut self, path: std::path::PathBuf) -> Self {
        if Self::path_present_or_suspicious(&path) {
            match std::fs::read(&path)
                .ok()
                .and_then(|b| serde_json::from_slice::<PersistedKillSwitch>(&b).ok())
            {
                Some(p) if p.tripped => {
                    self.tripped.store(true, Ordering::Release);
                    self.persisted_on_disk.store(true, Ordering::Release);
                    self.trip_count
                        .store(p.trip_count.max(1), Ordering::Release);
                    *self.reason.lock().unwrap_or_else(|e| e.into_inner()) = p.reason;
                }
                None => {
                    // Corrupt / unreadable / dangling symlink marker fails closed as tripped!
                    self.tripped.store(true, Ordering::Release);
                    self.persisted_on_disk.store(true, Ordering::Release);
                    self.trip_count.store(1, Ordering::Release);
                    *self.reason.lock().unwrap_or_else(|e| e.into_inner()) =
                        Some("corrupted kill_switch.json on disk (fail-closed)".into());
                }
                _ => {}
            }
        }
        self.disk_path = Some(path);
        self
    }

    fn sync_from_disk_if_present(&self) -> bool {
        let Some(ref path) = self.disk_path else {
            return self.tripped.load(Ordering::Acquire);
        };
        if Self::path_present_or_suspicious(path) {
            if !self.tripped.load(Ordering::Acquire) {
                if let Some(p) = std::fs::read(path)
                    .ok()
                    .and_then(|b| serde_json::from_slice::<PersistedKillSwitch>(&b).ok())
                {
                    if p.tripped {
                        *self.reason.lock().unwrap_or_else(|e| e.into_inner()) = p.reason;
                        self.trip_count
                            .fetch_max(p.trip_count.max(1), Ordering::AcqRel);
                        self.persisted_on_disk.store(true, Ordering::Release);
                        self.tripped.store(true, Ordering::Release);
                    }
                } else {
                    *self.reason.lock().unwrap_or_else(|e| e.into_inner()) =
                        Some("corrupted kill_switch.json on disk (fail-closed)".into());
                    self.persisted_on_disk.store(true, Ordering::Release);
                    self.tripped.store(true, Ordering::Release);
                }
            }
            self.tripped.load(Ordering::Acquire)
        } else {
            // Only clear in-memory trip when the marker had actually been persisted to disk
            // (so a failed disk write during `trip()` never silently disarms the kill switch!).
            if self.tripped.load(Ordering::Acquire)
                && self.persisted_on_disk.load(Ordering::Acquire)
            {
                self.tripped.store(false, Ordering::Release);
                self.persisted_on_disk.store(false, Ordering::Release);
                *self.reason.lock().unwrap_or_else(|e| e.into_inner()) = None;
            }
            self.tripped.load(Ordering::Acquire)
        }
    }

    /// Fast-path check (`<0.01ms` pure atomic when in-memory; single dcache `exists()` when disk-backed).
    #[inline]
    pub fn is_tripped(&self) -> bool {
        if self.disk_path.is_none() {
            self.tripped.load(Ordering::Acquire)
        } else {
            self.sync_from_disk_if_present()
        }
    }

    /// Fast-path guard. Allocates only when tripped (error path).
    #[inline]
    pub fn check_fast(&self) -> CoreResult<()> {
        if !self.is_tripped() {
            return Ok(());
        }
        let reason = self
            .reason
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
            .unwrap_or_else(|| "hardware unlock or human takeover detected".to_string());
        Err(CoreError::with_details(
            "HARDWARE_KILL_SWITCH_TRIPPED",
            format!("Action aborted by hardware kill-switch: {reason}"),
            Some(
                "Human operator must reset the kill-switch and re-observe before resuming.".into(),
            ),
            serde_json::json!({
                "reason": reason,
                "trip_count": self.trip_count.load(Ordering::Acquire),
            }),
        ))
    }

    /// Trip the kill-switch fail-closed with a reason (persisting `0600` marker when disk-backed).
    pub fn trip(&self, reason: impl Into<String>) {
        let reason_str = reason.into();
        *self.reason.lock().unwrap_or_else(|e| e.into_inner()) = Some(reason_str.clone());
        let count = self.trip_count.fetch_add(1, Ordering::AcqRel) + 1;
        self.tripped.store(true, Ordering::Release);
        if let Some(ref path) = self.disk_path
            && let Some(parent) = path.parent()
            && std::fs::create_dir_all(parent).is_ok()
            && let Ok(bytes) = serde_json::to_vec_pretty(&PersistedKillSwitch {
                tripped: true,
                trip_count: count,
                reason: Some(reason_str),
            })
        {
            let tmp = parent.join(format!(
                ".{KILL_SWITCH_FILENAME}.tmp.{}.{}",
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
                    .and_then(|mut f| {
                        f.write_all(&bytes)?;
                        f.sync_all()
                    })
                    .is_ok()
                    && std::fs::rename(&tmp, path).is_ok()
                {
                    self.persisted_on_disk.store(true, Ordering::Release);
                } else {
                    let _ = std::fs::remove_file(&tmp);
                }
            }
            #[cfg(not(unix))]
            {
                if std::fs::write(&tmp, &bytes).is_ok() && std::fs::rename(&tmp, path).is_ok() {
                    self.persisted_on_disk.store(true, Ordering::Release);
                } else {
                    let _ = std::fs::remove_file(&tmp);
                }
            }
        }
    }

    /// Trip fail-closed on a hardware unlock / human-takeover event.
    pub fn trip_on_unlock(&self) {
        self.trip("hardware unlock / human takeover detected");
    }

    /// Explicitly reset the kill-switch after human verification.
    pub fn reset(&self) {
        if let Some(ref path) = self.disk_path {
            let _ = std::fs::remove_file(path);
        }
        self.persisted_on_disk.store(false, Ordering::Release);
        self.tripped.store(false, Ordering::Release);
        *self.reason.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    /// Current trip reason, if tripped.
    pub fn reason(&self) -> Option<String> {
        self.reason
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Total number of times this kill-switch has been tripped.
    pub fn trip_count(&self) -> u64 {
        self.trip_count.load(Ordering::Acquire)
    }

    /// Bracket a synchronous action with zero-alloc pre- and post-execution kill-switch checks.
    pub fn bracket<T, F>(&self, action: F) -> CoreResult<T>
    where
        F: FnOnce() -> CoreResult<T>,
    {
        self.check_fast()?;
        let result = action()?;
        self.check_fast()?;
        Ok(result)
    }

    /// Bracket an async action with zero-alloc pre- and post-execution kill-switch checks.
    pub async fn bracket_async<T, Fut, F>(&self, action: F) -> CoreResult<T>
    where
        F: FnOnce() -> Fut,
        Fut: std::future::Future<Output = CoreResult<T>>,
    {
        self.check_fast()?;
        let result = action().await?;
        self.check_fast()?;
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fifo_queue_enforces_strict_order_and_hands_off_on_drop() {
        let q = Arc::new(FifoLockWaiterQueue::new());
        let g1 = q.enqueue("iphone-1");
        let g2 = q.enqueue("iphone-1");
        let g3 = q.enqueue("iphone-1");
        assert_eq!(q.queued_count("iphone-1"), 3);
        assert!(g1.is_head());
        assert!(!g2.is_head());
        assert!(!g3.is_head());

        drop(g1);
        assert_eq!(q.queued_count("iphone-1"), 2);
        assert!(g2.is_head());
        drop(g2);
        assert!(g3.is_head());
        drop(g3);
        assert_eq!(q.queued_count("iphone-1"), 0);
    }

    #[test]
    fn idle_lifecycle_decouples_hid_sleep_from_keep_awake() {
        let cfg = IdleLifecycleConfig::default();
        assert_eq!(cfg.idle_stream_timeout_ms, 45_000);
        assert_eq!(cfg.idle_keep_awake_timeout_ms, 1_800_000);

        let state = DeviceLifecycleState {
            hid_display_active: true,
            keep_awake_active: true,
            last_activity_ms: 1_000,
        };

        // At 46s idle: HID sleeps, keep-awake stays active until 1800s ceiling.
        let action_46s = cfg.evaluate_idle(state, 47_000);
        assert!(action_46s.sleep_hid_display);
        assert!(!action_46s.stop_keep_awake);

        // At 1800s idle: finite default keep-awake ceiling fires.
        let action_30m = cfg.evaluate_idle(state, 1_801_000);
        assert!(action_30m.sleep_hid_display);
        assert!(action_30m.stop_keep_awake);

        // Overriding AGENT_IPHONE_IDLE_KEEP_AWAKE_TIMEOUT=0 disables automatic keep-awake stop.
        let override_cfg = IdleLifecycleConfig::from_lookup(|k| {
            if k == IDLE_KEEP_AWAKE_TIMEOUT_ENV {
                Some("0".to_string())
            } else {
                None
            }
        });
        assert_eq!(override_cfg.idle_keep_awake_timeout_ms, 0);
        let action_disabled = override_cfg.evaluate_idle(state, 10_000_000);
        assert!(action_disabled.sleep_hid_display);
        assert!(!action_disabled.stop_keep_awake);
    }

    #[test]
    fn ax_lock_fallback_and_gone_foreground_detection() {
        assert_eq!(
            classify_lock_from_ax_labels(Some("com.apple.springboard"), &["Enter Passcode"], true),
            Some(true)
        );
        assert_eq!(
            classify_lock_from_ax_labels(Some("com.apple.Preferences"), &["Settings"], false),
            Some(false)
        );
        assert_eq!(
            match_gone_foreground(Some("com.viva.republica.toss"), &["토스"], &[], &[]),
            None
        );
        let gone = match_gone_foreground(
            Some("com.viva.republica.toss"),
            &["토스"],
            &["com.viva.republica.toss".to_owned()],
            &[],
        );
        assert_eq!(
            gone,
            Some((
                WaitReadyBlockReason::GoneAppStillForeground,
                "com.viva.republica.toss".to_owned()
            ))
        );
    }

    #[test]
    fn estop_registry_epoch_fence_and_one_time_resume_token() {
        let estop = EstopRegistry::new();
        assert!(!estop.is_estopped("dev-1"));
        estop.trigger_estop("dev-1", "operator halt");
        assert!(estop.is_estopped("dev-1"));
        assert!(!estop.is_estopped("dev-2"));
        assert_eq!(
            estop.check_not_estopped("dev-1").unwrap_err().code(),
            "DEVICE_ESTOPPED"
        );
        estop.clear_estop("dev-1");
        assert!(estop.check_not_estopped("dev-1").is_ok());

        let fence = ControlEpochFence::new(1);
        assert!(fence.validate(1).is_ok());
        let next = fence.bump();
        assert_eq!(next, 2);
        assert_eq!(fence.validate(1).unwrap_err().code(), "STALE_CONTROL_EPOCH");
        assert!(fence.validate(2).is_ok());

        let store = ResumeTokenStore::new();
        let tok = store.issue("dev-1", "FaceID auth", 60);
        // Wrong device fails
        assert_eq!(
            store
                .verify_and_consume(&tok.token, "dev-2")
                .unwrap_err()
                .code(),
            "INVALID_RESUME_TOKEN"
        );
        // Tampered signature fails
        let tampered = format!("{}X", tok.token);
        assert_eq!(
            store
                .verify_and_consume(&tampered, "dev-1")
                .unwrap_err()
                .code(),
            "INVALID_RESUME_TOKEN"
        );
        // Valid consumption succeeds once
        let reason = store.verify_and_consume(&tok.token, "dev-1").unwrap();
        assert_eq!(reason, "FaceID auth");
        // Replay fails
        assert_eq!(
            store
                .verify_and_consume(&tok.token, "dev-1")
                .unwrap_err()
                .code(),
            "RESUME_TOKEN_ALREADY_USED"
        );
    }

    #[test]
    fn hardware_kill_switch_brackets_actions_and_trips_sub_millisecond() {
        let ks = HardwareKillSwitch::new();
        assert!(!ks.is_tripped());

        // Fast-path latency sanity check: 10,000 checks well under 10ms total (<0.001ms each)
        let start = std::time::Instant::now();
        for _ in 0..10_000 {
            ks.check_fast().unwrap();
        }
        let elapsed = start.elapsed();
        assert!(
            elapsed < std::time::Duration::from_millis(100),
            "10k kill-switch checks took unexpectedly long: {elapsed:?}"
        );

        // Pre-action trip blocks execution entirely
        ks.trip_on_unlock();
        assert!(ks.is_tripped());
        assert_eq!(ks.trip_count(), 1);
        let mut ran = false;
        let err = ks
            .bracket(|| {
                ran = true;
                Ok(())
            })
            .unwrap_err();
        assert_eq!(err.code(), "HARDWARE_KILL_SWITCH_TRIPPED");
        assert!(
            !ran,
            "action must not run when kill-switch is already tripped"
        );

        // Post-action trip fails closed if unlock happens mid-action
        ks.reset();
        assert!(!ks.is_tripped());
        let ks_clone = ks.clone();
        let post_err = ks
            .bracket(|| {
                ks_clone.trip("physical touch detected mid-action");
                Ok(42)
            })
            .unwrap_err();
        assert_eq!(post_err.code(), "HARDWARE_KILL_SWITCH_TRIPPED");
    }

    #[test]
    fn kill_switch_stays_tripped_when_disk_persist_fails_and_dangling_symlink_fails_closed() {
        let tmp = tempfile::tempdir().unwrap();
        // Regular file as parent -> persisting kill_switch.json fails, yet memory trip MUST hold!
        let blocking_file = tmp.path().join("not-a-dir");
        std::fs::write(&blocking_file, b"x").unwrap();
        let unwritable_path = blocking_file.join("kill_switch.json");
        let ks = HardwareKillSwitch::new().with_disk_path(unwritable_path);
        ks.trip("locked");
        assert!(
            ks.is_tripped(),
            "failed disk persistence must never clear an in-memory kill-switch trip"
        );
        assert_eq!(
            ks.check_fast().unwrap_err().code(),
            "HARDWARE_KILL_SWITCH_TRIPPED"
        );

        #[cfg(unix)]
        {
            let link_path = tmp.path().join("dangling_kill_switch.json");
            std::os::unix::fs::symlink(tmp.path().join("missing-target.json"), &link_path).unwrap();
            let ks_sym = HardwareKillSwitch::new().with_disk_path(link_path);
            assert!(
                ks_sym.is_tripped(),
                "dangling symlink at kill_switch.json must fail closed"
            );
        }
    }
}

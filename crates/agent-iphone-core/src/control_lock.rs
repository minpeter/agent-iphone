//! Cooperative multi-session control lock with cross-platform file locking (`fs2`).
//!
//! 1:1 port of `src/agent_iphone/control_lock.py`:
//! - Atomic lease JSON stored under `<runtime_dir>/device-control/lease.json`
//! - `acquire` / `renew` / `release` / `status`
//! - SHA-256 hashed private `session_key` (never exposed in status output)
//! - Clean separation between control lock release (restores software keyboard/Camera)
//!   and screen keep-awake (`end_keep_awake: bool`, defaults to `false`).

use std::collections::{HashMap, VecDeque};
use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use fs2::FileExt;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::sync::Notify;

use crate::error::{CoreError, CoreResult};
use crate::lifecycle::now_epoch_ms;

pub const SESSION_ENV: &str = "AGENT_IPHONE_SESSION";
pub const RUNTIME_DIR_ENV: &str = "AGENT_IPHONE_RUNTIME_DIR";
pub const DEFAULT_TTL: u64 = 300;
pub const MAX_TTL: u64 = 3600;
pub const DEFAULT_WAIT_TIMEOUT: f64 = 300.0;
pub const MAX_WAIT_TIMEOUT: f64 = 3600.0;
pub const DEFAULT_WAIT_INTERVAL: f64 = 0.5;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct StoredLease {
    owner_key: String,
    owner: String,
    reason: String,
    expires_at: f64,
    #[serde(default)]
    control_epoch: u64,
    /// Configured lease TTL in seconds (used alongside monotonic `Instant` anchor so NTP
    /// wall-clock jumps cannot prematurely expire or extend an active in-process lease).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    ttl_secs: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct StoredEpoch {
    epoch: u64,
}

#[derive(Debug, Clone, Copy)]
struct MonotonicLeaseDeadline {
    control_epoch: u64,
    expires_at_wall: f64,
    deadline: Instant,
}

#[derive(Debug, Default)]
struct MonotonicLockCache {
    leases: HashMap<PathBuf, MonotonicLeaseDeadline>,
    /// Per-directory monotonic epoch floor preserved across replug/restart or temp disk
    /// resets so a stale command epoch can never be accepted after an in-process bump.
    epoch_floors: HashMap<PathBuf, u64>,
}

fn monotonic_cache() -> &'static Mutex<MonotonicLockCache> {
    static CACHE: OnceLock<Mutex<MonotonicLockCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(MonotonicLockCache::default()))
}

fn canonical_lock_key(dir: &Path) -> PathBuf {
    std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf())
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LockEstopState {
    pub active: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub triggered_at_ms: Option<u64>,
    pub control_epoch: u64,
}

/// Public control-lock status returned to callers (omits private `owner_key`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PublicLease {
    pub owner: String,
    pub reason: String,
    pub expires_at: f64,
    pub mine: bool,
}

/// Response from `control_lock` status/acquire/release operations.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ControlLockResponse {
    pub ok: bool,
    pub control_lock: Option<PublicLease>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub keep_awake_active: Option<bool>,
}

/// Options for event-driven `ControlLock::wait`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WaitLockOptions {
    pub session_key: Option<String>,
    pub owner: Option<String>,
    pub reason: Option<String>,
    pub ttl: Option<u64>,
    #[serde(default)]
    pub auto_acquire: bool,
    pub timeout: Option<f64>,
    pub interval: Option<f64>,
}

/// Response from `ControlLock::wait`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ControlLockWaitResponse {
    pub ok: bool,
    pub waited_s: f64,
    pub timed_out: bool,
    pub acquired: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub already_mine: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub release_reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub previous_lock: Option<PublicLease>,
    pub control_lock: Option<PublicLease>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub keep_awake_active: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}

struct LockWaiter {
    notify: Notify,
    active: AtomicBool,
}

impl LockWaiter {
    fn new() -> Self {
        Self {
            notify: Notify::new(),
            active: AtomicBool::new(true),
        }
    }

    fn wake(&self) {
        if self.active.load(Ordering::Acquire) {
            self.notify.notify_one();
        }
    }
}

struct LockCoordinator {
    waiters: Mutex<HashMap<PathBuf, VecDeque<Arc<LockWaiter>>>>,
}

impl LockCoordinator {
    fn global() -> &'static Self {
        static INST: OnceLock<LockCoordinator> = OnceLock::new();
        INST.get_or_init(|| Self {
            waiters: Mutex::new(HashMap::new()),
        })
    }

    fn norm(dir: &Path) -> PathBuf {
        std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf())
    }

    fn register(&self, dir: &Path, waiter: Arc<LockWaiter>) {
        let key = Self::norm(dir);
        let mut map = self.waiters.lock().unwrap();
        map.entry(key).or_default().push_back(waiter);
    }

    fn unregister(&self, dir: &Path, waiter: &Arc<LockWaiter>) {
        waiter.active.store(false, Ordering::Release);
        let key = Self::norm(dir);
        let mut map = self.waiters.lock().unwrap();
        if let Some(q) = map.get_mut(&key) {
            q.retain(|w| !Arc::ptr_eq(w, waiter) && w.active.load(Ordering::Acquire));
            if q.is_empty() {
                map.remove(&key);
            }
        }
    }

    fn is_head(&self, dir: &Path, waiter: &Arc<LockWaiter>) -> bool {
        let key = Self::norm(dir);
        let mut map = self.waiters.lock().unwrap();
        let Some(q) = map.get_mut(&key) else {
            return true;
        };
        while let Some(front) = q.front() {
            if !front.active.load(Ordering::Acquire) {
                q.pop_front();
            } else {
                break;
            }
        }
        match q.front() {
            Some(front) => Arc::ptr_eq(front, waiter),
            None => {
                map.remove(&key);
                true
            }
        }
    }

    fn notify_next(&self, dir: &Path) {
        let key = Self::norm(dir);
        let target = {
            let mut map = self.waiters.lock().unwrap();
            let Some(q) = map.get_mut(&key) else {
                return;
            };
            while let Some(front) = q.front() {
                if !front.active.load(Ordering::Acquire) {
                    q.pop_front();
                } else {
                    break;
                }
            }
            let target = q.front().cloned();
            if target.is_none() {
                map.remove(&key);
            }
            target
        };
        if let Some(w) = target {
            w.wake();
        }
    }

    fn has_waiters(&self, dir: &Path) -> bool {
        let key = Self::norm(dir);
        let mut map = self.waiters.lock().unwrap();
        let Some(q) = map.get_mut(&key) else {
            return false;
        };
        while let Some(front) = q.front() {
            if !front.active.load(Ordering::Acquire) {
                q.pop_front();
            } else {
                break;
            }
        }
        if q.is_empty() {
            map.remove(&key);
            false
        } else {
            true
        }
    }
}

struct WaiterGuard {
    dir: PathBuf,
    waiter: Arc<LockWaiter>,
    acquired: bool,
}

impl Drop for WaiterGuard {
    fn drop(&mut self) {
        LockCoordinator::global().unregister(&self.dir, &self.waiter);
        if !self.acquired {
            LockCoordinator::global().notify_next(&self.dir);
        }
    }
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

/// Resolve the private runtime directory (`AGENT_IPHONE_RUNTIME_DIR` or `~/.cache/agent-iphone`).
pub fn resolve_runtime_dir() -> PathBuf {
    if let Ok(custom) = std::env::var(RUNTIME_DIR_ENV) {
        if !custom.trim().is_empty() {
            return PathBuf::from(custom);
        }
    }
    dirs::cache_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join("agent-iphone")
}

fn now_epoch_f64() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn hash_session_key(session_key: &str) -> String {
    let mut h = Sha256::new();
    h.update(session_key.as_bytes());
    format!("{:x}", h.finalize())
}

/// Cooperative exclusive device control lock backed by an atomic JSON lease + `fs2` gate file.
#[derive(Debug, Clone)]
pub struct ControlLock {
    directory: PathBuf,
    state_path: PathBuf,
    gate_path: PathBuf,
    epoch_path: PathBuf,
    estop_path: PathBuf,
}

impl ControlLock {
    pub fn new(mock: bool) -> Self {
        Self::for_runtime_dir(mock, &resolve_runtime_dir())
    }

    /// Construct a [`ControlLock`] rooted under `<runtime_dir>/device-control` (or `mock-control`
    /// when `mock` is `true`).
    pub fn for_runtime_dir(mock: bool, runtime_dir: &Path) -> Self {
        let dir = runtime_dir.join(if mock {
            "mock-control"
        } else {
            "device-control"
        });
        Self::in_dir(dir)
    }

    pub fn in_dir(directory: PathBuf) -> Self {
        let state_path = directory.join("lease.json");
        let gate_path = directory.join("gate");
        let epoch_path = directory.join("epoch.json");
        let estop_path = directory.join("estop.json");
        Self {
            directory,
            state_path,
            gate_path,
            epoch_path,
            estop_path,
        }
    }

    /// Filesystem path to this lock's `estop.json` marker file (read-only accessor; never creates directories).
    pub fn estop_path(&self) -> &Path {
        &self.estop_path
    }

    fn write_atomic_0600(&self, target: &Path, payload: &[u8]) -> CoreResult<()> {
        use std::io::Write;
        self.ensure_dir()?;
        let fname = target
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("state");
        let staged = self.directory.join(format!(
            ".{fname}.tmp.{}.{}",
            std::process::id(),
            uuid::Uuid::new_v4().simple()
        ));
        let write_res = (|| -> std::io::Result<()> {
            let mut opts = OpenOptions::new();
            opts.create_new(true).write(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                opts.mode(0o600);
            }
            let mut f = opts.open(&staged)?;
            f.write_all(payload)?;
            f.sync_all()?;
            Ok(())
        })();
        if let Err(e) = write_res {
            let _ = std::fs::remove_file(&staged);
            return Err(CoreError::Io(e));
        }
        #[cfg(windows)]
        {
            if target.exists() {
                let _ = std::fs::remove_file(target);
            }
        }
        if let Err(e) = std::fs::rename(&staged, target) {
            let _ = std::fs::remove_file(&staged);
            return Err(CoreError::Io(e));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(target, std::fs::Permissions::from_mode(0o600));
        }
        Ok(())
    }

    fn normalize_caller_hash(session_key: Option<&str>) -> Option<String> {
        session_key
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(hash_session_key)
    }

    /// Current monotonic `control_epoch` for fencing stale commands.
    ///
    /// Fails closed with `CONTROL_EPOCH_CORRUPT` if `epoch.json` exists on disk but is corrupted.
    /// Enforces a replug-safe in-process monotonic epoch floor so a lost/reset `epoch.json`
    /// never regresses below an already-issued epoch.
    pub fn control_epoch(&self) -> CoreResult<u64> {
        let on_disk = match std::fs::read_to_string(&self.epoch_path) {
            Ok(txt) => serde_json::from_str::<StoredEpoch>(&txt)
                .map(|s| s.epoch)
                .map_err(|e| {
                    CoreError::coded(
                        "CONTROL_EPOCH_CORRUPT",
                        format!("Corrupted control epoch store on disk (failing closed): {e}"),
                    )
                })?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => 0,
            Err(e) => return Err(CoreError::Io(e)),
        };
        let key = canonical_lock_key(&self.directory);
        let mut cache = monotonic_cache().lock().unwrap();
        let floor = cache.epoch_floors.entry(key).or_insert(0);
        if on_disk > *floor {
            *floor = on_disk;
        }
        Ok(*floor)
    }

    /// Record a replug-safe minimum epoch floor for this lock directory (e.g. after USB replug
    /// or daemon reconnect) so future acquires/releases strictly advance past prior epochs.
    pub fn raise_epoch_floor(&self, min_epoch: u64) -> CoreResult<u64> {
        let gate = self.open_gate()?;
        gate.lock_exclusive()?;
        let res = (|| {
            let current = self.control_epoch()?;
            let effective = current.max(min_epoch);
            if effective > current || !self.epoch_path.exists() {
                let payload = serde_json::to_vec(&StoredEpoch { epoch: effective })?;
                self.write_atomic_0600(&self.epoch_path, &payload)?;
            }
            let key = canonical_lock_key(&self.directory);
            let mut cache = monotonic_cache().lock().unwrap();
            let floor = cache.epoch_floors.entry(key).or_insert(0);
            *floor = (*floor).max(effective);
            Ok(*floor)
        })();
        let _ = FileExt::unlock(&gate);
        res
    }

    fn bump_epoch_unlocked(&self) -> CoreResult<u64> {
        self.ensure_dir()?;
        let next = self.control_epoch()?.saturating_add(1);
        let payload = serde_json::to_vec(&StoredEpoch { epoch: next })?;
        self.write_atomic_0600(&self.epoch_path, &payload)?;
        let key = canonical_lock_key(&self.directory);
        let mut cache = monotonic_cache().lock().unwrap();
        let floor = cache.epoch_floors.entry(key).or_insert(0);
        *floor = (*floor).max(next);
        Ok(next)
    }

    fn record_monotonic_deadline(&self, lease: &StoredLease, ttl_secs: u64) {
        let key = canonical_lock_key(&self.directory);
        let deadline = Instant::now() + Duration::from_secs(ttl_secs);
        let mut cache = monotonic_cache().lock().unwrap();
        cache.leases.insert(
            key,
            MonotonicLeaseDeadline {
                control_epoch: lease.control_epoch,
                expires_at_wall: lease.expires_at,
                deadline,
            },
        );
    }

    fn clear_monotonic_deadline(&self) {
        let key = canonical_lock_key(&self.directory);
        let mut cache = monotonic_cache().lock().unwrap();
        cache.leases.remove(&key);
    }

    /// Remaining duration until `lease` expires, anchored to a monotonic [`Instant`] whenever
    /// available so wall-clock NTP jumps cannot prematurely expire or extend an active lease.
    ///
    /// For cross-process leases loaded from disk without a prior in-process anchor, derives the
    /// initial remaining TTL once (clamped to `[0, ttl_secs]` when `ttl_secs` is present) and
    /// caches its monotonic [`Instant`] deadline for all subsequent checks of the same lease.
    fn lease_remaining_monotonic(&self, lease: &StoredLease) -> Duration {
        let now_mono = Instant::now();
        let key = canonical_lock_key(&self.directory);
        let mut cache = monotonic_cache().lock().unwrap();
        if let Some(entry) = cache.leases.get(&key)
            && entry.control_epoch == lease.control_epoch
            && (entry.expires_at_wall - lease.expires_at).abs() < 1e-3
        {
            return entry.deadline.saturating_duration_since(now_mono);
        }
        let mut rem_secs = (lease.expires_at - now_epoch_f64()).max(0.0);
        if let Some(ttl) = lease.ttl_secs {
            rem_secs = rem_secs.min(ttl as f64);
        }
        let rem = Duration::from_secs_f64(rem_secs);
        cache.leases.insert(
            key,
            MonotonicLeaseDeadline {
                control_epoch: lease.control_epoch,
                expires_at_wall: lease.expires_at,
                deadline: now_mono + rem,
            },
        );
        rem
    }

    fn is_lease_expired(&self, lease: &StoredLease) -> bool {
        self.lease_remaining_monotonic(lease).is_zero()
    }

    fn public_lease_remaining_monotonic(&self, lease: &PublicLease) -> Duration {
        let now_mono = Instant::now();
        let key = canonical_lock_key(&self.directory);
        let cache = monotonic_cache().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = cache.leases.get(&key)
            && (entry.expires_at_wall - lease.expires_at).abs() < 1e-6
        {
            return entry.deadline.saturating_duration_since(now_mono);
        }
        Duration::from_secs_f64((lease.expires_at - now_epoch_f64()).max(0.0))
    }

    /// Reject stale commands whose `command_epoch` is behind the current `control_epoch`.
    pub fn check_epoch(&self, command_epoch: u64) -> CoreResult<()> {
        let current = self.control_epoch()?;
        if command_epoch < current {
            return Err(CoreError::with_details(
                "STALE_CONTROL_EPOCH",
                format!(
                    "Stale command rejected: command_epoch={command_epoch} < current_epoch={current}"
                ),
                Some("Refresh control status or re-acquire the control lock to obtain the latest epoch.".into()),
                serde_json::json!({
                    "command_epoch": command_epoch,
                    "current_epoch": current,
                }),
            ));
        }
        Ok(())
    }

    /// Trigger per-device emergency stop (`estop`) and bump `control_epoch`.
    pub fn trigger_estop(&self, reason: impl Into<String>) -> CoreResult<LockEstopState> {
        let gate = self.open_gate()?;
        gate.lock_exclusive()?;
        let res = (|| {
            let epoch = self.bump_epoch_unlocked()?;
            let st = LockEstopState {
                active: true,
                reason: Some(reason.into()),
                triggered_at_ms: Some(now_epoch_ms()),
                control_epoch: epoch,
            };
            let payload = serde_json::to_vec(&st)?;
            self.write_atomic_0600(&self.estop_path, &payload)?;
            Ok(st)
        })();
        let _ = FileExt::unlock(&gate);
        res
    }

    /// Clear emergency stop (`estop`).
    pub fn clear_estop(&self) -> CoreResult<LockEstopState> {
        let gate = self.open_gate()?;
        gate.lock_exclusive()?;
        let res = (|| {
            let _ = std::fs::remove_file(&self.estop_path);
            let epoch = self.control_epoch()?;
            Ok(LockEstopState {
                active: false,
                reason: None,
                triggered_at_ms: None,
                control_epoch: epoch,
            })
        })();
        let _ = FileExt::unlock(&gate);
        res
    }

    /// Read current per-device emergency stop state.
    ///
    /// Fails **closed** (`active: true`) if `estop.json` exists on disk but is corrupted or
    /// unparseable so overwriting/truncating `estop.json` can never silently clear an E-stop.
    pub fn estop_status(&self) -> CoreResult<LockEstopState> {
        let epoch = self.control_epoch()?;
        match std::fs::read_to_string(&self.estop_path) {
            Ok(txt) => Ok(
                serde_json::from_str::<LockEstopState>(&txt).unwrap_or_else(|_| LockEstopState {
                    active: true,
                    reason: Some("corrupted estop.json on disk (fail-closed)".to_string()),
                    triggered_at_ms: None,
                    control_epoch: epoch,
                }),
            ),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(LockEstopState {
                active: false,
                reason: None,
                triggered_at_ms: None,
                control_epoch: epoch,
            }),
            Err(e) => Err(CoreError::Io(e)),
        }
    }

    pub fn is_estopped(&self) -> bool {
        self.estop_status().map_or(true, |s| s.active)
    }

    fn ensure_dir(&self) -> CoreResult<()> {
        std::fs::create_dir_all(&self.directory)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ =
                std::fs::set_permissions(&self.directory, std::fs::Permissions::from_mode(0o700));
        }
        Ok(())
    }

    fn open_gate(&self) -> CoreResult<File> {
        self.ensure_dir()?;
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&self.gate_path)?;
        Ok(file)
    }

    fn read_lease(&self) -> CoreResult<Option<StoredLease>> {
        match std::fs::read_to_string(&self.state_path) {
            Ok(txt) => serde_json::from_str::<StoredLease>(&txt)
                .map(Some)
                .map_err(|e| {
                    CoreError::coded(
                        "CONTROL_LOCK_CORRUPT",
                        format!("Corrupted control lease store on disk (failing closed): {e}"),
                    )
                }),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(CoreError::Io(e)),
        }
    }

    fn to_public(lease: Option<&StoredLease>, caller_key: Option<&str>) -> Option<PublicLease> {
        let l = lease?;
        Some(PublicLease {
            owner: l.owner.clone(),
            reason: l.reason.clone(),
            expires_at: l.expires_at,
            mine: caller_key.is_some_and(|k| k == l.owner_key),
        })
    }

    fn deny(lease: &StoredLease, caller_key: Option<&str>) -> CoreError {
        let remaining_s = ((lease.expires_at - now_epoch_f64()).max(0.0) * 10.0).round() / 10.0;
        let hint = format!(
            "Wait for {} to finish (~{:.0}s remaining) or run `agent-iphone lock wait --auto-acquire`.",
            lease.owner,
            remaining_s.ceil()
        );
        CoreError::with_details(
            "CONTROL_LOCKED",
            format!(
                "Control is held by {} (~{:.0}s remaining): {}",
                lease.owner,
                remaining_s.ceil(),
                lease.reason
            ),
            Some(hint),
            serde_json::json!({
                "control_lock": Self::to_public(Some(lease), caller_key),
                "remaining_s": remaining_s,
            }),
        )
    }

    pub fn status(&self, session_key: Option<&str>) -> CoreResult<Option<PublicLease>> {
        let caller_hash = Self::normalize_caller_hash(session_key);
        let mut lease = self.read_lease()?;
        let mut cleared = false;
        if lease.as_ref().is_some_and(|l| self.is_lease_expired(l)) {
            if let Ok(gate) = self.open_gate() {
                if gate.try_lock_exclusive().is_ok() {
                    // Re-read lease under exclusive lock to prevent TOCTOU deletion of a freshly acquired lease.
                    let rechecked = self.read_lease();
                    match rechecked {
                        Ok(Some(fresh)) if !self.is_lease_expired(&fresh) => {
                            lease = Some(fresh);
                        }
                        Ok(Some(_)) => {
                            let _ = std::fs::remove_file(&self.state_path);
                            self.clear_monotonic_deadline();
                            lease = None;
                            cleared = true;
                        }
                        Ok(None) => {
                            self.clear_monotonic_deadline();
                            lease = None;
                        }
                        Err(e) => {
                            let _ = FileExt::unlock(&gate);
                            return Err(e);
                        }
                    }
                    let _ = FileExt::unlock(&gate);
                }
            }
        }
        if cleared {
            LockCoordinator::global().notify_next(&self.directory);
        }
        Ok(Self::to_public(lease.as_ref(), caller_hash.as_deref()))
    }

    /// Return a redacted snapshot of the currently active (unexpired) control lock for trajectory
    /// session binding (never exposes raw `session_key`; uses 16-char SHA-256 prefix of `owner_key`).
    pub fn active_lease_snapshot(
        &self,
    ) -> CoreResult<Option<crate::trajectory::TrajectoryLockSnapshot>> {
        let Some(lease) = self.read_lease()? else {
            return Ok(None);
        };
        if self.is_lease_expired(&lease) {
            return Ok(None);
        }
        let owner_hash: String = lease.owner_key.chars().take(16).collect();
        let expires_at_ms = if lease.expires_at.is_finite() && lease.expires_at > 0.0 {
            (lease.expires_at * 1000.0).round() as u64
        } else {
            0
        };
        Ok(Some(crate::trajectory::TrajectoryLockSnapshot {
            owner: lease.owner,
            owner_hash,
            reason: lease.reason,
            control_epoch: lease.control_epoch,
            expires_at_ms,
        }))
    }

    pub(crate) fn validate_acquire_params(
        session_key: Option<&str>,
        owner: Option<&str>,
        reason: Option<&str>,
        ttl: Option<u64>,
    ) -> CoreResult<(String, String, String, u64)> {
        let raw_key = session_key
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                CoreError::coded(
                    "SESSION_REQUIRED",
                    format!(
                        "Provide session_key or set {SESSION_ENV} to a private per-session key."
                    ),
                )
            })?;
        if raw_key.len() > 512 {
            return Err(CoreError::coded(
                "INVALID_PARAMS",
                "Session key must contain 1-512 characters.",
            ));
        }
        let caller_hash = hash_session_key(raw_key);
        let reason_str = reason
            .map(str::trim)
            .filter(|s| !s.is_empty() && s.len() <= 512)
            .ok_or_else(|| {
                CoreError::coded(
                    "INVALID_PARAMS",
                    "Provide a lock reason of 1-512 characters.",
                )
            })?;
        let ttl_val = ttl.unwrap_or(DEFAULT_TTL);
        if !(1..=MAX_TTL).contains(&ttl_val) {
            return Err(CoreError::coded(
                "INVALID_PARAMS",
                format!("Lock TTL must be 1-{MAX_TTL} seconds."),
            ));
        }
        let owner_str = owner
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .unwrap_or_else(|| format!("session-{}", &caller_hash[..10]));
        if owner_str.len() > 128 {
            return Err(CoreError::coded(
                "INVALID_PARAMS",
                "Owner label must be at most 128 characters.",
            ));
        }
        Ok((caller_hash, owner_str, reason_str.to_string(), ttl_val))
    }

    /// Acquire, renew, release, or inspect the exclusive control lease.
    pub fn change(
        &self,
        operation: &str,
        session_key: Option<&str>,
        owner: Option<&str>,
        reason: Option<&str>,
        ttl: Option<u64>,
    ) -> CoreResult<ControlLockResponse> {
        let op = operation.trim().to_ascii_lowercase();
        if op == "status" || op.is_empty() {
            return Ok(ControlLockResponse {
                ok: true,
                control_lock: self.status(session_key)?,
                keep_awake_active: None,
            });
        }
        if op != "acquire" && op != "release" {
            return Err(CoreError::coded(
                "INVALID_PARAMS",
                "Expected acquire, release, wait or status.",
            ));
        }
        let (caller_hash, acquire_meta) = if op == "acquire" {
            let (hash, owner_str, reason_str, ttl_val) =
                Self::validate_acquire_params(session_key, owner, reason, ttl)?;
            (hash, Some((owner_str, reason_str, ttl_val)))
        } else {
            let raw_key = session_key
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    CoreError::coded(
                        "SESSION_REQUIRED",
                        format!(
                            "Provide session_key or set {SESSION_ENV} to a private per-session key."
                        ),
                    )
                })?;
            if raw_key.len() > 512 {
                return Err(CoreError::coded(
                    "INVALID_PARAMS",
                    "Session key must contain 1-512 characters.",
                ));
            }
            (hash_session_key(raw_key), None)
        };

        let gate = self.open_gate()?;
        gate.try_lock_exclusive().map_err(|_| {
            CoreError::coded(
                "CONTROL_BUSY",
                "A device operation is in progress. Retry when it finishes.",
            )
        })?;

        let mut released_or_expired = false;
        let result = (|| {
            let mut lease = self.read_lease()?;
            if lease.as_ref().is_some_and(|l| self.is_lease_expired(l)) {
                let _ = std::fs::remove_file(&self.state_path);
                self.clear_monotonic_deadline();
                lease = None;
                released_or_expired = true;
            }
            if let Some(ref existing) = lease {
                if existing.owner_key != caller_hash {
                    return Err(Self::deny(existing, Some(&caller_hash)));
                }
            }
            if op == "release" {
                let _ = std::fs::remove_file(&self.state_path);
                self.clear_monotonic_deadline();
                let _ = self.bump_epoch_unlocked();
                released_or_expired = true;
                return Ok(ControlLockResponse {
                    ok: true,
                    control_lock: None,
                    keep_awake_active: None,
                });
            }

            let (owner_str, reason_str, ttl_val) = acquire_meta.unwrap();
            let epoch = self.bump_epoch_unlocked()?;
            let new_lease = StoredLease {
                owner_key: caller_hash.clone(),
                owner: owner_str,
                reason: reason_str,
                expires_at: now_epoch_f64() + ttl_val as f64,
                control_epoch: epoch,
                ttl_secs: Some(ttl_val),
            };
            let payload = serde_json::to_vec(&new_lease)?;
            self.write_atomic_0600(&self.state_path, &payload)?;
            self.record_monotonic_deadline(&new_lease, ttl_val);
            Ok(ControlLockResponse {
                ok: true,
                control_lock: Self::to_public(Some(&new_lease), Some(&caller_hash)),
                keep_awake_active: Some(true),
            })
        })();

        let _ = FileExt::unlock(&gate);
        if released_or_expired && op == "release" && result.is_ok() {
            LockCoordinator::global().notify_next(&self.directory);
        }
        result
    }

    /// Force-release any held control lease on behalf of a verified local human operator
    /// (without requiring the original session's private `session_key`).
    pub fn force_release(&self) -> CoreResult<ControlLockResponse> {
        let gate = self.open_gate()?;
        gate.try_lock_exclusive().map_err(|_| {
            CoreError::coded(
                "CONTROL_BUSY",
                "A device operation is in progress. Retry when it finishes.",
            )
        })?;
        let had_lease = self.state_path.exists();
        let _ = std::fs::remove_file(&self.state_path);
        self.clear_monotonic_deadline();
        let bump_res = self.bump_epoch_unlocked();
        let _ = FileExt::unlock(&gate);
        let _ = bump_res?;
        if had_lease {
            LockCoordinator::global().notify_next(&self.directory);
        }
        Ok(ControlLockResponse {
            ok: true,
            control_lock: None,
            keep_awake_active: None,
        })
    }

    /// Event-driven FIFO wait until the control lock is free (or already mine), with optional atomic acquire.
    pub async fn wait(&self, opts: &WaitLockOptions) -> CoreResult<ControlLockWaitResponse> {
        let timeout_s = opts.timeout.unwrap_or(DEFAULT_WAIT_TIMEOUT);
        if !timeout_s.is_finite() || timeout_s <= 0.0 || timeout_s > MAX_WAIT_TIMEOUT {
            return Err(CoreError::coded(
                "INVALID_PARAMS",
                format!("timeout must be in (0, {MAX_WAIT_TIMEOUT}], got {timeout_s}"),
            ));
        }
        let interval_s = opts.interval.unwrap_or(DEFAULT_WAIT_INTERVAL);
        if !interval_s.is_finite() || !(0.05..=60.0).contains(&interval_s) {
            return Err(CoreError::coded(
                "INVALID_PARAMS",
                format!("interval must be in [0.05, 60.0], got {interval_s}"),
            ));
        }
        if opts.auto_acquire {
            Self::validate_acquire_params(
                opts.session_key.as_deref(),
                opts.owner.as_deref(),
                opts.reason.as_deref(),
                opts.ttl,
            )?;
        }
        self.ensure_dir()?;

        let waiter = Arc::new(LockWaiter::new());
        LockCoordinator::global().register(&self.directory, Arc::clone(&waiter));
        let mut guard = WaiterGuard {
            dir: self.directory.clone(),
            waiter: Arc::clone(&waiter),
            acquired: false,
        };

        let start = Instant::now();
        let mut saw_other_lock = false;
        let mut was_expired = false;
        let mut previous_lock: Option<PublicLease> = None;
        let mut previous_deadline: Option<Instant> = None;

        loop {
            let mut lease = self.status(opts.session_key.as_deref())?;
            let elapsed = start.elapsed().as_secs_f64();

            if let Some(ref existing) = lease {
                if existing.mine {
                    if opts.auto_acquire {
                        let res = self.change(
                            "acquire",
                            opts.session_key.as_deref(),
                            opts.owner.as_deref(),
                            opts.reason.as_deref(),
                            opts.ttl,
                        )?;
                        guard.acquired = true;
                        return Ok(ControlLockWaitResponse {
                            ok: true,
                            waited_s: round3(elapsed),
                            timed_out: false,
                            acquired: true,
                            already_mine: Some(true),
                            release_reason: Some("renewed".into()),
                            previous_lock,
                            control_lock: res.control_lock,
                            keep_awake_active: res.keep_awake_active,
                            error: None,
                            message: None,
                        });
                    }
                    return Ok(ControlLockWaitResponse {
                        ok: true,
                        waited_s: round3(elapsed),
                        timed_out: false,
                        acquired: false,
                        already_mine: Some(true),
                        release_reason: Some("already_mine".into()),
                        previous_lock,
                        control_lock: Some(existing.clone()),
                        keep_awake_active: None,
                        error: None,
                        message: None,
                    });
                }
            }

            if lease.is_none() {
                if !LockCoordinator::global().is_head(&self.directory, &waiter) {
                    LockCoordinator::global().notify_next(&self.directory);
                    let remaining = timeout_s - elapsed;
                    if remaining <= 0.0 {
                        return Ok(ControlLockWaitResponse {
                            ok: false,
                            waited_s: round3(elapsed),
                            timed_out: true,
                            acquired: false,
                            already_mine: None,
                            release_reason: None,
                            previous_lock,
                            control_lock: self.status(opts.session_key.as_deref())?,
                            keep_awake_active: None,
                            error: Some("LOCK_WAIT_TIMEOUT".into()),
                            message: Some(format!(
                                "Timed out after {timeout_s:.1}s waiting in FIFO queue for control lock."
                            )),
                        });
                    }
                    let sleep_s = interval_s.min(remaining).max(0.005);
                    let _ = tokio::time::timeout(
                        Duration::from_secs_f64(sleep_s),
                        waiter.notify.notified(),
                    )
                    .await;
                    continue;
                }

                let expired_now = was_expired
                    || previous_deadline.is_some_and(|deadline| Instant::now() >= deadline);
                let release_reason = if !saw_other_lock {
                    "already_free"
                } else if expired_now {
                    "expired"
                } else {
                    "released"
                };

                if opts.auto_acquire {
                    match self.change(
                        "acquire",
                        opts.session_key.as_deref(),
                        opts.owner.as_deref(),
                        opts.reason.as_deref(),
                        opts.ttl,
                    ) {
                        Ok(res) => {
                            guard.acquired = true;
                            return Ok(ControlLockWaitResponse {
                                ok: true,
                                waited_s: round3(elapsed),
                                timed_out: false,
                                acquired: true,
                                already_mine: Some(false),
                                release_reason: Some(release_reason.into()),
                                previous_lock,
                                control_lock: res.control_lock,
                                keep_awake_active: res.keep_awake_active,
                                error: None,
                                message: None,
                            });
                        }
                        Err(err) if matches!(err.code(), "CONTROL_LOCKED" | "CONTROL_BUSY") => {
                            saw_other_lock = true;
                            lease = self.status(opts.session_key.as_deref())?;
                            if let Some(ref cur) = lease {
                                previous_lock = Some(cur.clone());
                                previous_deadline = Some(
                                    Instant::now() + self.public_lease_remaining_monotonic(cur),
                                );
                            }
                        }
                        Err(err) => return Err(err),
                    }
                } else {
                    return Ok(ControlLockWaitResponse {
                        ok: true,
                        waited_s: round3(elapsed),
                        timed_out: false,
                        acquired: false,
                        already_mine: Some(false),
                        release_reason: Some(release_reason.into()),
                        previous_lock,
                        control_lock: None,
                        keep_awake_active: None,
                        error: None,
                        message: None,
                    });
                }
            } else if let Some(ref cur) = lease {
                saw_other_lock = true;
                previous_lock = Some(cur.clone());
                let rem = self.public_lease_remaining_monotonic(cur);
                previous_deadline = Some(Instant::now() + rem);
                if rem.is_zero() {
                    was_expired = true;
                }
            }

            let elapsed = start.elapsed().as_secs_f64();
            let remaining = timeout_s - elapsed;
            if remaining <= 0.0 {
                let holder = lease
                    .as_ref()
                    .map(|l| format!("{}: {}", l.owner, l.reason))
                    .unwrap_or_else(|| "another session".into());
                return Ok(ControlLockWaitResponse {
                    ok: false,
                    waited_s: round3(elapsed),
                    timed_out: true,
                    acquired: false,
                    already_mine: None,
                    release_reason: None,
                    previous_lock,
                    control_lock: lease,
                    keep_awake_active: None,
                    error: Some("LOCK_WAIT_TIMEOUT".into()),
                    message: Some(format!(
                        "Timed out after {timeout_s:.1}s waiting for control lock held by {holder}."
                    )),
                });
            }

            let wait_s = if let Some(ref cur) = lease {
                let lease_remaining = self.public_lease_remaining_monotonic(cur).as_secs_f64();
                if lease_remaining <= 0.0 {
                    0.05_f64.min(interval_s).min(remaining)
                } else {
                    remaining.min(lease_remaining + 0.02).min(interval_s)
                }
            } else {
                0.05_f64.min(interval_s).min(remaining)
            };

            let _ = tokio::time::timeout(
                Duration::from_secs_f64(wait_s.max(0.005)),
                waiter.notify.notified(),
            )
            .await;
        }
    }

    /// Returns `true` if at least one in-process FIFO waiter is currently queued for this lock.
    pub fn has_waiters(&self) -> bool {
        LockCoordinator::global().has_waiters(&self.directory)
    }

    /// Verify caller is permitted to execute a device operation right now.
    pub fn check_admitted(&self, session_key: Option<&str>) -> CoreResult<()> {
        let estop = self.estop_status()?;
        if estop.active {
            let reason = estop.reason.as_deref().unwrap_or("emergency stop active");
            return Err(CoreError::with_details(
                "DEVICE_ESTOPPED",
                format!("Device control is halted by emergency stop (estop): {reason}"),
                Some("Call clear_estop after verifying device safety.".into()),
                serde_json::json!({ "estop": estop }),
            ));
        }
        let caller_hash = Self::normalize_caller_hash(session_key);
        let lease = self.read_lease()?;
        if let Some(ref existing) = lease {
            if !self.is_lease_expired(existing)
                && caller_hash.as_deref() != Some(existing.owner_key.as_str())
            {
                return Err(Self::deny(existing, caller_hash.as_deref()));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn acquires_renews_blocks_other_session_and_releases() {
        let tmp = tempfile::tempdir().unwrap();
        let lock = ControlLock::in_dir(tmp.path().join("ctl"));

        let r1 = lock
            .change(
                "acquire",
                Some("sess-A"),
                Some("worker-1"),
                Some("smoke test"),
                Some(60),
            )
            .unwrap();
        assert!(r1.ok);
        assert_eq!(r1.control_lock.as_ref().unwrap().owner, "worker-1");
        assert!(r1.control_lock.as_ref().unwrap().mine);

        // Other session is denied
        let err = lock
            .change(
                "acquire",
                Some("sess-B"),
                Some("worker-2"),
                Some("steal"),
                Some(60),
            )
            .unwrap_err();
        assert_eq!(err.code(), "CONTROL_LOCKED");
        assert!(lock.check_admitted(Some("sess-A")).is_ok());
        assert_eq!(
            lock.check_admitted(Some("sess-B")).unwrap_err().code(),
            "CONTROL_LOCKED"
        );

        // Renew by same session succeeds
        let r2 = lock
            .change(
                "acquire",
                Some("sess-A"),
                Some("worker-1"),
                Some("renewed"),
                Some(120),
            )
            .unwrap();
        assert_eq!(r2.control_lock.unwrap().reason, "renewed");

        // Release clears lock
        let r3 = lock
            .change("release", Some("sess-A"), None, None, None)
            .unwrap();
        assert!(r3.control_lock.is_none());
        assert!(lock.check_admitted(Some("sess-B")).is_ok());
    }

    #[tokio::test]
    async fn wait_handles_immediate_free_already_mine_and_fifo_handoff() {
        let tmp = tempfile::tempdir().unwrap();
        let lock = ControlLock::in_dir(tmp.path().join("ctl-fifo"));

        let free = lock
            .wait(&WaitLockOptions {
                session_key: Some("sess-A".into()),
                timeout: Some(2.0),
                ..Default::default()
            })
            .await
            .unwrap();
        assert!(free.ok && !free.acquired);
        assert_eq!(free.release_reason.as_deref(), Some("already_free"));

        lock.change(
            "acquire",
            Some("sess-A"),
            Some("A"),
            Some("holding"),
            Some(60),
        )
        .unwrap();
        let mine = lock
            .wait(&WaitLockOptions {
                session_key: Some("sess-A".into()),
                timeout: Some(2.0),
                ..Default::default()
            })
            .await
            .unwrap();
        assert!(mine.ok && mine.already_mine == Some(true));
        assert_eq!(mine.release_reason.as_deref(), Some("already_mine"));

        let order = Arc::new(Mutex::new(Vec::<String>::new()));
        let lock_b = lock.clone();
        let order_b = Arc::clone(&order);
        let task_b = tokio::spawn(async move {
            // Large 10s interval proves event-driven wake!
            let res = lock_b
                .wait(&WaitLockOptions {
                    session_key: Some("sess-B".into()),
                    owner: Some("B".into()),
                    reason: Some("job-B".into()),
                    ttl: Some(60),
                    auto_acquire: true,
                    timeout: Some(5.0),
                    interval: Some(10.0),
                })
                .await
                .unwrap();
            assert!(res.ok && res.acquired);
            order_b.lock().unwrap().push("B".into());
            tokio::time::sleep(Duration::from_millis(40)).await;
            lock_b
                .change("release", Some("sess-B"), None, None, None)
                .unwrap();
            res
        });

        tokio::time::sleep(Duration::from_millis(30)).await;
        let lock_c = lock.clone();
        let order_c = Arc::clone(&order);
        let task_c = tokio::spawn(async move {
            let res = lock_c
                .wait(&WaitLockOptions {
                    session_key: Some("sess-C".into()),
                    owner: Some("C".into()),
                    reason: Some("job-C".into()),
                    ttl: Some(60),
                    auto_acquire: true,
                    timeout: Some(5.0),
                    interval: Some(10.0),
                })
                .await
                .unwrap();
            assert!(res.ok && res.acquired);
            order_c.lock().unwrap().push("C".into());
            lock_c
                .change("release", Some("sess-C"), None, None, None)
                .unwrap();
            res
        });

        tokio::time::sleep(Duration::from_millis(40)).await;
        let t0 = Instant::now();
        lock.change("release", Some("sess-A"), None, None, None)
            .unwrap();

        let (res_b, res_c) = tokio::join!(task_b, task_c);
        let res_b = res_b.unwrap();
        let res_c = res_c.unwrap();
        assert!(t0.elapsed() < Duration::from_secs(2));
        assert_eq!(
            *order.lock().unwrap(),
            vec!["B".to_string(), "C".to_string()]
        );
        assert_eq!(res_b.release_reason.as_deref(), Some("released"));
        assert_eq!(res_b.previous_lock.as_ref().unwrap().owner, "A");
        // C stayed silently asleep during B's hold (zero thundering herd), so its last observed holder was A (or B).
        assert!(matches!(
            res_c.previous_lock.as_ref().unwrap().owner.as_str(),
            "A" | "B"
        ));
    }

    #[tokio::test]
    async fn wait_times_out_and_handles_ttl_expiry() {
        let tmp = tempfile::tempdir().unwrap();
        let lock = ControlLock::in_dir(tmp.path().join("ctl-ttl"));
        lock.change("acquire", Some("sess-A"), Some("A"), Some("short"), Some(1))
            .unwrap();

        let to = lock
            .wait(&WaitLockOptions {
                session_key: Some("sess-B".into()),
                timeout: Some(0.12),
                interval: Some(0.05),
                ..Default::default()
            })
            .await
            .unwrap();
        assert!(!to.ok && to.timed_out);
        assert_eq!(to.error.as_deref(), Some("LOCK_WAIT_TIMEOUT"));

        let exp = lock
            .wait(&WaitLockOptions {
                session_key: Some("sess-B".into()),
                owner: Some("B".into()),
                reason: Some("after expiry".into()),
                auto_acquire: true,
                timeout: Some(3.0),
                interval: Some(0.2),
                ..Default::default()
            })
            .await
            .unwrap();
        assert!(exp.ok && exp.acquired);
        assert_eq!(exp.release_reason.as_deref(), Some("expired"));
        lock.change("release", Some("sess-B"), None, None, None)
            .unwrap();
    }

    #[test]
    fn corrupt_lease_and_epoch_fail_closed_and_whitespace_session_key_matches() {
        let tmp = tempfile::tempdir().unwrap();
        let lock = ControlLock::in_dir(tmp.path().join("ctl-hardening"));

        // 1. Whitespace-padded session key matches consistently in status & check_admitted
        lock.change(
            "acquire",
            Some(" key-1 "),
            Some("agent"),
            Some("work"),
            Some(60),
        )
        .unwrap();
        let st = lock.status(Some(" key-1 ")).unwrap();
        assert!(st.expect("active lease").mine);
        assert!(lock.check_admitted(Some(" key-1 ")).is_ok());
        assert!(lock.check_admitted(Some("key-1")).is_ok());
        lock.change("release", Some(" key-1 "), None, None, None)
            .unwrap();

        // 2. Corrupt lease.json fails closed
        std::fs::write(&lock.state_path, b"{corrupt-lease").unwrap();
        assert_eq!(
            lock.check_admitted(Some("key-1")).unwrap_err().code(),
            "CONTROL_LOCK_CORRUPT"
        );
        assert_eq!(
            lock.status(Some("key-1")).unwrap_err().code(),
            "CONTROL_LOCK_CORRUPT"
        );
        std::fs::remove_file(&lock.state_path).unwrap();

        // 3. Corrupt epoch.json fails closed
        std::fs::write(&lock.epoch_path, b"{corrupt-epoch").unwrap();
        assert_eq!(
            lock.control_epoch().unwrap_err().code(),
            "CONTROL_EPOCH_CORRUPT"
        );
    }

    #[test]
    fn monotonic_lease_ttl_resists_wall_clock_skew_and_epoch_floor_survives_replug() {
        let tmp = tempfile::tempdir().unwrap();
        let lock = ControlLock::in_dir(tmp.path().join("ctl-mono"));

        // 1. Acquire with 30s TTL -> monotonic deadline stays active even if wall-clock field
        //    is far in the future on a fresh disk load (clamped by `ttl_secs`).
        lock.change(
            "acquire",
            Some("sess-A"),
            Some("worker-A"),
            Some("ntp-test"),
            Some(30),
        )
        .unwrap();
        let lease = lock.read_lease().unwrap().unwrap();
        assert_eq!(lease.ttl_secs, Some(30));
        let rem = lock.lease_remaining_monotonic(&lease);
        assert!(rem > Duration::from_secs(20) && rem <= Duration::from_secs(30));

        // Simulate loading a cross-process lease whose wall clock jumped +1 hour ahead while
        // `ttl_secs = 2`: monotonic clamp caps remaining time to <= 2s.
        lock.clear_monotonic_deadline();
        let skewed = StoredLease {
            expires_at: now_epoch_f64() + 3600.0,
            ttl_secs: Some(2),
            ..lease.clone()
        };
        let clamped_rem = lock.lease_remaining_monotonic(&skewed);
        assert!(
            clamped_rem <= Duration::from_secs(2),
            "wall-clock forward jump must be clamped by ttl_secs (got {clamped_rem:?})"
        );

        // 2. Replug-safe epoch floor: even if epoch.json is deleted/reset to 0, control_epoch
        //    never regresses below the raised/observed floor.
        let floor = lock.raise_epoch_floor(10).unwrap();
        assert!(floor >= 10);
        let _ = std::fs::remove_file(&lock.epoch_path);
        assert!(lock.control_epoch().unwrap() >= 10);
        assert_eq!(
            lock.check_epoch(9).unwrap_err().code(),
            "STALE_CONTROL_EPOCH"
        );
        assert!(lock.check_epoch(10).is_ok());
    }
}

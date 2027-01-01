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
pub const LOCK_POLICY_ENV: &str = "AGENT_IPHONE_LOCK_POLICY";
pub const AUTO_LOCK_TTL_ENV: &str = "AGENT_IPHONE_AUTO_LOCK_TTL";
pub const DEFAULT_TTL: u64 = 300;
pub const MAX_TTL: u64 = 3600;
pub const DEFAULT_AUTO_READ_TTL: u64 = 25;
pub const DEFAULT_AUTO_CONTROL_TTL: u64 = 60;
pub const MIN_AUTO_LOCK_TTL: u64 = 5;
pub const MAX_AUTO_LOCK_TTL: u64 = 300;
pub const MAX_AUTO_LEASE_LIFETIME: u64 = 1800;
pub const DEFAULT_WAIT_TIMEOUT: f64 = 300.0;
pub const MAX_WAIT_TIMEOUT: f64 = 3600.0;
pub const DEFAULT_WAIT_INTERVAL: f64 = 0.5;

/// How a control-lock lease was acquired.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LeaseMode {
    /// Acquired explicitly via `control_lock(acquire)` / `wait(auto_acquire=true)`.
    #[default]
    Explicit,
    /// Implicitly acquired by `LockPolicy::Auto` on first session-keyed device access.
    /// Uses a short sliding idle TTL capped by `MAX_AUTO_LEASE_LIFETIME` and upgrades
    /// seamlessly in-place on explicit `control_lock(acquire)`.
    Auto,
}

/// Shared read-only observation lease vs. exclusive device mutation control lease.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LeaseKind {
    /// Shared non-blocking observation lease: multiple concurrent readers may hold
    /// `LeaseKind::Read` simultaneously without blocking each other. Never authorizes
    /// device mutations without acquiring [`LeaseKind::Control`].
    Read,
    /// Exclusive mutation control lease (default for backward compatibility).
    #[default]
    Control,
}

impl LeaseKind {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "read" | "observer" | "shared" => Some(Self::Read),
            "control" | "write" | "exclusive" | "mutate" => Some(Self::Control),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Read => "read",
            Self::Control => "control",
        }
    }
}

/// Default cooperative quiet window (ms) after detecting human physical interaction.
pub const DEFAULT_HUMAN_YIELD_QUIET_MS: u64 = 1500;

/// Structured notice emitted when an agent cooperatively yields control to a human operator.
///
/// Cooperative yield is strictly non-latching: it NEVER engages `HardwareKillSwitch`,
/// `HIDInputQuarantine`, or a permanent `stop` halt latch (`stop`/`resume` remains the
/// sole manual halt latch).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HumanYieldNotice {
    pub code: String,
    pub reason: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous_foreground: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed_foreground: Option<String>,
    pub detected_at_ms: u64,
    pub quiet_window_ms: u64,
    pub repl_wiped: bool,
}

/// Public snapshot of [`HumanYieldState`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HumanYieldSnapshot {
    pub yield_active: bool,
    pub yield_count: u64,
    pub quiet_window_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_foreground: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_notice: Option<HumanYieldNotice>,
}

#[derive(Debug)]
struct HumanYieldInner {
    expected_foreground: Option<String>,
    last_agent_action_ms: Option<u64>,
    quiet_window_ms: u64,
    yield_until_ms: Option<u64>,
    last_notice: Option<HumanYieldNotice>,
    yield_count: u64,
}

impl Default for HumanYieldInner {
    fn default() -> Self {
        Self {
            expected_foreground: None,
            last_agent_action_ms: None,
            quiet_window_ms: DEFAULT_HUMAN_YIELD_QUIET_MS,
            yield_until_ms: None,
            last_notice: None,
            yield_count: 0,
        }
    }
}

/// Thread-safe, non-latching cooperative human auto-yield tracker.
///
/// Detects unexpected external foreground switches or explicit human-touch signals
/// during an active control lease, pauses cooperatively for a bounded quiet window,
/// and returns structured `HUMAN_YIELDED` metadata instead of fighting the user.
#[derive(Debug, Default)]
pub struct HumanYieldState {
    inner: Mutex<HumanYieldInner>,
}

impl HumanYieldState {
    pub fn new(quiet_window_ms: u64) -> Self {
        Self {
            inner: Mutex::new(HumanYieldInner {
                quiet_window_ms: quiet_window_ms.clamp(100, 30_000),
                ..HumanYieldInner::default()
            }),
        }
    }

    pub fn yield_count(&self) -> u64 {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .yield_count
    }

    /// Record the foreground bundle expected after an agent-initiated action or observation.
    /// Passing `None` clears the expected foreground (e.g. after `home` / `open_url` transitions).
    pub fn record_agent_foreground(&self, bundle_id: Option<&str>) {
        let clean = bundle_id
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.expected_foreground = clean;
        g.last_agent_action_ms = Some(now_epoch_ms());
    }

    /// Update expected foreground without triggering a yield (e.g. after intentional observation
    /// acknowledging the human's new screen state).
    pub fn acknowledge_foreground(&self, bundle_id: Option<&str>) {
        let clean = bundle_id
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.expected_foreground = clean;
        g.yield_until_ms = None;
    }

    /// Check whether an active cooperative yield window is currently open.
    pub fn active_notice(&self) -> Option<HumanYieldNotice> {
        let now = now_epoch_ms();
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if g.yield_until_ms.is_some_and(|until| now < until) {
            g.last_notice.clone()
        } else {
            None
        }
    }

    /// Detect an unexpected external/human foreground change during an active control lease.
    ///
    /// Returns `Some(HumanYieldNotice)` when `observed_foreground` differs from the agent's
    /// last expected foreground bundle (case-insensitive), recording a bounded cooperative
    /// quiet window and updating `expected_foreground` so the agent can safely resume once
    /// the human finishes.
    pub fn detect_external_foreground_change(
        &self,
        observed_foreground: Option<&str>,
        repl_wiped: bool,
    ) -> Option<HumanYieldNotice> {
        let observed = observed_foreground
            .map(str::trim)
            .filter(|s| !s.is_empty())?;
        let now = now_epoch_ms();
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let expected = g.expected_foreground.clone()?;
        if expected.eq_ignore_ascii_case(observed) {
            return None;
        }
        g.yield_count = g.yield_count.saturating_add(1);
        g.expected_foreground = Some(observed.to_string());
        let quiet_ms = g.quiet_window_ms;
        g.yield_until_ms = Some(now.saturating_add(quiet_ms));
        let notice = HumanYieldNotice {
            code: "HUMAN_YIELDED".to_string(),
            reason: format!(
                "External/human foreground switch detected ({expected} -> {observed}); yielding cooperatively"
            ),
            previous_foreground: Some(expected),
            observed_foreground: Some(observed.to_string()),
            detected_at_ms: now,
            quiet_window_ms: quiet_ms,
            repl_wiped,
        };
        g.last_notice = Some(notice.clone());
        Some(notice)
    }

    /// Record an explicit human physical touch / interaction signal during an active control lease.
    pub fn signal_human_interaction(
        &self,
        reason: &str,
        observed_foreground: Option<&str>,
        repl_wiped: bool,
    ) -> HumanYieldNotice {
        let now = now_epoch_ms();
        let observed = observed_foreground
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let prev = g.expected_foreground.clone();
        if let Some(ref obs) = observed {
            g.expected_foreground = Some(obs.clone());
        }
        g.yield_count = g.yield_count.saturating_add(1);
        let quiet_ms = g.quiet_window_ms;
        g.yield_until_ms = Some(now.saturating_add(quiet_ms));
        let clean_reason = if reason.trim().is_empty() {
            "Human physical interaction detected; yielding cooperatively".to_string()
        } else {
            reason.trim().to_string()
        };
        let notice = HumanYieldNotice {
            code: "HUMAN_YIELDED".to_string(),
            reason: clean_reason,
            previous_foreground: prev,
            observed_foreground: observed,
            detected_at_ms: now,
            quiet_window_ms: quiet_ms,
            repl_wiped,
        };
        g.last_notice = Some(notice.clone());
        notice
    }

    /// Mark that the sticky REPL was wiped for the most recent yield notice.
    pub fn mark_repl_wiped(&self) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut notice) = g.last_notice {
            notice.repl_wiped = true;
        }
    }

    /// Clear any active quiet window and reset expected foreground (e.g., on control-lock release).
    pub fn reset(&self) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.expected_foreground = None;
        g.last_agent_action_ms = None;
        g.yield_until_ms = None;
    }

    pub fn snapshot(&self) -> HumanYieldSnapshot {
        let now = now_epoch_ms();
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        HumanYieldSnapshot {
            yield_active: g.yield_until_ms.is_some_and(|until| now < until),
            yield_count: g.yield_count,
            quiet_window_ms: g.quiet_window_ms,
            expected_foreground: g.expected_foreground.clone(),
            last_notice: g.last_notice.clone(),
        }
    }
}

/// Admission policy when a session calls a device operation while no lock is held.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LockPolicy {
    /// Implicitly acquire a short sliding `LeaseMode::Auto` lease when free and
    /// `session_key` is present (and `allow_control` is enabled). Blocks competing
    /// sessions immediately with `CONTROL_LOCKED`. Default for MCP servers.
    Auto,
    /// Require an active owned lease (`CONTROL_LOCK_NOT_HELD`) before interactive
    /// reads or mutations.
    Strict,
    /// Legacy cooperative mode: only block when another session holds an active lease.
    #[default]
    Advisory,
}

impl LockPolicy {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" | "adaptive" | "sliding" => Some(Self::Auto),
            "strict" | "required" | "mandatory" => Some(Self::Strict),
            "advisory" | "cooperative" | "legacy" | "off" => Some(Self::Advisory),
            _ => None,
        }
    }

    pub fn from_env() -> Option<Self> {
        std::env::var(LOCK_POLICY_ENV)
            .ok()
            .and_then(|v| Self::parse(&v))
    }

    pub fn from_env_or(default: Self) -> Self {
        Self::from_env().unwrap_or(default)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Strict => "strict",
            Self::Advisory => "advisory",
        }
    }

    /// Strictness rank (`Advisory < Auto < Strict`) used for monotonic clamping.
    pub fn strictness_rank(self) -> u8 {
        match self {
            Self::Advisory => 0,
            Self::Auto => 1,
            Self::Strict => 2,
        }
    }

    /// Return the stricter of `self` and `other` so a client request can never downgrade
    /// `Strict -> Auto/Advisory` or `Auto -> Advisory`.
    pub fn max_strictness(self, other: Self) -> Self {
        if other.strictness_rank() > self.strictness_rank() {
            other
        } else {
            self
        }
    }
}

/// Operation class used to determine admission and sliding auto-lease TTL.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LockOpClass {
    /// Passive metadata/health queries (`status`, `devices`, `capabilities`, `doctor`, `lock status`).
    PassiveRead,
    /// Screen/AX/ref-updating reads (`observe`, `read`, `find`, `ax`, `icons`, `wait`, `screenshot`).
    InteractiveRead,
    /// Device mutations (`act`, `batch`, `script`, `flow`, `push`, `record`, `dnd`).
    Mutating,
    /// Sensitive secret injection (`fill_secret`) — NEVER cold-auto-acquires; requires an already-held lock.
    Secret,
    /// Explicit lock management (`control_lock`, `wait_ready`).
    LockControl,
}

/// Process identity used for dead-process lease reclamation (Linux `/proc/<pid>/stat` start ticks
/// guard against PID reuse; zero `unsafe`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProcessIdentity {
    pub pid: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start_ticks: Option<u64>,
}

/// Read the kernel start-time ticks (field 22 of `/proc/<pid>/stat`) on Linux so PID reuse
/// cannot fool liveness checks. Returns `None` on non-Linux or unreadable `/proc`.
pub fn process_start_ticks(pid: u32) -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let raw = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
        let close_paren = raw.rfind(')')?;
        let rest = raw.get(close_paren + 1..)?.trim();
        // After `)`, field 3 (`state`) is index 0; field 22 (`starttime`) is index 19.
        rest.split_whitespace().nth(19)?.parse::<u64>().ok()
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = pid;
        None
    }
}

/// Capture the current process's PID and (on Linux) boot-relative start ticks.
pub fn current_process_identity() -> ProcessIdentity {
    let pid = std::process::id();
    ProcessIdentity {
        pid,
        start_ticks: process_start_ticks(pid),
    }
}

/// Stable caller identity resolved for raw CLI invocations so consecutive commands from the
/// same terminal or AI agent harness share one sliding `LeaseMode::Auto` lock & trajectory
/// session while remaining mutually excluded from competing callers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CliSessionIdentity {
    pub session_key: String,
    pub owner_hint: Option<String>,
    pub owner_process: Option<ProcessIdentity>,
    pub explicit: bool,
}

const HARNESS_SESSION_ENV_VARS: &[(&str, &str)] = &[
    ("HERMES_SESSION_ID", "hermes"),
    ("HERMES_UI_SESSION_ID", "hermes"),
    ("CLAUDE_SESSION_ID", "claude"),
    ("CODEX_THREAD_ID", "codex"),
    ("T3CODE_THREAD_ID", "t3"),
    ("T3_THREAD_ID", "t3"),
    ("AGENT_SESSION_ID", "agent"),
    ("TERM_SESSION_ID", "term"),
];

fn sanitize_identity_token(raw: &str) -> String {
    let trimmed = raw.trim();
    let cleaned: String = trimmed
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '-'
            }
        })
        .collect();
    if cleaned.len() <= 64 && !cleaned.is_empty() {
        cleaned
    } else {
        let mut h = Sha256::new();
        h.update(trimmed.as_bytes());
        format!("{:x}", h.finalize())[..24].to_string()
    }
}

#[cfg(target_os = "linux")]
fn sanitize_comm_name(comm: &str) -> String {
    let cleaned: String = comm
        .trim()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_'))
        .take(24)
        .collect();
    if cleaned.is_empty() {
        "proc".to_string()
    } else {
        cleaned
    }
}

#[cfg(any(target_os = "linux", test))]
fn is_ephemeral_cli_wrapper(comm: &str, cmdline: &[String]) -> bool {
    let base = comm.trim().trim_start_matches('-').to_ascii_lowercase();
    if matches!(
        base.as_str(),
        "env"
            | "timeout"
            | "stdbuf"
            | "nohup"
            | "nice"
            | "ionice"
            | "setsid"
            | "xargs"
            | "script"
            | "sudo"
            | "doas"
    ) {
        return true;
    }
    if matches!(
        base.as_str(),
        "sh" | "bash" | "zsh" | "dash" | "ash" | "ksh" | "fish"
    ) {
        let mut iter = cmdline.iter().skip(1);
        while let Some(arg) = iter.next() {
            if arg == "--" || arg == "-" || !arg.starts_with(['-', '+']) {
                break;
            }
            if matches!(arg.as_str(), "-o" | "+o" | "-O" | "+O") {
                let _ = iter.next();
                continue;
            }
            if arg == "-c"
                || (arg.starts_with('-')
                    && !arg.starts_with("--")
                    && arg.len() <= 8
                    && arg[1..].bytes().all(|b| b.is_ascii_alphabetic())
                    && arg[1..].contains('c'))
            {
                return true;
            }
        }
        return false;
    }
    false
}

#[cfg(target_os = "linux")]
fn read_proc_stat_entry(pid: u32) -> Option<(String, u32, Option<u64>)> {
    let raw = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let open_paren = raw.find('(')?;
    let close_paren = raw.rfind(')')?;
    if close_paren <= open_paren {
        return None;
    }
    let comm = raw[open_paren + 1..close_paren].to_string();
    let rest = raw.get(close_paren + 1..)?.trim();
    let mut fields = rest.split_whitespace();
    let _state = fields.next()?;
    let ppid = fields.next()?.parse::<u32>().ok()?;
    // After `state` (idx 0) and `ppid` (idx 1), field 22 (`starttime`) is 17 more steps ahead.
    let start_ticks = fields.nth(17).and_then(|s| s.parse::<u64>().ok());
    Some((comm, ppid, start_ticks))
}

#[cfg(target_os = "linux")]
fn read_proc_cmdline(pid: u32) -> Vec<String> {
    let Ok(bytes) = std::fs::read(format!("/proc/{pid}/cmdline")) else {
        return Vec::new();
    };
    bytes
        .split(|&b| b == 0)
        .filter(|s| !s.is_empty())
        .map(|s| String::from_utf8_lossy(s).into_owned())
        .collect()
}

/// Walk upward from `start_pid`'s parent on Linux (`/proc`, zero `unsafe`) to locate the nearest
/// stable non-wrapper anchor process (e.g., an interactive shell or long-lived AI agent harness
/// above ephemeral `bash -c` command wrappers). Returns `None` on non-Linux or if only PID 1 /
/// `systemd` / `init` sits above `start_pid`.
pub fn resolve_anchor_process_for_pid(start_pid: u32) -> Option<(ProcessIdentity, String)> {
    #[cfg(target_os = "linux")]
    {
        let (_, mut pid, _) = read_proc_stat_entry(start_pid)?;
        for _ in 0..16 {
            if pid <= 1 {
                return None;
            }
            let (comm, ppid, start_ticks) = read_proc_stat_entry(pid)?;
            let comm_lower = comm.trim().trim_start_matches('-').to_ascii_lowercase();
            if matches!(comm_lower.as_str(), "systemd" | "init") {
                return None;
            }
            let cmdline = read_proc_cmdline(pid);
            if !is_ephemeral_cli_wrapper(&comm, &cmdline) {
                return Some((
                    ProcessIdentity { pid, start_ticks },
                    sanitize_comm_name(&comm),
                ));
            }
            if ppid == pid || ppid <= 1 {
                return None;
            }
            pid = ppid;
        }
        None
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = start_pid;
        None
    }
}

/// Kernel-verify a `cli-proc-<pid>-<ticks>` session key against the daemon's real IPC `peer_pid`
/// so short-lived CLI calls over IPC can safely bind liveness to their long-lived ancestor
/// without ever trusting client-supplied PIDs.
pub fn verify_cli_proc_owner_for_peer(peer_pid: u32, session_key: &str) -> Option<ProcessIdentity> {
    let rest = session_key.strip_prefix("cli-proc-")?;
    let (pid_str, ticks_str) = rest.split_once('-')?;
    let claimed_pid = pid_str.parse::<u32>().ok()?;
    let claimed_ticks = ticks_str.parse::<u64>().ok()?;
    let (anchor, _) = resolve_anchor_process_for_pid(peer_pid)?;
    if anchor.pid == claimed_pid && anchor.start_ticks.unwrap_or(0) == claimed_ticks {
        Some(anchor)
    } else {
        None
    }
}

/// Resolve a stable CLI caller identity for `LockPolicy::Auto`:
/// 1. Explicit `--session` or `AGENT_IPHONE_SESSION` (`explicit = true`, `owner_process = None`).
/// 2. Well-known AI agent / terminal session env vars (`HERMES_SESSION_ID`, `CLAUDE_SESSION_ID`,
///    `CODEX_THREAD_ID`, `T3CODE_THREAD_ID`, `T3_THREAD_ID`, `AGENT_SESSION_ID`,
///    `TERM_SESSION_ID`, `TMUX_PANE`).
/// 3. Nearest stable ancestor process (`cli-proc-<pid>-<start_ticks>`, `owner_process = Some`).
/// 4. Fallback `cli-pid-<current_pid>`.
pub fn resolve_cli_session_identity(explicit: Option<&str>) -> CliSessionIdentity {
    resolve_cli_session_identity_with_inputs(
        explicit,
        |k| std::env::var(k).ok(),
        || resolve_anchor_process_for_pid(std::process::id()),
        std::process::id(),
    )
}

pub fn resolve_cli_session_identity_with_inputs<E, A>(
    explicit: Option<&str>,
    env_get: E,
    anchor_probe: A,
    current_pid: u32,
) -> CliSessionIdentity
where
    E: Fn(&str) -> Option<String>,
    A: FnOnce() -> Option<(ProcessIdentity, String)>,
{
    if let Some(sk) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
        return CliSessionIdentity {
            session_key: sk.to_string(),
            owner_hint: None,
            owner_process: None,
            explicit: true,
        };
    }
    if let Some(sk) = env_get(SESSION_ENV)
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return CliSessionIdentity {
            session_key: sk.to_string(),
            owner_hint: None,
            owner_process: None,
            explicit: true,
        };
    }
    for (var, tag) in HARNESS_SESSION_ENV_VARS {
        if let Some(raw) = env_get(var)
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let token = sanitize_identity_token(raw);
            return CliSessionIdentity {
                session_key: format!("cli-{tag}-{token}"),
                owner_hint: Some(format!("cli:{tag}")),
                owner_process: None,
                explicit: false,
            };
        }
    }
    if let Some(pane) = env_get("TMUX_PANE")
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let server_pid = env_get("TMUX")
            .as_deref()
            .and_then(|v| v.split(',').nth(1))
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(sanitize_identity_token);
        let pane_tok = sanitize_identity_token(pane);
        let session_key = match server_pid {
            Some(spid) => format!("cli-tmux-{spid}-{pane_tok}"),
            None => format!("cli-tmux-{pane_tok}"),
        };
        return CliSessionIdentity {
            session_key,
            owner_hint: Some("cli:tmux".to_string()),
            owner_process: None,
            explicit: false,
        };
    }
    if let Some((anchor, comm)) = anchor_probe() {
        let ticks = anchor.start_ticks.unwrap_or(0);
        return CliSessionIdentity {
            session_key: format!("cli-proc-{}-{ticks}", anchor.pid),
            owner_hint: Some(format!("cli:{comm}-{}", anchor.pid)),
            owner_process: Some(anchor),
            explicit: false,
        };
    }
    CliSessionIdentity {
        session_key: format!("cli-pid-{current_pid}"),
        owner_hint: Some(format!("cli:pid-{current_pid}")),
        owner_process: None,
        explicit: false,
    }
}

/// Pure-Rust zero-`unsafe` check for whether a process-bound lease owner is provably dead.
///
/// Returns `true` ONLY when the process is provably gone, zombie (`Z`/`X`), or its PID was
/// reused (`starttime != expected_start_ticks`). Fails safe (`false`) on permission errors or
/// non-Linux platforms so live leases are never prematurely reclaimed.
pub fn is_process_dead(pid: u32, expected_start_ticks: Option<u64>) -> bool {
    if pid == 0 {
        return true;
    }
    #[cfg(target_os = "linux")]
    {
        match std::fs::read_to_string(format!("/proc/{pid}/stat")) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => true,
            Err(_) => false,
            Ok(raw) => {
                let Some(close_paren) = raw.rfind(')') else {
                    return false;
                };
                let Some(rest) = raw.get(close_paren + 1..).map(str::trim) else {
                    return false;
                };
                let mut fields = rest.split_whitespace();
                let state = fields.next().unwrap_or("");
                if matches!(state, "Z" | "X" | "x") {
                    return true;
                }
                if let Some(expected) = expected_start_ticks {
                    // Index 0 was `state`, so index 18 of remaining iterator is field 22 (`starttime`).
                    if let Some(actual) = fields.nth(18).and_then(|s| s.parse::<u64>().ok()) {
                        return actual != expected;
                    }
                }
                false
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (pid, expected_start_ticks);
        false
    }
}

fn resolved_auto_ttls() -> (u64, u64) {
    let control_ttl = std::env::var(AUTO_LOCK_TTL_ENV)
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map(|v| v.clamp(MIN_AUTO_LOCK_TTL, MAX_AUTO_LOCK_TTL))
        .unwrap_or(DEFAULT_AUTO_CONTROL_TTL);
    let read_ttl = DEFAULT_AUTO_READ_TTL.min(control_ttl);
    (read_ttl, control_ttl)
}

/// Request parameters for atomic `ControlLock::admit_or_auto_acquire`.
#[derive(Debug, Clone)]
pub struct AutoAdmitRequest<'a> {
    pub policy: LockPolicy,
    pub op_class: LockOpClass,
    pub allow_auto_acquire: bool,
    pub session_key: Option<&'a str>,
    pub owner_hint: Option<&'a str>,
    pub reason_hint: &'a str,
    pub owner_process: Option<ProcessIdentity>,
    pub ttl_override: Option<u64>,
}

/// Result of `ControlLock::admit_or_auto_acquire`.
#[derive(Debug, Clone)]
pub enum AdmitOutcome {
    /// Caller already owned an active lease (slid forward if `mode == LeaseMode::Auto`).
    AlreadyHeld {
        mode: LeaseMode,
        renewed: bool,
        snapshot: Option<crate::trajectory::TrajectoryLockSnapshot>,
    },
    /// Lock was free and `LockPolicy::Auto` atomically acquired a new short sliding lease.
    AutoAcquired {
        snapshot: crate::trajectory::TrajectoryLockSnapshot,
        previous: Option<crate::trajectory::TrajectoryLockSnapshot>,
    },
    /// Lock was free and caller was admitted without acquiring a lease (advisory/read-only/anonymous).
    UnheldAdmitted,
}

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
    #[serde(default)]
    mode: LeaseMode,
    #[serde(default)]
    kind: LeaseKind,
    /// Optional PID of a long-lived process-bound owner (e.g. MCP server). Never set for
    /// short-lived CLI `lock acquire` invocations so explicit shell leases persist across commands.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    owner_pid: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    owner_pid_start_ticks: Option<u64>,
    /// Hard wall-clock lifetime ceiling for sliding `LeaseMode::Auto` leases.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    max_expires_at: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct StoredReadLease {
    owner_key: String,
    owner: String,
    reason: String,
    expires_at: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    owner_pid: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    owner_pid_start_ticks: Option<u64>,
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
    /// Per-directory count of in-process calls that have entered `(control_epoch, count)`
    /// so `rollback_auto_lease` never tears down a lease shared with a concurrent same-session call.
    epoch_uses: HashMap<PathBuf, (u64, usize)>,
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
    #[serde(default)]
    pub mode: LeaseMode,
    #[serde(default)]
    pub kind: LeaseKind,
}

/// Response from `control_lock` status/acquire/release operations.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ControlLockResponse {
    pub ok: bool,
    pub control_lock: Option<PublicLease>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub read_leases: Vec<PublicLease>,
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
        let mut map = self.waiters.lock().unwrap_or_else(|e| e.into_inner());
        map.entry(key).or_default().push_back(waiter);
    }

    fn unregister(&self, dir: &Path, waiter: &Arc<LockWaiter>) {
        waiter.active.store(false, Ordering::Release);
        let key = Self::norm(dir);
        let mut map = self.waiters.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(q) = map.get_mut(&key) {
            q.retain(|w| !Arc::ptr_eq(w, waiter) && w.active.load(Ordering::Acquire));
            if q.is_empty() {
                map.remove(&key);
            }
        }
    }

    fn is_head(&self, dir: &Path, waiter: &Arc<LockWaiter>) -> bool {
        let key = Self::norm(dir);
        let mut map = self.waiters.lock().unwrap_or_else(|e| e.into_inner());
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
            let mut map = self.waiters.lock().unwrap_or_else(|e| e.into_inner());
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
        let mut map = self.waiters.lock().unwrap_or_else(|e| e.into_inner());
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
    read_leases_path: PathBuf,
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
        let read_leases_path = directory.join("read_leases.json");
        let gate_path = directory.join("gate");
        let epoch_path = directory.join("epoch.json");
        let estop_path = directory.join("estop.json");
        Self {
            directory,
            state_path,
            read_leases_path,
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
        let mut cache = monotonic_cache().lock().unwrap_or_else(|e| e.into_inner());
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
            let mut cache = monotonic_cache().lock().unwrap_or_else(|e| e.into_inner());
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
        let mut cache = monotonic_cache().lock().unwrap_or_else(|e| e.into_inner());
        let floor = cache.epoch_floors.entry(key).or_insert(0);
        *floor = (*floor).max(next);
        Ok(next)
    }

    fn record_monotonic_deadline(&self, lease: &StoredLease, ttl_secs: u64) {
        let key = canonical_lock_key(&self.directory);
        let deadline = Instant::now() + Duration::from_secs(ttl_secs);
        let mut cache = monotonic_cache().lock().unwrap_or_else(|e| e.into_inner());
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
        let mut cache = monotonic_cache().lock().unwrap_or_else(|e| e.into_inner());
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
        let mut cache = monotonic_cache().lock().unwrap_or_else(|e| e.into_inner());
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

    fn is_lease_owner_dead(lease: &StoredLease) -> bool {
        lease
            .owner_pid
            .is_some_and(|pid| is_process_dead(pid, lease.owner_pid_start_ticks))
    }

    fn is_lease_expired(&self, lease: &StoredLease) -> bool {
        self.lease_remaining_monotonic(lease).is_zero() || Self::is_lease_owner_dead(lease)
    }

    fn stored_to_trajectory_snapshot(
        lease: &StoredLease,
    ) -> crate::trajectory::TrajectoryLockSnapshot {
        let owner_hash: String = lease.owner_key.chars().take(16).collect();
        let expires_at_ms = if lease.expires_at.is_finite() && lease.expires_at > 0.0 {
            (lease.expires_at * 1000.0).round() as u64
        } else {
            0
        };
        crate::trajectory::TrajectoryLockSnapshot {
            owner: lease.owner.clone(),
            owner_hash,
            reason: lease.reason.clone(),
            control_epoch: lease.control_epoch,
            expires_at_ms,
        }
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

    fn read_shared_leases_map(&self) -> CoreResult<HashMap<String, StoredReadLease>> {
        match std::fs::read_to_string(&self.read_leases_path) {
            Ok(txt) => {
                serde_json::from_str::<HashMap<String, StoredReadLease>>(&txt).map_err(|e| {
                    CoreError::coded(
                        "CONTROL_LOCK_CORRUPT",
                        format!("Corrupted shared read lease store on disk (failing closed): {e}"),
                    )
                })
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(HashMap::new()),
            Err(e) => Err(CoreError::Io(e)),
        }
    }

    fn is_read_lease_expired(lease: &StoredReadLease, now: f64) -> bool {
        lease.expires_at <= now
            || lease
                .owner_pid
                .is_some_and(|pid| is_process_dead(pid, lease.owner_pid_start_ticks))
    }

    /// List all currently active (unexpired) shared [`LeaseKind::Read`] observation leases.
    pub fn read_leases(&self, session_key: Option<&str>) -> CoreResult<Vec<PublicLease>> {
        let caller_hash = Self::normalize_caller_hash(session_key);
        let now = now_epoch_f64();
        let map = self.read_shared_leases_map()?;
        let mut out: Vec<PublicLease> = map
            .values()
            .filter(|l| !Self::is_read_lease_expired(l, now))
            .map(|l| PublicLease {
                owner: l.owner.clone(),
                reason: l.reason.clone(),
                expires_at: l.expires_at,
                mine: caller_hash.as_deref() == Some(l.owner_key.as_str()),
                mode: LeaseMode::Explicit,
                kind: LeaseKind::Read,
            })
            .collect();
        out.sort_by(|a, b| a.owner.cmp(&b.owner));
        Ok(out)
    }

    /// Returns `true` when `session_key` currently holds an active shared [`LeaseKind::Read`] lease.
    pub fn has_active_read_lease(&self, session_key: Option<&str>) -> CoreResult<bool> {
        let Some(caller_hash) = Self::normalize_caller_hash(session_key) else {
            return Ok(false);
        };
        let now = now_epoch_f64();
        let map = self.read_shared_leases_map()?;
        Ok(map
            .get(&caller_hash)
            .is_some_and(|l| !Self::is_read_lease_expired(l, now)))
    }

    fn to_public(lease: Option<&StoredLease>, caller_key: Option<&str>) -> Option<PublicLease> {
        let l = lease?;
        Some(PublicLease {
            owner: l.owner.clone(),
            reason: l.reason.clone(),
            expires_at: l.expires_at,
            mine: caller_key.is_some_and(|k| k == l.owner_key),
            mode: l.mode,
            kind: l.kind,
        })
    }

    fn deny(lease: &StoredLease, caller_key: Option<&str>) -> CoreError {
        let remaining_s = ((lease.expires_at - now_epoch_f64()).max(0.0) * 10.0).round() / 10.0;
        let mode_note = if lease.mode == LeaseMode::Auto {
            " (auto sliding lease)"
        } else {
            ""
        };
        let hint = format!(
            "Wait for {} to finish (~{:.0}s remaining{mode_note}) by calling `phone_control_lock(operation=\"wait\", auto_acquire=true, reason=\"...\")` or `agent-iphone --allow-control lock wait --auto-acquire --reason \"...\"` (event-driven FIFO queue; never busy-poll).",
            lease.owner,
            remaining_s.ceil()
        );
        CoreError::with_details(
            "CONTROL_LOCKED",
            format!(
                "Control is held by {} (~{:.0}s remaining{mode_note}): {}",
                lease.owner,
                remaining_s.ceil(),
                lease.reason
            ),
            Some(hint),
            serde_json::json!({
                "control_lock": Self::to_public(Some(lease), caller_key),
                "remaining_s": remaining_s,
                "mode": lease.mode,
            }),
        )
    }

    fn deny_not_held(method: &str) -> CoreError {
        CoreError::with_details(
            "CONTROL_LOCK_NOT_HELD",
            format!("Active control lock required before executing '{method}' (lock_policy=strict)."),
            Some(
                "Acquire the lock first with a descriptive reason so competing sessions know what task is using the device: `phone_control_lock(operation=\"acquire\", reason=\"...\")` (or `agent-iphone --allow-control lock acquire --reason \"...\"`), then release when finished."
                    .into(),
            ),
            serde_json::json!({ "method": method }),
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
                            let _ = self.bump_epoch_unlocked();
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
                CoreError::with_hint(
                    "INVALID_PARAMS",
                    "Provide a non-empty lock reason (1-512 characters) describing the task so competing sessions know why the device is locked.",
                    "Pass `--reason \"...\"` (CLI) or `reason=\"...\"` (MCP), e.g. `agent-iphone --allow-control lock acquire --reason \"...\"`.",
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
        self.change_with_process(operation, session_key, owner, reason, ttl, None)
    }

    /// Like [`Self::change`], optionally binding an acquired lease to a long-lived owner process
    /// (e.g. an MCP server) so crashed/killed processes are reclaimed immediately without waiting
    /// for full TTL expiry.
    pub fn change_with_process(
        &self,
        operation: &str,
        session_key: Option<&str>,
        owner: Option<&str>,
        reason: Option<&str>,
        ttl: Option<u64>,
        owner_process: Option<ProcessIdentity>,
    ) -> CoreResult<ControlLockResponse> {
        self.change_with_kind(
            operation,
            LeaseKind::Control,
            session_key,
            owner,
            reason,
            ttl,
            owner_process,
        )
    }

    /// Acquire, renew, release, or inspect either a shared [`LeaseKind::Read`] observation lease
    /// or an exclusive [`LeaseKind::Control`] mutation lease.
    ///
    /// - Multiple concurrent sessions may hold [`LeaseKind::Read`] leases simultaneously without
    ///   blocking each other (and without blocking or acquiring the exclusive control lease).
    /// - [`LeaseKind::Control`] remains strictly exclusive across competing writers.
    /// - Both kinds preserve the mandatory non-empty `reason` invariant on `acquire`.
    #[allow(clippy::too_many_arguments)]
    pub fn change_with_kind(
        &self,
        operation: &str,
        kind: LeaseKind,
        session_key: Option<&str>,
        owner: Option<&str>,
        reason: Option<&str>,
        ttl: Option<u64>,
        owner_process: Option<ProcessIdentity>,
    ) -> CoreResult<ControlLockResponse> {
        let op = operation.trim().to_ascii_lowercase();
        if op == "status" || op.is_empty() {
            return Ok(ControlLockResponse {
                ok: true,
                control_lock: self.status(session_key)?,
                read_leases: self.read_leases(session_key)?,
                keep_awake_active: None,
            });
        }
        if op != "acquire" && op != "release" {
            return Err(CoreError::coded(
                "INVALID_PARAMS",
                "Expected acquire, release, wait or status.",
            ));
        }

        if kind == LeaseKind::Read {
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
            gate.lock_exclusive()?;
            let res = (|| {
                let now = now_epoch_f64();
                let mut map = self.read_shared_leases_map()?;
                map.retain(|_, v| !Self::is_read_lease_expired(v, now));
                if op == "release" {
                    map.remove(&caller_hash);
                } else {
                    let (owner_str, reason_str, ttl_val) = acquire_meta.unwrap();
                    map.insert(
                        caller_hash.clone(),
                        StoredReadLease {
                            owner_key: caller_hash.clone(),
                            owner: owner_str,
                            reason: reason_str,
                            expires_at: now + ttl_val as f64,
                            owner_pid: owner_process.map(|p| p.pid),
                            owner_pid_start_ticks: owner_process.and_then(|p| p.start_ticks),
                        },
                    );
                }
                if map.is_empty() {
                    let _ = std::fs::remove_file(&self.read_leases_path);
                } else {
                    let payload = serde_json::to_vec(&map)?;
                    self.write_atomic_0600(&self.read_leases_path, &payload)?;
                }
                let mut readers: Vec<PublicLease> = map
                    .values()
                    .map(|l| PublicLease {
                        owner: l.owner.clone(),
                        reason: l.reason.clone(),
                        expires_at: l.expires_at,
                        mine: l.owner_key == caller_hash,
                        mode: LeaseMode::Explicit,
                        kind: LeaseKind::Read,
                    })
                    .collect();
                readers.sort_by(|a, b| a.owner.cmp(&b.owner));
                let active_control = self.read_lease()?.filter(|l| !self.is_lease_expired(l));
                Ok(ControlLockResponse {
                    ok: true,
                    control_lock: Self::to_public(active_control.as_ref(), Some(&caller_hash)),
                    read_leases: readers,
                    keep_awake_active: None,
                })
            })();
            let _ = FileExt::unlock(&gate);
            return res;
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
                let _ = self.bump_epoch_unlocked();
                lease = None;
                released_or_expired = true;
            }
            if let Some(ref existing) = lease {
                if existing.owner_key != caller_hash {
                    return Err(Self::deny(existing, Some(&caller_hash)));
                }
            }
            if op == "release" {
                let readers = self.read_leases(session_key).unwrap_or_default();
                if lease.is_none() {
                    // Idempotent release when no active lease is held: never bump `control_epoch`
                    // or disturb unrelated sessions.
                    return Ok(ControlLockResponse {
                        ok: true,
                        control_lock: None,
                        read_leases: readers,
                        keep_awake_active: None,
                    });
                }
                let _ = std::fs::remove_file(&self.state_path);
                self.clear_monotonic_deadline();
                let key = canonical_lock_key(&self.directory);
                monotonic_cache()
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .epoch_uses
                    .remove(&key);
                let _ = self.bump_epoch_unlocked();
                released_or_expired = true;
                return Ok(ControlLockResponse {
                    ok: true,
                    control_lock: None,
                    read_leases: readers,
                    keep_awake_active: None,
                });
            }

            let (owner_str, reason_str, ttl_val) = acquire_meta.unwrap();
            // Preserve `control_epoch` on same-owner renew / `Auto -> Explicit` upgrade so
            // pending lease-bound `ApprovalBroker` cards remain valid across upgrades.
            let epoch = match lease {
                Some(ref existing) if existing.owner_key == caller_hash => existing.control_epoch,
                _ => self.bump_epoch_unlocked()?,
            };
            let new_lease = StoredLease {
                owner_key: caller_hash.clone(),
                owner: owner_str,
                reason: reason_str,
                expires_at: now_epoch_f64() + ttl_val as f64,
                control_epoch: epoch,
                ttl_secs: Some(ttl_val),
                mode: LeaseMode::Explicit,
                kind: LeaseKind::Control,
                owner_pid: owner_process.map(|p| p.pid),
                owner_pid_start_ticks: owner_process.and_then(|p| p.start_ticks),
                max_expires_at: None,
            };
            let payload = serde_json::to_vec(&new_lease)?;
            self.write_atomic_0600(&self.state_path, &payload)?;
            self.record_monotonic_deadline(&new_lease, ttl_val);
            // Seamlessly promote if this session also held a shared Read lease.
            if let Ok(mut map) = self.read_shared_leases_map()
                && map.remove(&caller_hash).is_some()
            {
                let now = now_epoch_f64();
                map.retain(|_, v| !Self::is_read_lease_expired(v, now));
                if map.is_empty() {
                    let _ = std::fs::remove_file(&self.read_leases_path);
                } else if let Ok(p) = serde_json::to_vec(&map) {
                    let _ = self.write_atomic_0600(&self.read_leases_path, &p);
                }
            }
            let readers = self.read_leases(session_key).unwrap_or_default();
            Ok(ControlLockResponse {
                ok: true,
                control_lock: Self::to_public(Some(&new_lease), Some(&caller_hash)),
                read_leases: readers,
                keep_awake_active: Some(true),
            })
        })();

        let _ = FileExt::unlock(&gate);
        if released_or_expired && (op == "release" || result.is_err()) {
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
            read_leases: self.read_leases(None).unwrap_or_default(),
            keep_awake_active: None,
        })
    }

    /// Event-driven FIFO wait until the control lock is free (or already mine), with optional atomic acquire.
    pub async fn wait(&self, opts: &WaitLockOptions) -> CoreResult<ControlLockWaitResponse> {
        self.wait_with_process(opts, None).await
    }

    /// Like [`Self::wait`], binding any auto-acquired lease to `owner_process` for dead-PID reclamation.
    pub async fn wait_with_process(
        &self,
        opts: &WaitLockOptions,
        owner_process: Option<ProcessIdentity>,
    ) -> CoreResult<ControlLockWaitResponse> {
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
        let mut owner_exited = false;
        let mut previous_lock: Option<PublicLease> = None;
        let mut previous_deadline: Option<Instant> = None;

        loop {
            if let Ok(Some(raw_lease)) = self.read_lease() {
                if Self::is_lease_owner_dead(&raw_lease) {
                    saw_other_lock = true;
                    owner_exited = true;
                    let caller_hash = Self::normalize_caller_hash(opts.session_key.as_deref());
                    previous_lock = Self::to_public(Some(&raw_lease), caller_hash.as_deref());
                }
            }
            let mut lease = self.status(opts.session_key.as_deref())?;
            let elapsed = start.elapsed().as_secs_f64();

            if let Some(ref existing) = lease {
                if existing.mine {
                    if opts.auto_acquire {
                        let res = self.change_with_process(
                            "acquire",
                            opts.session_key.as_deref(),
                            opts.owner.as_deref(),
                            opts.reason.as_deref(),
                            opts.ttl,
                            owner_process,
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
                } else if owner_exited {
                    "owner_exited"
                } else if expired_now {
                    "expired"
                } else {
                    "released"
                };

                if opts.auto_acquire {
                    match self.change_with_process(
                        "acquire",
                        opts.session_key.as_deref(),
                        opts.owner.as_deref(),
                        opts.reason.as_deref(),
                        opts.ttl,
                        owner_process,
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
                            owner_exited = false;
                            was_expired = false;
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
                owner_exited = false;
                previous_lock = Some(cur.clone());
                let rem = self.public_lease_remaining_monotonic(cur);
                previous_deadline = Some(Instant::now() + rem);
                was_expired = rem.is_zero();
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

    /// Assert that `session_key` currently holds an active, live control lease.
    pub fn assert_owner(&self, session_key: Option<&str>, method: &str) -> CoreResult<PublicLease> {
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
        let caller_hash = hash_session_key(raw_key);
        let lease = self.status(Some(raw_key))?;
        match lease {
            Some(pub_lease) if pub_lease.mine => Ok(pub_lease),
            Some(_) => {
                if let Some(existing) = self.read_lease()? {
                    Err(Self::deny(&existing, Some(&caller_hash)))
                } else {
                    Err(Self::deny_not_held(method))
                }
            }
            None => Err(Self::deny_not_held(method)),
        }
    }

    /// Atomically admit a device call under the configured [`LockPolicy`]:
    /// - Rejects on active E-STOP or when another live session owns the lock (`CONTROL_LOCKED`).
    /// - Reclaims expired or dead-PID leases immediately under the exclusive file gate.
    /// - Under [`LockPolicy::Auto`] (when `allow_auto_acquire` and `session_key` are present),
    ///   atomically acquires a short sliding `LeaseMode::Auto` lease when free or slides/promotes
    ///   the caller's existing `Auto` lease (preserving `control_epoch`).
    /// - Under [`LockPolicy::Strict`], rejects unheld interactive/mutating calls with
    ///   `CONTROL_LOCK_NOT_HELD`.
    pub fn admit_or_auto_acquire(&self, req: &AutoAdmitRequest<'_>) -> CoreResult<AdmitOutcome> {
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
        if matches!(
            req.op_class,
            LockOpClass::PassiveRead | LockOpClass::LockControl
        ) {
            return Ok(AdmitOutcome::UnheldAdmitted);
        }

        // Shared `LeaseKind::Read` holders are admitted non-blockingly for read operations
        // without contending on or grabbing the exclusive `LeaseKind::Control` lease.
        if req.op_class == LockOpClass::InteractiveRead
            && self.has_active_read_lease(req.session_key)?
        {
            return Ok(AdmitOutcome::AlreadyHeld {
                mode: LeaseMode::Explicit,
                renewed: false,
                snapshot: None,
            });
        }

        let caller_hash = Self::normalize_caller_hash(req.session_key);
        let require_held = req.policy == LockPolicy::Strict
            || (req.op_class == LockOpClass::Secret && req.policy != LockPolicy::Advisory);
        // Fast path for Advisory mode, Strict mode, or read-only/anonymous callers that cannot mutate lease.json.
        let can_mutate_lease =
            req.policy == LockPolicy::Auto && req.allow_auto_acquire && caller_hash.is_some();
        if !can_mutate_lease {
            let lease = self.read_lease()?;
            if let Some(ref existing) = lease {
                if !self.is_lease_expired(existing) {
                    if caller_hash.as_deref() != Some(existing.owner_key.as_str()) {
                        return Err(Self::deny(existing, caller_hash.as_deref()));
                    }
                    self.record_epoch_use(existing.control_epoch, false);
                    return Ok(AdmitOutcome::AlreadyHeld {
                        mode: existing.mode,
                        renewed: false,
                        snapshot: None,
                    });
                }
                // Reclaim stale/dead lease cleanly and re-check the result to prevent TOCTOU
                // admission over a freshly acquired competing lease.
                if let Some(fresh) = self.status(req.session_key)? {
                    if !fresh.mine {
                        if let Some(reloaded) = self.read_lease()? {
                            return Err(Self::deny(&reloaded, caller_hash.as_deref()));
                        }
                        return Err(CoreError::coded(
                            "CONTROL_LOCKED",
                            format!("Control is held by {}: {}", fresh.owner, fresh.reason),
                        ));
                    }
                    if let Some(reloaded) = self.read_lease()? {
                        self.record_epoch_use(reloaded.control_epoch, false);
                    }
                    return Ok(AdmitOutcome::AlreadyHeld {
                        mode: fresh.mode,
                        renewed: false,
                        snapshot: None,
                    });
                }
            }
            if require_held {
                return Err(Self::deny_not_held(req.reason_hint));
            }
            return Ok(AdmitOutcome::UnheldAdmitted);
        }

        let caller_hash = caller_hash.expect("checked is_some above");
        let (read_ttl, control_ttl) = resolved_auto_ttls();
        let desired_ttl = match req.ttl_override {
            Some(v) => v.clamp(MIN_AUTO_LOCK_TTL, MAX_AUTO_LOCK_TTL),
            None => match req.op_class {
                LockOpClass::InteractiveRead => read_ttl,
                _ => control_ttl,
            },
        };

        let gate = self.open_gate()?;
        gate.lock_exclusive()?;

        let mut reclaimed_stale = false;
        let result = (|| {
            let mut lease = self.read_lease()?;
            let mut previous_snap: Option<crate::trajectory::TrajectoryLockSnapshot> = None;
            if lease.as_ref().is_some_and(|l| self.is_lease_expired(l)) {
                previous_snap = lease.as_ref().map(Self::stored_to_trajectory_snapshot);
                let _ = std::fs::remove_file(&self.state_path);
                self.clear_monotonic_deadline();
                let _ = self.bump_epoch_unlocked();
                lease = None;
                reclaimed_stale = true;
            }

            if let Some(existing) = lease {
                if existing.owner_key != caller_hash {
                    return Err(Self::deny(&existing, Some(&caller_hash)));
                }
                self.record_epoch_use(existing.control_epoch, false);
                if existing.mode == LeaseMode::Auto {
                    let now = now_epoch_f64();
                    let cap = existing
                        .max_expires_at
                        .unwrap_or(now + MAX_AUTO_LEASE_LIFETIME as f64);
                    let target_exp = (now + desired_ttl as f64).min(cap);
                    if target_exp > existing.expires_at + 0.5
                        || (req.owner_process.is_some() && existing.owner_pid.is_none())
                    {
                        let new_exp = existing.expires_at.max(target_exp);
                        let new_ttl_secs = ((new_exp - now).ceil().max(1.0)) as u64;
                        let updated = StoredLease {
                            expires_at: new_exp,
                            ttl_secs: Some(new_ttl_secs),
                            owner_pid: req.owner_process.map(|p| p.pid).or(existing.owner_pid),
                            owner_pid_start_ticks: req
                                .owner_process
                                .and_then(|p| p.start_ticks)
                                .or(existing.owner_pid_start_ticks),
                            max_expires_at: Some(cap),
                            ..existing
                        };
                        let payload = serde_json::to_vec(&updated)?;
                        self.write_atomic_0600(&self.state_path, &payload)?;
                        self.record_monotonic_deadline(&updated, new_ttl_secs);
                        let renewed_snap = Self::stored_to_trajectory_snapshot(&updated);
                        return Ok(AdmitOutcome::AlreadyHeld {
                            mode: LeaseMode::Auto,
                            renewed: true,
                            snapshot: Some(renewed_snap),
                        });
                    }
                }
                return Ok(AdmitOutcome::AlreadyHeld {
                    mode: existing.mode,
                    renewed: false,
                    snapshot: None,
                });
            }

            if req.op_class == LockOpClass::Secret {
                return Err(Self::deny_not_held(req.reason_hint));
            }

            let now = now_epoch_f64();
            let epoch = self.bump_epoch_unlocked()?;
            let owner_str = req
                .owner_hint
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|s| s.chars().take(128).collect::<String>())
                .unwrap_or_else(|| match req.owner_process {
                    Some(p) => format!("mcp-pid-{}", p.pid),
                    None => format!("session-{}", &caller_hash[..10]),
                });
            let reason_str: String = format!("auto:{}", req.reason_hint.trim())
                .chars()
                .take(512)
                .collect();
            let new_lease = StoredLease {
                owner_key: caller_hash.clone(),
                owner: owner_str,
                reason: reason_str,
                expires_at: now + desired_ttl as f64,
                control_epoch: epoch,
                ttl_secs: Some(desired_ttl),
                mode: LeaseMode::Auto,
                kind: LeaseKind::Control,
                owner_pid: req.owner_process.map(|p| p.pid),
                owner_pid_start_ticks: req.owner_process.and_then(|p| p.start_ticks),
                max_expires_at: Some(now + MAX_AUTO_LEASE_LIFETIME as f64),
            };
            let payload = serde_json::to_vec(&new_lease)?;
            self.write_atomic_0600(&self.state_path, &payload)?;
            self.record_monotonic_deadline(&new_lease, desired_ttl);
            self.record_epoch_use(epoch, true);
            let snapshot = Self::stored_to_trajectory_snapshot(&new_lease);
            Ok(AdmitOutcome::AutoAcquired {
                snapshot,
                previous: previous_snap,
            })
        })();

        let _ = FileExt::unlock(&gate);
        if reclaimed_stale && result.is_err() {
            LockCoordinator::global().notify_next(&self.directory);
        }
        result
    }

    fn record_epoch_use(&self, epoch: u64, reset: bool) {
        let key = canonical_lock_key(&self.directory);
        let mut cache = monotonic_cache().lock().unwrap_or_else(|e| e.into_inner());
        if reset {
            cache.epoch_uses.insert(key, (epoch, 1));
        } else {
            let entry = cache.epoch_uses.entry(key).or_insert((epoch, 0));
            if entry.0 == epoch {
                entry.1 = entry.1.saturating_add(1);
            } else {
                *entry = (epoch, 1);
            }
        }
    }

    /// Atomically roll back a freshly auto-acquired lease **only** if it is still held by
    /// `session_key`, has `mode == LeaseMode::Auto`, matches `expected_epoch`, and no second
    /// concurrent/follow-up call has entered `expected_epoch`.
    ///
    /// Used to avoid leaving an orphaned auto-lease behind when the very first call that
    /// triggered auto-acquire fails pre-execution validation/policy/approval checks.
    pub fn rollback_auto_lease(&self, session_key: &str, expected_epoch: u64) -> CoreResult<bool> {
        let Some(caller_hash) = Self::normalize_caller_hash(Some(session_key)) else {
            return Ok(false);
        };
        let gate = self.open_gate()?;
        gate.lock_exclusive()?;
        let mut released = false;
        let result = (|| -> CoreResult<bool> {
            let key = canonical_lock_key(&self.directory);
            let sole_caller = monotonic_cache()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .epoch_uses
                .get(&key)
                .copied()
                == Some((expected_epoch, 1));
            if !sole_caller {
                return Ok(false);
            }
            let Some(existing) = self.read_lease()? else {
                return Ok(false);
            };
            if existing.owner_key == caller_hash
                && existing.mode == LeaseMode::Auto
                && existing.control_epoch == expected_epoch
            {
                let _ = std::fs::remove_file(&self.state_path);
                self.clear_monotonic_deadline();
                monotonic_cache()
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .epoch_uses
                    .remove(&key);
                let _ = self.bump_epoch_unlocked();
                released = true;
                return Ok(true);
            }
            Ok(false)
        })();
        let _ = FileExt::unlock(&gate);
        if released {
            LockCoordinator::global().notify_next(&self.directory);
        }
        result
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

    #[test]
    fn auto_lease_read_promotes_to_control_blocks_competitor_and_upgrades_to_explicit() {
        let tmp = tempfile::tempdir().unwrap();
        let lock = ControlLock::in_dir(tmp.path().join("ctl-auto"));

        // 1. First interactive read auto-acquires a short read lease.
        let out1 = lock
            .admit_or_auto_acquire(&AutoAdmitRequest {
                policy: LockPolicy::Auto,
                op_class: LockOpClass::InteractiveRead,
                allow_auto_acquire: true,
                session_key: Some("sess-A"),
                owner_hint: Some("agent-A"),
                reason_hint: "observe",
                owner_process: Some(current_process_identity()),
                ttl_override: None,
            })
            .unwrap();
        let epoch1 = match out1 {
            AdmitOutcome::AutoAcquired { snapshot, previous } => {
                assert!(previous.is_none());
                assert_eq!(snapshot.owner, "agent-A");
                assert_eq!(snapshot.reason, "auto:observe");
                snapshot.control_epoch
            }
            other => panic!("expected AutoAcquired, got {other:?}"),
        };
        let status_a = lock.status(Some("sess-A")).unwrap().unwrap();
        assert!(status_a.mine);
        assert_eq!(status_a.mode, LeaseMode::Auto);

        // 2. Competing session B is immediately blocked with CONTROL_LOCKED.
        let err_b = lock
            .admit_or_auto_acquire(&AutoAdmitRequest {
                policy: LockPolicy::Auto,
                op_class: LockOpClass::InteractiveRead,
                allow_auto_acquire: true,
                session_key: Some("sess-B"),
                owner_hint: Some("agent-B"),
                reason_hint: "observe",
                owner_process: Some(current_process_identity()),
                ttl_override: None,
            })
            .unwrap_err();
        assert_eq!(err_b.code(), "CONTROL_LOCKED");
        assert!(err_b.to_string().contains("auto sliding lease"));

        // 3. Same owner mutating call promotes sliding TTL from read (25s) to control (60s)
        //    while preserving control_epoch.
        let out2 = lock
            .admit_or_auto_acquire(&AutoAdmitRequest {
                policy: LockPolicy::Auto,
                op_class: LockOpClass::Mutating,
                allow_auto_acquire: true,
                session_key: Some("sess-A"),
                owner_hint: Some("agent-A"),
                reason_hint: "act",
                owner_process: Some(current_process_identity()),
                ttl_override: None,
            })
            .unwrap();
        assert!(matches!(
            out2,
            AdmitOutcome::AlreadyHeld {
                mode: LeaseMode::Auto,
                renewed: true,
                snapshot: Some(_),
            }
        ));
        assert_eq!(lock.control_epoch().unwrap(), epoch1);

        // 4. Explicit acquire by same owner seamlessly upgrades Auto -> Explicit.
        let explicit = lock
            .change_with_process(
                "acquire",
                Some("sess-A"),
                Some("agent-A-explicit"),
                Some("long flow"),
                Some(300),
                Some(current_process_identity()),
            )
            .unwrap();
        let pub_exp = explicit.control_lock.unwrap();
        assert_eq!(pub_exp.mode, LeaseMode::Explicit);
        assert_eq!(pub_exp.owner, "agent-A-explicit");
        // Same-owner Auto -> Explicit upgrade preserves control_epoch so pending approval cards stay valid.
        assert_eq!(lock.control_epoch().unwrap(), epoch1);
    }

    #[test]
    fn strict_policy_rejects_unheld_and_read_only_never_auto_acquires() {
        let tmp = tempfile::tempdir().unwrap();
        let lock = ControlLock::in_dir(tmp.path().join("ctl-strict"));

        // Passive reads always pass even in Strict mode.
        let passive = lock
            .admit_or_auto_acquire(&AutoAdmitRequest {
                policy: LockPolicy::Strict,
                op_class: LockOpClass::PassiveRead,
                allow_auto_acquire: true,
                session_key: Some("sess-A"),
                owner_hint: None,
                reason_hint: "status",
                owner_process: None,
                ttl_override: None,
            })
            .unwrap();
        assert!(matches!(passive, AdmitOutcome::UnheldAdmitted));

        // Interactive read in Strict mode fails with CONTROL_LOCK_NOT_HELD.
        let strict_err = lock
            .admit_or_auto_acquire(&AutoAdmitRequest {
                policy: LockPolicy::Strict,
                op_class: LockOpClass::InteractiveRead,
                allow_auto_acquire: true,
                session_key: Some("sess-A"),
                owner_hint: None,
                reason_hint: "observe",
                owner_process: None,
                ttl_override: None,
            })
            .unwrap_err();
        assert_eq!(strict_err.code(), "CONTROL_LOCK_NOT_HELD");
        assert!(lock.status(Some("sess-A")).unwrap().is_none());

        // Read-only (allow_auto_acquire = false) under Auto never mutates lease.json.
        let ro = lock
            .admit_or_auto_acquire(&AutoAdmitRequest {
                policy: LockPolicy::Auto,
                op_class: LockOpClass::InteractiveRead,
                allow_auto_acquire: false,
                session_key: Some("sess-A"),
                owner_hint: None,
                reason_hint: "observe",
                owner_process: None,
                ttl_override: None,
            })
            .unwrap();
        assert!(matches!(ro, AdmitOutcome::UnheldAdmitted));
        assert!(lock.status(Some("sess-A")).unwrap().is_none());
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn dead_owner_pid_is_reclaimed_immediately_with_owner_exited() {
        let tmp = tempfile::tempdir().unwrap();
        let lock = ControlLock::in_dir(tmp.path().join("ctl-dead-pid"));

        // Use current PID with a deliberately mismatched start_ticks to simulate PID reuse
        // (and dead original owner) cleanly without spawning or killing real processes.
        let cur = current_process_identity();
        let stale_proc = ProcessIdentity {
            pid: cur.pid,
            start_ticks: Some(cur.start_ticks.unwrap_or(1).wrapping_add(99_999)),
        };
        assert!(is_process_dead(stale_proc.pid, stale_proc.start_ticks));

        lock.change_with_process(
            "acquire",
            Some("sess-dead"),
            Some("crashed-mcp"),
            Some("abandoned"),
            Some(600),
            Some(stale_proc),
        )
        .unwrap();

        // Wait immediately reclaims the dead-owner lease and reports owner_exited.
        let waited = lock
            .wait_with_process(
                &WaitLockOptions {
                    session_key: Some("sess-live".into()),
                    owner: Some("live-mcp".into()),
                    reason: Some("takeover".into()),
                    ttl: Some(60),
                    auto_acquire: true,
                    timeout: Some(2.0),
                    interval: Some(0.1),
                },
                Some(cur),
            )
            .await
            .unwrap();
        assert!(waited.ok && waited.acquired);
        assert_eq!(waited.release_reason.as_deref(), Some("owner_exited"));
        assert_eq!(waited.previous_lock.unwrap().owner, "crashed-mcp");
        assert_eq!(waited.control_lock.unwrap().owner, "live-mcp");
    }

    #[test]
    fn auto_lease_respects_max_lifetime_ceiling() {
        let tmp = tempfile::tempdir().unwrap();
        let lock = ControlLock::in_dir(tmp.path().join("ctl-cap"));

        let out = lock
            .admit_or_auto_acquire(&AutoAdmitRequest {
                policy: LockPolicy::Auto,
                op_class: LockOpClass::Mutating,
                allow_auto_acquire: true,
                session_key: Some("sess-A"),
                owner_hint: Some("agent-A"),
                reason_hint: "act",
                owner_process: None,
                ttl_override: Some(30),
            })
            .unwrap();
        assert!(matches!(out, AdmitOutcome::AutoAcquired { .. }));

        // Clamp max_expires_at to current expires_at to verify sliding stops at the ceiling.
        let mut raw = lock.read_lease().unwrap().unwrap();
        raw.max_expires_at = Some(raw.expires_at);
        let payload = serde_json::to_vec(&raw).unwrap();
        lock.write_atomic_0600(&lock.state_path, &payload).unwrap();

        let next = lock
            .admit_or_auto_acquire(&AutoAdmitRequest {
                policy: LockPolicy::Auto,
                op_class: LockOpClass::Mutating,
                allow_auto_acquire: true,
                session_key: Some("sess-A"),
                owner_hint: Some("agent-A"),
                reason_hint: "act",
                owner_process: None,
                ttl_override: Some(120),
            })
            .unwrap();
        assert!(matches!(
            next,
            AdmitOutcome::AlreadyHeld {
                mode: LeaseMode::Auto,
                renewed: false,
                ..
            }
        ));
    }

    #[test]
    fn review_regression_secret_epoch_preservation_strictness_and_rollback_safety() {
        let tmp = tempfile::tempdir().unwrap();
        let lock = ControlLock::in_dir(tmp.path().join("ctl-review"));

        // #7: Policy composition is monotonic (strictest wins).
        assert_eq!(
            LockPolicy::Auto.max_strictness(LockPolicy::Advisory),
            LockPolicy::Auto
        );
        assert_eq!(
            LockPolicy::Auto.max_strictness(LockPolicy::Strict),
            LockPolicy::Strict
        );
        assert_eq!(
            LockPolicy::Strict.max_strictness(LockPolicy::Auto),
            LockPolicy::Strict
        );

        // #4: Secret operations never cold-auto-acquire even under Auto.
        let secret_err = lock
            .admit_or_auto_acquire(&AutoAdmitRequest {
                policy: LockPolicy::Auto,
                op_class: LockOpClass::Secret,
                allow_auto_acquire: true,
                session_key: Some("sess-sec"),
                owner_hint: Some("agent"),
                reason_hint: "fill_secret",
                owner_process: None,
                ttl_override: None,
            })
            .unwrap_err();
        assert_eq!(secret_err.code(), "CONTROL_LOCK_NOT_HELD");
        assert!(lock.status(None).unwrap().is_none());

        // #8: Releasing an absent lock is an idempotent no-op (no epoch bump).
        let epoch_before = lock.control_epoch().unwrap();
        let rel = lock
            .change_with_process("release", Some("sess-ro"), None, None, None, None)
            .unwrap();
        assert!(rel.ok);
        assert!(rel.control_lock.is_none());
        assert_eq!(lock.control_epoch().unwrap(), epoch_before);

        // #6: Concurrent/follow-up call in the same auto-acquired epoch blocks rollback.
        let first = lock
            .admit_or_auto_acquire(&AutoAdmitRequest {
                policy: LockPolicy::Auto,
                op_class: LockOpClass::InteractiveRead,
                allow_auto_acquire: true,
                session_key: Some("sess-A"),
                owner_hint: Some("agent-A"),
                reason_hint: "observe",
                owner_process: None,
                ttl_override: Some(30),
            })
            .unwrap();
        let snap = match first {
            AdmitOutcome::AutoAcquired { snapshot, .. } => snapshot,
            other => panic!("expected AutoAcquired, got {other:?}"),
        };
        let second = lock
            .admit_or_auto_acquire(&AutoAdmitRequest {
                policy: LockPolicy::Auto,
                op_class: LockOpClass::InteractiveRead,
                allow_auto_acquire: true,
                session_key: Some("sess-A"),
                owner_hint: Some("agent-A"),
                reason_hint: "read",
                owner_process: None,
                ttl_override: Some(30),
            })
            .unwrap();
        assert!(matches!(second, AdmitOutcome::AlreadyHeld { .. }));
        assert!(
            !lock
                .rollback_auto_lease("sess-A", snap.control_epoch)
                .unwrap(),
            "rollback must refuse once a second call entered the epoch"
        );
        assert!(lock.status(None).unwrap().is_some());

        // #13: Same-owner Auto -> Explicit upgrade preserves control_epoch (keeps approval bindings valid).
        let upgraded = lock
            .change_with_process(
                "acquire",
                Some("sess-A"),
                Some("agent-A"),
                Some("upgrade"),
                Some(300),
                None,
            )
            .unwrap();
        let upgraded_lock = upgraded.control_lock.unwrap();
        assert_eq!(upgraded_lock.mode, LeaseMode::Explicit);
        assert_eq!(
            lock.read_lease().unwrap().unwrap().control_epoch,
            snap.control_epoch
        );
    }

    #[test]
    fn cli_session_identity_precedence_wrapper_skip_and_peer_verification() {
        let anchor = ProcessIdentity {
            pid: 4242,
            start_ticks: Some(987654),
        };

        // 1. Explicit --session always wins with owner_process=None.
        let id = resolve_cli_session_identity_with_inputs(
            Some("my-explicit"),
            |_| Some("ignored".into()),
            || Some((anchor, "hermes".into())),
            9999,
        );
        assert_eq!(id.session_key, "my-explicit");
        assert!(id.explicit);
        assert!(id.owner_process.is_none());

        // 2. AGENT_IPHONE_SESSION env wins over harness session env vars.
        let id = resolve_cli_session_identity_with_inputs(
            None,
            |k| match k {
                SESSION_ENV => Some("env-session-1".into()),
                "HERMES_SESSION_ID" => Some("hermes-abc".into()),
                _ => None,
            },
            || Some((anchor, "hermes".into())),
            9999,
        );
        assert_eq!(id.session_key, "env-session-1");
        assert!(id.explicit);
        assert!(id.owner_process.is_none());

        // 3. Harness session env vars isolate distinct agent threads cleanly.
        let hermes = resolve_cli_session_identity_with_inputs(
            None,
            |k| (k == "HERMES_SESSION_ID").then(|| "sess_42".into()),
            || Some((anchor, "hermes".into())),
            9999,
        );
        assert_eq!(hermes.session_key, "cli-hermes-sess_42");
        assert_eq!(hermes.owner_hint.as_deref(), Some("cli:hermes"));
        assert!(!hermes.explicit);
        assert!(hermes.owner_process.is_none());

        let t3 = resolve_cli_session_identity_with_inputs(
            None,
            |k| (k == "T3CODE_THREAD_ID").then(|| "thr-123".into()),
            || Some((anchor, "node".into())),
            9999,
        );
        assert_eq!(t3.session_key, "cli-t3-thr-123");
        assert_eq!(t3.owner_hint.as_deref(), Some("cli:t3"));

        let tmux = resolve_cli_session_identity_with_inputs(
            None,
            |k| match k {
                "TMUX_PANE" => Some("%7".into()),
                "TMUX" => Some("/tmp/tmux-1000/default,555,0".into()),
                _ => None,
            },
            || Some((anchor, "bash".into())),
            9999,
        );
        assert_eq!(tmux.session_key, "cli-tmux-555--7");
        assert_eq!(tmux.owner_hint.as_deref(), Some("cli:tmux"));

        // 4. Ancestor process fallback binds session_key AND owner_process to stable anchor.
        let proc_id = resolve_cli_session_identity_with_inputs(
            None,
            |_| None,
            || Some((anchor, "hermes".into())),
            9999,
        );
        assert_eq!(proc_id.session_key, "cli-proc-4242-987654");
        assert_eq!(proc_id.owner_hint.as_deref(), Some("cli:hermes-4242"));
        assert_eq!(proc_id.owner_process, Some(anchor));

        // 5. Ephemeral wrapper shells (`bash -c`, `sh -lc`, `timeout`, `env`) are skipped,
        //    whereas interactive shells (`bash` with no `-c`) and agent processes (`hermes`) anchor.
        assert!(is_ephemeral_cli_wrapper(
            "bash",
            &[
                "/usr/bin/bash".into(),
                "-c".into(),
                "agent-iphone tap".into()
            ]
        ));
        assert!(is_ephemeral_cli_wrapper(
            "sh",
            &["/bin/sh".into(), "-lc".into(), "echo hi".into()]
        ));
        assert!(is_ephemeral_cli_wrapper("env", &["env".into()]));
        assert!(!is_ephemeral_cli_wrapper("bash", &["-bash".into()]));
        assert!(!is_ephemeral_cli_wrapper(
            "hermes",
            &["python3".into(), "-I".into(), "-c".into(), "run()".into()]
        ));

        // 6. Kernel peer verification rejects spoofed PIDs and verifies our own ancestor on Linux.
        assert!(verify_cli_proc_owner_for_peer(std::process::id(), "cli-proc-999999-1").is_none());
        #[cfg(target_os = "linux")]
        if let Some((self_anchor, _)) = resolve_anchor_process_for_pid(std::process::id()) {
            let valid_key = format!(
                "cli-proc-{}-{}",
                self_anchor.pid,
                self_anchor.start_ticks.unwrap_or(0)
            );
            assert_eq!(
                verify_cli_proc_owner_for_peer(std::process::id(), &valid_key),
                Some(self_anchor)
            );
        }
    }

    #[test]
    fn poisoned_waiter_mutex_recovers_without_panicking() {
        let tmp = tempfile::tempdir().unwrap();
        let coord = Arc::new(LockCoordinator {
            waiters: Mutex::new(HashMap::new()),
        });
        let coord_clone = Arc::clone(&coord);
        let _ = std::thread::spawn(move || {
            let _guard = coord_clone.waiters.lock().unwrap();
            panic!("intentional mutex poison for I-P0-5 test");
        })
        .join();
        assert!(coord.waiters.is_poisoned());
        // Must recover via into_inner() rather than panicking across all coordinator ops.
        let waiter = Arc::new(LockWaiter::new());
        coord.register(tmp.path(), Arc::clone(&waiter));
        assert!(coord.has_waiters(tmp.path()));
        assert!(coord.is_head(tmp.path(), &waiter));
        coord.notify_next(tmp.path());
        coord.unregister(tmp.path(), &waiter);
        assert!(!coord.has_waiters(tmp.path()));
    }

    #[test]
    fn read_vs_control_lease_split_allows_concurrent_readers_and_exclusive_writer() {
        let tmp = tempfile::tempdir().unwrap();
        let lock = ControlLock::in_dir(tmp.path().join("ctl-rw"));

        // Mandatory reason invariant applies to LeaseKind::Read too.
        let missing_reason = lock
            .change_with_kind(
                "acquire",
                LeaseKind::Read,
                Some("reader-1"),
                Some("obs-1"),
                None,
                Some(60),
                None,
            )
            .unwrap_err();
        assert_eq!(missing_reason.code(), "INVALID_PARAMS");

        // Two concurrent readers acquire shared Read leases without blocking each other.
        let r1 = lock
            .change_with_kind(
                "acquire",
                LeaseKind::Read,
                Some("reader-1"),
                Some("obs-1"),
                Some("watch screen"),
                Some(60),
                None,
            )
            .unwrap();
        assert_eq!(r1.read_leases.len(), 1);
        assert_eq!(r1.read_leases[0].kind, LeaseKind::Read);

        let r2 = lock
            .change_with_kind(
                "acquire",
                LeaseKind::Read,
                Some("reader-2"),
                Some("obs-2"),
                Some("audit tree"),
                Some(60),
                None,
            )
            .unwrap();
        assert_eq!(r2.read_leases.len(), 2);

        // Both readers are admitted for InteractiveRead even under Strict policy.
        for sk in ["reader-1", "reader-2"] {
            let res = lock
                .admit_or_auto_acquire(&AutoAdmitRequest {
                    policy: LockPolicy::Strict,
                    op_class: LockOpClass::InteractiveRead,
                    allow_auto_acquire: true,
                    session_key: Some(sk),
                    owner_hint: None,
                    reason_hint: "read",
                    owner_process: None,
                    ttl_override: None,
                })
                .unwrap();
            assert!(matches!(res, AdmitOutcome::AlreadyHeld { .. }));
        }

        // Neither reader can perform a Mutating op in Strict mode without Control lease.
        let err = lock
            .admit_or_auto_acquire(&AutoAdmitRequest {
                policy: LockPolicy::Strict,
                op_class: LockOpClass::Mutating,
                allow_auto_acquire: true,
                session_key: Some("reader-1"),
                owner_hint: None,
                reason_hint: "act",
                owner_process: None,
                ttl_override: None,
            })
            .unwrap_err();
        assert_eq!(err.code(), "CONTROL_LOCK_NOT_HELD");

        // Writer acquires exclusive Control lease; competing writer is blocked with CONTROL_LOCKED,
        // while existing shared Read lease holder remains admitted for InteractiveRead.
        let w1 = lock
            .change_with_kind(
                "acquire",
                LeaseKind::Control,
                Some("writer-1"),
                Some("ctl-1"),
                Some("perform checkout"),
                Some(60),
                None,
            )
            .unwrap();
        assert_eq!(w1.control_lock.as_ref().unwrap().kind, LeaseKind::Control);

        let w2_err = lock
            .change_with_kind(
                "acquire",
                LeaseKind::Control,
                Some("writer-2"),
                Some("ctl-2"),
                Some("competing write"),
                Some(60),
                None,
            )
            .unwrap_err();
        assert_eq!(w2_err.code(), "CONTROL_LOCKED");

        // Shared reader still passes InteractiveRead while writer holds exclusive Control lease.
        assert!(
            lock.admit_or_auto_acquire(&AutoAdmitRequest {
                policy: LockPolicy::Auto,
                op_class: LockOpClass::InteractiveRead,
                allow_auto_acquire: true,
                session_key: Some("reader-2"),
                owner_hint: None,
                reason_hint: "read",
                owner_process: None,
                ttl_override: None,
            })
            .is_ok()
        );

        // Releasing a Read lease removes only that reader without disturbing Control lease.
        let rel = lock
            .change_with_kind(
                "release",
                LeaseKind::Read,
                Some("reader-1"),
                None,
                None,
                None,
                None,
            )
            .unwrap();
        assert_eq!(rel.read_leases.len(), 1);
        assert!(rel.control_lock.is_some());
    }

    #[test]
    fn cooperative_human_auto_yield_detects_foreground_drift_and_is_non_latching() {
        let state = HumanYieldState::new(500);
        state.record_agent_foreground(Some("com.apple.Preferences"));

        // Same foreground does not yield
        assert!(
            state
                .detect_external_foreground_change(Some("com.apple.Preferences"), false)
                .is_none()
        );

        // Unexpected human foreground change triggers structured HUMAN_YIELDED notice
        let notice = state
            .detect_external_foreground_change(Some("com.apple.MobileSMS"), true)
            .expect("expected cooperative yield");
        assert_eq!(notice.code, "HUMAN_YIELDED");
        assert_eq!(
            notice.previous_foreground.as_deref(),
            Some("com.apple.Preferences")
        );
        assert_eq!(
            notice.observed_foreground.as_deref(),
            Some("com.apple.MobileSMS")
        );
        assert!(notice.repl_wiped);
        assert!(state.active_notice().is_some());
        assert_eq!(state.yield_count(), 1);

        // Explicit signal increments yield count and stays non-latching once acknowledged
        let sig =
            state.signal_human_interaction("physical touch", Some("com.apple.mobilesafari"), true);
        assert_eq!(sig.code, "HUMAN_YIELDED");
        assert_eq!(state.yield_count(), 2);

        state.acknowledge_foreground(Some("com.apple.mobilesafari"));
        assert!(state.active_notice().is_none());
    }

    #[test]
    fn ephemeral_cli_wrapper_handles_combined_short_shell_flags() {
        let mk =
            |items: &[&str]| -> Vec<String> { items.iter().map(|s| (*s).to_string()).collect() };
        assert!(is_ephemeral_cli_wrapper(
            "bash",
            &mk(&["bash", "-ce", "agent-iphone status"])
        ));
        assert!(is_ephemeral_cli_wrapper(
            "sh",
            &mk(&["sh", "-cu", "agent-iphone read"])
        ));
        assert!(is_ephemeral_cli_wrapper(
            "zsh",
            &mk(&["zsh", "-lc", "agent-iphone observe"])
        ));
        assert!(!is_ephemeral_cli_wrapper("bash", &mk(&["bash", "-l"])));
    }
}

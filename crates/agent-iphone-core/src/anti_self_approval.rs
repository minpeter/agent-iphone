//! Process-tree anti-self-approval guard (`#1b`).
//!
//! Blocks an autonomous agent process from spawning a child shell or helper CLI
//! to self-approve an approval card or self-resume after human takeover:
//! - Walks the OS process ancestry chain (`/proc/<pid>/stat` on Linux, safe fallback on other OSes)
//! - Compares caller PID & ancestors against an explicit `agent_pid` or `AGENT_IPHONE_AGENT_PID`
//! - Also honors the inherited `AGENT_IPHONE_AGENT_PROCESS` marker environment variable so
//!   child shells spawned on non-Linux hosts cannot bypass the check.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::{CoreError, CoreResult};
use crate::lifecycle::now_epoch_ms;

/// Environment variable storing the agent host PID whose descendants must not self-approve/resume.
pub const AGENT_PID_ENV: &str = "AGENT_IPHONE_AGENT_PID";

/// Inherited boolean marker environment variable indicating the process runs inside an agent subtree.
pub const AGENT_PROCESS_MARKER_ENV: &str = "AGENT_IPHONE_AGENT_PROCESS";

/// Explicit Claude-Code-style opt-in flag required when an AI agent or non-interactive caller
/// intentionally latches a persistent human-only stop (`stop` / `pause` / `estop`).
pub const DANGEROUSLY_ALLOW_AGENT_STOP_FLAG: &str = "--dangerously-allow-agent-stop";

/// Policy error code returned when an agent or non-interactive caller attempts to latch a
/// persistent manual stop without [`DANGEROUSLY_ALLOW_AGENT_STOP_FLAG`].
pub const AGENT_STOP_CONFIRMATION_REQUIRED_CODE: &str = "AGENT_STOP_CONFIRMATION_REQUIRED";

/// Environment variable names indicating the current process runs inside an AI agent / MCP host.
pub const AGENT_ENV_MARKERS: &[&str] = &[
    AGENT_PROCESS_MARKER_ENV,
    AGENT_PID_ENV,
    "CLAUDECODE",
    "CLAUDE_CODE_ENTRYPOINT",
    "CODEX_CI",
    "CODEX_SANDBOX",
    "CODEX_THREAD_ID",
    "CURSOR_AGENT",
    "ANTIGRAVITY_AGENT",
    "ANTIGRAVITY_CONVERSATION_ID",
    "T3CODE_THREAD_ID",
    "T3_ACP_MCP_ENDPOINT",
    "HERMES_AGENT",
    "HERMES_SESSION_ID",
    "HERMES_SESSION_PLATFORM",
    "OPENCLAW_AGENT",
    "OPENCODE",
    "MCP_SERVER",
];

/// Executable / process-name markers indicating an AI agent or MCP server ancestor.
pub const AGENT_ANCESTOR_PATTERNS: &[&str] = &[
    "agent-iphone-mcp",
    "claude",
    "codex",
    "cursor-agent",
    "antigravity",
    "agy",
    "t3-code",
    "openclaw",
    "opencode",
    "windsurf",
    "cline",
    "aider",
    "gemini",
    "copilot",
    "hermes",
    "hermes_cli",
];

/// Structured detection result identifying why the current invocation looks like an AI agent
/// or non-interactive shell rather than a local human operator terminal.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentCallerDetection {
    /// Signal category: `"env_marker"` | `"ancestor_process"` | `"non_interactive_tty"`.
    pub signal: String,
    /// Human-readable summary of why an agent/non-interactive caller was detected.
    pub reason: String,
    /// Optional matched marker name, ancestor command, or TTY detail.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// Filename inside `<runtime_dir>` persisting live MCP/agent host PIDs (`0600`) so `env -i`
/// subprocesses spawned by an agent cannot bypass anti-self-approval.
pub const ACTIVE_AGENT_PIDS_FILENAME: &str = "active_agent_pids.json";

/// Maximum ancestor hops walked to prevent cycles or runaway traversal.
const MAX_LINEAGE_DEPTH: usize = 64;

/// Process lineage snapshot starting at `pid` and walking toward PID 1.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProcessLineage {
    pub pid: u32,
    pub ancestors: Vec<u32>,
}

/// Parse `ppid` from Linux `/proc/<pid>/stat` contents.
///
/// Per `proc(5)`, the format is `pid (comm) state ppid ...` where `comm` may contain
/// spaces or nested parentheses, so we locate the **last** `')'` before parsing `state` and `ppid`.
pub fn parse_linux_proc_stat_ppid(stat_contents: &str) -> Option<u32> {
    let close_paren = stat_contents.rfind(')')?;
    let after_comm = stat_contents.get(close_paren + 1..)?.trim_start();
    let mut parts = after_comm.split_whitespace();
    let _state = parts.next()?;
    let ppid_str = parts.next()?;
    ppid_str.parse::<u32>().ok()
}

/// Parse a single row of macOS `/bin/ps -o ppid=,pgid=,comm= -p <pid>` output into
/// `(ppid, pgid, comm_basename)` with zero `unsafe` code.
///
/// Uses POSIX `pgid=` (decimal process-group leader PID) rather than XNU `sess=`
/// (which prints a kernel pointer hex value or `0` on macOS).
pub fn parse_macos_ps_row(output: &str) -> Option<(u32, Option<u32>, String)> {
    for line in output.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let ppid_end = trimmed.find(char::is_whitespace)?;
        let ppid = trimmed[..ppid_end].parse::<u32>().ok()?;
        let after_ppid = trimmed[ppid_end..].trim_start();
        let pgid_end = after_ppid.find(char::is_whitespace)?;
        let pgid_raw = &after_ppid[..pgid_end];
        let pgid = pgid_raw.parse::<u32>().ok().filter(|&p| p > 1);
        let comm_raw = after_ppid[pgid_end..].trim();
        let comm = Path::new(comm_raw)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(comm_raw)
            .to_string();
        return Some((ppid, pgid, comm));
    }
    None
}

#[cfg(target_os = "macos")]
fn read_macos_ps_info(pid: u32) -> Option<(u32, Option<u32>, String)> {
    let output = std::process::Command::new("/bin/ps")
        .args(["-o", "ppid=,pgid=,comm=", "-p", &pid.to_string()])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    parse_macos_ps_row(&stdout)
}

/// Read the parent PID (`ppid`) of `pid` using `/proc/<pid>/stat` on Linux,
/// `/bin/ps -o ppid=,pgid=,comm=` on macOS, with a safe fallback on other platforms (zero `unsafe`).
pub fn read_parent_pid(pid: u32) -> Option<u32> {
    #[cfg(target_os = "linux")]
    {
        let path = format!("/proc/{pid}/stat");
        let raw = std::fs::read_to_string(path).ok()?;
        parse_linux_proc_stat_ppid(&raw)
    }
    #[cfg(target_os = "macos")]
    {
        read_macos_ps_info(pid)
            .map(|(ppid, _, _)| ppid)
            .or_else(|| {
                if pid == std::process::id() {
                    let ppid = std::os::unix::process::parent_id();
                    (ppid > 0).then_some(ppid)
                } else {
                    None
                }
            })
    }
    #[cfg(all(unix, not(target_os = "linux"), not(target_os = "macos")))]
    {
        if pid == std::process::id() {
            let ppid = std::os::unix::process::parent_id();
            return (ppid > 0).then_some(ppid);
        }
        None
    }
    #[cfg(not(unix))]
    {
        let _ = pid;
        None
    }
}

/// Collect the process ancestry chain for `start_pid` using a custom `ppid` lookup function.
pub fn collect_process_lineage_with<F>(start_pid: u32, mut ppid_fn: F) -> ProcessLineage
where
    F: FnMut(u32) -> Option<u32>,
{
    let mut ancestors = Vec::new();
    let mut seen = HashSet::new();
    seen.insert(start_pid);

    let mut cursor = start_pid;
    for _ in 0..MAX_LINEAGE_DEPTH {
        let Some(ppid) = ppid_fn(cursor) else {
            break;
        };
        if ppid == 0 || !seen.insert(ppid) {
            break;
        }
        ancestors.push(ppid);
        if ppid == 1 {
            break;
        }
        cursor = ppid;
    }

    ProcessLineage {
        pid: start_pid,
        ancestors,
    }
}

/// Collect the process ancestry chain for `start_pid` on the current host OS.
pub fn collect_process_lineage(start_pid: u32) -> ProcessLineage {
    collect_process_lineage_with(start_pid, read_parent_pid)
}

/// Read `AGENT_IPHONE_AGENT_PID` from the environment if present and valid.
pub fn env_agent_pid() -> Option<u32> {
    std::env::var(AGENT_PID_ENV)
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok())
        .filter(|&pid| pid > 0)
}

/// Returns `true` if `AGENT_IPHONE_AGENT_PROCESS` is set to a truthy value (`1`, `true`, `yes`).
pub fn env_agent_process_marker() -> bool {
    std::env::var(AGENT_PROCESS_MARKER_ENV)
        .ok()
        .map(|v| v.trim().to_ascii_lowercase())
        .is_some_and(|v| matches!(v.as_str(), "1" | "true" | "yes" | "on"))
}

/// Verify that `caller_pid` is neither equal to nor a descendant of `agent_pid`,
/// using a caller-supplied `ppid` lookup function (ideal for unit testing).
pub fn verify_not_agent_descendant_with_lookup<F>(
    caller_pid: u32,
    agent_pid: Option<u32>,
    ppid_fn: F,
) -> CoreResult<ProcessLineage>
where
    F: FnMut(u32) -> Option<u32>,
{
    let lineage = collect_process_lineage_with(caller_pid, ppid_fn);
    let Some(apid) = agent_pid.filter(|&p| p > 0) else {
        return Ok(lineage);
    };

    if caller_pid == apid {
        return Err(CoreError::with_details(
            "SELF_APPROVAL_BLOCKED",
            format!(
                "Refusing self-approval/self-resume: caller PID {caller_pid} is the agent process itself."
            ),
            Some(
                "Human approval or resume must be executed from an independent operator shell/UI."
                    .into(),
            ),
            serde_json::json!({
                "caller_pid": caller_pid,
                "agent_pid": apid,
                "ancestors": lineage.ancestors,
                "relation": "self",
            }),
        ));
    }

    if lineage.ancestors.contains(&apid) {
        return Err(CoreError::with_details(
            "SELF_APPROVAL_BLOCKED",
            format!(
                "Refusing self-approval/self-resume: caller PID {caller_pid} is a descendant of agent PID {apid}."
            ),
            Some(
                "Human approval or resume must be executed outside the agent's process tree."
                    .into(),
            ),
            serde_json::json!({
                "caller_pid": caller_pid,
                "agent_pid": apid,
                "ancestors": lineage.ancestors,
                "relation": "descendant",
            }),
        ));
    }

    Ok(lineage)
}

/// Verify that `caller_pid` is neither equal to nor a descendant of `agent_pid`
/// (falling back to `AGENT_IPHONE_AGENT_PID` when `agent_pid` is `None`).
pub fn verify_not_agent_descendant(
    caller_pid: u32,
    agent_pid: Option<u32>,
) -> CoreResult<ProcessLineage> {
    let resolved_agent_pid = agent_pid.or_else(env_agent_pid);
    verify_not_agent_descendant_with_lookup(caller_pid, resolved_agent_pid, read_parent_pid)
}

/// Verify that the given caller PID, environment map, and OS ancestor `(pid, cmdline)` list
/// do not belong to an AI agent / MCP harness.
///
/// Fails closed with `SELF_APPROVAL_BLOCKED` when:
/// - any marker in [`AGENT_ENV_MARKERS`] is active,
/// - `caller_pid > 1` and `ancestors` is empty (probe failure / restricted `/proc`), or
/// - any ancestor matches [`AGENT_ANCESTOR_PATTERNS`].
pub fn verify_not_agent_harness_from_inputs(
    caller_pid: u32,
    env: &HashMap<String, String>,
    ancestors: &[(u32, String)],
) -> CoreResult<()> {
    if let Some(marker) = check_env_for_agent_markers(env) {
        return Err(CoreError::with_details(
            "SELF_APPROVAL_BLOCKED",
            format!(
                "Refusing self-approval/self-resume: agent environment marker '{marker}' is active in current process."
            ),
            Some(
                "Run approval/resume from an independent human operator terminal or gateway UI."
                    .into(),
            ),
            serde_json::json!({
                "caller_pid": caller_pid,
                "marker_env": marker,
                "source": "agent_env_marker",
            }),
        ));
    }
    if caller_pid > 1 && ancestors.is_empty() {
        return Err(CoreError::with_details(
            "SELF_APPROVAL_BLOCKED",
            "Fail-closed: process ancestor lineage collection yielded empty ancestors.",
            Some(
                "Run approval/resume from an independent human operator terminal or gateway UI."
                    .into(),
            ),
            serde_json::json!({
                "caller_pid": caller_pid,
                "source": "ancestor_probe",
            }),
        ));
    }
    if let Some((pid, matched)) = check_ancestor_cmdlines(ancestors) {
        return Err(CoreError::with_details(
            "SELF_APPROVAL_BLOCKED",
            format!(
                "Refusing self-approval/self-resume: detected AI agent / MCP ancestor process {matched}."
            ),
            Some(
                "Human approval or resume must be executed outside the agent's process tree."
                    .into(),
            ),
            serde_json::json!({
                "caller_pid": caller_pid,
                "matched_pid": pid,
                "matched_ancestor": matched,
                "source": "ancestor_process",
            }),
        ));
    }
    Ok(())
}

/// Verify that the current OS process is not running inside an AI agent / MCP harness
/// (checks [`AGENT_ENV_MARKERS`] and fail-closed OS process ancestry).
fn verify_current_process_not_agent_harness() -> CoreResult<()> {
    let caller_pid = std::process::id();
    if let Some(marker) = check_os_env_for_agent_markers() {
        return Err(CoreError::with_details(
            "SELF_APPROVAL_BLOCKED",
            format!(
                "Refusing self-approval/self-resume: agent environment marker '{marker}' is active in current process."
            ),
            Some(
                "Run approval/resume from an independent human operator terminal or gateway UI."
                    .into(),
            ),
            serde_json::json!({
                "caller_pid": caller_pid,
                "marker_env": marker,
                "source": "agent_env_marker",
            }),
        ));
    }
    let ancestors = collect_ancestor_cmdlines_for_pid(caller_pid)?;
    if let Some((pid, matched)) = check_ancestor_cmdlines(&ancestors) {
        return Err(CoreError::with_details(
            "SELF_APPROVAL_BLOCKED",
            format!(
                "Refusing self-approval/self-resume: detected AI agent / MCP ancestor process {matched}."
            ),
            Some(
                "Human approval or resume must be executed outside the agent's process tree."
                    .into(),
            ),
            serde_json::json!({
                "caller_pid": caller_pid,
                "matched_pid": pid,
                "matched_ancestor": matched,
                "source": "ancestor_process",
            }),
        ));
    }
    Ok(())
}

/// Verify that an arbitrary peer PID (e.g. from UDS `SO_PEERCRED`) is neither itself an
/// AI agent / MCP process nor a descendant of one (fail-closed on unreadable probes).
pub fn verify_pid_not_agent_harness(pid: u32) -> CoreResult<()> {
    let mut chain = Vec::new();
    if let Some(self_cmd) = read_process_cmdline_for_pid(pid) {
        chain.push((pid, self_cmd));
    }
    chain.extend(collect_ancestor_cmdlines_for_pid(pid)?);
    if let Some((matched_pid, matched)) = check_ancestor_cmdlines(&chain) {
        return Err(CoreError::with_details(
            "SELF_APPROVAL_BLOCKED",
            format!(
                "Refusing self-approval/self-resume: IPC peer PID {pid} belongs to AI agent / MCP process {matched}."
            ),
            Some(
                "Human approval or resume must be executed outside the agent's process tree."
                    .into(),
            ),
            serde_json::json!({
                "caller_pid": pid,
                "matched_pid": matched_pid,
                "matched_ancestor": matched,
                "source": "ancestor_process",
            }),
        ));
    }
    Ok(())
}

/// Convenience guard for CLI / gateway handlers: verifies the current process is not
/// running inside an agent subtree (checks [`AGENT_ENV_MARKERS`], fail-closed OS process
/// ancestry against [`AGENT_ANCESTOR_PATTERNS`], and `explicit_agent_pid` / `AGENT_IPHONE_AGENT_PID`).
pub fn verify_current_process_not_agent_descendant(
    explicit_agent_pid: Option<u32>,
) -> CoreResult<ProcessLineage> {
    verify_current_process_not_agent_harness()?;
    verify_not_agent_descendant(std::process::id(), explicit_agent_pid)
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct ActiveAgentPidStore {
    entries: Vec<ActiveAgentPidEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ActiveAgentPidEntry {
    pid: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    session_id: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    starttime_ticks: Option<u64>,
    registered_at_ms: u64,
}

#[cfg(target_os = "linux")]
fn read_linux_proc_state_and_starttime(pid: u32) -> Option<(char, u64)> {
    let raw = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let close = raw.rfind(')')?;
    let rest = raw.get(close + 1..)?.trim_start();
    let mut fields = rest.split_whitespace();
    let state = fields.next()?.chars().next()?;
    // Fields after `(comm)`: 0=state, ..., 19=starttime (field 22 overall).
    let starttime = fields.nth(18)?.parse::<u64>().ok()?;
    Some((state, starttime))
}

fn current_process_starttime(pid: u32) -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        read_linux_proc_state_and_starttime(pid).map(|(_, st)| st)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = pid;
        None
    }
}

fn is_pid_alive(
    pid: u32,
    expected_starttime: Option<u64>,
    registered_at_ms: u64,
    now_ms: u64,
) -> bool {
    if pid <= 1 {
        return false;
    }
    #[cfg(target_os = "linux")]
    {
        let _ = (registered_at_ms, now_ms);
        let Some((state, actual_st)) = read_linux_proc_state_and_starttime(pid) else {
            return false;
        };
        if state == 'Z' || state == 'X' {
            return false;
        }
        if let Some(exp) = expected_starttime
            && exp != actual_st
        {
            return false;
        }
        true
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = expected_starttime;
        now_ms.saturating_sub(registered_at_ms) < 24 * 60 * 60 * 1000
    }
}

/// Read `comm` process name from Linux `/proc/<pid>/stat` or macOS `/bin/ps`.
pub fn read_process_comm(pid: u32) -> Option<String> {
    #[cfg(target_os = "linux")]
    {
        let raw = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
        let open = raw.find('(')?;
        let close = raw.rfind(')')?;
        (close > open).then(|| raw[open + 1..close].to_string())
    }
    #[cfg(target_os = "macos")]
    {
        read_macos_ps_info(pid).map(|(_, _, comm)| comm)
    }
    #[cfg(all(not(target_os = "linux"), not(target_os = "macos")))]
    {
        let _ = pid;
        None
    }
}

/// Read POSIX session ID (`sid`) on Linux (`/proc/<pid>/stat`) or process-group leader PID
/// (`pgid`) on macOS (`/bin/ps -o ppid=,pgid=,comm=`).
pub fn read_process_session_id(pid: u32) -> Option<u32> {
    #[cfg(target_os = "linux")]
    {
        let raw = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
        let close = raw.rfind(')')?;
        let rest = raw.get(close + 1..)?.trim_start();
        // Fields after `(comm)`: 0=state, 1=ppid, 2=pgrp, 3=session
        rest.split_whitespace()
            .nth(3)?
            .parse::<u32>()
            .ok()
            .filter(|&s| s > 1)
    }
    #[cfg(target_os = "macos")]
    {
        read_macos_ps_info(pid).and_then(|(_, pgid, _)| pgid)
    }
    #[cfg(all(not(target_os = "linux"), not(target_os = "macos")))]
    {
        let _ = pid;
        None
    }
}

fn is_shell_wrapper_comm(comm: &str) -> bool {
    matches!(
        comm.trim().to_ascii_lowercase().as_str(),
        "bash" | "zsh" | "fish" | "sh" | "dash" | "ksh" | "tcsh" | "csh" | "nu" | "env" | "timeout"
    )
}

fn is_root_session_boundary_comm(comm: &str) -> bool {
    matches!(
        comm.trim().to_ascii_lowercase().as_str(),
        "tmux: server"
            | "tmux"
            | "screen"
            | "systemd"
            | "init"
            | "launchd"
            | "sshd"
            | "login"
            | "terminal"
            | "iterm2"
            | "warp"
            | "tabby"
            | "gnome-terminal-server"
            | "wezterm-gui"
            | "kitty"
            | "alacritty"
            | "xterm"
            | "konsole"
            | "foot"
            | "ghostty"
    )
}

fn write_active_agent_pid_store(runtime_dir: &Path, store: &ActiveAgentPidStore) -> CoreResult<()> {
    std::fs::create_dir_all(runtime_dir)?;
    let path = runtime_dir.join(ACTIVE_AGENT_PIDS_FILENAME);
    let bytes = serde_json::to_vec_pretty(store)?;
    let tmp_path = runtime_dir.join(format!(
        ".{ACTIVE_AGENT_PIDS_FILENAME}.tmp.{}.{}",
        std::process::id(),
        uuid::Uuid::new_v4()
    ));
    #[cfg(unix)]
    {
        use std::io::Write;
        use std::os::unix::fs::OpenOptionsExt;
        let mut f = std::fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .mode(0o600)
            .open(&tmp_path)?;
        f.write_all(&bytes)?;
        f.sync_all()?;
    }
    #[cfg(not(unix))]
    {
        std::fs::write(&tmp_path, &bytes)?;
    }
    #[cfg(windows)]
    let rename_res = match std::fs::rename(&tmp_path, &path) {
        Ok(()) => Ok(()),
        Err(_) => {
            if path.exists() {
                let _ = std::fs::remove_file(&path);
            }
            std::fs::rename(&tmp_path, &path)
        }
    };
    #[cfg(not(windows))]
    let rename_res = std::fs::rename(&tmp_path, &path);
    if let Err(err) = rename_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err.into());
    }
    Ok(())
}

fn merge_and_persist_agent_pids(
    runtime_dir: &Path,
    to_add: Vec<(u32, Option<u32>)>,
    prune_dead: bool,
) -> CoreResult<Vec<u32>> {
    use fs2::FileExt;
    std::fs::create_dir_all(runtime_dir)?;
    let lock_path = runtime_dir.join(".active_agent_pids.lock");
    let lock_file = std::fs::OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(&lock_path)?;
    lock_file.lock_exclusive()?;

    let res = (|| -> CoreResult<Vec<u32>> {
        let path = runtime_dir.join(ACTIVE_AGENT_PIDS_FILENAME);
        let now_ms = now_epoch_ms();
        let mut store: ActiveAgentPidStore = match std::fs::read(&path) {
            Ok(bytes) if bytes.iter().all(|b| b.is_ascii_whitespace()) => {
                ActiveAgentPidStore::default()
            }
            Ok(bytes) => serde_json::from_slice(&bytes).map_err(|err| {
                CoreError::coded(
                    "SELF_APPROVAL_STORE_CORRUPT",
                    format!("Refusing to overwrite corrupted {}: {err}", path.display()),
                )
            })?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => ActiveAgentPidStore::default(),
            Err(e) => return Err(CoreError::Io(e)),
        };

        if prune_dead {
            store
                .entries
                .retain(|e| is_pid_alive(e.pid, e.starttime_ticks, e.registered_at_ms, now_ms));
        }

        for (pid, sid) in to_add {
            if pid <= 1 {
                continue;
            }
            let st_ticks = current_process_starttime(pid);
            if let Some(existing) = store.entries.iter_mut().find(|e| e.pid == pid) {
                existing.registered_at_ms = now_ms;
                if sid.is_some() {
                    existing.session_id = sid;
                }
                if st_ticks.is_some() {
                    existing.starttime_ticks = st_ticks;
                }
            } else {
                store.entries.push(ActiveAgentPidEntry {
                    pid,
                    session_id: sid,
                    starttime_ticks: st_ticks,
                    registered_at_ms: now_ms,
                });
            }
        }

        write_active_agent_pid_store(runtime_dir, &store)?;
        Ok(store.entries.into_iter().map(|e| e.pid).collect())
    })();

    let _ = FileExt::unlock(&lock_file);
    res
}

/// Register `mcp_pid` (walking upward past any intermediate shell wrappers `sh -c` / `bash -lc`
/// to also register the owning AI coding agent host PID and POSIX session ID) into
/// `<runtime_dir>/active_agent_pids.json` with `0600` permissions, pruning dead PIDs.
///
/// Security model note: Within a shared Unix UID, PID/SID tracking blocks accidental or
/// shell-spawned (`env -i`, subshell, double-fork without `setsid`) self-approval; for a hard
/// kernel-enforced boundary against same-UID `setsid` or direct disk edits, run the daemon with
/// `--operator-uid <HUMAN_UID>` under a separate OS user account.
pub fn register_active_agent_pids_in_dir(runtime_dir: &Path, mcp_pid: u32) -> CoreResult<Vec<u32>> {
    let mcp_sid = read_process_session_id(mcp_pid);
    let mut to_add: Vec<(u32, Option<u32>)> = Vec::new();
    if mcp_pid > 1 {
        to_add.push((mcp_pid, mcp_sid));
    }
    // Walk upward past shell wrappers (`sh -c`, `bash -lc`) to capture the first non-shell
    // AI agent host PID while stopping at init/systemd/sshd/tmux/terminal-emulator boundaries.
    let mut cursor = mcp_pid;
    for _ in 0..16 {
        let Some(ppid) = read_parent_pid(cursor).filter(|&p| p > 1 && p != cursor) else {
            break;
        };
        let comm = read_process_comm(ppid).unwrap_or_default();
        if is_root_session_boundary_comm(&comm) {
            break;
        }
        if is_shell_wrapper_comm(&comm) {
            cursor = ppid;
            continue;
        }
        to_add.push((ppid, read_process_session_id(ppid)));
        break;
    }
    if let Some(env_pid) = env_agent_pid().filter(|&p| p > 1) {
        to_add.push((env_pid, read_process_session_id(env_pid)));
    }
    merge_and_persist_agent_pids(runtime_dir, to_add, true)
}

fn collect_cli_agent_ancestor_pids<FP, FC, FS>(
    start_pid: u32,
    mut ppid_fn: FP,
    mut comm_fn: FC,
    mut sid_fn: FS,
) -> Vec<(u32, Option<u32>)>
where
    FP: FnMut(u32) -> Option<u32>,
    FC: FnMut(u32) -> Option<String>,
    FS: FnMut(u32) -> Option<u32>,
{
    let mut to_add: Vec<(u32, Option<u32>)> = Vec::new();
    let mut seen = HashSet::new();
    seen.insert(start_pid);

    let mut cursor = start_pid;
    for hop in 0..16 {
        let Some(ppid) = ppid_fn(cursor).filter(|&p| p > 1 && seen.insert(p)) else {
            break;
        };
        let comm = comm_fn(ppid).unwrap_or_default();
        if is_root_session_boundary_comm(&comm) {
            break;
        }
        if hop == 0 {
            // Register the immediate parent (when not PID 1 / init / terminal boundary)
            // so sequential invocations in the same subshell are also captured.
            to_add.push((ppid, sid_fn(ppid)));
        }
        if is_shell_wrapper_comm(&comm) {
            cursor = ppid;
            continue;
        }
        // Found the invoking non-shell agent harness PID above any shell/env/timeout wrappers.
        if hop > 0 {
            to_add.push((ppid, sid_fn(ppid)));
        }
        break;
    }
    to_add
}

/// Register the invoking CLI agent harness / parent shell PID(s) into
/// `<runtime_dir>/active_agent_pids.json` (`0600`) by walking upward from `std::process::id()`
/// past shell wrappers (`sh`, `bash`, `zsh`, `dash`, `fish`, `nu`, `env`, `timeout`) while
/// stopping before terminal emulators, `tmux`, `sshd`, `systemd`, `init`, or PID 1.
///
/// This closes the CLI-only agent bypass where an agent invokes `agent-iphone observe` / `act`
/// and then spawns `env -i agent-iphone approve ...` from the same harness.
pub fn register_cli_agent_invocation_in_dir(runtime_dir: &Path) -> CoreResult<Vec<u32>> {
    let mut to_add = collect_cli_agent_ancestor_pids(
        std::process::id(),
        read_parent_pid,
        read_process_comm,
        read_process_session_id,
    );
    if let Some(env_pid) = env_agent_pid().filter(|&p| p > 1) {
        to_add.push((env_pid, read_process_session_id(env_pid)));
    }
    merge_and_persist_agent_pids(runtime_dir, to_add, true)
}

/// Collect non-terminal ancestor PIDs for a process creating an approval card so the card
/// itself retains creator lineage even if `active_agent_pids.json` is deleted.
pub fn collect_creator_agent_ancestors(start_pid: u32) -> Vec<u32> {
    let mut out: Vec<u32> = collect_cli_agent_ancestor_pids(
        start_pid,
        read_parent_pid,
        read_process_comm,
        read_process_session_id,
    )
    .into_iter()
    .map(|(pid, _)| pid)
    .filter(|&p| p > 1 && p != start_pid)
    .collect();
    if let Some(env_pid) = env_agent_pid().filter(|&p| p > 1 && p != start_pid && !out.contains(&p))
    {
        out.push(env_pid);
    }
    out
}

/// Verify that `caller_pid` is neither equal to nor a descendant of an approval card's
/// `creator_pid` or recorded `creator_ancestors`, using a caller-supplied `ppid` lookup.
pub fn verify_not_creator_lineage_with_lookup<F>(
    caller_pid: u32,
    creator_pid: Option<u32>,
    creator_ancestors: &[u32],
    ppid_fn: F,
) -> CoreResult<ProcessLineage>
where
    F: FnMut(u32) -> Option<u32>,
{
    let lineage = collect_process_lineage_with(caller_pid, ppid_fn);
    if let Some(cpid) = creator_pid.filter(|&p| p > 1)
        && (caller_pid == cpid || lineage.ancestors.contains(&cpid))
    {
        return Err(CoreError::with_details(
            "SELF_APPROVAL_BLOCKED",
            format!(
                "Refusing self-approval: caller PID {caller_pid} matches or descends from approval card creator PID {cpid}."
            ),
            Some("Human approval must be executed from an independent operator process outside the requester's process tree.".into()),
            serde_json::json!({
                "caller_pid": caller_pid,
                "creator_pid": cpid,
                "ancestors": lineage.ancestors,
                "source": "approval_card_creator_lineage",
            }),
        ));
    }
    for &anc in creator_ancestors {
        if anc > 1 && (caller_pid == anc || lineage.ancestors.contains(&anc)) {
            return Err(CoreError::with_details(
                "SELF_APPROVAL_BLOCKED",
                format!(
                    "Refusing self-approval: caller PID {caller_pid} shares recorded agent harness ancestor PID {anc} with the approval card creator."
                ),
                Some("Human approval must be executed from an independent operator process outside the agent's process tree.".into()),
                serde_json::json!({
                    "caller_pid": caller_pid,
                    "creator_ancestor_pid": anc,
                    "ancestors": lineage.ancestors,
                    "source": "approval_card_creator_lineage",
                }),
            ));
        }
    }
    Ok(lineage)
}

/// Verify that `caller_pid` does not match or descend from a pending card's creator lineage.
pub fn verify_not_creator_lineage(
    caller_pid: u32,
    creator_pid: Option<u32>,
    creator_ancestors: &[u32],
) -> CoreResult<ProcessLineage> {
    verify_not_creator_lineage_with_lookup(
        caller_pid,
        creator_pid,
        creator_ancestors,
        read_parent_pid,
    )
}

fn try_load_active_agent_entries_in_dir(
    runtime_dir: &Path,
) -> CoreResult<Vec<ActiveAgentPidEntry>> {
    let path = runtime_dir.join(ACTIVE_AGENT_PIDS_FILENAME);
    let bytes = match std::fs::read(&path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => {
            return Err(CoreError::coded(
                "SELF_APPROVAL_STORE_CORRUPT",
                format!(
                    "Failed to read {} ({e}); failing closed against potential tampering",
                    path.display()
                ),
            ));
        }
    };
    if bytes.is_empty() || bytes.iter().all(|b| b.is_ascii_whitespace()) {
        return Err(CoreError::coded(
            "SELF_APPROVAL_STORE_CORRUPT",
            "active_agent_pids.json is corrupt or unreadable; failing closed against potential tampering",
        ));
    }
    let store: ActiveAgentPidStore = serde_json::from_slice(&bytes).map_err(|e| {
        CoreError::coded(
            "SELF_APPROVAL_STORE_CORRUPT",
            format!(
                "active_agent_pids.json is corrupt or unreadable; failing closed against potential tampering: {e}"
            ),
        )
    })?;
    let now_ms = now_epoch_ms();
    Ok(store
        .entries
        .into_iter()
        .filter(|e| is_pid_alive(e.pid, e.starttime_ticks, e.registered_at_ms, now_ms))
        .collect())
}

/// Fail-closed loader for `<runtime_dir>/active_agent_pids.json`.
///
/// - Missing file (`ErrorKind::NotFound`) -> `Ok(Vec::new())`
/// - Any other IO error, empty/whitespace file, or corrupt JSON -> `Err(SELF_APPROVAL_STORE_CORRUPT)`
pub fn try_load_active_agent_pids_in_dir(runtime_dir: &Path) -> CoreResult<Vec<u32>> {
    Ok(try_load_active_agent_entries_in_dir(runtime_dir)?
        .into_iter()
        .map(|e| e.pid)
        .collect())
}

/// Load currently live registered agent PIDs from `<runtime_dir>/active_agent_pids.json`
/// (best-effort compatibility helper; security-critical paths MUST use
/// [`try_load_active_agent_pids_in_dir`]).
pub fn load_active_agent_pids_in_dir(runtime_dir: &Path) -> Vec<u32> {
    try_load_active_agent_pids_in_dir(runtime_dir).unwrap_or_default()
}

/// Returns `true` if the current process is attached to an interactive controlling terminal.
pub fn has_controlling_tty() -> bool {
    #[cfg(unix)]
    {
        std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open("/dev/tty")
            .is_ok()
    }
    #[cfg(windows)]
    {
        std::fs::OpenOptions::new()
            .read(true)
            .open("CONIN$")
            .is_ok()
    }
    #[cfg(not(any(unix, windows)))]
    {
        false
    }
}

/// Test-injectable check enforcing that an operator approval/resume either comes from an
/// interactive controlling TTY or carries a verified WebAuthn passkey assertion.
pub fn verify_interactive_operator_tty_with(has_passkey: bool, has_tty: bool) -> CoreResult<()> {
    verify_operator_auth_with(has_passkey, has_tty, false)
}

/// Test-injectable operator authorization check (`C5.7`):
/// - When `passkey_required` is `true` (e.g. at least one hardware passkey is enrolled or
///   `always_require_passkey` is enabled), a verified WebAuthn passkey assertion is MANDATORY
///   even if the caller holds a controlling PTY (`setsid script -qc ...` cannot bypass it).
/// - Otherwise requires either a verified passkey assertion OR an interactive controlling TTY.
pub fn verify_operator_auth_with(
    has_passkey: bool,
    has_tty: bool,
    passkey_required: bool,
) -> CoreResult<()> {
    if has_passkey {
        return Ok(());
    }
    if passkey_required {
        return Err(CoreError::with_hint(
            "PASSKEY_REQUIRED",
            "Hardware WebAuthn passkey verification is mandatory because passkey enforcement is active (controlling TTY alone is insufficient).",
            "Approve via WebAuthn passkey in the Web Live Mirror or pass a verified passkey assertion.",
        ));
    }
    if has_tty {
        return Ok(());
    }
    Err(CoreError::with_hint(
        "OPERATOR_TTY_OR_PASSKEY_REQUIRED",
        "Refusing non-interactive operator action: neither a controlling interactive TTY nor a WebAuthn passkey assertion is present.",
        "Run from an interactive human terminal or authenticate via WebAuthn passkey in the Web Live Mirror.",
    ))
}

/// Verify that the current operator invocation has either a controlling interactive TTY
/// or a verified WebAuthn passkey assertion.
pub fn verify_interactive_operator_tty_or_passkey(has_passkey: bool) -> CoreResult<()> {
    verify_interactive_operator_tty_with(has_passkey, has_controlling_tty())
}

/// Verify operator authorization for the current process, enforcing mandatory passkey
/// verification whenever `passkey_required` is `true` (even on a controlling TTY).
pub fn verify_operator_auth(has_passkey: bool, passkey_required: bool) -> CoreResult<()> {
    verify_operator_auth_with(has_passkey, has_controlling_tty(), passkey_required)
}

/// Read the current process's effective Unix UID with zero `unsafe` code (Linux `/proc/self/status`,
/// macOS/other Unix `id -u`, `None` on non-Unix).
pub fn read_current_effective_uid() -> Option<u32> {
    #[cfg(target_os = "linux")]
    {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("Uid:") {
                // Fields: Real, Effective, Saved, Filesystem
                return rest.split_whitespace().nth(1)?.parse::<u32>().ok();
            }
        }
        None
    }
    #[cfg(all(unix, not(target_os = "linux")))]
    {
        let out = std::process::Command::new("/usr/bin/id")
            .arg("-u")
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        String::from_utf8_lossy(&out.stdout)
            .trim()
            .parse::<u32>()
            .ok()
    }
    #[cfg(not(unix))]
    {
        None
    }
}

/// Verify that `caller_pid` is not equal to or a descendant of `explicit_agent_pid`,
/// `AGENT_IPHONE_AGENT_PID`, or any live PID persisted in `<runtime_dir>/active_agent_pids.json`.
///
/// Fails closed with `SELF_APPROVAL_STORE_CORRUPT` if `active_agent_pids.json` is corrupt or unreadable.
pub fn verify_not_agent_descendant_in_dir(
    caller_pid: u32,
    explicit_agent_pid: Option<u32>,
    runtime_dir: Option<&Path>,
) -> CoreResult<ProcessLineage> {
    let lineage = verify_not_agent_descendant(caller_pid, explicit_agent_pid)?;
    let caller_sid = read_process_session_id(caller_pid);
    if let Some(dir) = runtime_dir {
        for entry in try_load_active_agent_entries_in_dir(dir)? {
            let apid = entry.pid;
            if caller_pid == apid {
                return Err(CoreError::with_details(
                    "SELF_APPROVAL_BLOCKED",
                    format!(
                        "Refusing self-approval/self-resume: caller PID {caller_pid} is registered as an active agent/MCP process."
                    ),
                    Some("Human approval or resume must be executed from an independent operator shell/UI.".into()),
                    serde_json::json!({
                        "caller_pid": caller_pid,
                        "agent_pid": apid,
                        "ancestors": lineage.ancestors,
                        "relation": "self",
                        "source": ACTIVE_AGENT_PIDS_FILENAME,
                    }),
                ));
            }
            if lineage.ancestors.contains(&apid) {
                return Err(CoreError::with_details(
                    "SELF_APPROVAL_BLOCKED",
                    format!(
                        "Refusing self-approval/self-resume: caller PID {caller_pid} is a descendant of registered agent PID {apid}."
                    ),
                    Some("Human approval or resume must be executed outside the agent's process tree.".into()),
                    serde_json::json!({
                        "caller_pid": caller_pid,
                        "agent_pid": apid,
                        "ancestors": lineage.ancestors,
                        "relation": "descendant",
                        "source": ACTIVE_AGENT_PIDS_FILENAME,
                    }),
                ));
            }
            if let (Some(agent_sid), Some(csid)) = (entry.session_id, caller_sid)
                && agent_sid > 1
                && csid == agent_sid
                && (apid == agent_sid
                    || !is_root_session_boundary_comm(
                        &read_process_comm(agent_sid).unwrap_or_default(),
                    ))
            {
                return Err(CoreError::with_details(
                    "SELF_APPROVAL_BLOCKED",
                    format!(
                        "Refusing self-approval/self-resume: caller PID {caller_pid} shares POSIX session {agent_sid} with registered agent PID {apid}."
                    ),
                    Some("Human approval or resume must be executed from an independent operator session.".into()),
                    serde_json::json!({
                        "caller_pid": caller_pid,
                        "agent_pid": apid,
                        "session_id": agent_sid,
                        "ancestors": lineage.ancestors,
                        "relation": "same_session",
                        "source": ACTIVE_AGENT_PIDS_FILENAME,
                    }),
                ));
            }
        }
    }
    Ok(lineage)
}

/// Verify that the current OS process is not inside an agent subtree (checking
/// [`AGENT_ENV_MARKERS`], fail-closed OS process ancestry against [`AGENT_ANCESTOR_PATTERNS`],
/// `explicit_agent_pid` / `AGENT_IPHONE_AGENT_PID`, and disk-persisted
/// `<runtime_dir>/active_agent_pids.json`).
pub fn verify_current_process_not_agent_descendant_in_dir(
    explicit_agent_pid: Option<u32>,
    runtime_dir: Option<&Path>,
) -> CoreResult<ProcessLineage> {
    verify_current_process_not_agent_harness()?;
    verify_not_agent_descendant_in_dir(std::process::id(), explicit_agent_pid, runtime_dir)
}

/// Test-only helper used by `PhoneClient::with_skip_ambient_harness_check_for_test(true)`:
/// enforces `AGENT_IPHONE_AGENT_PROCESS`, `explicit_agent_pid`/`AGENT_IPHONE_AGENT_PID`, and
/// fail-closed `<runtime_dir>/active_agent_pids.json`, while skipping ambient host
/// `AGENT_ENV_MARKERS` and OS process-ancestry checks so unit tests remain deterministic
/// when `cargo test` runs inside an AI coding harness.
#[doc(hidden)]
pub fn verify_current_process_not_agent_descendant_in_dir_for_test(
    explicit_agent_pid: Option<u32>,
    runtime_dir: Option<&Path>,
) -> CoreResult<ProcessLineage> {
    if env_agent_process_marker() {
        return Err(CoreError::with_details(
            "SELF_APPROVAL_BLOCKED",
            format!(
                "Refusing self-approval/self-resume: inherited {AGENT_PROCESS_MARKER_ENV} marker indicates an agent subprocess."
            ),
            Some(
                "Run approval/resume from an independent human operator terminal or gateway UI."
                    .into(),
            ),
            serde_json::json!({
                "caller_pid": std::process::id(),
                "marker_env": AGENT_PROCESS_MARKER_ENV,
            }),
        ));
    }
    verify_not_agent_descendant_in_dir(std::process::id(), explicit_agent_pid, runtime_dir)
}

fn env_marker_value_is_active(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return false;
    }
    !matches!(
        trimmed.to_ascii_lowercase().as_str(),
        "0" | "false" | "no" | "off"
    )
}

/// Inspect an environment map for any active AI-agent / MCP-server marker variables.
pub fn check_env_for_agent_markers(env: &HashMap<String, String>) -> Option<String> {
    for &marker in AGENT_ENV_MARKERS {
        if let Some(val) = env.get(marker)
            && env_marker_value_is_active(val)
        {
            return Some(marker.to_string());
        }
    }
    None
}

/// Inspect the current OS process environment for active agent markers without panicking
/// on non-UTF-8 environment variables.
fn check_os_env_for_agent_markers() -> Option<String> {
    for &marker in AGENT_ENV_MARKERS {
        if let Some(val) = std::env::var_os(marker)
            && env_marker_value_is_active(&val.to_string_lossy())
        {
            return Some(marker.to_string());
        }
    }
    None
}

fn clean_cmdline_token(token: &str) -> &str {
    token
        .trim()
        .trim_matches(|c| matches!(c, '"' | '\'' | '(' | ')'))
}

fn token_basename_stem(token: &str) -> Option<String> {
    let cleaned = clean_cmdline_token(token);
    if cleaned.is_empty() || cleaned.starts_with('-') {
        return None;
    }
    let basename = cleaned
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(cleaned)
        .to_ascii_lowercase();
    let stem = basename.strip_suffix(".exe").unwrap_or(&basename);
    (!stem.is_empty()).then(|| stem.to_string())
}

fn stem_matches_agent_pattern(stem: &str, allow_space_suffix: bool) -> Option<&'static str> {
    for &pattern in AGENT_ANCESTOR_PATTERNS {
        if stem == pattern
            || stem.starts_with(&format!("{pattern}-"))
            || stem.starts_with(&format!("{pattern}."))
            || stem.starts_with(&format!("{pattern}@"))
            || (allow_space_suffix && stem.starts_with(&format!("{pattern} ")))
        {
            return Some(pattern);
        }
    }
    None
}

/// Match the leading whitespace-delimited word of a rewritten `process.title` token (e.g.
/// `"claude worker /srv/x"`) when that word has no path separator, avoiding false positives on
/// space-containing directory paths like `"/opt/claude tools/bin/bash"`.
fn first_word_agent_stem(cleaned: &str) -> Option<(&'static str, String)> {
    if !cleaned.contains(char::is_whitespace) {
        return None;
    }
    let first_word = cleaned.split_whitespace().next()?;
    if first_word.is_empty() || first_word.starts_with('-') || first_word.contains(['/', '\\']) {
        return None;
    }
    let lower = first_word.to_ascii_lowercase();
    let stem = lower.strip_suffix(".exe").unwrap_or(&lower);
    let pat = stem_matches_agent_pattern(stem, false)?;
    Some((pat, stem.to_string()))
}

fn token_matches_agent_pattern_with(token: &str, allow_proctitle: bool) -> Option<&'static str> {
    if let Some(stem) = token_basename_stem(token) {
        if let Some(pat) = stem_matches_agent_pattern(&stem, allow_proctitle) {
            return Some(pat);
        }
    }
    if allow_proctitle {
        first_word_agent_stem(clean_cmdline_token(token)).map(|(pat, _)| pat)
    } else {
        None
    }
}

fn token_matches_agent_pattern(token: &str) -> Option<&'static str> {
    token_matches_agent_pattern_with(token, false)
}

fn token_display_exe(token: &str) -> Option<String> {
    if let Some((_, stem)) = first_word_agent_stem(clean_cmdline_token(token)) {
        return Some(stem);
    }
    token_basename_stem(token).and_then(|s| s.split_whitespace().next().map(ToString::to_string))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LauncherKind {
    Wrapper,
    Interpreter,
}

fn classify_launcher(stem: &str) -> Option<LauncherKind> {
    if matches!(
        stem,
        "env"
            | "timeout"
            | "nice"
            | "nohup"
            | "stdbuf"
            | "caffeinate"
            | "setsid"
            | "exec"
            | "sudo"
            | "doas"
    ) {
        return Some(LauncherKind::Wrapper);
    }
    if stem == "python"
        || stem == "py"
        || stem.starts_with("python2")
        || stem.starts_with("python3")
        || stem.starts_with("pypy")
        || matches!(
            stem,
            "node"
                | "nodejs"
                | "bun"
                | "deno"
                | "npx"
                | "pnpx"
                | "bunx"
                | "tsx"
                | "ts-node"
                | "uv"
                | "uvx"
                | "pipx"
                | "ruby"
                | "perl"
        )
    {
        return Some(LauncherKind::Interpreter);
    }
    None
}

fn wrapper_flag_takes_value(launcher: &str, flag: &str) -> bool {
    match launcher {
        "env" => matches!(
            flag,
            "-u" | "--unset" | "-C" | "--chdir" | "-S" | "--split-string" | "-P"
        ),
        "timeout" => matches!(flag, "-k" | "--kill-after" | "-s" | "--signal"),
        "nice" => matches!(flag, "-n" | "--adjustment"),
        "stdbuf" => matches!(
            flag,
            "-i" | "--input" | "-o" | "--output" | "-e" | "--error"
        ),
        "sudo" => matches!(
            flag,
            "-u" | "--user"
                | "-g"
                | "--group"
                | "-C"
                | "-D"
                | "-h"
                | "-p"
                | "-r"
                | "-t"
                | "-T"
                | "-U"
        ),
        "doas" => matches!(flag, "-u" | "-C"),
        "caffeinate" => matches!(flag, "-t" | "-w"),
        _ => false,
    }
}

fn interpreter_flag_takes_value(launcher: &str, flag: &str) -> bool {
    match launcher {
        s if s.starts_with("python") || s.starts_with("pypy") || s == "py" => {
            matches!(flag, "-W" | "-X" | "--check-hash-based-pycs")
        }
        "node" | "nodejs" | "tsx" | "ts-node" => matches!(
            flag,
            "-r" | "--require" | "--import" | "--loader" | "--conditions" | "-C"
        ),
        "npx" | "pnpx" | "bunx" => matches!(flag, "-p" | "--package"),
        "uv" | "uvx" => matches!(
            flag,
            "--from" | "--with" | "--python" | "-p" | "--directory" | "--project"
        ),
        "pipx" => matches!(flag, "--spec" | "--python"),
        "deno" => matches!(flag, "--config" | "-c" | "--import-map" | "--env-file"),
        "ruby" | "perl" => matches!(flag, "-I" | "-r"),
        _ => false,
    }
}

fn is_inline_code_flag(launcher: &str, flag: &str) -> bool {
    if matches!(flag, "-e" | "--eval") {
        return true;
    }
    if flag == "-c" && launcher != "deno" {
        return true;
    }
    flag == "-p" && matches!(launcher, "node" | "nodejs" | "ruby" | "perl")
}

fn is_windows_abs_path(s: &str) -> bool {
    let bytes = s.as_bytes();
    (bytes.len() >= 3
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && (bytes[2] == b'\\' || bytes[2] == b'/'))
        || s.starts_with("\\\\")
}

fn has_windows_exe_suffix(s: &str) -> bool {
    let lower = s.to_ascii_lowercase();
    lower.ends_with(".exe")
        || lower.ends_with(".cmd")
        || lower.ends_with(".bat")
        || lower.ends_with(".com")
}

fn split_cmdline_tokens(cmdline: &str) -> Vec<String> {
    if cmdline.contains('\0') {
        return cmdline
            .split('\0')
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .map(ToString::to_string)
            .collect();
    }
    let mut raw_tokens: Vec<String> = Vec::new();
    let mut current = String::new();
    let mut quote: Option<char> = None;
    for ch in cmdline.chars() {
        if let Some(q) = quote {
            if ch == q {
                quote = None;
            } else {
                current.push(ch);
            }
        } else if ch == '"' || ch == '\'' {
            quote = Some(ch);
        } else if ch.is_whitespace() {
            if !current.is_empty() {
                raw_tokens.push(std::mem::take(&mut current));
            }
        } else {
            current.push(ch);
        }
    }
    if !current.is_empty() {
        raw_tokens.push(current);
    }

    // Rejoin unquoted space-containing executable paths for `argv[0]` on Windows
    // (`C:\Program Files\Claude\claude.exe`) and macOS `.app` bundles
    // (`/Applications/Google Antigravity.app/Contents/MacOS/antigravity`).
    if raw_tokens.len() > 1 {
        let first = &raw_tokens[0];
        if is_windows_abs_path(first) && !has_windows_exe_suffix(first) {
            if let Some(end) = raw_tokens
                .iter()
                .enumerate()
                .skip(1)
                .take_while(|(_, t)| !t.starts_with('-') && !is_windows_abs_path(t))
                .find_map(|(idx, t)| has_windows_exe_suffix(t).then_some(idx))
            {
                let joined = raw_tokens[..=end].join(" ");
                let mut out = Vec::with_capacity(raw_tokens.len() - end);
                out.push(joined);
                out.extend(raw_tokens.into_iter().skip(end + 1));
                return out;
            }
        } else if first.starts_with('/') && !first.contains(".app/Contents/") {
            if let Some(end) = raw_tokens
                .iter()
                .enumerate()
                .skip(1)
                .take_while(|(_, t)| !t.starts_with('-') && !t.starts_with('/'))
                .find_map(|(idx, t)| t.contains(".app/Contents/").then_some(idx))
            {
                let joined = raw_tokens[..=end].join(" ");
                let mut out = Vec::with_capacity(raw_tokens.len() - end);
                out.push(joined);
                out.extend(raw_tokens.into_iter().skip(end + 1));
                return out;
            }
        }
    }
    raw_tokens
}

/// Match an ancestor process command line strictly at executable (`argv[0]`) or
/// launcher/interpreter target positions (`env`, `timeout`, `sudo`, `python -m`,
/// `node <script>`, `npx <pkg>`, `uv run ...`), avoiding false positives from
/// arbitrary arguments, paths, session names, or hostnames (e.g. `code /path/hermes`,
/// `tmux new -s hermes`, `ssh gemini`, `sudo -u hermes bash`, `vim claude.md`).
///
/// Parity note: keep matcher & Linux `/proc` selector in sync with sibling repo
/// `agent-android/crates/agent-android-core/src/anti_self_approval.rs`.
fn cmdline_matches_agent_pattern(cmdline: &str) -> Option<&'static str> {
    let tokens = split_cmdline_tokens(cmdline);
    let mut i = 0;
    while i < tokens.len() {
        if let Some(pat) = token_matches_agent_pattern_with(&tokens[i], i == 0) {
            return Some(pat);
        }
        let Some(stem) = token_basename_stem(&tokens[i]) else {
            break;
        };
        match classify_launcher(&stem) {
            None => break,
            Some(LauncherKind::Wrapper) => {
                i += 1;
                let mut skipped_timeout_duration = stem != "timeout";
                while i < tokens.len() {
                    let tok = clean_cmdline_token(&tokens[i]);
                    if tok == "--" {
                        i += 1;
                        break;
                    }
                    if tok.starts_with('-') {
                        let takes_val = !tok.contains('=') && wrapper_flag_takes_value(&stem, tok);
                        i += if takes_val { 2 } else { 1 };
                        continue;
                    }
                    if stem == "env" && tok.contains('=') {
                        i += 1;
                        continue;
                    }
                    if !skipped_timeout_duration {
                        skipped_timeout_duration = true;
                        i += 1;
                        continue;
                    }
                    break;
                }
            }
            Some(LauncherKind::Interpreter) => {
                i += 1;
                let mut consumed_subcommand = false;
                let mut target_idx: Option<usize> = None;
                while i < tokens.len() {
                    let tok = clean_cmdline_token(&tokens[i]);
                    if tok == "-m" {
                        return tokens
                            .get(i + 1)
                            .and_then(|t| token_matches_agent_pattern(t));
                    }
                    if is_inline_code_flag(&stem, tok) {
                        return None;
                    }
                    if tok == "--" {
                        target_idx = (i + 1 < tokens.len()).then_some(i + 1);
                        break;
                    }
                    if tok.starts_with('-') {
                        let takes_val =
                            !tok.contains('=') && interpreter_flag_takes_value(&stem, tok);
                        i += if takes_val { 2 } else { 1 };
                        continue;
                    }
                    // Advance past known runner subcommands (`uv run`, `uv tool run`, `pipx run`,
                    // `bun run`/`bun x`, `deno run`), even after global flags like `uv --project`.
                    if !consumed_subcommand {
                        if stem == "uv" && tok == "tool" {
                            consumed_subcommand = true;
                            i += 1;
                            if tokens
                                .get(i)
                                .is_some_and(|t| clean_cmdline_token(t) == "run")
                            {
                                i += 1;
                            }
                            continue;
                        }
                        if matches!(
                            (stem.as_str(), tok),
                            ("uv" | "pipx" | "deno", "run") | ("bun", "run" | "x")
                        ) {
                            consumed_subcommand = true;
                            i += 1;
                            continue;
                        }
                    }
                    target_idx = Some(i);
                    break;
                }
                let Some(idx) = target_idx else {
                    break;
                };
                if let Some(pat) = token_matches_agent_pattern(&tokens[idx]) {
                    return Some(pat);
                }
                if token_basename_stem(&tokens[idx])
                    .as_deref()
                    .and_then(classify_launcher)
                    .is_some()
                {
                    i = idx;
                    continue;
                }
                break;
            }
        }
    }
    None
}

/// Inspect an ordered `(pid, cmdline)` ancestor list for known AI agent or MCP server processes.
///
/// Reports only the matched pattern, PID, and executable basename (never full ancestor argv)
/// to keep warnings concise and prevent echoing sensitive CLI arguments into logs/transcripts.
pub fn check_ancestor_cmdlines(ancestors: &[(u32, String)]) -> Option<(u32, String)> {
    for (pid, cmdline) in ancestors {
        if let Some(pat) = cmdline_matches_agent_pattern(cmdline) {
            let exe = split_cmdline_tokens(cmdline)
                .first()
                .and_then(|t| token_display_exe(t))
                .unwrap_or_else(|| pat.to_string());
            return Some((*pid, format!("{pat} (pid={pid}, exe={exe})")));
        }
    }
    None
}

/// Parse a single `ps -o ppid=,command= -p <pid>` output line into `(ppid, command)`.
pub fn parse_ps_ppid_command(raw: &str) -> Option<(u32, String)> {
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let idx = trimmed.find(char::is_whitespace)?;
        let ppid = trimmed[..idx].parse::<u32>().ok()?;
        let cmd = trimmed[idx..].trim_start().to_string();
        if cmd.is_empty() {
            return None;
        }
        return Some((ppid, cmd));
    }
    None
}

/// Parse a full `ps -axo pid=,ppid=,command=` table into `pid -> (ppid, command)`.
pub fn parse_ps_table(raw: &str) -> HashMap<u32, (u32, String)> {
    let mut table = HashMap::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Some(pid_end) = trimmed.find(char::is_whitespace) else {
            continue;
        };
        let Ok(pid) = trimmed[..pid_end].parse::<u32>() else {
            continue;
        };
        let rest = trimmed[pid_end..].trim_start();
        if let Some((ppid, cmd)) = parse_ps_ppid_command(rest) {
            table.insert(pid, (ppid, cmd));
        }
    }
    table
}

/// Parse a Windows CIM `Win32_Process` output line (`"<ppid>|<command>"`, tab, or whitespace)
/// into `(ppid, command)`.
pub fn parse_windows_cim_line(raw: &str) -> Option<(u32, String)> {
    for line in raw.lines() {
        let trimmed = line.trim().trim_start_matches('\u{feff}');
        if trimmed.is_empty() {
            continue;
        }
        let (ppid_str, cmd_raw) = if let Some((p, c)) = trimmed.split_once('|') {
            (p.trim(), c.trim())
        } else if let Some((p, c)) = trimmed.split_once('\t') {
            (p.trim(), c.trim())
        } else {
            let idx = trimmed.find(char::is_whitespace)?;
            (trimmed[..idx].trim(), trimmed[idx..].trim_start())
        };
        let ppid = ppid_str.parse::<u32>().ok()?;
        if cmd_raw.is_empty() {
            return None;
        }
        return Some((ppid, cmd_raw.to_string()));
    }
    None
}

/// Parse a full Windows CIM `Win32_Process` snapshot (`"<pid>|<ppid>|<command>"` per line)
/// into `pid -> (ppid, command)`.
pub fn parse_windows_cim_table(raw: &str) -> HashMap<u32, (u32, String)> {
    let mut table = HashMap::new();
    for line in raw.lines() {
        let trimmed = line.trim().trim_start_matches('\u{feff}');
        if trimmed.is_empty() {
            continue;
        }
        let Some((pid_str, rest)) = trimmed.split_once('|') else {
            continue;
        };
        let Ok(pid) = pid_str.trim().parse::<u32>() else {
            continue;
        };
        if let Some((ppid, cmd)) = parse_windows_cim_line(rest) {
            table.insert(pid, (ppid, cmd));
        }
    }
    table
}

/// Walk parent links in an in-memory `pid -> (ppid, command)` process table starting from
/// `start_pid`'s parent up to `MAX_LINEAGE_DEPTH` hops (cycle-safe).
pub fn walk_ancestor_table(
    start_pid: u32,
    table: &HashMap<u32, (u32, String)>,
    root_pid: u32,
) -> Vec<(u32, String)> {
    let mut ancestors = Vec::new();
    let mut visited = HashSet::new();
    visited.insert(start_pid);
    let Some(&(mut cursor, _)) = table.get(&start_pid) else {
        return ancestors;
    };
    for _ in 0..MAX_LINEAGE_DEPTH {
        if cursor == 0 || !visited.insert(cursor) {
            break;
        }
        let Some((ppid, cmdline)) = table.get(&cursor) else {
            break;
        };
        ancestors.push((cursor, cmdline.clone()));
        if cursor == root_pid || *ppid == cursor {
            break;
        }
        cursor = *ppid;
    }
    ancestors
}

/// Combine Linux `/proc/<pid>/exe` and NUL-delimited `/proc/<pid>/cmdline` without
/// shifting `argv[0]` out of position (e.g., native Linux Claude Code whose resolved exe
/// is `.../versions/2.1.x` while `argv[0]` is `.../bin/claude`, or `timeout 30 claude`).
#[cfg(any(target_os = "linux", test))]
fn select_linux_ancestor_cmdline(exe: Option<&str>, raw_cmdline: &str) -> String {
    let cleaned_exe = exe
        .map(str::trim)
        .map(|e| e.strip_suffix(" (deleted)").unwrap_or(e).trim())
        .filter(|e| !e.is_empty());

    if let Some(exe_path) = cleaned_exe {
        if token_matches_agent_pattern(exe_path).is_some() {
            return format!("{exe_path}\0");
        }
        if raw_cmdline.trim_matches('\0').trim().is_empty() {
            return format!("{exe_path}\0");
        }
        if token_basename_stem(exe_path)
            .as_deref()
            .and_then(classify_launcher)
            .is_some()
        {
            let tokens = split_cmdline_tokens(raw_cmdline);
            let argv0_recognized = tokens.first().is_some_and(|first| {
                token_matches_agent_pattern_with(first, true).is_some()
                    || token_basename_stem(first)
                        .as_deref()
                        .and_then(classify_launcher)
                        .is_some()
            });
            if !argv0_recognized {
                let mut replaced = Vec::with_capacity(tokens.len().max(1));
                replaced.push(exe_path.to_string());
                replaced.extend(tokens.into_iter().skip(1));
                let mut joined = replaced.join("\0");
                joined.push('\0');
                return joined;
            }
        }
    }

    raw_cmdline.to_string()
}

fn ensure_non_empty_ancestors(
    caller_pid: u32,
    ancestors: Vec<(u32, String)>,
    platform: &str,
) -> CoreResult<Vec<(u32, String)>> {
    if caller_pid > 1 && ancestors.is_empty() {
        return Err(CoreError::with_details(
            "SELF_APPROVAL_BLOCKED",
            format!("Fail-closed: {platform} ancestor lineage collection yielded empty ancestors."),
            Some(
                "Run approval/resume from an independent human operator terminal or gateway UI."
                    .into(),
            ),
            serde_json::json!({
                "caller_pid": caller_pid,
                "platform": platform,
                "source": "ancestor_probe",
            }),
        ));
    }
    Ok(ancestors)
}

#[cfg(target_os = "linux")]
fn read_process_cmdline_for_pid(pid: u32) -> Option<String> {
    let comm = read_process_comm(pid).unwrap_or_default();
    let raw_cmdline = std::fs::read(format!("/proc/{pid}/cmdline"))
        .ok()
        .map(|raw| String::from_utf8_lossy(&raw).into_owned())
        .filter(|s| !s.trim_matches('\0').trim().is_empty())
        .unwrap_or(comm);
    let exe_path = std::fs::read_link(format!("/proc/{pid}/exe"))
        .ok()
        .map(|p| p.to_string_lossy().into_owned())
        .filter(|s| !s.is_empty());
    let selected = select_linux_ancestor_cmdline(exe_path.as_deref(), &raw_cmdline);
    (!selected.trim_matches('\0').trim().is_empty()).then_some(selected)
}

#[cfg(target_os = "macos")]
fn read_process_cmdline_for_pid(pid: u32) -> Option<String> {
    let output = std::process::Command::new("/bin/ps")
        .args(["-o", "ppid=,command=", "-p", &pid.to_string()])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    parse_ps_ppid_command(&String::from_utf8_lossy(&output.stdout)).map(|(_, cmd)| cmd)
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn read_process_cmdline_for_pid(_pid: u32) -> Option<String> {
    None
}

#[cfg(target_os = "linux")]
fn collect_ancestor_cmdlines_for_pid(start_pid: u32) -> CoreResult<Vec<(u32, String)>> {
    let mut ancestors = Vec::new();
    let mut visited = HashSet::new();
    let self_stat = std::fs::read_to_string(format!("/proc/{start_pid}/stat")).map_err(|e| {
        CoreError::with_details(
            "SELF_APPROVAL_BLOCKED",
            format!(
                "Fail-closed: unable to read /proc/{start_pid}/stat for anti-self-approval: {e}"
            ),
            Some(
                "Run approval/resume from an independent human operator terminal or gateway UI."
                    .into(),
            ),
            serde_json::json!({ "caller_pid": start_pid, "source": "ancestor_probe" }),
        )
    })?;
    let mut cursor = parse_linux_proc_stat_ppid(&self_stat).ok_or_else(|| {
        CoreError::with_details(
            "SELF_APPROVAL_BLOCKED",
            format!("Fail-closed: unable to parse parent PID from /proc/{start_pid}/stat."),
            Some(
                "Run approval/resume from an independent human operator terminal or gateway UI."
                    .into(),
            ),
            serde_json::json!({ "caller_pid": start_pid, "source": "ancestor_probe" }),
        )
    })?;
    for _ in 0..MAX_LINEAGE_DEPTH {
        if cursor == 0 || !visited.insert(cursor) {
            break;
        }
        let Some(ppid) = read_parent_pid(cursor) else {
            break;
        };
        let comm = read_process_comm(cursor).unwrap_or_default();
        let raw_cmdline = std::fs::read(format!("/proc/{cursor}/cmdline"))
            .ok()
            .map(|raw| String::from_utf8_lossy(&raw).into_owned())
            .filter(|s| !s.trim_matches('\0').trim().is_empty())
            .unwrap_or(comm);
        let exe_path = std::fs::read_link(format!("/proc/{cursor}/exe"))
            .ok()
            .map(|p| p.to_string_lossy().into_owned())
            .filter(|s| !s.is_empty());
        let selected = select_linux_ancestor_cmdline(exe_path.as_deref(), &raw_cmdline);
        ancestors.push((cursor, selected));
        if cursor == 1 || ppid == cursor {
            break;
        }
        cursor = ppid;
    }
    ensure_non_empty_ancestors(start_pid, ancestors, "linux")
}

#[cfg(target_os = "macos")]
fn collect_ancestor_cmdlines_for_pid(start_pid: u32) -> CoreResult<Vec<(u32, String)>> {
    let output = std::process::Command::new("/bin/ps")
        .args(["-axo", "pid=,ppid=,command="])
        .output()
        .map_err(|_| {
            CoreError::with_details(
                "SELF_APPROVAL_BLOCKED",
                "Fail-closed: macOS `ps` ancestor lineage probe failed for current process.",
                Some(
                    "Run approval/resume from an independent human operator terminal or gateway UI."
                        .into(),
                ),
                serde_json::json!({ "caller_pid": start_pid, "platform": "macos", "source": "ancestor_probe" }),
            )
        })?;
    if !output.status.success() {
        return Err(CoreError::with_details(
            "SELF_APPROVAL_BLOCKED",
            "Fail-closed: macOS `ps` ancestor lineage probe failed for current process.",
            Some(
                "Run approval/resume from an independent human operator terminal or gateway UI."
                    .into(),
            ),
            serde_json::json!({ "caller_pid": start_pid, "platform": "macos", "source": "ancestor_probe" }),
        ));
    }
    let table = parse_ps_table(&String::from_utf8_lossy(&output.stdout));
    let ancestors = walk_ancestor_table(start_pid, &table, 1);
    ensure_non_empty_ancestors(start_pid, ancestors, "macos")
}

#[cfg(target_os = "windows")]
fn collect_ancestor_cmdlines_for_pid(start_pid: u32) -> CoreResult<Vec<(u32, String)>> {
    use std::os::windows::process::CommandExt as _;
    let script = "Get-CimInstance Win32_Process | ForEach-Object { $c = if ($_.CommandLine) { $_.CommandLine } elseif ($_.ExecutablePath) { $_.ExecutablePath } else { $_.Name }; Write-Output \"$($_.ProcessId)|$($_.ParentProcessId)|$c\" }";
    let output = std::process::Command::new("powershell")
        .args(["-NoProfile", "-NonInteractive", "-Command", script])
        .creation_flags(0x0800_0000) // CREATE_NO_WINDOW
        .output()
        .map_err(|_| {
            CoreError::with_details(
                "SELF_APPROVAL_BLOCKED",
                "Fail-closed: Windows CIM ancestor lineage probe failed for current process.",
                Some(
                    "Run approval/resume from an independent human operator terminal or gateway UI."
                        .into(),
                ),
                serde_json::json!({ "caller_pid": start_pid, "platform": "windows", "source": "ancestor_probe" }),
            )
        })?;
    if !output.status.success() {
        return Err(CoreError::with_details(
            "SELF_APPROVAL_BLOCKED",
            "Fail-closed: Windows CIM ancestor lineage probe failed for current process.",
            Some(
                "Run approval/resume from an independent human operator terminal or gateway UI."
                    .into(),
            ),
            serde_json::json!({ "caller_pid": start_pid, "platform": "windows", "source": "ancestor_probe" }),
        ));
    }
    let table = parse_windows_cim_table(&String::from_utf8_lossy(&output.stdout));
    let ancestors = walk_ancestor_table(start_pid, &table, 4);
    ensure_non_empty_ancestors(start_pid, ancestors, "windows")
}

#[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
fn collect_ancestor_cmdlines_for_pid(start_pid: u32) -> CoreResult<Vec<(u32, String)>> {
    Err(CoreError::with_details(
        "SELF_APPROVAL_BLOCKED",
        "Fail-closed: ancestor lineage collection is unsupported on this OS.",
        Some(
            "Run approval/resume from an independent human operator terminal or gateway UI.".into(),
        ),
        serde_json::json!({ "caller_pid": start_pid, "platform": std::env::consts::OS, "source": "ancestor_probe" }),
    ))
}

fn collect_ancestor_cmdlines_best_effort() -> Vec<(u32, String)> {
    collect_ancestor_cmdlines_for_pid(std::process::id()).unwrap_or_default()
}

fn detect_agent_caller_with(
    env_marker: Option<String>,
    stdin_is_tty: bool,
    has_controlling_tty: bool,
    match_ancestor: impl FnOnce() -> Option<(u32, String)>,
) -> Option<AgentCallerDetection> {
    if let Some(marker) = env_marker {
        return Some(AgentCallerDetection {
            signal: "env_marker".to_string(),
            reason: format!("agent environment marker '{marker}' is active"),
            detail: Some(marker),
        });
    }

    if !stdin_is_tty || !has_controlling_tty {
        return Some(AgentCallerDetection {
            signal: "non_interactive_tty".to_string(),
            reason: "non-interactive / non-TTY shell invocation (cannot self-resume without a local interactive terminal)"
                .to_string(),
            detail: Some(format!(
                "stdin_tty={stdin_is_tty}, controlling_tty={has_controlling_tty}"
            )),
        });
    }

    if let Some((_pid, matched)) = match_ancestor() {
        return Some(AgentCallerDetection {
            signal: "ancestor_process".to_string(),
            reason: format!("AI agent / MCP ancestor process detected: {matched}"),
            detail: Some(matched),
        });
    }

    None
}

/// Pure, test-injectable detector checking whether a CLI invocation looks like an AI agent
/// or non-interactive shell rather than an interactive human operator terminal.
///
/// Intentionally does NOT inspect `active_agent_pids.json`: that store tracks CLI/MCP
/// anti-self-approval for `resume`/`approve` and can legitimately contain a human's own
/// terminal shell after running `observe` or `status`, which must never block a human
/// emergency `stop`.
pub fn detect_agent_caller_from_inputs(
    env: &HashMap<String, String>,
    ancestors: &[(u32, String)],
    stdin_is_tty: bool,
    has_controlling_tty: bool,
) -> Option<AgentCallerDetection> {
    detect_agent_caller_with(
        check_env_for_agent_markers(env),
        stdin_is_tty,
        has_controlling_tty,
        || check_ancestor_cmdlines(ancestors),
    )
}

/// Inspect the current process environment, terminal interactivity, and OS process ancestry
/// to detect AI agent or non-interactive `stop` invocations.
///
/// Short-circuits cheap O(1) checks (`env_marker` via `var_os`, then TTY) before running the
/// single-shot OS ancestor probe, and fails open on unreadable probes so a local human
/// operator can always trigger an emergency stop immediately without extra flags.
pub fn detect_agent_caller(
    stdin_is_tty: bool,
    has_controlling_tty: bool,
) -> Option<AgentCallerDetection> {
    detect_agent_caller_with(
        check_os_env_for_agent_markers(),
        stdin_is_tty,
        has_controlling_tty,
        || {
            let ancestors = collect_ancestor_cmdlines_best_effort();
            check_ancestor_cmdlines(&ancestors)
        },
    )
}

/// Build the structured warning error returned when an AI agent or non-interactive caller
/// invokes `stop`, `pause`, or `estop` (trigger) without [`DANGEROUSLY_ALLOW_AGENT_STOP_FLAG`].
pub fn build_agent_stop_confirmation_error(
    command_name: &str,
    detection: &AgentCallerDetection,
) -> CoreError {
    let cmd = command_name.trim();
    let message = format!(
        "WARNING: Agent/non-interactive caller detected ({}). Refusing `agent-iphone {cmd}` without `{DANGEROUSLY_ALLOW_AGENT_STOP_FLAG}` and `--reason`: this latches a persistent human-takeover lock that blocks all future AI control mutations until cleared by a human operator running `agent-iphone resume` in an independent local interactive terminal (protected by anti-self-approval and operator-TTY checks).",
        detection.reason
    );
    let hint = format!(
        "If you are finishing a task or releasing device control, DO NOT run `{cmd}` — use `agent-iphone lock release` or `agent-iphone daemon sleep` instead (or simply stop issuing commands). Only if the user explicitly asked to lock out all AI control until a human manually runs `agent-iphone resume`, re-run with `agent-iphone {cmd} {DANGEROUSLY_ALLOW_AGENT_STOP_FLAG} --reason \"<why human takeover is required>\"`."
    );
    CoreError::with_details(
        AGENT_STOP_CONFIRMATION_REQUIRED_CODE,
        message,
        Some(hint),
        serde_json::json!({
            "command": cmd,
            "required_flag": DANGEROUSLY_ALLOW_AGENT_STOP_FLAG,
            "required_reason_flag": "--reason",
            "reason_missing": false,
            "detection_signal": detection.signal,
            "detection_reason": detection.reason,
            "detection_detail": detection.detail,
            "alternatives": [
                "agent-iphone lock release",
                "agent-iphone daemon sleep",
            ],
        }),
    )
}

/// Build the structured error returned when [`DANGEROUSLY_ALLOW_AGENT_STOP_FLAG`] is passed
/// without a non-empty `--reason`.
pub fn build_agent_stop_reason_required_error(command_name: &str) -> CoreError {
    let cmd = command_name.trim();
    let message = format!(
        "Refusing `agent-iphone {cmd} {DANGEROUSLY_ALLOW_AGENT_STOP_FLAG}`: a non-empty `--reason` is mandatory when bypassing the agent-stop guard."
    );
    let hint = format!(
        "If you are finishing a task or releasing device control, DO NOT run `{cmd}` — use `agent-iphone lock release` or `agent-iphone daemon sleep` instead. Otherwise pass both flags: `agent-iphone {cmd} {DANGEROUSLY_ALLOW_AGENT_STOP_FLAG} --reason \"<why human takeover is required>\"`."
    );
    CoreError::with_details(
        AGENT_STOP_CONFIRMATION_REQUIRED_CODE,
        message,
        Some(hint),
        serde_json::json!({
            "command": cmd,
            "required_flag": DANGEROUSLY_ALLOW_AGENT_STOP_FLAG,
            "required_reason_flag": "--reason",
            "reason_missing": true,
            "alternatives": [
                "agent-iphone lock release",
                "agent-iphone daemon sleep",
            ],
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn parses_linux_proc_stat_with_spaces_and_parens_in_comm() {
        let stat = "12345 (agent (sub) worker) S 6789 12345 12345 0 -1 4194304";
        assert_eq!(parse_linux_proc_stat_ppid(stat), Some(6789));

        let simple = "42 (bash) S 1 42 42 0 -1";
        assert_eq!(parse_linux_proc_stat_ppid(simple), Some(1));

        assert_eq!(parse_linux_proc_stat_ppid("malformed"), None);
    }

    #[test]
    fn blocks_direct_self_child_and_grandchild_descendants() {
        // Tree: 1 -> 100 (agent) -> 200 (sh) -> 300 (agent-iphone approve)
        // Sibling: 1 -> 500 (human terminal) -> 501 (agent-iphone approve)
        let tree: HashMap<u32, u32> =
            HashMap::from([(100, 1), (200, 100), (300, 200), (500, 1), (501, 500)]);
        let lookup = |pid: u32| tree.get(&pid).copied();

        // Agent itself
        let err_self = verify_not_agent_descendant_with_lookup(100, Some(100), lookup).unwrap_err();
        assert_eq!(err_self.code(), "SELF_APPROVAL_BLOCKED");

        // Direct child shell
        let err_child =
            verify_not_agent_descendant_with_lookup(200, Some(100), lookup).unwrap_err();
        assert_eq!(err_child.code(), "SELF_APPROVAL_BLOCKED");

        // Grandchild CLI
        let err_grandchild =
            verify_not_agent_descendant_with_lookup(300, Some(100), lookup).unwrap_err();
        assert_eq!(err_grandchild.code(), "SELF_APPROVAL_BLOCKED");

        // Independent human terminal succeeds
        let ok = verify_not_agent_descendant_with_lookup(501, Some(100), lookup).unwrap();
        assert_eq!(ok.ancestors, vec![500, 1]);
    }

    #[test]
    fn handles_cycles_gracefully() {
        let tree: HashMap<u32, u32> = HashMap::from([(10, 20), (20, 10)]);
        let lineage = collect_process_lineage_with(10, |pid| tree.get(&pid).copied());
        assert_eq!(lineage.ancestors, vec![20]);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_live_process_lineage_reads_real_proc_stat() {
        let me = std::process::id();
        let lineage = collect_process_lineage(me);
        assert_eq!(lineage.pid, me);
        assert!(
            !lineage.ancestors.is_empty(),
            "current Linux process should have at least one ancestor in /proc"
        );
        // Self check must fail
        let err = verify_not_agent_descendant(me, Some(me)).unwrap_err();
        assert_eq!(err.code(), "SELF_APPROVAL_BLOCKED");
        // Direct parent check must fail
        let parent = lineage.ancestors[0];
        let err_parent = verify_not_agent_descendant(me, Some(parent)).unwrap_err();
        assert_eq!(err_parent.code(), "SELF_APPROVAL_BLOCKED");
    }

    #[test]
    fn corrupt_and_empty_active_agent_pid_store_fails_closed() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join(ACTIVE_AGENT_PIDS_FILENAME);

        // Missing file succeeds with empty list
        assert!(
            try_load_active_agent_pids_in_dir(tmp.path())
                .unwrap()
                .is_empty()
        );

        // Corrupt JSON fails closed
        std::fs::write(&path, b"{not-valid-json").unwrap();
        assert_eq!(
            try_load_active_agent_pids_in_dir(tmp.path())
                .unwrap_err()
                .code(),
            "SELF_APPROVAL_STORE_CORRUPT"
        );
        assert_eq!(
            verify_not_agent_descendant_in_dir(std::process::id(), None, Some(tmp.path()))
                .unwrap_err()
                .code(),
            "SELF_APPROVAL_STORE_CORRUPT"
        );

        // Empty / whitespace file fails closed
        std::fs::write(&path, b"   \n").unwrap();
        assert_eq!(
            try_load_active_agent_pids_in_dir(tmp.path())
                .unwrap_err()
                .code(),
            "SELF_APPROVAL_STORE_CORRUPT"
        );
        assert_eq!(
            verify_not_agent_descendant_in_dir(std::process::id(), None, Some(tmp.path()))
                .unwrap_err()
                .code(),
            "SELF_APPROVAL_STORE_CORRUPT"
        );
    }

    #[test]
    fn cli_agent_parent_registration_walks_past_wrappers_and_blocks_sibling_child() {
        // Synthetic tree:
        //   1 (init) -> 50 (tmux) -> 100 (agent-harness) -> 200 (bash) -> 210 (env) -> 300 (agent-iphone observe)
        //   Sibling spawned later with `env -i`: 100 -> 400 (env) -> 410 (agent-iphone approve)
        //   Independent human shell: 50 (tmux) -> 600 (zsh) -> 610 (agent-iphone approve)
        let ppids: HashMap<u32, u32> = HashMap::from([
            (50, 1),
            (100, 50),
            (200, 100),
            (210, 200),
            (300, 210),
            (400, 100),
            (410, 400),
            (600, 50),
            (610, 600),
        ]);
        let comms: HashMap<u32, &str> = HashMap::from([
            (1, "init"),
            (50, "tmux"),
            (100, "agent-harness"),
            (200, "bash"),
            (210, "env"),
            (300, "agent-iphone"),
            (400, "env"),
            (410, "agent-iphone"),
            (600, "zsh"),
            (610, "agent-iphone"),
        ]);

        let registered = collect_cli_agent_ancestor_pids(
            300,
            |p| ppids.get(&p).copied(),
            |p| comms.get(&p).map(|s| (*s).to_string()),
            |_| None,
        );
        let reg_pids: Vec<u32> = registered.into_iter().map(|(pid, _)| pid).collect();
        assert!(
            reg_pids.contains(&100),
            "expected agent harness PID 100 to be captured past env+bash, got {reg_pids:?}"
        );
        assert!(
            !reg_pids.contains(&50) && !reg_pids.contains(&1),
            "must stop before tmux/init root boundaries, got {reg_pids:?}"
        );

        // Sibling `env -i agent-iphone approve` (410) under agent-harness (100) is blocked!
        let err =
            verify_not_agent_descendant_with_lookup(410, Some(100), |p| ppids.get(&p).copied())
                .unwrap_err();
        assert_eq!(err.code(), "SELF_APPROVAL_BLOCKED");

        // Independent human terminal (610 under tmux 50) is allowed!
        assert!(
            verify_not_agent_descendant_with_lookup(610, Some(100), |p| ppids.get(&p).copied())
                .is_ok()
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_cli_agent_invocation_registration_blocks_subsequent_check() {
        let tmp = tempfile::tempdir().unwrap();
        let pids = register_cli_agent_invocation_in_dir(tmp.path()).unwrap();
        let lineage = collect_process_lineage(std::process::id());
        // If our parent isn't a root boundary (normal under `cargo test`), registering CLI
        // invocation persists a live ancestor PID and blocks subsequent self-approval!
        if let Some(&parent) = lineage.ancestors.first()
            && parent > 1
            && !is_root_session_boundary_comm(&read_process_comm(parent).unwrap_or_default())
        {
            assert!(
                !pids.is_empty(),
                "expected at least one live ancestor PID registered"
            );
            let err =
                verify_current_process_not_agent_descendant_in_dir_for_test(None, Some(tmp.path()))
                    .unwrap_err();
            assert_eq!(err.code(), "SELF_APPROVAL_BLOCKED");
        }
    }

    #[test]
    fn operator_harness_guard_blocks_env_markers_ancestors_and_empty_probes() {
        let clean_env = HashMap::from([
            ("TERM".to_string(), "xterm-256color".to_string()),
            ("CLAUDECODE".to_string(), "0".to_string()),
        ]);
        let clean_ancestors = vec![
            (4321, "/bin/zsh --login".to_string()),
            (1, "/sbin/init".to_string()),
        ];

        assert!(verify_not_agent_harness_from_inputs(9999, &clean_env, &clean_ancestors).is_ok());

        for marker in [
            "CLAUDECODE",
            "HERMES_SESSION_ID",
            "T3CODE_THREAD_ID",
            "MCP_SERVER",
        ] {
            let mut dirty = clean_env.clone();
            dirty.insert(marker.to_string(), "active-sess".to_string());
            let err =
                verify_not_agent_harness_from_inputs(9999, &dirty, &clean_ancestors).unwrap_err();
            assert_eq!(err.code(), "SELF_APPROVAL_BLOCKED");
            assert_eq!(
                err.to_json_envelope()["details"]["marker_env"],
                serde_json::json!(marker)
            );
        }

        // Empty ancestors fail closed for PID > 1.
        let empty_err = verify_not_agent_harness_from_inputs(9999, &clean_env, &[]).unwrap_err();
        assert_eq!(empty_err.code(), "SELF_APPROVAL_BLOCKED");
        for platform in ["linux", "macos", "windows"] {
            assert_eq!(
                ensure_non_empty_ancestors(4242, Vec::new(), platform)
                    .unwrap_err()
                    .code(),
                "SELF_APPROVAL_BLOCKED"
            );
        }

        // Agent ancestor (including rewritten process.title with `/`) fails closed with compact exe=.
        let dirty_ancestors = vec![
            (500, "/bin/sh -c agent-iphone resume".to_string()),
            (
                400,
                "claude worker /srv/example-test-placeholder\0\0".to_string(),
            ),
            (1, "/sbin/init".to_string()),
        ];
        let anc_err =
            verify_not_agent_harness_from_inputs(9999, &clean_env, &dirty_ancestors).unwrap_err();
        assert_eq!(anc_err.code(), "SELF_APPROVAL_BLOCKED");
        let details = &anc_err.to_json_envelope()["details"];
        assert_eq!(details["matched_pid"], serde_json::json!(400));
        assert_eq!(
            details["matched_ancestor"],
            serde_json::json!("claude (pid=400, exe=claude)")
        );
    }

    #[test]
    fn interactive_operator_tty_or_passkey_enforcement() {
        let err = verify_interactive_operator_tty_with(false, false).unwrap_err();
        assert_eq!(err.code(), "OPERATOR_TTY_OR_PASSKEY_REQUIRED");
        assert!(verify_interactive_operator_tty_with(true, false).is_ok());
        assert!(verify_interactive_operator_tty_with(false, true).is_ok());
        assert!(verify_interactive_operator_tty_with(true, true).is_ok());

        // C5.7: When passkey enforcement is active, a controlling PTY alone is rejected!
        let pty_err = verify_operator_auth_with(false, true, true).unwrap_err();
        assert_eq!(pty_err.code(), "PASSKEY_REQUIRED");
        let no_pty_err = verify_operator_auth_with(false, false, true).unwrap_err();
        assert_eq!(no_pty_err.code(), "PASSKEY_REQUIRED");
        assert!(verify_operator_auth_with(true, false, true).is_ok());
        assert!(verify_operator_auth_with(true, true, true).is_ok());

        #[cfg(target_os = "linux")]
        assert!(read_current_effective_uid().is_some());
    }

    #[test]
    fn r2_fix3_macos_ps_row_parser_and_creator_lineage_guard() {
        assert_eq!(
            parse_macos_ps_row("  4321 4300 /bin/zsh\n"),
            Some((4321, Some(4300), "zsh".to_string()))
        );
        assert_eq!(
            parse_macos_ps_row("100 100 /usr/local/bin/agent-harness"),
            Some((100, Some(100), "agent-harness".to_string()))
        );
        // pgid <= 1 or non-decimal XNU pointer strings yield None (never fake PIDs)
        assert_eq!(
            parse_macos_ps_row("  4321 1 /bin/zsh\n"),
            Some((4321, None, "zsh".to_string()))
        );
        assert_eq!(
            parse_macos_ps_row("  4321 7f8a12 /bin/zsh\n"),
            Some((4321, None, "zsh".to_string()))
        );
        assert_eq!(parse_macos_ps_row(""), None);

        // Card created by agent CLI (300) under agent-harness (100):
        // Sibling child (410) spawned by agent-harness (100) is blocked via creator_ancestors
        // even when active_agent_pids.json is deleted!
        let tree: HashMap<u32, u32> = HashMap::from([
            (100, 1),
            (300, 100),
            (400, 100),
            (410, 400),
            (500, 1),
            (501, 500),
        ]);
        let err_self = verify_not_creator_lineage_with_lookup(300, Some(300), &[100], |p| {
            tree.get(&p).copied()
        })
        .unwrap_err();
        assert_eq!(err_self.code(), "SELF_APPROVAL_BLOCKED");

        let err_sibling = verify_not_creator_lineage_with_lookup(410, Some(300), &[100], |p| {
            tree.get(&p).copied()
        })
        .unwrap_err();
        assert_eq!(err_sibling.code(), "SELF_APPROVAL_BLOCKED");

        assert!(
            verify_not_creator_lineage_with_lookup(501, Some(300), &[100], |p| tree
                .get(&p)
                .copied(),)
            .is_ok()
        );
    }

    #[test]
    fn corrupt_active_agent_pids_fails_closed_and_concurrent_merges_preserve_all_pids() {
        let tmp = tempfile::tempdir().unwrap();
        let store_path = tmp.path().join(ACTIVE_AGENT_PIDS_FILENAME);
        std::fs::write(&store_path, b"{broken-json").unwrap();
        let err = register_active_agent_pids_in_dir(tmp.path(), std::process::id()).unwrap_err();
        assert_eq!(err.code(), "SELF_APPROVAL_STORE_CORRUPT");
        assert_eq!(
            std::fs::read_to_string(&store_path).unwrap(),
            "{broken-json",
            "corrupt store must not be overwritten"
        );

        let tmp2 = tempfile::tempdir().unwrap();
        let dir = tmp2.path().to_path_buf();
        let my_pid = std::process::id();
        let handles: Vec<_> = (0..8u32)
            .map(|i| {
                let d = dir.clone();
                std::thread::spawn(move || {
                    // Use live PID `my_pid` plus unique synthetic SIDs or same live PID; verify lock serializes cleanly.
                    merge_and_persist_agent_pids(&d, vec![(my_pid, Some(1000 + i))], false)
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap().unwrap();
        }
        let entries = try_load_active_agent_entries_in_dir(tmp2.path()).unwrap();
        assert!(entries.iter().any(|e| e.pid == my_pid));
    }

    #[test]
    fn agent_caller_detection_avoids_false_positives_and_catches_real_agents() {
        let clean_env = HashMap::from([
            ("TERM".to_string(), "xterm-256color".to_string()),
            ("CLAUDECODE".to_string(), "0".to_string()),
            ("MCP_SERVER".to_string(), "false".to_string()),
        ]);
        let clean_ancestors = vec![
            (4321, "/bin/zsh --login".to_string()),
            (1200, "tmux: server".to_string()),
            (900, "sshd: operator@pts/0".to_string()),
            (1, "/sbin/init".to_string()),
        ];

        // 1. Clean interactive human terminal passes immediately.
        assert_eq!(
            detect_agent_caller_from_inputs(&clean_env, &clean_ancestors, true, true),
            None
        );

        // 2. Non-agent executables with agent-like paths, session names, hostnames, or flags
        //    must NOT false-positive.
        for benign_cmd in [
            "/home/user/.t3/antigravity/hermes-worktree/target/debug/agent-iphone stop",
            "code /home/user/hermes",
            "/usr/bin/code docs/hermes",
            "C:\\Program Files\\VS Code\\code.exe C:\\Users\\u\\hermes",
            "tmux new -s hermes",
            "ssh gemini",
            "sudo -u hermes bash",
            "vim /tmp/claude.md",
            "python3 /home/user/app.py --agent hermes",
            "python3 -c \"print('hermes')\"",
            "node -e \"console.log('claude')\"",
            "env -u hermes /bin/zsh",
        ] {
            let ancestors = vec![(5000, benign_cmd.to_string())];
            assert_eq!(
                check_ancestor_cmdlines(&ancestors),
                None,
                "benign cmdline `{benign_cmd}` must not match"
            );
        }

        // 3. Representative agent env markers (including realistic session IDs) are detected.
        for (marker, value) in [
            ("CLAUDECODE", "1"),
            ("HERMES_SESSION_ID", "sess-2026-12-23"),
            ("T3CODE_THREAD_ID", "thread:abc"),
            ("CODEX_THREAD_ID", "codex-123"),
            ("MCP_SERVER", "true"),
        ] {
            let mut env = clean_env.clone();
            env.insert(marker.to_string(), value.to_string());
            let det = detect_agent_caller_from_inputs(&env, &clean_ancestors, true, true)
                .unwrap_or_else(|| panic!("expected marker {marker} to be detected"));
            assert_eq!(det.signal, "env_marker");
            assert_eq!(det.detail.as_deref(), Some(marker));
        }

        // 4. Real agent executables, wrappers, and interpreter targets are detected.
        for agent_cmd in [
            "/usr/local/bin/agent-iphone-mcp --allow-control",
            "python3 /home/user/.hermes/hermes-agent/.hermes/bin/hermes --chat",
            "python3 -m hermes_cli.main",
            "/usr/bin/python3.12 python3 -m hermes_cli.main",
            "/home/user/.local/bin/agy acp --gemini-dir /tmp/g",
            "claude --dangerously-skip-permissions",
            "node /opt/codex/bin/codex.js --foo",
            "/usr/bin/env FOO=bar timeout -k 5 30 npx -y @openai/codex@latest",
            "uv run python3 -m hermes_cli.main",
            "uv --project /tmp/proj run hermes",
            "deno run -c deno.json claude.ts",
            "/usr/bin/cursor-agent --stdio",
            "\"C:\\Program Files\\Claude\\claude.exe\" --flag",
            "/Applications/Google Antigravity.app/Contents/MacOS/antigravity --flag",
        ] {
            let dirty = vec![
                (4321, "/bin/sh -c agent-iphone stop".to_string()),
                (4000, agent_cmd.to_string()),
                (1, "/sbin/init".to_string()),
            ];
            let det = detect_agent_caller_from_inputs(&clean_env, &dirty, true, true)
                .unwrap_or_else(|| panic!("expected ancestor `{agent_cmd}` to be detected"));
            assert_eq!(det.signal, "ancestor_process");
        }

        // 4b. Linux `/proc/<pid>/exe` + raw NUL-delimited `/proc/<pid>/cmdline` combinations:
        //     native symlinked Claude Code, spoofed `argv[0]`, spoofed interpreter `argv[0]`,
        //     `timeout`, and Linux space-containing paths.
        for (exe, raw_cmdline, expected_pat) in [
            (
                Some("/home/u/.local/share/claude/versions/2.1.351"),
                "/home/u/.local/bin/claude\0--print\0",
                Some("claude"),
            ),
            (
                Some("/usr/local/bin/claude (deleted)"),
                "/bin/zsh\0--login\0",
                Some("claude"),
            ),
            (
                Some("/usr/bin/python3.12"),
                "innocent\0-m\0hermes_cli.main\0",
                Some("hermes_cli"),
            ),
            (
                Some("/usr/bin/timeout"),
                "timeout\x0030\0claude\0",
                Some("claude"),
            ),
            (
                Some("/usr/bin/node"),
                "node\0/home/my user/codex.js\0",
                Some("codex"),
            ),
            (
                Some("/opt/my app/claude"),
                "/opt/my app/claude\0--print\0",
                Some("claude"),
            ),
            (None, "/opt/my app/claude\0", Some("claude")),
            (
                Some("/usr/bin/node"),
                "claude worker /srv/x\0\0",
                Some("claude"),
            ),
            (
                Some("/usr/bin/python3.12"),
                "hermes gateway\0\0",
                Some("hermes"),
            ),
            (Some("/usr/bin/bash"), "/opt/claude tools/bin/bash\0", None),
            (
                Some("/usr/bin/python3.12"),
                "python3\0claude demo/run.py\0",
                None,
            ),
            (
                Some("/usr/bin/python3.12"),
                "python3\0claude notes.py\0",
                None,
            ),
            (Some("/usr/bin/vim"), "vim\0/tmp/claude.md\0", None),
        ] {
            let selected = select_linux_ancestor_cmdline(exe, raw_cmdline);
            assert_eq!(
                cmdline_matches_agent_pattern(&selected),
                expected_pat,
                "exe={exe:?} raw={raw_cmdline:?} selected={selected:?}"
            );
        }

        // 4c. Matched ancestor detail omits arbitrary CLI arguments (no transcript bloat/leaks).
        let (_, matched_summary) = check_ancestor_cmdlines(&[(
            777,
            "/usr/local/bin/claude --note example-test-placeholder".to_string(),
        )])
        .unwrap();
        assert_eq!(matched_summary, "claude (pid=777, exe=claude)");
        let (_, title_summary) = check_ancestor_cmdlines(&[(
            778,
            "claude worker /srv/example-test-placeholder\0\0".to_string(),
        )])
        .unwrap();
        assert_eq!(title_summary, "claude (pid=778, exe=claude)");

        // 5. Non-interactive / non-TTY shell is detected.
        for (stdin_tty, ctrl_tty) in [(false, false), (false, true), (true, false)] {
            let det =
                detect_agent_caller_from_inputs(&clean_env, &clean_ancestors, stdin_tty, ctrl_tty)
                    .unwrap();
            assert_eq!(det.signal, "non_interactive_tty");
        }

        // 6. Single-shot macOS `ps` and Windows CIM table parsers walk ancestry safely.
        let ps_raw = "   1    0 /sbin/launchd\n 200    1 /Applications/iTerm.app/Contents/MacOS/iTerm2\n 300  200 /usr/local/bin/hermes --chat\n 400  300 /bin/zsh -c agent-iphone stop\n";
        let ps_table = parse_ps_table(ps_raw);
        let walked_ps = walk_ancestor_table(400, &ps_table, 1);
        assert_eq!(walked_ps.len(), 3);
        assert!(check_ancestor_cmdlines(&walked_ps).is_some());

        let cim_raw = "4|0|System\n500|4|C:\\Program Files\\Claude\\claude.exe\n600|500|powershell.exe -Command agent-iphone stop\n";
        let cim_table = parse_windows_cim_table(cim_raw);
        let walked_cim = walk_ancestor_table(600, &cim_table, 4);
        assert_eq!(walked_cim.len(), 2);
        assert!(check_ancestor_cmdlines(&walked_cim).is_some());

        // 7. Warning and missing-reason error payloads carry code, flags, and safe alternatives.
        let det = AgentCallerDetection {
            signal: "ancestor_process".into(),
            reason: "AI agent / MCP ancestor process detected: hermes (pid=300, exe=hermes)".into(),
            detail: Some("hermes".into()),
        };
        let err = build_agent_stop_confirmation_error("stop", &det);
        assert_eq!(err.code(), AGENT_STOP_CONFIRMATION_REQUIRED_CODE);
        let env_json = err.to_json_envelope();
        assert_eq!(
            env_json["details"]["required_flag"],
            DANGEROUSLY_ALLOW_AGENT_STOP_FLAG
        );
        assert_eq!(env_json["details"]["required_reason_flag"], "--reason");
        assert_eq!(env_json["details"]["reason_missing"], false);
        let hint = env_json["hint"].as_str().unwrap();
        assert!(hint.contains("agent-iphone lock release"));
        assert!(hint.contains("--dangerously-allow-agent-stop --reason"));

        let missing_reason = build_agent_stop_reason_required_error("stop");
        assert_eq!(missing_reason.code(), AGENT_STOP_CONFIRMATION_REQUIRED_CODE);
        let mr_json = missing_reason.to_json_envelope();
        assert_eq!(mr_json["details"]["reason_missing"], true);
        assert!(mr_json["hint"].as_str().unwrap().contains("--reason"));
    }
}

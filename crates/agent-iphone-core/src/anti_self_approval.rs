//! Process-tree anti-self-approval guard (`#1b`).
//!
//! Blocks an autonomous agent process from spawning a child shell or helper CLI
//! to self-approve an approval card or self-resume after human takeover:
//! - Walks the OS process ancestry chain (`/proc/<pid>/stat` on Linux, safe fallback on other OSes)
//! - Compares caller PID & ancestors against an explicit `agent_pid` or `AGENT_IPHONE_AGENT_PID`
//! - Also honors the inherited `AGENT_IPHONE_AGENT_PROCESS` marker environment variable so
//!   child shells spawned on non-Linux hosts cannot bypass the check.

use std::collections::HashSet;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::{CoreError, CoreResult};
use crate::lifecycle::now_epoch_ms;

/// Environment variable storing the agent host PID whose descendants must not self-approve/resume.
pub const AGENT_PID_ENV: &str = "AGENT_IPHONE_AGENT_PID";

/// Inherited boolean marker environment variable indicating the process runs inside an agent subtree.
pub const AGENT_PROCESS_MARKER_ENV: &str = "AGENT_IPHONE_AGENT_PROCESS";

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

/// Convenience guard for CLI / gateway handlers: verifies the current process is not
/// running inside an agent subtree (checks both `AGENT_IPHONE_AGENT_PROCESS` marker
/// and process-tree ancestry against `explicit_agent_pid` / `AGENT_IPHONE_AGENT_PID`).
pub fn verify_current_process_not_agent_descendant(
    explicit_agent_pid: Option<u32>,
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

/// Verify that the current OS process is not inside an agent subtree (checking env marker,
/// `AGENT_IPHONE_AGENT_PID`, and disk-persisted `<runtime_dir>/active_agent_pids.json`).
pub fn verify_current_process_not_agent_descendant_in_dir(
    explicit_agent_pid: Option<u32>,
    runtime_dir: Option<&Path>,
) -> CoreResult<ProcessLineage> {
    let _ = verify_current_process_not_agent_descendant(explicit_agent_pid)?;
    verify_not_agent_descendant_in_dir(std::process::id(), explicit_agent_pid, runtime_dir)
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
            let err = verify_current_process_not_agent_descendant_in_dir(None, Some(tmp.path()))
                .unwrap_err();
            assert_eq!(err.code(), "SELF_APPROVAL_BLOCKED");
        }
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
}

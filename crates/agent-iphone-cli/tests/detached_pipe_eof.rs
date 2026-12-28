//! Cross-platform integration tests for `daemon start --detach` pipe-EOF hygiene,
//! singleton enforcement, `daemon stop` clean JSON output, Unix `SIGHUP` resilience,
//! and dual-boundary `--allow-control` diagnostics.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use serde_json::Value;

const BIN: &str = env!("CARGO_BIN_EXE_agent-iphone");

fn unique_endpoint(tmp_dir: &Path) -> String {
    let id = uuid::Uuid::new_v4().simple().to_string();
    #[cfg(windows)]
    {
        let _ = tmp_dir;
        format!(r"\\.\pipe\agent-iphone-test-{id}")
    }
    #[cfg(not(windows))]
    {
        tmp_dir.join(format!("d-{id}.sock")).display().to_string()
    }
}

struct CapturedRun {
    status: ExitStatus,
    stdout: String,
    stderr: String,
    elapsed: Duration,
}

/// Run a child command with BOTH stdout and stderr piped and concurrently drained under a
/// strict wall-clock deadline. Fails immediately if a detached grandchild inherits stdout/stderr
/// and prevents pipe EOF (exact Issue #52 Windows SSH hang regression).
fn run_with_pipe_eof_deadline(mut cmd: Command, timeout: Duration) -> CapturedRun {
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let start = Instant::now();
    let mut child = cmd.spawn().expect("spawn test subprocess");
    let mut stdout_pipe = child.stdout.take().expect("stdout pipe");
    let mut stderr_pipe = child.stderr.take().expect("stderr pipe");

    let (tx_out, rx_out) = mpsc::channel();
    let (tx_err, rx_err) = mpsc::channel();
    thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stdout_pipe.read_to_end(&mut buf);
        let _ = tx_out.send(buf);
    });
    thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stderr_pipe.read_to_end(&mut buf);
        let _ = tx_err.send(buf);
    });

    let deadline = start + timeout;
    let status = loop {
        if let Some(st) = child.try_wait().expect("try_wait child") {
            break st;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("subprocess timed out after {timeout:?} waiting for process exit");
        }
        thread::sleep(Duration::from_millis(25));
    };

    let rem_out = deadline.saturating_duration_since(Instant::now());
    let stdout_bytes = rx_out.recv_timeout(rem_out).unwrap_or_else(|_| {
        panic!("stdout pipe did NOT reach EOF within {timeout:?} (detached child leaked stdout handle!)");
    });
    let rem_err = deadline.saturating_duration_since(Instant::now());
    let stderr_bytes = rx_err.recv_timeout(rem_err).unwrap_or_else(|_| {
        panic!("stderr pipe did NOT reach EOF within {timeout:?} (detached child leaked stderr handle!)");
    });

    CapturedRun {
        status,
        stdout: String::from_utf8_lossy(&stdout_bytes).into_owned(),
        stderr: String::from_utf8_lossy(&stderr_bytes).into_owned(),
        elapsed: start.elapsed(),
    }
}

/// RAII guard that guarantees any daemon started by a test is stopped on drop (even on panic).
struct DaemonGuard {
    endpoint: String,
    runtime_dir: PathBuf,
}

impl DaemonGuard {
    fn new(endpoint: String, runtime_dir: PathBuf) -> Self {
        Self {
            endpoint,
            runtime_dir,
        }
    }

    fn base_cmd(&self) -> Command {
        let mut cmd = Command::new(BIN);
        cmd.env("AGENT_IPHONE_RUNTIME_DIR", &self.runtime_dir)
            .env("AGENT_IPHONE_SOCKET", &self.endpoint)
            .env("AGENT_IPHONE_CONFIG", self.runtime_dir.join("config.toml"))
            .env("AGENT_IPHONE_LOCK_POLICY", "auto")
            .env("AGENT_IPHONE_TRAJECTORY_CAPTURE", "0")
            .env_remove("AGENT_IPHONE_TRAJECTORY_DIR")
            .env_remove("AGENT_IPHONE_ALLOW_CONTROL")
            .env_remove("AGENT_IPHONE_LANG");
        cmd
    }

    fn stop_now(&self) -> CapturedRun {
        let mut cmd = self.base_cmd();
        cmd.args(["daemon", "stop", "--socket", &self.endpoint]);
        run_with_pipe_eof_deadline(cmd, Duration::from_secs(10))
    }
}

impl Drop for DaemonGuard {
    fn drop(&mut self) {
        let mut cmd = self.base_cmd();
        cmd.args(["daemon", "stop", "--socket", &self.endpoint])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        let _ = cmd.status();
    }
}

#[test]
fn detached_daemon_closes_piped_stdout_stderr_and_enforces_singleton_and_clean_stop_json() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let runtime_dir = tmp.path().join("rt");
    std::fs::create_dir_all(&runtime_dir).expect("mkdir rt");
    let endpoint = unique_endpoint(tmp.path());
    let guard = DaemonGuard::new(endpoint.clone(), runtime_dir.clone());

    // 1. Start detached daemon with piped stdout+stderr: EOF MUST arrive promptly (<10s).
    let mut start_cmd = guard.base_cmd();
    start_cmd.args([
        "--mock",
        "--allow-control",
        "daemon",
        "start",
        "--detach",
        "--socket",
        &endpoint,
    ]);
    let start_res = run_with_pipe_eof_deadline(start_cmd, Duration::from_secs(12));
    assert!(
        start_res.status.success(),
        "daemon start --detach failed (elapsed={:?}): stdout={} stderr={}",
        start_res.elapsed,
        start_res.stdout,
        start_res.stderr
    );
    let start_json: Value = serde_json::from_str(&start_res.stdout).unwrap_or_else(|e| {
        panic!(
            "daemon start stdout is not valid JSON ({e}): {:?}",
            start_res.stdout
        )
    });
    assert_eq!(start_json["ok"], true);
    assert_eq!(start_json["detached"], true);
    assert_eq!(start_json["already_running"], false);
    assert_eq!(start_json["allow_control"], true);
    let pid = start_json["pid"]
        .as_u64()
        .expect("numeric pid from daemon_status");
    assert!(pid > 1, "expected real daemon pid, got {pid}");

    // 2. Verify daemon survived parent exit and answers `daemon status`.
    let mut status_cmd = guard.base_cmd();
    status_cmd.args(["daemon", "status", "--socket", &endpoint]);
    let status_res = run_with_pipe_eof_deadline(status_cmd, Duration::from_secs(10));
    assert!(status_res.status.success());
    let status_json: Value = serde_json::from_str(&status_res.stdout).expect("status JSON");
    assert_eq!(status_json["ok"], true);
    assert_eq!(status_json["running"], true);
    assert_eq!(status_json["control_enabled"], true);
    assert_eq!(status_json["pid"].as_u64(), Some(pid));

    // 3. Idempotent singleton: starting again with matching control policy returns already_running:true.
    let mut dup_ok_cmd = guard.base_cmd();
    dup_ok_cmd.args([
        "--mock",
        "--allow-control",
        "daemon",
        "start",
        "--detach",
        "--socket",
        &endpoint,
    ]);
    let dup_ok = run_with_pipe_eof_deadline(dup_ok_cmd, Duration::from_secs(10));
    assert!(
        dup_ok.status.success(),
        "duplicate start failed: {}",
        dup_ok.stdout
    );
    let dup_ok_json: Value = serde_json::from_str(&dup_ok.stdout).expect("dup_ok JSON");
    assert_eq!(dup_ok_json["ok"], true);
    assert_eq!(dup_ok_json["already_running"], true);
    assert_eq!(dup_ok_json["pid"].as_u64(), Some(pid));

    // 4. Policy mismatch fail-fast: starting read-only while control-enabled daemon is running errors.
    let mut mismatch_cmd = guard.base_cmd();
    mismatch_cmd.args([
        "--mock", "daemon", "start", "--detach", "--socket", &endpoint,
    ]);
    let mismatch = run_with_pipe_eof_deadline(mismatch_cmd, Duration::from_secs(10));
    assert!(
        !mismatch.status.success(),
        "expected DAEMON_ALREADY_RUNNING mismatch error, got stdout={} stderr={}",
        mismatch.stdout,
        mismatch.stderr
    );
    let mismatch_json: Value = serde_json::from_str(&mismatch.stderr).unwrap_or_else(|e| {
        panic!(
            "mismatch error JSON on stderr failed ({e}): stdout={:?} stderr={:?}",
            mismatch.stdout, mismatch.stderr
        )
    });
    assert_eq!(mismatch_json["ok"], false);
    assert_eq!(mismatch_json["error"], "DAEMON_ALREADY_RUNNING");

    // 5. `daemon stop` MUST emit pure valid JSON (no Windows `taskkill` stdout corruption).
    let stop_res = guard.stop_now();
    assert!(
        stop_res.status.success(),
        "daemon stop failed: stdout={} stderr={}",
        stop_res.stdout,
        stop_res.stderr
    );
    let stop_json: Value = serde_json::from_str(&stop_res.stdout).unwrap_or_else(|e| {
        panic!(
            "daemon stop stdout corrupted (not pure JSON: {e}): {:?}",
            stop_res.stdout
        )
    });
    assert_eq!(stop_json["ok"], true);
    assert_eq!(stop_json["stopped"], true);
    assert_eq!(stop_json["was_running"], true);
    assert_eq!(stop_json["pid"].as_u64(), Some(pid));

    // 6. Confirm daemon is truly stopped.
    let mut after_cmd = guard.base_cmd();
    after_cmd.args(["daemon", "status", "--socket", &endpoint]);
    let after = run_with_pipe_eof_deadline(after_cmd, Duration::from_secs(10));
    let after_json: Value = serde_json::from_str(&after.stdout).expect("after status JSON");
    assert_eq!(after_json["running"], false);
}

#[test]
fn dual_boundary_control_disabled_reports_exact_gate_and_localized_ko_hints() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let runtime_dir = tmp.path().join("rt");
    std::fs::create_dir_all(&runtime_dir).expect("mkdir rt");
    let endpoint = unique_endpoint(tmp.path());
    let guard = DaemonGuard::new(endpoint.clone(), runtime_dir.clone());

    // Start a READ-ONLY mock daemon first.
    let mut ro_start = guard.base_cmd();
    ro_start.args([
        "--mock", "daemon", "start", "--detach", "--socket", &endpoint,
    ]);
    let ro_res = run_with_pipe_eof_deadline(ro_start, Duration::from_secs(12));
    assert!(
        ro_res.status.success(),
        "ro daemon start failed: {}",
        ro_res.stdout
    );

    // Gate 1: `daemon_only` (CLI passes --allow-control, daemon is read-only)
    let mut cmd_daemon_only = guard.base_cmd();
    cmd_daemon_only.args(["--allow-control", "home"]);
    let res1 = run_with_pipe_eof_deadline(cmd_daemon_only, Duration::from_secs(10));
    assert!(!res1.status.success());
    let j1: Value = serde_json::from_str(&res1.stderr).unwrap_or_else(|e| {
        panic!(
            "daemon_only JSON on stderr ({e}): stdout={:?} stderr={:?}",
            res1.stdout, res1.stderr
        )
    });
    assert_eq!(j1["error"], "CONTROL_DISABLED");
    assert_eq!(j1["details"]["gate"], "daemon_only");
    assert_eq!(j1["details"]["client_allow_control"], true);
    assert_eq!(j1["details"]["daemon_control_enabled"], false);

    // Gate 2: `both` (neither CLI nor daemon has --allow-control)
    let mut cmd_both = guard.base_cmd();
    cmd_both.args(["home"]);
    let res2 = run_with_pipe_eof_deadline(cmd_both, Duration::from_secs(10));
    assert!(!res2.status.success());
    let j2: Value = serde_json::from_str(&res2.stderr).unwrap_or_else(|e| {
        panic!(
            "both JSON on stderr ({e}): stdout={:?} stderr={:?}",
            res2.stdout, res2.stderr
        )
    });
    assert_eq!(j2["error"], "CONTROL_DISABLED");
    assert_eq!(j2["details"]["gate"], "both");
    assert_eq!(j2["details"]["client_allow_control"], false);
    assert_eq!(j2["details"]["daemon_control_enabled"], false);

    // Check `--human --lang ko` renders localized Korean guidance for `both`.
    let mut cmd_both_ko = guard.base_cmd();
    cmd_both_ko.args(["--human", "--lang", "ko", "home"]);
    let res2_ko = run_with_pipe_eof_deadline(cmd_both_ko, Duration::from_secs(10));
    assert!(!res2_ko.status.success());
    assert!(
        res2_ko.stderr.contains("현재 둘 다 읽기 전용"),
        "expected Korean localized hint on stderr, stdout={:?} stderr={:?}",
        res2_ko.stdout,
        res2_ko.stderr
    );

    // Restart daemon WITH --allow-control.
    let _ = guard.stop_now();
    let mut rw_start = guard.base_cmd();
    rw_start.args([
        "--mock",
        "--allow-control",
        "daemon",
        "start",
        "--detach",
        "--socket",
        &endpoint,
    ]);
    let rw_res = run_with_pipe_eof_deadline(rw_start, Duration::from_secs(12));
    assert!(
        rw_res.status.success(),
        "rw daemon start failed: {}",
        rw_res.stdout
    );

    // Gate 3: `client_only` (daemon has control enabled, CLI omitted --allow-control)
    let mut cmd_client_only = guard.base_cmd();
    cmd_client_only.args(["home"]);
    let res3 = run_with_pipe_eof_deadline(cmd_client_only, Duration::from_secs(10));
    assert!(!res3.status.success());
    let j3: Value = serde_json::from_str(&res3.stderr).unwrap_or_else(|e| {
        panic!(
            "client_only JSON on stderr ({e}): stdout={:?} stderr={:?}",
            res3.stdout, res3.stderr
        )
    });
    assert_eq!(j3["error"], "CONTROL_DISABLED");
    assert_eq!(j3["details"]["gate"], "client_only");
    assert_eq!(j3["details"]["client_allow_control"], false);
    assert_eq!(j3["details"]["daemon_control_enabled"], true);

    // Stop daemon and verify Gate 4: `client_no_daemon`.
    let _ = guard.stop_now();
    let mut cmd_no_daemon = guard.base_cmd();
    cmd_no_daemon.args(["home"]);
    let res4 = run_with_pipe_eof_deadline(cmd_no_daemon, Duration::from_secs(10));
    assert!(!res4.status.success());
    let j4: Value = serde_json::from_str(&res4.stderr).unwrap_or_else(|e| {
        panic!(
            "client_no_daemon JSON on stderr ({e}): stdout={:?} stderr={:?}",
            res4.stdout, res4.stderr
        )
    });
    assert_eq!(j4["error"], "CONTROL_DISABLED");
    assert_eq!(j4["details"]["gate"], "client_no_daemon");
    assert_eq!(j4["details"]["daemon_running"], false);
}

#[cfg(unix)]
#[test]
fn detached_child_daemon_survives_sighup_without_setsid() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let runtime_dir = tmp.path().join("rt");
    std::fs::create_dir_all(&runtime_dir).expect("mkdir rt");
    let endpoint = unique_endpoint(tmp.path());
    let guard = DaemonGuard::new(endpoint.clone(), runtime_dir.clone());

    // Launch `--detached-child` directly (matching the macOS `process_group(0)` fallback path).
    let mut child = guard
        .base_cmd()
        .args([
            "--mock",
            "daemon",
            "start",
            "--detached-child",
            "--socket",
            &endpoint,
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn detached-child daemon");
    let pid = child.id();

    let deadline = Instant::now() + Duration::from_secs(10);
    let mut ready = false;
    while Instant::now() < deadline {
        let mut st = guard.base_cmd();
        st.args(["daemon", "status", "--socket", &endpoint]);
        let res = run_with_pipe_eof_deadline(st, Duration::from_secs(3));
        if let Ok(v) = serde_json::from_str::<Value>(&res.stdout)
            && v["running"] == true
        {
            ready = true;
            break;
        }
        thread::sleep(Duration::from_millis(100));
    }
    assert!(ready, "detached-child daemon did not become ready in time");

    // Send SIGHUP (simulating closing controlling terminal / SSH session on macOS).
    let hup = Command::new("kill")
        .args(["-HUP", &pid.to_string()])
        .status()
        .expect("run kill -HUP");
    assert!(hup.success());
    thread::sleep(Duration::from_millis(300));

    // Daemon MUST still be alive and answering IPC.
    assert!(
        child.try_wait().expect("try_wait").is_none(),
        "detached-child daemon died on SIGHUP!"
    );
    let mut after_hup = guard.base_cmd();
    after_hup.args(["daemon", "status", "--socket", &endpoint]);
    let res = run_with_pipe_eof_deadline(after_hup, Duration::from_secs(5));
    let j: Value = serde_json::from_str(&res.stdout).expect("status JSON after SIGHUP");
    assert_eq!(j["running"], true);
    assert_eq!(j["pid"].as_u64(), Some(u64::from(pid)));

    let stop = guard.stop_now();
    assert!(stop.status.success());
    let _ = child.wait();
}

#[cfg(windows)]
#[test]
fn windows_detached_daemon_closes_cmd_redirect_and_powershell_pipe_cleanly() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let runtime_dir = tmp.path().join("rt");
    std::fs::create_dir_all(&runtime_dir).expect("mkdir rt");

    // A. `cmd /c ... > file 2>&1 && del file` must NOT fail with sharing violation!
    // Write a tiny batch file to avoid `cmd /C` double-quote stripping ambiguity
    // while still exercising real cmd.exe stdout/stderr file redirection + immediate `del`.
    let ep_cmd = unique_endpoint(tmp.path());
    let guard_cmd = DaemonGuard::new(ep_cmd.clone(), runtime_dir.clone());
    let out_file = tmp.path().join("cmd_redirect.out");
    let bat_file = tmp.path().join("run_detach.cmd");
    let bat_body = format!(
        "@echo off\r\n\"{BIN}\" --mock daemon start --detach --socket \"{ep_cmd}\" > \"{}\" 2>&1 && del \"{}\"\r\n",
        out_file.display(),
        out_file.display()
    );
    std::fs::write(&bat_file, bat_body).expect("write run_detach.cmd");
    let mut c = Command::new("cmd");
    c.env("AGENT_IPHONE_RUNTIME_DIR", &runtime_dir)
        .env("AGENT_IPHONE_SOCKET", &ep_cmd)
        .env("AGENT_IPHONE_CONFIG", runtime_dir.join("config.toml"))
        .env("AGENT_IPHONE_LOCK_POLICY", "auto")
        .env("AGENT_IPHONE_TRAJECTORY_CAPTURE", "0")
        .env_remove("AGENT_IPHONE_TRAJECTORY_DIR")
        .args(["/C"])
        .arg(&bat_file);
    let res = run_with_pipe_eof_deadline(c, Duration::from_secs(15));
    assert!(
        res.status.success(),
        "cmd redirect + del failed (handle leak!): stdout={} stderr={}",
        res.stdout,
        res.stderr
    );
    assert!(
        !out_file.exists(),
        "redirected output file could not be deleted (handle still open in daemon)"
    );
    let stop_cmd = guard_cmd.stop_now();
    assert!(stop_cmd.status.success());

    // B. PowerShell `| Out-String` must receive EOF promptly and leave daemon running.
    let ep_ps = unique_endpoint(tmp.path());
    let guard_ps = DaemonGuard::new(ep_ps.clone(), runtime_dir.clone());
    let ps_script = format!(
        "& '{}' --mock --allow-control daemon start --detach --socket '{}' | Out-String",
        BIN.replace('\'', "''"),
        ep_ps.replace('\'', "''")
    );
    let mut ps = Command::new("powershell");
    ps.env("AGENT_IPHONE_RUNTIME_DIR", &runtime_dir)
        .env("AGENT_IPHONE_SOCKET", &ep_ps)
        .env("AGENT_IPHONE_CONFIG", runtime_dir.join("config.toml"))
        .env("AGENT_IPHONE_LOCK_POLICY", "auto")
        .env("AGENT_IPHONE_TRAJECTORY_CAPTURE", "0")
        .env_remove("AGENT_IPHONE_TRAJECTORY_DIR")
        .args(["-NoProfile", "-NonInteractive", "-Command", &ps_script]);
    let ps_res = run_with_pipe_eof_deadline(ps, Duration::from_secs(15));
    assert!(
        ps_res.status.success(),
        "PowerShell Out-String pipe test failed: stdout={} stderr={}",
        ps_res.stdout,
        ps_res.stderr
    );
    let ps_json: Value = serde_json::from_str(ps_res.stdout.trim()).expect("PowerShell JSON");
    assert_eq!(ps_json["ok"], true);
    assert_eq!(ps_json["detached"], true);
    let stop_ps = guard_ps.stop_now();
    assert!(stop_ps.status.success());
}

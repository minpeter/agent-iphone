//! Cross-platform JSON-RPC 2.0 daemon IPC (Unix domain socket on Linux/macOS,
//! Windows Named Pipe on Windows).

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::io::{
    AsyncBufRead, AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, BufReader,
};
use tokio::sync::watch;
use tokio::task::JoinSet;

#[cfg(unix)]
use crate::control_lock::resolve_runtime_dir;
use crate::control_lock::{DEFAULT_WAIT_TIMEOUT, MAX_WAIT_TIMEOUT};
use crate::error::{CoreError, CoreResult};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RpcRequest {
    pub jsonrpc: String,
    pub id: Value,
    pub method: String,
    #[serde(default)]
    pub params: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RpcResponse {
    pub jsonrpc: String,
    pub id: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<Value>,
}

/// Environment variable overriding the daemon Unix socket / Named Pipe path.
pub const SOCKET_ENV_VAR: &str = "AGENT_IPHONE_SOCKET";
/// Idle seconds before sleeping DisplayService/virtual HID (`0` disables; default `45`).
pub const IDLE_STREAM_TIMEOUT_ENV: &str = "AGENT_IPHONE_IDLE_STREAM_TIMEOUT";
/// Idle seconds before stopping non-intrusive keep-awake (`0` disables / keeps awake indefinitely; default `1800` = 30 min).
pub const IDLE_KEEP_AWAKE_TIMEOUT_ENV: &str = "AGENT_IPHONE_IDLE_KEEP_AWAKE_TIMEOUT";
/// Optional Unix UID authorized to perform operator-privileged daemon RPCs (`resume`, `approve`).
pub const OPERATOR_UID_ENV: &str = "AGENT_IPHONE_OPERATOR_UID";

/// Unforgeable kernel peer credentials (`SO_PEERCRED` / `LOCAL_PEERCRED`) attached to a local UDS connection.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PeerCredentials {
    pub pid: Option<u32>,
    pub uid: Option<u32>,
    pub gid: Option<u32>,
}

pub const DEFAULT_IDLE_STREAM_TIMEOUT_S: f64 = 45.0;
pub const DEFAULT_IDLE_KEEP_AWAKE_TIMEOUT_S: f64 = 1800.0;
/// Default client-side timeout for standard daemon IPC device RPCs.
pub const DEFAULT_IPC_TIMEOUT_SECS: u64 = 45;
/// Maximum incoming JSON-RPC line frame size accepted by the IPC daemon (4 MiB).
pub const MAX_IPC_FRAME_BYTES: usize = 4 * 1024 * 1024;
/// Maximum JSON-RPC response line frame size accepted by IPC clients (32 MiB).
pub const MAX_IPC_RESPONSE_BYTES: usize = 32 * 1024 * 1024;

/// Returns `true` when `err` indicates that no local daemon is listening on the IPC socket/pipe
/// (so callers may optionally fall back to direct in-process execution).
///
/// Crucially, `IPC_TIMEOUT`, `IPC_CLOSED`, and structured daemon RPC errors return `false` so a
/// busy/timed-out daemon never causes callers to open competing direct device tunnels.
pub fn is_daemon_unreachable(err: &CoreError) -> bool {
    matches!(
        err,
        CoreError::Io(io_err)
            if matches!(
                io_err.kind(),
                std::io::ErrorKind::NotFound | std::io::ErrorKind::ConnectionRefused
            )
    )
}

/// Compute a safe client-side IPC timeout for a daemon JSON-RPC call.
///
/// Long-waiting operations (`control_lock(wait)`, `wait_ready`, `wait`, `wait_auth`, `script`)
/// receive their configured `timeout + 30s` margin, while ordinary device RPCs are strictly
/// capped so a stalled daemon can never hang a client indefinitely.
pub fn recommended_ipc_timeout(method: &str, params: &Value) -> Duration {
    const MARGIN_SECS: f64 = 30.0;
    let parse_wait = |key: &str, default_s: f64, max_s: f64| -> Duration {
        let base = params
            .get(key)
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(default_s)
            .clamp(0.1, max_s);
        Duration::from_secs_f64(base + MARGIN_SECS)
    };

    match method {
        "ping" | "daemon_status" | "capabilities" | "phone_capabilities" | "daemon_sleep" => {
            Duration::from_secs(15)
        }
        "control_lock" | "phone_control_lock" => {
            let op = params
                .get("operation")
                .and_then(Value::as_str)
                .unwrap_or("status")
                .trim()
                .to_ascii_lowercase();
            if matches!(op.as_str(), "wait" | "watch") {
                parse_wait("timeout", DEFAULT_WAIT_TIMEOUT, MAX_WAIT_TIMEOUT)
            } else {
                Duration::from_secs(20)
            }
        }
        "wait_ready" | "wait-ready" | "watch_ready" | "watch-ready" | "phone_wait_ready" => {
            parse_wait("timeout", 600.0, MAX_WAIT_TIMEOUT)
        }
        "wait" | "phone_wait" => parse_wait("timeout", 15.0, MAX_WAIT_TIMEOUT),
        "wait_auth" | "phone_wait_auth" => parse_wait("timeout", 120.0, MAX_WAIT_TIMEOUT),
        "audio_capture" | "phone_audio_capture" => parse_wait("duration_secs", 5.0, 120.0),
        "script" | "phone_script" => parse_wait("timeout_s", 30.0, 300.0),
        "batch" | "phone_batch" => {
            let steps_len = params
                .get("steps")
                .and_then(Value::as_array)
                .map_or(1, Vec::len);
            Duration::from_secs(((steps_len as u64) * 15).clamp(60, 300))
        }
        "observe" | "phone_observe" | "crashes" | "phone_crashes" | "qa" | "phone_qa" => {
            Duration::from_secs(75)
        }
        "push" | "push_file" | "phone_push" | "pull" | "pull_file" | "phone_pull" => {
            Duration::from_secs(120)
        }
        _ => Duration::from_secs(DEFAULT_IPC_TIMEOUT_SECS),
    }
}

/// Runtime configuration for `agent-iphone daemon start`, matching `systemd` unit envs.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct DaemonConfig {
    pub idle_stream_timeout_s: f64,
    pub idle_keep_awake_timeout_s: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub operator_uid: Option<u32>,
}

impl Default for DaemonConfig {
    fn default() -> Self {
        Self {
            idle_stream_timeout_s: DEFAULT_IDLE_STREAM_TIMEOUT_S,
            idle_keep_awake_timeout_s: DEFAULT_IDLE_KEEP_AWAKE_TIMEOUT_S,
            operator_uid: None,
        }
    }
}

impl DaemonConfig {
    pub fn from_env() -> Self {
        let parse_nonneg = |key: &str, legacy: Option<&str>, default: f64| -> f64 {
            let raw = std::env::var(key)
                .ok()
                .filter(|s| !s.trim().is_empty())
                .or_else(|| {
                    legacy.and_then(|lk| std::env::var(lk).ok().filter(|s| !s.trim().is_empty()))
                });
            match raw.and_then(|s| s.trim().parse::<f64>().ok()) {
                Some(v) if v.is_finite() && v >= 0.0 => v,
                _ => default,
            }
        };
        let operator_uid = std::env::var(OPERATOR_UID_ENV)
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok());
        Self {
            idle_stream_timeout_s: parse_nonneg(
                IDLE_STREAM_TIMEOUT_ENV,
                Some("IPHONE_AGENT_IDLE_STREAM_TIMEOUT"),
                DEFAULT_IDLE_STREAM_TIMEOUT_S,
            ),
            idle_keep_awake_timeout_s: parse_nonneg(
                IDLE_KEEP_AWAKE_TIMEOUT_ENV,
                None,
                DEFAULT_IDLE_KEEP_AWAKE_TIMEOUT_S,
            ),
            operator_uid,
        }
    }
}

/// Resolve the IPC endpoint path (Unix socket path or Windows Named Pipe path).
///
/// Honors `AGENT_IPHONE_SOCKET` when set (used by templated `systemd` units such as
/// `agent-iphone@ipad.service`), otherwise defaults to `<runtime_dir>/daemon.sock`.
pub fn default_ipc_endpoint() -> PathBuf {
    if let Ok(raw) = std::env::var(SOCKET_ENV_VAR) {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    #[cfg(unix)]
    {
        resolve_runtime_dir().join("daemon.sock")
    }
    #[cfg(windows)]
    {
        let user = std::env::var("USERNAME").unwrap_or_else(|_| "user".into());
        PathBuf::from(format!(r"\\.\pipe\agent-iphone-{user}"))
    }
}

/// Handler trait invoked by the IPC daemon for every incoming JSON-RPC method.
#[async_trait::async_trait]
pub trait RpcDispatcher: Send + Sync + 'static {
    async fn dispatch(&self, method: &str, params: Value) -> CoreResult<Value>;

    /// Dispatch an incoming JSON-RPC request with optional kernel [`PeerCredentials`]
    /// (`SO_PEERCRED` PID/UID/GID on Unix domain sockets).
    async fn dispatch_with_peer(
        &self,
        method: &str,
        params: Value,
        _peer: Option<PeerCredentials>,
    ) -> CoreResult<Value> {
        self.dispatch(method, params).await
    }
}

/// Wait until the peer closes the IPC connection (EOF or read error).
///
/// If the peer pipelined additional unread bytes before closing, parks without consuming them
/// so subsequent line framing stays intact.
async fn wait_for_peer_disconnect<R: AsyncBufRead + Unpin>(reader: &mut R) {
    match reader.fill_buf().await {
        Ok([]) | Err(_) => {}
        Ok(_) => std::future::pending::<()>().await,
    }
}

fn is_mutating_hid_rpc(method: &str) -> bool {
    matches!(
        method.trim(),
        "act"
            | "phone_act"
            | "batch"
            | "phone_batch"
            | "fill_secret"
            | "phone_fill_secret"
            | "unlock"
            | "phone_unlock"
            | "unlock_with_passcode"
            | "flow"
            | "phone_flow"
            | "pilot"
            | "phone_pilot"
            | "canvas_act"
    )
}

enum BoundedLine {
    Eof,
    Line(String),
    TooLarge,
}

async fn read_bounded_ipc_line<R: AsyncBufRead + Unpin>(
    reader: &mut R,
    max_bytes: usize,
) -> std::io::Result<BoundedLine> {
    let mut buf = Vec::new();
    let limit = (max_bytes as u64).saturating_add(1);
    let n = reader.take(limit).read_until(b'\n', &mut buf).await?;
    if n == 0 {
        return Ok(BoundedLine::Eof);
    }
    if buf.len() > max_bytes {
        return Ok(BoundedLine::TooLarge);
    }
    let line = String::from_utf8(buf).map_err(|e| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("invalid UTF-8 in IPC frame: {e}"),
        )
    })?;
    Ok(BoundedLine::Line(line))
}

async fn handle_ipc_connection<R, W>(
    read_half: R,
    mut write_half: W,
    disp: Arc<dyn RpcDispatcher>,
    peer: Option<PeerCredentials>,
    mut shutdown_rx: watch::Receiver<bool>,
) where
    R: AsyncRead + Unpin,
    W: AsyncWrite + Unpin,
{
    let mut reader = BufReader::new(read_half);
    loop {
        let read_res = tokio::select! {
            biased;
            _ = shutdown_rx.changed() => {
                if *shutdown_rx.borrow() {
                    break;
                }
                continue;
            }
            res = read_bounded_ipc_line(&mut reader, MAX_IPC_FRAME_BYTES) => res,
        };
        let line = match read_res {
            Ok(BoundedLine::Line(l)) => l,
            Ok(BoundedLine::TooLarge) => {
                let resp = RpcResponse {
                    jsonrpc: "2.0".into(),
                    id: Value::Null,
                    result: None,
                    error: Some(serde_json::json!({
                        "ok": false,
                        "error": "IPC_FRAME_TOO_LARGE",
                        "message": format!(
                            "Incoming IPC JSON-RPC frame exceeded maximum size of {MAX_IPC_FRAME_BYTES} bytes."
                        ),
                    })),
                };
                if let Ok(mut out) = serde_json::to_string(&resp) {
                    out.push('\n');
                    let _ = write_half.write_all(out.as_bytes()).await;
                    let _ = write_half.flush().await;
                }
                break;
            }
            Ok(BoundedLine::Eof) | Err(_) => break,
        };

        let req = match serde_json::from_str::<RpcRequest>(&line) {
            Ok(r) => r,
            Err(err) => {
                let resp = RpcResponse {
                    jsonrpc: "2.0".into(),
                    id: Value::Null,
                    result: None,
                    error: Some(serde_json::json!({
                        "error": "INVALID_JSON_RPC",
                        "message": err.to_string(),
                    })),
                };
                if let Ok(mut out) = serde_json::to_string(&resp) {
                    out.push('\n');
                    let _ = write_half.write_all(out.as_bytes()).await;
                    let _ = write_half.flush().await;
                }
                continue;
            }
        };

        // `daemon_sleep` may be invoked fire-and-forget, and mutating HID RPCs must NOT be
        // silently dropped mid-gesture on peer disconnect (so `act()` always finishes its own
        // HID release / timeout / taint / quarantine accounting cleanly). Read-only RPCs are
        // cancelled immediately on peer disconnect so orphaned calls never hold locks.
        let cancel_on_disconnect =
            req.method != "daemon_sleep" && !is_mutating_hid_rpc(&req.method);
        let resp_opt = if cancel_on_disconnect {
            tokio::select! {
                resp = handle_rpc_request(req, &disp, peer) => Some(resp),
                _ = wait_for_peer_disconnect(&mut reader) => None,
                _ = async {
                    while !*shutdown_rx.borrow() {
                        if shutdown_rx.changed().await.is_err() {
                            break;
                        }
                    }
                } => None,
            }
        } else {
            tokio::select! {
                resp = handle_rpc_request(req, &disp, peer) => Some(resp),
                _ = async {
                    while !*shutdown_rx.borrow() {
                        if shutdown_rx.changed().await.is_err() {
                            break;
                        }
                    }
                } => None,
            }
        };

        let Some(resp) = resp_opt else {
            break;
        };
        if let Ok(mut out) = serde_json::to_string(&resp) {
            out.push('\n');
            if write_half.write_all(out.as_bytes()).await.is_err() {
                break;
            }
            if write_half.flush().await.is_err() {
                break;
            }
        }
    }
}

async fn drain_ipc_tasks(mut tasks: JoinSet<()>) {
    let _ = tokio::time::timeout(Duration::from_secs(1), async {
        while tasks.join_next().await.is_some() {}
    })
    .await;
    tasks.abort_all();
    while tasks.join_next().await.is_some() {}
}

/// Wait for a process termination signal (`SIGINT`, `SIGTERM`, or `SIGHUP` on Unix;
/// `Ctrl+C` on non-Unix) so device streams (`DisplayService` / virtual HID) can be torn down
/// cleanly before the process exits.
pub async fn wait_for_shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        let mut sigterm = signal(SignalKind::terminate()).ok();
        let mut sighup = signal(SignalKind::hangup()).ok();
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = async {
                match sigterm.as_mut() {
                    Some(s) => { let _ = s.recv().await; }
                    None => std::future::pending::<()>().await,
                }
            } => {}
            _ = async {
                match sighup.as_mut() {
                    Some(s) => { let _ = s.recv().await; }
                    None => std::future::pending::<()>().await,
                }
            } => {}
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

/// Wait for a detached daemon termination signal (`SIGINT` or `SIGTERM` on Unix; `Ctrl+C` on
/// non-Unix) while keeping a `SIGHUP` handler installed on Unix so closing the originating
/// terminal or SSH session cannot kill a daemon spawned via `process_group(0)` (e.g. macOS
/// hosts without `setsid`).
pub async fn wait_for_detached_daemon_shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        let mut sigterm = signal(SignalKind::terminate()).ok();
        // Keep the `SIGHUP` stream alive for the entire daemon lifetime so Tokio's installed
        // signal handler ignores hangup instead of terminating the process.
        let _sighup_ignore = signal(SignalKind::hangup()).ok();
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = async {
                match sigterm.as_mut() {
                    Some(s) => { let _ = s.recv().await; }
                    None => std::future::pending::<()>().await,
                }
            } => {}
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

/// Run the Unix domain socket JSON-RPC 2.0 daemon until `SIGTERM`, `SIGINT`, or `SIGHUP`.
#[cfg(unix)]
pub async fn serve_ipc(endpoint: PathBuf, dispatcher: Arc<dyn RpcDispatcher>) -> CoreResult<()> {
    serve_ipc_until(endpoint, dispatcher, wait_for_shutdown_signal()).await
}

/// Run the Unix domain socket JSON-RPC 2.0 daemon in detached mode (ignoring `SIGHUP`)
/// until `SIGTERM` or `SIGINT`.
#[cfg(unix)]
pub async fn serve_ipc_detached(
    endpoint: PathBuf,
    dispatcher: Arc<dyn RpcDispatcher>,
) -> CoreResult<()> {
    serve_ipc_until(
        endpoint,
        dispatcher,
        wait_for_detached_daemon_shutdown_signal(),
    )
    .await
}

/// Run the Unix domain socket JSON-RPC 2.0 daemon until `shutdown` resolves, then cancel all
/// in-flight RPC tasks and clean up the socket file.
#[cfg(unix)]
pub async fn serve_ipc_until<F>(
    endpoint: PathBuf,
    dispatcher: Arc<dyn RpcDispatcher>,
    shutdown: F,
) -> CoreResult<()>
where
    F: std::future::Future<Output = ()>,
{
    if let Some(parent) = endpoint.parent()
        && !parent.as_os_str().is_empty()
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::create_dir_all(parent)?;
        std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700))?;
    }
    if std::fs::symlink_metadata(&endpoint).is_ok() {
        // Probe before unlinking so starting a second daemon never steals or unlinks
        // an active daemon's listening socket.
        match tokio::time::timeout(
            Duration::from_millis(100),
            tokio::net::UnixStream::connect(&endpoint),
        )
        .await
        {
            Ok(Ok(_stream)) => {
                return Err(CoreError::coded(
                    "DAEMON_ALREADY_RUNNING",
                    format!(
                        "Another daemon is already listening on {}",
                        endpoint.display()
                    ),
                ));
            }
            Err(_elapsed) => {
                return Err(CoreError::coded(
                    "DAEMON_ALREADY_RUNNING",
                    format!(
                        "Timed out probing existing daemon socket {}; refusing to unlink active socket",
                        endpoint.display()
                    ),
                ));
            }
            Ok(Err(err))
                if matches!(
                    err.kind(),
                    std::io::ErrorKind::ConnectionRefused | std::io::ErrorKind::NotFound
                ) =>
            {
                let _ = std::fs::remove_file(&endpoint);
            }
            Ok(Err(err)) => return Err(CoreError::Io(err)),
        }
    }
    let listener = tokio::net::UnixListener::bind(&endpoint)?;
    let bound_identity: Option<(u64, u64)> = {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};
        std::fs::set_permissions(&endpoint, std::fs::Permissions::from_mode(0o600))?;
        std::fs::symlink_metadata(&endpoint)
            .ok()
            .map(|m| (m.dev(), m.ino()))
    };

    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let mut tasks = JoinSet::new();
    tokio::pin!(shutdown);

    loop {
        while tasks.try_join_next().is_some() {}
        tokio::select! {
            _ = &mut shutdown => break,
            accept_res = listener.accept() => {
                let (stream, _) = accept_res?;
                let peer = stream.peer_cred().ok().map(|cred| PeerCredentials {
                    pid: cred.pid().and_then(|p| u32::try_from(p).ok()),
                    uid: Some(cred.uid()),
                    gid: Some(cred.gid()),
                });
                let disp = Arc::clone(&dispatcher);
                let rx = shutdown_rx.clone();
                tasks.spawn(async move {
                    let (read_half, write_half) = stream.into_split();
                    handle_ipc_connection(read_half, write_half, disp, peer, rx).await;
                });
            }
        }
    }

    let _ = shutdown_tx.send(true);
    drain_ipc_tasks(tasks).await;
    if let Some(expected_id) = bound_identity {
        use std::os::unix::fs::MetadataExt;
        let current_id = std::fs::symlink_metadata(&endpoint)
            .ok()
            .map(|m| (m.dev(), m.ino()));
        if current_id == Some(expected_id) {
            let _ = std::fs::remove_file(&endpoint);
        }
    }
    Ok(())
}

/// Send one JSON-RPC 2.0 request to a running Unix socket daemon using the recommended timeout
/// for `method` / `params`.
#[cfg(unix)]
pub async fn call_ipc(endpoint: &Path, method: &str, params: Value) -> CoreResult<Value> {
    let timeout = recommended_ipc_timeout(method, &params);
    call_ipc_with_timeout(endpoint, method, params, timeout).await
}

/// Send one JSON-RPC 2.0 request to a running Unix socket daemon with an explicit timeout.
///
/// If the timeout expires, the socket is dropped immediately so the daemon detects peer EOF
/// and cancels the in-flight RPC.
#[cfg(unix)]
pub async fn call_ipc_with_timeout(
    endpoint: &Path,
    method: &str,
    params: Value,
    timeout: Duration,
) -> CoreResult<Value> {
    let connect_timeout = timeout.min(Duration::from_secs(5));
    let stream = tokio::time::timeout(connect_timeout, tokio::net::UnixStream::connect(endpoint))
        .await
        .map_err(|_| {
            CoreError::coded(
                "IPC_TIMEOUT",
                format!(
                    "Timed out connecting to daemon socket {} for '{method}'",
                    endpoint.display()
                ),
            )
        })??;
    let (read_half, mut write_half) = stream.into_split();
    let req = RpcRequest {
        jsonrpc: "2.0".into(),
        id: Value::Number(1.into()),
        method: method.into(),
        params,
    };
    let mut raw = serde_json::to_string(&req)?;
    raw.push('\n');

    let mut reader = BufReader::new(read_half);
    let io_res = tokio::time::timeout(timeout, async {
        write_half.write_all(raw.as_bytes()).await?;
        write_half.flush().await?;
        read_bounded_ipc_line(&mut reader, MAX_IPC_RESPONSE_BYTES).await
    })
    .await;

    match io_res {
        Ok(Ok(BoundedLine::Eof)) => Err(CoreError::coded(
            "IPC_CLOSED",
            format!("Daemon closed connection before responding to '{method}'"),
        )),
        Ok(Ok(BoundedLine::TooLarge)) => Err(CoreError::coded(
            "IPC_FRAME_TOO_LARGE",
            format!(
                "Daemon IPC response for '{method}' exceeded maximum size of {MAX_IPC_RESPONSE_BYTES} bytes."
            ),
        )),
        Ok(Ok(BoundedLine::Line(line))) => parse_rpc_response(&line),
        Ok(Err(e)) => Err(CoreError::Io(e)),
        Err(_) => Err(CoreError::coded(
            "IPC_TIMEOUT",
            format!(
                "Daemon IPC request '{method}' timed out after {:.1}s",
                timeout.as_secs_f64()
            ),
        )),
    }
}

#[cfg(windows)]
pub async fn serve_ipc(endpoint: PathBuf, dispatcher: Arc<dyn RpcDispatcher>) -> CoreResult<()> {
    serve_ipc_until(endpoint, dispatcher, wait_for_shutdown_signal()).await
}

/// Run the Windows Named Pipe JSON-RPC 2.0 daemon in detached mode until `Ctrl+C`.
#[cfg(windows)]
pub async fn serve_ipc_detached(
    endpoint: PathBuf,
    dispatcher: Arc<dyn RpcDispatcher>,
) -> CoreResult<()> {
    serve_ipc_until(
        endpoint,
        dispatcher,
        wait_for_detached_daemon_shutdown_signal(),
    )
    .await
}

#[cfg(windows)]
pub async fn serve_ipc_until<F>(
    endpoint: PathBuf,
    dispatcher: Arc<dyn RpcDispatcher>,
    shutdown: F,
) -> CoreResult<()>
where
    F: std::future::Future<Output = ()>,
{
    use tokio::net::windows::named_pipe::ServerOptions;
    let pipe_name = endpoint.to_string_lossy().to_string();
    // Enforce single-owner local Named Pipe binding:
    // - `first_pipe_instance(true)` fails closed if another daemon already owns `pipe_name`.
    // - `reject_remote_clients(true)` blocks SMB/network clients (matching Unix `0600` locality).
    let mut server = ServerOptions::new()
        .first_pipe_instance(true)
        .reject_remote_clients(true)
        .create(&pipe_name)?;
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let mut tasks = JoinSet::new();
    tokio::pin!(shutdown);

    loop {
        while tasks.try_join_next().is_some() {}
        tokio::select! {
            _ = &mut shutdown => break,
            res = server.connect() => {
                res?;
            }
        }
        let connected = server;
        // Pre-create the next Named Pipe instance before spawning so consecutive clients
        // never hit a gap between accepted connections. Do NOT set `first_pipe_instance(true)`
        // here because `connected` still holds the existing pipe instance open.
        server = ServerOptions::new()
            .reject_remote_clients(true)
            .create(&pipe_name)?;
        let disp = Arc::clone(&dispatcher);
        let rx = shutdown_rx.clone();
        tasks.spawn(async move {
            let (read_half, write_half) = tokio::io::split(connected);
            handle_ipc_connection(read_half, write_half, disp, None, rx).await;
        });
    }
    let _ = shutdown_tx.send(true);
    drain_ipc_tasks(tasks).await;
    Ok(())
}

#[cfg(windows)]
pub async fn call_ipc(endpoint: &Path, method: &str, params: Value) -> CoreResult<Value> {
    let timeout = recommended_ipc_timeout(method, &params);
    call_ipc_with_timeout(endpoint, method, params, timeout).await
}

#[cfg(windows)]
pub async fn call_ipc_with_timeout(
    endpoint: &Path,
    method: &str,
    params: Value,
    timeout: Duration,
) -> CoreResult<Value> {
    use tokio::net::windows::named_pipe::ClientOptions;
    const ERROR_PIPE_BUSY: i32 = 231;

    let pipe_name = endpoint.to_string_lossy().to_string();
    let total_deadline = tokio::time::Instant::now() + timeout;
    let connect_deadline = tokio::time::Instant::now() + timeout.min(Duration::from_secs(5));
    let client = loop {
        match ClientOptions::new().open(&pipe_name) {
            Ok(c) => break c,
            Err(e) if e.raw_os_error() == Some(ERROR_PIPE_BUSY) => {
                let now = tokio::time::Instant::now();
                if now >= connect_deadline {
                    return Err(CoreError::coded(
                        "IPC_TIMEOUT",
                        format!(
                            "Timed out waiting for busy daemon pipe {} for '{method}'",
                            endpoint.display()
                        ),
                    ));
                }
                let wait = (connect_deadline - now).min(Duration::from_millis(20));
                tokio::time::sleep(wait).await;
            }
            Err(e) => return Err(e.into()),
        }
    };
    let (read_half, mut write_half) = tokio::io::split(client);
    let req = RpcRequest {
        jsonrpc: "2.0".into(),
        id: Value::Number(1.into()),
        method: method.into(),
        params,
    };
    let mut raw = serde_json::to_string(&req)?;
    raw.push('\n');
    let mut reader = BufReader::new(read_half);
    let remaining = total_deadline.saturating_duration_since(tokio::time::Instant::now());
    let io_res = tokio::time::timeout(remaining, async {
        write_half.write_all(raw.as_bytes()).await?;
        write_half.flush().await?;
        read_bounded_ipc_line(&mut reader, MAX_IPC_RESPONSE_BYTES).await
    })
    .await;

    match io_res {
        Ok(Ok(BoundedLine::Eof)) => Err(CoreError::coded(
            "IPC_CLOSED",
            format!("Daemon closed connection before responding to '{method}'"),
        )),
        Ok(Ok(BoundedLine::TooLarge)) => Err(CoreError::coded(
            "IPC_FRAME_TOO_LARGE",
            format!(
                "Daemon IPC response for '{method}' exceeded maximum size of {MAX_IPC_RESPONSE_BYTES} bytes."
            ),
        )),
        Ok(Ok(BoundedLine::Line(line))) => parse_rpc_response(&line),
        Ok(Err(e)) => Err(CoreError::Io(e)),
        Err(_) => Err(CoreError::coded(
            "IPC_TIMEOUT",
            format!(
                "Daemon IPC request '{method}' timed out after {:.1}s",
                timeout.as_secs_f64()
            ),
        )),
    }
}

/// Shared JSON-RPC 2.0 response parser used identically by Unix and Windows `call_ipc`.
///
/// Preserves structured `CoreError` codes (e.g. `CONTROL_LOCKED`, `CONTROL_DISABLED`,
/// `STALE_OBSERVATION`), human-readable `message`, optional `hint`, and nested `details`.
fn parse_rpc_response(line: &str) -> CoreResult<Value> {
    let resp: RpcResponse = serde_json::from_str(line)?;
    if let Some(err) = resp.error {
        let code = err
            .get("error")
            .and_then(Value::as_str)
            .unwrap_or("RPC_ERROR")
            .to_string();
        let msg = err
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("daemon RPC error")
            .to_string();
        let hint = err
            .get("hint")
            .and_then(Value::as_str)
            .map(ToString::to_string);
        let details = if let Some(inner) = err.get("details") {
            inner.clone()
        } else if let Some(obj) = err.as_object() {
            let mut extra = serde_json::Map::new();
            for (k, v) in obj {
                if !matches!(k.as_str(), "ok" | "error" | "message" | "hint") {
                    extra.insert(k.clone(), v.clone());
                }
            }
            Value::Object(extra)
        } else {
            Value::Object(serde_json::Map::new())
        };
        return Err(CoreError::with_details(code, msg, hint, details));
    }
    Ok(resp.result.unwrap_or(Value::Null))
}

async fn handle_rpc_request(
    req: RpcRequest,
    dispatcher: &Arc<dyn RpcDispatcher>,
    peer: Option<PeerCredentials>,
) -> RpcResponse {
    match dispatcher
        .dispatch_with_peer(&req.method, req.params, peer)
        .await
    {
        Ok(result) => RpcResponse {
            jsonrpc: "2.0".into(),
            id: req.id,
            result: Some(result),
            error: None,
        },
        Err(err) => RpcResponse {
            jsonrpc: "2.0".into(),
            id: req.id,
            result: None,
            error: Some(err.to_json_envelope()),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::service::PhoneClient;

    #[test]
    fn parse_rpc_response_preserves_structured_error_code_hint_and_details() {
        let orig = CoreError::with_details(
            "CONTROL_LOCKED",
            "Device is locked by another worker",
            Some("Wait with phone_wait_ready".into()),
            serde_json::json!({ "owner": "worker-a", "ttl_remaining": 42 }),
        );
        let resp = RpcResponse {
            jsonrpc: "2.0".into(),
            id: Value::Number(1.into()),
            result: None,
            error: Some(orig.to_json_envelope()),
        };
        let line = serde_json::to_string(&resp).unwrap();
        let parsed = parse_rpc_response(&line).unwrap_err();
        assert_eq!(parsed.code(), "CONTROL_LOCKED");
        let env = parsed.to_json_envelope();
        assert_eq!(env["ok"], false);
        assert_eq!(env["error"], "CONTROL_LOCKED");
        assert_eq!(env["message"], "Device is locked by another worker");
        assert_eq!(env["hint"], "Wait with phone_wait_ready");
        assert_eq!(env["details"]["owner"], "worker-a");
        assert_eq!(env["details"]["ttl_remaining"], 42);
    }

    #[tokio::test]
    async fn daemon_ipc_roundtrips_status_sleep_and_structured_errors() {
        #[cfg(unix)]
        let (_tmp_guard, endpoint) = {
            let dir = tempfile::tempdir().unwrap();
            let sock = dir.path().join("daemon.sock");
            (dir, sock)
        };
        #[cfg(windows)]
        let endpoint = PathBuf::from(format!(
            r"\\.\pipe\agent-iphone-test-{}",
            uuid::Uuid::new_v4()
        ));

        let client = Arc::new(PhoneClient::mock(false, false));
        client.start_keep_awake().await;

        let ep_srv = endpoint.clone();
        let disp: Arc<dyn RpcDispatcher> = client.clone();
        let srv = tokio::spawn(async move {
            let _ = serve_ipc(ep_srv, disp).await;
        });

        let st = {
            let mut last_err = None;
            let mut ok_val = None;
            for _ in 0..40 {
                match call_ipc(&endpoint, "daemon_status", serde_json::json!({})).await {
                    Ok(v) => {
                        ok_val = Some(v);
                        break;
                    }
                    Err(err) => {
                        last_err = Some(err);
                        tokio::time::sleep(std::time::Duration::from_millis(25)).await;
                    }
                }
            }
            ok_val.unwrap_or_else(|| panic!("daemon IPC did not become ready: {last_err:?}"))
        };
        assert_eq!(st["ok"], true);
        assert_eq!(st["running"], true);
        assert_eq!(st["implementation"], "rust");
        assert_eq!(st["keep_awake_active"], true);

        // Structured error roundtrip: mutating action on read-only daemon MUST preserve
        // CONTROL_DISABLED + details (never downgraded to RPC_ERROR).
        let err = call_ipc(&endpoint, "act", serde_json::json!({ "action": "home" }))
            .await
            .unwrap_err();
        assert_eq!(err.code(), "CONTROL_DISABLED");
        let err_env = err.to_json_envelope();
        assert_eq!(err_env["error"], "CONTROL_DISABLED");
        assert_eq!(err_env["details"]["action"], "home");

        let slp = call_ipc(
            &endpoint,
            "daemon_sleep",
            serde_json::json!({ "end_keep_awake": true }),
        )
        .await
        .unwrap();
        assert_eq!(slp["ok"], true);
        assert_eq!(slp["keep_awake_active"], false);

        srv.abort();
    }

    #[test]
    fn recommended_ipc_timeout_handles_long_waits_and_caps_device_rpcs() {
        assert_eq!(
            recommended_ipc_timeout("status", &serde_json::json!({})),
            Duration::from_secs(DEFAULT_IPC_TIMEOUT_SECS)
        );
        assert_eq!(
            recommended_ipc_timeout("capabilities", &serde_json::json!({})),
            Duration::from_secs(15)
        );
        assert_eq!(
            recommended_ipc_timeout(
                "phone_control_lock",
                &serde_json::json!({ "operation": "wait", "timeout": 120.0 })
            ),
            Duration::from_secs(150)
        );
        assert_eq!(
            recommended_ipc_timeout(
                "phone_control_lock",
                &serde_json::json!({ "operation": "status" })
            ),
            Duration::from_secs(20)
        );
        assert_eq!(
            recommended_ipc_timeout("phone_wait_ready", &serde_json::json!({ "timeout": 90.0 })),
            Duration::from_secs(120)
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn serve_ipc_cancels_in_flight_rpc_on_client_disconnect_and_unblocks_mutex() {
        use std::sync::atomic::{AtomicBool, Ordering};

        struct BlockingDispatcher {
            session_lock: tokio::sync::Mutex<()>,
            started: tokio::sync::Notify,
            cancelled: Arc<AtomicBool>,
        }

        struct CancelFlag(Arc<AtomicBool>);
        impl Drop for CancelFlag {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
            }
        }

        #[async_trait::async_trait]
        impl RpcDispatcher for BlockingDispatcher {
            async fn dispatch(&self, method: &str, _params: Value) -> CoreResult<Value> {
                match method {
                    "apps" => {
                        let _guard = self.session_lock.lock().await;
                        let _drop_flag = CancelFlag(Arc::clone(&self.cancelled));
                        self.started.notify_one();
                        std::future::pending::<()>().await;
                        unreachable!()
                    }
                    "status" => {
                        let _guard = self.session_lock.lock().await;
                        Ok(serde_json::json!({ "ok": true, "status": "healthy" }))
                    }
                    other => Err(CoreError::coded("UNKNOWN_METHOD", other)),
                }
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let endpoint = dir.path().join("cancel-test.sock");
        let cancelled = Arc::new(AtomicBool::new(false));
        let disp = Arc::new(BlockingDispatcher {
            session_lock: tokio::sync::Mutex::new(()),
            started: tokio::sync::Notify::new(),
            cancelled: Arc::clone(&cancelled),
        });

        let (shut_tx, shut_rx) = tokio::sync::oneshot::channel::<()>();
        let ep_srv = endpoint.clone();
        let disp_srv: Arc<dyn RpcDispatcher> = disp.clone();
        let srv = tokio::spawn(async move {
            let _ = serve_ipc_until(ep_srv, disp_srv, async {
                let _ = shut_rx.await;
            })
            .await;
        });

        // Wait until socket is ready
        for _ in 0..40 {
            if endpoint.exists() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(15)).await;
        }

        // Wait until the first `apps` call has actually started before timing out,
        // so `disp.started` has no stale permit left over for the shutdown check below.
        let ep_first = endpoint.clone();
        let first_call = tokio::spawn(async move {
            call_ipc_with_timeout(
                &ep_first,
                "apps",
                serde_json::json!({}),
                Duration::from_millis(120),
            )
            .await
        });
        disp.started.notified().await;
        let err = first_call.await.unwrap().unwrap_err();
        assert_eq!(err.code(), "IPC_TIMEOUT");
        assert!(
            !is_daemon_unreachable(&err),
            "IPC_TIMEOUT must not trigger direct-connect fallback"
        );

        // Give server event loop a few milliseconds to observe EOF and drop the future.
        for _ in 0..40 {
            if cancelled.load(Ordering::SeqCst) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
        assert!(
            cancelled.load(Ordering::SeqCst),
            "serve_ipc must cancel in-flight RPC when client disconnects"
        );

        // Client 2 immediately succeeds on `status` (proving `session_lock` is NOT deadlocked).
        let st = call_ipc_with_timeout(
            &endpoint,
            "status",
            serde_json::json!({}),
            Duration::from_secs(2),
        )
        .await
        .unwrap();
        assert_eq!(st["ok"], true);
        assert_eq!(st["status"], "healthy");

        // Graceful shutdown cancels another in-flight hung RPC and cleans up the socket file.
        let cancelled2 = Arc::clone(&cancelled);
        cancelled2.store(false, Ordering::SeqCst);
        let ep_hang = endpoint.clone();
        let hang_client = tokio::spawn(async move {
            let _ = call_ipc_with_timeout(
                &ep_hang,
                "apps",
                serde_json::json!({}),
                Duration::from_secs(30),
            )
            .await;
        });
        disp.started.notified().await;
        let _ = shut_tx.send(());
        tokio::time::timeout(Duration::from_secs(2), srv)
            .await
            .expect("serve_ipc_until must shut down promptly even with hung RPC")
            .unwrap();
        let _ = hang_client.await;
        assert!(cancelled2.load(Ordering::SeqCst));
        assert!(
            !endpoint.exists(),
            "socket file should be removed on shutdown"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn multi_client_ipc_control_lock_fifo_handoff_wakes_immediately() {
        let dir = tempfile::tempdir().unwrap();
        let endpoint = dir.path().join("lock-handoff.sock");
        let client =
            Arc::new(PhoneClient::mock(true, false).with_runtime_dir(dir.path().to_path_buf()));
        let (shut_tx, shut_rx) = tokio::sync::oneshot::channel::<()>();
        let ep_srv = endpoint.clone();
        let disp: Arc<dyn RpcDispatcher> = client.clone();
        let srv = tokio::spawn(async move {
            let _ = serve_ipc_until(ep_srv, disp, async {
                let _ = shut_rx.await;
            })
            .await;
        });

        for _ in 0..40 {
            if call_ipc(&endpoint, "daemon_status", serde_json::json!({}))
                .await
                .is_ok()
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }

        // Client A acquires the control lock via IPC.
        let acq_a = call_ipc(
            &endpoint,
            "phone_control_lock",
            serde_json::json!({
                "operation": "acquire",
                "session_key": "proc-a",
                "owner": "worker-a",
                "reason": "checkout",
                "ttl": 60
            }),
        )
        .await
        .unwrap();
        assert_eq!(acq_a["ok"], true);
        assert_eq!(acq_a["control_lock"]["mine"], true);

        // Client B starts waiting with a huge 10s poll interval (proving true event-driven wakeup).
        let ep_b = endpoint.clone();
        let wait_b = tokio::spawn(async move {
            call_ipc(
                &ep_b,
                "phone_control_lock",
                serde_json::json!({
                    "operation": "wait",
                    "session_key": "proc-b",
                    "owner": "worker-b",
                    "reason": "passkey",
                    "ttl": 60,
                    "auto_acquire": true,
                    "timeout": 5.0,
                    "interval": 10.0
                }),
            )
            .await
            .unwrap()
        });

        tokio::time::sleep(Duration::from_millis(80)).await;

        // While B is waiting on connection #2, status & release on connection #3 must not block.
        let st = call_ipc(
            &endpoint,
            "phone_control_lock",
            serde_json::json!({ "operation": "status", "session_key": "proc-a" }),
        )
        .await
        .unwrap();
        assert_eq!(st["control_lock"]["owner"], "worker-a");

        let t0 = std::time::Instant::now();
        let rel_a = call_ipc(
            &endpoint,
            "phone_control_lock",
            serde_json::json!({ "operation": "release", "session_key": "proc-a" }),
        )
        .await
        .unwrap();
        assert_eq!(rel_a["ok"], true);

        let res_b = tokio::time::timeout(Duration::from_secs(2), wait_b)
            .await
            .expect("waiting IPC client must wake immediately on release")
            .unwrap();
        assert!(
            t0.elapsed() < Duration::from_secs(2),
            "event-driven FIFO handoff took too long: {:?}",
            t0.elapsed()
        );
        assert_eq!(res_b["ok"], true);
        assert_eq!(res_b["acquired"], true);
        assert_eq!(res_b["release_reason"], "released");
        assert_eq!(res_b["control_lock"]["owner"], "worker-b");
        assert_eq!(res_b["control_lock"]["mine"], true);

        let _ = call_ipc(
            &endpoint,
            "phone_control_lock",
            serde_json::json!({
                "operation": "release",
                "session_key": "proc-b",
                "end_keep_awake": true
            }),
        )
        .await;
        let _ = shut_tx.send(());
        let _ = srv.await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn ipc_caps_oversized_frames_enforces_socket_perms_and_protects_inflight_hid_act() {
        use std::os::unix::fs::PermissionsExt;
        use std::sync::atomic::{AtomicBool, Ordering};

        struct HidGuardDispatcher {
            act_started: tokio::sync::Notify,
            act_finished: Arc<AtomicBool>,
        }

        #[async_trait::async_trait]
        impl RpcDispatcher for HidGuardDispatcher {
            async fn dispatch(&self, method: &str, _params: Value) -> CoreResult<Value> {
                match method {
                    "act" => {
                        self.act_started.notify_one();
                        tokio::time::sleep(Duration::from_millis(120)).await;
                        self.act_finished.store(true, Ordering::SeqCst);
                        Ok(serde_json::json!({ "ok": true, "outcome": "done" }))
                    }
                    "status" => Ok(serde_json::json!({ "ok": true })),
                    other => Err(CoreError::coded("UNKNOWN_METHOD", other)),
                }
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let sock_dir = dir.path().join("priv-ipc");
        let endpoint = sock_dir.join("daemon.sock");
        let act_finished = Arc::new(AtomicBool::new(false));
        let disp = Arc::new(HidGuardDispatcher {
            act_started: tokio::sync::Notify::new(),
            act_finished: Arc::clone(&act_finished),
        });

        let (shut_tx, shut_rx) = tokio::sync::oneshot::channel::<()>();
        let ep_srv = endpoint.clone();
        let disp_srv: Arc<dyn RpcDispatcher> = disp.clone();
        let srv = tokio::spawn(async move {
            let _ = serve_ipc_until(ep_srv, disp_srv, async {
                let _ = shut_rx.await;
            })
            .await;
        });

        for _ in 0..40 {
            if endpoint.exists() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(15)).await;
        }

        // 1. Verify parent dir is 0700 and socket file is 0600
        let dir_mode = std::fs::metadata(&sock_dir).unwrap().permissions().mode() & 0o777;
        let sock_mode = std::fs::metadata(&endpoint).unwrap().permissions().mode() & 0o777;
        assert_eq!(dir_mode, 0o700);
        assert_eq!(sock_mode, 0o600);

        // 2. Send a 5 MiB unterminated frame -> bounded IPC_FRAME_TOO_LARGE rejection (no OOM)
        {
            let stream = tokio::net::UnixStream::connect(&endpoint).await.unwrap();
            let (read_half, mut write_half) = stream.into_split();
            let writer = tokio::spawn(async move {
                let chunk = vec![b'a'; 64 * 1024];
                for _ in 0..80 {
                    if write_half.write_all(&chunk).await.is_err() {
                        break;
                    }
                }
                let _ = write_half.shutdown().await;
            });
            let mut reader = BufReader::new(read_half);
            let mut resp_line = String::new();
            tokio::time::timeout(Duration::from_secs(5), reader.read_line(&mut resp_line))
                .await
                .expect("oversized IPC frame must be rejected promptly")
                .unwrap();
            let err = parse_rpc_response(&resp_line).unwrap_err();
            assert_eq!(err.code(), "IPC_FRAME_TOO_LARGE");
            let _ = writer.await;
        }

        // 3. Peer disconnect during in-flight mutating HID `act` MUST NOT silently cancel it
        {
            let mut stream = tokio::net::UnixStream::connect(&endpoint).await.unwrap();
            let req = serde_json::json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "act",
                "params": { "action": "tap" }
            });
            let mut raw = serde_json::to_string(&req).unwrap();
            raw.push('\n');
            stream.write_all(raw.as_bytes()).await.unwrap();
            stream.flush().await.unwrap();
            disp.act_started.notified().await;
            // Drop socket mid-flight!
            drop(stream);
        }
        for _ in 0..30 {
            if act_finished.load(Ordering::SeqCst) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(
            act_finished.load(Ordering::SeqCst),
            "in-flight mutating HID `act` must finish cleanly despite peer disconnect"
        );

        let _ = shut_tx.send(());
        let _ = srv.await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn serve_ipc_rejects_duplicate_live_daemon_without_unlinking_socket() {
        let dir = tempfile::tempdir().unwrap();
        let endpoint = dir.path().join("live-daemon.sock");
        let client = Arc::new(PhoneClient::mock(false, false));

        let (shut_tx, shut_rx) = tokio::sync::oneshot::channel::<()>();
        let ep_srv = endpoint.clone();
        let disp: Arc<dyn RpcDispatcher> = client.clone();
        let srv = tokio::spawn(async move {
            let _ = serve_ipc_until(ep_srv, disp, async {
                let _ = shut_rx.await;
            })
            .await;
        });

        for _ in 0..40 {
            if call_ipc(&endpoint, "daemon_status", serde_json::json!({}))
                .await
                .is_ok()
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(15)).await;
        }

        // Starting a second daemon on the same live socket must fail with DAEMON_ALREADY_RUNNING.
        let dup_disp: Arc<dyn RpcDispatcher> = Arc::new(PhoneClient::mock(false, false));
        let dup_err = serve_ipc_until(endpoint.clone(), dup_disp, std::future::pending())
            .await
            .unwrap_err();
        assert_eq!(dup_err.code(), "DAEMON_ALREADY_RUNNING");

        // The original daemon's socket must still exist and serve RPCs.
        assert!(endpoint.exists());
        let st = call_ipc(&endpoint, "daemon_status", serde_json::json!({}))
            .await
            .unwrap();
        assert_eq!(st["ok"], true);

        let _ = shut_tx.send(());
        let _ = srv.await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn serve_ipc_cleans_up_stale_socket_and_binds_cleanly() {
        let dir = tempfile::tempdir().unwrap();
        let endpoint = dir.path().join("stale-daemon.sock");

        // Create and drop a UnixListener so a stale socket file remains on disk.
        {
            let stale_listener = std::os::unix::net::UnixListener::bind(&endpoint).unwrap();
            drop(stale_listener);
        }
        assert!(endpoint.exists());

        let client = Arc::new(PhoneClient::mock(false, false));
        let (shut_tx, shut_rx) = tokio::sync::oneshot::channel::<()>();
        let ep_srv = endpoint.clone();
        let disp: Arc<dyn RpcDispatcher> = client.clone();
        let srv = tokio::spawn(async move {
            serve_ipc_until(ep_srv, disp, async {
                let _ = shut_rx.await;
            })
            .await
        });

        let mut ready = false;
        for _ in 0..40 {
            if call_ipc(&endpoint, "daemon_status", serde_json::json!({}))
                .await
                .is_ok()
            {
                ready = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
        assert!(
            ready,
            "daemon should clean up stale socket and bind cleanly"
        );

        let _ = shut_tx.send(());
        srv.await.unwrap().unwrap();
        assert!(!endpoint.exists());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn serve_ipc_shutdown_does_not_unlink_replaced_socket_inode() {
        let dir = tempfile::tempdir().unwrap();
        let endpoint = dir.path().join("replaced-inode.sock");
        let client = Arc::new(PhoneClient::mock(false, false));

        let (shut_tx, shut_rx) = tokio::sync::oneshot::channel::<()>();
        let ep_srv = endpoint.clone();
        let disp: Arc<dyn RpcDispatcher> = client.clone();
        let srv = tokio::spawn(async move {
            serve_ipc_until(ep_srv, disp, async {
                let _ = shut_rx.await;
            })
            .await
        });

        for _ in 0..40 {
            if call_ipc(&endpoint, "daemon_status", serde_json::json!({}))
                .await
                .is_ok()
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(15)).await;
        }

        // Simulate a newer daemon replacing the path with a different inode.
        std::fs::remove_file(&endpoint).unwrap();
        let replacement = std::os::unix::net::UnixListener::bind(&endpoint).unwrap();

        let _ = shut_tx.send(());
        srv.await.unwrap().unwrap();

        assert!(
            endpoint.exists(),
            "old daemon shutdown must not unlink a newer socket inode at the same path"
        );
        drop(replacement);
    }
}

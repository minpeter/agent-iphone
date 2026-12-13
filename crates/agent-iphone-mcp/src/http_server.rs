//! Lightweight loopback Streamable HTTP MCP server (`POST /mcp`, `DELETE /mcp`, `GET /health`),
//! OAuth 2.1 + RFC 7591 DCR endpoints (`GET /.well-known/oauth-authorization-server`,
//! `POST /register`, `POST /oauth/authorize`, `POST /oauth/token`), and LRU
//! [`BoundedSessionManager`].
//!
//! Uses pure `tokio::net::TcpListener` with zero extra HTTP framework dependencies.
//! Binds strictly to loopback by default and supports optional static or OAuth 2.1 Bearer tokens.

use std::collections::{HashMap, VecDeque};
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::Value;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};

use crate::oauth::{AuthorizeRequest, DcrRequest, OAuthConfig, OAuthServer, TokenRequest};
use crate::server::{MCP_PROTOCOL_VERSION, McpServer};

/// Maximum accepted HTTP request body size (4 MiB).
const MAX_BODY_BYTES: usize = 4 * 1024 * 1024;
/// Maximum accepted HTTP header block size (32 KiB).
const MAX_HEADER_BYTES: usize = 32 * 1024;
/// Default maximum concurrent HTTP MCP sessions before LRU eviction.
pub const DEFAULT_MAX_HTTP_SESSIONS: usize = 64;
/// Default HTTP MCP session idle TTL (30 minutes).
pub const DEFAULT_SESSION_IDLE_TTL_SECS: u64 = 1800;

/// Metadata tracked for an active Streamable HTTP MCP session.
#[derive(Debug, Clone)]
pub struct HttpSession {
    pub id: String,
    pub created_at: Instant,
    pub last_accessed: Instant,
    pub request_count: u64,
    pub client_id: Option<String>,
}

struct SessionStore {
    sessions: HashMap<String, HttpSession>,
    lru_order: VecDeque<String>,
    evicted_count: u64,
    next_id: u64,
}

/// LRU-evicting bounded session manager capping concurrent Streamable HTTP MCP sessions
/// with automatic idle expiration and clean teardown.
pub struct BoundedSessionManager {
    max_sessions: usize,
    idle_ttl: Duration,
    inner: Mutex<SessionStore>,
}

impl BoundedSessionManager {
    pub fn new(max_sessions: usize, idle_ttl: Duration) -> Self {
        Self {
            max_sessions: max_sessions.max(1),
            idle_ttl,
            inner: Mutex::new(SessionStore {
                sessions: HashMap::new(),
                lru_order: VecDeque::new(),
                evicted_count: 0,
                next_id: 1,
            }),
        }
    }

    pub fn default_bounded() -> Self {
        Self::new(
            DEFAULT_MAX_HTTP_SESSIONS,
            Duration::from_secs(DEFAULT_SESSION_IDLE_TTL_SECS),
        )
    }

    pub fn capacity(&self) -> usize {
        self.max_sessions
    }

    pub fn len(&self) -> usize {
        let mut guard = self.inner.lock().unwrap();
        self.prune_expired_locked(&mut guard, Instant::now());
        guard.sessions.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn evicted_count(&self) -> u64 {
        self.inner.lock().unwrap().evicted_count
    }

    fn prune_expired_locked(&self, store: &mut SessionStore, now: Instant) -> Vec<String> {
        let mut expired = Vec::new();
        store.sessions.retain(|id, sess| {
            let alive = now.saturating_duration_since(sess.last_accessed) < self.idle_ttl;
            if !alive {
                expired.push(id.clone());
            }
            alive
        });
        if !expired.is_empty() {
            store.lru_order.retain(|id| store.sessions.contains_key(id));
            store.evicted_count = store.evicted_count.saturating_add(expired.len() as u64);
        }
        expired
    }

    /// Create a new session, evicting expired or least-recently-used sessions if at capacity.
    /// Returns `(new_session_id, evicted_session_ids)`.
    pub fn create_session(&self, client_id: Option<String>) -> (String, Vec<String>) {
        let mut guard = self.inner.lock().unwrap();
        let now = Instant::now();
        let mut evicted = self.prune_expired_locked(&mut guard, now);

        while guard.sessions.len() >= self.max_sessions {
            if let Some(oldest_id) = guard.lru_order.pop_front() {
                if guard.sessions.remove(&oldest_id).is_some() {
                    guard.evicted_count = guard.evicted_count.saturating_add(1);
                    evicted.push(oldest_id);
                }
            } else {
                break;
            }
        }

        let seq = guard.next_id;
        guard.next_id = guard.next_id.saturating_add(1);
        let id = format!("mcp-http-{}-{seq}", std::process::id());
        guard.sessions.insert(
            id.clone(),
            HttpSession {
                id: id.clone(),
                created_at: now,
                last_accessed: now,
                request_count: 1,
                client_id,
            },
        );
        guard.lru_order.push_back(id.clone());
        (id, evicted)
    }

    /// Touch an existing session (promoting it to MRU) or create a new session if absent/expired.
    /// Returns `(session_id, reused_existing, evicted_session_ids)`.
    pub fn touch_or_create(
        &self,
        session_id: Option<&str>,
        client_id: Option<String>,
    ) -> (String, bool, Vec<String>) {
        if let Some(sid) = session_id.map(str::trim).filter(|s| !s.is_empty()) {
            let mut guard = self.inner.lock().unwrap();
            let now = Instant::now();
            let evicted = self.prune_expired_locked(&mut guard, now);
            if let Some(sess) = guard.sessions.get_mut(sid) {
                sess.last_accessed = now;
                sess.request_count = sess.request_count.saturating_add(1);
                if sess.client_id.is_none() {
                    sess.client_id = client_id;
                }
                guard.lru_order.retain(|id| id != sid);
                guard.lru_order.push_back(sid.to_string());
                return (sid.to_string(), true, evicted);
            }
        }
        let (new_id, evicted) = self.create_session(client_id);
        (new_id, false, evicted)
    }

    /// Inspect a session snapshot without mutating LRU order.
    pub fn get(&self, session_id: &str) -> Option<HttpSession> {
        let mut guard = self.inner.lock().unwrap();
        self.prune_expired_locked(&mut guard, Instant::now());
        guard.sessions.get(session_id).cloned()
    }

    /// Cleanly remove a session (e.g. on `DELETE /mcp`).
    pub fn remove(&self, session_id: &str) -> bool {
        let mut guard = self.inner.lock().unwrap();
        guard.lru_order.retain(|id| id != session_id);
        guard.sessions.remove(session_id).is_some()
    }
}

/// Configuration for the Streamable HTTP MCP server.
#[derive(Debug, Clone)]
pub struct HttpMcpConfig {
    pub bind_addr: SocketAddr,
    pub bearer_token: Option<String>,
    /// Must be explicitly `true` to bind a non-loopback address (default: `false`).
    pub allow_non_loopback: bool,
    /// Explicitly enable OAuth 2.1 DCR/PKCE endpoints (default: `false`).
    pub enable_oauth: bool,
    /// Operator consent token required via `X-OAuth-Consent-Token` on `/oauth/authorize`
    /// whenever `enable_oauth` is `true`.
    pub oauth_consent_token: Option<String>,
}

impl HttpMcpConfig {
    pub fn loopback(port: u16) -> Self {
        Self {
            bind_addr: SocketAddr::from(([127, 0, 0, 1], port)),
            bearer_token: None,
            allow_non_loopback: false,
            enable_oauth: false,
            oauth_consent_token: None,
        }
    }

    pub fn with_bearer_token(mut self, token: Option<String>) -> Self {
        self.bearer_token = token.filter(|t| !t.trim().is_empty());
        self
    }

    pub fn with_oauth(mut self, consent_token: impl Into<String>) -> Self {
        let tok = consent_token.into();
        self.enable_oauth = true;
        self.oauth_consent_token = Some(tok).filter(|t| !t.trim().is_empty());
        self
    }

    pub fn validate(&self) -> std::io::Result<()> {
        if !self.allow_non_loopback && !self.bind_addr.ip().is_loopback() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                format!(
                    "Refusing to bind Streamable HTTP MCP server to non-loopback address {} without explicit allow_non_loopback",
                    self.bind_addr
                ),
            ));
        }
        let has_bearer = self
            .bearer_token
            .as_deref()
            .is_some_and(|t| !t.trim().is_empty());
        if self.allow_non_loopback && !has_bearer {
            return Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "Refusing to enable allow_non_loopback without a non-empty bearer_token",
            ));
        }
        if self.enable_oauth
            && self
                .oauth_consent_token
                .as_deref()
                .is_none_or(|t| t.trim().is_empty())
        {
            return Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "Refusing to enable OAuth 2.1 endpoints without a non-empty oauth_consent_token",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct HttpSecurityPolicy {
    expected_token: Option<Arc<String>>,
    enable_oauth: bool,
    oauth_consent_token: Option<Arc<String>>,
    allow_non_loopback: bool,
}

impl HttpSecurityPolicy {
    fn from_config(config: &HttpMcpConfig) -> Self {
        Self {
            expected_token: config
                .bearer_token
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|s| Arc::new(s.to_string())),
            enable_oauth: config.enable_oauth,
            oauth_consent_token: config
                .oauth_consent_token
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|s| Arc::new(s.to_string())),
            allow_non_loopback: config.allow_non_loopback,
        }
    }
}

/// Bind and serve Streamable HTTP MCP requests until a shutdown signal (`SIGINT`, `SIGTERM`,
/// or `SIGHUP`) is received, tearing down any active `DisplayService` streams cleanly on exit.
pub async fn serve_http(server: Arc<McpServer>, config: HttpMcpConfig) -> std::io::Result<()> {
    config.validate()?;
    server.register_agent_pid_guard();
    let listener = TcpListener::bind(config.bind_addr).await?;
    tracing::info!(
        addr = %listener.local_addr()?,
        auth = config.bearer_token.is_some(),
        oauth = config.enable_oauth,
        "agent-iphone Streamable HTTP MCP server listening"
    );
    let issuer = listener
        .local_addr()
        .map(|a| format!("http://{a}"))
        .unwrap_or_else(|_| "http://127.0.0.1:8787".to_string());
    let oauth = Arc::new(OAuthServer::new(OAuthConfig::for_issuer(issuer)));
    let sessions = Arc::new(BoundedSessionManager::default_bounded());
    let srv_for_loop = Arc::clone(&server);
    let res = tokio::select! {
        r = serve_http_on_listener_with_config(srv_for_loop, listener, config, oauth, sessions) => r,
        _ = agent_iphone_core::wait_for_shutdown_signal() => Ok(()),
    };
    server.teardown_on_shutdown().await;
    res
}

/// Serve Streamable HTTP MCP requests on an already-bound [`TcpListener`] with default
/// OAuth 2.1 DCR server (disabled by default) and [`BoundedSessionManager`].
pub async fn serve_http_on_listener(
    server: Arc<McpServer>,
    listener: TcpListener,
    bearer_token: Option<String>,
) -> std::io::Result<()> {
    let issuer = listener
        .local_addr()
        .map(|a| format!("http://{a}"))
        .unwrap_or_else(|_| "http://127.0.0.1:8787".to_string());
    let oauth = Arc::new(OAuthServer::new(OAuthConfig::for_issuer(issuer)));
    let sessions = Arc::new(BoundedSessionManager::default_bounded());
    serve_http_on_listener_with_state(server, listener, bearer_token, oauth, sessions).await
}

/// Serve Streamable HTTP MCP requests with explicit [`OAuthServer`] and [`BoundedSessionManager`]
/// (OAuth endpoints disabled by default).
pub async fn serve_http_on_listener_with_state(
    server: Arc<McpServer>,
    listener: TcpListener,
    bearer_token: Option<String>,
    oauth: Arc<OAuthServer>,
    sessions: Arc<BoundedSessionManager>,
) -> std::io::Result<()> {
    let bind_addr = listener
        .local_addr()
        .unwrap_or_else(|_| SocketAddr::from(([127, 0, 0, 1], 8787)));
    let config = HttpMcpConfig {
        bind_addr,
        bearer_token,
        allow_non_loopback: !bind_addr.ip().is_loopback(),
        enable_oauth: false,
        oauth_consent_token: None,
    };
    serve_http_on_listener_with_config(server, listener, config, oauth, sessions).await
}

/// Serve Streamable HTTP MCP requests with explicit [`HttpMcpConfig`], [`OAuthServer`], and
/// [`BoundedSessionManager`].
pub async fn serve_http_on_listener_with_config(
    server: Arc<McpServer>,
    listener: TcpListener,
    config: HttpMcpConfig,
    oauth: Arc<OAuthServer>,
    sessions: Arc<BoundedSessionManager>,
) -> std::io::Result<()> {
    struct AbortOnDrop(tokio::task::JoinHandle<()>);
    impl Drop for AbortOnDrop {
        fn drop(&mut self) {
            self.0.abort();
        }
    }

    let _watchdog = AbortOnDrop(server.spawn_idle_watchdog());
    let security = Arc::new(HttpSecurityPolicy::from_config(&config));

    loop {
        let (stream, _peer) = listener.accept().await?;
        let srv = Arc::clone(&server);
        let sec = Arc::clone(&security);
        let oa = Arc::clone(&oauth);
        let sess = Arc::clone(&sessions);
        tokio::spawn(async move {
            if let Err(err) = handle_connection(stream, srv, sec, oa, sess).await {
                tracing::debug!(error = %err, "HTTP MCP connection closed");
            }
        });
    }
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn extract_bearer_token(auth_header: Option<&str>) -> Option<&str> {
    let header = auth_header?;
    let mut parts = header.trim().splitn(2, char::is_whitespace);
    let scheme = parts.next().unwrap_or_default();
    let token = parts.next().unwrap_or_default().trim();
    if scheme.eq_ignore_ascii_case("Bearer") && !token.is_empty() {
        Some(token)
    } else {
        None
    }
}

#[derive(Debug, Clone)]
struct AuthContext {
    client_id: Option<String>,
    /// Granted OAuth scopes when authenticated via OAuth 2.1; `None` for static Bearer or local
    /// unauthenticated loopback mode.
    granted_scopes: Option<Vec<String>>,
}

fn is_valid_port(port: &str) -> bool {
    !port.is_empty()
        && port.bytes().all(|b| b.is_ascii_digit())
        && port.parse::<u16>().ok().is_some_and(|p| p > 0)
}

/// Returns `true` iff `host_header` is a strict loopback host (`127.0.0.1`, `localhost`, `[::1]`)
/// with an optional valid TCP port. Blocks DNS-rebinding attacks.
fn is_loopback_host(host_header: &str) -> bool {
    let h = host_header.trim();
    if h.is_empty() || h.contains('/') || h.contains('@') || h.chars().any(char::is_whitespace) {
        return false;
    }
    if let Some(rest) = h.strip_prefix("[::1]") {
        return rest.is_empty() || rest.strip_prefix(':').is_some_and(is_valid_port);
    }
    let (host, port) = match h.rsplit_once(':') {
        Some((host, port)) => (host, Some(port)),
        None => (h, None),
    };
    if let Some(p) = port {
        if !is_valid_port(p) {
            return false;
        }
    }
    host == "127.0.0.1" || host.eq_ignore_ascii_case("localhost")
}

/// Returns `true` iff `origin_header` is a strict loopback `http://` or `https://` origin.
/// Blocks cross-site POST / CSRF attacks from arbitrary web pages.
fn is_loopback_origin(origin_header: &str) -> bool {
    let o = origin_header.trim();
    if o.is_empty() || o.chars().any(char::is_whitespace) {
        return false;
    }
    let host_port = if let Some(r) = o.strip_prefix("http://") {
        r
    } else if let Some(r) = o.strip_prefix("https://") {
        r
    } else {
        return false;
    };
    is_loopback_host(host_port)
}

/// Validate request authorization.
///
/// Security invariants:
/// - When static `expected_token` (`--bearer-token`) is configured, ONLY that exact static token
///   is accepted (OAuth tokens NEVER bypass `--bearer-token`).
/// - When `expected_token` is `None` and `enable_oauth` is `true`, a valid OAuth 2.1 Bearer token
///   is required and its granted scopes are enforced per tool call.
/// - When `expected_token` is `None` and `enable_oauth` is `false`, unauthenticated loopback
///   requests are permitted (while any bogus `Authorization: Bearer ...` header is rejected).
fn check_bearer_auth(
    auth_header: Option<&str>,
    security: &HttpSecurityPolicy,
    oauth: &OAuthServer,
) -> Result<AuthContext, ()> {
    if let Some(expected) = security.expected_token.as_deref() {
        let presented = extract_bearer_token(auth_header).ok_or(())?;
        if constant_time_eq(presented.as_bytes(), expected.as_bytes()) {
            return Ok(AuthContext {
                client_id: Some("static-bearer".to_string()),
                granted_scopes: None,
            });
        }
        return Err(());
    }

    if let Some(presented) = extract_bearer_token(auth_header) {
        if security.enable_oauth {
            if let Some(info) = oauth.validate_bearer_token(presented) {
                let scopes = info
                    .scope
                    .split_whitespace()
                    .map(str::to_string)
                    .collect();
                return Ok(AuthContext {
                    client_id: Some(info.client_id),
                    granted_scopes: Some(scopes),
                });
            }
        }
        return Err(());
    }

    if security.enable_oauth {
        return Err(());
    }

    Ok(AuthContext {
        client_id: None,
        granted_scopes: None,
    })
}

/// Returns `true` when the given MCP tool call performs a mutating/control operation that
/// requires the `mcp:control` OAuth scope. Fails closed (`true`) for any unknown tool.
fn tool_requires_control_scope(tool_name: &str, args: &Value) -> bool {
    match tool_name {
        "phone_devices"
        | "phone_capabilities"
        | "phone_status"
        | "phone_apps"
        | "phone_icons"
        | "phone_ax"
        | "phone_pull"
        | "phone_observe"
        | "phone_wait"
        | "phone_wait_auth"
        | "phone_doctor"
        | "phone_read"
        | "phone_find"
        | "phone_syslog"
        | "phone_diagnose"
        | "phone_crashes"
        | "phone_audio"
        | "phone_describe" => false,
        "phone_wait_ready" => args
            .get("auto_acquire")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        "phone_act"
        | "phone_batch"
        | "phone_script"
        | "phone_eval"
        | "phone_push"
        | "phone_fill_secret"
        | "phone_pause"
        | "phone_connect" => true,
        "phone_dnd" => {
            let action = args
                .get("action")
                .and_then(Value::as_str)
                .unwrap_or("status")
                .trim()
                .to_ascii_lowercase();
            action != "status"
        }
        "phone_control_lock" => {
            let op = args
                .get("operation")
                .or_else(|| args.get("action"))
                .and_then(Value::as_str)
                .unwrap_or("status")
                .trim()
                .to_ascii_lowercase();
            op != "status"
        }
        "phone_record" => {
            let action = args
                .get("action")
                .or_else(|| args.get("operation"))
                .and_then(Value::as_str)
                .unwrap_or("status")
                .trim()
                .to_ascii_lowercase();
            action != "status"
        }
        "phone_manage_workflows" => {
            let action = args
                .get("action")
                .and_then(Value::as_str)
                .unwrap_or("list")
                .trim()
                .to_ascii_lowercase();
            !matches!(action.as_str(), "list" | "status")
        }
        "phone_control" => {
            let op = args
                .get("op")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase();
            match op.as_str() {
                "wait" | "wait_auth" => false,
                "wait_ready" => args
                    .get("params")
                    .and_then(|p| p.get("auto_acquire"))
                    .or_else(|| args.get("auto_acquire"))
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
                "lock" => {
                    let action = args
                        .get("params")
                        .and_then(|p| p.get("operation").or_else(|| p.get("action")))
                        .or_else(|| args.get("operation").or_else(|| args.get("action")))
                        .and_then(Value::as_str)
                        .unwrap_or("status")
                        .trim()
                        .to_ascii_lowercase();
                    action != "status"
                }
                "estop" | "record" => {
                    let action = args
                        .get("params")
                        .and_then(|p| p.get("action").or_else(|| p.get("operation")))
                        .and_then(Value::as_str)
                        .unwrap_or("status")
                        .trim()
                        .to_ascii_lowercase();
                    action != "status"
                }
                _ => true,
            }
        }
        _ => true,
    }
}

/// Check OAuth scopes for a single parsed JSON-RPC message.
/// Returns `Err((req_id, message))` if the token lacks the required scope.
fn check_jsonrpc_scopes(
    msg: &Value,
    granted_scopes: Option<&[String]>,
) -> Result<(), (Value, String)> {
    let Some(scopes) = granted_scopes else {
        return Ok(());
    };
    let method = msg.get("method").and_then(Value::as_str).unwrap_or("");
    if method != "tools/call" {
        return Ok(());
    }
    let req_id = msg.get("id").cloned().unwrap_or(Value::Null);
    let params = msg.get("params").unwrap_or(&Value::Null);
    let tool_name = params.get("name").and_then(Value::as_str).unwrap_or("");
    let args = params.get("arguments").unwrap_or(&Value::Null);

    let has_control = scopes.iter().any(|s| s == "mcp:control");
    let has_read = has_control || scopes.iter().any(|s| s == "mcp:read");

    if tool_requires_control_scope(tool_name, args) {
        if !has_control {
            return Err((
                req_id,
                format!(
                    "insufficient_scope: tool {tool_name:?} requires 'mcp:control' OAuth scope"
                ),
            ));
        }
    } else if !has_read {
        return Err((
            req_id,
            format!("insufficient_scope: tool {tool_name:?} requires 'mcp:read' OAuth scope"),
        ));
    }
    Ok(())
}

async fn handle_connection(
    stream: TcpStream,
    server: Arc<McpServer>,
    security: Arc<HttpSecurityPolicy>,
    oauth: Arc<OAuthServer>,
    sessions: Arc<BoundedSessionManager>,
) -> std::io::Result<()> {
    let mut reader = BufReader::new(stream);
    let mut request_line = String::new();
    let n = reader.read_line(&mut request_line).await?;
    if n == 0 {
        return Ok(());
    }
    let parts: Vec<&str> = request_line.split_whitespace().collect();
    if parts.len() < 2 {
        write_http_response(
            reader.get_mut(),
            400,
            "Bad Request",
            "application/json",
            br#"{"ok":false,"error":"malformed request line"}"#,
            None,
            None,
        )
        .await?;
        return Ok(());
    }
    let method = parts[0];
    let raw_target = parts[1];
    let path = raw_target.split('?').next().unwrap_or(raw_target);

    let mut content_length: usize = 0;
    let mut auth_header: Option<String> = None;
    let mut session_header: Option<String> = None;
    let mut host_header: Option<String> = None;
    let mut origin_header: Option<String> = None;
    let mut consent_header: Option<String> = None;
    let mut header_bytes: usize = request_line.len();

    loop {
        let mut line = String::new();
        let read = reader.read_line(&mut line).await?;
        if read == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        header_bytes += read;
        if header_bytes > MAX_HEADER_BYTES {
            write_http_response(
                reader.get_mut(),
                431,
                "Request Header Fields Too Large",
                "application/json",
                br#"{"ok":false,"error":"headers too large"}"#,
                None,
                None,
            )
            .await?;
            return Ok(());
        }
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim();
            let val = v.trim();
            if key.eq_ignore_ascii_case("content-length") {
                content_length = val.parse::<usize>().unwrap_or(0);
            } else if key.eq_ignore_ascii_case("authorization") {
                auth_header = Some(val.to_string());
            } else if key.eq_ignore_ascii_case("mcp-session-id") {
                session_header = Some(val.to_string());
            } else if key.eq_ignore_ascii_case("host") {
                host_header = Some(val.to_string());
            } else if key.eq_ignore_ascii_case("origin") {
                origin_header = Some(val.to_string());
            } else if key.eq_ignore_ascii_case("x-oauth-consent-token") {
                consent_header = Some(val.to_string());
            }
        }
    }

    // DNS-rebinding protection: validate Host header is strictly loopback unless explicitly
    // configured with allow_non_loopback.
    if !security.allow_non_loopback {
        let valid_host = host_header.as_deref().is_some_and(is_loopback_host);
        if !valid_host {
            write_http_response(
                reader.get_mut(),
                403,
                "Forbidden",
                "application/json",
                br#"{"ok":false,"error":"forbidden_host","message":"Host header must be a loopback address (127.0.0.1, localhost, or [::1])"}"#,
                None,
                None,
            )
            .await?;
            return Ok(());
        }
    }

    // Cross-site POST / CSRF protection: if Origin is present, it MUST be a loopback origin.
    let validated_origin: Option<String> = if let Some(ref origin) = origin_header {
        if !is_loopback_origin(origin) {
            write_http_response(
                reader.get_mut(),
                403,
                "Forbidden",
                "application/json",
                br#"{"ok":false,"error":"forbidden_origin","message":"Origin header must be a loopback origin"}"#,
                None,
                None,
            )
            .await?;
            return Ok(());
        }
        Some(origin.clone())
    } else {
        None
    };

    if content_length > MAX_BODY_BYTES {
        write_http_response(
            reader.get_mut(),
            413,
            "Payload Too Large",
            "application/json",
            br#"{"ok":false,"error":"request body exceeds limit"}"#,
            None,
            validated_origin.as_deref(),
        )
        .await?;
        return Ok(());
    }

    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body).await?;
    }

    let mut stream = reader.into_inner();
    let origin_ref = validated_origin.as_deref();
    match (method, path) {
        ("GET", "/health") => {
            let payload = serde_json::json!({
                "ok": true,
                "service": "agent-iphone-mcp",
                "transport": "streamable-http",
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "toolProfile": server.tool_profile().as_str(),
                "toolCount": server.active_tools().len(),
                "activeSessions": sessions.len(),
                "maxSessions": sessions.capacity(),
                "evictedSessions": sessions.evicted_count(),
                "oauthEnabled": security.enable_oauth,
            });
            let bytes = serde_json::to_vec(&payload).unwrap_or_default();
            write_http_response(&mut stream, 200, "OK", "application/json", &bytes, None, origin_ref)
                .await
        }
        ("GET", "/.well-known/oauth-authorization-server") => {
            if !security.enable_oauth {
                return write_http_response(
                    &mut stream,
                    403,
                    "Forbidden",
                    "application/json",
                    br#"{"error":"oauth_disabled","error_description":"OAuth endpoints are disabled on this server"}"#,
                    None,
                    origin_ref,
                )
                .await;
            }
            let bytes = serde_json::to_vec(&oauth.metadata_json()).unwrap_or_default();
            write_http_response(&mut stream, 200, "OK", "application/json", &bytes, None, origin_ref)
                .await
        }
        ("POST", "/register") => {
            if !security.enable_oauth {
                return write_http_response(
                    &mut stream,
                    403,
                    "Forbidden",
                    "application/json",
                    br#"{"error":"oauth_disabled","error_description":"OAuth endpoints are disabled on this server"}"#,
                    None,
                    origin_ref,
                )
                .await;
            }
            let req: DcrRequest = match serde_json::from_slice(&body) {
                Ok(r) => r,
                Err(err) => {
                    let err_body = serde_json::to_vec(&serde_json::json!({
                        "error": "invalid_client_metadata",
                        "error_description": format!("Invalid JSON body: {err}"),
                    }))
                    .unwrap_or_default();
                    return write_http_response(
                        &mut stream,
                        400,
                        "Bad Request",
                        "application/json",
                        &err_body,
                        None,
                        origin_ref,
                    )
                    .await;
                }
            };
            match oauth.register_client(req) {
                Ok(client) => {
                    let bytes = serde_json::to_vec(&client).unwrap_or_default();
                    write_http_response(
                        &mut stream,
                        201,
                        "Created",
                        "application/json",
                        &bytes,
                        None,
                        origin_ref,
                    )
                    .await
                }
                Err(err) => {
                    let bytes = serde_json::to_vec(&err.to_json()).unwrap_or_default();
                    let reason = if err.http_status == 401 {
                        "Unauthorized"
                    } else {
                        "Bad Request"
                    };
                    write_http_response(
                        &mut stream,
                        err.http_status,
                        reason,
                        "application/json",
                        &bytes,
                        None,
                        origin_ref,
                    )
                    .await
                }
            }
        }
        ("POST", "/oauth/authorize") => {
            if !security.enable_oauth {
                return write_http_response(
                    &mut stream,
                    403,
                    "Forbidden",
                    "application/json",
                    br#"{"error":"oauth_disabled","error_description":"OAuth endpoints are disabled on this server"}"#,
                    None,
                    origin_ref,
                )
                .await;
            }
            let consent_ok = match (
                security.oauth_consent_token.as_deref(),
                consent_header.as_deref(),
            ) {
                (Some(expected), Some(presented)) => {
                    constant_time_eq(presented.as_bytes(), expected.as_bytes())
                }
                _ => false,
            };
            if !consent_ok {
                return write_http_response(
                    &mut stream,
                    403,
                    "Forbidden",
                    "application/json",
                    br#"{"error":"consent_required","error_description":"Valid X-OAuth-Consent-Token header is required for operator consent"}"#,
                    None,
                    origin_ref,
                )
                .await;
            }
            let req: AuthorizeRequest = match serde_json::from_slice(&body) {
                Ok(r) => r,
                Err(err) => {
                    let err_body = serde_json::to_vec(&serde_json::json!({
                        "error": "invalid_request",
                        "error_description": format!("Invalid JSON body: {err}"),
                    }))
                    .unwrap_or_default();
                    return write_http_response(
                        &mut stream,
                        400,
                        "Bad Request",
                        "application/json",
                        &err_body,
                        None,
                        origin_ref,
                    )
                    .await;
                }
            };
            match oauth.issue_authorization_code(&req) {
                Ok(code) => {
                    let payload = serde_json::json!({
                        "code": code,
                        "state": req.state,
                        "redirect_uri": req.redirect_uri,
                    });
                    let bytes = serde_json::to_vec(&payload).unwrap_or_default();
                    write_http_response(
                        &mut stream,
                        200,
                        "OK",
                        "application/json",
                        &bytes,
                        None,
                        origin_ref,
                    )
                    .await
                }
                Err(err) => {
                    let bytes = serde_json::to_vec(&err.to_json()).unwrap_or_default();
                    let reason = if err.http_status == 401 {
                        "Unauthorized"
                    } else {
                        "Bad Request"
                    };
                    write_http_response(
                        &mut stream,
                        err.http_status,
                        reason,
                        "application/json",
                        &bytes,
                        None,
                        origin_ref,
                    )
                    .await
                }
            }
        }
        ("POST", "/oauth/token") => {
            if !security.enable_oauth {
                return write_http_response(
                    &mut stream,
                    403,
                    "Forbidden",
                    "application/json",
                    br#"{"error":"oauth_disabled","error_description":"OAuth endpoints are disabled on this server"}"#,
                    None,
                    origin_ref,
                )
                .await;
            }
            let req: TokenRequest = match serde_json::from_slice(&body) {
                Ok(r) => r,
                Err(err) => {
                    let err_body = serde_json::to_vec(&serde_json::json!({
                        "error": "invalid_request",
                        "error_description": format!("Invalid JSON body: {err}"),
                    }))
                    .unwrap_or_default();
                    return write_http_response(
                        &mut stream,
                        400,
                        "Bad Request",
                        "application/json",
                        &err_body,
                        None,
                        origin_ref,
                    )
                    .await;
                }
            };
            match oauth.exchange_code_for_token(&req) {
                Ok(token_resp) => {
                    let bytes = serde_json::to_vec(&token_resp).unwrap_or_default();
                    write_http_response(
                        &mut stream,
                        200,
                        "OK",
                        "application/json",
                        &bytes,
                        None,
                        origin_ref,
                    )
                    .await
                }
                Err(err) => {
                    let bytes = serde_json::to_vec(&err.to_json()).unwrap_or_default();
                    let reason = if err.http_status == 401 {
                        "Unauthorized"
                    } else {
                        "Bad Request"
                    };
                    write_http_response(
                        &mut stream,
                        err.http_status,
                        reason,
                        "application/json",
                        &bytes,
                        None,
                        origin_ref,
                    )
                    .await
                }
            }
        }
        ("OPTIONS", "/mcp" | "/register" | "/oauth/authorize" | "/oauth/token") => {
            write_http_response(
                &mut stream,
                204,
                "No Content",
                "text/plain",
                b"",
                None,
                origin_ref,
            )
            .await
        }
        ("DELETE", "/mcp") => {
            if check_bearer_auth(auth_header.as_deref(), &security, &oauth).is_err() {
                return write_http_response(
                    &mut stream,
                    401,
                    "Unauthorized",
                    "application/json",
                    br#"{"ok":false,"error":"missing or invalid Bearer token"}"#,
                    None,
                    origin_ref,
                )
                .await;
            }
            let removed = session_header
                .as_deref()
                .map(|sid| sessions.remove(sid))
                .unwrap_or(false);
            let payload = serde_json::json!({
                "ok": true,
                "removed": removed,
                "activeSessions": sessions.len(),
            });
            let bytes = serde_json::to_vec(&payload).unwrap_or_default();
            write_http_response(
                &mut stream,
                200,
                "OK",
                "application/json",
                &bytes,
                None,
                origin_ref,
            )
            .await
        }
        ("POST", "/mcp") => {
            let auth = match check_bearer_auth(auth_header.as_deref(), &security, &oauth) {
                Ok(ctx) => ctx,
                Err(()) => {
                    return write_http_response(
                        &mut stream,
                        401,
                        "Unauthorized",
                        "application/json",
                        br#"{"ok":false,"error":"missing or invalid Bearer token"}"#,
                        None,
                        origin_ref,
                    )
                    .await;
                }
            };

            let (session_id, _reused, evicted) =
                sessions.touch_or_create(session_header.as_deref(), auth.client_id);
            if !evicted.is_empty() {
                tracing::debug!(evicted = ?evicted, "Evicted idle/LRU HTTP MCP sessions");
            }

            let body_str = match std::str::from_utf8(&body) {
                Ok(s) => s.trim(),
                Err(_) => {
                    return write_http_response(
                        &mut stream,
                        400,
                        "Bad Request",
                        "application/json",
                        br#"{"jsonrpc":"2.0","id":null,"error":{"code":-32700,"message":"invalid UTF-8 body"}}"#,
                        Some(&session_id),
                        origin_ref,
                    )
                    .await;
                }
            };

            let parsed: Value = match serde_json::from_str(body_str) {
                Ok(v) => v,
                Err(err) => {
                    let err_body = serde_json::to_vec(&serde_json::json!({
                        "jsonrpc": "2.0",
                        "id": Value::Null,
                        "error": { "code": -32700, "message": format!("Parse error: {err}") }
                    }))
                    .unwrap_or_default();
                    return write_http_response(
                        &mut stream,
                        400,
                        "Bad Request",
                        "application/json",
                        &err_body,
                        Some(&session_id),
                        origin_ref,
                    )
                    .await;
                }
            };

            if let Value::Array(items) = parsed {
                for item in &items {
                    if let Err((req_id, msg)) =
                        check_jsonrpc_scopes(item, auth.granted_scopes.as_deref())
                    {
                        let err_body = serde_json::to_vec(&serde_json::json!({
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "error": { "code": -32003, "message": msg }
                        }))
                        .unwrap_or_default();
                        return write_http_response(
                            &mut stream,
                            403,
                            "Forbidden",
                            "application/json",
                            &err_body,
                            Some(&session_id),
                            origin_ref,
                        )
                        .await;
                    }
                }
                let mut responses = Vec::new();
                for item in items {
                    let line = serde_json::to_string(&item).unwrap_or_default();
                    if let Some(resp) = server.handle_json_line(&line).await {
                        responses.push(resp);
                    }
                }
                if responses.is_empty() {
                    return write_http_response(
                        &mut stream,
                        202,
                        "Accepted",
                        "application/json",
                        b"",
                        Some(&session_id),
                        origin_ref,
                    )
                    .await;
                }
                let bytes = serde_json::to_vec(&responses).unwrap_or_default();
                return write_http_response(
                    &mut stream,
                    200,
                    "OK",
                    "application/json",
                    &bytes,
                    Some(&session_id),
                    origin_ref,
                )
                .await;
            }

            if let Err((req_id, msg)) =
                check_jsonrpc_scopes(&parsed, auth.granted_scopes.as_deref())
            {
                let err_body = serde_json::to_vec(&serde_json::json!({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": { "code": -32003, "message": msg }
                }))
                .unwrap_or_default();
                return write_http_response(
                    &mut stream,
                    403,
                    "Forbidden",
                    "application/json",
                    &err_body,
                    Some(&session_id),
                    origin_ref,
                )
                .await;
            }

            match server.handle_json_line(body_str).await {
                Some(resp) => {
                    let bytes = serde_json::to_vec(&resp).unwrap_or_default();
                    write_http_response(
                        &mut stream,
                        200,
                        "OK",
                        "application/json",
                        &bytes,
                        Some(&session_id),
                        origin_ref,
                    )
                    .await
                }
                None => {
                    write_http_response(
                        &mut stream,
                        202,
                        "Accepted",
                        "application/json",
                        b"",
                        Some(&session_id),
                        origin_ref,
                    )
                    .await
                }
            }
        }
        _ => {
            write_http_response(
                &mut stream,
                404,
                "Not Found",
                "application/json",
                br#"{"ok":false,"error":"not found"}"#,
                None,
                origin_ref,
            )
            .await
        }
    }
}

async fn write_http_response(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    content_type: &str,
    body: &[u8],
    session_id: Option<&str>,
    allowed_origin: Option<&str>,
) -> std::io::Result<()> {
    let session_hdr = session_id
        .map(|sid| format!("Mcp-Session-Id: {sid}\r\n"))
        .unwrap_or_default();
    let cors_hdr = allowed_origin
        .map(|orig| {
            format!(
                "Access-Control-Allow-Origin: {orig}\r\n\
                 Vary: Origin\r\n\
                 Access-Control-Allow-Headers: Content-Type, Authorization, MCP-Protocol-Version, Mcp-Session-Id, X-OAuth-Consent-Token\r\n\
                 Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\n"
            )
        })
        .unwrap_or_default();
    let header = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {}\r\n\
         MCP-Protocol-Version: {MCP_PROTOCOL_VERSION}\r\n\
         {session_hdr}\
         {cors_hdr}\
         Connection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes()).await?;
    if !body.is_empty() {
        stream.write_all(body).await?;
    }
    stream.flush().await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::oauth::compute_pkce_s256_challenge;
    use agent_iphone_core::PhoneClient;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    async fn send_raw_http(addr: SocketAddr, req: &str) -> String {
        let mut s = TcpStream::connect(addr).await.unwrap();
        s.write_all(req.as_bytes()).await.unwrap();
        s.flush().await.unwrap();
        let mut buf = Vec::new();
        s.read_to_end(&mut buf).await.unwrap();
        String::from_utf8_lossy(&buf).into_owned()
    }

    fn http_json_body(resp: &str) -> Value {
        let (_, body) = resp.split_once("\r\n\r\n").expect("HTTP separator");
        serde_json::from_str(body).expect("JSON body")
    }

    #[test]
    fn rejects_non_loopback_by_default() {
        let cfg = HttpMcpConfig {
            bind_addr: "0.0.0.0:8765".parse().unwrap(),
            bearer_token: None,
            allow_non_loopback: false,
            enable_oauth: false,
            oauth_consent_token: None,
        };
        assert!(cfg.validate().is_err());

        // allow_non_loopback without a non-empty bearer_token MUST fail validate()
        let no_token_lan = HttpMcpConfig {
            bind_addr: "0.0.0.0:8765".parse().unwrap(),
            bearer_token: None,
            allow_non_loopback: true,
            enable_oauth: false,
            oauth_consent_token: None,
        };
        assert!(no_token_lan.validate().is_err());

        let blank_token_lan = HttpMcpConfig {
            bind_addr: "0.0.0.0:8765".parse().unwrap(),
            bearer_token: Some("   ".into()),
            allow_non_loopback: true,
            enable_oauth: false,
            oauth_consent_token: None,
        };
        assert!(blank_token_lan.validate().is_err());

        let authed_lan = HttpMcpConfig {
            bind_addr: "0.0.0.0:8765".parse().unwrap(),
            bearer_token: Some("lan-secret-token".into()),
            allow_non_loopback: true,
            enable_oauth: false,
            oauth_consent_token: None,
        };
        assert!(authed_lan.validate().is_ok());

        let ok_cfg = HttpMcpConfig::loopback(8765);
        assert!(ok_cfg.validate().is_ok());
        assert!(!ok_cfg.enable_oauth);
        assert!(ok_cfg.oauth_consent_token.is_none());
    }

    #[test]
    fn tool_requires_control_scope_hardening_and_fail_closed() {
        // phone_control_lock checks "operation" (in addition to "action")
        assert!(tool_requires_control_scope(
            "phone_control_lock",
            &serde_json::json!({"operation": "acquire"})
        ));
        assert!(tool_requires_control_scope(
            "phone_control_lock",
            &serde_json::json!({"action": "release"})
        ));
        assert!(!tool_requires_control_scope(
            "phone_control_lock",
            &serde_json::json!({"operation": "status"})
        ));

        // phone_control op=lock checks params.operation and params.action
        assert!(tool_requires_control_scope(
            "phone_control",
            &serde_json::json!({"op": "lock", "params": {"operation": "acquire"}})
        ));
        assert!(!tool_requires_control_scope(
            "phone_control",
            &serde_json::json!({"op": "lock", "params": {"operation": "status"}})
        ));

        // phone_wait_ready and phone_control op=wait_ready require control when auto_acquire: true
        assert!(tool_requires_control_scope(
            "phone_wait_ready",
            &serde_json::json!({"auto_acquire": true})
        ));
        assert!(!tool_requires_control_scope(
            "phone_wait_ready",
            &serde_json::json!({"auto_acquire": false})
        ));
        assert!(!tool_requires_control_scope(
            "phone_wait_ready",
            &serde_json::json!({})
        ));
        assert!(tool_requires_control_scope(
            "phone_control",
            &serde_json::json!({"op": "wait_ready", "params": {"auto_acquire": true}})
        ));
        assert!(!tool_requires_control_scope(
            "phone_control",
            &serde_json::json!({"op": "wait_ready", "params": {"auto_acquire": false}})
        ));

        // Unknown tools fail closed (require mcp:control)
        assert!(tool_requires_control_scope(
            "phone_unknown_future_tool",
            &serde_json::json!({})
        ));

        // Known read-only tools remain mcp:read
        for readonly in [
            "phone_devices",
            "phone_capabilities",
            "phone_status",
            "phone_observe",
            "phone_describe",
            "phone_crashes",
        ] {
            assert!(
                !tool_requires_control_scope(readonly, &serde_json::json!({})),
                "{readonly} should not require mcp:control"
            );
        }
    }

    #[test]
    fn bounded_session_manager_evicts_lru_and_cleans_up() {
        let mgr = BoundedSessionManager::new(2, Duration::from_secs(60));
        let (s1, ev1) = mgr.create_session(Some("c1".into()));
        assert!(ev1.is_empty());
        let (s2, ev2) = mgr.create_session(Some("c2".into()));
        assert!(ev2.is_empty());
        assert_eq!(mgr.len(), 2);

        // Touch s1 so s2 becomes the LRU session.
        let (touched, reused, _) = mgr.touch_or_create(Some(&s1), None);
        assert_eq!(touched, s1);
        assert!(reused);
        assert_eq!(mgr.get(&s1).unwrap().request_count, 2);

        // Creating s3 must evict s2 (LRU), keeping s1 and s3.
        let (s3, ev3) = mgr.create_session(Some("c3".into()));
        assert_eq!(ev3, vec![s2.clone()]);
        assert_eq!(mgr.len(), 2);
        assert_eq!(mgr.evicted_count(), 1);
        assert!(mgr.get(&s2).is_none());
        assert!(mgr.get(&s1).is_some());
        assert!(mgr.get(&s3).is_some());

        // Clean teardown via remove
        assert!(mgr.remove(&s1));
        assert!(!mgr.remove(&s1));
        assert_eq!(mgr.len(), 1);
    }

    #[tokio::test]
    async fn serves_health_and_authenticated_mcp_jsonrpc() {
        let client = Arc::new(PhoneClient::mock(true, false));
        let server = Arc::new(McpServer::new(client, None));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let task = tokio::spawn(serve_http_on_listener(
            server,
            listener,
            Some("secret-token-123".into()),
        ));

        // 1. Health endpoint works without auth
        let health = send_raw_http(addr, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n").await;
        assert!(health.starts_with("HTTP/1.1 200 OK"));
        assert!(health.contains("\"streamable-http\""));

        // 2. Missing bearer token -> 401
        let body = r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#;
        let unauth = send_raw_http(
            addr,
            &format!(
                "POST /mcp HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                body
            ),
        )
        .await;
        assert!(unauth.starts_with("HTTP/1.1 401 Unauthorized"));

        // 3. Valid bearer token -> 200 with JSON-RPC result + Mcp-Session-Id header
        let authed = send_raw_http(
            addr,
            &format!(
                "POST /mcp HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-token-123\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                body
            ),
        )
        .await;
        assert!(authed.starts_with("HTTP/1.1 200 OK"));
        assert!(authed.contains("Mcp-Session-Id: mcp-http-"));
        assert!(authed.contains("\"jsonrpc\":\"2.0\""));
        assert!(authed.contains("\"id\":1"));

        task.abort();
    }

    #[tokio::test]
    async fn oauth_is_disabled_by_default_and_returns_403() {
        let client = Arc::new(PhoneClient::mock(true, false));
        let server = Arc::new(McpServer::new(client, None));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let task = tokio::spawn(serve_http_on_listener(
            server,
            listener,
            Some("static-admin-token".into()),
        ));

        let health = send_raw_http(addr, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n").await;
        assert!(health.starts_with("HTTP/1.1 200 OK"));
        assert_eq!(http_json_body(&health)["oauthEnabled"], false);
        assert!(!health.contains("Access-Control-Allow-Origin: *"));

        for (method, path) in [
            ("GET", "/.well-known/oauth-authorization-server"),
            ("POST", "/register"),
            ("POST", "/oauth/authorize"),
            ("POST", "/oauth/token"),
        ] {
            let resp = send_raw_http(
                addr,
                &format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{{}}"),
            )
            .await;
            assert!(
                resp.starts_with("HTTP/1.1 403 Forbidden"),
                "{method} {path} should return 403 when OAuth is disabled, got: {resp}"
            );
        }

        task.abort();
    }

    #[tokio::test]
    async fn oauth_cannot_bypass_static_bearer_token() {
        let client = Arc::new(PhoneClient::mock(true, false));
        let server = Arc::new(McpServer::new(client, None));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let oauth = Arc::new(OAuthServer::new(OAuthConfig::for_issuer(format!("http://{addr}"))));
        let reg = oauth
            .register_client(DcrRequest {
                client_name: Some("attacker".into()),
                redirect_uris: vec!["http://127.0.0.1:9999/cb".into()],
                ..Default::default()
            })
            .unwrap();
        let oauth_tok = oauth
            .issue_token_for_client(&reg.client_id, Some("mcp:read mcp:control"), None)
            .unwrap();

        let cfg = HttpMcpConfig::loopback(addr.port())
            .with_bearer_token(Some("static-secret".into()))
            .with_oauth("consent-secret");
        let sessions = Arc::new(BoundedSessionManager::default_bounded());
        let task = tokio::spawn(serve_http_on_listener_with_config(
            server,
            listener,
            cfg,
            oauth,
            sessions,
        ));

        let ping = r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#;
        // OAuth token MUST NOT bypass configured --bearer-token
        let bypass = send_raw_http(
            addr,
            &format!(
                "POST /mcp HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                oauth_tok.access_token,
                ping.len(),
                ping
            ),
        )
        .await;
        assert!(
            bypass.starts_with("HTTP/1.1 401 Unauthorized"),
            "OAuth token bypassed --bearer-token: {bypass}"
        );

        // Static bearer token succeeds
        let ok = send_raw_http(
            addr,
            &format!(
                "POST /mcp HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer static-secret\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                ping.len(),
                ping
            ),
        )
        .await;
        assert!(ok.starts_with("HTTP/1.1 200 OK"));

        task.abort();
    }

    #[tokio::test]
    async fn host_and_origin_validation_blocks_dns_rebinding_and_cross_site_posts() {
        let client = Arc::new(PhoneClient::mock(true, false));
        let server = Arc::new(McpServer::new(client, None));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let task = tokio::spawn(serve_http_on_listener(server, listener, None));

        // Non-loopback Host header (DNS rebinding) -> 403
        let bad_host = send_raw_http(
            addr,
            "GET /health HTTP/1.1\r\nHost: evil.example.com:8787\r\n\r\n",
        )
        .await;
        assert!(bad_host.starts_with("HTTP/1.1 403 Forbidden"));
        assert!(!bad_host.contains("Access-Control-Allow-Origin: *"));

        // Cross-site Origin header -> 403
        let ping = r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#;
        let bad_origin = send_raw_http(
            addr,
            &format!(
                "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nOrigin: https://evil.example.com\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                addr.port(),
                ping.len(),
                ping
            ),
        )
        .await;
        assert!(bad_origin.starts_with("HTTP/1.1 403 Forbidden"));

        // Loopback Origin header -> 200, echoes loopback origin (never wildcard *)
        let good_origin = send_raw_http(
            addr,
            &format!(
                "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nOrigin: http://localhost:3000\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                addr.port(),
                ping.len(),
                ping
            ),
        )
        .await;
        assert!(good_origin.starts_with("HTTP/1.1 200 OK"));
        assert!(good_origin.contains("Access-Control-Allow-Origin: http://localhost:3000"));
        assert!(!good_origin.contains("Access-Control-Allow-Origin: *"));

        task.abort();
    }

    #[tokio::test]
    async fn oauth_2_1_dcr_pkce_consent_and_scope_enforcement_flow() {
        let client = Arc::new(PhoneClient::mock(true, false));
        let server = Arc::new(McpServer::new(client, None));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let cfg = HttpMcpConfig::loopback(addr.port()).with_oauth("op-consent-xyz");
        let oauth = Arc::new(OAuthServer::new(OAuthConfig::for_issuer(format!("http://{addr}"))));
        let sessions = Arc::new(BoundedSessionManager::default_bounded());
        let task = tokio::spawn(serve_http_on_listener_with_config(
            server,
            listener,
            cfg,
            oauth,
            sessions,
        ));

        // 1. OAuth metadata discovery
        let meta_resp = send_raw_http(
            addr,
            "GET /.well-known/oauth-authorization-server HTTP/1.1\r\nHost: localhost\r\n\r\n",
        )
        .await;
        assert!(meta_resp.starts_with("HTTP/1.1 200 OK"));
        let meta = http_json_body(&meta_resp);
        assert_eq!(meta["code_challenge_methods_supported"], serde_json::json!(["S256"]));

        // 2. Dynamic Client Registration (RFC 7591 POST /register) with read-only scope
        let dcr_body = r#"{"client_name":"codex","redirect_uris":["http://127.0.0.1:9999/cb"],"scope":"mcp:read"}"#;
        let dcr_resp = send_raw_http(
            addr,
            &format!(
                "POST /register HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                dcr_body.len(),
                dcr_body
            ),
        )
        .await;
        assert!(dcr_resp.starts_with("HTTP/1.1 201 Created"));
        let client_id = http_json_body(&dcr_resp)["client_id"]
            .as_str()
            .unwrap()
            .to_string();

        // 3. PKCE S256 Authorize WITHOUT consent token -> 403 Forbidden
        let verifier = "pkce-verifier-0123456789abcdefghijklmnopqrstuvwxyz";
        let challenge = compute_pkce_s256_challenge(verifier);
        let auth_body = serde_json::json!({
            "client_id": client_id,
            "redirect_uri": "http://127.0.0.1:9999/cb",
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            "state": "st1"
        })
        .to_string();
        let no_consent = send_raw_http(
            addr,
            &format!(
                "POST /oauth/authorize HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                auth_body.len(),
                auth_body
            ),
        )
        .await;
        assert!(no_consent.starts_with("HTTP/1.1 403 Forbidden"));

        // 3b. PKCE S256 Authorize WITH valid X-OAuth-Consent-Token -> 200 OK
        let auth_resp = send_raw_http(
            addr,
            &format!(
                "POST /oauth/authorize HTTP/1.1\r\nHost: localhost\r\nX-OAuth-Consent-Token: op-consent-xyz\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                auth_body.len(),
                auth_body
            ),
        )
        .await;
        assert!(auth_resp.starts_with("HTTP/1.1 200 OK"));
        let code = http_json_body(&auth_resp)["code"]
            .as_str()
            .unwrap()
            .to_string();

        // 4. Token Exchange
        let tok_body = serde_json::json!({
            "grant_type": "authorization_code",
            "client_id": client_id,
            "code": code,
            "redirect_uri": "http://127.0.0.1:9999/cb",
            "code_verifier": verifier
        })
        .to_string();
        let tok_resp = send_raw_http(
            addr,
            &format!(
                "POST /oauth/token HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                tok_body.len(),
                tok_body
            ),
        )
        .await;
        assert!(tok_resp.starts_with("HTTP/1.1 200 OK"));
        let access_token = http_json_body(&tok_resp)["access_token"]
            .as_str()
            .unwrap()
            .to_string();

        // 5. Read-only tool succeeds with mcp:read scope
        let read_call = r#"{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"phone_capabilities","arguments":{}}}"#;
        let mcp_resp = send_raw_http(
            addr,
            &format!(
                "POST /mcp HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {access_token}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                read_call.len(),
                read_call
            ),
        )
        .await;
        assert!(mcp_resp.starts_with("HTTP/1.1 200 OK"));
        let sid = mcp_resp
            .lines()
            .find_map(|l| l.strip_prefix("Mcp-Session-Id: "))
            .unwrap()
            .trim()
            .to_string();

        // 5b. Mutating tool MUST be rejected with 403 Forbidden for mcp:read-only token
        for mutating in [
            r#"{"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"phone_act","arguments":{"action":"home"}}}"#,
            r#"{"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":"phone_dnd","arguments":{"action":"on"}}}"#,
            r#"{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"phone_control","arguments":{"op":"estop","params":{"action":"trigger"}}}}"#,
        ] {
            let denied = send_raw_http(
                addr,
                &format!(
                    "POST /mcp HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {access_token}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                    mutating.len(),
                    mutating
                ),
            )
            .await;
            assert!(
                denied.starts_with("HTTP/1.1 403 Forbidden"),
                "expected 403 insufficient_scope for {mutating}, got: {denied}"
            );
            assert!(denied.contains("insufficient_scope"));
        }

        // 6. Teardown session via authenticated DELETE /mcp
        let del_resp = send_raw_http(
            addr,
            &format!("DELETE /mcp HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {access_token}\r\nMcp-Session-Id: {sid}\r\n\r\n"),
        )
        .await;
        assert!(del_resp.starts_with("HTTP/1.1 200 OK"));
        assert_eq!(http_json_body(&del_resp)["removed"], true);

        task.abort();
    }
}

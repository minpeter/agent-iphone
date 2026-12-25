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
use tokio::sync::Semaphore;
use uuid::Uuid;

use crate::oauth::{
    AuthorizeRequest, DcrRequest, OAuthConfig, OAuthServer, TokenRequest, constant_time_eq,
};
use crate::server::{MCP_PROTOCOL_VERSION, McpServer, tool_requires_control};

/// Maximum accepted HTTP request body size (4 MiB).
const MAX_BODY_BYTES: usize = 4 * 1024 * 1024;
/// Maximum accepted HTTP header block size (32 KiB).
const MAX_HEADER_BYTES: usize = 32 * 1024;
/// Maximum concurrent HTTP connections accepted simultaneously.
const MAX_CONCURRENT_CONNECTIONS: usize = 128;
/// Socket read timeout for HTTP request headers/body (slowloris defense).
const HTTP_READ_TIMEOUT: Duration = Duration::from_secs(15);
/// Socket write timeout for HTTP responses.
const HTTP_WRITE_TIMEOUT: Duration = Duration::from_secs(15);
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
}

#[derive(Debug, PartialEq, Eq)]
enum SessionTouchResult {
    Touched { evicted: Vec<String> },
    NotFound,
    ForbiddenOwner,
}

#[derive(Debug, PartialEq, Eq)]
enum SessionDeleteResult {
    Removed,
    NotFound,
    ForbiddenOwner,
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

        let id = format!("mcp-http-{}", Uuid::new_v4());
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

    /// Touch an existing session verifying client ownership (returning `ForbiddenOwner` on
    /// cross-client mismatch or `NotFound` if absent/expired).
    fn touch_existing(&self, session_id: &str, client_id: Option<&str>) -> SessionTouchResult {
        let sid = session_id.trim();
        if sid.is_empty() {
            return SessionTouchResult::NotFound;
        }
        let mut guard = self.inner.lock().unwrap();
        let now = Instant::now();
        let evicted = self.prune_expired_locked(&mut guard, now);
        let Some(sess) = guard.sessions.get_mut(sid) else {
            return SessionTouchResult::NotFound;
        };
        if sess.client_id.is_some() && sess.client_id.as_deref() != client_id {
            return SessionTouchResult::ForbiddenOwner;
        }
        sess.last_accessed = now;
        sess.request_count = sess.request_count.saturating_add(1);
        guard.lru_order.retain(|id| id != sid);
        guard.lru_order.push_back(sid.to_string());
        SessionTouchResult::Touched { evicted }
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
                let owner_conflict = match (&sess.client_id, &client_id) {
                    (Some(owner), Some(caller)) => owner != caller,
                    _ => false,
                };
                if !owner_conflict {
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

    /// Remove a session only if owned by `client_id` (preventing cross-client session deletion).
    fn remove_for_client(&self, session_id: &str, client_id: Option<&str>) -> SessionDeleteResult {
        let mut guard = self.inner.lock().unwrap();
        self.prune_expired_locked(&mut guard, Instant::now());
        let Some(sess) = guard.sessions.get(session_id) else {
            return SessionDeleteResult::NotFound;
        };
        if sess.client_id.is_some() && sess.client_id.as_deref() != client_id {
            return SessionDeleteResult::ForbiddenOwner;
        }
        guard.lru_order.retain(|id| id != session_id);
        guard.sessions.remove(session_id);
        SessionDeleteResult::Removed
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
/// (OAuth endpoints disabled by default; refuses non-loopback listeners unless configured explicitly).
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
        allow_non_loopback: false,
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
    mut config: HttpMcpConfig,
    oauth: Arc<OAuthServer>,
    sessions: Arc<BoundedSessionManager>,
) -> std::io::Result<()> {
    if let Ok(actual_addr) = listener.local_addr() {
        config.bind_addr = actual_addr;
    }
    config.validate()?;

    struct AbortOnDrop(tokio::task::JoinHandle<()>);
    impl Drop for AbortOnDrop {
        fn drop(&mut self) {
            self.0.abort();
        }
    }

    let _watchdog = AbortOnDrop(server.spawn_idle_watchdog());
    server.enable_resource_push();
    let security = Arc::new(HttpSecurityPolicy::from_config(&config));
    let conn_semaphore = Arc::new(Semaphore::new(MAX_CONCURRENT_CONNECTIONS));

    loop {
        let (stream, _peer) = listener.accept().await?;
        let permit = match Arc::clone(&conn_semaphore).acquire_owned().await {
            Ok(p) => p,
            Err(_) => break,
        };
        let srv = Arc::clone(&server);
        let sec = Arc::clone(&security);
        let oa = Arc::clone(&oauth);
        let sess = Arc::clone(&sessions);
        tokio::spawn(async move {
            let _permit = permit;
            if let Err(err) = handle_connection(stream, srv, sec, oa, sess).await {
                tracing::debug!(error = %err, "HTTP MCP connection closed");
            }
        });
    }
    Ok(())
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
                let scopes = info.scope.split_whitespace().map(str::to_string).collect();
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
/// requires the `mcp:control` OAuth scope. Delegates to the canonical fail-closed classifier.
fn tool_requires_control_scope(tool_name: &str, args: &Value) -> bool {
    tool_requires_control(tool_name, args)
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

enum BoundedLine {
    Eof,
    Line(String),
    TooLong,
}

async fn read_bounded_line(
    reader: &mut BufReader<TcpStream>,
    max_bytes: usize,
) -> std::io::Result<BoundedLine> {
    let mut line = String::new();
    let limit = (max_bytes as u64).saturating_add(1);
    let read = tokio::time::timeout(HTTP_READ_TIMEOUT, reader.take(limit).read_line(&mut line))
        .await
        .map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::TimedOut, "HTTP header read timeout")
        })??;
    if read == 0 {
        return Ok(BoundedLine::Eof);
    }
    if read > max_bytes || (!line.ends_with('\n') && read >= max_bytes) {
        return Ok(BoundedLine::TooLong);
    }
    Ok(BoundedLine::Line(line))
}

enum BodyReadError {
    Io(std::io::Error),
    TooLarge,
    Malformed(&'static str),
}

async fn read_chunked_body(
    reader: &mut BufReader<TcpStream>,
    max_body_bytes: usize,
) -> Result<Vec<u8>, BodyReadError> {
    let mut out = Vec::new();
    loop {
        let size_line = match read_bounded_line(reader, 1024).await {
            Ok(BoundedLine::Line(l)) => l,
            Ok(BoundedLine::Eof) => {
                return Err(BodyReadError::Malformed("unexpected EOF in chunked body"));
            }
            Ok(BoundedLine::TooLong) => {
                return Err(BodyReadError::Malformed("chunk size line too long"));
            }
            Err(e) => return Err(BodyReadError::Io(e)),
        };
        let size_hex = size_line.split(';').next().unwrap_or("").trim();
        if size_hex.is_empty() {
            return Err(BodyReadError::Malformed("missing chunk size"));
        }
        let chunk_len = usize::from_str_radix(size_hex, 16)
            .map_err(|_| BodyReadError::Malformed("invalid hex chunk size"))?;
        if chunk_len == 0 {
            let mut trailer_bytes = 0usize;
            loop {
                match read_bounded_line(reader, 4096).await {
                    Ok(BoundedLine::Eof) => break,
                    Ok(BoundedLine::Line(l)) if l == "\r\n" || l == "\n" => break,
                    Ok(BoundedLine::Line(l)) => {
                        trailer_bytes = trailer_bytes.saturating_add(l.len());
                        if trailer_bytes > MAX_HEADER_BYTES {
                            return Err(BodyReadError::Malformed("chunked trailers too large"));
                        }
                    }
                    Ok(BoundedLine::TooLong) => {
                        return Err(BodyReadError::Malformed("chunked trailer line too long"));
                    }
                    Err(e) => return Err(BodyReadError::Io(e)),
                }
            }
            break;
        }
        if out.len().saturating_add(chunk_len) > max_body_bytes {
            return Err(BodyReadError::TooLarge);
        }
        let start = out.len();
        out.resize(start + chunk_len, 0);
        tokio::time::timeout(HTTP_READ_TIMEOUT, reader.read_exact(&mut out[start..]))
            .await
            .map_err(|_| {
                BodyReadError::Io(std::io::Error::new(
                    std::io::ErrorKind::TimedOut,
                    "HTTP chunked body read timeout",
                ))
            })?
            .map_err(BodyReadError::Io)?;
        let mut crlf = [0u8; 2];
        tokio::time::timeout(HTTP_READ_TIMEOUT, reader.read_exact(&mut crlf))
            .await
            .map_err(|_| {
                BodyReadError::Io(std::io::Error::new(
                    std::io::ErrorKind::TimedOut,
                    "HTTP chunk terminator timeout",
                ))
            })?
            .map_err(BodyReadError::Io)?;
        if &crlf != b"\r\n" {
            return Err(BodyReadError::Malformed("missing CRLF after chunk data"));
        }
    }
    Ok(out)
}

fn percent_decode_form(input: &str) -> Result<String, String> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' => {
                if i + 2 >= bytes.len() {
                    return Err("incomplete percent-encoding".to_string());
                }
                let hex = std::str::from_utf8(&bytes[i + 1..i + 3])
                    .map_err(|_| "invalid UTF-8 in percent-encoding".to_string())?;
                let val = u8::from_str_radix(hex, 16)
                    .map_err(|_| format!("invalid hex escape %{hex}"))?;
                out.push(val);
                i += 3;
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8(out).map_err(|_| "decoded form field is not valid UTF-8".to_string())
}

fn parse_token_request(body: &[u8], content_type: Option<&str>) -> Result<TokenRequest, String> {
    let media_type = content_type
        .unwrap_or("")
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    if media_type == "application/x-www-form-urlencoded" {
        let raw = std::str::from_utf8(body)
            .map_err(|_| "form-urlencoded body is not valid UTF-8".to_string())?;
        let mut fields: HashMap<String, String> = HashMap::new();
        for pair in raw.split('&').filter(|p| !p.is_empty()) {
            let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
            let key = percent_decode_form(k)?;
            let val = percent_decode_form(v)?;
            fields.insert(key, val);
        }
        let grant_type = fields
            .remove("grant_type")
            .unwrap_or_else(|| "authorization_code".to_string());
        let client_id = fields
            .remove("client_id")
            .ok_or_else(|| "missing required field 'client_id'".to_string())?;
        let code = fields
            .remove("code")
            .ok_or_else(|| "missing required field 'code'".to_string())?;
        let redirect_uri = fields
            .remove("redirect_uri")
            .ok_or_else(|| "missing required field 'redirect_uri'".to_string())?;
        let code_verifier = fields
            .remove("code_verifier")
            .ok_or_else(|| "missing required field 'code_verifier'".to_string())?;
        Ok(TokenRequest {
            grant_type,
            client_id,
            code,
            redirect_uri,
            code_verifier,
        })
    } else {
        serde_json::from_slice::<TokenRequest>(body).map_err(|e| format!("Invalid JSON body: {e}"))
    }
}

fn oauth_status_reason(status: u16) -> &'static str {
    match status {
        401 => "Unauthorized",
        403 => "Forbidden",
        429 => "Too Many Requests",
        _ => "Bad Request",
    }
}

async fn handle_connection(
    stream: TcpStream,
    server: Arc<McpServer>,
    security: Arc<HttpSecurityPolicy>,
    oauth: Arc<OAuthServer>,
    sessions: Arc<BoundedSessionManager>,
) -> std::io::Result<()> {
    let mut reader = BufReader::new(stream);
    let request_line = match read_bounded_line(&mut reader, MAX_HEADER_BYTES).await? {
        BoundedLine::Eof => return Ok(()),
        BoundedLine::TooLong => {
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
        BoundedLine::Line(line) => line,
    };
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

    let mut content_length: Option<usize> = None;
    let mut transfer_encoding: Option<String> = None;
    let mut content_type: Option<String> = None;
    let mut accept_header: Option<String> = None;
    let mut last_event_id_header: Option<String> = None;
    let mut auth_header: Option<String> = None;
    let mut session_header: Option<String> = None;
    let mut host_header: Option<String> = None;
    let mut origin_header: Option<String> = None;
    let mut consent_header: Option<String> = None;
    let mut header_bytes: usize = request_line.len();

    loop {
        let remaining = MAX_HEADER_BYTES.saturating_sub(header_bytes).max(2);
        let line = match read_bounded_line(&mut reader, remaining).await? {
            BoundedLine::Eof => break,
            BoundedLine::TooLong => {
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
            BoundedLine::Line(line) => line,
        };
        if line == "\r\n" || line == "\n" {
            break;
        }
        header_bytes = header_bytes.saturating_add(line.len());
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
                let parsed_len = match val.parse::<usize>() {
                    Ok(n) => n,
                    Err(_) => {
                        write_http_response(
                            reader.get_mut(),
                            400,
                            "Bad Request",
                            "application/json",
                            br#"{"ok":false,"error":"malformed_content_length"}"#,
                            None,
                            None,
                        )
                        .await?;
                        return Ok(());
                    }
                };
                if let Some(prev) = content_length
                    && prev != parsed_len
                {
                    write_http_response(
                        reader.get_mut(),
                        400,
                        "Bad Request",
                        "application/json",
                        br#"{"ok":false,"error":"conflicting_content_length"}"#,
                        None,
                        None,
                    )
                    .await?;
                    return Ok(());
                }
                content_length = Some(parsed_len);
            } else if key.eq_ignore_ascii_case("transfer-encoding") {
                if transfer_encoding.is_some() {
                    write_http_response(
                        reader.get_mut(),
                        400,
                        "Bad Request",
                        "application/json",
                        br#"{"ok":false,"error":"duplicate_transfer_encoding"}"#,
                        None,
                        None,
                    )
                    .await?;
                    return Ok(());
                }
                transfer_encoding = Some(val.to_string());
            } else if key.eq_ignore_ascii_case("content-type") {
                content_type = Some(val.to_string());
            } else if key.eq_ignore_ascii_case("accept") {
                accept_header = Some(match accept_header {
                    Some(prev) => format!("{prev}, {val}"),
                    None => val.to_string(),
                });
            } else if key.eq_ignore_ascii_case("last-event-id") {
                last_event_id_header = Some(val.to_string());
            } else if key.eq_ignore_ascii_case("authorization") {
                if auth_header.is_some() {
                    write_http_response(
                        reader.get_mut(),
                        400,
                        "Bad Request",
                        "application/json",
                        br#"{"ok":false,"error":"duplicate_header","header":"Authorization"}"#,
                        None,
                        None,
                    )
                    .await?;
                    return Ok(());
                }
                auth_header = Some(val.to_string());
            } else if key.eq_ignore_ascii_case("mcp-session-id") {
                session_header = Some(val.to_string());
            } else if key.eq_ignore_ascii_case("host") {
                if host_header.is_some() {
                    write_http_response(
                        reader.get_mut(),
                        400,
                        "Bad Request",
                        "application/json",
                        br#"{"ok":false,"error":"duplicate_header","header":"Host"}"#,
                        None,
                        None,
                    )
                    .await?;
                    return Ok(());
                }
                host_header = Some(val.to_string());
            } else if key.eq_ignore_ascii_case("origin") {
                if origin_header.is_some() {
                    write_http_response(
                        reader.get_mut(),
                        400,
                        "Bad Request",
                        "application/json",
                        br#"{"ok":false,"error":"duplicate_header","header":"Origin"}"#,
                        None,
                        None,
                    )
                    .await?;
                    return Ok(());
                }
                origin_header = Some(val.to_string());
            } else if key.eq_ignore_ascii_case("x-oauth-consent-token") {
                if consent_header.is_some() {
                    write_http_response(
                        reader.get_mut(),
                        400,
                        "Bad Request",
                        "application/json",
                        br#"{"ok":false,"error":"duplicate_header","header":"X-OAuth-Consent-Token"}"#,
                        None,
                        None,
                    )
                    .await?;
                    return Ok(());
                }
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

    // RFC 9112 §6.3: reject requests carrying both Transfer-Encoding and Content-Length.
    if transfer_encoding.is_some() && content_length.is_some() {
        write_http_response(
            reader.get_mut(),
            400,
            "Bad Request",
            "application/json",
            br#"{"ok":false,"error":"conflicting_framing","message":"Both Transfer-Encoding and Content-Length are present"}"#,
            None,
            validated_origin.as_deref(),
        )
        .await?;
        return Ok(());
    }

    let body = if let Some(ref te) = transfer_encoding {
        if te.eq_ignore_ascii_case("chunked") {
            match read_chunked_body(&mut reader, MAX_BODY_BYTES).await {
                Ok(b) => b,
                Err(BodyReadError::TooLarge) => {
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
                Err(BodyReadError::Malformed(msg)) => {
                    let err_body = serde_json::to_vec(&serde_json::json!({
                        "ok": false,
                        "error": "malformed_chunked_body",
                        "message": msg,
                    }))
                    .unwrap_or_default();
                    write_http_response(
                        reader.get_mut(),
                        400,
                        "Bad Request",
                        "application/json",
                        &err_body,
                        None,
                        validated_origin.as_deref(),
                    )
                    .await?;
                    return Ok(());
                }
                Err(BodyReadError::Io(e)) => return Err(e),
            }
        } else {
            write_http_response(
                reader.get_mut(),
                501,
                "Not Implemented",
                "application/json",
                br#"{"ok":false,"error":"unsupported_transfer_encoding"}"#,
                None,
                validated_origin.as_deref(),
            )
            .await?;
            return Ok(());
        }
    } else {
        let len = content_length.unwrap_or(0);
        if len > MAX_BODY_BYTES {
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
        let mut buf = vec![0u8; len];
        if len > 0 {
            tokio::time::timeout(HTTP_READ_TIMEOUT, reader.read_exact(&mut buf))
                .await
                .map_err(|_| {
                    std::io::Error::new(std::io::ErrorKind::TimedOut, "HTTP body read timeout")
                })??;
        }
        buf
    };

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
                    write_http_response(
                        &mut stream,
                        err.http_status,
                        oauth_status_reason(err.http_status),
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
                    write_http_response(
                        &mut stream,
                        err.http_status,
                        oauth_status_reason(err.http_status),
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
            let req: TokenRequest = match parse_token_request(&body, content_type.as_deref()) {
                Ok(r) => r,
                Err(err) => {
                    let err_body = serde_json::to_vec(&serde_json::json!({
                        "error": "invalid_request",
                        "error_description": err,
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
                    write_http_response(
                        &mut stream,
                        err.http_status,
                        oauth_status_reason(err.http_status),
                        "application/json",
                        &bytes,
                        None,
                        origin_ref,
                    )
                    .await
                }
            }
        }
        (
            "OPTIONS",
            "/mcp" | "/mirror" | "/mirror/frame" | "/register" | "/oauth/authorize"
            | "/oauth/token",
        ) => {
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
        ("GET", "/mirror" | "/mirror/frame") => {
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
            let surface_hint = query_param_value(raw_target, "surface_hint");
            let snapshot = server
                .capture_live_mirror_snapshot(surface_hint.as_deref())
                .await;
            let payload = if path == "/mirror/frame" {
                serde_json::json!({
                    "ok": true,
                    "resource_uri": crate::workflows::LIVE_MIRROR_RESOURCE_URI,
                    "privacy_curtain_active": snapshot.curtain.active,
                    "curtain_reason": snapshot.curtain.reason,
                    "curtain_source": snapshot.curtain.source,
                    "mime_type": snapshot.mime_type,
                    "frame_base64": snapshot.frame_base64,
                    "lease": snapshot.lease,
                })
            } else {
                serde_json::json!({
                    "ok": true,
                    "resource_uri": crate::workflows::LIVE_MIRROR_RESOURCE_URI,
                    "privacy_curtain_active": snapshot.curtain.active,
                    "curtain_reason": snapshot.curtain.reason,
                    "curtain_source": snapshot.curtain.source,
                    "mime_type": snapshot.mime_type,
                    "has_frame": snapshot.frame_base64.is_some(),
                    "lease": snapshot.lease,
                })
            };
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
        ("GET", "/mcp") => {
            let wants_sse = accept_header
                .as_deref()
                .is_some_and(|a| a.to_ascii_lowercase().contains("text/event-stream"));
            if !wants_sse {
                return write_http_response_with_extra_headers(
                    &mut stream,
                    405,
                    "Method Not Allowed",
                    "application/json",
                    br#"{"ok":false,"error":"method_not_allowed","message":"GET /mcp requires Accept: text/event-stream for SSE; otherwise use POST /mcp or DELETE /mcp"}"#,
                    None,
                    origin_ref,
                    "Allow: POST, DELETE, OPTIONS\r\n",
                )
                .await;
            }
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
            let session_id = match session_header.as_deref() {
                Some(sid) => match sessions.touch_existing(sid, auth.client_id.as_deref()) {
                    SessionTouchResult::Touched { evicted } => {
                        for ev_sid in &evicted {
                            server.release_http_session_lock(ev_sid).await;
                        }
                        sid.to_string()
                    }
                    SessionTouchResult::ForbiddenOwner => {
                        return write_http_response(
                            &mut stream,
                            403,
                            "Forbidden",
                            "application/json",
                            br#"{"ok":false,"error":"forbidden_session","message":"Session belongs to another client"}"#,
                            None,
                            origin_ref,
                        )
                        .await;
                    }
                    SessionTouchResult::NotFound => {
                        return write_http_response(
                            &mut stream,
                            404,
                            "Not Found",
                            "application/json",
                            br#"{"ok":false,"error":"session_not_found","message":"Unknown or expired Mcp-Session-Id"}"#,
                            None,
                            origin_ref,
                        )
                        .await;
                    }
                },
                None => {
                    let (new_id, evicted) = sessions.create_session(auth.client_id.clone());
                    for ev_sid in &evicted {
                        server.release_http_session_lock(ev_sid).await;
                    }
                    new_id
                }
            };
            let last_event_id = last_event_id_header
                .as_deref()
                .and_then(|s| s.trim().parse::<u64>().ok());
            let heartbeat_ms = query_param_value(raw_target, "heartbeat_ms")
                .and_then(|s| s.parse::<u64>().ok())
                .map(|ms| ms.clamp(25, 60_000))
                .unwrap_or(15_000);
            stream_mcp_sse(
                &mut stream,
                &server,
                &session_id,
                origin_ref,
                last_event_id,
                Duration::from_millis(heartbeat_ms),
            )
            .await
        }
        ("DELETE", "/mcp") => {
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
            let removed = match session_header.as_deref() {
                Some(sid) => match sessions.remove_for_client(sid, auth.client_id.as_deref()) {
                    SessionDeleteResult::Removed => true,
                    SessionDeleteResult::NotFound => false,
                    SessionDeleteResult::ForbiddenOwner => {
                        return write_http_response(
                            &mut stream,
                            403,
                            "Forbidden",
                            "application/json",
                            br#"{"ok":false,"error":"forbidden_session","message":"Session belongs to another client"}"#,
                            None,
                            origin_ref,
                        )
                        .await;
                    }
                },
                None => false,
            };
            let payload = serde_json::json!({
                "ok": true,
                "removed": removed,
                "activeSessions": sessions.len(),
            });
            if removed
                && let Some(sid) = session_header
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
            {
                server.release_http_session_lock(sid).await;
            }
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

            // Validate UTF-8, JSON-RPC structure, and OAuth scopes BEFORE touching/creating
            // sessions so malformed or unauthorized requests can never evict legitimate LRU sessions.
            let body_str = match std::str::from_utf8(&body) {
                Ok(s) => s.trim(),
                Err(_) => {
                    return write_http_response(
                        &mut stream,
                        400,
                        "Bad Request",
                        "application/json",
                        br#"{"jsonrpc":"2.0","id":null,"error":{"code":-32700,"message":"invalid UTF-8 body"}}"#,
                        None,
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
                        None,
                        origin_ref,
                    )
                    .await;
                }
            };

            match &parsed {
                Value::Array(items) if items.is_empty() => {
                    return write_http_response(
                        &mut stream,
                        400,
                        "Bad Request",
                        "application/json",
                        br#"{"jsonrpc":"2.0","id":null,"error":{"code":-32600,"message":"Invalid Request: empty batch"}}"#,
                        None,
                        origin_ref,
                    )
                    .await;
                }
                Value::Array(items) => {
                    let scope_errors: Vec<Option<(Value, String)>> = items
                        .iter()
                        .map(|item| {
                            check_jsonrpc_scopes(item, auth.granted_scopes.as_deref()).err()
                        })
                        .collect();
                    if scope_errors.iter().all(Option::is_some) {
                        let errs: Vec<Value> = scope_errors
                            .into_iter()
                            .flatten()
                            .map(|(req_id, msg)| {
                                serde_json::json!({
                                    "jsonrpc": "2.0",
                                    "id": req_id,
                                    "error": { "code": -32003, "message": msg }
                                })
                            })
                            .collect();
                        let err_body = serde_json::to_vec(&errs).unwrap_or_default();
                        return write_http_response(
                            &mut stream,
                            403,
                            "Forbidden",
                            "application/json",
                            &err_body,
                            None,
                            origin_ref,
                        )
                        .await;
                    }
                }
                Value::Object(_) => {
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
                            None,
                            origin_ref,
                        )
                        .await;
                    }
                }
                _ => {
                    return write_http_response(
                        &mut stream,
                        400,
                        "Bad Request",
                        "application/json",
                        br#"{"jsonrpc":"2.0","id":null,"error":{"code":-32600,"message":"Invalid Request: JSON-RPC request must be an object or non-empty batch array"}}"#,
                        None,
                        origin_ref,
                    )
                    .await;
                }
            }

            let is_initialize = match &parsed {
                Value::Object(map) => {
                    map.get("method").and_then(Value::as_str) == Some("initialize")
                }
                Value::Array(items) => items
                    .iter()
                    .any(|it| it.get("method").and_then(Value::as_str) == Some("initialize")),
                _ => false,
            };

            let session_id = match session_header
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                Some(sid) => match sessions.touch_existing(sid, auth.client_id.as_deref()) {
                    SessionTouchResult::Touched { evicted } => {
                        if !evicted.is_empty() {
                            tracing::debug!(evicted = ?evicted, "Evicted idle/LRU HTTP MCP sessions");
                            for ev_sid in &evicted {
                                server.release_http_session_lock(ev_sid).await;
                            }
                        }
                        sid.to_string()
                    }
                    SessionTouchResult::ForbiddenOwner => {
                        return write_http_response(
                            &mut stream,
                            403,
                            "Forbidden",
                            "application/json",
                            br#"{"ok":false,"error":"forbidden_session","message":"Session belongs to another client"}"#,
                            None,
                            origin_ref,
                        )
                        .await;
                    }
                    SessionTouchResult::NotFound => {
                        if is_initialize {
                            let (new_id, evicted) = sessions.create_session(auth.client_id.clone());
                            if !evicted.is_empty() {
                                tracing::debug!(evicted = ?evicted, "Evicted idle/LRU HTTP MCP sessions");
                                for ev_sid in &evicted {
                                    server.release_http_session_lock(ev_sid).await;
                                }
                            }
                            new_id
                        } else {
                            return write_http_response(
                                &mut stream,
                                404,
                                "Not Found",
                                "application/json",
                                br#"{"ok":false,"error":"session_not_found","message":"Unknown or expired Mcp-Session-Id"}"#,
                                None,
                                origin_ref,
                            )
                            .await;
                        }
                    }
                },
                None => {
                    let (new_id, evicted) = sessions.create_session(auth.client_id.clone());
                    if !evicted.is_empty() {
                        tracing::debug!(evicted = ?evicted, "Evicted idle/LRU HTTP MCP sessions");
                        for ev_sid in &evicted {
                            server.release_http_session_lock(ev_sid).await;
                        }
                    }
                    new_id
                }
            };

            if let Value::Array(items) = parsed {
                let mut responses = Vec::new();
                for item in items {
                    if let Err((req_id, msg)) =
                        check_jsonrpc_scopes(&item, auth.granted_scopes.as_deref())
                    {
                        responses.push(serde_json::json!({
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "error": { "code": -32003, "message": msg }
                        }));
                        continue;
                    }
                    let line = serde_json::to_string(&item).unwrap_or_default();
                    if let Some(resp) = server
                        .handle_json_line_for_session(&line, Some(&session_id))
                        .await
                    {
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

            match server
                .handle_json_line_for_session(body_str, Some(&session_id))
                .await
            {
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
    write_http_response_with_extra_headers(
        stream,
        status,
        reason,
        content_type,
        body,
        session_id,
        allowed_origin,
        "",
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn write_http_response_with_extra_headers(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    content_type: &str,
    body: &[u8],
    session_id: Option<&str>,
    allowed_origin: Option<&str>,
    extra_headers: &str,
) -> std::io::Result<()> {
    let session_hdr = session_id
        .map(|sid| format!("Mcp-Session-Id: {sid}\r\n"))
        .unwrap_or_default();
    let cors_hdr = allowed_origin
        .map(|orig| {
            format!(
                "Access-Control-Allow-Origin: {orig}\r\n\
                 Vary: Origin\r\n\
                 Access-Control-Allow-Headers: Content-Type, Accept, Last-Event-ID, Authorization, MCP-Protocol-Version, Mcp-Session-Id, X-OAuth-Consent-Token\r\n\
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
         {extra_headers}\
         {cors_hdr}\
         Connection: close\r\n\r\n",
        body.len()
    );
    tokio::time::timeout(HTTP_WRITE_TIMEOUT, async {
        stream.write_all(header.as_bytes()).await?;
        if !body.is_empty() {
            stream.write_all(body).await?;
        }
        stream.flush().await
    })
    .await
    .map_err(|_| std::io::Error::new(std::io::ErrorKind::TimedOut, "HTTP response write timeout"))?
}

fn query_param_value(raw_target: &str, name: &str) -> Option<String> {
    let (_, query) = raw_target.split_once('?')?;
    for pair in query.split('&') {
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        if k == name {
            return Some(percent_decode_query_component(v));
        }
    }
    None
}

fn percent_decode_query_component(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
            continue;
        }
        if bytes[i] == b'+' {
            out.push(b' ');
        } else {
            out.push(bytes[i]);
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn format_sse_frame(ev: &crate::server::SseEventEnvelope) -> String {
    let data = serde_json::to_string(&ev.data).unwrap_or_else(|_| "{}".into());
    format!("id: {}\nevent: {}\ndata: {}\n\n", ev.id, ev.event, data)
}

async fn stream_mcp_sse(
    stream: &mut TcpStream,
    server: &McpServer,
    session_id: &str,
    allowed_origin: Option<&str>,
    last_event_id: Option<u64>,
    heartbeat: Duration,
) -> std::io::Result<()> {
    // Subscribe BEFORE replaying history so no live event is missed across the boundary.
    let mut rx = server.subscribe_sse_events();
    let replay = last_event_id
        .map(|id| server.replay_sse_events_since(id))
        .unwrap_or_default();

    let cors_hdr = allowed_origin
        .map(|orig| {
            format!(
                "Access-Control-Allow-Origin: {orig}\r\n\
                 Vary: Origin\r\n\
                 Access-Control-Allow-Headers: Content-Type, Accept, Last-Event-ID, Authorization, MCP-Protocol-Version, Mcp-Session-Id, X-OAuth-Consent-Token\r\n\
                 Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\n"
            )
        })
        .unwrap_or_default();

    let header = format!(
        "HTTP/1.1 200 OK\r\n\
         Content-Type: text/event-stream\r\n\
         Cache-Control: no-cache\r\n\
         Connection: keep-alive\r\n\
         X-Accel-Buffering: no\r\n\
         MCP-Protocol-Version: {MCP_PROTOCOL_VERSION}\r\n\
         Mcp-Session-Id: {session_id}\r\n\
         {cors_hdr}\r\n\
         : stream-open\n\n"
    );

    tokio::time::timeout(HTTP_WRITE_TIMEOUT, async {
        stream.write_all(header.as_bytes()).await?;
        stream.flush().await
    })
    .await
    .map_err(|_| std::io::Error::new(std::io::ErrorKind::TimedOut, "SSE header write timeout"))??;

    let mut last_sent_id = last_event_id.unwrap_or(0);
    for ev in replay {
        let frame = format_sse_frame(&ev);
        stream.write_all(frame.as_bytes()).await?;
        last_sent_id = last_sent_id.max(ev.id);
    }
    stream.flush().await?;

    let mut ticker = tokio::time::interval(heartbeat);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    // Consume the immediate initial tick so the first keep-alive fires after `heartbeat`.
    ticker.tick().await;

    loop {
        tokio::select! {
            recv = rx.recv() => {
                match recv {
                    Ok(ev) => {
                        if ev.id <= last_sent_id {
                            continue;
                        }
                        let frame = format_sse_frame(&ev);
                        if stream.write_all(frame.as_bytes()).await.is_err()
                            || stream.flush().await.is_err()
                        {
                            break;
                        }
                        last_sent_id = ev.id;
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                }
            }
            _ = ticker.tick() => {
                if stream.write_all(b": keep-alive\n\n").await.is_err()
                    || stream.flush().await.is_err()
                {
                    break;
                }
            }
        }
    }
    Ok(())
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
                &format!(
                    "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{{}}"
                ),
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

        let oauth = Arc::new(OAuthServer::new(OAuthConfig::for_issuer(format!(
            "http://{addr}"
        ))));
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
            server, listener, cfg, oauth, sessions,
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
        let oauth = Arc::new(OAuthServer::new(OAuthConfig::for_issuer(format!(
            "http://{addr}"
        ))));
        let sessions = Arc::new(BoundedSessionManager::default_bounded());
        let task = tokio::spawn(serve_http_on_listener_with_config(
            server, listener, cfg, oauth, sessions,
        ));

        // 1. OAuth metadata discovery
        let meta_resp = send_raw_http(
            addr,
            "GET /.well-known/oauth-authorization-server HTTP/1.1\r\nHost: localhost\r\n\r\n",
        )
        .await;
        assert!(meta_resp.starts_with("HTTP/1.1 200 OK"));
        let meta = http_json_body(&meta_resp);
        assert_eq!(
            meta["code_challenge_methods_supported"],
            serde_json::json!(["S256"])
        );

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

    #[tokio::test]
    async fn audit04_oauth_scope_escalation_blocked_and_canvas_read_allowed() {
        // Direct classifier checks
        assert!(tool_requires_control_scope(
            "phone_doctor",
            &serde_json::json!({"install_ddi": true})
        ));
        assert!(tool_requires_control_scope(
            "phone_doctor",
            &serde_json::json!({"reset_stream": true})
        ));
        assert!(!tool_requires_control_scope(
            "phone_doctor",
            &serde_json::json!({})
        ));
        assert!(tool_requires_control_scope(
            "phone_diagnose",
            &serde_json::json!({"mitm_action": "start"})
        ));
        assert!(tool_requires_control_scope(
            "phone_diagnose",
            &serde_json::json!({"mitm_clear": true})
        ));
        assert!(!tool_requires_control_scope(
            "phone_diagnose",
            &serde_json::json!({"mitm_action": "status"})
        ));
        assert!(tool_requires_control_scope(
            "phone_describe",
            &serde_json::json!({"op": "doctor", "params": {"install_ddi": true}})
        ));
        assert!(tool_requires_control_scope(
            "phone_describe",
            &serde_json::json!({"op": "diagnose", "params": {"mitm_action": "start"}})
        ));
        assert!(!tool_requires_control_scope(
            "phone_describe",
            &serde_json::json!({"op": "doctor", "params": {}})
        ));
        assert!(tool_requires_control_scope(
            "phone_canvas",
            &serde_json::json!({"op": "act"})
        ));
        assert!(!tool_requires_control_scope(
            "phone_canvas",
            &serde_json::json!({"op": "observe"})
        ));
        assert!(!tool_requires_control_scope(
            "phone_canvas",
            &serde_json::json!({"op": "status"})
        ));
        assert!(!tool_requires_control_scope(
            "phone_control",
            &serde_json::json!({"op": "mitm", "params": {"action": "status"}})
        ));
        assert!(tool_requires_control_scope(
            "phone_control",
            &serde_json::json!({"op": "mitm", "params": {"action": "start"}})
        ));

        // Full HTTP OAuth integration test with mcp:read-only token
        let tmp = tempfile::tempdir().unwrap();
        let client =
            Arc::new(PhoneClient::mock(true, false).with_runtime_dir(tmp.path().to_path_buf()));
        let server = Arc::new(McpServer::new(client, None));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let cfg = HttpMcpConfig::loopback(addr.port()).with_oauth("consent-04");
        let oauth = Arc::new(OAuthServer::new(OAuthConfig::for_issuer(format!(
            "http://{addr}"
        ))));
        let reg = oauth
            .register_client(DcrRequest {
                client_name: Some("reader".into()),
                redirect_uris: vec!["http://127.0.0.1:9999/cb".into()],
                scope: Some("mcp:read".into()),
                ..Default::default()
            })
            .unwrap();
        let tok = oauth
            .issue_token_for_client(&reg.client_id, Some("mcp:read"), None)
            .unwrap();
        let sessions = Arc::new(BoundedSessionManager::default_bounded());
        let task = tokio::spawn(serve_http_on_listener_with_config(
            server, listener, cfg, oauth, sessions,
        ));

        for escalated in [
            r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"phone_doctor","arguments":{"install_ddi":true}}}"#,
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"phone_diagnose","arguments":{"mitm_action":"start"}}}"#,
            r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"phone_describe","arguments":{"op":"doctor","params":{"install_ddi":true}}}}"#,
            r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"phone_canvas","arguments":{"op":"act"}}}"#,
        ] {
            let resp = send_raw_http(
                addr,
                &format!(
                    "POST /mcp HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                    tok.access_token,
                    escalated.len(),
                    escalated
                ),
            )
            .await;
            assert!(
                resp.starts_with("HTTP/1.1 403 Forbidden") && resp.contains("insufficient_scope"),
                "expected 403 insufficient_scope for {escalated}, got: {resp}"
            );
        }

        // Read-only phone_canvas(op="status") succeeds with mcp:read
        let canvas_status = r#"{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"phone_canvas","arguments":{"op":"status"}}}"#;
        let ok = send_raw_http(
            addr,
            &format!(
                "POST /mcp HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                tok.access_token,
                canvas_status.len(),
                canvas_status
            ),
        )
        .await;
        assert!(
            ok.starts_with("HTTP/1.1 200 OK"),
            "canvas status failed: {ok}"
        );

        task.abort();
    }

    #[tokio::test]
    async fn audit07_listener_validation_content_length_chunked_and_431() {
        let client = Arc::new(PhoneClient::mock(true, false));
        let server = Arc::new(McpServer::new(client, None));

        // 1. Non-loopback config without bearer_token fails serve_http_on_listener_with_config
        let listener_lan = TcpListener::bind("0.0.0.0:0").await.unwrap();
        let oauth_lan = Arc::new(OAuthServer::new(OAuthConfig::default()));
        let sessions_lan = Arc::new(BoundedSessionManager::default_bounded());
        let lan_err = serve_http_on_listener_with_state(
            Arc::clone(&server),
            listener_lan,
            None,
            oauth_lan,
            sessions_lan,
        )
        .await
        .unwrap_err();
        assert_eq!(lan_err.kind(), std::io::ErrorKind::PermissionDenied);

        // Start valid loopback server for framing tests
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let task = tokio::spawn(serve_http_on_listener(server, listener, None));

        // 2. Malformed Content-Length -> 400
        let bad_cl = send_raw_http(
            addr,
            "POST /mcp HTTP/1.1\r\nHost: localhost\r\nContent-Length: xyz\r\n\r\n",
        )
        .await;
        assert!(
            bad_cl.starts_with("HTTP/1.1 400 Bad Request"),
            "got: {bad_cl}"
        );

        // 3. Duplicate conflicting Content-Length -> 400
        let dup_cl = send_raw_http(
            addr,
            "POST /mcp HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\nContent-Length: 4\r\n\r\n{}",
        )
        .await;
        assert!(
            dup_cl.starts_with("HTTP/1.1 400 Bad Request"),
            "got: {dup_cl}"
        );

        // 4. Transfer-Encoding: chunked is decoded cleanly
        let ping = r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#;
        let chunked_req = format!(
            "POST /mcp HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n{}\r\n0\r\n\r\n",
            ping.len(),
            ping
        );
        let chunked_resp = send_raw_http(addr, &chunked_req).await;
        assert!(
            chunked_resp.starts_with("HTTP/1.1 200 OK") && chunked_resp.contains("\"id\":1"),
            "chunked failed: {chunked_resp}"
        );

        // 5. Unsupported Transfer-Encoding -> 501
        let bad_te = send_raw_http(
            addr,
            "POST /mcp HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: gzip\r\n\r\n",
        )
        .await;
        assert!(
            bad_te.starts_with("HTTP/1.1 501 Not Implemented"),
            "got: {bad_te}"
        );

        // 6. Single >32 KiB header line without newline -> 431
        let giant_val = "A".repeat(MAX_HEADER_BYTES + 1024);
        let huge_hdr_req =
            format!("GET /health HTTP/1.1\r\nHost: localhost\r\nX-Giant: {giant_val}");
        let mut s = TcpStream::connect(addr).await.unwrap();
        let _ = s.write_all(huge_hdr_req.as_bytes()).await;
        let _ = s.flush().await;
        let mut resp_buf = Vec::new();
        let _ = s.read_to_end(&mut resp_buf).await;
        let huge_resp = String::from_utf8_lossy(&resp_buf);
        assert!(
            huge_resp.starts_with("HTTP/1.1 431 Request Header Fields Too Large"),
            "expected 431 for oversized single header line, got: {huge_resp}"
        );

        task.abort();
    }

    #[tokio::test]
    async fn audit08_sessions_uuidv4_cross_client_isolation_404_and_invalid_no_eviction() {
        let client = Arc::new(PhoneClient::mock(true, false));
        let server = Arc::new(McpServer::new(client, None));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let cfg = HttpMcpConfig::loopback(addr.port()).with_oauth("consent-08");
        let oauth = Arc::new(OAuthServer::new(OAuthConfig::for_issuer(format!(
            "http://{addr}"
        ))));
        let reg_a = oauth
            .register_client(DcrRequest {
                client_name: Some("client-a".into()),
                redirect_uris: vec!["http://127.0.0.1:9001/cb".into()],
                scope: Some("mcp:read".into()),
                ..Default::default()
            })
            .unwrap();
        let reg_b = oauth
            .register_client(DcrRequest {
                client_name: Some("client-b".into()),
                redirect_uris: vec!["http://127.0.0.1:9002/cb".into()],
                scope: Some("mcp:read".into()),
                ..Default::default()
            })
            .unwrap();
        let tok_a = oauth
            .issue_token_for_client(&reg_a.client_id, Some("mcp:read"), None)
            .unwrap();
        let tok_b = oauth
            .issue_token_for_client(&reg_b.client_id, Some("mcp:read"), None)
            .unwrap();

        let sessions = Arc::new(BoundedSessionManager::new(2, Duration::from_secs(60)));
        let task = tokio::spawn(serve_http_on_listener_with_config(
            server,
            listener,
            cfg,
            oauth,
            Arc::clone(&sessions),
        ));

        // 1. Invalid JSON does NOT create a session or evict anything
        let invalid = send_raw_http(
            addr,
            &format!(
                "POST /mcp HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: 7\r\n\r\nnotjson",
                tok_a.access_token
            ),
        )
        .await;
        assert!(invalid.starts_with("HTTP/1.1 400 Bad Request"));
        assert_eq!(sessions.len(), 0);
        assert_eq!(sessions.evicted_count(), 0);

        // 2. Client A creates a session with UUIDv4 ID
        let ping = r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#;
        let resp_a = send_raw_http(
            addr,
            &format!(
                "POST /mcp HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                tok_a.access_token,
                ping.len(),
                ping
            ),
        )
        .await;
        assert!(resp_a.starts_with("HTTP/1.1 200 OK"));
        let sid_a = resp_a
            .lines()
            .find_map(|l| l.strip_prefix("Mcp-Session-Id: "))
            .unwrap()
            .trim()
            .to_string();
        let uuid_part = sid_a.strip_prefix("mcp-http-").expect("mcp-http- prefix");
        let parsed_uuid = Uuid::parse_str(uuid_part).expect("session ID must embed valid UUIDv4");
        assert_eq!(parsed_uuid.get_version_num(), 4);

        // 3. Client B cannot touch Client A's session (403)
        let hijack = send_raw_http(
            addr,
            &format!(
                "POST /mcp HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {}\r\nMcp-Session-Id: {sid_a}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                tok_b.access_token,
                ping.len(),
                ping
            ),
        )
        .await;
        assert!(
            hijack.starts_with("HTTP/1.1 403 Forbidden"),
            "got: {hijack}"
        );

        // 4. Client B cannot DELETE Client A's session (403)
        let cross_del = send_raw_http(
            addr,
            &format!(
                "DELETE /mcp HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {}\r\nMcp-Session-Id: {sid_a}\r\n\r\n",
                tok_b.access_token
            ),
        )
        .await;
        assert!(
            cross_del.starts_with("HTTP/1.1 403 Forbidden"),
            "got: {cross_del}"
        );
        assert!(
            sessions.get(&sid_a).is_some(),
            "Client A session must survive"
        );

        // 5. Unknown/expired Mcp-Session-Id on non-initialize returns 404 Not Found
        let unknown_sid = send_raw_http(
            addr,
            &format!(
                "POST /mcp HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {}\r\nMcp-Session-Id: mcp-http-nonexistent\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                tok_a.access_token,
                ping.len(),
                ping
            ),
        )
        .await;
        assert!(
            unknown_sid.starts_with("HTTP/1.1 404 Not Found"),
            "expected 404 for unknown session, got: {unknown_sid}"
        );

        task.abort();
    }

    #[tokio::test]
    async fn audit09_10_12_form_token_duplicate_headers_get_405_and_empty_batch() {
        let client = Arc::new(PhoneClient::mock(true, false));
        let server = Arc::new(McpServer::new(client, None));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let cfg = HttpMcpConfig::loopback(addr.port()).with_oauth("consent-10");
        let oauth = Arc::new(OAuthServer::new(OAuthConfig::for_issuer(format!(
            "http://{addr}"
        ))));
        let sessions = Arc::new(BoundedSessionManager::default_bounded());
        let task = tokio::spawn(serve_http_on_listener_with_config(
            server,
            listener,
            cfg,
            Arc::clone(&oauth),
            sessions,
        ));

        // 1. Duplicate Host or Origin -> 400 Bad Request
        let dup_host = send_raw_http(
            addr,
            "GET /health HTTP/1.1\r\nHost: evil.example.com\r\nHost: localhost\r\n\r\n",
        )
        .await;
        assert!(
            dup_host.starts_with("HTTP/1.1 400 Bad Request"),
            "got: {dup_host}"
        );

        let dup_origin = send_raw_http(
            addr,
            "GET /health HTTP/1.1\r\nHost: localhost\r\nOrigin: https://evil.com\r\nOrigin: http://localhost:3000\r\n\r\n",
        )
        .await;
        assert!(
            dup_origin.starts_with("HTTP/1.1 400 Bad Request"),
            "got: {dup_origin}"
        );

        // 2. GET /mcp -> 405 Method Not Allowed with Allow header
        let get_mcp = send_raw_http(addr, "GET /mcp HTTP/1.1\r\nHost: localhost\r\n\r\n").await;
        assert!(
            get_mcp.starts_with("HTTP/1.1 405 Method Not Allowed"),
            "got: {get_mcp}"
        );
        assert!(get_mcp.contains("Allow: POST, DELETE, OPTIONS"));

        // 3. POST /oauth/token with application/x-www-form-urlencoded succeeds
        let reg = oauth
            .register_client(DcrRequest {
                client_name: Some("form-client".into()),
                redirect_uris: vec!["http://127.0.0.1:9999/cb".into()],
                scope: Some("mcp:read".into()),
                ..Default::default()
            })
            .unwrap();
        let verifier = "form-pkce-verifier-0123456789abcdefghijklmnopqrstuvwxyz";
        let challenge = compute_pkce_s256_challenge(verifier);
        let code = oauth
            .issue_authorization_code(&AuthorizeRequest {
                client_id: reg.client_id.clone(),
                redirect_uri: "http://127.0.0.1:9999/cb".into(),
                code_challenge: challenge,
                code_challenge_method: "S256".into(),
                scope: Some("mcp:read".into()),
                state: None,
            })
            .unwrap();
        let form_body = format!(
            "grant_type=authorization_code&client_id={}&code={}&redirect_uri=http%3A%2F%2F127.0.0.1%3A9999%2Fcb&code_verifier={}",
            reg.client_id, code, verifier
        );
        let form_resp = send_raw_http(
            addr,
            &format!(
                "POST /oauth/token HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/x-www-form-urlencoded\r\nContent-Length: {}\r\n\r\n{}",
                form_body.len(),
                form_body
            ),
        )
        .await;
        assert!(
            form_resp.starts_with("HTTP/1.1 200 OK"),
            "form token failed: {form_resp}"
        );
        let token = http_json_body(&form_resp)["access_token"]
            .as_str()
            .unwrap()
            .to_string();

        // 4. Empty JSON-RPC batch `[]` -> 400 with -32600 (NOT 202 Accepted)
        let empty_batch = send_raw_http(
            addr,
            &format!(
                "POST /mcp HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {token}\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n[]"
            ),
        )
        .await;
        assert!(
            empty_batch.starts_with("HTTP/1.1 400 Bad Request"),
            "got: {empty_batch}"
        );
        assert_eq!(http_json_body(&empty_batch)["error"]["code"], -32600);

        // 5. initialize negotiates protocolVersion 2025-03-26 and sets tools.listChanged=false on HTTP
        let init_body = r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26"}}"#;
        let init_resp = send_raw_http(
            addr,
            &format!(
                "POST /mcp HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {token}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                init_body.len(),
                init_body
            ),
        )
        .await;
        assert!(init_resp.starts_with("HTTP/1.1 200 OK"), "got: {init_resp}");
        let init_json = http_json_body(&init_resp);
        assert_eq!(init_json["result"]["protocolVersion"], "2025-03-26");
        assert_eq!(
            init_json["result"]["capabilities"]["tools"]["listChanged"],
            false
        );

        task.abort();
    }

    #[tokio::test]
    async fn http_mcp_sessions_isolate_control_lock_and_release_on_delete() {
        let tmp = tempfile::tempdir().unwrap();
        let client = Arc::new(
            PhoneClient::mock(true, false)
                .with_runtime_dir(tmp.path().to_path_buf())
                .with_lock_policy(agent_iphone_core::LockPolicy::Auto),
        );
        let server = Arc::new(
            McpServer::new(client, None).with_lock_policy(agent_iphone_core::LockPolicy::Auto),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let task = tokio::spawn(async move {
            let _ = serve_http_on_listener(server, listener, None).await;
        });

        let init_body = r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26"}}"#;
        let init_a = send_raw_http(
            addr,
            &format!(
                "POST /mcp HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                init_body.len(),
                init_body
            ),
        )
        .await;
        assert!(init_a.starts_with("HTTP/1.1 200 OK"), "init A: {init_a}");
        let sid_a = init_a
            .lines()
            .find_map(|l| {
                l.strip_prefix("Mcp-Session-Id: ")
                    .or_else(|| l.strip_prefix("mcp-session-id: "))
            })
            .expect("Session A header")
            .trim()
            .to_string();

        let init_b = send_raw_http(
            addr,
            &format!(
                "POST /mcp HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                init_body.len(),
                init_body
            ),
        )
        .await;
        assert!(init_b.starts_with("HTTP/1.1 200 OK"), "init B: {init_b}");
        let sid_b = init_b
            .lines()
            .find_map(|l| {
                l.strip_prefix("Mcp-Session-Id: ")
                    .or_else(|| l.strip_prefix("mcp-session-id: "))
            })
            .expect("Session B header")
            .trim()
            .to_string();
        assert_ne!(sid_a, sid_b);

        // Session A runs phone_observe without explicit session_key -> auto-acquires under sid_a.
        let obs_body = r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"phone_observe","arguments":{"include_image":false}}}"#;
        let obs_a = send_raw_http(
            addr,
            &format!(
                "POST /mcp HTTP/1.1\r\nHost: localhost\r\nMcp-Session-Id: {sid_a}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                obs_body.len(),
                obs_body
            ),
        )
        .await;
        assert!(obs_a.starts_with("HTTP/1.1 200 OK"), "obs A: {obs_a}");
        let obs_a_json = http_json_body(&obs_a);
        assert_eq!(
            obs_a_json["result"]["isError"],
            Value::Bool(false),
            "obs A body: {obs_a_json}"
        );

        // Session B attempts phone_observe -> MUST be rejected with CONTROL_LOCKED (distinct HTTP session).
        let obs_b = send_raw_http(
            addr,
            &format!(
                "POST /mcp HTTP/1.1\r\nHost: localhost\r\nMcp-Session-Id: {sid_b}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                obs_body.len(),
                obs_body
            ),
        )
        .await;
        assert!(obs_b.starts_with("HTTP/1.1 200 OK"), "obs B: {obs_b}");
        let obs_b_json = http_json_body(&obs_b);
        assert_eq!(
            obs_b_json["result"]["isError"],
            Value::Bool(true),
            "obs B must be locked: {obs_b_json}"
        );
        let obs_b_text = obs_b_json["result"]["content"][0]["text"]
            .as_str()
            .unwrap_or("");
        assert!(
            obs_b_text.contains("CONTROL_LOCKED"),
            "expected CONTROL_LOCKED, got: {obs_b_text}"
        );

        // DELETE /mcp for Session A releases Session A's lock cleanly.
        let del_a = send_raw_http(
            addr,
            &format!("DELETE /mcp HTTP/1.1\r\nHost: localhost\r\nMcp-Session-Id: {sid_a}\r\n\r\n"),
        )
        .await;
        assert!(del_a.starts_with("HTTP/1.1 200 OK"), "DELETE A: {del_a}");

        // Session B can now observe cleanly!
        let obs_b2 = send_raw_http(
            addr,
            &format!(
                "POST /mcp HTTP/1.1\r\nHost: localhost\r\nMcp-Session-Id: {sid_b}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                obs_body.len(),
                obs_body
            ),
        )
        .await;
        assert!(obs_b2.starts_with("HTTP/1.1 200 OK"), "obs B2: {obs_b2}");
        let obs_b2_json = http_json_body(&obs_b2);
        assert_eq!(
            obs_b2_json["result"]["isError"],
            Value::Bool(false),
            "obs B2 body: {obs_b2_json}"
        );

        task.abort();
    }

    #[tokio::test]
    async fn wave3_http_sse_stream_last_event_id_replay_heartbeat_and_subscribe() {
        let tmp = tempfile::tempdir().unwrap();
        let client =
            Arc::new(PhoneClient::mock(false, false).with_runtime_dir(tmp.path().to_path_buf()));
        let server = Arc::new(McpServer::new(client, None));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv_clone = Arc::clone(&server);
        let task = tokio::spawn(serve_http_on_listener(srv_clone, listener, None));

        // 1. POST /mcp initialize + resources/subscribe succeeds over Streamable HTTP
        let init_body = r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25"}}"#;
        let init_resp = send_raw_http(
            addr,
            &format!(
                "POST /mcp HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                init_body.len(),
                init_body
            ),
        )
        .await;
        assert!(init_resp.starts_with("HTTP/1.1 200 OK"), "{init_resp}");
        let sid = init_resp
            .lines()
            .find_map(|l| l.trim_end().strip_prefix("Mcp-Session-Id: "))
            .expect("session id")
            .to_string();
        let init_json = http_json_body(&init_resp);
        assert_eq!(
            init_json["result"]["capabilities"]["resources"]["subscribe"],
            true
        );

        let sub_body = r#"{"jsonrpc":"2.0","id":2,"method":"resources/subscribe","params":{"uri":"ui://agent-iphone/live-mirror"}}"#;
        let sub_resp = send_raw_http(
            addr,
            &format!(
                "POST /mcp HTTP/1.1\r\nHost: localhost\r\nMcp-Session-Id: {sid}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                sub_body.len(),
                sub_body
            ),
        )
        .await;
        assert!(sub_resp.starts_with("HTTP/1.1 200 OK"), "{sub_resp}");
        let sub_json = http_json_body(&sub_resp);
        assert!(
            sub_json.get("error").is_none(),
            "subscribe failed: {sub_json}"
        );

        // Publish two SSE events so we can test Last-Event-ID replay
        let ev1 = server.publish_sse_event(
            "message",
            Some(crate::workflows::LIVE_MIRROR_RESOURCE_URI.to_string()),
            serde_json::json!({"jsonrpc":"2.0","method":"notifications/resources/updated","params":{"seq":1}}),
        );
        let ev2 = server.publish_sse_event(
            "message",
            Some(crate::workflows::LIVE_MIRROR_RESOURCE_URI.to_string()),
            serde_json::json!({"jsonrpc":"2.0","method":"notifications/resources/updated","params":{"seq":2}}),
        );

        // 2. Open GET /mcp with Accept: text/event-stream & Last-Event-ID = ev1.id
        let mut sse_stream = TcpStream::connect(addr).await.unwrap();
        let req = format!(
            "GET /mcp?heartbeat_ms=50 HTTP/1.1\r\nHost: localhost\r\nAccept: text/event-stream\r\nMcp-Session-Id: {sid}\r\nLast-Event-ID: {}\r\n\r\n",
            ev1.id
        );
        sse_stream.write_all(req.as_bytes()).await.unwrap();
        sse_stream.flush().await.unwrap();

        let mut acc = String::new();
        let mut buf = [0u8; 2048];
        let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
        while tokio::time::Instant::now() < deadline {
            match tokio::time::timeout(Duration::from_millis(300), sse_stream.read(&mut buf)).await
            {
                Ok(Ok(0)) => break,
                Ok(Ok(n)) => {
                    acc.push_str(&String::from_utf8_lossy(&buf[..n]));
                    if acc.contains(&format!("id: {}", ev2.id)) && acc.contains(": keep-alive") {
                        break;
                    }
                }
                _ => break,
            }
        }
        assert!(acc.starts_with("HTTP/1.1 200 OK"), "SSE headers: {acc}");
        assert!(
            acc.to_ascii_lowercase()
                .contains("content-type: text/event-stream"),
            "missing SSE content-type: {acc}"
        );
        assert!(
            acc.contains(&format!("id: {}", ev2.id)),
            "expected replayed event {} in: {acc}",
            ev2.id
        );
        assert!(
            !acc.contains(&format!("id: {}\n", ev1.id)),
            "must not replay already-seen event {}: {acc}",
            ev1.id
        );
        assert!(acc.contains(": keep-alive"), "expected heartbeat in: {acc}");

        // 3. resources/unsubscribe works cleanly
        let unsub_body = r#"{"jsonrpc":"2.0","id":3,"method":"resources/unsubscribe","params":{"uri":"ui://agent-iphone/live-mirror"}}"#;
        let unsub_resp = send_raw_http(
            addr,
            &format!(
                "POST /mcp HTTP/1.1\r\nHost: localhost\r\nMcp-Session-Id: {sid}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                unsub_body.len(),
                unsub_body
            ),
        )
        .await;
        assert!(unsub_resp.starts_with("HTTP/1.1 200 OK"));
        assert!(http_json_body(&unsub_resp).get("error").is_none());

        drop(sse_stream);
        task.abort();
    }

    #[tokio::test]
    async fn wave3_http_mirror_enforces_fail_closed_privacy_curtain() {
        let tmp = tempfile::tempdir().unwrap();
        let client =
            Arc::new(PhoneClient::mock(true, false).with_runtime_dir(tmp.path().to_path_buf()));
        let server = Arc::new(McpServer::new(Arc::clone(&client), None));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let task = tokio::spawn(serve_http_on_listener(
            Arc::clone(&server),
            listener,
            Some("test-mirror-token".into()),
        ));

        // Unauthenticated GET /mirror -> 401
        let unauth = send_raw_http(addr, "GET /mirror HTTP/1.1\r\nHost: localhost\r\n\r\n").await;
        assert!(unauth.starts_with("HTTP/1.1 401 Unauthorized"), "{unauth}");

        // Clear state
        let clear = send_raw_http(
            addr,
            "GET /mirror HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer test-mirror-token\r\n\r\n",
        )
        .await;
        assert!(clear.starts_with("HTTP/1.1 200 OK"), "{clear}");
        assert_eq!(http_json_body(&clear)["privacy_curtain_active"], false);

        // Sensitive surface hint -> fail-closed Privacy Curtain with synthetic curtain PNG
        let sensitive = send_raw_http(
            addr,
            "GET /mirror/frame?surface_hint=Enter+verification+code HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer test-mirror-token\r\n\r\n",
        )
        .await;
        assert!(sensitive.starts_with("HTTP/1.1 200 OK"), "{sensitive}");
        let sens_json = http_json_body(&sensitive);
        assert_eq!(sens_json["privacy_curtain_active"], true);
        assert_eq!(sens_json["mime_type"], "image/png");
        assert!(
            sens_json["frame_base64"]
                .as_str()
                .is_some_and(|s| !s.is_empty())
        );

        // Pause -> fail-closed Privacy Curtain
        client.policy().set_paused(true, Some("human auth".into()));
        let paused = send_raw_http(
            addr,
            "GET /mirror/frame HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer test-mirror-token\r\n\r\n",
        )
        .await;
        assert!(paused.starts_with("HTTP/1.1 200 OK"), "{paused}");
        let paused_json = http_json_body(&paused);
        assert_eq!(paused_json["privacy_curtain_active"], true);
        assert_eq!(paused_json["curtain_source"], "paused_by_human");

        task.abort();
    }
}

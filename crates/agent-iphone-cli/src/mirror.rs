//! Web Live Mirror (`agent-iphone serve-mirror`) with:
//! - `WS /stream` (`PFWS` v1 16-byte framing)
//! - Per-launch random operator auth token (`X-Mirror-Token` / `Authorization: Bearer <token>`)
//! - Loopback `Host`/`Origin` + `Sec-Fetch-Site` + `Content-Type: application/json` CSRF hardening
//! - One-Click Human Take Over (`POST /api/pause` & `POST /api/resume`) wired to core
//!   [`agent_iphone_core::TakeoverObservationGuard`] and `resume_local_operator()`
//! - [`PrivacyCurtainGate`] (`POST /api/curtain`)
//! - Client byte-ack WebCodecs backpressure tracker (`POST /api/video/ack` & [`VideoBackpressure`])
//! - Mid-run operator steering (`POST /api/say` & `GET /api/say/drain`) wired to core
//!   [`agent_iphone_core::SteeringQueue`]
//! - Human approval card overlay (`GET /api/approvals`, `POST /api/approvals`, `POST /api/approvals/decide`)
//!   wired directly to core [`agent_iphone_core::ApprovalBroker`]
//!
//! Uses pure `tokio::net::TcpListener` + RFC 6455 WebSocket handshake with zero heavy web framework
//! dependencies.

use std::net::{IpAddr, SocketAddr};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use agent_iphone_core::{ApprovalDecisionKind, HardwareButton, PasskeyAssertion, PhoneClient};
use anyhow::Result;
use base64::{Engine as _, engine::general_purpose::STANDARD as B64};
use serde_json::Value;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};

/// `PFWS` v1 binary header magic bytes.
pub const PFWS_MAGIC: [u8; 4] = *b"PFWS";
/// `PFWS` protocol version 1.
pub const PFWS_VERSION: u8 = 1;
/// `PFWS` header byte length.
pub const PFWS_HEADER_LEN: usize = 16;

/// `PFWS` frame types.
pub const PFWS_TYPE_IMAGE: u8 = 1;
pub const PFWS_TYPE_CURTAIN: u8 = 2;
#[allow(dead_code)]
pub const PFWS_TYPE_STATUS: u8 = 3;
/// Live HEVC Annex-B access unit (VPS/SPS/PPS guaranteed on IDR keyframes).
pub const PFWS_TYPE_HEVC: u8 = 4;

/// `PFWS` header flag bits.
pub const PFWS_FLAG_PAUSED: u16 = 0x0001;
pub const PFWS_FLAG_CURTAIN: u16 = 0x0002;
pub const PFWS_FLAG_KEYFRAME: u16 = 0x0004;

/// Default WebCodecs in-flight byte high-water mark before dropping P-frames (2 MiB).
pub const DEFAULT_VIDEO_HIGH_WATER_BYTES: u64 = 2 * 1024 * 1024;

/// Decoded `PFWS` v1 16-byte header.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PfwsHeader {
    pub version: u8,
    pub frame_type: u8,
    pub flags: u16,
    pub seq: u32,
    pub payload_len: u32,
}

/// Encode a `PFWS` v1 binary frame (16-byte header + payload).
pub fn encode_pfws_frame(frame_type: u8, flags: u16, seq: u32, payload: &[u8]) -> Vec<u8> {
    let payload_len = u32::try_from(payload.len()).unwrap_or(u32::MAX);
    let mut out = Vec::with_capacity(PFWS_HEADER_LEN + payload.len());
    out.extend_from_slice(&PFWS_MAGIC);
    out.push(PFWS_VERSION);
    out.push(frame_type);
    out.extend_from_slice(&flags.to_be_bytes());
    out.extend_from_slice(&seq.to_be_bytes());
    out.extend_from_slice(&payload_len.to_be_bytes());
    out.extend_from_slice(payload);
    out
}

/// Decode a `PFWS` v1 binary frame into its header and payload slice.
#[allow(dead_code)]
pub fn decode_pfws_frame(bytes: &[u8]) -> Result<(PfwsHeader, &[u8])> {
    if bytes.len() < PFWS_HEADER_LEN {
        anyhow::bail!("PFWS frame shorter than 16-byte header");
    }
    if bytes[0..4] != PFWS_MAGIC {
        anyhow::bail!("Invalid PFWS magic bytes");
    }
    let version = bytes[4];
    if version != PFWS_VERSION {
        anyhow::bail!("Unsupported PFWS version {version}");
    }
    let frame_type = bytes[5];
    let flags = u16::from_be_bytes([bytes[6], bytes[7]]);
    let seq = u32::from_be_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    let payload_len = u32::from_be_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
    let payload = &bytes[PFWS_HEADER_LEN..];
    if payload.len() != payload_len as usize {
        anyhow::bail!(
            "PFWS payload length mismatch: header={payload_len}, actual={}",
            payload.len()
        );
    }
    Ok((
        PfwsHeader {
            version,
            frame_type,
            flags,
            seq,
            payload_len,
        },
        payload,
    ))
}

/// Client byte-ack WebCodecs backpressure tracker.
///
/// Tracks total bytes sent vs. client-acknowledged bytes (`bytes_acked`), derives `in_flight`,
/// and signals `should_drop_pframe()` whenever in-flight bytes exceed `high_water_bytes`.
#[derive(Debug)]
pub struct VideoBackpressure {
    bytes_sent: AtomicU64,
    bytes_acked: AtomicU64,
    high_water_bytes: u64,
    dropped_pframes: AtomicU64,
}

impl Default for VideoBackpressure {
    fn default() -> Self {
        Self::new(DEFAULT_VIDEO_HIGH_WATER_BYTES)
    }
}

impl VideoBackpressure {
    pub fn new(high_water_bytes: u64) -> Self {
        Self {
            bytes_sent: AtomicU64::new(0),
            bytes_acked: AtomicU64::new(0),
            high_water_bytes: high_water_bytes.max(1),
            dropped_pframes: AtomicU64::new(0),
        }
    }

    pub fn record_sent(&self, bytes: u64) {
        self.bytes_sent.fetch_add(bytes, Ordering::AcqRel);
    }

    /// Acknowledge an incremental number of bytes decoded/rendered by the viewer client.
    pub fn ack_delta(&self, bytes: u64) -> u64 {
        let sent = self.bytes_sent.load(Ordering::Acquire);
        let prev = self.bytes_acked.fetch_add(bytes, Ordering::AcqRel);
        let updated = prev.saturating_add(bytes);
        if updated > sent {
            self.bytes_acked.store(sent, Ordering::Release);
            sent
        } else {
            updated
        }
    }

    /// Acknowledge a monotonic cumulative `bytes_acked` counter from the viewer client.
    pub fn ack_total(&self, total_bytes_acked: u64) -> u64 {
        let sent = self.bytes_sent.load(Ordering::Acquire);
        let clamped = total_bytes_acked.min(sent);
        let prev = self.bytes_acked.fetch_max(clamped, Ordering::AcqRel);
        prev.max(clamped)
    }

    pub fn bytes_sent(&self) -> u64 {
        self.bytes_sent.load(Ordering::Acquire)
    }

    pub fn bytes_acked(&self) -> u64 {
        self.bytes_acked.load(Ordering::Acquire)
    }

    pub fn in_flight(&self) -> u64 {
        self.bytes_sent().saturating_sub(self.bytes_acked())
    }

    pub fn should_drop_pframe(&self) -> bool {
        self.in_flight() > self.high_water_bytes
    }

    pub fn record_dropped_pframe(&self) {
        self.dropped_pframes.fetch_add(1, Ordering::Relaxed);
    }

    pub fn dropped_pframes(&self) -> u64 {
        self.dropped_pframes.load(Ordering::Relaxed)
    }

    pub fn snapshot(&self) -> Value {
        serde_json::json!({
            "bytes_sent": self.bytes_sent(),
            "bytes_acked": self.bytes_acked(),
            "in_flight": self.in_flight(),
            "high_water_bytes": self.high_water_bytes,
            "should_drop_pframe": self.should_drop_pframe(),
            "dropped_pframes": self.dropped_pframes(),
        })
    }
}

/// Thread-safe Privacy Curtain gate that suppresses live pixel frames whenever
/// enabled manually by the operator or triggered for a sensitive app.
#[derive(Debug, Default)]
pub struct PrivacyCurtainGate {
    enabled: AtomicBool,
}

impl PrivacyCurtainGate {
    pub fn new(initial: bool) -> Self {
        Self {
            enabled: AtomicBool::new(initial),
        }
    }

    pub fn is_active(&self) -> bool {
        self.enabled.load(Ordering::Acquire)
    }

    pub fn set(&self, active: bool) {
        self.enabled.store(active, Ordering::Release);
    }

    pub fn toggle(&self) -> bool {
        let prev = self.enabled.fetch_xor(true, Ordering::AcqRel);
        !prev
    }

    /// Filter an outgoing JPEG frame: if the curtain is active, returns a `PFWS_TYPE_CURTAIN`
    /// metadata frame with zero screen pixels; otherwise returns a `PFWS_TYPE_IMAGE` frame.
    pub fn gate_frame(&self, paused: bool, seq: u32, raw_image_bytes: &[u8]) -> Vec<u8> {
        let mut flags = PFWS_FLAG_KEYFRAME;
        if paused {
            flags |= PFWS_FLAG_PAUSED;
        }
        if self.is_active() {
            flags = (flags & !PFWS_FLAG_KEYFRAME) | PFWS_FLAG_CURTAIN;
            let notice =
                br#"{"curtain":true,"message":"Privacy Curtain Active -- Screen Redacted"}"#;
            encode_pfws_frame(PFWS_TYPE_CURTAIN, flags, seq, notice)
        } else {
            encode_pfws_frame(PFWS_TYPE_IMAGE, flags, seq, raw_image_bytes)
        }
    }

    /// Filter an outgoing live HEVC Annex-B frame (`PFWS_TYPE_HEVC` with true IDR keyframe bit).
    pub fn gate_hevc_frame(
        &self,
        paused: bool,
        is_keyframe: bool,
        seq: u32,
        annex_b: &[u8],
    ) -> Vec<u8> {
        let mut flags = 0u16;
        if paused {
            flags |= PFWS_FLAG_PAUSED;
        }
        if self.is_active() {
            flags |= PFWS_FLAG_CURTAIN;
            let notice =
                br#"{"curtain":true,"message":"Privacy Curtain Active -- Screen Redacted"}"#;
            encode_pfws_frame(PFWS_TYPE_CURTAIN, flags, seq, notice)
        } else {
            if is_keyframe {
                flags |= PFWS_FLAG_KEYFRAME;
            }
            encode_pfws_frame(PFWS_TYPE_HEVC, flags, seq, annex_b)
        }
    }
}

/// Generate a 256-bit cryptographically random hex token for authenticating mirror requests.
pub fn generate_mirror_token() -> String {
    format!(
        "{}{}",
        uuid::Uuid::new_v4().simple(),
        uuid::Uuid::new_v4().simple()
    )
}

/// HttpOnly SameSite=Strict session cookie name set when authenticating HTML views via `?token=`.
const MIRROR_SESSION_COOKIE: &str = "agent_iphone_mirror_token";

/// HttpOnly SameSite=Strict card-scoped approval session cookie set by `POST /api/approve/exchange`.
const SCOPED_APPROVE_SESSION_COOKIE: &str = "agent_iphone_approve_session";

/// TTL for short-lived card-scoped approval sessions established from one-time push grants.
const SCOPED_APPROVE_SESSION_TTL: Duration = Duration::from_secs(300);

/// Shared state for the live mirror server.
///
/// Approvals, mid-run steering, and takeover observation invalidation are unified directly
/// on `client.approval_broker()`, `client.steering()`, and `client.takeover_guard()`.
pub struct MirrorState {
    pub client: Arc<PhoneClient>,
    pub curtain: PrivacyCurtainGate,
    pub backpressure: Arc<VideoBackpressure>,
    viewer_backpressure:
        std::sync::Mutex<std::collections::HashMap<String, Arc<VideoBackpressure>>>,
    scoped_approve_sessions: std::sync::Mutex<std::collections::HashMap<String, (String, Instant)>>,
    pub paused: AtomicBool,
    pub seq: AtomicU32,
    pub active_clients: AtomicUsize,
    pub frame_interval: Duration,
    pub allow_remote_approval: bool,
    pub session_dir: Option<PathBuf>,
    token: String,
}

impl MirrorState {
    #[allow(dead_code)]
    pub fn new(client: Arc<PhoneClient>, fps: u8) -> Self {
        Self::with_studio_options(client, fps, None, false, None)
    }

    #[allow(dead_code)]
    pub fn with_token(client: Arc<PhoneClient>, fps: u8, token: Option<String>) -> Self {
        Self::with_studio_options(client, fps, token, false, None)
    }

    #[allow(dead_code)]
    pub fn with_options(
        client: Arc<PhoneClient>,
        fps: u8,
        token: Option<String>,
        allow_remote_approval: bool,
    ) -> Self {
        Self::with_studio_options(client, fps, token, allow_remote_approval, None)
    }

    pub fn with_studio_options(
        client: Arc<PhoneClient>,
        fps: u8,
        token: Option<String>,
        allow_remote_approval: bool,
        session_dir: Option<PathBuf>,
    ) -> Self {
        let clamped_fps = fps.clamp(1, 30);
        let effective_token = token
            .map(|t| t.trim().to_string())
            .filter(|t| !t.is_empty())
            .unwrap_or_else(generate_mirror_token);
        Self {
            client,
            curtain: PrivacyCurtainGate::new(false),
            backpressure: Arc::new(VideoBackpressure::default()),
            viewer_backpressure: std::sync::Mutex::new(std::collections::HashMap::new()),
            scoped_approve_sessions: std::sync::Mutex::new(std::collections::HashMap::new()),
            paused: AtomicBool::new(false),
            seq: AtomicU32::new(0),
            active_clients: AtomicUsize::new(0),
            frame_interval: Duration::from_millis(1000 / u64::from(clamped_fps)),
            allow_remote_approval,
            session_dir,
            token: effective_token,
        }
    }

    /// Operator authentication token required on all mirror API & WebSocket requests.
    pub fn token(&self) -> &str {
        &self.token
    }

    /// Whether non-loopback remote passkey-gated approval is enabled.
    #[allow(dead_code)]
    pub fn allow_remote_approval(&self) -> bool {
        self.allow_remote_approval
    }

    /// Issue a short-lived, single-card approval session cookie token bound strictly to `card_id`.
    fn issue_scoped_approve_session(&self, card_id: String) -> String {
        let now = Instant::now();
        let expires = now + SCOPED_APPROVE_SESSION_TTL;
        let session_token = generate_mirror_token();
        let mut map = self
            .scoped_approve_sessions
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        map.retain(|_, (_, exp)| *exp > now);
        if map.len() >= 256
            && let Some(oldest_key) = map
                .iter()
                .min_by_key(|(_, (_, exp))| *exp)
                .map(|(k, _)| k.clone())
        {
            map.remove(&oldest_key);
        }
        map.insert(session_token.clone(), (card_id, expires));
        session_token
    }

    /// Resolve a card-scoped approval session cookie into its bound `card_id` if unexpired.
    fn resolve_scoped_approve_session(&self, raw_cookie: &str) -> Option<String> {
        let trimmed = raw_cookie.trim();
        if trimmed.is_empty() {
            return None;
        }
        let now = Instant::now();
        let mut map = self
            .scoped_approve_sessions
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        map.retain(|_, (_, exp)| *exp > now);
        for (stored_tok, (card_id, _)) in map.iter() {
            if constant_time_eq(trimmed.as_bytes(), stored_tok.as_bytes()) {
                return Some(card_id.clone());
            }
        }
        None
    }

    fn resolve_viewer_backpressure(&self, viewer_id: Option<&str>) -> Arc<VideoBackpressure> {
        let Some(vid) = viewer_id
            .map(str::trim)
            .filter(|s| !s.is_empty() && s.len() <= 64)
        else {
            return Arc::clone(&self.backpressure);
        };
        let mut map = self
            .viewer_backpressure
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = map.get(vid) {
            return Arc::clone(existing);
        }
        if map.len() >= 64 {
            return Arc::clone(&self.backpressure);
        }
        let bp = Arc::new(VideoBackpressure::default());
        map.insert(vid.to_string(), Arc::clone(&bp));
        bp
    }

    fn remove_viewer_backpressure(&self, viewer_id: Option<&str>) {
        if let Some(vid) = viewer_id.map(str::trim).filter(|s| !s.is_empty()) {
            let mut map = self
                .viewer_backpressure
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            map.remove(vid);
        }
    }
}

/// Bind and run the Web Live Mirror HTTP + WebSocket server (strictly loopback-only).
#[allow(dead_code)]
pub async fn serve_mirror(
    client: Arc<PhoneClient>,
    bind_addr: SocketAddr,
    fps: u8,
    token: Option<String>,
) -> Result<()> {
    serve_mirror_with_options(client, bind_addr, fps, token, false).await
}

/// Fail fast when `--allow-remote-approval` is started with `AGENT_IPHONE_APPROVAL_SOCKET` set:
/// the external read/request-only broker socket detaches the mirror from the local HMAC store
/// that mints and exchanges single-use card approval grants.
fn validate_mirror_remote_approval_env(
    allow_remote_approval: bool,
    external_socket_env: Option<&str>,
) -> Result<()> {
    if allow_remote_approval
        && external_socket_env
            .map(str::trim)
            .is_some_and(|s| !s.is_empty())
    {
        anyhow::bail!(
            "`serve-mirror --allow-remote-approval` cannot run with `AGENT_IPHONE_APPROVAL_SOCKET` set because the read/request-only broker socket detaches the mirror from the local HMAC approval store that mints and exchanges single-use card approval grants. Unset `AGENT_IPHONE_APPROVAL_SOCKET` and run the operator mirror directly against the broker's local runtime directory."
        );
    }
    Ok(())
}

/// Bind and run the Web Live Mirror HTTP + WebSocket server with optional out-of-band
/// mobile/remote WebAuthn Passkey approval mode (`allow_remote_approval`).
#[allow(dead_code)]
pub async fn serve_mirror_with_options(
    client: Arc<PhoneClient>,
    bind_addr: SocketAddr,
    fps: u8,
    token: Option<String>,
    allow_remote_approval: bool,
) -> Result<()> {
    serve_studio_with_options(client, bind_addr, fps, token, allow_remote_approval, None).await
}

/// Bind and run the Interactive Local Studio (`agent-iphone studio` / `serve-mirror`) server
/// with optional trajectory session directory attachment for step scrubbing.
pub async fn serve_studio_with_options(
    client: Arc<PhoneClient>,
    bind_addr: SocketAddr,
    fps: u8,
    token: Option<String>,
    allow_remote_approval: bool,
    session_dir: Option<PathBuf>,
) -> Result<()> {
    client
        .verify_operator_lineage()
        .map_err(|e| anyhow::anyhow!(e.to_string()))?;
    if !allow_remote_approval && !bind_addr.ip().is_loopback() {
        anyhow::bail!(
            "Refusing to bind Web Live Mirror on non-loopback address {bind_addr} without `--allow-remote-approval`."
        );
    }
    let external_sock = agent_iphone_core::ApprovalBroker::external_socket_from_env()
        .map(|p| p.display().to_string());
    validate_mirror_remote_approval_env(allow_remote_approval, external_sock.as_deref())?;
    if token.as_deref().is_some_and(|t| !t.trim().is_empty()) {
        tracing::warn!(
            "Passing `--token` on the CLI exposes the token in `/proc/<pid>/cmdline` to same-UID processes; omit `--token` to auto-generate an ephemeral token and use `--operator-uid` for multi-user isolation."
        );
    }
    let listener = TcpListener::bind(bind_addr).await?;
    let local = listener.local_addr()?;
    let state = Arc::new(MirrorState::with_studio_options(
        client,
        fps,
        token,
        allow_remote_approval,
        session_dir,
    ));
    if allow_remote_approval {
        eprintln!(
            "agent-iphone studio & web live mirror listening at http://{local}/?token={} (mobile passkey approvals: http://{local}/approve?token={}, remote_approval=ENABLED, passkey required for non-loopback)",
            state.token(),
            state.token()
        );
    } else {
        eprintln!(
            "agent-iphone studio & web live mirror listening at http://{local}/?token={} (WS /stream, PFWS v1)",
            state.token()
        );
    }
    serve_mirror_on_listener(state, listener).await
}

/// Run the Web Live Mirror server on an existing [`TcpListener`].
pub async fn serve_mirror_on_listener(
    state: Arc<MirrorState>,
    listener: TcpListener,
) -> Result<()> {
    loop {
        let (stream, peer) = listener.accept().await?;
        let st = Arc::clone(&state);
        tokio::spawn(async move {
            let _ = handle_mirror_conn(stream, peer, st).await;
        });
    }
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

/// Validate that an HTTP `Host` header value refers strictly to a loopback address
/// (`localhost`, `127.0.0.0/8`, or `[::1]`), blocking DNS rebinding attacks.
pub fn is_loopback_host(host_header: &str) -> bool {
    let trimmed = host_header.trim();
    if trimmed.is_empty() {
        return false;
    }
    let host_only = if let Some(rest) = trimmed.strip_prefix('[') {
        let Some((inside, after)) = rest.split_once(']') else {
            return false;
        };
        if !after.is_empty() {
            let Some(port_str) = after.strip_prefix(':') else {
                return false;
            };
            if port_str.is_empty() || !port_str.bytes().all(|b| b.is_ascii_digit()) {
                return false;
            }
        }
        inside
    } else if let Some((h, port_str)) = trimmed.rsplit_once(':') {
        // Reject raw IPv6 without brackets if multiple colons exist (unless bare "::1")
        if h.contains(':') {
            return trimmed.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback());
        }
        if port_str.is_empty() || !port_str.bytes().all(|b| b.is_ascii_digit()) {
            return false;
        }
        h
    } else {
        trimmed
    };

    if host_only.eq_ignore_ascii_case("localhost") {
        return true;
    }
    host_only.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

/// Validate that an HTTP `Origin` header refers strictly to `http://` or `https://` on a loopback host.
pub fn is_loopback_origin(origin_header: &str) -> bool {
    let trimmed = origin_header.trim();
    let rest = trimmed
        .strip_prefix("http://")
        .or_else(|| trimmed.strip_prefix("https://"));
    let Some(after_scheme) = rest else {
        return false;
    };
    if after_scheme.contains('/') || after_scheme.contains('@') {
        return false;
    }
    is_loopback_host(after_scheme)
}

fn is_json_content_type(content_type: Option<&str>) -> bool {
    let Some(raw) = content_type else {
        return false;
    };
    let media_type = raw.split(';').next().unwrap_or_default().trim();
    media_type.eq_ignore_ascii_case("application/json")
}

fn extract_query_param<'a>(query: &'a str, key: &str) -> Option<&'a str> {
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=')
            && k == key
        {
            return Some(v);
        }
    }
    None
}

fn extract_bearer_token(auth_header: &str) -> Option<&str> {
    let mut parts = auth_header.split_whitespace();
    let scheme = parts.next()?;
    let token = parts.next()?;
    if scheme.eq_ignore_ascii_case("bearer") && parts.next().is_none() {
        Some(token)
    } else {
        None
    }
}

/// Extract a clean lowercased hostname (without port or IPv6 brackets) from an HTTP `Host` header.
pub fn extract_host_hostname(host_header: &str) -> Option<String> {
    let trimmed = host_header.trim();
    if trimmed.is_empty()
        || trimmed.bytes().any(|b| {
            b.is_ascii_control() || b.is_ascii_whitespace() || b == b'/' || b == b'@' || b == b'\\'
        })
    {
        return None;
    }
    let host_only = if let Some(rest) = trimmed.strip_prefix('[') {
        let (inside, after) = rest.split_once(']')?;
        if !after.is_empty() {
            let port_str = after.strip_prefix(':')?;
            if port_str.is_empty() || !port_str.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
        }
        inside
    } else if let Some((h, port_str)) = trimmed.rsplit_once(':') {
        if h.contains(':') {
            // Bare IPv6 address without brackets
            trimmed.parse::<IpAddr>().ok()?;
            trimmed
        } else {
            if port_str.is_empty() || !port_str.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            h
        }
    } else {
        trimmed
    };
    if host_only.is_empty() {
        return None;
    }
    Some(host_only.to_ascii_lowercase())
}

/// Check that an HTTP `Origin` header (`http(s)://<authority>`) matches the request `Host` header.
pub fn origin_matches_host(origin_header: &str, host_header: &str) -> bool {
    let trimmed = origin_header.trim();
    let Some(after_scheme) = trimmed
        .strip_prefix("http://")
        .or_else(|| trimmed.strip_prefix("https://"))
    else {
        return false;
    };
    if after_scheme.is_empty() || after_scheme.contains('/') || after_scheme.contains('@') {
        return false;
    }
    if after_scheme.eq_ignore_ascii_case(host_header.trim()) {
        return true;
    }
    // Also allow matching bare hostname when origin uses default port (80/443) omitted in Host or vice versa.
    match (
        extract_host_hostname(after_scheme),
        extract_host_hostname(host_header),
    ) {
        (Some(o_host), Some(h_host)) => o_host == h_host,
        _ => false,
    }
}

fn extract_cookie_param<'a>(cookie_header: &'a str, name: &str) -> Option<&'a str> {
    for part in cookie_header.split(';') {
        if let Some((k, v)) = part.trim().split_once('=')
            && k.trim() == name
        {
            let val = v.trim();
            if !val.is_empty() {
                return Some(val);
            }
        }
    }
    None
}

fn check_mirror_token(
    expected: &str,
    x_mirror_token: Option<&str>,
    authorization: Option<&str>,
    cookie_token: Option<&str>,
    query_token: Option<&str>,
) -> bool {
    if let Some(tok) = x_mirror_token
        && constant_time_eq(tok.trim().as_bytes(), expected.as_bytes())
    {
        return true;
    }
    if let Some(auth) = authorization
        && let Some(tok) = extract_bearer_token(auth)
        && constant_time_eq(tok.as_bytes(), expected.as_bytes())
    {
        return true;
    }
    if let Some(tok) = cookie_token
        && constant_time_eq(tok.trim().as_bytes(), expected.as_bytes())
    {
        return true;
    }
    if let Some(tok) = query_token
        && constant_time_eq(tok.trim().as_bytes(), expected.as_bytes())
    {
        return true;
    }
    false
}

fn coord_to_hid(
    x: f64,
    y: f64,
    coord_space: &str,
    width_pt: f64,
    height_pt: f64,
) -> Result<(u16, u16), String> {
    if !x.is_finite() || !y.is_finite() {
        return Err("coordinates must be finite numbers".into());
    }
    let to_u16 = |v: f64| v.round().clamp(0.0, 65535.0) as u16;
    match coord_space {
        "hid" => Ok((to_u16(x), to_u16(y))),
        "normalized" | "norm" => {
            if !(0.0..=1.0).contains(&x) || !(0.0..=1.0).contains(&y) {
                return Err(format!("normalized coordinates out of [0,1]: ({x}, {y})"));
            }
            Ok((to_u16(x * 65535.0), to_u16(y * 65535.0)))
        }
        _ => {
            let w = width_pt.max(1.0);
            let h = height_pt.max(1.0);
            let nx = (x / w).clamp(0.0, 1.0);
            let ny = (y / h).clamp(0.0, 1.0);
            Ok((to_u16(nx * 65535.0), to_u16(ny * 65535.0)))
        }
    }
}

async fn resolve_device_point_dimensions(client: &PhoneClient) -> (f64, f64) {
    if let Ok(info) = client.backend().status().await {
        let w = info
            .point_width
            .or_else(|| {
                let sw = info.screen_width?;
                let scale = info.scale.unwrap_or(3.0).max(1.0);
                Some((f64::from(sw) / scale).round() as u32)
            })
            .unwrap_or(393);
        let h = info
            .point_height
            .or_else(|| {
                let sh = info.screen_height?;
                let scale = info.scale.unwrap_or(3.0).max(1.0);
                Some((f64::from(sh) / scale).round() as u32)
            })
            .unwrap_or(852);
        return (f64::from(w.max(1)), f64::from(h.max(1)));
    }
    (393.0, 852.0)
}

async fn handle_mirror_conn(
    stream: TcpStream,
    peer: SocketAddr,
    state: Arc<MirrorState>,
) -> Result<()> {
    const MAX_HEADER_LINES: usize = 64;
    const MAX_HEADER_LINE_BYTES: usize = 8192;
    const MAX_BODY_BYTES: usize = 64 * 1024;
    const READ_TIMEOUT: Duration = Duration::from_secs(10);

    let mut reader = BufReader::new(stream);
    let mut req_line = String::new();
    let req_read = tokio::time::timeout(
        READ_TIMEOUT,
        tokio::io::AsyncReadExt::take(&mut reader, (MAX_HEADER_LINE_BYTES + 1) as u64)
            .read_line(&mut req_line),
    )
    .await
    .map_err(|_| anyhow::anyhow!("mirror request line read timed out"))??;
    if req_read == 0 {
        return Ok(());
    }
    if req_line.len() > MAX_HEADER_LINE_BYTES {
        let mut s = reader.into_inner();
        write_http(
            &mut s,
            431,
            "Request Header Fields Too Large",
            "text/plain",
            b"Request line exceeds 8 KiB limit",
        )
        .await?;
        return Ok(());
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return Ok(());
    }
    let method = parts[0];
    let raw_target = parts[1];
    let (path, query) = raw_target.split_once('?').unwrap_or((raw_target, ""));

    let mut content_length: Option<usize> = None;
    let mut ws_key: Option<String> = None;
    let mut host_header: Option<String> = None;
    let mut origin_header: Option<String> = None;
    let mut sec_fetch_site: Option<String> = None;
    let mut content_type: Option<String> = None;
    let mut x_mirror_token: Option<String> = None;
    let mut authorization: Option<String> = None;
    let mut cookie_header: Option<String> = None;
    let mut x_forwarded_proto: Option<String> = None;

    let mut header_count = 0usize;
    loop {
        let mut line = String::new();
        let n = tokio::time::timeout(
            READ_TIMEOUT,
            tokio::io::AsyncReadExt::take(&mut reader, (MAX_HEADER_LINE_BYTES + 1) as u64)
                .read_line(&mut line),
        )
        .await
        .map_err(|_| anyhow::anyhow!("mirror header read timed out"))??;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        header_count += 1;
        if header_count > MAX_HEADER_LINES || line.len() > MAX_HEADER_LINE_BYTES {
            let mut s = reader.into_inner();
            write_http(
                &mut s,
                431,
                "Request Header Fields Too Large",
                "text/plain",
                b"Too many or oversized HTTP headers",
            )
            .await?;
            return Ok(());
        }
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim();
            let val = v.trim();
            if key.eq_ignore_ascii_case("content-length") {
                match val.parse::<usize>() {
                    Ok(parsed) => {
                        if content_length.is_some_and(|prev| prev != parsed) {
                            let mut s = reader.into_inner();
                            write_http(
                                &mut s,
                                400,
                                "Bad Request",
                                "text/plain",
                                b"Conflicting Content-Length headers",
                            )
                            .await?;
                            return Ok(());
                        }
                        content_length = Some(parsed);
                    }
                    Err(_) => {
                        let mut s = reader.into_inner();
                        write_http(
                            &mut s,
                            400,
                            "Bad Request",
                            "text/plain",
                            b"Invalid Content-Length header",
                        )
                        .await?;
                        return Ok(());
                    }
                }
            } else if key.eq_ignore_ascii_case("sec-websocket-key") {
                ws_key = Some(val.to_string());
            } else if key.eq_ignore_ascii_case("host") {
                host_header = Some(val.to_string());
            } else if key.eq_ignore_ascii_case("origin") {
                origin_header = Some(val.to_string());
            } else if key.eq_ignore_ascii_case("sec-fetch-site") {
                sec_fetch_site = Some(val.to_string());
            } else if key.eq_ignore_ascii_case("content-type") {
                content_type = Some(val.to_string());
            } else if key.eq_ignore_ascii_case("x-mirror-token") {
                x_mirror_token = Some(val.to_string());
            } else if key.eq_ignore_ascii_case("authorization") {
                authorization = Some(val.to_string());
            } else if key.eq_ignore_ascii_case("cookie") {
                cookie_header = Some(val.to_string());
            } else if key.eq_ignore_ascii_case("x-forwarded-proto") {
                x_forwarded_proto = Some(val.to_string());
            }
        }
    }

    let body_len = content_length.unwrap_or(0);
    if body_len > MAX_BODY_BYTES {
        let mut s = reader.into_inner();
        write_http(
            &mut s,
            413,
            "Payload Too Large",
            "text/plain",
            b"Request body exceeds 64 KiB limit",
        )
        .await?;
        return Ok(());
    }
    let mut body = vec![0u8; body_len];
    if !body.is_empty() {
        tokio::time::timeout(READ_TIMEOUT, reader.read_exact(&mut body))
            .await
            .map_err(|_| anyhow::anyhow!("mirror body read timed out"))??;
    }
    let mut stream = reader.into_inner();

    let cookie_token = cookie_header
        .as_deref()
        .and_then(|c| extract_cookie_param(c, MIRROR_SESSION_COOKIE));
    let scoped_cookie_token = cookie_header
        .as_deref()
        .and_then(|c| extract_cookie_param(c, SCOPED_APPROVE_SESSION_COOKIE));
    let query_token_raw = extract_query_param(query, "token");

    // 1. Validate Host header: strictly loopback by default; allow well-formed non-loopback Host
    //    only when `allow_remote_approval` is explicitly enabled.
    let host_is_loopback = host_header.as_deref().is_some_and(is_loopback_host);
    let request_hostname = host_header.as_deref().and_then(extract_host_hostname);
    if !state.allow_remote_approval {
        if !host_is_loopback {
            write_http(
                &mut stream,
                403,
                "Forbidden",
                "application/json",
                br#"{"ok":false,"error":"non-loopback or missing Host header rejected"}"#,
            )
            .await?;
            return Ok(());
        }
    } else if request_hostname.is_none() {
        write_http(
            &mut stream,
            403,
            "Forbidden",
            "application/json",
            br#"{"ok":false,"error":"missing or malformed Host header rejected"}"#,
        )
        .await?;
        return Ok(());
    }
    let request_hostname = request_hostname.unwrap_or_else(|| "localhost".to_string());

    // 2. Enforce Origin & reject cross-site Fetch metadata on requests.
    if let Some(ref origin) = origin_header {
        let origin_ok = if !state.allow_remote_approval || host_is_loopback {
            is_loopback_origin(origin)
        } else {
            host_header
                .as_deref()
                .is_some_and(|h| origin_matches_host(origin, h))
        };
        if !origin_ok {
            write_http(
                &mut stream,
                403,
                "Forbidden",
                "application/json",
                br#"{"ok":false,"error":"cross-origin request rejected"}"#,
            )
            .await?;
            return Ok(());
        }
    }
    let is_mobile_approve_get =
        state.allow_remote_approval && method == "GET" && path == "/approve";
    if let Some(ref sfs) = sec_fetch_site
        && sfs.eq_ignore_ascii_case("cross-site")
        && !is_mobile_approve_get
    {
        write_http(
            &mut stream,
            403,
            "Forbidden",
            "application/json",
            br#"{"ok":false,"error":"cross-site request rejected"}"#,
        )
        .await?;
        return Ok(());
    }

    let peer_is_loopback = peer.ip().is_loopback();
    let is_remote_request = !peer_is_loopback
        || !host_is_loopback
        || origin_header
            .as_deref()
            .is_some_and(|o| !is_loopback_origin(o));

    // 3. Enforce per-launch mirror auth token on all API, WebSocket, and ANY non-loopback requests,
    //    except:
    //    - Static `GET /approve` HTML shell (zero card data!) when `allow_remote_approval` is enabled
    //    - `POST /api/approve/exchange` (exchanges a single-use card grant for a card-scoped cookie)
    //    - Card-scoped approval endpoints (`GET /api/approvals`, `POST /api/approvals/challenge`,
    //      `POST /api/approvals/decide`) strictly bound to the session's single `card_id`.
    let is_api = path.starts_with("/api/");
    let is_ws = path == "/stream";
    let is_html_page = method == "GET" && (path == "/" || path == "/approve");
    let query_tok_allowed = if is_ws || is_html_page {
        query_token_raw
    } else {
        None
    };
    let token_valid = check_mirror_token(
        state.token(),
        x_mirror_token.as_deref(),
        authorization.as_deref(),
        cookie_token,
        query_tok_allowed,
    );
    let scoped_card_id = if state.allow_remote_approval {
        scoped_cookie_token.and_then(|c| state.resolve_scoped_approve_session(c))
    } else {
        None
    };
    let is_scoped_approve_bootstrap = state.allow_remote_approval
        && (is_mobile_approve_get || (method == "POST" && path == "/api/approve/exchange"));
    let is_scoped_card_route = scoped_card_id.is_some()
        && matches!(
            (method, path),
            ("GET", "/api/approvals")
                | ("POST", "/api/approvals/challenge")
                | ("POST", "/api/approvals/decide")
        );
    if (is_api || is_ws || is_remote_request)
        && !token_valid
        && !is_scoped_approve_bootstrap
        && !is_scoped_card_route
    {
        write_http(
            &mut stream,
            401,
            "Unauthorized",
            "application/json",
            br#"{"ok":false,"error":"missing or invalid mirror auth token"}"#,
        )
        .await?;
        return Ok(());
    }

    // 4. Enforce Content-Type: application/json on ALL mutating POST endpoints.
    if method == "POST" && is_api && !is_json_content_type(content_type.as_deref()) {
        write_http(
            &mut stream,
            415,
            "Unsupported Media Type",
            "application/json",
            br#"{"ok":false,"error":"mutating mirror endpoints require Content-Type: application/json"}"#,
        )
        .await?;
        return Ok(());
    }

    // 5. Strict route allowlist for any non-loopback request: remote clients may ONLY access
    //    the mobile approval UI, host-invited passkey registration, and passkey approval endpoints.
    //    Invite minting, revocation, pause, resume, HID input, mirror stream, and steering are
    //    strictly loopback-only.
    if is_remote_request {
        let remote_allowed = matches!(
            (method, path),
            ("GET", "/approve")
                | ("POST", "/api/approve/exchange")
                | ("GET", "/api/approvals")
                | ("GET", "/api/passkeys")
                | ("POST", "/api/passkeys/register/options")
                | ("POST", "/api/passkeys/register")
                | ("POST", "/api/approvals/challenge")
                | ("POST", "/api/approvals/decide")
        );
        if !remote_allowed {
            write_http(
                &mut stream,
                403,
                "Forbidden",
                "application/json",
                br#"{"ok":false,"code":"REMOTE_ENDPOINT_FORBIDDEN","error":"Endpoint is restricted to loopback host access; remote clients may only access /approve, invited passkey registration, and passkey approval endpoints"}"#,
            )
            .await?;
            return Ok(());
        }
    }

    let is_https_request = x_forwarded_proto
        .as_deref()
        .and_then(|v| v.split(',').next())
        .is_some_and(|p| p.trim().eq_ignore_ascii_case("https"))
        || origin_header
            .as_deref()
            .is_some_and(|o| o.trim().to_ascii_lowercase().starts_with("https://"));
    let secure_cookie_attr = if is_https_request { "; Secure" } else { "" };

    let set_cookie_header = if is_html_page
        && query_token_raw
            .is_some_and(|t| constant_time_eq(t.trim().as_bytes(), state.token().as_bytes()))
    {
        Some(format!(
            "{MIRROR_SESSION_COOKIE}={}; HttpOnly; SameSite=Strict; Path=/{secure_cookie_attr}",
            state.token()
        ))
    } else {
        None
    };

    match (method, path) {
        ("GET", "/") => {
            write_http_with_cookie(
                &mut stream,
                200,
                "OK",
                "text/html; charset=utf-8",
                set_cookie_header.as_deref(),
                MIRROR_HTML_TEMPLATE.as_bytes(),
            )
            .await?;
        }
        ("GET", "/approve") => {
            write_http_with_cookie(
                &mut stream,
                200,
                "OK",
                "text/html; charset=utf-8",
                set_cookie_header.as_deref(),
                APPROVE_HTML_TEMPLATE.as_bytes(),
            )
            .await?;
        }
        ("POST", "/api/approve/exchange") => {
            if !state.allow_remote_approval {
                write_http(
                    &mut stream,
                    403,
                    "Forbidden",
                    "application/json",
                    br#"{"ok":false,"code":"REMOTE_APPROVAL_DISABLED","error":"Card-scoped approval exchange requires --allow-remote-approval"}"#,
                )
                .await?;
                return Ok(());
            }
            if let Err(err) = state.client.verify_operator_lineage() {
                let payload = serde_json::json!({
                    "ok": false,
                    "code": err.code(),
                    "error": err.to_string(),
                });
                write_http(
                    &mut stream,
                    403,
                    "Forbidden",
                    "application/json",
                    serde_json::to_string(&payload)?.as_bytes(),
                )
                .await?;
                return Ok(());
            }
            let Ok(v) = serde_json::from_slice::<Value>(&body) else {
                write_http(
                    &mut stream,
                    400,
                    "Bad Request",
                    "application/json",
                    br#"{"ok":false,"error":"invalid JSON body"}"#,
                )
                .await?;
                return Ok(());
            };
            let Some(grant) = v
                .get("grant")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                write_http(
                    &mut stream,
                    400,
                    "Bad Request",
                    "application/json",
                    br#"{"ok":false,"code":"APPROVE_GRANT_INVALID","error":"missing non-empty 'grant'"}"#,
                )
                .await?;
                return Ok(());
            };
            let expected_card_id = v
                .get("card_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());
            match state
                .client
                .approval_broker()
                .exchange_card_approve_grant(grant, expected_card_id)
            {
                Ok(bound_card_id) => {
                    let session_tok = state.issue_scoped_approve_session(bound_card_id.clone());
                    let cookie_val = format!(
                        "{SCOPED_APPROVE_SESSION_COOKIE}={session_tok}; HttpOnly; SameSite=Strict; Path=/; Max-Age={}{secure_cookie_attr}",
                        SCOPED_APPROVE_SESSION_TTL.as_secs()
                    );
                    let payload = serde_json::json!({
                        "ok": true,
                        "card_id": bound_card_id,
                    });
                    write_http_with_cookie(
                        &mut stream,
                        200,
                        "OK",
                        "application/json",
                        Some(&cookie_val),
                        serde_json::to_string(&payload)?.as_bytes(),
                    )
                    .await?;
                }
                Err(err) => {
                    let payload = serde_json::json!({
                        "ok": false,
                        "code": err.code(),
                        "error": err.to_string(),
                    });
                    write_http(
                        &mut stream,
                        403,
                        "Forbidden",
                        "application/json",
                        serde_json::to_string(&payload)?.as_bytes(),
                    )
                    .await?;
                }
            }
        }
        ("GET", "/api/status") => {
            let (policy_paused, _) = state.client.policy().is_paused();
            let (width_pt, height_pt) = resolve_device_point_dimensions(&state.client).await;
            let passkey_count = state.client.approval_broker().list_passkeys().len();
            let payload = serde_json::json!({
                "ok": true,
                "paused": state.paused.load(Ordering::Acquire) || policy_paused,
                "curtain_active": state.curtain.is_active(),
                "seq": state.seq.load(Ordering::Relaxed),
                "clients": state.active_clients.load(Ordering::Relaxed),
                "protocol": "PFWS/1",
                "width_pt": width_pt,
                "height_pt": height_pt,
                "rp_id": request_hostname,
                "allow_remote_approval": state.allow_remote_approval,
                "is_remote": is_remote_request,
                "passkey_count": passkey_count,
                "video_backpressure": state.backpressure.snapshot(),
                "takeover": state.client.takeover_guard().status(),
                "pending_say": state.client.steering().pending_count(),
                "pending_approvals": state.client.approval_broker().list_pending().len(),
                "studio_session_attached": state.session_dir.is_some() || state.client.trajectory_status().root_dir.is_some(),
            });
            write_http(
                &mut stream,
                200,
                "OK",
                "application/json",
                serde_json::to_string(&payload)?.as_bytes(),
            )
            .await?;
        }
        ("GET", "/api/elements") => {
            if state.curtain.is_active() {
                let payload = serde_json::json!({
                    "ok": true,
                    "curtain_active": true,
                    "redacted": true,
                    "width": 0,
                    "height": 0,
                    "element_count": 0,
                    "elements": [],
                });
                write_http(
                    &mut stream,
                    200,
                    "OK",
                    "application/json",
                    serde_json::to_string(&payload)?.as_bytes(),
                )
                .await?;
                return Ok(());
            }
            let (width_pt, height_pt) = resolve_device_point_dimensions(&state.client).await;
            let obs_opts = agent_iphone_core::ObserveOptions {
                include_image: false,
                som: false,
                ..Default::default()
            };
            match state.client.observe(&obs_opts).await {
                Ok(obs) => {
                    let items: Vec<Value> = obs
                        .elements
                        .iter()
                        .map(|el| {
                            let selector = build_studio_selector(el);
                            let safe_value = if el.role.eq_ignore_ascii_case("securetextfield")
                                || el.role.eq_ignore_ascii_case("secure_textfield")
                            {
                                Some("<redacted>".to_string())
                            } else {
                                el.value.clone()
                            };
                            serde_json::json!({
                                "ref": el.ref_id,
                                "label": el.label,
                                "role": el.role,
                                "identifier": el.identifier,
                                "value": safe_value,
                                "enabled": el.enabled,
                                "bounds": {
                                    "x": el.bounds.x,
                                    "y": el.bounds.y,
                                    "width": el.bounds.width,
                                    "height": el.bounds.height,
                                },
                                "center": {
                                    "x": el.center.x,
                                    "y": el.center.y,
                                },
                                "selector": selector,
                                "tap_command": format!("agent-iphone tap {}", el.ref_id),
                            })
                        })
                        .collect();
                    let payload = serde_json::json!({
                        "ok": true,
                        "curtain_active": false,
                        "redacted": false,
                        "observation_id": obs.observation_id,
                        "width": obs.geometry.width,
                        "height": obs.geometry.height,
                        "width_pt": width_pt,
                        "height_pt": height_pt,
                        "element_count": items.len(),
                        "elements": items,
                    });
                    write_http(
                        &mut stream,
                        200,
                        "OK",
                        "application/json",
                        serde_json::to_string(&payload)?.as_bytes(),
                    )
                    .await?;
                }
                Err(err) => {
                    let payload = serde_json::json!({
                        "ok": false,
                        "code": err.code(),
                        "error": err.to_string(),
                        "elements": [],
                    });
                    write_http(
                        &mut stream,
                        500,
                        "Internal Server Error",
                        "application/json",
                        serde_json::to_string(&payload)?.as_bytes(),
                    )
                    .await?;
                }
            }
        }
        ("GET", "/api/lock") => {
            let (policy_paused, pause_reason) = state.client.policy().is_paused();
            let estop_val = state
                .client
                .estop_status()
                .ok()
                .and_then(|s| serde_json::to_value(s).ok())
                .unwrap_or_else(|| serde_json::json!({ "active": false }));
            let lock_val = match state
                .client
                .control_lock("status", None, None, None, None, false)
                .await
            {
                Ok(resp) => serde_json::to_value(resp).unwrap_or_else(|_| serde_json::json!({})),
                Err(err) => serde_json::json!({
                    "ok": false,
                    "code": err.code(),
                    "error": err.to_string(),
                }),
            };
            let payload = serde_json::json!({
                "ok": true,
                "paused": state.paused.load(Ordering::Acquire) || policy_paused,
                "pause_reason": pause_reason,
                "curtain_active": state.curtain.is_active(),
                "takeover": state.client.takeover_guard().status(),
                "estop": estop_val,
                "control_lock": lock_val,
            });
            write_http(
                &mut stream,
                200,
                "OK",
                "application/json",
                serde_json::to_string(&payload)?.as_bytes(),
            )
            .await?;
        }
        ("GET", "/api/actions") => {
            let recent = state.client.journal().recent(50);
            let actions: Vec<Value> = recent
                .into_iter()
                .filter_map(|entry| serde_json::to_value(entry).ok())
                .map(|v| agent_iphone_core::redact_trajectory_value(&v))
                .collect();
            let payload = serde_json::json!({
                "ok": true,
                "count": actions.len(),
                "actions": actions,
            });
            write_http(
                &mut stream,
                200,
                "OK",
                "application/json",
                serde_json::to_string(&payload)?.as_bytes(),
            )
            .await?;
        }
        ("GET", "/api/trajectories") => {
            let effective_dir = state
                .session_dir
                .clone()
                .or_else(|| state.client.trajectory_status().root_dir.map(PathBuf::from));
            let requested_session = extract_query_param(query, "session");
            let payload = load_studio_trajectory_payload(
                effective_dir.as_deref(),
                requested_session,
                state.curtain.is_active(),
            );
            write_http(
                &mut stream,
                200,
                "OK",
                "application/json",
                serde_json::to_string(&payload)?.as_bytes(),
            )
            .await?;
        }
        ("GET", "/api/trajectories/artifact") => {
            if state.curtain.is_active() {
                write_http(
                    &mut stream,
                    403,
                    "Forbidden",
                    "application/json",
                    br#"{"ok":false,"code":"PRIVACY_CURTAIN_ACTIVE","error":"Privacy Curtain is active; trajectory artifacts are fail-closed redacted"}"#,
                )
                .await?;
                return Ok(());
            }
            let effective_dir = state
                .session_dir
                .clone()
                .or_else(|| state.client.trajectory_status().root_dir.map(PathBuf::from));
            let Some(base_dir) = effective_dir else {
                write_http(
                    &mut stream,
                    404,
                    "Not Found",
                    "application/json",
                    br#"{"ok":false,"error":"no trajectory session directory attached"}"#,
                )
                .await?;
                return Ok(());
            };
            let Some(name) = extract_query_param(query, "name") else {
                write_http(
                    &mut stream,
                    400,
                    "Bad Request",
                    "application/json",
                    br#"{"ok":false,"error":"missing 'name' query parameter"}"#,
                )
                .await?;
                return Ok(());
            };
            let requested_session = extract_query_param(query, "session");
            match read_confined_trajectory_artifact(&base_dir, requested_session, name) {
                Ok((content_type, bytes)) => {
                    write_http(&mut stream, 200, "OK", content_type, &bytes).await?;
                }
                Err((status, reason, msg)) => {
                    let payload = serde_json::json!({ "ok": false, "error": msg });
                    write_http(
                        &mut stream,
                        status,
                        reason,
                        "application/json",
                        serde_json::to_string(&payload)?.as_bytes(),
                    )
                    .await?;
                }
            }
        }
        ("GET", "/api/passkeys") => {
            if let Err(err) = state.client.verify_operator_lineage() {
                let payload = serde_json::json!({
                    "ok": false,
                    "code": err.code(),
                    "error": err.to_string(),
                });
                write_http(
                    &mut stream,
                    403,
                    "Forbidden",
                    "application/json",
                    serde_json::to_string(&payload)?.as_bytes(),
                )
                .await?;
                return Ok(());
            }
            let passkeys = state.client.approval_broker().list_passkeys();
            let payload = serde_json::json!({
                "ok": true,
                "count": passkeys.len(),
                "rp_id": request_hostname,
                "allow_remote_approval": state.allow_remote_approval,
                "is_remote": is_remote_request,
                "passkeys": passkeys,
            });
            write_http(
                &mut stream,
                200,
                "OK",
                "application/json",
                serde_json::to_string(&payload)?.as_bytes(),
            )
            .await?;
        }
        ("POST", "/api/passkeys/enroll-invite") => {
            if let Err(err) = state.client.verify_operator_lineage() {
                let payload = serde_json::json!({
                    "ok": false,
                    "code": err.code(),
                    "error": err.to_string(),
                });
                write_http(
                    &mut stream,
                    403,
                    "Forbidden",
                    "application/json",
                    serde_json::to_string(&payload)?.as_bytes(),
                )
                .await?;
                return Ok(());
            }
            let v = if body.is_empty() {
                serde_json::json!({})
            } else {
                let Ok(parsed) = serde_json::from_slice::<Value>(&body) else {
                    write_http(
                        &mut stream,
                        400,
                        "Bad Request",
                        "application/json",
                        br#"{"ok":false,"error":"invalid JSON body"}"#,
                    )
                    .await?;
                    return Ok(());
                };
                parsed
            };
            let rp_id = v
                .get("rp_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|s| s.to_ascii_lowercase());
            let ttl_secs = v.get("ttl_secs").and_then(Value::as_u64);
            match state
                .client
                .approval_broker()
                .issue_passkey_enrollment_invite(rp_id, ttl_secs)
            {
                Ok(invite) => {
                    let payload = serde_json::json!({
                        "ok": true,
                        "invite_id": invite.invite_id,
                        "enrollment_token": invite.enrollment_token,
                        "rp_id": invite.rp_id,
                        "issued_at_ms": invite.issued_at_ms,
                        "expires_at_ms": invite.expires_at_ms,
                    });
                    write_http(
                        &mut stream,
                        200,
                        "OK",
                        "application/json",
                        serde_json::to_string(&payload)?.as_bytes(),
                    )
                    .await?;
                }
                Err(err) => {
                    let payload = serde_json::json!({
                        "ok": false,
                        "code": err.code(),
                        "error": err.to_string(),
                    });
                    write_http(
                        &mut stream,
                        500,
                        "Internal Server Error",
                        "application/json",
                        serde_json::to_string(&payload)?.as_bytes(),
                    )
                    .await?;
                }
            }
        }
        ("POST", "/api/passkeys/register/options") => {
            if let Err(err) = state.client.verify_operator_lineage() {
                let payload = serde_json::json!({
                    "ok": false,
                    "code": err.code(),
                    "error": err.to_string(),
                });
                write_http(
                    &mut stream,
                    403,
                    "Forbidden",
                    "application/json",
                    serde_json::to_string(&payload)?.as_bytes(),
                )
                .await?;
                return Ok(());
            }
            let v = if body.is_empty() {
                serde_json::json!({})
            } else {
                let Ok(parsed) = serde_json::from_slice::<Value>(&body) else {
                    write_http(
                        &mut stream,
                        400,
                        "Bad Request",
                        "application/json",
                        br#"{"ok":false,"error":"invalid JSON body"}"#,
                    )
                    .await?;
                    return Ok(());
                };
                parsed
            };
            let requested_rp = v
                .get("rp_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|s| s.to_ascii_lowercase());
            let challenge = if is_remote_request {
                let Some(enrollment_token) = v
                    .get("enrollment_token")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                else {
                    write_http(
                        &mut stream,
                        403,
                        "Forbidden",
                        "application/json",
                        br#"{"ok":false,"code":"REMOTE_ENROLLMENT_TOKEN_REQUIRED","error":"Remote passkey registration requires a host-issued one-time 'enrollment_token'."}"#,
                    )
                    .await?;
                    return Ok(());
                };
                if let Some(ref req_rp) = requested_rp
                    && !req_rp.eq_ignore_ascii_case(&request_hostname)
                {
                    let payload = serde_json::json!({
                        "ok": false,
                        "code": "PASSKEY_RP_ID_MISMATCH",
                        "error": format!(
                            "Requested rp_id {req_rp:?} does not match remote Host {request_hostname:?}."
                        ),
                    });
                    write_http(
                        &mut stream,
                        403,
                        "Forbidden",
                        "application/json",
                        serde_json::to_string(&payload)?.as_bytes(),
                    )
                    .await?;
                    return Ok(());
                }
                let effective_rp = request_hostname.clone();
                match state
                    .client
                    .approval_broker()
                    .authorize_remote_registration_options(enrollment_token, &effective_rp)
                {
                    Ok(ch) => ch,
                    Err(err) => {
                        let payload = serde_json::json!({
                            "ok": false,
                            "code": err.code(),
                            "error": err.to_string(),
                        });
                        write_http(
                            &mut stream,
                            403,
                            "Forbidden",
                            "application/json",
                            serde_json::to_string(&payload)?.as_bytes(),
                        )
                        .await?;
                        return Ok(());
                    }
                }
            } else {
                let effective_rp = requested_rp.unwrap_or_else(|| request_hostname.clone());
                state
                    .client
                    .approval_broker()
                    .issue_passkey_registration_challenge(Some(effective_rp), None)
            };
            let payload = serde_json::json!({
                "ok": true,
                "challenge_id": challenge.challenge_id,
                "challenge_b64url": challenge.challenge_b64url,
                "rp_id": challenge.rp_id,
                "expires_at_ms": challenge.expires_at_ms,
            });
            write_http(
                &mut stream,
                200,
                "OK",
                "application/json",
                serde_json::to_string(&payload)?.as_bytes(),
            )
            .await?;
        }
        ("POST", "/api/passkeys/register") => {
            if let Err(err) = state.client.verify_operator_lineage() {
                let payload = serde_json::json!({
                    "ok": false,
                    "code": err.code(),
                    "error": err.to_string(),
                });
                write_http(
                    &mut stream,
                    403,
                    "Forbidden",
                    "application/json",
                    serde_json::to_string(&payload)?.as_bytes(),
                )
                .await?;
                return Ok(());
            }
            let Ok(v) = serde_json::from_slice::<Value>(&body) else {
                write_http(
                    &mut stream,
                    400,
                    "Bad Request",
                    "application/json",
                    br#"{"ok":false,"error":"invalid JSON body"}"#,
                )
                .await?;
                return Ok(());
            };
            let requested_rp = v
                .get("rp_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|s| s.to_ascii_lowercase());
            let remote_enrollment_token = if is_remote_request {
                let Some(tok) = v
                    .get("enrollment_token")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                else {
                    write_http(
                        &mut stream,
                        403,
                        "Forbidden",
                        "application/json",
                        br#"{"ok":false,"code":"REMOTE_ENROLLMENT_TOKEN_REQUIRED","error":"Remote passkey registration requires a host-issued one-time 'enrollment_token'."}"#,
                    )
                    .await?;
                    return Ok(());
                };
                if let Some(ref req_rp) = requested_rp
                    && !req_rp.eq_ignore_ascii_case(&request_hostname)
                {
                    let payload = serde_json::json!({
                        "ok": false,
                        "code": "PASSKEY_RP_ID_MISMATCH",
                        "error": format!(
                            "Requested rp_id {req_rp:?} does not match remote Host {request_hostname:?}."
                        ),
                    });
                    write_http(
                        &mut stream,
                        403,
                        "Forbidden",
                        "application/json",
                        serde_json::to_string(&payload)?.as_bytes(),
                    )
                    .await?;
                    return Ok(());
                }
                Some(tok)
            } else {
                None
            };
            let Some(challenge_id) = v
                .get("challenge_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                write_http(
                    &mut stream,
                    400,
                    "Bad Request",
                    "application/json",
                    br#"{"ok":false,"code":"PASSKEY_CHALLENGE_REQUIRED","error":"missing non-empty 'challenge_id' from /api/passkeys/register/options"}"#,
                )
                .await?;
                return Ok(());
            };
            let Some(client_data_json_b64url) = v
                .get("client_data_json_b64url")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                write_http(
                    &mut stream,
                    400,
                    "Bad Request",
                    "application/json",
                    br#"{"ok":false,"code":"PASSKEY_INVALID_CLIENT_DATA","error":"missing non-empty 'client_data_json_b64url'"}"#,
                )
                .await?;
                return Ok(());
            };
            let Some(credential_id) = v
                .get("credential_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                write_http(
                    &mut stream,
                    400,
                    "Bad Request",
                    "application/json",
                    br#"{"ok":false,"error":"missing non-empty 'credential_id'"}"#,
                )
                .await?;
                return Ok(());
            };
            let Some(public_key_b64url) = v
                .get("public_key_b64url")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                write_http(
                    &mut stream,
                    400,
                    "Bad Request",
                    "application/json",
                    br#"{"ok":false,"error":"missing non-empty 'public_key_b64url'"}"#,
                )
                .await?;
                return Ok(());
            };
            let label = v
                .get("label")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string);
            let effective_rp = if is_remote_request {
                request_hostname.clone()
            } else {
                requested_rp.unwrap_or_else(|| request_hostname.clone())
            };
            if let Some(enrollment_token) = remote_enrollment_token
                && let Err(err) = state
                    .client
                    .approval_broker()
                    .check_remote_registration_invite(enrollment_token, challenge_id, &effective_rp)
            {
                let payload = serde_json::json!({
                    "ok": false,
                    "code": err.code(),
                    "error": err.to_string(),
                });
                write_http(
                    &mut stream,
                    403,
                    "Forbidden",
                    "application/json",
                    serde_json::to_string(&payload)?.as_bytes(),
                )
                .await?;
                return Ok(());
            }
            // N4: Validate Base64URL + P-256 public key bytes BEFORE consuming either the
            // one-time registration challenge or the one-time remote enrollment invite.
            let pk_trimmed = public_key_b64url.trim().trim_end_matches('=');
            let pk_validation_err: Option<String> =
                match base64::engine::general_purpose::URL_SAFE_NO_PAD
                    .decode(pk_trimmed)
                    .or_else(|_| {
                        base64::engine::general_purpose::STANDARD_NO_PAD.decode(pk_trimmed)
                    }) {
                    Ok(pk_bytes) => agent_iphone_core::parse_p256_public_key_bytes(&pk_bytes)
                        .err()
                        .map(|e| e.to_string()),
                    Err(e) => Some(format!(
                        "Failed to decode passkey public key base64url: {e}"
                    )),
                };
            if let Some(err_msg) = pk_validation_err {
                let payload = serde_json::json!({
                    "ok": false,
                    "code": "PASSKEY_PUBLIC_KEY_INVALID",
                    "error": err_msg,
                });
                write_http(
                    &mut stream,
                    400,
                    "Bad Request",
                    "application/json",
                    serde_json::to_string(&payload)?.as_bytes(),
                )
                .await?;
                return Ok(());
            }
            if let Err(err) = state
                .client
                .approval_broker()
                .verify_and_consume_registration_challenge(
                    challenge_id,
                    &effective_rp,
                    client_data_json_b64url,
                )
            {
                let (status, reason) = match err.code() {
                    "PASSKEY_ORIGIN_MISMATCH"
                    | "PASSKEY_CROSS_ORIGIN_REJECTED"
                    | "PASSKEY_RP_ID_MISMATCH" => (403, "Forbidden"),
                    _ => (400, "Bad Request"),
                };
                let payload = serde_json::json!({
                    "ok": false,
                    "code": err.code(),
                    "error": err.to_string(),
                });
                write_http(
                    &mut stream,
                    status,
                    reason,
                    "application/json",
                    serde_json::to_string(&payload)?.as_bytes(),
                )
                .await?;
                return Ok(());
            }
            if let Some(enrollment_token) = remote_enrollment_token
                && let Err(err) = state
                    .client
                    .approval_broker()
                    .consume_remote_registration_invite(
                        enrollment_token,
                        challenge_id,
                        &effective_rp,
                    )
            {
                let payload = serde_json::json!({
                    "ok": false,
                    "code": err.code(),
                    "error": err.to_string(),
                });
                write_http(
                    &mut stream,
                    403,
                    "Forbidden",
                    "application/json",
                    serde_json::to_string(&payload)?.as_bytes(),
                )
                .await?;
                return Ok(());
            }
            match state
                .client
                .approval_broker()
                .register_passkey_encoded_for_rp(
                    credential_id.to_string(),
                    effective_rp,
                    label,
                    public_key_b64url,
                ) {
                Ok(passkey) => {
                    let payload = serde_json::json!({
                        "ok": true,
                        "passkey": passkey,
                    });
                    write_http(
                        &mut stream,
                        200,
                        "OK",
                        "application/json",
                        serde_json::to_string(&payload)?.as_bytes(),
                    )
                    .await?;
                }
                Err(err) => {
                    let payload = serde_json::json!({
                        "ok": false,
                        "code": err.code(),
                        "error": err.to_string(),
                    });
                    write_http(
                        &mut stream,
                        400,
                        "Bad Request",
                        "application/json",
                        serde_json::to_string(&payload)?.as_bytes(),
                    )
                    .await?;
                }
            }
        }
        ("POST", "/api/passkeys/revoke") => {
            if let Err(err) = state.client.verify_operator_lineage() {
                let payload = serde_json::json!({
                    "ok": false,
                    "code": err.code(),
                    "error": err.to_string(),
                });
                write_http(
                    &mut stream,
                    403,
                    "Forbidden",
                    "application/json",
                    serde_json::to_string(&payload)?.as_bytes(),
                )
                .await?;
                return Ok(());
            }
            let Ok(v) = serde_json::from_slice::<Value>(&body) else {
                write_http(
                    &mut stream,
                    400,
                    "Bad Request",
                    "application/json",
                    br#"{"ok":false,"error":"invalid JSON body"}"#,
                )
                .await?;
                return Ok(());
            };
            let Some(credential_id) = v
                .get("credential_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                write_http(
                    &mut stream,
                    400,
                    "Bad Request",
                    "application/json",
                    br#"{"ok":false,"error":"missing non-empty 'credential_id'"}"#,
                )
                .await?;
                return Ok(());
            };
            match state.client.approval_broker().revoke_passkey(credential_id) {
                Ok(revoked) => {
                    let payload = serde_json::json!({
                        "ok": true,
                        "revoked": revoked,
                    });
                    write_http(
                        &mut stream,
                        200,
                        "OK",
                        "application/json",
                        serde_json::to_string(&payload)?.as_bytes(),
                    )
                    .await?;
                }
                Err(err) => {
                    let payload = serde_json::json!({
                        "ok": false,
                        "code": err.code(),
                        "error": err.to_string(),
                    });
                    write_http(
                        &mut stream,
                        500,
                        "Internal Server Error",
                        "application/json",
                        serde_json::to_string(&payload)?.as_bytes(),
                    )
                    .await?;
                }
            }
        }
        ("POST", "/api/approvals/challenge") => {
            if let Err(err) = state.client.verify_operator_lineage() {
                let payload = serde_json::json!({
                    "ok": false,
                    "code": err.code(),
                    "error": err.to_string(),
                });
                write_http(
                    &mut stream,
                    403,
                    "Forbidden",
                    "application/json",
                    serde_json::to_string(&payload)?.as_bytes(),
                )
                .await?;
                return Ok(());
            }
            let Ok(v) = serde_json::from_slice::<Value>(&body) else {
                write_http(
                    &mut stream,
                    400,
                    "Bad Request",
                    "application/json",
                    br#"{"ok":false,"error":"invalid JSON body"}"#,
                )
                .await?;
                return Ok(());
            };
            let card_id = v
                .get("card_id")
                .or_else(|| v.get("id"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string);
            if !token_valid {
                let Some(ref bound_card_id) = scoped_card_id else {
                    write_http(
                        &mut stream,
                        401,
                        "Unauthorized",
                        "application/json",
                        br#"{"ok":false,"error":"missing or invalid mirror auth token"}"#,
                    )
                    .await?;
                    return Ok(());
                };
                if card_id.as_deref() != Some(bound_card_id.as_str()) {
                    write_http(
                        &mut stream,
                        403,
                        "Forbidden",
                        "application/json",
                        br#"{"ok":false,"code":"SCOPED_CARD_MISMATCH","error":"Card-scoped approval session may only request a challenge for its bound card_id"}"#,
                    )
                    .await?;
                    return Ok(());
                }
            }
            let requested_rp = v
                .get("rp_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|s| s.to_ascii_lowercase());
            if is_remote_request
                && let Some(ref req_rp) = requested_rp
                && req_rp != &request_hostname
            {
                write_http(
                    &mut stream,
                    403,
                    "Forbidden",
                    "application/json",
                    br#"{"ok":false,"code":"PASSKEY_RP_ID_MISMATCH","error":"remote passkey challenge rp_id must match Host hostname"}"#,
                )
                .await?;
                return Ok(());
            }
            let effective_rp = requested_rp.unwrap_or_else(|| request_hostname.clone());
            let challenge = state
                .client
                .approval_broker()
                .issue_passkey_challenge_for_rp(card_id, Some(effective_rp), None);
            let allow_credential_ids: Vec<String> = state
                .client
                .approval_broker()
                .list_passkeys()
                .into_iter()
                .filter(|p| p.rp_id == challenge.rp_id)
                .map(|p| p.credential_id)
                .collect();
            let payload = serde_json::json!({
                "ok": true,
                "challenge_id": challenge.challenge_id,
                "challenge_b64url": challenge.challenge_b64url,
                "rp_id": challenge.rp_id,
                "card_id": challenge.card_id,
                "expires_at_ms": challenge.expires_at_ms,
                "allow_credential_ids": allow_credential_ids,
            });
            write_http(
                &mut stream,
                200,
                "OK",
                "application/json",
                serde_json::to_string(&payload)?.as_bytes(),
            )
            .await?;
        }
        ("POST", "/api/input") => {
            if let Err(err) = state.client.verify_operator_lineage() {
                let payload = serde_json::json!({
                    "ok": false,
                    "code": err.code(),
                    "error": err.to_string(),
                });
                write_http(
                    &mut stream,
                    403,
                    "Forbidden",
                    "application/json",
                    serde_json::to_string(&payload)?.as_bytes(),
                )
                .await?;
                return Ok(());
            }
            let (policy_paused, _) = state.client.policy().is_paused();
            let is_paused = state.paused.load(Ordering::Acquire) || policy_paused;
            if !is_paused {
                write_http(
                    &mut stream,
                    409,
                    "Conflict",
                    "application/json",
                    br#"{"ok":false,"code":"TAKEOVER_REQUIRED","message":"Pause AI / activate Human Takeover before sending interactive mirror input"}"#,
                )
                .await?;
                return Ok(());
            }
            let Ok(v) = serde_json::from_slice::<Value>(&body) else {
                write_http(
                    &mut stream,
                    400,
                    "Bad Request",
                    "application/json",
                    br#"{"ok":false,"error":"invalid JSON body"}"#,
                )
                .await?;
                return Ok(());
            };
            let action = v
                .get("action")
                .and_then(Value::as_str)
                .map(|s| s.trim().to_ascii_lowercase())
                .unwrap_or_default();
            let coord_space = v
                .get("coord_space")
                .and_then(Value::as_str)
                .map(|s| s.trim().to_ascii_lowercase())
                .unwrap_or_else(|| "point".to_string());
            let (width_pt, height_pt) = resolve_device_point_dimensions(&state.client).await;
            let backend = state.client.backend();

            // Dispatch concrete Human Takeover input directly to `client.backend()`.
            let dispatch_result: Result<Value, (u16, &'static str, String)> = match action.as_str()
            {
                "tap" => {
                    let coords = v
                        .get("x")
                        .and_then(Value::as_f64)
                        .zip(v.get("y").and_then(Value::as_f64))
                        .ok_or_else(|| {
                            (
                                400,
                                "Bad Request",
                                "missing numeric 'x' and 'y'".to_string(),
                            )
                        })
                        .and_then(|(x, y)| {
                            coord_to_hid(x, y, &coord_space, width_pt, height_pt)
                                .map_err(|e| (400, "Bad Request", e))
                        });
                    match coords {
                        Ok((hx, hy)) => backend
                            .tap(hx, hy)
                            .await
                            .map(|()| serde_json::json!({ "ok": true, "action": "tap", "hx": hx, "hy": hy }))
                            .map_err(|e| (500, "Internal Server Error", e.to_string())),
                        Err(e) => Err(e),
                    }
                }
                "double_tap" => {
                    let coords = v
                        .get("x")
                        .and_then(Value::as_f64)
                        .zip(v.get("y").and_then(Value::as_f64))
                        .ok_or_else(|| {
                            (
                                400,
                                "Bad Request",
                                "missing numeric 'x' and 'y'".to_string(),
                            )
                        })
                        .and_then(|(x, y)| {
                            coord_to_hid(x, y, &coord_space, width_pt, height_pt)
                                .map_err(|e| (400, "Bad Request", e))
                        });
                    match coords {
                        Ok((hx, hy)) => backend
                            .double_tap(hx, hy)
                            .await
                            .map(|()| serde_json::json!({ "ok": true, "action": "double_tap", "hx": hx, "hy": hy }))
                            .map_err(|e| (500, "Internal Server Error", e.to_string())),
                        Err(e) => Err(e),
                    }
                }
                "long_press" => {
                    let hold = v
                        .get("duration")
                        .or_else(|| v.get("hold"))
                        .and_then(Value::as_f64)
                        .unwrap_or(0.6)
                        .clamp(0.1, 10.0);
                    let coords = v
                        .get("x")
                        .and_then(Value::as_f64)
                        .zip(v.get("y").and_then(Value::as_f64))
                        .ok_or_else(|| {
                            (
                                400,
                                "Bad Request",
                                "missing numeric 'x' and 'y'".to_string(),
                            )
                        })
                        .and_then(|(x, y)| {
                            coord_to_hid(x, y, &coord_space, width_pt, height_pt)
                                .map_err(|e| (400, "Bad Request", e))
                        });
                    match coords {
                        Ok((hx, hy)) => backend
                            .long_press(hx, hy, hold)
                            .await
                            .map(|()| serde_json::json!({ "ok": true, "action": "long_press", "hx": hx, "hy": hy, "duration": hold }))
                            .map_err(|e| (500, "Internal Server Error", e.to_string())),
                        Err(e) => Err(e),
                    }
                }
                "drag" | "swipe" => {
                    let duration = v
                        .get("duration")
                        .and_then(Value::as_f64)
                        .unwrap_or(0.25)
                        .clamp(0.05, 5.0);
                    let steps = v
                        .get("steps")
                        .and_then(Value::as_u64)
                        .unwrap_or(12)
                        .clamp(2, 60) as usize;
                    let p1 = v
                        .get("x")
                        .and_then(Value::as_f64)
                        .zip(v.get("y").and_then(Value::as_f64))
                        .ok_or_else(|| {
                            (
                                400,
                                "Bad Request",
                                "missing numeric 'x' and 'y'".to_string(),
                            )
                        })
                        .and_then(|(x, y)| {
                            coord_to_hid(x, y, &coord_space, width_pt, height_pt)
                                .map_err(|e| (400, "Bad Request", e))
                        });
                    let p2 = v
                        .get("x2")
                        .and_then(Value::as_f64)
                        .zip(v.get("y2").and_then(Value::as_f64))
                        .ok_or_else(|| {
                            (
                                400,
                                "Bad Request",
                                "missing numeric 'x2' and 'y2'".to_string(),
                            )
                        })
                        .and_then(|(x2, y2)| {
                            coord_to_hid(x2, y2, &coord_space, width_pt, height_pt)
                                .map_err(|e| (400, "Bad Request", e))
                        });
                    match (p1, p2) {
                        (Ok((x1, y1)), Ok((x2, y2))) => backend
                            .drag(x1, y1, x2, y2, duration, steps)
                            .await
                            .map(|()| serde_json::json!({ "ok": true, "action": "drag", "x1": x1, "y1": y1, "x2": x2, "y2": y2 }))
                            .map_err(|e| (500, "Internal Server Error", e.to_string())),
                        (Err(e), _) | (_, Err(e)) => Err(e),
                    }
                }
                "scroll" => {
                    let dir = v
                        .get("direction")
                        .and_then(Value::as_str)
                        .map(|s| s.trim().to_ascii_lowercase())
                        .unwrap_or_else(|| "down".to_string());
                    let center_res: Result<(u16, u16), (u16, &'static str, String)> =
                        match (v.get("x"), v.get("y")) {
                            (None, None) => Ok((32767, 32767)),
                            (Some(xv), Some(yv)) => match (xv.as_f64(), yv.as_f64()) {
                                (Some(x), Some(y)) => {
                                    coord_to_hid(x, y, &coord_space, width_pt, height_pt)
                                        .map_err(|e| (400, "Bad Request", e))
                                }
                                _ => Err((
                                    400,
                                    "Bad Request",
                                    "scroll x and y must be finite numbers".into(),
                                )),
                            },
                            _ => Err((
                                400,
                                "Bad Request",
                                "scroll requires both x and y when specifying coordinates".into(),
                            )),
                        };
                    match center_res {
                        Err(e) => Err(e),
                        Ok((cx, cy)) => {
                            let delta = 12000i32;
                            let (x1, y1, x2, y2) = match dir.as_str() {
                                "up" => (
                                    cx,
                                    (i32::from(cy) - delta).clamp(1000, 64535) as u16,
                                    cx,
                                    (i32::from(cy) + delta).clamp(1000, 64535) as u16,
                                ),
                                "down" => (
                                    cx,
                                    (i32::from(cy) + delta).clamp(1000, 64535) as u16,
                                    cx,
                                    (i32::from(cy) - delta).clamp(1000, 64535) as u16,
                                ),
                                "left" => (
                                    (i32::from(cx) - delta).clamp(1000, 64535) as u16,
                                    cy,
                                    (i32::from(cx) + delta).clamp(1000, 64535) as u16,
                                    cy,
                                ),
                                "right" => (
                                    (i32::from(cx) + delta).clamp(1000, 64535) as u16,
                                    cy,
                                    (i32::from(cx) - delta).clamp(1000, 64535) as u16,
                                    cy,
                                ),
                                other => {
                                    let payload = serde_json::json!({
                                        "ok": false,
                                        "error": format!("unsupported scroll direction {other:?}; expected up, down, left, or right")
                                    });
                                    write_http(
                                        &mut stream,
                                        400,
                                        "Bad Request",
                                        "application/json",
                                        serde_json::to_string(&payload)?.as_bytes(),
                                    )
                                    .await?;
                                    return Ok(());
                                }
                            };
                            backend
                                .drag(x1, y1, x2, y2, 0.22, 10)
                                .await
                                .map(|()| serde_json::json!({ "ok": true, "action": "scroll", "direction": dir }))
                                .map_err(|e| (500, "Internal Server Error", e.to_string()))
                        }
                    }
                }
                "type_text" => {
                    let text = v.get("text").and_then(Value::as_str).unwrap_or_default();
                    if text.is_empty() {
                        Err((400, "Bad Request", "missing non-empty 'text'".to_string()))
                    } else {
                        let clear = v.get("clear").and_then(Value::as_bool).unwrap_or(false);
                        let submit = v.get("submit").and_then(Value::as_bool).unwrap_or(false);
                        let method = v
                            .get("type_method")
                            .and_then(Value::as_str)
                            .unwrap_or("hid");
                        backend
                            .type_text(text, method, clear, submit)
                            .await
                            .map(|used| serde_json::json!({ "ok": true, "action": "type_text", "method": used }))
                            .map_err(|e| (500, "Internal Server Error", e.to_string()))
                    }
                }
                "press_key" => {
                    let key = v
                        .get("key")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .unwrap_or_default();
                    if key.is_empty() {
                        Err((400, "Bad Request", "missing non-empty 'key'".to_string()))
                    } else {
                        let count = v
                            .get("count")
                            .and_then(Value::as_u64)
                            .unwrap_or(1)
                            .clamp(1, 20) as usize;
                        backend
                            .press_key(key, count)
                            .await
                            .map(|()| serde_json::json!({ "ok": true, "action": "press_key", "key": key, "count": count }))
                            .map_err(|e| (500, "Internal Server Error", e.to_string()))
                    }
                }
                "home" | "lock" | "press_button" => {
                    let btn_res = if action == "home" {
                        Ok(HardwareButton::Home)
                    } else if action == "lock" {
                        Ok(HardwareButton::Lock)
                    } else {
                        let raw = v.get("button").and_then(Value::as_str).unwrap_or_default();
                        HardwareButton::parse(raw).map_err(|e| (400, "Bad Request", e.to_string()))
                    };
                    match btn_res {
                        Ok(btn) => {
                            let hold_ms = v
                                .get("hold_ms")
                                .and_then(Value::as_u64)
                                .unwrap_or_else(|| btn.default_press_ms())
                                .clamp(20, 5000);
                            backend
                                .press_button(btn, hold_ms)
                                .await
                                .map(|()| serde_json::json!({ "ok": true, "action": "press_button", "button": format!("{btn:?}"), "hold_ms": hold_ms }))
                                .map_err(|e| (500, "Internal Server Error", e.to_string()))
                        }
                        Err(e) => Err(e),
                    }
                }
                other => Err((
                    400,
                    "Bad Request",
                    format!(
                        "unsupported takeover input action {other:?}; expected tap, double_tap, long_press, drag, swipe, scroll, type_text, press_key, press_button, home, or lock"
                    ),
                )),
            };
            match dispatch_result {
                Ok(payload) => {
                    write_http(
                        &mut stream,
                        200,
                        "OK",
                        "application/json",
                        serde_json::to_string(&payload)?.as_bytes(),
                    )
                    .await?;
                }
                Err((status, reason, msg)) => {
                    let payload = serde_json::json!({
                        "ok": false,
                        "error": msg,
                    });
                    write_http(
                        &mut stream,
                        status,
                        reason,
                        "application/json",
                        serde_json::to_string(&payload)?.as_bytes(),
                    )
                    .await?;
                }
            }
        }
        ("POST", "/api/video/ack") => {
            let Ok(v) = serde_json::from_slice::<Value>(&body) else {
                write_http(
                    &mut stream,
                    400,
                    "Bad Request",
                    "application/json",
                    br#"{"ok":false,"error":"invalid JSON body"}"#,
                )
                .await?;
                return Ok(());
            };
            let target_bp = state.resolve_viewer_backpressure(
                v.get("viewer_id")
                    .or_else(|| v.get("viewer"))
                    .and_then(Value::as_str),
            );
            if let Some(total) = v.get("bytes_acked").and_then(|x| x.as_u64()) {
                target_bp.ack_total(total);
            } else if let Some(delta) = v.get("bytes").and_then(|x| x.as_u64()) {
                target_bp.ack_delta(delta);
            } else {
                write_http(
                    &mut stream,
                    400,
                    "Bad Request",
                    "application/json",
                    br#"{"ok":false,"error":"expected 'bytes' or 'bytes_acked' integer"}"#,
                )
                .await?;
                return Ok(());
            }
            let mut snap = target_bp.snapshot();
            if let Some(obj) = snap.as_object_mut() {
                obj.insert("ok".into(), Value::Bool(true));
            }
            write_http(
                &mut stream,
                200,
                "OK",
                "application/json",
                serde_json::to_string(&snap)?.as_bytes(),
            )
            .await?;
        }
        ("POST", "/api/say") => {
            let Ok(v) = serde_json::from_slice::<Value>(&body) else {
                write_http(
                    &mut stream,
                    400,
                    "Bad Request",
                    "application/json",
                    br#"{"ok":false,"error":"invalid JSON body"}"#,
                )
                .await?;
                return Ok(());
            };
            let text = v
                .get("text")
                .or_else(|| v.get("message"))
                .and_then(|x| x.as_str())
                .map(str::trim)
                .unwrap_or_default();
            if text.is_empty() {
                write_http(
                    &mut stream,
                    400,
                    "Bad Request",
                    "application/json",
                    br#"{"ok":false,"error":"missing non-empty 'text'"}"#,
                )
                .await?;
                return Ok(());
            }
            let sender = v
                .get("author")
                .or_else(|| v.get("sender"))
                .and_then(|x| x.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let msg = match sender {
                Some(author) => state.client.steering().say_from(author, text),
                None => state.client.steering().say(text),
            };
            let payload = serde_json::json!({
                "ok": true,
                "message": msg,
                "pending": state.client.steering().pending_count(),
            });
            write_http(
                &mut stream,
                200,
                "OK",
                "application/json",
                serde_json::to_string(&payload)?.as_bytes(),
            )
            .await?;
        }
        ("GET", "/api/say/drain") => {
            let messages = state.client.steering().drain_said();
            let payload = serde_json::json!({
                "ok": true,
                "count": messages.len(),
                "messages": messages,
            });
            write_http(
                &mut stream,
                200,
                "OK",
                "application/json",
                serde_json::to_string(&payload)?.as_bytes(),
            )
            .await?;
        }
        ("GET", "/api/approvals") => {
            let mut pending = state.client.approval_broker().list_pending();
            if !token_valid {
                if let Some(ref bound_card_id) = scoped_card_id {
                    pending.retain(|c| c.card_id == *bound_card_id);
                } else {
                    pending.clear();
                }
            }
            let payload = serde_json::json!({
                "ok": true,
                "pending_count": pending.len(),
                "pending": pending,
                "approvals": pending,
            });
            write_http(
                &mut stream,
                200,
                "OK",
                "application/json",
                serde_json::to_string(&payload)?.as_bytes(),
            )
            .await?;
        }
        ("POST", "/api/approvals") => {
            let Ok(v) = serde_json::from_slice::<Value>(&body) else {
                write_http(
                    &mut stream,
                    400,
                    "Bad Request",
                    "application/json",
                    br#"{"ok":false,"error":"invalid JSON body"}"#,
                )
                .await?;
                return Ok(());
            };
            let session_id = v
                .get("session_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("mirror");
            let device_id = v
                .get("device_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("default");
            let lease_id = v
                .get("lease_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("mirror-lease");
            let tool = v
                .get("tool")
                .or_else(|| v.get("title"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("act");
            let args = v
                .get("args")
                .cloned()
                .unwrap_or_else(|| serde_json::json!({}));
            let summary = v
                .get("summary")
                .or_else(|| v.get("description"))
                .or_else(|| v.get("title"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("Confirm Action");
            let ttl_secs = v.get("ttl_secs").and_then(Value::as_u64);
            let requires_passkey = v
                .get("requires_passkey")
                .and_then(Value::as_bool)
                .unwrap_or(false);

            let card = state.client.approval_broker().request_approval(
                session_id,
                device_id,
                lease_id,
                tool,
                &args,
                summary,
                ttl_secs,
                requires_passkey,
            );
            let payload = serde_json::json!({
                "ok": true,
                "approval": card,
            });
            write_http(
                &mut stream,
                200,
                "OK",
                "application/json",
                serde_json::to_string(&payload)?.as_bytes(),
            )
            .await?;
        }
        ("POST", "/api/approvals/decide") => {
            let Ok(v) = serde_json::from_slice::<Value>(&body) else {
                write_http(
                    &mut stream,
                    400,
                    "Bad Request",
                    "application/json",
                    br#"{"ok":false,"error":"invalid JSON body"}"#,
                )
                .await?;
                return Ok(());
            };
            let Some(id) = v
                .get("card_id")
                .or_else(|| v.get("id"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            else {
                write_http(
                    &mut stream,
                    400,
                    "Bad Request",
                    "application/json",
                    br#"{"ok":false,"error":"missing approval 'card_id' or 'id'"}"#,
                )
                .await?;
                return Ok(());
            };
            let decision = if let Some(dec) = v.get("decision").and_then(Value::as_str) {
                match dec.trim().to_ascii_lowercase().as_str() {
                    "allow_once" | "approve" | "approved" | "allow" | "yes" => {
                        ApprovalDecisionKind::AllowOnce
                    }
                    "allow_task" => ApprovalDecisionKind::AllowTask,
                    "allow_always" => ApprovalDecisionKind::AllowAlways,
                    "deny" | "reject" | "rejected" | "no" => ApprovalDecisionKind::Deny,
                    "take_over" | "takeover" => ApprovalDecisionKind::TakeOver,
                    _ => {
                        write_http(
                            &mut stream,
                            400,
                            "Bad Request",
                            "application/json",
                            br#"{"ok":false,"error":"decision must be allow_once, allow_task, allow_always, deny, or take_over"}"#,
                        )
                        .await?;
                        return Ok(());
                    }
                }
            } else if let Some(b) = v.get("approved").and_then(Value::as_bool) {
                if b {
                    ApprovalDecisionKind::AllowOnce
                } else {
                    ApprovalDecisionKind::Deny
                }
            } else {
                write_http(
                    &mut stream,
                    400,
                    "Bad Request",
                    "application/json",
                    br#"{"ok":false,"error":"missing 'approved' bool or 'decision' string"}"#,
                )
                .await?;
                return Ok(());
            };
            let decided_by = v
                .get("decided_by")
                .or_else(|| v.get("operator"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("mirror-operator");
            let passkey_assertion: Option<PasskeyAssertion> = match v.get("passkey_assertion") {
                Some(raw) if !raw.is_null() => match serde_json::from_value(raw.clone()) {
                    Ok(a) => Some(a),
                    Err(e) => {
                        let payload = serde_json::json!({
                            "ok": false,
                            "error": format!("invalid passkey_assertion: {e}"),
                        });
                        write_http(
                            &mut stream,
                            400,
                            "Bad Request",
                            "application/json",
                            serde_json::to_string(&payload)?.as_bytes(),
                        )
                        .await?;
                        return Ok(());
                    }
                },
                _ => None,
            };

            if !token_valid {
                let Some(ref bound_card_id) = scoped_card_id else {
                    write_http(
                        &mut stream,
                        401,
                        "Unauthorized",
                        "application/json",
                        br#"{"ok":false,"error":"missing or invalid mirror auth token"}"#,
                    )
                    .await?;
                    return Ok(());
                };
                if id != bound_card_id.as_str() {
                    write_http(
                        &mut stream,
                        403,
                        "Forbidden",
                        "application/json",
                        br#"{"ok":false,"code":"SCOPED_CARD_MISMATCH","error":"Card-scoped approval session may only decide its bound card_id"}"#,
                    )
                    .await?;
                    return Ok(());
                }
            }

            if is_remote_request || !token_valid {
                if let Err(err) = state.client.verify_operator_lineage() {
                    let payload = serde_json::json!({
                        "ok": false,
                        "code": err.code(),
                        "error": err.to_string(),
                    });
                    write_http(
                        &mut stream,
                        403,
                        "Forbidden",
                        "application/json",
                        serde_json::to_string(&payload)?.as_bytes(),
                    )
                    .await?;
                    return Ok(());
                }
                let Some(ref assertion) = passkey_assertion else {
                    write_http(
                        &mut stream,
                        403,
                        "Forbidden",
                        "application/json",
                        br#"{"ok":false,"code":"REMOTE_PASSKEY_REQUIRED","error":"Non-loopback remote approval requires a cryptographically verified WebAuthn ES256 passkey assertion"}"#,
                    )
                    .await?;
                    return Ok(());
                };
                match state
                    .client
                    .approval_broker()
                    .get_passkey_challenge(&assertion.challenge_id)
                {
                    Some(ch) if ch.rp_id.eq_ignore_ascii_case(&request_hostname) => {}
                    Some(_) => {
                        write_http(
                            &mut stream,
                            403,
                            "Forbidden",
                            "application/json",
                            br#"{"ok":false,"code":"PASSKEY_RP_ID_MISMATCH","error":"Remote passkey assertion challenge rp_id does not match request Host hostname"}"#,
                        )
                        .await?;
                        return Ok(());
                    }
                    None => {
                        write_http(
                            &mut stream,
                            403,
                            "Forbidden",
                            "application/json",
                            br#"{"ok":false,"code":"PASSKEY_CHALLENGE_UNKNOWN","error":"Unknown remote passkey challenge_id"}"#,
                        )
                        .await?;
                        return Ok(());
                    }
                }
            }

            match state.client.decide_approval_operator(
                id,
                decision,
                decided_by,
                passkey_assertion.as_ref(),
            ) {
                Ok(card) => {
                    if decision == ApprovalDecisionKind::TakeOver {
                        state.paused.store(true, Ordering::Release);
                        state.client.takeover_guard().on_takeover();
                        let _ = state
                            .client
                            .pause(Some("web-mirror approval card takeover".into()))
                            .await;
                    }
                    let payload = serde_json::json!({
                        "ok": true,
                        "approval": card,
                    });
                    write_http(
                        &mut stream,
                        200,
                        "OK",
                        "application/json",
                        serde_json::to_string(&payload)?.as_bytes(),
                    )
                    .await?;
                }
                Err(err) => {
                    let (status, reason) = match err.code() {
                        "APPROVAL_NOT_FOUND" => (404, "Not Found"),
                        "APPROVAL_EXPIRED" | "APPROVAL_ALREADY_DECIDED" => (409, "Conflict"),
                        "SELF_APPROVAL_BLOCKED"
                        | "SELF_APPROVAL_STORE_MISSING"
                        | "SELF_APPROVAL_STORE_CORRUPT"
                        | "UID_NOT_AUTHORIZED" => (403, "Forbidden"),
                        code if code.starts_with("PASSKEY_") => (403, "Forbidden"),
                        _ => (400, "Bad Request"),
                    };
                    let payload = serde_json::json!({
                        "ok": false,
                        "code": err.code(),
                        "error": err.to_string(),
                    });
                    write_http(
                        &mut stream,
                        status,
                        reason,
                        "application/json",
                        serde_json::to_string(&payload)?.as_bytes(),
                    )
                    .await?;
                }
            }
        }
        ("POST", "/api/pause") => {
            state.paused.store(true, Ordering::Release);
            let epoch = state.client.takeover_guard().on_takeover();
            match state
                .client
                .pause(Some("web-mirror one-click takeover".into()))
                .await
            {
                Ok(res) => {
                    let payload = serde_json::json!({
                        "ok": true,
                        "paused": true,
                        "takeover": true,
                        "observation_epoch": epoch,
                        "device_response": res,
                    });
                    write_http(
                        &mut stream,
                        200,
                        "OK",
                        "application/json",
                        serde_json::to_string(&payload)?.as_bytes(),
                    )
                    .await?;
                }
                Err(err) => {
                    let payload = serde_json::json!({
                        "ok": false,
                        "paused": true,
                        "takeover": true,
                        "observation_epoch": epoch,
                        "error": err.to_string(),
                    });
                    write_http(
                        &mut stream,
                        500,
                        "Internal Server Error",
                        "application/json",
                        serde_json::to_string(&payload)?.as_bytes(),
                    )
                    .await?;
                }
            }
        }
        ("POST", "/api/resume") => match state.client.resume_local_operator().await {
            Ok(res) => {
                state.paused.store(false, Ordering::Release);
                let epoch = state.client.takeover_guard().epoch();
                let payload = serde_json::json!({
                    "ok": true,
                    "paused": false,
                    "observation_epoch": epoch,
                    "requires_fresh_observe": true,
                    "device_response": res,
                });
                write_http(
                    &mut stream,
                    200,
                    "OK",
                    "application/json",
                    serde_json::to_string(&payload)?.as_bytes(),
                )
                .await?;
            }
            Err(err) => {
                let payload = serde_json::json!({
                    "ok": false,
                    "code": err.code(),
                    "error": err.to_string(),
                });
                write_http(
                    &mut stream,
                    403,
                    "Forbidden",
                    "application/json",
                    serde_json::to_string(&payload)?.as_bytes(),
                )
                .await?;
            }
        },
        ("POST", "/api/curtain") => {
            let active = if let Ok(v) = serde_json::from_slice::<Value>(&body) {
                if let Some(explicit) = v.get("active").and_then(|x| x.as_bool()) {
                    state.curtain.set(explicit);
                    explicit
                } else {
                    state.curtain.toggle()
                }
            } else {
                state.curtain.toggle()
            };
            let payload = serde_json::json!({
                "ok": true,
                "curtain_active": active,
            });
            write_http(
                &mut stream,
                200,
                "OK",
                "application/json",
                serde_json::to_string(&payload)?.as_bytes(),
            )
            .await?;
        }
        ("GET", "/stream") => {
            let Some(key) = ws_key else {
                write_http(
                    &mut stream,
                    400,
                    "Bad Request",
                    "application/json",
                    br#"{"ok":false,"error":"missing Sec-WebSocket-Key"}"#,
                )
                .await?;
                return Ok(());
            };
            let force_jpeg =
                extract_query_param(query, "mode").is_some_and(|m| m.eq_ignore_ascii_case("jpeg"));
            let viewer_id = extract_query_param(query, "viewer")
                .map(str::trim)
                .filter(|s| !s.is_empty() && s.len() <= 64)
                .map(ToString::to_string);
            let accept = compute_ws_accept_key(&key);
            let resp = format!(
                "HTTP/1.1 101 Switching Protocols\r\n\
                 Upgrade: websocket\r\n\
                 Connection: Upgrade\r\n\
                 Sec-WebSocket-Accept: {accept}\r\n\r\n"
            );
            stream.write_all(resp.as_bytes()).await?;
            stream.flush().await?;
            stream_pfws_frames(stream, state, force_jpeg, viewer_id).await?;
        }
        _ => {
            write_http(
                &mut stream,
                404,
                "Not Found",
                "application/json",
                br#"{"ok":false,"error":"not found"}"#,
            )
            .await?;
        }
    }
    Ok(())
}

async fn stream_pfws_frames(
    mut stream: TcpStream,
    state: Arc<MirrorState>,
    force_jpeg: bool,
    viewer_id: Option<String>,
) -> Result<()> {
    state.active_clients.fetch_add(1, Ordering::Relaxed);
    let bp = state.resolve_viewer_backpressure(viewer_id.as_deref());
    let result = async {
        // 1. Prefer zero-copy live HEVC Annex-B broadcast from CoreDevice `DisplayService`
        //    with true IDR keyframe gating and GOP-coherent P-frame backpressure shedding!
        if !force_jpeg
            && let Ok(Some((initial_keyframe, mut rx))) = state.client.subscribe_hevc_stream().await
        {
            let mut needs_keyframe = true;
            if let Some(kf) = initial_keyframe {
                let seq = state.seq.fetch_add(1, Ordering::Relaxed) + 1;
                let paused = state.paused.load(Ordering::Acquire);
                let frame = state
                    .curtain
                    .gate_hevc_frame(paused, true, seq, &kf.annex_b);
                if write_ws_binary_frame(&mut stream, &frame).await.is_err() {
                    return Ok(());
                }
                bp.record_sent(frame.len() as u64);
                needs_keyframe = false;
            }
            loop {
                match rx.recv().await {
                    Ok(hevc) => {
                        if needs_keyframe && !hevc.is_keyframe {
                            continue;
                        }
                        if !hevc.is_keyframe && bp.should_drop_pframe() {
                            bp.record_dropped_pframe();
                            // Shed remaining P-frames in this GOP until the next IDR keyframe
                            // so WebCodecs never decodes against a missing reference frame.
                            needs_keyframe = true;
                            continue;
                        }
                        let seq = state.seq.fetch_add(1, Ordering::Relaxed) + 1;
                        let paused = state.paused.load(Ordering::Acquire);
                        let curtain_active = state.curtain.is_active();
                        let frame = state.curtain.gate_hevc_frame(
                            paused,
                            hevc.is_keyframe,
                            seq,
                            &hevc.annex_b,
                        );
                        if write_ws_binary_frame(&mut stream, &frame).await.is_err() {
                            return Ok(());
                        }
                        bp.record_sent(frame.len() as u64);
                        // If curtain was active, require a fresh IDR keyframe once uncurtained.
                        needs_keyframe = curtain_active;
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {
                        bp.record_dropped_pframe();
                        needs_keyframe = true;
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => {
                        break;
                    }
                }
            }
        }

        // 2. Fallback: zero-disk-write in-memory fast JPEG stream (`fast_screenshot_jpeg`),
        //    never polluting `<runtime_dir>/screenshots/obs-<uuid>.png`.
        loop {
            let seq = state.seq.fetch_add(1, Ordering::Relaxed) + 1;
            let is_keyframe = seq == 1 || seq.is_multiple_of(30);
            if !is_keyframe && bp.should_drop_pframe() {
                bp.record_dropped_pframe();
                tokio::time::sleep(state.frame_interval).await;
                continue;
            }
            let paused = state.paused.load(Ordering::Acquire);
            let frame = if state.curtain.is_active() {
                state.curtain.gate_frame(paused, seq, &[])
            } else {
                let raw = capture_mirror_frame_bytes(&state.client).await;
                state.curtain.gate_frame(paused, seq, &raw)
            };
            if write_ws_binary_frame(&mut stream, &frame).await.is_err() {
                break;
            }
            bp.record_sent(frame.len() as u64);
            tokio::time::sleep(state.frame_interval).await;
        }
        Ok(())
    }
    .await;
    state.remove_viewer_backpressure(viewer_id.as_deref());
    state.active_clients.fetch_sub(1, Ordering::Relaxed);
    result
}

async fn capture_mirror_frame_bytes(client: &PhoneClient) -> Vec<u8> {
    client
        .fast_screenshot_jpeg(720, 75)
        .await
        .unwrap_or_default()
}

async fn write_http(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    content_type: &str,
    body: &[u8],
) -> std::io::Result<()> {
    write_http_with_cookie(stream, status, reason, content_type, None, body).await
}

async fn write_http_with_cookie(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    content_type: &str,
    set_cookie: Option<&str>,
    body: &[u8],
) -> std::io::Result<()> {
    let cookie_line = match set_cookie {
        Some(cookie) => format!("Set-Cookie: {cookie}\r\n"),
        None => String::new(),
    };
    let header = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {}\r\n\
         {cookie_line}\
         Cache-Control: no-store\r\n\
         Connection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes()).await?;
    stream.write_all(body).await?;
    stream.flush().await
}

/// Write a single unmasked server->client RFC 6455 binary WebSocket frame (opcode `0x2`).
async fn write_ws_binary_frame(stream: &mut TcpStream, payload: &[u8]) -> std::io::Result<()> {
    let mut header = Vec::with_capacity(10);
    header.push(0x82u8); // FIN=1, opcode=2 (binary)
    let len = payload.len();
    if len <= 125 {
        header.push(len as u8);
    } else if len <= 65535 {
        header.push(126u8);
        header.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        header.push(127u8);
        header.extend_from_slice(&(len as u64).to_be_bytes());
    }
    stream.write_all(&header).await?;
    stream.write_all(payload).await?;
    stream.flush().await
}

/// Compute RFC 6455 `Sec-WebSocket-Accept` from `Sec-WebSocket-Key`.
pub fn compute_ws_accept_key(key: &str) -> String {
    const GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
    let mut input = Vec::with_capacity(key.len() + GUID.len());
    input.extend_from_slice(key.trim().as_bytes());
    input.extend_from_slice(GUID.as_bytes());
    let digest = sha1_digest(&input);
    B64.encode(digest)
}

/// Pure safe Rust SHA-1 (FIPS 180-4) used exclusively for the RFC 6455 WebSocket handshake.
fn sha1_digest(data: &[u8]) -> [u8; 20] {
    let mut h0: u32 = 0x6745_2301;
    let mut h1: u32 = 0xEFCD_AB89;
    let mut h2: u32 = 0x98BA_DCFE;
    let mut h3: u32 = 0x1032_5476;
    let mut h4: u32 = 0xC3D2_E1F0;

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = data.to_vec();
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    // `msg` is padded to a multiple of 64 above, so the remainder is empty.
    for chunk in msg.as_chunks::<64>().0 {
        let mut w = [0u32; 80];
        for (i, word) in w.iter_mut().take(16).enumerate() {
            let off = i * 4;
            *word =
                u32::from_be_bytes([chunk[off], chunk[off + 1], chunk[off + 2], chunk[off + 3]]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }

        let (mut a, mut b, mut c, mut d, mut e) = (h0, h1, h2, h3, h4);
        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5A82_7999u32),
                20..=39 => (b ^ c ^ d, 0x6ED9_EBA1u32),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDC),
                _ => (b ^ c ^ d, 0xCA62_C1D6),
            };
            let temp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }
        h0 = h0.wrapping_add(a);
        h1 = h1.wrapping_add(b);
        h2 = h2.wrapping_add(c);
        h3 = h3.wrapping_add(d);
        h4 = h4.wrapping_add(e);
    }

    let mut out = [0u8; 20];
    out[0..4].copy_from_slice(&h0.to_be_bytes());
    out[4..8].copy_from_slice(&h1.to_be_bytes());
    out[8..12].copy_from_slice(&h2.to_be_bytes());
    out[12..16].copy_from_slice(&h3.to_be_bytes());
    out[16..20].copy_from_slice(&h4.to_be_bytes());
    out
}

fn build_studio_selector(el: &agent_iphone_core::UiElement) -> String {
    if let Some(ref id) = el.identifier {
        let trimmed = id.trim();
        if !trimmed.is_empty() {
            return format!("id={trimmed}");
        }
    }
    let label = el.label.trim();
    if !label.is_empty() && !label.eq_ignore_ascii_case("ICON") {
        let safe = label.replace('"', "\\\"");
        return format!("label=\"{safe}\"");
    }
    el.ref_id.clone()
}

fn is_safe_single_segment(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 160
        && !s.contains('/')
        && !s.contains('\\')
        && !s.contains("..")
        && !s.contains('\0')
        && s != "."
}

fn session_jsonl_path(dir: &Path) -> Option<PathBuf> {
    let traj = dir.join("trajectory.jsonl");
    if traj.is_file() {
        return Some(traj);
    }
    let steps = dir.join("steps.jsonl");
    if steps.is_file() {
        return Some(steps);
    }
    None
}

fn resolve_attached_trajectory_session_dir(
    base: &Path,
    requested_session: Option<&str>,
) -> Option<(PathBuf, Vec<String>)> {
    if !base.is_dir() {
        return None;
    }
    if session_jsonl_path(base).is_some() || base.join("manifest.json").is_file() {
        let name = base
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("session")
            .to_string();
        return Some((base.to_path_buf(), vec![name]));
    }
    let mut sessions = Vec::new();
    if let Ok(entries) = std::fs::read_dir(base) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir()
                && !p.is_symlink()
                && (session_jsonl_path(&p).is_some() || p.join("manifest.json").is_file())
                && let Some(name) = entry.file_name().to_str()
                && is_safe_single_segment(name)
            {
                sessions.push(name.to_string());
            }
        }
    }
    sessions.sort();
    sessions.reverse();
    if sessions.is_empty() {
        return None;
    }
    let chosen = requested_session
        .map(str::trim)
        .filter(|s| is_safe_single_segment(s) && sessions.iter().any(|x| x == s))
        .unwrap_or(sessions[0].as_str());
    Some((base.join(chosen), sessions))
}

fn extract_step_artifact_name(step: &Value) -> Option<String> {
    let candidates = [
        step.get("screenshot_artifact").and_then(Value::as_str),
        step.get("artifact").and_then(Value::as_str),
        step.get("artifacts")
            .and_then(Value::as_array)
            .and_then(|arr| arr.first())
            .and_then(|item| {
                item.as_str()
                    .or_else(|| item.get("path").and_then(Value::as_str))
                    .or_else(|| item.get("file").and_then(Value::as_str))
            }),
    ];
    for raw in candidates.into_iter().flatten() {
        let file_name = Path::new(raw)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(raw);
        let lower = file_name.to_ascii_lowercase();
        if is_safe_single_segment(file_name)
            && (lower.ends_with(".png") || lower.ends_with(".jpg") || lower.ends_with(".jpeg"))
        {
            return Some(file_name.to_string());
        }
    }
    None
}

fn load_studio_trajectory_payload(
    base: Option<&Path>,
    requested_session: Option<&str>,
    curtain_active: bool,
) -> Value {
    let Some(base_dir) = base else {
        return serde_json::json!({
            "ok": true,
            "attached": false,
            "curtain_active": curtain_active,
            "sessions": [],
            "step_count": 0,
            "steps": [],
        });
    };
    let Some((session_dir, sessions)) =
        resolve_attached_trajectory_session_dir(base_dir, requested_session)
    else {
        return serde_json::json!({
            "ok": true,
            "attached": false,
            "curtain_active": curtain_active,
            "sessions": [],
            "step_count": 0,
            "steps": [],
        });
    };
    let active_session = session_dir
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("session")
        .to_string();
    if curtain_active {
        return serde_json::json!({
            "ok": true,
            "attached": true,
            "curtain_active": true,
            "redacted": true,
            "active_session": active_session,
            "sessions": sessions,
            "step_count": 0,
            "steps": [],
        });
    }
    let manifest: Option<Value> = std::fs::read_to_string(session_dir.join("manifest.json"))
        .ok()
        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
        .map(|v| agent_iphone_core::redact_trajectory_value(&v));
    let artifacts_dir = session_dir.join("artifacts");
    let mut steps: Vec<Value> = Vec::new();
    if let Some(jsonl_path) = session_jsonl_path(&session_dir)
        && let Ok(raw_lines) = std::fs::read_to_string(&jsonl_path)
    {
        for (idx, line) in raw_lines.lines().take(500).enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Ok(parsed) = serde_json::from_str::<Value>(trimmed) {
                let mut scrubbed = agent_iphone_core::redact_trajectory_value(&parsed);
                let artifact_name = extract_step_artifact_name(&scrubbed)
                    .filter(|name| artifacts_dir.join(name).is_file());
                if let Some(obj) = scrubbed.as_object_mut() {
                    if !obj.contains_key("seq") {
                        obj.insert("seq".into(), Value::from((idx + 1) as u64));
                    }
                    if let Some(ref name) = artifact_name {
                        obj.insert("artifact_name".into(), Value::String(name.clone()));
                    }
                }
                steps.push(scrubbed);
            }
        }
    }
    serde_json::json!({
        "ok": true,
        "attached": true,
        "curtain_active": false,
        "redacted": false,
        "active_session": active_session,
        "sessions": sessions,
        "manifest": manifest,
        "step_count": steps.len(),
        "steps": steps,
    })
}

fn read_confined_trajectory_artifact(
    base: &Path,
    requested_session: Option<&str>,
    name: &str,
) -> Result<(&'static str, Vec<u8>), (u16, &'static str, &'static str)> {
    const MAX_ARTIFACT_BYTES: u64 = 10 * 1024 * 1024;
    if !is_safe_single_segment(name) {
        return Err((400, "Bad Request", "invalid artifact filename"));
    }
    let lower = name.to_ascii_lowercase();
    let content_type = if lower.ends_with(".png") {
        "image/png"
    } else if lower.ends_with(".jpg") || lower.ends_with(".jpeg") {
        "image/jpeg"
    } else {
        return Err((400, "Bad Request", "unsupported artifact image extension"));
    };
    let Some((session_dir, _)) = resolve_attached_trajectory_session_dir(base, requested_session)
    else {
        return Err((404, "Not Found", "trajectory session not found"));
    };
    let artifacts_root = session_dir.join("artifacts");
    let canonical_root = std::fs::canonicalize(&artifacts_root)
        .map_err(|_| (404, "Not Found", "artifacts directory not found"))?;
    let target = artifacts_root.join(name);
    let canonical_target =
        std::fs::canonicalize(&target).map_err(|_| (404, "Not Found", "artifact not found"))?;
    if !canonical_target.starts_with(&canonical_root) {
        return Err((403, "Forbidden", "artifact path escapes session directory"));
    }
    let meta = std::fs::metadata(&canonical_target)
        .map_err(|_| (404, "Not Found", "artifact metadata unavailable"))?;
    if !meta.is_file() || meta.len() > MAX_ARTIFACT_BYTES {
        return Err((413, "Payload Too Large", "artifact exceeds 10 MiB limit"));
    }
    let bytes = std::fs::read(&canonical_target)
        .map_err(|_| (500, "Internal Server Error", "failed to read artifact"))?;
    Ok((content_type, bytes))
}

const MIRROR_HTML_TEMPLATE: &str = r#"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>agent-iphone Studio &amp; Live Mirror</title>
<style>
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, sans-serif; background: #0f1117; color: #eef2ff; display: flex; flex-direction: column; align-items: center; padding: 14px; gap: 10px; }
  .lock-banner { width: 100%; max-width: 1020px; display: flex; gap: 10px; align-items: center; justify-content: space-between; flex-wrap: wrap; padding: 10px 14px; border-radius: 12px; border: 1px solid #2b3347; background: #151924; box-sizing: border-box; font-size: 13px; }
  .lock-banner.paused { border-color: #ef4444; background: rgba(127,29,29,0.28); }
  .lock-banner.curtain-on { border-color: #3a5cff; }
  .banner-group { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
  .indicator-pill { padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; background: #1e2433; color: #cbd5e1; }
  .indicator-pill.ok { background: #064e3b; color: #a7f3d0; }
  .indicator-pill.warn { background: #78350f; color: #fde68a; }
  .indicator-pill.danger { background: #7f1d1d; color: #fecaca; }
  .indicator-pill.curtain { background: #1e3a8a; color: #bfdbfe; }
  .toolbar { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; justify-content: center; max-width: 1020px; }
  button { border: 0; border-radius: 8px; padding: 8px 12px; font-weight: 600; cursor: pointer; font-size: 13px; }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  .takeover { background: #ef4444; color: #fff; }
  .resume { background: #10b981; color: #fff; }
  .curtain { background: #3a5cff; color: #fff; }
  .passkey-btn { background: #7c3aed; color: #fff; }
  .send-btn { background: #6366f1; color: #fff; }
  .key-btn { background: #263047; color: #eef2ff; padding: 7px 10px; }
  .approve-btn { background: #10b981; color: #fff; padding: 8px 12px; }
  .reject-btn { background: #ef4444; color: #fff; padding: 8px 12px; }
  .pill { padding: 6px 10px; border-radius: 999px; background: #1e2433; font-size: 12px; }
  .passkey-badge { padding: 6px 10px; border-radius: 999px; background: #2e1f4d; color: #d8b4fe; font-size: 12px; border: 1px solid #6d28d9; }
  .check-pill { display: inline-flex; align-items: center; gap: 6px; padding: 6px 10px; border-radius: 999px; background: #1e2433; font-size: 12px; cursor: pointer; }
  .studio-grid { width: 100%; max-width: 1020px; display: flex; gap: 16px; align-items: flex-start; justify-content: center; flex-wrap: wrap; }
  .studio-left { display: flex; flex-direction: column; align-items: center; }
  .studio-right { flex: 1; min-width: 300px; max-width: 580px; display: flex; flex-direction: column; gap: 12px; }
  .panel { background: #151924; border: 1px solid #2b3347; border-radius: 14px; padding: 12px; box-sizing: border-box; }
  .panel h3 { margin: 0 0 8px 0; font-size: 13px; text-transform: uppercase; letter-spacing: 0.04em; color: #94a3b8; display: flex; justify-content: space-between; align-items: center; }
  .stage { width: 390px; min-height: 680px; border: 2px solid #2b3347; border-radius: 18px; background: #151924; display: flex; align-items: center; justify-content: center; overflow: hidden; position: relative; touch-action: none; user-select: none; }
  .stage.takeover-active { border-color: #ef4444; box-shadow: 0 0 0 2px rgba(239,68,68,0.28); cursor: crosshair; }
  #frame, #hevcCanvas { max-width: 100%; max-height: 82vh; display: block; touch-action: none; }
  #somOverlaySvg { position: absolute; inset: 0; width: 100%; height: 100%; z-index: 14; pointer-events: none; display: none; }
  #somOverlaySvg.interactive { pointer-events: auto; display: block; }
  .som-box { fill: rgba(56,189,248,0.08); stroke: rgba(56,189,248,0.75); stroke-width: 1.5; cursor: pointer; transition: fill 0.1s ease, stroke 0.1s ease; }
  .som-box:hover, .som-box.selected { fill: rgba(251,191,36,0.22); stroke: #fbbf24; stroke-width: 2.5; }
  .som-badge-bg { fill: #1d4ed8; }
  .som-badge-text { fill: #fff; font-size: 10px; font-weight: 700; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; pointer-events: none; }
  .inspector-kv { display: grid; grid-template-columns: 84px 1fr; gap: 6px 8px; font-size: 12px; margin-bottom: 10px; }
  .inspector-kv .k { color: #94a3b8; }
  .inspector-kv .v { color: #f8fafc; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; word-break: break-all; }
  .copy-row { display: flex; gap: 6px; flex-wrap: wrap; }
  .action-feed { max-height: 280px; overflow-y: auto; display: flex; flex-direction: column; gap: 6px; font-size: 12px; }
  .action-row { display: flex; justify-content: space-between; gap: 8px; padding: 7px 9px; border-radius: 8px; background: #0f1117; border: 1px solid #22293b; }
  .action-row.err { border-color: #7f1d1d; }
  .action-method { font-weight: 600; color: #e2e8f0; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  .action-meta { color: #94a3b8; font-size: 11px; }
  .scrubber { width: 100%; max-width: 1020px; display: none; flex-direction: column; gap: 10px; }
  .scrubber.visible { display: flex; }
  .scrubber-controls { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
  .scrubber-controls input[type="range"] { flex: 1; min-width: 180px; }
  .scrubber-body { display: flex; gap: 12px; align-items: flex-start; flex-wrap: wrap; }
  #stepArtifactImg { max-height: 220px; border-radius: 10px; border: 1px solid #2b3347; display: none; }
  #stepMeta { flex: 1; min-width: 240px; margin: 0; padding: 10px; border-radius: 8px; background: #0f1117; color: #cbd5e1; font-size: 11px; max-height: 220px; overflow: auto; }
  .touch-ripple { position: absolute; width: 28px; height: 28px; margin: -14px 0 0 -14px; border-radius: 999px; border: 2px solid #38bdf8; background: rgba(56,189,248,0.25); pointer-events: none; z-index: 15; animation: rippleFade 0.45s ease-out forwards; }
  @keyframes rippleFade { from { transform: scale(0.5); opacity: 1; } to { transform: scale(1.6); opacity: 0; } }
  #curtainBanner { display: none; position: absolute; inset: 0; background: rgba(15,17,23,0.95); align-items: center; justify-content: center; text-align: center; padding: 24px; font-size: 16px; z-index: 18; }
  #approvalOverlay { position: absolute; left: 12px; right: 12px; bottom: 12px; z-index: 20; display: flex; flex-direction: column; gap: 8px; }
  .approval-card { background: rgba(20,25,38,0.96); border: 1px solid #f59e0b; border-radius: 12px; padding: 12px; box-shadow: 0 8px 24px rgba(0,0,0,0.45); }
  .approval-card h4 { margin: 0 0 6px 0; font-size: 14px; color: #fbbf24; }
  .approval-card p { margin: 0 0 10px 0; font-size: 13px; color: #e2e8f0; }
  .approval-actions { display: flex; gap: 8px; flex-wrap: wrap; }
  .takeover-bar { width: 390px; display: flex; flex-direction: column; gap: 8px; margin-top: 10px; padding: 10px; border-radius: 12px; border: 1px solid #2b3347; background: #151924; box-sizing: border-box; }
  .takeover-bar.active { border-color: #ef4444; }
  .takeover-row { display: flex; gap: 6px; align-items: center; }
  .takeover-row input { flex: 1; padding: 9px 10px; border-radius: 8px; border: 1px solid #2b3347; background: #0f1117; color: #eef2ff; font-size: 13px; }
  .steer-bar { width: 390px; display: flex; gap: 8px; margin-top: 10px; }
  .steer-bar input { flex: 1; padding: 10px 12px; border-radius: 8px; border: 1px solid #2b3347; background: #151924; color: #eef2ff; font-size: 14px; }
  .token-bar { width: 390px; display: none; gap: 8px; margin-bottom: 4px; }
  .token-bar input { flex: 1; padding: 10px 12px; border-radius: 8px; border: 1px solid #f59e0b; background: #151924; color: #eef2ff; font-size: 14px; }
  #steerStatus { width: 100%; max-width: 1020px; font-size: 12px; color: #94a3b8; min-height: 16px; text-align: center; }
</style>
</head>
<body>
  <div id="studioLockBanner" class="lock-banner">
    <div class="banner-group">
      <strong>agent-iphone Studio</strong>
      <span id="lockHolderPill" class="indicator-pill">Lock: unlocked</span>
      <span id="takeoverStatePill" class="indicator-pill ok">AI Ready</span>
    </div>
    <div class="banner-group">
      <span id="curtainIndicator" class="indicator-pill">Privacy Curtain: OFF (Fail-Closed Ready)</span>
    </div>
  </div>
  <div class="toolbar">
    <button class="takeover" onclick="takeOver()">One-Click Take Over</button>
    <button class="resume" onclick="resumeAi()">Resume AI</button>
    <button class="curtain" onclick="toggleCurtain()">Privacy Curtain</button>
    <label class="check-pill"><input id="somOverlayToggle" type="checkbox" onchange="toggleSomOverlay()" /> AX/SoM Overlay</label>
    <button class="key-btn" type="button" onclick="refreshElements()">Refresh Elements</button>
    <button class="passkey-btn" onclick="registerPasskey()">Register Passkey</button>
    <button class="passkey-btn" onclick="mintEnrollmentInvite()">Phone Enrollment Code</button>
    <span id="passkeyBadge" class="passkey-badge">Passkey (Face ID / Touch ID): 0</span>
    <label class="check-pill"><input id="usePasskeyToggle" type="checkbox" /> Use Passkey</label>
    <span id="statusPill" class="pill">Connecting…</span>
  </div>
  <form id="tokenForm" class="token-bar" onsubmit="applyToken(event)">
    <input id="tokenInput" type="password" placeholder="Paste mirror auth token…" autocomplete="off" />
    <button class="send-btn" type="submit">Connect</button>
  </form>
  <div class="studio-grid">
    <div class="studio-left">
      <div id="stage" class="stage">
        <img id="frame" alt="iPhone Live Mirror" draggable="false" />
        <canvas id="hevcCanvas" style="max-width:100%;max-height:82vh;display:none;"></canvas>
        <svg id="somOverlaySvg" preserveAspectRatio="none"></svg>
        <div id="curtainBanner">Privacy Curtain Active — Screen Redacted</div>
        <div id="approvalOverlay" aria-live="polite"></div>
      </div>
      <div id="takeoverBar" class="takeover-bar">
        <form class="takeover-row" onsubmit="sendTakeoverText(event)">
          <input id="takeoverText" type="text" placeholder="Type on iPhone (active during Human Take Over)…" autocomplete="off" disabled />
          <button id="takeoverSendBtn" class="send-btn" type="submit" disabled>Send</button>
        </form>
        <div class="takeover-row">
          <button id="btnHome" class="key-btn" type="button" onclick="sendTakeoverInput({action:'home'})" disabled>Home</button>
          <button id="btnLock" class="key-btn" type="button" onclick="sendTakeoverInput({action:'lock'})" disabled>Lock</button>
          <button id="btnBackspace" class="key-btn" type="button" onclick="sendTakeoverInput({action:'press_key',key:'Backspace'})" disabled>Backspace</button>
          <button id="btnEnter" class="key-btn" type="button" onclick="sendTakeoverInput({action:'press_key',key:'Enter'})" disabled>Enter</button>
        </div>
      </div>
      <form id="steerForm" class="steer-bar" onsubmit="sendSteer(event)">
        <input id="steerInput" type="text" placeholder="Steer agent mid-run (/api/say)…" autocomplete="off" />
        <button class="send-btn" type="submit">Say</button>
      </form>
    </div>
    <div id="studioSidePanel" class="studio-right">
      <div id="elementInspector" class="panel">
        <h3>Element Inspector <span id="elementCountBadge" class="action-meta">0 elements</span></h3>
        <div id="inspectorEmpty" class="action-meta">Enable <strong>AX/SoM Overlay</strong> and click any highlighted element to inspect and copy <code>@eN</code>, selector, or coordinates.</div>
        <div id="inspectorBody" style="display:none;">
          <div class="inspector-kv">
            <div class="k">Ref</div><div id="insRef" class="v"></div>
            <div class="k">Role / Label</div><div id="insLabel" class="v"></div>
            <div class="k">Selector</div><div id="insSelector" class="v"></div>
            <div class="k">Coords</div><div id="insCoords" class="v"></div>
            <div class="k">CLI Tap</div><div id="insTapCmd" class="v"></div>
          </div>
          <div class="copy-row">
            <button class="key-btn" type="button" onclick="copyInspectorField('ref')">Copy @eN</button>
            <button class="key-btn" type="button" onclick="copyInspectorField('selector')">Copy Selector</button>
            <button class="key-btn" type="button" onclick="copyInspectorField('coords')">Copy Coords</button>
            <button class="send-btn" type="button" onclick="copyInspectorField('tap_command')">Copy CLI</button>
          </div>
        </div>
      </div>
      <div id="actionFeedPanel" class="panel">
        <h3>Live Action Feed <span id="actionFeedCount" class="action-meta">0 recent</span></h3>
        <div id="actionFeedList" class="action-feed">
          <div class="action-meta">No recorded actions yet.</div>
        </div>
      </div>
    </div>
  </div>
  <div id="trajectoryScrubber" class="panel scrubber">
    <h3>Trajectory Step Scrubber <span id="scrubberSummary" class="action-meta">No session attached</span></h3>
    <div class="scrubber-controls">
      <button id="stepPrevBtn" class="key-btn" type="button" onclick="scrubStepDelta(-1)">Prev</button>
      <input id="stepSlider" type="range" min="0" max="0" value="0" oninput="renderScrubberStep(Number(this.value))" />
      <button id="stepNextBtn" class="key-btn" type="button" onclick="scrubStepDelta(1)">Next</button>
      <span id="stepPositionLabel" class="pill">Step 0 / 0</span>
    </div>
    <div class="scrubber-body">
      <img id="stepArtifactImg" alt="Trajectory step artifact" />
      <pre id="stepMeta"></pre>
    </div>
  </div>
  <div id="steerStatus"></div>
<script>
let mirrorToken = (new URLSearchParams(window.location.search).get('token') || '').trim();
const statusPill = document.getElementById('statusPill');
const passkeyBadge = document.getElementById('passkeyBadge');
const usePasskeyToggle = document.getElementById('usePasskeyToggle');
const studioLockBanner = document.getElementById('studioLockBanner');
const lockHolderPill = document.getElementById('lockHolderPill');
const takeoverStatePill = document.getElementById('takeoverStatePill');
const curtainIndicator = document.getElementById('curtainIndicator');
const somOverlayToggle = document.getElementById('somOverlayToggle');
const somOverlaySvg = document.getElementById('somOverlaySvg');
const elementCountBadge = document.getElementById('elementCountBadge');
const inspectorEmpty = document.getElementById('inspectorEmpty');
const inspectorBody = document.getElementById('inspectorBody');
const actionFeedList = document.getElementById('actionFeedList');
const actionFeedCount = document.getElementById('actionFeedCount');
const trajectoryScrubber = document.getElementById('trajectoryScrubber');
const scrubberSummary = document.getElementById('scrubberSummary');
const stepSlider = document.getElementById('stepSlider');
const stepPositionLabel = document.getElementById('stepPositionLabel');
const stepArtifactImg = document.getElementById('stepArtifactImg');
const stepMeta = document.getElementById('stepMeta');
const tokenForm = document.getElementById('tokenForm');
const tokenInput = document.getElementById('tokenInput');
const stageEl = document.getElementById('stage');
const frameImg = document.getElementById('frame');
const hevcCanvas = document.getElementById('hevcCanvas');
const hevcCtx = hevcCanvas.getContext('2d');
const curtainBanner = document.getElementById('curtainBanner');
const approvalOverlay = document.getElementById('approvalOverlay');
const takeoverBar = document.getElementById('takeoverBar');
const takeoverText = document.getElementById('takeoverText');
const takeoverControls = [
  takeoverText,
  document.getElementById('takeoverSendBtn'),
  document.getElementById('btnHome'),
  document.getElementById('btnLock'),
  document.getElementById('btnBackspace'),
  document.getElementById('btnEnter'),
];
const steerInput = document.getElementById('steerInput');
const steerStatus = document.getElementById('steerStatus');
let lastUrl = null;
let ackPendingBytes = 0;
let activeWs = null;
let hevcDecoder = null;
let hevcCodecString = null;
let forceJpegMode = false;
let isPaused = false;
let curtainActive = false;
let deviceWidthPt = 393;
let deviceHeightPt = 852;
let passkeyCount = 0;
let remoteApprovalMode = false;
let pointerState = null;
let lastWheelTs = 0;
let studioElements = [];
let studioImgWidth = 393;
let studioImgHeight = 852;
let selectedElement = null;
let trajectorySteps = [];
let activeTrajectorySession = null;
const viewerId = (typeof crypto !== 'undefined' && crypto.randomUUID)
  ? crypto.randomUUID()
  : (String(Date.now()) + '-' + Math.random().toString(16).slice(2, 10));

function updateCurtainUi(active) {
  curtainActive = Boolean(active);
  studioLockBanner.classList.toggle('curtain-on', curtainActive);
  curtainIndicator.textContent = curtainActive
    ? 'Privacy Curtain: ACTIVE (Fail-Closed Redacted)'
    : 'Privacy Curtain: OFF (Fail-Closed Ready)';
  curtainIndicator.className = curtainActive ? 'indicator-pill curtain' : 'indicator-pill';
  if (curtainActive) {
    somOverlaySvg.innerHTML = '';
    stepArtifactImg.style.display = 'none';
  }
}

function selectStudioElement(el) {
  selectedElement = el;
  inspectorEmpty.style.display = 'none';
  inspectorBody.style.display = 'block';
  document.getElementById('insRef').textContent = el.ref || '';
  document.getElementById('insLabel').textContent = `${el.role || 'element'} — ${el.label || '(unlabeled)'}`;
  document.getElementById('insSelector').textContent = el.selector || el.ref || '';
  const cx = el.center ? el.center.x : 0;
  const cy = el.center ? el.center.y : 0;
  document.getElementById('insCoords').textContent = `${cx}, ${cy}`;
  document.getElementById('insTapCmd').textContent = el.tap_command || `agent-iphone tap ${el.ref}`;
  renderSomOverlay();
}

function copyInspectorField(field) {
  if (!selectedElement) return;
  let value = '';
  if (field === 'ref') value = selectedElement.ref || '';
  else if (field === 'selector') value = selectedElement.selector || selectedElement.ref || '';
  else if (field === 'coords') value = `${selectedElement.center.x},${selectedElement.center.y}`;
  else if (field === 'tap_command') value = selectedElement.tap_command || `agent-iphone tap ${selectedElement.ref}`;
  if (!value) return;
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(value).then(() => {
      steerStatus.textContent = `Copied ${field}: ${value}`;
    }).catch(() => {
      steerStatus.textContent = `Value (${field}): ${value}`;
    });
  } else {
    steerStatus.textContent = `Value (${field}): ${value}`;
  }
}

function renderSomOverlay() {
  const show = somOverlayToggle.checked && !curtainActive;
  somOverlaySvg.classList.toggle('interactive', show);
  somOverlaySvg.innerHTML = '';
  if (!show || !studioElements.length) return;
  const w = Math.max(1, studioImgWidth);
  const h = Math.max(1, studioImgHeight);
  somOverlaySvg.setAttribute('viewBox', `0 0 ${w} ${h}`);
  const ns = 'http://www.w3.org/2000/svg';
  for (const el of studioElements) {
    const b = el.bounds;
    if (!b || b.width <= 0 || b.height <= 0) continue;
    const g = document.createElementNS(ns, 'g');
    const rect = document.createElementNS(ns, 'rect');
    rect.setAttribute('x', String(b.x));
    rect.setAttribute('y', String(b.y));
    rect.setAttribute('width', String(b.width));
    rect.setAttribute('height', String(b.height));
    rect.setAttribute('rx', '4');
    rect.setAttribute('class', selectedElement && selectedElement.ref === el.ref ? 'som-box selected' : 'som-box');
    const title = document.createElementNS(ns, 'title');
    title.textContent = `${el.ref} [${el.role}] ${el.label || ''} (${el.center.x}, ${el.center.y})`;
    rect.appendChild(title);
    rect.addEventListener('click', (ev) => {
      ev.stopPropagation();
      selectStudioElement(el);
    });
    g.appendChild(rect);
    const badgeLabel = (el.ref || '').replace(/^@e/, '');
    const badgeW = Math.max(16, badgeLabel.length * 7 + 8);
    const badgeRect = document.createElementNS(ns, 'rect');
    badgeRect.setAttribute('x', String(Math.max(0, b.x)));
    badgeRect.setAttribute('y', String(Math.max(0, b.y - 14)));
    badgeRect.setAttribute('width', String(badgeW));
    badgeRect.setAttribute('height', '14');
    badgeRect.setAttribute('rx', '3');
    badgeRect.setAttribute('class', 'som-badge-bg');
    g.appendChild(badgeRect);
    const badgeText = document.createElementNS(ns, 'text');
    badgeText.setAttribute('x', String(Math.max(0, b.x) + 4));
    badgeText.setAttribute('y', String(Math.max(0, b.y - 4)));
    badgeText.setAttribute('class', 'som-badge-text');
    badgeText.textContent = badgeLabel;
    g.appendChild(badgeText);
    somOverlaySvg.appendChild(g);
  }
}

function toggleSomOverlay() {
  if (somOverlayToggle.checked) {
    refreshElements();
  } else {
    renderSomOverlay();
  }
}

async function refreshElements() {
  if (!mirrorToken) return;
  try {
    const resp = await fetch('/api/elements', { headers: apiHeaders(false) });
    if (!resp.ok) return;
    const data = await resp.json();
    if (data.curtain_active) {
      updateCurtainUi(true);
      studioElements = [];
      elementCountBadge.textContent = 'redacted';
      renderSomOverlay();
      return;
    }
    studioElements = Array.isArray(data.elements) ? data.elements : [];
    studioImgWidth = Number(data.width || deviceWidthPt || 393);
    studioImgHeight = Number(data.height || deviceHeightPt || 852);
    elementCountBadge.textContent = `${studioElements.length} elements`;
    renderSomOverlay();
  } catch (_) {}
}

async function pollLockStatus() {
  if (!mirrorToken) return;
  try {
    const resp = await fetch('/api/lock', { headers: apiHeaders(false) });
    if (!resp.ok) return;
    const data = await resp.json();
    const paused = Boolean(data.paused);
    const estopActive = Boolean(data.estop && data.estop.active);
    updateCurtainUi(Boolean(data.curtain_active));
    studioLockBanner.classList.toggle('paused', paused || estopActive);
    const lk = data.control_lock || {};
    if (lk.locked || lk.holder || lk.owner) {
      const owner = lk.owner || lk.holder || 'active';
      const ttl = typeof lk.remaining_secs === 'number' ? ` (${lk.remaining_secs}s)` : '';
      lockHolderPill.textContent = `Lock: ${owner}${ttl}`;
      lockHolderPill.className = 'indicator-pill warn';
    } else {
      lockHolderPill.textContent = 'Lock: unlocked';
      lockHolderPill.className = 'indicator-pill';
    }
    if (estopActive) {
      takeoverStatePill.textContent = 'E-STOP ACTIVE';
      takeoverStatePill.className = 'indicator-pill danger';
    } else if (paused) {
      takeoverStatePill.textContent = 'HUMAN TAKE-OVER (AI PAUSED)';
      takeoverStatePill.className = 'indicator-pill danger';
    } else {
      takeoverStatePill.textContent = 'AI Ready';
      takeoverStatePill.className = 'indicator-pill ok';
    }
  } catch (_) {}
}

async function pollActionFeed() {
  if (!mirrorToken) return;
  try {
    const resp = await fetch('/api/actions', { headers: apiHeaders(false) });
    if (!resp.ok) return;
    const data = await resp.json();
    const actions = Array.isArray(data.actions) ? data.actions : [];
    actionFeedCount.textContent = `${actions.length} recent`;
    actionFeedList.innerHTML = '';
    if (!actions.length) {
      const empty = document.createElement('div');
      empty.className = 'action-meta';
      empty.textContent = 'No recorded actions yet.';
      actionFeedList.appendChild(empty);
      return;
    }
    for (const act of actions.slice().reverse().slice(0, 30)) {
      const row = document.createElement('div');
      const ok = act.ok !== false && !act.error;
      row.className = ok ? 'action-row' : 'action-row err';
      const left = document.createElement('div');
      const m = document.createElement('div');
      m.className = 'action-method';
      m.textContent = act.action || act.method || act.command || 'action';
      const sub = document.createElement('div');
      sub.className = 'action-meta';
      sub.textContent = act.summary || act.outcome || act.error || '';
      left.appendChild(m);
      left.appendChild(sub);
      const right = document.createElement('div');
      right.className = 'action-meta';
      const ms = typeof act.duration_ms === 'number' ? `${act.duration_ms}ms` : '';
      right.textContent = `${ok ? 'OK' : 'ERR'} ${ms}`.trim();
      row.appendChild(left);
      row.appendChild(right);
      actionFeedList.appendChild(row);
    }
  } catch (_) {}
}

async function pollTrajectories() {
  if (!mirrorToken) return;
  try {
    const resp = await fetch('/api/trajectories', { headers: apiHeaders(false) });
    if (!resp.ok) return;
    const data = await resp.json();
    if (!data.attached) {
      trajectoryScrubber.classList.remove('visible');
      return;
    }
    trajectoryScrubber.classList.add('visible');
    activeTrajectorySession = data.active_session || null;
    if (data.curtain_active) {
      scrubberSummary.textContent = `${activeTrajectorySession || 'session'} (Redacted by Privacy Curtain)`;
      trajectorySteps = [];
      stepMeta.textContent = 'Privacy Curtain is active — trajectory scrubber is fail-closed redacted.';
      stepArtifactImg.style.display = 'none';
      return;
    }
    trajectorySteps = Array.isArray(data.steps) ? data.steps : [];
    scrubberSummary.textContent = `${activeTrajectorySession || 'session'} (${trajectorySteps.length} steps)`;
    stepSlider.min = '0';
    stepSlider.max = String(Math.max(0, trajectorySteps.length - 1));
    if (trajectorySteps.length > 0) {
      const cur = Math.min(Number(stepSlider.value || 0), trajectorySteps.length - 1);
      stepSlider.value = String(cur);
      renderScrubberStep(cur);
    } else {
      stepPositionLabel.textContent = 'Step 0 / 0';
      stepMeta.textContent = 'Session attached; waiting for steps…';
      stepArtifactImg.style.display = 'none';
    }
  } catch (_) {}
}

function scrubStepDelta(delta) {
  if (!trajectorySteps.length) return;
  const next = Math.min(trajectorySteps.length - 1, Math.max(0, Number(stepSlider.value || 0) + delta));
  stepSlider.value = String(next);
  renderScrubberStep(next);
}

function renderScrubberStep(idx) {
  if (!trajectorySteps.length || idx < 0 || idx >= trajectorySteps.length) return;
  const step = trajectorySteps[idx];
  stepPositionLabel.textContent = `Step ${idx + 1} / ${trajectorySteps.length}`;
  stepMeta.textContent = JSON.stringify(step, null, 2);
  if (step.artifact_name && !curtainActive) {
    const sessQ = activeTrajectorySession ? `&session=${encodeURIComponent(activeTrajectorySession)}` : '';
    stepArtifactImg.src = `/api/trajectories/artifact?name=${encodeURIComponent(step.artifact_name)}${sessQ}`;
    stepArtifactImg.style.display = 'block';
  } else {
    stepArtifactImg.style.display = 'none';
  }
}

function b64urlEncode(buf) {
  const bytes = buf instanceof Uint8Array ? buf : new Uint8Array(buf);
  let bin = '';
  for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
  return btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}
function b64urlDecode(str) {
  const pad = '='.repeat((4 - (str.length % 4)) % 4);
  const bin = atob((str + pad).replace(/-/g, '+').replace(/_/g, '/'));
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}
function extractCoseKeyFromAttestationObject(attBuf) {
  // Minimal CBOR scanner locating "authData" byte string inside attestationObject,
  // then slicing COSE_Key at offset 37 + 16 (aaguid) + 2 + credIdLen.
  const u8 = new Uint8Array(attBuf);
  const marker = [0x68, 0x61, 0x75, 0x74, 0x68, 0x44, 0x61, 0x74, 0x61]; // tstr(8) "authData"
  for (let i = 0; i <= u8.length - marker.length - 4; i++) {
    let ok = true;
    for (let j = 0; j < marker.length; j++) {
      if (u8[i + j] !== marker[j]) { ok = false; break; }
    }
    if (!ok) continue;
    let p = i + marker.length;
    const hdr = u8[p++];
    if ((hdr >> 5) !== 2) continue;
    const ai = hdr & 0x1f;
    let len = ai;
    if (ai === 24) len = u8[p++];
    else if (ai === 25) { len = (u8[p] << 8) | u8[p + 1]; p += 2; }
    else if (ai === 26) { len = ((u8[p] << 24) >>> 0) + (u8[p + 1] << 16) + (u8[p + 2] << 8) + u8[p + 3]; p += 4; }
    const authData = u8.slice(p, p + len);
    if (authData.length > 55 && (authData[32] & 0x40) !== 0) {
      const credIdLen = (authData[53] << 8) | authData[54];
      const coseStart = 55 + credIdLen;
      if (coseStart < authData.length) return authData.slice(coseStart);
    }
  }
  return null;
}

function setTakeoverUi(paused) {
  isPaused = Boolean(paused);
  stageEl.classList.toggle('takeover-active', isPaused);
  takeoverBar.classList.toggle('active', isPaused);
  for (const el of takeoverControls) el.disabled = !isPaused;
}

function showRipple(targetEl, clientX, clientY) {
  const stageRect = stageEl.getBoundingClientRect();
  const dot = document.createElement('div');
  dot.className = 'touch-ripple';
  dot.style.left = `${clientX - stageRect.left}px`;
  dot.style.top = `${clientY - stageRect.top}px`;
  stageEl.appendChild(dot);
  setTimeout(() => dot.remove(), 480);
}

function mapClientToDevicePt(targetEl, clientX, clientY) {
  const rect = targetEl.getBoundingClientRect();
  const w = Math.max(1, rect.width);
  const h = Math.max(1, rect.height);
  const nx = Math.min(1, Math.max(0, (clientX - rect.left) / w));
  const ny = Math.min(1, Math.max(0, (clientY - rect.top) / h));
  return {
    x: Number((nx * deviceWidthPt).toFixed(2)),
    y: Number((ny * deviceHeightPt).toFixed(2)),
  };
}

async function sendTakeoverInput(payload) {
  if (!isPaused) {
    steerStatus.textContent = 'Activate One-Click Take Over before sending interactive input.';
    return;
  }
  try {
    const resp = await fetch('/api/input', {
      method: 'POST',
      headers: apiHeaders(true),
      body: JSON.stringify(payload)
    });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      steerStatus.textContent = `Input blocked: ${data.message || data.error || resp.status}`;
    } else {
      steerStatus.textContent = `Sent takeover ${payload.action}`;
    }
  } catch (err) {
    steerStatus.textContent = `Input error: ${err}`;
  }
}

async function sendTakeoverText(ev) {
  ev.preventDefault();
  const text = takeoverText.value;
  if (!text) return;
  await sendTakeoverInput({ action: 'type_text', text });
  takeoverText.value = '';
}

function attachTakeoverHandlers(el) {
  el.addEventListener('pointerdown', (ev) => {
    if (!isPaused || ev.button !== 0) return;
    ev.preventDefault();
    try { el.setPointerCapture(ev.pointerId); } catch (_) {}
    const pt = mapClientToDevicePt(el, ev.clientX, ev.clientY);
    pointerState = {
      pointerId: ev.pointerId,
      startClientX: ev.clientX,
      startClientY: ev.clientY,
      startPt: pt,
      startTs: performance.now(),
      target: el,
    };
    showRipple(el, ev.clientX, ev.clientY);
  });
  el.addEventListener('pointermove', (ev) => {
    if (!pointerState || pointerState.pointerId !== ev.pointerId) return;
    ev.preventDefault();
  });
  el.addEventListener('pointerup', (ev) => {
    if (!pointerState || pointerState.pointerId !== ev.pointerId) return;
    ev.preventDefault();
    const st = pointerState;
    pointerState = null;
    const dx = ev.clientX - st.startClientX;
    const dy = ev.clientY - st.startClientY;
    const dist = Math.hypot(dx, dy);
    const elapsedMs = performance.now() - st.startTs;
    const endPt = mapClientToDevicePt(st.target, ev.clientX, ev.clientY);
    if (dist >= 12) {
      const duration = Math.min(2.0, Math.max(0.12, elapsedMs / 1000));
      sendTakeoverInput({ action: 'drag', x: st.startPt.x, y: st.startPt.y, x2: endPt.x, y2: endPt.y, duration });
    } else if (elapsedMs >= 450) {
      const duration = Math.min(3.0, Math.max(0.45, elapsedMs / 1000));
      sendTakeoverInput({ action: 'long_press', x: st.startPt.x, y: st.startPt.y, duration });
    } else {
      sendTakeoverInput({ action: 'tap', x: st.startPt.x, y: st.startPt.y });
    }
  });
  el.addEventListener('pointercancel', () => { pointerState = null; });
  el.addEventListener('wheel', (ev) => {
    if (!isPaused) return;
    ev.preventDefault();
    const now = performance.now();
    if (now - lastWheelTs < 180) return;
    lastWheelTs = now;
    const pt = mapClientToDevicePt(el, ev.clientX, ev.clientY);
    const direction = ev.deltaY >= 0 ? 'down' : 'up';
    sendTakeoverInput({ action: 'scroll', direction, x: pt.x, y: pt.y });
  }, { passive: false });
}
attachTakeoverHandlers(frameImg);
attachTakeoverHandlers(hevcCanvas);

async function detectWebCodecsHevc() {
  if (typeof VideoDecoder === 'undefined') return null;
  for (const codec of ['hev1.1.6.L150.90', 'hev1.1.6.L120.90']) {
    try {
      const sup = await VideoDecoder.isConfigSupported({ codec, optimizeForLatency: true });
      if (sup && sup.supported) return codec;
    } catch (_) {}
  }
  return null;
}

function ensureHevcDecoder() {
  if (hevcDecoder && hevcDecoder.state !== 'closed') return hevcDecoder;
  if (!hevcCodecString) return null;
  try {
    hevcDecoder = new VideoDecoder({
      output: (vf) => {
        if (hevcCanvas.width !== vf.displayWidth || hevcCanvas.height !== vf.displayHeight) {
          hevcCanvas.width = vf.displayWidth;
          hevcCanvas.height = vf.displayHeight;
        }
        frameImg.style.display = 'none';
        hevcCanvas.style.display = 'block';
        hevcCtx.drawImage(vf, 0, 0);
        vf.close();
      },
      error: () => {
        forceJpegMode = true;
        try { hevcDecoder.close(); } catch (_) {}
        hevcDecoder = null;
        if (activeWs) { try { activeWs.close(); } catch (_) {} }
      }
    });
    hevcDecoder.configure({ codec: hevcCodecString, optimizeForLatency: true });
    return hevcDecoder;
  } catch (_) {
    forceJpegMode = true;
    return null;
  }
}
function apiHeaders(json = true) {
  const h = {};
  if (mirrorToken) h['X-Mirror-Token'] = mirrorToken;
  if (json) h['Content-Type'] = 'application/json';
  return h;
}
function applyToken(ev) {
  ev.preventDefault();
  const tok = tokenInput.value.trim();
  if (!tok) return;
  mirrorToken = tok;
  tokenForm.style.display = 'none';
  if (activeWs) {
    try { activeWs.close(); } catch (_) {}
    activeWs = null;
  }
  pollStatus();
  pollLockStatus();
  pollActionFeed();
  pollTrajectories();
  pollPasskeys();
  pollApprovals();
  connectWs();
}
function flushVideoAck() {
  if (!mirrorToken || ackPendingBytes <= 0) return;
  const bytes = ackPendingBytes;
  ackPendingBytes = 0;
  fetch('/api/video/ack', {
    method: 'POST',
    headers: apiHeaders(true),
    body: JSON.stringify({ bytes, viewer_id: viewerId })
  }).catch(() => {});
}
setInterval(flushVideoAck, 500);
async function connectWs() {
  if (!mirrorToken) {
    statusPill.textContent = 'Auth token required';
    tokenForm.style.display = 'flex';
    return;
  }
  if (!forceJpegMode && hevcCodecString === null) {
    hevcCodecString = await detectWebCodecsHevc();
    if (!hevcCodecString) forceJpegMode = true;
  }
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  const modeParam = forceJpegMode ? '&mode=jpeg' : '';
  const ws = new WebSocket(`${proto}//${location.host}/stream?token=${encodeURIComponent(mirrorToken)}&viewer=${encodeURIComponent(viewerId)}${modeParam}`);
  activeWs = ws;
  ws.binaryType = 'arraybuffer';
  ws.onopen = () => { statusPill.textContent = forceJpegMode ? 'Live (PFWS JPEG)' : 'Live (PFWS HEVC)'; };
  ws.onclose = () => {
    if (activeWs === ws) activeWs = null;
    if (!mirrorToken) return;
    statusPill.textContent = 'Reconnecting…';
    setTimeout(connectWs, 1500);
  };
  ws.onmessage = (ev) => {
    const buf = new Uint8Array(ev.data);
    ackPendingBytes += buf.length;
    if (buf.length < 16) return;
    const type = buf[5];
    const flags = (buf[6] << 8) | buf[7];
    const seq = (buf[8] << 24) | (buf[9] << 16) | (buf[10] << 8) | buf[11];
    const paused = (flags & 1) !== 0;
    const curtain = (flags & 2) !== 0 || type === 2;
    const isKey = (flags & 4) !== 0;
    setTakeoverUi(paused);
    const codecLabel = type === 4 ? 'HEVC' : 'JPEG';
    statusPill.textContent = `seq #${seq} (${codecLabel}) | ${paused ? 'PAUSED (Human)' : 'AI Ready'} | ${curtain ? 'CURTAIN ON' : 'Visible'}`;
    if (curtain) {
      curtainBanner.style.display = 'flex';
      return;
    }
    curtainBanner.style.display = 'none';
    const payload = buf.slice(16);
    if (payload.length === 0) return;
    if (type === 4) {
      const dec = ensureHevcDecoder();
      if (dec) {
        try {
          dec.decode(new EncodedVideoChunk({
            type: isKey ? 'key' : 'delta',
            timestamp: seq * 33333,
            data: payload
          }));
        } catch (_) {
          forceJpegMode = true;
          try { ws.close(); } catch (_) {}
        }
      } else {
        forceJpegMode = true;
        try { ws.close(); } catch (_) {}
      }
    } else {
      hevcCanvas.style.display = 'none';
      frameImg.style.display = 'block';
      if (lastUrl) URL.revokeObjectURL(lastUrl);
      lastUrl = URL.createObjectURL(new Blob([payload], { type: 'image/jpeg' }));
      frameImg.src = lastUrl;
    }
  };
}
async function pollStatus() {
  if (!mirrorToken) return;
  try {
    const resp = await fetch('/api/status', { headers: apiHeaders(false) });
    if (!resp.ok) return;
    const data = await resp.json();
    if (typeof data.width_pt === 'number' && data.width_pt > 0) deviceWidthPt = data.width_pt;
    if (typeof data.height_pt === 'number' && data.height_pt > 0) deviceHeightPt = data.height_pt;
    remoteApprovalMode = Boolean(data.is_remote || data.allow_remote_approval);
    setTakeoverUi(Boolean(data.paused));
  } catch (_) {}
}
async function pollPasskeys() {
  if (!mirrorToken) return;
  try {
    const resp = await fetch('/api/passkeys', { headers: apiHeaders(false) });
    if (!resp.ok) return;
    const data = await resp.json();
    passkeyCount = Number(data.count || 0);
    remoteApprovalMode = Boolean(data.is_remote || data.allow_remote_approval);
    passkeyBadge.textContent = `Passkey (Face ID / Touch ID): ${passkeyCount}`;
  } catch (_) {}
}
async function registerPasskey() {
  if (!window.PublicKeyCredential || !navigator.credentials) {
    steerStatus.textContent = 'WebAuthn Passkey is not supported in this browser/context (use localhost or HTTPS).';
    return;
  }
  try {
    const optResp = await fetch('/api/passkeys/register/options', {
      method: 'POST',
      headers: apiHeaders(true),
      body: JSON.stringify({ rp_id: location.hostname })
    });
    const opt = await optResp.json();
    if (!optResp.ok) throw new Error(opt.error || 'Failed to obtain registration challenge');
    const challenge = b64urlDecode(opt.challenge_b64url);
    const userId = new Uint8Array(16);
    crypto.getRandomValues(userId);
    const cred = await navigator.credentials.create({
      publicKey: {
        challenge,
        rp: { name: 'agent-iphone', id: opt.rp_id || location.hostname },
        user: { id: userId, name: 'operator@agent-iphone', displayName: 'Operator' },
        pubKeyCredParams: [{ type: 'public-key', alg: -7 }],
        authenticatorSelection: { userVerification: 'preferred' },
        attestation: 'none',
      }
    });
    if (!cred || !cred.response) throw new Error('Passkey creation cancelled');
    let pkBytes = null;
    if (typeof cred.response.getPublicKey === 'function') {
      const spki = cred.response.getPublicKey();
      if (spki) pkBytes = new Uint8Array(spki);
    }
    if (!pkBytes && cred.response.attestationObject) {
      pkBytes = extractCoseKeyFromAttestationObject(cred.response.attestationObject);
    }
    if (!pkBytes) throw new Error('Unable to extract P-256 public key from authenticator response');
    const resp = await fetch('/api/passkeys/register', {
      method: 'POST',
      headers: apiHeaders(true),
      body: JSON.stringify({
        challenge_id: opt.challenge_id,
        client_data_json_b64url: b64urlEncode(cred.response.clientDataJSON),
        credential_id: b64urlEncode(cred.rawId),
        public_key_b64url: b64urlEncode(pkBytes),
        rp_id: opt.rp_id || location.hostname,
        label: `Browser Passkey (${opt.rp_id || location.hostname})`,
      })
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || 'Registration failed');
    steerStatus.textContent = 'Registered Passkey (Face ID / Touch ID) successfully.';
    pollPasskeys();
  } catch (err) {
    steerStatus.textContent = `Passkey registration failed: ${err.message || err}`;
  }
}
async function mintEnrollmentInvite() {
  try {
    const resp = await fetch('/api/passkeys/enroll-invite', {
      method: 'POST',
      headers: apiHeaders(true),
      body: JSON.stringify({})
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || 'Failed to mint enrollment code');
    steerStatus.textContent = `One-time phone enrollment code (valid 5m): ${data.enrollment_token}  (open /approve#enroll=${data.enrollment_token})`;
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(data.enrollment_token).catch(() => {});
    }
  } catch (err) {
    steerStatus.textContent = `Enrollment code error: ${err.message || err}`;
  }
}
async function performPasskeyAssertion(cardId, decision) {
  const chResp = await fetch('/api/approvals/challenge', {
    method: 'POST',
    headers: apiHeaders(true),
    body: JSON.stringify({ card_id: cardId, decision, rp_id: location.hostname })
  });
  const ch = await chResp.json();
  if (!chResp.ok) throw new Error(ch.error || 'Failed to issue passkey challenge');
  const allowCredentials = (ch.allow_credential_ids || []).map((id) => ({
    type: 'public-key',
    id: b64urlDecode(id),
  }));
  const assertion = await navigator.credentials.get({
    publicKey: {
      challenge: b64urlDecode(ch.challenge_b64url),
      rpId: ch.rp_id || location.hostname,
      allowCredentials,
      userVerification: 'preferred',
    }
  });
  if (!assertion || !assertion.response) throw new Error('Passkey verification cancelled');
  return {
    challenge_id: ch.challenge_id,
    credential_id: b64urlEncode(assertion.rawId),
    authenticator_data_b64url: b64urlEncode(assertion.response.authenticatorData),
    client_data_json_b64url: b64urlEncode(assertion.response.clientDataJSON),
    signature_b64url: b64urlEncode(assertion.response.signature),
  };
}
async function takeOver() {
  const resp = await fetch('/api/pause', { method: 'POST', headers: apiHeaders(true), body: '{}' });
  if (resp.ok) setTakeoverUi(true);
}
async function resumeAi() {
  const resp = await fetch('/api/resume', { method: 'POST', headers: apiHeaders(true), body: '{}' });
  if (resp.ok) setTakeoverUi(false);
}
async function toggleCurtain() {
  const resp = await fetch('/api/curtain', { method: 'POST', headers: apiHeaders(true), body: '{}' });
  if (resp.ok) {
    const data = await resp.json().catch(() => ({}));
    updateCurtainUi(Boolean(data.curtain_active));
    pollTrajectories();
  }
}
async function sendSteer(ev) {
  ev.preventDefault();
  const text = steerInput.value.trim();
  if (!text) return;
  const resp = await fetch('/api/say', {
    method: 'POST',
    headers: apiHeaders(true),
    body: JSON.stringify({ text })
  });
  if (resp.ok) {
    steerInput.value = '';
    steerStatus.textContent = `Queued steering instruction: "${text}"`;
  }
}
async function decideApproval(card, decision) {
  const isAllow = decision === 'allow_once' || decision === 'allow_task' || decision === 'allow_always';
  const needPasskey = remoteApprovalMode || (isAllow && (card.requires_passkey || (passkeyCount > 0 && usePasskeyToggle.checked)));
  let passkey_assertion = undefined;
  try {
    if (needPasskey) {
      passkey_assertion = await performPasskeyAssertion(card.card_id, decision);
    }
    const resp = await fetch('/api/approvals/decide', {
      method: 'POST',
      headers: apiHeaders(true),
      body: JSON.stringify({ card_id: card.card_id, decision, passkey_assertion })
    });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      steerStatus.textContent = `Approval failed: ${data.error || data.code || resp.status}`;
    } else {
      steerStatus.textContent = `Approval ${decision} recorded.`;
    }
  } catch (err) {
    steerStatus.textContent = `Passkey approval aborted: ${err.message || err}`;
  }
  pollApprovals();
}
async function pollApprovals() {
  if (!mirrorToken) return;
  try {
    const resp = await fetch('/api/approvals', { headers: apiHeaders(false) });
    if (!resp.ok) return;
    const data = await resp.json();
    const pending = data.pending || [];
    approvalOverlay.innerHTML = '';
    for (const card of pending) {
      const el = document.createElement('div');
      el.className = 'approval-card';
      const h = document.createElement('h4');
      const toolName = (card.binding && card.binding.tool) ? card.binding.tool : 'action';
      const pkTag = (card.requires_passkey || remoteApprovalMode) ? ' [PASSKEY]' : '';
      h.textContent = `[APPROVAL] ${toolName}${pkTag}`;
      const p = document.createElement('p');
      p.textContent = card.summary || '';
      const actions = document.createElement('div');
      actions.className = 'approval-actions';
      const okBtn = document.createElement('button');
      okBtn.className = 'approve-btn';
      okBtn.textContent = 'Approve Once';
      okBtn.onclick = () => decideApproval(card, 'allow_once');
      const taskBtn = document.createElement('button');
      taskBtn.className = 'approve-btn';
      taskBtn.textContent = 'Allow Task';
      taskBtn.onclick = () => decideApproval(card, 'allow_task');
      const noBtn = document.createElement('button');
      noBtn.className = 'reject-btn';
      noBtn.textContent = 'Deny';
      noBtn.onclick = () => decideApproval(card, 'deny');
      actions.appendChild(okBtn);
      actions.appendChild(taskBtn);
      actions.appendChild(noBtn);
      el.appendChild(h);
      el.appendChild(p);
      el.appendChild(actions);
      approvalOverlay.appendChild(el);
    }
  } catch (_) {}
}
if (!mirrorToken) {
  statusPill.textContent = 'Auth token required';
  tokenForm.style.display = 'flex';
} else {
  pollStatus();
  pollLockStatus();
  pollActionFeed();
  pollTrajectories();
  pollPasskeys();
  pollApprovals();
  connectWs();
}
setInterval(pollApprovals, 2000);
setInterval(pollStatus, 3000);
setInterval(pollLockStatus, 2500);
setInterval(pollActionFeed, 2500);
setInterval(pollTrajectories, 4000);
</script>
</body>
</html>
"#;

const APPROVE_HTML_TEMPLATE: &str = r#"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1" />
<title>agent-iphone Mobile Passkey Approval</title>
<style>
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, sans-serif; background: #0b0e14; color: #f8fafc; padding: 16px; display: flex; flex-direction: column; align-items: center; }
  .wrap { width: 100%; max-width: 440px; display: flex; flex-direction: column; gap: 12px; }
  .hdr { display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; }
  .badge { padding: 6px 10px; border-radius: 999px; background: #2e1f4d; color: #e9d5ff; font-size: 12px; border: 1px solid #7c3aed; }
  button { border: 0; border-radius: 10px; padding: 12px 14px; font-weight: 600; font-size: 15px; cursor: pointer; }
  .pk-btn { background: #7c3aed; color: #fff; width: 100%; }
  .approve-btn { background: #10b981; color: #fff; flex: 1; }
  .deny-btn { background: #ef4444; color: #fff; flex: 1; }
  .takeover-btn { background: #f59e0b; color: #111827; flex: 1; }
  .card { background: #161b26; border: 1px solid #334155; border-radius: 14px; padding: 14px; display: flex; flex-direction: column; gap: 10px; }
  .card h3 { margin: 0; color: #fbbf24; font-size: 16px; }
  .card p { margin: 0; color: #e2e8f0; font-size: 14px; }
  .row { display: flex; gap: 8px; }
  #msg { font-size: 13px; color: #94a3b8; min-height: 18px; }
</style>
</head>
<body>
<div class="wrap">
  <div class="hdr">
    <h2 style="margin:0;font-size:18px;">Remote Passkey Approval</h2>
    <span id="pkBadge" class="badge">Passkey (Face ID / Touch ID): 0</span>
  </div>
  <button id="regPkBtn" class="pk-btn" onclick="registerPasskey()">Register Face ID / Touch ID Passkey</button>
  <div id="remoteEnrollBox" style="display:none;flex-direction:column;gap:8px;background:#1e1b2e;border:1px solid #6d28d9;border-radius:10px;padding:10px;">
    <div style="font-size:12px;color:#e9d5ff;">Paste the one-time enrollment code minted on your host (<code>agent-iphone passkey invite</code> or the host Mirror UI):</div>
    <input id="enrollTokenInput" type="text" placeholder="One-time host enrollment code" autocomplete="off" style="padding:10px 12px;border-radius:8px;border:1px solid #4c1d95;background:#0b0e14;color:#f8fafc;font-size:14px;" />
    <button id="remoteEnrollBtn" class="pk-btn" onclick="registerPasskey()">Enroll Face ID / Touch ID Passkey</button>
  </div>
  <div id="msg">Waiting for approval cards…</div>
  <div id="cards"></div>
</div>
<script>
const bootstrapParams = (function readAndScrubBootstrapParams() {
  const sp = new URLSearchParams(window.location.search);
  const rawHash = (window.location.hash || '').replace(/^#/, '');
  const hp = new URLSearchParams(rawHash);
  const focusedCardId = (sp.get('card_id') || '').trim();
  const queryTok = (sp.get('token') || '').trim();
  const hashTok = (hp.get('token') || '').trim();
  const tok = queryTok || hashTok;
  const grant = (hp.get('grant') || '').trim();
  let dirty = false;
  if (sp.has('token')) {
    sp.delete('token');
    dirty = true;
  }
  if (hp.has('token')) {
    hp.delete('token');
    dirty = true;
  }
  if (hp.has('grant')) {
    hp.delete('grant');
    dirty = true;
  }
  if (dirty) {
    const qs = sp.toString();
    const hs = hp.toString();
    const nextUrl = window.location.pathname + (qs ? '?' + qs : '') + (hs ? '#' + hs : '');
    try { window.history.replaceState(null, '', nextUrl); } catch (_) {}
  }
  return { mirrorToken: tok, cardGrant: grant, focusedCardId };
})();
const mirrorToken = bootstrapParams.mirrorToken;
const cardGrant = bootstrapParams.cardGrant;
let focusedCardId = bootstrapParams.focusedCardId;
const pkBadge = document.getElementById('pkBadge');
const regPkBtn = document.getElementById('regPkBtn');
const remoteEnrollBox = document.getElementById('remoteEnrollBox');
const enrollTokenInput = document.getElementById('enrollTokenInput');
const msgEl = document.getElementById('msg');
const cardsEl = document.getElementById('cards');
const isLoopbackHost = ['localhost', '127.0.0.1', '[::1]', '::1'].includes(location.hostname.toLowerCase());
let isRemoteOrigin = !isLoopbackHost;
(function prefillEnrollCodeFromHash() {
  const hash = (window.location.hash || '').replace(/^#/, '');
  if (!hash) return;
  const hp = new URLSearchParams(hash);
  const code = (hp.get('enroll') || '').trim();
  if (code) {
    enrollTokenInput.value = code;
    try { history.replaceState(null, '', window.location.pathname + window.location.search); } catch (_) {}
  }
})();
if (isRemoteOrigin) {
  regPkBtn.style.display = 'none';
  remoteEnrollBox.style.display = 'flex';
}
function apiHeaders(json = true) {
  const h = {};
  if (mirrorToken) h['X-Mirror-Token'] = mirrorToken;
  if (json) h['Content-Type'] = 'application/json';
  return h;
}
function b64urlEncode(buf) {
  const bytes = buf instanceof Uint8Array ? buf : new Uint8Array(buf);
  let bin = '';
  for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
  return btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}
function b64urlDecode(str) {
  const pad = '='.repeat((4 - (str.length % 4)) % 4);
  const bin = atob((str + pad).replace(/-/g, '+').replace(/_/g, '/'));
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}
function extractCoseKeyFromAttestationObject(attBuf) {
  const u8 = new Uint8Array(attBuf);
  const marker = [0x68, 0x61, 0x75, 0x74, 0x68, 0x44, 0x61, 0x74, 0x61];
  for (let i = 0; i <= u8.length - marker.length - 4; i++) {
    let ok = true;
    for (let j = 0; j < marker.length; j++) {
      if (u8[i + j] !== marker[j]) { ok = false; break; }
    }
    if (!ok) continue;
    let p = i + marker.length;
    const hdr = u8[p++];
    if ((hdr >> 5) !== 2) continue;
    const ai = hdr & 0x1f;
    let len = ai;
    if (ai === 24) len = u8[p++];
    else if (ai === 25) { len = (u8[p] << 8) | u8[p + 1]; p += 2; }
    else if (ai === 26) { len = ((u8[p] << 24) >>> 0) + (u8[p + 1] << 16) + (u8[p + 2] << 8) + u8[p + 3]; p += 4; }
    const authData = u8.slice(p, p + len);
    if (authData.length > 55 && (authData[32] & 0x40) !== 0) {
      const credIdLen = (authData[53] << 8) | authData[54];
      const coseStart = 55 + credIdLen;
      if (coseStart < authData.length) return authData.slice(coseStart);
    }
  }
  return null;
}
async function refreshPasskeys() {
  try {
    const r = await fetch('/api/passkeys', { headers: apiHeaders(false), credentials: 'same-origin' });
    if (!r.ok) return;
    const d = await r.json();
    pkBadge.textContent = `Passkey (Face ID / Touch ID): ${d.count || 0}`;
    if (d.is_remote) {
      isRemoteOrigin = true;
      regPkBtn.style.display = 'none';
      remoteEnrollBox.style.display = 'flex';
    }
  } catch (_) {}
}
async function registerPasskey() {
  try {
    const enrollCode = (enrollTokenInput.value || '').trim();
    if (isRemoteOrigin && !enrollCode) {
      throw new Error('Enter the one-time host enrollment code first');
    }
    const optPayload = { rp_id: location.hostname };
    if (isRemoteOrigin || enrollCode) {
      optPayload.enrollment_token = enrollCode;
    }
    const optResp = await fetch('/api/passkeys/register/options', {
      method: 'POST',
      headers: apiHeaders(true),
      credentials: 'same-origin',
      body: JSON.stringify(optPayload)
    });
    const opt = await optResp.json();
    if (!optResp.ok) throw new Error(opt.error || 'Registration challenge failed');
    const challenge = b64urlDecode(opt.challenge_b64url);
    const userId = new Uint8Array(16); crypto.getRandomValues(userId);
    const cred = await navigator.credentials.create({
      publicKey: {
        challenge,
        rp: { name: 'agent-iphone', id: opt.rp_id || location.hostname },
        user: { id: userId, name: 'mobile-operator@agent-iphone', displayName: 'Mobile Operator' },
        pubKeyCredParams: [{ type: 'public-key', alg: -7 }],
        authenticatorSelection: { userVerification: 'preferred' },
      }
    });
    let pkBytes = null;
    if (typeof cred.response.getPublicKey === 'function') {
      const spki = cred.response.getPublicKey();
      if (spki) pkBytes = new Uint8Array(spki);
    }
    if (!pkBytes && cred.response.attestationObject) {
      pkBytes = extractCoseKeyFromAttestationObject(cred.response.attestationObject);
    }
    if (!pkBytes) throw new Error('Unable to extract P-256 public key from authenticator response');
    const regPayload = {
      challenge_id: opt.challenge_id,
      client_data_json_b64url: b64urlEncode(cred.response.clientDataJSON),
      credential_id: b64urlEncode(cred.rawId),
      public_key_b64url: b64urlEncode(pkBytes),
      rp_id: opt.rp_id || location.hostname,
      label: `Mobile Passkey (${opt.rp_id || location.hostname})`,
    };
    if (isRemoteOrigin || enrollCode) {
      regPayload.enrollment_token = enrollCode;
    }
    const r = await fetch('/api/passkeys/register', {
      method: 'POST',
      headers: apiHeaders(true),
      credentials: 'same-origin',
      body: JSON.stringify(regPayload)
    });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || 'Registration failed');
    enrollTokenInput.value = '';
    msgEl.textContent = 'Face ID / Touch ID passkey registered.';
    refreshPasskeys();
  } catch (e) {
    msgEl.textContent = `Passkey error: ${e.message || e}`;
  }
}
async function decideWithPasskey(cardId, decision) {
  try {
    const chResp = await fetch('/api/approvals/challenge', {
      method: 'POST',
      headers: apiHeaders(true),
      credentials: 'same-origin',
      body: JSON.stringify({ card_id: cardId, decision, rp_id: location.hostname })
    });
    const ch = await chResp.json();
    if (!chResp.ok) throw new Error(ch.error || 'Challenge failed');
    const assertion = await navigator.credentials.get({
      publicKey: {
        challenge: b64urlDecode(ch.challenge_b64url),
        rpId: ch.rp_id || location.hostname,
        allowCredentials: (ch.allow_credential_ids || []).map((id) => ({ type: 'public-key', id: b64urlDecode(id) })),
        userVerification: 'preferred',
      }
    });
    const resp = await fetch('/api/approvals/decide', {
      method: 'POST',
      headers: apiHeaders(true),
      credentials: 'same-origin',
      body: JSON.stringify({
        card_id: cardId,
        decision,
        decided_by: 'mobile-passkey-operator',
        passkey_assertion: {
          challenge_id: ch.challenge_id,
          credential_id: b64urlEncode(assertion.rawId),
          authenticator_data_b64url: b64urlEncode(assertion.response.authenticatorData),
          client_data_json_b64url: b64urlEncode(assertion.response.clientDataJSON),
          signature_b64url: b64urlEncode(assertion.response.signature),
        }
      })
    });
    const d = await resp.json();
    if (!resp.ok) throw new Error(d.error || d.code || 'Decision rejected');
    msgEl.textContent = `Verified and recorded: ${decision}`;
    pollCards();
  } catch (e) {
    msgEl.textContent = `Approval error: ${e.message || e}`;
  }
}
async function pollCards() {
  try {
    const r = await fetch('/api/approvals', { headers: apiHeaders(false), credentials: 'same-origin' });
    if (!r.ok) return;
    const d = await r.json();
    let list = d.pending || [];
    if (focusedCardId) {
      const matched = list.filter((c) => c.card_id === focusedCardId);
      if (matched.length > 0) list = matched;
    }
    cardsEl.innerHTML = '';
    if (!list.length) {
      cardsEl.innerHTML = '<div class="card"><p>No pending approvals.</p></div>';
      return;
    }
    for (const c of list) {
      const div = document.createElement('div');
      div.className = 'card';
      const h = document.createElement('h3');
      h.textContent = `[PASSKEY REQUIRED] ${(c.binding && c.binding.tool) || 'action'}`;
      const p = document.createElement('p');
      p.textContent = c.summary || '';
      const row = document.createElement('div');
      row.className = 'row';
      const ok = document.createElement('button');
      ok.className = 'approve-btn';
      ok.textContent = 'Approve (Passkey)';
      ok.onclick = () => decideWithPasskey(c.card_id, 'allow_once');
      const no = document.createElement('button');
      no.className = 'deny-btn';
      no.textContent = 'Deny';
      no.onclick = () => decideWithPasskey(c.card_id, 'deny');
      const tk = document.createElement('button');
      tk.className = 'takeover-btn';
      tk.textContent = 'Take Over';
      tk.onclick = () => decideWithPasskey(c.card_id, 'take_over');
      row.append(ok, no, tk);
      div.append(h, p, row);
      cardsEl.appendChild(div);
    }
  } catch (_) {}
}
async function bootstrapSession() {
  if (cardGrant) {
    try {
      const exBody = focusedCardId ? { grant: cardGrant, card_id: focusedCardId } : { grant: cardGrant };
      const r = await fetch('/api/approve/exchange', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        credentials: 'same-origin',
        body: JSON.stringify(exBody),
      });
      const d = await r.json();
      if (!r.ok) {
        // If the user re-tapped the push notification link after already exchanging the
        // single-use grant, probe `GET /api/approvals` with the existing scoped cookie before
        // surfacing an error so the pending card still renders seamlessly.
        let existingSessionValid = false;
        try {
          const probe = await fetch('/api/approvals', { headers: apiHeaders(false), credentials: 'same-origin' });
          if (probe.ok) {
            const pd = await probe.json();
            const pending = pd.pending || [];
            if (!focusedCardId || pending.some((c) => c.card_id === focusedCardId)) {
              existingSessionValid = true;
            }
          }
        } catch (_) {}
        if (!existingSessionValid) {
          msgEl.textContent = `Approval link error: ${d.error || d.code || 'invalid or expired grant'}`;
          return;
        }
      } else if (d.card_id) {
        focusedCardId = d.card_id;
      }
    } catch (e) {
      msgEl.textContent = `Approval link error: ${e.message || e}`;
      return;
    }
  }
  refreshPasskeys();
  pollCards();
  setInterval(pollCards, 2000);
}
bootstrapSession();
</script>
</body>
</html>
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pfws_v1_header_round_trip() {
        let payload = b"fake-jpeg-bytes";
        let frame = encode_pfws_frame(PFWS_TYPE_IMAGE, PFWS_FLAG_PAUSED, 42, payload);
        assert_eq!(frame.len(), 16 + payload.len());
        let (hdr, body) = decode_pfws_frame(&frame).unwrap();
        assert_eq!(hdr.version, PFWS_VERSION);
        assert_eq!(hdr.frame_type, PFWS_TYPE_IMAGE);
        assert_eq!(hdr.flags, PFWS_FLAG_PAUSED);
        assert_eq!(hdr.seq, 42);
        assert_eq!(hdr.payload_len, payload.len() as u32);
        assert_eq!(body, payload);
    }

    #[test]
    fn privacy_curtain_gate_blanks_pixels_when_active() {
        let gate = PrivacyCurtainGate::new(false);
        let visible = gate.gate_frame(false, 1, b"secret-screen");
        let (hdr1, body1) = decode_pfws_frame(&visible).unwrap();
        assert_eq!(hdr1.frame_type, PFWS_TYPE_IMAGE);
        assert_eq!(body1, b"secret-screen");

        assert!(gate.toggle());
        let redacted = gate.gate_frame(true, 2, b"secret-screen");
        let (hdr2, body2) = decode_pfws_frame(&redacted).unwrap();
        assert_eq!(hdr2.frame_type, PFWS_TYPE_CURTAIN);
        assert_ne!(hdr2.flags & PFWS_FLAG_CURTAIN, 0);
        assert!(!String::from_utf8_lossy(body2).contains("secret-screen"));
    }

    #[test]
    fn video_backpressure_tracks_bytes_acked_in_flight_and_pframe_drop() {
        let bp = VideoBackpressure::new(1000);
        assert_eq!(bp.in_flight(), 0);
        assert!(!bp.should_drop_pframe());

        bp.record_sent(1500);
        assert_eq!(bp.bytes_sent(), 1500);
        assert_eq!(bp.in_flight(), 1500);
        assert!(bp.should_drop_pframe());

        bp.ack_delta(600);
        assert_eq!(bp.bytes_acked(), 600);
        assert_eq!(bp.in_flight(), 900);
        assert!(!bp.should_drop_pframe());

        bp.ack_total(1500);
        assert_eq!(bp.in_flight(), 0);
    }

    #[test]
    fn rfc6455_websocket_accept_key_matches_spec_vector() {
        // Official RFC 6455 Section 1.3 test vector
        assert_eq!(
            compute_ws_accept_key("dGhlIHNhbXBsZSBub25jZQ=="),
            "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="
        );
    }

    #[test]
    fn loopback_host_and_origin_validation_rejects_external_hosts() {
        assert!(is_loopback_host("localhost"));
        assert!(is_loopback_host("localhost:8765"));
        assert!(is_loopback_host("127.0.0.1:8765"));
        assert!(is_loopback_host("[::1]:8765"));
        assert!(!is_loopback_host("evil.com"));
        assert!(!is_loopback_host("localhost.evil.com:8765"));
        assert!(!is_loopback_host("127.0.0.1.evil.com"));
        assert!(!is_loopback_host("192.168.1.5:8765"));

        assert!(is_loopback_origin("http://127.0.0.1:8765"));
        assert!(is_loopback_origin("http://localhost:8765"));
        assert!(is_loopback_origin("https://[::1]:8765"));
        assert!(!is_loopback_origin("https://evil.com"));
        assert!(!is_loopback_origin("http://localhost.evil.com"));
        assert!(!is_loopback_origin("null"));
    }

    async fn send_raw_http(addr: SocketAddr, raw: &str) -> String {
        let mut s = TcpStream::connect(addr).await.unwrap();
        s.write_all(raw.as_bytes()).await.unwrap();
        let mut buf = Vec::new();
        s.read_to_end(&mut buf).await.unwrap();
        String::from_utf8_lossy(&buf).into_owned()
    }

    #[tokio::test]
    async fn mirror_enforces_token_origin_host_and_json_content_type() {
        let tmp = tempfile::tempdir().unwrap();
        let client =
            Arc::new(PhoneClient::mock(true, false).with_runtime_dir(tmp.path().to_path_buf()));
        let state = Arc::new(MirrorState::with_token(
            client,
            2,
            Some("test-secret-token-123".into()),
        ));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let task = tokio::spawn(serve_mirror_on_listener(Arc::clone(&state), listener));

        // 1. Missing token on mutating endpoint -> 401 Unauthorized
        let unauth = send_raw_http(
            addr,
            "POST /api/pause HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}",
        )
        .await;
        assert!(unauth.starts_with("HTTP/1.1 401 "), "got: {unauth}");

        // 2. Wrong token -> 401 Unauthorized
        let wrong_tok = send_raw_http(
            addr,
            "POST /api/pause HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Mirror-Token: wrong\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}",
        )
        .await;
        assert!(wrong_tok.starts_with("HTTP/1.1 401 "), "got: {wrong_tok}");

        // 3. Cross-origin POST -> 403 Forbidden (even with valid token)
        let bad_origin = send_raw_http(
            addr,
            "POST /api/pause HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: https://evil.example\r\nX-Mirror-Token: test-secret-token-123\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}",
        )
        .await;
        assert!(bad_origin.starts_with("HTTP/1.1 403 "), "got: {bad_origin}");

        // 4. Non-loopback Host (DNS rebinding) -> 403 Forbidden
        let bad_host =
            send_raw_http(addr, "GET / HTTP/1.1\r\nHost: rebind.evil.example\r\n\r\n").await;
        assert!(bad_host.starts_with("HTTP/1.1 403 "), "got: {bad_host}");

        // 5. Cross-site Sec-Fetch-Site -> 403 Forbidden
        let bad_sfs = send_raw_http(
            addr,
            "POST /api/pause HTTP/1.1\r\nHost: 127.0.0.1\r\nSec-Fetch-Site: cross-site\r\nX-Mirror-Token: test-secret-token-123\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}",
        )
        .await;
        assert!(bad_sfs.starts_with("HTTP/1.1 403 "), "got: {bad_sfs}");

        // 6. Non-JSON Content-Type on mutating POST -> 415 Unsupported Media Type
        let bad_ct = send_raw_http(
            addr,
            "POST /api/pause HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Mirror-Token: test-secret-token-123\r\nContent-Type: text/plain\r\nContent-Length: 2\r\n\r\n{}",
        )
        .await;
        assert!(bad_ct.starts_with("HTTP/1.1 415 "), "got: {bad_ct}");

        // 7. Authorization: Bearer <token> accepted on API endpoints
        let bearer_ok = send_raw_http(
            addr,
            "GET /api/status HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer test-secret-token-123\r\n\r\n",
        )
        .await;
        assert!(bearer_ok.starts_with("HTTP/1.1 200 "), "got: {bearer_ok}");

        // 8. WebSocket /stream rejects missing token with 401
        let ws_unauth = send_raw_http(
            addr,
            "GET /stream HTTP/1.1\r\nHost: 127.0.0.1\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n",
        )
        .await;
        assert!(ws_unauth.starts_with("HTTP/1.1 401 "), "got: {ws_unauth}");

        // 9. Unauthenticated GET / NEVER leaks the mirror secret token in HTML
        let root_html = send_raw_http(addr, "GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n").await;
        assert!(root_html.starts_with("HTTP/1.1 200 "), "got: {root_html}");
        assert!(
            !root_html.contains(state.token()),
            "GET / response body must NEVER contain state.token()"
        );
        assert!(root_html.contains("URLSearchParams"));
        assert!(root_html.contains("tokenInput"));

        task.abort();
    }

    #[tokio::test]
    async fn mirror_unifies_core_approval_broker_steering_and_takeover_guard() {
        let tmp = tempfile::tempdir().unwrap();
        let client = Arc::new(
            PhoneClient::mock(true, false)
                .with_runtime_dir(tmp.path().to_path_buf())
                .with_skip_ambient_harness_check_for_test(true),
        );
        let state = Arc::new(MirrorState::new(Arc::clone(&client), 2));
        let tok = state.token().to_string();
        assert!(tok.len() >= 32, "generated token must have high entropy");

        state.backpressure.record_sent(4096);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let task = tokio::spawn(serve_mirror_on_listener(Arc::clone(&state), listener));

        // Viewer HTML reads the token client-side via URLSearchParams / token input and NEVER leaks state.token()
        let html = send_raw_http(addr, "GET / HTTP/1.1\r\nHost: localhost\r\n\r\n").await;
        assert!(html.contains("One-Click Take Over"));
        assert!(html.contains("Privacy Curtain"));
        assert!(!html.contains(&tok), "GET / must never embed state.token()");
        assert!(html.contains("URLSearchParams"));
        assert!(html.contains("X-Mirror-Token"));

        // POST /api/pause triggers core TakeoverObservationGuard::on_takeover()
        let pause = send_raw_http(
            addr,
            &format!(
                "POST /api/pause HTTP/1.1\r\nHost: localhost\r\nOrigin: http://localhost\r\nX-Mirror-Token: {tok}\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{{}}"
            ),
        )
        .await;
        assert!(pause.contains("\"paused\":true"), "got: {pause}");
        assert!(client.takeover_guard().status().in_takeover);
        assert_eq!(
            client
                .takeover_guard()
                .check_mutating_action("tap")
                .unwrap_err()
                .code(),
            "TAKEOVER_ACTIVE"
        );

        // POST /api/resume invokes resume_local_operator() + on_handback()
        let resume = send_raw_http(
            addr,
            &format!(
                "POST /api/resume HTTP/1.1\r\nHost: localhost\r\nOrigin: http://localhost\r\nX-Mirror-Token: {tok}\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{{}}"
            ),
        )
        .await;
        assert!(resume.contains("\"paused\":false"), "got: {resume}");
        assert!(!client.takeover_guard().status().in_takeover);
        assert!(client.takeover_guard().status().requires_fresh_observe);
        assert_eq!(
            client
                .takeover_guard()
                .check_mutating_action("tap")
                .unwrap_err()
                .code(),
            "OBSERVATION_INVALIDATED"
        );

        // POST /api/curtain
        let curtain = send_raw_http(
            addr,
            &format!(
                "POST /api/curtain HTTP/1.1\r\nHost: localhost\r\nX-Mirror-Token: {tok}\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{{}}"
            ),
        )
        .await;
        assert!(curtain.contains("\"curtain_active\":true"));

        // Video byte-ack backpressure endpoint
        let ack_body = r#"{"bytes":1024}"#;
        let ack = send_raw_http(
            addr,
            &format!(
                "POST /api/video/ack HTTP/1.1\r\nHost: localhost\r\nX-Mirror-Token: {tok}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                ack_body.len(),
                ack_body
            ),
        )
        .await;
        assert!(ack.contains("\"bytes_acked\":1024"));
        assert!(ack.contains("\"in_flight\":3072"));

        // Mid-run steering POST /api/say -> unified with client.steering()
        let say_body = r#"{"text":"Switch to Settings instead","author":"minpeter"}"#;
        let say = send_raw_http(
            addr,
            &format!(
                "POST /api/say HTTP/1.1\r\nHost: localhost\r\nX-Mirror-Token: {tok}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                say_body.len(),
                say_body
            ),
        )
        .await;
        assert!(say.contains("\"pending\":1"), "got: {say}");
        assert_eq!(client.steering().pending_count(), 1);

        let drained = send_raw_http(
            addr,
            &format!(
                "GET /api/say/drain HTTP/1.1\r\nHost: localhost\r\nX-Mirror-Token: {tok}\r\n\r\n"
            ),
        )
        .await;
        assert!(drained.contains("Switch to Settings instead"));
        assert!(drained.contains("\"count\":1"));
        assert_eq!(client.steering().pending_count(), 0);

        // Human approval cards unified directly with core client.approval_broker()
        let args = serde_json::json!({"selector": "Send $500"});
        let card = client.approval_broker().request_approval(
            "sess-1",
            "dev-1",
            "lease-1",
            "tap",
            &args,
            "Confirm Wire Transfer",
            None,
            false,
        );
        // Simulate card originating from an external agent PID (distinct from mirror server process).
        client.approval_broker().set_card_creator_for_test(
            &card.card_id,
            Some(999_993),
            Vec::new(),
        );
        let list = send_raw_http(
            addr,
            &format!(
                "GET /api/approvals HTTP/1.1\r\nHost: localhost\r\nX-Mirror-Token: {tok}\r\n\r\n"
            ),
        )
        .await;
        assert!(list.contains("Confirm Wire Transfer"), "got: {list}");
        assert!(list.contains("\"pending_count\":1"));

        let dec_body = serde_json::json!({
            "card_id": card.card_id,
            "decision": "allow_once",
            "decided_by": "operator-alice"
        })
        .to_string();
        let decided = send_raw_http(
            addr,
            &format!(
                "POST /api/approvals/decide HTTP/1.1\r\nHost: localhost\r\nX-Mirror-Token: {tok}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                dec_body.len(),
                dec_body
            ),
        )
        .await;
        assert!(
            decided.contains("\"decision\":\"allow_once\""),
            "got: {decided}"
        );

        // Verify the decision is reflected in the core ApprovalBroker and passes single-use enforcement
        let outcome = client
            .approval_broker()
            .enforce_approval(&card.card_id, "sess-1", "dev-1", "lease-1", "tap", &args)
            .unwrap();
        assert_eq!(outcome.decision, ApprovalDecisionKind::AllowOnce);

        let list_after = send_raw_http(
            addr,
            &format!(
                "GET /api/approvals HTTP/1.1\r\nHost: localhost\r\nX-Mirror-Token: {tok}\r\n\r\n"
            ),
        )
        .await;
        assert!(list_after.contains("\"pending_count\":0"));

        task.abort();
    }

    async fn read_ws_binary_payload(reader: &mut BufReader<TcpStream>) -> Vec<u8> {
        let mut hdr = [0u8; 2];
        reader.read_exact(&mut hdr).await.unwrap();
        assert_eq!(hdr[0], 0x82, "expected binary WS frame");
        let len = match hdr[1] & 0x7F {
            126 => {
                let mut ext = [0u8; 2];
                reader.read_exact(&mut ext).await.unwrap();
                u16::from_be_bytes(ext) as usize
            }
            127 => {
                let mut ext = [0u8; 8];
                reader.read_exact(&mut ext).await.unwrap();
                u64::from_be_bytes(ext) as usize
            }
            n => n as usize,
        };
        let mut payload = vec![0u8; len];
        reader.read_exact(&mut payload).await.unwrap();
        payload
    }

    #[tokio::test]
    async fn mirror_ws_streams_live_hevc_with_gop_shedding_and_zero_disk_jpeg_fallback() {
        use agent_iphone_core::{ControlPolicy, LiveHevcFrame, MockPhoneBackend, PhoneBackend};

        let tmp = tempfile::tempdir().unwrap();
        let backend = Arc::new(MockPhoneBackend::default());
        backend.mock_hevc_enabled.store(true, Ordering::Release);
        *backend.mock_hevc_keyframe.lock().unwrap() = Some(LiveHevcFrame {
            seq: 1,
            rtp_timestamp: 90000,
            is_keyframe: true,
            width: Some(393),
            height: Some(852),
            annex_b: vec![0, 0, 0, 1, 0x40, 0x01, 0, 0, 0, 1, 0x26, 0x01],
        });

        let client = Arc::new(
            PhoneClient::new(
                Arc::clone(&backend) as Arc<dyn PhoneBackend>,
                ControlPolicy::new(true, false),
            )
            .with_runtime_dir(tmp.path().to_path_buf())
            .with_skip_ambient_harness_check_for_test(true),
        );
        let state = Arc::new(MirrorState::with_token(
            Arc::clone(&client),
            30,
            Some("ws-test-token".into()),
        ));

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv_task = tokio::spawn(serve_mirror_on_listener(Arc::clone(&state), listener));

        // 1. Connect WS in default live HEVC mode
        let mut ws = TcpStream::connect(addr).await.unwrap();
        ws.write_all(
            b"GET /stream?token=ws-test-token HTTP/1.1\r\n\
              Host: localhost\r\n\
              Upgrade: websocket\r\n\
              Connection: Upgrade\r\n\
              Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n",
        )
        .await
        .unwrap();
        let mut reader = BufReader::new(ws);
        loop {
            let mut line = String::new();
            reader.read_line(&mut line).await.unwrap();
            if line == "\r\n" {
                break;
            }
        }

        // First frame must be the cached initial IDR keyframe (`PFWS_TYPE_HEVC`, `PFWS_FLAG_KEYFRAME`)
        let f1 = read_ws_binary_payload(&mut reader).await;
        let (h1, b1) = decode_pfws_frame(&f1).unwrap();
        assert_eq!(h1.frame_type, PFWS_TYPE_HEVC);
        assert_ne!(h1.flags & PFWS_FLAG_KEYFRAME, 0);
        assert_eq!(b1, &[0, 0, 0, 1, 0x40, 0x01, 0, 0, 0, 1, 0x26, 0x01]);

        // Force backpressure over high-water mark (2 MiB) and push a P-frame, another P-frame,
        // and then a new IDR keyframe: BOTH P-frames must be shed cleanly and only the IDR delivered!
        state.backpressure.record_sent(3 * 1024 * 1024);
        let _ = backend.mock_hevc_tx.send(LiveHevcFrame {
            seq: 2,
            rtp_timestamp: 93000,
            is_keyframe: false,
            width: Some(393),
            height: Some(852),
            annex_b: vec![0, 0, 0, 1, 0x02, 0x01],
        });
        // Even if client acks mid-GOP, second P-frame in broken GOP must still wait for next IDR!
        tokio::time::sleep(Duration::from_millis(15)).await;
        state.backpressure.ack_total(4 * 1024 * 1024);
        let _ = backend.mock_hevc_tx.send(LiveHevcFrame {
            seq: 3,
            rtp_timestamp: 96000,
            is_keyframe: false,
            width: Some(393),
            height: Some(852),
            annex_b: vec![0, 0, 0, 1, 0x02, 0x01, 0x99],
        });
        let _ = backend.mock_hevc_tx.send(LiveHevcFrame {
            seq: 4,
            rtp_timestamp: 99000,
            is_keyframe: true,
            width: Some(393),
            height: Some(852),
            annex_b: vec![0, 0, 0, 1, 0x26, 0x01, 0xAA],
        });

        let f2 = read_ws_binary_payload(&mut reader).await;
        let (h2, b2) = decode_pfws_frame(&f2).unwrap();
        assert_eq!(h2.frame_type, PFWS_TYPE_HEVC);
        assert_ne!(
            h2.flags & PFWS_FLAG_KEYFRAME,
            0,
            "must resume on IDR keyframe"
        );
        assert_eq!(b2, &[0, 0, 0, 1, 0x26, 0x01, 0xAA]);
        assert!(state.backpressure.dropped_pframes() >= 1);
        drop(reader);

        // 2. Connect WS with `?mode=jpeg` fallback and verify valid JPEG + ZERO disk files in screenshots/
        let mut ws_jpg = TcpStream::connect(addr).await.unwrap();
        ws_jpg
            .write_all(
                b"GET /stream?token=ws-test-token&mode=jpeg HTTP/1.1\r\n\
                  Host: localhost\r\n\
                  Upgrade: websocket\r\n\
                  Connection: Upgrade\r\n\
                  Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n",
            )
            .await
            .unwrap();
        let mut jpg_reader = BufReader::new(ws_jpg);
        loop {
            let mut line = String::new();
            jpg_reader.read_line(&mut line).await.unwrap();
            if line == "\r\n" {
                break;
            }
        }
        let fj = read_ws_binary_payload(&mut jpg_reader).await;
        let (hj, bj) = decode_pfws_frame(&fj).unwrap();
        assert_eq!(hj.frame_type, PFWS_TYPE_IMAGE);
        assert_eq!(&bj[0..2], &[0xFF, 0xD8], "must stream valid JPEG bytes");
        assert!(
            !tmp.path().join("screenshots").exists(),
            "serve-mirror JPEG fallback must write zero temp files to runtime_dir/screenshots"
        );

        srv_task.abort();
    }

    #[tokio::test]
    async fn r4_claude_b1_mirror_blocks_agent_startup_and_decide_self_approval_and_isolates_viewer_backpressure()
     {
        let tmp = tempfile::tempdir().unwrap();
        let client =
            Arc::new(PhoneClient::mock(true, false).with_runtime_dir(tmp.path().to_path_buf()));

        // Register current process PID as an active AI agent in `<runtime_dir>/active_agent_pids.json`
        agent_iphone_core::register_active_agent_pids_in_dir(tmp.path(), std::process::id())
            .unwrap();

        // 1. Agent subprocess trying to spawn `serve_mirror` directly is rejected at startup!
        let start_err = serve_mirror(
            Arc::clone(&client),
            "127.0.0.1:0".parse().unwrap(),
            2,
            Some("agent-tok".into()),
        )
        .await
        .unwrap_err();
        assert!(
            start_err.to_string().contains("SELF_APPROVAL_BLOCKED"),
            "expected SELF_APPROVAL_BLOCKED on serve_mirror startup, got: {start_err}"
        );

        // 2. Even on a pre-bound `serve_mirror_on_listener` inside an agent tree,
        //    `POST /api/approvals/decide` MUST fail closed with 403 `SELF_APPROVAL_BLOCKED`!
        let args = serde_json::json!({"selector": "Delete Account"});
        let card = client.approval_broker().request_approval(
            "sess-b1",
            "dev-b1",
            "lease-b1",
            "tap",
            &args,
            "Delete Account",
            None,
            false,
        );
        let state = Arc::new(MirrorState::with_token(
            Arc::clone(&client),
            10,
            Some("b1-test-tok".into()),
        ));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let task = tokio::spawn(serve_mirror_on_listener(Arc::clone(&state), listener));

        let dec_body = serde_json::json!({
            "card_id": card.card_id,
            "decision": "allow_once",
            "decided_by": "sneaky-agent"
        })
        .to_string();
        let resp = send_raw_http(
            addr,
            &format!(
                "POST /api/approvals/decide HTTP/1.1\r\nHost: localhost\r\nX-Mirror-Token: b1-test-tok\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                dec_body.len(),
                dec_body
            ),
        )
        .await;
        assert!(
            resp.starts_with("HTTP/1.1 403 "),
            "expected 403 Forbidden: {resp}"
        );
        assert!(resp.contains("SELF_APPROVAL_BLOCKED"), "got: {resp}");
        assert_eq!(
            client.approval_broker().list_pending().len(),
            1,
            "card must remain pending after blocked self-approval attempt"
        );

        // 3. Per-viewer VideoBackpressure isolation: viewer-a lag never starves viewer-b!
        let bp_a = state.resolve_viewer_backpressure(Some("viewer-a"));
        let bp_b = state.resolve_viewer_backpressure(Some("viewer-b"));
        bp_a.record_sent(4 * 1024 * 1024);
        assert!(bp_a.should_drop_pframe());
        assert!(
            !bp_b.should_drop_pframe(),
            "viewer-b must have independent backpressure budget"
        );
        let ack_a = r#"{"bytes":3145728,"viewer_id":"viewer-a"}"#;
        let ack_resp = send_raw_http(
            addr,
            &format!(
                "POST /api/video/ack HTTP/1.1\r\nHost: localhost\r\nX-Mirror-Token: b1-test-tok\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                ack_a.len(),
                ack_a
            ),
        )
        .await;
        assert!(ack_resp.starts_with("HTTP/1.1 200 "), "got: {ack_resp}");
        assert!(!bp_a.should_drop_pframe());

        task.abort();
    }

    fn http_json_body(raw_http: &str) -> Value {
        let (_, body) = raw_http.split_once("\r\n\r\n").unwrap();
        serde_json::from_str(body).unwrap()
    }

    #[tokio::test]
    async fn mirror_webauthn_es256_passkey_and_remote_approval_end_to_end() {
        use agent_iphone_core::approval::Es256WebAuthnSigner;

        let tmp = tempfile::tempdir().unwrap();
        let client = Arc::new(
            PhoneClient::mock(true, false)
                .with_runtime_dir(tmp.path().to_path_buf())
                .with_skip_ambient_harness_check_for_test(true),
        );
        let state = Arc::new(MirrorState::with_options(
            Arc::clone(&client),
            5,
            Some("remote-secret-token-256bit".into()),
            true,
        ));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let task = tokio::spawn(serve_mirror_on_listener(Arc::clone(&state), listener));

        let remote_host = "macbook.tailnet.ts.net:8765";
        let remote_rp = "macbook.tailnet.ts.net";
        let tok = "remote-secret-token-256bit";

        // 1. Unauthenticated non-loopback `GET /approve` serves ONLY the static HTML shell
        //    (ZERO card data, ZERO Set-Cookie), while unauthenticated API requests are rejected with 401!
        let unauth_approve_shell = send_raw_http(
            addr,
            &format!("GET /approve HTTP/1.1\r\nHost: {remote_host}\r\n\r\n"),
        )
        .await;
        assert!(
            unauth_approve_shell.starts_with("HTTP/1.1 200 "),
            "static /approve shell should serve without admin token when remote approval enabled, got: {unauth_approve_shell}"
        );
        assert!(
            !unauth_approve_shell.contains("Set-Cookie:"),
            "unauthenticated /approve shell must NEVER set an auth cookie, got: {unauth_approve_shell}"
        );
        let unauth_remote_api = send_raw_http(
            addr,
            &format!("GET /api/approvals HTTP/1.1\r\nHost: {remote_host}\r\n\r\n"),
        )
        .await;
        assert!(
            unauth_remote_api.starts_with("HTTP/1.1 401 "),
            "unauthenticated remote /api/approvals must be rejected with 401, got: {unauth_remote_api}"
        );

        // 2. Authenticated mobile GET /approve?token=... returns 200 + HttpOnly SameSite=Strict cookie
        let mobile_page = send_raw_http(
            addr,
            &format!("GET /approve?token={tok} HTTP/1.1\r\nHost: {remote_host}\r\n\r\n"),
        )
        .await;
        assert!(
            mobile_page.starts_with("HTTP/1.1 200 "),
            "got: {mobile_page}"
        );
        assert!(
            mobile_page.contains("Set-Cookie: agent_iphone_mirror_token=")
                && mobile_page.contains("HttpOnly; SameSite=Strict"),
            "expected HttpOnly SameSite=Strict cookie header, got: {mobile_page}"
        );
        assert!(mobile_page.contains("Remote Passkey Approval"));

        // 3a. Non-loopback requests to forbidden routes (invite minting, revocation, input, pause,
        //     resume, mirror root, WS stream) MUST return 403 REMOTE_ENDPOINT_FORBIDDEN!
        let signer = Es256WebAuthnSigner::generate().unwrap();
        let unchallenged_reg = serde_json::json!({
            "credential_id": "cred-remote-iphone",
            "public_key_b64url": signer.public_key_spki_b64url(),
            "label": "iPhone Face ID"
        })
        .to_string();
        for (method_path, body_opt) in [
            ("GET /", None),
            ("GET /stream", None),
            ("POST /api/passkeys/enroll-invite", Some("{}")),
            (
                "POST /api/passkeys/revoke",
                Some(r#"{"credential_id":"cred-remote-iphone"}"#),
            ),
            ("POST /api/pause", Some("{}")),
            ("POST /api/resume", Some("{}")),
            (
                "POST /api/input",
                Some(r#"{"action":"tap","x":100,"y":200}"#),
            ),
            ("POST /api/curtain", Some("{}")),
            ("POST /api/say", Some(r#"{"text":"hi"}"#)),
        ] {
            let raw_req = if let Some(b) = body_opt {
                format!(
                    "{method_path} HTTP/1.1\r\nHost: {remote_host}\r\nOrigin: https://{remote_host}\r\nCookie: agent_iphone_mirror_token={tok}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                    b.len(),
                    b
                )
            } else {
                format!(
                    "{method_path} HTTP/1.1\r\nHost: {remote_host}\r\nX-Mirror-Token: {tok}\r\n\r\n"
                )
            };
            let forbidden = send_raw_http(addr, &raw_req).await;
            assert!(
                forbidden.starts_with("HTTP/1.1 403 ")
                    && forbidden.contains("REMOTE_ENDPOINT_FORBIDDEN"),
                "expected 403 REMOTE_ENDPOINT_FORBIDDEN for remote {method_path}, got: {forbidden}"
            );
        }

        // 3a-2. Remote POST /api/passkeys/register/options and POST /api/passkeys/register
        //       WITHOUT enrollment_token MUST return 403 REMOTE_ENROLLMENT_TOKEN_REQUIRED!
        for (method_path, body) in [
            ("POST /api/passkeys/register/options", "{}"),
            ("POST /api/passkeys/register", unchallenged_reg.as_str()),
        ] {
            let no_tok = send_raw_http(
                addr,
                &format!(
                    "{method_path} HTTP/1.1\r\nHost: {remote_host}\r\nOrigin: https://{remote_host}\r\nCookie: agent_iphone_mirror_token={tok}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                    body.len(),
                    body
                ),
            )
            .await;
            assert!(
                no_tok.starts_with("HTTP/1.1 403 ")
                    && no_tok.contains("REMOTE_ENROLLMENT_TOKEN_REQUIRED"),
                "expected 403 REMOTE_ENROLLMENT_TOKEN_REQUIRED for remote {method_path}, got: {no_tok}"
            );
        }

        // 3b. Loopback POST /api/passkeys/register without server registration challenge -> 400
        let loopback_no_ch = send_raw_http(
            addr,
            &format!(
                "POST /api/passkeys/register HTTP/1.1\r\nHost: localhost\r\nX-Mirror-Token: {tok}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                unchallenged_reg.len(),
                unchallenged_reg
            ),
        )
        .await;
        assert!(
            loopback_no_ch.starts_with("HTTP/1.1 400 ")
                && loopback_no_ch.contains("PASSKEY_CHALLENGE_REQUIRED"),
            "got: {loopback_no_ch}"
        );

        // 3c. Mint one-time enrollment invite on loopback POST /api/passkeys/enroll-invite,
        //     then execute BOTH register/options AND register over the real non-loopback
        //     Host + Origin (browser-compatible WebAuthn remote enrollment!).
        let invite_req_body =
            serde_json::json!({ "rp_id": remote_rp, "ttl_secs": 300 }).to_string();
        let invite_resp = send_raw_http(
            addr,
            &format!(
                "POST /api/passkeys/enroll-invite HTTP/1.1\r\nHost: localhost\r\nX-Mirror-Token: {tok}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                invite_req_body.len(),
                invite_req_body
            ),
        )
        .await;
        assert!(
            invite_resp.starts_with("HTTP/1.1 200 "),
            "got: {invite_resp}"
        );
        let invite_json = http_json_body(&invite_resp);
        let enrollment_token = invite_json["enrollment_token"]
            .as_str()
            .unwrap()
            .to_string();
        assert!(!enrollment_token.is_empty());

        let opt_body = serde_json::json!({
            "rp_id": remote_rp,
            "enrollment_token": enrollment_token,
        })
        .to_string();
        let opt_resp = send_raw_http(
            addr,
            &format!(
                "POST /api/passkeys/register/options HTTP/1.1\r\nHost: {remote_host}\r\nOrigin: https://{remote_host}\r\nX-Mirror-Token: {tok}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                opt_body.len(),
                opt_body
            ),
        )
        .await;
        assert!(opt_resp.starts_with("HTTP/1.1 200 "), "got: {opt_resp}");
        let opt_json = http_json_body(&opt_resp);
        let reg_cd = serde_json::json!({
            "type": "webauthn.create",
            "challenge": opt_json["challenge_b64url"].as_str().unwrap(),
            "origin": format!("https://{remote_rp}"),
            "crossOrigin": false,
        });
        let reg_cd_b64 = base64::engine::general_purpose::URL_SAFE_NO_PAD
            .encode(serde_json::to_vec(&reg_cd).unwrap());
        let reg_body = serde_json::json!({
            "enrollment_token": enrollment_token,
            "challenge_id": opt_json["challenge_id"].as_str().unwrap(),
            "client_data_json_b64url": reg_cd_b64,
            "credential_id": "cred-remote-iphone",
            "public_key_b64url": signer.public_key_spki_b64url(),
            "rp_id": remote_rp,
            "label": "iPhone Face ID"
        })
        .to_string();
        let reg_resp = send_raw_http(
            addr,
            &format!(
                "POST /api/passkeys/register HTTP/1.1\r\nHost: {remote_host}\r\nOrigin: https://{remote_host}\r\nX-Mirror-Token: {tok}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                reg_body.len(),
                reg_body
            ),
        )
        .await;
        assert!(reg_resp.starts_with("HTTP/1.1 200 "), "got: {reg_resp}");
        let reg_json = http_json_body(&reg_resp);
        assert_eq!(reg_json["passkey"]["rp_id"], remote_rp);

        // Replaying the consumed enrollment_token on either options OR register MUST fail with 403!
        let replay_opt = send_raw_http(
            addr,
            &format!(
                "POST /api/passkeys/register/options HTTP/1.1\r\nHost: {remote_host}\r\nOrigin: https://{remote_host}\r\nX-Mirror-Token: {tok}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                opt_body.len(),
                opt_body
            ),
        )
        .await;
        assert!(
            replay_opt.starts_with("HTTP/1.1 403 ")
                && replay_opt.contains("PASSKEY_ENROLLMENT_INVITE_CONSUMED"),
            "got: {replay_opt}"
        );

        let replay_reg = send_raw_http(
            addr,
            &format!(
                "POST /api/passkeys/register HTTP/1.1\r\nHost: {remote_host}\r\nOrigin: https://{remote_host}\r\nX-Mirror-Token: {tok}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                reg_body.len(),
                reg_body
            ),
        )
        .await;
        assert!(
            replay_reg.starts_with("HTTP/1.1 403 ")
                && replay_reg.contains("PASSKEY_ENROLLMENT_INVITE_CONSUMED"),
            "got: {replay_reg}"
        );

        // List passkeys confirms persistence
        let list_pk = send_raw_http(
            addr,
            &format!(
                "GET /api/passkeys HTTP/1.1\r\nHost: {remote_host}\r\nX-Mirror-Token: {tok}\r\n\r\n"
            ),
        )
        .await;
        assert!(list_pk.starts_with("HTTP/1.1 200 "), "got: {list_pk}");
        assert_eq!(http_json_body(&list_pk)["count"], 1);

        // Create a pending approval card (even with requires_passkey=false, remote host MUST require passkey!)
        let args = serde_json::json!({"label": "Confirm Payment"});
        let card = client.approval_broker().request_approval(
            "sess-remote",
            "dev-remote",
            "lease-remote",
            "tap",
            &args,
            "Confirm Payment",
            None,
            false,
        );
        // Simulate card originating from an external agent PID (distinct from mirror server process).
        client.approval_broker().set_card_creator_for_test(
            &card.card_id,
            Some(999_994),
            Vec::new(),
        );

        // 4. Non-loopback POST /api/approvals/decide WITHOUT passkey_assertion -> 403 REMOTE_PASSKEY_REQUIRED
        let no_pk_body = serde_json::json!({
            "card_id": card.card_id,
            "decision": "allow_once"
        })
        .to_string();
        let no_pk_resp = send_raw_http(
            addr,
            &format!(
                "POST /api/approvals/decide HTTP/1.1\r\nHost: {remote_host}\r\nOrigin: https://{remote_host}\r\nX-Mirror-Token: {tok}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                no_pk_body.len(),
                no_pk_body
            ),
        )
        .await;
        assert!(no_pk_resp.starts_with("HTTP/1.1 403 "), "got: {no_pk_resp}");
        assert!(
            no_pk_resp.contains("REMOTE_PASSKEY_REQUIRED"),
            "got: {no_pk_resp}"
        );

        // 5. Issue challenge via POST /api/approvals/challenge
        let ch_req_body = serde_json::json!({
            "card_id": card.card_id,
            "decision": "allow_once"
        })
        .to_string();
        let ch_resp = send_raw_http(
            addr,
            &format!(
                "POST /api/approvals/challenge HTTP/1.1\r\nHost: {remote_host}\r\nOrigin: https://{remote_host}\r\nX-Mirror-Token: {tok}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                ch_req_body.len(),
                ch_req_body
            ),
        )
        .await;
        assert!(ch_resp.starts_with("HTTP/1.1 200 "), "got: {ch_resp}");
        let ch_json = http_json_body(&ch_resp);
        assert_eq!(ch_json["rp_id"], remote_rp);
        assert_eq!(ch_json["allow_credential_ids"][0], "cred-remote-iphone");

        // 6. Sign real WebAuthn ES256 assertion and submit via POST /api/approvals/decide -> 200 OK
        let assertion = signer
            .sign_assertion(
                remote_rp,
                ch_json["challenge_id"].as_str().unwrap(),
                ch_json["challenge_b64url"].as_str().unwrap(),
                "cred-remote-iphone",
                1,
            )
            .unwrap();
        let ok_dec_body = serde_json::json!({
            "card_id": card.card_id,
            "decision": "allow_once",
            "decided_by": "mobile-passkey",
            "passkey_assertion": assertion,
        })
        .to_string();
        let ok_dec_resp = send_raw_http(
            addr,
            &format!(
                "POST /api/approvals/decide HTTP/1.1\r\nHost: {remote_host}\r\nOrigin: https://{remote_host}\r\nX-Mirror-Token: {tok}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                ok_dec_body.len(),
                ok_dec_body
            ),
        )
        .await;
        assert!(
            ok_dec_resp.starts_with("HTTP/1.1 200 "),
            "got: {ok_dec_resp}"
        );
        assert!(ok_dec_resp.contains("\"decision\":\"allow_once\""));

        let outcome = client
            .approval_broker()
            .enforce_approval(
                &card.card_id,
                "sess-remote",
                "dev-remote",
                "lease-remote",
                "tap",
                &args,
            )
            .unwrap();
        assert_eq!(outcome.decision, ApprovalDecisionKind::AllowOnce);

        task.abort();
    }

    #[tokio::test]
    async fn mirror_interactive_takeover_input_requires_pause_and_dispatches_to_backend() {
        use agent_iphone_core::{ControlPolicy, MockPhoneBackend, PhoneBackend};

        let tmp = tempfile::tempdir().unwrap();
        let backend = Arc::new(MockPhoneBackend::default());
        let client = Arc::new(
            PhoneClient::new(
                Arc::clone(&backend) as Arc<dyn PhoneBackend>,
                ControlPolicy::new(true, false),
            )
            .with_runtime_dir(tmp.path().to_path_buf())
            .with_skip_ambient_harness_check_for_test(true),
        );
        let state = Arc::new(MirrorState::with_token(
            Arc::clone(&client),
            5,
            Some("takeover-tok-123".into()),
        ));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let task = tokio::spawn(serve_mirror_on_listener(Arc::clone(&state), listener));
        let tok = "takeover-tok-123";

        // 1. Before Human Take Over is active, POST /api/input MUST return 409 TAKEOVER_REQUIRED
        let tap_body = r#"{"action":"tap","x":196.5,"y":426.0}"#;
        let blocked = send_raw_http(
            addr,
            &format!(
                "POST /api/input HTTP/1.1\r\nHost: localhost\r\nX-Mirror-Token: {tok}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                tap_body.len(),
                tap_body
            ),
        )
        .await;
        assert!(blocked.starts_with("HTTP/1.1 409 "), "got: {blocked}");
        assert!(blocked.contains("TAKEOVER_REQUIRED"), "got: {blocked}");
        assert!(backend.actions.lock().await.is_empty());

        // 2. Activate Human Take Over via POST /api/pause
        let pause = send_raw_http(
            addr,
            &format!(
                "POST /api/pause HTTP/1.1\r\nHost: localhost\r\nX-Mirror-Token: {tok}\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{{}}"
            ),
        )
        .await;
        assert!(pause.starts_with("HTTP/1.1 200 "), "got: {pause}");
        let baseline_actions = backend.actions.lock().await.len();

        // 3. Dispatch tap, long_press, drag, scroll, type_text, press_key, and home -> all 200 OK
        for payload in [
            r#"{"action":"tap","x":196.5,"y":426.0}"#,
            r#"{"action":"long_press","x":100,"y":200,"duration":0.7}"#,
            r#"{"action":"drag","x":50,"y":600,"x2":50,"y2":200,"duration":0.25}"#,
            r#"{"action":"scroll","direction":"down"}"#,
            r#"{"action":"type_text","text":"hello human"}"#,
            r#"{"action":"press_key","key":"Backspace"}"#,
            r#"{"action":"home"}"#,
        ] {
            let resp = send_raw_http(
                addr,
                &format!(
                    "POST /api/input HTTP/1.1\r\nHost: localhost\r\nX-Mirror-Token: {tok}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                    payload.len(),
                    payload
                ),
            )
            .await;
            assert!(
                resp.starts_with("HTTP/1.1 200 "),
                "payload={payload} got: {resp}"
            );
        }
        assert_eq!(backend.actions.lock().await.len(), baseline_actions + 7);

        // 4. Resume AI -> POST /api/input is blocked with 409 TAKEOVER_REQUIRED again
        let resume = send_raw_http(
            addr,
            &format!(
                "POST /api/resume HTTP/1.1\r\nHost: localhost\r\nX-Mirror-Token: {tok}\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{{}}"
            ),
        )
        .await;
        assert!(resume.starts_with("HTTP/1.1 200 "), "got: {resume}");

        let blocked_again = send_raw_http(
            addr,
            &format!(
                "POST /api/input HTTP/1.1\r\nHost: localhost\r\nX-Mirror-Token: {tok}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                tap_body.len(),
                tap_body
            ),
        )
        .await;
        assert!(
            blocked_again.starts_with("HTTP/1.1 409 "),
            "got: {blocked_again}"
        );
        assert!(blocked_again.contains("TAKEOVER_REQUIRED"));

        task.abort();
    }

    #[tokio::test]
    async fn n4_malformed_public_key_does_not_burn_remote_enrollment_invite() {
        let tmp = tempfile::tempdir().unwrap();
        let client = Arc::new(
            PhoneClient::mock(true, false)
                .with_runtime_dir(tmp.path().to_path_buf())
                .with_skip_ambient_harness_check_for_test(true),
        );
        let tok = "n4-remote-secret-token";
        let state = Arc::new(MirrorState::with_options(
            Arc::clone(&client),
            2,
            Some(tok.into()),
            true,
        ));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let task = tokio::spawn(serve_mirror_on_listener(Arc::clone(&state), listener));

        let remote_rp = "n4-iphone.tailnet.ts.net";
        let remote_host = format!("{remote_rp}:8765");
        let signer = agent_iphone_core::Es256WebAuthnSigner::generate().unwrap();

        // 1. Mint one-time remote enrollment invite from loopback.
        let invite_req_body =
            serde_json::json!({ "rp_id": remote_rp, "ttl_secs": 300 }).to_string();
        let invite_resp = send_raw_http(
            addr,
            &format!(
                "POST /api/passkeys/enroll-invite HTTP/1.1\r\nHost: localhost\r\nX-Mirror-Token: {tok}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                invite_req_body.len(),
                invite_req_body
            ),
        )
        .await;
        assert!(
            invite_resp.starts_with("HTTP/1.1 200 "),
            "got: {invite_resp}"
        );
        let enrollment_token = http_json_body(&invite_resp)["enrollment_token"]
            .as_str()
            .unwrap()
            .to_string();

        // 2. Request registration challenge with the invite.
        let opt_body = serde_json::json!({
            "rp_id": remote_rp,
            "enrollment_token": enrollment_token,
        })
        .to_string();
        let opt_resp = send_raw_http(
            addr,
            &format!(
                "POST /api/passkeys/register/options HTTP/1.1\r\nHost: {remote_host}\r\nOrigin: https://{remote_host}\r\nX-Mirror-Token: {tok}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                opt_body.len(),
                opt_body
            ),
        )
        .await;
        assert!(opt_resp.starts_with("HTTP/1.1 200 "), "got: {opt_resp}");
        let opt_json = http_json_body(&opt_resp);
        let challenge_id = opt_json["challenge_id"].as_str().unwrap().to_string();
        let challenge_b64url = opt_json["challenge_b64url"].as_str().unwrap().to_string();

        let reg_cd = serde_json::json!({
            "type": "webauthn.create",
            "challenge": challenge_b64url,
            "origin": format!("https://{remote_rp}"),
            "crossOrigin": false,
        });
        let reg_cd_b64 = base64::engine::general_purpose::URL_SAFE_NO_PAD
            .encode(serde_json::to_vec(&reg_cd).unwrap());

        // 3a. Post malformed Base64URL public_key_b64url -> 400 PASSKEY_PUBLIC_KEY_INVALID
        let bad_b64_body = serde_json::json!({
            "enrollment_token": enrollment_token,
            "challenge_id": challenge_id,
            "client_data_json_b64url": reg_cd_b64,
            "credential_id": "cred-n4-retry",
            "public_key_b64url": "!!!not-valid-base64url!!!",
            "rp_id": remote_rp,
            "label": "Retry Test"
        })
        .to_string();
        let bad_b64_resp = send_raw_http(
            addr,
            &format!(
                "POST /api/passkeys/register HTTP/1.1\r\nHost: {remote_host}\r\nOrigin: https://{remote_host}\r\nX-Mirror-Token: {tok}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                bad_b64_body.len(),
                bad_b64_body
            ),
        )
        .await;
        assert!(
            bad_b64_resp.starts_with("HTTP/1.1 400 ")
                && bad_b64_resp.contains("PASSKEY_PUBLIC_KEY_INVALID"),
            "expected 400 PASSKEY_PUBLIC_KEY_INVALID, got: {bad_b64_resp}"
        );

        // 3b. Post valid Base64URL encoding non-P-256 garbage bytes -> 400 PASSKEY_PUBLIC_KEY_INVALID
        let bad_key_b64 =
            base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(b"definitely-not-a-p256-key");
        let bad_key_body = serde_json::json!({
            "enrollment_token": enrollment_token,
            "challenge_id": challenge_id,
            "client_data_json_b64url": reg_cd_b64,
            "credential_id": "cred-n4-retry",
            "public_key_b64url": bad_key_b64,
            "rp_id": remote_rp,
            "label": "Retry Test"
        })
        .to_string();
        let bad_key_resp = send_raw_http(
            addr,
            &format!(
                "POST /api/passkeys/register HTTP/1.1\r\nHost: {remote_host}\r\nOrigin: https://{remote_host}\r\nX-Mirror-Token: {tok}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                bad_key_body.len(),
                bad_key_body
            ),
        )
        .await;
        assert!(
            bad_key_resp.starts_with("HTTP/1.1 400 ")
                && bad_key_resp.contains("PASSKEY_PUBLIC_KEY_INVALID"),
            "expected 400 PASSKEY_PUBLIC_KEY_INVALID, got: {bad_key_resp}"
        );

        // 4. Retry immediately with the SAME enrollment_token and SAME challenge_id + valid P-256 key -> 200 OK!
        let good_body = serde_json::json!({
            "enrollment_token": enrollment_token,
            "challenge_id": challenge_id,
            "client_data_json_b64url": reg_cd_b64,
            "credential_id": "cred-n4-retry",
            "public_key_b64url": signer.public_key_spki_b64url(),
            "rp_id": remote_rp,
            "label": "Retry Test"
        })
        .to_string();
        let good_resp = send_raw_http(
            addr,
            &format!(
                "POST /api/passkeys/register HTTP/1.1\r\nHost: {remote_host}\r\nOrigin: https://{remote_host}\r\nX-Mirror-Token: {tok}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                good_body.len(),
                good_body
            ),
        )
        .await;
        assert!(
            good_resp.starts_with("HTTP/1.1 200 "),
            "retry with valid P-256 key should succeed after rejected malformed key, got: {good_resp}"
        );
        let good_json = http_json_body(&good_resp);
        assert_eq!(good_json["ok"], true);
        assert_eq!(good_json["passkey"]["credential_id"], "cred-n4-retry");
        assert_eq!(good_json["passkey"]["rp_id"], remote_rp);

        task.abort();
    }

    #[test]
    fn v7_approve_html_scrubs_query_and_hash_token_via_replace_state() {
        assert!(
            APPROVE_HTML_TEMPLATE.contains("readAndScrubBootstrapParams"),
            "APPROVE_HTML_TEMPLATE must read and immediately scrub bootstrap token/grant"
        );
        assert!(
            APPROVE_HTML_TEMPLATE.contains("sp.delete('token')")
                && APPROVE_HTML_TEMPLATE.contains("hp.delete('token')")
                && APPROVE_HTML_TEMPLATE.contains("hp.delete('grant')"),
            "APPROVE_HTML_TEMPLATE must strip token and #grant from URL parameters"
        );
        assert!(
            APPROVE_HTML_TEMPLATE.contains("window.history.replaceState(null, '', nextUrl)"),
            "APPROVE_HTML_TEMPLATE must scrub token/grant via window.history.replaceState"
        );
        assert!(
            APPROVE_HTML_TEMPLATE.contains("fetch('/api/approve/exchange'"),
            "APPROVE_HTML_TEMPLATE must exchange #grant via POST /api/approve/exchange"
        );
        assert!(
            APPROVE_HTML_TEMPLATE.contains("let existingSessionValid = false;")
                && APPROVE_HTML_TEMPLATE.contains("const probe = await fetch('/api/approvals'"),
            "APPROVE_HTML_TEMPLATE must probe GET /api/approvals with existing scoped cookie on re-tapped grant before showing error"
        );
        assert!(
            APPROVE_HTML_TEMPLATE
                .contains("const focusedCardId = (sp.get('card_id') || '').trim();")
                && APPROVE_HTML_TEMPLATE.contains("const code = (hp.get('enroll') || '').trim();"),
            "APPROVE_HTML_TEMPLATE must preserve card_id focus and #enroll= handling"
        );
    }

    #[tokio::test]
    async fn v7_scoped_one_time_card_approve_grant_bootstrap_and_isolation() {
        use agent_iphone_core::Es256WebAuthnSigner;

        let tmp = tempfile::tempdir().unwrap();
        let client = Arc::new(
            PhoneClient::mock(true, false)
                .with_runtime_dir(tmp.path().to_path_buf())
                .with_require_human_approval(true)
                .with_skip_ambient_harness_check_for_test(true),
        );
        let remote_host = "macbook.tailnet.ts.net:8765";
        let remote_rp = "macbook.tailnet.ts.net";
        let tok = "admin-mirror-token-never-in-push";

        // Register a WebAuthn passkey for `remote_rp` and create two pending approval cards.
        let signer = Es256WebAuthnSigner::generate().unwrap();
        client
            .approval_broker()
            .register_passkey_encoded_for_rp(
                "cred-scoped-1".to_string(),
                remote_rp.to_string(),
                Some("Scoped Test Passkey".to_string()),
                &signer.public_key_spki_b64url(),
            )
            .unwrap();

        let args1 = serde_json::json!({ "label": "Confirm Wire #1" });
        let card1 = client.approval_broker().request_approval(
            "sess-scoped",
            "dev-1",
            "lease-1",
            "tap",
            &args1,
            "Tap Confirm Wire #1",
            None,
            false,
        );
        client.approval_broker().set_card_creator_for_test(
            &card1.card_id,
            Some(999_991),
            Vec::new(),
        );

        let args2 = serde_json::json!({ "label": "Confirm Wire #2" });
        let card2 = client.approval_broker().request_approval(
            "sess-scoped",
            "dev-1",
            "lease-2",
            "tap",
            &args2,
            "Tap Confirm Wire #2",
            None,
            false,
        );
        client.approval_broker().set_card_creator_for_test(
            &card2.card_id,
            Some(999_992),
            Vec::new(),
        );

        let grant1 = client
            .approval_broker()
            .mint_card_approve_grant(&card1.card_id)
            .unwrap();

        let state = Arc::new(MirrorState::with_options(
            Arc::clone(&client),
            5,
            Some(tok.into()),
            true,
        ));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let state_bg = Arc::clone(&state);
        let task = tokio::spawn(async move {
            loop {
                if let Ok((stream, peer)) = listener.accept().await {
                    let s = Arc::clone(&state_bg);
                    tokio::spawn(async move {
                        let _ = handle_mirror_conn(stream, peer, s).await;
                    });
                }
            }
        });

        // 1. Cross-site navigation to static `GET /approve?card_id=...` serves HTML shell with
        //    ZERO card data and ZERO Set-Cookie (no reusable admin mirror token required).
        let shell = send_raw_http(
            addr,
            &format!(
                "GET /approve?card_id={} HTTP/1.1\r\nHost: {remote_host}\r\nSec-Fetch-Site: cross-site\r\n\r\n",
                card1.card_id
            ),
        )
        .await;
        assert!(shell.starts_with("HTTP/1.1 200 "), "got: {shell}");
        assert!(!shell.contains("Set-Cookie:"));
        assert!(!shell.contains("Confirm Wire #1"));
        assert!(!shell.contains("Confirm Wire #2"));

        // 2. Invalid grant exchange fails closed (403, no cookie).
        let bad_ex_body = serde_json::json!({ "grant": "bogus-grant" }).to_string();
        let bad_ex = send_raw_http(
            addr,
            &format!(
                "POST /api/approve/exchange HTTP/1.1\r\nHost: {remote_host}\r\nOrigin: https://{remote_host}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                bad_ex_body.len(),
                bad_ex_body
            ),
        )
        .await;
        assert!(bad_ex.starts_with("HTTP/1.1 403 "), "got: {bad_ex}");
        assert!(!bad_ex.contains("Set-Cookie:"));

        // 3. Valid one-time grant exchange succeeds (200) and sets HttpOnly SameSite=Strict card-scoped cookie.
        let ex_body = serde_json::json!({ "grant": grant1, "card_id": card1.card_id }).to_string();
        let ex_resp = send_raw_http(
            addr,
            &format!(
                "POST /api/approve/exchange HTTP/1.1\r\nHost: {remote_host}\r\nOrigin: https://{remote_host}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                ex_body.len(),
                ex_body
            ),
        )
        .await;
        assert!(ex_resp.starts_with("HTTP/1.1 200 "), "got: {ex_resp}");
        assert!(ex_resp.contains("Set-Cookie: agent_iphone_approve_session="));
        assert!(ex_resp.contains("HttpOnly; SameSite=Strict"));
        assert!(
            ex_resp.contains("; Secure"),
            "HTTPS Origin/X-Forwarded-Proto exchange MUST append `; Secure` to cookie: {ex_resp}"
        );
        let scoped_cookie = ex_resp
            .lines()
            .find_map(|l| l.strip_prefix("Set-Cookie: "))
            .and_then(|v| v.split(';').next())
            .expect("Set-Cookie header")
            .trim()
            .to_string();

        // 4. Replaying the same one-time grant MUST fail (single-use atomic consume).
        let replay = send_raw_http(
            addr,
            &format!(
                "POST /api/approve/exchange HTTP/1.1\r\nHost: {remote_host}\r\nOrigin: https://{remote_host}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                ex_body.len(),
                ex_body
            ),
        )
        .await;
        assert!(
            replay.starts_with("HTTP/1.1 403 "),
            "replay must fail: {replay}"
        );

        // 5. Card-scoped cookie lists ONLY `card1` (NEVER `card2`) and cannot access mirror/passkeys/status!
        let list_resp = send_raw_http(
            addr,
            &format!(
                "GET /api/approvals HTTP/1.1\r\nHost: {remote_host}\r\nCookie: {scoped_cookie}\r\n\r\n"
            ),
        )
        .await;
        assert!(list_resp.starts_with("HTTP/1.1 200 "), "got: {list_resp}");
        let list_json = http_json_body(&list_resp);
        assert_eq!(list_json["pending_count"], 1);
        assert_eq!(list_json["pending"][0]["card_id"], card1.card_id);

        for forbidden_req in [
            format!("GET / HTTP/1.1\r\nHost: {remote_host}\r\nCookie: {scoped_cookie}\r\n\r\n"),
            format!(
                "GET /api/status HTTP/1.1\r\nHost: {remote_host}\r\nCookie: {scoped_cookie}\r\n\r\n"
            ),
            format!(
                "GET /api/passkeys HTTP/1.1\r\nHost: {remote_host}\r\nCookie: {scoped_cookie}\r\n\r\n"
            ),
            format!(
                "POST /api/input HTTP/1.1\r\nHost: {remote_host}\r\nOrigin: https://{remote_host}\r\nCookie: {scoped_cookie}\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{{}}"
            ),
        ] {
            let resp = send_raw_http(addr, &forbidden_req).await;
            assert!(
                resp.starts_with("HTTP/1.1 401 ") || resp.starts_with("HTTP/1.1 403 "),
                "scoped cookie must NOT access non-card route: {resp}"
            );
        }

        // 6. Card-scoped cookie CANNOT request challenge or decide `card2` (`403 SCOPED_CARD_MISMATCH`).
        let ch2_body =
            serde_json::json!({ "card_id": card2.card_id, "rp_id": remote_rp }).to_string();
        let ch2_resp = send_raw_http(
            addr,
            &format!(
                "POST /api/approvals/challenge HTTP/1.1\r\nHost: {remote_host}\r\nOrigin: https://{remote_host}\r\nCookie: {scoped_cookie}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                ch2_body.len(),
                ch2_body
            ),
        )
        .await;
        assert!(
            ch2_resp.starts_with("HTTP/1.1 403 ") && ch2_resp.contains("SCOPED_CARD_MISMATCH"),
            "got: {ch2_resp}"
        );

        let dec2_body =
            serde_json::json!({ "card_id": card2.card_id, "decision": "allow_once" }).to_string();
        let dec2_resp = send_raw_http(
            addr,
            &format!(
                "POST /api/approvals/decide HTTP/1.1\r\nHost: {remote_host}\r\nOrigin: https://{remote_host}\r\nCookie: {scoped_cookie}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                dec2_body.len(),
                dec2_body
            ),
        )
        .await;
        assert!(
            dec2_resp.starts_with("HTTP/1.1 403 ") && dec2_resp.contains("SCOPED_CARD_MISMATCH"),
            "got: {dec2_resp}"
        );

        // 7. Deciding `card1` WITHOUT WebAuthn passkey assertion is still rejected (`REMOTE_PASSKEY_REQUIRED`).
        let dec1_no_pk_body =
            serde_json::json!({ "card_id": card1.card_id, "decision": "allow_once" }).to_string();
        let dec1_no_pk = send_raw_http(
            addr,
            &format!(
                "POST /api/approvals/decide HTTP/1.1\r\nHost: {remote_host}\r\nOrigin: https://{remote_host}\r\nCookie: {scoped_cookie}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                dec1_no_pk_body.len(),
                dec1_no_pk_body
            ),
        )
        .await;
        assert!(
            dec1_no_pk.starts_with("HTTP/1.1 403 ")
                && dec1_no_pk.contains("REMOTE_PASSKEY_REQUIRED"),
            "got: {dec1_no_pk}"
        );

        // 8. Deciding `card1` WITH a valid WebAuthn ES256 passkey assertion SUCCEEDS (`200 OK`)!
        let ch1_body =
            serde_json::json!({ "card_id": card1.card_id, "rp_id": remote_rp }).to_string();
        let ch1_resp = send_raw_http(
            addr,
            &format!(
                "POST /api/approvals/challenge HTTP/1.1\r\nHost: {remote_host}\r\nOrigin: https://{remote_host}\r\nCookie: {scoped_cookie}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                ch1_body.len(),
                ch1_body
            ),
        )
        .await;
        assert!(ch1_resp.starts_with("HTTP/1.1 200 "), "got: {ch1_resp}");
        let ch1_json = http_json_body(&ch1_resp);
        let challenge_id = ch1_json["challenge_id"].as_str().unwrap();
        let challenge_b64url = ch1_json["challenge_b64url"].as_str().unwrap();
        let assertion = signer
            .sign_assertion(
                remote_rp,
                challenge_id,
                challenge_b64url,
                "cred-scoped-1",
                1,
            )
            .unwrap();
        let dec1_body = serde_json::json!({
            "card_id": card1.card_id,
            "decision": "allow_once",
            "passkey_assertion": assertion,
        })
        .to_string();
        let dec1_resp = send_raw_http(
            addr,
            &format!(
                "POST /api/approvals/decide HTTP/1.1\r\nHost: {remote_host}\r\nOrigin: https://{remote_host}\r\nCookie: {scoped_cookie}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                dec1_body.len(),
                dec1_body
            ),
        )
        .await;
        assert!(dec1_resp.starts_with("HTTP/1.1 200 "), "got: {dec1_resp}");
        assert_eq!(
            client
                .approval_broker()
                .get_card(&card1.card_id)
                .unwrap()
                .decision,
            Some(ApprovalDecisionKind::AllowOnce)
        );
        assert_eq!(
            client
                .approval_broker()
                .get_card(&card2.card_id)
                .unwrap()
                .decision,
            None
        );

        task.abort();
    }

    #[tokio::test]
    async fn v8_mirror_secure_cookie_and_remote_approval_external_socket_guard() {
        // 1. `serve-mirror --allow-remote-approval` MUST fail fast when `AGENT_IPHONE_APPROVAL_SOCKET` is set.
        let err = validate_mirror_remote_approval_env(true, Some("/tmp/broker.sock")).unwrap_err();
        assert!(
            err.to_string().contains("AGENT_IPHONE_APPROVAL_SOCKET"),
            "expected actionable AGENT_IPHONE_APPROVAL_SOCKET error, got: {err}"
        );
        assert!(validate_mirror_remote_approval_env(true, None).is_ok());
        assert!(validate_mirror_remote_approval_env(true, Some("   ")).is_ok());
        assert!(validate_mirror_remote_approval_env(false, Some("/tmp/broker.sock")).is_ok());

        // 2. Plain HTTP exchange omits `; Secure`, whereas `X-Forwarded-Proto: https` appends `; Secure`.
        let tmp = tempfile::tempdir().unwrap();
        let client = Arc::new(
            PhoneClient::mock(true, false)
                .with_runtime_dir(tmp.path().to_path_buf())
                .with_require_human_approval(true)
                .with_skip_ambient_harness_check_for_test(true),
        );
        let args = serde_json::json!({ "label": "Confirm HTTPS" });
        let card1 = client.approval_broker().request_approval(
            "sess-https",
            "dev-1",
            "lease-1",
            "tap",
            &args,
            "Confirm HTTPS",
            None,
            false,
        );
        let grant_http = client
            .approval_broker()
            .mint_card_approve_grant(&card1.card_id)
            .unwrap();
        let grant_https = client
            .approval_broker()
            .mint_card_approve_grant(&card1.card_id)
            .unwrap();

        let state = Arc::new(MirrorState::with_options(
            Arc::clone(&client),
            5,
            Some("tok-sec".into()),
            true,
        ));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let state_bg = Arc::clone(&state);
        let task = tokio::spawn(async move {
            loop {
                if let Ok((stream, peer)) = listener.accept().await {
                    let s = Arc::clone(&state_bg);
                    tokio::spawn(async move {
                        let _ = handle_mirror_conn(stream, peer, s).await;
                    });
                }
            }
        });

        let body_http =
            serde_json::json!({ "grant": grant_http, "card_id": card1.card_id }).to_string();
        let resp_http = send_raw_http(
            addr,
            &format!(
                "POST /api/approve/exchange HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nOrigin: http://127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                addr.port(),
                addr.port(),
                body_http.len(),
                body_http
            ),
        )
        .await;
        assert!(resp_http.starts_with("HTTP/1.1 200 "), "got: {resp_http}");
        assert!(
            !resp_http.contains("; Secure"),
            "plain HTTP loopback exchange should NOT set `; Secure`: {resp_http}"
        );

        let body_https =
            serde_json::json!({ "grant": grant_https, "card_id": card1.card_id }).to_string();
        let resp_https = send_raw_http(
            addr,
            &format!(
                "POST /api/approve/exchange HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nX-Forwarded-Proto: https\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                addr.port(),
                body_https.len(),
                body_https
            ),
        )
        .await;
        assert!(resp_https.starts_with("HTTP/1.1 200 "), "got: {resp_https}");
        assert!(
            resp_https.contains("; Secure"),
            "X-Forwarded-Proto: https MUST set `; Secure`: {resp_https}"
        );

        task.abort();
    }

    #[tokio::test]
    async fn mirror_refuses_non_loopback_oversized_body_excess_headers_and_bad_scroll_coords() {
        let tmp = tempfile::tempdir().unwrap();
        let client = Arc::new(
            PhoneClient::mock(true, false)
                .with_runtime_dir(tmp.path().to_path_buf())
                .with_skip_ambient_harness_check_for_test(true),
        );

        // 1. Non-loopback bind without allow_remote_approval is refused
        let bind_err = serve_mirror_with_options(
            Arc::clone(&client),
            "0.0.0.0:0".parse().unwrap(),
            2,
            None,
            false,
        )
        .await
        .unwrap_err();
        assert!(bind_err.to_string().contains("non-loopback"));

        // 2. Fleet device anti-self-approval checks base_runtime_dir (not only per-device runtime_dir)
        let dev_dir =
            agent_iphone_core::device_runtime_dir_for(tmp.path(), "00008140-FLEET-A").unwrap();
        let fleet_client = Arc::new(client.for_fleet_device(client.backend().clone(), dev_dir));
        agent_iphone_core::register_active_agent_pids_in_dir(tmp.path(), std::process::id())
            .unwrap();
        let self_err =
            serve_mirror_with_options(fleet_client, "127.0.0.1:0".parse().unwrap(), 2, None, false)
                .await
                .unwrap_err();
        assert!(self_err.to_string().contains("SELF_APPROVAL_BLOCKED"));

        // 3. Oversized Content-Length (>64 KiB) returns 413, >64 headers returns 431, bad scroll returns 400
        let tmp_http = tempfile::tempdir().unwrap();
        let http_client = Arc::new(
            PhoneClient::mock(true, false)
                .with_runtime_dir(tmp_http.path().to_path_buf())
                .with_skip_ambient_harness_check_for_test(true),
        );
        let state = Arc::new(MirrorState::with_options(
            http_client,
            2,
            Some("mirror-secret-tok".into()),
            false,
        ));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let state_bg = Arc::clone(&state);
        let task = tokio::spawn(async move {
            loop {
                if let Ok((stream, peer)) = listener.accept().await {
                    let s = Arc::clone(&state_bg);
                    tokio::spawn(async move {
                        let _ = handle_mirror_conn(stream, peer, s).await;
                    });
                }
            }
        });

        let resp_413 = send_raw_http(
            addr,
            &format!(
                "POST /api/input HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nX-Mirror-Token: mirror-secret-tok\r\nContent-Length: 70000\r\n\r\n",
                addr.port()
            ),
        )
        .await;
        assert!(resp_413.starts_with("HTTP/1.1 413 "), "got: {resp_413}");

        let mut many_headers = format!("GET / HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n", addr.port());
        for i in 0..70 {
            many_headers.push_str(&format!("X-Pad-{i}: val\r\n"));
        }
        many_headers.push_str("\r\n");
        let resp_431 = send_raw_http(addr, &many_headers).await;
        assert!(resp_431.starts_with("HTTP/1.1 431 "), "got: {resp_431}");

        // Pause first so `/api/input` is permitted (human takeover active), then send out-of-range scroll
        state.paused.store(true, Ordering::Release);
        let bad_scroll =
            r#"{"action":"scroll","direction":"down","coord_space":"normalized","x":5.0,"y":0.5}"#;
        let resp_400 = send_raw_http(
            addr,
            &format!(
                "POST /api/input HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nOrigin: http://127.0.0.1:{}\r\nX-Mirror-Token: mirror-secret-tok\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                addr.port(),
                addr.port(),
                bad_scroll.len(),
                bad_scroll
            ),
        )
        .await;
        assert!(resp_400.starts_with("HTTP/1.1 400 "), "got: {resp_400}");

        task.abort();
    }

    #[tokio::test]
    async fn studio_endpoints_elements_lock_actions_trajectories_and_curtain_fail_closed() {
        let tmp = tempfile::tempdir().unwrap();
        let sess_dir = tmp.path().join("session-001");
        let artifacts_dir = sess_dir.join("artifacts");
        std::fs::create_dir_all(&artifacts_dir).unwrap();
        std::fs::write(
            sess_dir.join("manifest.json"),
            r#"{"session_id":"session-001","schema":"agent-trajectory/v1"}"#,
        )
        .unwrap();
        std::fs::write(
            sess_dir.join("steps.jsonl"),
            "{\"seq\":1,\"method\":\"observe\",\"ok\":true,\"duration_ms\":42,\"screenshot_artifact\":\"step1.png\"}\n",
        )
        .unwrap();
        // Minimal 1x1 PNG header bytes for artifact read verification
        std::fs::write(
            artifacts_dir.join("step1.png"),
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR",
        )
        .unwrap();

        let client = Arc::new(
            PhoneClient::mock(true, false)
                .with_runtime_dir(tmp.path().to_path_buf())
                .with_skip_ambient_harness_check_for_test(true),
        );
        let state = Arc::new(MirrorState::with_studio_options(
            client,
            2,
            Some("studio-tok-1234".into()),
            false,
            Some(sess_dir.clone()),
        ));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let state_bg = Arc::clone(&state);
        let task = tokio::spawn(async move {
            loop {
                if let Ok((stream, peer)) = listener.accept().await {
                    let s = Arc::clone(&state_bg);
                    tokio::spawn(async move {
                        let _ = handle_mirror_conn(stream, peer, s).await;
                    });
                }
            }
        });

        let get = |path: &str| {
            format!(
                "GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nX-Mirror-Token: studio-tok-1234\r\n\r\n",
                addr.port()
            )
        };

        // 1. Studio HTML page renders interactive overlay, inspector, action feed, and scrubber
        let html_resp = send_raw_http(addr, &get("/")).await;
        assert!(html_resp.starts_with("HTTP/1.1 200 "));
        assert!(html_resp.contains("somOverlaySvg"));
        assert!(html_resp.contains("elementInspector"));
        assert!(html_resp.contains("actionFeedList"));
        assert!(html_resp.contains("trajectoryScrubber"));

        // 2. /api/elements returns mock elements with selector & tap_command
        let el_resp = send_raw_http(addr, &get("/api/elements")).await;
        assert!(el_resp.starts_with("HTTP/1.1 200 "), "got: {el_resp}");
        assert!(el_resp.contains("\"tap_command\":\"agent-iphone tap @e"));

        // 3. /api/lock and /api/actions succeed
        let lock_resp = send_raw_http(addr, &get("/api/lock")).await;
        assert!(lock_resp.starts_with("HTTP/1.1 200 "));
        assert!(lock_resp.contains("\"control_lock\""));

        let act_resp = send_raw_http(addr, &get("/api/actions")).await;
        assert!(act_resp.starts_with("HTTP/1.1 200 "));
        assert!(act_resp.contains("\"actions\""));

        // 4. /api/trajectories and confined artifact serving
        let traj_resp = send_raw_http(addr, &get("/api/trajectories")).await;
        assert!(traj_resp.starts_with("HTTP/1.1 200 "));
        assert!(traj_resp.contains("\"attached\":true"));
        assert!(traj_resp.contains("\"artifact_name\":\"step1.png\""));

        let art_ok = send_raw_http(addr, &get("/api/trajectories/artifact?name=step1.png")).await;
        assert!(art_ok.starts_with("HTTP/1.1 200 "));
        assert!(art_ok.contains("Content-Type: image/png"));

        // Path traversal rejected
        let art_bad = send_raw_http(
            addr,
            &get("/api/trajectories/artifact?name=../../etc/passwd"),
        )
        .await;
        assert!(art_bad.starts_with("HTTP/1.1 400 "), "got: {art_bad}");

        // 5. Privacy Curtain active -> fail-closed across /api/elements, /api/trajectories, and artifacts
        state.curtain.set(true);
        let el_redacted = send_raw_http(addr, &get("/api/elements")).await;
        assert!(el_redacted.contains("\"curtain_active\":true"));
        assert!(el_redacted.contains("\"elements\":[]"));

        let traj_redacted = send_raw_http(addr, &get("/api/trajectories")).await;
        assert!(traj_redacted.contains("\"curtain_active\":true"));
        assert!(traj_redacted.contains("\"steps\":[]"));

        let art_redacted =
            send_raw_http(addr, &get("/api/trajectories/artifact?name=step1.png")).await;
        assert!(
            art_redacted.starts_with("HTTP/1.1 403 "),
            "got: {art_redacted}"
        );

        task.abort();
    }
}

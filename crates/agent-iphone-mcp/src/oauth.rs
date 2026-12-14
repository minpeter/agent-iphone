//! OAuth 2.1 + RFC 7591 Dynamic Client Registration (DCR) + PKCE `S256` verification
//! + short-lived Bearer token issuance & validation for the Streamable HTTP MCP server.
//!
//! Pure safe Rust (`std` + `sha2` + `base64` + `uuid` OS CSPRNG).

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use base64::Engine as _;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use uuid::Uuid;

/// Default short-lived access token lifetime (15 minutes).
pub const DEFAULT_TOKEN_TTL_SECS: u64 = 900;
/// Default authorization code lifetime (2 minutes).
pub const DEFAULT_AUTH_CODE_TTL_SECS: u64 = 120;
/// Default maximum number of dynamically registered OAuth clients.
pub const DEFAULT_MAX_CLIENTS: usize = 128;
/// Default maximum number of active short-lived Bearer tokens.
pub const DEFAULT_MAX_TOKENS: usize = 512;
/// Default maximum number of pending authorization codes.
pub const DEFAULT_MAX_AUTH_CODES: usize = 256;

/// Configuration for the embedded OAuth 2.1 authorization server.
#[derive(Debug, Clone)]
pub struct OAuthConfig {
    pub issuer: String,
    pub token_ttl_secs: u64,
    pub auth_code_ttl_secs: u64,
    pub max_clients: usize,
    pub max_tokens: usize,
}

impl Default for OAuthConfig {
    fn default() -> Self {
        Self::for_issuer("http://127.0.0.1:8787")
    }
}

impl OAuthConfig {
    pub fn for_issuer(issuer: impl Into<String>) -> Self {
        Self {
            issuer: issuer.into().trim_end_matches('/').to_string(),
            token_ttl_secs: DEFAULT_TOKEN_TTL_SECS,
            auth_code_ttl_secs: DEFAULT_AUTH_CODE_TTL_SECS,
            max_clients: DEFAULT_MAX_CLIENTS,
            max_tokens: DEFAULT_MAX_TOKENS,
        }
    }
}

/// RFC 7591 Dynamic Client Registration request payload (`POST /register`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DcrRequest {
    #[serde(default)]
    pub client_name: Option<String>,
    #[serde(default)]
    pub redirect_uris: Vec<String>,
    #[serde(default)]
    pub grant_types: Option<Vec<String>>,
    #[serde(default)]
    pub response_types: Option<Vec<String>>,
    #[serde(default)]
    pub token_endpoint_auth_method: Option<String>,
    #[serde(default)]
    pub scope: Option<String>,
}

/// RFC 7591 Dynamic Client Registration response payload.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegisteredClient {
    pub client_id: String,
    pub client_name: String,
    pub redirect_uris: Vec<String>,
    pub grant_types: Vec<String>,
    pub response_types: Vec<String>,
    pub token_endpoint_auth_method: String,
    pub scope: String,
    pub client_id_issued_at: u64,
}

/// Authorization request payload (`POST /oauth/authorize`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuthorizeRequest {
    pub client_id: String,
    pub redirect_uri: String,
    pub code_challenge: String,
    #[serde(default = "default_s256")]
    pub code_challenge_method: String,
    #[serde(default)]
    pub scope: Option<String>,
    #[serde(default)]
    pub state: Option<String>,
}

fn default_s256() -> String {
    "S256".to_string()
}

/// Token exchange request payload (`POST /oauth/token`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenRequest {
    #[serde(default = "default_auth_code_grant")]
    pub grant_type: String,
    pub client_id: String,
    pub code: String,
    pub redirect_uri: String,
    pub code_verifier: String,
}

fn default_auth_code_grant() -> String {
    "authorization_code".to_string()
}

/// OAuth 2.1 Bearer token response payload.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenResponse {
    pub access_token: String,
    pub token_type: String,
    pub expires_in: u64,
    pub scope: String,
}

/// Validated access token metadata returned on Bearer verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AccessTokenInfo {
    pub client_id: String,
    pub scope: String,
    pub remaining_secs: u64,
}

/// OAuth 2.1 / RFC 7591 error with standard `error` code and description.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OAuthError {
    pub code: &'static str,
    pub description: String,
    pub http_status: u16,
}

impl OAuthError {
    pub fn bad_request(code: &'static str, description: impl Into<String>) -> Self {
        Self {
            code,
            description: description.into(),
            http_status: 400,
        }
    }

    pub fn unauthorized(code: &'static str, description: impl Into<String>) -> Self {
        Self {
            code,
            description: description.into(),
            http_status: 401,
        }
    }

    pub fn to_json(&self) -> Value {
        serde_json::json!({
            "error": self.code,
            "error_description": self.description,
        })
    }
}

impl std::fmt::Display for OAuthError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.code, self.description)
    }
}

impl std::error::Error for OAuthError {}

struct AuthCodeRecord {
    client_id: String,
    redirect_uri: String,
    code_challenge: String,
    scope: String,
    expires_at: Instant,
}

struct AccessTokenRecord {
    client_id: String,
    scope: String,
    expires_at: Instant,
}

#[derive(Default)]
struct OAuthState {
    clients: HashMap<String, RegisteredClient>,
    client_order: Vec<String>,
    auth_codes: HashMap<String, AuthCodeRecord>,
    auth_code_order: Vec<String>,
    tokens: HashMap<String, AccessTokenRecord>,
    token_order: Vec<String>,
}

/// Compute the RFC 7636 PKCE `S256` code challenge for a `code_verifier`:
/// `BASE64URL-ENCODE(SHA256(ASCII(code_verifier)))`.
pub fn compute_pkce_s256_challenge(code_verifier: &str) -> String {
    let digest = Sha256::digest(code_verifier.as_bytes());
    URL_SAFE_NO_PAD.encode(digest)
}

/// Verify an RFC 7636 PKCE `S256` `code_verifier` against a stored `code_challenge`.
///
/// Enforces RFC 7636 verifier length (`43..=128`) and unreserved charset (`[A-Za-z0-9\-._~]`),
/// then compares the computed `S256` digest in constant time.
pub fn verify_pkce_s256(code_verifier: &str, expected_challenge: &str) -> bool {
    let len = code_verifier.len();
    if !(43..=128).contains(&len) {
        return false;
    }
    if !code_verifier
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'~'))
    {
        return false;
    }
    let computed = compute_pkce_s256_challenge(code_verifier);
    constant_time_eq(computed.as_bytes(), expected_challenge.as_bytes())
}

/// Constant-time equality over SHA-256 digests so secret length is never leaked by timing
/// and compiler short-circuiting is prevented via `std::hint::black_box`.
pub(crate) fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let da = Sha256::digest(a);
    let db = Sha256::digest(b);
    let mut diff = 0u8;
    for (x, y) in da.iter().zip(db.iter()) {
        diff |= std::hint::black_box(*x ^ *y);
    }
    std::hint::black_box(diff) == 0
}

fn generate_opaque_token(prefix: &str) -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(1);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let now_nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let pid = std::process::id();

    // Cross-platform OS CSPRNG via `uuid::Uuid::new_v4()` (backed by `getrandom`).
    // Two v4 UUIDs contribute 244 bits of cryptographically secure OS entropy on Linux, macOS, and Windows.
    let rnd_a = Uuid::new_v4();
    let rnd_b = Uuid::new_v4();

    let mut hasher = Sha256::new();
    hasher.update(prefix.as_bytes());
    hasher.update(seq.to_le_bytes());
    hasher.update(now_nanos.to_le_bytes());
    hasher.update(pid.to_le_bytes());
    hasher.update(rnd_a.as_bytes());
    hasher.update(rnd_b.as_bytes());

    let digest = hasher.finalize();
    format!("{prefix}_{}", URL_SAFE_NO_PAD.encode(digest))
}

fn validate_optional_port(port_str: &str) -> bool {
    !port_str.is_empty()
        && port_str.bytes().all(|b| b.is_ascii_digit())
        && port_str.parse::<u16>().ok().is_some_and(|p| p > 0)
}

fn split_authority_host_port(authority: &str) -> Option<(&str, Option<&str>)> {
    if authority.is_empty() || authority.contains('@') {
        return None;
    }
    if let Some(rest) = authority.strip_prefix('[') {
        let close = rest.find(']')?;
        let host = &authority[..=close + 1];
        let after = &rest[close + 1..];
        if after.is_empty() {
            Some((host, None))
        } else if let Some(port) = after.strip_prefix(':') {
            if validate_optional_port(port) {
                Some((host, Some(port)))
            } else {
                None
            }
        } else {
            None
        }
    } else if let Some((host, port)) = authority.rsplit_once(':') {
        if host.is_empty() || host.contains(':') || !validate_optional_port(port) {
            return None;
        }
        Some((host, Some(port)))
    } else {
        Some((authority, None))
    }
}

/// Strictly validate an OAuth 2.1 `redirect_uri`:
/// - Must be non-empty, contain no whitespace, no wildcards (`*`), no fragments (`#`), and no userinfo (`@`).
/// - Scheme must be `http://` (strictly loopback host: `127.0.0.1`, `localhost`, or `[::1]`) or `https://` (non-empty valid host).
pub fn validate_redirect_uri(uri: &str) -> Result<String, OAuthError> {
    let trimmed = uri.trim();
    if trimmed.is_empty()
        || trimmed != uri
        || trimmed.chars().any(char::is_whitespace)
        || trimmed.contains('*')
        || trimmed.contains('#')
    {
        return Err(OAuthError::bad_request(
            "invalid_redirect_uri",
            format!("Invalid redirect_uri: {uri:?}"),
        ));
    }

    let (is_http, rest) = if let Some(r) = trimmed.strip_prefix("http://") {
        (true, r)
    } else if let Some(r) = trimmed.strip_prefix("https://") {
        (false, r)
    } else {
        return Err(OAuthError::bad_request(
            "invalid_redirect_uri",
            format!("redirect_uri must use loopback http:// or https:// scheme: {uri:?}"),
        ));
    };

    let authority_end = rest.find(['/', '?']).unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    let (host, _port) = split_authority_host_port(authority).ok_or_else(|| {
        OAuthError::bad_request(
            "invalid_redirect_uri",
            format!("Malformed authority in redirect_uri: {uri:?}"),
        )
    })?;

    if is_http {
        let is_loopback_host =
            host == "127.0.0.1" || host.eq_ignore_ascii_case("localhost") || host == "[::1]";
        if !is_loopback_host {
            return Err(OAuthError::bad_request(
                "invalid_redirect_uri",
                format!(
                    "Plain http:// redirect_uri must target loopback (127.0.0.1, localhost, or [::1]): {uri:?}"
                ),
            ));
        }
    } else {
        let valid_https_host = !host.is_empty()
            && host.bytes().all(|b| {
                b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'[' | b']' | b':')
            });
        if !valid_https_host {
            return Err(OAuthError::bad_request(
                "invalid_redirect_uri",
                format!("Invalid https:// host in redirect_uri: {uri:?}"),
            ));
        }
    }

    Ok(trimmed.to_string())
}

fn parse_valid_scopes(raw: &str) -> Result<Vec<String>, OAuthError> {
    let mut out = Vec::new();
    for tok in raw.split_whitespace() {
        if !matches!(tok, "mcp:read" | "mcp:control") {
            return Err(OAuthError::bad_request(
                "invalid_scope",
                format!("Unsupported OAuth scope {tok:?}; supported scopes: mcp:read, mcp:control"),
            ));
        }
        if !out.iter().any(|s| s == tok) {
            out.push(tok.to_string());
        }
    }
    if out.is_empty() {
        return Err(OAuthError::bad_request(
            "invalid_scope",
            "At least one valid scope is required",
        ));
    }
    Ok(out)
}

fn unix_timestamp_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Thread-safe in-memory OAuth 2.1 Authorization Server supporting RFC 8414 metadata discovery,
/// RFC 7591 Dynamic Client Registration (DCR), PKCE `S256` authorization codes, and short-lived
/// Bearer access tokens.
pub struct OAuthServer {
    config: OAuthConfig,
    max_auth_codes: usize,
    state: Mutex<OAuthState>,
}

impl OAuthServer {
    pub fn new(config: OAuthConfig) -> Self {
        Self {
            config,
            max_auth_codes: DEFAULT_MAX_AUTH_CODES,
            state: Mutex::new(OAuthState::default()),
        }
    }

    pub fn with_max_auth_codes(mut self, max_auth_codes: usize) -> Self {
        self.max_auth_codes = max_auth_codes.max(1);
        self
    }

    pub fn config(&self) -> &OAuthConfig {
        &self.config
    }

    /// RFC 8414 Authorization Server Metadata (`GET /.well-known/oauth-authorization-server`).
    pub fn metadata_json(&self) -> Value {
        let issuer = &self.config.issuer;
        serde_json::json!({
            "issuer": issuer,
            "authorization_endpoint": format!("{issuer}/oauth/authorize"),
            "token_endpoint": format!("{issuer}/oauth/token"),
            "registration_endpoint": format!("{issuer}/register"),
            "response_types_supported": ["code"],
            "grant_types_supported": ["authorization_code"],
            "code_challenge_methods_supported": ["S256"],
            "token_endpoint_auth_methods_supported": ["none"],
            "scopes_supported": ["mcp:read", "mcp:control"],
        })
    }

    /// RFC 7591 Dynamic Client Registration (`POST /register`).
    pub fn register_client(&self, req: DcrRequest) -> Result<RegisteredClient, OAuthError> {
        if req.redirect_uris.is_empty() {
            return Err(OAuthError::bad_request(
                "invalid_redirect_uri",
                "redirect_uris must contain at least one valid redirect URI",
            ));
        }
        let mut validated_uris = Vec::with_capacity(req.redirect_uris.len());
        for uri in &req.redirect_uris {
            validated_uris.push(validate_redirect_uri(uri)?);
        }

        let grant_types = req
            .grant_types
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| vec!["authorization_code".to_string()]);
        if !grant_types.iter().all(|g| g == "authorization_code") {
            return Err(OAuthError::bad_request(
                "invalid_client_metadata",
                "Only grant_types=['authorization_code'] is supported",
            ));
        }

        let response_types = req
            .response_types
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| vec!["code".to_string()]);
        if !response_types.iter().all(|r| r == "code") {
            return Err(OAuthError::bad_request(
                "invalid_client_metadata",
                "Only response_types=['code'] is supported",
            ));
        }

        let token_endpoint_auth_method = req
            .token_endpoint_auth_method
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "none".to_string());
        if token_endpoint_auth_method != "none" {
            return Err(OAuthError::bad_request(
                "invalid_client_metadata",
                "Only token_endpoint_auth_method='none' is supported",
            ));
        }

        let client_name = req
            .client_name
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "mcp-dynamic-client".to_string());
        let scope = match req.scope.filter(|s| !s.trim().is_empty()) {
            Some(raw) => parse_valid_scopes(&raw)?.join(" "),
            None => "mcp:read mcp:control".to_string(),
        };

        let client = RegisteredClient {
            client_id: generate_opaque_token("cid"),
            client_name,
            redirect_uris: validated_uris,
            grant_types,
            response_types,
            token_endpoint_auth_method,
            scope,
            client_id_issued_at: unix_timestamp_secs(),
        };

        let mut guard = self.state.lock().unwrap();
        let state = &mut *guard;
        let now = Instant::now();
        state.tokens.retain(|_, rec| rec.expires_at > now);
        state.token_order.retain(|t| state.tokens.contains_key(t));

        while state.clients.len() >= self.config.max_clients.max(1) {
            // Protect active registered clients that currently hold live unexpired tokens
            // from eviction by unauthenticated DCR floods.
            let evict_idx = state
                .client_order
                .iter()
                .position(|cid| !state.tokens.values().any(|tok| tok.client_id == *cid));
            if let Some(idx) = evict_idx {
                let oldest = state.client_order.remove(idx);
                state.clients.remove(&oldest);
            } else {
                return Err(OAuthError {
                    code: "too_many_clients",
                    description: "Maximum number of active registered OAuth clients reached"
                        .to_string(),
                    http_status: 429,
                });
            }
        }
        state.client_order.push(client.client_id.clone());
        state
            .clients
            .insert(client.client_id.clone(), client.clone());
        Ok(client)
    }

    /// Issue a short-lived PKCE `S256` authorization code (`POST /oauth/authorize`).
    pub fn issue_authorization_code(&self, req: &AuthorizeRequest) -> Result<String, OAuthError> {
        if req.code_challenge_method != "S256" {
            return Err(OAuthError::bad_request(
                "invalid_request",
                "OAuth 2.1 requires code_challenge_method='S256'",
            ));
        }
        let valid_challenge = req.code_challenge.len() == 43
            && req
                .code_challenge
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'));
        if !valid_challenge {
            return Err(OAuthError::bad_request(
                "invalid_request",
                "code_challenge must be an exact 43-character base64url-encoded SHA-256 digest",
            ));
        }

        let mut guard = self.state.lock().unwrap();
        let state = &mut *guard;
        let now = Instant::now();
        state.auth_codes.retain(|_, rec| rec.expires_at > now);
        state
            .auth_code_order
            .retain(|c| state.auth_codes.contains_key(c));

        let client = state.clients.get(&req.client_id).ok_or_else(|| {
            OAuthError::unauthorized(
                "invalid_client",
                "Unknown client_id; register via /register",
            )
        })?;

        if !client.redirect_uris.iter().any(|u| u == &req.redirect_uri) {
            return Err(OAuthError::bad_request(
                "invalid_request",
                "redirect_uri does not match registered redirect_uris",
            ));
        }

        let scope = match req
            .scope
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(requested) => {
                let req_scopes = parse_valid_scopes(requested)?;
                let allowed_scopes: Vec<&str> = client.scope.split_whitespace().collect();
                for s in &req_scopes {
                    if !allowed_scopes.contains(&s.as_str()) {
                        return Err(OAuthError::bad_request(
                            "invalid_scope",
                            format!("Requested scope {s:?} exceeds registered client scope"),
                        ));
                    }
                }
                req_scopes.join(" ")
            }
            None => client.scope.clone(),
        };

        while state.auth_codes.len() >= self.max_auth_codes.max(1) {
            if let Some(oldest) = state.auth_code_order.first().cloned() {
                state.auth_code_order.remove(0);
                state.auth_codes.remove(&oldest);
            } else {
                break;
            }
        }

        let code = generate_opaque_token("ac");
        state.auth_code_order.push(code.clone());
        state.auth_codes.insert(
            code.clone(),
            AuthCodeRecord {
                client_id: req.client_id.clone(),
                redirect_uri: req.redirect_uri.clone(),
                code_challenge: req.code_challenge.clone(),
                scope,
                expires_at: now + Duration::from_secs(self.config.auth_code_ttl_secs.max(1)),
            },
        );
        Ok(code)
    }

    /// Exchange a single-use authorization code + PKCE `S256` `code_verifier` for a short-lived
    /// Bearer access token (`POST /oauth/token`).
    pub fn exchange_code_for_token(&self, req: &TokenRequest) -> Result<TokenResponse, OAuthError> {
        if req.grant_type != "authorization_code" {
            return Err(OAuthError::bad_request(
                "unsupported_grant_type",
                "Only grant_type='authorization_code' is supported",
            ));
        }

        let mut guard = self.state.lock().unwrap();
        let now = Instant::now();

        guard.auth_code_order.retain(|c| c != &req.code);
        let record = guard.auth_codes.remove(&req.code).ok_or_else(|| {
            OAuthError::bad_request(
                "invalid_grant",
                "Authorization code is invalid or already used",
            )
        })?;

        if record.expires_at <= now {
            return Err(OAuthError::bad_request(
                "invalid_grant",
                "Authorization code has expired",
            ));
        }
        if record.client_id != req.client_id {
            return Err(OAuthError::unauthorized(
                "invalid_client",
                "client_id does not match authorization code",
            ));
        }
        if record.redirect_uri != req.redirect_uri {
            return Err(OAuthError::bad_request(
                "invalid_grant",
                "redirect_uri does not match authorization code",
            ));
        }
        if !verify_pkce_s256(&req.code_verifier, &record.code_challenge) {
            return Err(OAuthError::bad_request(
                "invalid_grant",
                "PKCE S256 code_verifier verification failed",
            ));
        }

        let ttl_secs = self.config.token_ttl_secs.max(1);
        let token = generate_opaque_token("at");
        Self::insert_token_locked(
            &mut guard,
            self.config.max_tokens,
            token.clone(),
            AccessTokenRecord {
                client_id: record.client_id,
                scope: record.scope.clone(),
                expires_at: now + Duration::from_secs(ttl_secs),
            },
            now,
        );

        Ok(TokenResponse {
            access_token: token,
            token_type: "Bearer".to_string(),
            expires_in: ttl_secs,
            scope: record.scope,
        })
    }

    /// Issue a short-lived Bearer token directly for a registered client (useful for tests or
    /// programmatic local issuance).
    pub fn issue_token_for_client(
        &self,
        client_id: &str,
        scope: Option<&str>,
        ttl_override: Option<Duration>,
    ) -> Result<TokenResponse, OAuthError> {
        let mut guard = self.state.lock().unwrap();
        let client = guard
            .clients
            .get(client_id)
            .ok_or_else(|| OAuthError::unauthorized("invalid_client", "Unknown client_id"))?;
        let scope_str = match scope.map(str::trim).filter(|s| !s.is_empty()) {
            Some(requested) => {
                let req_scopes = parse_valid_scopes(requested)?;
                let allowed_scopes: Vec<&str> = client.scope.split_whitespace().collect();
                for s in &req_scopes {
                    if !allowed_scopes.contains(&s.as_str()) {
                        return Err(OAuthError::bad_request(
                            "invalid_scope",
                            format!("Requested scope {s:?} exceeds registered client scope"),
                        ));
                    }
                }
                req_scopes.join(" ")
            }
            None => client.scope.clone(),
        };
        let ttl =
            ttl_override.unwrap_or_else(|| Duration::from_secs(self.config.token_ttl_secs.max(1)));
        let now = Instant::now();
        let token = generate_opaque_token("at");
        Self::insert_token_locked(
            &mut guard,
            self.config.max_tokens,
            token.clone(),
            AccessTokenRecord {
                client_id: client_id.to_string(),
                scope: scope_str.clone(),
                expires_at: now + ttl,
            },
            now,
        );
        Ok(TokenResponse {
            access_token: token,
            token_type: "Bearer".to_string(),
            expires_in: ttl.as_secs(),
            scope: scope_str,
        })
    }

    fn insert_token_locked(
        guard: &mut OAuthState,
        max_tokens: usize,
        token: String,
        record: AccessTokenRecord,
        now: Instant,
    ) {
        guard.tokens.retain(|_, rec| rec.expires_at > now);
        guard.token_order.retain(|t| guard.tokens.contains_key(t));
        while guard.tokens.len() >= max_tokens.max(1) {
            if let Some(oldest) = guard.token_order.first().cloned() {
                guard.token_order.remove(0);
                guard.tokens.remove(&oldest);
            } else {
                break;
            }
        }
        guard.token_order.push(token.clone());
        guard.tokens.insert(token, record);
    }

    /// Validate a short-lived Bearer token and return its metadata if active and unexpired.
    pub fn validate_bearer_token(&self, token: &str) -> Option<AccessTokenInfo> {
        let mut guard = self.state.lock().unwrap();
        let now = Instant::now();
        let rec = guard.tokens.get(token)?;
        if rec.expires_at <= now {
            guard.tokens.remove(token);
            guard.token_order.retain(|t| t != token);
            return None;
        }
        Some(AccessTokenInfo {
            client_id: rec.client_id.clone(),
            scope: rec.scope.clone(),
            remaining_secs: rec.expires_at.saturating_duration_since(now).as_secs(),
        })
    }

    /// Revoke an active Bearer token. Returns `true` if the token existed.
    pub fn revoke_token(&self, token: &str) -> bool {
        let mut guard = self.state.lock().unwrap();
        guard.token_order.retain(|t| t != token);
        guard.tokens.remove(token).is_some()
    }

    /// Number of currently registered clients.
    pub fn client_count(&self) -> usize {
        self.state.lock().unwrap().clients.len()
    }

    /// Number of currently active (unexpired) access tokens.
    pub fn active_token_count(&self) -> usize {
        let mut guard = self.state.lock().unwrap();
        let state = &mut *guard;
        let now = Instant::now();
        state.tokens.retain(|_, rec| rec.expires_at > now);
        state.token_order.retain(|t| state.tokens.contains_key(t));
        state.tokens.len()
    }

    /// Number of currently active (unexpired) pending authorization codes.
    pub fn active_auth_code_count(&self) -> usize {
        let mut guard = self.state.lock().unwrap();
        let state = &mut *guard;
        let now = Instant::now();
        state.auth_codes.retain(|_, rec| rec.expires_at > now);
        state
            .auth_code_order
            .retain(|c| state.auth_codes.contains_key(c));
        state.auth_codes.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pkce_s256_matches_rfc7636_appendix_b_vector() {
        // Official RFC 7636 Appendix B test vector
        let verifier = "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk";
        let expected = "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM";
        assert_eq!(compute_pkce_s256_challenge(verifier), expected);
        assert!(verify_pkce_s256(verifier, expected));
        assert!(!verify_pkce_s256(
            "wrong-verifier-of-sufficient-length-1234567890123456",
            expected
        ));
        // Too short (< 43 chars) rejected
        assert!(!verify_pkce_s256(
            "short",
            &compute_pkce_s256_challenge("short")
        ));
    }

    #[test]
    fn dcr_authorize_pkce_exchange_and_bearer_validation_lifecycle() {
        let oauth = OAuthServer::new(OAuthConfig::for_issuer("http://127.0.0.1:8787"));
        let meta = oauth.metadata_json();
        assert_eq!(meta["issuer"], "http://127.0.0.1:8787");
        assert_eq!(
            meta["registration_endpoint"],
            "http://127.0.0.1:8787/register"
        );
        assert_eq!(
            meta["code_challenge_methods_supported"],
            serde_json::json!(["S256"])
        );

        // 1. Dynamic Client Registration (RFC 7591)
        let client = oauth
            .register_client(DcrRequest {
                client_name: Some("codex-cli".into()),
                redirect_uris: vec!["http://127.0.0.1:41234/callback".into()],
                ..Default::default()
            })
            .unwrap();
        assert!(client.client_id.starts_with("cid_"));
        assert_eq!(oauth.client_count(), 1);

        // 2. Authorize with PKCE S256
        let verifier = "a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6q7r8s9t0u1v2w3x4";
        let challenge = compute_pkce_s256_challenge(verifier);

        // Plain method must be rejected under OAuth 2.1
        let plain_err = oauth
            .issue_authorization_code(&AuthorizeRequest {
                client_id: client.client_id.clone(),
                redirect_uri: "http://127.0.0.1:41234/callback".into(),
                code_challenge: challenge.clone(),
                code_challenge_method: "plain".into(),
                scope: None,
                state: None,
            })
            .unwrap_err();
        assert_eq!(plain_err.code, "invalid_request");

        let code = oauth
            .issue_authorization_code(&AuthorizeRequest {
                client_id: client.client_id.clone(),
                redirect_uri: "http://127.0.0.1:41234/callback".into(),
                code_challenge: challenge,
                code_challenge_method: "S256".into(),
                scope: Some("mcp:read".into()),
                state: Some("xyz".into()),
            })
            .unwrap();

        // 3. Exchange code + verifier for short-lived Bearer token
        let token_resp = oauth
            .exchange_code_for_token(&TokenRequest {
                grant_type: "authorization_code".into(),
                client_id: client.client_id.clone(),
                code: code.clone(),
                redirect_uri: "http://127.0.0.1:41234/callback".into(),
                code_verifier: verifier.into(),
            })
            .unwrap();
        assert_eq!(token_resp.token_type, "Bearer");
        assert_eq!(token_resp.scope, "mcp:read");
        assert!(token_resp.access_token.starts_with("at_"));

        // Single-use code replay must fail
        let replay = oauth.exchange_code_for_token(&TokenRequest {
            grant_type: "authorization_code".into(),
            client_id: client.client_id.clone(),
            code,
            redirect_uri: "http://127.0.0.1:41234/callback".into(),
            code_verifier: verifier.into(),
        });
        assert!(replay.is_err());

        // 4. Validate and revoke Bearer token
        let info = oauth
            .validate_bearer_token(&token_resp.access_token)
            .expect("valid bearer token");
        assert_eq!(info.client_id, client.client_id);
        assert_eq!(info.scope, "mcp:read");

        assert!(oauth.revoke_token(&token_resp.access_token));
        assert!(
            oauth
                .validate_bearer_token(&token_resp.access_token)
                .is_none()
        );
    }

    #[test]
    fn expired_bearer_token_is_rejected() {
        let oauth = OAuthServer::new(OAuthConfig::for_issuer("http://127.0.0.1:8787"));
        let client = oauth
            .register_client(DcrRequest {
                redirect_uris: vec!["http://127.0.0.1:41234/callback".into()],
                ..Default::default()
            })
            .unwrap();
        let token = oauth
            .issue_token_for_client(&client.client_id, None, Some(Duration::from_millis(1)))
            .unwrap();
        std::thread::sleep(Duration::from_millis(10));
        assert!(oauth.validate_bearer_token(&token.access_token).is_none());
    }

    #[test]
    fn strict_redirect_uri_validation_rejects_unsafe_uris() {
        let oauth = OAuthServer::new(OAuthConfig::for_issuer("http://127.0.0.1:8787"));

        // Empty redirect_uris must be rejected
        assert_eq!(
            oauth
                .register_client(DcrRequest::default())
                .unwrap_err()
                .code,
            "invalid_redirect_uri"
        );

        // Allowed loopback http:// and https:// URIs
        for ok in [
            "http://127.0.0.1/cb",
            "http://127.0.0.1:8080/callback",
            "http://localhost/cb",
            "http://localhost:3000/cb?foo=1",
            "http://[::1]:9000/cb",
            "https://client.example.com/oauth/callback",
        ] {
            assert!(
                validate_redirect_uri(ok).is_ok(),
                "expected valid redirect_uri: {ok}"
            );
        }

        // Rejected wildcards, non-loopback http, arbitrary schemes, fragments, userinfo
        for bad in [
            "",
            "   ",
            "http://127.0.0.1:8080/*",
            "http://evil.example.com/cb",
            "http://127.0.0.1.evil.com/cb",
            "http://localhost.evil.com/cb",
            "http://localhost@evil.com/cb",
            "javascript://alert(1)",
            "custom://callback",
            "ftp://127.0.0.1/cb",
            "http://127.0.0.1/cb#frag",
            "https:///missing-host",
            "https://*.example.com/cb",
        ] {
            assert!(
                validate_redirect_uri(bad).is_err(),
                "expected invalid redirect_uri: {bad}"
            );
        }
    }

    #[test]
    fn scope_escalation_is_rejected_at_authorize() {
        let oauth = OAuthServer::new(OAuthConfig::for_issuer("http://127.0.0.1:8787"));
        let client = oauth
            .register_client(DcrRequest {
                redirect_uris: vec!["http://127.0.0.1:41234/cb".into()],
                scope: Some("mcp:read".into()),
                ..Default::default()
            })
            .unwrap();
        let verifier = "a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6q7r8s9t0u1v2w3x4";
        let err = oauth
            .issue_authorization_code(&AuthorizeRequest {
                client_id: client.client_id,
                redirect_uri: "http://127.0.0.1:41234/cb".into(),
                code_challenge: compute_pkce_s256_challenge(verifier),
                code_challenge_method: "S256".into(),
                scope: Some("mcp:control".into()),
                state: None,
            })
            .unwrap_err();
        assert_eq!(err.code, "invalid_scope");
    }

    #[test]
    fn audit09_auth_codes_bounded_pkce_43_dcr_metadata_and_issue_token_scope() {
        let mut cfg = OAuthConfig::for_issuer("http://127.0.0.1:8787");
        cfg.max_clients = 2;
        let oauth = OAuthServer::new(cfg).with_max_auth_codes(3);

        // 1. Unsupported response_types & token_endpoint_auth_method rejected
        let bad_resp_type = oauth
            .register_client(DcrRequest {
                redirect_uris: vec!["http://127.0.0.1:41234/cb".into()],
                response_types: Some(vec!["token".into()]),
                ..Default::default()
            })
            .unwrap_err();
        assert_eq!(bad_resp_type.code, "invalid_client_metadata");

        let bad_auth_method = oauth
            .register_client(DcrRequest {
                redirect_uris: vec!["http://127.0.0.1:41234/cb".into()],
                token_endpoint_auth_method: Some("client_secret_basic".into()),
                ..Default::default()
            })
            .unwrap_err();
        assert_eq!(bad_auth_method.code, "invalid_client_metadata");

        // 2. Register read-only client
        let c1 = oauth
            .register_client(DcrRequest {
                redirect_uris: vec!["http://127.0.0.1:41234/cb".into()],
                scope: Some("mcp:read".into()),
                ..Default::default()
            })
            .unwrap();

        // 3. PKCE code_challenge must be exact 43 base64url chars (no whitespace, no padding, no 44-char)
        let verifier = "a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6q7r8s9t0u1v2w3x4";
        let valid_challenge = compute_pkce_s256_challenge(verifier);
        assert_eq!(valid_challenge.len(), 43);
        for bad_challenge in [
            format!(" {valid_challenge}"),
            format!("{valid_challenge} "),
            format!("{valid_challenge}A"),
            format!("{}=", &valid_challenge[..42]),
            format!("{}+", &valid_challenge[..42]),
            "too-short".to_string(),
        ] {
            let err = oauth
                .issue_authorization_code(&AuthorizeRequest {
                    client_id: c1.client_id.clone(),
                    redirect_uri: "http://127.0.0.1:41234/cb".into(),
                    code_challenge: bad_challenge.clone(),
                    code_challenge_method: "S256".into(),
                    scope: Some("mcp:read".into()),
                    state: None,
                })
                .unwrap_err();
            assert_eq!(
                err.code, "invalid_request",
                "expected invalid_request for {bad_challenge:?}"
            );
        }

        // 4. auth_codes stays strictly bounded at max_auth_codes (3)
        for _ in 0..5 {
            oauth
                .issue_authorization_code(&AuthorizeRequest {
                    client_id: c1.client_id.clone(),
                    redirect_uri: "http://127.0.0.1:41234/cb".into(),
                    code_challenge: valid_challenge.clone(),
                    code_challenge_method: "S256".into(),
                    scope: Some("mcp:read".into()),
                    state: None,
                })
                .unwrap();
        }
        assert_eq!(oauth.active_auth_code_count(), 3);

        // 5. issue_token_for_client enforces parse_valid_scopes + client subset check
        let esc = oauth
            .issue_token_for_client(&c1.client_id, Some("mcp:control"), None)
            .unwrap_err();
        assert_eq!(esc.code, "invalid_scope");
        let unknown = oauth
            .issue_token_for_client(&c1.client_id, Some("mcp:admin"), None)
            .unwrap_err();
        assert_eq!(unknown.code, "invalid_scope");

        // 6. Active clients with live tokens are protected from DCR eviction
        let _t1 = oauth
            .issue_token_for_client(&c1.client_id, Some("mcp:read"), None)
            .unwrap();
        let c2 = oauth
            .register_client(DcrRequest {
                redirect_uris: vec!["http://127.0.0.1:41234/cb".into()],
                ..Default::default()
            })
            .unwrap();
        let _t2 = oauth
            .issue_token_for_client(&c2.client_id, Some("mcp:read"), None)
            .unwrap();
        let overflow = oauth
            .register_client(DcrRequest {
                redirect_uris: vec!["http://127.0.0.1:41234/cb".into()],
                ..Default::default()
            })
            .unwrap_err();
        assert_eq!(overflow.http_status, 429);
        assert_eq!(overflow.code, "too_many_clients");

        // 7. Digest-based constant_time_eq handles differing lengths safely
        assert!(constant_time_eq(b"secret-token", b"secret-token"));
        assert!(!constant_time_eq(b"secret-token", b"secret-tokeN"));
        assert!(!constant_time_eq(b"short", b"much-longer-secret"));
    }
}

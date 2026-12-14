//! Native Lock-Screen Push Notification Approval Bridge (`Section 2 #4`).
//!
//! Dispatches PII/secret-redacted push notifications to an operator's mobile device
//! whenever a new pending [`ApprovalCard`] is created in [`crate::approval::ApprovalBroker`],
//! allowing 1-tap review & WebAuthn passkey approval from the lock screen.
//!
//! Supported providers:
//! - [`PushProviderKind::Ntfy`]: `POST <server>/<topic>` with `Title`, `Priority: high`,
//!   `Tags: iphone,lock`, and optional `Click: <approve_url>` + `Authorization: Bearer <token>`.
//! - [`PushProviderKind::Bark`]: `POST <server>/push` with JSON
//!   `{"device_key", "title", "body", "url", "level": "timeSensitive"}`.
//! - [`PushProviderKind::Pushcut`]: `POST https://api.pushcut.io/v1/notifications/<name>`
//!   with `API-Key` / `Authorization: Bearer`, `title`, `text`, and `defaultAction.url`.
//! - [`PushProviderKind::WebhookHmacSha256`]: `POST <url>` JSON event signed with
//!   `X-Agent-Iphone-Signature: sha256=<hmac_sha256_hex>` via `aws-lc-rs`.

use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use agent_iphone_vision::otp_redact::scrub_otp_text;
use aws_lc_rs::hmac;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use zeroize::Zeroizing;

use crate::approval::ApprovalCard;
use crate::error::{CoreError, CoreResult};
use crate::policy::redact_for_logging;
use crate::secrets::{SecretHandle, SecretProvider};

/// Environment variable selecting the push provider (`ntfy`, `bark`, `pushcut`, `webhook_hmac_sha256`).
pub const PUSH_PROVIDER_ENV: &str = "AGENT_IPHONE_PUSH_PROVIDER";
/// Environment variable setting the provider endpoint URL (or Pushcut notification name).
pub const PUSH_URL_ENV: &str = "AGENT_IPHONE_PUSH_URL";
/// Environment variable supplying the bearer token, Pushcut API key, Bark device key, or webhook HMAC secret
/// (may also be a `SecretHandle` URI such as `env://...`, `keychain://...`, or `op://...`).
pub const PUSH_TOKEN_ENV: &str = "AGENT_IPHONE_PUSH_TOKEN";
/// Optional dedicated Bark device key environment variable (`AGENT_IPHONE_PUSH_DEVICE_KEY`).
pub const PUSH_DEVICE_KEY_ENV: &str = "AGENT_IPHONE_PUSH_DEVICE_KEY";
/// Environment variable setting the public base URL of the approval web UI (e.g. `https://host.ts.net:8765`).
pub const APPROVE_PUBLIC_URL_ENV: &str = "AGENT_IPHONE_APPROVE_PUBLIC_URL";
/// Legacy optional environment variable for mirror auth token (retained for configuration
/// compatibility; reusable mirror tokens are NEVER emitted into external push URLs, which
/// exclusively attach short-lived single-use `#grant=<urlenc>` fragments).
pub const APPROVE_MIRROR_TOKEN_ENV: &str = "AGENT_IPHONE_APPROVE_MIRROR_TOKEN";
/// Fallback mirror auth token environment variable (`AGENT_IPHONE_MIRROR_TOKEN`).
const MIRROR_TOKEN_FALLBACK_ENV: &str = "AGENT_IPHONE_MIRROR_TOKEN";

/// Default HTTP timeout for outbound push notification delivery (5 seconds).
pub const DEFAULT_PUSH_TIMEOUT_SECS: u64 = 5;

/// Maximum response body bytes read from a push server (16 KiB).
const MAX_PUSH_RESPONSE_BYTES: u64 = 16 * 1024;

/// Supported lock-screen push notification providers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PushProviderKind {
    Ntfy,
    Bark,
    Pushcut,
    WebhookHmacSha256,
}

impl PushProviderKind {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "ntfy" | "ntfy.sh" => Some(Self::Ntfy),
            "bark" => Some(Self::Bark),
            "pushcut" => Some(Self::Pushcut),
            "webhook" | "webhook_hmac_sha256" | "webhook-hmac-sha256" | "hmac" => {
                Some(Self::WebhookHmacSha256)
            }
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ntfy => "ntfy",
            Self::Bark => "bark",
            Self::Pushcut => "pushcut",
            Self::WebhookHmacSha256 => "webhook_hmac_sha256",
        }
    }
}

/// Outbound HTTP POST request built for a push notification provider.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PushHttpRequest {
    pub url: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
    pub timeout: Duration,
}

/// Bounded HTTP response returned by a [`PushHttpTransport`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PushHttpResponse {
    pub status: u16,
    pub body: String,
}

/// Injectable synchronous HTTP transport for push notifications (mockable offline in unit tests).
pub trait PushHttpTransport: Send + Sync + fmt::Debug {
    fn post(&self, req: &PushHttpRequest) -> CoreResult<PushHttpResponse>;
}

/// Production [`PushHttpTransport`] backed by `ureq` (`rustls`).
#[derive(Debug, Default, Clone, Copy)]
pub struct UreqPushHttpTransport;

impl PushHttpTransport for UreqPushHttpTransport {
    fn post(&self, req: &PushHttpRequest) -> CoreResult<PushHttpResponse> {
        let config = ureq::Agent::config_builder()
            .timeout_global(Some(req.timeout))
            .http_status_as_error(false)
            .build();
        let agent: ureq::Agent = config.into();
        let mut builder = agent.post(&req.url);
        for (name, value) in &req.headers {
            builder = builder.header(name.as_str(), value.as_str());
        }
        let mut resp = builder.send(req.body.as_slice()).map_err(|e| {
            CoreError::coded(
                "PUSH_DELIVERY_FAILED",
                format!("Push notification HTTP POST to {} failed: {e}", req.url),
            )
        })?;
        let status = resp.status().as_u16();
        let bytes = resp
            .body_mut()
            .with_config()
            .limit(MAX_PUSH_RESPONSE_BYTES)
            .read_to_vec()
            .unwrap_or_default();
        Ok(PushHttpResponse {
            status,
            body: String::from_utf8_lossy(&bytes).into_owned(),
        })
    }
}

/// Configuration for [`PushApprovalNotifier`].
///
/// Secrets (`token_or_secret`, `bark_device_key`, `approve_mirror_token`) are stored in
/// [`Zeroizing`] buffers and redacted in [`fmt::Debug`].
#[derive(Clone)]
pub struct PushApprovalConfig {
    pub provider: PushProviderKind,
    pub endpoint_url: String,
    pub token_or_secret: Option<Zeroizing<String>>,
    pub bark_device_key: Option<Zeroizing<String>>,
    pub approve_public_url: Option<String>,
    pub approve_mirror_token: Option<Zeroizing<String>>,
    pub timeout: Duration,
}

impl fmt::Debug for PushApprovalConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PushApprovalConfig")
            .field("provider", &self.provider)
            .field("endpoint_url", &self.endpoint_url)
            .field(
                "token_or_secret",
                &self.token_or_secret.as_ref().map(|_| "<redacted>"),
            )
            .field(
                "bark_device_key",
                &self.bark_device_key.as_ref().map(|_| "<redacted>"),
            )
            .field("approve_public_url", &self.approve_public_url)
            .field(
                "approve_mirror_token",
                &self.approve_mirror_token.as_ref().map(|_| "<redacted>"),
            )
            .field("timeout", &self.timeout)
            .finish()
    }
}

impl PushApprovalConfig {
    /// Construct an `ntfy` push configuration (`POST <topic_url>`).
    pub fn ntfy(topic_url: impl Into<String>) -> Self {
        Self {
            provider: PushProviderKind::Ntfy,
            endpoint_url: topic_url.into(),
            token_or_secret: None,
            bark_device_key: None,
            approve_public_url: None,
            approve_mirror_token: None,
            timeout: Duration::from_secs(DEFAULT_PUSH_TIMEOUT_SECS),
        }
    }

    /// Construct a `Bark` push configuration (`POST <server_url>/push`).
    pub fn bark(server_url: impl Into<String>, device_key: impl Into<String>) -> Self {
        Self {
            provider: PushProviderKind::Bark,
            endpoint_url: server_url.into(),
            token_or_secret: None,
            bark_device_key: Some(Zeroizing::new(device_key.into())),
            approve_public_url: None,
            approve_mirror_token: None,
            timeout: Duration::from_secs(DEFAULT_PUSH_TIMEOUT_SECS),
        }
    }

    /// Construct a `Pushcut` push configuration (`POST https://api.pushcut.io/v1/notifications/<name>`).
    pub fn pushcut(
        notification_url_or_name: impl Into<String>,
        api_key: impl Into<String>,
    ) -> Self {
        Self {
            provider: PushProviderKind::Pushcut,
            endpoint_url: notification_url_or_name.into(),
            token_or_secret: Some(Zeroizing::new(api_key.into())),
            bark_device_key: None,
            approve_public_url: None,
            approve_mirror_token: None,
            timeout: Duration::from_secs(DEFAULT_PUSH_TIMEOUT_SECS),
        }
    }

    /// Construct an HMAC-SHA256 signed webhook configuration.
    pub fn webhook_hmac_sha256(
        webhook_url: impl Into<String>,
        hmac_secret: impl Into<String>,
    ) -> Self {
        Self {
            provider: PushProviderKind::WebhookHmacSha256,
            endpoint_url: webhook_url.into(),
            token_or_secret: Some(Zeroizing::new(hmac_secret.into())),
            bark_device_key: None,
            approve_public_url: None,
            approve_mirror_token: None,
            timeout: Duration::from_secs(DEFAULT_PUSH_TIMEOUT_SECS),
        }
    }

    pub fn with_token(mut self, token: impl Into<String>) -> Self {
        let t = token.into();
        if !t.trim().is_empty() {
            self.token_or_secret = Some(Zeroizing::new(t));
        }
        self
    }

    pub fn with_bark_device_key(mut self, device_key: impl Into<String>) -> Self {
        let k = device_key.into();
        if !k.trim().is_empty() {
            self.bark_device_key = Some(Zeroizing::new(k));
        }
        self
    }

    pub fn with_approve_public_url(mut self, base_url: impl Into<String>) -> Self {
        let trimmed = base_url.into().trim().trim_end_matches('/').to_string();
        if !trimmed.is_empty() {
            self.approve_public_url = Some(trimmed);
        }
        self
    }

    /// Retained for configuration compatibility. Reusable mirror tokens are NEVER embedded
    /// into outbound push URLs; one-tap `/approve` URLs exclusively carry single-use
    /// `#grant=<urlenc>` fragments minted per card.
    pub fn with_approve_mirror_token(mut self, token: impl Into<String>) -> Self {
        let trimmed = token.into().trim().to_string();
        if !trimmed.is_empty() {
            self.approve_mirror_token = Some(Zeroizing::new(trimmed));
        }
        self
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout.max(Duration::from_millis(200));
        self
    }

    fn from_lookup<F: Fn(&str) -> Option<String>>(lookup: F) -> CoreResult<Option<Self>> {
        let Some(raw_provider) = lookup(PUSH_PROVIDER_ENV)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
        else {
            return Ok(None);
        };
        let provider = PushProviderKind::parse(&raw_provider).ok_or_else(|| {
            CoreError::coded(
                "INVALID_PUSH_CONFIG",
                format!(
                    "Unsupported {PUSH_PROVIDER_ENV}={raw_provider:?} (expected ntfy, bark, pushcut, or webhook_hmac_sha256)."
                ),
            )
        })?;
        let endpoint_url = lookup(PUSH_URL_ENV)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                CoreError::coded(
                    "INVALID_PUSH_CONFIG",
                    format!("{PUSH_URL_ENV} must be set when {PUSH_PROVIDER_ENV} is enabled."),
                )
            })?;
        let token_or_secret = lookup(PUSH_TOKEN_ENV)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .map(Zeroizing::new);
        let bark_device_key = lookup(PUSH_DEVICE_KEY_ENV)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .map(Zeroizing::new);
        let approve_public_url = lookup(APPROVE_PUBLIC_URL_ENV)
            .map(|s| s.trim().trim_end_matches('/').to_string())
            .filter(|s| !s.is_empty());
        let approve_mirror_token = lookup(APPROVE_MIRROR_TOKEN_ENV)
            .or_else(|| lookup(MIRROR_TOKEN_FALLBACK_ENV))
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .map(Zeroizing::new);

        Ok(Some(Self {
            provider,
            endpoint_url,
            token_or_secret,
            bark_device_key,
            approve_public_url,
            approve_mirror_token,
            timeout: Duration::from_secs(DEFAULT_PUSH_TIMEOUT_SECS),
        }))
    }

    fn has_known_secret_handle_scheme(raw: &str) -> bool {
        let lower = raw.trim().to_ascii_lowercase();
        [
            "env://",
            "keychain://",
            "op://",
            "bw://",
            "bw-totp://",
            "file://",
            "mem://",
            "memory://",
            "vault://",
        ]
        .iter()
        .any(|prefix| lower.starts_with(prefix))
    }

    async fn resolve_secret_field(
        field: &mut Option<Zeroizing<String>>,
        secret_provider: &dyn SecretProvider,
    ) -> CoreResult<()> {
        if let Some(ref raw) = *field {
            if Self::has_known_secret_handle_scheme(raw) {
                // Fail closed if a known SecretHandle URI scheme is malformed instead of
                // silently sending the raw URI string as a literal bearer token.
                let handle = SecretHandle::parse_uri(raw)?;
                let resolved = secret_provider.resolve(&handle).await?;
                let text = resolved.as_str()?.trim().to_string();
                *field = Some(Zeroizing::new(text));
            } else if raw.contains("://")
                && let Ok(handle) = SecretHandle::parse_uri(raw)
            {
                let resolved = secret_provider.resolve(&handle).await?;
                let text = resolved.as_str()?.trim().to_string();
                *field = Some(Zeroizing::new(text));
            }
        }
        Ok(())
    }

    async fn from_lookup_with_secrets<F: Fn(&str) -> Option<String>>(
        lookup: F,
        secret_provider: &dyn SecretProvider,
    ) -> CoreResult<Option<Self>> {
        let Some(mut cfg) = Self::from_lookup(lookup)? else {
            return Ok(None);
        };
        Self::resolve_secret_field(&mut cfg.token_or_secret, secret_provider).await?;
        Self::resolve_secret_field(&mut cfg.bark_device_key, secret_provider).await?;
        Self::resolve_secret_field(&mut cfg.approve_mirror_token, secret_provider).await?;
        Ok(Some(cfg))
    }

    /// Load configuration from process environment variables (`AGENT_IPHONE_PUSH_*`).
    ///
    /// Returns `Ok(None)` if `AGENT_IPHONE_PUSH_PROVIDER` is unset or empty.
    pub fn from_env() -> CoreResult<Option<Self>> {
        Self::from_lookup(|k| std::env::var(k).ok())
    }

    /// Load configuration from environment variables, resolving `AGENT_IPHONE_PUSH_TOKEN`,
    /// `AGENT_IPHONE_PUSH_DEVICE_KEY`, and `AGENT_IPHONE_APPROVE_MIRROR_TOKEN` through
    /// `secret_provider` when formatted as a [`SecretHandle`] URI (e.g. `env://...`,
    /// `keychain://...`, `op://...`, `bw://...`).
    pub async fn from_env_with_secrets(
        secret_provider: &dyn SecretProvider,
    ) -> CoreResult<Option<Self>> {
        Self::from_lookup_with_secrets(|k| std::env::var(k).ok(), secret_provider).await
    }

    /// Build the one-tap approval URL for `card_id` if `approve_public_url` is configured.
    ///
    /// When a short-lived, single-use, card-scoped `card_grant` is provided (minted by
    /// `ApprovalBroker::mint_card_approve_grant`), attaches `#grant=<urlenc>` as a URL
    /// fragment so the grant never appears in HTTP proxy logs or `Referer` headers and is
    /// exchanged client-side via `POST /api/approve/exchange` in `mirror.rs`.
    ///
    /// Reusable `approve_mirror_token` values are NEVER embedded into outbound push URLs
    /// sent to third-party notification providers.
    pub fn build_approve_url(&self, card_id: &str, card_grant: Option<&str>) -> Option<String> {
        let base = self
            .approve_public_url
            .as_deref()
            .map(str::trim)
            .map(|s| s.trim_end_matches('/'))
            .filter(|s| !s.is_empty())?;
        let sanitized_id: String = card_id
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_'))
            .collect();
        if sanitized_id.is_empty() {
            return None;
        }
        let mut url = format!("{base}/approve?card_id={sanitized_id}");
        if let Some(grant) = card_grant.map(str::trim).filter(|s| !s.is_empty()) {
            url.push_str("#grant=");
            url.push_str(&percent_encode_url_component(grant));
        }
        Some(url)
    }
}

fn percent_encode_url_component(raw: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = String::with_capacity(raw.len());
    for &b in raw.as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push('%');
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0f) as usize] as char);
        }
    }
    out
}

/// Scrub secrets, credentials, PII, and OTP codes from approval summaries before pushing
/// over third-party notification infrastructure.
pub fn sanitize_push_text(raw: &str) -> String {
    let redacted = redact_for_logging(raw);
    let scrubbed = scrub_otp_text(&redacted);
    scrubbed
        .chars()
        .map(|c| if c.is_control() && c != '\n' { ' ' } else { c })
        .collect::<String>()
        .trim()
        .to_string()
}

fn sanitize_header_value(raw: &str) -> String {
    sanitize_push_text(raw)
        .replace(['\r', '\n'], " ")
        .trim()
        .to_string()
}

fn hex_encode_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn hex_decode(hex: &str) -> Option<Vec<u8>> {
    let trimmed = hex.trim();
    if trimmed.is_empty() || !trimmed.len().is_multiple_of(2) {
        return None;
    }
    let bytes = trimmed.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.as_chunks::<2>().0 {
        let hi = match pair[0] {
            b'0'..=b'9' => pair[0] - b'0',
            b'a'..=b'f' => pair[0] - b'a' + 10,
            b'A'..=b'F' => pair[0] - b'A' + 10,
            _ => return None,
        };
        let lo = match pair[1] {
            b'0'..=b'9' => pair[1] - b'0',
            b'a'..=b'f' => pair[1] - b'a' + 10,
            b'A'..=b'F' => pair[1] - b'A' + 10,
            _ => return None,
        };
        out.push((hi << 4) | lo);
    }
    Some(out)
}

/// Compute `X-Agent-Iphone-Signature` header value (`sha256=<64-hex>`) using `aws-lc-rs`.
pub fn compute_webhook_hmac_sha256(secret: &str, body: &[u8]) -> String {
    let key = hmac::Key::new(hmac::HMAC_SHA256, secret.as_bytes());
    let tag = hmac::sign(&key, body);
    format!("sha256={}", hex_encode_lower(tag.as_ref()))
}

/// Constant-time verification of an `X-Agent-Iphone-Signature: sha256=<hex>` header.
pub fn verify_webhook_hmac_sha256(secret: &str, body: &[u8], signature_header: &str) -> bool {
    let Some(hex_part) = signature_header.trim().strip_prefix("sha256=") else {
        return false;
    };
    let Some(sig_bytes) = hex_decode(hex_part).filter(|b| b.len() == 32) else {
        return false;
    };
    let key = hmac::Key::new(hmac::HMAC_SHA256, secret.as_bytes());
    hmac::verify(&key, body, &sig_bytes).is_ok()
}

/// Dispatches native lock-screen approval push notifications for pending [`ApprovalCard`]s.
#[derive(Debug, Clone)]
pub struct PushApprovalNotifier {
    config: PushApprovalConfig,
    transport: Arc<dyn PushHttpTransport>,
}

impl PushApprovalNotifier {
    pub fn new(config: PushApprovalConfig) -> Self {
        Self::with_transport(config, Arc::new(UreqPushHttpTransport))
    }

    pub fn with_transport(
        config: PushApprovalConfig,
        transport: Arc<dyn PushHttpTransport>,
    ) -> Self {
        Self { config, transport }
    }

    pub fn from_env() -> CoreResult<Option<Self>> {
        Ok(PushApprovalConfig::from_env()?.map(Self::new))
    }

    pub async fn from_env_with_secrets(
        secret_provider: &dyn SecretProvider,
    ) -> CoreResult<Option<Self>> {
        Ok(PushApprovalConfig::from_env_with_secrets(secret_provider)
            .await?
            .map(Self::new))
    }

    /// Retained for configuration compatibility. Reusable mirror tokens are NEVER embedded
    /// into outbound push URLs; one-tap `/approve` URLs exclusively carry single-use
    /// `#grant=<urlenc>` fragments minted per card.
    pub fn with_approve_mirror_token(mut self, token: impl Into<String>) -> Self {
        self.config = self.config.with_approve_mirror_token(token);
        self
    }

    pub fn config(&self) -> &PushApprovalConfig {
        &self.config
    }

    /// Build the exact redacted HTTP request for a pending [`ApprovalCard`] without a grant.
    pub fn build_request(&self, card: &ApprovalCard) -> CoreResult<PushHttpRequest> {
        self.build_request_with_grant(card, None)
    }

    /// Build the exact redacted HTTP request for a pending [`ApprovalCard`], optionally
    /// attaching a single-use, card-scoped `#grant=<urlenc>` fragment to the one-tap URL.
    pub fn build_request_with_grant(
        &self,
        card: &ApprovalCard,
        card_grant: Option<&str>,
    ) -> CoreResult<PushHttpRequest> {
        let tool_clean = sanitize_header_value(&card.binding.tool);
        let summary_clean = sanitize_push_text(&card.summary);
        let device_clean = sanitize_header_value(&card.binding.device_id);
        let ttl_secs = card
            .expires_at_ms
            .saturating_sub(card.created_at_ms)
            .div_ceil(1000);
        let passkey_note = if card.requires_passkey {
            " [Passkey Required]"
        } else {
            ""
        };
        let title = format!("Approval Required: {tool_clean}{passkey_note}");
        let body_text = format!(
            "{summary_clean}\nDevice: {device_clean} | Card: {} | TTL: {ttl_secs}s",
            card.card_id
        );
        let approve_url = self.config.build_approve_url(&card.card_id, card_grant);

        match self.config.provider {
            PushProviderKind::Ntfy => {
                let url = self.config.endpoint_url.trim().to_string();
                if url.is_empty() {
                    return Err(CoreError::coded(
                        "INVALID_PUSH_CONFIG",
                        "Ntfy endpoint_url must be non-empty.",
                    ));
                }
                let mut headers = vec![
                    ("Title".to_string(), sanitize_header_value(&title)),
                    ("Priority".to_string(), "high".to_string()),
                    ("Tags".to_string(), "iphone,lock".to_string()),
                    (
                        "Content-Type".to_string(),
                        "text/plain; charset=utf-8".to_string(),
                    ),
                ];
                if let Some(ref click) = approve_url {
                    headers.push(("Click".to_string(), click.clone()));
                }
                if let Some(ref tok) = self.config.token_or_secret
                    && !tok.trim().is_empty()
                {
                    headers.push((
                        "Authorization".to_string(),
                        format!("Bearer {}", tok.trim()),
                    ));
                }
                Ok(PushHttpRequest {
                    url,
                    headers,
                    body: body_text.into_bytes(),
                    timeout: self.config.timeout,
                })
            }
            PushProviderKind::Bark => {
                let base = self.config.endpoint_url.trim().trim_end_matches('/');
                if base.is_empty() {
                    return Err(CoreError::coded(
                        "INVALID_PUSH_CONFIG",
                        "Bark server URL must be non-empty.",
                    ));
                }
                let url = if base.ends_with("/push") {
                    base.to_string()
                } else {
                    format!("{base}/push")
                };
                let device_key = self
                    .config
                    .bark_device_key
                    .as_deref()
                    .or(self.config.token_or_secret.as_deref())
                    .map(|s| s.trim())
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        CoreError::coded(
                            "INVALID_PUSH_CONFIG",
                            "Bark push requires a non-empty device_key (or token_or_secret).",
                        )
                    })?;
                let mut payload = Map::new();
                payload.insert("device_key".into(), Value::String(device_key.to_string()));
                payload.insert("title".into(), Value::String(title));
                payload.insert("body".into(), Value::String(body_text));
                payload.insert("level".into(), Value::String("timeSensitive".into()));
                payload.insert("group".into(), Value::String("agent-iphone".into()));
                if let Some(click) = approve_url {
                    payload.insert("url".into(), Value::String(click));
                }
                let mut headers =
                    vec![("Content-Type".to_string(), "application/json".to_string())];
                if self.config.bark_device_key.is_some()
                    && let Some(ref tok) = self.config.token_or_secret
                    && !tok.trim().is_empty()
                {
                    headers.push((
                        "Authorization".to_string(),
                        format!("Bearer {}", tok.trim()),
                    ));
                }
                Ok(PushHttpRequest {
                    url,
                    headers,
                    body: serde_json::to_vec(&Value::Object(payload))?,
                    timeout: self.config.timeout,
                })
            }
            PushProviderKind::Pushcut => {
                let raw = self.config.endpoint_url.trim();
                if raw.is_empty() {
                    return Err(CoreError::coded(
                        "INVALID_PUSH_CONFIG",
                        "Pushcut notification URL or name must be non-empty.",
                    ));
                }
                let url = if raw.starts_with("http://") || raw.starts_with("https://") {
                    raw.to_string()
                } else {
                    format!(
                        "https://api.pushcut.io/v1/notifications/{}",
                        raw.trim_start_matches('/')
                    )
                };
                let mut headers =
                    vec![("Content-Type".to_string(), "application/json".to_string())];
                if let Some(ref api_key) = self.config.token_or_secret
                    && !api_key.trim().is_empty()
                {
                    let key = api_key.trim();
                    headers.push(("API-Key".to_string(), key.to_string()));
                    headers.push(("Authorization".to_string(), format!("Bearer {key}")));
                }
                let mut payload = Map::new();
                payload.insert("title".into(), Value::String(title));
                payload.insert("text".into(), Value::String(body_text));
                if let Some(click) = approve_url {
                    payload.insert(
                        "defaultAction".into(),
                        serde_json::json!({
                            "name": "Review & Approve",
                            "url": click,
                        }),
                    );
                }
                Ok(PushHttpRequest {
                    url,
                    headers,
                    body: serde_json::to_vec(&Value::Object(payload))?,
                    timeout: self.config.timeout,
                })
            }
            PushProviderKind::WebhookHmacSha256 => {
                let url = self.config.endpoint_url.trim().to_string();
                if url.is_empty() {
                    return Err(CoreError::coded(
                        "INVALID_PUSH_CONFIG",
                        "Webhook URL must be non-empty.",
                    ));
                }
                let secret = self
                    .config
                    .token_or_secret
                    .as_deref()
                    .map(|s| s.trim())
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        CoreError::coded(
                            "INVALID_PUSH_CONFIG",
                            "WebhookHmacSha256 requires a non-empty HMAC signing secret.",
                        )
                    })?;
                let mut payload = Map::new();
                payload.insert("event".into(), Value::String("approval.requested".into()));
                payload.insert("card_id".into(), Value::String(card.card_id.clone()));
                payload.insert("tool".into(), Value::String(tool_clean));
                payload.insert("device_id".into(), Value::String(device_clean));
                payload.insert(
                    "session_id".into(),
                    Value::String(sanitize_header_value(&card.binding.session_id)),
                );
                payload.insert(
                    "binding_digest".into(),
                    Value::String(card.binding_digest.clone()),
                );
                payload.insert("summary".into(), Value::String(summary_clean));
                payload.insert(
                    "requires_passkey".into(),
                    Value::Bool(card.requires_passkey),
                );
                payload.insert("created_at_ms".into(), Value::from(card.created_at_ms));
                payload.insert("expires_at_ms".into(), Value::from(card.expires_at_ms));
                if let Some(click) = approve_url {
                    payload.insert("approve_url".into(), Value::String(click));
                }
                let body = serde_json::to_vec(&Value::Object(payload))?;
                let signature = compute_webhook_hmac_sha256(secret, &body);
                let headers = vec![
                    ("Content-Type".to_string(), "application/json".to_string()),
                    (
                        "X-Agent-Iphone-Event".to_string(),
                        "approval.requested".to_string(),
                    ),
                    ("X-Agent-Iphone-Signature".to_string(), signature),
                    ("X-Agent-Iphone-Delivery".to_string(), card.card_id.clone()),
                ];
                Ok(PushHttpRequest {
                    url,
                    headers,
                    body,
                    timeout: self.config.timeout,
                })
            }
        }
    }

    /// Synchronously build and dispatch a push notification for `card`.
    pub fn notify_card(&self, card: &ApprovalCard) -> CoreResult<PushHttpResponse> {
        self.notify_card_with_grant(card, None)
    }

    /// Synchronously build and dispatch a push notification for `card` with an optional
    /// single-use, card-scoped approval grant attached as `#grant=<urlenc>`.
    pub fn notify_card_with_grant(
        &self,
        card: &ApprovalCard,
        card_grant: Option<&str>,
    ) -> CoreResult<PushHttpResponse> {
        let req = self.build_request_with_grant(card, card_grant)?;
        let resp = self.transport.post(&req)?;
        if !(200..300).contains(&resp.status) {
            return Err(CoreError::with_details(
                "PUSH_DELIVERY_REJECTED",
                format!(
                    "Push provider {} returned HTTP {} for card {}",
                    self.config.provider.as_str(),
                    resp.status,
                    card.card_id
                ),
                None,
                serde_json::json!({
                    "provider": self.config.provider.as_str(),
                    "status": resp.status,
                    "card_id": card.card_id,
                }),
            ));
        }
        Ok(resp)
    }

    /// Non-blocking best-effort dispatch for `ApprovalBroker` card creation.
    ///
    /// Runs on a lightweight background OS thread so neither synchronous nor async
    /// `ApprovalBroker` callers ever stall on network I/O.
    pub fn notify_card_best_effort(&self, card: &ApprovalCard) {
        self.notify_card_with_grant_best_effort(card, None);
    }

    /// Non-blocking best-effort dispatch with an optional single-use, card-scoped grant
    /// attached as `#grant=<urlenc>`.
    pub fn notify_card_with_grant_best_effort(
        &self,
        card: &ApprovalCard,
        card_grant: Option<String>,
    ) {
        let notifier = self.clone();
        let card_cloned = card.clone();
        let grant_zeroized = card_grant.map(Zeroizing::new);
        let _ = std::thread::Builder::new()
            .name("agent-iphone-push".to_string())
            .spawn(move || {
                if let Err(err) = notifier.notify_card_with_grant(
                    &card_cloned,
                    grant_zeroized.as_deref().map(String::as_str),
                ) {
                    tracing::warn!(
                        provider = notifier.config.provider.as_str(),
                        card_id = %card_cloned.card_id,
                        error = %err,
                        "Best-effort push approval notification failed"
                    );
                }
            });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::approval::{ApprovalBinding, ApprovalCardStatus};
    use std::sync::Mutex;

    #[derive(Debug, Default)]
    struct MockPushTransport {
        requests: Mutex<Vec<PushHttpRequest>>,
        status: u16,
    }

    impl MockPushTransport {
        fn ok() -> Self {
            Self {
                requests: Mutex::new(Vec::new()),
                status: 200,
            }
        }

        fn recorded(&self) -> Vec<PushHttpRequest> {
            self.requests.lock().unwrap().clone()
        }
    }

    impl PushHttpTransport for MockPushTransport {
        fn post(&self, req: &PushHttpRequest) -> CoreResult<PushHttpResponse> {
            self.requests.lock().unwrap().push(req.clone());
            Ok(PushHttpResponse {
                status: self.status,
                body: r#"{"ok":true}"#.to_string(),
            })
        }
    }

    fn sample_card(summary: &str, requires_passkey: bool) -> ApprovalCard {
        let args = serde_json::json!({"action": "tap", "label": "Confirm Wire"});
        let binding = ApprovalBinding::new("sess-1", "00008140-ABCD", "lease-1", "tap", &args);
        let binding_digest = binding.compute_digest();
        ApprovalCard {
            card_id: "card-1234-abcd".to_string(),
            binding,
            binding_digest,
            summary: summary.to_string(),
            created_at_ms: 1_700_000_000_000,
            expires_at_ms: 1_700_000_060_000,
            status: ApprovalCardStatus::Pending,
            decision: None,
            decided_by: None,
            decided_at_ms: None,
            requires_passkey,
            passkey_verified: false,
            passkey_challenge_id: None,
            creator_pid: None,
            creator_ancestors: Vec::new(),
        }
    }

    fn header_val<'a>(req: &'a PushHttpRequest, name: &str) -> Option<&'a str> {
        req.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    #[test]
    fn ntfy_headers_click_url_and_pii_redaction() {
        let transport = Arc::new(MockPushTransport::ok());
        let cfg = PushApprovalConfig::ntfy("https://ntfy.sh/agent-iphone-ops")
            .with_token("tk_secret_token")
            .with_approve_public_url("https://mac.tailnet.ts.net:8765/");
        let debug_str = format!("{cfg:?}");
        assert!(!debug_str.contains("tk_secret_token"));

        let notifier = PushApprovalNotifier::with_transport(cfg, transport.clone());
        let card = sample_card(
            "Approve tap on Confirm Wire for alice@example.com OTP 482910 password=hunter2 sk-proj-abcdefghijklmnopqrstuvwx",
            true,
        );
        let resp = notifier.notify_card(&card).unwrap();
        assert_eq!(resp.status, 200);

        let reqs = transport.recorded();
        assert_eq!(reqs.len(), 1);
        let req = &reqs[0];
        assert_eq!(req.url, "https://ntfy.sh/agent-iphone-ops");
        assert_eq!(
            header_val(req, "Title"),
            Some("Approval Required: tap [Passkey Required]")
        );
        assert_eq!(header_val(req, "Priority"), Some("high"));
        assert_eq!(header_val(req, "Tags"), Some("iphone,lock"));
        assert_eq!(
            header_val(req, "Click"),
            Some("https://mac.tailnet.ts.net:8765/approve?card_id=card-1234-abcd")
        );
        assert_eq!(
            header_val(req, "Authorization"),
            Some("Bearer tk_secret_token")
        );

        let body_str = String::from_utf8(req.body.clone()).unwrap();
        assert!(!body_str.contains("alice@example.com"));
        assert!(!body_str.contains("482910"));
        assert!(!body_str.contains("hunter2"));
        assert!(!body_str.contains("sk-proj-abcdefghijklmnopqrstuvwx"));
        assert!(body_str.contains("card-1234-abcd"));
    }

    #[test]
    fn bark_json_payload_and_time_sensitive_level() {
        let transport = Arc::new(MockPushTransport::ok());
        let cfg = PushApprovalConfig::bark("https://bark.example.com/", "bark-dev-key-99")
            .with_approve_public_url("https://mac.tailnet.ts.net:8765");
        let notifier = PushApprovalNotifier::with_transport(cfg, transport.clone());
        let card = sample_card("Tap Pay $100 with card 4111-2222-3333-4444", false);
        notifier.notify_card(&card).unwrap();

        let reqs = transport.recorded();
        assert_eq!(reqs.len(), 1);
        assert_eq!(reqs[0].url, "https://bark.example.com/push");
        let json: Value = serde_json::from_slice(&reqs[0].body).unwrap();
        assert_eq!(json["device_key"], "bark-dev-key-99");
        assert_eq!(json["level"], "timeSensitive");
        assert_eq!(
            json["url"],
            "https://mac.tailnet.ts.net:8765/approve?card_id=card-1234-abcd"
        );
        assert!(
            !json["body"]
                .as_str()
                .unwrap()
                .contains("4111-2222-3333-4444")
        );
    }

    #[test]
    fn pushcut_notification_headers_and_default_action() {
        let transport = Arc::new(MockPushTransport::ok());
        let cfg = PushApprovalConfig::pushcut("ApproveAction", "pc_api_secret_123")
            .with_approve_public_url("https://mac.tailnet.ts.net:8765");
        let notifier = PushApprovalNotifier::with_transport(cfg, transport.clone());
        let card = sample_card("Tap Send to +82-10-9876-5432", false);
        notifier.notify_card(&card).unwrap();

        let reqs = transport.recorded();
        assert_eq!(reqs.len(), 1);
        assert_eq!(
            reqs[0].url,
            "https://api.pushcut.io/v1/notifications/ApproveAction"
        );
        assert_eq!(header_val(&reqs[0], "API-Key"), Some("pc_api_secret_123"));
        assert_eq!(
            header_val(&reqs[0], "Authorization"),
            Some("Bearer pc_api_secret_123")
        );
        let json: Value = serde_json::from_slice(&reqs[0].body).unwrap();
        assert_eq!(
            json["defaultAction"]["url"],
            "https://mac.tailnet.ts.net:8765/approve?card_id=card-1234-abcd"
        );
        assert!(!json["text"].as_str().unwrap().contains("9876-5432"));
    }

    #[test]
    fn webhook_hmac_sha256_signature_verifies_and_rejects_tamper() {
        let transport = Arc::new(MockPushTransport::ok());
        let cfg = PushApprovalConfig::webhook_hmac_sha256(
            "https://hooks.internal/approval",
            "super-signing-secret",
        )
        .with_approve_public_url("https://mac.tailnet.ts.net:8765");
        let notifier = PushApprovalNotifier::with_transport(cfg, transport.clone());
        let card = sample_card("Approve transfer token=abc12345", true);
        notifier.notify_card(&card).unwrap();

        let reqs = transport.recorded();
        assert_eq!(reqs.len(), 1);
        let sig = header_val(&reqs[0], "X-Agent-Iphone-Signature").unwrap();
        assert!(sig.starts_with("sha256="));
        assert_eq!(sig.len(), 7 + 64);
        assert!(verify_webhook_hmac_sha256(
            "super-signing-secret",
            &reqs[0].body,
            sig
        ));
        assert!(!verify_webhook_hmac_sha256(
            "wrong-secret",
            &reqs[0].body,
            sig
        ));
        let mut tampered = reqs[0].body.clone();
        tampered[0] ^= 0x01;
        assert!(!verify_webhook_hmac_sha256(
            "super-signing-secret",
            &tampered,
            sig
        ));
        let json: Value = serde_json::from_slice(&reqs[0].body).unwrap();
        assert_eq!(json["event"], "approval.requested");
        assert_eq!(json["requires_passkey"], true);
        assert!(!json["summary"].as_str().unwrap().contains("abc12345"));
    }

    #[test]
    fn approve_url_uses_one_time_card_grant_fragment_and_never_leaks_reusable_mirror_token() {
        let cfg = PushApprovalConfig::ntfy("https://ntfy.sh/agent-iphone-ops")
            .with_approve_public_url("https://mac.tailnet.ts.net:8765/")
            .with_approve_mirror_token("reusable-admin-mirror-secret");

        let debug_str = format!("{cfg:?}");
        assert!(
            !debug_str.contains("reusable-admin-mirror-secret"),
            "approve_mirror_token must be redacted in Debug: {debug_str}"
        );

        // Even when a legacy reusable mirror token is configured, outbound push URLs MUST
        // NOT embed it! Only an explicit single-use card grant is attached as `#grant=`.
        let url_no_grant = cfg.build_approve_url("card-1234-abcd", None).unwrap();
        assert_eq!(
            url_no_grant,
            "https://mac.tailnet.ts.net:8765/approve?card_id=card-1234-abcd"
        );
        assert!(!url_no_grant.contains("reusable-admin-mirror-secret"));

        let url_with_grant = cfg
            .build_approve_url("card-1234-abcd", Some("gr+nt/val=1&2#3"))
            .unwrap();
        assert_eq!(
            url_with_grant,
            "https://mac.tailnet.ts.net:8765/approve?card_id=card-1234-abcd#grant=gr%2Bnt%2Fval%3D1%262%233"
        );
        assert!(!url_with_grant.contains("reusable-admin-mirror-secret"));

        let transport = Arc::new(MockPushTransport::ok());
        let notifier = PushApprovalNotifier::with_transport(
            PushApprovalConfig::ntfy("https://ntfy.sh/agent-iphone-ops")
                .with_approve_public_url("https://mac.tailnet.ts.net:8765")
                .with_approve_mirror_token("reusable-admin-mirror-secret"),
            transport.clone(),
        );
        let card = sample_card("Confirm action", true);
        notifier
            .notify_card_with_grant(&card, Some("one_time_grant_abc"))
            .unwrap();
        let reqs = transport.recorded();
        let click = header_val(&reqs[0], "Click").unwrap();
        assert_eq!(
            click,
            "https://mac.tailnet.ts.net:8765/approve?card_id=card-1234-abcd#grant=one_time_grant_abc"
        );
        assert!(!click.contains("reusable-admin-mirror-secret"));
    }

    #[tokio::test]
    async fn from_env_with_secrets_resolves_push_token_device_key_and_mirror_token_handles() {
        use crate::secrets::{CompositeSecretProvider, InMemorySecretProvider};
        use std::collections::HashMap;

        let mem = Arc::new(InMemorySecretProvider::new());
        mem.insert("ntfy_tok", b"resolved-push-token".to_vec());
        mem.insert("bark_dev", b"resolved-bark-key".to_vec());
        mem.insert("mirror_tok", b"resolved+mirror/tok".to_vec());
        let composite = CompositeSecretProvider::default_production().with_memory(mem);

        let env_map: HashMap<&str, &str> = HashMap::from([
            (PUSH_PROVIDER_ENV, "bark"),
            (PUSH_URL_ENV, "https://bark.example.com"),
            (PUSH_TOKEN_ENV, "memory://ntfy_tok"),
            (PUSH_DEVICE_KEY_ENV, "memory://bark_dev"),
            (APPROVE_PUBLIC_URL_ENV, "https://mac.tailnet.ts.net:8765/"),
            (APPROVE_MIRROR_TOKEN_ENV, "memory://mirror_tok"),
        ]);

        let cfg = PushApprovalConfig::from_lookup_with_secrets(
            |k| env_map.get(k).map(|v| (*v).to_string()),
            &composite,
        )
        .await
        .unwrap()
        .expect("config should be present");

        assert_eq!(
            cfg.token_or_secret.as_deref().map(String::as_str),
            Some("resolved-push-token")
        );
        assert_eq!(
            cfg.bark_device_key.as_deref().map(String::as_str),
            Some("resolved-bark-key")
        );
        assert_eq!(
            cfg.build_approve_url("card-99", Some("grant_xyz"))
                .as_deref(),
            Some("https://mac.tailnet.ts.net:8765/approve?card_id=card-99#grant=grant_xyz")
        );

        // Malformed known SecretHandle URI schemes MUST fail closed with INVALID_SECRET_HANDLE
        // rather than silently passing through as literal bearer tokens.
        for bad_uri in ["op://", "keychain://   ", "env://", "bw://", "vault://"] {
            let bad_map: HashMap<&str, &str> = HashMap::from([
                (PUSH_PROVIDER_ENV, "ntfy"),
                (PUSH_URL_ENV, "https://ntfy.sh/test"),
                (PUSH_TOKEN_ENV, bad_uri),
            ]);
            let err = PushApprovalConfig::from_lookup_with_secrets(
                |k| bad_map.get(k).map(|v| (*v).to_string()),
                &composite,
            )
            .await
            .expect_err(&format!(
                "malformed secret handle {bad_uri:?} must fail closed"
            ));
            assert_eq!(err.code(), "INVALID_SECRET_HANDLE");
        }

        // Compile-time + runtime check that `&CompositeSecretProvider` passes cleanly to
        // `PushApprovalNotifier::from_env_with_secrets(&composite)`.
        let _ = PushApprovalNotifier::from_env_with_secrets(&composite).await;
    }
}

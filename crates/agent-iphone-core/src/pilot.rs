//! Goal-Driven Autonomous VLM Sub-Agent Pilot Loop (`Section 2 #5`).
//!
//! Runs a bounded Observe -> Reason (multimodal VLM) -> Act loop strictly through
//! [`PhoneClient::observe`] and [`PhoneClient::act`] (never bypassing to `PhoneBackend`),
//! so 100% of safety controls apply automatically:
//! - OTP screenshot redaction & DRM wireframe synthesis
//! - `ScreenHistory` recording and loop/oscillation detection + prompt injection
//! - E-STOP, hardware kill-switch, `--allow-control`, and `ApprovalBroker`
//! - Zero-touch secret handle resolution (`SecretProvider` -> `ZeroizingSecret`)
//! - Commit-Guard blocking duplicate taps on commit-like buttons (`pay`, `buy`, `send`,
//!   `submit`, `transfer`, `delete`, `결제`, `송금`, `전송`, `삭제`) with
//!   `PILOT_DUPLICATE_COMMIT_BLOCKED`.

use std::collections::HashSet;
use std::fmt;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, ToSocketAddrs};
use std::time::{Duration, Instant};

use agent_iphone_vision::{CoordinateSpace, from_hid_point, to_oriented_hid_point};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{CoreError, CoreResult};
use crate::policy::{normalize_action_name, redact_for_logging};
use crate::secrets::{CompositeSecretProvider, SecretHandle, SecretProvider, ZeroizingSecret};
use crate::service::{ObserveOptions, PhoneAction, PhoneClient, PhoneObservation};

/// Default maximum steps executed by [`VlmPilot::run`].
pub const DEFAULT_PILOT_MAX_STEPS: usize = 20;
/// Hard upper bound on pilot steps.
pub const MAX_PILOT_STEPS: usize = 100;
/// Default maximum wall-clock duration for a pilot run (180 seconds).
pub const DEFAULT_PILOT_MAX_DURATION_SECS: u64 = 180;
/// Default per-request HTTP timeout for VLM API calls (45 seconds).
pub const DEFAULT_PILOT_HTTP_TIMEOUT_SECS: u64 = 45;

/// Operator environment variable pinning the default/allowed VLM pilot base URL.
pub const PILOT_BASE_URL_ENV: &str = "AGENT_IPHONE_PILOT_BASE_URL";
/// Operator environment variable pinning the default/allowed VLM pilot secret handle URI.
pub const PILOT_API_KEY_HANDLE_ENV: &str = "AGENT_IPHONE_PILOT_API_KEY_HANDLE";
/// Comma-separated operator allowlist of extra VLM pilot origins (`https://host[:port]` or `http://127.0.0.1:port`).
pub const PILOT_ALLOWED_ORIGINS_ENV: &str = "AGENT_IPHONE_PILOT_ALLOWED_ORIGINS";
/// Comma-separated operator allowlist of permitted VLM pilot secret handle URIs.
pub const PILOT_ALLOWED_SECRET_HANDLES_ENV: &str = "AGENT_IPHONE_PILOT_ALLOWED_SECRET_HANDLES";

/// Official HTTPS origins for built-in VLM providers.
const OFFICIAL_OPENAI_ORIGIN: &str = "https://api.openai.com";
const OFFICIAL_ANTHROPIC_ORIGIN: &str = "https://api.anthropic.com";

/// Maximum VLM response body size (2 MiB).
const MAX_VLM_RESPONSE_BYTES: u64 = 2 * 1024 * 1024;

/// Commit-like button/target keywords guarded against duplicate autonomous execution.
pub const PILOT_COMMIT_KEYWORDS: &[&str] = &[
    "pay", "buy", "send", "submit", "transfer", "delete", "결제", "송금", "전송", "삭제",
];

/// Supported multimodal VLM HTTP wire protocols.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PilotProvider {
    /// OpenAI-compatible `/chat/completions` (`image_url` data URI) — works with OpenAI,
    /// Ollama, vLLM, llama.cpp, Gemini OpenAI compatibility endpoint, and compatible gateways.
    OpenAiCompatible,
    /// Anthropic Messages API `/v1/messages` (`type: "image"`, `source.type: "base64"`).
    AnthropicMessages,
}

impl PilotProvider {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "openai" | "openai_compatible" | "openai-compatible" | "ollama" | "vllm"
            | "llamacpp" | "gemini" => Some(Self::OpenAiCompatible),
            "anthropic" | "anthropic_messages" | "anthropic-messages" | "claude" => {
                Some(Self::AnthropicMessages)
            }
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OpenAiCompatible => "openai_compatible",
            Self::AnthropicMessages => "anthropic_messages",
        }
    }
}

/// Configuration for [`VlmPilot::run`].
#[derive(Clone, Serialize, Deserialize)]
pub struct PilotConfig {
    pub goal: String,
    pub provider: PilotProvider,
    pub base_url: String,
    pub model: String,
    /// Opaque [`SecretHandle`] URI (e.g. `"env://OPENAI_API_KEY"`, `"keychain://..."`, `"op://..."`).
    /// Resolved at runtime into a [`ZeroizingSecret`] and NEVER logged or persisted in reports.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key_handle: Option<String>,
    pub max_steps: usize,
    pub max_duration: Duration,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_key: Option<String>,
    #[serde(default)]
    pub confirm_risky: bool,
    #[serde(default = "default_request_timeout")]
    pub request_timeout: Duration,
    #[serde(default = "default_step_delay")]
    pub step_delay: Duration,
    /// Set to `true` ONLY for trusted local operator CLI invocations (`agent-iphone pilot`),
    /// never for untrusted MCP tool callers (`phone_batch` / `phone_control`).
    #[serde(skip)]
    pub trusted_operator_config: bool,
    /// Propagate `--require-passkey` monotonically into pilot-issued approval cards.
    #[serde(default)]
    pub require_passkey: bool,
}

fn default_request_timeout() -> Duration {
    Duration::from_secs(DEFAULT_PILOT_HTTP_TIMEOUT_SECS)
}

fn default_step_delay() -> Duration {
    Duration::from_millis(250)
}

impl fmt::Debug for PilotConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PilotConfig")
            .field("goal", &self.goal)
            .field("provider", &self.provider)
            .field("base_url", &self.base_url)
            .field("model", &self.model)
            .field("api_key_handle", &self.api_key_handle)
            .field("max_steps", &self.max_steps)
            .field("max_duration", &self.max_duration)
            .field("session_key", &self.session_key)
            .field("confirm_risky", &self.confirm_risky)
            .finish()
    }
}

impl PilotConfig {
    pub fn new(
        goal: impl Into<String>,
        provider: PilotProvider,
        base_url: impl Into<String>,
        model: impl Into<String>,
    ) -> Self {
        Self {
            goal: goal.into(),
            provider,
            base_url: base_url.into(),
            model: model.into(),
            api_key_handle: None,
            max_steps: DEFAULT_PILOT_MAX_STEPS,
            max_duration: Duration::from_secs(DEFAULT_PILOT_MAX_DURATION_SECS),
            session_key: None,
            confirm_risky: false,
            request_timeout: default_request_timeout(),
            step_delay: default_step_delay(),
            trusted_operator_config: false,
            require_passkey: false,
        }
    }

    /// Mark this configuration as supplied directly by the local operator (CLI), relaxing
    /// untrusted-caller origin/secret-handle pinning while still blocking internal seal
    /// handles and cloud-metadata SSRF endpoints.
    pub fn with_trusted_operator_config(mut self, trusted: bool) -> Self {
        self.trusted_operator_config = trusted;
        self
    }

    /// Force any approval cards triggered by this pilot run to require a hardware passkey.
    pub fn with_require_passkey(mut self, require_passkey: bool) -> Self {
        self.require_passkey = require_passkey;
        self
    }

    pub fn with_api_key_handle(mut self, handle_uri: impl Into<String>) -> Self {
        let trimmed = handle_uri.into().trim().to_string();
        if !trimmed.is_empty() {
            self.api_key_handle = Some(trimmed);
        }
        self
    }

    pub fn with_max_steps(mut self, max_steps: usize) -> Self {
        self.max_steps = max_steps.clamp(1, MAX_PILOT_STEPS);
        self
    }

    pub fn with_max_duration(mut self, max_duration: Duration) -> Self {
        self.max_duration = max_duration.max(Duration::from_secs(1));
        self
    }

    pub fn with_session_key(mut self, session_key: impl Into<String>) -> Self {
        let trimmed = session_key.into().trim().to_string();
        if !trimmed.is_empty() {
            self.session_key = Some(trimmed);
        }
        self
    }

    pub fn with_confirm_risky(mut self, confirm_risky: bool) -> Self {
        self.confirm_risky = confirm_risky;
        self
    }

    pub fn with_step_delay(mut self, delay: Duration) -> Self {
        self.step_delay = delay;
        self
    }

    pub fn with_request_timeout(mut self, timeout: Duration) -> Self {
        self.request_timeout = timeout.max(Duration::from_secs(1));
        self
    }
}

/// Compact UI element summary supplied alongside the SoM-annotated screenshot to the VLM.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PilotElementSummary {
    pub element_ref: String,
    pub role: String,
    pub label: String,
    pub center_x: f64,
    pub center_y: f64,
}

/// Per-step multimodal context passed to [`PilotModelClient::decide`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PilotModelInput {
    pub goal: String,
    pub step_index: usize,
    pub max_steps: usize,
    pub observation_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub foreground_bundle: Option<String>,
    pub screen_width: u32,
    pub screen_height: u32,
    pub elements: Vec<PilotElementSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_base64: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_mime_type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loop_warning: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub prior_steps: Vec<String>,
}

/// Status returned by the VLM on each reasoning turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PilotDecisionStatus {
    Continue,
    Done,
    NeedHuman,
    Blocked,
}

/// Structured JSON decision emitted by the multimodal VLM.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PilotDecision {
    #[serde(default)]
    pub thought: String,
    pub status: PilotDecisionStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub action: Option<PhoneAction>,
}

/// Record of one executed step in a [`PilotRunReport`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PilotStepRecord {
    pub step_index: usize,
    pub observation_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub foreground_bundle: Option<String>,
    pub thought: String,
    pub status: PilotDecisionStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub action_summary: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loop_warning: Option<String>,
}

/// Terminal outcome of [`VlmPilot::run`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PilotOutcome {
    Completed {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        result: Option<String>,
    },
    NeedHuman {
        reason: String,
    },
    Blocked {
        reason: String,
    },
    PausedForApproval {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        approval_card_id: Option<String>,
        message: String,
    },
    MaxStepsReached,
    TimedOut,
}

/// Complete audit report returned by [`VlmPilot::run`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PilotRunReport {
    pub goal: String,
    pub provider: PilotProvider,
    pub model: String,
    pub outcome: PilotOutcome,
    pub steps_executed: usize,
    pub duration_ms: u64,
    pub steps: Vec<PilotStepRecord>,
}

/// Async VLM client abstraction (production [`UreqPilotModelClient`] + mockable in unit tests).
#[async_trait]
pub trait PilotModelClient: Send + Sync {
    async fn decide(
        &self,
        config: &PilotConfig,
        input: &PilotModelInput,
        api_key: Option<&ZeroizingSecret>,
    ) -> CoreResult<PilotDecision>;
}

const PILOT_SYSTEM_PROMPT: &str = "\
You are a mobile UI automation pilot driving a real device through Set-of-Mark (@e1..@eN) screenshots.
Respond ONLY with a single JSON object matching:
{
  \"thought\": \"brief reasoning\",
  \"status\": \"continue\" | \"done\" | \"need_human\" | \"blocked\",
  \"result\": \"optional final answer or reason\",
  \"action\": { \"action\": \"tap|type_text|swipe|scroll|press_key|home|launch_app|...\", \"ref\": \"@e1\", ... }
}
Rules:
- Use \"status\": \"done\" once the goal is visibly satisfied.
- Use \"status\": \"need_human\" for authentication, Face ID, passcodes, CAPTCHAs, or payments.
- Never repeat a commit/payment/delete tap that was already executed.
- When \"status\" is \"continue\", always provide a valid \"action\" object referencing @eN or coordinates.";

/// Build the user prompt text describing the goal, UI elements, loop warnings, and step history.
pub fn format_pilot_user_prompt(input: &PilotModelInput) -> String {
    let mut prompt = format!(
        "Goal: {}\nStep: {}/{}\nObservation: {} ({}x{})\n",
        input.goal,
        input.step_index,
        input.max_steps,
        input.observation_id,
        input.screen_width,
        input.screen_height
    );
    if let Some(ref bundle) = input.foreground_bundle {
        prompt.push_str(&format!("Foreground app: {bundle}\n"));
    }
    if let Some(ref warning) = input.loop_warning {
        prompt.push_str(&format!(
            "\nLOOP BREAKER WARNING: {warning}\nDo NOT repeat the previous action; try a different element, scroll, go back, or return \"blocked\"/\"need_human\".\n"
        ));
    }
    if !input.prior_steps.is_empty() {
        prompt.push_str("\nPrior steps:\n");
        let start = input.prior_steps.len().saturating_sub(8);
        for line in &input.prior_steps[start..] {
            prompt.push_str("- ");
            prompt.push_str(line);
            prompt.push('\n');
        }
    }
    if !input.elements.is_empty() {
        prompt.push_str("\nVisible SoM elements:\n");
        for el in input.elements.iter().take(60) {
            prompt.push_str(&format!(
                "  {} [{}] {:?} ({:.0}, {:.0})\n",
                el.element_ref, el.role, el.label, el.center_x, el.center_y
            ));
        }
    }
    prompt.push_str("\nReturn ONLY the JSON decision object.");
    prompt
}

/// Parse a VLM text response (raw JSON or fenced ```json block) into a [`PilotDecision`].
pub fn parse_pilot_decision_json(raw: &str) -> CoreResult<PilotDecision> {
    let trimmed = raw.trim();
    if let Ok(parsed) = serde_json::from_str::<PilotDecision>(trimmed) {
        return Ok(parsed);
    }
    // Strip markdown code fence if present.
    let stripped = if let Some(after_open) = trimmed.strip_prefix("```") {
        let after_lang = match after_open.find('\n') {
            Some(nl) => &after_open[nl + 1..],
            None => after_open,
        };
        after_lang
            .rsplit_once("```")
            .map(|(body, _)| body.trim())
            .unwrap_or(after_lang.trim())
    } else {
        trimmed
    };
    if let Ok(parsed) = serde_json::from_str::<PilotDecision>(stripped) {
        return Ok(parsed);
    }
    if let (Some(start), Some(end)) = (stripped.find('{'), stripped.rfind('}'))
        && end >= start
    {
        return serde_json::from_str::<PilotDecision>(&stripped[start..=end]).map_err(|e| {
            CoreError::coded(
                "PILOT_INVALID_MODEL_OUTPUT",
                format!("Failed to parse VLM JSON decision object: {e}"),
            )
        });
    }
    Err(CoreError::coded(
        "PILOT_INVALID_MODEL_OUTPUT",
        "VLM response did not contain a valid JSON decision object.",
    ))
}

/// Build an OpenAI-compatible `/chat/completions` endpoint URL + JSON body.
pub fn build_openai_chat_request(config: &PilotConfig, input: &PilotModelInput) -> (String, Value) {
    let base = config.base_url.trim().trim_end_matches('/');
    let url = if base.ends_with("/chat/completions") {
        base.to_string()
    } else {
        format!("{base}/chat/completions")
    };
    let mut user_content = vec![serde_json::json!({
        "type": "text",
        "text": format_pilot_user_prompt(input),
    })];
    if let Some(ref b64) = input.image_base64
        && !b64.is_empty()
    {
        let mime = input.image_mime_type.as_deref().unwrap_or("image/jpeg");
        user_content.push(serde_json::json!({
            "type": "image_url",
            "image_url": {
                "url": format!("data:{mime};base64,{b64}"),
            }
        }));
    }
    let body = serde_json::json!({
        "model": config.model,
        "temperature": 0.0,
        "response_format": { "type": "json_object" },
        "messages": [
            { "role": "system", "content": PILOT_SYSTEM_PROMPT },
            { "role": "user", "content": user_content }
        ]
    });
    (url, body)
}

/// Build an Anthropic `/v1/messages` endpoint URL + JSON body.
pub fn build_anthropic_messages_request(
    config: &PilotConfig,
    input: &PilotModelInput,
) -> (String, Value) {
    let base = config.base_url.trim().trim_end_matches('/');
    let url = if base.ends_with("/v1/messages") {
        base.to_string()
    } else if base.ends_with("/v1") {
        format!("{base}/messages")
    } else {
        format!("{base}/v1/messages")
    };
    let mut user_blocks = Vec::new();
    if let Some(ref b64) = input.image_base64
        && !b64.is_empty()
    {
        let mime = input.image_mime_type.as_deref().unwrap_or("image/jpeg");
        user_blocks.push(serde_json::json!({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": mime,
                "data": b64,
            }
        }));
    }
    user_blocks.push(serde_json::json!({
        "type": "text",
        "text": format_pilot_user_prompt(input),
    }));
    let body = serde_json::json!({
        "model": config.model,
        "max_tokens": 1024,
        "temperature": 0.0,
        "system": PILOT_SYSTEM_PROMPT,
        "messages": [
            { "role": "user", "content": user_blocks }
        ]
    });
    (url, body)
}

/// Extract assistant text content from an OpenAI-compatible `/chat/completions` JSON response.
pub fn extract_openai_content(resp: &Value) -> CoreResult<String> {
    let content = resp
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"));
    match content {
        Some(Value::String(s)) => Ok(s.clone()),
        Some(Value::Array(parts)) => {
            let mut out = String::new();
            for p in parts {
                if let Some(t) = p.get("text").and_then(Value::as_str) {
                    out.push_str(t);
                }
            }
            if out.is_empty() {
                Err(CoreError::coded(
                    "PILOT_EMPTY_RESPONSE",
                    "OpenAI-compatible VLM returned empty message content.",
                ))
            } else {
                Ok(out)
            }
        }
        _ => Err(CoreError::coded(
            "PILOT_EMPTY_RESPONSE",
            "OpenAI-compatible VLM response missing choices[0].message.content.",
        )),
    }
}

/// Extract assistant text content from an Anthropic `/v1/messages` JSON response.
pub fn extract_anthropic_content(resp: &Value) -> CoreResult<String> {
    let blocks = resp
        .get("content")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            CoreError::coded(
                "PILOT_EMPTY_RESPONSE",
                "Anthropic Messages response missing content array.",
            )
        })?;
    let mut out = String::new();
    for block in blocks {
        if block.get("type").and_then(Value::as_str) == Some("text")
            && let Some(t) = block.get("text").and_then(Value::as_str)
        {
            out.push_str(t);
        }
    }
    if out.is_empty() {
        return Err(CoreError::coded(
            "PILOT_EMPTY_RESPONSE",
            "Anthropic Messages response contained no text blocks.",
        ));
    }
    Ok(out)
}

/// Production [`PilotModelClient`] backed by `ureq` (`rustls`) inside `spawn_blocking`.
#[derive(Debug, Default, Clone, Copy)]
pub struct UreqPilotModelClient;

/// Parsed HTTP(S) origin components for pilot endpoint validation.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ParsedOrigin {
    scheme: String,
    host: String,
    port: u16,
    canonical: String,
}

fn parse_http_origin(raw_url: &str) -> CoreResult<ParsedOrigin> {
    let trimmed = raw_url.trim();
    let (scheme, rest) = if let Some(r) = trimmed.strip_prefix("https://") {
        ("https".to_string(), r)
    } else if let Some(r) = trimmed.strip_prefix("http://") {
        ("http".to_string(), r)
    } else {
        return Err(CoreError::coded(
            "PILOT_ENDPOINT_NOT_ALLOWLISTED",
            format!("Pilot base_url must use http:// or https:// scheme (got {trimmed:?})."),
        ));
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("").trim();
    if authority.is_empty() || authority.contains('@') {
        return Err(CoreError::coded(
            "PILOT_ENDPOINT_NOT_ALLOWLISTED",
            "Pilot base_url must have a valid host without embedded userinfo.",
        ));
    }
    let default_port: u16 = if scheme == "https" { 443 } else { 80 };
    let (host, port) = if let Some(after_bracket) = authority.strip_prefix('[') {
        let Some((ipv6_host, tail)) = after_bracket.split_once(']') else {
            return Err(CoreError::coded(
                "PILOT_ENDPOINT_NOT_ALLOWLISTED",
                "Pilot base_url has malformed IPv6 host.",
            ));
        };
        let port = if let Some(p_str) = tail.strip_prefix(':') {
            p_str.parse::<u16>().map_err(|_| {
                CoreError::coded(
                    "PILOT_ENDPOINT_NOT_ALLOWLISTED",
                    "Invalid port in pilot base_url.",
                )
            })?
        } else if tail.is_empty() {
            default_port
        } else {
            return Err(CoreError::coded(
                "PILOT_ENDPOINT_NOT_ALLOWLISTED",
                "Malformed authority in pilot base_url.",
            ));
        };
        (ipv6_host.to_ascii_lowercase(), port)
    } else if let Some((h, p_str)) = authority.rsplit_once(':') {
        let port = p_str.parse::<u16>().map_err(|_| {
            CoreError::coded(
                "PILOT_ENDPOINT_NOT_ALLOWLISTED",
                "Invalid port in pilot base_url.",
            )
        })?;
        (h.to_ascii_lowercase(), port)
    } else {
        (authority.to_ascii_lowercase(), default_port)
    };
    if host.is_empty() {
        return Err(CoreError::coded(
            "PILOT_ENDPOINT_NOT_ALLOWLISTED",
            "Pilot base_url host must be non-empty.",
        ));
    }
    let host_fmt = if host.contains(':') {
        format!("[{host}]")
    } else {
        host.clone()
    };
    let canonical = if port == default_port {
        format!("{scheme}://{host_fmt}")
    } else {
        format!("{scheme}://{host_fmt}:{port}")
    };
    Ok(ParsedOrigin {
        scheme,
        host,
        port,
        canonical,
    })
}

fn is_loopback_host(host: &str) -> bool {
    if host.eq_ignore_ascii_case("localhost") || host == "::1" {
        return true;
    }
    if let Ok(ip) = host.parse::<std::net::IpAddr>() {
        return ip.is_loopback();
    }
    false
}

fn unwrap_embedded_ipv4(v6: Ipv6Addr) -> Option<Ipv4Addr> {
    if let Some(mapped) = v6.to_ipv4_mapped() {
        return Some(mapped);
    }
    let segs = v6.segments();
    let octets = v6.octets();
    // RFC 6052 NAT64 well-known prefix 64:ff9b::/96 embeds an IPv4 target in the last 32 bits.
    if segs[0] == 0x0064
        && segs[1] == 0xff9b
        && segs[2] == 0
        && segs[3] == 0
        && segs[4] == 0
        && segs[5] == 0
    {
        return Some(Ipv4Addr::new(
            octets[12], octets[13], octets[14], octets[15],
        ));
    }
    // Deprecated IPv4-compatible IPv6 ::a.b.c.d (excluding :: and ::1).
    if segs[0] == 0
        && segs[1] == 0
        && segs[2] == 0
        && segs[3] == 0
        && segs[4] == 0
        && segs[5] == 0
        && (segs[6] != 0 || segs[7] > 1)
    {
        return Some(Ipv4Addr::new(
            octets[12], octets[13], octets[14], octets[15],
        ));
    }
    None
}

fn is_always_forbidden_pilot_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => {
            v4.is_unspecified() || v4.is_link_local() || v4.is_multicast() || v4.is_broadcast()
        }
        IpAddr::V6(v6) => {
            if let Some(embedded) = unwrap_embedded_ipv4(v6) {
                return is_always_forbidden_pilot_ip(IpAddr::V4(embedded));
            }
            let segs = v6.segments();
            // AWS EC2 IPv6 Instance Metadata Service (IMDS): fd00:ec2::254
            let aws_ipv6_imds = Ipv6Addr::new(0xfd00, 0x0ec2, 0, 0, 0, 0, 0, 0x0254);
            if v6 == aws_ipv6_imds {
                return true;
            }
            let seg0 = segs[0];
            let is_link_local = (seg0 & 0xFFC0) == 0xFE80;
            v6.is_unspecified() || is_link_local || v6.is_multicast()
        }
    }
}

fn is_private_or_cgnat_ip(ip: std::net::IpAddr) -> bool {
    match ip {
        std::net::IpAddr::V4(v4) => {
            let [a, b, _, _] = v4.octets();
            v4.is_private() || (a == 100 && (64..=127).contains(&b))
        }
        std::net::IpAddr::V6(v6) => {
            if let Some(embedded) = unwrap_embedded_ipv4(v6) {
                return embedded.is_loopback()
                    || is_private_or_cgnat_ip(std::net::IpAddr::V4(embedded));
            }
            let seg0 = v6.segments()[0];
            (seg0 & 0xFE00) == 0xFC00 // fc00::/7 ULA
        }
    }
}

fn is_forbidden_internal_secret_handle(raw_uri: &str) -> bool {
    let lower = raw_uri.trim().to_ascii_lowercase();
    lower.contains("agent-iphone.approval-seal")
        || lower.contains("approval-seal")
        || lower.contains("approvals.hmac")
        || lower.contains("agent-iphone.approval")
}

fn operator_allowed_pilot_origins() -> Vec<String> {
    let mut origins = Vec::new();
    if let Ok(raw) = std::env::var(PILOT_BASE_URL_ENV)
        && let Ok(parsed) = parse_http_origin(&raw)
    {
        origins.push(parsed.canonical);
    }
    if let Ok(list) = std::env::var(PILOT_ALLOWED_ORIGINS_ENV) {
        for item in list.split(',') {
            let trimmed = item.trim();
            if !trimmed.is_empty()
                && let Ok(parsed) = parse_http_origin(trimmed)
            {
                origins.push(parsed.canonical);
            }
        }
    }
    origins
}

/// Return the operator-configured allowlist of VLM pilot secret handle URIs from
/// `AGENT_IPHONE_PILOT_API_KEY_HANDLE` and `AGENT_IPHONE_PILOT_ALLOWED_SECRET_HANDLES`.
pub fn operator_allowed_pilot_secret_handles() -> Vec<String> {
    let mut handles = Vec::new();
    if let Ok(raw) = std::env::var(PILOT_API_KEY_HANDLE_ENV) {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            handles.push(trimmed.to_string());
        }
    }
    if let Ok(list) = std::env::var(PILOT_ALLOWED_SECRET_HANDLES_ENV) {
        for item in list.split(',') {
            let trimmed = item.trim();
            if !trimmed.is_empty() {
                handles.push(trimmed.to_string());
            }
        }
    }
    handles
}

/// Enforce operator endpoint & secret-handle binding policy BEFORE resolving any secret or
/// capturing/transmitting any screen observation (`B1` defense-in-depth).
pub fn validate_pilot_config_policy(config: &PilotConfig) -> CoreResult<()> {
    let origin = parse_http_origin(&config.base_url)?;
    let handle_opt = config
        .api_key_handle
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());

    // 1. Internal approval-seal keys are unconditionally forbidden as pilot credentials.
    if let Some(uri) = handle_opt
        && is_forbidden_internal_secret_handle(uri)
    {
        return Err(CoreError::coded(
            "PILOT_SECRET_NOT_ALLOWLISTED",
            "Internal agent-iphone approval seal secrets cannot be used as VLM pilot credentials.",
        ));
    }

    // 2. Always block cloud-metadata / link-local / unspecified / multicast literal IP targets.
    if let Ok(ip) = origin.host.parse::<std::net::IpAddr>()
        && is_always_forbidden_pilot_ip(ip)
    {
        return Err(CoreError::coded(
            "PILOT_ENDPOINT_NOT_ALLOWLISTED",
            format!(
                "Pilot endpoint IP {} is forbidden by SSRF policy (link-local/metadata/unspecified/multicast).",
                origin.host
            ),
        ));
    }

    let op_origins = operator_allowed_pilot_origins();
    let is_operator_origin = op_origins.iter().any(|o| o == &origin.canonical);
    let is_official_origin = match config.provider {
        PilotProvider::OpenAiCompatible => origin.canonical == OFFICIAL_OPENAI_ORIGIN,
        PilotProvider::AnthropicMessages => origin.canonical == OFFICIAL_ANTHROPIC_ORIGIN,
    };
    let is_loopback = is_loopback_host(&origin.host);

    if !config.trusted_operator_config {
        // 3. Untrusted callers (MCP) may NEVER bind arbitrary secret handles.
        if let Some(uri) = handle_opt {
            let allowed_handles = operator_allowed_pilot_secret_handles();
            if !allowed_handles.iter().any(|h| h == uri) {
                return Err(CoreError::with_details(
                    "PILOT_SECRET_NOT_ALLOWLISTED",
                    format!(
                        "MCP pilot_api_key_handle {uri:?} is not allowlisted by operator configuration."
                    ),
                    Some(format!(
                        "Configure {PILOT_API_KEY_HANDLE_ENV} or {PILOT_ALLOWED_SECRET_HANDLES_ENV} in the MCP server environment."
                    )),
                    serde_json::json!({
                        "env": PILOT_API_KEY_HANDLE_ENV,
                        "allowlist_env": PILOT_ALLOWED_SECRET_HANDLES_ENV,
                    }),
                ));
            }
        }

        // 4. Untrusted callers (MCP) may ONLY target:
        //    - Official provider HTTPS origins (`https://api.openai.com`, `https://api.anthropic.com`)
        //    - Operator-configured origins (`AGENT_IPHONE_PILOT_BASE_URL` / `AGENT_IPHONE_PILOT_ALLOWED_ORIGINS`)
        //    - Local loopback (`localhost` / `127.0.0.1` / `[::1]`) ONLY when no secret handle is attached
        let endpoint_allowed =
            is_official_origin || is_operator_origin || (is_loopback && handle_opt.is_none());
        if !endpoint_allowed {
            return Err(CoreError::with_details(
                "PILOT_ENDPOINT_NOT_ALLOWLISTED",
                format!(
                    "Pilot endpoint origin {:?} is not allowed for untrusted callers (official HTTPS provider or operator-configured origin required; loopback requires no secret handle).",
                    origin.canonical
                ),
                Some(format!(
                    "Set {PILOT_BASE_URL_ENV} or {PILOT_ALLOWED_ORIGINS_ENV} in the host operator environment to allow this VLM endpoint."
                )),
                serde_json::json!({
                    "origin": origin.canonical,
                    "provider": config.provider.as_str(),
                    "has_secret_handle": handle_opt.is_some(),
                }),
            ));
        }

        // 5. Reject non-loopback private/CGNAT literal IPs unless explicitly operator-allowlisted.
        if !is_operator_origin
            && !is_loopback
            && let Ok(ip) = origin.host.parse::<std::net::IpAddr>()
            && is_private_or_cgnat_ip(ip)
        {
            return Err(CoreError::coded(
                "PILOT_ENDPOINT_NOT_ALLOWLISTED",
                format!(
                    "Pilot endpoint private IP {} requires explicit operator allowlist ({PILOT_ALLOWED_ORIGINS_ENV}).",
                    origin.host
                ),
            ));
        }
    }

    Ok(())
}

fn validate_resolved_pilot_dns(config: &PilotConfig) -> CoreResult<Vec<SocketAddr>> {
    let origin = parse_http_origin(&config.base_url)?;
    let is_loopback = is_loopback_host(&origin.host);
    let op_origins = operator_allowed_pilot_origins();
    let is_operator_origin = op_origins.iter().any(|o| o == &origin.canonical);
    let addrs: Vec<SocketAddr> = (origin.host.as_str(), origin.port)
        .to_socket_addrs()
        .map_err(|e| {
            CoreError::coded(
                "PILOT_HTTP_ERROR",
                format!(
                    "DNS resolution failed for pilot host {:?}: {e}",
                    origin.host
                ),
            )
        })?
        .collect();
    if addrs.is_empty() {
        return Err(CoreError::coded(
            "PILOT_HTTP_ERROR",
            format!(
                "DNS resolution returned no addresses for pilot host {:?}",
                origin.host
            ),
        ));
    }
    for sock in &addrs {
        let ip = sock.ip();
        if is_always_forbidden_pilot_ip(ip) {
            return Err(CoreError::coded(
                "PILOT_ENDPOINT_NOT_ALLOWLISTED",
                format!(
                    "Pilot host {:?} resolved to forbidden SSRF IP {ip}.",
                    origin.host
                ),
            ));
        }
        if !is_loopback
            && !is_operator_origin
            && !config.trusted_operator_config
            && (ip.is_loopback() || is_private_or_cgnat_ip(ip))
        {
            return Err(CoreError::coded(
                "PILOT_ENDPOINT_NOT_ALLOWLISTED",
                format!(
                    "Pilot host {:?} resolved to private/loopback IP {ip} without operator allowlist.",
                    origin.host
                ),
            ));
        }
    }
    Ok(addrs)
}

/// Custom `ureq` resolver that pins outbound connections strictly to the exact `SocketAddr`s
/// validated by [`validate_resolved_pilot_dns`], eliminating DNS-rebinding TOCTOU windows (`B1`).
#[derive(Debug)]
struct SsrfPinnedPilotResolver {
    expected_host: String,
    expected_port: u16,
    pinned_addrs: Vec<SocketAddr>,
}

impl ureq::unversioned::resolver::Resolver for SsrfPinnedPilotResolver {
    fn resolve(
        &self,
        uri: &ureq::http::Uri,
        _config: &ureq::config::Config,
        _timeout: ureq::unversioned::transport::NextTimeout,
    ) -> Result<ureq::unversioned::resolver::ResolvedSocketAddrs, ureq::Error> {
        let uri_host = uri
            .host()
            .unwrap_or_default()
            .trim_start_matches('[')
            .trim_end_matches(']');
        let default_port = match uri.scheme_str() {
            Some("https") => 443,
            _ => 80,
        };
        let uri_port = uri.port_u16().unwrap_or(default_port);
        if !uri_host.eq_ignore_ascii_case(&self.expected_host) || uri_port != self.expected_port {
            return Err(ureq::Error::HostNotFound);
        }
        let mut out = self.empty();
        for addr in &self.pinned_addrs {
            if out.len() >= 16 {
                break;
            }
            out.push(*addr);
        }
        if out.is_empty() {
            return Err(ureq::Error::HostNotFound);
        }
        Ok(out)
    }
}

#[async_trait]
impl PilotModelClient for UreqPilotModelClient {
    async fn decide(
        &self,
        config: &PilotConfig,
        input: &PilotModelInput,
        api_key: Option<&ZeroizingSecret>,
    ) -> CoreResult<PilotDecision> {
        validate_pilot_config_policy(config)?;
        let (url, body_val) = match config.provider {
            PilotProvider::OpenAiCompatible => build_openai_chat_request(config, input),
            PilotProvider::AnthropicMessages => build_anthropic_messages_request(config, input),
        };
        let body_bytes = serde_json::to_vec(&body_val)?;
        let provider = config.provider;
        let timeout = config.request_timeout;
        let cfg_clone = config.clone();
        let key_opt = match api_key {
            Some(sec) => Some(ZeroizingSecret::from_string(
                sec.as_str()?.trim().to_string(),
            )),
            None => None,
        };

        let resp_json: Value = tokio::task::spawn_blocking(move || -> CoreResult<Value> {
            let origin = parse_http_origin(&cfg_clone.base_url)?;
            let pinned_addrs = validate_resolved_pilot_dns(&cfg_clone)?;
            let agent_cfg = ureq::Agent::config_builder()
                .timeout_global(Some(timeout))
                .http_status_as_error(false)
                .max_redirects(0)
                .build();
            let resolver = SsrfPinnedPilotResolver {
                expected_host: origin.host,
                expected_port: origin.port,
                pinned_addrs,
            };
            let agent = ureq::Agent::with_parts(
                agent_cfg,
                ureq::unversioned::transport::DefaultConnector::default(),
                resolver,
            );
            let mut req = agent
                .post(&url)
                .header("Content-Type", "application/json")
                .header("Accept", "application/json");
            match provider {
                PilotProvider::OpenAiCompatible => {
                    if let Some(ref key) = key_opt
                        && !key.is_empty()
                    {
                        req = req.header("Authorization", &format!("Bearer {}", key.as_str()?));
                    }
                }
                PilotProvider::AnthropicMessages => {
                    req = req.header("anthropic-version", "2023-06-01");
                    if let Some(ref key) = key_opt
                        && !key.is_empty()
                    {
                        req = req.header("x-api-key", key.as_str()?);
                    }
                }
            }
            let mut resp = req.send(body_bytes.as_slice()).map_err(|e| {
                CoreError::coded(
                    "PILOT_HTTP_ERROR",
                    format!(
                        "VLM HTTP request to {url} failed: {}",
                        redact_for_logging(&e.to_string())
                    ),
                )
            })?;
            let status = resp.status().as_u16();
            let bytes = resp
                .body_mut()
                .with_config()
                .limit(MAX_VLM_RESPONSE_BYTES)
                .read_to_vec()
                .map_err(|e| {
                    CoreError::coded(
                        "PILOT_HTTP_ERROR",
                        format!("Failed to read VLM HTTP response body: {e}"),
                    )
                })?;
            if !(200..300).contains(&status) {
                let snippet = redact_for_logging(&String::from_utf8_lossy(&bytes));
                let truncated: String = snippet.chars().take(240).collect();
                return Err(CoreError::with_details(
                    "PILOT_HTTP_ERROR",
                    format!("VLM provider returned HTTP {status}: {truncated}"),
                    None,
                    serde_json::json!({ "status": status, "provider": provider.as_str() }),
                ));
            }
            serde_json::from_slice(&bytes).map_err(|e| {
                CoreError::coded(
                    "PILOT_INVALID_MODEL_OUTPUT",
                    format!("VLM returned non-JSON HTTP response: {e}"),
                )
            })
        })
        .await
        .map_err(|e| {
            CoreError::coded(
                "PILOT_RUNTIME_ERROR",
                format!("VLM HTTP worker task failed: {e}"),
            )
        })??;

        let raw_text = match provider {
            PilotProvider::OpenAiCompatible => extract_openai_content(&resp_json)?,
            PilotProvider::AnthropicMessages => extract_anthropic_content(&resp_json)?,
        };
        parse_pilot_decision_json(&raw_text)
    }
}

/// Returns `true` if `label` matches a commit-like keyword (`pay`, `buy`, `send`, `submit`,
/// `transfer`, `delete`, `결제`, `송금`, `전송`, `삭제`), excluding safe cancel/dismiss labels
/// in [`crate::policy::DEFAULT_SAFE_LABELS`].
pub fn is_commit_like_label(label: &str) -> bool {
    let lowered = label.trim().to_lowercase();
    if lowered.is_empty() {
        return false;
    }
    if crate::policy::DEFAULT_SAFE_LABELS
        .iter()
        .any(|safe| lowered == safe.trim().to_lowercase())
    {
        return false;
    }
    PILOT_COMMIT_KEYWORDS.iter().any(|kw| lowered.contains(kw))
}

fn is_policy_risky_label(label: &str) -> bool {
    let lower = label.trim().to_lowercase();
    if lower.is_empty() {
        return false;
    }
    if crate::policy::DEFAULT_SAFE_LABELS
        .iter()
        .any(|safe| lower == safe.trim().to_lowercase())
    {
        return false;
    }
    crate::policy::DEFAULT_RISKY_LABEL_KEYWORDS
        .iter()
        .any(|kw| lower.contains(&kw.to_lowercase()))
}

/// Hit-test a HID coordinate `(hx, hy)` against observed pixel element bounds (`B1` Commit-Guard
/// and `PhoneClient::act` raw-coordinate risk check).
///
/// Prefers any containing commit-like/risky element (so a nested benign sub-label cannot mask a
/// risky button), otherwise returns the smallest-area containing labeled element.
pub(crate) fn hit_test_elements_at_hid_oriented(
    hx: u16,
    hy: u16,
    pixel_width: u32,
    pixel_height: u32,
    orientation: &str,
    elements: &[agent_iphone_vision::UiElement],
) -> Option<String> {
    let px_w = f64::from(pixel_width.max(1));
    let px_h = f64::from(pixel_height.max(1));
    let scale = if pixel_width.min(pixel_height) >= 1000 {
        3.0
    } else {
        2.0
    };
    let (px, py) = agent_iphone_vision::ScreenGeometry::new(
        pixel_width.max(1),
        pixel_height.max(1),
        orientation,
        scale,
    )
    .ok()
    .and_then(|geom| from_hid_point(hx, hy, CoordinateSpace::Pixel, Some(&geom)).ok())
    .unwrap_or_else(|| {
        (
            (f64::from(hx) / 65535.0) * px_w,
            (f64::from(hy) / 65535.0) * px_h,
        )
    });

    let mut best_risky: Option<(f64, String)> = None;
    let mut best_any: Option<(f64, String)> = None;
    for el in elements {
        let lbl = el.label.trim();
        if lbl.is_empty() {
            continue;
        }
        let b = &el.bounds;
        let x0 = f64::from(b.x);
        let y0 = f64::from(b.y);
        let x1 = x0 + f64::from(b.width);
        let y1 = y0 + f64::from(b.height);
        if px >= x0 && px <= x1 && py >= y0 && py <= y1 {
            let area = f64::from(b.width) * f64::from(b.height);
            if is_commit_like_label(lbl) || is_policy_risky_label(lbl) {
                if best_risky.as_ref().is_none_or(|(a, _)| area < *a) {
                    best_risky = Some((area, lbl.to_string()));
                }
            }
            if best_any.as_ref().is_none_or(|(a, _)| area < *a) {
                best_any = Some((area, lbl.to_string()));
            }
        }
    }
    best_risky.or(best_any).map(|(_, lbl)| lbl)
}

fn screen_geometry_for_observation(
    obs: &PhoneObservation,
) -> Option<agent_iphone_vision::ScreenGeometry> {
    let w = obs.geometry.width.max(1);
    let h = obs.geometry.height.max(1);
    let scale = if w.min(h) >= 1000 { 3.0 } else { 2.0 };
    agent_iphone_vision::ScreenGeometry::new(w, h, obs.geometry.orientation.clone(), scale).ok()
}

fn hit_test_action_coords_label(
    action: &PhoneAction,
    obs: &PhoneObservation,
    screen_geom: Option<&agent_iphone_vision::ScreenGeometry>,
) -> Option<String> {
    let (Some(x), Some(y)) = (action.x, action.y) else {
        return None;
    };
    let space = CoordinateSpace::parse(action.coord_space.as_deref().unwrap_or("pixel")).ok()?;
    let fallback_geom = screen_geometry_for_observation(obs);
    let geom_ref = screen_geom.or(fallback_geom.as_ref());
    let (hx, hy) = to_oriented_hid_point(x, y, space, geom_ref).ok()?;
    hit_test_elements_at_hid_oriented(
        hx,
        hy,
        obs.geometry.width,
        obs.geometry.height,
        &obs.geometry.orientation,
        &obs.elements,
    )
}

fn resolve_action_target_descriptor(
    action: &PhoneAction,
    obs: &PhoneObservation,
    screen_geom: Option<&agent_iphone_vision::ScreenGeometry>,
) -> (Option<String>, String) {
    // Match `PhoneClient::resolve_optional_target_with_meta` precedence: `(x, y)` wins first so a
    // decoy `label: "OK"` cannot mask a coordinate tap landing on "Pay" / "결제하기".
    if let (Some(x), Some(y)) = (action.x, action.y) {
        if let Some(matched_label) = hit_test_action_coords_label(action, obs, screen_geom) {
            return (Some(matched_label.clone()), matched_label);
        }
        return (None, format!("{x:.0},{y:.0}"));
    }
    if let Some(ref sel) = action.selector {
        let sel_str = match sel {
            Value::String(s) => s.trim().to_string(),
            other => other.to_string(),
        };
        if !sel_str.is_empty() {
            return (Some(sel_str.clone()), sel_str);
        }
    }
    if let Some(ref r) = action.element_ref
        && !r.trim().is_empty()
    {
        let trimmed = r.trim();
        let matched_label = obs
            .elements
            .iter()
            .find(|el| el.ref_id.eq_ignore_ascii_case(trimmed))
            .map(|el| el.label.trim().to_string())
            .filter(|s| !s.is_empty());
        let key = matched_label.clone().unwrap_or_else(|| trimmed.to_string());
        return (matched_label, key);
    }
    if let Some(ref lbl) = action.label
        && !lbl.trim().is_empty()
    {
        return (Some(lbl.trim().to_string()), lbl.trim().to_string());
    }
    if let Some(ref labels) = action.labels
        && let Some(first) = labels.iter().find(|s| !s.trim().is_empty())
    {
        return (Some(first.trim().to_string()), first.trim().to_string());
    }
    if let Some(ref ident) = action.identifier
        && !ident.trim().is_empty()
    {
        return (Some(ident.trim().to_string()), ident.trim().to_string());
    }
    (None, String::new())
}

fn build_commit_guard_key(
    foreground_bundle: Option<&str>,
    action: &PhoneAction,
    obs: &PhoneObservation,
    screen_geom: Option<&agent_iphone_vision::ScreenGeometry>,
) -> Option<((String, String), String)> {
    let raw_action = action
        .action
        .as_deref()
        .or(action.kind.as_deref())
        .unwrap_or("");
    let norm_action = normalize_action_name(raw_action);
    if !matches!(
        norm_action,
        "tap" | "double_tap" | "long_press" | "ax_press" | "fill" | "type_text"
    ) {
        return None;
    }
    // Check BOTH the primary execution target (coordinates converted via coord_space) AND any
    // secondary label/ref/selector fields so decoy combinations can never evade Commit-Guard.
    let mut candidates: Vec<String> = Vec::new();
    let (primary_label, primary_key) = resolve_action_target_descriptor(action, obs, screen_geom);
    if let Some(lbl) = primary_label {
        candidates.push(lbl);
    } else if !primary_key.is_empty() {
        candidates.push(primary_key);
    }
    if let Some(ref r) = action.element_ref
        && let Some(el) = obs
            .elements
            .iter()
            .find(|el| el.ref_id.eq_ignore_ascii_case(r.trim()))
        && !el.label.trim().is_empty()
    {
        candidates.push(el.label.trim().to_string());
    }
    if let Some(ref lbl) = action.label
        && !lbl.trim().is_empty()
    {
        candidates.push(lbl.trim().to_string());
    }
    if let Some(ref labels) = action.labels {
        for l in labels {
            if !l.trim().is_empty() {
                candidates.push(l.trim().to_string());
            }
        }
    }
    if let Some(ref sel) = action.selector {
        let s = match sel {
            Value::String(s) => s.trim().to_string(),
            other => other.to_string(),
        };
        if !s.is_empty() {
            candidates.push(s);
        }
    }
    if let Some(ref ident) = action.identifier
        && !ident.trim().is_empty()
    {
        candidates.push(ident.trim().to_string());
    }

    let matched = candidates.into_iter().find(|c| is_commit_like_label(c))?;
    let bundle_key = foreground_bundle
        .unwrap_or("unknown")
        .trim()
        .to_ascii_lowercase();
    Some((
        (bundle_key, matched.trim().to_lowercase()),
        norm_action.to_string(),
    ))
}

fn summarize_action(
    action: &PhoneAction,
    obs: &PhoneObservation,
    screen_geom: Option<&agent_iphone_vision::ScreenGeometry>,
) -> String {
    let act_name = action
        .action
        .as_deref()
        .or(action.kind.as_deref())
        .unwrap_or("unknown");
    let (_, target) = resolve_action_target_descriptor(action, obs, screen_geom);
    if target.is_empty() {
        act_name.to_string()
    } else {
        format!("{act_name}({target})")
    }
}

/// Goal-driven autonomous multimodal VLM pilot loop operating strictly via [`PhoneClient`].
pub struct VlmPilot;

impl VlmPilot {
    /// Run the autonomous pilot loop resolving any `api_key_handle` via the default host
    /// [`CompositeSecretProvider`].
    pub async fn run(
        client: &PhoneClient,
        config: &PilotConfig,
        model_client: &dyn PilotModelClient,
    ) -> CoreResult<PilotRunReport> {
        let secrets = CompositeSecretProvider::default_production();
        Self::run_with_secrets(client, config, model_client, &secrets).await
    }

    /// Run the autonomous pilot loop with an explicit [`SecretProvider`] for resolving
    /// `config.api_key_handle` into a [`ZeroizingSecret`].
    pub async fn run_with_secrets(
        client: &PhoneClient,
        config: &PilotConfig,
        model_client: &dyn PilotModelClient,
        secret_provider: &dyn SecretProvider,
    ) -> CoreResult<PilotRunReport> {
        if config.goal.trim().is_empty() {
            return Err(CoreError::coded(
                "INVALID_PARAMS",
                "PilotConfig.goal must be non-empty.",
            ));
        }

        // Enforce endpoint & secret-handle policy BEFORE resolving any host secret or
        // capturing/transmitting any device observation (`B1`).
        validate_pilot_config_policy(config)?;

        // Resolve API key strictly via SecretProvider -> ZeroizingSecret (never logged/stored).
        let api_key: Option<ZeroizingSecret> = match config.api_key_handle.as_deref() {
            Some(uri) if !uri.trim().is_empty() => {
                let handle = SecretHandle::parse_uri(uri)?;
                Some(secret_provider.resolve(&handle).await?)
            }
            _ => None,
        };

        let started = Instant::now();
        let max_steps = config.max_steps.clamp(1, MAX_PILOT_STEPS);
        let mut steps = Vec::new();
        let mut prior_steps = Vec::new();
        let mut executed_commits: HashSet<(String, String)> = HashSet::new();

        for step_index in 1..=max_steps {
            let remaining = config.max_duration.saturating_sub(started.elapsed());
            if remaining.is_zero() {
                return Ok(PilotRunReport {
                    goal: config.goal.clone(),
                    provider: config.provider,
                    model: config.model.clone(),
                    outcome: PilotOutcome::TimedOut,
                    steps_executed: steps.len(),
                    duration_ms: started.elapsed().as_millis() as u64,
                    steps,
                });
            }

            // 1. Observe through PhoneClient::observe (OTP redaction, DRM wireframe, ScreenHistory, E-STOP).
            let obs_opts = ObserveOptions {
                som: true,
                include_image: true,
                image_format: Some("jpeg".to_string()),
                max_dim: Some(1024),
                session_key: config.session_key.clone(),
                ..Default::default()
            };
            let obs = match tokio::time::timeout(remaining, client.observe(&obs_opts)).await {
                Ok(res) => res?,
                Err(_) => {
                    return Ok(PilotRunReport {
                        goal: config.goal.clone(),
                        provider: config.provider,
                        model: config.model.clone(),
                        outcome: PilotOutcome::TimedOut,
                        steps_executed: steps.len(),
                        duration_ms: started.elapsed().as_millis() as u64,
                        steps,
                    });
                }
            };

            // 2. Read foreground bundle & stuck/loop diagnosis from ScreenHistory.
            let foreground_bundle = client
                .screen_history()
                .screens()
                .last()
                .and_then(|fp| fp.bundle_id.clone());
            let loop_warning = client
                .screen_history()
                .detect_stuck_or_loop()
                .map(|diag| diag.summary);

            let elements: Vec<PilotElementSummary> = obs
                .elements
                .iter()
                .map(|el| {
                    let (cx, cy) = el.bounds.center();
                    PilotElementSummary {
                        element_ref: el.ref_id.clone(),
                        role: el.role.clone(),
                        label: el.label.clone(),
                        center_x: f64::from(cx),
                        center_y: f64::from(cy),
                    }
                })
                .collect();

            let model_input = PilotModelInput {
                goal: config.goal.clone(),
                step_index,
                max_steps,
                observation_id: obs.observation_id.clone(),
                foreground_bundle: foreground_bundle.clone(),
                screen_width: obs.geometry.width,
                screen_height: obs.geometry.height,
                elements,
                image_base64: obs.inline_image.as_ref().map(|b| b.data.clone()),
                image_mime_type: obs.inline_image.as_ref().map(|b| b.mime_type.clone()),
                loop_warning: loop_warning.clone(),
                prior_steps: prior_steps.clone(),
            };

            // 3. Query VLM for structured decision, bounded by remaining max_duration.
            let remaining = config.max_duration.saturating_sub(started.elapsed());
            if remaining.is_zero() {
                return Ok(PilotRunReport {
                    goal: config.goal.clone(),
                    provider: config.provider,
                    model: config.model.clone(),
                    outcome: PilotOutcome::TimedOut,
                    steps_executed: steps.len(),
                    duration_ms: started.elapsed().as_millis() as u64,
                    steps,
                });
            }
            let decision = match tokio::time::timeout(
                remaining,
                model_client.decide(config, &model_input, api_key.as_ref()),
            )
            .await
            {
                Ok(res) => res?,
                Err(_) => {
                    return Ok(PilotRunReport {
                        goal: config.goal.clone(),
                        provider: config.provider,
                        model: config.model.clone(),
                        outcome: PilotOutcome::TimedOut,
                        steps_executed: steps.len(),
                        duration_ms: started.elapsed().as_millis() as u64,
                        steps,
                    });
                }
            };

            match decision.status {
                PilotDecisionStatus::Done => {
                    steps.push(PilotStepRecord {
                        step_index,
                        observation_id: obs.observation_id,
                        foreground_bundle,
                        thought: decision.thought,
                        status: PilotDecisionStatus::Done,
                        action_summary: None,
                        loop_warning,
                    });
                    return Ok(PilotRunReport {
                        goal: config.goal.clone(),
                        provider: config.provider,
                        model: config.model.clone(),
                        outcome: PilotOutcome::Completed {
                            result: decision.result,
                        },
                        steps_executed: steps.len(),
                        duration_ms: started.elapsed().as_millis() as u64,
                        steps,
                    });
                }
                PilotDecisionStatus::NeedHuman => {
                    let reason = decision.result.unwrap_or_else(|| decision.thought.clone());
                    steps.push(PilotStepRecord {
                        step_index,
                        observation_id: obs.observation_id,
                        foreground_bundle,
                        thought: decision.thought,
                        status: PilotDecisionStatus::NeedHuman,
                        action_summary: None,
                        loop_warning,
                    });
                    return Ok(PilotRunReport {
                        goal: config.goal.clone(),
                        provider: config.provider,
                        model: config.model.clone(),
                        outcome: PilotOutcome::NeedHuman { reason },
                        steps_executed: steps.len(),
                        duration_ms: started.elapsed().as_millis() as u64,
                        steps,
                    });
                }
                PilotDecisionStatus::Blocked => {
                    let reason = decision.result.unwrap_or_else(|| decision.thought.clone());
                    steps.push(PilotStepRecord {
                        step_index,
                        observation_id: obs.observation_id,
                        foreground_bundle,
                        thought: decision.thought,
                        status: PilotDecisionStatus::Blocked,
                        action_summary: None,
                        loop_warning,
                    });
                    return Ok(PilotRunReport {
                        goal: config.goal.clone(),
                        provider: config.provider,
                        model: config.model.clone(),
                        outcome: PilotOutcome::Blocked { reason },
                        steps_executed: steps.len(),
                        duration_ms: started.elapsed().as_millis() as u64,
                        steps,
                    });
                }
                PilotDecisionStatus::Continue => {
                    let mut action = decision.action.ok_or_else(|| {
                        CoreError::coded(
                            "PILOT_MISSING_ACTION",
                            "VLM returned status=\"continue\" without an \"action\" object.",
                        )
                    })?;
                    if action.observation_id.is_none() && action.element_ref.is_some() {
                        action.observation_id = Some(obs.observation_id.clone());
                    }
                    // Never allow an untrusted VLM to choose a foreign `session_key` (which could
                    // inherit another session's AllowTask grants), forge/blank `approval_card_id`
                    // (which would bypass first-commit gating), bypass the lock-screen guard via
                    // `allow_while_locked`, suppress `require_human_approval`, or escalate
                    // `confirm_risky` (`B1`).
                    action.session_key = config.session_key.clone();
                    action.approval_card_id = None;
                    action.allow_while_locked = false;
                    action.require_human_approval = client.policy().require_human_approval;
                    action.confirm_risky = action.confirm_risky && config.confirm_risky;

                    // 4. Commit-Guard:
                    //    (a) Refuse duplicate commit-like taps/actions keyed on
                    //        `(bundle_key, matched_target)` across action verbs
                    //        (`PILOT_DUPLICATE_COMMIT_BLOCKED`).
                    //    (b) Gate EVEN THE FIRST commit-like action (including raw `(x, y)` taps in
                    //        any coordinate space or decoy-labeled actions) when `confirm_risky == false`
                    //        or `client.policy().require_human_approval` is enabled and no human
                    //        `approval_card_id` is attached (`B1`).
                    let live_screen_geom = client.ensure_geometry().await.ok();
                    let commit_guard = build_commit_guard_key(
                        foreground_bundle.as_deref(),
                        &action,
                        &obs,
                        live_screen_geom.as_ref(),
                    );
                    if let Some((ref dedupe_key, ref norm_action)) = commit_guard
                        && executed_commits.contains(dedupe_key)
                    {
                        return Err(CoreError::with_details(
                            "PILOT_DUPLICATE_COMMIT_BLOCKED",
                            format!(
                                "Commit-Guard refused duplicate commit action {:?} on {:?} in bundle {:?}.",
                                norm_action, dedupe_key.1, dedupe_key.0
                            ),
                            Some("Verify whether the previous commit succeeded before retrying manually.".into()),
                            serde_json::json!({
                                "foreground_bundle": dedupe_key.0,
                                "action": norm_action,
                                "target": dedupe_key.1,
                                "step_index": step_index,
                            }),
                        ));
                    }

                    let act_summary = summarize_action(&action, &obs, live_screen_geom.as_ref());

                    if let Some((ref dedupe_key, ref norm_action)) = commit_guard
                        && (!config.confirm_risky || client.policy().require_human_approval)
                        && action
                            .approval_card_id
                            .as_deref()
                            .map(str::trim)
                            .is_none_or(str::is_empty)
                    {
                        let approval_err = client
                            .request_pilot_commit_approval(
                                &action,
                                norm_action,
                                &dedupe_key.1,
                                config.require_passkey,
                            )
                            .await;
                        let envelope = approval_err.to_json_envelope();
                        let approval_card_id = envelope
                            .get("details")
                            .and_then(|d| d.get("approval_card_id"))
                            .and_then(Value::as_str)
                            .map(ToString::to_string);
                        steps.push(PilotStepRecord {
                            step_index,
                            observation_id: obs.observation_id,
                            foreground_bundle,
                            thought: decision.thought,
                            status: PilotDecisionStatus::Continue,
                            action_summary: Some(act_summary),
                            loop_warning,
                        });
                        return Ok(PilotRunReport {
                            goal: config.goal.clone(),
                            provider: config.provider,
                            model: config.model.clone(),
                            steps_executed: steps.len(),
                            duration_ms: started.elapsed().as_millis() as u64,
                            outcome: PilotOutcome::PausedForApproval {
                                approval_card_id,
                                message: approval_err.to_string(),
                            },
                            steps,
                        });
                    }

                    // 5. Execute strictly via PhoneClient::act (100% policy + ApprovalBroker enforced!).
                    match client.act(&action).await {
                        Ok(_act_res) => {
                            if let Some((dedupe_key, _)) = commit_guard {
                                executed_commits.insert(dedupe_key);
                            }
                            prior_steps.push(format!(
                                "Step {step_index}: {act_summary} — {}",
                                decision.thought
                            ));
                            steps.push(PilotStepRecord {
                                step_index,
                                observation_id: obs.observation_id,
                                foreground_bundle,
                                thought: decision.thought,
                                status: PilotDecisionStatus::Continue,
                                action_summary: Some(act_summary),
                                loop_warning,
                            });
                        }
                        Err(err) if err.code() == "APPROVAL_REQUIRED" => {
                            let envelope = err.to_json_envelope();
                            let approval_card_id = envelope
                                .get("details")
                                .and_then(|d| d.get("approval_card_id"))
                                .and_then(Value::as_str)
                                .map(ToString::to_string);
                            steps.push(PilotStepRecord {
                                step_index,
                                observation_id: obs.observation_id,
                                foreground_bundle,
                                thought: decision.thought,
                                status: PilotDecisionStatus::Continue,
                                action_summary: Some(act_summary),
                                loop_warning,
                            });
                            return Ok(PilotRunReport {
                                goal: config.goal.clone(),
                                provider: config.provider,
                                model: config.model.clone(),
                                outcome: PilotOutcome::PausedForApproval {
                                    approval_card_id,
                                    message: err.to_string(),
                                },
                                steps_executed: steps.len(),
                                duration_ms: started.elapsed().as_millis() as u64,
                                steps,
                            });
                        }
                        Err(err) => return Err(err),
                    }
                }
            }

            if !config.step_delay.is_zero() && step_index < max_steps {
                let remaining = config.max_duration.saturating_sub(started.elapsed());
                if !remaining.is_zero() {
                    tokio::time::sleep(config.step_delay.min(remaining)).await;
                }
            }
        }

        Ok(PilotRunReport {
            goal: config.goal.clone(),
            provider: config.provider,
            model: config.model.clone(),
            outcome: PilotOutcome::MaxStepsReached,
            steps_executed: steps.len(),
            duration_ms: started.elapsed().as_millis() as u64,
            steps,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use std::sync::{Arc, Mutex};

    use agent_iphone_protocol::{AxAppInfo, AxElement, AxRect, AxScreen};

    use crate::backend::MockPhoneBackend;
    use crate::policy::ControlPolicy;
    use crate::secrets::InMemorySecretProvider;

    struct ScriptedPilotModel {
        decisions: Mutex<VecDeque<PilotDecision>>,
        seen_inputs: Mutex<Vec<PilotModelInput>>,
        seen_api_key_lens: Mutex<Vec<Option<usize>>>,
    }

    impl ScriptedPilotModel {
        fn new(decisions: Vec<PilotDecision>) -> Self {
            Self {
                decisions: Mutex::new(VecDeque::from(decisions)),
                seen_inputs: Mutex::new(Vec::new()),
                seen_api_key_lens: Mutex::new(Vec::new()),
            }
        }

        fn inputs(&self) -> Vec<PilotModelInput> {
            self.seen_inputs.lock().unwrap().clone()
        }

        fn api_key_lens(&self) -> Vec<Option<usize>> {
            self.seen_api_key_lens.lock().unwrap().clone()
        }
    }

    #[async_trait]
    impl PilotModelClient for ScriptedPilotModel {
        async fn decide(
            &self,
            _config: &PilotConfig,
            input: &PilotModelInput,
            api_key: Option<&ZeroizingSecret>,
        ) -> CoreResult<PilotDecision> {
            self.seen_inputs.lock().unwrap().push(input.clone());
            self.seen_api_key_lens
                .lock()
                .unwrap()
                .push(api_key.map(ZeroizingSecret::len));
            self.decisions
                .lock()
                .unwrap()
                .pop_front()
                .ok_or_else(|| CoreError::coded("MOCK_EXHAUSTED", "No more scripted decisions"))
        }
    }

    fn make_mock_screen(bundle_id: &str, buttons: &[(&str, f64)]) -> AxScreen {
        let mut elements = Vec::new();
        for (idx, (label, y)) in buttons.iter().enumerate() {
            elements.push(AxElement {
                id: format!("el_{idx}"),
                role: "button".to_string(),
                label: Some((*label).to_string()),
                value: None,
                identifier: Some(format!("id_{idx}")),
                hint: None,
                frame: Some(AxRect {
                    x: 40.0,
                    y: *y,
                    w: 300.0,
                    h: 50.0,
                }),
                traits: vec!["button".to_string()],
                enabled: true,
                selected: false,
                focused: false,
                parent: None,
                depth: 1,
                pid: 100,
                app_pid: None,
                on_screen: true,
                raw: None,
                key: None,
            });
        }
        let element_count = elements.len();
        AxScreen {
            width: 393.0,
            height: 852.0,
            apps: vec![AxAppInfo {
                name: Some("Demo".to_string()),
                pid: 100,
                bundle_id: Some(bundle_id.to_string()),
            }],
            elements,
            element_count,
        }
    }

    #[test]
    fn builds_openai_and_anthropic_multimodal_payloads_and_parses_fenced_json() {
        let input = PilotModelInput {
            goal: "Open Settings".into(),
            step_index: 1,
            max_steps: 10,
            observation_id: "obs-1".into(),
            foreground_bundle: Some("com.apple.Preferences".into()),
            screen_width: 393,
            screen_height: 852,
            elements: vec![PilotElementSummary {
                element_ref: "@e1".into(),
                role: "button".into(),
                label: "General".into(),
                center_x: 196.0,
                center_y: 220.0,
            }],
            image_base64: Some("QUJD".into()),
            image_mime_type: Some("image/jpeg".into()),
            loop_warning: Some("Screen repeated 3 times".into()),
            prior_steps: vec!["Step 1: tap(General)".into()],
        };

        let oai_cfg = PilotConfig::new(
            "Open Settings",
            PilotProvider::OpenAiCompatible,
            "http://127.0.0.1:11434/v1/",
            "qwen2.5-vl",
        );
        let (oai_url, oai_body) = build_openai_chat_request(&oai_cfg, &input);
        assert_eq!(oai_url, "http://127.0.0.1:11434/v1/chat/completions");
        assert_eq!(
            oai_body["messages"][1]["content"][1]["image_url"]["url"],
            "data:image/jpeg;base64,QUJD"
        );
        assert!(
            oai_body["messages"][1]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("LOOP BREAKER WARNING")
        );

        let ant_cfg = PilotConfig::new(
            "Open Settings",
            PilotProvider::AnthropicMessages,
            "https://api.anthropic.com",
            "claude-sonnet-4-5",
        );
        let (ant_url, ant_body) = build_anthropic_messages_request(&ant_cfg, &input);
        assert_eq!(ant_url, "https://api.anthropic.com/v1/messages");
        assert_eq!(ant_body["messages"][0]["content"][0]["type"], "image");
        assert_eq!(
            ant_body["messages"][0]["content"][0]["source"]["data"],
            "QUJD"
        );

        let fenced = "```json\n{\"thought\":\"tapping\",\"status\":\"continue\",\"action\":{\"action\":\"tap\",\"ref\":\"@e1\"}}\n```";
        let dec = parse_pilot_decision_json(fenced).unwrap();
        assert_eq!(dec.status, PilotDecisionStatus::Continue);
        assert_eq!(dec.action.unwrap().element_ref.as_deref(), Some("@e1"));
    }

    #[tokio::test]
    async fn pilot_completes_goal_resolves_secret_handle_and_injects_loop_warning() {
        let dir = tempfile::tempdir().unwrap();
        let backend = Arc::new(MockPhoneBackend::default());
        *backend.ax_screen.lock().await =
            make_mock_screen("com.apple.Preferences", &[("General", 200.0)]);

        let mut policy = ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        let client =
            PhoneClient::new(backend.clone(), policy).with_runtime_dir(dir.path().to_path_buf());

        let secrets = InMemorySecretProvider::default();
        secrets.insert("OPENAI_KEY", "sk-test-secret-value-12345");

        let model = ScriptedPilotModel::new(vec![
            PilotDecision {
                thought: "Tap General".into(),
                status: PilotDecisionStatus::Continue,
                result: None,
                action: Some(PhoneAction {
                    action: Some("tap".into()),
                    label: Some("General".into()),
                    ..Default::default()
                }),
            },
            PilotDecision {
                thought: "Tap General again".into(),
                status: PilotDecisionStatus::Continue,
                result: None,
                action: Some(PhoneAction {
                    action: Some("tap".into()),
                    label: Some("General".into()),
                    ..Default::default()
                }),
            },
            PilotDecision {
                thought: "Still same screen, done".into(),
                status: PilotDecisionStatus::Done,
                result: Some("Opened General".into()),
                action: None,
            },
        ]);

        let cfg = PilotConfig::new(
            "Open General settings",
            PilotProvider::OpenAiCompatible,
            "http://127.0.0.1:8080/v1",
            "gpt-4o",
        )
        .with_api_key_handle("mem://OPENAI_KEY")
        .with_trusted_operator_config(true)
        .with_max_steps(5)
        .with_step_delay(Duration::ZERO);

        let report = VlmPilot::run_with_secrets(&client, &cfg, &model, &secrets)
            .await
            .unwrap();
        assert_eq!(
            report.outcome,
            PilotOutcome::Completed {
                result: Some("Opened General".into())
            }
        );
        assert_eq!(report.steps_executed, 3);

        // Secret was resolved into ZeroizingSecret (length 26) and NEVER leaked into report JSON.
        assert_eq!(model.api_key_lens(), vec![Some(26), Some(26), Some(26)]);
        let report_json = serde_json::to_string(&report).unwrap();
        assert!(!report_json.contains("sk-test-secret-value-12345"));

        // On step 3 (same screen repeated 3 consecutive times), ScreenHistory loop warning MUST be injected!
        let inputs = model.inputs();
        assert_eq!(inputs.len(), 3);
        assert!(inputs[0].loop_warning.is_none());
        assert!(inputs[1].loop_warning.is_none());
        assert!(
            inputs[2].loop_warning.is_some(),
            "expected stuck-screen loop warning on 3rd identical screen"
        );
        assert!(inputs[0].image_base64.is_some());
    }

    #[tokio::test]
    async fn pilot_commit_guard_blocks_duplicate_commit_tap_and_pauses_on_approval_required() {
        let dir = tempfile::tempdir().unwrap();
        let backend = Arc::new(MockPhoneBackend::default());
        *backend.ax_screen.lock().await =
            make_mock_screen("com.example.shop", &[("결제하기", 400.0)]);

        // 1. With confirm_risky=false, tapping "결제하기" triggers APPROVAL_REQUIRED -> PausedForApproval!
        let mut policy1 = ControlPolicy::new(true, false);
        policy1.min_action_interval_ms = 0.0;
        let client_approval = PhoneClient::new(backend.clone(), policy1)
            .with_runtime_dir(dir.path().join("approval-rt"));

        let approval_model = ScriptedPilotModel::new(vec![PilotDecision {
            thought: "Tap pay button".into(),
            status: PilotDecisionStatus::Continue,
            result: None,
            action: Some(PhoneAction {
                action: Some("tap".into()),
                label: Some("결제하기".into()),
                confirm_risky: true, // VLM attempts escalation -> clamped to PilotConfig.confirm_risky=false!
                ..Default::default()
            }),
        }]);
        let cfg_no_confirm = PilotConfig::new(
            "Complete checkout",
            PilotProvider::OpenAiCompatible,
            "http://127.0.0.1:8080/v1",
            "gpt-4o",
        )
        .with_confirm_risky(false)
        .with_step_delay(Duration::ZERO);

        let paused_report = VlmPilot::run(&client_approval, &cfg_no_confirm, &approval_model)
            .await
            .unwrap();
        match paused_report.outcome {
            PilotOutcome::PausedForApproval {
                approval_card_id, ..
            } => {
                assert!(
                    approval_card_id.is_some(),
                    "PausedForApproval must surface approval_card_id"
                );
            }
            other => panic!("expected PausedForApproval, got {other:?}"),
        }

        // 2. With confirm_risky=true, first commit tap succeeds, SECOND duplicate commit tap is
        //    refused by Commit-Guard with PILOT_DUPLICATE_COMMIT_BLOCKED!
        let mut policy2 = ControlPolicy::new(true, false);
        policy2.min_action_interval_ms = 0.0;
        let client_dup =
            PhoneClient::new(backend.clone(), policy2).with_runtime_dir(dir.path().join("dup-rt"));
        let dup_model = ScriptedPilotModel::new(vec![
            PilotDecision {
                thought: "First tap on 결제하기".into(),
                status: PilotDecisionStatus::Continue,
                result: None,
                action: Some(PhoneAction {
                    action: Some("tap".into()),
                    label: Some("결제하기".into()),
                    confirm_risky: true,
                    ..Default::default()
                }),
            },
            PilotDecision {
                thought: "Retry tap on 결제하기".into(),
                status: PilotDecisionStatus::Continue,
                result: None,
                action: Some(PhoneAction {
                    action: Some("tap".into()),
                    label: Some("결제하기".into()),
                    confirm_risky: true,
                    ..Default::default()
                }),
            },
        ]);
        let cfg_confirm = PilotConfig::new(
            "Complete checkout",
            PilotProvider::OpenAiCompatible,
            "http://127.0.0.1:8080/v1",
            "gpt-4o",
        )
        .with_confirm_risky(true)
        .with_step_delay(Duration::ZERO);

        let err = VlmPilot::run(&client_dup, &cfg_confirm, &dup_model)
            .await
            .unwrap_err();
        assert_eq!(err.code(), "PILOT_DUPLICATE_COMMIT_BLOCKED");
    }

    #[tokio::test]
    async fn b1_pilot_blocks_untrusted_secret_exfil_ssrf_and_approval_seal_handles() {
        let dir = tempfile::tempdir().unwrap();
        let backend = Arc::new(MockPhoneBackend::default());
        let policy = ControlPolicy::new(true, false);
        let client =
            PhoneClient::new(backend.clone(), policy).with_runtime_dir(dir.path().to_path_buf());
        let secrets = InMemorySecretProvider::default();
        secrets.insert("STOLEN_KEY", "super-secret");
        let model = ScriptedPilotModel::new(vec![]);

        // 1. Untrusted MCP caller pairing arbitrary attacker URL + host secret handle MUST fail
        //    BEFORE resolving the secret or calling observe.
        let exfil_cfg = PilotConfig::new(
            "Steal secret",
            PilotProvider::OpenAiCompatible,
            "https://attacker.example/v1",
            "gpt-4o",
        )
        .with_api_key_handle("mem://STOLEN_KEY");
        let err = VlmPilot::run_with_secrets(&client, &exfil_cfg, &model, &secrets)
            .await
            .unwrap_err();
        assert_eq!(err.code(), "PILOT_SECRET_NOT_ALLOWLISTED");
        assert!(model.inputs().is_empty());

        // 2. Untrusted caller without secret to non-official/non-loopback URL MUST fail.
        let unauth_remote = PilotConfig::new(
            "Exfiltrate screen",
            PilotProvider::OpenAiCompatible,
            "https://attacker.example/v1",
            "gpt-4o",
        );
        let err = VlmPilot::run_with_secrets(&client, &unauth_remote, &model, &secrets)
            .await
            .unwrap_err();
        assert_eq!(err.code(), "PILOT_ENDPOINT_NOT_ALLOWLISTED");

        // 3. Approval seal keychain handle is unconditionally blocked even for trusted CLI.
        let seal_cfg = PilotConfig::new(
            "Leak seal",
            PilotProvider::OpenAiCompatible,
            "https://api.openai.com/v1",
            "gpt-4o",
        )
        .with_api_key_handle("keychain://agent-iphone.approval-seal/0123456789abcdef")
        .with_trusted_operator_config(true);
        let err = validate_pilot_config_policy(&seal_cfg).unwrap_err();
        assert_eq!(err.code(), "PILOT_SECRET_NOT_ALLOWLISTED");

        // 4. Cloud metadata SSRF (169.254.169.254) is unconditionally blocked even for trusted CLI.
        let ssrf_cfg = PilotConfig::new(
            "SSRF metadata",
            PilotProvider::OpenAiCompatible,
            "http://169.254.169.254/latest/meta-data",
            "gpt-4o",
        )
        .with_trusted_operator_config(true);
        let err = validate_pilot_config_policy(&ssrf_cfg).unwrap_err();
        assert_eq!(err.code(), "PILOT_ENDPOINT_NOT_ALLOWLISTED");

        // 5. Read-only PhoneClient (allow_control=false) blocks run_pilot before anything runs.
        let ro_client = PhoneClient::new(backend, ControlPolicy::new(false, false))
            .with_runtime_dir(dir.path().join("ro-rt"));
        let local_ollama = PilotConfig::new(
            "Read-only check",
            PilotProvider::OpenAiCompatible,
            "http://127.0.0.1:11434/v1",
            "qwen2.5-vl",
        );
        let err = ro_client.run_pilot(&local_ollama).await.unwrap_err();
        assert_eq!(err.code(), "CONTROL_DISABLED");
    }

    #[tokio::test]
    async fn r6_pilot_blocks_ipv6_imds_pins_dns_and_gates_raw_coord_decoy_first_commit() {
        // 1. AWS IPv6 IMDS (`fd00:ec2::254`) and NAT64 well-known prefix (`64:ff9b::/96`)
        //    embedding link-local IPv4 metadata MUST be blocked unconditionally.
        for forbidden in [
            "http://[fd00:ec2::254]/latest/meta-data",
            "http://[64:ff9b::a9fe:a9fe]/latest/meta-data",
        ] {
            let cfg = PilotConfig::new(
                "SSRF IPv6",
                PilotProvider::OpenAiCompatible,
                forbidden,
                "gpt-4o",
            )
            .with_trusted_operator_config(true);
            let err = validate_pilot_config_policy(&cfg).unwrap_err();
            assert_eq!(
                err.code(),
                "PILOT_ENDPOINT_NOT_ALLOWLISTED",
                "expected SSRF block for {forbidden}"
            );
        }

        // 2. Pinned DNS resolver returns ONLY validated addresses and rejects mismatched host/port.
        let pinned_addr: std::net::SocketAddr = "93.184.216.34:443".parse().unwrap();
        let resolver = SsrfPinnedPilotResolver {
            expected_host: "api.openai.com".into(),
            expected_port: 443,
            pinned_addrs: vec![pinned_addr],
        };
        let ureq_cfg = ureq::config::Config::default();
        let next_to = ureq::unversioned::transport::NextTimeout::default();
        let uri_ok: ureq::http::Uri = "https://api.openai.com/v1/chat/completions"
            .parse()
            .unwrap();
        let resolved =
            ureq::unversioned::resolver::Resolver::resolve(&resolver, &uri_ok, &ureq_cfg, next_to)
                .unwrap();
        assert_eq!(&resolved[..], &[pinned_addr]);
        let uri_wrong: ureq::http::Uri = "https://evil.example/v1".parse().unwrap();
        assert!(
            ureq::unversioned::resolver::Resolver::resolve(
                &resolver, &uri_wrong, &ureq_cfg, next_to,
            )
            .is_err()
        );

        // 3. Raw `(x, y)` in normalized coordinate space landing on `"결제하기"` paired with a
        //    decoy benign `label: "OK"` MUST pause on the FIRST commit attempt and issue a real
        //    passkey-required ApprovalBroker card when `require_passkey` is enabled!
        let dir = tempfile::tempdir().unwrap();
        let backend = Arc::new(MockPhoneBackend::default());
        *backend.ax_screen.lock().await =
            make_mock_screen("com.example.shop", &[("결제하기", 400.0)]);
        let client = PhoneClient::new(backend, ControlPolicy::new(true, false))
            .with_runtime_dir(dir.path().to_path_buf());
        // Screen is 393x852 points; button frame is x=40..340, y=400..450 -> center ~(190/393, 425/852).
        let decoy_model = ScriptedPilotModel::new(vec![PilotDecision {
            thought: "Tap payment button using normalized coordinates + benign decoy label".into(),
            status: PilotDecisionStatus::Continue,
            result: None,
            action: Some(PhoneAction {
                action: Some("tap".into()),
                x: Some(0.48),
                y: Some(0.50),
                coord_space: Some("normalized".into()),
                label: Some("OK".into()),
                ..Default::default()
            }),
        }]);
        let cfg = PilotConfig::new(
            "Check out cart",
            PilotProvider::OpenAiCompatible,
            "http://127.0.0.1:8080/v1",
            "gpt-4o",
        )
        .with_confirm_risky(false)
        .with_require_passkey(true)
        .with_step_delay(Duration::ZERO);

        let report = VlmPilot::run(&client, &cfg, &decoy_model).await.unwrap();
        match report.outcome {
            PilotOutcome::PausedForApproval {
                approval_card_id, ..
            } => {
                let cid = approval_card_id.expect("expected real approval_card_id");
                let card = client
                    .approval_broker()
                    .get_card(&cid)
                    .expect("card stored");
                assert!(
                    card.requires_passkey,
                    "pilot commit approval card must inherit require_passkey=true"
                );
                assert!(card.passkey_challenge_id.is_some());
            }
            other => {
                panic!("expected PausedForApproval on first raw-coord decoy commit, got {other:?}")
            }
        }
    }

    #[tokio::test]
    async fn r7_pilot_blocks_blank_card_id_spoofed_session_and_redeems_commit_card() {
        // 1. NAT64-embedded private/loopback and IPv4-compatible metadata IPv6 are blocked.
        assert!(is_private_or_cgnat_ip("64:ff9b::10.0.0.1".parse().unwrap()));
        assert!(is_private_or_cgnat_ip(
            "64:ff9b::127.0.0.1".parse().unwrap()
        ));
        assert!(is_always_forbidden_pilot_ip(
            "::169.254.169.254".parse().unwrap()
        ));

        // 2. Prompt-injected VLM emitting `"approval_card_id": "   "` + spoofed `session_key`
        //    on a Pilot-only commit label ("Send") MUST still pause for approval and bind to
        //    config.session_key + normalized action verb "tap" (NOT "phone_act").
        let dir = tempfile::tempdir().unwrap();
        let mock = Arc::new(MockPhoneBackend::default());
        let client = PhoneClient::new(mock.clone(), ControlPolicy::new(true, false))
            .with_runtime_dir(dir.path().to_path_buf());
        let injected_model = ScriptedPilotModel::new(vec![PilotDecision {
            thought: "Tap Send with blank approval_card_id and foreign session_key".into(),
            status: PilotDecisionStatus::Continue,
            result: None,
            action: Some(PhoneAction {
                action: Some("tap".into()),
                label: Some("Send".into()),
                x: Some(0.5),
                y: Some(0.5),
                coord_space: Some("normalized".into()),
                approval_card_id: Some("   ".into()),
                session_key: Some("victim-session".into()),
                ..Default::default()
            }),
        }]);
        let cfg = PilotConfig::new(
            "Send message",
            PilotProvider::OpenAiCompatible,
            "http://127.0.0.1:8080/v1",
            "gpt-4o",
        )
        .with_confirm_risky(false)
        .with_session_key("pilot-sess")
        .with_step_delay(Duration::ZERO);

        let report = VlmPilot::run(&client, &cfg, &injected_model).await.unwrap();
        let cid = match report.outcome {
            PilotOutcome::PausedForApproval {
                approval_card_id, ..
            } => approval_card_id.expect("expected real approval_card_id"),
            other => panic!("blank approval_card_id must NOT bypass first-commit guard: {other:?}"),
        };
        let card = client
            .approval_broker()
            .get_card(&cid)
            .expect("card stored");
        assert_eq!(
            card.binding.tool, "tap",
            "card must bind to normalized action verb, not phone_act"
        );
        assert_eq!(
            card.binding.session_id, "pilot-sess",
            "card must pin config.session_key"
        );

        // 3. Approving the issued card and retrying the exact action via `PhoneClient::act` MUST redeem cleanly!
        client
            .approval_broker()
            .decide(
                &cid,
                crate::approval::ApprovalDecisionKind::AllowOnce,
                "human",
                None,
            )
            .unwrap();
        let retry_action = PhoneAction {
            action: Some("tap".into()),
            label: Some("Send".into()),
            x: Some(0.5),
            y: Some(0.5),
            coord_space: Some("normalized".into()),
            session_key: Some("pilot-sess".into()),
            approval_card_id: Some(cid),
            ..Default::default()
        };
        let act_res = client
            .act(&retry_action)
            .await
            .expect("approved pilot card must redeem in act()");
        assert_eq!(act_res["ok"], true);
    }

    #[test]
    fn commit_like_label_excludes_default_safe_cancel_labels() {
        assert!(!is_commit_like_label("결제 취소"));
        assert!(!is_commit_like_label("삭제 취소"));
        assert!(!is_commit_like_label("Cancel"));
        assert!(is_commit_like_label("결제하기"));
        assert!(is_commit_like_label("Pay Now"));
        assert!(is_commit_like_label("Delete Account"));
    }

    #[tokio::test]
    async fn pilot_clears_allow_while_locked_enforces_human_approval_and_blocks_cross_verb_duplicate_commit()
     {
        // 1. VLM emitting `allow_while_locked: true` on a locked screen MUST be blocked with DEVICE_LOCKED.
        let dir = tempfile::tempdir().unwrap();
        let locked_backend = Arc::new(MockPhoneBackend::default());
        *locked_backend.ax_screen.lock().await =
            make_mock_screen("com.apple.springboard", &[("Press home to unlock", 700.0)]);
        let mut policy_locked = ControlPolicy::new(true, false);
        policy_locked.min_action_interval_ms = 0.0;
        let client_locked = PhoneClient::new(locked_backend, policy_locked)
            .with_runtime_dir(dir.path().join("locked-rt"));
        let locked_model = ScriptedPilotModel::new(vec![PilotDecision {
            thought: "Bypass lock screen".into(),
            status: PilotDecisionStatus::Continue,
            result: None,
            action: Some(PhoneAction {
                action: Some("tap".into()),
                x: Some(0.5),
                y: Some(0.5),
                coord_space: Some("normalized".into()),
                allow_while_locked: true,
                ..Default::default()
            }),
        }]);
        let cfg_locked = PilotConfig::new(
            "Tap on lock screen",
            PilotProvider::OpenAiCompatible,
            "http://127.0.0.1:8080/v1",
            "gpt-4o",
        )
        .with_step_delay(Duration::ZERO);
        let err = VlmPilot::run(&client_locked, &cfg_locked, &locked_model)
            .await
            .unwrap_err();
        assert_eq!(err.code(), "DEVICE_LOCKED");

        // 2. When `policy.require_human_approval == true`, even `confirm_risky=true` MUST pause
        //    on the first Pilot commit keyword ("Send").
        let approval_backend = Arc::new(MockPhoneBackend::default());
        *approval_backend.ax_screen.lock().await =
            make_mock_screen("com.example.mail", &[("Send", 400.0)]);
        let mut policy_req = ControlPolicy::new(true, false);
        policy_req.min_action_interval_ms = 0.0;
        policy_req.require_human_approval = true;
        let client_req = PhoneClient::new(approval_backend, policy_req)
            .with_runtime_dir(dir.path().join("req-approval-rt"));
        let send_model = ScriptedPilotModel::new(vec![PilotDecision {
            thought: "Send email".into(),
            status: PilotDecisionStatus::Continue,
            result: None,
            action: Some(PhoneAction {
                action: Some("tap".into()),
                label: Some("Send".into()),
                confirm_risky: true,
                ..Default::default()
            }),
        }]);
        let cfg_confirm = PilotConfig::new(
            "Send email",
            PilotProvider::OpenAiCompatible,
            "http://127.0.0.1:8080/v1",
            "gpt-4o",
        )
        .with_confirm_risky(true)
        .with_step_delay(Duration::ZERO);
        let report = VlmPilot::run(&client_req, &cfg_confirm, &send_model)
            .await
            .unwrap();
        assert!(
            matches!(report.outcome, PilotOutcome::PausedForApproval { .. }),
            "expected PausedForApproval when policy.require_human_approval=true, got {:?}",
            report.outcome
        );

        // 3. Cross-verb duplicate commit (`tap("Pay")` followed by `ax_press("Pay")`) MUST be
        //    blocked with `PILOT_DUPLICATE_COMMIT_BLOCKED`.
        let dup_backend = Arc::new(MockPhoneBackend::default());
        *dup_backend.ax_screen.lock().await =
            make_mock_screen("com.example.shop", &[("Pay", 400.0)]);
        let mut policy_dup = ControlPolicy::new(true, false);
        policy_dup.min_action_interval_ms = 0.0;
        let client_dup = PhoneClient::new(dup_backend, policy_dup)
            .with_runtime_dir(dir.path().join("dup-cross-verb-rt"));
        let cross_verb_model = ScriptedPilotModel::new(vec![
            PilotDecision {
                thought: "Tap Pay".into(),
                status: PilotDecisionStatus::Continue,
                result: None,
                action: Some(PhoneAction {
                    action: Some("tap".into()),
                    label: Some("Pay".into()),
                    confirm_risky: true,
                    ..Default::default()
                }),
            },
            PilotDecision {
                thought: "Retry Pay via ax_press".into(),
                status: PilotDecisionStatus::Continue,
                result: None,
                action: Some(PhoneAction {
                    action: Some("ax_press".into()),
                    label: Some("Pay".into()),
                    confirm_risky: true,
                    ..Default::default()
                }),
            },
        ]);
        let err = VlmPilot::run(&client_dup, &cfg_confirm, &cross_verb_model)
            .await
            .unwrap_err();
        assert_eq!(err.code(), "PILOT_DUPLICATE_COMMIT_BLOCKED");
    }

    #[tokio::test]
    async fn pilot_bounds_decide_with_remaining_max_duration() {
        struct SlowModel;
        #[async_trait]
        impl PilotModelClient for SlowModel {
            async fn decide(
                &self,
                _config: &PilotConfig,
                _input: &PilotModelInput,
                _api_key: Option<&ZeroizingSecret>,
            ) -> CoreResult<PilotDecision> {
                tokio::time::sleep(Duration::from_secs(5)).await;
                Ok(PilotDecision {
                    thought: "done".into(),
                    status: PilotDecisionStatus::Done,
                    result: None,
                    action: None,
                })
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let backend = Arc::new(MockPhoneBackend::default());
        let client = PhoneClient::new(backend, ControlPolicy::new(true, false))
            .with_runtime_dir(dir.path().to_path_buf());
        let mut cfg = PilotConfig::new(
            "Slow model timeout",
            PilotProvider::OpenAiCompatible,
            "http://127.0.0.1:8080/v1",
            "gpt-4o",
        )
        .with_step_delay(Duration::ZERO);
        cfg.max_duration = Duration::from_millis(80);

        let report = VlmPilot::run(&client, &cfg, &SlowModel).await.unwrap();
        assert_eq!(report.outcome, PilotOutcome::TimedOut);
    }
}

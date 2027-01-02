//! Platform-neutral safety & access-control policy.
//!
//! Includes:
//! - Read-only by default (`allow_control=false` unless explicitly enabled via `--allow-control` or env)
//! - Human takeover pause/resume (`PAUSED_BY_HUMAN`)
//! - Risky button label keyword gate (`APPROVAL_REQUIRED`) with `SAFE_LABEL` false-positive whitelist
//! - Messenger `Enter`-to-send guard (KakaoTalk, Telegram, Slack, LINE, Messages, Discord, WhatsApp)
//! - Composable `Allowlist` / `Denylist` regex policy rules
//! - Bounded `command_id` / `request_id` idempotency ring cache
//! - Minimum action interval rate limiter (`RATE_LIMITED`)
//! - Central `redact_for_logging()` scrubbing 15+ secret/PII patterns + redacted JSONL audit logging

use std::collections::{HashMap, VecDeque};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use agent_iphone_protocol::AxElement;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::error::{CoreError, CoreResult};

pub const CONTROL_ENV_VAR: &str = "AGENT_IPHONE_ALLOW_CONTROL";
pub const LEGACY_CONTROL_ENV_VAR: &str = "IPHONE_AGENT_ALLOW_CONTROL";
pub const REQUIRE_HUMAN_APPROVAL_ENV: &str = "AGENT_IPHONE_REQUIRE_HUMAN_APPROVAL";
pub const DEFAULT_IDEMPOTENCY_CACHE_CAPACITY: usize = 256;
pub const PAUSE_STATE_FILENAME: &str = "pause_state.json";

pub const MUTATING_ACTIONS: &[&str] = &[
    "tap",
    "double_tap",
    "long_press",
    "fill",
    "fill_secret",
    "swipe",
    "drag",
    "stroke",
    "strokes",
    "svg_path",
    "slider",
    "type_text",
    "press_key",
    "press_button",
    "home",
    "rotate",
    "launch_app",
    "terminate_app",
    "open_url",
    "install_app",
    "uninstall_app",
    "set_location",
    "clear_location",
    "set_appearance",
    "set_reduce_motion",
    "set_text_size",
    "push_file",
    "ax_press",
    "ax_action",
    "handle_alert",
    "clipboard_set",
    "set_clipboard",
    "pinch",
    "scroll",
    "dnd",
    "webview_eval",
];

pub const READ_ONLY_ACTIONS: &[&str] = &[
    "observe",
    "clipboard",
    "clipboard_get",
    "get_clipboard",
    "wait",
    "wait_auth",
    "wait_change",
    "wait_stable",
    "wait_ready",
    "control_lock_wait",
    "sleep",
    "status",
    "devices",
    "capabilities",
    "schema",
    "doctor",
    "list_devices",
    "list_apps",
    "apps",
    "pause",
    "resume",
    "pair_wifi",
    "pull_file",
    "ax_elements",
    "home_icons",
    "read",
    "find",
    "screenshot",
    "syslog",
    "record",
    "scripts",
    "script",
    "connect",
    "diagnose",
    "config",
];

/// Navigation-only escape keys allowed even when a capture-proof secure keypad is on screen.
pub const NAV_ESCAPE_KEYS: &[&str] = &["home", "back", "escape", "esc", "ac_home", "ac_back"];

/// False-positive safe labels that must NOT trigger `APPROVAL_REQUIRED` even if
/// they share substrings with risky keywords.
pub const DEFAULT_SAFE_LABELS: &[&str] = &[
    "검색어 지우기",
    "허용 안 함",
    "취소",
    "닫기",
    "아니오",
    "나중에",
    "건너뛰기",
    "뒤로",
    "삭제 취소",
    "결제 취소",
    "주문 취소",
    "이체 취소",
    "Clear",
    "Clear text",
    "Clear Search",
    "Cancel",
    "Dismiss",
    "Close",
    "Don't Allow",
    "Not Now",
    "No",
    "Skip",
    "Back",
];

pub const DEFAULT_RISKY_LABEL_KEYWORDS: &[&str] = &[
    "즉시결제",
    "분할결제",
    "정기결제",
    "리볼빙",
    "송금",
    "이체",
    "결제하기",
    "구매하기",
    "주문하기",
    "영구 삭제",
    "계정 삭제",
    "회원 탈퇴",
    "카드 해지",
    "공장 초기화",
    "기기 초기화",
    "모든 데이터 삭제",
    "Transfer",
    "Send Money",
    "Wire Money",
    "Pay Now",
    "Confirm Payment",
    "Place Order",
    "Purchase",
    "Delete Account",
    "Factory Reset",
    "Erase All",
];

/// URI schemes blocked by default on `open_url` to prevent prompt-injection call, SMS,
/// shortcut, payment, or script pivots.
pub const DEFAULT_BLOCKED_URI_SCHEMES: &[&str] = &[
    "tel",
    "telprompt",
    "facetime",
    "facetime-audio",
    "sms",
    "smsto",
    "mms",
    "intent",
    "shortcuts",
    "itms-services",
    "javascript",
    "data",
    "file",
    "supertoss",
    "kakaopay",
    "ispmobile",
    "shinhan-sr-ansimclick",
    "kb-acp",
    "liivbank",
    "mpocket.online.ansimclick",
    "wooripay",
    "nhallonepayansimclick",
    "samsungpay",
    "bitcoin",
    "ethereum",
];

/// URI schemes that are unconditionally forbidden even with `confirm_risky=true`.
const ALWAYS_BLOCKED_URI_SCHEMES: &[&str] = &["javascript", "data", "file", "itms-services"];

/// Call/SMS URI schemes that require explicit human confirmation (`APPROVAL_REQUIRED`)
/// unless `confirm_risky=true`.
const CALL_SMS_CONFIRM_SCHEMES: &[&str] = &[
    "tel",
    "telprompt",
    "facetime",
    "facetime-audio",
    "sms",
    "smsto",
    "mms",
];

fn extract_uri_scheme(raw: &str) -> Option<String> {
    let norm = crate::privacy::normalize_for_matching(raw);
    let cleaned: String = norm
        .chars()
        .filter(|c| !c.is_control() && !c.is_whitespace())
        .collect();
    let colon = cleaned.find(':')?;
    if colon == 0 {
        return None;
    }
    let scheme = &cleaned[..colon];
    if scheme
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
    {
        Some(scheme.to_ascii_lowercase())
    } else {
        None
    }
}

/// Return `true` when `uri` uses a scheme in [`DEFAULT_BLOCKED_URI_SCHEMES`].
pub fn is_blocked_uri_scheme(uri: &str) -> bool {
    let Some(scheme) = extract_uri_scheme(uri) else {
        return false;
    };
    DEFAULT_BLOCKED_URI_SCHEMES.contains(&scheme.as_str())
}

/// Messenger bundle prefixes subject to the `Enter`-to-send safety guard.
pub const MESSENGER_BUNDLE_PREFIXES: &[&str] = &[
    "com.iwilab.KakaoTalk",
    "ph.telegra.Telegraph",
    "org.telegram",
    "com.tinyspeck.chatlyio",
    "com.slack",
    "jp.naver.line",
    "com.apple.MobileSMS",
    "com.hammerandchisel.discord",
    "com.discord",
    "net.whatsapp.WhatsApp",
];

/// Messenger display names subject to the `Enter`-to-send safety guard.
pub const MESSENGER_APP_NAMES: &[&str] = &[
    "KakaoTalk",
    "카카오톡",
    "Telegram",
    "텔레그램",
    "Slack",
    "LINE",
    "라인",
    "Messages",
    "메시지",
    "Discord",
    "디스코드",
    "WhatsApp",
];

pub fn normalize_action_name(action: &str) -> &str {
    match action.trim() {
        "type" => "type_text",
        "key" => "press_key",
        "button" => "press_button",
        "launch" | "open_app" => "launch_app",
        "terminate" | "kill_app" => "terminate_app",
        "open_link" => "open_url",
        "set_slider" => "slider",
        "draw_path" | "polyline" => "stroke",
        "draw_paths" | "polylines" => "strokes",
        "draw_svg" => "svg_path",
        "get_clipboard" | "pbpaste" => "clipboard_get",
        "set_clipboard" | "pbcopy" => "clipboard_set",
        "alert" | "dismiss_alert" => "handle_alert",
        "ax_perform_action" | "ax" => "ax_action",
        other => other,
    }
}

pub fn env_control_enabled() -> bool {
    let raw = std::env::var(CONTROL_ENV_VAR)
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| std::env::var(LEGACY_CONTROL_ENV_VAR).ok())
        .unwrap_or_default();
    matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

pub fn env_require_human_approval() -> bool {
    let raw = std::env::var(REQUIRE_HUMAN_APPROVAL_ENV).unwrap_or_default();
    matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

/// Bounded ring cache of `command_id` / `request_id` keys preventing duplicate
/// execution of risky or mutating commands.
#[derive(Debug)]
pub struct IdempotencyRingCache {
    capacity: usize,
    order: VecDeque<String>,
    entries: HashMap<String, Value>,
}

impl Default for IdempotencyRingCache {
    fn default() -> Self {
        Self::new(DEFAULT_IDEMPOTENCY_CACHE_CAPACITY)
    }
}

impl IdempotencyRingCache {
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            capacity: cap,
            order: VecDeque::with_capacity(cap.min(1024)),
            entries: HashMap::with_capacity(cap.min(1024)),
        }
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.entries.get(key)
    }

    pub fn contains(&self, key: &str) -> bool {
        self.entries.contains_key(key)
    }

    pub fn insert(&mut self, key: impl Into<String>, value: Value) {
        let k = key.into();
        if let Some(existing) = self.entries.get_mut(&k) {
            *existing = value;
            return;
        }
        while self.order.len() >= self.capacity {
            if let Some(evicted) = self.order.pop_front() {
                self.entries.remove(&evicted);
            }
        }
        self.order.push_back(k.clone());
        self.entries.insert(k, value);
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn clear(&mut self) {
        self.order.clear();
        self.entries.clear();
    }
}

/// Allowlist / Denylist regex rule kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PolicyRuleKind {
    Allow,
    Deny,
}

/// A single composable regex policy rule.
#[derive(Debug, Clone)]
pub struct PolicyRule {
    pub kind: PolicyRuleKind,
    pub pattern: String,
    pub regex: Regex,
    pub reason: Option<String>,
}

impl PolicyRule {
    pub fn allow(pattern: &str, reason: Option<String>) -> CoreResult<Self> {
        let regex = Regex::new(pattern).map_err(|e| {
            CoreError::coded(
                "INVALID_POLICY_RULE",
                format!("bad allow regex {pattern:?}: {e}"),
            )
        })?;
        Ok(Self {
            kind: PolicyRuleKind::Allow,
            pattern: pattern.to_string(),
            regex,
            reason,
        })
    }

    pub fn deny(pattern: &str, reason: Option<String>) -> CoreResult<Self> {
        let regex = Regex::new(pattern).map_err(|e| {
            CoreError::coded(
                "INVALID_POLICY_RULE",
                format!("bad deny regex {pattern:?}: {e}"),
            )
        })?;
        Ok(Self {
            kind: PolicyRuleKind::Deny,
            pattern: pattern.to_string(),
            regex,
            reason,
        })
    }
}

/// Composable Allowlist / Denylist regex policy rule set.
///
/// Evaluation semantics:
/// 1. Any matching `Deny` rule immediately rejects (`DENIED_BY_POLICY_RULE`).
/// 2. If one or more `Allow` rules are configured, the subject must match at
///    least one `Allow` rule (`NOT_IN_POLICY_ALLOWLIST`).
#[derive(Debug, Clone, Default)]
pub struct PolicyRuleSet {
    pub allowlist: Vec<PolicyRule>,
    pub denylist: Vec<PolicyRule>,
}

impl PolicyRuleSet {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_allow_regex(&mut self, pattern: &str, reason: Option<String>) -> CoreResult<()> {
        self.allowlist.push(PolicyRule::allow(pattern, reason)?);
        Ok(())
    }

    pub fn add_deny_regex(&mut self, pattern: &str, reason: Option<String>) -> CoreResult<()> {
        self.denylist.push(PolicyRule::deny(pattern, reason)?);
        Ok(())
    }

    pub fn is_empty(&self) -> bool {
        self.allowlist.is_empty() && self.denylist.is_empty()
    }

    pub fn evaluate(&self, subject: &str) -> CoreResult<()> {
        for rule in &self.denylist {
            if rule.regex.is_match(subject) {
                let detail = rule
                    .reason
                    .clone()
                    .unwrap_or_else(|| format!("matched denylist regex {:?}", rule.pattern));
                return Err(CoreError::with_details(
                    "DENIED_BY_POLICY_RULE",
                    format!("Action {subject:?} denied by policy rule: {detail}"),
                    None,
                    serde_json::json!({
                        "subject": subject,
                        "pattern": rule.pattern,
                        "kind": "deny",
                    }),
                ));
            }
        }
        if !self.allowlist.is_empty() && !self.allowlist.iter().any(|r| r.regex.is_match(subject)) {
            return Err(CoreError::with_details(
                "NOT_IN_POLICY_ALLOWLIST",
                format!("Action {subject:?} is not permitted by configured allowlist policy."),
                None,
                serde_json::json!({
                    "subject": subject,
                    "kind": "allow",
                }),
            ));
        }
        Ok(())
    }
}

struct RedactionRule {
    name: &'static str,
    regex: Regex,
    replacement: &'static str,
}

fn redaction_rules() -> &'static [RedactionRule] {
    static RULES: OnceLock<Vec<RedactionRule>> = OnceLock::new();
    RULES.get_or_init(|| {
        let defs: &[(&'static str, &'static str, &'static str)] = &[
            // 1. Private key PEM blocks
            (
                "pem_private_key",
                r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
                "<redacted:private_key>",
            ),
            // 2. JWT tokens
            (
                "jwt",
                r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b",
                "<redacted:jwt>",
            ),
            // 3. Bearer tokens
            (
                "bearer_token",
                r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}",
                "Bearer <redacted:token>",
            ),
            // 4. GitHub PATs
            (
                "github_token",
                r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b|\bgithub_pat_[A-Za-z0-9_]{20,}\b",
                "<redacted:github_token>",
            ),
            // 5. Slack tokens
            (
                "slack_token",
                r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b",
                "<redacted:slack_token>",
            ),
            // 6. AWS Access Key IDs
            (
                "aws_access_key",
                r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b",
                "<redacted:aws_key>",
            ),
            // 7. Google API keys
            (
                "google_api_key",
                r"\bAIza[0-9A-Za-z_-]{30,}\b",
                "<redacted:google_api_key>",
            ),
            // 8. OpenAI / Anthropic / Stripe secret keys
            (
                "api_secret_key",
                r"\b(?:sk|pk)_(?:live|test)_[A-Za-z0-9]{16,}\b|\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}\b",
                "<redacted:api_key>",
            ),
            // 9. Korean Resident Registration Number (주민등록번호)
            (
                "kr_rrn",
                r"\b\d{6}-[1-4]\d{6}\b",
                "<redacted:kr_rrn>",
            ),
            // 10. Credit / debit card numbers (13-19 digits with spaces or dashes)
            (
                "payment_card",
                r"\b(?:\d{4}[-\s]?){3}\d{3,4}\b",
                "<redacted:card>",
            ),
            // 11. Korean bank account numbers (e.g., 110-123-456789, 1002-123-456789)
            (
                "kr_bank_account",
                r"\b\d{3,4}-\d{2,4}-\d{4,7}(?:-\d{1,2})?\b",
                "<redacted:account>",
            ),
            // 12. Email addresses
            (
                "email",
                r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
                "<redacted:email>",
            ),
            // 13. Korean & international phone numbers
            (
                "phone_number",
                r"(?:\+82[-\s]?10|\b01[016789])[-\s]?\d{3,4}[-\s]?\d{4}\b|\+\d{1,3}[-\s]?\(?\d{2,4}\)?[-\s]?\d{3,4}[-\s]?\d{4}\b",
                "<redacted:phone>",
            ),
            // 13a. Vault secret URIs (`op://...`, `bw://...`, `bw-totp://...`, `vault://...`) ->
            // opaque `[REDACTED:VAULT_URI]` so vault/item/field path structure never leaks.
            (
                "vault_handle_tag",
                r"(?i)<secret:(?:op|bw-totp|bw|vault)://[^>]+>",
                "[REDACTED:VAULT_URI]",
            ),
            (
                "vault_uri_quoted_double",
                r#"(?i)"(?:op|bw-totp|bw|vault)://[^"\r\n]+""#,
                r#""[REDACTED:VAULT_URI]""#,
            ),
            (
                "vault_uri_quoted_single",
                r"(?i)'(?:op|bw-totp|bw|vault)://[^'\r\n]+'",
                "'[REDACTED:VAULT_URI]'",
            ),
            (
                "vault_uri",
                r#"(?i)\b(?:op|bw-totp|bw|vault)://[^\s"'<>\]\)},;]+"#,
                "[REDACTED:VAULT_URI]",
            ),
            // 14a. Already-tagged opaque secret handles (`<secret:env://KEY>`) -> clean `<redacted:secret>`
            (
                "secret_handle_tag",
                r"<secret:[^>\s]+>",
                "<redacted:secret>",
            ),
            // 14. Key-value secret assignments (password=..., token:..., api_key=..., pin=..., session_key=...)
            (
                "kv_secret",
                r#"(?i)\b(password|passwd|pwd|secret|token|api_key|apikey|access_key|pin|passcode|session_key|approval_token|resume_token|pairing_code)\s*[:=]\s*["']?[^\s"',;}{]{3,}["']?"#,
                "$1=<redacted:secret>",
            ),
            // 15. OTP / verification codes in explicit auth context
            (
                "otp_code",
                r"(?i)(인증번호|보안코드|otp|verification code|passcode)[\s:]*\d{4,8}\b",
                "$1 <redacted:otp>",
            ),
        ];
        defs.iter()
            .map(|(name, pat, rep)| RedactionRule {
                name,
                regex: Regex::new(pat).expect("valid built-in redaction regex"),
                replacement: rep,
            })
            .collect()
    })
}

/// Scrub 15+ secret, token, payment card, bank account, RRN, email, phone, IBAN, SSN, and OTP
/// patterns from a log or diagnostic string.
pub fn redact_for_logging(input: &str) -> String {
    let mut out = input.to_string();
    for rule in redaction_rules() {
        if !rule.regex.is_match(&out) {
            continue;
        }
        match rule.name {
            "email" => {
                out = rule
                    .regex
                    .replace_all(&out, |caps: &regex::Captures<'_>| {
                        let m = caps.get(0).map(|m| m.as_str()).unwrap_or("");
                        if crate::privacy::is_false_positive_email_asset_filename(m) {
                            m.to_string()
                        } else {
                            rule.replacement.to_string()
                        }
                    })
                    .into_owned();
            }
            "payment_card" => {
                out = rule
                    .regex
                    .replace_all(&out, |caps: &regex::Captures<'_>| {
                        let m = caps.get(0).map(|m| m.as_str()).unwrap_or("");
                        let mut digits = m.bytes().filter(|b| b.is_ascii_digit());
                        let all_same = match digits.next() {
                            Some(first) => digits.all(|b| b == first),
                            None => true,
                        };
                        if all_same {
                            m.to_string()
                        } else {
                            rule.replacement.to_string()
                        }
                    })
                    .into_owned();
            }
            _ => {
                out = rule.regex.replace_all(&out, rule.replacement).into_owned();
            }
        }
    }
    let (redacted, _) = crate::privacy::redact_text_fast(&out, false);
    redacted
}

/// Scrub secrets, structured PII, and heuristic NER entities (person/organization/address)
/// from a string using [`crate::privacy::PrivacyRedactor`] and [`crate::ner::HeuristicNerEngine`].
pub fn redact_for_logging_with_ner(input: &str) -> String {
    let base = redact_for_logging(input);
    let ner = crate::ner::HeuristicNerEngine::new();
    let cfg = crate::privacy::PrivacyConfig::enabled_irreversible();
    let mut redactor = crate::privacy::PrivacyRedactor::new(cfg).with_ner_engine(ner);
    let (out, _) = redactor.redact_text_with_audit(&base, false);
    out
}

/// Recursively redact sensitive string fields and patterns in a JSON payload for logging.
pub fn redact_json_for_logging(value: &Value) -> Value {
    match value {
        Value::String(s) => Value::String(redact_for_logging(s)),
        Value::Array(arr) => Value::Array(arr.iter().map(redact_json_for_logging).collect()),
        Value::Object(map) => {
            let mut out = Map::with_capacity(map.len());
            for (k, v) in map {
                let kl = k.to_ascii_lowercase();
                if matches!(
                    kl.as_str(),
                    "password" | "passwd" | "secret" | "token" | "api_key" | "session_key" | "pin"
                ) {
                    out.insert(k.clone(), Value::String("<redacted:field>".into()));
                } else {
                    out.insert(k.clone(), redact_json_for_logging(v));
                }
            }
            Value::Object(out)
        }
        other => other.clone(),
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActionDecision {
    pub allowed: bool,
    pub action: String,
    pub reason: String,
    pub dry_run: bool,
}

/// Disk-persisted cross-process human takeover pause state (`0600` JSON file).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PauseStateRecord {
    pub paused: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    pub updated_at_ms: u64,
    pub process_pid: u32,
}

#[cfg(unix)]
fn set_pause_file_mode_0600(path: &Path) -> CoreResult<()> {
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(path, fs::Permissions::from_mode(0o600))?;
    Ok(())
}

#[cfg(not(unix))]
fn set_pause_file_mode_0600(_path: &Path) -> CoreResult<()> {
    Ok(())
}

fn write_pause_state_file(path: &Path, record: &PauseStateRecord) -> CoreResult<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp_name = format!(
        ".tmp-{}-{}.pause_state.json",
        std::process::id(),
        uuid::Uuid::new_v4().simple()
    );
    let tmp_path = path
        .parent()
        .map(|p| p.join(&tmp_name))
        .unwrap_or_else(|| PathBuf::from(&tmp_name));
    let payload = serde_json::to_vec_pretty(record)?;

    {
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut file = opts.open(&tmp_path)?;
        file.write_all(&payload)?;
        file.sync_all()?;
    }
    set_pause_file_mode_0600(&tmp_path)?;
    fs::rename(&tmp_path, path)?;
    set_pause_file_mode_0600(path)?;
    Ok(())
}

fn read_pause_state_file(path: &Path) -> Option<Result<PauseStateRecord, String>> {
    match fs::read(path) {
        Ok(bytes) => match serde_json::from_slice::<PauseStateRecord>(&bytes) {
            Ok(rec) => Some(Ok(rec)),
            Err(err) => Some(Err(format!("invalid JSON: {err}"))),
        },
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            if fs::symlink_metadata(path).is_ok() {
                Some(Err("dangling symlink pause state marker".to_string()))
            } else {
                None
            }
        }
        Err(err) => Some(Err(format!("read error: {err}"))),
    }
}

#[derive(Debug)]
struct PolicyRuntime {
    paused: bool,
    pause_reason: Option<String>,
    pause_state_path: Option<PathBuf>,
    last_action_at: Option<Instant>,
    idempotency: IdempotencyRingCache,
}

/// Thread-safe safety & access-control policy gate.
#[derive(Debug)]
pub struct ControlPolicy {
    pub allow_control: bool,
    pub dry_run: bool,
    pub require_approval_for_risky: bool,
    /// When `true`, LLM `confirm_risky: true` cannot self-authorize risky actions or `fill_secret`;
    /// only an out-of-band human `ApprovalCard` decision (`agent-iphone approve` or `serve-mirror`) unlocks execution.
    pub require_human_approval: bool,
    pub guard_messenger_enter: bool,
    pub max_text_length: usize,
    pub min_action_interval_ms: f64,
    pub max_swipe_duration_s: f64,
    pub safe_labels: Vec<String>,
    pub risky_label_keywords: Vec<String>,
    pub messenger_bundle_prefixes: Vec<String>,
    pub messenger_app_names: Vec<String>,
    pub rules: PolicyRuleSet,
    pub audit_log_path: Option<PathBuf>,
    runtime: Mutex<PolicyRuntime>,
}

impl Default for ControlPolicy {
    fn default() -> Self {
        Self::new(false, false)
    }
}

impl ControlPolicy {
    /// Return a cloned policy whose `allow_control` is monotonically clamped to
    /// `self.allow_control && requested_allow_control` (never escalating above `self`).
    pub fn with_allow_control_clamped(&self, requested_allow_control: bool) -> Self {
        let rt_snapshot = self.runtime.lock().ok().map(|rt| {
            (
                rt.paused,
                rt.pause_reason.clone(),
                rt.pause_state_path.clone(),
            )
        });
        let (paused, pause_reason, pause_state_path) = rt_snapshot.unwrap_or((false, None, None));
        Self {
            allow_control: self.allow_control && requested_allow_control,
            dry_run: self.dry_run,
            require_approval_for_risky: self.require_approval_for_risky,
            require_human_approval: self.require_human_approval,
            guard_messenger_enter: self.guard_messenger_enter,
            max_text_length: self.max_text_length,
            min_action_interval_ms: self.min_action_interval_ms,
            max_swipe_duration_s: self.max_swipe_duration_s,
            safe_labels: self.safe_labels.clone(),
            risky_label_keywords: self.risky_label_keywords.clone(),
            messenger_bundle_prefixes: self.messenger_bundle_prefixes.clone(),
            messenger_app_names: self.messenger_app_names.clone(),
            rules: self.rules.clone(),
            audit_log_path: self.audit_log_path.clone(),
            runtime: Mutex::new(PolicyRuntime {
                paused,
                pause_reason,
                pause_state_path,
                last_action_at: None,
                idempotency: IdempotencyRingCache::default(),
            }),
        }
    }
}

impl ControlPolicy {
    pub fn new(allow_control: bool, dry_run: bool) -> Self {
        Self {
            allow_control: allow_control || env_control_enabled(),
            dry_run,
            require_approval_for_risky: true,
            require_human_approval: env_require_human_approval(),
            guard_messenger_enter: true,
            max_text_length: 500,
            min_action_interval_ms: 50.0,
            max_swipe_duration_s: 5.0,
            safe_labels: DEFAULT_SAFE_LABELS
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            risky_label_keywords: DEFAULT_RISKY_LABEL_KEYWORDS
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            messenger_bundle_prefixes: MESSENGER_BUNDLE_PREFIXES
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            messenger_app_names: MESSENGER_APP_NAMES
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            rules: PolicyRuleSet::default(),
            audit_log_path: None,
            runtime: Mutex::new(PolicyRuntime {
                paused: false,
                pause_reason: None,
                pause_state_path: None,
                last_action_at: None,
                idempotency: IdempotencyRingCache::default(),
            }),
        }
    }

    /// Builder configuring cross-process `0600` disk persistence for pause state.
    pub fn with_pause_state_path(self, path: impl Into<PathBuf>) -> Self {
        self.set_pause_state_path(Some(path.into()));
        self
    }

    /// Clone this policy preserving all custom rules, blocklists, and pause-state path while
    /// updating `require_human_approval`.
    pub fn clone_with_require_human_approval(&self, enabled: bool) -> Self {
        let rt_guard = self.runtime.lock().unwrap_or_else(|e| e.into_inner());
        let cloned_rt = PolicyRuntime {
            paused: rt_guard.paused,
            pause_reason: rt_guard.pause_reason.clone(),
            pause_state_path: rt_guard.pause_state_path.clone(),
            last_action_at: rt_guard.last_action_at,
            idempotency: IdempotencyRingCache::default(),
        };
        drop(rt_guard);
        Self {
            allow_control: self.allow_control,
            dry_run: self.dry_run,
            require_approval_for_risky: self.require_approval_for_risky,
            require_human_approval: enabled,
            guard_messenger_enter: self.guard_messenger_enter,
            max_text_length: self.max_text_length,
            min_action_interval_ms: self.min_action_interval_ms,
            max_swipe_duration_s: self.max_swipe_duration_s,
            safe_labels: self.safe_labels.clone(),
            risky_label_keywords: self.risky_label_keywords.clone(),
            messenger_bundle_prefixes: self.messenger_bundle_prefixes.clone(),
            messenger_app_names: self.messenger_app_names.clone(),
            rules: self.rules.clone(),
            audit_log_path: self.audit_log_path.clone(),
            runtime: Mutex::new(cloned_rt),
        }
    }

    /// Clone this policy for a secondary fleet device: shares the parent's global
    /// `pause_state_path` (`<base>/pause_state.json`) and all safety rules while isolating
    /// per-device rate-limit (`last_action_at`) and idempotency caches so concurrent devices
    /// do not rate-limit each other.
    pub fn clone_for_fleet_device(&self) -> Self {
        let rt_guard = self.runtime.lock().unwrap_or_else(|e| e.into_inner());
        let cloned_rt = PolicyRuntime {
            paused: rt_guard.paused,
            pause_reason: rt_guard.pause_reason.clone(),
            pause_state_path: rt_guard.pause_state_path.clone(),
            last_action_at: None,
            idempotency: IdempotencyRingCache::default(),
        };
        drop(rt_guard);
        Self {
            allow_control: self.allow_control,
            dry_run: self.dry_run,
            require_approval_for_risky: self.require_approval_for_risky,
            require_human_approval: self.require_human_approval,
            guard_messenger_enter: self.guard_messenger_enter,
            max_text_length: self.max_text_length,
            min_action_interval_ms: self.min_action_interval_ms,
            max_swipe_duration_s: self.max_swipe_duration_s,
            safe_labels: self.safe_labels.clone(),
            risky_label_keywords: self.risky_label_keywords.clone(),
            messenger_bundle_prefixes: self.messenger_bundle_prefixes.clone(),
            messenger_app_names: self.messenger_app_names.clone(),
            rules: self.rules.clone(),
            audit_log_path: self.audit_log_path.clone(),
            runtime: Mutex::new(cloned_rt),
        }
    }

    /// Configure or clear the cross-process disk-persisted pause state file path.
    pub fn set_pause_state_path(&self, path: Option<PathBuf>) {
        let mut rt = self.runtime.lock().unwrap_or_else(|e| e.into_inner());
        let switched_from_previous_path =
            rt.pause_state_path.is_some() && rt.pause_state_path != path;
        rt.pause_state_path = path;
        if let Some(ref p) = rt.pause_state_path {
            match read_pause_state_file(p) {
                Some(Ok(rec)) => {
                    rt.paused = rec.paused;
                    rt.pause_reason = if rec.paused { rec.reason } else { None };
                }
                Some(Err(err_msg)) => {
                    rt.paused = true;
                    rt.pause_reason = Some(format!(
                        "pause state file unreadable/corrupted ({err_msg}); failing closed"
                    ));
                }
                None if switched_from_previous_path => {
                    rt.paused = false;
                    rt.pause_reason = None;
                }
                None => {}
            }
        }
    }

    /// Return the configured cross-process pause state file path, if any.
    pub fn with_require_human_approval(mut self, enabled: bool) -> Self {
        self.require_human_approval = enabled;
        self
    }

    pub fn pause_state_path(&self) -> Option<PathBuf> {
        self.runtime
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pause_state_path
            .clone()
    }

    pub fn set_paused(&self, paused: bool, reason: Option<String>) {
        let mut rt = self.runtime.lock().unwrap_or_else(|e| e.into_inner());
        rt.paused = paused;
        rt.pause_reason = if paused { reason.clone() } else { None };
        if let Some(ref path) = rt.pause_state_path {
            let record = PauseStateRecord {
                paused,
                reason: if paused { reason } else { None },
                updated_at_ms: crate::lifecycle::now_epoch_ms(),
                process_pid: std::process::id(),
            };
            if let Err(err) = write_pause_state_file(path, &record) {
                tracing::warn!(
                    path = %path.display(),
                    error = %err,
                    "failed to persist cross-process pause state"
                );
            }
        }
    }

    pub fn is_paused(&self) -> (bool, Option<String>) {
        let mut rt = self.runtime.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref path) = rt.pause_state_path {
            match read_pause_state_file(path) {
                Some(Ok(rec)) => {
                    rt.paused = rec.paused;
                    rt.pause_reason = if rec.paused { rec.reason } else { None };
                    return (rt.paused, rt.pause_reason.clone());
                }
                Some(Err(err_msg)) => {
                    return (
                        true,
                        Some(format!(
                            "pause state file unreadable/corrupted ({err_msg}); failing closed"
                        )),
                    );
                }
                None => {}
            }
        }
        (rt.paused, rt.pause_reason.clone())
    }

    /// Read the cross-process disk `pause_state.json` state if the file exists.
    ///
    /// Returns:
    /// - `None` if no disk pause-state file is configured or present yet.
    /// - `Some(false)` if disk explicitly records `paused == false`.
    /// - `Some(true)` if disk records `paused == true` or is corrupted/unreadable (fail-closed).
    pub fn read_disk_pause_state(&self) -> Option<bool> {
        let mut rt = self.runtime.lock().unwrap_or_else(|e| e.into_inner());
        let path = rt.pause_state_path.as_ref()?;
        match read_pause_state_file(path) {
            Some(Ok(rec)) => {
                rt.paused = rec.paused;
                rt.pause_reason = if rec.paused { rec.reason } else { None };
                Some(rec.paused)
            }
            Some(Err(_)) => Some(true),
            None => None,
        }
    }

    /// Look up a cached result by `command_id` / `request_id` in the bounded idempotency ring cache.
    pub fn lookup_idempotent(&self, command_id: &str) -> Option<Value> {
        let rt = self.runtime.lock().unwrap_or_else(|e| e.into_inner());
        rt.idempotency.get(command_id).cloned()
    }

    /// Record a completed command result in the bounded idempotency ring cache.
    pub fn record_idempotent(&self, command_id: impl Into<String>, outcome: Value) {
        let mut rt = self.runtime.lock().unwrap_or_else(|e| e.into_inner());
        rt.idempotency.insert(command_id, outcome);
    }

    /// Returns `true` if `label` matches the `SAFE_LABEL` false-positive whitelist
    /// (normalized with NFKC + zero-width stripping).
    pub fn is_safe_label(&self, label: &str) -> bool {
        let trimmed = crate::privacy::normalize_for_matching(label)
            .trim()
            .to_lowercase();
        if trimmed.is_empty() {
            return false;
        }
        self.safe_labels.iter().any(|safe| {
            trimmed
                == crate::privacy::normalize_for_matching(safe)
                    .trim()
                    .to_lowercase()
        })
    }

    /// Returns `true` when `text` matches a sensitive credential/auth/payment surface
    /// that should trigger fail-closed Privacy Curtain masking.
    pub fn is_sensitive_screen_text(&self, text: &str) -> bool {
        crate::privacy::is_sensitive_surface_text(text)
    }

    /// Returns `true` when any AX element on screen represents a secure/password/OTP field.
    pub fn has_secure_ax_element(&self, elements: &[AxElement]) -> bool {
        elements.iter().any(crate::privacy::is_secure_ax_element)
    }

    /// Reject dangerous or prompt-injected URI schemes on `open_url`.
    pub fn check_uri_scheme(&self, uri: &str, confirm_risky: bool) -> CoreResult<()> {
        let Some(scheme) = extract_uri_scheme(uri) else {
            return Ok(());
        };
        if ALWAYS_BLOCKED_URI_SCHEMES.contains(&scheme.as_str()) {
            self.record_audit(
                "open_url",
                &serde_json::json!({ "scheme": scheme }),
                &ActionDecision {
                    allowed: false,
                    action: "open_url".into(),
                    reason: "BLOCKED_URI_SCHEME".into(),
                    dry_run: self.dry_run,
                },
            );
            return Err(CoreError::with_details(
                "BLOCKED_URI_SCHEME",
                format!("URI scheme {scheme:?} is unconditionally blocked for safety."),
                Some("Use an explicit https:// URL instead.".into()),
                serde_json::json!({ "scheme": scheme, "always_blocked": true }),
            ));
        }
        if !confirm_risky && CALL_SMS_CONFIRM_SCHEMES.contains(&scheme.as_str()) {
            self.record_audit(
                "open_url",
                &serde_json::json!({ "scheme": scheme }),
                &ActionDecision {
                    allowed: false,
                    action: "open_url".into(),
                    reason: "APPROVAL_REQUIRED:call_or_sms_scheme".into(),
                    dry_run: self.dry_run,
                },
            );
            return Err(CoreError::with_details(
                "APPROVAL_REQUIRED",
                format!(
                    "Call/SMS URI scheme {scheme:?} requires explicit confirmation. Pass confirm_risky=true after owner approval."
                ),
                Some("Re-invoke with confirm_risky=true after explicit human confirmation.".into()),
                serde_json::json!({ "scheme": scheme, "guard": "call_scheme" }),
            ));
        }
        if !confirm_risky && DEFAULT_BLOCKED_URI_SCHEMES.contains(&scheme.as_str()) {
            self.record_audit(
                "open_url",
                &serde_json::json!({ "scheme": scheme }),
                &ActionDecision {
                    allowed: false,
                    action: "open_url".into(),
                    reason: "BLOCKED_URI_SCHEME".into(),
                    dry_run: self.dry_run,
                },
            );
            return Err(CoreError::with_details(
                "BLOCKED_URI_SCHEME",
                format!(
                    "URI scheme {scheme:?} is blocked by default to prevent payment/shortcut/intent pivots. Pass confirm_risky=true after explicit owner approval."
                ),
                Some("Re-invoke with confirm_risky=true after explicit human confirmation.".into()),
                serde_json::json!({ "scheme": scheme }),
            ));
        }
        Ok(())
    }

    /// Returns `true` if the action + params represent a navigation-only escape (`home`, `back`, `escape`).
    pub fn is_nav_escape_action(action: &str, params: &Value) -> bool {
        match action {
            "home" => true,
            "press_button" => params
                .get("button")
                .and_then(Value::as_str)
                .map(|s| s.trim().to_ascii_lowercase())
                .is_some_and(|b| b == "home"),
            "press_key" => params
                .get("key")
                .and_then(Value::as_str)
                .map(|s| s.trim().to_ascii_lowercase())
                .is_some_and(|k| NAV_ESCAPE_KEYS.contains(&k.as_str())),
            _ => false,
        }
    }

    /// Returns `true` if `bundle_id` or `app_name` belongs to a guarded messenger app.
    pub fn is_messenger_app(&self, bundle_id: Option<&str>, app_name: Option<&str>) -> bool {
        if let Some(bid) = bundle_id.map(str::trim).filter(|s| !s.is_empty()) {
            let lower = bid.to_ascii_lowercase();
            if self
                .messenger_bundle_prefixes
                .iter()
                .any(|p| lower.starts_with(&p.to_ascii_lowercase()))
            {
                return true;
            }
        }
        if let Some(name) = app_name.map(str::trim).filter(|s| !s.is_empty()) {
            let lower = name.to_lowercase();
            if self
                .messenger_app_names
                .iter()
                .any(|n| lower == n.trim().to_lowercase())
            {
                return true;
            }
        }
        false
    }

    /// Guard against accidental `Enter`/`Return` message sending in messenger apps.
    pub fn check_messenger_enter_guard(
        &self,
        action: &str,
        params: &Value,
        foreground_bundle_id: Option<&str>,
        confirm_risky: bool,
    ) -> CoreResult<()> {
        if !self.guard_messenger_enter || confirm_risky {
            return Ok(());
        }
        let app_name = params.get("app_name").and_then(Value::as_str);
        if !self.is_messenger_app(foreground_bundle_id, app_name) {
            return Ok(());
        }
        let is_enter_key = action == "press_key"
            && params
                .get("key")
                .and_then(Value::as_str)
                .map(|s| s.trim().to_ascii_lowercase())
                .is_some_and(|k| matches!(k.as_str(), "enter" | "return" | "kp_enter"));
        let is_submit_type = matches!(action, "type_text" | "fill" | "fill_secret")
            && (params
                .get("submit")
                .and_then(Value::as_bool)
                .unwrap_or(false)
                || params
                    .get("text")
                    .and_then(Value::as_str)
                    .is_some_and(|t| t.contains('\n') || t.contains('\r')));

        if is_enter_key || is_submit_type {
            self.record_audit(
                action,
                params,
                &ActionDecision {
                    allowed: false,
                    action: action.to_string(),
                    reason: "APPROVAL_REQUIRED:messenger_enter_to_send".into(),
                    dry_run: self.dry_run,
                },
            );
            return Err(CoreError::with_details(
                "APPROVAL_REQUIRED",
                format!(
                    "Messenger Enter-to-send guard blocked {action:?} in {:?}. Pass confirm_risky=true after explicit owner approval.",
                    foreground_bundle_id.or(app_name).unwrap_or("messenger")
                ),
                Some("Pass confirm_risky=true to send messages in messenger apps.".into()),
                serde_json::json!({
                    "action": action,
                    "foreground_bundle_id": foreground_bundle_id,
                    "guard": "messenger_enter_to_send",
                }),
            ));
        }
        Ok(())
    }

    pub fn check_target_label_risk(
        &self,
        target_label: Option<&str>,
        confirm_risky: bool,
    ) -> CoreResult<()> {
        if !self.require_approval_for_risky || confirm_risky {
            return Ok(());
        }
        let Some(lbl) = target_label else {
            return Ok(());
        };
        if self.is_safe_label(lbl) {
            return Ok(());
        }
        let lowered = crate::privacy::normalize_for_matching(lbl).to_lowercase();
        for kw in &self.risky_label_keywords {
            if lowered.contains(&crate::privacy::normalize_for_matching(kw).to_lowercase()) {
                let err = CoreError::with_details(
                    "APPROVAL_REQUIRED",
                    format!(
                        "Target label {lbl:?} matched high-risk keyword {kw:?}. Re-invoke with confirm_risky=true after explicit owner approval."
                    ),
                    None,
                    serde_json::json!({
                        "target_label": lbl,
                        "matched_keyword": kw,
                    }),
                );
                self.record_audit(
                    "risk_gate",
                    &serde_json::json!({"target_label": lbl}),
                    &ActionDecision {
                        allowed: false,
                        action: "risk_gate".into(),
                        reason: "APPROVAL_REQUIRED".into(),
                        dry_run: self.dry_run,
                    },
                );
                return Err(err);
            }
        }
        Ok(())
    }

    pub fn check_action(
        &self,
        raw_action: &str,
        params: &Value,
        foreground_bundle_id: Option<&str>,
        confirm_risky: bool,
        bypass_rate_limit: bool,
    ) -> CoreResult<ActionDecision> {
        let action = normalize_action_name(raw_action);
        if READ_ONLY_ACTIONS.contains(&action) {
            let decision = ActionDecision {
                allowed: true,
                action: action.to_string(),
                reason: "read_only_allowed".to_string(),
                dry_run: self.dry_run,
            };
            self.record_audit(action, params, &decision);
            return Ok(decision);
        }
        if !MUTATING_ACTIONS.contains(&action) {
            return Err(CoreError::with_details(
                "UNKNOWN_ACTION",
                format!("Unsupported action: {action:?}"),
                None,
                serde_json::json!({ "allowed_actions": MUTATING_ACTIONS }),
            ));
        }

        let (paused, pause_reason) = self.is_paused();
        if paused {
            let suffix = pause_reason
                .as_deref()
                .map(|r| format!(" ({r})"))
                .unwrap_or_default();
            return Err(CoreError::with_details(
                "PAUSED_BY_HUMAN",
                format!(
                    "Agent control is paused for human takeover{suffix}. Only a local human operator CLI can resume control."
                ),
                Some("Run `agent-iphone resume` (or `agent-iphone stop --clear`) from a local terminal to resume.".into()),
                serde_json::json!({ "action": action, "pause_reason": pause_reason }),
            ));
        }
        if !self.allow_control {
            return Err(CoreError::with_details(
                "CONTROL_DISABLED",
                format!(
                    "Action {action:?} blocked: running in read-only mode. Pass --allow-control or set {CONTROL_ENV_VAR}=1."
                ),
                None,
                serde_json::json!({ "action": action, "env_var": CONTROL_ENV_VAR }),
            ));
        }

        // Composable Allowlist / Denylist regex policy rules
        if !self.rules.is_empty() {
            let subject = match foreground_bundle_id {
                Some(b) if !b.trim().is_empty() => format!("{action}:{b}"),
                _ => action.to_string(),
            };
            self.rules.evaluate(&subject)?;
        }

        self.check_messenger_enter_guard(action, params, foreground_bundle_id, confirm_risky)?;
        if action == "open_url" {
            if let Some(uri) = params
                .get("url")
                .or_else(|| params.get("uri"))
                .or_else(|| params.get("text"))
                .and_then(Value::as_str)
            {
                self.check_uri_scheme(uri, confirm_risky)?;
            }
        }
        self.validate_params(action, params)?;

        if !bypass_rate_limit && self.min_action_interval_ms > 0.0 {
            let mut rt = self.runtime.lock().unwrap_or_else(|e| e.into_inner());
            let now = Instant::now();
            if let Some(prev) = rt.last_action_at {
                let elapsed_ms = now.duration_since(prev).as_secs_f64() * 1000.0;
                if elapsed_ms < self.min_action_interval_ms {
                    return Err(CoreError::with_details(
                        "RATE_LIMITED",
                        format!(
                            "Actions too fast ({elapsed_ms:.1}ms < {:.1}ms minimum interval).",
                            self.min_action_interval_ms
                        ),
                        None,
                        serde_json::json!({
                            "elapsed_ms": elapsed_ms,
                            "min_action_interval_ms": self.min_action_interval_ms,
                        }),
                    ));
                }
            }
            rt.last_action_at = Some(now);
        }

        let decision = ActionDecision {
            allowed: true,
            action: action.to_string(),
            reason: if self.dry_run {
                "dry_run_allowed"
            } else {
                "control_explicitly_enabled"
            }
            .to_string(),
            dry_run: self.dry_run,
        };
        self.record_audit(action, params, &decision);
        Ok(decision)
    }

    fn validate_params(&self, action: &str, params: &Value) -> CoreResult<()> {
        match action {
            "type_text" | "fill" => {
                let text = params
                    .get("text")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        CoreError::coded(
                            "INVALID_PARAMS",
                            format!("{action} requires a non-empty 'text' string."),
                        )
                    })?;
                if text.chars().count() > self.max_text_length {
                    return Err(CoreError::coded(
                        "TEXT_TOO_LONG",
                        format!(
                            "text length {} exceeds max_text_length={}.",
                            text.chars().count(),
                            self.max_text_length
                        ),
                    ));
                }
            }
            "press_button" => {
                let btn = params.get("button").and_then(Value::as_str).unwrap_or("");
                agent_iphone_protocol::HardwareButton::parse(btn)
                    .map_err(|e| CoreError::coded("INVALID_BUTTON", e.to_string()))?;
            }
            "press_key" => {
                let key = params.get("key").and_then(Value::as_str).unwrap_or("");
                agent_iphone_protocol::parse_key_combo(key)
                    .map_err(|e| CoreError::coded("INVALID_KEY", e.to_string()))?;
                if let Some(count) = params.get("count").and_then(Value::as_u64) {
                    if !(1..=50).contains(&count) {
                        return Err(CoreError::coded(
                            "INVALID_PARAMS",
                            format!("key count must be 1..50, got {count}."),
                        ));
                    }
                }
            }
            "swipe" | "drag" | "scroll" | "stroke" | "strokes" | "svg_path" => {
                if let Some(dur) = params.get("duration").and_then(Value::as_f64) {
                    let max_dur = if matches!(action, "strokes" | "svg_path") {
                        self.max_swipe_duration_s.max(60.0)
                    } else {
                        self.max_swipe_duration_s
                    };
                    if !(0.01..=max_dur).contains(&dur) {
                        return Err(CoreError::coded(
                            "INVALID_PARAMS",
                            format!("duration must be between 0.01 and {max_dur}s, got {dur}."),
                        ));
                    }
                }
            }
            "launch_app" | "terminate_app" => {
                let bid = params
                    .get("bundle_id")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .unwrap_or("");
                if bid.is_empty() {
                    return Err(CoreError::coded(
                        "INVALID_PARAMS",
                        format!("{action} requires a non-empty 'bundle_id'."),
                    ));
                }
            }
            "webview_eval" => {
                let expr = params
                    .get("text")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .unwrap_or("");
                if expr.is_empty() {
                    return Err(CoreError::coded(
                        "INVALID_PARAMS",
                        "webview_eval requires a non-empty JavaScript expression in 'text'.",
                    ));
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn record_audit(&self, action: &str, params: &Value, decision: &ActionDecision) {
        let Some(ref path) = self.audit_log_path else {
            return;
        };
        let mut safe_params = redact_json_for_logging(params)
            .as_object()
            .cloned()
            .unwrap_or_else(Map::new);
        if let Some(Value::String(s)) = safe_params.get("text") {
            let n = s.len();
            safe_params.insert("text".into(), Value::String(format!("<redacted len={n}>")));
        }
        if let Some(Value::Array(arr)) = safe_params.get("labels") {
            let n = arr.len();
            safe_params.insert(
                "labels".into(),
                Value::String(format!("<redacted count={n}>")),
            );
        }
        let line = serde_json::json!({
            "ts": chrono::Utc::now().to_rfc3339(),
            "action": action,
            "allowed": decision.allowed,
            "reason": decision.reason,
            "dry_run": decision.dry_run,
            "params": safe_params,
        });
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let mut opts = OpenOptions::new();
        opts.create(true).append(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        if let Ok(mut f) = opts.open(path) {
            let _ = writeln!(f, "{line}");
            let _ = set_pause_file_mode_0600(path);
        }
    }
}

/// Minimum number of single-digit (`0`–`9`) hidden/secure AX keys that trigger
/// capture-proof secure keypad refusal (`HIDDEN_KEYPAD_BLOCKED`).
pub const HIDDEN_KEYPAD_MIN_DIGITS: usize = 9;

/// Structured inspection report for capture-proof hidden secure keypad detection (`#2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HiddenKeypadDetection {
    pub detected: bool,
    pub matched_digit_count: usize,
    pub distinct_digits: Vec<char>,
    pub matched_element_ids: Vec<String>,
    pub reason: String,
}

fn is_single_ascii_digit(raw: &str) -> Option<char> {
    let trimmed = raw.trim();
    let mut chars = trimmed.chars();
    let ch = chars.next()?;
    if chars.next().is_none() && ch.is_ascii_digit() {
        Some(ch)
    } else {
        None
    }
}

fn has_hidden_or_secure_keypad_trait(el: &AxElement) -> bool {
    const MARKER_TRAITS: &[&str] = &[
        "not_in_screenshot",
        "not-in-screenshot",
        "notinscreenshot",
        "secure_keypad",
        "secure-keypad",
        "securekeypad",
        "passcode_key",
        "passcode-key",
        "capture_protected",
        "hidden_from_capture",
        "not_visible_in_screenshot",
        "secure_text",
        "secure",
    ];

    if el.traits.iter().any(|t| {
        let lower = t.trim().to_ascii_lowercase();
        MARKER_TRAITS
            .iter()
            .any(|m| lower == *m || lower.contains(m))
    }) {
        return true;
    }

    if let Some(raw) = &el.raw {
        for key in [
            "not_in_screenshot",
            "notInScreenshot",
            "secure_keypad",
            "secureKeypad",
            "hidden_in_screenshot",
            "capture_protected",
        ] {
            if raw.get(key).and_then(Value::as_bool).unwrap_or(false) {
                return true;
            }
        }
    }

    let role_lower = el.role.trim().to_ascii_lowercase();
    role_lower.contains("secure") || role_lower.contains("passcode")
}

/// Inspect AX elements for a capture-proof hidden secure numeric keypad (`#2`).
///
/// Detects `>= 9` single-digit (`0`–`9`) AX keys carrying `not_in_screenshot` or
/// secure-keypad traits (e.g., iOS passcode / banking secure PIN pads hidden from
/// screen capture).
pub fn inspect_hidden_secure_keypad(elements: &[AxElement]) -> HiddenKeypadDetection {
    let mut matched_element_ids = Vec::new();
    let mut distinct_digits = Vec::new();

    for el in elements {
        let digit = el
            .label
            .as_deref()
            .and_then(is_single_ascii_digit)
            .or_else(|| el.value.as_deref().and_then(is_single_ascii_digit));
        let Some(d) = digit else {
            continue;
        };
        if !has_hidden_or_secure_keypad_trait(el) {
            continue;
        }
        matched_element_ids.push(el.id.clone());
        if !distinct_digits.contains(&d) {
            distinct_digits.push(d);
        }
    }
    distinct_digits.sort_unstable();

    let matched_digit_count = matched_element_ids.len();
    let detected = matched_digit_count >= HIDDEN_KEYPAD_MIN_DIGITS;
    let reason = if detected {
        format!(
            "Detected capture-proof hidden secure keypad ({matched_digit_count} hidden single-digit AX keys)."
        )
    } else {
        "no_hidden_secure_keypad".to_string()
    };

    HiddenKeypadDetection {
        detected,
        matched_digit_count,
        distinct_digits,
        matched_element_ids,
        reason,
    }
}

/// Gate rejecting automation when a capture-proof hidden secure keypad is present (`#2`).
///
/// Returns `Err(CoreError)` with error code `HIDDEN_KEYPAD_BLOCKED` when `>= 9` single-digit
/// (`0`–`9`) AX keys are marked `not_in_screenshot` or have secure-keypad traits.
pub fn detect_hidden_secure_keypad(elements: &[AxElement]) -> CoreResult<()> {
    let report = inspect_hidden_secure_keypad(elements);
    if report.detected {
        return Err(CoreError::with_details(
            "HIDDEN_KEYPAD_BLOCKED",
            format!(
                "Refusing automation on capture-proof hidden secure keypad ({} hidden digit keys detected).",
                report.matched_digit_count
            ),
            Some("Hand off to human operator for secure PIN/passcode entry.".into()),
            serde_json::json!({
                "matched_digit_count": report.matched_digit_count,
                "distinct_digits": report.distinct_digits,
                "matched_element_ids": report.matched_element_ids,
            }),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enforces_read_only_pause_and_risky_labels() {
        let ro = ControlPolicy::new(false, false);
        assert!(
            ro.check_action("observe", &Value::Null, None, false, true)
                .is_ok()
        );
        assert_eq!(
            ro.check_action("tap", &Value::Null, None, false, true)
                .unwrap_err()
                .code(),
            "CONTROL_DISABLED"
        );

        let rw = ControlPolicy::new(true, false);
        // Financial/wallet apps are NOT arbitrarily blocked when control is enabled.
        assert!(
            rw.check_action("tap", &Value::Null, Some("com.apple.Passbook"), false, true)
                .is_ok()
        );
        assert!(
            rw.check_action(
                "tap",
                &Value::Null,
                Some("com.kakaobank.channel"),
                false,
                true
            )
            .is_ok()
        );

        assert_eq!(
            rw.check_target_label_risk(Some("즉시결제"), false)
                .unwrap_err()
                .code(),
            "APPROVAL_REQUIRED"
        );
        assert!(rw.check_target_label_risk(Some("즉시결제"), true).is_ok());

        rw.set_paused(true, Some("human PIN".into()));
        assert_eq!(
            rw.check_action("tap", &Value::Null, None, false, true)
                .unwrap_err()
                .code(),
            "PAUSED_BY_HUMAN"
        );
    }

    #[test]
    fn safe_label_whitelist_nav_escape_and_messenger_guard() {
        let policy = ControlPolicy::new(true, false);

        // SAFE_LABEL whitelist prevents false positives
        assert!(
            policy
                .check_target_label_risk(Some("검색어 지우기"), false)
                .is_ok()
        );
        assert!(
            policy
                .check_target_label_risk(Some("허용 안 함"), false)
                .is_ok()
        );
        assert!(policy.check_target_label_risk(Some("취소"), false).is_ok());
        assert!(policy.check_target_label_risk(Some("닫기"), false).is_ok());

        // Navigation escape keys & actions in financial apps are permitted
        assert!(ControlPolicy::is_nav_escape_action("home", &Value::Null));
        assert!(ControlPolicy::is_nav_escape_action(
            "press_key",
            &serde_json::json!({ "key": "escape" }),
        ));
        assert!(
            policy
                .check_action(
                    "tap",
                    &Value::Null,
                    Some("com.kakaobank.channel"),
                    false,
                    true
                )
                .is_ok()
        );

        // Messenger Enter-to-send guard
        assert_eq!(
            policy
                .check_action(
                    "press_key",
                    &serde_json::json!({ "key": "enter" }),
                    Some("com.iwilab.KakaoTalk"),
                    false,
                    true
                )
                .unwrap_err()
                .code(),
            "APPROVAL_REQUIRED"
        );
        assert!(
            policy
                .check_action(
                    "press_key",
                    &serde_json::json!({ "key": "enter" }),
                    Some("com.iwilab.KakaoTalk"),
                    true,
                    true
                )
                .is_ok()
        );
    }

    #[test]
    fn composable_allowlist_denylist_idempotency_and_central_redactor() {
        let mut policy = ControlPolicy::new(true, false);
        policy
            .rules
            .add_allow_regex(r"^(tap|home)(:.*)?$", None)
            .unwrap();
        policy
            .rules
            .add_deny_regex(r":com\.forbidden\.", Some("forbidden app".into()))
            .unwrap();

        assert!(
            policy
                .check_action(
                    "tap",
                    &Value::Null,
                    Some("com.apple.Preferences"),
                    false,
                    true
                )
                .is_ok()
        );
        assert_eq!(
            policy
                .check_action("swipe", &Value::Null, None, false, true)
                .unwrap_err()
                .code(),
            "NOT_IN_POLICY_ALLOWLIST"
        );
        assert_eq!(
            policy
                .check_action("tap", &Value::Null, Some("com.forbidden.app"), false, true)
                .unwrap_err()
                .code(),
            "DENIED_BY_POLICY_RULE"
        );

        // Idempotency ring cache
        let mut ring = IdempotencyRingCache::new(2);
        ring.insert("cmd-1", serde_json::json!({"ok": true, "n": 1}));
        ring.insert("cmd-2", serde_json::json!({"ok": true, "n": 2}));
        ring.insert("cmd-3", serde_json::json!({"ok": true, "n": 3}));
        assert!(!ring.contains("cmd-1"));
        assert!(ring.contains("cmd-2"));
        assert!(ring.contains("cmd-3"));

        // Central redactor scrubs secrets, tokens, cards, accounts, RRN, email, phone, OTP
        let sample = "Bearer abcdef1234567890 sk-proj-abcdef1234567890123456 4111-2222-3333-4444 900101-1234567 110-123-456789 alice@example.com 010-1234-5678 password=hunter2 인증번호 482910";
        let scrubbed = redact_for_logging(sample);
        assert!(!scrubbed.contains("abcdef1234567890"));
        assert!(!scrubbed.contains("4111-2222"));
        assert!(!scrubbed.contains("900101-1234567"));
        assert!(!scrubbed.contains("110-123-456789"));
        assert!(!scrubbed.contains("alice@example.com"));
        assert!(!scrubbed.contains("010-1234-5678"));
        assert!(!scrubbed.contains("hunter2"));
        assert!(!scrubbed.contains("482910"));
    }

    fn make_ax_digit(id: &str, digit: &str, traits: Vec<&str>) -> AxElement {
        AxElement {
            id: id.to_string(),
            role: "button".to_string(),
            label: Some(digit.to_string()),
            value: None,
            identifier: None,
            hint: None,
            frame: None,
            traits: traits.into_iter().map(String::from).collect(),
            enabled: true,
            selected: false,
            focused: false,
            parent: None,
            depth: 1,
            pid: 1,
            app_pid: None,
            on_screen: true,
            raw: None,
            key: None,
        }
    }

    #[test]
    fn detects_hidden_secure_keypad_and_ignores_normal_calculator() {
        // Normal calculator keys (no hidden/secure trait) must NOT trigger
        let calc_keys: Vec<AxElement> = (0..=9)
            .map(|d| make_ax_digit(&format!("calc-{d}"), &d.to_string(), vec!["button"]))
            .collect();
        assert!(detect_hidden_secure_keypad(&calc_keys).is_ok());

        // 8 hidden keys (< 9 threshold) does not trigger
        let eight_hidden: Vec<AxElement> = (1..=8)
            .map(|d| {
                make_ax_digit(
                    &format!("pin-{d}"),
                    &d.to_string(),
                    vec!["keyboard_key", "not_in_screenshot"],
                )
            })
            .collect();
        assert!(detect_hidden_secure_keypad(&eight_hidden).is_ok());

        // 9+ hidden single-digit keys triggers HIDDEN_KEYPAD_BLOCKED
        let nine_hidden: Vec<AxElement> = (0..=9)
            .map(|d| {
                make_ax_digit(
                    &format!("pin-{d}"),
                    &d.to_string(),
                    vec!["not_in_screenshot", "secure_keypad"],
                )
            })
            .collect();
        let err = detect_hidden_secure_keypad(&nine_hidden).unwrap_err();
        assert_eq!(err.code(), "HIDDEN_KEYPAD_BLOCKED");
    }

    #[test]
    fn disk_persisted_pause_state_shares_across_instances_and_fails_closed() {
        let tmp = tempfile::tempdir().unwrap();
        let pause_path = tmp.path().join(PAUSE_STATE_FILENAME);

        let p1 = ControlPolicy::new(true, false).with_pause_state_path(&pause_path);
        let p2 = ControlPolicy::new(true, false).with_pause_state_path(&pause_path);

        assert_eq!(p1.is_paused(), (false, None));
        assert_eq!(p2.is_paused(), (false, None));

        // Pausing in process/instance 1 immediately pauses instance 2 via 0600 JSON file
        p1.set_paused(true, Some("human takeover".into()));
        assert!(pause_path.exists());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&pause_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }
        assert_eq!(p2.is_paused(), (true, Some("human takeover".into())));

        let err = p2
            .check_action(
                "tap",
                &serde_json::json!({"x": 10, "y": 10}),
                None,
                false,
                false,
            )
            .unwrap_err();
        assert_eq!(err.code(), "PAUSED_BY_HUMAN");
        let msg = err.to_string();
        assert!(!msg.contains("Call resume to continue"));
        assert!(msg.contains("local human operator CLI"));

        // Unpausing in instance 2 clears instance 1
        p2.set_paused(false, None);
        assert_eq!(p1.is_paused(), (false, None));

        // Corrupted pause_state.json fails closed
        std::fs::write(&pause_path, b"{not-valid-json").unwrap();
        let (paused, reason) = p1.is_paused();
        assert!(paused);
        assert!(reason.unwrap().contains("failing closed"));

        #[cfg(unix)]
        {
            std::fs::remove_file(&pause_path).unwrap();
            std::os::unix::fs::symlink(tmp.path().join("missing-pause.json"), &pause_path).unwrap();
            let (paused_sym, _) = p1.is_paused();
            assert!(
                paused_sym,
                "dangling symlink pause_state.json must fail closed"
            );
        }
    }

    #[test]
    fn messenger_enter_guard_blocks_newlines_and_audit_log_is_0600() {
        let tmp = tempfile::tempdir().unwrap();
        let audit_path = tmp.path().join("audit.jsonl");
        let mut policy = ControlPolicy::new(true, false);
        policy.audit_log_path = Some(audit_path.clone());
        policy.min_action_interval_ms = 0.0;

        let err = policy
            .check_action(
                "type_text",
                &serde_json::json!({"text": "hello\n", "submit": false}),
                Some("com.iwilab.KakaoTalk"),
                false,
                false,
            )
            .unwrap_err();
        assert_eq!(err.code(), "APPROVAL_REQUIRED");

        let err_cr = policy
            .check_action(
                "fill",
                &serde_json::json!({"text": "send now\r", "submit": false}),
                Some("com.iwilab.KakaoTalk"),
                false,
                false,
            )
            .unwrap_err();
        assert_eq!(err_cr.code(), "APPROVAL_REQUIRED");

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&audit_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "audit.jsonl must be 0600");
        }
    }

    #[test]
    fn blocked_uri_schemes_nfkc_risky_labels_and_ner_redaction() {
        assert!(is_blocked_uri_scheme("tel:+821012345678"));
        assert!(is_blocked_uri_scheme("  JAVASCRIPT:alert(1)"));
        assert!(is_blocked_uri_scheme(
            "shortcuts://run-shortcut?name=Export"
        ));
        assert!(!is_blocked_uri_scheme("https://example.com/path"));

        let policy = ControlPolicy::new(true, false);
        let tel_err = policy
            .check_action(
                "open_url",
                &serde_json::json!({"url": "tel:01012345678"}),
                None,
                false,
                true,
            )
            .unwrap_err();
        assert_eq!(tel_err.code(), "APPROVAL_REQUIRED");
        assert!(
            policy
                .check_action(
                    "open_url",
                    &serde_json::json!({"url": "tel:01012345678"}),
                    None,
                    true,
                    true,
                )
                .is_ok()
        );
        let shortcut_err = policy
            .check_action(
                "open_url",
                &serde_json::json!({"url": "shortcuts://run-shortcut?name=Export"}),
                None,
                false,
                true,
            )
            .unwrap_err();
        assert_eq!(shortcut_err.code(), "BLOCKED_URI_SCHEME");
        // Script/file/data schemes stay blocked even with confirm_risky=true
        let js_err = policy
            .check_action(
                "open_url",
                &serde_json::json!({"url": "javascript:void(0)"}),
                None,
                true,
                true,
            )
            .unwrap_err();
        assert_eq!(js_err.code(), "BLOCKED_URI_SCHEME");

        // Zero-width obfuscated risky label still triggers APPROVAL_REQUIRED
        let obf = "즉\u{200B}시결제";
        assert_eq!(
            policy
                .check_target_label_risk(Some(obf), false)
                .unwrap_err()
                .code(),
            "APPROVAL_REQUIRED"
        );

        // NER-backed logging redaction masks contextual Korean & English person entities
        let ner_out = redact_for_logging_with_ner("Account Holder: Alice Kim, 수취인: 김철수");
        assert!(!ner_out.contains("Alice Kim"), "ner_out={ner_out}");
        assert!(!ner_out.contains("김철수"), "ner_out={ner_out}");
        assert!(ner_out.contains("[REDACTED:PER]"), "ner_out={ner_out}");
    }

    #[test]
    fn logging_redactor_preserves_asset_filenames_hashes_and_clean_secret_handle_marker() {
        // #013: iOS @2x/@3x bundle asset filenames must not become <redacted:email>
        let bundle = "Loaded AppIcon60x60@2x.png and icon@3x~ipad.png for bob@example.org";
        let scrubbed_bundle = redact_for_logging(bundle);
        assert!(
            scrubbed_bundle.contains("AppIcon60x60@2x.png"),
            "{scrubbed_bundle}"
        );
        assert!(
            scrubbed_bundle.contains("icon@3x~ipad.png"),
            "{scrubbed_bundle}"
        );
        assert!(
            !scrubbed_bundle.contains("bob@example.org"),
            "{scrubbed_bundle}"
        );
        assert!(
            scrubbed_bundle.contains("<redacted:email>"),
            "{scrubbed_bundle}"
        );

        // #047: SecretHandle redacted tag (`<secret:env://DEMO_REF>`) must produce a clean
        // `<redacted:secret>` marker rather than malformed `<secret=<redacted:secret>`.
        let handle = redact_for_logging("<secret:env://DEMO_REF>");
        assert_eq!(handle, "<redacted:secret>");
        assert!(!handle.contains("<secret=<redacted:secret>"));
        assert_eq!(
            redact_for_logging("token=<secret:env://DEMO_REF>"),
            "token=<redacted:secret>"
        );
        let angled = redact_for_logging("token=example>suffix");
        assert_eq!(angled, "token=<redacted:secret>");

        // Real emails with asset-like TLDs (e.g. `.car`) must still be redacted.
        assert_eq!(redact_for_logging("alice@company.car"), "<redacted:email>");

        // Parity check: all-zero perceptual hashes must not trigger card-number redaction.
        let dhash = redact_for_logging("frame_dhash 0000000000000000");
        assert_eq!(dhash, "frame_dhash 0000000000000000");
    }
}

//! Declarative per-app `capabilities.toml` policy evaluator and FIDES-Lite dynamic
//! session taint guard.
//!
//! - Zero external TOML crate dependencies (pure Rust parser supporting `[default]` and
//!   `[apps."<bundle-pattern>"]` sections plus JSON fallback).
//! - Zero hardcoded default financial blocklists: when no `capabilities.toml` exists,
//!   [`CapabilityPolicy::default`] evaluates to [`CapabilityDecision::Allow`].
//! - FIDES-Lite dynamic session taint tracking records untrusted third-party content
//!   provenance (webpages, chat messages, emails, notifications) and confidentiality
//!   taint, blocking privileged cross-app actions (`pay`, `delete`, `export`, `secret`,
//!   `submit`/`send`) with `TAINT_BLOCKED` until explicitly declassified or approved.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

use crate::error::{CoreError, CoreResult};
use crate::lifecycle::now_epoch_ms;

/// Default filename for operator-owned declarative app capability policies.
pub const CAPABILITIES_FILENAME: &str = "capabilities.toml";
/// Optional explicit path override environment variable for `capabilities.toml`.
pub const CAPABILITIES_PATH_ENV: &str = "AGENT_IPHONE_CAPABILITIES_PATH";
/// Maximum provenance records retained in the FIDES-Lite session taint ring buffer.
pub const MAX_TAINT_PROVENANCE_ENTRIES: usize = 32;

/// Canonical action classes governed by `capabilities.toml` and FIDES-Lite taint checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionClass {
    Read,
    Navigate,
    Type,
    Submit,
    Pay,
    Delete,
    Export,
    Secret,
}

impl ActionClass {
    pub const ALL: [ActionClass; 8] = [
        Self::Read,
        Self::Navigate,
        Self::Type,
        Self::Submit,
        Self::Pay,
        Self::Delete,
        Self::Export,
        Self::Secret,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Read => "read",
            Self::Navigate => "navigate",
            Self::Type => "type",
            Self::Submit => "submit",
            Self::Pay => "pay",
            Self::Delete => "delete",
            Self::Export => "export",
            Self::Secret => "secret",
        }
    }

    /// Parse a canonical action class name (also accepts `"send"` as an alias for `Submit`).
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "read" | "observe" | "inspect" => Some(Self::Read),
            "navigate" | "nav" | "tap" | "scroll" => Some(Self::Navigate),
            "type" | "input" | "fill" | "text" => Some(Self::Type),
            "submit" | "send" | "post" | "confirm" => Some(Self::Submit),
            "pay" | "payment" | "purchase" | "transfer" => Some(Self::Pay),
            "delete" | "remove" | "destructive" | "uninstall" => Some(Self::Delete),
            "export" | "share" | "exfiltrate" | "clipboard" | "open_url" => Some(Self::Export),
            "secret" | "fill_secret" | "credential" => Some(Self::Secret),
            _ => None,
        }
    }

    /// Returns `true` for high-privilege / irreversible action classes subject to FIDES-Lite
    /// taint gating (`pay`, `delete`, `export`, `secret`, `submit`/`send`).
    pub const fn is_high_privilege(self) -> bool {
        matches!(
            self,
            Self::Pay | Self::Delete | Self::Export | Self::Secret | Self::Submit
        )
    }

    /// Classify a normalized `agent-iphone` action name, optional target UI label, optional URL,
    /// and whether a text entry submits immediately into a canonical [`ActionClass`].
    pub fn classify(
        action: &str,
        target_label: Option<&str>,
        target_url: Option<&str>,
        submit: bool,
    ) -> Self {
        let act = action.trim().to_ascii_lowercase();
        if act == "fill_secret" || act == "phone_fill_secret" {
            return Self::Secret;
        }
        if matches!(
            act.as_str(),
            "read"
                | "observe"
                | "find"
                | "status"
                | "apps"
                | "icons"
                | "clipboard_get"
                | "alert_status"
                | "live_activities"
                | "wait"
                | "wait_ready"
                | "wait_auth"
        ) {
            return Self::Read;
        }
        if act == "uninstall_app" {
            return Self::Delete;
        }
        if matches!(act.as_str(), "clipboard_set" | "push_file" | "pull_file") {
            return Self::Export;
        }
        if act == "open_url" {
            if let Some(url) = target_url {
                let lower = url.trim().to_ascii_lowercase();
                if lower.starts_with("kakaopay:")
                    || lower.starts_with("supertoss:")
                    || lower.starts_with("venmo:")
                    || lower.starts_with("cashapp:")
                    || lower.starts_with("paypal:")
                {
                    return Self::Pay;
                }
            }
            return Self::Export;
        }

        if let Some(label) = target_label {
            let lower = label.trim().to_ascii_lowercase();
            if contains_any_keyword(&lower, PAY_LABEL_KEYWORDS) {
                return Self::Pay;
            }
            if contains_any_keyword(&lower, DELETE_LABEL_KEYWORDS) {
                return Self::Delete;
            }
            if contains_any_keyword(&lower, EXPORT_LABEL_KEYWORDS) {
                return Self::Export;
            }
            if contains_any_keyword(&lower, SUBMIT_LABEL_KEYWORDS) {
                return Self::Submit;
            }
        }

        if matches!(act.as_str(), "type_text" | "fill" | "press_key") {
            return if submit { Self::Submit } else { Self::Type };
        }

        Self::Navigate
    }
}

const PAY_LABEL_KEYWORDS: &[&str] = &[
    "pay",
    "purchase",
    "buy now",
    "checkout",
    "transfer",
    "wire",
    "remit",
    "apple pay",
    "송금",
    "결제",
    "이체",
    "구매",
];

const DELETE_LABEL_KEYWORDS: &[&str] = &[
    "delete",
    "erase",
    "wipe",
    "uninstall",
    "remove account",
    "close account",
    "factory reset",
    "삭제",
    "초기화",
    "탈퇴",
    "영구 삭제",
];

const EXPORT_LABEL_KEYWORDS: &[&str] = &[
    "export",
    "share",
    "airdrop",
    "copy link",
    "download all",
    "공유",
    "내보내기",
];

const SUBMIT_LABEL_KEYWORDS: &[&str] = &[
    "send",
    "submit",
    "post",
    "publish",
    "place order",
    "confirm order",
    "전송",
    "보내기",
    "등록",
    "발송",
];

fn contains_any_keyword(haystack_lower: &str, keywords: &[&str]) -> bool {
    if haystack_lower.is_empty() {
        return false;
    }
    keywords.iter().any(|kw| {
        if kw.is_ascii() && !kw.contains(' ') {
            haystack_lower
                .split(|c: char| !c.is_ascii_alphanumeric())
                .any(|tok| tok == *kw)
        } else {
            haystack_lower.contains(kw)
        }
    })
}

/// Evaluation verdict returned by [`CapabilityPolicy::evaluate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CapabilityDecision {
    #[default]
    Allow,
    Confirm,
    Deny,
}

impl CapabilityDecision {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "allow" | "permit" => Some(Self::Allow),
            "confirm" | "ask" | "approve" | "approval" => Some(Self::Confirm),
            "deny" | "block" | "forbid" => Some(Self::Deny),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Allow => "allow",
            Self::Confirm => "confirm",
            Self::Deny => "deny",
        }
    }
}

/// Shorthand preset tier for a bundle-id rule in `capabilities.toml`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CapabilityTier {
    Deny,
    ReadOnly,
    NavigateOnly,
    ControlConfirmIrreversible,
    ControlFull,
}

impl CapabilityTier {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "deny" | "blocked" => Some(Self::Deny),
            "read_only" | "readonly" | "read-only" => Some(Self::ReadOnly),
            "navigate_only" | "navigate-only" => Some(Self::NavigateOnly),
            "control_confirm_irreversible" | "confirm_irreversible" | "confirm-irreversible" => {
                Some(Self::ControlConfirmIrreversible)
            }
            "control_full" | "full" | "allow_all" => Some(Self::ControlFull),
            _ => None,
        }
    }

    pub fn decision_for(self, class: ActionClass) -> CapabilityDecision {
        match self {
            Self::Deny => CapabilityDecision::Deny,
            Self::ReadOnly => match class {
                ActionClass::Read => CapabilityDecision::Allow,
                _ => CapabilityDecision::Deny,
            },
            Self::NavigateOnly => match class {
                ActionClass::Read | ActionClass::Navigate => CapabilityDecision::Allow,
                _ => CapabilityDecision::Deny,
            },
            Self::ControlConfirmIrreversible => match class {
                ActionClass::Read | ActionClass::Navigate | ActionClass::Type => {
                    CapabilityDecision::Allow
                }
                ActionClass::Submit
                | ActionClass::Pay
                | ActionClass::Delete
                | ActionClass::Export
                | ActionClass::Secret => CapabilityDecision::Confirm,
            },
            Self::ControlFull => CapabilityDecision::Allow,
        }
    }
}

/// Per-bundle-id glob rule parsed from `[apps."<pattern>"]` in `capabilities.toml`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapabilityRule {
    pub bundle_pattern: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tier: Option<CapabilityTier>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_decision: Option<CapabilityDecision>,
    #[serde(default)]
    pub allow: Vec<ActionClass>,
    #[serde(default)]
    pub confirm: Vec<ActionClass>,
    #[serde(default)]
    pub deny: Vec<ActionClass>,
}

impl CapabilityRule {
    /// Specificity score for rule ordering: exact matches beat prefix globs, which beat `*`.
    fn specificity(&self) -> (u8, usize) {
        let pat = self.bundle_pattern.trim();
        if pat == "*" {
            (0, 0)
        } else if pat.contains('*') {
            let literal_len = pat.chars().filter(|&c| c != '*').count();
            (1, literal_len)
        } else {
            (2, pat.len())
        }
    }

    pub fn matches_bundle(&self, bundle_id: &str) -> bool {
        glob_match_ci(self.bundle_pattern.trim(), bundle_id.trim())
    }

    /// Evaluate an [`ActionClass`] against this rule. Precedence: `deny > confirm > allow > tier > default_decision`.
    pub fn decision_for(&self, class: ActionClass) -> Option<CapabilityDecision> {
        if self.deny.contains(&class) {
            return Some(CapabilityDecision::Deny);
        }
        if self.confirm.contains(&class) {
            return Some(CapabilityDecision::Confirm);
        }
        if self.allow.contains(&class) {
            return Some(CapabilityDecision::Allow);
        }
        if let Some(tier) = self.tier {
            return Some(tier.decision_for(class));
        }
        self.default_decision
    }
}

/// Evaluation result returned by [`CapabilityPolicy::evaluate`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapabilityEvalResult {
    pub decision: CapabilityDecision,
    pub action_class: ActionClass,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bundle_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matched_pattern: Option<String>,
    pub reason: String,
}

/// Declarative per-app capability policy loaded from `capabilities.toml`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapabilityPolicy {
    #[serde(default)]
    pub default_decision: CapabilityDecision,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_tier: Option<CapabilityTier>,
    #[serde(default)]
    pub default_allow: Vec<ActionClass>,
    #[serde(default)]
    pub default_confirm: Vec<ActionClass>,
    #[serde(default)]
    pub default_deny: Vec<ActionClass>,
    #[serde(default)]
    pub rules: Vec<CapabilityRule>,
}

impl CapabilityPolicy {
    /// Load `capabilities.toml` from `AGENT_IPHONE_CAPABILITIES_PATH`, `<runtime_dir>/capabilities.toml`,
    /// or `~/.config/agent-iphone/capabilities.toml`.
    ///
    /// Returns `Ok(None)` if no policy file is configured. Refuses symlinks and world-writable
    /// files on Unix to prevent unprivileged tampering.
    pub fn load_from_dir(runtime_dir: Option<&Path>) -> CoreResult<Option<Self>> {
        let mut candidates: Vec<(PathBuf, bool)> = Vec::new();
        if let Ok(raw) = std::env::var(CAPABILITIES_PATH_ENV) {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                candidates.push((PathBuf::from(trimmed), true));
            }
        }
        if let Some(rt) = runtime_dir {
            candidates.push((rt.join(CAPABILITIES_FILENAME), false));
        }
        if let Some(cfg) = dirs::config_dir() {
            candidates.push((cfg.join("agent-iphone").join(CAPABILITIES_FILENAME), false));
        }

        for (path, required) in candidates {
            match std::fs::symlink_metadata(&path) {
                Ok(meta) => {
                    if meta.file_type().is_symlink() {
                        return Err(CoreError::coded(
                            "CAPABILITIES_POLICY_UNSAFE",
                            format!(
                                "Refusing to load capabilities policy from symlink {}",
                                path.display()
                            ),
                        ));
                    }
                    #[cfg(unix)]
                    {
                        use std::os::unix::fs::PermissionsExt;
                        let mode = meta.permissions().mode();
                        if mode & 0o002 != 0 {
                            return Err(CoreError::coded(
                                "CAPABILITIES_POLICY_UNSAFE",
                                format!(
                                    "Refusing to load world-writable capabilities policy {} (mode {:o})",
                                    path.display(),
                                    mode & 0o777
                                ),
                            ));
                        }
                    }
                    let raw = std::fs::read_to_string(&path).map_err(|e| {
                        CoreError::coded(
                            "CAPABILITIES_POLICY_INVALID",
                            format!("Failed to read {}: {e}", path.display()),
                        )
                    })?;
                    return Ok(Some(Self::parse_str(&raw)?));
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    if required {
                        return Err(CoreError::coded(
                            "CAPABILITIES_POLICY_NOT_FOUND",
                            format!(
                                "Configured {CAPABILITIES_PATH_ENV} file does not exist: {}",
                                path.display()
                            ),
                        ));
                    }
                }
                Err(e) => {
                    return Err(CoreError::coded(
                        "CAPABILITIES_POLICY_INVALID",
                        format!("Failed to stat {}: {e}", path.display()),
                    ));
                }
            }
        }
        Ok(None)
    }

    /// Parse either JSON or TOML declarative `capabilities.toml` policy text.
    pub fn parse_str(input: &str) -> CoreResult<Self> {
        let trimmed = input.trim();
        if trimmed.is_empty() {
            return Ok(Self::default());
        }
        if trimmed.starts_with('{') {
            return serde_json::from_str::<Self>(trimmed).map_err(|e| {
                CoreError::coded(
                    "CAPABILITIES_POLICY_INVALID",
                    format!("Invalid JSON capabilities policy: {e}"),
                )
            });
        }
        Self::parse_toml(trimmed)
    }

    /// Pure-Rust zero-dependency parser for declarative `capabilities.toml`.
    ///
    /// Supported syntax:
    /// ```toml
    /// [default]
    /// decision = "allow"        # or tier = "control_confirm_irreversible"
    /// confirm = ["pay", "delete"]
    ///
    /// [apps."com.apple.Preferences"]
    /// allow = ["read", "navigate", "type"]
    /// deny = ["delete", "pay"]
    ///
    /// [apps."com.bank.*"]
    /// tier = "read_only"
    /// ```
    pub fn parse_toml(input: &str) -> CoreResult<Self> {
        enum Section {
            Root,
            DefaultSec,
            App(usize),
        }

        let mut policy = Self::default();
        let mut section = Section::Root;

        let parse_classes = |raw: &str,
                             key: &str,
                             line_no: usize|
         -> CoreResult<Vec<ActionClass>> {
            let items: Vec<String> = serde_json::from_str(raw.trim()).map_err(|e| {
                CoreError::coded(
                    "CAPABILITIES_POLICY_INVALID",
                    format!("Expected string array for {key:?} at line {line_no}: {e}"),
                )
            })?;
            let mut classes = Vec::with_capacity(items.len());
            for item in items {
                let Some(cls) = ActionClass::parse(&item) else {
                    return Err(CoreError::coded(
                        "CAPABILITIES_POLICY_INVALID",
                        format!(
                            "Unknown ActionClass {item:?} in {key:?} at line {line_no}; expected one of: read, navigate, type, submit, pay, delete, export, secret"
                        ),
                    ));
                };
                classes.push(cls);
            }
            Ok(classes)
        };

        let parse_quoted_str = |raw: &str, key: &str, line_no: usize| -> CoreResult<String> {
            let t = raw.trim();
            if (t.starts_with('"') && t.ends_with('"') && t.len() >= 2)
                || (t.starts_with('\'') && t.ends_with('\'') && t.len() >= 2)
            {
                Ok(t[1..t.len() - 1].to_string())
            } else {
                Err(CoreError::coded(
                    "CAPABILITIES_POLICY_INVALID",
                    format!("Expected quoted string for {key:?} at line {line_no}, got {t:?}"),
                ))
            }
        };

        for (idx, raw_line) in input.lines().enumerate() {
            let line_no = idx + 1;
            let line = strip_toml_comment(raw_line).trim();
            if line.is_empty() {
                continue;
            }
            if line.starts_with('[') && line.ends_with(']') {
                let header = line[1..line.len() - 1].trim();
                if header == "default" || header == "defaults" {
                    section = Section::DefaultSec;
                } else if let Some(rest) = header
                    .strip_prefix("apps.")
                    .or_else(|| header.strip_prefix("bundles."))
                {
                    let pat = rest.trim().trim_matches('"').trim_matches('\'').to_string();
                    if pat.is_empty() {
                        return Err(CoreError::coded(
                            "CAPABILITIES_POLICY_INVALID",
                            format!("Empty bundle pattern at line {line_no}"),
                        ));
                    }
                    let rule_idx = if let Some(pos) = policy
                        .rules
                        .iter()
                        .position(|r| r.bundle_pattern.eq_ignore_ascii_case(&pat))
                    {
                        pos
                    } else {
                        policy.rules.push(CapabilityRule {
                            bundle_pattern: pat,
                            ..CapabilityRule::default()
                        });
                        policy.rules.len() - 1
                    };
                    section = Section::App(rule_idx);
                } else {
                    return Err(CoreError::coded(
                        "CAPABILITIES_POLICY_INVALID",
                        format!("Unknown section [{header}] at line {line_no}"),
                    ));
                }
                continue;
            }
            let Some((k, v)) = line.split_once('=') else {
                return Err(CoreError::coded(
                    "CAPABILITIES_POLICY_INVALID",
                    format!("Expected key = value at line {line_no}"),
                ));
            };
            let key = k.trim();
            let val = v.trim();
            match section {
                Section::Root | Section::DefaultSec => match key {
                    "decision" | "default_decision" => {
                        let s = parse_quoted_str(val, key, line_no)?;
                        policy.default_decision =
                            CapabilityDecision::parse(&s).ok_or_else(|| {
                                CoreError::coded(
                                    "CAPABILITIES_POLICY_INVALID",
                                    format!("Invalid decision {s:?} at line {line_no}"),
                                )
                            })?;
                    }
                    "tier" | "default_tier" => {
                        let s = parse_quoted_str(val, key, line_no)?;
                        policy.default_tier = Some(CapabilityTier::parse(&s).ok_or_else(|| {
                            CoreError::coded(
                                "CAPABILITIES_POLICY_INVALID",
                                format!("Invalid tier {s:?} at line {line_no}"),
                            )
                        })?);
                    }
                    "allow" => policy.default_allow = parse_classes(val, key, line_no)?,
                    "confirm" => policy.default_confirm = parse_classes(val, key, line_no)?,
                    "deny" => policy.default_deny = parse_classes(val, key, line_no)?,
                    other => {
                        return Err(CoreError::coded(
                            "CAPABILITIES_POLICY_INVALID",
                            format!("Unknown key {other:?} in [default] at line {line_no}"),
                        ));
                    }
                },
                Section::App(rule_idx) => {
                    let rule = &mut policy.rules[rule_idx];
                    match key {
                        "decision" | "default_decision" => {
                            let s = parse_quoted_str(val, key, line_no)?;
                            rule.default_decision =
                                Some(CapabilityDecision::parse(&s).ok_or_else(|| {
                                    CoreError::coded(
                                        "CAPABILITIES_POLICY_INVALID",
                                        format!("Invalid decision {s:?} at line {line_no}"),
                                    )
                                })?);
                        }
                        "tier" => {
                            let s = parse_quoted_str(val, key, line_no)?;
                            rule.tier = Some(CapabilityTier::parse(&s).ok_or_else(|| {
                                CoreError::coded(
                                    "CAPABILITIES_POLICY_INVALID",
                                    format!("Invalid tier {s:?} at line {line_no}"),
                                )
                            })?);
                        }
                        "allow" => rule.allow = parse_classes(val, key, line_no)?,
                        "confirm" => rule.confirm = parse_classes(val, key, line_no)?,
                        "deny" => rule.deny = parse_classes(val, key, line_no)?,
                        other => {
                            return Err(CoreError::coded(
                                "CAPABILITIES_POLICY_INVALID",
                                format!("Unknown key {other:?} in app rule at line {line_no}"),
                            ));
                        }
                    }
                }
            }
        }
        Ok(policy)
    }

    /// Evaluate `(bundle_id, action_class)` selecting the most specific matching app rule first.
    pub fn evaluate(
        &self,
        bundle_id: Option<&str>,
        action_class: ActionClass,
    ) -> CapabilityEvalResult {
        let clean_bundle = bundle_id
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);

        if let Some(ref bid) = clean_bundle {
            let mut matched: Vec<&CapabilityRule> = self
                .rules
                .iter()
                .filter(|r| r.matches_bundle(bid))
                .collect();
            matched.sort_by_key(|r| std::cmp::Reverse(r.specificity()));
            for rule in matched {
                if let Some(decision) = rule.decision_for(action_class) {
                    return CapabilityEvalResult {
                        decision,
                        action_class,
                        bundle_id: Some(bid.clone()),
                        matched_pattern: Some(rule.bundle_pattern.clone()),
                        reason: format!(
                            "capabilities.toml rule {:?} -> {} for action class '{}'",
                            rule.bundle_pattern,
                            decision.as_str(),
                            action_class.as_str()
                        ),
                    };
                }
            }
        }

        let default_decision = if self.default_deny.contains(&action_class) {
            CapabilityDecision::Deny
        } else if self.default_confirm.contains(&action_class) {
            CapabilityDecision::Confirm
        } else if self.default_allow.contains(&action_class) {
            CapabilityDecision::Allow
        } else if let Some(tier) = self.default_tier {
            tier.decision_for(action_class)
        } else {
            self.default_decision
        };

        CapabilityEvalResult {
            decision: default_decision,
            action_class,
            bundle_id: clean_bundle,
            matched_pattern: None,
            reason: format!(
                "capabilities.toml default -> {} for action class '{}'",
                default_decision.as_str(),
                action_class.as_str()
            ),
        }
    }

    /// Enforce policy evaluation, returning `CAPABILITY_DENIED` or `CAPABILITY_CONFIRM_REQUIRED`.
    pub fn enforce(
        &self,
        bundle_id: Option<&str>,
        action_class: ActionClass,
        confirmed: bool,
    ) -> CoreResult<CapabilityEvalResult> {
        let eval = self.evaluate(bundle_id, action_class);
        match eval.decision {
            CapabilityDecision::Allow => Ok(eval),
            CapabilityDecision::Confirm => {
                if confirmed {
                    Ok(eval)
                } else {
                    Err(CoreError::with_details(
                        "CAPABILITY_CONFIRM_REQUIRED",
                        format!(
                            "Action class '{}' on {:?} requires explicit confirmation ({})",
                            action_class.as_str(),
                            eval.bundle_id.as_deref().unwrap_or("<unknown>"),
                            eval.reason
                        ),
                        Some(
                            "Re-run with `confirm_risky=true` or an operator approval card after verifying intent."
                                .into(),
                        ),
                        serde_json::json!({
                            "capability_eval": eval,
                        }),
                    ))
                }
            }
            CapabilityDecision::Deny => Err(CoreError::with_details(
                "CAPABILITY_DENIED",
                format!(
                    "Action class '{}' is denied on {:?} by capabilities.toml ({})",
                    action_class.as_str(),
                    eval.bundle_id.as_deref().unwrap_or("<unknown>"),
                    eval.reason
                ),
                Some(
                    "Update operator capabilities.toml to permit this bundle/action class if intended."
                        .into(),
                ),
                serde_json::json!({
                    "capability_eval": eval,
                }),
            )),
        }
    }
}

/// FIDES-Lite session taint level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaintLevel {
    #[default]
    Clean,
    UntrustedContent,
    Confidential,
}

impl TaintLevel {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Clean => "clean",
            Self::UntrustedContent => "untrusted_content",
            Self::Confidential => "confidential",
        }
    }
}

/// Provenance category for a FIDES-Lite session taint event.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaintSourceKind {
    WebPage,
    ChatMessage,
    Email,
    Notification,
    SocialFeed,
    SecretOrPii,
    ExternalContent,
}

/// Provenance record describing what caused a FIDES-Lite session taint elevation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaintProvenance {
    pub source_kind: TaintSourceKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bundle_id: Option<String>,
    pub detail: String,
    pub recorded_at_ms: u64,
}

/// Serializable public snapshot of [`SessionTaintGuard`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionTaintSnapshot {
    pub level: TaintLevel,
    pub untrusted_content: bool,
    pub confidential: bool,
    pub epoch: u64,
    pub untrusted_bundles: Vec<String>,
    pub confidential_bundles: Vec<String>,
    pub provenance: Vec<TaintProvenance>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_declassified_reason: Option<String>,
}

#[derive(Debug, Default)]
struct SessionTaintInner {
    untrusted_content: bool,
    confidential: bool,
    untrusted_bundles: Vec<String>,
    confidential_bundles: Vec<String>,
    provenance: VecDeque<TaintProvenance>,
    last_declassified_reason: Option<String>,
}

/// FIDES-Lite dynamic session taint tracker.
///
/// Tracks two monotonic per-session taint dimensions:
/// 1. `untrusted_content`: set whenever the session observes third-party/external content
///    (webpages/WebViews, chat messages, emails, notifications, UGC social feeds). Prevents
///    untrusted on-screen text from steering high-privilege actions (`pay`, `delete`, `export`,
///    `secret`, `submit`/`send`) without explicit declassification or operator approval.
/// 2. `confidential`: set when the session injects a secret or inspects sensitive surfaces;
///    blocks cross-app exfiltration (`export`/`submit`/`type` into a different bundle ID)
///    without explicit declassification or approval.
#[derive(Debug, Default)]
pub struct SessionTaintGuard {
    inner: Mutex<SessionTaintInner>,
    epoch: AtomicU64,
}

impl SessionTaintGuard {
    pub fn new() -> Self {
        Self::default()
    }

    /// Monotonic counter incremented whenever taint escalates (used by `StickyReplSession`
    /// to wipe VM state automatically on taint escalation).
    pub fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::Acquire)
    }

    pub fn level(&self) -> TaintLevel {
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if g.confidential {
            TaintLevel::Confidential
        } else if g.untrusted_content {
            TaintLevel::UntrustedContent
        } else {
            TaintLevel::Clean
        }
    }

    pub fn is_untrusted(&self) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .untrusted_content
    }

    pub fn is_confidential(&self) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .confidential
    }

    pub fn is_tainted(&self) -> bool {
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.untrusted_content || g.confidential
    }

    pub fn snapshot(&self) -> SessionTaintSnapshot {
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let level = if g.confidential {
            TaintLevel::Confidential
        } else if g.untrusted_content {
            TaintLevel::UntrustedContent
        } else {
            TaintLevel::Clean
        };
        SessionTaintSnapshot {
            level,
            untrusted_content: g.untrusted_content,
            confidential: g.confidential,
            epoch: self.epoch(),
            untrusted_bundles: g.untrusted_bundles.clone(),
            confidential_bundles: g.confidential_bundles.clone(),
            provenance: g.provenance.iter().cloned().collect(),
            last_declassified_reason: g.last_declassified_reason.clone(),
        }
    }

    /// Explicitly mark the session with [`TaintLevel::UntrustedContent`] provenance.
    ///
    /// Returns `true` if this call escalated taint or added a new untrusted origin bundle
    /// (incrementing [`Self::epoch`]).
    pub fn mark_untrusted(
        &self,
        source_kind: TaintSourceKind,
        bundle_id: Option<&str>,
        detail: &str,
    ) -> bool {
        let clean_bundle = bundle_id
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let was_untrusted = g.untrusted_content;
        g.untrusted_content = true;
        let new_bundle = if let Some(ref bid) = clean_bundle {
            if !g
                .untrusted_bundles
                .iter()
                .any(|b| b.eq_ignore_ascii_case(bid))
            {
                g.untrusted_bundles.push(bid.clone());
                true
            } else {
                false
            }
        } else {
            false
        };
        if g.provenance.len() >= MAX_TAINT_PROVENANCE_ENTRIES {
            g.provenance.pop_front();
        }
        g.provenance.push_back(TaintProvenance {
            source_kind,
            bundle_id: clean_bundle,
            detail: detail.chars().take(120).collect(),
            recorded_at_ms: now_epoch_ms(),
        });
        let escalated = !was_untrusted || new_bundle;
        if escalated {
            self.epoch.fetch_add(1, Ordering::AcqRel);
        }
        escalated
    }

    /// Mark the session with confidentiality taint (e.g., after `fill_secret` or reading PII).
    pub fn mark_confidential(&self, bundle_id: Option<&str>, detail: &str) -> bool {
        let clean_bundle = bundle_id
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let was_conf = g.confidential;
        g.confidential = true;
        let new_bundle = if let Some(ref bid) = clean_bundle {
            if !g
                .confidential_bundles
                .iter()
                .any(|b| b.eq_ignore_ascii_case(bid))
            {
                g.confidential_bundles.push(bid.clone());
                true
            } else {
                false
            }
        } else {
            false
        };
        if g.provenance.len() >= MAX_TAINT_PROVENANCE_ENTRIES {
            g.provenance.pop_front();
        }
        g.provenance.push_back(TaintProvenance {
            source_kind: TaintSourceKind::SecretOrPii,
            bundle_id: clean_bundle,
            detail: detail.chars().take(120).collect(),
            recorded_at_ms: now_epoch_ms(),
        });
        let escalated = !was_conf || new_bundle;
        if escalated {
            self.epoch.fetch_add(1, Ordering::AcqRel);
        }
        escalated
    }

    /// Inspect an observed foreground app and AX roles/labels for untrusted third-party
    /// content surfaces (webpages, chat messages, emails, notifications, social feeds).
    ///
    /// Returns `Some((source_kind, escalated))` when the observed surface is untrusted.
    pub fn observe_surface(
        &self,
        bundle_id: Option<&str>,
        ax_roles_and_labels: &[(&str, &str)],
    ) -> Option<(TaintSourceKind, bool)> {
        if let Some(kind) = classify_untrusted_surface(bundle_id, ax_roles_and_labels) {
            let detail = match bundle_id.map(str::trim).filter(|s| !s.is_empty()) {
                Some(bid) => format!("observed {kind:?} surface in {bid}"),
                None => format!("observed {kind:?} surface"),
            };
            let escalated = self.mark_untrusted(kind, bundle_id, &detail);
            return Some((kind, escalated));
        }
        None
    }

    /// Enforce FIDES-Lite taint rules before executing a mutating action.
    ///
    /// - When `untrusted_content` is active: blocks high-privilege actions (`pay`, `delete`,
    ///   `export`, `secret`, `submit`/`send`) unless explicitly declassified or approved.
    /// - When `confidential` is active: blocks cross-app exfiltration (`export`, `submit`, or
    ///   `type` into a different bundle ID than the confidential origin) unless explicitly
    ///   declassified or approved.
    pub fn check_action(
        &self,
        target_bundle: Option<&str>,
        action_class: ActionClass,
        declassified_or_approved: bool,
    ) -> CoreResult<()> {
        if declassified_or_approved {
            return Ok(());
        }
        let snap = self.snapshot();
        if !snap.untrusted_content && !snap.confidential {
            return Ok(());
        }

        if snap.untrusted_content && action_class.is_high_privilege() {
            let cross_app = target_bundle
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .is_some_and(|tb| {
                    !snap.untrusted_bundles.is_empty()
                        && !snap
                            .untrusted_bundles
                            .iter()
                            .any(|ub| ub.eq_ignore_ascii_case(tb))
                });
            let qualifier = if cross_app {
                "cross-app high-privilege"
            } else {
                "high-privilege"
            };
            return Err(CoreError::with_details(
                "TAINT_BLOCKED",
                format!(
                    "FIDES-Lite taint guard blocked {qualifier} action '{}' while session holds untrusted content taint",
                    action_class.as_str()
                ),
                Some(
                    "Obtain explicit operator approval (`confirm_risky=true` / approval card) or explicitly declassify the session before executing privileged actions after reading untrusted content."
                        .into(),
                ),
                serde_json::json!({
                    "taint_level": snap.level,
                    "action_class": action_class,
                    "cross_app": cross_app,
                    "target_bundle": target_bundle,
                    "provenance": snap.provenance,
                }),
            ));
        }

        if snap.confidential
            && matches!(
                action_class,
                ActionClass::Export | ActionClass::Submit | ActionClass::Type
            )
        {
            let cross_app = target_bundle
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .is_some_and(|tb| {
                    !snap.confidential_bundles.is_empty()
                        && !snap
                            .confidential_bundles
                            .iter()
                            .any(|cb| cb.eq_ignore_ascii_case(tb))
                });
            if cross_app || action_class == ActionClass::Export {
                return Err(CoreError::with_details(
                    "TAINT_BLOCKED",
                    format!(
                        "FIDES-Lite confidentiality guard blocked '{}' targeting {:?} after sensitive/secret access",
                        action_class.as_str(),
                        target_bundle.unwrap_or("<unknown>")
                    ),
                    Some(
                        "Declassify explicitly or obtain operator approval before exporting or typing across apps after handling confidential data."
                            .into(),
                    ),
                    serde_json::json!({
                        "taint_level": snap.level,
                        "action_class": action_class,
                        "cross_app": cross_app,
                        "target_bundle": target_bundle,
                        "provenance": snap.provenance,
                    }),
                ));
            }
        }

        Ok(())
    }

    /// Explicitly declassify and clear active FIDES-Lite session taint with an audit reason.
    pub fn declassify(&self, reason: impl Into<String>) -> SessionTaintSnapshot {
        let reason_str = reason.into();
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.untrusted_content = false;
        g.confidential = false;
        g.untrusted_bundles.clear();
        g.confidential_bundles.clear();
        g.provenance.clear();
        g.last_declassified_reason = Some(reason_str);
        drop(g);
        self.snapshot()
    }

    /// Reset all taint state cleanly (e.g., on control-lock release or session reset).
    pub fn reset(&self) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        *g = SessionTaintInner::default();
    }
}

/// Classify whether a bundle ID or AX surface exposes untrusted third-party content.
pub fn classify_untrusted_surface(
    bundle_id: Option<&str>,
    ax_roles_and_labels: &[(&str, &str)],
) -> Option<TaintSourceKind> {
    if let Some(bid) = bundle_id.map(str::trim).filter(|s| !s.is_empty()) {
        let lower = bid.to_ascii_lowercase();
        if matches!(
            lower.as_str(),
            "com.apple.mobilesafari"
                | "com.google.chrome.ios"
                | "org.mozilla.ios.firefox"
                | "com.brave.ios.browser"
                | "com.microsoft.msedge"
                | "com.duckduckgo.mobile.ios"
                | "com.apple.safariviewservice"
        ) {
            return Some(TaintSourceKind::WebPage);
        }
        if matches!(
            lower.as_str(),
            "com.apple.mobilesms"
                | "com.iwilab.kakaotalk"
                | "net.whatsapp.whatsapp"
                | "ph.telegra.telegraph"
                | "com.tinyspeck.chatlyio"
                | "com.hammerandchisel.discord"
                | "jp.naver.line"
                | "org.whispersystems.signal"
                | "com.facebook.messenger"
        ) {
            return Some(TaintSourceKind::ChatMessage);
        }
        if matches!(
            lower.as_str(),
            "com.apple.mobilemail"
                | "com.google.gmail"
                | "com.microsoft.office.outlook"
                | "com.readdle.smartemail"
                | "ch.protonmail.protonmail"
        ) {
            return Some(TaintSourceKind::Email);
        }
        if matches!(
            lower.as_str(),
            "com.atebits.tweetie2"
                | "com.burbn.instagram"
                | "com.reddit.reddit"
                | "com.zhiliaoapp.musically"
                | "com.burbn.barcelona"
        ) {
            return Some(TaintSourceKind::SocialFeed);
        }
    }

    for (role, label) in ax_roles_and_labels {
        let r = role.trim().to_ascii_lowercase();
        let l = label.trim().to_ascii_lowercase();
        if r.contains("webarea") || r.contains("webview") || r == "wkwebview" {
            return Some(TaintSourceKind::WebPage);
        }
        if r.contains("notification")
            || l.contains("notificationshortlookview")
            || l.starts_with("notification:")
        {
            return Some(TaintSourceKind::Notification);
        }
    }
    None
}

/// Case-insensitive wildcard matcher supporting `*` segments.
pub fn glob_match_ci(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.to_ascii_lowercase().chars().collect();
    let t: Vec<char> = text.to_ascii_lowercase().chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star_idx, mut match_idx) = (None, 0usize);
    while ti < t.len() {
        if pi < p.len() && p[pi] == t[ti] {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_idx = Some(pi);
            match_idx = ti;
            pi += 1;
        } else if let Some(si) = star_idx {
            pi = si + 1;
            match_idx += 1;
            ti = match_idx;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

fn strip_toml_comment(line: &str) -> &str {
    let mut in_double = false;
    let mut in_single = false;
    let mut escaped = false;
    for (idx, ch) in line.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if in_double {
            if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            }
        } else if in_single {
            if ch == '\'' {
                in_single = false;
            }
        } else {
            match ch {
                '"' => in_double = true,
                '\'' => in_single = true,
                '#' => return &line[..idx],
                _ => {}
            }
        }
    }
    line
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_declarative_capabilities_toml_and_evaluates_rule_specificity() {
        let toml = r#"
# Operator capability policy
[default]
tier = "control_confirm_irreversible"

[apps."com.apple.Preferences"]
allow = ["read", "navigate", "type"]
deny = ["delete", "pay"]

[apps."com.example.bank.*"]
tier = "read_only"

[apps."com.example.bank.sandbox"]
allow = ["read", "navigate", "type"]
confirm = ["pay", "submit"]
deny = ["delete"]
"#;
        let policy = CapabilityPolicy::parse_toml(toml).unwrap();

        // Exact bundle match overrides prefix glob
        assert_eq!(
            policy
                .evaluate(Some("com.example.bank.sandbox"), ActionClass::Navigate)
                .decision,
            CapabilityDecision::Allow
        );
        assert_eq!(
            policy
                .evaluate(Some("com.example.bank.sandbox"), ActionClass::Pay)
                .decision,
            CapabilityDecision::Confirm
        );
        assert_eq!(
            policy
                .evaluate(Some("com.example.bank.sandbox"), ActionClass::Delete)
                .decision,
            CapabilityDecision::Deny
        );

        // Prefix glob read_only blocks navigate/pay
        assert_eq!(
            policy
                .evaluate(Some("com.example.bank.prod"), ActionClass::Read)
                .decision,
            CapabilityDecision::Allow
        );
        assert_eq!(
            policy
                .evaluate(Some("com.example.bank.prod"), ActionClass::Navigate)
                .decision,
            CapabilityDecision::Deny
        );

        // Unmatched bundle falls back to [default] tier
        assert_eq!(
            policy
                .evaluate(Some("com.other.app"), ActionClass::Type)
                .decision,
            CapabilityDecision::Allow
        );
        assert_eq!(
            policy
                .evaluate(Some("com.other.app"), ActionClass::Export)
                .decision,
            CapabilityDecision::Confirm
        );

        // Enforce returns CAPABILITY_DENIED and CAPABILITY_CONFIRM_REQUIRED
        let deny_err = policy
            .enforce(Some("com.apple.Preferences"), ActionClass::Delete, true)
            .unwrap_err();
        assert_eq!(deny_err.code(), "CAPABILITY_DENIED");
        let confirm_err = policy
            .enforce(Some("com.example.bank.sandbox"), ActionClass::Pay, false)
            .unwrap_err();
        assert_eq!(confirm_err.code(), "CAPABILITY_CONFIRM_REQUIRED");
        assert!(
            policy
                .enforce(Some("com.example.bank.sandbox"), ActionClass::Pay, true)
                .is_ok()
        );
    }

    #[test]
    fn fides_lite_taint_blocks_privileged_actions_until_declassified_or_approved() {
        let guard = SessionTaintGuard::new();
        assert_eq!(guard.level(), TaintLevel::Clean);
        assert!(
            guard
                .check_action(Some("com.example.shop"), ActionClass::Pay, false)
                .is_ok()
        );

        // Observing Safari webpage escalates session to UntrustedContent
        let obs = guard.observe_surface(Some("com.apple.mobilesafari"), &[("AXWebArea", "Promo")]);
        assert_eq!(obs, Some((TaintSourceKind::WebPage, true)));
        assert_eq!(guard.level(), TaintLevel::UntrustedContent);
        assert_eq!(guard.epoch(), 1);

        // Read & Navigate remain allowed while tainted
        assert!(
            guard
                .check_action(Some("com.apple.Preferences"), ActionClass::Read, false)
                .is_ok()
        );
        assert!(
            guard
                .check_action(Some("com.apple.Preferences"), ActionClass::Navigate, false)
                .is_ok()
        );

        // High-privilege cross-app actions fail closed with TAINT_BLOCKED
        for cls in [
            ActionClass::Pay,
            ActionClass::Delete,
            ActionClass::Export,
            ActionClass::Secret,
            ActionClass::Submit,
        ] {
            let err = guard
                .check_action(Some("com.example.wallet"), cls, false)
                .unwrap_err();
            assert_eq!(err.code(), "TAINT_BLOCKED", "expected block for {cls:?}");
        }

        // Explicit approval passes
        assert!(
            guard
                .check_action(Some("com.example.wallet"), ActionClass::Pay, true)
                .is_ok()
        );

        // Explicit declassification clears taint cleanly
        let snap = guard.declassify("operator verified intent");
        assert_eq!(snap.level, TaintLevel::Clean);
        assert_eq!(
            snap.last_declassified_reason.as_deref(),
            Some("operator verified intent")
        );
        assert!(
            guard
                .check_action(Some("com.example.wallet"), ActionClass::Pay, false)
                .is_ok()
        );
    }

    #[test]
    fn fides_lite_confidential_taint_blocks_cross_app_exfiltration() {
        let guard = SessionTaintGuard::new();
        guard.mark_confidential(Some("com.example.vault"), "fill_secret");
        assert_eq!(guard.level(), TaintLevel::Confidential);

        // Typing within the same app stays allowed
        assert!(
            guard
                .check_action(Some("com.example.vault"), ActionClass::Type, false)
                .is_ok()
        );
        // Typing or exporting into a DIFFERENT app is blocked
        let err = guard
            .check_action(Some("com.apple.MobileSMS"), ActionClass::Type, false)
            .unwrap_err();
        assert_eq!(err.code(), "TAINT_BLOCKED");
    }

    #[test]
    fn classifies_actions_into_canonical_action_classes() {
        assert_eq!(
            ActionClass::classify("fill_secret", None, None, false),
            ActionClass::Secret
        );
        assert_eq!(
            ActionClass::classify("tap", Some("Pay $12.00"), None, false),
            ActionClass::Pay
        );
        assert_eq!(
            ActionClass::classify("tap", Some("Delete Message"), None, false),
            ActionClass::Delete
        );
        assert_eq!(
            ActionClass::classify("tap", Some("Send"), None, false),
            ActionClass::Submit
        );
        assert_eq!(
            ActionClass::classify("clipboard_set", None, None, false),
            ActionClass::Export
        );
        assert_eq!(
            ActionClass::classify("type_text", None, None, false),
            ActionClass::Type
        );
        assert_eq!(
            ActionClass::classify("type_text", None, None, true),
            ActionClass::Submit
        );
        assert_eq!(
            ActionClass::classify("tap", Some("General"), None, false),
            ActionClass::Navigate
        );
    }
}

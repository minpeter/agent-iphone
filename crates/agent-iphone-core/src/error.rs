//! Platform-neutral errors and structured action outcomes for `agent-iphone-core`.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use thiserror::Error;

pub type CoreResult<T> = Result<T, CoreError>;

/// Observe-first recovery hint emitted whenever an operation ends with an uncertain side-effect
/// outcome (`outcome: "unknown"`, `retryable: false`).
pub const UNKNOWN_OUTCOME_HINT: &str =
    "Do not blindly retry; call observe/read first to verify whether the action took effect.";

#[derive(Debug, Error)]
pub enum CoreError {
    #[error("{code}: {message}")]
    Coded {
        code: String,
        message: String,
        hint: Option<String>,
        details: Value,
    },

    #[error("protocol error: {0}")]
    Protocol(#[from] agent_iphone_protocol::ProtocolError),

    #[error("vision error: {0}")]
    Vision(#[from] agent_iphone_vision::VisionError),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

impl CoreError {
    pub fn coded(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self::Coded {
            code: code.into(),
            message: message.into(),
            hint: None,
            details: Value::Object(Map::new()),
        }
    }

    pub fn with_hint(
        code: impl Into<String>,
        message: impl Into<String>,
        hint: impl Into<String>,
    ) -> Self {
        Self::Coded {
            code: code.into(),
            message: message.into(),
            hint: Some(hint.into()),
            details: Value::Object(Map::new()),
        }
    }

    pub fn with_details(
        code: impl Into<String>,
        message: impl Into<String>,
        hint: Option<String>,
        details: Value,
    ) -> Self {
        Self::Coded {
            code: code.into(),
            message: message.into(),
            hint,
            details,
        }
    }

    /// Construct a coded error representing an uncertain side-effect outcome on the wire
    /// (`outcome: "unknown"`, `retryable: false`, `side_effect: "uncertain"`).
    pub fn unknown_outcome(
        code: impl Into<String>,
        message: impl Into<String>,
        hint: Option<String>,
        details: Value,
    ) -> Self {
        let mut details_map = match details {
            Value::Object(m) => m,
            Value::Null => Map::new(),
            other => {
                let mut m = Map::new();
                m.insert("detail".into(), other);
                m
            }
        };
        details_map.insert("outcome".into(), Value::String("unknown".into()));
        details_map.insert("retryable".into(), Value::Bool(false));
        details_map.insert("side_effect".into(), Value::String("uncertain".into()));
        let resolved_hint = match hint {
            Some(h) if !h.trim().is_empty() && !h.contains("Unlock it and retry") => h,
            _ => UNKNOWN_OUTCOME_HINT.to_owned(),
        };
        Self::Coded {
            code: code.into(),
            message: message.into(),
            hint: Some(resolved_hint),
            details: Value::Object(details_map),
        }
    }

    /// Convert any post-dispatch failure into an explicit unknown-outcome error while preserving
    /// its error code, message, and any existing structured details.
    pub fn into_unknown_outcome(self) -> Self {
        let code = self.code().to_owned();
        match self {
            Self::Coded {
                code,
                message,
                hint,
                details,
            } => Self::unknown_outcome(code, message, hint, details),
            other => {
                Self::unknown_outcome(code, other.to_string(), None, Value::Object(Map::new()))
            }
        }
    }

    /// True when this error represents an uncertain side-effect outcome that MUST NOT be
    /// auto-retried blindly.
    pub fn is_unknown_outcome(&self) -> bool {
        match self {
            Self::Protocol(agent_iphone_protocol::ProtocolError::Timeout(_)) => true,
            Self::Coded { code, details, .. } => {
                let explicit_outcome = details.get("outcome").and_then(Value::as_str);
                if matches!(explicit_outcome, Some("not_applied" | "not_sent")) {
                    return false;
                }
                if explicit_outcome == Some("unknown") {
                    return true;
                }
                matches!(
                    code.as_str(),
                    "IPC_TIMEOUT" | "ACTION_OUTCOME_UNKNOWN" | "UNKNOWN_OUTCOME"
                )
            }
            _ => false,
        }
    }

    pub fn code(&self) -> &str {
        match self {
            Self::Coded { code, .. } => code.as_str(),
            Self::Protocol(agent_iphone_protocol::ProtocolError::DeviceNotFound(_)) => {
                "DEVICE_NOT_FOUND"
            }
            Self::Protocol(agent_iphone_protocol::ProtocolError::AxUnavailable(_)) => {
                "AX_UNAVAILABLE"
            }
            Self::Protocol(agent_iphone_protocol::ProtocolError::AxTimeout(_)) => "AX_TIMEOUT",
            Self::Protocol(agent_iphone_protocol::ProtocolError::Timeout(_)) => "TIMEOUT",
            Self::Protocol(agent_iphone_protocol::ProtocolError::DeviceLocked { .. }) => {
                "DEVICE_LOCKED"
            }
            Self::Protocol(agent_iphone_protocol::ProtocolError::Unsupported(_)) => "UNSUPPORTED",
            Self::Protocol(agent_iphone_protocol::ProtocolError::AppLaunchFailed { .. }) => {
                "APP_LAUNCH_FAILED"
            }
            Self::Protocol(agent_iphone_protocol::ProtocolError::InvalidArgument(_)) => {
                "INVALID_PARAMS"
            }
            Self::Protocol(_) => "PROTOCOL_ERROR",
            Self::Vision(agent_iphone_vision::VisionError::InvalidParams(_)) => "INVALID_PARAMS",
            Self::Vision(_) => "VISION_ERROR",
            Self::Io(_) => "IO_ERROR",
            Self::Json(_) => "JSON_ERROR",
        }
    }

    pub fn to_json_envelope(&self) -> Value {
        match self {
            Self::Coded {
                code,
                message,
                hint,
                details,
            } => {
                let mut map = Map::new();
                map.insert("ok".into(), Value::Bool(false));
                map.insert("error".into(), Value::String(code.clone()));
                map.insert("message".into(), Value::String(message.clone()));
                let is_unknown = self.is_unknown_outcome();
                if is_unknown {
                    map.insert("outcome".into(), Value::String("unknown".into()));
                    map.insert("retryable".into(), Value::Bool(false));
                    map.insert("side_effect".into(), Value::String("uncertain".into()));
                    let resolved_hint = match hint.as_deref() {
                        Some(h) if !h.trim().is_empty() && !h.contains("Unlock it and retry") => {
                            h.to_owned()
                        }
                        _ => UNKNOWN_OUTCOME_HINT.to_owned(),
                    };
                    map.insert("hint".into(), Value::String(resolved_hint));
                    let mut details_map = match details {
                        Value::Object(m) => m.clone(),
                        Value::Null => Map::new(),
                        other => {
                            let mut m = Map::new();
                            m.insert("detail".into(), other.clone());
                            m
                        }
                    };
                    details_map
                        .entry("outcome".to_owned())
                        .or_insert_with(|| Value::String("unknown".into()));
                    details_map.insert("retryable".into(), Value::Bool(false));
                    details_map
                        .entry("side_effect".to_owned())
                        .or_insert_with(|| Value::String("uncertain".into()));
                    map.insert("details".into(), Value::Object(details_map));
                } else {
                    if let Some(h) = hint {
                        map.insert("hint".into(), Value::String(h.clone()));
                    }
                    if !details.is_null() && details.as_object().is_none_or(|o| !o.is_empty()) {
                        map.insert("details".into(), details.clone());
                    }
                }
                Value::Object(map)
            }
            // A locked device is the caller's problem to fix, not a bug: name
            // the fix inline instead of leaving them to decode a timeout.
            Self::Protocol(agent_iphone_protocol::ProtocolError::DeviceLocked { .. }) => {
                serde_json::json!({
                    "ok": false,
                    "error": "DEVICE_LOCKED",
                    "message": self.to_string(),
                    "hint": "Unlock the iPhone (Face ID or passcode) and retry, or run `agent-iphone wait-auth`.
                Set AGENT_IPHONE_WAIT_UNLOCK_SECS=<secs> to wait for the unlock automatically.",
                })
            }
            // Protocol timeouts leave device side-effects uncertain: never instruct blind retry.
            Self::Protocol(agent_iphone_protocol::ProtocolError::Timeout(_)) => {
                serde_json::json!({
                    "ok": false,
                    "error": "TIMEOUT",
                    "message": self.to_string(),
                    "outcome": "unknown",
                    "retryable": false,
                    "side_effect": "uncertain",
                    "hint": UNKNOWN_OUTCOME_HINT,
                    "details": {
                        "outcome": "unknown",
                        "retryable": false,
                        "side_effect": "uncertain",
                    },
                })
            }
            Self::Protocol(agent_iphone_protocol::ProtocolError::AppLaunchFailed {
                bundle_id,
                code,
                ..
            }) => {
                let mut map = Map::new();
                map.insert("ok".into(), Value::Bool(false));
                map.insert("error".into(), Value::String("APP_LAUNCH_FAILED".into()));
                map.insert("message".into(), Value::String(self.to_string()));
                map.insert(
                    "hint".into(),
                    Value::String(
                        "CoreDevice reported that the app failed to launch or terminated immediately. \
                         Retry `launch_app` with `kill_existing: false`, verify `bundle_id` is installed, \
                         or inspect device crash logs."
                            .into(),
                    ),
                );
                let mut details = Map::new();
                details.insert("bundle_id".into(), Value::String(bundle_id.clone()));
                if let Some(c) = code {
                    details.insert("coredevice_code".into(), serde_json::json!(c));
                }
                map.insert("details".into(), Value::Object(details));
                Value::Object(map)
            }
            other => serde_json::json!({
                "ok": false,
                "error": other.code(),
                "message": other.to_string(),
            }),
        }
    }

    /// Serialize a mutating-call error envelope, ensuring any ambiguous timeout without explicit
    /// `outcome: "not_applied"` / `"not_sent"` is stamped with `outcome: "unknown"`,
    /// `retryable: false`, `side_effect: "uncertain"`, and an observe-first hint.
    pub fn to_json_envelope_for_mutation(&self) -> Value {
        let mut env = self.to_json_envelope();
        if let Some(obj) = env.as_object_mut() {
            let code = self.code();
            let explicit_outcome = obj
                .get("details")
                .and_then(|d| d.get("outcome"))
                .and_then(Value::as_str);
            let is_ambiguous_timeout =
                matches!(
                    code,
                    "TIMEOUT" | "AX_TIMEOUT" | "UPSTREAM_TIMEOUT" | "IPC_TIMEOUT"
                ) && !matches!(explicit_outcome, Some("not_applied" | "not_sent"));
            if self.is_unknown_outcome() || is_ambiguous_timeout {
                obj.insert("outcome".into(), Value::String("unknown".into()));
                obj.insert("retryable".into(), Value::Bool(false));
                obj.insert("side_effect".into(), Value::String("uncertain".into()));
                let needs_hint = obj
                    .get("hint")
                    .and_then(Value::as_str)
                    .is_none_or(|h| h.trim().is_empty() || h.contains("Unlock it and retry"));
                if needs_hint || is_ambiguous_timeout {
                    obj.insert("hint".into(), Value::String(UNKNOWN_OUTCOME_HINT.into()));
                }
                let details_slot = obj
                    .entry("details".to_owned())
                    .or_insert_with(|| Value::Object(Map::new()));
                if let Some(details_obj) = details_slot.as_object_mut() {
                    details_obj
                        .entry("outcome".to_owned())
                        .or_insert_with(|| Value::String("unknown".into()));
                    details_obj.insert("retryable".into(), Value::Bool(false));
                    details_obj
                        .entry("side_effect".to_owned())
                        .or_insert_with(|| Value::String("uncertain".into()));
                }
            }
        }
        env
    }
}

/// Platform-neutral structured outcome envelope shared across CLI, MCP, and Code Mode.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActionOutcome {
    pub ok: bool,
    pub action: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dry_run: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub blocked_reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub observation: Option<Value>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_iphone_protocol::ProtocolError;

    #[test]
    fn a_locked_device_is_a_named_error_not_a_timeout() {
        let err = CoreError::Protocol(ProtocolError::DeviceLocked {
            operation: "terminate_app".into(),
        });
        assert_eq!(err.code(), "DEVICE_LOCKED");

        let envelope = err.to_json_envelope();
        assert_eq!(envelope["error"], "DEVICE_LOCKED");
        // The fix has to be in the envelope; an agent should not have to decode
        // a timeout to learn that the phone is locked.
        let hint = envelope["hint"].as_str().expect("hint present");
        assert!(hint.contains("Unlock"));
        assert!(hint.contains("AGENT_IPHONE_WAIT_UNLOCK_SECS"));
    }

    #[test]
    fn a_held_app_service_names_the_likely_holder() {
        let err = CoreError::with_hint(
            "APPSERVICE_UNAVAILABLE",
            "operation timed out",
            "Another host or process usually holds this iPhone's developer session",
        );
        assert_eq!(err.code(), "APPSERVICE_UNAVAILABLE");
        let envelope = err.to_json_envelope();
        assert_eq!(envelope["ok"], false);
        let hint = envelope["hint"].as_str().expect("hint present");
        assert!(hint.contains("developer session"));
    }

    #[test]
    fn protocol_timeout_emits_unknown_outcome_non_retryable_and_observe_first_hint() {
        let err = CoreError::Protocol(ProtocolError::Timeout("hid_tap timed out after 5s".into()));
        assert_eq!(err.code(), "TIMEOUT");
        assert!(err.is_unknown_outcome());

        let env = err.to_json_envelope();
        assert_eq!(env["ok"], false);
        assert_eq!(env["error"], "TIMEOUT");
        assert_eq!(env["outcome"], "unknown");
        assert_eq!(env["retryable"], false);
        assert_eq!(env["side_effect"], "uncertain");
        assert_eq!(env["details"]["outcome"], "unknown");
        assert_eq!(env["details"]["retryable"], false);
        assert_eq!(env["details"]["side_effect"], "uncertain");
        let hint = env["hint"].as_str().expect("hint must be present");
        assert!(
            !hint.contains("Unlock it and retry"),
            "must never emit blind-retry hint: {hint}"
        );
        assert!(
            hint.contains("Do not blindly retry") && hint.contains("observe"),
            "expected observe-first hint, got: {hint}"
        );
    }

    #[test]
    fn ipc_timeout_and_unknown_outcome_errors_preserve_wire_invariants() {
        for code in ["IPC_TIMEOUT", "ACTION_OUTCOME_UNKNOWN", "UNKNOWN_OUTCOME"] {
            let err = CoreError::coded(code, "post-dispatch transport failure");
            assert!(err.is_unknown_outcome(), "{code} must be unknown outcome");
            let env = err.to_json_envelope();
            assert_eq!(env["error"], code);
            assert_eq!(env["outcome"], "unknown");
            assert_eq!(env["retryable"], false);
            assert_eq!(env["side_effect"], "uncertain");
            assert_eq!(env["details"]["outcome"], "unknown");
            assert_eq!(env["details"]["retryable"], false);
            let hint = env["hint"].as_str().expect("observe-first hint");
            assert!(hint.contains("Do not blindly retry"));
        }

        // Explicit constructor preserves custom details while stamping unknown-outcome fields.
        let custom = CoreError::unknown_outcome(
            "HID_DISPATCH_ERROR",
            "connection reset mid-tap",
            None,
            serde_json::json!({ "action": "tap" }),
        );
        assert!(custom.is_unknown_outcome());
        let custom_env = custom.to_json_envelope();
        assert_eq!(custom_env["outcome"], "unknown");
        assert_eq!(custom_env["retryable"], false);
        assert_eq!(custom_env["side_effect"], "uncertain");
        assert_eq!(custom_env["details"]["action"], "tap");
        assert_eq!(custom_env["details"]["outcome"], "unknown");

        // Converting an arbitrary CoreError preserves its code and tags unknown outcome.
        let converted = CoreError::coded("PROTOCOL_ERROR", "broken pipe").into_unknown_outcome();
        assert_eq!(converted.code(), "PROTOCOL_ERROR");
        assert!(converted.is_unknown_outcome());
        let conv_env = converted.to_json_envelope();
        assert_eq!(conv_env["outcome"], "unknown");
        assert_eq!(conv_env["retryable"], false);

        // Mutating timeout without `outcome: "not_applied"` gets stamped by `to_json_envelope_for_mutation`.
        let mut_timeout =
            CoreError::coded("AX_TIMEOUT", "ax timed out").to_json_envelope_for_mutation();
        assert_eq!(mut_timeout["outcome"], "unknown");
        assert_eq!(mut_timeout["retryable"], false);
        assert_eq!(mut_timeout["side_effect"], "uncertain");

        // Explicit `outcome: "not_applied"` is NOT misclassified as unknown outcome.
        let pre_dispatch = CoreError::with_details(
            "TIMEOUT",
            "timed out before dispatch",
            None,
            serde_json::json!({ "outcome": "not_applied" }),
        );
        assert!(!pre_dispatch.is_unknown_outcome());
        let pre_env = pre_dispatch.to_json_envelope_for_mutation();
        assert!(pre_env.get("outcome").is_none());
        assert_eq!(pre_env["details"]["outcome"], "not_applied");
    }
}

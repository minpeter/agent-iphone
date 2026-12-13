//! Platform-neutral errors and structured action outcomes for `agent-iphone-core`.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use thiserror::Error;

pub type CoreResult<T> = Result<T, CoreError>;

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
                if let Some(h) = hint {
                    map.insert("hint".into(), Value::String(h.clone()));
                }
                if !details.is_null() && details.as_object().is_none_or(|o| !o.is_empty()) {
                    map.insert("details".into(), details.clone());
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
            // A timeout is where a locked phone usually lands when the build
            // exposes no lock query, so name the possibility and the fix.
            Self::Protocol(agent_iphone_protocol::ProtocolError::Timeout(_)) => {
                serde_json::json!({
                    "ok": false,
                    "error": "TIMEOUT",
                    "message": self.to_string(),
                    "hint": "If the iPhone is on its lock screen or its display is off, iOS stops answering \
                             app and accessibility services. Unlock it and retry, or run `agent-iphone wait-auth`.",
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
}

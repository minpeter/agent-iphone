//! iOS <27 WebDriverAgent (WDA) HTTP fallback boundary (`#6`).
//!
//! Routes iOS 27+ devices to native CoreDevice / RemoteXPC (`CoreDeviceNative`) and
//! iOS 17..=26 devices to the WDA HTTP fallback (`WdaHttpFallback`), providing pure-Rust
//! WDA endpoint configuration and W3C/WDA HTTP request builders (session, tap, screenshot,
//! source).

use std::collections::BTreeMap;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{Value as JsonValue, json};

use crate::error::{ProtocolError, ProtocolResult};
use crate::preflight::IosOsVersion;

/// Default local WDA HTTP endpoint port (forwarded over USB or Wi-Fi).
pub const DEFAULT_WDA_PORT: u16 = 8100;

/// Default local WDA MJPEG screen stream port.
pub const DEFAULT_WDA_MJPEG_PORT: u16 = 9100;

/// Default WebDriverAgent runner bundle identifier.
pub const DEFAULT_WDA_RUNNER_BUNDLE_ID: &str = "com.facebook.WebDriverAgentRunner.xctrunner";

/// Default WDA HTTP connect timeout.
pub const DEFAULT_WDA_CONNECT_TIMEOUT: Duration = Duration::from_secs(5);

/// Default WDA HTTP request timeout.
pub const DEFAULT_WDA_REQUEST_TIMEOUT: Duration = Duration::from_secs(15);

/// Transport strategy selected automatically from the target device's iOS version.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "strategy", rename_all = "snake_case")]
pub enum TransportStrategy {
    /// iOS 27.0+: native CoreDevice / UniversalHID / DisplayService / RemoteAX.
    CoreDeviceNative,
    /// iOS 17.0–26.x: zero-Xcode WebDriverAgent HTTP fallback.
    WdaHttpFallback,
    /// iOS <17.0: unsupported legacy OS.
    UnsupportedLegacy { major: u16, minor: u16 },
}

impl TransportStrategy {
    /// Select the transport strategy for an iOS `(major, minor)` version.
    ///
    /// - `iOS >= 27` -> [`TransportStrategy::CoreDeviceNative`]
    /// - `iOS 17..=26` -> [`TransportStrategy::WdaHttpFallback`]
    /// - `iOS < 17` -> [`TransportStrategy::UnsupportedLegacy`]
    pub const fn select_for_ios_version(major: u16, minor: u16) -> Self {
        if major >= 27 {
            Self::CoreDeviceNative
        } else if major >= 17 {
            Self::WdaHttpFallback
        } else {
            Self::UnsupportedLegacy { major, minor }
        }
    }

    /// Convenience wrapper accepting [`IosOsVersion`].
    pub const fn select_for_version(version: IosOsVersion) -> Self {
        Self::select_for_ios_version(version.major, version.minor)
    }

    pub const fn is_native(self) -> bool {
        matches!(self, Self::CoreDeviceNative)
    }

    pub const fn is_wda_fallback(self) -> bool {
        matches!(self, Self::WdaHttpFallback)
    }
}

/// Configuration for the WDA HTTP fallback client.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WdaClientConfig {
    pub base_url: String,
    pub mjpeg_port: u16,
    pub connect_timeout: Duration,
    pub request_timeout: Duration,
    pub wda_bundle_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_bundle_id: Option<String>,
}

impl Default for WdaClientConfig {
    fn default() -> Self {
        Self {
            base_url: format!("http://127.0.0.1:{DEFAULT_WDA_PORT}"),
            mjpeg_port: DEFAULT_WDA_MJPEG_PORT,
            connect_timeout: DEFAULT_WDA_CONNECT_TIMEOUT,
            request_timeout: DEFAULT_WDA_REQUEST_TIMEOUT,
            wda_bundle_id: DEFAULT_WDA_RUNNER_BUNDLE_ID.to_string(),
            target_bundle_id: None,
        }
    }
}

impl WdaClientConfig {
    /// Create a validated WDA HTTP client config from a base URL (e.g. `http://127.0.0.1:8100`).
    pub fn new(base_url: impl Into<String>) -> ProtocolResult<Self> {
        let raw = base_url.into();
        let trimmed = raw.trim().trim_end_matches('/').to_string();
        if !(trimmed.starts_with("http://") || trimmed.starts_with("https://")) {
            return Err(ProtocolError::InvalidArgument(format!(
                "WDA base_url must start with http:// or https://, got '{raw}'"
            )));
        }
        Ok(Self {
            base_url: trimmed,
            ..Self::default()
        })
    }

    /// Build a full endpoint URL for a relative WDA path (e.g. `/status`).
    pub fn endpoint_url(&self, path: &str) -> String {
        let base = self.base_url.trim_end_matches('/');
        let suffix = path.trim_start_matches('/');
        format!("{base}/{suffix}")
    }
}

/// HTTP verb for a constructed WDA fallback request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum WdaHttpMethod {
    Get,
    Post,
    Delete,
}

/// Output format requested from WDA's `/source` endpoint.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WdaSourceFormat {
    Xml,
    #[default]
    Json,
    Description,
}

impl WdaSourceFormat {
    pub const fn query_param(self) -> &'static str {
        match self {
            Self::Xml => "xml",
            Self::Json => "json",
            Self::Description => "description",
        }
    }
}

/// Transport-agnostic WDA HTTP request descriptor produced by the protocol request builders.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WdaHttpRequest {
    pub method: WdaHttpMethod,
    pub url: String,
    pub headers: BTreeMap<String, String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub body: Option<JsonValue>,
    pub timeout: Duration,
}

impl WdaHttpRequest {
    fn json_headers() -> BTreeMap<String, String> {
        let mut headers = BTreeMap::new();
        headers.insert("Accept".to_string(), "application/json".to_string());
        headers.insert("Content-Type".to_string(), "application/json".to_string());
        headers
    }
}

/// Build `GET /status` to probe WDA readiness.
pub fn build_wda_status_request(config: &WdaClientConfig) -> WdaHttpRequest {
    WdaHttpRequest {
        method: WdaHttpMethod::Get,
        url: config.endpoint_url("/status"),
        headers: WdaHttpRequest::json_headers(),
        body: None,
        timeout: config.connect_timeout,
    }
}

/// Build `POST /session` to create a WDA W3C session (optionally targeting `bundle_id`).
pub fn build_wda_create_session_request(
    config: &WdaClientConfig,
    bundle_id: Option<&str>,
) -> WdaHttpRequest {
    let resolved_bundle = bundle_id.or(config.target_bundle_id.as_deref());
    let mut always_match = serde_json::Map::new();
    if let Some(bid) = resolved_bundle {
        always_match.insert("bundleId".to_string(), JsonValue::String(bid.to_string()));
    }
    WdaHttpRequest {
        method: WdaHttpMethod::Post,
        url: config.endpoint_url("/session"),
        headers: WdaHttpRequest::json_headers(),
        body: Some(json!({
            "capabilities": {
                "alwaysMatch": always_match,
                "firstMatch": [{}]
            }
        })),
        timeout: config.request_timeout,
    }
}

/// Build `DELETE /session/{session_id}` to tear down an active WDA session.
pub fn build_wda_delete_session_request(
    config: &WdaClientConfig,
    session_id: &str,
) -> ProtocolResult<WdaHttpRequest> {
    validate_session_id(session_id)?;
    Ok(WdaHttpRequest {
        method: WdaHttpMethod::Delete,
        url: config.endpoint_url(&format!("/session/{session_id}")),
        headers: WdaHttpRequest::json_headers(),
        body: None,
        timeout: config.request_timeout,
    })
}

/// Build `POST /session/{session_id}/wda/tap/0` for a logical-point screen tap.
pub fn build_wda_tap_request(
    config: &WdaClientConfig,
    session_id: &str,
    x: f64,
    y: f64,
) -> ProtocolResult<WdaHttpRequest> {
    validate_session_id(session_id)?;
    if !x.is_finite() || !y.is_finite() || x < 0.0 || y < 0.0 {
        return Err(ProtocolError::InvalidArgument(format!(
            "tap coordinates must be finite and non-negative, got ({x}, {y})"
        )));
    }
    Ok(WdaHttpRequest {
        method: WdaHttpMethod::Post,
        url: config.endpoint_url(&format!("/session/{session_id}/wda/tap/0")),
        headers: WdaHttpRequest::json_headers(),
        body: Some(json!({ "x": x, "y": y })),
        timeout: config.request_timeout,
    })
}

/// Build `GET /screenshot` or `GET /session/{session_id}/screenshot`.
pub fn build_wda_screenshot_request(
    config: &WdaClientConfig,
    session_id: Option<&str>,
) -> ProtocolResult<WdaHttpRequest> {
    let path = match session_id {
        Some(sid) => {
            validate_session_id(sid)?;
            format!("/session/{sid}/screenshot")
        }
        None => "/screenshot".to_string(),
    };
    Ok(WdaHttpRequest {
        method: WdaHttpMethod::Get,
        url: config.endpoint_url(&path),
        headers: WdaHttpRequest::json_headers(),
        body: None,
        timeout: config.request_timeout,
    })
}

/// Build `GET /source?format=...` (or session-scoped `/session/{id}/source?format=...`).
pub fn build_wda_source_request(
    config: &WdaClientConfig,
    session_id: Option<&str>,
    format: WdaSourceFormat,
) -> ProtocolResult<WdaHttpRequest> {
    let base_path = match session_id {
        Some(sid) => {
            validate_session_id(sid)?;
            format!("/session/{sid}/source")
        }
        None => "/source".to_string(),
    };
    Ok(WdaHttpRequest {
        method: WdaHttpMethod::Get,
        url: config.endpoint_url(&format!("{base_path}?format={}", format.query_param())),
        headers: WdaHttpRequest::json_headers(),
        body: None,
        timeout: config.request_timeout,
    })
}

fn validate_session_id(session_id: &str) -> ProtocolResult<()> {
    let trimmed = session_id.trim();
    if trimmed.is_empty() || trimmed.contains('/') || trimmed.contains('?') || trimmed.contains('#')
    {
        return Err(ProtocolError::InvalidArgument(format!(
            "invalid WDA session_id '{session_id}'"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selects_transport_strategy_by_ios_version() {
        assert_eq!(
            TransportStrategy::select_for_ios_version(27, 0),
            TransportStrategy::CoreDeviceNative
        );
        assert_eq!(
            TransportStrategy::select_for_ios_version(27, 2),
            TransportStrategy::CoreDeviceNative
        );
        assert_eq!(
            TransportStrategy::select_for_ios_version(28, 1),
            TransportStrategy::CoreDeviceNative
        );
        assert_eq!(
            TransportStrategy::select_for_ios_version(26, 4),
            TransportStrategy::WdaHttpFallback
        );
        assert_eq!(
            TransportStrategy::select_for_ios_version(18, 3),
            TransportStrategy::WdaHttpFallback
        );
        assert_eq!(
            TransportStrategy::select_for_ios_version(17, 0),
            TransportStrategy::WdaHttpFallback
        );
        assert_eq!(
            TransportStrategy::select_for_ios_version(16, 7),
            TransportStrategy::UnsupportedLegacy {
                major: 16,
                minor: 7
            }
        );
        assert!(TransportStrategy::select_for_version(IosOsVersion::new(27, 2, 1)).is_native());
        assert!(
            TransportStrategy::select_for_version(IosOsVersion::new(18, 5, 0)).is_wda_fallback()
        );
    }

    #[test]
    fn builds_wda_session_tap_screenshot_and_source_requests() {
        let cfg = WdaClientConfig::new("http://127.0.0.1:8100/").unwrap();
        let status = build_wda_status_request(&cfg);
        assert_eq!(status.method, WdaHttpMethod::Get);
        assert_eq!(status.url, "http://127.0.0.1:8100/status");

        let create = build_wda_create_session_request(&cfg, Some("com.apple.Preferences"));
        assert_eq!(create.method, WdaHttpMethod::Post);
        assert_eq!(create.url, "http://127.0.0.1:8100/session");
        assert_eq!(
            create.body.as_ref().unwrap()["capabilities"]["alwaysMatch"]["bundleId"],
            "com.apple.Preferences"
        );

        let tap = build_wda_tap_request(&cfg, "sess-123", 120.5, 340.0).unwrap();
        assert_eq!(tap.method, WdaHttpMethod::Post);
        assert_eq!(tap.url, "http://127.0.0.1:8100/session/sess-123/wda/tap/0");
        assert_eq!(tap.body.as_ref().unwrap()["x"], 120.5);
        assert_eq!(tap.body.as_ref().unwrap()["y"], 340.0);

        let shot = build_wda_screenshot_request(&cfg, Some("sess-123")).unwrap();
        assert_eq!(
            shot.url,
            "http://127.0.0.1:8100/session/sess-123/screenshot"
        );

        let src = build_wda_source_request(&cfg, None, WdaSourceFormat::Json).unwrap();
        assert_eq!(src.url, "http://127.0.0.1:8100/source?format=json");

        let del = build_wda_delete_session_request(&cfg, "sess-123").unwrap();
        assert_eq!(del.method, WdaHttpMethod::Delete);
        assert_eq!(del.url, "http://127.0.0.1:8100/session/sess-123");
    }

    #[test]
    fn validates_wda_inputs() {
        assert!(WdaClientConfig::new("ftp://127.0.0.1:8100").is_err());
        let cfg = WdaClientConfig::default();
        assert!(build_wda_tap_request(&cfg, "bad/id", 10.0, 20.0).is_err());
        assert!(build_wda_tap_request(&cfg, "ok-id", -1.0, 20.0).is_err());
    }
}

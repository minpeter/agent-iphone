//! WebView CDP / Apple WebInspector (`com.apple.webinspector`) protocol bridge.
//!
//! Provides binary plist framing (`_rpc_reportIdentifier:`, `_rpc_forwardGetListing:`,
//! `_rpc_forwardSocketSetup:`, `_rpc_forwardSocketData:`), application/page target listing
//! parsers, and CDP `Runtime.evaluate` request/response framing for inspecting Safari and
//! embedded `WKWebView` contexts on iOS.

use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use uuid::Uuid;

use crate::error::{ProtocolError, ProtocolResult};
use crate::traffic::redact_sensitive_url_query;

/// Lockdown service name for Apple WebInspector.
pub const WEBINSPECTOR_SERVICE: &str = "com.apple.webinspector";
/// RSD shim service name for Apple WebInspector over CoreDevice tunnels.
pub const WEBINSPECTOR_RSD_SERVICE: &str = "com.apple.webinspector.shim.remote";

/// Maximum accepted WebInspector frame payload size (16 MiB).
pub const MAX_WEBINSPECTOR_FRAME_BYTES: usize = 16 * 1024 * 1024;

/// Selector names used by Apple's `webinspectord` RPC protocol.
pub const RPC_REPORT_IDENTIFIER: &str = "_rpc_reportIdentifier:";
pub const RPC_FORWARD_GET_LISTING: &str = "_rpc_forwardGetListing:";
pub const RPC_FORWARD_SOCKET_SETUP: &str = "_rpc_forwardSocketSetup:";
pub const RPC_FORWARD_SOCKET_DATA: &str = "_rpc_forwardSocketData:";
pub const RPC_REPORT_CONNECTED_APPS: &str = "_rpc_reportConnectedApplicationList:";
pub const RPC_APPLICATION_SENT_LISTING: &str = "_rpc_applicationSentListing:";
pub const RPC_APPLICATION_SENT_DATA: &str = "_rpc_applicationSentData:";

/// An inspectable iOS application reported by `webinspectord`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WebInspectorApp {
    pub app_id: String,
    pub bundle_id: String,
    pub name: String,
    pub is_active: bool,
    #[serde(default)]
    pub is_proxy: bool,
}

/// An inspectable Safari tab or embedded `WKWebView` target.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WebViewTarget {
    pub app_id: String,
    pub page_id: u64,
    pub target_id: String,
    pub title: String,
    pub url: String,
    pub target_type: String,
    pub is_active: bool,
}

/// One WebInspector RPC message (`__selector` + `__argument` dictionary).
#[derive(Debug, Clone, PartialEq)]
pub struct WebInspectorMessage {
    pub selector: String,
    pub arguments: plist::Dictionary,
}

impl WebInspectorMessage {
    pub fn new(selector: impl Into<String>, arguments: plist::Dictionary) -> Self {
        Self {
            selector: selector.into(),
            arguments,
        }
    }

    /// Build `_rpc_reportIdentifier:` to register a host connection UUID with `webinspectord`.
    pub fn report_identifier(connection_id: &str) -> Self {
        let mut args = plist::Dictionary::new();
        args.insert(
            "WIRConnectionIdentifierKey".into(),
            plist::Value::String(connection_id.to_owned()),
        );
        Self::new(RPC_REPORT_IDENTIFIER, args)
    }

    /// Build `_rpc_forwardGetListing:` to enumerate pages/WebViews for `app_id`.
    pub fn forward_get_listing(connection_id: &str, app_id: &str) -> Self {
        let mut args = plist::Dictionary::new();
        args.insert(
            "WIRConnectionIdentifierKey".into(),
            plist::Value::String(connection_id.to_owned()),
        );
        args.insert(
            "WIRApplicationIdentifierKey".into(),
            plist::Value::String(app_id.to_owned()),
        );
        Self::new(RPC_FORWARD_GET_LISTING, args)
    }

    /// Build `_rpc_forwardSocketSetup:` to attach a CDP/WebKit Inspector socket to a page.
    pub fn forward_socket_setup(
        connection_id: &str,
        app_id: &str,
        page_id: u64,
        sender_key: &str,
    ) -> Self {
        let mut args = plist::Dictionary::new();
        args.insert(
            "WIRConnectionIdentifierKey".into(),
            plist::Value::String(connection_id.to_owned()),
        );
        args.insert(
            "WIRApplicationIdentifierKey".into(),
            plist::Value::String(app_id.to_owned()),
        );
        args.insert(
            "WIRPageIdentifierKey".into(),
            plist::Value::Integer(page_id.into()),
        );
        args.insert(
            "WIRSenderKey".into(),
            plist::Value::String(sender_key.to_owned()),
        );
        args.insert("WIRAutomaticallyPause".into(), plist::Value::Boolean(false));
        Self::new(RPC_FORWARD_SOCKET_SETUP, args)
    }

    /// Build `_rpc_forwardSocketData:` wrapping a JSON-encoded CDP / WebKit Inspector request.
    pub fn forward_socket_data(
        connection_id: &str,
        app_id: &str,
        page_id: u64,
        sender_key: &str,
        cdp_json: &[u8],
    ) -> Self {
        let mut args = plist::Dictionary::new();
        args.insert(
            "WIRConnectionIdentifierKey".into(),
            plist::Value::String(connection_id.to_owned()),
        );
        args.insert(
            "WIRApplicationIdentifierKey".into(),
            plist::Value::String(app_id.to_owned()),
        );
        args.insert(
            "WIRPageIdentifierKey".into(),
            plist::Value::Integer(page_id.into()),
        );
        args.insert(
            "WIRSenderKey".into(),
            plist::Value::String(sender_key.to_owned()),
        );
        args.insert(
            "WIRSocketDataKey".into(),
            plist::Value::Data(cdp_json.to_vec()),
        );
        Self::new(RPC_FORWARD_SOCKET_DATA, args)
    }

    /// Convert to a `plist::Value::Dictionary` with `__selector` and `__argument`.
    pub fn to_plist(&self) -> plist::Value {
        let mut root = plist::Dictionary::new();
        root.insert(
            "__selector".into(),
            plist::Value::String(self.selector.clone()),
        );
        root.insert(
            "__argument".into(),
            plist::Value::Dictionary(self.arguments.clone()),
        );
        plist::Value::Dictionary(root)
    }

    /// Parse a decoded `plist::Value` into a [`WebInspectorMessage`], transparently unwrapping
    /// `WIRFinalMessageKey` binary plist envelopes (up to depth 4).
    pub fn from_plist(value: &plist::Value) -> ProtocolResult<Self> {
        Self::from_plist_bounded(value, 0)
    }

    fn from_plist_bounded(value: &plist::Value, depth: usize) -> ProtocolResult<Self> {
        const MAX_WIR_ENVELOPE_DEPTH: usize = 4;
        if depth > MAX_WIR_ENVELOPE_DEPTH {
            return Err(ProtocolError::Service {
                service: WEBINSPECTOR_SERVICE.to_owned(),
                message: "WebInspector WIRFinalMessageKey nesting exceeded maximum depth"
                    .to_owned(),
            });
        }
        let dict = value
            .as_dictionary()
            .ok_or_else(|| ProtocolError::Service {
                service: WEBINSPECTOR_SERVICE.to_owned(),
                message: "expected top-level plist dictionary".to_owned(),
            })?;
        if let Some(inner_bytes) = dict
            .get("WIRFinalMessageKey")
            .and_then(plist::Value::as_data)
        {
            let inner_val: plist::Value = plist::from_bytes(inner_bytes)?;
            return Self::from_plist_bounded(&inner_val, depth + 1);
        }
        let selector = dict
            .get("__selector")
            .and_then(plist::Value::as_string)
            .ok_or_else(|| ProtocolError::Service {
                service: WEBINSPECTOR_SERVICE.to_owned(),
                message: "missing __selector in WebInspector message".to_owned(),
            })?
            .to_owned();
        let arguments = dict
            .get("__argument")
            .and_then(plist::Value::as_dictionary)
            .cloned()
            .unwrap_or_default();
        Ok(Self {
            selector,
            arguments,
        })
    }
}

/// Encode a [`WebInspectorMessage`] into a 4-byte big-endian length-prefixed `WIRFinalMessageKey`
/// XML-envelope plist frame compatible with iOS 11..=27+ `webinspectord` (`PlistService`).
pub fn encode_webinspector_frame(msg: &WebInspectorMessage) -> ProtocolResult<Vec<u8>> {
    let mut inner_bplist = Vec::new();
    plist::to_writer_binary(&mut inner_bplist, &msg.to_plist())?;
    let mut outer = plist::Dictionary::new();
    outer.insert(
        "WIRFinalMessageKey".into(),
        plist::Value::Data(inner_bplist),
    );
    let mut payload = Vec::new();
    plist::to_writer_xml(&mut payload, &plist::Value::Dictionary(outer))?;
    let len = u32::try_from(payload.len()).map_err(|_| {
        ProtocolError::InvalidArgument("WebInspector frame exceeds u32 length".to_owned())
    })?;
    let mut framed = Vec::with_capacity(4 + payload.len());
    framed.extend_from_slice(&len.to_be_bytes());
    framed.extend_from_slice(&payload);
    Ok(framed)
}

/// Encode a blank plist dictionary follow-up frame (`<dict/>`) appended after USB/RSD
/// `com.apple.webinspector` writes to flush `webinspectord`'s `PlistService` reader loop.
pub fn encode_webinspector_blank_followup_frame() -> ProtocolResult<Vec<u8>> {
    let empty = plist::Dictionary::new();
    let mut payload = Vec::new();
    plist::to_writer_xml(&mut payload, &plist::Value::Dictionary(empty))?;
    let len = u32::try_from(payload.len()).map_err(|_| {
        ProtocolError::InvalidArgument("WebInspector blank frame exceeds u32 length".to_owned())
    })?;
    let mut framed = Vec::with_capacity(4 + payload.len());
    framed.extend_from_slice(&len.to_be_bytes());
    framed.extend_from_slice(&payload);
    Ok(framed)
}

/// Decode a 4-byte big-endian length-prefixed binary plist frame into a [`WebInspectorMessage`].
pub fn decode_webinspector_frame(bytes: &[u8]) -> ProtocolResult<WebInspectorMessage> {
    if bytes.len() < 4 {
        return Err(ProtocolError::Service {
            service: WEBINSPECTOR_SERVICE.to_owned(),
            message: "truncated WebInspector frame header".to_owned(),
        });
    }
    let len = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    if len > MAX_WEBINSPECTOR_FRAME_BYTES {
        return Err(ProtocolError::Service {
            service: WEBINSPECTOR_SERVICE.to_owned(),
            message: format!("WebInspector frame too large ({len} bytes)"),
        });
    }
    if bytes.len() < 4 + len {
        return Err(ProtocolError::Service {
            service: WEBINSPECTOR_SERVICE.to_owned(),
            message: format!(
                "incomplete WebInspector frame: expected {} payload bytes, got {}",
                len,
                bytes.len() - 4
            ),
        });
    }
    let value: plist::Value = plist::from_bytes(&bytes[4..4 + len])?;
    WebInspectorMessage::from_plist(&value)
}

/// Parse `_rpc_reportConnectedApplicationList:` arguments into [`WebInspectorApp`] entries.
pub fn parse_connected_applications(msg: &WebInspectorMessage) -> Vec<WebInspectorApp> {
    let Some(app_dict) = msg
        .arguments
        .get("WIRApplicationDictionaryKey")
        .and_then(plist::Value::as_dictionary)
    else {
        return Vec::new();
    };
    let mut apps = Vec::new();
    for (app_id, entry) in app_dict {
        let Some(d) = entry.as_dictionary() else {
            continue;
        };
        let bundle_id = d
            .get("WIRApplicationBundleIdentifierKey")
            .and_then(plist::Value::as_string)
            .unwrap_or_default()
            .to_owned();
        let name = d
            .get("WIRApplicationNameKey")
            .and_then(plist::Value::as_string)
            .unwrap_or(&bundle_id)
            .to_owned();
        let is_active = d
            .get("WIRIsApplicationActiveKey")
            .and_then(plist::Value::as_unsigned_integer)
            .map(|v| v != 0)
            .or_else(|| {
                d.get("WIRIsApplicationActiveKey")
                    .and_then(plist::Value::as_boolean)
            })
            .unwrap_or(false);
        let is_proxy = d
            .get("WIRIsApplicationProxyKey")
            .and_then(plist::Value::as_boolean)
            .unwrap_or(false);
        apps.push(WebInspectorApp {
            app_id: app_id.clone(),
            bundle_id,
            name,
            is_active,
            is_proxy,
        });
    }
    apps
}

/// Parse `_rpc_applicationSentListing:` arguments into [`WebViewTarget`] entries.
pub fn parse_application_listing(msg: &WebInspectorMessage) -> Vec<WebViewTarget> {
    let app_id = msg
        .arguments
        .get("WIRApplicationIdentifierKey")
        .and_then(plist::Value::as_string)
        .unwrap_or_default()
        .to_owned();
    let Some(listing) = msg
        .arguments
        .get("WIRListingKey")
        .and_then(plist::Value::as_dictionary)
    else {
        return Vec::new();
    };
    let mut targets = Vec::new();
    for (key, val) in listing {
        let Some(d) = val.as_dictionary() else {
            continue;
        };
        let page_id = d
            .get("WIRPageIdentifierKey")
            .and_then(plist::Value::as_unsigned_integer)
            .or_else(|| key.parse::<u64>().ok())
            .unwrap_or(0);
        let title = d
            .get("WIRTitleKey")
            .and_then(plist::Value::as_string)
            .unwrap_or_default()
            .to_owned();
        let url = d
            .get("WIRURLKey")
            .and_then(plist::Value::as_string)
            .unwrap_or_default()
            .to_owned();
        let target_type = d
            .get("WIRTypeKey")
            .and_then(plist::Value::as_string)
            .unwrap_or("WIRTypeWebPage")
            .to_owned();
        let is_active = d
            .get("WIRConnectionIdentifierKey")
            .and_then(plist::Value::as_string)
            .is_none();
        targets.push(WebViewTarget {
            target_id: format!("{app_id}:{page_id}"),
            app_id: app_id.clone(),
            page_id,
            title,
            url,
            target_type,
            is_active,
        });
    }
    targets.sort_by_key(|t| t.page_id);
    targets
}

/// Extract raw CDP JSON bytes from `_rpc_applicationSentData:`.
pub fn extract_socket_data(msg: &WebInspectorMessage) -> Option<&[u8]> {
    msg.arguments
        .get("WIRMessageDataKey")
        .or_else(|| msg.arguments.get("WIRSocketDataKey"))
        .and_then(plist::Value::as_data)
}

/// Chrome DevTools Protocol / WebKit Inspector JSON-RPC request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CdpRequest {
    pub id: u64,
    pub method: String,
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub params: Value,
}

/// Chrome DevTools Protocol / WebKit Inspector JSON-RPC response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CdpResponse {
    #[serde(default)]
    pub id: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<Value>,
}

/// Parsed outcome of a `Runtime.evaluate` call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CdpEvalResult {
    pub value: Value,
    pub value_type: String,
    #[serde(default)]
    pub was_thrown: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exception_description: Option<String>,
}

/// Incoming CDP / WebKit Inspector event notification (`method` + `params`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CdpEvent {
    pub method: String,
    #[serde(default)]
    pub params: Value,
}

/// Normalized console log entry parsed from `Console.messageAdded` or `Runtime.consoleAPICalled`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CdpConsoleEntry {
    pub level: String,
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub line: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub column: Option<u64>,
}

/// Normalized network entry parsed from `Network.requestWillBeSent` / `Network.responseReceived`
/// with sensitive query tokens redacted.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CdpNetworkEntry {
    pub request_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub method: Option<String>,
    pub url_redacted: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<u16>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mime_type: Option<String>,
}

/// Generate a fresh uppercase connection identifier suitable for `WIRConnectionIdentifierKey`.
pub fn new_connection_id() -> String {
    Uuid::new_v4().to_string().to_uppercase()
}

/// Build a CDP `Runtime.evaluate` request JSON payload.
pub fn build_cdp_evaluate_request(
    id: u64,
    expression: &str,
    return_by_value: bool,
    await_promise: bool,
) -> CdpRequest {
    CdpRequest {
        id,
        method: "Runtime.evaluate".to_owned(),
        params: json!({
            "expression": expression,
            "returnByValue": return_by_value,
            "awaitPromise": await_promise,
            "includeCommandLineAPI": true,
        }),
    }
}

/// Build a CDP `DOM.getDocument` request.
pub fn build_cdp_dom_get_document_request(id: u64, depth: i64) -> CdpRequest {
    CdpRequest {
        id,
        method: "DOM.getDocument".to_owned(),
        params: json!({ "depth": depth }),
    }
}

/// Build a CDP `DOM.getOuterHTML` request for `node_id`.
pub fn build_cdp_dom_get_outer_html_request(id: u64, node_id: i64) -> CdpRequest {
    CdpRequest {
        id,
        method: "DOM.getOuterHTML".to_owned(),
        params: json!({ "nodeId": node_id }),
    }
}

/// Build a CDP `DOM.querySelectorAll` request for `node_id` and CSS `selector`.
pub fn build_cdp_dom_query_selector_all_request(
    id: u64,
    node_id: i64,
    selector: &str,
) -> CdpRequest {
    CdpRequest {
        id,
        method: "DOM.querySelectorAll".to_owned(),
        params: json!({ "nodeId": node_id, "selector": selector }),
    }
}

/// Build a `Runtime.evaluate` JS fallback expression for reading outerHTML or CSS-matched nodes
/// when WebKit's `DOM` domain is unavailable or restricted on a target page.
pub fn build_dom_fallback_js_expression(selector: Option<&str>) -> String {
    match selector.map(str::trim).filter(|s| !s.is_empty()) {
        Some(sel) => {
            let escaped = serde_json::to_string(sel).unwrap_or_else(|_| "\"*\"".to_owned());
            format!(
                "Array.from(document.querySelectorAll({escaped})).slice(0, 64).map(el => el.outerHTML)"
            )
        }
        None => "document.documentElement ? document.documentElement.outerHTML : ''".to_owned(),
    }
}

/// Build a CDP `Console.enable` request.
pub fn build_cdp_console_enable_request(id: u64) -> CdpRequest {
    CdpRequest {
        id,
        method: "Console.enable".to_owned(),
        params: json!({}),
    }
}

/// Build a CDP `Runtime.enable` request.
pub fn build_cdp_runtime_enable_request(id: u64) -> CdpRequest {
    CdpRequest {
        id,
        method: "Runtime.enable".to_owned(),
        params: json!({}),
    }
}

/// Build a CDP `Network.enable` request.
pub fn build_cdp_network_enable_request(id: u64) -> CdpRequest {
    CdpRequest {
        id,
        method: "Network.enable".to_owned(),
        params: json!({}),
    }
}

/// Extract `root.nodeId` from a `DOM.getDocument` [`CdpResponse`].
pub fn parse_cdp_dom_root_node_id(response: &CdpResponse) -> ProtocolResult<i64> {
    if let Some(err) = &response.error {
        return Err(ProtocolError::Service {
            service: WEBINSPECTOR_SERVICE.to_owned(),
            message: format!("DOM.getDocument CDP error: {err}"),
        });
    }
    response
        .result
        .as_ref()
        .and_then(|r| r.get("root"))
        .and_then(|root| root.get("nodeId"))
        .and_then(Value::as_i64)
        .ok_or_else(|| ProtocolError::Service {
            service: WEBINSPECTOR_SERVICE.to_owned(),
            message: "DOM.getDocument response missing root.nodeId".to_owned(),
        })
}

/// Extract `outerHTML` from a `DOM.getOuterHTML` [`CdpResponse`].
pub fn parse_cdp_dom_outer_html(response: &CdpResponse) -> ProtocolResult<String> {
    if let Some(err) = &response.error {
        return Err(ProtocolError::Service {
            service: WEBINSPECTOR_SERVICE.to_owned(),
            message: format!("DOM.getOuterHTML CDP error: {err}"),
        });
    }
    response
        .result
        .as_ref()
        .and_then(|r| r.get("outerHTML"))
        .and_then(Value::as_str)
        .map(ToOwned::to_owned)
        .ok_or_else(|| ProtocolError::Service {
            service: WEBINSPECTOR_SERVICE.to_owned(),
            message: "DOM.getOuterHTML response missing outerHTML".to_owned(),
        })
}

/// Extract `nodeIds` from a `DOM.querySelectorAll` [`CdpResponse`].
pub fn parse_cdp_dom_node_ids(response: &CdpResponse) -> ProtocolResult<Vec<i64>> {
    if let Some(err) = &response.error {
        return Err(ProtocolError::Service {
            service: WEBINSPECTOR_SERVICE.to_owned(),
            message: format!("DOM.querySelectorAll CDP error: {err}"),
        });
    }
    let arr = response
        .result
        .as_ref()
        .and_then(|r| r.get("nodeIds"))
        .and_then(Value::as_array)
        .ok_or_else(|| ProtocolError::Service {
            service: WEBINSPECTOR_SERVICE.to_owned(),
            message: "DOM.querySelectorAll response missing nodeIds".to_owned(),
        })?;
    Ok(arr.iter().filter_map(Value::as_i64).collect())
}

/// Parse a `Console.messageAdded` or `Runtime.consoleAPICalled` CDP event into a [`CdpConsoleEntry`].
pub fn parse_cdp_console_event(event: &CdpEvent) -> Option<CdpConsoleEntry> {
    match event.method.as_str() {
        "Console.messageAdded" => {
            let msg = event.params.get("message")?;
            let level = msg
                .get("level")
                .and_then(Value::as_str)
                .unwrap_or("log")
                .to_owned();
            let text = msg
                .get("text")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            let url = msg
                .get("url")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(redact_sensitive_url_query);
            let line = msg.get("line").and_then(Value::as_u64);
            let column = msg.get("column").and_then(Value::as_u64);
            Some(CdpConsoleEntry {
                level,
                text,
                url,
                line,
                column,
            })
        }
        "Runtime.consoleAPICalled" => {
            let level = event
                .params
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or("log")
                .to_owned();
            let text = event
                .params
                .get("args")
                .and_then(Value::as_array)
                .map(|args| {
                    args.iter()
                        .filter_map(|a| {
                            a.get("value")
                                .map(|v| match v {
                                    Value::String(s) => s.clone(),
                                    other => other.to_string(),
                                })
                                .or_else(|| {
                                    a.get("description")
                                        .and_then(Value::as_str)
                                        .map(ToOwned::to_owned)
                                })
                        })
                        .collect::<Vec<_>>()
                        .join(" ")
                })
                .unwrap_or_default();
            let frame = event
                .params
                .get("stackTrace")
                .and_then(|st| st.get("callFrames"))
                .and_then(Value::as_array)
                .and_then(|frames| frames.first());
            let url = frame
                .and_then(|f| f.get("url"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(redact_sensitive_url_query);
            let line = frame
                .and_then(|f| f.get("lineNumber"))
                .and_then(Value::as_u64);
            let column = frame
                .and_then(|f| f.get("columnNumber"))
                .and_then(Value::as_u64);
            Some(CdpConsoleEntry {
                level,
                text,
                url,
                line,
                column,
            })
        }
        _ => None,
    }
}

/// Parse a `Network.requestWillBeSent` or `Network.responseReceived` CDP event into a
/// [`CdpNetworkEntry`], automatically redacting sensitive query parameter tokens.
pub fn parse_cdp_network_event(event: &CdpEvent) -> Option<CdpNetworkEntry> {
    match event.method.as_str() {
        "Network.requestWillBeSent" => {
            let request_id = event
                .params
                .get("requestId")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            let req = event.params.get("request")?;
            let raw_url = req.get("url").and_then(Value::as_str)?;
            let method = req
                .get("method")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned);
            Some(CdpNetworkEntry {
                request_id,
                method,
                url_redacted: redact_sensitive_url_query(raw_url),
                status: None,
                mime_type: None,
            })
        }
        "Network.responseReceived" => {
            let request_id = event
                .params
                .get("requestId")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            let resp = event.params.get("response")?;
            let raw_url = resp.get("url").and_then(Value::as_str).unwrap_or_default();
            let status = resp
                .get("status")
                .and_then(Value::as_u64)
                .and_then(|s| u16::try_from(s).ok());
            let mime_type = resp
                .get("mimeType")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned);
            Some(CdpNetworkEntry {
                request_id,
                method: None,
                url_redacted: redact_sensitive_url_query(raw_url),
                status,
                mime_type,
            })
        }
        _ => None,
    }
}

/// Parse a `Runtime.evaluate` [`CdpResponse`] into a structured [`CdpEvalResult`].
pub fn parse_cdp_evaluate_response(response: &CdpResponse) -> ProtocolResult<CdpEvalResult> {
    if let Some(err) = &response.error {
        return Err(ProtocolError::Service {
            service: WEBINSPECTOR_SERVICE.to_owned(),
            message: format!("CDP error: {err}"),
        });
    }
    let result = response
        .result
        .as_ref()
        .ok_or_else(|| ProtocolError::Service {
            service: WEBINSPECTOR_SERVICE.to_owned(),
            message: "CDP response missing `result`".to_owned(),
        })?;
    let was_thrown = result
        .get("wasThrown")
        .and_then(Value::as_bool)
        .unwrap_or(false)
        || result.get("exceptionDetails").is_some();
    let exception_description = result
        .get("exceptionDetails")
        .and_then(|d| {
            d.get("exception")
                .and_then(|e| e.get("description"))
                .and_then(Value::as_str)
                .or_else(|| d.get("text").and_then(Value::as_str))
        })
        .map(ToOwned::to_owned);
    let inner = result.get("result").unwrap_or(result);
    let value_type = inner
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or("undefined")
        .to_owned();
    let value = inner.get("value").cloned().unwrap_or(Value::Null);
    Ok(CdpEvalResult {
        value,
        value_type,
        was_thrown,
        exception_description,
    })
}

/// Write one length-prefixed binary plist [`WebInspectorMessage`] to an async stream,
/// followed by a blank dictionary flush frame required by USB `com.apple.webinspector`.
pub async fn write_webinspector_message<S>(
    stream: &mut S,
    msg: &WebInspectorMessage,
) -> ProtocolResult<()>
where
    S: AsyncWrite + Unpin + ?Sized,
{
    write_webinspector_message_with_followup(stream, msg, true).await
}

/// Write one length-prefixed [`WebInspectorMessage`], optionally appending a blank
/// `<dict/>` follow-up frame to flush USB `webinspectord` readers on large payloads.
pub async fn write_webinspector_message_with_followup<S>(
    stream: &mut S,
    msg: &WebInspectorMessage,
    send_blank_followup: bool,
) -> ProtocolResult<()>
where
    S: AsyncWrite + Unpin + ?Sized,
{
    let frame = encode_webinspector_frame(msg)?;
    stream.write_all(&frame).await?;
    if send_blank_followup {
        let blank = encode_webinspector_blank_followup_frame()?;
        stream.write_all(&blank).await?;
    }
    stream.flush().await?;
    Ok(())
}

/// Read one length-prefixed plist [`WebInspectorMessage`] from an async stream,
/// reassembling `WIRPartialMessageKey` + `WIRFinalMessageKey` multi-chunk packets automatically.
pub async fn read_webinspector_message<S>(stream: &mut S) -> ProtocolResult<WebInspectorMessage>
where
    S: AsyncRead + Unpin + ?Sized,
{
    let mut partial_buf: Vec<u8> = Vec::new();
    loop {
        let mut hdr = [0u8; 4];
        stream.read_exact(&mut hdr).await?;
        let len = u32::from_be_bytes(hdr) as usize;
        if len > MAX_WEBINSPECTOR_FRAME_BYTES
            || partial_buf.len().saturating_add(len) > MAX_WEBINSPECTOR_FRAME_BYTES
        {
            return Err(ProtocolError::Service {
                service: WEBINSPECTOR_SERVICE.to_owned(),
                message: format!("WebInspector frame too large ({len} bytes)"),
            });
        }
        let mut payload = vec![0u8; len];
        stream.read_exact(&mut payload).await?;
        let value: plist::Value = plist::from_bytes(&payload)?;
        if let Some(dict) = value.as_dictionary() {
            if dict.is_empty() {
                continue;
            }
            if let Some(chunk) = dict
                .get("WIRPartialMessageKey")
                .and_then(plist::Value::as_data)
            {
                partial_buf.extend_from_slice(chunk);
                continue;
            }
            if let Some(final_chunk) = dict
                .get("WIRFinalMessageKey")
                .and_then(plist::Value::as_data)
            {
                if partial_buf.is_empty() {
                    let inner: plist::Value = plist::from_bytes(final_chunk)?;
                    return WebInspectorMessage::from_plist(&inner);
                }
                partial_buf.extend_from_slice(final_chunk);
                let inner: plist::Value = plist::from_bytes(&partial_buf)?;
                return WebInspectorMessage::from_plist(&inner);
            }
        }
        return WebInspectorMessage::from_plist(&value);
    }
}

/// Enumerate inspectable iOS applications and `WKWebView`/Safari page targets over a connected
/// `com.apple.webinspector` stream.
pub async fn run_webinspector_list_over_stream<S>(
    stream: &mut S,
    timeout: Duration,
) -> ProtocolResult<(Vec<WebInspectorApp>, Vec<WebViewTarget>)>
where
    S: AsyncRead + AsyncWrite + Unpin + ?Sized,
{
    let conn_id = new_connection_id();
    let deadline = tokio::time::Instant::now() + timeout.max(Duration::from_millis(250));
    write_webinspector_message(stream, &WebInspectorMessage::report_identifier(&conn_id)).await?;

    let mut apps: Vec<WebInspectorApp> = Vec::new();
    let mut targets: Vec<WebViewTarget> = Vec::new();
    let mut pending_listings = 0usize;
    let mut saw_connected_apps = false;

    loop {
        let now = tokio::time::Instant::now();
        if now >= deadline {
            break;
        }
        let step_wait = if saw_connected_apps && pending_listings == 0 {
            Duration::from_millis(120).min(deadline.saturating_duration_since(now))
        } else {
            Duration::from_millis(800).min(deadline.saturating_duration_since(now))
        };
        let Ok(msg_res) = tokio::time::timeout(step_wait, read_webinspector_message(stream)).await
        else {
            if saw_connected_apps {
                break;
            }
            return Err(ProtocolError::Service {
                service: WEBINSPECTOR_SERVICE.to_owned(),
                message: "WebInspector did not report connected applications (ensure the iPhone is unlocked and Settings > Apps > Safari > Advanced > Web Inspector is enabled)".into(),
            });
        };
        let msg = match msg_res {
            Ok(m) => m,
            Err(ProtocolError::Io(ref e))
                if e.kind() == std::io::ErrorKind::UnexpectedEof && saw_connected_apps =>
            {
                break;
            }
            Err(err) => return Err(err),
        };
        match msg.selector.as_str() {
            RPC_REPORT_CONNECTED_APPS => {
                saw_connected_apps = true;
                let discovered = parse_connected_applications(&msg);
                for app in discovered {
                    if !apps.iter().any(|a| a.app_id == app.app_id) {
                        write_webinspector_message(
                            stream,
                            &WebInspectorMessage::forward_get_listing(&conn_id, &app.app_id),
                        )
                        .await?;
                        pending_listings += 1;
                        apps.push(app);
                    }
                }
                if apps.is_empty() {
                    break;
                }
            }
            RPC_APPLICATION_SENT_LISTING => {
                pending_listings = pending_listings.saturating_sub(1);
                for t in parse_application_listing(&msg) {
                    targets.retain(|existing| existing.target_id != t.target_id);
                    targets.push(t);
                }
                if saw_connected_apps && pending_listings == 0 {
                    break;
                }
            }
            _ => {}
        }
    }

    targets.sort_by(|a, b| {
        a.app_id
            .cmp(&b.app_id)
            .then_with(|| a.page_id.cmp(&b.page_id))
    });
    Ok((apps, targets))
}

/// Evaluate a JavaScript expression via CDP `Runtime.evaluate` against `(app_id, page_id)`
/// (or the first discovered active `WKWebView`/Safari page when omitted) over a connected
/// `com.apple.webinspector` stream.
pub async fn run_webinspector_eval_over_stream<S>(
    stream: &mut S,
    app_id: Option<&str>,
    page_id: Option<u64>,
    expression: &str,
    await_promise: bool,
    timeout: Duration,
) -> ProtocolResult<CdpEvalResult>
where
    S: AsyncRead + AsyncWrite + Unpin + ?Sized,
{
    if expression.trim().is_empty() {
        return Err(ProtocolError::InvalidArgument(
            "webview_eval expression must not be empty".into(),
        ));
    }
    let conn_id = new_connection_id();
    let sender_key = new_connection_id();
    let deadline = tokio::time::Instant::now() + timeout.max(Duration::from_millis(500));
    write_webinspector_message(stream, &WebInspectorMessage::report_identifier(&conn_id)).await?;

    let (resolved_app, resolved_page) = match (
        app_id.map(str::trim).filter(|s| !s.is_empty()),
        page_id,
    ) {
        (Some(a), Some(p)) => (a.to_owned(), p),
        (opt_app, opt_page) => {
            // Discover connected apps & listings inside the same session to pick the target page.
            let mut found: Option<(String, u64)> = None;
            let mut requested_apps = Vec::new();
            while tokio::time::Instant::now() < deadline && found.is_none() {
                let rem = deadline.saturating_duration_since(tokio::time::Instant::now());
                let msg = tokio::time::timeout(rem, read_webinspector_message(stream))
                    .await
                    .map_err(|_| {
                        ProtocolError::Timeout(
                            "WebInspector timed out discovering active WebView target".into(),
                        )
                    })??;
                match msg.selector.as_str() {
                    RPC_REPORT_CONNECTED_APPS => {
                        let apps = parse_connected_applications(&msg);
                        if apps.is_empty() {
                            return Err(ProtocolError::Service {
                                service: WEBINSPECTOR_SERVICE.to_owned(),
                                message: "No inspectable WebView/Safari applications connected"
                                    .into(),
                            });
                        }
                        for app in apps {
                            if opt_app.is_none_or(|want| {
                                app.app_id == want || app.bundle_id.eq_ignore_ascii_case(want)
                            }) && !requested_apps.contains(&app.app_id)
                            {
                                write_webinspector_message(
                                    stream,
                                    &WebInspectorMessage::forward_get_listing(
                                        &conn_id,
                                        &app.app_id,
                                    ),
                                )
                                .await?;
                                requested_apps.push(app.app_id);
                            }
                        }
                        if requested_apps.is_empty() {
                            return Err(ProtocolError::Service {
                                service: WEBINSPECTOR_SERVICE.to_owned(),
                                message: format!(
                                    "Requested WebView app {opt_app:?} not found among connected apps"
                                ),
                            });
                        }
                    }
                    RPC_APPLICATION_SENT_LISTING => {
                        for t in parse_application_listing(&msg) {
                            if opt_page.is_none_or(|want_p| t.page_id == want_p) {
                                found = Some((t.app_id, t.page_id));
                                break;
                            }
                        }
                    }
                    _ => {}
                }
            }
            found.ok_or_else(|| ProtocolError::Service {
                service: WEBINSPECTOR_SERVICE.to_owned(),
                message: "No inspectable WebView page target found".into(),
            })?
        }
    };

    write_webinspector_message(
        stream,
        &WebInspectorMessage::forward_socket_setup(
            &conn_id,
            &resolved_app,
            resolved_page,
            &sender_key,
        ),
    )
    .await?;

    let req_id = 1u64;
    let cdp_req = build_cdp_evaluate_request(req_id, expression, true, await_promise);
    let cdp_bytes = serde_json::to_vec(&cdp_req)?;
    write_webinspector_message(
        stream,
        &WebInspectorMessage::forward_socket_data(
            &conn_id,
            &resolved_app,
            resolved_page,
            &sender_key,
            &cdp_bytes,
        ),
    )
    .await?;

    while tokio::time::Instant::now() < deadline {
        let rem = deadline.saturating_duration_since(tokio::time::Instant::now());
        let msg = tokio::time::timeout(rem, read_webinspector_message(stream))
            .await
            .map_err(|_| {
                ProtocolError::Timeout("Timed out waiting for CDP Runtime.evaluate reply".into())
            })??;
        if msg.selector == RPC_APPLICATION_SENT_DATA
            && let Some(raw_json) = extract_socket_data(&msg)
            && let Ok(cdp_resp) = serde_json::from_slice::<CdpResponse>(raw_json)
            && cdp_resp.id == Some(req_id)
        {
            return parse_cdp_evaluate_response(&cdp_resp);
        }
    }

    Err(ProtocolError::Timeout(
        "WebInspector stream expired before CDP Runtime.evaluate response arrived".into(),
    ))
}

async fn send_cdp_request<S>(
    stream: &mut S,
    conn_id: &str,
    app_id: &str,
    page_id: u64,
    sender_key: &str,
    req: &CdpRequest,
) -> ProtocolResult<()>
where
    S: AsyncWrite + Unpin + ?Sized,
{
    let bytes = serde_json::to_vec(req)?;
    write_webinspector_message(
        stream,
        &WebInspectorMessage::forward_socket_data(conn_id, app_id, page_id, sender_key, &bytes),
    )
    .await
}

async fn wait_for_cdp_response<S>(
    stream: &mut S,
    req_id: u64,
    deadline: tokio::time::Instant,
) -> ProtocolResult<CdpResponse>
where
    S: AsyncRead + Unpin + ?Sized,
{
    while tokio::time::Instant::now() < deadline {
        let rem = deadline.saturating_duration_since(tokio::time::Instant::now());
        let msg = tokio::time::timeout(rem, read_webinspector_message(stream))
            .await
            .map_err(|_| {
                ProtocolError::Timeout(format!("Timed out waiting for CDP reply id={req_id}"))
            })??;
        if msg.selector == RPC_APPLICATION_SENT_DATA
            && let Some(raw_json) = extract_socket_data(&msg)
            && let Ok(cdp_resp) = serde_json::from_slice::<CdpResponse>(raw_json)
            && cdp_resp.id == Some(req_id)
        {
            return Ok(cdp_resp);
        }
    }
    Err(ProtocolError::Timeout(format!(
        "WebInspector stream expired before CDP response id={req_id} arrived"
    )))
}

async fn discover_target_for_session<S>(
    stream: &mut S,
    conn_id: &str,
    bundle_or_app_id: Option<&str>,
    deadline: tokio::time::Instant,
) -> ProtocolResult<(String, u64)>
where
    S: AsyncRead + AsyncWrite + Unpin + ?Sized,
{
    let opt_app = bundle_or_app_id.map(str::trim).filter(|s| !s.is_empty());
    let mut requested_apps = Vec::new();
    while tokio::time::Instant::now() < deadline {
        let rem = deadline.saturating_duration_since(tokio::time::Instant::now());
        let msg = tokio::time::timeout(rem, read_webinspector_message(stream))
            .await
            .map_err(|_| {
                ProtocolError::Timeout(
                    "WebInspector timed out discovering active WebView target".into(),
                )
            })??;
        match msg.selector.as_str() {
            RPC_REPORT_CONNECTED_APPS => {
                let apps = parse_connected_applications(&msg);
                if apps.is_empty() {
                    return Err(ProtocolError::Service {
                        service: WEBINSPECTOR_SERVICE.to_owned(),
                        message: "No inspectable WebView/Safari applications connected".into(),
                    });
                }
                for app in apps {
                    if opt_app.is_none_or(|want| {
                        app.app_id == want || app.bundle_id.eq_ignore_ascii_case(want)
                    }) && !requested_apps.contains(&app.app_id)
                    {
                        write_webinspector_message(
                            stream,
                            &WebInspectorMessage::forward_get_listing(conn_id, &app.app_id),
                        )
                        .await?;
                        requested_apps.push(app.app_id);
                    }
                }
                if requested_apps.is_empty() {
                    return Err(ProtocolError::Service {
                        service: WEBINSPECTOR_SERVICE.to_owned(),
                        message: format!(
                            "Requested WebView app {opt_app:?} not found among connected apps"
                        ),
                    });
                }
            }
            RPC_APPLICATION_SENT_LISTING => {
                if let Some(first) = parse_application_listing(&msg).into_iter().next() {
                    return Ok((first.app_id, first.page_id));
                }
            }
            _ => {}
        }
    }
    Err(ProtocolError::Service {
        service: WEBINSPECTOR_SERVICE.to_owned(),
        message: "No inspectable WebView page target found".into(),
    })
}

/// Perform deep WebView inspection (`"dom"`, `"console"`, or `"network"`) over a connected
/// `com.apple.webinspector` stream.
pub async fn run_webinspector_inspect_rich_over_stream<S>(
    stream: &mut S,
    mode: &str,
    bundle_id: Option<&str>,
    arg: Option<&str>,
    collect_ms: u64,
    timeout: Duration,
) -> ProtocolResult<Value>
where
    S: AsyncRead + AsyncWrite + Unpin + ?Sized,
{
    let mode_norm = mode.trim().to_ascii_lowercase();
    if !matches!(mode_norm.as_str(), "dom" | "console" | "network") {
        return Err(ProtocolError::InvalidArgument(format!(
            "unsupported webview inspect mode {mode:?}; expected 'dom', 'console', or 'network'"
        )));
    }

    let conn_id = new_connection_id();
    let sender_key = new_connection_id();
    let deadline = tokio::time::Instant::now() + timeout.max(Duration::from_millis(500));
    write_webinspector_message(stream, &WebInspectorMessage::report_identifier(&conn_id)).await?;

    let (app_id, page_id) =
        discover_target_for_session(stream, &conn_id, bundle_id, deadline).await?;
    write_webinspector_message(
        stream,
        &WebInspectorMessage::forward_socket_setup(&conn_id, &app_id, page_id, &sender_key),
    )
    .await?;

    match mode_norm.as_str() {
        "dom" => {
            let mut next_id = 1u64;
            let doc_req = build_cdp_dom_get_document_request(next_id, 1);
            next_id += 1;
            send_cdp_request(stream, &conn_id, &app_id, page_id, &sender_key, &doc_req).await?;
            let doc_resp = wait_for_cdp_response(stream, doc_req.id, deadline).await?;
            match parse_cdp_dom_root_node_id(&doc_resp) {
                Ok(root_id) => {
                    if let Some(selector) = arg.map(str::trim).filter(|s| !s.is_empty()) {
                        let q_req =
                            build_cdp_dom_query_selector_all_request(next_id, root_id, selector);
                        next_id += 1;
                        send_cdp_request(stream, &conn_id, &app_id, page_id, &sender_key, &q_req)
                            .await?;
                        let q_resp = wait_for_cdp_response(stream, q_req.id, deadline).await?;
                        let node_ids = parse_cdp_dom_node_ids(&q_resp)?;
                        let mut matches = Vec::new();
                        for nid in node_ids.into_iter().take(32) {
                            let h_req = build_cdp_dom_get_outer_html_request(next_id, nid);
                            next_id += 1;
                            send_cdp_request(
                                stream,
                                &conn_id,
                                &app_id,
                                page_id,
                                &sender_key,
                                &h_req,
                            )
                            .await?;
                            let h_resp = wait_for_cdp_response(stream, h_req.id, deadline).await?;
                            if let Ok(html) = parse_cdp_dom_outer_html(&h_resp) {
                                matches.push(json!({ "nodeId": nid, "outerHTML": html }));
                            }
                        }
                        Ok(json!({
                            "mode": "dom",
                            "source": "cdp_dom",
                            "appId": app_id,
                            "pageId": page_id,
                            "selector": selector,
                            "count": matches.len(),
                            "matches": matches,
                        }))
                    } else {
                        let h_req = build_cdp_dom_get_outer_html_request(next_id, root_id);
                        send_cdp_request(stream, &conn_id, &app_id, page_id, &sender_key, &h_req)
                            .await?;
                        let h_resp = wait_for_cdp_response(stream, h_req.id, deadline).await?;
                        let html = parse_cdp_dom_outer_html(&h_resp)?;
                        Ok(json!({
                            "mode": "dom",
                            "source": "cdp_dom",
                            "appId": app_id,
                            "pageId": page_id,
                            "rootNodeId": root_id,
                            "outerHTML": html,
                        }))
                    }
                }
                Err(_) => {
                    // Fallback to Runtime.evaluate when WebKit's DOM domain is unavailable.
                    let expr = build_dom_fallback_js_expression(arg);
                    let eval_req = build_cdp_evaluate_request(next_id, &expr, true, false);
                    send_cdp_request(stream, &conn_id, &app_id, page_id, &sender_key, &eval_req)
                        .await?;
                    let eval_resp = wait_for_cdp_response(stream, eval_req.id, deadline).await?;
                    let eval = parse_cdp_evaluate_response(&eval_resp)?;
                    Ok(json!({
                        "mode": "dom",
                        "source": "runtime_fallback",
                        "appId": app_id,
                        "pageId": page_id,
                        "selector": arg,
                        "result": eval.value,
                    }))
                }
            }
        }
        "console" => {
            send_cdp_request(
                stream,
                &conn_id,
                &app_id,
                page_id,
                &sender_key,
                &build_cdp_console_enable_request(1),
            )
            .await?;
            send_cdp_request(
                stream,
                &conn_id,
                &app_id,
                page_id,
                &sender_key,
                &build_cdp_runtime_enable_request(2),
            )
            .await?;
            let collect_deadline = (tokio::time::Instant::now()
                + Duration::from_millis(collect_ms.clamp(50, 30_000)))
            .min(deadline);
            let mut entries: Vec<CdpConsoleEntry> = Vec::new();
            while tokio::time::Instant::now() < collect_deadline {
                let rem = collect_deadline.saturating_duration_since(tokio::time::Instant::now());
                match tokio::time::timeout(rem, read_webinspector_message(stream)).await {
                    Ok(Ok(msg)) => {
                        if msg.selector == RPC_APPLICATION_SENT_DATA
                            && let Some(raw_json) = extract_socket_data(&msg)
                            && let Ok(event) = serde_json::from_slice::<CdpEvent>(raw_json)
                            && let Some(entry) = parse_cdp_console_event(&event)
                        {
                            entries.push(entry);
                        }
                    }
                    Ok(Err(_)) | Err(_) => break,
                }
            }
            Ok(json!({
                "mode": "console",
                "appId": app_id,
                "pageId": page_id,
                "count": entries.len(),
                "entries": entries,
            }))
        }
        "network" => {
            send_cdp_request(
                stream,
                &conn_id,
                &app_id,
                page_id,
                &sender_key,
                &build_cdp_network_enable_request(1),
            )
            .await?;
            let collect_deadline = (tokio::time::Instant::now()
                + Duration::from_millis(collect_ms.clamp(50, 30_000)))
            .min(deadline);
            let mut entries: Vec<CdpNetworkEntry> = Vec::new();
            while tokio::time::Instant::now() < collect_deadline {
                let rem = collect_deadline.saturating_duration_since(tokio::time::Instant::now());
                match tokio::time::timeout(rem, read_webinspector_message(stream)).await {
                    Ok(Ok(msg)) => {
                        if msg.selector == RPC_APPLICATION_SENT_DATA
                            && let Some(raw_json) = extract_socket_data(&msg)
                            && let Ok(event) = serde_json::from_slice::<CdpEvent>(raw_json)
                            && let Some(entry) = parse_cdp_network_event(&event)
                        {
                            if let Some(existing) = entries.iter_mut().find(|e| {
                                !e.request_id.is_empty() && e.request_id == entry.request_id
                            }) {
                                if entry.method.is_some() {
                                    existing.method = entry.method;
                                }
                                if entry.status.is_some() {
                                    existing.status = entry.status;
                                }
                                if entry.mime_type.is_some() {
                                    existing.mime_type = entry.mime_type;
                                }
                                if existing.url_redacted.is_empty()
                                    && !entry.url_redacted.is_empty()
                                {
                                    existing.url_redacted = entry.url_redacted;
                                }
                            } else {
                                entries.push(entry);
                            }
                        }
                    }
                    Ok(Err(_)) | Err(_) => break,
                }
            }
            Ok(json!({
                "mode": "network",
                "appId": app_id,
                "pageId": page_id,
                "count": entries.len(),
                "entries": entries,
            }))
        }
        _ => unreachable!(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrips_webinspector_binary_plist_frame() {
        let conn_id = new_connection_id();
        let req = build_cdp_evaluate_request(7, "document.title", true, false);
        let cdp_bytes = serde_json::to_vec(&req).unwrap();
        let msg = WebInspectorMessage::forward_socket_data(
            &conn_id, "PID:1234", 42, "SENDER-1", &cdp_bytes,
        );
        let framed = encode_webinspector_frame(&msg).unwrap();
        let decoded = decode_webinspector_frame(&framed).unwrap();
        assert_eq!(decoded.selector, RPC_FORWARD_SOCKET_DATA);
        assert_eq!(extract_socket_data(&decoded), Some(cdp_bytes.as_slice()));
    }

    #[test]
    fn parses_application_listing_and_cdp_eval_response() {
        let mut page = plist::Dictionary::new();
        page.insert(
            "WIRPageIdentifierKey".into(),
            plist::Value::Integer(3.into()),
        );
        page.insert("WIRTitleKey".into(), plist::Value::String("Example".into()));
        page.insert(
            "WIRURLKey".into(),
            plist::Value::String("https://example.com".into()),
        );
        page.insert(
            "WIRTypeKey".into(),
            plist::Value::String("WIRTypeWebPage".into()),
        );

        let mut listing = plist::Dictionary::new();
        listing.insert("3".into(), plist::Value::Dictionary(page));

        let mut args = plist::Dictionary::new();
        args.insert(
            "WIRApplicationIdentifierKey".into(),
            plist::Value::String("PID:900".into()),
        );
        args.insert("WIRListingKey".into(), plist::Value::Dictionary(listing));

        let msg = WebInspectorMessage::new(RPC_APPLICATION_SENT_LISTING, args);
        let targets = parse_application_listing(&msg);
        assert_eq!(targets.len(), 1);
        assert_eq!(targets[0].target_id, "PID:900:3");
        assert_eq!(targets[0].title, "Example");
        assert_eq!(targets[0].url, "https://example.com");

        let resp = CdpResponse {
            id: Some(7),
            result: Some(json!({
                "result": { "type": "string", "value": "Example" },
                "wasThrown": false
            })),
            error: None,
        };
        let eval = parse_cdp_evaluate_response(&resp).unwrap();
        assert_eq!(eval.value, json!("Example"));
        assert_eq!(eval.value_type, "string");
        assert!(!eval.was_thrown);
    }

    #[tokio::test]
    async fn run_webinspector_list_and_eval_over_duplex_stream() {
        // 1. Test `run_webinspector_list_over_stream`
        let (mut client_io, mut fake_dev) = tokio::io::duplex(65536);
        let dev_list_task = tokio::spawn(async move {
            let msg1 = read_webinspector_message(&mut fake_dev).await.unwrap();
            assert_eq!(msg1.selector, RPC_REPORT_IDENTIFIER);
            let conn_id = msg1
                .arguments
                .get("WIRConnectionIdentifierKey")
                .and_then(plist::Value::as_string)
                .unwrap()
                .to_string();

            // Send `_rpc_reportConnectedApplicationList:`
            let mut app_entry = plist::Dictionary::new();
            app_entry.insert(
                "WIRApplicationIdentifierKey".into(),
                plist::Value::String("PID:400".into()),
            );
            app_entry.insert(
                "WIRApplicationBundleIdentifierKey".into(),
                plist::Value::String("com.apple.mobilesafari".into()),
            );
            app_entry.insert(
                "WIRApplicationNameKey".into(),
                plist::Value::String("Safari".into()),
            );
            app_entry.insert(
                "WIRIsApplicationActiveKey".into(),
                plist::Value::Integer(1.into()),
            );
            let mut app_dict = plist::Dictionary::new();
            app_dict.insert("PID:400".into(), plist::Value::Dictionary(app_entry));
            let mut list_args = plist::Dictionary::new();
            list_args.insert(
                "WIRApplicationDictionaryKey".into(),
                plist::Value::Dictionary(app_dict),
            );
            write_webinspector_message(
                &mut fake_dev,
                &WebInspectorMessage::new(RPC_REPORT_CONNECTED_APPS, list_args),
            )
            .await
            .unwrap();

            let get_listing = read_webinspector_message(&mut fake_dev).await.unwrap();
            assert_eq!(get_listing.selector, RPC_FORWARD_GET_LISTING);
            assert_eq!(
                get_listing
                    .arguments
                    .get("WIRConnectionIdentifierKey")
                    .and_then(plist::Value::as_string),
                Some(conn_id.as_str())
            );

            let mut page = plist::Dictionary::new();
            page.insert(
                "WIRPageIdentifierKey".into(),
                plist::Value::Integer(1.into()),
            );
            page.insert(
                "WIRTitleKey".into(),
                plist::Value::String("Test Tab".into()),
            );
            page.insert(
                "WIRURLKey".into(),
                plist::Value::String("https://minpeter.dev".into()),
            );
            page.insert(
                "WIRTypeKey".into(),
                plist::Value::String("WIRTypeWebPage".into()),
            );
            let mut listing = plist::Dictionary::new();
            listing.insert("1".into(), plist::Value::Dictionary(page));
            let mut sent_args = plist::Dictionary::new();
            sent_args.insert(
                "WIRApplicationIdentifierKey".into(),
                plist::Value::String("PID:400".into()),
            );
            sent_args.insert("WIRListingKey".into(), plist::Value::Dictionary(listing));
            write_webinspector_message(
                &mut fake_dev,
                &WebInspectorMessage::new(RPC_APPLICATION_SENT_LISTING, sent_args),
            )
            .await
            .unwrap();
        });

        let (apps, targets) =
            run_webinspector_list_over_stream(&mut client_io, Duration::from_secs(2))
                .await
                .unwrap();
        dev_list_task.await.unwrap();
        assert_eq!(apps.len(), 1);
        assert_eq!(apps[0].bundle_id, "com.apple.mobilesafari");
        assert_eq!(targets.len(), 1);
        assert_eq!(targets[0].url, "https://minpeter.dev");

        // 2. Test `run_webinspector_eval_over_stream`
        let (mut eval_client_io, mut eval_dev) = tokio::io::duplex(65536);
        let dev_eval_task = tokio::spawn(async move {
            let msg1 = read_webinspector_message(&mut eval_dev).await.unwrap();
            assert_eq!(msg1.selector, RPC_REPORT_IDENTIFIER);
            let setup = read_webinspector_message(&mut eval_dev).await.unwrap();
            assert_eq!(setup.selector, RPC_FORWARD_SOCKET_SETUP);
            let sock_msg = read_webinspector_message(&mut eval_dev).await.unwrap();
            assert_eq!(sock_msg.selector, RPC_FORWARD_SOCKET_DATA);
            let raw_cdp = extract_socket_data(&sock_msg).unwrap();
            let parsed_cdp: serde_json::Value = serde_json::from_slice(raw_cdp).unwrap();
            assert_eq!(parsed_cdp["method"], "Runtime.evaluate");
            assert_eq!(parsed_cdp["params"]["expression"], "21 * 2");
            let req_id = parsed_cdp["id"].as_u64().unwrap();

            let cdp_reply = serde_json::to_vec(&json!({
                "id": req_id,
                "result": {
                    "result": { "type": "number", "value": 42 },
                    "wasThrown": false
                }
            }))
            .unwrap();
            let mut reply_args = plist::Dictionary::new();
            reply_args.insert("WIRSocketDataKey".into(), plist::Value::Data(cdp_reply));
            write_webinspector_message(
                &mut eval_dev,
                &WebInspectorMessage::new(RPC_APPLICATION_SENT_DATA, reply_args),
            )
            .await
            .unwrap();
        });

        let res = run_webinspector_eval_over_stream(
            &mut eval_client_io,
            Some("PID:400"),
            Some(1),
            "21 * 2",
            true,
            Duration::from_secs(2),
        )
        .await
        .unwrap();
        dev_eval_task.await.unwrap();
        assert_eq!(res.value, json!(42));
        assert_eq!(res.value_type, "number");
        assert!(!res.was_thrown);
    }

    #[test]
    fn builds_and_parses_dom_console_and_network_cdp_messages() {
        let doc_req = build_cdp_dom_get_document_request(1, 2);
        assert_eq!(doc_req.method, "DOM.getDocument");
        assert_eq!(doc_req.params["depth"], 2);

        let q_req = build_cdp_dom_query_selector_all_request(2, 10, "a.nav");
        assert_eq!(q_req.method, "DOM.querySelectorAll");
        assert_eq!(q_req.params["nodeId"], 10);
        assert_eq!(q_req.params["selector"], "a.nav");

        let html_req = build_cdp_dom_get_outer_html_request(3, 15);
        assert_eq!(html_req.method, "DOM.getOuterHTML");
        assert_eq!(html_req.params["nodeId"], 15);

        let root_resp = CdpResponse {
            id: Some(1),
            result: Some(json!({ "root": { "nodeId": 10 } })),
            error: None,
        };
        assert_eq!(parse_cdp_dom_root_node_id(&root_resp).unwrap(), 10);

        let ids_resp = CdpResponse {
            id: Some(2),
            result: Some(json!({ "nodeIds": [15, 16] })),
            error: None,
        };
        assert_eq!(parse_cdp_dom_node_ids(&ids_resp).unwrap(), vec![15, 16]);

        let html_resp = CdpResponse {
            id: Some(3),
            result: Some(json!({ "outerHTML": "<a class=\"nav\">Home</a>" })),
            error: None,
        };
        assert_eq!(
            parse_cdp_dom_outer_html(&html_resp).unwrap(),
            "<a class=\"nav\">Home</a>"
        );

        assert!(build_dom_fallback_js_expression(None).contains("documentElement"));
        assert!(build_dom_fallback_js_expression(Some("button.cta")).contains("querySelectorAll"));

        // Console events: Console.messageAdded and Runtime.consoleAPICalled
        assert_eq!(build_cdp_console_enable_request(4).method, "Console.enable");
        let c_ev1 = CdpEvent {
            method: "Console.messageAdded".into(),
            params: json!({
                "message": {
                    "level": "error",
                    "text": "Unhandled rejection",
                    "url": "https://app.example.com/bundle.js?token=secret123&v=2",
                    "line": 88,
                    "column": 12
                }
            }),
        };
        let entry1 = parse_cdp_console_event(&c_ev1).unwrap();
        assert_eq!(entry1.level, "error");
        assert_eq!(entry1.text, "Unhandled rejection");
        assert_eq!(
            entry1.url.as_deref(),
            Some("https://app.example.com/bundle.js?token=[REDACTED]&v=2")
        );
        assert_eq!(entry1.line, Some(88));
        assert_eq!(entry1.column, Some(12));

        let c_ev2 = CdpEvent {
            method: "Runtime.consoleAPICalled".into(),
            params: json!({
                "type": "warning",
                "args": [
                    { "type": "string", "value": "count=" },
                    { "type": "number", "value": 42 }
                ],
                "stackTrace": {
                    "callFrames": [{ "url": "https://example.com/app.js", "lineNumber": 9, "columnNumber": 3 }]
                }
            }),
        };
        let entry2 = parse_cdp_console_event(&c_ev2).unwrap();
        assert_eq!(entry2.level, "warning");
        assert_eq!(entry2.text, "count= 42");
        assert_eq!(entry2.line, Some(9));

        // Network events with sensitive query redaction
        assert_eq!(build_cdp_network_enable_request(5).method, "Network.enable");
        let n_req = CdpEvent {
            method: "Network.requestWillBeSent".into(),
            params: json!({
                "requestId": "req-1",
                "request": {
                    "method": "POST",
                    "url": "https://api.example.com/v1/auth?code=654321&session=xyz&ok=1"
                }
            }),
        };
        let net1 = parse_cdp_network_event(&n_req).unwrap();
        assert_eq!(net1.request_id, "req-1");
        assert_eq!(net1.method.as_deref(), Some("POST"));
        assert_eq!(
            net1.url_redacted,
            "https://api.example.com/v1/auth?code=[REDACTED]&session=[REDACTED]&ok=1"
        );

        let n_resp = CdpEvent {
            method: "Network.responseReceived".into(),
            params: json!({
                "requestId": "req-1",
                "response": {
                    "url": "https://api.example.com/v1/auth?code=654321&ok=1",
                    "status": 200,
                    "mimeType": "application/json"
                }
            }),
        };
        let net2 = parse_cdp_network_event(&n_resp).unwrap();
        assert_eq!(net2.status, Some(200));
        assert_eq!(net2.mime_type.as_deref(), Some("application/json"));
        assert!(!net2.url_redacted.contains("654321"));
    }

    #[tokio::test]
    async fn run_webinspector_inspect_rich_collects_network_events_over_duplex() {
        let (mut client_io, mut fake_dev) = tokio::io::duplex(65_536);
        let dev_task = tokio::spawn(async move {
            let _ = read_webinspector_message(&mut fake_dev).await.unwrap();
            let mut app_entry = plist::Dictionary::new();
            app_entry.insert(
                "WIRApplicationIdentifierKey".into(),
                plist::Value::String("PID:500".into()),
            );
            app_entry.insert(
                "WIRApplicationBundleIdentifierKey".into(),
                plist::Value::String("com.apple.mobilesafari".into()),
            );
            app_entry.insert(
                "WIRApplicationNameKey".into(),
                plist::Value::String("Safari".into()),
            );
            let mut app_dict = plist::Dictionary::new();
            app_dict.insert("PID:500".into(), plist::Value::Dictionary(app_entry));
            let mut apps_args = plist::Dictionary::new();
            apps_args.insert(
                "WIRApplicationDictionaryKey".into(),
                plist::Value::Dictionary(app_dict),
            );
            write_webinspector_message(
                &mut fake_dev,
                &WebInspectorMessage::new(RPC_REPORT_CONNECTED_APPS, apps_args),
            )
            .await
            .unwrap();

            let _get_listing = read_webinspector_message(&mut fake_dev).await.unwrap();
            let mut page = plist::Dictionary::new();
            page.insert(
                "WIRPageIdentifierKey".into(),
                plist::Value::Integer(1.into()),
            );
            page.insert("WIRTitleKey".into(), plist::Value::String("Tab".into()));
            page.insert(
                "WIRURLKey".into(),
                plist::Value::String("https://example.com".into()),
            );
            let mut listing = plist::Dictionary::new();
            listing.insert("1".into(), plist::Value::Dictionary(page));
            let mut sent_args = plist::Dictionary::new();
            sent_args.insert(
                "WIRApplicationIdentifierKey".into(),
                plist::Value::String("PID:500".into()),
            );
            sent_args.insert("WIRListingKey".into(), plist::Value::Dictionary(listing));
            write_webinspector_message(
                &mut fake_dev,
                &WebInspectorMessage::new(RPC_APPLICATION_SENT_LISTING, sent_args),
            )
            .await
            .unwrap();

            let _setup = read_webinspector_message(&mut fake_dev).await.unwrap();
            let enable_msg = read_webinspector_message(&mut fake_dev).await.unwrap();
            let req_json: Value =
                serde_json::from_slice(extract_socket_data(&enable_msg).unwrap()).unwrap();
            assert_eq!(req_json["method"], "Network.enable");

            // Emit requestWillBeSent followed by responseReceived for same requestId.
            for payload in [
                json!({
                    "method": "Network.requestWillBeSent",
                    "params": {
                        "requestId": "42",
                        "request": { "method": "GET", "url": "https://example.com/api?token=abc" }
                    }
                }),
                json!({
                    "method": "Network.responseReceived",
                    "params": {
                        "requestId": "42",
                        "response": { "url": "https://example.com/api?token=abc", "status": 200, "mimeType": "application/json" }
                    }
                }),
            ] {
                let mut ev_args = plist::Dictionary::new();
                ev_args.insert(
                    "WIRSocketDataKey".into(),
                    plist::Value::Data(serde_json::to_vec(&payload).unwrap()),
                );
                write_webinspector_message(
                    &mut fake_dev,
                    &WebInspectorMessage::new(RPC_APPLICATION_SENT_DATA, ev_args),
                )
                .await
                .unwrap();
            }
        });

        let report = run_webinspector_inspect_rich_over_stream(
            &mut client_io,
            "network",
            Some("com.apple.mobilesafari"),
            None,
            150,
            Duration::from_secs(2),
        )
        .await
        .unwrap();
        dev_task.await.unwrap();
        assert_eq!(report["mode"], "network");
        assert_eq!(report["count"], 1);
        assert_eq!(report["entries"][0]["method"], "GET");
        assert_eq!(report["entries"][0]["status"], 200);
        assert_eq!(
            report["entries"][0]["urlRedacted"],
            "https://example.com/api?token=[REDACTED]"
        );
    }

    #[tokio::test]
    async fn write_webinspector_message_emits_blank_followup_and_reader_skips_it() {
        let (mut tx, mut rx) = tokio::io::duplex(8192);
        let msg1 = WebInspectorMessage::report_identifier("conn-1");
        let msg2 = WebInspectorMessage::report_identifier("conn-2");
        write_webinspector_message(&mut tx, &msg1).await.unwrap();
        write_webinspector_message(&mut tx, &msg2).await.unwrap();
        drop(tx);

        let r1 = read_webinspector_message(&mut rx).await.unwrap();
        let r2 = read_webinspector_message(&mut rx).await.unwrap();
        assert_eq!(r1.selector, msg1.selector);
        assert_eq!(r2.selector, msg2.selector);

        // Verify raw wire encoding includes a blank `<dict/>` follow-up frame.
        let mut raw_buf = Vec::new();
        write_webinspector_message(&mut raw_buf, &msg1)
            .await
            .unwrap();
        let first_len =
            u32::from_be_bytes([raw_buf[0], raw_buf[1], raw_buf[2], raw_buf[3]]) as usize;
        let second_start = 4 + first_len;
        assert!(raw_buf.len() > second_start + 4);
        let blank_len = u32::from_be_bytes([
            raw_buf[second_start],
            raw_buf[second_start + 1],
            raw_buf[second_start + 2],
            raw_buf[second_start + 3],
        ]) as usize;
        let blank_val: plist::Value =
            plist::from_bytes(&raw_buf[second_start + 4..second_start + 4 + blank_len]).unwrap();
        assert!(
            blank_val
                .as_dictionary()
                .is_some_and(plist::Dictionary::is_empty)
        );
    }
}
